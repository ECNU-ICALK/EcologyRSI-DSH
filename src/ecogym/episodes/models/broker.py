"""Host-side trusted ModelBroker: resident worker, GPU governor, causal cache, and Agent HTTP API.

Security & anti-leakage invariants:
- Main ecogym process remains strictly numpy-only; heavy models execute inside the resident
  ``model-python`` subprocess (falling back to host Python for built-in NumPy trainers).
- Stage-wide dense TSFM warmup computes ALL ``0..len(stage_time)-1`` rows strictly causally
  (``<= position``) and NEVER accepts or inspects ``stream.ask`` (eliminating timing side channels).
- Loopback HTTP server (``127.0.0.1:0``) for Agent sandboxes requires per-session Bearer auth
  (``ECOGYM_MODEL_BROKER_API_TOKEN``), caps request bodies, respects session cancel events, and
  accepts ONLY caller-supplied visible arrays (ZERO host-dataset endpoints).
"""

from __future__ import annotations

import ast
import atexit
import base64
import collections
import contextlib
import hashlib
import hmac
import inspect
import io
import json
import math
import os
import re
import secrets
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from ...data.spec import canonical_role
from ...kernel.canonical import jsonable
from ...protocol.partitions import SEALED_STAGES
from .. import sandbox as _sandbox
from . import policy_contract as _policy_contract
from . import sandbox_py as _sandbox_py
from . import sequence_features as _sequence_features
from . import tabular_features as _tabular_features
from .acquire import sanitize_subprocess_env
from .artifacts import (
    ALLOWED_WEIGHT_SUFFIXES,
    FORBIDDEN_WEIGHT_SUFFIXES,
    MAX_MODEL_DEF_BYTES,
    MAX_STAGE_STANDALONE,
    MODEL_DEF_FILENAME,
    ArtifactError,
    ArtifactStore,
    _safe_rmtree_child,
    load_weight_tensors,
)
from .cache import ModelCache, canonical_hash
from .catalog import ALL_MODEL_TOOLS, _host_fallback_hardware, resolve_model_python
from .config import ModelToolsContext

BROKER_TOKEN_ENV = "ECOGYM_MODEL_BROKER_API_TOKEN"
BROKER_AUTH_FILE_ENV = "ECOGYM_MODEL_BROKER_AUTH_FILE"
BROKER_URL_ENV = "ECOGYM_MODEL_BROKER_URL"
IPC_DIRNAME = "_ecogym_ipc"
INLINE_IPC_MAX_BYTES = 65536  # 64 KB: inline small prediction arrays in JSON (no .npz write/chmod)
MAX_HTTP_BODY_BYTES = 64 * 1024 * 1024  # 64 MB cap for loopback Agent HTTP
MAX_IPC_NPZ_BYTES = 64 * 1024 * 1024  # 64 MB cap for untrusted judge/sandbox IPC .npz files
MAX_IPC_UNCOMPRESSED_BYTES = 128 * 1024 * 1024  # 128 MB uncompressed zip-bomb guard
MAX_IPC_ZIP_ENTRIES = 256
MAX_HTTP_CUSTOM_FIT_TIMEOUT = 300.0
HTTP_SOCKET_READ_TIMEOUT = 30.0
DEFAULT_HTTP_RPC_TIMEOUT = 300.0
DEFAULT_MAX_TSFM_COVARIATES = 32
TSFM_PREP_VERSION_BASE = 10
TSFM_PREP_VERSION_FUTURE = 11
TSFM_PREP_VERSION_TIMESFM_FUTURE = 12
WARMUP_FAILURE_TTL = 300.0
WARMUP_TIMEOUT_FAILURE_TTL = 120.0
WARMUP_TIMEOUT_MAX_FAILURE_TTL = 3600.0
WARMUP_CIRCUIT_BREAKER_MIN_TIMEOUT_SECONDS = 180.0
_STAGE_TSFM_CHUNK_ORIGINS = 160
_TSFM_COALESCE_MICRO_WAIT_SECONDS = 0.008
_TSFM_COALESCE_RECENT_WINDOW_SECONDS = 5.0
_STAGE_LRU_MAX = 64
_STAGE_ARTIFACT_LRU_MAX = 32
_STAGE_ARTIFACT_CHUNK_ORIGINS = 512
_ARTIFACT_PRED_LRU_MAX = 4096
_ARTIFACT_BATCH_LRU_MAX = 128
_SANDBOX_INFER_LRU_MAX = 4

_CPU_ONLY_MODELS: frozenset[str] = frozenset({"builtin_ridge_mlp", "lightgbm", "xgboost", "catboost"})
_CPU_ARTIFACT_SUFFIXES: frozenset[str] = frozenset({".lgb", ".ubj", ".cbm", ".npz"})
_TRAINER_CODE_VERSION_CACHE: str | None = None
_DEFAULT_CACHE_DEVICE_CACHE: str | None = None


def _trainer_code_version() -> str:
    """Return a deterministic short SHA-256 fingerprint of local trainer & featurizer source files."""

    global _TRAINER_CODE_VERSION_CACHE
    if _TRAINER_CODE_VERSION_CACHE is not None:
        return _TRAINER_CODE_VERSION_CACHE
    base = Path(__file__).resolve().parent
    sha = hashlib.sha256()
    for fname in ("worker_main.py", "tabular_features.py", "sequence_features.py", "policy_contract.py"):
        fpath = base / fname
        sha.update(f"{fname}\n".encode())
        try:
            sha.update(fpath.read_bytes())
        except OSError:
            sha.update(b"<missing>")
    _TRAINER_CODE_VERSION_CACHE = sha.hexdigest()[:16]
    return _TRAINER_CODE_VERSION_CACHE


def _detect_default_cache_device() -> str:
    global _DEFAULT_CACHE_DEVICE_CACHE
    if _DEFAULT_CACHE_DEVICE_CACHE is not None:
        return _DEFAULT_CACHE_DEVICE_CACHE
    try:
        hw = _host_fallback_hardware("auto")
        dev = _normalize_device_label(hw.get("effective_device")) or "cpu"
    except Exception:
        dev = "cpu"
    _DEFAULT_CACHE_DEVICE_CACHE = dev
    return dev


class WarmupCircuitBreakerOpen(RuntimeError):
    """Raised when a TSFM stage warmup is blocked by an open negative-cache circuit breaker."""

    def __init__(
        self,
        message: str,
        *,
        model_id: str,
        stage: str,
        stage_key: str,
        retry_after_seconds: float,
        original_error: str,
        failed_timeout: float | None = None,
        is_timeout: bool = False,
    ) -> None:
        super().__init__(message)
        self.model_id = str(model_id)
        self.stage = str(stage)
        self.stage_key = str(stage_key)
        self.retry_after_seconds = max(0.0, float(retry_after_seconds))
        self.original_error = str(original_error)
        self.failed_timeout = failed_timeout
        self.is_timeout = bool(is_timeout)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "stage": self.stage,
            "stage_key": self.stage_key,
            "retry_after_seconds": round(self.retry_after_seconds, 2),
            "original_error": self.original_error,
            "failed_timeout": self.failed_timeout,
            "is_timeout": self.is_timeout,
        }

class _ComputeSlotWaitTimeoutError(TimeoutError):
    """Raised when a worker call expires before execution while waiting for a compute slot lock."""


def _is_warmup_contention_timeout(exc: TimeoutError) -> bool:
    """True when ``TimeoutError`` reflects slot/lock/pool/queue contention rather than compute hang."""

    if isinstance(exc, _ComputeSlotWaitTimeoutError):
        return True
    msg_lo = str(exc).lower()
    return any(
        tok in msg_lo
        for tok in (
            "waiting for",
            "waiting in",
            "compute slot",
            "worker lock",
            "warmup lock",
            "coalescing batch",
            "worker pool",
        )
    )


_GPU_PRIORITY_FAST = 0
_GPU_PRIORITY_NORMAL = 1
_GPU_PRIORITY_BULK = 2
_GPU_PRIORITY_MAP: dict[str, int] = {
    "fast": _GPU_PRIORITY_FAST,
    "probe": _GPU_PRIORITY_FAST,
    "interactive": _GPU_PRIORITY_FAST,
    "high": _GPU_PRIORITY_FAST,
    "normal": _GPU_PRIORITY_NORMAL,
    "default": _GPU_PRIORITY_NORMAL,
    "bulk": _GPU_PRIORITY_BULK,
    "warmup": _GPU_PRIORITY_BULK,
    "low": _GPU_PRIORITY_BULK,
}
_GPU_PRIORITY_NAMES: dict[int, str] = {
    _GPU_PRIORITY_FAST: "fast",
    _GPU_PRIORITY_NORMAL: "normal",
    _GPU_PRIORITY_BULK: "bulk",
}
_FAST_TSFM_BATCH_MAX_ORIGINS = 32
_GPU_BULK_HEADROOM_SLOTS = 1
_GPU_BULK_HEADROOM_GRACE_SECONDS = 0.35
_GPU_FAST_HEADROOM_HOLD_SECONDS = 5.0
_GPU_FAST_ANTI_STARVATION_STREAK = 4
_GPU_ANTI_STARVATION_WAIT_SECONDS = 30.0
_MIN_GPU_EXEC_BUDGET_AFTER_WAIT_SECONDS = 2.0


def _parse_gpu_priority(priority: str | int | None) -> int:
    if isinstance(priority, int) and not isinstance(priority, bool):
        return max(_GPU_PRIORITY_FAST, min(_GPU_PRIORITY_BULK, int(priority)))
    if priority is None:
        return _GPU_PRIORITY_NORMAL
    return _GPU_PRIORITY_MAP.get(str(priority).strip().lower(), _GPU_PRIORITY_NORMAL)


def _gpu_priority_name(prio: int) -> str:
    return _GPU_PRIORITY_NAMES.get(int(prio), "normal")


_BROKER_THREAD_STATE = threading.local()


def _current_broker_session_id() -> str | None:
    sid = getattr(_BROKER_THREAD_STATE, "session_id", None)
    return str(sid) if sid else None


def _current_broker_gpu_priority() -> str:
    prio = getattr(_BROKER_THREAD_STATE, "gpu_priority", None)
    return str(prio) if prio else "normal"


def _add_thread_gpu_slot_wait(seconds: float) -> None:
    if seconds > 0.0:
        cur = float(getattr(_BROKER_THREAD_STATE, "gpu_slot_wait_seconds", 0.0) or 0.0)
        _BROKER_THREAD_STATE.gpu_slot_wait_seconds = cur + float(seconds)


def _add_thread_warmup_lock_wait(seconds: float) -> None:
    if seconds > 0.0:
        cur = float(getattr(_BROKER_THREAD_STATE, "warmup_lock_wait_seconds", 0.0) or 0.0)
        _BROKER_THREAD_STATE.warmup_lock_wait_seconds = cur + float(seconds)


def _add_thread_gpu_compute(seconds: float) -> None:
    if seconds > 0.0:
        cur = float(getattr(_BROKER_THREAD_STATE, "gpu_compute_seconds", 0.0) or 0.0)
        _BROKER_THREAD_STATE.gpu_compute_seconds = cur + float(seconds)


def _thread_gpu_timing_snapshot() -> tuple[float, float, float]:
    """Return ``(gpu_slot_wait_seconds, warmup_lock_wait_seconds, gpu_compute_seconds)`` for this thread."""

    slot_w = float(getattr(_BROKER_THREAD_STATE, "gpu_slot_wait_seconds", 0.0) or 0.0)
    lock_w = float(getattr(_BROKER_THREAD_STATE, "warmup_lock_wait_seconds", 0.0) or 0.0)
    comp_s = float(getattr(_BROKER_THREAD_STATE, "gpu_compute_seconds", 0.0) or 0.0)
    return slot_w, lock_w, comp_s


def _thread_gpu_timing_payload() -> dict[str, float]:
    """Build standardized separated GPU wait vs active compute telemetry fields for RPC responses."""

    slot_w, lock_w, comp_s = _thread_gpu_timing_snapshot()
    warmup_wait_s = slot_w + lock_w
    out: dict[str, float] = {
        "warmup_wait_seconds": round(warmup_wait_s, 4),
        "gpu_compute_seconds": round(comp_s, 4),
    }
    if slot_w > 0.0:
        out["gpu_slot_wait_seconds"] = round(slot_w, 4)
    if lock_w > 0.0:
        out["warmup_lock_wait_seconds"] = round(lock_w, 4)
    return out


class _FairSlotWaiter:
    __slots__ = ("enqueued_at", "priority", "seq", "sid", "start_tag")

    def __init__(
        self,
        start_tag: float,
        seq: int,
        sid: str,
        *,
        priority: int = _GPU_PRIORITY_NORMAL,
        enqueued_at: float | None = None,
    ) -> None:
        self.start_tag = float(start_tag)
        self.seq = int(seq)
        self.sid = str(sid)
        self.priority = int(priority)
        self.enqueued_at = time.monotonic() if enqueued_at is None else float(enqueued_at)


class _FairSlotQueue:
    """Priority & headroom-aware Start-Time Fair Queuing (SFQ) slot gate across a compute lane.

    - Queries ``capacity_fn()`` dynamically so runtime capacity reconfigurations take effect immediately.
    - Separates ``fast`` (probes / short interactive inference), ``normal`` (medium batches / training),
      and ``bulk`` (long cold dense stage warmups) with independent per-class SFQ virtual clocks so
      a session's completed bulk warmup never pushes its subsequent short counterfactual probe to the
      back of the queue.
    - When ``capacity >= 2``, enforces demand-driven headroom reservation (``bulk_headroom_slots``,
      default 1): reserves headroom immediately whenever any ``fast``/``normal`` request is queued,
      active, or seen within ``fast_headroom_hold_seconds`` hysteresis, while allowing queued ``bulk``
      waiters to borrow idle headroom slots up to full ``capacity`` after ``bulk_headroom_grace_seconds``
      when no higher-priority traffic is present (and yielding back to ``fast``/``normal`` at every
      chunk boundary).
    - Bounded anti-starvation aging guarantees lower-priority waiters make forward progress even on
      ``capacity == 1`` GPUs under sustained fast-lane traffic.
    - Raises ``_ComputeSlotWaitTimeoutError`` on slot-wait expiry (never opening TSFM circuit breakers).
    """

    def __init__(
        self,
        lane: str,
        capacity_fn: Callable[[], int],
        *,
        bulk_headroom_slots: int = _GPU_BULK_HEADROOM_SLOTS,
        bulk_headroom_grace_seconds: float = _GPU_BULK_HEADROOM_GRACE_SECONDS,
        fast_headroom_hold_seconds: float = _GPU_FAST_HEADROOM_HOLD_SECONDS,
        anti_starvation_streak: int = _GPU_FAST_ANTI_STARVATION_STREAK,
        anti_starvation_seconds: float = _GPU_ANTI_STARVATION_WAIT_SECONDS,
    ) -> None:
        self.lane = str(lane)
        self._capacity_fn = capacity_fn
        self._bulk_headroom_slots = max(0, int(bulk_headroom_slots))
        self._bulk_headroom_grace_seconds = max(0.0, float(bulk_headroom_grace_seconds))
        self._fast_headroom_hold_seconds = max(0.0, float(fast_headroom_hold_seconds))
        self._anti_starvation_streak = max(1, int(anti_starvation_streak))
        self._anti_starvation_seconds = max(0.0, float(anti_starvation_seconds))
        self._cond = threading.Condition()
        self._in_use = 0
        self._in_use_by_prio: dict[int, int] = {
            _GPU_PRIORITY_FAST: 0,
            _GPU_PRIORITY_NORMAL: 0,
            _GPU_PRIORITY_BULK: 0,
        }
        self._vclock_by_prio: dict[int, float] = {
            _GPU_PRIORITY_FAST: 0.0,
            _GPU_PRIORITY_NORMAL: 0.0,
            _GPU_PRIORITY_BULK: 0.0,
        }
        self._seq = 0
        self._last_finish: dict[tuple[int, str], float] = {}
        self._active_leases: dict[tuple[str, float, float], collections.deque[int]] = {}
        self._consecutive_fast_grants = 0
        self._last_high_prio_activity_at: float | None = None
        self._waiters: list[_FairSlotWaiter] = []
        self._closed = False

    def _bulk_headroom_demanded_locked(self, now: float) -> bool:
        if any(w.priority < _GPU_PRIORITY_BULK for w in self._waiters):
            return True
        if (
            self._in_use_by_prio.get(_GPU_PRIORITY_FAST, 0)
            + self._in_use_by_prio.get(_GPU_PRIORITY_NORMAL, 0)
        ) > 0:
            return True
        return (
            self._fast_headroom_hold_seconds > 0.0
            and self._last_high_prio_activity_at is not None
            and (now - self._last_high_prio_activity_at) < self._fast_headroom_hold_seconds
        )

    def _can_grant_priority_locked(
        self,
        prio: int,
        cap: int,
        *,
        now: float | None = None,
        enqueued_at: float | None = None,
    ) -> bool:
        if self._in_use >= cap:
            return False
        if prio >= _GPU_PRIORITY_BULK and cap >= 2 and self._bulk_headroom_slots > 0:
            max_bulk = max(1, cap - self._bulk_headroom_slots)
            if self._in_use_by_prio.get(_GPU_PRIORITY_BULK, 0) >= max_bulk:
                check_now = time.monotonic() if now is None else float(now)
                if self._bulk_headroom_demanded_locked(check_now):
                    return False
                if self._bulk_headroom_grace_seconds > 0.0:
                    if enqueued_at is None:
                        return False
                    if (check_now - float(enqueued_at)) < self._bulk_headroom_grace_seconds:
                        return False
        return True

    def _pick_next_waiter_locked(self, cap: int, now: float) -> _FairSlotWaiter | None:
        eligible = [
            w
            for w in self._waiters
            if self._can_grant_priority_locked(w.priority, cap, now=now, enqueued_at=w.enqueued_at)
        ]
        if not eligible:
            return None
        if self._consecutive_fast_grants >= self._anti_starvation_streak:
            aged_lower = [
                w
                for w in eligible
                if w.priority > _GPU_PRIORITY_FAST
                and (now - w.enqueued_at) >= self._anti_starvation_seconds
            ]
            if aged_lower:
                return min(aged_lower, key=lambda w: (w.priority, w.start_tag, w.seq))
        return min(eligible, key=lambda w: (w.priority, w.start_tag, w.seq))

    def _record_grant_locked(self, sid: str, prio: int, start_tag: float, acq_at: float) -> None:
        self._in_use += 1
        self._in_use_by_prio[prio] = self._in_use_by_prio.get(prio, 0) + 1
        if prio < _GPU_PRIORITY_BULK:
            self._last_high_prio_activity_at = float(acq_at)
        if start_tag > self._vclock_by_prio[prio]:
            self._vclock_by_prio[prio] = start_tag
        if prio == _GPU_PRIORITY_FAST and any(w.priority > _GPU_PRIORITY_FAST for w in self._waiters):
            self._consecutive_fast_grants += 1
        else:
            self._consecutive_fast_grants = 0
        lease_key = (sid, start_tag, acq_at)
        dq = self._active_leases.get(lease_key)
        if dq is None:
            dq = collections.deque()
            self._active_leases[lease_key] = dq
        dq.append(prio)

    def acquire(
        self,
        session_id: str | None = None,
        *,
        timeout: float | None = None,
        cancel: threading.Event | None = None,
        priority: str | int = _GPU_PRIORITY_NORMAL,
    ) -> tuple[str, float, float]:
        sid = str(session_id) if session_id else f"tid:{threading.get_ident()}"
        prio = _parse_gpu_priority(priority)
        eff_timeout = max(0.05, float(timeout)) if timeout is not None else None
        deadline = (time.monotonic() + eff_timeout) if eff_timeout is not None else None

        with self._cond:
            if self._closed:
                raise RuntimeError("ModelBroker is shut down")
            if cancel is not None and cancel.is_set():
                raise RuntimeError("model broker call cancelled")
            vclock_p = self._vclock_by_prio[prio]
            prev_fin = self._last_finish.get((prio, sid))
            if prev_fin is None or prev_fin < vclock_p:
                start_tag = max(0.0, vclock_p - 1e-6) if vclock_p > 0.0 else 0.0
            else:
                start_tag = prev_fin
            self._seq += 1
            now_enq = time.monotonic()
            if prio < _GPU_PRIORITY_BULK:
                self._last_high_prio_activity_at = now_enq
            cap = max(1, int(self._capacity_fn()))
            if self._can_grant_priority_locked(prio, cap, now=now_enq, enqueued_at=now_enq) and not any(
                self._can_grant_priority_locked(w.priority, cap, now=now_enq, enqueued_at=w.enqueued_at)
                for w in self._waiters
            ):
                self._record_grant_locked(sid, prio, start_tag, now_enq)
                return sid, start_tag, now_enq

            waiter = _FairSlotWaiter(
                start_tag=start_tag,
                seq=self._seq,
                sid=sid,
                priority=prio,
                enqueued_at=now_enq,
            )
            self._waiters.append(waiter)
            try:
                while True:
                    if self._closed:
                        raise RuntimeError("ModelBroker is shut down")
                    if cancel is not None and cancel.is_set():
                        raise RuntimeError("model broker call cancelled")
                    now_loop = time.monotonic()
                    cap = max(1, int(self._capacity_fn()))
                    best = self._pick_next_waiter_locked(cap, now_loop)
                    if best is waiter:
                        self._waiters.remove(waiter)
                        self._record_grant_locked(sid, prio, waiter.start_tag, now_loop)
                        if self._in_use < cap and self._waiters:
                            self._cond.notify_all()
                        return sid, waiter.start_tag, now_loop
                    if deadline is not None:
                        rem = deadline - now_loop
                        if rem <= 0.0:
                            assert eff_timeout is not None
                            raise _ComputeSlotWaitTimeoutError(
                                f"timed out after {eff_timeout:.2f}s waiting for fair {self.lane} compute slot "
                                f"(in_use={self._in_use}, capacity={cap}, priority={_gpu_priority_name(prio)})"
                            )
                        wait_slice = min(0.1, rem)
                    else:
                        wait_slice = 0.1
                    if prio >= _GPU_PRIORITY_BULK and self._in_use < cap:
                        if self._bulk_headroom_grace_seconds > 0.0:
                            grace_rem = (waiter.enqueued_at + self._bulk_headroom_grace_seconds) - now_loop
                            if grace_rem > 0.0:
                                wait_slice = min(wait_slice, max(0.005, grace_rem))
                        if (
                            self._fast_headroom_hold_seconds > 0.0
                            and self._last_high_prio_activity_at is not None
                        ):
                            hold_rem = (
                                self._last_high_prio_activity_at + self._fast_headroom_hold_seconds
                            ) - now_loop
                            if hold_rem > 0.0:
                                wait_slice = min(wait_slice, max(0.005, hold_rem))
                    self._cond.wait(timeout=wait_slice)
            except BaseException:
                with contextlib.suppress(ValueError):
                    self._waiters.remove(waiter)
                self._cond.notify_all()
                raise

    def release(
        self,
        sid: str,
        start_tag: float,
        acquired_at: float,
        *,
        extra_sessions: Sequence[str] = (),
        priority: str | int | None = None,
    ) -> None:
        now_rel = time.monotonic()
        dur = max(0.001, now_rel - float(acquired_at))
        with self._cond:
            lease_key = (str(sid), float(start_tag), float(acquired_at))
            dq = self._active_leases.get(lease_key)
            if dq:
                prio = dq.popleft()
                if not dq:
                    self._active_leases.pop(lease_key, None)
            else:
                prio = _parse_gpu_priority(priority)
            self._in_use = max(0, self._in_use - 1)
            self._in_use_by_prio[prio] = max(0, self._in_use_by_prio.get(prio, 0) - 1)
            if prio < _GPU_PRIORITY_BULK:
                self._last_high_prio_activity_at = now_rel
            all_sids = {str(sid)}
            for extra in extra_sessions:
                if extra:
                    all_sids.add(str(extra))
            share = max(0.001, dur / float(max(1, len(all_sids))))
            base_v = max(self._vclock_by_prio[prio], float(start_tag))
            for s in all_sids:
                prev = self._last_finish.get((prio, s), 0.0)
                s_base = max(base_v, prev)
                self._last_finish[(prio, s)] = s_base + share
            if self._in_use == 0 and not self._waiters:
                for p in self._vclock_by_prio:
                    self._vclock_by_prio[p] = 0.0
                self._last_finish.clear()
                self._consecutive_fast_grants = 0
            elif len(self._last_finish) > 256:
                active_wait_keys = {(w.priority, w.sid) for w in self._waiters}
                for old_k in [
                    k
                    for k, fin in self._last_finish.items()
                    if fin <= self._vclock_by_prio.get(k[0], 0.0) and k not in active_wait_keys
                ]:
                    self._last_finish.pop(old_k, None)
            self._cond.notify_all()

    def queue_snapshot(self) -> dict[str, Any]:
        with self._cond:
            cap = max(1, int(self._capacity_fn()))
            waiting_by_prio = {
                _gpu_priority_name(p): 0
                for p in (_GPU_PRIORITY_FAST, _GPU_PRIORITY_NORMAL, _GPU_PRIORITY_BULK)
            }
            for w in self._waiters:
                pname = _gpu_priority_name(w.priority)
                waiting_by_prio[pname] = waiting_by_prio.get(pname, 0) + 1
            now_snap = time.monotonic()
            return {
                "lane": self.lane,
                "capacity": cap,
                "in_use": self._in_use,
                "in_use_by_priority": {
                    _gpu_priority_name(p): int(c) for p, c in self._in_use_by_prio.items()
                },
                "waiting": len(self._waiters),
                "waiting_by_priority": waiting_by_prio,
                "bulk_headroom_reserved": bool(
                    cap >= 2
                    and self._bulk_headroom_slots > 0
                    and self._bulk_headroom_demanded_locked(now_snap)
                ),
            }

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class _BatchCancelView:
    """Cancel view that triggers only when EVERY live item in a coalesced batch is cancelled."""

    __slots__ = ("_cancels",)

    def __init__(self, cancels: Sequence[threading.Event | None]) -> None:
        self._cancels = tuple(cancels)

    def is_set(self) -> bool:
        if not self._cancels:
            return False
        return all(c is not None and c.is_set() for c in self._cancels)


class _PendingTsfmItem:
    __slots__ = (
        "cache_key",
        "cancel",
        "cancelled",
        "cov",
        "deadline",
        "device_used",
        "done",
        "eff_cache",
        "eff_device",
        "eff_params",
        "error",
        "f2p",
        "fut",
        "hist",
        "key_meta",
        "model_id",
        "requeue",
        "result_fc",
        "session_id",
        "single_lru_key",
        "spec",
    )

    def __init__(
        self,
        *,
        cache_key: str,
        single_lru_key: tuple[str, str],
        hist: np.ndarray,
        cov: np.ndarray | None,
        fut: np.ndarray | None,
        f2p: np.ndarray | None,
        spec: dict[str, Any],
        eff_params: dict[str, Any],
        key_meta: dict[str, Any],
        eff_cache: ModelCache,
        eff_device: str,
        model_id: str,
        session_id: str,
        deadline: float,
        cancel: threading.Event | None,
    ) -> None:
        self.cache_key = cache_key
        self.single_lru_key = single_lru_key
        self.hist = hist
        self.cov = cov
        self.fut = fut
        self.f2p = f2p
        self.spec = spec
        self.eff_params = eff_params
        self.key_meta = key_meta
        self.eff_cache = eff_cache
        self.eff_device = eff_device
        self.model_id = model_id
        self.session_id = session_id
        self.deadline = deadline
        self.cancel = cancel
        self.done = threading.Event()
        self.requeue = False
        self.cancelled = False
        self.result_fc: np.ndarray | None = None
        self.device_used = ""
        self.error: BaseException | None = None


class _PendingTsfmBatch:
    __slots__ = ("batch_key", "items", "sealed")

    def __init__(self, batch_key: tuple[Any, ...], items: list[_PendingTsfmItem]) -> None:
        self.batch_key = batch_key
        self.items = items
        self.sealed = False


def _pack_tsfm_variable_batch(
    hists: Sequence[np.ndarray],
    *,
    covs: Sequence[np.ndarray | None] | None = None,
    futs: Sequence[np.ndarray | None] | None = None,
    f2p: np.ndarray | None = None,
    valid_lengths: Sequence[int] | None = None,
) -> dict[str, np.ndarray]:
    """Pack variable-length single-origin TSFM inputs into one right-aligned batched worker payload."""

    n_items = len(hists)
    if n_items == 0:
        raise ValueError("cannot pack empty TSFM batch")
    if n_items == 1:
        h0 = np.ascontiguousarray(hists[0], dtype=np.float64)
        in_arr: dict[str, np.ndarray] = {"history": h0}
        if valid_lengths is not None and len(valid_lengths) == 1:
            v0 = max(1, min(int(h0.shape[0]), int(valid_lengths[0])))
            if v0 < int(h0.shape[0]):
                in_arr["valid_lengths"] = np.array([v0], dtype=np.int64)
        if covs is not None and covs[0] is not None:
            in_arr["covariates"] = np.ascontiguousarray(covs[0], dtype=np.float64)
        if futs is not None and futs[0] is not None:
            in_arr["future_covariates"] = np.ascontiguousarray(futs[0], dtype=np.float64)
            if f2p is not None:
                in_arr["future_to_past_col_map"] = np.asarray(f2p, dtype=np.int32)
        return in_arr

    n_cols = int(hists[0].shape[1])
    max_len = max(int(h.shape[0]) for h in hists)
    windows = np.full((n_items, max_len, n_cols), np.nan, dtype=np.float64)
    vlen_arr = np.empty(n_items, dtype=np.int64)
    for i, h in enumerate(hists):
        h_len = int(h.shape[0])
        if valid_lengths is not None and i < len(valid_lengths):
            vlen_arr[i] = max(1, min(h_len, int(valid_lengths[i])))
        else:
            vlen_arr[i] = max(1, h_len)
        windows[i, max_len - h_len :, :] = h
    packed: dict[str, np.ndarray] = {
        "batch_windows": windows,
        "valid_lengths": vlen_arr,
    }
    if covs is not None and any(c is not None for c in covs):
        cov_dim = next(int(c.shape[-1]) for c in covs if c is not None)
        cov_3d = np.full((n_items, max_len, cov_dim), np.nan, dtype=np.float64)
        for i, c in enumerate(covs):
            if c is None:
                continue
            c2 = np.asarray(c, dtype=np.float64)
            if c2.ndim == 3:
                c2 = c2[0]
            elif c2.ndim == 1:
                c2 = c2[:, None]
            clen = min(max_len, int(c2.shape[0]))
            cov_3d[i, max_len - clen :, :] = c2[-clen:, :]
        packed["covariates"] = cov_3d
    if futs is not None and all(f is not None for f in futs):
        fut_list = []
        for f in futs:
            assert f is not None
            fa = np.asarray(f, dtype=np.float64)
            if fa.ndim == 1:
                fa = fa[:, None]
            fut_list.append(fa)
        packed["future_covariates"] = np.ascontiguousarray(np.stack(fut_list, axis=0), dtype=np.float64)
        if f2p is not None:
            packed["future_to_past_col_map"] = np.asarray(f2p, dtype=np.int32)
    return packed


def _make_tsfm_batch_key(
    model_id: str,
    eff_device: str,
    spec: Mapping[str, Any],
    eff_params: Mapping[str, Any],
    hist: np.ndarray,
    cov: np.ndarray | None,
    fut: np.ndarray | None,
    f2p: np.ndarray | None,
) -> tuple[Any, ...]:
    """Build a strict compatibility key for coalescing concurrent single-origin TSFM misses."""

    spec_fields = _extract_tsfm_cache_spec_fields(spec)
    return (
        str(model_id),
        str(eff_device),
        tuple(str(t) for t in (spec.get("targets") or ())),
        tuple(int(h) for h in (spec.get("horizons") or (1,))),
        int(hist.shape[1]),
        (True, int(cov.shape[-1])) if cov is not None else (False, 0),
        (True, tuple(int(d) for d in fut.shape)) if fut is not None else (False, ()),
        tuple(int(v) for v in f2p.tolist()) if f2p is not None else None,
        json.dumps(eff_params, sort_keys=True, separators=(",", ":"), default=str),
        json.dumps(
            {**spec_fields, "season_steps": spec.get("season_steps")},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ),
    )


_FALLBACK_GPU_LOCK = threading.Lock()
_FALLBACK_CPU_MODEL_LOCK = threading.Lock()
_GLOBAL_BROKER_LOCK = threading.Lock()
_GLOBAL_BROKER: ModelBroker | None = None


def write_broker_auth_file(
    root: Path | str,
    *,
    url: str,
    token: str,
    filename: str = ".ecogym_broker_auth",
) -> Path:
    """Write session-private ``0600`` broker credentials outside ``work/`` (survives DSH env scrubbing).

    Uses key ``ECOGYM_MODEL_BROKER_API_TOKEN`` inside the JSON payload so ``export.py``'s ``REDACT`` regex
    automatically scrubs the secret even if an agent prints the file to stdout.
    """

    target = Path(root) / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            BROKER_TOKEN_ENV: str(token),
            BROKER_URL_ENV: str(url),
        },
        separators=(",", ":"),
    ) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(target), flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
    except BaseException:
        with contextlib.suppress(OSError):
            target.unlink()
        raise
    with contextlib.suppress(OSError):
        os.chmod(target, 0o600)
    return target


@contextlib.contextmanager
def _governor_slot(
    governor_attr: str,
    fallback_lock: threading.Lock,
    cancel: threading.Event | None = None,
    timeout: float | None = None,
):
    """Acquire the process-wide compute governor ``governor_attr`` if available, else ``fallback_lock``."""

    gov_fn = None
    try:
        from .. import governor as _gov_mod

        gov_fn = getattr(_gov_mod, governor_attr, None)
    except Exception:
        gov_fn = None

    if callable(gov_fn):
        gov = gov_fn()
        slot_kwargs: dict[str, Any] = {"cancel": cancel}
        if timeout is not None:
            try:
                sig = inspect.signature(gov.slot)
                if "timeout" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    slot_kwargs["timeout"] = max(0.05, float(timeout))
            except (TypeError, ValueError):
                pass
        cm = gov.slot(**slot_kwargs)
        try:
            cm.__enter__()
        except TimeoutError as exc:
            raise _ComputeSlotWaitTimeoutError(str(exc)) from None
        try:
            yield
        except BaseException:
            if not cm.__exit__(*sys.exc_info()):
                raise
        else:
            cm.__exit__(None, None, None)
        return

    deadline = (time.monotonic() + max(0.05, float(timeout))) if timeout is not None else None
    acquired = False
    while not acquired:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("model broker call cancelled")
        wait_slice = 0.1
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise _ComputeSlotWaitTimeoutError(
                    f"timed out waiting for compute slot lock ({governor_attr})"
                )
            wait_slice = min(0.1, rem)
        acquired = fallback_lock.acquire(timeout=wait_slice)
    try:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("model broker call cancelled")
        yield
    finally:
        fallback_lock.release()


def _gpu_slot(cancel: threading.Event | None = None, *, timeout: float | None = None):
    """Acquire the process-wide ``gpu_governor()`` if available, else a local fallback lock."""

    return _governor_slot("gpu_governor", _FALLBACK_GPU_LOCK, cancel=cancel, timeout=timeout)


def _cpu_model_slot(cancel: threading.Event | None = None, *, timeout: float | None = None):
    """Acquire the process-wide ``cpu_model_governor()`` for lightweight CPU model-tool work."""

    return _governor_slot("cpu_model_governor", _FALLBACK_CPU_MODEL_LOCK, cancel=cancel, timeout=timeout)


def _enter_slot(
    slot_fn: Callable[..., Any],
    *,
    cancel: threading.Event | None = None,
    timeout: float | None = None,
):
    """Invoke ``slot_fn`` passing ``timeout`` only when its signature accepts it (preserves test mocks)."""

    if timeout is not None:
        try:
            sig = inspect.signature(slot_fn)
            if "timeout" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return slot_fn(cancel=cancel, timeout=timeout)
        except (TypeError, ValueError):
            pass
    return slot_fn(cancel=cancel)


def _normalize_device_label(raw: Any) -> str:
    txt = str(raw or "").strip().lower()
    if txt.startswith("cuda") or txt == "gpu":
        return "cuda"
    if txt.startswith("mps"):
        return "mps"
    if txt == "cpu":
        return "cpu"
    return ""


def _extract_device_used(meta_obj: Mapping[str, Any] | None) -> str:
    if not isinstance(meta_obj, Mapping):
        return ""
    metrics_obj = meta_obj.get("metrics")
    candidates = [
        meta_obj.get("device_used"),
        meta_obj.get("device"),
        metrics_obj.get("device_used") if isinstance(metrics_obj, Mapping) else None,
        metrics_obj.get("device") if isinstance(metrics_obj, Mapping) else None,
    ]
    backend_str = str(meta_obj.get("backend") or "")
    if ":" in backend_str:
        candidates.append(backend_str.split(":")[-1])
    for raw in candidates:
        norm = _normalize_device_label(raw)
        if norm:
            return norm
    return ""


def _record_meta_device(meta_out: dict[str, Any] | None, device_used: str) -> None:
    if meta_out is None:
        return
    norm = _normalize_device_label(device_used)
    if norm:
        meta_out["device"] = norm
        meta_out["device_used"] = norm


def _classify_worker_lane(op: str, meta: Mapping[str, Any]) -> str:
    """Route lightweight CPU models/artifacts away from the heavy GPU worker lane."""

    if op in ("fit_tabular", "predict_tabular", "predict_tabular_batch"):
        mid = str(meta.get("model_id") or "")
        if mid in _CPU_ONLY_MODELS:
            return "cpu"
        return "gpu"
    if op in ("fit_sequence", "predict_sequence"):
        tid = str(meta.get("trainer_id") or "")
        return "cpu" if tid == "builtin_ridge_mlp" else "gpu"
    if op == "train_standalone":
        trainer = str(meta.get("trainer") or "")
        return "cpu" if trainer in _CPU_ONLY_MODELS else "gpu"
    if op in ("predict_artifact", "predict_artifact_batch"):
        wpath = str(meta.get("weights_path") or "")
        suffix = Path(wpath).suffix.lower() if wpath else ""
        manifest = meta.get("manifest") if isinstance(meta.get("manifest"), Mapping) else {}
        trainer = str(manifest.get("trainer") or "")
        cfg = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
        if suffix == ".onnx" and not bool(cfg.get("onnx_use_cuda", False)):
            return "cpu"
        if suffix in _CPU_ARTIFACT_SUFFIXES or trainer == "builtin_ridge_mlp":
            return "cpu"
        return "gpu"
    if op == "forecast_tsfm":
        return "gpu"
    return "cpu"


def _perturb_item(item: Any, delta: float = 1000.0) -> Any:
    if isinstance(item, dict):
        out = {}
        for k, v in item.items():
            if isinstance(v, np.ndarray):
                arr = v.astype(np.float64, copy=True)
                out[k] = np.where(np.isfinite(arr), arr + delta, arr)
            elif isinstance(v, dict):
                out[k] = {
                    ck: np.where(np.isfinite(cv), np.asarray(cv, dtype=np.float64) + delta, cv)
                    for ck, cv in v.items()
                }
            else:
                out[k] = v
        return out
    arr = np.asarray(item, dtype=np.float64).copy()
    return np.where(np.isfinite(arr), arr + delta, arr)


def verify_cross_batch_independence(
    items: Sequence[Any],
    run_chunk: Callable[[Sequence[Any], int], np.ndarray],
    requested_batch_size: int,
    *,
    tol: float = 1e-5,
) -> tuple[int, float]:
    """Adversarial 2-sample batch-perturbation check guaranteeing zero cross-origin coupling."""

    bs = max(1, int(requested_batch_size))
    if bs <= 1 or len(items) < 2:
        return 1, 0.0
    out_a = np.asarray(run_chunk([items[0], items[1]], 2), dtype=np.float64)
    out_b = np.asarray(run_chunk([items[0], _perturb_item(items[1])], 2), dtype=np.float64)
    if (
        out_a.shape[0] < 1
        or out_b.shape[0] < 1
        or out_a[0].shape != out_b[0].shape
        or not np.array_equal(np.isnan(out_a[0]), np.isnan(out_b[0]))
        or not np.array_equal(np.isfinite(out_a[0]), np.isfinite(out_b[0]))
    ):
        return 1, float("inf")
    diff = np.abs(out_a[0] - out_b[0])
    max_diff = float(np.nanmax(diff)) if np.any(np.isfinite(diff)) else float("inf")
    scale = max(1.0, float(np.nanmax(np.abs(out_a[0])))) if np.any(np.isfinite(out_a[0])) else 1.0
    if not math.isfinite(max_diff) or max_diff > tol * scale:
        return 1, max_diff
    return bs, max_diff


def _safe_ipc_file(ipc_dir: Path, filename: str) -> Path:
    clean = str(filename).strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        raise ValueError(f"invalid IPC filename {filename!r}")
    base = ipc_dir.resolve()
    raw_target = base / clean
    if raw_target.is_symlink():
        raise PermissionError(f"IPC file must not be a symlink: {filename!r}")
    target = raw_target.resolve()
    if target.parent != base:
        raise ValueError(f"IPC path escapes directory: {filename!r}")
    return target


def _validate_zip_bytes_safe(
    raw: bytes,
    *,
    max_uncompressed: int | None = None,
    max_entries: int | None = None,
) -> None:
    """Reject compressed zip-bomb or excessive-entry ``.npz`` payloads before calling ``np.load``."""

    eff_max_uncompressed = MAX_IPC_UNCOMPRESSED_BYTES if max_uncompressed is None else int(max_uncompressed)
    eff_max_entries = MAX_IPC_ZIP_ENTRIES if max_entries is None else int(max_entries)
    if len(raw) >= 2 and raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            infos = zf.infolist()
            if len(infos) > eff_max_entries:
                raise ValueError(f"IPC archive has too many entries ({len(infos)} > {eff_max_entries})")
            total_uncompressed = 0
            for info in infos:
                sz = max(0, int(info.file_size))
                total_uncompressed += sz
                if total_uncompressed > eff_max_uncompressed:
                    raise ValueError(
                        f"IPC archive uncompressed payload exceeds limit ({eff_max_uncompressed} bytes)"
                    )


def _load_untrusted_ipc_npz(path: Path, *, max_bytes: int | None = None) -> dict[str, np.ndarray]:
    """Safely open and load an untrusted IPC ``.npz`` using ``O_NOFOLLOW``, ``S_ISREG``, and size/zip bounds."""

    eff_max_bytes = MAX_IPC_NPZ_BYTES if max_bytes is None else int(max_bytes)
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), open_flags)
    except OSError as exc:
        if path.is_symlink():
            raise PermissionError(f"IPC path must not be a symlink: {path.name!r}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"IPC path must be a regular file: {path.name!r}")
        if st.st_size > eff_max_bytes:
            raise ValueError(f"IPC file {path.name!r} exceeds size limit ({st.st_size} > {eff_max_bytes} bytes)")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65536, eff_max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > eff_max_bytes:
                raise ValueError(f"IPC file {path.name!r} exceeds size limit ({eff_max_bytes} bytes)")
            chunks.append(chunk)
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
    raw = b"".join(chunks)
    _validate_zip_bytes_safe(raw)
    return _read_npz_source(io.BytesIO(raw))


def _read_npz_source(source: Path | io.BytesIO) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with np.load(source, allow_pickle=False) as loaded:
        for name in loaded.files:
            arr = loaded[name].copy()
            if arr.dtype == object:
                raise ValueError(f"object dtype array {name!r} is forbidden")
            out[name] = arr
    return out


def _validate_npz_arrays(arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    clean: dict[str, np.ndarray] = {}
    for name, value in arrays.items():
        arr = np.asarray(value)
        if arr.dtype == object:
            raise ValueError(f"object dtype array {name!r} is forbidden")
        clean[str(name)] = arr
    return clean


def _load_npz_safe(path: Path) -> dict[str, np.ndarray]:
    return _read_npz_source(path)


def _save_npz_safe(path: Path, arrays: Mapping[str, np.ndarray]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _validate_npz_arrays(arrays)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        with tmp.open("wb") as stream:
            np.savez(stream, **clean)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
    return path


def _encode_npz_b64(arrays: Mapping[str, np.ndarray]) -> str:
    buf = io.BytesIO()
    np.savez(buf, **_validate_npz_arrays(arrays))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_npz_b64(encoded: str) -> dict[str, np.ndarray]:
    raw = base64.b64decode(encoded.encode("ascii"))
    if len(raw) > MAX_IPC_NPZ_BYTES:
        raise ValueError(f"decoded IPC payload exceeds size limit ({len(raw)} > {MAX_IPC_NPZ_BYTES} bytes)")
    _validate_zip_bytes_safe(raw)
    return _read_npz_source(io.BytesIO(raw))


def _decode_inline_arrays(raw_map: Any) -> dict[str, np.ndarray]:
    """Decode small request arrays sent via JSON ``arrays_inline`` (zero disk I/O)."""

    if not isinstance(raw_map, Mapping):
        raise ValueError("arrays_inline must be a JSON object")
    out: dict[str, np.ndarray] = {}
    for name, item in raw_map.items():
        if not isinstance(item, Mapping) or "data" not in item:
            raise ValueError(f"invalid inline array entry for {name!r}")
        raw_dt = str(item.get("dtype") or "float64")
        try:
            dt = np.dtype(raw_dt)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unsupported inline array dtype {raw_dt!r} for {name!r}") from exc
        if (
            dt.kind == "O"
            or dt.hasobject
            or np.issubdtype(dt, np.complexfloating)
            or not (np.issubdtype(dt, np.number) or dt == np.bool_)
        ):
            raise ValueError(f"unsupported inline array dtype {dt} for {name!r}")
        arr = np.asarray(item["data"], dtype=dt)
        shape = item.get("shape")
        if shape is not None:
            if not isinstance(shape, (list, tuple)):
                raise ValueError(f"invalid inline array shape for {name!r}")
            arr = arr.reshape(tuple(int(d) for d in shape))
        out[str(name)] = arr
    return out


_INT64_MIN_F = -9223372036854775808.0
_INT64_MAX_BOUND_F = 9223372036854775808.0  # 2**63: strict upper bound for safe float -> int64 cast
_INT64_MAX_I = 9223372036854775807
_FLOAT_DATA_ARRAY_KEYS = frozenset({
    "X_test",
    "history_tail",
    "history",
    "values",
    "future",
    "future_covariates",
    "payload",
})


def _is_segment_id_key(key: str) -> bool:
    return key == "segment_id" or key.startswith("segment_id_")


_STEP_RE = re.compile(r"^\s*([0-9]+)\s*([a-zA-Z]+)\s*$")
_STEP_UNITS: dict[str, int] = {
    "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
    "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
    "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
    "d": 86400, "day": 86400, "days": 86400,
    "w": 604800, "wk": 604800, "wks": 604800, "week": 604800, "weeks": 604800,
}


def _parse_step_seconds(step: Any) -> int:
    m = _STEP_RE.match(str(step or "").strip())
    if m:
        n_val = int(m.group(1))
        u_val = _STEP_UNITS.get(m.group(2).lower())
        if n_val > 0 and u_val:
            return n_val * u_val
    return 3600


def _extract_dataframe_time_coords(obj: Any, spec: Mapping[str, Any] | None = None) -> np.ndarray | None:
    if obj is None or not (hasattr(obj, "columns") and hasattr(obj, "to_numpy")):
        return None
    idx = getattr(obj, "index", None)
    if idx is None:
        return None
    dtype = getattr(idx, "dtype", None)
    is_dt = (
        (isinstance(dtype, np.dtype) and np.issubdtype(dtype, np.datetime64))
        or (getattr(dtype, "kind", None) == "M")
        or ("datetime64" in str(dtype or ""))
    )
    dt_s: np.ndarray | None = None
    if is_dt:
        if getattr(idx, "tz", None) is not None and hasattr(idx, "tz_convert"):
            idx = idx.tz_convert("UTC").tz_localize(None)
        if hasattr(idx, "to_numpy"):
            dt_s = np.asarray(idx.to_numpy(dtype="datetime64[s]"), dtype=np.int64).reshape(-1)
        elif hasattr(idx, "asi8"):
            dt_s = (np.asarray(idx.asi8, dtype=np.int64) // 1_000_000_000).reshape(-1)
    elif dtype is None and hasattr(idx, "asi8"):
        dt_s = (np.asarray(idx.asi8, dtype=np.int64) // 1_000_000_000).reshape(-1)
    if dt_s is None:
        return None
    epoch_s = int(np.datetime64("1899-12-30T00:00", "s").astype(np.int64))
    step_s = _parse_step_seconds(spec.get("step") if isinstance(spec, Mapping) else "1h")
    return ((dt_s - epoch_s) // step_s).astype(np.int64)


def _is_int_meta_key(key: str) -> bool:
    return key in ("time", "history_len", "_ecogym_inferred_time") or key.startswith(("time_", "history_len_"))


def _coerce_int_meta_array(raw: Any) -> np.ndarray:
    """Preserve or coerce integer metadata arrays (``time``, ``history_len``, etc.) as ``int64``."""

    if isinstance(raw, np.ndarray):
        arr = raw
    elif hasattr(raw, "to_numpy"):
        try:
            arr = np.asarray(raw.to_numpy())
        except Exception:
            arr = np.asarray(raw)
    else:
        arr = np.asarray(raw)

    if arr.size == 0:
        return arr.astype(np.int64, copy=False)
    if np.issubdtype(arr.dtype, np.integer):
        if arr.dtype == np.uint64:
            return arr.astype(np.int64) if int(np.max(arr)) <= _INT64_MAX_I else arr
        return arr.astype(np.int64, copy=False)
    if arr.dtype == np.bool_:
        return arr.astype(np.int64)
    if np.issubdtype(arr.dtype, np.floating):
        ok = (
            np.isfinite(arr)
            & (arr == np.trunc(arr))
            & (arr >= _INT64_MIN_F)
            & (arr < _INT64_MAX_BOUND_F)
        )
        if bool(np.all(ok)):
            return arr.astype(np.int64)
        return arr.astype(np.float64, copy=False)
    try:
        return np.asarray(arr, dtype=np.int64)
    except (TypeError, ValueError, OverflowError):
        return np.asarray(arr, dtype=np.float64)


def _coerce_artifact_array(key: str, raw: Any, *, preserve_int: bool = False) -> np.ndarray:
    if _is_int_meta_key(key):
        return _coerce_int_meta_array(raw)
    if preserve_int and key not in _FLOAT_DATA_ARRAY_KEYS:
        if isinstance(raw, np.ndarray):
            arr = raw
        elif hasattr(raw, "to_numpy"):
            try:
                arr = np.asarray(raw.to_numpy())
            except Exception:
                arr = np.asarray(raw)
        else:
            arr = np.asarray(raw)
        if np.issubdtype(arr.dtype, np.integer):
            if arr.dtype == np.uint64:
                return arr.astype(np.int64) if (arr.size == 0 or int(np.max(arr)) <= _INT64_MAX_I) else arr
            return arr.astype(np.int64, copy=False)
        if arr.dtype == np.bool_:
            return arr
    return np.asarray(raw, dtype=np.float64)


def _coerce_segment_id_array(raw: Any) -> np.ndarray:
    """Coerce a 1D ``segment_id`` sequence/array to ``int64``, mapping non-finite/None values to ``-1``."""

    if isinstance(raw, np.ndarray):
        arr = raw
    elif hasattr(raw, "to_numpy"):
        try:
            arr = np.asarray(raw.to_numpy())
        except Exception:
            arr = np.asarray(raw)
    else:
        arr = np.asarray(raw)

    flat = arr.reshape(-1)
    if flat.size == 0:
        return np.zeros(0, dtype=np.int64)
    if np.issubdtype(flat.dtype, np.integer) or flat.dtype == np.bool_:
        return flat.astype(np.int64, copy=False)
    if np.issubdtype(flat.dtype, np.floating):
        ok = np.isfinite(flat) & (flat >= _INT64_MIN_F) & (flat < _INT64_MAX_BOUND_F)
        return np.where(ok, flat, -1.0).astype(np.int64)
    out = np.empty(flat.shape[0], dtype=np.int64)
    for idx, val in enumerate(flat.tolist()):
        if val is None or type(val).__name__ == "NAType":
            out[idx] = -1
        elif isinstance(val, (bool, np.bool_, int, np.integer)):
            out[idx] = int(val)
        else:
            fval = float(val)
            out[idx] = int(fval) if (math.isfinite(fval) and _INT64_MIN_F <= fval < _INT64_MAX_BOUND_F) else -1
    return out


def _normalize_spec_for_cache(spec: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Normalize arbitrary ``spec`` metadata to deterministic JSON-safe data for cache key hashing."""

    if not spec:
        return None
    try:
        normalized = jsonable(dict(spec))
        return normalized if isinstance(normalized, dict) else {"value": normalized}
    except TypeError:
        def _coerce(obj: Any) -> Any:
            try:
                return jsonable(obj)
            except TypeError:
                if isinstance(obj, Mapping):
                    return {str(k): _coerce(v) for k, v in obj.items()}
                if isinstance(obj, (list, tuple)):
                    return [_coerce(v) for v in obj]
                if isinstance(obj, (set, frozenset)):
                    items = [_coerce(v) for v in obj]
                    return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, allow_nan=False))
                return repr(obj)

        return _coerce(dict(spec))


def _extract_tabular_batch_requests(
    payload: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
) -> list[tuple[str, np.ndarray]]:
    """Parse ``predict_tabular_batch`` ``handles`` + ``X_0..X_{k-1}`` arrays."""

    raw_handles = payload.get("handles")
    if not isinstance(raw_handles, list):
        raise ValueError("predict_tabular_batch payload requires a 'handles' list")
    reqs: list[tuple[str, np.ndarray]] = []
    for idx, raw_h in enumerate(raw_handles):
        key = f"X_{idx}"
        if key not in arrays:
            raise ValueError(f"predict_tabular_batch missing input array {key!r}")
        reqs.append((str(raw_h), arrays[key]))
    return reqs


def _json_safe_inline_value(arr: np.ndarray) -> tuple[bool, Any]:
    """Convert a small numeric array to a JSON-compliant value (``allow_nan=False``), or ``(False, None)``."""

    if arr.dtype == object or arr.nbytes >= INLINE_IPC_MAX_BYTES:
        return False, None
    if np.issubdtype(arr.dtype, np.complexfloating):
        return False, None
    if np.issubdtype(arr.dtype, np.floating):
        if np.isinf(arr).any():
            return False, None
        if np.isnan(arr).any():
            def _clean(obj: Any) -> Any:
                if isinstance(obj, list):
                    return [_clean(x) for x in obj]
                if isinstance(obj, float) and math.isnan(obj):
                    return None
                return obj

            return True, _clean(arr.tolist())
    return True, arr.tolist()


def _serialize_judge_prediction(
    arr: np.ndarray,
    ipc_path: Path,
    *,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a prediction array inline in JSON when ``nbytes < 64 KB``, else write ``result_ipc`` ``.npz``."""

    a = np.asarray(arr)
    base = dict(extra or {})
    ok, inline_val = _json_safe_inline_value(a)
    if ok:
        return {
            **base,
            "predictions_inline": inline_val,
            "shape": list(a.shape),
            "dtype": str(a.dtype),
        }
    resp_name = f"resp_{uuid.uuid4().hex[:12]}.npz"
    _save_npz_safe(ipc_path / resp_name, {"predictions": a})
    return {**base, "result_ipc": resp_name}


def _serialize_judge_prediction_batch(
    preds: Sequence[np.ndarray],
    ipc_path: Path,
) -> dict[str, Any]:
    """Serialize a batch of prediction arrays inline when total bytes ``< 64 KB``, else one ``result_ipc`` ``.npz``."""

    arrs = [np.asarray(p) for p in preds]
    if not arrs:
        return {"count": 0, "predictions_inline_batch": []}
    total_bytes = sum(int(a.nbytes) for a in arrs)
    if total_bytes < INLINE_IPC_MAX_BYTES:
        inline_items: list[dict[str, Any]] = []
        all_ok = True
        for a in arrs:
            ok, inline_val = _json_safe_inline_value(a)
            if not ok:
                all_ok = False
                break
            inline_items.append({
                "data": inline_val,
                "shape": list(a.shape),
                "dtype": str(a.dtype),
            })
        if all_ok:
            return {"count": len(arrs), "predictions_inline_batch": inline_items}
    resp_name = f"resp_{uuid.uuid4().hex[:12]}.npz"
    _save_npz_safe(ipc_path / resp_name, {f"pred_{i}": a for i, a in enumerate(arrs)})
    return {"count": len(arrs), "result_ipc": resp_name}


def _canonical_mask_future_columns(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        cleaned = raw.strip()
        return (cleaned,) if cleaned else ()
    if isinstance(raw, (Sequence, set, frozenset)):
        vals = sorted({str(c).strip() for c in raw if str(c).strip()})
        return tuple(vals)
    return ()


def _canonical_control_mask(raw: Any) -> dict[str, list[str]]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, list[str]] = {}
    for k in sorted(raw, key=str):
        t_name = str(k or "").strip()
        if not t_name:
            continue
        v = raw[k]
        if v is None:
            out[t_name] = []
        elif isinstance(v, str):
            c = v.strip()
            out[t_name] = [c] if c else []
        elif isinstance(v, (Sequence, set, frozenset)):
            out[t_name] = sorted({str(c).strip() for c in v if str(c).strip()})
    return out


def _origin_fingerprint(
    hist_tail: np.ndarray,
    fut_2d: np.ndarray | None,
    seg_tail: np.ndarray | None,
    time_tail: np.ndarray | None = None,
) -> bytes:
    """Deterministic 16-byte blake2b fingerprint of an origin's causal suffix, future, segment_id, and optional time."""

    h = hashlib.blake2b(digest_size=16)
    arr_h = np.ascontiguousarray(hist_tail, dtype=np.float64)
    if np.isnan(arr_h).any():
        arr_h = arr_h.copy()
        arr_h[np.isnan(arr_h)] = np.nan
    h.update(b"H")
    h.update(str(arr_h.shape).encode("ascii"))
    h.update(arr_h.tobytes())
    if fut_2d is not None:
        arr_f = np.ascontiguousarray(fut_2d, dtype=np.float64)
        if arr_f.ndim == 1:
            arr_f = arr_f[:, None]
        if np.isnan(arr_f).any():
            arr_f = arr_f.copy()
            arr_f[np.isnan(arr_f)] = np.nan
        h.update(b"F")
        h.update(str(arr_f.shape).encode("ascii"))
        h.update(arr_f.tobytes())
    else:
        h.update(b"F0")
    if seg_tail is not None:
        arr_s = np.ascontiguousarray(seg_tail, dtype=np.int64).reshape(-1)
        h.update(b"S")
        h.update(str(arr_s.shape).encode("ascii"))
        h.update(arr_s.tobytes())
    else:
        h.update(b"S0")
    if time_tail is not None:
        arr_t = np.ascontiguousarray(time_tail, dtype=np.int64).reshape(-1)
        h.update(b"T")
        h.update(str(arr_t.shape).encode("ascii"))
        h.update(arr_t.tobytes())
    return h.digest()


def _tsfm_history_fp(arr: np.ndarray, context_length: int) -> str:
    """Lightweight 16-byte blake2b hex digest of the effective TSFM causal history tail."""

    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    eff_ctx = max(1, int(context_length))
    if mat.shape[0] > eff_ctx:
        mat = mat[-eff_ctx:]
    mat = np.ascontiguousarray(mat, dtype=np.float64)
    if np.isnan(mat).any():
        mat = mat.copy()
        mat[np.isnan(mat)] = np.nan
    h = hashlib.blake2b(digest_size=16)
    h.update(b"TSFMH")
    h.update(str(mat.shape).encode("ascii"))
    h.update(mat.tobytes())
    return h.hexdigest()


def _tsfm_origin_fingerprint(
    hist_tail: np.ndarray,
    fut_2d: np.ndarray | None,
    seg_tail: np.ndarray | None = None,
) -> bytes:
    """Collision-resistant 16-byte blake2b per-origin TSFM fingerprint (matches client_shim)."""

    h = hashlib.blake2b(digest_size=16)
    arr_h = np.ascontiguousarray(hist_tail, dtype=np.float64)
    if arr_h.ndim == 1:
        arr_h = arr_h[:, None]
    if np.isnan(arr_h).any():
        arr_h = arr_h.copy()
        arr_h[np.isnan(arr_h)] = np.nan
    h.update(b"TSFMH")
    h.update(str(arr_h.shape).encode("ascii"))
    h.update(arr_h.tobytes())
    if fut_2d is not None:
        arr_f = np.ascontiguousarray(fut_2d, dtype=np.float64)
        if arr_f.ndim == 1:
            arr_f = arr_f[:, None]
        if np.isnan(arr_f).any():
            arr_f = arr_f.copy()
            arr_f[np.isnan(arr_f)] = np.nan
        h.update(b"TSFMF")
        h.update(str(arr_f.shape).encode("ascii"))
        h.update(arr_f.tobytes())
    else:
        h.update(b"TSFMF0")
    if seg_tail is not None:
        arr_s = np.ascontiguousarray(seg_tail, dtype=np.int64).reshape(-1)
        h.update(b"TSFMS")
        h.update(str(arr_s.shape).encode("ascii"))
        h.update(arr_s.tobytes())
    else:
        h.update(b"TSFMS0")
    return h.digest()


_STAGE_MATRIX_CACHE_MAX = 32
_STAGE_DENSE_QUERY_CACHE_MAX = 16
_TSFM_SINGLE_PRED_LRU_MAX = 256
_TSFM_STAGE_CACHE_MAX_BYTES = 32 * 1024 * 1024
_TSFM_STAGE_CACHE_MIN_ORIGINS = 16


def _select_dense_forecast_tensor(
    dense_fc: np.ndarray,
    spec: Mapping[str, Any],
    *,
    trained_targets: Sequence[str] | None = None,
    trained_horizons: Sequence[int] | None = None,
) -> tuple[np.ndarray, list[str], list[int]]:
    """Slice ``(N, T_tr, H_tr)`` dense forecasts to match ``spec['targets']`` & ``spec['horizons']``."""

    arr = np.asarray(dense_fc, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    targets = [str(t) for t in (spec.get("targets") or ())]
    horizons = [int(h) for h in (spec.get("horizons") or ())]
    tr_t = [str(t) for t in (trained_targets or ())]
    tr_h = [int(h) for h in (trained_horizons or ())]

    if horizons and tr_h:
        h_map = {h: idx for idx, h in enumerate(tr_h)}
        if all(h in h_map for h in horizons):
            arr = arr[:, :, [h_map[h] for h in horizons]]
            out_h = horizons
        elif len(tr_h) == arr.shape[2]:
            missing = [h for h in horizons if h not in h_map]
            raise ValueError(
                f"requested horizon(s) {missing} are not present in trained horizons {tr_h}"
            )
        else:
            out_h = horizons[: arr.shape[2]]
    else:
        out_h = tr_h[: arr.shape[2]] if tr_h else list(range(1, arr.shape[2] + 1))

    if targets and tr_t:
        t_map = {t: idx for idx, t in enumerate(tr_t)}
        if all(t in t_map for t in targets):
            arr = arr[:, [t_map[t] for t in targets], :]
            out_t = targets
        else:
            out_t = targets[: arr.shape[1]]
    elif targets:
        out_t = targets[: arr.shape[1]]
    elif tr_t:
        out_t = tr_t[: arr.shape[1]]
    else:
        out_t = [f"target_{i}" for i in range(arr.shape[1])]

    return np.ascontiguousarray(arr[:, : len(out_t), : len(out_h)], dtype=np.float64), out_t, out_h


def _forecasts_matrix_to_dict(
    mat: np.ndarray,
    spec: Mapping[str, Any],
    *,
    trained_targets: Sequence[str] | None = None,
    trained_horizons: Sequence[int] | None = None,
) -> dict[str, list[float]]:
    targets = list(spec.get("targets") or [])
    horizons = [int(h) for h in (spec.get("horizons") or [])]
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if horizons and trained_horizons:
        h_map = {int(h): idx for idx, h in enumerate(trained_horizons)}
        if all(h in h_map for h in horizons):
            arr = arr[:, [h_map[h] for h in horizons]]
        elif len(trained_horizons) == arr.shape[1]:
            missing = [h for h in horizons if h not in h_map]
            raise ValueError(
                f"requested horizon(s) {missing} are not present in trained horizons {list(trained_horizons)}"
            )
    if targets and trained_targets:
        t_map = {str(t): idx for idx, t in enumerate(trained_targets)}
        if all(t in t_map for t in targets):
            arr = arr[[t_map[t] for t in targets], :]
    n_targets = len(targets) if targets else arr.shape[0]
    n_horizons = len(horizons) if horizons else arr.shape[1]
    result: dict[str, list[float]] = {}
    for ti in range(n_targets):
        tname = targets[ti] if ti < len(targets) else f"target_{ti}"
        row = arr[ti, :n_horizons] if ti < arr.shape[0] else np.full(n_horizons, np.nan)
        result[tname] = [float(v) if math.isfinite(float(v)) else float("nan") for v in row]
    return result


def _column_alignment(
    columns: Sequence[str] | None,
    spec: Mapping[str, Any],
    n_cols: int,
) -> tuple[list[str], list[int] | None]:
    """Return ``(aligned_column_names, orig_to_aligned_index)`` matching ``_align_target_columns``."""

    if not columns:
        return [], None
    col_list = [str(c) for c in columns]
    if len(col_list) != n_cols:
        return col_list, None
    targets = [str(t) for t in (spec.get("targets") or [])]
    if not targets:
        return col_list, None
    col_idx = {c: i for i, c in enumerate(col_list)}
    if not all(t in col_idx for t in targets):
        return col_list, None
    target_indices = [col_idx[t] for t in targets]
    if target_indices == list(range(len(targets))):
        return col_list, None
    target_set = set(target_indices)
    order = target_indices + [i for i in range(len(col_list)) if i not in target_set]
    aligned = [col_list[i] for i in order]
    inv = [0] * len(order)
    for new_i, old_i in enumerate(order):
        inv[old_i] = new_i
    return aligned, inv


def _resolve_future_to_past_col_map(
    *,
    n_future_cols: int,
    n_past_cols: int,
    columns: Sequence[str] | None,
    future_columns: Sequence[str] = (),
    future_to_past_col_map: Sequence[int] | None = None,
    spec: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Resolve each future covariate channel to its aligned past column index (or ``-1`` if unpaired)."""

    aligned_names, orig_to_aligned = _column_alignment(columns, spec or {}, n_past_cols)
    if future_to_past_col_map is not None:
        raw = [int(v) for v in future_to_past_col_map]
        if len(raw) != n_future_cols:
            raise ValueError(
                f"future_to_past_col_map length {len(raw)} does not match future covariate channels {n_future_cols}"
            )
        mapped: list[int] = []
        for idx in raw:
            if idx < 0:
                mapped.append(-1)
            elif orig_to_aligned is not None and idx < len(orig_to_aligned):
                mapped.append(orig_to_aligned[idx])
            elif idx < n_past_cols:
                mapped.append(idx)
            else:
                mapped.append(-1)
        return np.asarray(mapped, dtype=np.int32)
    if future_columns and aligned_names:
        if len(future_columns) != n_future_cols:
            raise ValueError(
                f"future_columns length {len(future_columns)} does not match future covariate channels {n_future_cols}"
            )
        pairings_raw = (spec or {}).get("future_pairings") if isinstance(spec, Mapping) else None
        pairings = {str(k): str(v) for k, v in pairings_raw.items()} if isinstance(pairings_raw, Mapping) else {}
        name_to_idx = {name: i for i, name in enumerate(aligned_names)}
        return np.asarray(
            [name_to_idx.get(pairings.get(str(fc), str(fc)), -1) for fc in future_columns],
            dtype=np.int32,
        )
    return np.full(n_future_cols, -1, dtype=np.int32)


def _live_future_channel_indices(
    fit_aligned: np.ndarray,
    col_map: np.ndarray,
    *,
    min_coverage: float = 0.20,
    future_columns: Sequence[str] = (),
    spec: Mapping[str, Any] | None = None,
) -> list[int]:
    """Filter paired future channels using strictly fit-only coverage (>= ``min_coverage``) and variance.

    Declared ``action`` role channels are exempted from fit-only low-coverage/zero-variance dropping so
    counterfactual control interventions on constant-baseline actions are never silently stripped.
    """

    n_fit_rows = fit_aligned.shape[0]
    n_past_cols = fit_aligned.shape[1] if fit_aligned.ndim == 2 else 1
    fut_roles = _tabular_features.task_future_roles(spec) if isinstance(spec, Mapping) else {}
    col_roles = _tabular_features.task_column_roles(spec) if isinstance(spec, Mapping) else {}
    keep: list[int] = []
    for ci in range(col_map.size):
        fname = str(future_columns[ci]) if ci < len(future_columns) else ""
        is_action = bool(
            fname
            and (
                _tabular_features.canonical_role_bucket(fut_roles.get(fname)) == "action"
                or _tabular_features.canonical_role_bucket(col_roles.get(fname)) == "action"
            )
        )
        if is_action:
            keep.append(ci)
            continue
        p_idx = int(col_map[ci])
        if n_fit_rows > 0 and 0 <= p_idx < n_past_cols:
            col_fit = fit_aligned[:, p_idx]
            fin = col_fit[np.isfinite(col_fit)]
            cov = float(fin.size) / float(n_fit_rows)
            std = float(np.std(fin)) if fin.size > 0 else 0.0
            if cov < min_coverage or not math.isfinite(std) or std <= 1e-8:
                continue
        keep.append(ci)
    return keep


def _align_target_columns(
    values: np.ndarray,
    columns: Sequence[str] | None,
    spec: Mapping[str, Any],
) -> np.ndarray:
    """Ensure ``spec['targets']`` occupy leading columns ``0..n_targets-1`` when ``columns`` is provided."""

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or not columns:
        return arr
    targets = [str(t) for t in (spec.get("targets") or [])]
    if not targets:
        return arr
    col_list = [str(c) for c in columns]
    if len(col_list) != arr.shape[1]:
        return arr
    col_idx = {c: i for i, c in enumerate(col_list)}
    if not all(t in col_idx for t in targets):
        return arr
    target_indices = [col_idx[t] for t in targets]
    if target_indices == list(range(len(targets))):
        return arr
    target_set = set(target_indices)
    order = target_indices + [i for i in range(len(col_list)) if i not in target_set]
    return np.ascontiguousarray(arr[:, order], dtype=np.float64)


def _extract_spec_column_names(spec: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(spec, Mapping):
        return []
    raw_cols = spec.get("columns")
    if not isinstance(raw_cols, (list, tuple)):
        return []
    out: list[str] = []
    for item in raw_cols:
        if isinstance(item, Mapping) and item.get("name"):
            out.append(str(item["name"]))
        elif isinstance(item, str) and item:
            out.append(item)
    return out


def _align_columns_to_order(
    values: np.ndarray,
    columns: Sequence[str],
    target_order: Sequence[str],
) -> np.ndarray:
    """Reorder a 2D array from ``columns`` order to ``target_order`` when they are a 1-to-1 permutation."""

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or len(columns) != arr.shape[1] or len(columns) != len(target_order):
        return arr
    col_list = [str(c) for c in columns]
    tgt_list = [str(c) for c in target_order]
    if col_list == tgt_list:
        return arr
    col_idx = {c: i for i, c in enumerate(col_list)}
    if len(col_idx) != len(col_list) or not all(c in col_idx for c in tgt_list):
        return arr
    order = [col_idx[c] for c in tgt_list]
    return np.ascontiguousarray(arr[:, order], dtype=np.float64)


def _json_safe_forecasts(fc: Mapping[str, Sequence[float]]) -> dict[str, list[float | None]]:
    out: dict[str, list[float | None]] = {}
    for k, vals in fc.items():
        out[str(k)] = [float(v) if (v is not None and math.isfinite(float(v))) else None for v in vals]
    return out


def _extract_tsfm_cache_spec_fields(spec: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract role/seasonality/coverage spec metadata that alters TSFM conditioning or filtering."""

    if not isinstance(spec, Mapping):
        return {}
    out: dict[str, Any] = {}
    if "season_steps" in spec and spec.get("season_steps") is not None:
        out["season_steps"] = jsonable(spec.get("season_steps"))
    if "min_coverage" in spec and spec.get("min_coverage") is not None:
        out["min_coverage"] = jsonable(spec.get("min_coverage"))
    col_roles = _tabular_features.task_column_roles(spec)
    if col_roles:
        out["column_roles"] = [[k, col_roles[k]] for k in sorted(col_roles)]
    fut_roles = _tabular_features.task_future_roles(spec)
    if fut_roles:
        out["future_roles"] = [[k, fut_roles[k]] for k in sorted(fut_roles)]
    pairings = spec.get("future_pairings")
    if isinstance(pairings, Mapping) and pairings:
        out["future_pairings"] = jsonable({str(k): str(v) for k, v in sorted(pairings.items())})
    target_pairings = spec.get("target_covariate_pairings")
    if isinstance(target_pairings, Mapping) and target_pairings:
        out["target_covariate_pairings"] = jsonable(
            {str(k): str(v) for k, v in sorted(target_pairings.items())}
        )
    return out


def _fit_tsfm_stats(
    fit_values: np.ndarray,
    n_targets: int,
    *,
    columns: Sequence[str] | None = None,
    spec: Mapping[str, Any] | None = None,
    fit_segment_id: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly fit-only medians, means/stds, raw mins, wide spike-guard bounds, and live-exog mask."""

    arr = np.asarray(fit_values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_rows, n_cols = arr.shape
    fit_medians = np.zeros(n_cols, dtype=np.float64)
    fit_means = np.zeros(n_cols, dtype=np.float64)
    fit_stds = np.ones(n_cols, dtype=np.float64)
    fit_min = np.full(n_cols, np.nan, dtype=np.float64)
    fit_lo = np.full(n_cols, -np.inf, dtype=np.float64)
    fit_hi = np.full(n_cols, np.inf, dtype=np.float64)
    live_mask = np.ones(n_cols, dtype=np.int8)

    fit_seg_arr: np.ndarray | None = None
    if fit_segment_id is not None:
        seg_tmp = _coerce_segment_id_array(fit_segment_id)
        if seg_tmp.shape[0] == n_rows:
            fit_seg_arr = seg_tmp

    aligned_names, _ = _column_alignment(columns, spec or {}, n_cols) if columns else ([], None)
    col_roles = _tabular_features.task_column_roles(spec) if isinstance(spec, Mapping) else {}
    fut_roles = _tabular_features.task_future_roles(spec) if isinstance(spec, Mapping) else {}
    action_indices: set[int] = set()
    for ci, cname in enumerate(aligned_names):
        if (
            _tabular_features.canonical_role_bucket(col_roles.get(cname)) == "action"
            or _tabular_features.canonical_role_bucket(fut_roles.get(cname)) == "action"
        ):
            action_indices.add(ci)

    for ci in range(n_cols):
        col = arr[:, ci]
        fin_mask = np.isfinite(col)
        fin = col[fin_mask]
        is_action = ci in action_indices
        if fin.size == 0:
            fit_medians[ci] = 0.0
            fit_means[ci] = 0.0
            fit_stds[ci] = 1.0
            fit_min[ci] = np.nan
            if ci >= n_targets and not is_action:
                live_mask[ci] = 0
            continue
        fit_medians[ci] = float(np.median(fin))
        fit_min[ci] = float(np.min(fin))
        if fin.size >= 20:
            p01, q25, q75, p99 = np.quantile(fin, [0.01, 0.25, 0.75, 0.99])
            iqr = max(float(q75 - q25), 0.0)
            span = max(float(p99 - p01), 0.0)
            trimmed = fin[(fin >= p01) & (fin <= p99)]
            robust_std = float(np.std(trimmed)) if trimmed.size >= 2 else 0.0
            if iqr > 1e-8:
                margin = max(3.0 * iqr, 2.0 * span)
            elif span > 1e-8:
                margin = max(2.0 * span, 6.0 * robust_std)
            else:
                # >98% constant-majority (e.g., rare binary {0, 1} or sparse step action):
                # preserve {0, 1} via floor 1.0, and include obs_span only when >=2 points lie
                # outside [p01, p99] so a single isolated 1e6 glitch in fit cannot explode bounds.
                n_out = int(np.count_nonzero((fin < p01) | (fin > p99)))
                obs_span = max(float(np.max(fin) - np.min(fin)), 0.0) if n_out >= 2 else 0.0
                margin = max(2.0 * obs_span, 6.0 * robust_std, 1.0)
            lo = float(p01 - margin)
            hi = float(p99 + margin)
            if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                fit_lo[ci] = lo
                fit_hi[ci] = hi
        guarded = (
            np.clip(fin, fit_lo[ci], fit_hi[ci])
            if (math.isfinite(float(fit_lo[ci])) and math.isfinite(float(fit_hi[ci])))
            else fin
        )
        g_mean = float(np.mean(guarded))
        g_std = float(np.std(guarded))
        fit_means[ci] = g_mean if math.isfinite(g_mean) else fit_medians[ci]
        fit_stds[ci] = g_std if (math.isfinite(g_std) and g_std > 1e-8) else 1.0

        if ci >= n_targets and not is_action:
            cov = float(fin.size) / float(max(1, n_rows))
            std = float(np.std(fin))
            if cov < 0.05 or not math.isfinite(std) or std <= 1e-8:
                live_mask[ci] = 0
                continue
            # Domain-agnostic degenerate monotonic clock/counter & within-segment sawtooth filter.
            if fin.size >= 10:
                idx_fin = np.flatnonzero(fin_mask).astype(np.float64)
                idx_std = float(np.std(idx_fin))
                corr = 0.0
                if idx_std > 1e-12:
                    c_val = float(np.mean((idx_fin - np.mean(idx_fin)) * (fin - np.mean(fin))) / (idx_std * std))
                    if math.isfinite(c_val):
                        corr = c_val
                diffs = np.diff(fin)
                nz = diffs[np.abs(diffs) > 1e-12]
                dir_frac = float(max(np.mean(nz > 0.0), np.mean(nz < 0.0))) if nz.size >= 5 else 0.0
                if abs(corr) >= 0.999 or (nz.size >= 10 and dir_frac >= 0.98 and abs(corr) >= 0.85):
                    live_mask[ci] = 0
                    continue
                # Segment-barrier-aware sawtooth cumulative counter detector:
                # only counts drops across adjacent consecutive in-segment finite steps so inter-well
                # resets across NaN barriers or segment boundaries are never misclassified as counters.
                adj_valid = fin_mask[:-1] & fin_mask[1:]
                if fit_seg_arr is not None:
                    adj_valid = adj_valid & (fit_seg_arr[:-1] == fit_seg_arr[1:])
                raw_step_diffs = col[1:] - col[:-1]
                adj_diffs = raw_step_diffs[adj_valid]
                adj_nz = adj_diffs[np.abs(adj_diffs) > 1e-12]
                if adj_nz.size >= 15:
                    min_v = float(np.min(fin))
                    max_v = float(np.max(fin))
                    rng_v = max(max_v - min_v, 1e-12)
                    pos_nz = adj_nz[adj_nz > 0.0]
                    neg_nz = adj_nz[adj_nz < 0.0]
                    pos_frac = float(pos_nz.size) / float(adj_nz.size)
                    if (
                        min_v >= -1e-6
                        and min_v <= 0.05 * rng_v
                        and pos_frac >= 0.82
                        and neg_nz.size >= 5
                        and pos_nz.size >= 10
                    ):
                        neg_step_idx = np.flatnonzero(adj_valid & (raw_step_diffs < -1e-12))
                        reset_near_min = (
                            float(np.mean(col[neg_step_idx + 1] <= min_v + 0.15 * rng_v))
                            if neg_step_idx.size
                            else 0.0
                        )
                        med_ratio = float(np.median(np.abs(neg_nz))) / max(float(np.median(pos_nz)), 1e-12)
                        if reset_near_min >= 0.50 and med_ratio >= 3.0:
                            live_mask[ci] = 0
    return {
        "fit_medians": fit_medians,
        "fit_means": fit_means,
        "fit_stds": fit_stds,
        "fit_min": fit_min,
        "fit_lo": fit_lo,
        "fit_hi": fit_hi,
        "live_exog_mask": live_mask,
    }


def _safe_abs_corr(a: np.ndarray, b: np.ndarray, min_overlap: int = 8) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(np.count_nonzero(mask)) < min_overlap:
        return 0.0
    xa = a[mask]
    xb = b[mask]
    sa = float(np.std(xa))
    sb = float(np.std(xb))
    if not math.isfinite(sa) or not math.isfinite(sb) or sa <= 1e-12 or sb <= 1e-12:
        return 0.0
    c = float(np.mean((xa - np.mean(xa)) * (xb - np.mean(xb))) / (sa * sb))
    return abs(c) if math.isfinite(c) else 0.0


def _select_tsfm_covariates(
    fit_values: np.ndarray,
    n_targets: int,
    live_mask: np.ndarray,
    *,
    max_covariates: int,
    columns: Sequence[str] | None = None,
    spec: Mapping[str, Any] | None = None,
) -> np.ndarray | None:
    """Strictly fit-only Top-K physical covariate selector per target (zero leakage from stage rows).

    Ranks live covariates by causal relevance ``max(|corr(x_t, y_t)|, |corr(x_t, y_{t+1})|) * sqrt(coverage)``
    plus a mild domain-agnostic column-role bonus, and greedily deduplicates near-collinear columns
    (``|corr| > 0.985``) before selecting up to ``max_covariates`` indices per target.
    """

    k = int(max_covariates)
    if k <= 0:
        return None
    arr = np.asarray(fit_values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_rows, n_cols = arr.shape
    if n_cols <= 1:
        return None

    role_by_col: dict[str, str] = {}
    if isinstance(spec, Mapping):
        for list_key in ("columns", "known_future_specs"):
            for item in spec.get(list_key) or ():
                if isinstance(item, Mapping) and item.get("name"):
                    cname = str(item["name"])
                    crole = canonical_role(item.get("role"))
                    if cname not in role_by_col or role_by_col[cname] == "other":
                        role_by_col[cname] = crole
    aligned_names: list[str] = []
    if columns:
        col_list = [str(c) for c in columns]
        targets = [str(t) for t in ((spec or {}).get("targets") or ())]
        if len(col_list) == n_cols:
            if targets and all(t in col_list for t in targets):
                rest = [c for c in col_list if c not in targets]
                aligned_names = [*targets, *rest]
            else:
                aligned_names = col_list

    preferred_roles = frozenset({"target", "action", "forecast", "environment", "state"})
    min_ov = max(8, min(24, int(0.08 * n_rows)))
    eff_nt = max(1, int(n_targets))
    selected = np.full((eff_nt, k), -1, dtype=np.int32)

    for ti in range(eff_nt):
        if ti >= n_cols:
            continue
        cands = [ci for ci in range(n_cols) if ci != ti and ci < live_mask.size and int(live_mask[ci]) == 1]
        if not cands:
            continue
        # Exclude dead/all-NaN/constant peer targets (ci < eff_nt) even when len(cands) <= k so they
        # never crowd out or pollute live covariates.
        filtered_cands: list[int] = []
        for ci in cands:
            if ci < eff_nt:
                x_col = arr[:, ci]
                fin_x = x_col[np.isfinite(x_col)]
                cov_x = float(fin_x.size) / float(max(1, n_rows))
                std_x = float(np.std(fin_x)) if fin_x.size > 0 else 0.0
                if cov_x < 0.05 or fin_x.size < min(2, n_rows) or not math.isfinite(std_x) or std_x <= 1e-8:
                    continue
            filtered_cands.append(ci)
        if not filtered_cands:
            continue
        if len(filtered_cands) <= k:
            # Keep live peer targets leading for deterministic ordering.
            peers_all = [ci for ci in filtered_cands if ci < eff_nt]
            rest_all = [ci for ci in filtered_cands if ci >= eff_nt]
            ordered_all = [*peers_all, *rest_all]
            selected[ti, : len(ordered_all)] = np.asarray(ordered_all, dtype=np.int32)
            continue

        y_col = arr[:, ti]
        peer_scored: list[tuple[float, int]] = []
        exog_scored: list[tuple[float, int]] = []
        for ci in filtered_cands:
            x_col = arr[:, ci]
            fin_x = x_col[np.isfinite(x_col)]
            cov = float(fin_x.size) / float(max(1, n_rows))
            if cov < 0.05 or fin_x.size < min_ov:
                continue
            std_x = float(np.std(fin_x))
            if not math.isfinite(std_x) or std_x <= 1e-8:
                continue
            r0 = _safe_abs_corr(x_col, y_col, min_overlap=min_ov)
            r1 = _safe_abs_corr(x_col[:-1], y_col[1:], min_overlap=min_ov) if n_rows > min_ov + 1 else 0.0
            base_score = max(r0, r1) * math.sqrt(max(0.0, cov))
            if ci < eff_nt:
                peer_scored.append((base_score, ci))
            else:
                role = role_by_col.get(aligned_names[ci], "other") if ci < len(aligned_names) else "other"
                role_bonus = 0.02 if role in preferred_roles else 0.0
                exog_scored.append((base_score + role_bonus, ci))
        if not peer_scored and not exog_scored:
            continue
        peer_scored.sort(key=lambda pair: (-pair[0], pair[1]))
        exog_scored.sort(key=lambda pair: (-pair[0], pair[1]))

        chosen: list[int] = []
        deferred: list[int] = []
        # Reserve live non-target peer targets first, then fill remaining slots with ranked causal exog.
        for _sc, ci in (*peer_scored, *exog_scored):
            if len(chosen) >= k:
                break
            col_c = arr[:, ci]
            collinear = any(_safe_abs_corr(col_c, arr[:, prev], min_overlap=min_ov) > 0.985 for prev in chosen)
            if collinear:
                deferred.append(ci)
            else:
                chosen.append(ci)
        for ci in deferred:
            if len(chosen) >= k:
                break
            chosen.append(ci)
        selected[ti, : len(chosen)] = np.asarray(chosen, dtype=np.int32)
    return selected


def _combine_fit_stage_segments(
    n_fit: int,
    n_stage: int,
    fit_segment_id: np.ndarray | None,
    stage_segment_id: np.ndarray | None,
) -> np.ndarray | None:
    if fit_segment_id is None and stage_segment_id is None:
        return None
    fit_s = (
        _coerce_segment_id_array(fit_segment_id)
        if fit_segment_id is not None
        else np.full(n_fit, -1, dtype=np.int64)
    )
    stg_s = (
        _coerce_segment_id_array(stage_segment_id)
        if stage_segment_id is not None
        else np.full(n_stage, -1, dtype=np.int64)
    )
    if fit_s.shape[0] != n_fit:
        fit_s = np.full(n_fit, -1, dtype=np.int64)
    if stg_s.shape[0] != n_stage:
        stg_s = np.full(n_stage, -1, dtype=np.int64)
    return np.concatenate([fit_s, stg_s], axis=0) if n_fit > 0 else stg_s


def _segment_keep_mask(seg_chunk: np.ndarray) -> np.ndarray:
    """Boolean mask selecting rows belonging to the active segment at ``seg_chunk[-1]``."""

    n = int(seg_chunk.shape[0])
    if n == 0:
        return np.zeros(0, dtype=bool)
    cur_seg = int(seg_chunk[-1])
    if cur_seg < 0:
        if n >= 2 and int(seg_chunk[-2]) >= 0:
            cur_seg = int(seg_chunk[-2])
            return (seg_chunk == cur_seg) | (np.arange(n) == n - 1)
        keep = np.zeros(n, dtype=bool)
        keep[-1] = True
        return keep
    return seg_chunk == cur_seg


def _active_segment_valid_length(seg_chunk: np.ndarray) -> int:
    """Active-segment window length from earliest kept row to window end (clamped ``>= 1``)."""

    n = int(seg_chunk.shape[0])
    if n == 0:
        return 1
    keep = _segment_keep_mask(seg_chunk)
    kept_idx = np.flatnonzero(keep)
    if kept_idx.size == 0:
        return 1
    return max(1, n - int(kept_idx[0]))


def _mask_window_for_segment(chunk: np.ndarray, seg_chunk: np.ndarray) -> np.ndarray:
    """Mask cross-segment rows inside a causal lookback window to ``np.nan`` (zero cross-segment leakage)."""

    if chunk.shape[0] == 0 or seg_chunk.shape[0] != chunk.shape[0]:
        return chunk
    keep = _segment_keep_mask(seg_chunk)
    if bool(np.all(keep)):
        return chunk
    masked = chunk.copy()
    masked[~keep, :] = np.nan
    return masked


def _trim_window_for_segment(
    chunk: np.ndarray,
    seg_chunk: np.ndarray,
    *,
    context_length: int | None = None,
) -> np.ndarray:
    """Mask cross-segment rows and trim leading out-of-segment rows so TSFM never imputes flat plateaus."""

    if chunk.shape[0] == 0 or seg_chunk.shape[0] != chunk.shape[0]:
        return chunk
    if context_length is not None and chunk.shape[0] > int(context_length):
        eff_lb = max(1, int(context_length))
        chunk = chunk[-eff_lb:]
        seg_chunk = seg_chunk[-eff_lb:]
    keep = _segment_keep_mask(seg_chunk)
    kept_idx = np.flatnonzero(keep)
    first_kept = int(kept_idx[0]) if kept_idx.size > 0 else max(0, int(chunk.shape[0]) - 1)
    trimmed = chunk[first_kept:]
    trimmed_keep = keep[first_kept:]
    if bool(np.all(trimmed_keep)):
        return np.ascontiguousarray(trimmed, dtype=np.float64)
    out = np.array(trimmed, dtype=np.float64, copy=True)
    out[~trimmed_keep, :] = np.nan
    return out


def _build_dense_causal_windows(
    fit_values: np.ndarray,
    stage_values: np.ndarray,
    context_length: int,
    *,
    fit_segment_id: np.ndarray | None = None,
    stage_segment_id: np.ndarray | None = None,
    return_valid_lengths: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Build strictly causal ``<= position`` lookback windows for ALL ``0..len(stage_values)-1`` rows.

    Intentionally NEVER reads or accepts ``stream.ask``: every dense stage position receives an
    identical causal window ending at that position. When segment IDs are supplied, rows belonging to
    other segments are masked to ``np.nan`` to prevent cross-segment leakage. When
    ``return_valid_lengths=True``, also returns per-origin active-segment valid lengths (or actual
    causal prefix lengths ``min(end_idx, lb)`` when unsegmented, clamped ``>= 1``) so TSFM workers
    trim leading NaN padding instead of imputing synthetic flat plateaus.
    """

    fit_arr = np.asarray(fit_values, dtype=np.float64)
    stg_arr = np.asarray(stage_values, dtype=np.float64)
    n_fit = fit_arr.shape[0]
    n_stage = stg_arr.shape[0]
    n_cols = stg_arr.shape[1] if stg_arr.ndim == 2 else fit_arr.shape[1]
    full = np.vstack([fit_arr, stg_arr]) if n_fit > 0 else stg_arr
    full_seg = _combine_fit_stage_segments(n_fit, n_stage, fit_segment_id, stage_segment_id)
    lb = max(2, min(int(context_length), max(2, full.shape[0])))

    windows = np.full((n_stage, lb, n_cols), np.nan, dtype=np.float64)
    valid_lengths = np.empty(n_stage, dtype=np.int64)
    for pos in range(n_stage):
        end_idx = n_fit + pos + 1
        start_idx = max(0, end_idx - lb)
        chunk = full[start_idx:end_idx]
        if full_seg is not None:
            seg_sl = full_seg[start_idx:end_idx]
            keep = _segment_keep_mask(seg_sl)
            kept_idx = np.flatnonzero(keep)
            valid_lengths[pos] = max(1, int(chunk.shape[0]) - int(kept_idx[0])) if kept_idx.size > 0 else 1
            if not bool(np.all(keep)):
                chunk = chunk.copy()
                chunk[~keep, :] = np.nan
        else:
            valid_lengths[pos] = max(1, int(chunk.shape[0]))
        windows[pos, lb - chunk.shape[0] :, :] = chunk
    if return_valid_lengths:
        return windows, valid_lengths
    return windows


def _build_sparse_causal_windows(
    fit_values: np.ndarray,
    stage_values: np.ndarray,
    positions: Sequence[int] | np.ndarray,
    context_length: int,
    *,
    fit_segment_id: np.ndarray | None = None,
    stage_segment_id: np.ndarray | None = None,
    return_valid_lengths: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Build strictly causal ``<= pos`` lookback windows ONLY for explicit probe ``positions``."""

    fit_arr = np.asarray(fit_values, dtype=np.float64)
    stg_arr = np.asarray(stage_values, dtype=np.float64)
    pos_arr = np.asarray(positions, dtype=np.int64).reshape(-1)
    n_fit = fit_arr.shape[0]
    n_stage = stg_arr.shape[0]
    n_cols = stg_arr.shape[1] if stg_arr.ndim == 2 else fit_arr.shape[1]
    full = np.vstack([fit_arr, stg_arr]) if n_fit > 0 else stg_arr
    full_seg = _combine_fit_stage_segments(n_fit, n_stage, fit_segment_id, stage_segment_id)
    lb = max(2, min(int(context_length), max(2, full.shape[0])))

    windows = np.full((pos_arr.size, lb, n_cols), np.nan, dtype=np.float64)
    valid_lengths = np.empty(pos_arr.size, dtype=np.int64)
    for out_i, pos in enumerate(pos_arr):
        end_idx = n_fit + int(pos) + 1
        start_idx = max(0, end_idx - lb)
        chunk = full[start_idx:end_idx]
        if full_seg is not None:
            seg_sl = full_seg[start_idx:end_idx]
            keep = _segment_keep_mask(seg_sl)
            kept_idx = np.flatnonzero(keep)
            valid_lengths[out_i] = max(1, int(chunk.shape[0]) - int(kept_idx[0])) if kept_idx.size > 0 else 1
            if not bool(np.all(keep)):
                chunk = chunk.copy()
                chunk[~keep, :] = np.nan
        else:
            valid_lengths[out_i] = max(1, int(chunk.shape[0]))
        windows[out_i, lb - chunk.shape[0] :, :] = chunk
    if return_valid_lengths:
        return windows, valid_lengths
    return windows


def _wait_fd_readable(fd: int, timeout: float) -> bool:
    """Wait until POSIX file descriptor ``fd`` is readable/EOF (supports ``fd >= 1024`` via ``poll``)."""

    wait = max(0.0, float(timeout))
    if fd < 1024:
        try:
            rlist, _, _ = select.select([fd], [], [], wait)
            return bool(rlist)
        except InterruptedError:
            return False
    if hasattr(select, "poll"):
        poller = select.poll()
        poller.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
        try:
            return bool(poller.poll(wait * 1000.0))
        except InterruptedError:
            return False
    try:
        rlist, _, _ = select.select([fd], [], [], wait)
        return bool(rlist)
    except InterruptedError:
        return False


def _read_pipe_line_bounded(
    stream: Any,
    buf: bytearray,
    *,
    timeout: float,
    cancel: threading.Event | None,
    on_cancel: Callable[[], None],
    cancel_msg: str,
    poll_interval: float = 0.1,
) -> tuple[bool, bytes | Exception | None]:
    """Read one ``\\n``-terminated line with bounded timeout/cancel using ``select`` on POSIX pipes.

    Avoids spawning a per-call OS reader thread on POSIX pipes (falls back to a daemon thread only
    for non-POSIX or mock streams without a pipe file descriptor).
    """

    eff_timeout = max(0.5, float(timeout))
    deadline = time.monotonic() + eff_timeout
    fd = -1
    if os.name == "posix":
        with contextlib.suppress(Exception):
            cand_fd = stream.fileno()
            if isinstance(cand_fd, int) and cand_fd >= 0 and stat.S_ISFIFO(os.fstat(cand_fd).st_mode):
                fd = cand_fd

    if fd >= 0:
        while True:
            nl = buf.find(b"\n")
            if nl != -1:
                line = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                return True, line
            if cancel is not None and cancel.is_set():
                on_cancel()
                raise RuntimeError(cancel_msg)
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return False, None
            try:
                ready = _wait_fd_readable(fd, min(poll_interval, rem))
            except (OSError, ValueError) as exc:
                return True, exc
            if not ready:
                continue
            try:
                chunk = os.read(fd, 65536)
            except InterruptedError:
                continue
            except OSError as exc:
                return True, exc
            if not chunk:
                if buf:
                    line = bytes(buf)
                    buf.clear()
                    return True, line
                return True, b""
            buf.extend(chunk)

    reply_box: list[bytes | Exception] = []

    def _reader(src: Any, box: list[bytes | Exception]) -> None:
        try:
            box.append(src.readline())
        except Exception as exc:
            box.append(exc)

    t = threading.Thread(target=_reader, args=(stream, reply_box), daemon=True)
    t.start()
    while t.is_alive():
        if cancel is not None and cancel.is_set():
            on_cancel()
            raise RuntimeError(cancel_msg)
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            break
        t.join(timeout=min(poll_interval, rem))
    if t.is_alive():
        return False, None
    return True, (reply_box[0] if reply_box else b"")


def drain_stream_bounded(stream: Any, sink: list[bytes], limit_bytes: int = 100_000) -> None:
    """Drain a subprocess byte stream to EOF while capping retained bytes in ``sink``."""

    total = 0
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            if total < limit_bytes:
                sink.append(chunk[: max(0, limit_bytes - total)])
                total += len(chunk)
    except Exception:
        return
    finally:
        with contextlib.suppress(OSError):
            stream.close()


def kill_process_tree(
    proc: subprocess.Popen[Any],
    *,
    timeout: float = 3.0,
    graceful: bool = False,
    grace_seconds: float = 0.2,
) -> None:
    """Terminate a subprocess started in its own session (optional ``SIGINT`` grace before ``SIGKILL``)."""

    if proc.poll() is None:
        if graceful and grace_seconds > 0.0:
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGINT)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=max(0.05, float(grace_seconds)))
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=timeout)


class _SubprocessWorkerMixin:
    """Shared stderr draining and graceful/forced teardown for resident worker subprocesses."""

    _shutdown_wait_seconds: float = 3.0

    def _init_subprocess_state(self, *, stderr_maxlen: int = 128) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_buf = bytearray()
        self._stderr_lock = threading.Lock()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=stderr_maxlen)
        self._stderr_thread: threading.Thread | None = None

    def _drain_stderr(self, stream: Any) -> None:
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if line:
                    with self._stderr_lock:
                        self._stderr_tail.append(line[:500])
        except Exception:
            return
        finally:
            with contextlib.suppress(OSError):
                stream.close()

    def _recent_stderr(self, max_chars: int = 800) -> str:
        with self._stderr_lock:
            text = "\n".join(self._stderr_tail)
        return text[-max_chars:] if text else ""

    def _kill_locked(self, *, force: bool = False, graceful: bool = False) -> None:
        proc = self._proc
        self._proc = None
        self._stdout_buf.clear()
        stderr_thread = self._stderr_thread
        self._stderr_thread = None
        if proc is None:
            return
        wait_s = float(self._shutdown_wait_seconds)
        try:
            if not force and proc.poll() is None and proc.stdin is not None:
                with contextlib.suppress(OSError):
                    proc.stdin.write((json.dumps({"id": "shutdown", "op": "shutdown"}) + "\n").encode("utf-8"))
                    proc.stdin.flush()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=wait_s)
            kill_process_tree(proc, timeout=wait_s, graceful=graceful)
        finally:
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None:
                    with contextlib.suppress(OSError):
                        pipe.close()
            if stderr_thread is not None:
                stderr_thread.join(timeout=0.2)
            elif proc.stderr is not None:
                with contextlib.suppress(OSError):
                    proc.stderr.close()
            on_reset = getattr(self, "_on_reset", None)
            if on_reset is not None:
                with contextlib.suppress(Exception):
                    on_reset()


class _ResidentWorker(_SubprocessWorkerMixin):
    """Manages one persistent ``worker_main.py`` subprocess with JSON-line control + ``.npz`` IPC."""

    _shutdown_wait_seconds = 3.0

    def __init__(
        self,
        python_exe: Path,
        device: str,
        ipc_root: Path,
        *,
        on_reset: Callable[[], None] | None = None,
        can_recycle: Callable[[], bool] | None = None,
    ) -> None:
        self.python_exe = Path(python_exe)
        self.device = device
        self.ipc_root = ipc_root
        self._on_reset = on_reset
        self._can_recycle = can_recycle
        self._init_subprocess_state(stderr_maxlen=128)
        self._pending_recycle = False
        self.resolved_device: str = ""
        self._worker_script = Path(__file__).resolve().with_name("worker_main.py")

    def _read_line_bounded(
        self,
        stream: Any,
        *,
        timeout: float,
        cancel: threading.Event | None = None,
    ) -> tuple[bool, bytes | Exception | None]:
        """Read one line from ``stream`` polling ``cancel`` and ``timeout``; returns ``(completed, value)``."""

        return _read_pipe_line_bounded(
            stream,
            self._stdout_buf,
            timeout=timeout,
            cancel=cancel,
            on_cancel=lambda: self._kill_locked(force=True, graceful=True),
            cancel_msg="model broker call cancelled",
            poll_interval=0.2,
        )

    def _start_locked(
        self,
        *,
        timeout: float = 30.0,
        cancel: threading.Event | None = None,
    ) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                return
            self._kill_locked()
        self.ipc_root.mkdir(parents=True, exist_ok=True)
        self._stdout_buf.clear()
        with self._stderr_lock:
            self._stderr_tail.clear()
        env = sanitize_subprocess_env(os.environ, allow_hf_token=False)
        env.setdefault("PYTHONUNBUFFERED", "1")
        self._proc = subprocess.Popen(
            [str(self.python_exe), str(self._worker_script), "--device", self.device],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        assert self._proc.stdout is not None
        if self._proc.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(self._proc.stderr,),
                daemon=True,
                name="ecogym-model-worker-stderr",
            )
            self._stderr_thread.start()
        start_timeout = min(max(1.0, float(timeout)), 60.0)
        done, ready_line = self._read_line_bounded(
            self._proc.stdout,
            timeout=start_timeout,
            cancel=cancel,
        )
        if not done:
            err = self._recent_stderr(500)
            self._kill_locked(force=True)
            suffix = f": {err}" if err else ""
            raise TimeoutError(
                f"model worker startup timed out after {start_timeout:.1f}s ({self.python_exe}){suffix}"
            )
        if not ready_line or isinstance(ready_line, Exception):
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=0.5)
            err = self._recent_stderr(500)
            self._kill_locked()
            raise RuntimeError(f"model worker failed to start ({self.python_exe}): {err}")
        parsed = json.loads(ready_line.decode("utf-8"))
        if parsed.get("op") != "ready":
            self._kill_locked()
            raise RuntimeError(f"unexpected worker handshake: {parsed!r}")
        self.resolved_device = _normalize_device_label(parsed.get("device"))

    def is_alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    def try_call_nonblocking(
        self,
        payload: Mapping[str, Any],
        *,
        timeout: float = 5.0,
    ) -> dict[str, Any] | None:
        """Execute ``payload`` only if the worker lock is immediately free and the worker is alive."""

        if not self._lock.acquire(blocking=False):
            return None
        try:
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None or proc.stdout is None:
                return {"closed": 0}
            req_id = uuid.uuid4().hex[:12]
            envelope = {"id": req_id, **payload}
            try:
                proc.stdin.write((json.dumps(envelope, allow_nan=False) + "\n").encode("utf-8"))
                proc.stdin.flush()
                done, raw = self._read_line_bounded(proc.stdout, timeout=max(1.0, float(timeout)))
                if not done:
                    self._kill_locked(force=True)
                    return {"closed": 0}
                if not raw or isinstance(raw, Exception):
                    self._kill_locked()
                    return {"closed": 0}
                resp = json.loads(raw.decode("utf-8"))
                if resp.get("id") != req_id:
                    self._kill_locked(force=True)
                    return {"closed": 0}
                if not resp.get("ok"):
                    return {"closed": 0}
                return dict(resp.get("result") or {})
            except (BrokenPipeError, OSError, ValueError):
                self._kill_locked()
                return {"closed": 0}
        finally:
            if self._pending_recycle and (self._can_recycle is None or self._can_recycle()):
                self._pending_recycle = False
                self._kill_locked()
            self._lock.release()

    def recycle(self) -> bool:
        """Stop an idle worker immediately so fresh ``site-packages`` are picked up, or defer if busy/active."""

        if self._lock.acquire(blocking=False):
            try:
                if self._can_recycle is not None and not self._can_recycle():
                    self._pending_recycle = True
                    return False
                self._pending_recycle = False
                was_alive = self.is_alive()
                self._kill_locked()
                return was_alive
            finally:
                self._lock.release()
        self._pending_recycle = True
        return False

    def call(
        self,
        payload: Mapping[str, Any],
        *,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        eff_timeout = max(1.0, float(timeout))
        deadline = time.monotonic() + eff_timeout
        acquired = False
        while not acquired:
            if cancel is not None and cancel.is_set():
                raise RuntimeError("model broker call cancelled")
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError(
                    f"model worker op {payload.get('op')!r} timed out waiting for worker lock after {eff_timeout:.1f}s"
                )
            acquired = self._lock.acquire(timeout=min(0.2, rem))
        try:
            if (
                self._pending_recycle
                and payload.get("op") not in ("predict_tabular", "predict_tabular_batch", "predict_sequence")
                and (self._can_recycle is None or self._can_recycle())
            ):
                self._pending_recycle = False
                self._kill_locked()
            for attempt in range(2):
                if cancel is not None and cancel.is_set():
                    raise RuntimeError("model broker call cancelled")
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(f"model worker op {payload.get('op')!r} timed out after {eff_timeout:.1f}s")
                step_timeout = max(0.5, rem)
                self._start_locked(timeout=step_timeout, cancel=cancel)
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                req_id = uuid.uuid4().hex[:12]
                envelope = {"id": req_id, **payload}
                try:
                    self._proc.stdin.write((json.dumps(envelope, allow_nan=False) + "\n").encode("utf-8"))
                    self._proc.stdin.flush()
                    read_rem = deadline - time.monotonic()
                    if read_rem <= 0.0:
                        self._kill_locked(force=True)
                        raise TimeoutError(f"model worker op {payload.get('op')!r} timed out after {eff_timeout:.1f}s")
                    done, raw = self._read_line_bounded(
                        self._proc.stdout,
                        timeout=max(0.5, read_rem),
                        cancel=cancel,
                    )
                    if not done:
                        self._kill_locked(force=True)
                        raise TimeoutError(f"model worker op {payload.get('op')!r} timed out after {eff_timeout:.1f}s")
                    if not raw or isinstance(raw, Exception):
                        stderr_tail = self._recent_stderr(500)
                        self._kill_locked()
                        if attempt == 0 and payload.get("op") not in (
                            "predict_tabular",
                            "predict_tabular_batch",
                            "predict_sequence",
                        ):
                            continue
                        suffix = f": {stderr_tail}" if stderr_tail else ""
                        raise RuntimeError(f"model worker crashed during op {payload.get('op')!r}{suffix}")
                    resp = json.loads(raw.decode("utf-8"))
                    if resp.get("id") != req_id:
                        self._kill_locked(force=True)
                        raise RuntimeError(
                            f"model worker protocol desync during op {payload.get('op')!r}: "
                            f"expected id {req_id!r}, got {resp.get('id')!r}"
                        )
                    if not resp.get("ok"):
                        raise RuntimeError(str(resp.get("error") or "model worker returned error"))
                    return dict(resp.get("result") or {})
                except (BrokenPipeError, OSError):
                    self._kill_locked()
                    if attempt == 0 and payload.get("op") not in (
                        "predict_tabular",
                        "predict_tabular_batch",
                        "predict_sequence",
                    ):
                        continue
                    raise
            raise RuntimeError("model worker failed after restart")
        finally:
            if (
                self._pending_recycle
                and payload.get("op") not in ("fit_tabular", "fit_sequence")
                and (self._can_recycle is None or self._can_recycle())
            ):
                self._pending_recycle = False
                self._kill_locked()
            self._lock.release()

    def stop(self) -> None:
        with self._lock:
            self._kill_locked()


def _lane_pool_capacity(lane: str) -> int:
    """Resolve current worker pool capacity from the process-wide compute governor."""

    eff_lane = "gpu" if lane == "gpu" else "cpu"
    attr = "gpu_governor" if eff_lane == "gpu" else "cpu_model_governor"
    try:
        from .. import governor as _gov_mod

        gov_fn = getattr(_gov_mod, attr, None)
        if callable(gov_fn):
            cap = int(gov_fn().capacity)
            if cap >= 1:
                return cap
    except Exception:
        pass
    return 1 if eff_lane == "gpu" else 2


class _ResidentWorkerPool:
    """Bounded lazy-spin-up pool of persistent ``worker_main.py`` subprocesses for one lane.

    - Lazily allocates workers up to ``max_workers`` so single-job runs spawn only 1 subprocess.
    - Coordinates concurrent checkouts via ``threading.Condition`` bounded by ``(timeout, cancel)``.
    - Supports strict ``worker_idx`` affinity for stateful session handles while allowing stateless
      ops (``warmup_stage_tsfm``, ``forecast_tsfm``, ``train_standalone``, ``predict_artifact*``)
      to execute genuinely concurrently across all ``max_workers`` workers.
    """

    def __init__(
        self,
        lane: str,
        max_workers: int | Callable[[], int],
        worker_factory: Callable[[int], _ResidentWorker],
        *,
        python_resolver: Callable[[], Path] | None = None,
    ) -> None:
        self.lane = "gpu" if lane == "gpu" else "cpu"
        self._max_workers_src = max_workers
        self._worker_factory = worker_factory
        self._python_resolver = python_resolver
        self._cond = threading.Condition()
        self._workers: list[_ResidentWorker | None] = []
        self._busy: set[int] = set()
        self._closed = False

    @property
    def max_workers(self) -> int:
        raw = self._max_workers_src() if callable(self._max_workers_src) else self._max_workers_src
        return max(1, int(raw))

    @property
    def workers(self) -> list[_ResidentWorker]:
        with self._cond:
            return [w for w in self._workers if w is not None]

    def iter_workers(self) -> list[tuple[int, _ResidentWorker]]:
        with self._cond:
            return [(idx, w) for idx, w in enumerate(self._workers) if w is not None]

    def worker_at(self, worker_idx: int) -> _ResidentWorker | None:
        with self._cond:
            if 0 <= worker_idx < len(self._workers):
                return self._workers[worker_idx]
            return None

    def primary_worker(self) -> _ResidentWorker | None:
        with self._cond:
            if self._workers:
                return self._workers[0]
            return None

    def set_primary_worker(self, worker: _ResidentWorker | None) -> None:
        with self._cond:
            if worker is None:
                if self._workers:
                    self._workers[0] = None
                    while self._workers and self._workers[-1] is None:
                        self._workers.pop()
            else:
                if not self._workers:
                    self._workers.append(worker)
                else:
                    self._workers[0] = worker
            self._cond.notify_all()

    def ensure_primary_worker(self) -> _ResidentWorker:
        target_py = self._python_resolver() if self._python_resolver is not None else None
        stale: _ResidentWorker | None = None
        with self._cond:
            if self._closed:
                raise RuntimeError("ModelBroker is shut down")
            cur = self._workers[0] if self._workers else None
            if cur is not None and target_py is not None and cur.python_exe != target_py:
                stale = cur
                cur = None
                self._workers[0] = None
            if cur is None:
                cur = self._worker_factory(0)
                if not self._workers:
                    self._workers.append(cur)
                else:
                    self._workers[0] = cur
            result = cur
        if stale is not None:
            stale.stop()
        return result

    def checkout(
        self,
        *,
        worker_idx: int | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
    ) -> tuple[int, _ResidentWorker]:
        eff_timeout = max(0.05, float(timeout))
        deadline = time.monotonic() + eff_timeout
        target_py = self._python_resolver() if self._python_resolver is not None else None
        stale_to_stop: _ResidentWorker | None = None

        with self._cond:
            if worker_idx is not None:
                idx = int(worker_idx)
                if idx < 0:
                    raise KeyError(f"invalid worker_idx {idx} for {self.lane} pool")
                while idx in self._busy:
                    if self._closed:
                        raise RuntimeError("ModelBroker is shut down")
                    if cancel is not None and cancel.is_set():
                        raise RuntimeError("model broker call cancelled")
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise _ComputeSlotWaitTimeoutError(
                            f"timed out waiting for {self.lane} worker[{idx}] after {eff_timeout:.1f}s"
                        )
                    self._cond.wait(timeout=min(0.2, rem))
                if self._closed:
                    raise RuntimeError("ModelBroker is shut down")
                if cancel is not None and cancel.is_set():
                    raise RuntimeError("model broker call cancelled")
                if idx >= len(self._workers) or self._workers[idx] is None:
                    cap = self.max_workers
                    if idx < cap:
                        while len(self._workers) <= idx:
                            self._workers.append(None)
                        self._workers[idx] = self._worker_factory(idx)
                    else:
                        raise KeyError(f"unknown or expired worker_idx {idx} in {self.lane} pool")
                chosen_w = self._workers[idx]
                assert chosen_w is not None
                self._busy.add(idx)
                return idx, chosen_w

            while True:
                if self._closed:
                    raise RuntimeError("ModelBroker is shut down")
                if cancel is not None and cancel.is_set():
                    raise RuntimeError("model broker call cancelled")
                cap = self.max_workers
                # 1) Reuse an idle existing worker within capacity (prefer already-alive warm workers).
                idle_alive: int | None = None
                idle_any: int | None = None
                scan_hi = min(len(self._workers), cap)
                for i in range(scan_hi):
                    if i in self._busy:
                        continue
                    w_i = self._workers[i]
                    if w_i is None:
                        continue
                    if idle_any is None:
                        idle_any = i
                    if w_i.is_alive() and (target_py is None or w_i.python_exe == target_py):
                        idle_alive = i
                        break
                pick_idx = idle_alive if idle_alive is not None else idle_any
                if pick_idx is not None:
                    w_pick = self._workers[pick_idx]
                    assert w_pick is not None
                    if (
                        target_py is not None
                        and w_pick.python_exe != target_py
                        and (w_pick._can_recycle is None or w_pick._can_recycle())
                    ):
                        stale_to_stop = w_pick
                        w_pick = self._worker_factory(pick_idx)
                        self._workers[pick_idx] = w_pick
                    self._busy.add(pick_idx)
                    chosen_idx = pick_idx
                    chosen_worker = w_pick
                    break

                # 2) Lazily spin up a new worker slot up to cap.
                hole_idx: int | None = None
                for i in range(scan_hi):
                    if i not in self._busy and self._workers[i] is None:
                        hole_idx = i
                        break
                if hole_idx is not None:
                    w_new = self._worker_factory(hole_idx)
                    self._workers[hole_idx] = w_new
                    self._busy.add(hole_idx)
                    chosen_idx = hole_idx
                    chosen_worker = w_new
                    break
                if len(self._workers) < cap:
                    new_idx = len(self._workers)
                    w_new = self._worker_factory(new_idx)
                    self._workers.append(w_new)
                    self._busy.add(new_idx)
                    chosen_idx = new_idx
                    chosen_worker = w_new
                    break

                # 3) All cap workers are busy; wait bounded by (timeout, cancel).
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise _ComputeSlotWaitTimeoutError(
                        f"timed out waiting for free {self.lane} worker in pool (max_workers={cap}) "
                        f"after {eff_timeout:.1f}s"
                    )
                self._cond.wait(timeout=min(0.2, rem))

        if stale_to_stop is not None:
            with contextlib.suppress(Exception):
                stale_to_stop.stop()
        return chosen_idx, chosen_worker

    def release(self, worker_idx: int) -> None:
        with self._cond:
            self._busy.discard(int(worker_idx))
            self._cond.notify_all()

    @contextlib.contextmanager
    def borrow(
        self,
        *,
        worker_idx: int | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
    ) -> Iterator[tuple[int, _ResidentWorker]]:
        idx, worker = self.checkout(worker_idx=worker_idx, timeout=timeout, cancel=cancel)
        try:
            yield idx, worker
        finally:
            self.release(idx)

    def stop(self, *, mark_closed: bool = False) -> None:
        with self._cond:
            if mark_closed:
                self._closed = True
            to_stop = [w for w in self._workers if w is not None]
            self._workers.clear()
            self._busy.clear()
            self._cond.notify_all()
        for worker in to_stop:
            worker.stop()


_SANDBOX_RUNTIME_CACHE_LOCK = threading.Lock()
_SANDBOX_RUNTIME_CACHE: dict[str, _sandbox.Runtime] = {}


def _sandbox_runtime_for(python_exe: Path) -> _sandbox.Runtime:
    key = str(Path(python_exe).expanduser())
    with _SANDBOX_RUNTIME_CACHE_LOCK:
        cached = _SANDBOX_RUNTIME_CACHE.get(key)
        if cached is not None:
            return cached
    py_path = Path(python_exe).expanduser()
    try:
        roots = _sandbox._probe_python_roots(py_path)
    except Exception:
        roots = (py_path.resolve().parent.parent,)
    links = tuple(dict.fromkeys(_sandbox.symlinks(py_path)))
    rt = _sandbox.Runtime(
        python=py_path,
        python_roots=roots,
        node_root=None,
        dsh=None,
        links=links,
        model_python=py_path,
        model_python_roots=roots,
    )
    with _SANDBOX_RUNTIME_CACHE_LOCK:
        _SANDBOX_RUNTIME_CACHE[key] = rt
    return rt


def _ensure_offline_acquired_env(env: Mapping[str, str]) -> dict[str, str]:
    """Guarantee offline HF flags, safe ``ECOGYM_ACQUIRED_MODELS_DIR``, and zero ``HF_TOKEN`` in sandbox envs."""

    out = dict(env)
    out["HF_HUB_OFFLINE"] = "1"
    out["TRANSFORMERS_OFFLINE"] = "1"
    out["HF_HUB_DISABLE_TELEMETRY"] = "1"
    out.pop("HF_TOKEN", None)
    out.pop("HUGGING_FACE_HUB_TOKEN", None)
    if not out.get("ECOGYM_ACQUIRED_MODELS_DIR"):
        safe_acq = _sandbox._safe_acquired_models_dir(must_exist=False)
        if safe_acq is not None:
            out["ECOGYM_ACQUIRED_MODELS_DIR"] = str(safe_acq)
    return _sandbox_py.enrich_offline_tabpfn_env(out)


def _client_shim_bytes() -> bytes:
    from .client_shim import generate_client_shim_source

    return generate_client_shim_source().encode("utf-8")


def _stage_readonly_dir(dest: Path, files: Mapping[str, Path | bytes]) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    os.chmod(dest, 0o755)
    for rel_name, src in sorted(files.items()):
        clean = str(rel_name).strip()
        if not clean or "/" in clean or "\\" in clean or ".." in clean:
            raise ValueError(f"invalid staged filename {rel_name!r}")
        target = dest / clean
        if isinstance(src, (bytes, bytearray)):
            target.write_bytes(bytes(src))
        else:
            shutil.copyfile(Path(src), target)
        os.chmod(target, 0o444)
    os.chmod(dest, 0o555)
    return dest


def _cleanup_readonly_tree(path: Path | None, parent: Path) -> None:
    if path is None or not path.exists():
        return
    resolved_parent = parent.resolve()
    resolved_path = path.resolve()
    if resolved_path == resolved_parent or not resolved_path.is_relative_to(resolved_parent):
        return
    for dirpath, _dirnames, _filenames in os.walk(resolved_path, followlinks=False):
        with contextlib.suppress(OSError):
            os.chmod(dirpath, 0o700)
    with contextlib.suppress(ArtifactError, OSError):
        _safe_rmtree_child(resolved_path, resolved_parent)


_SANDBOX_SHIM_LOADER_SNIPPET = r'''
def _load_models_shim(base_dir: Path) -> None:
    shim_path = base_dir / "_ecogym_models_shim.py"
    if "ecogym_models" not in sys.modules and shim_path.is_file():
        shim_spec = importlib.util.spec_from_file_location("ecogym_models", str(shim_path))
        if shim_spec is not None and shim_spec.loader is not None:
            shim_mod = importlib.util.module_from_spec(shim_spec)
            sys.modules["ecogym_models"] = shim_mod
            shim_spec.loader.exec_module(shim_mod)
'''

_SANDBOX_NPZ_RPC_SNIPPET = _SANDBOX_SHIM_LOADER_SNIPPET + r'''

def _load_npz(path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as loaded:
        for k in loaded.files:
            arr = loaded[k].copy()
            if arr.dtype == object:
                raise ValueError(f"object dtype array {k!r} is forbidden")
            out[k] = arr
    return out


def _save_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    clean = {}
    for k, v in arrays.items():
        arr = np.asarray(v)
        if arr.dtype == object:
            raise ValueError(f"object dtype array {k!r} is forbidden")
        clean[str(k)] = arr
    try:
        with tmp.open("wb") as stream:
            np.savez(stream, **clean)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def _json_safe_forecasts(raw: Mapping[str, Any]) -> dict[str, list[float | None]]:
    out: dict[str, list[float | None]] = {}
    for k, vals in raw.items():
        arr = np.asarray(vals, dtype=np.float64).reshape(-1)
        out[str(k)] = [float(v) if math.isfinite(float(v)) else None for v in arr.tolist()]
    return out


def _open_rpc_sender() -> Any:
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr

    def send(obj: Mapping[str, Any]) -> None:
        proto.write(json.dumps(obj, allow_nan=False) + "\n")
        proto.flush()

    return send


def _detect_device() -> str:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _run_predict_rpc_loop(
    send: Any,
    handler: Any,
    *,
    array_error_label: str,
    stage_dense_handler: Any = None,
    items_batch_handler: Any = None,
) -> int:
    device_used = _detect_device()
    send({"op": "ready", "pid": os.getpid(), "device": device_used, "device_used": device_used})
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        req_id = None
        try:
            msg = json.loads(text)
            req_id = msg.get("id")
            op = msg.get("op")
            if op == "shutdown":
                send({"id": req_id, "ok": True, "result": {"shutdown": True}})
                return 0
            if op == "predict_stage_dense":
                if not callable(stage_dense_handler):
                    raise ValueError("predict_stage_dense is not supported by this sandbox worker")
                arrays = _load_npz(Path(msg["req_ipc"]))
                fc_arr, meta = stage_dense_handler(arrays, msg)
                arr = np.asarray(fc_arr, dtype=np.float64)
                if arr.dtype == object:
                    raise ValueError(f"{array_error_label} stage_dense returned forbidden object array")
                _save_npz(Path(msg["resp_ipc"]), {"forecasts": arr})
                send({
                    "id": req_id,
                    "ok": True,
                    "result": {
                        "output_kind": "forecasts_batch",
                        "shape": list(arr.shape),
                        **dict(meta or {}),
                        "device": device_used,
                        "device_used": device_used,
                    },
                })
                continue
            if op == "predict_items_batch":
                if not callable(items_batch_handler):
                    raise ValueError("predict_items_batch is not supported by this sandbox worker")
                arrays = _load_npz(Path(msg["req_ipc"]))
                batch_res, out_arrs = items_batch_handler(arrays, msg)
                if out_arrs:
                    for k_a, v_a in out_arrs.items():
                        if np.asarray(v_a).dtype == object:
                            raise ValueError(f"{array_error_label} items_batch[{k_a}] returned forbidden object array")
                    _save_npz(Path(msg["resp_ipc"]), out_arrs)
                send({
                    "id": req_id,
                    "ok": True,
                    "result": {
                        **dict(batch_res or {}),
                        "device": device_used,
                        "device_used": device_used,
                    },
                })
                continue
            if op != "predict":
                raise ValueError(f"unknown op {op!r}")
            arrays = _load_npz(Path(msg["req_ipc"]))
            out = handler(arrays, msg)
            if isinstance(out, Mapping):
                send({
                    "id": req_id,
                    "ok": True,
                    "result": {
                        "output_kind": "forecasts",
                        "forecasts": _json_safe_forecasts(out),
                        "device": device_used,
                        "device_used": device_used,
                    },
                })
            else:
                arr = np.asarray(out, dtype=np.float64)
                if arr.dtype == object:
                    raise ValueError(f"{array_error_label} returned forbidden object array")
                _save_npz(Path(msg["resp_ipc"]), {"predictions": arr})
                send({
                    "id": req_id,
                    "ok": True,
                    "result": {
                        "output_kind": "array",
                        "shape": list(arr.shape),
                        "device": device_used,
                        "device_used": device_used,
                    },
                })
        except Exception as exc:
            send({
                "id": req_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}"[:2000],
                "trace": traceback.format_exc()[-2000:],
            })
    return 0
'''


_SANDBOX_MODEL_DEF_RUNNER = (
    r'''#!/usr/bin/env python3
"""Self-contained no-network Track-2 model_def.py inference runner."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import inspect
import json
import math
import os
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

os.environ["MPLBACKEND"] = "Agg"
_SDK_FILE = globals().get("__file__")
if _SDK_FILE:
    _SDK_DIR = str(Path(_SDK_FILE).resolve().parent)
    if _SDK_DIR not in sys.path:
        sys.path.insert(0, _SDK_DIR)
'''
    + _SANDBOX_NPZ_RPC_SNIPPET
    + r'''

def _call_predict(
    fn: Any, weights_path: str, arrays: dict[str, np.ndarray], manifest: dict[str, Any], spec: Any
) -> Any:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    has_var = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    pos_count = sum(
        1 for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    if has_var or pos_count >= 4:
        return fn(weights_path, arrays, manifest, spec)
    if pos_count == 3:
        return fn(weights_path, arrays, manifest)
    if pos_count == 2:
        return fn(weights_path, arrays)
    return fn(weights_path, arrays, manifest, spec)


def _call_predict_batch(
    fn: Any,
    weights_path: str,
    items: list[dict[str, np.ndarray]],
    histories: list[np.ndarray],
    futures: list[np.ndarray] | None,
    manifest: dict[str, Any],
    spec: Any,
) -> Any:
    sig = inspect.signature(fn)
    params = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_var = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    names = [p.name for p in params]
    n_pos = len(params)
    # Support ergonomic predict_batch signatures:
    #   (weights_path, histories, futures, manifest, spec)
    #   (weights_path, histories, futures, spec)
    #   (histories, futures, spec)
    #   (weights_path, items, manifest, spec)
    if n_pos >= 2 and names[0] in ("histories", "history_list", "history_batch"):
        if has_var or n_pos >= 4:
            return fn(histories, futures, manifest, spec)
        if n_pos == 3:
            return fn(histories, futures, spec)
        return fn(histories, futures)
    if n_pos >= 2 and names[1] in ("histories", "history_list", "history_batch"):
        if has_var or n_pos >= 5:
            return fn(weights_path, histories, futures, manifest, spec)
        if n_pos == 4:
            if names[3] == "spec":
                return fn(weights_path, histories, futures, spec)
            return fn(weights_path, histories, futures, manifest)
        if n_pos == 3:
            return fn(weights_path, histories, futures)
        return fn(weights_path, histories)
    if has_var or n_pos >= 4:
        return fn(weights_path, items, manifest, spec)
    if n_pos == 3:
        if names[2] == "spec":
            return fn(weights_path, items, spec)
        return fn(weights_path, items, manifest)
    if n_pos == 2:
        return fn(weights_path, items)
    return fn(weights_path, items, manifest, spec)


def _coerce_origin_output(
    out_i: Any,
    targets: list[str],
    horizons: list[int],
) -> tuple[np.ndarray, list[str], list[int]]:
    eff_targets = list(targets)
    eff_horizons = list(horizons)
    if isinstance(out_i, Mapping):
        if not eff_targets:
            eff_targets = [str(k) for k in out_i.keys()]
        if not eff_horizons:
            first_vals = next(iter(out_i.values()), None)
            n_h = int(np.asarray(first_vals).reshape(-1).size) if first_vals is not None else 1
            eff_horizons = list(range(1, max(1, n_h) + 1))
        row = np.full((len(eff_targets), len(eff_horizons)), np.nan, dtype=np.float64)
        for ti, tgt in enumerate(eff_targets):
            raw_v = out_i.get(tgt)
            if raw_v is None:
                continue
            vec = np.asarray(raw_v, dtype=np.float64).reshape(-1)
            take = min(vec.size, len(eff_horizons))
            if take > 0:
                row[ti, :take] = vec[:take]
        return row, eff_targets, eff_horizons
    arr = np.asarray(out_i, dtype=np.float64)
    if arr.dtype == object:
        raise ValueError("model_def predict returned forbidden object array")
    n_t = max(1, len(eff_targets))
    n_h = max(1, len(eff_horizons))
    if not eff_targets:
        if arr.ndim == 2:
            n_t, n_h = int(arr.shape[0]), int(arr.shape[1])
        elif arr.ndim == 1:
            n_t, n_h = 1, int(arr.size)
        else:
            n_t, n_h = 1, 1
        eff_targets = [f"target_{i}" for i in range(n_t)]
        if not eff_horizons:
            eff_horizons = list(range(1, n_h + 1))
    row = np.full((len(eff_targets), len(eff_horizons)), np.nan, dtype=np.float64)
    if arr.ndim == 0 and len(eff_targets) == 1 and len(eff_horizons) == 1:
        row[0, 0] = float(arr)
    elif arr.ndim == 1:
        if len(eff_targets) == 1:
            take = min(arr.size, len(eff_horizons))
            row[0, :take] = arr[:take]
        elif len(eff_horizons) == 1:
            take = min(arr.size, len(eff_targets))
            row[:take, 0] = arr[:take]
        else:
            flat = arr.reshape(-1)
            if flat.size == len(eff_targets) * len(eff_horizons):
                row[:, :] = flat.reshape(len(eff_targets), len(eff_horizons))
            else:
                raise ValueError(
                    f"incompatible 1D prediction shape {arr.shape} for "
                    f"targets={len(eff_targets)}, horizons={len(eff_horizons)}"
                )
    elif arr.ndim == 2:
        if arr.shape == (len(eff_targets), len(eff_horizons)):
            row[:, :] = arr
        elif arr.shape == (len(eff_horizons), len(eff_targets)):
            row[:, :] = arr.T
        elif arr.shape[0] == 1 and arr.shape[1] == len(eff_targets) * len(eff_horizons):
            row[:, :] = arr.reshape(len(eff_targets), len(eff_horizons))
        else:
            raise ValueError(
                f"incompatible 2D prediction shape {arr.shape} for "
                f"targets={len(eff_targets)}, horizons={len(eff_horizons)}"
            )
    else:
        raise ValueError(f"unsupported prediction ndim {arr.ndim} in sandbox_py stage_dense")
    return row, eff_targets, eff_horizons


def _coerce_batch_output(
    raw_batch: Any,
    n_orig: int,
    targets: list[str],
    horizons: list[int],
) -> tuple[np.ndarray, list[str], list[int]]:
    eff_targets = list(targets)
    eff_horizons = list(horizons)
    if isinstance(raw_batch, Mapping):
        if not eff_targets:
            eff_targets = [str(k) for k in raw_batch.keys()]
        if not eff_horizons:
            first_v = next(iter(raw_batch.values()), None)
            fv_arr = np.asarray(first_v, dtype=np.float64) if first_v is not None else np.zeros((n_orig, 1))
            n_h = int(fv_arr.shape[1]) if fv_arr.ndim >= 2 else 1
            eff_horizons = list(range(1, max(1, n_h) + 1))
        fc = np.full((n_orig, len(eff_targets), len(eff_horizons)), np.nan, dtype=np.float64)
        for ti, tgt in enumerate(eff_targets):
            raw_v = raw_batch.get(tgt)
            if raw_v is None:
                continue
            mat = np.asarray(raw_v, dtype=np.float64)
            if mat.ndim == 1:
                mat = mat[:, None]
            if mat.shape[0] != n_orig:
                raise ValueError(f"predict_batch[{tgt!r}] returned {mat.shape[0]} origins, expected {n_orig}")
            take = min(mat.shape[1], len(eff_horizons))
            if take > 0:
                fc[:, ti, :take] = mat[:, :take]
        return fc, eff_targets, eff_horizons
    if isinstance(raw_batch, (list, tuple)) and len(raw_batch) == n_orig:
        rows: list[np.ndarray] = []
        for item in raw_batch:
            r_i, eff_targets, eff_horizons = _coerce_origin_output(item, eff_targets, eff_horizons)
            rows.append(r_i)
        return np.stack(rows, axis=0), eff_targets, eff_horizons
    arr = np.asarray(raw_batch, dtype=np.float64)
    if arr.dtype == object:
        raise ValueError("predict_batch returned forbidden object array")
    if arr.ndim == 3:
        if arr.shape[0] != n_orig:
            raise ValueError(f"predict_batch returned {arr.shape[0]} origins, expected {n_orig}")
        if eff_targets and eff_horizons:
            if arr.shape[1] == len(eff_targets) and arr.shape[2] == len(eff_horizons):
                return np.ascontiguousarray(arr, dtype=np.float64), eff_targets, eff_horizons
            if arr.shape[1] == len(eff_horizons) and arr.shape[2] == len(eff_targets):
                return np.ascontiguousarray(np.transpose(arr, (0, 2, 1)), dtype=np.float64), eff_targets, eff_horizons
        if not eff_targets:
            eff_targets = [f"target_{i}" for i in range(int(arr.shape[1]))]
        if not eff_horizons:
            eff_horizons = list(range(1, int(arr.shape[2]) + 1))
        return np.ascontiguousarray(arr, dtype=np.float64), eff_targets, eff_horizons
    if arr.ndim == 2 and arr.shape[0] == n_orig:
        if len(eff_targets) == 1:
            return np.ascontiguousarray(arr[:, None, :], dtype=np.float64), eff_targets, eff_horizons
        if len(eff_horizons) == 1:
            return np.ascontiguousarray(arr[:, :, None], dtype=np.float64), eff_targets, eff_horizons
    if arr.ndim == 1 and arr.shape[0] == n_orig and len(eff_targets) == 1 and len(eff_horizons) == 1:
        return np.ascontiguousarray(arr[:, None, None], dtype=np.float64), eff_targets, eff_horizons
    raise ValueError(
        f"incompatible predict_batch output shape {arr.shape} for n_orig={n_orig}, "
        f"targets={len(eff_targets)}, horizons={len(eff_horizons)}"
    )


def _run_stage_dense(
    predict_fn: Any,
    predict_batch_fn: Any,
    weights_path: str,
    manifest: dict[str, Any],
    arrays: dict[str, np.ndarray],
    msg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    full_hist = np.asarray(arrays["history"], dtype=np.float64)
    origin_idx = np.asarray(arrays["origin_indices"], dtype=np.int64).reshape(-1)
    full_seg = arrays.get("segment_id")
    full_time = arrays.get("time")
    fut_3d = arrays.get("future")
    spec = msg.get("spec") if isinstance(msg.get("spec"), Mapping) else {}
    max_tail = int(msg.get("max_tail") or 0)
    base_offset = int(msg.get("base_offset") or 0)
    history_key = str(msg.get("history_key") or "history_tail")
    targets = [str(t) for t in (spec.get("targets") or ())]
    horizons = [int(h) for h in (spec.get("horizons") or (1,))]
    n_orig = int(origin_idx.size)
    if n_orig == 0:
        return (
            np.zeros((0, len(targets), len(horizons)), dtype=np.float64),
            {"targets": targets, "horizons": horizons, "count": 0, "used_predict_batch": False},
        )
    m_fschema = manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
    m_cfg = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
    raw_ctx = m_fschema.get("context_length", m_cfg.get("context_length"))
    ctx_len = int(raw_ctx) if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0 else 0
    n_rows = int(full_hist.shape[0])
    eff_tail = min(n_rows, max_tail) if max_tail > 0 else n_rows
    histories: list[np.ndarray] = []
    futures: list[np.ndarray] | None = [] if fut_3d is not None else None
    items: list[dict[str, np.ndarray]] = []
    # Strict per-origin causal slicing: origin i ONLY ever sees rows <= origin_idx[i].
    for oi, raw_pos in enumerate(origin_idx.tolist()):
        end = int(raw_pos) + 1
        if end <= 0 or end > n_rows:
            raise IndexError(f"origin index {raw_pos} out of bounds for history length {n_rows}")
        start = max(0, end - eff_tail)
        h_i = np.ascontiguousarray(full_hist[start:end], dtype=np.float64)
        orig_len = int(h_i.shape[0])
        if full_time is not None and int(full_time.shape[0]) >= end:
            t_i = np.ascontiguousarray(full_time[start:end], dtype=np.int64).reshape(-1)
        else:
            t_i = np.arange(base_offset + start, base_offset + end, dtype=np.int64)
        seg_i = np.ascontiguousarray(full_seg[start:end], dtype=np.int64) if full_seg is not None else None
        if ctx_len > 0 and orig_len > ctx_len:
            h_i = np.ascontiguousarray(h_i[-ctx_len:], dtype=np.float64)
            t_i = np.ascontiguousarray(t_i[-ctx_len:], dtype=np.int64)
            if seg_i is not None:
                seg_i = np.ascontiguousarray(seg_i[-ctx_len:], dtype=np.int64)
        histories.append(h_i)
        arrs_i: dict[str, np.ndarray] = {history_key: h_i}
        arrs_i.setdefault("history_tail", h_i)
        arrs_i.setdefault("history", h_i)
        arrs_i.setdefault("values", h_i)
        arrs_i["history_len"] = np.array([orig_len], dtype=np.int64)
        arrs_i["time"] = t_i
        if fut_3d is not None:
            f_i = np.ascontiguousarray(fut_3d[oi], dtype=np.float64)
            assert futures is not None
            futures.append(f_i)
            arrs_i["future"] = f_i
            arrs_i["future_covariates"] = f_i
        if seg_i is not None:
            arrs_i["segment_id"] = seg_i
        items.append(arrs_i)

    if callable(predict_batch_fn):
        raw_batch = _call_predict_batch(
            predict_batch_fn, weights_path, items, histories, futures, manifest, spec
        )
        fc_batch, eff_targets, eff_horizons = _coerce_batch_output(raw_batch, n_orig, targets, horizons)
        return (
            fc_batch,
            {"targets": eff_targets, "horizons": eff_horizons, "count": n_orig, "used_predict_batch": True},
        )

    rows: list[np.ndarray] = []
    eff_targets = list(targets)
    eff_horizons = list(horizons)
    for arrs_i in items:
        out_i = _call_predict(predict_fn, weights_path, arrs_i, manifest, spec)
        r_i, eff_targets, eff_horizons = _coerce_origin_output(out_i, eff_targets, eff_horizons)
        rows.append(r_i)
    fc_batch = np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.float64)
    return (
        fc_batch,
        {"targets": eff_targets, "horizons": eff_horizons, "count": n_orig, "used_predict_batch": False},
    )


def _run_items_batch(
    predict_fn: Any,
    predict_batch_fn: Any,
    weights_path: str,
    manifest: dict[str, Any],
    arrays: dict[str, np.ndarray],
    msg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    items_meta = list(msg.get("items") or ())
    top_spec = msg.get("spec") if isinstance(msg.get("spec"), Mapping) else {}
    n_items = len(items_meta)
    if n_items == 0:
        return {"output_kind": "forecasts", "count": 0, "forecasts_batch": []}, {}
    item_arrs_list: list[dict[str, np.ndarray]] = []
    item_specs_list: list[dict[str, Any]] = []
    for idx, imeta in enumerate(items_meta):
        pfx = f"b{idx}__"
        sub_arrs: dict[str, np.ndarray] = {}
        for sk in (imeta.get("keys") or ()):
            kfull = f"{pfx}{sk}"
            if kfull in arrays:
                sub_arrs[str(sk)] = arrays[kfull]
        item_arrs_list.append(sub_arrs)
        sub_sp = imeta.get("spec") if isinstance(imeta.get("spec"), Mapping) else top_spec
        item_specs_list.append(dict(sub_sp) if isinstance(sub_sp, Mapping) else {})

    # Fast path: invoke model_def.predict_batch in ONE call when available & specs are uniform.
    if callable(predict_batch_fn) and all(sp == item_specs_list[0] for sp in item_specs_list):
        sp0 = item_specs_list[0]
        histories: list[np.ndarray] = []
        has_all_hist = True
        for sub_a in item_arrs_list:
            h_ref = sub_a.get("history_tail")
            if h_ref is None:
                h_ref = sub_a.get("values")
            if h_ref is None:
                h_ref = sub_a.get("history")
            if h_ref is None or np.asarray(h_ref).ndim != 2:
                has_all_hist = False
                break
            histories.append(np.asarray(h_ref, dtype=np.float64))
        if has_all_hist:
            has_any_fut = any(("future" in sub_a or "future_covariates" in sub_a) for sub_a in item_arrs_list)
            futs: list[np.ndarray] | None = None
            if has_any_fut and all(("future" in sub_a or "future_covariates" in sub_a) for sub_a in item_arrs_list):
                futs = [
                    np.asarray(sub_a.get("future", sub_a.get("future_covariates")), dtype=np.float64)
                    for sub_a in item_arrs_list
                ]
            targets0 = [str(t) for t in (sp0.get("targets") or ())]
            horizons0 = [int(h) for h in (sp0.get("horizons") or (1,))]
            raw_b = _call_predict_batch(
                predict_batch_fn, weights_path, item_arrs_list, histories, futs, manifest, sp0
            )
            fc_b, eff_t, eff_h = _coerce_batch_output(raw_b, n_items, targets0, horizons0)
            fc_list = [
                _json_safe_forecasts({
                    eff_t[ti]: [float(x) for x in fc_b[oi, ti].tolist()]
                    for ti in range(len(eff_t))
                })
                for oi in range(n_items)
            ]
            return {
                "output_kind": "forecasts",
                "count": n_items,
                "targets": eff_t,
                "horizons": eff_h,
                "forecasts_batch": fc_list,
                "used_predict_batch": True,
            }, {}

    # Worker-side causal loop inside ONE RPC (zero per-origin host IPC overhead).
    fc_batch_out: list[dict[str, list[float | None]]] = []
    arr_batch_out: dict[str, np.ndarray] = {}
    all_fc = True
    for idx, (sub_a, sub_sp) in enumerate(zip(item_arrs_list, item_specs_list, strict=True)):
        out_i = _call_predict(predict_fn, weights_path, sub_a, manifest, sub_sp if sub_sp else None)
        if isinstance(out_i, Mapping):
            fc_batch_out.append(_json_safe_forecasts(out_i))
        else:
            all_fc = False
            arr_i = np.asarray(out_i)
            if arr_i.dtype == object:
                raise ValueError(f"model_def.predict item {idx} returned forbidden object array")
            arr_batch_out[f"pred_{idx}"] = arr_i
    if all_fc:
        return {
            "output_kind": "forecasts",
            "count": n_items,
            "forecasts_batch": fc_batch_out,
            "used_predict_batch": False,
        }, {}
    # Mixed outputs: convert any dict items to array or save all arrays cleanly.
    if fc_batch_out and arr_batch_out:
        raise ValueError("predict_items_batch received mixed dict and ndarray outputs across items")
    return {
        "output_kind": "array",
        "count": n_items,
        "used_predict_batch": False,
    }, arr_batch_out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", required=True)
    args = parser.parse_args()

    send = _open_rpc_sender()
    art_dir = Path(args.artifact_dir).resolve()
    _load_models_shim(art_dir)
    manifest = json.loads((art_dir / "manifest.json").read_text(encoding="utf-8"))
    weights_path = str((art_dir / manifest["weights_file"]).resolve())
    md_path = art_dir / "model_def.py"
    if not md_path.is_file():
        raise FileNotFoundError(f"missing model_def.py in {art_dir}")
    mod_spec = importlib.util.spec_from_file_location("_ecogym_model_def", str(md_path))
    if mod_spec is None or mod_spec.loader is None:
        raise RuntimeError(f"failed to load module spec from {md_path}")
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    predict_fn = getattr(mod, "predict", None)
    if not callable(predict_fn):
        raise AttributeError("model_def.py must define a callable predict(weights_path, arrays, manifest, spec)")
    predict_batch_fn = getattr(mod, "predict_batch", None)

    return _run_predict_rpc_loop(
        send,
        lambda arrays, msg: _call_predict(predict_fn, weights_path, arrays, manifest, msg.get("spec")),
        array_error_label="model_def.predict",
        stage_dense_handler=lambda arrays, msg: _run_stage_dense(
            predict_fn, predict_batch_fn, weights_path, manifest, arrays, msg
        ),
        items_batch_handler=lambda arrays, msg: _run_items_batch(
            predict_fn, predict_batch_fn, weights_path, manifest, arrays, msg
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
'''
)


_SANDBOX_CUSTOM_FIT_RUNNER = (
    r'''#!/usr/bin/env python3
"""Self-contained no-network single-task causal fit_custom_model runner."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import inspect
import json
import os
import shutil
import struct
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

os.environ["MPLBACKEND"] = "Agg"
_SDK_FILE = globals().get("__file__")
if _SDK_FILE:
    _SDK_DIR = str(Path(_SDK_FILE).resolve().parent)
    if _SDK_DIR not in sys.path:
        sys.path.insert(0, _SDK_DIR)

_ALLOWED_SUFFIXES = frozenset({".safetensors", ".npz", ".onnx"})
_DTYPE_TO_ST = {
    "float64": ("F64", "<f8"),
    "float32": ("F32", "<f4"),
    "float16": ("F16", "<f2"),
    "int64": ("I64", "<i8"),
    "int32": ("I32", "<i4"),
    "int16": ("I16", "<i2"),
    "int8": ("I8", "|i1"),
    "uint64": ("U64", "<u8"),
    "uint32": ("U32", "<u4"),
    "uint16": ("U16", "<u2"),
    "uint8": ("U8", "|u1"),
    "bool": ("BOOL", "|b1"),
}
'''
    + _SANDBOX_SHIM_LOADER_SNIPPET
    + r'''

def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
        arr = val.detach().cpu().numpy()
    else:
        arr = np.asarray(val)
    if arr.dtype == object:
        raise ValueError("object dtype tensor is forbidden in pickle-free custom model weights")
    return arr


def _save_safetensors(path: Path, tensors: Mapping[str, Any]) -> None:
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = _to_numpy(tensors[name])
        dt_name = arr.dtype.name
        if dt_name not in _DTYPE_TO_ST:
            raise ValueError(f"unsupported SafeTensors dtype {dt_name!r} for tensor {name!r}")
        st_code, le_dt = _DTYPE_TO_ST[dt_name]
        raw = np.ascontiguousarray(arr, dtype=le_dt).tobytes()
        end = offset + len(raw)
        header[str(name)] = {"dtype": st_code, "shape": list(arr.shape), "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((8 - (len(header_bytes) % 8)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(header_bytes)))
        stream.write(header_bytes)
        for chunk in chunks:
            stream.write(chunk)


def _detect_device() -> str:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _call_fit(
    fn: Any,
    history: np.ndarray,
    spec: dict[str, Any],
    future: Any,
    config: dict[str, Any],
    segment_id: Any = None,
) -> Any:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    param_names = {p.name for p in params}
    pos_count = sum(
        1 for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    seg_kw: dict[str, Any] = (
        {"segment_id": segment_id} if (segment_id is not None and "segment_id" in param_names) else {}
    )
    if has_var_pos or pos_count >= 4:
        return fn(history, spec, future, config, **seg_kw)
    kwargs: dict[str, Any] = dict(seg_kw)
    if pos_count == 3:
        if "config" in param_names or has_var_kw:
            kwargs["config"] = config
        if "future" in param_names:
            return fn(history, spec, future=future, **kwargs)
        if "config" in param_names:
            return fn(history, spec, config, **seg_kw)
        return fn(history, spec, future, **seg_kw)
    if pos_count == 2:
        if "future" in param_names or has_var_kw:
            kwargs["future"] = future
        if "config" in param_names or has_var_kw:
            kwargs["config"] = config
        return fn(history, spec, **kwargs)
    return fn(history, spec, future, config, **seg_kw)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", required=True)
    parser.add_argument("--input-npz", required=True)
    parser.add_argument("--meta-json", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = out_dir.parent.resolve()

    _load_models_shim(Path(args.script).resolve().parent)

    mod_spec = importlib.util.spec_from_file_location("_ecogym_custom_model", str(args.script))
    if mod_spec is None or mod_spec.loader is None:
        raise RuntimeError(f"failed to load custom script {args.script}")
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    fit_fn = getattr(mod, "fit", None) or getattr(mod, "train", None)
    if not callable(fit_fn):
        raise AttributeError(
            "fit_custom_model script must define callable fit(history, spec, future=None, config=None)"
        )
    if not callable(getattr(mod, "predict", None)):
        raise AttributeError(
            "fit_custom_model script must define callable predict(weights, history, spec, future=None)"
        )

    with np.load(Path(args.input_npz), allow_pickle=False) as loaded:
        arrays = {k: loaded[k].copy() for k in loaded.files}
    req_meta = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
    spec = dict(req_meta.get("spec") or {})
    config = dict(req_meta.get("config") or {})
    device_used = _detect_device()
    config.setdefault("device", device_used)
    history = arrays["history"]
    future = arrays.get("future")
    segment_id = arrays.get("segment_id")

    res = _call_fit(fit_fn, history, spec, future, config, segment_id=segment_id)
    extra_meta: dict[str, Any] = {}
    weights_obj = res
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], Mapping):
        weights_obj, extra_meta = res[0], dict(res[1])

    if isinstance(weights_obj, Mapping):
        w_name = "weights.safetensors"
        _save_safetensors(out_dir / w_name, weights_obj)
    elif isinstance(weights_obj, (str, Path)):
        src = Path(weights_obj).resolve()
        if not src.is_file() or src.is_symlink() or not src.is_relative_to(work_root):
            raise ValueError("returned weights path must be a regular file inside work_dir")
        if src.suffix.lower() not in _ALLOWED_SUFFIXES:
            raise ValueError(f"forbidden weights format {src.suffix!r}; allowed {sorted(_ALLOWED_SUFFIXES)}")
        w_name = src.name
        if src != (out_dir / w_name).resolve():
            shutil.copyfile(src, out_dir / w_name)
    else:
        raise TypeError(
            "fit() must return dict[str, np.ndarray], (dict[str, np.ndarray], meta_dict), "
            f"or a path to .safetensors/.npz/.onnx, got {type(weights_obj).__name__}"
        )

    (out_dir / "meta.json").write_text(json.dumps(extra_meta, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "fit_result.json").write_text(
        json.dumps({"ok": True, "weights_file": w_name, "device_used": device_used}) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
)


_SANDBOX_CUSTOM_PREDICT_RUNNER = (
    r'''#!/usr/bin/env python3
"""Self-contained no-network single-task causal predict_custom_model runner."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import inspect
import json
import math
import os
import struct
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

os.environ["MPLBACKEND"] = "Agg"
_SDK_FILE = globals().get("__file__")
if _SDK_FILE:
    _SDK_DIR = str(Path(_SDK_FILE).resolve().parent)
    if _SDK_DIR not in sys.path:
        sys.path.insert(0, _SDK_DIR)

_ST_TO_DTYPE = {
    "F64": "<f8", "F32": "<f4", "F16": "<f2",
    "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "|i1",
    "U64": "<u8", "U32": "<u4", "U16": "<u2", "U8": "|u1",
    "BOOL": "|b1",
}
'''
    + _SANDBOX_NPZ_RPC_SNIPPET
    + r'''

def _load_safetensors(path: Path) -> dict[str, np.ndarray]:
    data = path.read_bytes()
    header_len = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    payload_start = 8 + header_len
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        np_dt = np.dtype(_ST_TO_DTYPE[info["dtype"]])
        lo, hi = info["data_offsets"]
        buf = memoryview(data)[payload_start + lo : payload_start + hi]
        tensors[name] = np.frombuffer(buf, dtype=np_dt).reshape(tuple(info["shape"])).copy()
    return tensors


def _call_predict(
    fn: Any,
    weights_arg: Any,
    history: np.ndarray,
    spec: Any,
    future: Any,
    meta: dict[str, Any],
    segment_id: Any = None,
) -> Any:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    pos_params = [
        p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    kwonly_names = {p.name for p in params if p.kind == inspect.Parameter.KEYWORD_ONLY}
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    pos_names = {p.name for p in pos_params}

    if has_var_pos or len(pos_params) > 5:
        kw: dict[str, Any] = {}
        if "future" in kwonly_names:
            kw["future"] = future
        if "meta" in kwonly_names:
            kw["meta"] = meta
        if segment_id is not None and "segment_id" in kwonly_names:
            kw["segment_id"] = segment_id
        return fn(weights_arg, history, spec, future, meta, **kw)

    default_slots = (weights_arg, history, spec, future, meta)
    named_values = {
        "spec": spec,
        "future": future,
        "meta": meta,
        "segment_id": segment_id,
    }
    pos_args: list[Any] = []
    bound_keys: set[str] = set()
    for idx, p in enumerate(pos_params):
        if idx >= 2 and p.name in named_values and p.name not in bound_keys:
            pos_args.append(named_values[p.name])
            bound_keys.add(p.name)
        else:
            pos_args.append(default_slots[idx])
            if idx == 2:
                bound_keys.add("spec")
            elif idx == 3:
                bound_keys.add("future")
            elif idx == 4:
                bound_keys.add("meta")

    kwargs: dict[str, Any] = {}
    if "spec" in kwonly_names and "spec" not in bound_keys:
        kwargs["spec"] = spec
    if ("future" in kwonly_names or has_var_kw) and "future" not in pos_names and "future" not in bound_keys:
        kwargs["future"] = future
    if ("meta" in kwonly_names or has_var_kw) and "meta" not in pos_names and "meta" not in bound_keys:
        kwargs["meta"] = meta
    if segment_id is not None and "segment_id" in kwonly_names and "segment_id" not in bound_keys:
        kwargs["segment_id"] = segment_id

    if len(pos_params) >= 2:
        return fn(*pos_args, **kwargs)
    return fn(weights_arg, history, spec, future)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--weights-file", required=True)
    args = parser.parse_args()

    send = _open_rpc_sender()
    art_dir = Path(args.artifact_dir).resolve()
    _load_models_shim(art_dir)
    weights_path = (art_dir / args.weights_file).resolve()
    meta_path = art_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    script_path = art_dir / "custom_model.py"
    mod_spec = importlib.util.spec_from_file_location("_ecogym_custom_model", str(script_path))
    if mod_spec is None or mod_spec.loader is None:
        raise RuntimeError(f"failed to load custom script from {script_path}")
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    predict_fn = getattr(mod, "predict", None)
    if not callable(predict_fn):
        raise AttributeError("custom model script must define callable predict(...)")

    sig_params = list(inspect.signature(predict_fn).parameters.values())
    first_param_name = sig_params[0].name if sig_params else "weights"
    if first_param_name == "weights_path" or weights_path.suffix.lower() == ".onnx":
        weights_arg: Any = str(weights_path)
    elif weights_path.suffix.lower() == ".safetensors":
        weights_arg = _load_safetensors(weights_path)
    elif weights_path.suffix.lower() == ".npz":
        weights_arg = _load_npz(weights_path)
    else:
        weights_arg = str(weights_path)

    return _run_predict_rpc_loop(
        send,
        lambda arrays, msg: _call_predict(
            predict_fn,
            weights_arg,
            arrays["history"],
            msg.get("spec") or {},
            arrays.get("future"),
            meta,
            segment_id=arrays.get("segment_id"),
        ),
        array_error_label="custom predict",
    )


if __name__ == "__main__":
    raise SystemExit(main())
'''
)


class _SandboxedInferenceWorker(_SubprocessWorkerMixin):
    """Resident no-network sandboxed subprocess confined via ``sandbox.confine_model_inference``."""

    _shutdown_wait_seconds = 2.0

    def __init__(
        self,
        *,
        python_exe: Path,
        ro_files: Mapping[str, Path | bytes],
        runner_filename: str,
        extra_args: Sequence[str],
        allow_gpu: bool,
        prefix: str = "ecogym-sbox-infer-",
    ) -> None:
        self._python_exe = Path(python_exe)
        self._runner_filename = runner_filename
        self._extra_args = list(extra_args)
        self._allow_gpu = bool(allow_gpu)
        self._scratch_parent = _sandbox.scratch_root()
        self._base_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=self._scratch_parent))
        self._ro_dir = _stage_readonly_dir(self._base_dir / "ro_artifact", ro_files)
        self._work_dir = self._base_dir / "work"
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._profile_path = self._base_dir / "infer.sb"
        self._init_subprocess_state(stderr_maxlen=64)
        self.resolved_device: str = ""
        self._closed = False

    def _read_line_bounded(
        self, stream: Any, *, timeout: float, cancel: threading.Event | None = None
    ) -> tuple[bool, bytes | Exception | None]:
        return _read_pipe_line_bounded(
            stream,
            self._stdout_buf,
            timeout=timeout,
            cancel=cancel,
            on_cancel=lambda: self._kill_locked(force=True, graceful=True),
            cancel_msg="sandboxed inference call cancelled",
            poll_interval=0.1,
        )

    def _start_locked(self, *, timeout: float, cancel: threading.Event | None) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                return
            self._kill_locked()
        self._stdout_buf.clear()
        with self._stderr_lock:
            self._stderr_tail.clear()
        rt = _sandbox_runtime_for(self._python_exe)
        env = _ensure_offline_acquired_env(_sandbox.custom_trainer_env(self._work_dir, allow_gpu=self._allow_gpu))
        argv = [
            str(self._python_exe),
            "-I",
            "-B",
            str(self._ro_dir / self._runner_filename),
            "--artifact-dir",
            str(self._ro_dir),
            *self._extra_args,
        ]
        cmd = _sandbox.confine_model_inference(
            self._work_dir,
            self._ro_dir,
            rt,
            self._profile_path,
            argv,
            allow_gpu=self._allow_gpu,
        )
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self._work_dir),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        assert self._proc.stdout is not None
        if self._proc.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(self._proc.stderr,),
                daemon=True,
                name="ecogym-sbox-infer-stderr",
            )
            self._stderr_thread.start()
        done, ready = self._read_line_bounded(self._proc.stdout, timeout=min(max(1.0, timeout), 60.0), cancel=cancel)
        if not done:
            err = self._recent_stderr(500)
            self._kill_locked(force=True)
            raise TimeoutError(f"sandboxed inference worker startup timed out{f': {err}' if err else ''}")
        if not ready or isinstance(ready, Exception):
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=0.5)
            err = self._recent_stderr(600)
            self._kill_locked()
            raise RuntimeError(f"sandboxed inference worker failed to start: {err}")
        parsed = json.loads(ready.decode("utf-8"))
        if parsed.get("op") != "ready":
            self._kill_locked()
            raise RuntimeError(f"unexpected sandboxed inference handshake: {parsed!r}")
        self.resolved_device = _normalize_device_label(parsed.get("device_used") or parsed.get("device"))

    def predict(
        self,
        arrays: Mapping[str, np.ndarray],
        *,
        spec: Mapping[str, Any] | None = None,
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        eff_timeout = max(1.0, float(timeout))
        deadline = time.monotonic() + eff_timeout
        with self._lock:
            if self._closed:
                raise RuntimeError("sandboxed inference worker is closed")
            call_id = uuid.uuid4().hex[:12]
            req_path = self._work_dir / f"req_{call_id}.npz"
            resp_path = self._work_dir / f"resp_{call_id}.npz"
            try:
                _save_npz_safe(req_path, arrays)
                _sandbox.prepare_workspace_tree(req_path)
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(f"sandboxed inference timed out after {eff_timeout:.1f}s")
                self._start_locked(timeout=rem, cancel=cancel)
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                envelope = {
                    "id": call_id,
                    "op": "predict",
                    "req_ipc": str(req_path),
                    "resp_ipc": str(resp_path),
                    "spec": jsonable(dict(spec)) if spec else None,
                }
                self._proc.stdin.write((json.dumps(envelope, allow_nan=False) + "\n").encode("utf-8"))
                self._proc.stdin.flush()
                read_rem = deadline - time.monotonic()
                if read_rem <= 0.0:
                    self._kill_locked(force=True)
                    raise TimeoutError(f"sandboxed inference timed out after {eff_timeout:.1f}s")
                done, raw = self._read_line_bounded(self._proc.stdout, timeout=max(0.5, read_rem), cancel=cancel)
                if not done:
                    self._kill_locked(force=True)
                    raise TimeoutError(f"sandboxed inference timed out after {eff_timeout:.1f}s")
                if not raw or isinstance(raw, Exception):
                    err = self._recent_stderr(600)
                    self._kill_locked()
                    raise RuntimeError(f"sandboxed inference worker crashed{f': {err}' if err else ''}")
                parsed = json.loads(raw.decode("utf-8"))
                if parsed.get("id") != call_id:
                    self._kill_locked(force=True)
                    raise RuntimeError(
                        f"sandboxed inference protocol desync: expected id {call_id!r}, got {parsed.get('id')!r}"
                    )
                if not parsed.get("ok"):
                    raise RuntimeError(str(parsed.get("error") or "sandboxed inference failed"))
                res = dict(parsed.get("result") or {})
                out_arrays: dict[str, np.ndarray] = {}
                if res.get("output_kind") in ("array", "forecasts_batch") and resp_path.exists():
                    if resp_path.is_symlink() or not resp_path.is_file():
                        raise PermissionError("sandboxed inference produced non-regular or symlink resp_ipc")
                    out_arrays = _load_untrusted_ipc_npz(resp_path)
                return res, out_arrays
            finally:
                for p in (req_path, resp_path):
                    if p.exists():
                        with contextlib.suppress(OSError):
                            p.unlink()

    def predict_stage_dense(
        self,
        arrays: Mapping[str, np.ndarray],
        *,
        spec: Mapping[str, Any] | None = None,
        max_tail: int = 0,
        base_offset: int = 0,
        history_key: str = "history_tail",
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Execute a strictly-causal batched stage warmup inside ONE confined sandbox worker RPC."""

        eff_timeout = max(1.0, float(timeout))
        deadline = time.monotonic() + eff_timeout
        with self._lock:
            if self._closed:
                raise RuntimeError("sandboxed inference worker is closed")
            call_id = uuid.uuid4().hex[:12]
            req_path = self._work_dir / f"req_sd_{call_id}.npz"
            resp_path = self._work_dir / f"resp_sd_{call_id}.npz"
            try:
                _save_npz_safe(req_path, arrays)
                _sandbox.prepare_workspace_tree(req_path)
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(f"sandboxed stage_dense inference timed out after {eff_timeout:.1f}s")
                self._start_locked(timeout=rem, cancel=cancel)
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                envelope = {
                    "id": call_id,
                    "op": "predict_stage_dense",
                    "req_ipc": str(req_path),
                    "resp_ipc": str(resp_path),
                    "spec": jsonable(dict(spec)) if spec else None,
                    "max_tail": int(max_tail),
                    "base_offset": int(base_offset),
                    "history_key": str(history_key or "history_tail"),
                }
                self._proc.stdin.write((json.dumps(envelope, allow_nan=False) + "\n").encode("utf-8"))
                self._proc.stdin.flush()
                read_rem = deadline - time.monotonic()
                if read_rem <= 0.0:
                    self._kill_locked(force=True)
                    raise TimeoutError(f"sandboxed stage_dense inference timed out after {eff_timeout:.1f}s")
                done, raw = self._read_line_bounded(self._proc.stdout, timeout=max(0.5, read_rem), cancel=cancel)
                if not done:
                    self._kill_locked(force=True)
                    raise TimeoutError(f"sandboxed stage_dense inference timed out after {eff_timeout:.1f}s")
                if not raw or isinstance(raw, Exception):
                    err = self._recent_stderr(600)
                    self._kill_locked()
                    raise RuntimeError(f"sandboxed stage_dense worker crashed{f': {err}' if err else ''}")
                parsed = json.loads(raw.decode("utf-8"))
                if parsed.get("id") != call_id:
                    self._kill_locked(force=True)
                    raise RuntimeError(
                        f"sandboxed inference protocol desync: expected id {call_id!r}, got {parsed.get('id')!r}"
                    )
                if not parsed.get("ok"):
                    raise RuntimeError(str(parsed.get("error") or "sandboxed stage_dense inference failed"))
                res = dict(parsed.get("result") or {})
                out_arrays: dict[str, np.ndarray] = {}
                if resp_path.exists():
                    if resp_path.is_symlink() or not resp_path.is_file():
                        raise PermissionError("sandboxed stage_dense produced non-regular or symlink resp_ipc")
                    out_arrays = _load_untrusted_ipc_npz(resp_path)
                return res, out_arrays
            finally:
                for p in (req_path, resp_path):
                    if p.exists():
                        with contextlib.suppress(OSError):
                            p.unlink()

    def predict_items_batch(
        self,
        arrays: Mapping[str, np.ndarray],
        *,
        items: Sequence[Mapping[str, Any]],
        spec: Mapping[str, Any] | None = None,
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Execute a multi-item batch inside ONE confined sandbox worker RPC."""

        eff_timeout = max(1.0, float(timeout))
        deadline = time.monotonic() + eff_timeout
        with self._lock:
            if self._closed:
                raise RuntimeError("sandboxed inference worker is closed")
            call_id = uuid.uuid4().hex[:12]
            req_path = self._work_dir / f"req_ib_{call_id}.npz"
            resp_path = self._work_dir / f"resp_ib_{call_id}.npz"
            try:
                _save_npz_safe(req_path, arrays)
                _sandbox.prepare_workspace_tree(req_path)
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(f"sandboxed items_batch inference timed out after {eff_timeout:.1f}s")
                self._start_locked(timeout=rem, cancel=cancel)
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                envelope = {
                    "id": call_id,
                    "op": "predict_items_batch",
                    "req_ipc": str(req_path),
                    "resp_ipc": str(resp_path),
                    "items": [jsonable(dict(im)) for im in items],
                    "spec": jsonable(dict(spec)) if spec else None,
                }
                self._proc.stdin.write((json.dumps(envelope, allow_nan=False) + "\n").encode("utf-8"))
                self._proc.stdin.flush()
                read_rem = deadline - time.monotonic()
                if read_rem <= 0.0:
                    self._kill_locked(force=True)
                    raise TimeoutError(f"sandboxed items_batch inference timed out after {eff_timeout:.1f}s")
                done, raw = self._read_line_bounded(self._proc.stdout, timeout=max(0.5, read_rem), cancel=cancel)
                if not done:
                    self._kill_locked(force=True)
                    raise TimeoutError(f"sandboxed items_batch inference timed out after {eff_timeout:.1f}s")
                if not raw or isinstance(raw, Exception):
                    err = self._recent_stderr(600)
                    self._kill_locked()
                    raise RuntimeError(f"sandboxed items_batch worker crashed{f': {err}' if err else ''}")
                parsed = json.loads(raw.decode("utf-8"))
                if parsed.get("id") != call_id:
                    self._kill_locked(force=True)
                    raise RuntimeError(
                        f"sandboxed inference protocol desync: expected id {call_id!r}, got {parsed.get('id')!r}"
                    )
                if not parsed.get("ok"):
                    raise RuntimeError(str(parsed.get("error") or "sandboxed items_batch inference failed"))
                res = dict(parsed.get("result") or {})
                out_arrays: dict[str, np.ndarray] = {}
                if resp_path.exists():
                    if resp_path.is_symlink() or not resp_path.is_file():
                        raise PermissionError("sandboxed items_batch produced non-regular or symlink resp_ipc")
                    out_arrays = _load_untrusted_ipc_npz(resp_path)
                return res, out_arrays
            finally:
                for p in (req_path, resp_path):
                    if p.exists():
                        with contextlib.suppress(OSError):
                            p.unlink()

    def stop(self) -> None:
        with self._lock:
            self._closed = True
            self._kill_locked()
        _cleanup_readonly_tree(self._base_dir, self._scratch_parent)


class _HttpSession:
    __slots__ = ("cancel", "context", "session_id")

    def __init__(self, context: ModelToolsContext | None, cancel: threading.Event | None, session_id: str) -> None:
        self.context = context
        self.cancel = cancel
        self.session_id = session_id


_TSFM_BATCH1_STORM_THRESHOLD = 16


def _resolve_tsfm_future_mask_spec(
    params: Mapping[str, Any] | None,
    spec: Mapping[str, Any] | None,
    future_columns: Sequence[str] = (),
    *,
    extra: Any = None,
) -> tuple[list[str], dict[str, list[str]]]:
    """Resolve global or per-target ``mask_future_columns`` + ``mask_future_roles``.

    Returns ``(global_masked, per_target_masked)`` where ``global_masked`` is the sorted list of
    future columns masked for EVERY target (safely droppable across all targets before hashing/worker
    dispatch) and ``per_target_masked`` maps each target name to its additional target-specific
    masked future columns.
    """

    global_set: set[str] = set()
    target_sets: dict[str, set[str]] = {}

    def _ingest_mask(raw: Any) -> None:
        if raw is None:
            return
        if isinstance(raw, Mapping):
            for k, v in raw.items():
                tk = str(k or "").strip()
                if not tk:
                    continue
                cols_k = set(_canonical_mask_future_columns(v))
                if tk == "*":
                    global_set.update(cols_k)
                else:
                    target_sets.setdefault(tk, set()).update(cols_k)
        else:
            global_set.update(_canonical_mask_future_columns(raw))

    _ingest_mask(extra)
    raw_roles: list[str] = []
    if isinstance(params, Mapping):
        for k in ("masked_future_columns", "mask_future_columns"):
            if params.get(k) is not None:
                _ingest_mask(params.get(k))
        r_val = params.get("mask_future_roles")
        if isinstance(r_val, str):
            raw_roles = [r_val]
        elif isinstance(r_val, (Sequence, set, frozenset)):
            raw_roles = [str(r) for r in r_val if str(r or "").strip()]
    if raw_roles:
        target_roles = {canonical_role(r) for r in raw_roles if str(r or "").strip()}
        raw_role_names = {str(r).strip().lower() for r in raw_roles if str(r or "").strip()}
        role_by_col: dict[str, str] = {}
        known_fcols: list[str] = [str(c) for c in future_columns if str(c).strip()]
        pairings: dict[str, str] = {}
        if isinstance(spec, Mapping):
            for entry in spec.get("columns") or ():
                if isinstance(entry, Mapping) and entry.get("name"):
                    role_by_col[str(entry["name"])] = str(entry.get("role") or "")
            for entry in spec.get("known_future_specs") or ():
                if isinstance(entry, Mapping) and entry.get("name"):
                    fname = str(entry["name"])
                    if fname not in known_fcols:
                        known_fcols.append(fname)
                    if entry.get("role"):
                        role_by_col[fname] = str(entry["role"])
            for col in spec.get("known_future_columns") or ():
                cname = str(col).strip()
                if cname and cname not in known_fcols:
                    known_fcols.append(cname)
            raw_pairings = spec.get("future_pairings")
            if isinstance(raw_pairings, Mapping):
                pairings = {str(k): str(v) for k, v in raw_pairings.items()}
        check_cols = known_fcols if known_fcols else list(role_by_col.keys())
        for cname in check_cols:
            raw_r = role_by_col.get(cname, "")
            if not raw_r and cname in pairings:
                raw_r = role_by_col.get(pairings[cname], "")
            if not raw_r:
                continue
            if canonical_role(raw_r) in target_roles or str(raw_r).strip().lower() in raw_role_names:
                global_set.add(cname)

    if not target_sets:
        return sorted(global_set), {}

    spec_targets = (
        [str(t).strip() for t in (spec.get("targets") or ()) if str(t).strip()]
        if isinstance(spec, Mapping)
        else []
    )
    if spec_targets:
        full_by_t = {t: set(global_set) | target_sets.get(t, set()) for t in spec_targets}
        common = set.intersection(*full_by_t.values())
        residual = {
            t: sorted(full_by_t[t] - common)
            for t in sorted(spec_targets)
            if full_by_t[t] - common
        }
        return sorted(common), residual

    residual = {
        t: sorted(cols - global_set)
        for t, cols in sorted(target_sets.items())
        if cols - global_set
    }
    return sorted(global_set), residual


def _filter_per_target_future_mask(
    per_target_masked: Mapping[str, Sequence[str]],
    kept_future_columns: Sequence[str],
    *,
    has_future: bool,
) -> dict[str, list[str]]:
    """Canonicalize residual per-target mask against surviving ``kept_future_columns``."""

    if not has_future or not per_target_masked:
        return {}
    kept_set = {str(c).strip() for c in kept_future_columns if str(c).strip()}
    out: dict[str, list[str]] = {}
    for t in sorted(per_target_masked):
        t_clean = str(t or "").strip()
        if not t_clean:
            continue
        cols = sorted(
            {
                str(c).strip()
                for c in per_target_masked[t]
                if str(c).strip() and (not kept_set or str(c).strip() in kept_set)
            }
        )
        if cols:
            out[t_clean] = cols
    return out


def _pack_tsfm_mask_param(
    global_masked: Sequence[str],
    per_target_masked: Mapping[str, Sequence[str]],
) -> list[str] | dict[str, list[str]] | None:
    """Pack canonical global/per-target mask for ``params['masked_future_columns']``."""

    g_list = sorted({str(c).strip() for c in global_masked if str(c).strip()})
    if not per_target_masked:
        return g_list if g_list else None
    g_set = set(g_list)
    packed: dict[str, list[str]] = {}
    if g_list:
        packed["*"] = g_list
    for t in sorted(per_target_masked):
        t_clean = str(t or "").strip()
        if not t_clean:
            continue
        cols_t = sorted(g_set | {str(c).strip() for c in per_target_masked[t] if str(c).strip()})
        if cols_t:
            packed[t_clean] = cols_t
    return packed if packed else None


def _resolve_tsfm_masked_future_columns(
    params: Mapping[str, Any] | None,
    spec: Mapping[str, Any] | None,
    future_columns: Sequence[str] = (),
    *,
    extra: Any = None,
) -> list[str]:
    """Resolve explicit column names and role masks into a canonical sorted list of globally masked future columns."""

    global_masked, _ = _resolve_tsfm_future_mask_spec(params, spec, future_columns, extra=extra)
    return global_masked


def _apply_tsfm_future_column_mask(
    fut_arr: np.ndarray | None,
    col_map_arr: np.ndarray | None,
    future_columns: Sequence[str],
    masked_columns: Sequence[str],
) -> tuple[np.ndarray | None, np.ndarray | None, list[str]]:
    """Drop ``masked_columns`` cleanly from ``fut_arr`` (2D or 3D), ``col_map_arr``, and ``future_columns``."""

    fcols = [str(c) for c in future_columns]
    if fut_arr is None or not masked_columns:
        return fut_arr, col_map_arr, fcols
    mask_set = {str(c).strip() for c in masked_columns if str(c).strip()}
    if not mask_set:
        return fut_arr, col_map_arr, fcols
    n_f = int(fut_arr.shape[-1])
    keep_idx = [
        j
        for j in range(n_f)
        if (fcols[j] if j < len(fcols) else f"__future_col_{j}") not in mask_set
    ]
    if len(keep_idx) == n_f:
        return fut_arr, col_map_arr, fcols
    if not keep_idx:
        return None, None, []
    kept_arr = np.ascontiguousarray(fut_arr[..., keep_idx], dtype=np.float64)
    kept_cols = [fcols[j] for j in keep_idx if j < len(fcols)]
    kept_map = (
        np.asarray(col_map_arr[keep_idx], dtype=np.int32)
        if (col_map_arr is not None and col_map_arr.size >= max(keep_idx) + 1)
        else col_map_arr
    )
    return kept_arr, kept_map, kept_cols


class ModelBroker:
    """Trusted host-side orchestrator for pretrained model tools, causal trainers, and artifacts."""

    def __init__(
        self,
        *,
        device: str = "auto",
        cache: ModelCache | None = None,
        artifacts: ArtifactStore | None = None,
        python_executable: Path | str | None = None,
        worker_timeout: float = 300.0,
    ) -> None:
        self.device = str(device or "auto").strip().lower()
        self.cache = cache if cache is not None else ModelCache()
        self.artifacts = artifacts if artifacts is not None else ArtifactStore()
        self.worker_timeout = float(worker_timeout)
        self._explicit_python = Path(python_executable).expanduser() if python_executable is not None else None
        self._ipc_parent = Path(tempfile.gettempdir()).resolve()
        self._ipc_root = Path(tempfile.mkdtemp(prefix="ecogym-broker-ipc-", dir=self._ipc_parent))
        self._worker_lock = threading.Lock()
        self._cpu_pool = _ResidentWorkerPool(
            "cpu",
            lambda: _lane_pool_capacity("cpu"),
            lambda idx: self._make_resident_worker("cpu", idx),
            python_resolver=self._resolve_worker_python,
        )
        self._gpu_pool = _ResidentWorkerPool(
            "gpu",
            lambda: _lane_pool_capacity("gpu"),
            lambda idx: self._make_resident_worker("gpu", idx),
            python_resolver=self._resolve_worker_python,
        )
        self._gpu_fair_queue = _FairSlotQueue("gpu", lambda: _lane_pool_capacity("gpu"))
        self._gpu_timing_lock = threading.Lock()
        self._gpu_timing_totals: dict[str, float] = {
            "gpu_slot_wait_seconds": 0.0,
            "warmup_lock_wait_seconds": 0.0,
            "gpu_compute_seconds": 0.0,
        }
        self._tsfm_coalesce_lock = threading.Lock()
        self._tsfm_coalesce_cond = threading.Condition(self._tsfm_coalesce_lock)
        self._tsfm_open_batches: dict[tuple[Any, ...], _PendingTsfmBatch] = {}
        self._tsfm_max_coalesce_batch = 32
        self._tsfm_coalesce_micro_wait_seconds = _TSFM_COALESCE_MICRO_WAIT_SECONDS
        self._tsfm_recent_sessions: dict[str, float] = {}
        self._tsfm_coalesce_stats: dict[str, int] = {"batches": 0, "coalesced_items": 0, "dedup_hits": 0}
        self._stage_tsfm_chunk_origins = _STAGE_TSFM_CHUNK_ORIGINS
        self._resolved_gpu_device: str = ""
        self._handles_lock = threading.Lock()
        self._session_handles: dict[str, dict[str, dict[str, Any]]] = {}
        self._pending_close_sessions: dict[tuple[str, int], set[str]] = {}
        self._pending_recycle_lanes: set[str] = set()
        self._session_tsfm_batch1_misses: dict[str, int] = {}
        self._session_tsfm_auto_masks: dict[tuple[str, str, str], tuple[str, ...]] = {}

        self._warmup_lock = threading.Lock()
        self._stage_warmup_lru: collections.OrderedDict[tuple[str, str], np.ndarray] = collections.OrderedDict()
        self._stage_warmup_device: dict[tuple[str, str], str] = {}
        # lru_key -> (expires_at, error_msg, failed_timeout, model_id, stage, stage_key, is_timeout, failure_count)
        self._warmup_failures: dict[tuple[str, str], tuple[Any, ...]] = {}
        self._warmup_timeout_strikes: dict[tuple[str, str], int] = {}
        self._warmup_timeout_strike_meta: dict[tuple[str, str], tuple[str, str]] = {}
        self._warmup_inflight_lock = threading.Lock()
        self._warmup_inflight: dict[tuple[str, str], list[Any]] = {}
        # Zero-copy immutable stage matrix descriptors & precomputed warmup keys (eliminates
        # per-origin np.vstack + full-matrix SHA-256 rehashing on TSFM cache hits).
        self._stage_matrix_lock = threading.Lock()
        self._stage_matrix_lru: collections.OrderedDict[tuple[Any, ...], dict[str, Any]] = collections.OrderedDict()
        self._stage_matrix_cache_hits: int = 0
        self._stage_matrix_cache_misses: int = 0
        self._tsfm_single_pred_lock = threading.Lock()
        self._tsfm_single_pred_lru: collections.OrderedDict[tuple[str, str], tuple[np.ndarray, str]] = (
            collections.OrderedDict()
        )

        self._artifact_stage_warmup_lock = threading.Lock()
        self._artifact_stage_warmup_lru: collections.OrderedDict[
            tuple[str, str], dict[str, Any]
        ] = collections.OrderedDict()
        self._stage_dense_stats_lock = threading.Lock()
        self._stage_dense_hits: int = 0
        self._stage_dense_probe_hits: int = 0
        self._stage_dense_misses: dict[str, int] = {}
        self._gen_train_dedup_lock = threading.Lock()
        self._gen_train_dedup: dict[tuple[Any, ...], str] = {}
        self._gen_train_dedup_hits = 0
        self._hf_fallback_lock = threading.Lock()
        self._recorded_hf_fallbacks: set[str] = set()

        self._sandbox_infer_lock = threading.Lock()
        self._sandbox_infer_lru: collections.OrderedDict[
            tuple[Any, ...], _SandboxedInferenceWorker
        ] = collections.OrderedDict()
        self._sandbox_infer_in_use: dict[int, int] = {}
        self._sandbox_infer_retired: dict[int, _SandboxedInferenceWorker] = {}

        self._artifact_pred_lock = threading.Lock()
        self._artifact_pred_lru: collections.OrderedDict[
            str, tuple[dict[str, np.ndarray], dict[str, Any]]
        ] = collections.OrderedDict()
        self._artifact_batch_lock = threading.Lock()
        self._artifact_batch_lru: collections.OrderedDict[
            str, tuple[list[Any], dict[str, Any]]
        ] = collections.OrderedDict()
        self._handle_pred_lock = threading.Lock()
        self._handle_pred_lru: collections.OrderedDict[
            str, tuple[dict[str, np.ndarray], dict[str, Any]]
        ] = collections.OrderedDict()

        self._http_lock = threading.Lock()
        self._http_server: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._http_port: int | None = None
        self._http_sessions: dict[str, _HttpSession] = {}
        self._default_http_token: str | None = None
        self._closed = False

    def _resolve_worker_python(self) -> Path:
        if self._explicit_python is not None:
            return self._explicit_python
        resolved = resolve_model_python()
        if resolved is not None:
            return resolved
        return Path(sys.executable)

    def _make_resident_worker(self, lane: str, worker_idx: int) -> _ResidentWorker:
        eff_lane = "gpu" if lane == "gpu" else "cpu"
        worker_dev = self.device if eff_lane == "gpu" else "cpu"
        target_py = self._resolve_worker_python()
        return _ResidentWorker(
            target_py,
            worker_dev,
            self._ipc_root,
            on_reset=lambda _l=eff_lane, _i=worker_idx: self._clear_worker_session_handles(_l, _i),
            can_recycle=lambda _l=eff_lane, _i=worker_idx: not self._worker_has_active_handles(_l, _i),
        )

    @property
    def _worker(self) -> _ResidentWorker | None:
        return self._cpu_pool.primary_worker()

    @_worker.setter
    def _worker(self, value: _ResidentWorker | None) -> None:
        self._cpu_pool.set_primary_worker(value)

    @property
    def _gpu_worker(self) -> _ResidentWorker | None:
        return self._gpu_pool.primary_worker()

    @_gpu_worker.setter
    def _gpu_worker(self, value: _ResidentWorker | None) -> None:
        self._gpu_pool.set_primary_worker(value)

    def _pool_for_lane(self, lane: str) -> _ResidentWorkerPool:
        return self._gpu_pool if lane == "gpu" else self._cpu_pool

    def _clear_worker_session_handles(self, lane: str, worker_idx: int) -> None:
        eff_lane = "gpu" if lane == "gpu" else "cpu"
        widx = int(worker_idx)
        with self._handles_lock:
            for sid in list(self._session_handles):
                handles = self._session_handles[sid]
                for hid in list(handles):
                    rec = handles[hid]
                    if rec.get("kind") != "custom" and rec.get("lane", "cpu") == eff_lane and int(
                        rec.get("worker_idx", 0)
                    ) == widx:
                        handles.pop(hid, None)
                if not handles:
                    self._session_handles.pop(sid, None)
            self._pending_close_sessions.pop((eff_lane, widx), None)

    def _clear_lane_session_handles(self, lane: str) -> None:
        eff_lane = "gpu" if lane == "gpu" else "cpu"
        with self._handles_lock:
            for sid in list(self._session_handles):
                handles = self._session_handles[sid]
                for hid in list(handles):
                    if handles[hid].get("kind") != "custom" and handles[hid].get("lane", "cpu") == eff_lane:
                        handles.pop(hid, None)
                if not handles:
                    self._session_handles.pop(sid, None)
            for key in [k for k in self._pending_close_sessions if k[0] == eff_lane]:
                self._pending_close_sessions.pop(key, None)

    def _remember_handle(self, session_id: str, handle: str, record: dict[str, Any]) -> None:
        sid = str(session_id)
        lane = str(record.get("lane") or "cpu")
        widx = int(record.get("worker_idx", 0))
        with self._handles_lock:
            pending = self._pending_close_sessions.get((lane, widx))
            if pending is not None:
                pending.discard(sid)
            self._session_handles.setdefault(sid, {})[str(handle)] = {
                **record,
                "lane": lane,
                "worker_idx": widx,
            }

    def _get_handle_record(self, session_id: str, handle: str, *, kind: str) -> dict[str, Any] | None:
        with self._handles_lock:
            rec = self._session_handles.get(str(session_id), {}).get(str(handle))
            if rec is None or rec.get("kind") != kind:
                return None
            return dict(rec)

    @staticmethod
    def _validate_model_interface(model_id: str, op: str) -> None:
        spec = ALL_MODEL_TOOLS.get(model_id)
        if spec is None:
            raise ValueError(f"unknown model_id {model_id!r} for {op}")
        if not spec.supported:
            raise ValueError(spec.unsupported_reason or f"model {model_id!r} is experimental and not supported")
        if op == "forecast_tsfm" and spec.interface != "tsfm":
            raise ValueError(f"model {model_id!r} (interface={spec.interface!r}) cannot be used with forecast_tsfm")
        if op == "fit_tabular" and spec.interface != "tabular":
            raise ValueError(f"model {model_id!r} (interface={spec.interface!r}) cannot be used with fit_tabular")
        if op == "fit_sequence" and spec.interface != "sequence" and model_id != "builtin_ridge_mlp":
            raise ValueError(f"model {model_id!r} (interface={spec.interface!r}) cannot be used with fit_sequence")

    @staticmethod
    def _artifact_policy(
        context: ModelToolsContext | None,
    ) -> tuple[bool, Sequence[str] | None, Sequence[str] | None]:
        if context is None:
            return True, None, None
        allowed = getattr(context, "allowed_train_tasks", ()) or ()
        forbidden = getattr(context, "forbidden_tasks", ()) or ()
        return True, (allowed if allowed else None), (forbidden if forbidden else None)

    def _list_compliant_artifacts(
        self,
        art_store: ArtifactStore,
        context: ModelToolsContext | None,
        *,
        include_unsafe: bool = False,
    ) -> list[dict[str, Any]]:
        req_prefix, allowed_tasks, forbidden_tasks = self._artifact_policy(context)

        def _opt_finite_float(val: Any) -> float | None:
            if val is None or isinstance(val, bool):
                return None
            try:
                fv = float(val)
            except (TypeError, ValueError):
                return None
            return fv if math.isfinite(fv) else None

        def _opt_bool(val: Any) -> bool | None:
            return val if isinstance(val, bool) else None

        out: list[dict[str, Any]] = []
        for item in art_store.list():
            dig = str(item.get("digest") or "")
            if not dig:
                continue
            try:
                art_store.verify(
                    dig,
                    allowed_tasks=allowed_tasks,
                    forbidden_tasks=forbidden_tasks,
                    require_prefix_stage=req_prefix,
                )
            except ArtifactError:
                continue
            metrics = item.get("metrics") if isinstance(item.get("metrics"), Mapping) else {}
            cfg = item.get("config") if isinstance(item.get("config"), Mapping) else {}
            fschema = item.get("feature_schema") if isinstance(item.get("feature_schema"), Mapping) else {}

            probe_pass_rate = _opt_finite_float(
                metrics.get("probe_pass_rate") if "probe_pass_rate" in metrics else item.get("probe_pass_rate")
            )
            probe_passed = _opt_bool(
                metrics.get("probe_passed") if "probe_passed" in metrics else item.get("probe_passed")
            )
            compiled_policy_proof = _policy_contract.extract_compiled_policy_proof(item)
            action_policy_enforced = _policy_contract.extract_compiled_policy_enforced(item)
            norm_pol, norm_cm = _tabular_features.normalize_action_policy(
                cfg.get("action_policy") if cfg.get("action_policy") is not None else fschema.get("action_policy"),
                cfg.get("control_mask") if cfg.get("control_mask") is not None else fschema.get("control_mask"),
            )
            has_action_policy = bool(
                metrics.get("has_action_policy") is True
                or item.get("has_action_policy") is True
                or norm_pol
                or norm_cm
            )
            control_blind = _opt_bool(
                metrics.get("control_blind")
                if "control_blind" in metrics
                else (
                    cfg.get("control_blind")
                    if "control_blind" in cfg
                    else (
                        fschema.get("control_blind")
                        if "control_blind" in fschema
                        else item.get("control_blind")
                    )
                )
            )
            blend_probe_safe = _opt_bool(
                metrics.get("blend_probe_safe") if "blend_probe_safe" in metrics else item.get("blend_probe_safe")
            )
            standalone_action_probes_na = bool(
                metrics.get("standalone_action_probes_na")
                if "standalone_action_probes_na" in metrics
                else item.get("standalone_action_probes_na")
            )
            standalone_uq_mean = _opt_finite_float(
                metrics.get("standalone_uq_mean")
                if "standalone_uq_mean" in metrics
                else (
                    metrics.get("calibration_uq_mean")
                    if "calibration_uq_mean" in metrics
                    else (
                        item.get("standalone_uq_mean")
                        if "standalone_uq_mean" in item
                        else item.get("uq_mean")
                    )
                )
            )
            calibration_pre_mean = _opt_finite_float(
                metrics.get("calibration_pre_mean")
                if "calibration_pre_mean" in metrics
                else item.get("calibration_pre_mean")
            )
            blend_uq_gain = _opt_finite_float(
                metrics.get("blend_uq_gain") if "blend_uq_gain" in metrics else item.get("blend_uq_gain")
            )
            blend_w_raw = _opt_finite_float(
                metrics.get("blend_w")
                if "blend_w" in metrics
                else (
                    metrics.get("blend_w_hint")
                    if "blend_w_hint" in metrics
                    else (
                        item.get("blend_w")
                        if "blend_w" in item
                        else item.get("blend_w_hint")
                    )
                )
            )
            blend_weight_curve = (
                metrics.get("blend_weight_curve")
                if isinstance(metrics.get("blend_weight_curve"), Sequence)
                and not isinstance(metrics.get("blend_weight_curve"), (str, bytes))
                else (
                    item.get("blend_weight_curve")
                    if isinstance(item.get("blend_weight_curve"), Sequence)
                    and not isinstance(item.get("blend_weight_curve"), (str, bytes))
                    else None
                )
            )
            blend_stepdown_reason = (
                metrics.get("blend_stepdown_reason")
                if "blend_stepdown_reason" in metrics
                else item.get("blend_stepdown_reason")
            )
            safety = _policy_contract.evaluate_artifact_inference_safety(
                action_policy_enforced=action_policy_enforced,
                control_blind=control_blind,
                blend_uq_gain=blend_uq_gain,
                probe_passed=probe_passed,
                blend_probe_safe=blend_probe_safe,
                standalone_action_probes_na=standalone_action_probes_na,
                tasks_have_probes=False,
                calibration_pre_mean=calibration_pre_mean,
                calibration_uq_mean=standalone_uq_mean,
                blend_w=blend_w_raw,
                blend_weight_curve=blend_weight_curve,
                has_action_policy=has_action_policy,
                require_positive_gain_when_missing=False,
                blend_stepdown_reason=(
                    str(blend_stepdown_reason).strip()
                    if isinstance(blend_stepdown_reason, str) and blend_stepdown_reason.strip()
                    else None
                ),
            )
            safe_for_inference = bool(safety["safe_for_inference"])
            eff_blend_uq_gain = (
                safety["effective_blend_uq_gain"]
                if safety["effective_blend_uq_gain"] is not None
                else blend_uq_gain
            )
            recommended_blend_w = safety["recommended_blend_w"]
            if (
                not safe_for_inference
                and metrics.get("requires_online_adaptation") is True
                and isinstance(metrics.get("eval_with_online_adaptation"), Mapping)
            ):
                adapt_ev = metrics["eval_with_online_adaptation"]
                adapt_curve = (
                    adapt_ev.get("blend_weight_curve")
                    if isinstance(adapt_ev.get("blend_weight_curve"), Sequence)
                    and not isinstance(adapt_ev.get("blend_weight_curve"), (str, bytes))
                    else None
                )
                adapt_stepdown = adapt_ev.get("blend_stepdown_reason")
                adapt_safety = _policy_contract.evaluate_artifact_inference_safety(
                    action_policy_enforced=action_policy_enforced,
                    control_blind=control_blind,
                    blend_uq_gain=_opt_finite_float(adapt_ev.get("blend_uq_gain")),
                    probe_passed=probe_passed,
                    blend_probe_safe=(
                        _opt_bool(adapt_ev.get("blend_probe_safe"))
                        if "blend_probe_safe" in adapt_ev
                        else blend_probe_safe
                    ),
                    standalone_action_probes_na=standalone_action_probes_na,
                    tasks_have_probes=False,
                    calibration_pre_mean=_opt_finite_float(adapt_ev.get("pre_mean")),
                    calibration_uq_mean=_opt_finite_float(adapt_ev.get("mean")),
                    blend_w=_opt_finite_float(adapt_ev.get("blend_w")),
                    blend_weight_curve=adapt_curve,
                    has_action_policy=has_action_policy,
                    require_positive_gain_when_missing=False,
                    blend_stepdown_reason=(
                        str(adapt_stepdown).strip()
                        if isinstance(adapt_stepdown, str) and adapt_stepdown.strip()
                        else None
                    ),
                )
                if adapt_safety["safe_for_inference"]:
                    safe_for_inference = True
                    if adapt_safety["recommended_blend_w"] is not None:
                        recommended_blend_w = adapt_safety["recommended_blend_w"]
                    if adapt_safety["effective_blend_uq_gain"] is not None:
                        eff_blend_uq_gain = adapt_safety["effective_blend_uq_gain"]
            if not include_unsafe and not safe_for_inference:
                continue

            blend_w_hint = (
                recommended_blend_w
                if recommended_blend_w is not None
                else _opt_finite_float(
                    metrics.get("recommended_blend_w")
                    if "recommended_blend_w" in metrics
                    else (
                        metrics.get("blend_w_hint")
                        if "blend_w_hint" in metrics
                        else (
                            item.get("blend_w_hint")
                            if "blend_w_hint" in item
                            else blend_w_raw
                        )
                    )
                )
            )
            out.append({
                "digest": item["digest"],
                "name": item["name"],
                "kind": item["kind"],
                "trainer": item["trainer"],
                "inference_track": item.get("inference_track", "builtin"),
                **({"device_used": item["device_used"]} if item.get("device_used") else {}),
                "probe_pass_rate": probe_pass_rate,
                "probe_passed": probe_passed,
                "control_blind": control_blind,
                "blend_probe_safe": blend_probe_safe,
                "action_policy_enforced": action_policy_enforced,
                **({"compiled_policy_proof": compiled_policy_proof} if compiled_policy_proof is not None else {}),
                "standalone_uq_mean": standalone_uq_mean,
                "blend_uq_gain": eff_blend_uq_gain,
                "blend_w_hint": blend_w_hint,
                "safe_for_inference": safe_for_inference,
            })
        return out

    def _worker_has_active_handles_locked(self, lane: str, worker_idx: int) -> bool:
        eff_lane = "gpu" if lane == "gpu" else "cpu"
        widx = int(worker_idx)
        for handles in self._session_handles.values():
            for rec in handles.values():
                if (
                    rec.get("kind") != "custom"
                    and str(rec.get("lane") or "cpu") == eff_lane
                    and int(rec.get("worker_idx", 0)) == widx
                ):
                    return True
        return False

    def _worker_has_active_handles(self, lane: str, worker_idx: int) -> bool:
        with self._handles_lock:
            return self._worker_has_active_handles_locked(lane, worker_idx)

    def _lane_has_active_handles_locked(self, lane: str) -> bool:
        eff_lane = "gpu" if lane == "gpu" else "cpu"
        for handles in self._session_handles.values():
            for rec in handles.values():
                if rec.get("kind") != "custom" and str(rec.get("lane") or "cpu") == eff_lane:
                    return True
        return False

    def _lane_has_active_handles(self, lane: str) -> bool:
        with self._handles_lock:
            return self._lane_has_active_handles_locked(lane)

    def _get_worker(self, lane: str = "cpu") -> _ResidentWorker:
        if self._closed:
            raise RuntimeError("ModelBroker is shut down")
        return self._pool_for_lane(lane).ensure_primary_worker()

    def _flush_pending_closes_on_worker(
        self,
        lane: str,
        worker_idx: int,
        worker: _ResidentWorker,
        *,
        blocking: bool = False,
        timeout: float = 10.0,
        cancel: threading.Event | None = None,
    ) -> int:
        eff_lane = "gpu" if lane == "gpu" else "cpu"
        key = (eff_lane, int(worker_idx))
        with self._handles_lock:
            pending = self._pending_close_sessions.get(key)
            if not pending:
                return 0
            sids = sorted(pending)
            pending.clear()
        if not worker.is_alive():
            return 0
        eff_close_timeout = max(0.5, min(10.0, float(timeout)))

        def _requeue() -> None:
            with self._handles_lock:
                for sid in sids:
                    sess_h = self._session_handles.get(sid) or {}
                    if not any(
                        h.get("kind") != "custom"
                        and str(h.get("lane") or "cpu") == eff_lane
                        and int(h.get("worker_idx", 0)) == key[1]
                        for h in sess_h.values()
                    ):
                        self._pending_close_sessions.setdefault(key, set()).add(sid)

        if blocking:
            try:
                res = worker.call(
                    {"op": "close_session", "session_ids": sids},
                    timeout=eff_close_timeout,
                    cancel=cancel,
                )
                return int(res.get("closed", 0))
            except Exception:
                _requeue()
                return 0
        res = worker.try_call_nonblocking(
            {"op": "close_session", "session_ids": sids},
            timeout=min(5.0, eff_close_timeout),
        )
        if res is None:
            _requeue()
            return 0
        return int(res.get("closed", 0))

    def _flush_pending_closes(
        self,
        *,
        lane: str | None = None,
        worker_idx: int | None = None,
        blocking: bool = False,
        timeout: float = 10.0,
        cancel: threading.Event | None = None,
    ) -> int:
        lanes = [lane] if lane in ("cpu", "gpu") else ["cpu", "gpu"]
        total_closed = 0
        with self._handles_lock:
            targets = [
                k
                for k, pending in self._pending_close_sessions.items()
                if pending and k[0] in lanes and (worker_idx is None or k[1] == int(worker_idx))
            ]
        for ln, widx in targets:
            worker = self._pool_for_lane(ln).worker_at(widx)
            if worker is None or not worker.is_alive():
                with self._handles_lock:
                    self._pending_close_sessions.pop((ln, widx), None)
                continue
            total_closed += self._flush_pending_closes_on_worker(
                ln,
                widx,
                worker,
                blocking=blocking,
                timeout=timeout,
                cancel=cancel,
            )
        return total_closed

    def _record_gpu_timing(
        self,
        *,
        slot_wait: float = 0.0,
        lock_wait: float = 0.0,
        compute: float = 0.0,
    ) -> None:
        sw = max(0.0, float(slot_wait))
        lw = max(0.0, float(lock_wait))
        cs = max(0.0, float(compute))
        if sw > 0.0:
            _add_thread_gpu_slot_wait(sw)
        if lw > 0.0:
            _add_thread_warmup_lock_wait(lw)
        if cs > 0.0:
            _add_thread_gpu_compute(cs)
        if sw > 0.0 or lw > 0.0 or cs > 0.0:
            with self._gpu_timing_lock:
                self._gpu_timing_totals["gpu_slot_wait_seconds"] += sw
                self._gpu_timing_totals["warmup_lock_wait_seconds"] += lw
                self._gpu_timing_totals["gpu_compute_seconds"] += cs

    def gpu_timing_stats(self) -> dict[str, float]:
        """Return cumulative separated GPU wait vs active compute telemetry across this broker."""

        with self._gpu_timing_lock:
            slot_w = float(self._gpu_timing_totals["gpu_slot_wait_seconds"])
            lock_w = float(self._gpu_timing_totals["warmup_lock_wait_seconds"])
            comp_s = float(self._gpu_timing_totals["gpu_compute_seconds"])
        return {
            "warmup_wait_seconds": round(slot_w + lock_w, 4),
            "warmup_lock_wait_seconds": round(lock_w, 4),
            "gpu_slot_wait_seconds": round(slot_w, 4),
            "gpu_compute_seconds": round(comp_s, 4),
        }

    @contextlib.contextmanager
    def _gpu_priority_scope(self, priority: str | None) -> Iterator[None]:
        prev_prio = getattr(_BROKER_THREAD_STATE, "gpu_priority", None)
        if priority is not None:
            _BROKER_THREAD_STATE.gpu_priority = str(priority)
        try:
            yield
        finally:
            if prev_prio is None:
                with contextlib.suppress(AttributeError):
                    delattr(_BROKER_THREAD_STATE, "gpu_priority")
            else:
                _BROKER_THREAD_STATE.gpu_priority = prev_prio

    @contextlib.contextmanager
    def _session_scope(self, session_id: str | None) -> Iterator[None]:
        prev_sid = getattr(_BROKER_THREAD_STATE, "session_id", None)
        prev_depth = int(getattr(_BROKER_THREAD_STATE, "session_scope_depth", 0) or 0)
        is_outer = prev_depth == 0
        _BROKER_THREAD_STATE.session_scope_depth = prev_depth + 1
        if session_id is not None:
            _BROKER_THREAD_STATE.session_id = str(session_id)
        if is_outer:
            _BROKER_THREAD_STATE.gpu_slot_wait_seconds = 0.0
            _BROKER_THREAD_STATE.warmup_lock_wait_seconds = 0.0
            _BROKER_THREAD_STATE.gpu_compute_seconds = 0.0
        try:
            yield
        finally:
            if prev_depth <= 0:
                with contextlib.suppress(AttributeError):
                    delattr(_BROKER_THREAD_STATE, "session_scope_depth")
            else:
                _BROKER_THREAD_STATE.session_scope_depth = prev_depth
            if prev_sid is None:
                with contextlib.suppress(AttributeError):
                    delattr(_BROKER_THREAD_STATE, "session_id")
            else:
                _BROKER_THREAD_STATE.session_id = prev_sid
            if is_outer:
                for attr_name in (
                    "gpu_slot_wait_seconds",
                    "warmup_lock_wait_seconds",
                    "gpu_compute_seconds",
                ):
                    with contextlib.suppress(AttributeError):
                        delattr(_BROKER_THREAD_STATE, attr_name)

    @contextlib.contextmanager
    def _fair_gpu_slot(
        self,
        session_id: str | None = None,
        *,
        timeout: float | None = None,
        cancel: threading.Event | None = None,
        extra_sessions_out: list[str] | None = None,
        priority: str | int | None = None,
    ) -> Iterator[None]:
        """Acquire a fair priority-aware per-session GPU checkout and the process-wide ``_gpu_slot``."""

        held_set: set[int] | None = getattr(_BROKER_THREAD_STATE, "gpu_fair_held_brokers", None)
        if held_set is not None and id(self) in held_set:
            yield
            return
        if held_set is None:
            held_set = set()
            _BROKER_THREAD_STATE.gpu_fair_held_brokers = held_set
        eff_sid = str(session_id) if session_id else _current_broker_session_id()
        eff_prio = _parse_gpu_priority(priority if priority is not None else _current_broker_gpu_priority())
        eff_timeout = max(0.05, float(timeout)) if timeout is not None else None
        deadline = (time.monotonic() + eff_timeout) if eff_timeout is not None else None
        t_wait0 = time.monotonic()
        wait_recorded = False
        try:
            sid, start_tag, acq_at = self._gpu_fair_queue.acquire(
                eff_sid,
                timeout=eff_timeout,
                cancel=cancel,
                priority=eff_prio,
            )
            try:
                rem_gov = (deadline - time.monotonic()) if deadline is not None else None
                if rem_gov is not None and rem_gov <= 0.0:
                    raise _ComputeSlotWaitTimeoutError(
                        f"timed out waiting for gpu compute slot after {eff_timeout:.1f}s"
                    )
                gov_cm = _enter_slot(_gpu_slot, cancel=cancel, timeout=rem_gov)
                with gov_cm:
                    self._record_gpu_timing(slot_wait=max(0.0, time.monotonic() - t_wait0))
                    wait_recorded = True
                    held_set.add(id(self))
                    try:
                        yield
                    finally:
                        held_set.discard(id(self))
            finally:
                self._gpu_fair_queue.release(
                    sid,
                    start_tag,
                    acq_at,
                    extra_sessions=tuple(extra_sessions_out or ()),
                    priority=eff_prio,
                )
        finally:
            if not wait_recorded:
                self._record_gpu_timing(slot_wait=max(0.0, time.monotonic() - t_wait0))

    def _worker_call_with_arrays(
        self,
        op: str,
        meta: Mapping[str, Any],
        in_arrays: Mapping[str, np.ndarray] | None = None,
        *,
        expect_out_arrays: bool = True,
        device: str | None = None,
        lane: str | None = None,
        worker_idx: int | None = None,
        worker_idx_out: list[int] | None = None,
        timeout: float | None = None,
        cancel: threading.Event | None = None,
        gpu_priority: str | int | None = None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        eff_lane = lane if lane in ("cpu", "gpu") else _classify_worker_lane(op, meta)
        eff_timeout = max(1.0, float(timeout if timeout is not None else self.worker_timeout))
        call_deadline = time.monotonic() + eff_timeout
        call_id = uuid.uuid4().hex[:14]
        req_path = self._ipc_root / f"{call_id}_req.npz"
        resp_path = self._ipc_root / f"{call_id}_resp.npz"
        try:
            payload = dict(meta)
            payload["op"] = op
            payload["device"] = (
                "cpu" if eff_lane == "cpu" else str(device or payload.get("device") or self.device).strip().lower()
            )
            if in_arrays is not None:
                _save_npz_safe(req_path, in_arrays)
                payload["req_ipc"] = str(req_path)
            if expect_out_arrays:
                payload["resp_ipc"] = str(resp_path)

            slot_wait_start = time.monotonic()
            slot_rem = max(0.1, call_deadline - slot_wait_start)
            slot_cm = (
                self._fair_gpu_slot(timeout=slot_rem, cancel=cancel, priority=gpu_priority)
                if eff_lane == "gpu"
                else _enter_slot(_cpu_model_slot, cancel=cancel, timeout=slot_rem)
            )
            with slot_cm:
                rem = call_deadline - time.monotonic()
                if rem <= 0.0:
                    raise _ComputeSlotWaitTimeoutError(
                        f"model worker op {op!r} timed out waiting for {eff_lane} compute slot lock "
                        f"after {eff_timeout:.1f}s"
                    )
                pool = self._pool_for_lane(eff_lane)
                pool_wait_start = time.monotonic()
                pool_wait_recorded = False
                try:
                    with pool.borrow(worker_idx=worker_idx, timeout=rem, cancel=cancel) as (chosen_idx, worker):
                        if eff_lane == "gpu":
                            pool_wait_s = max(0.0, time.monotonic() - pool_wait_start)
                            if pool_wait_s >= 0.005:
                                self._record_gpu_timing(slot_wait=pool_wait_s)
                        pool_wait_recorded = True
                        if worker_idx_out is not None:
                            worker_idx_out.clear()
                            worker_idx_out.append(chosen_idx)
                        if cancel is None or not cancel.is_set():
                            flush_rem = call_deadline - time.monotonic()
                            with contextlib.suppress(Exception):
                                if flush_rem >= 1.5:
                                    self._flush_pending_closes_on_worker(
                                        eff_lane,
                                        chosen_idx,
                                        worker,
                                        blocking=True,
                                        timeout=min(10.0, flush_rem * 0.5),
                                        cancel=cancel,
                                    )
                                else:
                                    self._flush_pending_closes_on_worker(
                                        eff_lane,
                                        chosen_idx,
                                        worker,
                                        blocking=False,
                                        cancel=cancel,
                                    )
                        rem_exec = call_deadline - time.monotonic()
                        total_wait_s = max(0.0, time.monotonic() - slot_wait_start)
                        if rem_exec <= 0.0 or (
                            eff_lane == "gpu"
                            and total_wait_s >= 0.5
                            and eff_timeout >= 5.0
                            and rem_exec < _MIN_GPU_EXEC_BUDGET_AFTER_WAIT_SECONDS
                        ):
                            raise _ComputeSlotWaitTimeoutError(
                                f"model worker op {op!r} timed out waiting for {eff_lane} compute slot "
                                f"(remaining compute budget {max(0.0, rem_exec):.2f}s of {eff_timeout:.1f}s "
                                f"after {total_wait_s:.2f}s wait)"
                            )
                        t_exec0 = time.monotonic()
                        exec_recorded = False
                        try:
                            result = worker.call(
                                payload,
                                timeout=rem_exec,
                                cancel=cancel,
                            )
                        except TimeoutError as exc:
                            if eff_lane == "gpu":
                                exec_dur = max(0.0, time.monotonic() - t_exec0)
                                if _is_warmup_contention_timeout(exc):
                                    self._record_gpu_timing(slot_wait=exec_dur)
                                else:
                                    self._record_gpu_timing(compute=exec_dur)
                                exec_recorded = True
                            if (
                                rem_exec < WARMUP_CIRCUIT_BREAKER_MIN_TIMEOUT_SECONDS
                                and (eff_timeout - rem_exec) >= 1.0
                            ):
                                raise _ComputeSlotWaitTimeoutError(
                                    f"model worker op {op!r} timed out waiting for {eff_lane} compute slot "
                                    f"(remaining compute budget {rem_exec:.1f}s of {eff_timeout:.1f}s): {exc}"
                                ) from exc
                            raise
                        finally:
                            if eff_lane == "gpu" and not exec_recorded:
                                self._record_gpu_timing(compute=max(0.0, time.monotonic() - t_exec0))
                        if isinstance(result, dict) and not _extract_device_used(result):
                            fallback_dev = (
                                "cpu"
                                if eff_lane == "cpu"
                                else (
                                    _normalize_device_label(getattr(worker, "resolved_device", ""))
                                    or _normalize_device_label(payload.get("device"))
                                )
                            )
                            if fallback_dev:
                                result = {**result, "device": fallback_dev, "device_used": fallback_dev}
                finally:
                    if eff_lane == "gpu" and not pool_wait_recorded:
                        pool_wait_s = max(0.0, time.monotonic() - pool_wait_start)
                        if pool_wait_s >= 0.005:
                            self._record_gpu_timing(slot_wait=pool_wait_s)

            out_arrays: dict[str, np.ndarray] = {}
            if expect_out_arrays and resp_path.is_file():
                out_arrays = _load_npz_safe(resp_path)
            return result, out_arrays
        finally:
            for p in (req_path, resp_path):
                if p.exists():
                    with contextlib.suppress(OSError):
                        p.unlink()

    @property
    def http_port(self) -> int | None:
        return self._http_port

    @property
    def http_url(self) -> str | None:
        return f"http://127.0.0.1:{self._http_port}" if self._http_port is not None else None

    @property
    def http_token(self) -> str | None:
        return self._default_http_token

    def stop_worker(self) -> None:
        self._cpu_pool.stop(mark_closed=False)
        self._gpu_pool.stop(mark_closed=False)

    def _retire_sandbox_workers_locked(
        self, workers: Sequence[_SandboxedInferenceWorker]
    ) -> list[_SandboxedInferenceWorker]:
        """Mark evicted/invalidated sandbox workers retired; return those immediately idle for ``.stop()``."""

        to_stop: list[_SandboxedInferenceWorker] = []
        seen: set[int] = set()
        for w in workers:
            wid = id(w)
            if wid in seen:
                continue
            seen.add(wid)
            if self._sandbox_infer_in_use.get(wid, 0) > 0:
                self._sandbox_infer_retired[wid] = w
            else:
                self._sandbox_infer_retired.pop(wid, None)
                to_stop.append(w)
        return to_stop

    @contextlib.contextmanager
    def _borrow_sandbox_worker(
        self,
        key: tuple[Any, ...],
        factory: Callable[[], _SandboxedInferenceWorker],
    ) -> Iterator[_SandboxedInferenceWorker]:
        """Borrow a sandboxed inference worker from the bounded ref-counted LRU.

        Evicted workers with in-flight borrowers are NOT stopped until their final borrower
        exits this context manager, eliminating eviction-vs-``_gpu_slot`` races while capping
        resident GPU VRAM across both ``predict_custom_model`` and ``predict_artifact``.
        """

        evicted_to_stop: list[_SandboxedInferenceWorker] = []
        worker: _SandboxedInferenceWorker | None = None
        with self._sandbox_infer_lock:
            if self._closed:
                raise RuntimeError("ModelBroker is shut down")
            existing = self._sandbox_infer_lru.get(key)
            if existing is not None and not existing._closed:
                self._sandbox_infer_lru.move_to_end(key)
                wid = id(existing)
                self._sandbox_infer_in_use[wid] = self._sandbox_infer_in_use.get(wid, 0) + 1
                worker = existing
            elif existing is not None:
                self._sandbox_infer_lru.pop(key, None)

        if worker is None:
            candidate = factory()
            redundant: _SandboxedInferenceWorker | None = None
            with self._sandbox_infer_lock:
                if self._closed:
                    redundant = candidate
                else:
                    raced = self._sandbox_infer_lru.get(key)
                    if raced is not None and not raced._closed:
                        self._sandbox_infer_lru.move_to_end(key)
                        wid = id(raced)
                        self._sandbox_infer_in_use[wid] = self._sandbox_infer_in_use.get(wid, 0) + 1
                        worker = raced
                        redundant = candidate
                    else:
                        if raced is not None:
                            self._sandbox_infer_lru.pop(key, None)
                        self._sandbox_infer_lru[key] = candidate
                        self._sandbox_infer_lru.move_to_end(key)
                        wid = id(candidate)
                        self._sandbox_infer_in_use[wid] = self._sandbox_infer_in_use.get(wid, 0) + 1
                        worker = candidate
                        evicted: list[_SandboxedInferenceWorker] = []
                        while len(self._sandbox_infer_lru) > _SANDBOX_INFER_LRU_MAX:
                            victim_key = None
                            for cand_key, cand_w in self._sandbox_infer_lru.items():
                                if cand_key == key:
                                    continue
                                if self._sandbox_infer_in_use.get(id(cand_w), 0) == 0:
                                    victim_key = cand_key
                                    break
                            if victim_key is None:
                                for cand_key in self._sandbox_infer_lru:
                                    if cand_key != key:
                                        victim_key = cand_key
                                        break
                            if victim_key is None:
                                break
                            evicted.append(self._sandbox_infer_lru.pop(victim_key))
                        evicted_to_stop = self._retire_sandbox_workers_locked(evicted)
            if redundant is not None:
                with contextlib.suppress(Exception):
                    redundant.stop()
            if worker is None:
                raise RuntimeError("ModelBroker is shut down")

        try:
            for old_w in evicted_to_stop:
                with contextlib.suppress(Exception):
                    old_w.stop()
            yield worker
        finally:
            retired_to_stop: _SandboxedInferenceWorker | None = None
            with self._sandbox_infer_lock:
                wid = id(worker)
                rem = self._sandbox_infer_in_use.get(wid, 0) - 1
                if rem <= 0:
                    self._sandbox_infer_in_use.pop(wid, None)
                    retired_to_stop = self._sandbox_infer_retired.pop(wid, None)
                else:
                    self._sandbox_infer_in_use[wid] = rem
            if retired_to_stop is not None:
                with contextlib.suppress(Exception):
                    retired_to_stop.stop()

    def recycle_workers_after_package_install(self) -> dict[str, int]:
        """Recycle warm resident & sandbox workers so newly installed packages become visible.

        Defer recycling any resident worker that currently holds live session handles so concurrent
        episodes never lose fitted tabular/sequence handles mid-run; deferred workers recycle
        automatically once their final active session closes.
        """

        recycled_resident = 0
        deferred_resident = 0
        lane_workers: list[tuple[str, int, _ResidentWorker]] = []
        for idx, w in self._cpu_pool.iter_workers():
            lane_workers.append(("cpu", idx, w))
        for idx, w in self._gpu_pool.iter_workers():
            lane_workers.append(("gpu", idx, w))
        deferred_lanes: set[str] = set()
        for lane, widx, w in lane_workers:
            with self._handles_lock:
                has_handles = self._worker_has_active_handles_locked(lane, widx)
                if has_handles:
                    self._pending_recycle_lanes.add(lane)
                    w._pending_recycle = True
            if has_handles:
                deferred_lanes.add(lane)
                deferred_resident += 1
                continue
            if w.recycle():
                recycled_resident += 1
            elif w._pending_recycle:
                deferred_lanes.add(lane)
                with self._handles_lock:
                    self._pending_recycle_lanes.add(lane)
                deferred_resident += 1
        with self._handles_lock:
            for ln in ("cpu", "gpu"):
                if ln not in deferred_lanes:
                    self._pending_recycle_lanes.discard(ln)
        with self._sandbox_infer_lock:
            sb_workers = list(self._sandbox_infer_lru.values())
            self._sandbox_infer_lru.clear()
            to_stop = self._retire_sandbox_workers_locked(sb_workers)
            deferred_sb = len(sb_workers) - len(to_stop)
        for sb_w in to_stop:
            with contextlib.suppress(Exception):
                sb_w.stop()
        return {
            "resident_recycled": recycled_resident,
            "resident_deferred": deferred_resident,
            "sandbox_recycled": len(to_stop),
            "sandbox_deferred": max(0, deferred_sb),
        }

    def _cleanup_custom_handle_records(self, records: Sequence[Mapping[str, Any]]) -> None:
        scratch_parent = _sandbox.scratch_root()
        for rec in records:
            if rec.get("kind") != "custom":
                continue
            worker = rec.get("worker")
            if isinstance(worker, _SandboxedInferenceWorker):
                with contextlib.suppress(Exception):
                    worker.stop()
            h_dir = rec.get("handle_dir")
            if h_dir:
                with contextlib.suppress(Exception):
                    _cleanup_readonly_tree(Path(str(h_dir)), scratch_parent)

    def close_session(self, session_id: str) -> int:
        sid = str(session_id)
        with self._tsfm_coalesce_cond:
            self._tsfm_recent_sessions.pop(sid, None)
        with self._stage_dense_stats_lock:
            self._session_tsfm_batch1_misses.pop(sid, None)
            for am_key in [k for k in self._session_tsfm_auto_masks if k[0] == sid]:
                self._session_tsfm_auto_masks.pop(am_key, None)
        custom_records: list[dict[str, Any]] = []
        worker_targets: set[tuple[str, int]] = set()
        ready_recycle_targets: list[tuple[str, int]] = []
        with self._handles_lock:
            removed = self._session_handles.pop(sid, None)
            if not removed:
                return 0
            for rec in removed.values():
                if rec.get("kind") == "custom":
                    custom_records.append(rec)
                else:
                    ln = "gpu" if str(rec.get("lane") or "cpu") == "gpu" else "cpu"
                    widx = int(rec.get("worker_idx", 0))
                    worker_targets.add((ln, widx))
            for ln, widx in worker_targets:
                self._pending_close_sessions.setdefault((ln, widx), set()).add(sid)
                if ln in self._pending_recycle_lanes and not self._worker_has_active_handles_locked(ln, widx):
                    ready_recycle_targets.append((ln, widx))
        if custom_records:
            with self._sandbox_infer_lock:
                sess_keys = [k for k in self._sandbox_infer_lru if len(k) >= 2 and k[0] == "custom" and k[1] == sid]
                evicted = [self._sandbox_infer_lru.pop(k) for k in sess_keys]
                to_stop = self._retire_sandbox_workers_locked(evicted)
            for sb_w in to_stop:
                with contextlib.suppress(Exception):
                    sb_w.stop()
            self._cleanup_custom_handle_records(custom_records)
        closed_n = self._flush_pending_closes(blocking=False)
        if ready_recycle_targets:
            touched_lanes: set[str] = set()
            for ln, widx in ready_recycle_targets:
                touched_lanes.add(ln)
                w = self._pool_for_lane(ln).worker_at(widx)
                if w is None:
                    continue
                if not self._worker_has_active_handles(ln, widx):
                    w.recycle()
            for ln in touched_lanes:
                still_pending = any(
                    w._pending_recycle for _, w in self._pool_for_lane(ln).iter_workers()
                )
                with self._handles_lock:
                    if not still_pending and not self._lane_has_active_handles_locked(ln):
                        self._pending_recycle_lanes.discard(ln)
        return closed_n

    def close(self) -> None:
        self._closed = True
        with self._http_lock:
            self._http_sessions.clear()
            self._default_http_token = None
            server = self._http_server
            self._http_server = None
            self._http_port = None
        if server is not None:
            with contextlib.suppress(Exception):
                server.shutdown()
            with contextlib.suppress(Exception):
                server.server_close()
        self._gpu_fair_queue.close()
        with self._tsfm_coalesce_cond:
            pending_batches = list(self._tsfm_open_batches.values())
            self._tsfm_open_batches.clear()
            self._tsfm_recent_sessions.clear()
            for pbatch in pending_batches:
                pbatch.sealed = True
                for pitem in pbatch.items:
                    if not pitem.done.is_set():
                        pitem.error = RuntimeError("ModelBroker is shut down")
                        pitem.done.set()
            self._tsfm_coalesce_cond.notify_all()
        self._cpu_pool.stop(mark_closed=True)
        self._gpu_pool.stop(mark_closed=True)
        with self._stage_dense_stats_lock:
            self._session_tsfm_batch1_misses.clear()
            self._session_tsfm_auto_masks.clear()
        with self._sandbox_infer_lock:
            sb_workers = list(self._sandbox_infer_lru.values())
            self._sandbox_infer_lru.clear()
            to_stop = self._retire_sandbox_workers_locked(sb_workers)
            for wid, rw in list(self._sandbox_infer_retired.items()):
                if self._sandbox_infer_in_use.get(wid, 0) <= 0:
                    self._sandbox_infer_retired.pop(wid, None)
                    if rw not in to_stop:
                        to_stop.append(rw)
        for sb_w in to_stop:
            with contextlib.suppress(Exception):
                sb_w.stop()
        with self._handles_lock:
            all_custom = [
                rec
                for handles in self._session_handles.values()
                for rec in handles.values()
                if rec.get("kind") == "custom"
            ]
            self._session_handles.clear()
        if all_custom:
            self._cleanup_custom_handle_records(all_custom)
        with self._warmup_lock:
            self._stage_warmup_lru.clear()
            self._stage_warmup_device.clear()
            self._warmup_failures.clear()
            self._warmup_timeout_strikes.clear()
            self._warmup_timeout_strike_meta.clear()
        with self._stage_matrix_lock:
            self._stage_matrix_lru.clear()
        with self._tsfm_single_pred_lock:
            self._tsfm_single_pred_lru.clear()
        with self._artifact_stage_warmup_lock:
            self._artifact_stage_warmup_lru.clear()
        with self._gen_train_dedup_lock:
            self._gen_train_dedup.clear()
        with self._artifact_pred_lock:
            self._artifact_pred_lru.clear()
        with self._handle_pred_lock:
            self._handle_pred_lru.clear()
        with contextlib.suppress(ArtifactError):
            _safe_rmtree_child(self._ipc_root, self._ipc_parent)

    @staticmethod
    def _prepare_tsfm_params(
        model_id: str, context_length: int, params: Mapping[str, Any] | None
    ) -> tuple[dict[str, Any], bool, int]:
        eff_params = dict(params or {})
        eff_params["context_length"] = int(context_length)
        eff_params["tsfm_prep_version"] = TSFM_PREP_VERSION_BASE
        uses_cov = model_id in ("chronos3_cov", "chronos2_cov", "tirex2")
        if not uses_cov:
            return eff_params, False, 0
        raw_mc = eff_params.get("max_covariates")
        eff_max_cov = DEFAULT_MAX_TSFM_COVARIATES if raw_mc is None else int(raw_mc)
        if eff_max_cov < 0:
            raise ValueError(f"max_covariates must be >= 0, got {eff_max_cov}")
        eff_params["max_covariates"] = eff_max_cov
        return eff_params, True, eff_max_cov

    def _record_hf_catalog_fallback_provenance(
        self,
        guard: Mapping[str, Any] | None,
        *,
        model_id: str,
    ) -> dict[str, Any] | None:
        """Atomically record host-side pretrained catalog HF Hub fallback loads in ``AcquiredResourceRegistry``.

        Runs strictly on the host broker after a resident worker reports ``hf_fallback_provenance`` in its
        response guard; inference sandboxes remain strictly ``HF_HUB_OFFLINE=1`` and read-only.
        """

        if not isinstance(guard, Mapping):
            return None
        prov = guard.get("hf_fallback_provenance")
        if not isinstance(prov, Mapping):
            return None
        repo_id = str(prov.get("repo_id") or "").strip()
        if not repo_id:
            return None
        repo_key = repo_id.lower()
        with self._hf_fallback_lock:
            if repo_key in self._recorded_hf_fallbacks:
                return None
        try:
            from .acquire import AcquiredResourceRegistry, acquired_models_root

            safe_root = _sandbox._safe_acquired_models_dir(must_exist=False) or acquired_models_root()
            reg = AcquiredResourceRegistry(safe_root)
            existing = reg.get_model(repo_id)
            if existing is not None:
                existing_reason = str(existing.get("reason") or "")
                needs_heal = existing_reason.startswith("host_catalog_hf_fallback:") and (
                    not isinstance(existing.get("capability_probe"), Mapping)
                    or (int(existing.get("files_count") or 0) == 0 and int(existing.get("size_bytes") or 0) == 0)
                )
                if not needs_heal:
                    with self._hf_fallback_lock:
                        self._recorded_hf_fallbacks.add(repo_key)
                    return existing
            raw_lp = str(prov.get("local_path") or "").strip()
            lp_path = Path(raw_lp).expanduser() if raw_lp else (safe_root / repo_id.replace("/", "__"))
            lp_in_safe_root = False
            with contextlib.suppress(OSError, RuntimeError, ValueError):
                lp_in_safe_root = bool(lp_path.resolve().is_relative_to(safe_root.resolve()))
            sandbox_accessible = bool(lp_in_safe_root and (bool(raw_lp) or lp_path.is_dir()))
            storage_scope = "acquired_models_dir" if sandbox_accessible else "host_hf_cache_only"
            size_bytes = 0
            files_count = 0
            if lp_path.is_dir() and not lp_path.is_symlink():
                lp_resolved = lp_path.resolve()
                allowed_roots: list[Path] = [lp_resolved]
                if lp_resolved.parent.name == "snapshots" and lp_resolved.parent.parent.name.startswith("models--"):
                    with contextlib.suppress(OSError):
                        allowed_roots.append(lp_resolved.parent.parent.resolve())
                hf_hub_raw = os.environ.get("HF_HUB_CACHE", "").strip()
                hf_home_raw = os.environ.get("HF_HOME", "").strip()
                hf_hub_p = (
                    Path(hf_hub_raw).expanduser()
                    if hf_hub_raw
                    else (
                        (Path(hf_home_raw).expanduser() if hf_home_raw else (Path.home() / ".cache" / "huggingface"))
                        / "hub"
                    )
                )
                if hf_hub_p.is_dir():
                    with contextlib.suppress(OSError):
                        allowed_roots.append(hf_hub_p.resolve())
                if safe_root.is_dir():
                    with contextlib.suppress(OSError):
                        allowed_roots.append(safe_root.resolve())
                seen_inodes: set[tuple[int, int]] = set()
                for dirpath, dirnames, filenames in os.walk(lp_resolved, followlinks=False):
                    base_d = Path(dirpath)
                    dirnames[:] = [
                        d for d in dirnames if not d.startswith(".") and not (base_d / d).is_symlink()
                    ]
                    for fname in filenames:
                        if fname.startswith("."):
                            continue
                        fpath = base_d / fname
                        with contextlib.suppress(OSError, ValueError):
                            lst = fpath.lstat()
                            if stat.S_ISREG(lst.st_mode):
                                st = lst
                            elif stat.S_ISLNK(lst.st_mode):
                                target = fpath.resolve(strict=True)
                                if not any(target.is_relative_to(r) for r in allowed_roots):
                                    continue
                                st = target.stat()
                                if not stat.S_ISREG(st.st_mode):
                                    continue
                            else:
                                continue
                            inode_key = (int(st.st_dev), int(st.st_ino))
                            if inode_key in seen_inodes:
                                continue
                            seen_inodes.add(inode_key)
                            size_bytes += int(st.st_size)
                            files_count += 1
            from .acquire import classify_weight_execution_contract, probe_acquired_weights_contract

            contract = classify_weight_execution_contract(repo_id)
            worker_py: Path | None = (
                self._explicit_python if self._explicit_python is not None else resolve_model_python()
            )
            cap_probe: dict[str, Any] | None = None
            with contextlib.suppress(Exception):
                cap_probe = probe_acquired_weights_contract(
                    repo_id,
                    lp_path,
                    model_python=worker_py,
                    timeout=10.0,
                )
            if not isinstance(cap_probe, Mapping):
                fallback_probe: dict[str, Any] | None = None
                with contextlib.suppress(Exception):
                    from .catalog import probe_capabilities

                    caps = probe_capabilities(self.device)
                    caps_models = caps.get("models") if isinstance(caps, Mapping) else None
                    cap_entry = caps_models.get(model_id) if isinstance(caps_models, Mapping) else None
                    hw = caps.get("hardware") if isinstance(caps, Mapping) else None
                    if isinstance(cap_entry, Mapping):
                        cap_status = str(cap_entry.get("status") or "").strip().lower()
                        missing_pkgs = cap_entry.get("missing_packages")
                        comp_ok = cap_status in ("ready", "uncached") or (
                            cap_status not in ("missing_dep", "unsupported", "cuda_only")
                            and isinstance(missing_pkgs, Sequence)
                            and len(missing_pkgs) == 0
                        )
                        sm_maj = hw.get("cuda_sm_major") if isinstance(hw, Mapping) else None
                        sm_min = hw.get("cuda_sm_minor") if isinstance(hw, Mapping) else None
                        fallback_probe = {
                            "importable": comp_ok,
                            "version": None,
                            "error": None if comp_ok else str(cap_entry.get("reason") or ""),
                            "loader_matched": comp_ok,
                            "loader_symbol": None,
                            "device": str((hw or {}).get("effective_device") or "cpu"),
                            "cuda_available": bool((hw or {}).get("cuda_available", False)),
                            "cuda_sm": (
                                [int(sm_maj), int(sm_min)]
                                if isinstance(sm_maj, int) and isinstance(sm_min, int)
                                else None
                            ),
                        }
                cap_probe = _policy_contract.evaluate_weight_capability(
                    contract,
                    fallback_probe,
                    has_weight_files=bool(files_count > 0),
                )
            recorded = reg.record_model(
                repo_id,
                local_path=lp_path,
                resolved_revision=str(prov.get("resolved_revision") or "").strip() or None,
                size_bytes=size_bytes,
                files_count=files_count,
                reason=f"host_catalog_hf_fallback:{model_id}",
                execution_contract=contract,
                capability_probe=cap_probe,
                sandbox_accessible=sandbox_accessible,
                storage_scope=storage_scope,
            )
            with self._hf_fallback_lock:
                self._recorded_hf_fallbacks.add(repo_key)
            return recorded
        except Exception:
            return None

    def _tsfm_coalesce_execute(
        self,
        *,
        batch_key: tuple[Any, ...],
        cache_key: str,
        single_lru_key: tuple[str, str],
        hist: np.ndarray,
        cov: np.ndarray | None,
        fut: np.ndarray | None,
        f2p: np.ndarray | None,
        spec: Mapping[str, Any],
        eff_params: dict[str, Any],
        key_meta: dict[str, Any],
        eff_cache: ModelCache,
        eff_device: str,
        model_id: str,
        session_id: str | None,
        timeout: float,
        cancel: threading.Event | None,
        meta_out: dict[str, Any] | None,
    ) -> tuple[dict[str, list[float]], bool]:
        """Coalesce concurrent compatible single-origin TSFM misses into one batched GPU worker call."""

        eff_sid = str(session_id) if session_id else (_current_broker_session_id() or f"tid:{threading.get_ident()}")
        eff_timeout = max(0.05, float(timeout))
        deadline = time.monotonic() + eff_timeout

        while True:
            if cancel is not None and cancel.is_set():
                raise RuntimeError("model broker call cancelled")
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise _ComputeSlotWaitTimeoutError(
                    f"forecast_tsfm timed out waiting for gpu compute slot after {eff_timeout:.1f}s"
                )
            with self._tsfm_single_pred_lock:
                ram_hit = self._tsfm_single_pred_lru.get(single_lru_key)
                if ram_hit is not None:
                    self._tsfm_single_pred_lru.move_to_end(single_lru_key)
            if ram_hit is not None:
                ram_fc, ram_dev = ram_hit
                _record_meta_device(meta_out, ram_dev or _normalize_device_label(eff_device))
                return _forecasts_matrix_to_dict(ram_fc, spec), True

            my_item = _PendingTsfmItem(
                cache_key=cache_key,
                single_lru_key=single_lru_key,
                hist=hist,
                cov=cov,
                fut=fut,
                f2p=f2p,
                spec=dict(spec),
                eff_params=dict(eff_params),
                key_meta=dict(key_meta),
                eff_cache=eff_cache,
                eff_device=eff_device,
                model_id=model_id,
                session_id=eff_sid,
                deadline=deadline,
                cancel=cancel,
            )
            my_batch: _PendingTsfmBatch | None = None
            is_leader = False
            with self._tsfm_coalesce_cond:
                if self._closed:
                    raise RuntimeError("ModelBroker is shut down")
                now_c = time.monotonic()
                stale_cutoff = now_c - _TSFM_COALESCE_RECENT_WINDOW_SECONDS
                for old_sid in [s for s, ts in self._tsfm_recent_sessions.items() if ts < stale_cutoff]:
                    self._tsfm_recent_sessions.pop(old_sid, None)
                self._tsfm_recent_sessions[eff_sid] = now_c
                active_peers = len(self._tsfm_recent_sessions)
                open_batch = self._tsfm_open_batches.get(batch_key)
                if (
                    open_batch is not None
                    and not open_batch.sealed
                    and len(open_batch.items) < self._tsfm_max_coalesce_batch
                ):
                    open_batch.items.append(my_item)
                    is_leader = False
                    target_n = min(active_peers, self._tsfm_max_coalesce_batch)
                    if len(open_batch.items) >= target_n:
                        self._tsfm_coalesce_cond.notify_all()
                else:
                    my_batch = _PendingTsfmBatch(batch_key=batch_key, items=[my_item])
                    self._tsfm_open_batches[batch_key] = my_batch
                    is_leader = True

            if not is_leader:
                t_wait_f = time.monotonic()
                try:
                    while not my_item.done.is_set():
                        if cancel is not None and cancel.is_set():
                            with self._tsfm_coalesce_cond:
                                my_item.cancelled = True
                            if my_item.done.is_set() and not my_item.requeue:
                                break
                            raise RuntimeError("model broker call cancelled")
                        rem_f = deadline - time.monotonic()
                        if rem_f <= 0.0:
                            with self._tsfm_coalesce_cond:
                                my_item.cancelled = True
                            if my_item.done.is_set() and not my_item.requeue:
                                break
                            raise _ComputeSlotWaitTimeoutError(
                                f"forecast_tsfm timed out waiting in coalescing batch after {eff_timeout:.1f}s"
                            )
                        my_item.done.wait(timeout=min(0.1, rem_f))
                finally:
                    self._record_gpu_timing(slot_wait=max(0.0, time.monotonic() - t_wait_f))
                if my_item.requeue:
                    continue
                if my_item.error is not None:
                    raise my_item.error
                assert my_item.result_fc is not None
                _record_meta_device(meta_out, my_item.device_used or _normalize_device_label(eff_device))
                return _forecasts_matrix_to_dict(my_item.result_fc, spec), False

            assert my_batch is not None
            extra_sids: list[str] = []
            acquired_slot = False
            slot_req_t0 = time.monotonic()
            try:
                with self._fair_gpu_slot(
                    eff_sid,
                    timeout=rem,
                    cancel=cancel,
                    extra_sessions_out=extra_sids,
                    priority="fast",
                ):
                    acquired_slot = True
                    slot_wait_elapsed = max(0.0, time.monotonic() - slot_req_t0)
                    with self._tsfm_coalesce_cond:
                        # Bounded coalescing micro-wait ONLY when >=2 concurrent sessions are actively
                        # streaming TSFM calls and the GPU slot was acquired immediately (0ms overhead
                        # for single-worker runs or already-queued batches).
                        now_mw = time.monotonic()
                        stale_mw = now_mw - _TSFM_COALESCE_RECENT_WINDOW_SECONDS
                        for old_sid in [s for s, ts in self._tsfm_recent_sessions.items() if ts < stale_mw]:
                            self._tsfm_recent_sessions.pop(old_sid, None)
                        self._tsfm_recent_sessions[eff_sid] = now_mw
                        active_peers_now = len(self._tsfm_recent_sessions)
                        micro_wait_cap = max(0.0, float(self._tsfm_coalesce_micro_wait_seconds))
                        target_batch_n = min(active_peers_now, self._tsfm_max_coalesce_batch)
                        if (
                            active_peers_now >= 2
                            and micro_wait_cap > 0.0
                            and slot_wait_elapsed < micro_wait_cap
                            and len(my_batch.items) < target_batch_n
                            and not self._closed
                            and (cancel is None or not cancel.is_set())
                        ):
                            rem_exec_mw = max(0.0, deadline - now_mw)
                            mw_budget = min(micro_wait_cap - slot_wait_elapsed, rem_exec_mw * 0.1)
                            mw_deadline = now_mw + mw_budget
                            while (
                                not self._closed
                                and (cancel is None or not cancel.is_set())
                                and len(my_batch.items) < target_batch_n
                            ):
                                mw_left = mw_deadline - time.monotonic()
                                if mw_left <= 0.0:
                                    break
                                self._tsfm_coalesce_cond.wait(timeout=mw_left)
                        my_batch.sealed = True
                        if self._tsfm_open_batches.get(batch_key) is my_batch:
                            self._tsfm_open_batches.pop(batch_key, None)
                        if self._closed:
                            for pitem in my_batch.items:
                                if not pitem.done.is_set():
                                    pitem.error = RuntimeError("ModelBroker is shut down")
                                    pitem.done.set()
                            raise RuntimeError("ModelBroker is shut down")
                        live_items = [it for it in my_batch.items if not it.cancelled and not it.done.is_set()]
                    extra_sids.extend(sorted({it.session_id for it in live_items if it.session_id != eff_sid}))
                    if not live_items:
                        if my_item.done.is_set() and my_item.error is not None:
                            raise my_item.error
                        if not my_item.done.is_set() or my_item.result_fc is None:
                            raise RuntimeError("model broker call cancelled")

                    unique_miss: list[_PendingTsfmItem] = []
                    groups_by_ck: dict[str, list[_PendingTsfmItem]] = {}
                    for it in live_items:
                        with self._tsfm_single_pred_lock:
                            hit_now = self._tsfm_single_pred_lru.get(it.single_lru_key)
                            if hit_now is not None:
                                self._tsfm_single_pred_lru.move_to_end(it.single_lru_key)
                        if hit_now is not None:
                            it.result_fc = hit_now[0]
                            it.device_used = hit_now[1]
                            it.done.set()
                            continue
                        if it.cache_key not in groups_by_ck:
                            groups_by_ck[it.cache_key] = [it]
                            unique_miss.append(it)
                        else:
                            groups_by_ck[it.cache_key].append(it)

                    if unique_miss:
                        n_u = len(unique_miss)
                        packed_arrays = _pack_tsfm_variable_batch(
                            [it.hist for it in unique_miss],
                            covs=[it.cov for it in unique_miss],
                            futs=[it.fut for it in unique_miss],
                            f2p=unique_miss[0].f2p,
                        )
                        now_exec = time.monotonic()
                        miss_items = [it for grp in groups_by_ck.values() for it in grp]
                        exec_rem = max(
                            0.1,
                            max((it.deadline - now_exec) for it in miss_items),
                        )
                        batch_cancel: Any = (
                            miss_items[0].cancel
                            if len(miss_items) == 1
                            else _BatchCancelView([it.cancel for it in miss_items])
                        )
                        worker_failed = False
                        contention_timeout = False
                        sw_b, _lw_b, comp_b = _thread_gpu_timing_snapshot()
                        t_wcall_c = time.monotonic()
                        try:
                            with self._gpu_priority_scope("fast"):
                                res, out_arrays = self._worker_call_with_arrays(
                                    "forecast_tsfm",
                                    {"model_id": model_id, "spec": dict(spec), "params": dict(eff_params)},
                                    packed_arrays,
                                    expect_out_arrays=True,
                                    device=eff_device,
                                    timeout=exec_rem,
                                    cancel=batch_cancel,
                                )
                        except BaseException as exc:
                            worker_failed = True
                            contention_timeout = isinstance(exc, TimeoutError) and _is_warmup_contention_timeout(exc)
                            for grp in groups_by_ck.values():
                                for it in grp:
                                    it.error = exc
                                    it.done.set()
                            if my_item.error is not None or my_item.result_fc is None:
                                raise
                        finally:
                            sw_a, _lw_a, comp_a = _thread_gpu_timing_snapshot()
                            if not contention_timeout and comp_a <= comp_b:
                                fb_comp = max(0.0, (time.monotonic() - t_wcall_c) - max(0.0, sw_a - sw_b))
                                if fb_comp > 0.0:
                                    self._record_gpu_timing(compute=fb_comp)

                        if not worker_failed:
                            self._record_hf_catalog_fallback_provenance(res.get("guard"), model_id=str(model_id))
                            raw_fc = np.asarray(out_arrays["forecasts"], dtype=np.float64)
                            dev_used = _extract_device_used(res) or _normalize_device_label(eff_device)
                            if n_u == 1:
                                fc_list = [raw_fc[0] if raw_fc.ndim == 3 else raw_fc]
                            else:
                                fc_list = [np.ascontiguousarray(raw_fc[i], dtype=np.float64) for i in range(n_u)]

                            if len(live_items) > 1:
                                with self._tsfm_coalesce_lock:
                                    self._tsfm_coalesce_stats["batches"] += 1
                                    self._tsfm_coalesce_stats["coalesced_items"] += len(live_items)
                                    self._tsfm_coalesce_stats["dedup_hits"] += max(0, len(live_items) - n_u)

                            for idx_u, u_item in enumerate(unique_miss):
                                fc_u = np.ascontiguousarray(fc_list[idx_u], dtype=np.float64)
                                written_roots: set[str] = set()
                                for grp_item in groups_by_ck[u_item.cache_key]:
                                    root_str = str(grp_item.eff_cache.root.resolve())
                                    if root_str not in written_roots:
                                        written_roots.add(root_str)
                                        grp_item.eff_cache.put(
                                            "infer",
                                            grp_item.cache_key,
                                            {"forecasts": fc_u},
                                            meta={
                                                **grp_item.key_meta,
                                                **({"device_used": dev_used} if dev_used else {}),
                                            },
                                        )
                                        with self._tsfm_single_pred_lock:
                                            self._tsfm_single_pred_lru[grp_item.single_lru_key] = (fc_u, dev_used)
                                            self._tsfm_single_pred_lru.move_to_end(grp_item.single_lru_key)
                                            while len(self._tsfm_single_pred_lru) > _TSFM_SINGLE_PRED_LRU_MAX:
                                                self._tsfm_single_pred_lru.popitem(last=False)
                                    grp_item.result_fc = fc_u
                                    grp_item.device_used = dev_used
                                    grp_item.done.set()
            except BaseException:
                if not acquired_slot:
                    with self._tsfm_coalesce_lock:
                        my_item.cancelled = True
                        my_batch.sealed = True
                        if self._tsfm_open_batches.get(batch_key) is my_batch:
                            self._tsfm_open_batches.pop(batch_key, None)
                        for other in my_batch.items:
                            if other is not my_item and not other.done.is_set():
                                other.requeue = True
                                other.done.set()
                else:
                    with self._tsfm_coalesce_lock:
                        for other in my_batch.items:
                            if not other.done.is_set():
                                other.requeue = True
                                other.done.set()
                raise

            if my_item.error is not None:
                raise my_item.error
            assert my_item.result_fc is not None
            _record_meta_device(meta_out, my_item.device_used or _normalize_device_label(eff_device))
            return _forecasts_matrix_to_dict(my_item.result_fc, spec), False

    def tsfm_coalesce_stats(self) -> dict[str, int]:
        """Return dynamic micro-batching statistics for concurrent single-origin TSFM misses."""

        with self._tsfm_coalesce_lock:
            return dict(self._tsfm_coalesce_stats)

    def forecast_tsfm(
        self,
        model_id: str,
        history: np.ndarray,
        spec: Mapping[str, Any],
        *,
        covariates: np.ndarray | None = None,
        future_covariates: np.ndarray | None = None,
        future_to_past_col_map: Sequence[int] | None = None,
        context_length: int = 512,
        params: Mapping[str, Any] | None = None,
        cache_meta: Mapping[str, Any] | None = None,
        device: str | None = None,
        cache: ModelCache | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
        session_id: str | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[dict[str, list[float]], bool]:
        eff_cache = cache if cache is not None else self.cache
        eff_device = str(device or self.device).strip().lower()
        self._validate_model_interface(str(model_id), "forecast_tsfm")
        hist = np.asarray(history, dtype=np.float64)
        if hist.ndim == 1:
            hist = hist[:, None]
        if hist.shape[0] > context_length:
            hist = hist[-int(context_length) :]
        eff_params, _, _ = self._prepare_tsfm_params(model_id, context_length, params)
        req_fcols_single = [
            str(c)
            for c in (
                eff_params.get("future_columns")
                or (spec.get("known_future_columns") if isinstance(spec, Mapping) else ())
                or ()
            )
        ]
        sorted_masked_single, per_target_masked_single = _resolve_tsfm_future_mask_spec(
            eff_params, spec, req_fcols_single
        )
        eff_params.pop("masked_future_columns", None)
        eff_params.pop("mask_future_columns", None)
        eff_params.pop("mask_future_roles", None)

        in_arrays: dict[str, np.ndarray] = {"history": hist}
        cov_clean: np.ndarray | None = None
        if covariates is not None:
            cov_arr = np.asarray(covariates, dtype=np.float64)
            if cov_arr.ndim == 1:
                cov_arr = cov_arr[:, None]
            if cov_arr.ndim == 2 and cov_arr.shape[0] > hist.shape[0]:
                cov_arr = cov_arr[-hist.shape[0] :]
            elif cov_arr.ndim == 3 and cov_arr.shape[1] > hist.shape[0]:
                cov_arr = cov_arr[:, -hist.shape[0] :, :]
            in_arrays["covariates"] = cov_arr
            cov_clean = cov_arr
        fut_clean: np.ndarray | None = None
        f2p_clean: np.ndarray | None = None
        kept_single_fcols: list[str] = list(req_fcols_single)
        if future_covariates is not None:
            fcov_arr: np.ndarray | None = np.asarray(future_covariates, dtype=np.float64)
            if fcov_arr is not None and fcov_arr.ndim == 1:
                fcov_arr = fcov_arr[:, None]
            f2p_arr: np.ndarray | None = (
                np.asarray(future_to_past_col_map, dtype=np.int32).reshape(-1)
                if future_to_past_col_map is not None
                else None
            )
            if fcov_arr is not None and sorted_masked_single:
                fcov_arr, f2p_arr, kept_single_fcols = _apply_tsfm_future_column_mask(
                    fcov_arr, f2p_arr, req_fcols_single, sorted_masked_single
                )
                if kept_single_fcols:
                    eff_params["future_columns"] = kept_single_fcols
                else:
                    eff_params.pop("future_columns", None)
            if fcov_arr is not None and fcov_arr.size > 0:
                in_arrays["future_covariates"] = fcov_arr
                fut_clean = fcov_arr
                if f2p_arr is not None:
                    in_arrays["future_to_past_col_map"] = f2p_arr
                    f2p_clean = f2p_arr
            else:
                eff_params.pop("future_columns", None)
                kept_single_fcols = []
        eff_per_target_single = _filter_per_target_future_mask(
            per_target_masked_single,
            kept_single_fcols,
            has_future=(fut_clean is not None),
        )
        if eff_per_target_single:
            eff_params["masked_future_columns"] = eff_per_target_single

        key_meta = {
            "op": "forecast_tsfm",
            "model_id": model_id,
            "device": eff_device,
            "targets": list(spec.get("targets") or []),
            "horizons": [int(h) for h in (spec.get("horizons") or [1])],
            "params": eff_params,
            **({"masked_future_columns": sorted_masked_single} if sorted_masked_single else {}),
            **_extract_tsfm_cache_spec_fields(spec),
            **(dict(cache_meta or {})),
        }
        cache_key = eff_cache.make_key("infer", key_meta, in_arrays)
        single_lru_key = (str(eff_cache.root.resolve()), cache_key)
        with self._tsfm_single_pred_lock:
            ram_hit = self._tsfm_single_pred_lru.get(single_lru_key)
            if ram_hit is not None:
                self._tsfm_single_pred_lru.move_to_end(single_lru_key)
        if ram_hit is not None:
            ram_fc, ram_dev = ram_hit
            _record_meta_device(meta_out, ram_dev or _normalize_device_label(eff_device))
            return _forecasts_matrix_to_dict(ram_fc, spec), True

        cached = eff_cache.get("infer", cache_key)
        if cached is not None:
            arrays, c_meta = cached
            c_dev = _extract_device_used(c_meta) or _normalize_device_label(eff_device)
            fc_cached = arrays["forecasts"]
            with self._tsfm_single_pred_lock:
                self._tsfm_single_pred_lru[single_lru_key] = (fc_cached, c_dev)
                self._tsfm_single_pred_lru.move_to_end(single_lru_key)
                while len(self._tsfm_single_pred_lru) > _TSFM_SINGLE_PRED_LRU_MAX:
                    self._tsfm_single_pred_lru.popitem(last=False)
            _record_meta_device(meta_out, c_dev)
            return _forecasts_matrix_to_dict(fc_cached, spec), True

        batch_key = _make_tsfm_batch_key(
            model_id, eff_device, spec, eff_params, hist, cov_clean, fut_clean, f2p_clean
        )
        with self._session_scope(session_id):
            sw0, lw0, comp0 = _thread_gpu_timing_snapshot()
            fc_out, was_hit = self._tsfm_coalesce_execute(
                batch_key=batch_key,
                cache_key=cache_key,
                single_lru_key=single_lru_key,
                hist=hist,
                cov=cov_clean,
                fut=fut_clean,
                f2p=f2p_clean,
                spec=spec,
                eff_params=eff_params,
                key_meta=key_meta,
                eff_cache=eff_cache,
                eff_device=eff_device,
                model_id=model_id,
                session_id=session_id,
                timeout=timeout,
                cancel=cancel,
                meta_out=meta_out,
            )
            if meta_out is not None:
                sw1, lw1, comp1 = _thread_gpu_timing_snapshot()
                sw_d = max(0.0, sw1 - sw0)
                lw_d = max(0.0, lw1 - lw0)
                comp_d = max(0.0, comp1 - comp0)
                meta_out["warmup_wait_seconds"] = round(sw_d + lw_d, 4)
                meta_out["gpu_slot_wait_seconds"] = round(sw_d, 4)
                meta_out["gpu_compute_seconds"] = round(comp_d, 4)
            return fc_out, was_hit

    def forecast_tsfm_batch(
        self,
        model_id: str,
        history: np.ndarray,
        spec: Mapping[str, Any],
        origins: Sequence[int] | np.ndarray,
        *,
        covariates: np.ndarray | None = None,
        future_covariates: np.ndarray | None = None,
        future_to_past_col_map: Sequence[int] | None = None,
        future_aligned_to_origins: bool = False,
        segment_id: np.ndarray | Sequence[int] | None = None,
        context_length: int = 512,
        params: Mapping[str, Any] | None = None,
        cache_meta: Mapping[str, Any] | None = None,
        device: str | None = None,
        cache: ModelCache | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
        session_id: str | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, list[float]]], bool]:
        """Strictly-causal batched OOF TSFM forecasting over ``origins`` in ONE batched GPU call.

        - Origin ``o`` sees strictly ``history[max(0, o + 1 - context_length) : o + 1]`` (zero future
          leakage: rows ``> max(origins)`` are discarded prior to hashing, caching, and execution).
        - Uses the exact same per-origin cache keys and RAM LRU as ``forecast_tsfm`` so overlapping
          origins across stages or single-origin calls hit ``eff_cache`` in O(1).
        - All unique cache misses execute together in ONE batched GPU worker call using the same
          ``predict_quantiles`` / batched worker path as ``warmup_stage_tsfm``, then write back
          per-origin cache entries.
        """

        eff_cache = cache if cache is not None else self.cache
        eff_device = str(device or self.device).strip().lower()
        self._validate_model_interface(str(model_id), "forecast_tsfm")
        origins_arr = np.asarray(origins, dtype=np.int64).reshape(-1)
        if origins_arr.size == 0:
            if meta_out is not None:
                meta_out["cache_hits"] = 0
                meta_out["cache_misses"] = 0
            return [], True

        hist_2d = np.asarray(history, dtype=np.float64)
        if hist_2d.ndim == 1:
            hist_2d = hist_2d[:, None]
        if hist_2d.ndim != 2 or hist_2d.shape[0] <= 0:
            raise ValueError(f"forecast_tsfm_batch requires non-empty 2D history, got {hist_2d.shape}")
        n_rows = int(hist_2d.shape[0])
        min_o = int(np.min(origins_arr))
        max_o = int(np.max(origins_arr))
        if min_o < 0 or max_o >= n_rows:
            raise IndexError(
                f"origin indices out of bounds for history length {n_rows}: min={min_o}, max={max_o}"
            )
        causal_len = max_o + 1
        hist_causal = np.ascontiguousarray(hist_2d[:causal_len], dtype=np.float64)
        eff_ctx = max(1, int(context_length))
        n_orig = int(origins_arr.size)

        seg_causal: np.ndarray | None = None
        if segment_id is not None:
            seg_arr = _coerce_segment_id_array(segment_id)
            if seg_arr.shape[0] != n_rows and seg_arr.shape[0] != causal_len:
                raise ValueError(
                    f"segment_id length ({seg_arr.shape[0]}) must match history rows ({n_rows})"
                )
            seg_causal = np.ascontiguousarray(seg_arr[:causal_len], dtype=np.int64)

        eff_params, _, _ = self._prepare_tsfm_params(model_id, eff_ctx, params)
        req_fcols = [
            str(c)
            for c in (
                eff_params.get("future_columns")
                or (spec.get("known_future_columns") if isinstance(spec, Mapping) else ())
                or ()
            )
        ]
        sorted_masked, per_target_masked = _resolve_tsfm_future_mask_spec(eff_params, spec, req_fcols)
        eff_params.pop("masked_future_columns", None)
        eff_params.pop("mask_future_columns", None)
        eff_params.pop("mask_future_roles", None)

        cov_2d: np.ndarray | None = None
        cov_3d: np.ndarray | None = None
        if covariates is not None:
            raw_cov = np.asarray(covariates, dtype=np.float64)
            if raw_cov.ndim == 1:
                raw_cov = raw_cov[:, None]
            if raw_cov.ndim == 2:
                if raw_cov.shape[0] < causal_len:
                    raise ValueError(
                        f"2D covariates rows ({raw_cov.shape[0]}) shorter than max(origins)+1 ({causal_len})"
                    )
                cov_2d = np.ascontiguousarray(raw_cov[:causal_len], dtype=np.float64)
            elif raw_cov.ndim == 3:
                if raw_cov.shape[0] != n_orig:
                    raise ValueError(
                        f"3D covariates leading dim ({raw_cov.shape[0]}) must match len(origins) ({n_orig})"
                    )
                cov_3d = np.ascontiguousarray(raw_cov, dtype=np.float64)
            else:
                raise ValueError(f"unsupported covariates rank {raw_cov.ndim}")

        fut_3d: np.ndarray | None = None
        f2p_arr: np.ndarray | None = (
            np.asarray(future_to_past_col_map, dtype=np.int32).reshape(-1)
            if future_to_past_col_map is not None
            else None
        )
        kept_batch_fcols: list[str] = list(req_fcols)
        if future_covariates is not None:
            raw_f = np.asarray(future_covariates, dtype=np.float64)
            if raw_f.ndim == 2:
                raw_f = raw_f[:, :, None]
            if raw_f.ndim == 3 and raw_f.shape[0] > 0 and raw_f.shape[1] > 0 and raw_f.shape[2] > 0:
                if future_aligned_to_origins:
                    if raw_f.shape[0] != n_orig:
                        raise ValueError(
                            f"origin-aligned future_covariates leading dim ({raw_f.shape[0]}) "
                            f"must match len(origins) ({n_orig})"
                        )
                    fut_3d = np.ascontiguousarray(raw_f, dtype=np.float64)
                elif raw_f.shape[0] == n_rows and (
                    n_orig != n_rows or not np.array_equal(origins_arr, np.arange(n_rows))
                ):
                    fut_3d = np.ascontiguousarray(raw_f[origins_arr], dtype=np.float64)
                elif raw_f.shape[0] == n_orig:
                    fut_3d = np.ascontiguousarray(raw_f, dtype=np.float64)
                elif raw_f.shape[0] >= causal_len:
                    fut_3d = np.ascontiguousarray(raw_f[origins_arr], dtype=np.float64)
                else:
                    raise ValueError(
                        f"future_covariates leading dim ({raw_f.shape[0]}) must match len(origins) ({n_orig}) "
                        f"or history rows ({n_rows})"
                    )
                if sorted_masked:
                    fut_3d, f2p_arr, kept_batch_fcols = _apply_tsfm_future_column_mask(
                        fut_3d, f2p_arr, req_fcols, sorted_masked
                    )
                    if kept_batch_fcols:
                        eff_params["future_columns"] = kept_batch_fcols
                    else:
                        eff_params.pop("future_columns", None)
            if fut_3d is None or fut_3d.size == 0:
                fut_3d = None
                f2p_arr = None
                eff_params.pop("future_columns", None)
                kept_batch_fcols = []
        eff_per_target_batch = _filter_per_target_future_mask(
            per_target_masked,
            kept_batch_fcols,
            has_future=(fut_3d is not None),
        )
        if eff_per_target_batch:
            eff_params["masked_future_columns"] = eff_per_target_batch

        key_meta = {
            "op": "forecast_tsfm",
            "model_id": model_id,
            "device": eff_device,
            "targets": list(spec.get("targets") or []),
            "horizons": [int(h) for h in (spec.get("horizons") or [1])],
            "params": eff_params,
            **({"masked_future_columns": sorted_masked} if sorted_masked else {}),
            **_extract_tsfm_cache_spec_fields(spec),
            **(dict(cache_meta or {})),
        }
        cache_root_str = str(eff_cache.root.resolve())

        results_fc: list[np.ndarray | None] = [None] * n_orig
        dev_used = ""
        n_hits = 0
        miss_order: list[str] = []
        miss_groups: dict[str, list[int]] = {}
        miss_payloads: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray | None, int]] = {}

        for idx, orig_i in enumerate(origins_arr.tolist()):
            end_i = int(orig_i) + 1
            start_i = max(0, end_i - eff_ctx)
            h_i = np.ascontiguousarray(hist_causal[start_i:end_i], dtype=np.float64)
            vlen_i = max(1, int(h_i.shape[0]))
            if seg_causal is not None:
                seg_sl_i = seg_causal[start_i:end_i]
                vlen_i = _active_segment_valid_length(seg_sl_i)
                h_i = _mask_window_for_segment(h_i, seg_sl_i)
            in_arrays_i: dict[str, np.ndarray] = {"history": h_i}
            cov_i: np.ndarray | None = None
            if cov_2d is not None:
                cov_i = np.ascontiguousarray(cov_2d[start_i:end_i], dtype=np.float64)
                if seg_causal is not None:
                    cov_i = _mask_window_for_segment(cov_i, seg_causal[start_i:end_i])
                in_arrays_i["covariates"] = cov_i
            elif cov_3d is not None:
                cov_i = np.ascontiguousarray(cov_3d[idx], dtype=np.float64)
                if cov_i.shape[0] > h_i.shape[0]:
                    cov_i = cov_i[-h_i.shape[0] :]
                in_arrays_i["covariates"] = cov_i
            fut_i: np.ndarray | None = None
            if fut_3d is not None:
                fut_i = np.ascontiguousarray(fut_3d[idx], dtype=np.float64)
                in_arrays_i["future_covariates"] = fut_i
                if f2p_arr is not None:
                    in_arrays_i["future_to_past_col_map"] = f2p_arr

            ck_i = eff_cache.make_key("infer", key_meta, in_arrays_i)
            lru_k_i = (cache_root_str, ck_i)
            with self._tsfm_single_pred_lock:
                ram_hit = self._tsfm_single_pred_lru.get(lru_k_i)
                if ram_hit is not None:
                    self._tsfm_single_pred_lru.move_to_end(lru_k_i)
            if ram_hit is not None:
                results_fc[idx] = ram_hit[0]
                if ram_hit[1] and not dev_used:
                    dev_used = ram_hit[1]
                n_hits += 1
                continue

            disk_hit = eff_cache.get("infer", ck_i)
            if disk_hit is not None:
                d_arrs, d_meta = disk_hit
                fc_d = d_arrs["forecasts"]
                d_dev = _extract_device_used(d_meta) or _normalize_device_label(eff_device)
                with self._tsfm_single_pred_lock:
                    self._tsfm_single_pred_lru[lru_k_i] = (fc_d, d_dev)
                    self._tsfm_single_pred_lru.move_to_end(lru_k_i)
                    while len(self._tsfm_single_pred_lru) > _TSFM_SINGLE_PRED_LRU_MAX:
                        self._tsfm_single_pred_lru.popitem(last=False)
                results_fc[idx] = fc_d
                if d_dev and not dev_used:
                    dev_used = d_dev
                n_hits += 1
                continue

            if ck_i not in miss_groups:
                miss_groups[ck_i] = [idx]
                miss_order.append(ck_i)
                miss_payloads[ck_i] = (h_i, cov_i, fut_i, vlen_i)
            else:
                miss_groups[ck_i].append(idx)

        n_unique_misses = len(miss_order)
        if n_unique_misses == 0:
            _record_meta_device(meta_out, dev_used or _normalize_device_label(eff_device))
            if meta_out is not None:
                meta_out["cache_hits"] = n_hits
                meta_out["cache_misses"] = 0
            return [_forecasts_matrix_to_dict(fc_m, spec) for fc_m in results_fc if fc_m is not None], True

        packed = _pack_tsfm_variable_batch(
            [miss_payloads[ck][0] for ck in miss_order],
            covs=[miss_payloads[ck][1] for ck in miss_order],
            futs=[miss_payloads[ck][2] for ck in miss_order],
            f2p=f2p_arr,
            valid_lengths=([miss_payloads[ck][3] for ck in miss_order] if seg_causal is not None else None),
        )
        batch_prio = "fast" if n_unique_misses <= _FAST_TSFM_BATCH_MAX_ORIGINS else "normal"
        with self._session_scope(session_id), self._gpu_priority_scope(batch_prio):
            sw0, lw0, comp0 = _thread_gpu_timing_snapshot()
            t_wcall_b = time.monotonic()
            contention_timeout_b = False
            try:
                res, out_arrays = self._worker_call_with_arrays(
                    "forecast_tsfm",
                    {"model_id": model_id, "spec": dict(spec), "params": dict(eff_params)},
                    packed,
                    expect_out_arrays=True,
                    device=eff_device,
                    timeout=timeout,
                    cancel=cancel,
                )
            except TimeoutError as exc:
                contention_timeout_b = _is_warmup_contention_timeout(exc)
                raise
            finally:
                sw1, lw1, comp1 = _thread_gpu_timing_snapshot()
                if not contention_timeout_b and comp1 <= comp0:
                    fb_comp_b = max(0.0, (time.monotonic() - t_wcall_b) - max(0.0, sw1 - sw0))
                    if fb_comp_b > 0.0:
                        self._record_gpu_timing(compute=fb_comp_b)
                        sw1, lw1, comp1 = _thread_gpu_timing_snapshot()
                if meta_out is not None:
                    sw_d = max(0.0, sw1 - sw0)
                    lw_d = max(0.0, lw1 - lw0)
                    comp_d = max(0.0, comp1 - comp0)
                    meta_out["warmup_wait_seconds"] = round(sw_d + lw_d, 4)
                    meta_out["gpu_slot_wait_seconds"] = round(sw_d, 4)
                    meta_out["gpu_compute_seconds"] = round(comp_d, 4)
        self._record_hf_catalog_fallback_provenance(res.get("guard"), model_id=str(model_id))
        raw_fc = np.asarray(out_arrays["forecasts"], dtype=np.float64)
        dev_used = _extract_device_used(res) or dev_used or _normalize_device_label(eff_device)
        if n_unique_misses == 1:
            fc_list = [raw_fc[0] if raw_fc.ndim == 3 else raw_fc]
        else:
            fc_list = [np.ascontiguousarray(raw_fc[k], dtype=np.float64) for k in range(n_unique_misses)]

        for k, ck_k in enumerate(miss_order):
            fc_k = np.ascontiguousarray(fc_list[k], dtype=np.float64)
            eff_cache.put(
                "infer",
                ck_k,
                {"forecasts": fc_k},
                meta={**key_meta, **({"device_used": dev_used} if dev_used else {})},
            )
            lru_k = (cache_root_str, ck_k)
            with self._tsfm_single_pred_lock:
                self._tsfm_single_pred_lru[lru_k] = (fc_k, dev_used)
                self._tsfm_single_pred_lru.move_to_end(lru_k)
                while len(self._tsfm_single_pred_lru) > _TSFM_SINGLE_PRED_LRU_MAX:
                    self._tsfm_single_pred_lru.popitem(last=False)
            for idx_dst in miss_groups[ck_k]:
                results_fc[idx_dst] = fc_k

        _record_meta_device(meta_out, dev_used)
        if meta_out is not None:
            meta_out["cache_hits"] = n_hits
            meta_out["cache_misses"] = n_unique_misses
        return [_forecasts_matrix_to_dict(fc_m, spec) for fc_m in results_fc if fc_m is not None], False

    def clear_warmup_failures(self, *, model_id: str | None = None, stage: str | None = None) -> int:
        """Clear open TSFM warmup circuit-breaker records (all, or filtered by ``model_id`` / ``stage``)."""

        removed = 0
        with self._warmup_lock:
            if model_id is None and stage is None:
                removed = len(self._warmup_failures)
                self._warmup_failures.clear()
                self._warmup_timeout_strikes.clear()
                self._warmup_timeout_strike_meta.clear()
                return removed
            for key in list(self._warmup_failures):
                rec = self._warmup_failures[key]
                rec_mid = rec[3] if len(rec) > 3 else None
                rec_stage = rec[4] if len(rec) > 4 else None
                if model_id is not None and rec_mid != model_id:
                    continue
                if stage is not None and rec_stage != stage:
                    continue
                self._warmup_failures.pop(key, None)
                removed += 1
            for key in list(self._warmup_timeout_strikes):
                meta_pair = self._warmup_timeout_strike_meta.get(key)
                rec_mid = meta_pair[0] if meta_pair is not None else None
                rec_stage = meta_pair[1] if meta_pair is not None else None
                if model_id is not None and rec_mid != model_id:
                    continue
                if stage is not None and rec_stage != stage:
                    continue
                self._warmup_timeout_strikes.pop(key, None)
                self._warmup_timeout_strike_meta.pop(key, None)
        return removed

    def _record_warmup_timeout_failure_locked(
        self,
        lru_key: tuple[str, str],
        *,
        exc: TimeoutError,
        eff_timeout: float,
        eff_compute_budget: float,
        model_id: str,
        stage: str,
        stage_key: str,
    ) -> None:
        """Record a genuine execution-timeout failure with escalating TTL backoff (preventing 120s retry spirals)."""

        strikes = int(self._warmup_timeout_strikes.get(lru_key, 0)) + 1
        self._warmup_timeout_strikes[lru_key] = strikes
        self._warmup_timeout_strike_meta[lru_key] = (str(model_id), str(stage))
        base_ttl = max(
            WARMUP_TIMEOUT_FAILURE_TTL,
            min(float(eff_compute_budget), WARMUP_TIMEOUT_MAX_FAILURE_TTL),
        )
        ttl = min(WARMUP_TIMEOUT_MAX_FAILURE_TTL, base_ttl * (2 ** min(strikes - 1, 5)))
        recorded_timeout = eff_timeout
        prev = self._warmup_failures.get(lru_key)
        if prev is not None and time.monotonic() < float(prev[0]) and prev[2] is not None:
            recorded_timeout = max(float(prev[2]), recorded_timeout)
        self._warmup_failures[lru_key] = (
            time.monotonic() + ttl,
            f"{type(exc).__name__}: {exc}"[:400],
            recorded_timeout,
            model_id,
            str(stage),
            stage_key,
            True,
            strikes,
        )

    def warmup_circuit_breaker_status(self) -> list[dict[str, Any]]:
        """Return currently active (unexpired) warmup circuit-breaker entries with diagnostics."""

        now = time.monotonic()
        active: list[dict[str, Any]] = []
        with self._warmup_lock:
            for key in list(self._warmup_failures):
                rec = self._warmup_failures[key]
                expires_at = float(rec[0])
                if now >= expires_at:
                    self._warmup_failures.pop(key, None)
                    continue
                active.append({
                    "model_id": str(rec[3]) if len(rec) > 3 else "",
                    "stage": str(rec[4]) if len(rec) > 4 else "",
                    "stage_key": str(rec[5]) if len(rec) > 5 else key[1],
                    "retry_after_seconds": round(max(0.0, expires_at - now), 2),
                    "original_error": str(rec[1]),
                    "failed_timeout": rec[2],
                    "is_timeout": bool(rec[6]) if len(rec) > 6 else (rec[2] is not None),
                    "failure_count": int(rec[7]) if len(rec) > 7 else 1,
                })
        return active

    @staticmethod
    def _same_stage_array(arr: Any, ref: Any, snap: np.ndarray | None) -> bool:
        """Mutation-safe identity+content check for cached stage arrays (0 ns for read-only views)."""

        if arr is None and snap is None:
            return True
        if arr is None or snap is None or arr is not ref:
            return False
        if isinstance(arr, np.ndarray):
            if not arr.flags.writeable:
                return True
            if arr.shape != snap.shape or arr.dtype != snap.dtype:
                return False
            return bool(np.array_equal(arr, snap, equal_nan=True))
        return False

    @staticmethod
    def _array_digest_sha256(*arrays: np.ndarray | None) -> str:
        sha = hashlib.sha256()
        for arr in arrays:
            if arr is None:
                sha.update(b"N|")
                continue
            c = np.ascontiguousarray(arr)
            sha.update(f"A:{c.dtype.str}:{c.shape}|".encode("ascii"))
            sha.update(c.tobytes())
        return sha.hexdigest()[:24]

    def stage_matrix_cache_stats(self) -> dict[str, int]:
        """Return diagnostic hit/miss counters for the broker's precomputed stage matrix cache."""

        with self._stage_matrix_lock:
            return {
                "hits": int(self._stage_matrix_cache_hits),
                "misses": int(self._stage_matrix_cache_misses),
                "entries": len(self._stage_matrix_lru),
            }

    def _get_or_build_tsfm_stage_descriptor(
        self,
        *,
        columns: Sequence[str],
        fit_time: np.ndarray | None,
        fit_values: np.ndarray,
        stage_time: np.ndarray | None,
        stage_values: np.ndarray,
        spec: Mapping[str, Any],
        fit_segment_id: np.ndarray | None = None,
        stage_segment_id: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Precompute and cache immutable aligned/combined stage matrices & row digests once per stage."""

        cols_key = tuple(str(c) for c in columns)
        targets_key = tuple(str(t) for t in (spec.get("targets") or ()))
        fast_key = (
            id(fit_values),
            id(stage_values),
            id(fit_time),
            id(stage_time),
            id(fit_segment_id),
            id(stage_segment_id),
            cols_key,
            targets_key,
        )
        with self._stage_matrix_lock:
            cand = self._stage_matrix_lru.get(fast_key)
        if (
            cand is not None
            and self._same_stage_array(fit_values, cand["_fit_ref"], cand["_fit_snap"])
            and self._same_stage_array(stage_values, cand["_stage_ref"], cand["_stage_snap"])
            and self._same_stage_array(fit_time, cand["_fit_time_ref"], cand["_fit_time_snap"])
            and self._same_stage_array(stage_time, cand["_stage_time_ref"], cand["_stage_time_snap"])
            and self._same_stage_array(fit_segment_id, cand["_fit_seg_ref"], cand["_fit_seg_snap"])
            and self._same_stage_array(stage_segment_id, cand["_stage_seg_ref"], cand["_stage_seg_snap"])
        ):
            with self._stage_matrix_lock:
                if fast_key in self._stage_matrix_lru:
                    self._stage_matrix_lru.move_to_end(fast_key)
                self._stage_matrix_cache_hits += 1
            return cand

        fit_raw_2d = np.asarray(fit_values, dtype=np.float64)
        stg_raw_2d = np.asarray(stage_values, dtype=np.float64)
        if fit_raw_2d.ndim == 1:
            fit_raw_2d = fit_raw_2d[:, None]
        if stg_raw_2d.ndim == 1:
            stg_raw_2d = stg_raw_2d[:, None]
        if fit_raw_2d.shape[0] == 0 and fit_raw_2d.shape[1] != stg_raw_2d.shape[1]:
            fit_raw_2d = np.zeros((0, stg_raw_2d.shape[1]), dtype=np.float64)
        if stg_raw_2d.shape[0] == 0 and stg_raw_2d.shape[1] != fit_raw_2d.shape[1]:
            stg_raw_2d = np.zeros((0, fit_raw_2d.shape[1]), dtype=np.float64)
        n_fit = int(fit_raw_2d.shape[0])
        n_stage = int(stg_raw_2d.shape[0])

        fit_al = _align_target_columns(fit_raw_2d, columns, spec)
        stg_al = _align_target_columns(stg_raw_2d, columns, spec)

        combined_raw = np.ascontiguousarray(
            np.vstack([fit_raw_2d, stg_raw_2d]) if n_fit > 0 else stg_raw_2d.copy(),
            dtype=np.float64,
        )
        combined_raw.flags.writeable = False
        combined_aligned = np.ascontiguousarray(
            np.vstack([fit_al, stg_al]) if n_fit > 0 else stg_al.copy(),
            dtype=np.float64,
        )
        combined_aligned.flags.writeable = False

        fit_raw_ro = combined_raw[:n_fit]
        stg_raw_ro = combined_raw[n_fit:]
        fit_al_ro = combined_aligned[:n_fit]
        stg_al_ro = combined_aligned[n_fit:]

        fit_time_arr = np.asarray(fit_time).copy() if fit_time is not None else None
        if fit_time_arr is not None:
            fit_time_arr.flags.writeable = False
        stage_time_arr = np.asarray(stage_time).copy() if stage_time is not None else None
        if stage_time_arr is not None:
            stage_time_arr.flags.writeable = False

        fit_seg_arr = _coerce_segment_id_array(fit_segment_id).copy() if fit_segment_id is not None else None
        if fit_seg_arr is not None:
            fit_seg_arr.flags.writeable = False
        stage_seg_arr = _coerce_segment_id_array(stage_segment_id).copy() if stage_segment_id is not None else None
        if stage_seg_arr is not None:
            stage_seg_arr.flags.writeable = False
        full_seg = _combine_fit_stage_segments(n_fit, n_stage, fit_seg_arr, stage_seg_arr)
        if full_seg is not None:
            full_seg = np.ascontiguousarray(full_seg, dtype=np.int64)
            full_seg.flags.writeable = False

        def _make_snap(orig: Any, fallback: np.ndarray | None) -> np.ndarray | None:
            if orig is None:
                return None
            if isinstance(orig, np.ndarray):
                if not orig.flags.writeable:
                    return orig
                if fallback is not None and orig.shape == fallback.shape and orig.dtype == fallback.dtype:
                    return fallback
                cp = orig.copy()
                cp.flags.writeable = False
                return cp
            return fallback

        entry: dict[str, Any] = {
            "fit_rows_digest": self._array_digest_sha256(fit_al_ro, fit_time_arr, fit_seg_arr),
            "stage_rows_digest": self._array_digest_sha256(stg_al_ro, stage_time_arr, stage_seg_arr),
            "n_fit": n_fit,
            "n_stage": n_stage,
            "fit_raw_2d": fit_raw_ro,
            "stage_raw_2d": stg_raw_ro,
            "fit_aligned": fit_al_ro,
            "stage_aligned": stg_al_ro,
            "combined_raw": combined_raw,
            "combined_aligned": combined_aligned,
            "fit_time": fit_time_arr,
            "stage_time": stage_time_arr,
            "fit_seg": fit_seg_arr,
            "stage_seg": stage_seg_arr,
            "full_seg": full_seg,
            "dense_key_cache": {},
            "dense_key_lock": threading.Lock(),
            "_fit_ref": fit_values,
            "_fit_snap": _make_snap(fit_values, fit_raw_ro),
            "_stage_ref": stage_values,
            "_stage_snap": _make_snap(stage_values, stg_raw_ro),
            "_fit_time_ref": fit_time,
            "_fit_time_snap": _make_snap(fit_time, fit_time_arr),
            "_stage_time_ref": stage_time,
            "_stage_time_snap": _make_snap(stage_time, stage_time_arr),
            "_fit_seg_ref": fit_segment_id,
            "_fit_seg_snap": _make_snap(fit_segment_id, fit_seg_arr),
            "_stage_seg_ref": stage_segment_id,
            "_stage_seg_snap": _make_snap(stage_segment_id, stage_seg_arr),
        }
        with self._stage_matrix_lock:
            self._stage_matrix_lru[fast_key] = entry
            self._stage_matrix_lru.move_to_end(fast_key)
            while len(self._stage_matrix_lru) > _STAGE_MATRIX_CACHE_MAX:
                self._stage_matrix_lru.popitem(last=False)
            self._stage_matrix_cache_misses += 1
        return entry

    def _prepare_tsfm_warmup_inputs(
        self,
        model_id: str,
        *,
        stage: str,
        columns: Sequence[str],
        fit_time: np.ndarray,
        fit_values: np.ndarray,
        stage_time: np.ndarray,
        stage_values: np.ndarray,
        step: str,
        spec: Mapping[str, Any],
        stage_future: np.ndarray | None,
        future_columns: Sequence[str],
        future_to_past_col_map: Sequence[int] | None,
        context_length: int,
        params: Mapping[str, Any] | None,
        eff_device: str,
        eff_cache: ModelCache,
        fit_segment_id: np.ndarray | None = None,
        stage_segment_id: np.ndarray | None = None,
        masked_future_columns: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        dict[str, Any],
        bool,
        int,
        np.ndarray | None,
        np.ndarray | None,
        list[str],
        dict[str, Any],
        str,
    ]:
        self._validate_model_interface(str(model_id), "forecast_tsfm")
        desc = self._get_or_build_tsfm_stage_descriptor(
            columns=columns,
            fit_time=fit_time,
            fit_values=fit_values,
            stage_time=stage_time,
            stage_values=stage_values,
            spec=spec,
            fit_segment_id=fit_segment_id,
            stage_segment_id=stage_segment_id,
        )
        fit_aligned = desc["fit_aligned"]
        stage_aligned = desc["stage_aligned"]
        eff_params, uses_cov, eff_max_cov = self._prepare_tsfm_params(model_id, context_length, params)
        sorted_masked, per_target_masked = _resolve_tsfm_future_mask_spec(
            eff_params, spec, future_columns, extra=masked_future_columns
        )
        eff_params.pop("masked_future_columns", None)
        eff_params.pop("mask_future_columns", None)
        eff_params.pop("mask_future_roles", None)
        eff_params.pop("future_columns", None)

        spec_cache_fields = _extract_tsfm_cache_spec_fields(spec)
        params_sig = json.dumps(eff_params, sort_keys=True, separators=(",", ":"), default=str)
        spec_sig = json.dumps(
            {
                "targets": list(spec.get("targets") or []),
                "horizons": [int(h) for h in (spec.get("horizons") or [1])],
                **spec_cache_fields,
            },
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        per_target_sig = tuple((t, tuple(cols)) for t, cols in sorted(per_target_masked.items()))
        q_key = (
            str(eff_cache.root.resolve()),
            str(model_id),
            str(eff_device),
            str(stage),
            str(step),
            int(context_length),
            params_sig,
            spec_sig,
            id(stage_future),
            tuple(str(c) for c in future_columns),
            tuple(int(x) for x in future_to_past_col_map) if future_to_past_col_map is not None else None,
            tuple(sorted_masked),
            per_target_sig,
        )
        q_lock: threading.Lock = desc["dense_key_lock"]
        q_cache: dict[tuple[Any, ...], dict[str, Any]] = desc["dense_key_cache"]
        with q_lock:
            cached_q = q_cache.get(q_key)
        if cached_q is not None and self._same_stage_array(
            stage_future, cached_q["_stage_fut_ref"], cached_q["_stage_fut_snap"]
        ):
            return (
                fit_aligned,
                stage_aligned,
                dict(cached_q["eff_params"]),
                bool(cached_q["uses_cov"]),
                int(cached_q["eff_max_cov"]),
                cached_q["stage_fut_arr"],
                cached_q["col_map_arr"],
                list(cached_q["eff_future_columns"]),
                dict(cached_q["dense_meta"]),
                str(cached_q["dense_key"]),
            )

        stage_fut_arr: np.ndarray | None = None
        col_map_arr: np.ndarray | None = None
        eff_future_columns: list[str] = [str(c) for c in future_columns]
        if stage_future is not None:
            raw_fut = np.asarray(stage_future, dtype=np.float64)
            if raw_fut.ndim == 2:
                raw_fut = raw_fut[:, :, None]
            if raw_fut.ndim != 3 or raw_fut.shape[0] != stage_aligned.shape[0]:
                raise ValueError(
                    f"stage_future shape {raw_fut.shape} is incompatible with stage rows {stage_aligned.shape[0]}"
                )
            if raw_fut.shape[1] > 0 and raw_fut.shape[2] > 0:
                stage_fut_arr = raw_fut
                n_past_cols = stage_aligned.shape[1] if stage_aligned.ndim == 2 else 1
                col_map_arr = _resolve_future_to_past_col_map(
                    n_future_cols=stage_fut_arr.shape[2],
                    n_past_cols=n_past_cols,
                    columns=columns,
                    future_columns=eff_future_columns,
                    future_to_past_col_map=future_to_past_col_map,
                    spec=spec,
                )
                if sorted_masked:
                    stage_fut_arr, col_map_arr, eff_future_columns = _apply_tsfm_future_column_mask(
                        stage_fut_arr, col_map_arr, eff_future_columns, sorted_masked
                    )
        eff_per_target = _filter_per_target_future_mask(
            per_target_masked,
            eff_future_columns,
            has_future=(stage_fut_arr is not None),
        )
        if eff_per_target:
            eff_params["masked_future_columns"] = eff_per_target

        # Canonicalize dense_meta on effective kept future inputs so semantically identical calls
        # (e.g. use_known_future=False vs masking all future columns, or masking nonexistent cols)
        # coalesce onto a single GPU dense warmup cache key.
        dense_meta: dict[str, Any] = {
            "op": "warmup_stage_tsfm",
            "tsfm_prep_version": (
                TSFM_PREP_VERSION_TIMESFM_FUTURE
                if (stage_fut_arr is not None and model_id == "timesfm25")
                else (TSFM_PREP_VERSION_FUTURE if stage_fut_arr is not None else TSFM_PREP_VERSION_BASE)
            ),
            "model_id": model_id,
            "device": eff_device,
            "stage": str(stage),
            "step": str(step),
            "columns": list(columns),
            "targets": list(spec.get("targets") or []),
            "horizons": [int(h) for h in (spec.get("horizons") or [1])],
            "params": eff_params,
            **spec_cache_fields,
        }
        dense_arrays: dict[str, np.ndarray] = {
            "fit_time": desc["fit_time"] if desc["fit_time"] is not None else np.asarray(fit_time),
            "fit_values": fit_aligned,
            "stage_time": desc["stage_time"] if desc["stage_time"] is not None else np.asarray(stage_time),
            "stage_values": stage_aligned,
        }
        if desc["fit_seg"] is not None:
            dense_arrays["fit_segment_id"] = desc["fit_seg"]
        if desc["stage_seg"] is not None:
            dense_arrays["stage_segment_id"] = desc["stage_seg"]
        if stage_fut_arr is not None and col_map_arr is not None:
            dense_meta["future_columns"] = list(eff_future_columns)
            dense_meta["future_to_past_col_map"] = col_map_arr.tolist()
            dense_arrays["stage_future"] = stage_fut_arr
        dense_key = eff_cache.make_key("infer", dense_meta, dense_arrays)

        fut_snap: np.ndarray | None = None
        if stage_future is not None:
            if isinstance(stage_future, np.ndarray) and not stage_future.flags.writeable:
                fut_snap = stage_future
            elif isinstance(stage_future, np.ndarray):
                fut_snap = stage_future.copy()
                fut_snap.flags.writeable = False
        q_record = {
            "eff_params": dict(eff_params),
            "uses_cov": bool(uses_cov),
            "eff_max_cov": int(eff_max_cov),
            "stage_fut_arr": stage_fut_arr,
            "col_map_arr": col_map_arr,
            "eff_future_columns": list(eff_future_columns),
            "dense_meta": dict(dense_meta),
            "dense_key": str(dense_key),
            "_stage_fut_ref": stage_future,
            "_stage_fut_snap": fut_snap,
        }
        with q_lock:
            if len(q_cache) >= _STAGE_DENSE_QUERY_CACHE_MAX and q_key not in q_cache:
                q_cache.pop(next(iter(q_cache)), None)
            q_cache[q_key] = q_record

        return (
            fit_aligned,
            stage_aligned,
            eff_params,
            uses_cov,
            eff_max_cov,
            stage_fut_arr,
            col_map_arr,
            eff_future_columns,
            dense_meta,
            dense_key,
        )

    @staticmethod
    def _build_tsfm_warmup_arrays(
        *,
        windows: np.ndarray,
        origin_steps: np.ndarray,
        fit_aligned: np.ndarray,
        columns: Sequence[str],
        spec: Mapping[str, Any],
        uses_cov: bool,
        eff_max_cov: int,
        stage_fut_slice: np.ndarray | None,
        col_map_arr: np.ndarray | None,
        future_columns: Sequence[str] = (),
        fit_segment_id: np.ndarray | None = None,
        valid_lengths: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        n_targets = len(spec.get("targets") or []) or (fit_aligned.shape[1] if fit_aligned.ndim == 2 else 1)
        fit_stats = (
            _fit_tsfm_stats(
                fit_aligned,
                n_targets,
                columns=columns,
                spec=spec,
                fit_segment_id=fit_segment_id,
            )
            if fit_aligned.shape[0] > 0
            else {}
        )
        if uses_cov and eff_max_cov > 0 and fit_aligned.shape[0] > 0 and "live_exog_mask" in fit_stats:
            sel_cov = _select_tsfm_covariates(
                fit_aligned,
                n_targets,
                fit_stats["live_exog_mask"],
                max_covariates=eff_max_cov,
                columns=columns,
                spec=spec,
            )
            if sel_cov is not None:
                fit_stats["selected_cov_indices"] = sel_cov
        in_arrays: dict[str, np.ndarray] = {
            "batch_windows": windows,
            "origin_steps": origin_steps,
            **fit_stats,
        }
        if valid_lengths is not None:
            in_arrays["valid_lengths"] = np.ascontiguousarray(valid_lengths, dtype=np.int64)
        if stage_fut_slice is not None and col_map_arr is not None:
            # Strictly fit-only live filter for paired future channels (>= min_coverage, default 0.20)
            # with explicit exemption for declared action channels.
            min_fut_cov = float(spec.get("min_coverage", 0.20))
            keep_ch = _live_future_channel_indices(
                fit_aligned,
                col_map_arr,
                min_coverage=min_fut_cov,
                future_columns=future_columns,
                spec=spec,
            )
            if keep_ch:
                in_arrays["future_covariates"] = np.ascontiguousarray(
                    stage_fut_slice[:, :, keep_ch], dtype=np.float64
                )
                in_arrays["future_to_past_col_map"] = np.asarray(col_map_arr[keep_ch], dtype=np.int32)
        return in_arrays

    @staticmethod
    def _kept_future_columns_for_tsfm(
        *,
        fit_aligned: np.ndarray,
        col_map_arr: np.ndarray | None,
        spec: Mapping[str, Any],
        future_columns: Sequence[str],
    ) -> list[str]:
        if col_map_arr is None or not future_columns:
            return []
        min_fut_cov = float(spec.get("min_coverage", 0.20))
        keep_ch = _live_future_channel_indices(
            fit_aligned,
            col_map_arr,
            min_coverage=min_fut_cov,
            future_columns=future_columns,
            spec=spec,
        )
        return [str(future_columns[ci]) for ci in keep_ch if 0 <= ci < len(future_columns)]

    def warmup_stage_tsfm(
        self,
        model_id: str,
        *,
        stage: str,
        columns: Sequence[str],
        fit_time: np.ndarray,
        fit_values: np.ndarray,
        stage_time: np.ndarray,
        stage_values: np.ndarray,
        step: str,
        spec: Mapping[str, Any],
        stage_future: np.ndarray | None = None,
        future_columns: Sequence[str] = (),
        future_to_past_col_map: Sequence[int] | None = None,
        masked_future_columns: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
        fit_segment_id: np.ndarray | None = None,
        stage_segment_id: np.ndarray | None = None,
        context_length: int = 512,
        params: Mapping[str, Any] | None = None,
        device: str | None = None,
        cache: ModelCache | None = None,
        timeout: float = 600.0,
        cancel: threading.Event | None = None,
        bypass_circuit_breaker: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Dense causal warmup over ALL ``0..len(stage_time)-1`` rows (never filtering by ``stream.ask``)."""

        with self._session_scope(session_id):
            sw0, lw0, comp0 = _thread_gpu_timing_snapshot()

            def _timing_extra() -> dict[str, float]:
                sw1, lw1, comp1 = _thread_gpu_timing_snapshot()
                sw_d = max(0.0, sw1 - sw0)
                lw_d = max(0.0, lw1 - lw0)
                comp_d = max(0.0, comp1 - comp0)
                out_t: dict[str, float] = {
                    "warmup_wait_seconds": round(sw_d + lw_d, 4),
                    "gpu_compute_seconds": round(comp_d, 4),
                }
                if lw_d > 0.0:
                    out_t["warmup_lock_wait_seconds"] = round(lw_d, 4)
                if sw_d > 0.0:
                    out_t["gpu_slot_wait_seconds"] = round(sw_d, 4)
                return out_t

            eff_cache = cache if cache is not None else self.cache
            eff_device = str(device or self.device).strip().lower()
            (
                fit_aligned,
                stage_aligned,
                eff_params,
                uses_cov,
                eff_max_cov,
                stage_fut_arr,
                col_map_arr,
                eff_future_columns,
                key_meta,
                stage_key,
            ) = self._prepare_tsfm_warmup_inputs(
                model_id,
                stage=stage,
                columns=columns,
                fit_time=fit_time,
                fit_values=fit_values,
                stage_time=stage_time,
                stage_values=stage_values,
                step=step,
                spec=spec,
                stage_future=stage_future,
                future_columns=future_columns,
                future_to_past_col_map=future_to_past_col_map,
                context_length=context_length,
                params=params,
                eff_device=eff_device,
                eff_cache=eff_cache,
                fit_segment_id=fit_segment_id,
                stage_segment_id=stage_segment_id,
                masked_future_columns=masked_future_columns,
            )
            lru_key = (str(eff_cache.root.resolve()), stage_key)
            eff_timeout = max(1.0, float(timeout))
            warmup_deadline = time.monotonic() + eff_timeout

            def _check_warmup_circuit_locked() -> None:
                if bypass_circuit_breaker:
                    return
                fail_rec = self._warmup_failures.get(lru_key)
                if fail_rec is None:
                    return
                expires_at = float(fail_rec[0])
                err_msg = str(fail_rec[1])
                failed_timeout = fail_rec[2]
                rec_mid = str(fail_rec[3]) if len(fail_rec) > 3 else model_id
                rec_stage = str(fail_rec[4]) if len(fail_rec) > 4 else str(stage)
                rec_skey = str(fail_rec[5]) if len(fail_rec) > 5 else stage_key
                rec_is_timeout = bool(fail_rec[6]) if len(fail_rec) > 6 else (failed_timeout is not None)
                now_t = time.monotonic()
                if now_t >= expires_at:
                    self._warmup_failures.pop(lru_key, None)
                    return
                if failed_timeout is None or eff_timeout <= float(failed_timeout) + 1e-6:
                    rem_s = max(0.0, expires_at - now_t)
                    raise WarmupCircuitBreakerOpen(
                        f"warmup_stage_tsfm circuit breaker open (model={rec_mid}, stage={rec_stage}, "
                        f"retry_after={rem_s:.0f}s, prior failure): {err_msg}",
                        model_id=rec_mid,
                        stage=rec_stage,
                        stage_key=rec_skey,
                        retry_after_seconds=rem_s,
                        original_error=err_msg,
                        failed_timeout=failed_timeout,
                        is_timeout=rec_is_timeout,
                    )

            with self._warmup_lock:
                if lru_key in self._stage_warmup_lru:
                    self._stage_warmup_lru.move_to_end(lru_key)
                    c_dev = self._stage_warmup_device.get(lru_key) or _normalize_device_label(eff_device)
                    return {
                        "forecasts": self._stage_warmup_lru[lru_key],
                        "cache_hit": True,
                        "stage_key": stage_key,
                        **({"device": c_dev, "device_used": c_dev} if c_dev else {}),
                        **_timing_extra(),
                    }
                _check_warmup_circuit_locked()

            with self._warmup_key_lock(lru_key, cancel=cancel, deadline=warmup_deadline):
                with self._warmup_lock:
                    if lru_key in self._stage_warmup_lru:
                        self._stage_warmup_lru.move_to_end(lru_key)
                        c_dev = self._stage_warmup_device.get(lru_key) or _normalize_device_label(eff_device)
                        return {
                            "forecasts": self._stage_warmup_lru[lru_key],
                            "cache_hit": True,
                            "stage_key": stage_key,
                            **({"device": c_dev, "device_used": c_dev} if c_dev else {}),
                            **_timing_extra(),
                        }
                    _check_warmup_circuit_locked()

                cached = eff_cache.get("infer", stage_key)
                if cached is not None:
                    dense = cached[0]["forecasts"]
                    c_dev = _extract_device_used(cached[1]) or _normalize_device_label(eff_device)
                    self._remember_stage_warmup(lru_key, dense, device_used=c_dev)
                    return {
                        "forecasts": dense,
                        "cache_hit": True,
                        "stage_key": stage_key,
                        **({"device": c_dev, "device_used": c_dev} if c_dev else {}),
                        **_timing_extra(),
                    }

                origin_steps_arr = np.asarray(stage_time, dtype=np.int64)
                windows, valid_lengths = _build_dense_causal_windows(
                    fit_aligned,
                    stage_aligned,
                    int(context_length),
                    fit_segment_id=fit_segment_id,
                    stage_segment_id=stage_segment_id,
                    return_valid_lengths=True,
                )
                in_arrays = self._build_tsfm_warmup_arrays(
                    windows=windows,
                    origin_steps=origin_steps_arr,
                    fit_aligned=fit_aligned,
                    columns=columns,
                    spec=spec,
                    uses_cov=uses_cov,
                    eff_max_cov=eff_max_cov,
                    stage_fut_slice=stage_fut_arr,
                    col_map_arr=col_map_arr,
                    future_columns=eff_future_columns,
                    fit_segment_id=fit_segment_id,
                    valid_lengths=valid_lengths,
                )
                worker_tsfm_params = dict(eff_params)
                if columns and "history_columns" not in worker_tsfm_params:
                    worker_tsfm_params["history_columns"] = [str(c) for c in columns]
                if "future_covariates" in in_arrays:
                    kept_fcols = self._kept_future_columns_for_tsfm(
                        fit_aligned=fit_aligned,
                        col_map_arr=col_map_arr,
                        spec=spec,
                        future_columns=eff_future_columns,
                    )
                    if kept_fcols:
                        worker_tsfm_params["future_columns"] = kept_fcols
                else:
                    worker_tsfm_params.pop("future_columns", None)

                n_stage = int(windows.shape[0])
                chunk_size = max(1, int(getattr(self, "_stage_tsfm_chunk_origins", _STAGE_TSFM_CHUNK_ORIGINS)))
                exp_targets = len(spec.get("targets") or []) or (
                    stage_aligned.shape[1] if stage_aligned.ndim == 2 else 1
                )
                exp_horizons = len(spec.get("horizons") or [1])
                last_guard: Any = None
                dev_used = ""

                def _handle_warmup_exec_error(
                    exc: TimeoutError | RuntimeError,
                    budget_rem: float,
                    *,
                    made_progress: bool = False,
                ) -> None:
                    if cancel is None or not cancel.is_set():
                        if isinstance(exc, TimeoutError):
                            # Never trip WarmupCircuitBreakerOpen on GPU queue-wait / lock-wait /
                            # shrunk-budget (<180s) TimeoutError, or when earlier chunks already made
                            # forward progress and were committed to cache (resume finishes cleanly).
                            # Genuine uncontended compute hangs with 0 chunk progress at substantial
                            # budget (>=180s) record an escalating-TTL timeout breaker.
                            eff_compute_budget = min(eff_timeout, float(budget_rem))
                            if (
                                not made_progress
                                and not _is_warmup_contention_timeout(exc)
                                and eff_compute_budget >= WARMUP_CIRCUIT_BREAKER_MIN_TIMEOUT_SECONDS
                            ):
                                with self._warmup_lock:
                                    self._record_warmup_timeout_failure_locked(
                                        lru_key,
                                        exc=exc,
                                        eff_timeout=eff_timeout,
                                        eff_compute_budget=eff_compute_budget,
                                        model_id=model_id,
                                        stage=str(stage),
                                        stage_key=stage_key,
                                    )
                        else:
                            with self._warmup_lock:
                                self._warmup_failures[lru_key] = (
                                    time.monotonic() + WARMUP_FAILURE_TTL,
                                    f"{type(exc).__name__}: {exc}"[:400],
                                    None,
                                    model_id,
                                    str(stage),
                                    stage_key,
                                    False,
                                    1,
                                )

                def _invoke_stage_worker(
                    call_arrays: dict[str, np.ndarray], call_budget: float
                ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
                    sw_b, _lw_b, comp_b = _thread_gpu_timing_snapshot()
                    t_wc0 = time.monotonic()
                    contention_timeout_s = False
                    try:
                        with self._gpu_priority_scope("bulk"):
                            return self._worker_call_with_arrays(
                                "forecast_tsfm",
                                {"model_id": model_id, "spec": dict(spec), "params": worker_tsfm_params},
                                call_arrays,
                                expect_out_arrays=True,
                                device=eff_device,
                                timeout=call_budget,
                                cancel=cancel,
                            )
                    except TimeoutError as exc:
                        contention_timeout_s = _is_warmup_contention_timeout(exc)
                        raise
                    finally:
                        sw_a, _lw_a, comp_a = _thread_gpu_timing_snapshot()
                        if not contention_timeout_s and comp_a <= comp_b:
                            fb_c = max(0.0, (time.monotonic() - t_wc0) - max(0.0, sw_a - sw_b))
                            if fb_c > 0.0:
                                self._record_gpu_timing(compute=fb_c)

                _, lw_post_lock, _ = _thread_gpu_timing_snapshot()
                lock_waited_s = max(0.0, lw_post_lock - lw0)

                if n_stage <= chunk_size:
                    call_rem = warmup_deadline - time.monotonic()
                    if call_rem <= 0.0 or (
                        lock_waited_s >= 0.5
                        and eff_timeout >= 5.0
                        and call_rem < _MIN_GPU_EXEC_BUDGET_AFTER_WAIT_SECONDS
                    ):
                        raise _ComputeSlotWaitTimeoutError(
                            f"warmup_stage_tsfm timed out waiting for warmup lock "
                            f"(remaining compute budget {max(0.0, call_rem):.2f}s of {eff_timeout:.1f}s)"
                        )
                    try:
                        res, out_arrays = _invoke_stage_worker(in_arrays, call_rem)
                    except (TimeoutError, RuntimeError) as exc:
                        _handle_warmup_exec_error(exc, call_rem)
                        raise
                    dense = out_arrays["forecasts"]
                    last_guard = res.get("guard")
                    self._record_hf_catalog_fallback_provenance(last_guard, model_id=str(model_id))
                    dev_used = _extract_device_used(res) or _normalize_device_label(eff_device)
                else:
                    # Bounded chunked dense warmup: executes <= chunk_size origins per worker call and
                    # caches each chunk incrementally to eff_cache so partial progress survives timeouts,
                    # releases the fair GPU slot between chunks, and never triggers a monolithic 900s stall.
                    chunk_outputs: list[np.ndarray] = []
                    full_fut_in = in_arrays.get("future_covariates")
                    shared_fit_in = {
                        k: v
                        for k, v in in_arrays.items()
                        if k not in ("batch_windows", "origin_steps", "future_covariates", "valid_lengths")
                    }
                    total_chunks = (n_stage + chunk_size - 1) // chunk_size
                    chunks_computed_this_call = 0
                    for c_idx, c_start in enumerate(range(0, n_stage, chunk_size)):
                        if cancel is not None and cancel.is_set():
                            raise RuntimeError("model broker call cancelled")
                        c_end = min(n_stage, c_start + chunk_size)
                        chunk_key = eff_cache.make_key(
                            "infer",
                            {
                                "op": "warmup_stage_tsfm_chunk",
                                "stage_key": stage_key,
                                "chunk_start": c_start,
                                "chunk_end": c_end,
                                "n_stage": n_stage,
                            },
                        )
                        cached_chunk = eff_cache.get("infer", chunk_key)
                        if cached_chunk is not None:
                            c_fc = cached_chunk[0].get("forecasts")
                            if (
                                isinstance(c_fc, np.ndarray)
                                and c_fc.ndim == 3
                                and c_fc.shape == (c_end - c_start, exp_targets, exp_horizons)
                            ):
                                chunk_outputs.append(np.ascontiguousarray(c_fc, dtype=np.float64))
                                if not dev_used:
                                    dev_used = _extract_device_used(cached_chunk[1])
                                continue
                        chunk_rem = warmup_deadline - time.monotonic()
                        if chunk_rem <= 0.0 or (
                            lock_waited_s >= 0.5
                            and eff_timeout >= 5.0
                            and chunks_computed_this_call == 0
                            and chunk_rem < _MIN_GPU_EXEC_BUDGET_AFTER_WAIT_SECONDS
                        ):
                            raise _ComputeSlotWaitTimeoutError(
                                f"warmup_stage_tsfm timed out after {eff_timeout:.1f}s "
                                f"(completed {c_idx}/{total_chunks} chunks)"
                            )
                        chunk_in_arrays: dict[str, np.ndarray] = {
                            **shared_fit_in,
                            "batch_windows": np.ascontiguousarray(windows[c_start:c_end]),
                            "origin_steps": np.ascontiguousarray(origin_steps_arr[c_start:c_end]),
                            "valid_lengths": np.ascontiguousarray(valid_lengths[c_start:c_end], dtype=np.int64),
                        }
                        if full_fut_in is not None:
                            chunk_in_arrays["future_covariates"] = np.ascontiguousarray(full_fut_in[c_start:c_end])
                        try:
                            res, out_arrays = _invoke_stage_worker(chunk_in_arrays, chunk_rem)
                        except (TimeoutError, RuntimeError) as exc:
                            _handle_warmup_exec_error(exc, chunk_rem, made_progress=(chunks_computed_this_call > 0))
                            raise
                        c_fc = np.ascontiguousarray(out_arrays["forecasts"], dtype=np.float64)
                        last_guard = res.get("guard")
                        self._record_hf_catalog_fallback_provenance(last_guard, model_id=str(model_id))
                        c_dev = _extract_device_used(res) or _normalize_device_label(eff_device)
                        if c_dev:
                            dev_used = c_dev
                        eff_cache.put(
                            "infer",
                            chunk_key,
                            {"forecasts": c_fc},
                            meta={
                                "op": "warmup_stage_tsfm_chunk",
                                "stage_key": stage_key,
                                "chunk_start": c_start,
                                "chunk_end": c_end,
                                "n_stage": n_stage,
                                **({"device_used": c_dev} if c_dev else {}),
                            },
                        )
                        chunks_computed_this_call += 1
                        chunk_outputs.append(c_fc)
                    dense = np.ascontiguousarray(np.concatenate(chunk_outputs, axis=0), dtype=np.float64)
                    if not dev_used:
                        dev_used = _normalize_device_label(eff_device)

                eff_cache.put(
                    "infer",
                    stage_key,
                    {"forecasts": dense},
                    meta={
                        **key_meta,
                        "guard": last_guard,
                        **({"device_used": dev_used} if dev_used else {}),
                    },
                )
                with self._warmup_lock:
                    self._warmup_failures.pop(lru_key, None)
                    self._warmup_timeout_strikes.pop(lru_key, None)
                    self._warmup_timeout_strike_meta.pop(lru_key, None)
                self._remember_stage_warmup(lru_key, dense, device_used=dev_used)
                return {
                    "forecasts": dense,
                    "cache_hit": False,
                    "stage_key": stage_key,
                    "guard": last_guard,
                    **({"device": dev_used, "device_used": dev_used} if dev_used else {}),
                    **_timing_extra(),
                }

    def warmup_probe_tsfm(
        self,
        model_id: str,
        *,
        stage: str,
        columns: Sequence[str],
        fit_time: np.ndarray,
        fit_values: np.ndarray,
        stage_time: np.ndarray,
        stage_values: np.ndarray,
        step: str,
        spec: Mapping[str, Any],
        probe_positions: Sequence[int] | np.ndarray,
        stage_future: np.ndarray | None = None,
        future_columns: Sequence[str] = (),
        future_to_past_col_map: Sequence[int] | None = None,
        masked_future_columns: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
        fit_segment_id: np.ndarray | None = None,
        stage_segment_id: np.ndarray | None = None,
        context_length: int = 512,
        params: Mapping[str, Any] | None = None,
        device: str | None = None,
        cache: ModelCache | None = None,
        timeout: float = 600.0,
        cancel: threading.Event | None = None,
        bypass_circuit_breaker: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Sparse causal TSFM inference ONLY on explicit non-sealed probe ``probe_positions``.

        Eliminates 683-1,101 step dense GPU warmup amplification per counterfactual perturbation while
        producing bit-identical per-origin lookback windows, fit-only stats, and covariate selection.
        Strictly prohibited on ``SEALED_STAGES``.
        """

        if str(stage) in SEALED_STAGES:
            raise PermissionError(f"warmup_probe_tsfm cannot run on sealed stage {stage!r}")
        with self._session_scope(session_id):
            sw0, lw0, comp0 = _thread_gpu_timing_snapshot()

            def _timing_extra() -> dict[str, float]:
                sw1, lw1, comp1 = _thread_gpu_timing_snapshot()
                sw_d = max(0.0, sw1 - sw0)
                lw_d = max(0.0, lw1 - lw0)
                comp_d = max(0.0, comp1 - comp0)
                out_t: dict[str, float] = {
                    "warmup_wait_seconds": round(sw_d + lw_d, 4),
                    "gpu_compute_seconds": round(comp_d, 4),
                }
                if lw_d > 0.0:
                    out_t["warmup_lock_wait_seconds"] = round(lw_d, 4)
                if sw_d > 0.0:
                    out_t["gpu_slot_wait_seconds"] = round(sw_d, 4)
                return out_t

            eff_cache = cache if cache is not None else self.cache
            eff_device = str(device or self.device).strip().lower()
            pos_arr = np.unique(np.asarray(probe_positions, dtype=np.int64).reshape(-1))
            if pos_arr.size == 0:
                self._validate_model_interface(str(model_id), "forecast_tsfm")
                n_t = len(spec.get("targets") or []) or 1
                n_h = len(spec.get("horizons") or [1])
                return {
                    "forecasts": np.empty((0, n_t, n_h), dtype=np.float64),
                    "positions": pos_arr,
                    "cache_hit": True,
                    "stage_key": "",
                    **_timing_extra(),
                }
            (
                fit_aligned,
                stage_aligned,
                eff_params,
                uses_cov,
                eff_max_cov,
                stage_fut_arr,
                col_map_arr,
                eff_future_columns,
                dense_meta,
                dense_key,
            ) = self._prepare_tsfm_warmup_inputs(
                model_id,
                stage=stage,
                columns=columns,
                fit_time=fit_time,
                fit_values=fit_values,
                stage_time=stage_time,
                stage_values=stage_values,
                step=step,
                spec=spec,
                stage_future=stage_future,
                future_columns=future_columns,
                future_to_past_col_map=future_to_past_col_map,
                context_length=context_length,
                params=params,
                eff_device=eff_device,
                eff_cache=eff_cache,
                fit_segment_id=fit_segment_id,
                stage_segment_id=stage_segment_id,
                masked_future_columns=masked_future_columns,
            )
            n_stage = int(stage_aligned.shape[0])
            if int(pos_arr[0]) < 0 or int(pos_arr[-1]) >= n_stage:
                raise ValueError(
                    f"probe_positions out of range [0, {n_stage}): {pos_arr[:4].tolist()}..{pos_arr[-1]}"
                )

            # Fast-path reuse: if an identical full dense stage warmup is ALREADY cached (e.g. unperturbed
            # univariate/past-only TSFM, or unperturbed base check), slice pos_arr directly with 0 GPU work!
            dense_lru_key = (str(eff_cache.root.resolve()), dense_key)
            dense_dev = ""
            with self._warmup_lock:
                cached_dense = self._stage_warmup_lru.get(dense_lru_key)
                if cached_dense is not None:
                    self._stage_warmup_lru.move_to_end(dense_lru_key)
                    dense_dev = self._stage_warmup_device.get(dense_lru_key) or ""
            if cached_dense is None:
                disk_dense = eff_cache.get("infer", dense_key)
                if disk_dense is not None:
                    cached_dense = disk_dense[0]["forecasts"]
                    dense_dev = _extract_device_used(disk_dense[1])
                    self._remember_stage_warmup(dense_lru_key, cached_dense, device_used=dense_dev)
            if cached_dense is not None:
                eff_dense_dev = dense_dev or _normalize_device_label(eff_device)
                return {
                    "forecasts": np.ascontiguousarray(cached_dense[pos_arr]),
                    "positions": pos_arr,
                    "cache_hit": True,
                    "stage_key": dense_key,
                    **({"device": eff_dense_dev, "device_used": eff_dense_dev} if eff_dense_dev else {}),
                    **_timing_extra(),
                }

            probe_meta: dict[str, Any] = {**dense_meta, "op": "warmup_probe_tsfm", "probe_positions": pos_arr.tolist()}
            probe_arrays: dict[str, np.ndarray] = {
                "fit_time": np.asarray(fit_time),
                "fit_values": fit_aligned,
                "stage_time": np.asarray(stage_time)[pos_arr],
                "stage_values": stage_aligned,
            }
            if fit_segment_id is not None:
                probe_arrays["fit_segment_id"] = _coerce_segment_id_array(fit_segment_id)
            if stage_segment_id is not None:
                probe_arrays["stage_segment_id"] = _coerce_segment_id_array(stage_segment_id)
            if stage_fut_arr is not None and col_map_arr is not None:
                probe_arrays["stage_future_probe"] = np.ascontiguousarray(stage_fut_arr[pos_arr])
            probe_key = eff_cache.make_key("infer", probe_meta, probe_arrays)
            lru_key = (str(eff_cache.root.resolve()), probe_key)
            eff_timeout = max(1.0, float(timeout))
            warmup_deadline = time.monotonic() + eff_timeout

            def _check_probe_circuit_locked() -> None:
                if bypass_circuit_breaker:
                    return
                for cb_key in (lru_key, dense_lru_key):
                    fail_rec = self._warmup_failures.get(cb_key)
                    if fail_rec is None:
                        continue
                    expires_at = float(fail_rec[0])
                    err_msg = str(fail_rec[1])
                    failed_timeout = fail_rec[2]
                    rec_mid = str(fail_rec[3]) if len(fail_rec) > 3 else model_id
                    rec_stage = str(fail_rec[4]) if len(fail_rec) > 4 else str(stage)
                    rec_skey = str(fail_rec[5]) if len(fail_rec) > 5 else probe_key
                    rec_is_timeout = bool(fail_rec[6]) if len(fail_rec) > 6 else (failed_timeout is not None)
                    now_t = time.monotonic()
                    if now_t >= expires_at:
                        self._warmup_failures.pop(cb_key, None)
                        continue
                    if failed_timeout is None or eff_timeout <= float(failed_timeout) + 1e-6:
                        rem_s = max(0.0, expires_at - now_t)
                        raise WarmupCircuitBreakerOpen(
                            f"warmup_probe_tsfm circuit breaker open (model={rec_mid}, stage={rec_stage}, "
                            f"retry_after={rem_s:.0f}s, prior failure): {err_msg}",
                            model_id=rec_mid,
                            stage=rec_stage,
                            stage_key=rec_skey,
                            retry_after_seconds=rem_s,
                            original_error=err_msg,
                            failed_timeout=failed_timeout,
                            is_timeout=rec_is_timeout,
                        )

            with self._warmup_lock:
                if lru_key in self._stage_warmup_lru:
                    self._stage_warmup_lru.move_to_end(lru_key)
                    c_dev = self._stage_warmup_device.get(lru_key) or _normalize_device_label(eff_device)
                    return {
                        "forecasts": self._stage_warmup_lru[lru_key],
                        "positions": pos_arr,
                        "cache_hit": True,
                        "stage_key": probe_key,
                        **({"device": c_dev, "device_used": c_dev} if c_dev else {}),
                        **_timing_extra(),
                    }
                _check_probe_circuit_locked()

            with self._warmup_key_lock(lru_key, cancel=cancel, deadline=warmup_deadline):
                with self._warmup_lock:
                    if lru_key in self._stage_warmup_lru:
                        self._stage_warmup_lru.move_to_end(lru_key)
                        c_dev = self._stage_warmup_device.get(lru_key) or _normalize_device_label(eff_device)
                        return {
                            "forecasts": self._stage_warmup_lru[lru_key],
                            "positions": pos_arr,
                            "cache_hit": True,
                            "stage_key": probe_key,
                            **({"device": c_dev, "device_used": c_dev} if c_dev else {}),
                            **_timing_extra(),
                        }
                    _check_probe_circuit_locked()

                windows, valid_lengths = _build_sparse_causal_windows(
                    fit_aligned,
                    stage_aligned,
                    pos_arr,
                    int(context_length),
                    fit_segment_id=fit_segment_id,
                    stage_segment_id=stage_segment_id,
                    return_valid_lengths=True,
                )
                in_arrays = self._build_tsfm_warmup_arrays(
                    windows=windows,
                    origin_steps=np.asarray(stage_time, dtype=np.int64)[pos_arr],
                    fit_aligned=fit_aligned,
                    columns=columns,
                    spec=spec,
                    uses_cov=uses_cov,
                    eff_max_cov=eff_max_cov,
                    stage_fut_slice=stage_fut_arr[pos_arr] if stage_fut_arr is not None else None,
                    col_map_arr=col_map_arr,
                    future_columns=eff_future_columns,
                    fit_segment_id=fit_segment_id,
                    valid_lengths=valid_lengths,
                )
                worker_probe_params = dict(eff_params)
                if columns and "history_columns" not in worker_probe_params:
                    worker_probe_params["history_columns"] = [str(c) for c in columns]
                if "future_covariates" in in_arrays:
                    kept_fcols_p = self._kept_future_columns_for_tsfm(
                        fit_aligned=fit_aligned,
                        col_map_arr=col_map_arr,
                        spec=spec,
                        future_columns=eff_future_columns,
                    )
                    if kept_fcols_p:
                        worker_probe_params["future_columns"] = kept_fcols_p
                else:
                    worker_probe_params.pop("future_columns", None)
                _, lw_post_lock_p, _ = _thread_gpu_timing_snapshot()
                lock_waited_p = max(0.0, lw_post_lock_p - lw0)
                call_rem = warmup_deadline - time.monotonic()
                if call_rem <= 0.0 or (
                    lock_waited_p >= 0.5
                    and eff_timeout >= 5.0
                    and call_rem < _MIN_GPU_EXEC_BUDGET_AFTER_WAIT_SECONDS
                ):
                    raise _ComputeSlotWaitTimeoutError(
                        f"warmup_probe_tsfm timed out waiting for warmup lock "
                        f"(remaining compute budget {max(0.0, call_rem):.2f}s of {eff_timeout:.1f}s)"
                    )
                sw_pb, _lw_pb, comp_pb = _thread_gpu_timing_snapshot()
                t_wc_p = time.monotonic()
                contention_timeout_p = False
                try:
                    with self._gpu_priority_scope("fast"):
                        res, out_arrays = self._worker_call_with_arrays(
                            "forecast_tsfm",
                            {"model_id": model_id, "spec": dict(spec), "params": worker_probe_params},
                            in_arrays,
                            expect_out_arrays=True,
                            device=eff_device,
                            timeout=call_rem,
                            cancel=cancel,
                        )
                except (TimeoutError, RuntimeError) as exc:
                    if isinstance(exc, TimeoutError):
                        contention_timeout_p = _is_warmup_contention_timeout(exc)
                    if cancel is None or not cancel.is_set():
                        if isinstance(exc, TimeoutError):
                            eff_compute_budget = min(eff_timeout, call_rem)
                            if (
                                not contention_timeout_p
                                and eff_compute_budget >= WARMUP_CIRCUIT_BREAKER_MIN_TIMEOUT_SECONDS
                            ):
                                with self._warmup_lock:
                                    self._record_warmup_timeout_failure_locked(
                                        lru_key,
                                        exc=exc,
                                        eff_timeout=eff_timeout,
                                        eff_compute_budget=eff_compute_budget,
                                        model_id=model_id,
                                        stage=str(stage),
                                        stage_key=probe_key,
                                    )
                        else:
                            with self._warmup_lock:
                                self._warmup_failures[lru_key] = (
                                    time.monotonic() + WARMUP_FAILURE_TTL,
                                    f"{type(exc).__name__}: {exc}"[:400],
                                    None,
                                    model_id,
                                    str(stage),
                                    probe_key,
                                    False,
                                    1,
                                )
                    raise
                finally:
                    sw_pa, _lw_pa, comp_pa = _thread_gpu_timing_snapshot()
                    if not contention_timeout_p and comp_pa <= comp_pb:
                        fb_cp = max(0.0, (time.monotonic() - t_wc_p) - max(0.0, sw_pa - sw_pb))
                        if fb_cp > 0.0:
                            self._record_gpu_timing(compute=fb_cp)
                sparse_fc = out_arrays["forecasts"]
                self._record_hf_catalog_fallback_provenance(res.get("guard"), model_id=str(model_id))
                dev_used = _extract_device_used(res) or _normalize_device_label(eff_device)
                with self._warmup_lock:
                    self._warmup_failures.pop(lru_key, None)
                    self._warmup_timeout_strikes.pop(lru_key, None)
                    self._warmup_timeout_strike_meta.pop(lru_key, None)
                self._remember_stage_warmup(lru_key, sparse_fc, device_used=dev_used)
                return {
                    "forecasts": sparse_fc,
                    "positions": pos_arr,
                    "cache_hit": False,
                    "stage_key": probe_key,
                    "guard": res.get("guard"),
                    **({"device": dev_used, "device_used": dev_used} if dev_used else {}),
                    **_timing_extra(),
                }

    @contextlib.contextmanager
    def _warmup_key_lock(
        self,
        lru_key: tuple[str, str],
        *,
        cancel: threading.Event | None = None,
        deadline: float | None = None,
    ) -> Any:
        with self._warmup_inflight_lock:
            entry = self._warmup_inflight.get(lru_key)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._warmup_inflight[lru_key] = entry
            entry[1] += 1
            key_lock: threading.Lock = entry[0]
        acquired = False
        try:
            if not key_lock.acquire(blocking=False):
                t_lock0 = time.monotonic()
                try:
                    while True:
                        if cancel is not None and cancel.is_set():
                            raise RuntimeError("model broker call cancelled")
                        wait_slice = 0.2
                        if deadline is not None:
                            rem = deadline - time.monotonic()
                            if rem <= 0.0:
                                if key_lock.acquire(blocking=False):
                                    break
                                raise _ComputeSlotWaitTimeoutError(
                                    "warmup_stage_tsfm timed out waiting for warmup lock"
                                )
                            wait_slice = min(0.2, rem)
                        if key_lock.acquire(timeout=wait_slice):
                            break
                finally:
                    self._record_gpu_timing(lock_wait=max(0.0, time.monotonic() - t_lock0))
            acquired = True
            yield
        finally:
            if acquired:
                key_lock.release()
            with self._warmup_inflight_lock:
                entry[1] -= 1
                if entry[1] <= 0:
                    self._warmup_inflight.pop(lru_key, None)

    def _remember_stage_warmup(
        self, key: tuple[str, str], dense: np.ndarray, *, device_used: str = ""
    ) -> None:
        norm_dev = _normalize_device_label(device_used)
        with self._warmup_lock:
            self._stage_warmup_lru[key] = dense
            if norm_dev:
                self._stage_warmup_device[key] = norm_dev
            self._stage_warmup_lru.move_to_end(key)
            while len(self._stage_warmup_lru) > _STAGE_LRU_MAX:
                evicted_key, _ = self._stage_warmup_lru.popitem(last=False)
                self._stage_warmup_device.pop(evicted_key, None)

    def fit_tabular(
        self,
        model_id: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        action_monotonicity: Sequence[Any] | None = None,
        session_id: str = "default",
        config: Mapping[str, Any] | None = None,
        seed: int = 0,
        device: str | None = None,
        cache: ModelCache | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[str, bool]:
        eff_cache = cache if cache is not None else self.cache
        eff_device = str(device or self.device).strip().lower()
        self._validate_model_interface(str(model_id), "fit_tabular")
        x_arr = np.asarray(X_train, dtype=np.float64)
        y_arr = np.asarray(y_train, dtype=np.float64)
        cfg_dict = dict(config or {})
        if action_monotonicity is not None:
            cfg_dict["action_monotonicity"] = action_monotonicity
        tab_lane = _classify_worker_lane("fit_tabular", {"model_id": model_id})
        used_widx: list[int] = []
        res, _ = self._worker_call_with_arrays(
            "fit_tabular",
            {
                "model_id": model_id,
                "session_id": str(session_id),
                "config": cfg_dict,
                "seed": int(seed),
            },
            {"X_train": x_arr, "y_train": y_arr},
            expect_out_arrays=False,
            device=eff_device,
            lane=tab_lane,
            worker_idx_out=used_widx,
            timeout=timeout,
            cancel=cancel,
        )
        handle = str(res["handle"])
        dev_used = _extract_device_used(res) or ("cpu" if tab_lane == "cpu" else _normalize_device_label(eff_device))
        _record_meta_device(meta_out, dev_used)
        fit_fp = eff_cache.make_key(
            "infer",
            {
                "op": "fit_tabular",
                "model_id": model_id,
                "device": eff_device,
                "resolved_device": dev_used,
                "trainer_code_version": _trainer_code_version(),
                "config": cfg_dict,
                "seed": int(seed),
            },
            {"X_train": x_arr, "y_train": y_arr},
        )
        self._remember_handle(
            str(session_id),
            handle,
            {
                "kind": "tabular",
                "fp": fit_fp,
                "lane": tab_lane,
                "worker_idx": used_widx[0] if used_widx else 0,
                **({"device_used": dev_used} if dev_used else {}),
            },
        )
        return handle, False

    def predict_tabular(
        self,
        handle: str,
        X_test: np.ndarray,
        *,
        session_id: str = "default",
        cache: ModelCache | None = None,
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, bool]:
        eff_cache = cache if cache is not None else self.cache
        rec = self._get_handle_record(str(session_id), str(handle), kind="tabular")
        if rec is None:
            raise KeyError(f"unknown or expired tabular handle {handle!r}")
        x_arr = np.asarray(X_test, dtype=np.float64)
        mem_key = eff_cache.make_key(
            "infer",
            {
                "op": "predict_tabular",
                "cache_root": str(eff_cache.root.resolve()),
                "fit_fp": rec["fp"],
            },
            {"X_test": x_arr},
        )
        # Keep streaming per-origin handle predictions in a bounded in-memory LRU (zero per-origin disk files).
        with self._handle_pred_lock:
            cached = self._handle_pred_lru.get(mem_key)
            if cached is not None:
                self._handle_pred_lru.move_to_end(mem_key)
        if cached is not None:
            c_dev = _extract_device_used(cached[1]) or _normalize_device_label(rec.get("device_used"))
            _record_meta_device(meta_out, c_dev)
            return cached[0]["predictions"].copy(), True
        with self._gpu_priority_scope("fast"):
            res, out = self._worker_call_with_arrays(
                "predict_tabular",
                {"handle": str(handle), "session_id": str(session_id)},
                {"X_test": x_arr},
                expect_out_arrays=True,
                lane=str(rec.get("lane") or "cpu"),
                worker_idx=int(rec.get("worker_idx", 0)),
                timeout=timeout,
                cancel=cancel,
            )
        pred = out["predictions"]
        dev_used = _extract_device_used(res) or _normalize_device_label(rec.get("device_used"))
        _record_meta_device(meta_out, dev_used)
        with self._handle_pred_lock:
            self._handle_pred_lru[mem_key] = (
                {"predictions": np.array(pred, copy=True)},
                {"device_used": dev_used} if dev_used else {},
            )
            self._handle_pred_lru.move_to_end(mem_key)
            while len(self._handle_pred_lru) > _ARTIFACT_PRED_LRU_MAX:
                self._handle_pred_lru.popitem(last=False)
        return pred, False

    def predict_tabular_batch(
        self,
        requests: Sequence[tuple[str, np.ndarray]],
        *,
        session_id: str = "default",
        cache: ModelCache | None = None,
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[list[np.ndarray], bool]:
        if not requests:
            return [], True
        if len(requests) == 1:
            pred, hit = self.predict_tabular(
                requests[0][0],
                requests[0][1],
                session_id=session_id,
                cache=cache,
                timeout=timeout,
                cancel=cancel,
                meta_out=meta_out,
            )
            return [pred], hit

        eff_cache = cache if cache is not None else self.cache
        cache_root = str(eff_cache.root.resolve())
        sid = str(session_id)

        results: list[np.ndarray | None] = [None] * len(requests)
        misses_by_worker: dict[tuple[str, int], list[tuple[str, str, np.ndarray, list[int]]]] = {}
        miss_index: dict[tuple[str, int, str], list[int]] = {}
        any_miss = False
        batch_devs: set[str] = set()

        prepared: list[tuple[int, str, str, int, str, np.ndarray, str]] = []
        for idx, (handle, x_test) in enumerate(requests):
            h_str = str(handle)
            rec = self._get_handle_record(sid, h_str, kind="tabular")
            if rec is None:
                raise KeyError(f"unknown or expired tabular handle {h_str!r}")
            x_arr = np.asarray(x_test, dtype=np.float64)
            mem_key = eff_cache.make_key(
                "infer",
                {
                    "op": "predict_tabular",
                    "cache_root": cache_root,
                    "fit_fp": rec["fp"],
                },
                {"X_test": x_arr},
            )
            lane = str(rec.get("lane") or "cpu")
            widx = int(rec.get("worker_idx", 0))
            rec_dev = _normalize_device_label(rec.get("device_used"))
            prepared.append((idx, h_str, lane, widx, mem_key, x_arr, rec_dev))

        with self._handle_pred_lock:
            for idx, h_str, lane, widx, mem_key, x_arr, rec_dev in prepared:
                cached = self._handle_pred_lru.get(mem_key)
                if cached is not None:
                    self._handle_pred_lru.move_to_end(mem_key)
                    results[idx] = cached[0]["predictions"].copy()
                    c_dev = _extract_device_used(cached[1]) or rec_dev
                    if c_dev:
                        batch_devs.add(c_dev)
                else:
                    any_miss = True
                    if rec_dev:
                        batch_devs.add(rec_dev)
                    dedup_key = (lane, widx, mem_key)
                    existing_targets = miss_index.get(dedup_key)
                    if existing_targets is not None:
                        existing_targets.append(idx)
                    else:
                        targets = [idx]
                        miss_index[dedup_key] = targets
                        misses_by_worker.setdefault((lane, widx), []).append((mem_key, h_str, x_arr, targets))

        if not any_miss:
            pri_dev = (
                "cuda"
                if "cuda" in batch_devs
                else ("mps" if "mps" in batch_devs else (sorted(batch_devs)[0] if batch_devs else ""))
            )
            _record_meta_device(meta_out, pri_dev)
            return [r for r in results if r is not None], True

        for (lane, widx), lane_misses in misses_by_worker.items():
            in_arrays = {f"X_{j}": x_arr for j, (_, _, x_arr, _) in enumerate(lane_misses)}
            handles = [h_str for _, h_str, _, _ in lane_misses]
            with self._gpu_priority_scope("fast"):
                res, out = self._worker_call_with_arrays(
                    "predict_tabular_batch",
                    {"handles": handles, "session_id": sid},
                    in_arrays,
                    expect_out_arrays=True,
                    lane=lane,
                    worker_idx=widx,
                    timeout=timeout,
                    cancel=cancel,
                )
            lane_dev = _extract_device_used(res) or ("cpu" if lane == "cpu" else "")
            if lane_dev:
                batch_devs.add(lane_dev)
            with self._handle_pred_lock:
                for j, (mem_key, _, _, targets) in enumerate(lane_misses):
                    pred = out[f"pred_{j}"]
                    self._handle_pred_lru[mem_key] = (
                        {"predictions": np.array(pred, copy=True)},
                        {"device_used": lane_dev} if lane_dev else {},
                    )
                    self._handle_pred_lru.move_to_end(mem_key)
                    for orig_idx in targets:
                        results[orig_idx] = np.array(pred, copy=True)
                while len(self._handle_pred_lru) > _ARTIFACT_PRED_LRU_MAX:
                    self._handle_pred_lru.popitem(last=False)

        pri_dev = (
            "cuda"
            if "cuda" in batch_devs
            else ("mps" if "mps" in batch_devs else (sorted(batch_devs)[0] if batch_devs else ""))
        )
        _record_meta_device(meta_out, pri_dev)
        return [r for r in results if r is not None], False

    def fit_sequence(
        self,
        trainer_id: str,
        history: np.ndarray,
        spec: Mapping[str, Any],
        *,
        future: np.ndarray | None = None,
        future_columns: Sequence[str] | None = None,
        columns: Sequence[str] | None = None,
        segment_id: np.ndarray | None = None,
        action_monotonicity: Sequence[Any] | None = None,
        two_stage_orthogonal: bool | None = None,
        control_blind: bool | None = None,
        session_id: str = "default",
        config: Mapping[str, Any] | None = None,
        seed: int = 0,
        device: str | None = None,
        cache: ModelCache | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[str, bool]:
        eff_cache = cache if cache is not None else self.cache
        eff_device = str(device or self.device).strip().lower()
        self._validate_model_interface(str(trainer_id), "fit_sequence")
        hist_arr = _align_target_columns(np.asarray(history, dtype=np.float64), columns, spec)
        cfg_dict = dict(config or {})
        if action_monotonicity is not None:
            cfg_dict["action_monotonicity"] = action_monotonicity
        if two_stage_orthogonal is not None:
            cfg_dict["two_stage_orthogonal"] = bool(two_stage_orthogonal)
        if control_blind is not None:
            cfg_dict["control_blind"] = bool(control_blind)
        spec_dict = dict(spec)
        fut_cols = [str(c) for c in (future_columns or ())]
        in_arrays: dict[str, np.ndarray] = {"history": hist_arr}
        if future is not None:
            in_arrays["future"] = np.asarray(future, dtype=np.float64)
        if segment_id is not None:
            in_arrays["segment_id"] = _coerce_segment_id_array(segment_id)
        seq_lane = _classify_worker_lane("fit_sequence", {"trainer_id": trainer_id})
        used_seq_widx: list[int] = []
        res, _ = self._worker_call_with_arrays(
            "fit_sequence",
            {
                "trainer_id": trainer_id,
                "session_id": str(session_id),
                "spec": spec_dict,
                "config": cfg_dict,
                "seed": int(seed),
                **({"future_columns": fut_cols} if fut_cols else {}),
            },
            in_arrays,
            expect_out_arrays=False,
            device=eff_device,
            lane=seq_lane,
            worker_idx_out=used_seq_widx,
            timeout=timeout,
            cancel=cancel,
        )
        handle = str(res["handle"])
        dev_used = _extract_device_used(res) or ("cpu" if seq_lane == "cpu" else _normalize_device_label(eff_device))
        _record_meta_device(meta_out, dev_used)
        fit_fp = eff_cache.make_key(
            "infer",
            {
                "op": "fit_sequence",
                "trainer_id": trainer_id,
                "device": eff_device,
                "resolved_device": dev_used,
                "trainer_code_version": _trainer_code_version(),
                "spec": spec_dict,
                "config": cfg_dict,
                "seed": int(seed),
                "future_columns": fut_cols,
            },
            in_arrays,
        )
        self._remember_handle(
            str(session_id),
            handle,
            {
                "kind": "sequence",
                "fp": fit_fp,
                "lane": seq_lane,
                "worker_idx": used_seq_widx[0] if used_seq_widx else 0,
                "targets": list(spec_dict.get("targets") or []),
                "horizons": [int(h) for h in (spec_dict.get("horizons") or [])],
                "future_columns": fut_cols,
                **({"device_used": dev_used} if dev_used else {}),
            },
        )
        return handle, False

    def predict_sequence(
        self,
        handle: str,
        history_tail: np.ndarray,
        spec: Mapping[str, Any] | None = None,
        *,
        columns: Sequence[str] | None = None,
        future: np.ndarray | None = None,
        future_columns: Sequence[str] | None = None,
        segment_id: np.ndarray | None = None,
        session_id: str = "default",
        cache: ModelCache | None = None,
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[dict[str, list[float]], bool]:
        eff_cache = cache if cache is not None else self.cache
        rec = self._get_handle_record(str(session_id), str(handle), kind="sequence")
        if rec is None:
            raise KeyError(f"unknown or expired sequence handle {handle!r}")
        rec_targets = list(rec.get("targets") or [])
        align_spec: Mapping[str, Any] = {"targets": rec_targets} if rec_targets else (spec or {})
        arr = _align_target_columns(np.asarray(history_tail, dtype=np.float64), columns, align_spec)
        fut_cols = [str(c) for c in (future_columns or ())]
        in_arrays: dict[str, np.ndarray] = {"history_tail": arr}
        if future is not None:
            in_arrays["future"] = np.asarray(future, dtype=np.float64)
        if segment_id is not None:
            in_arrays["segment_id"] = _coerce_segment_id_array(segment_id)
        mem_key = eff_cache.make_key(
            "infer",
            {
                "op": "predict_sequence",
                "cache_root": str(eff_cache.root.resolve()),
                "fit_fp": rec["fp"],
                "future_columns": fut_cols,
            },
            in_arrays,
        )
        with self._handle_pred_lock:
            cached = self._handle_pred_lru.get(mem_key)
            if cached is not None:
                self._handle_pred_lru.move_to_end(mem_key)
        if cached is not None:
            c_arrays, c_meta = cached
            c_dev = _extract_device_used(c_meta) or _normalize_device_label(rec.get("device_used"))
            _record_meta_device(meta_out, c_dev)
            trained_targets = list(c_meta.get("targets") or rec.get("targets") or [])
            trained_horizons = [int(h) for h in (c_meta.get("horizons") or rec.get("horizons") or [])]
            eff_spec = spec or {"targets": trained_targets, "horizons": trained_horizons}
            return (
                _forecasts_matrix_to_dict(
                    c_arrays["forecasts"],
                    eff_spec,
                    trained_targets=trained_targets,
                    trained_horizons=trained_horizons,
                ),
                True,
            )
        with self._gpu_priority_scope("fast"):
            res, out = self._worker_call_with_arrays(
                "predict_sequence",
                {
                    "handle": str(handle),
                    "session_id": str(session_id),
                    **({"future_columns": fut_cols} if fut_cols else {}),
                },
                in_arrays,
                expect_out_arrays=True,
                lane=str(rec.get("lane") or "cpu"),
                worker_idx=int(rec.get("worker_idx", 0)),
                timeout=timeout,
                cancel=cancel,
            )
        fc_mat = out["forecasts"]
        dev_used = _extract_device_used(res) or _normalize_device_label(rec.get("device_used"))
        _record_meta_device(meta_out, dev_used)
        trained_targets = list(res.get("targets") or rec.get("targets") or [])
        trained_horizons = [int(h) for h in (res.get("horizons") or rec.get("horizons") or [])]
        eff_spec = spec or {"targets": trained_targets, "horizons": trained_horizons}
        with self._handle_pred_lock:
            self._handle_pred_lru[mem_key] = (
                {"forecasts": np.array(fc_mat, copy=True)},
                {
                    "targets": trained_targets,
                    "horizons": trained_horizons,
                    **({"device_used": dev_used} if dev_used else {}),
                },
            )
            self._handle_pred_lru.move_to_end(mem_key)
            while len(self._handle_pred_lru) > _ARTIFACT_PRED_LRU_MAX:
                self._handle_pred_lru.popitem(last=False)
        return (
            _forecasts_matrix_to_dict(
                fc_mat,
                eff_spec,
                trained_targets=trained_targets,
                trained_horizons=trained_horizons,
            ),
            False,
        )

    def fit_custom_model(
        self,
        script_source: str,
        history: np.ndarray,
        spec: Mapping[str, Any],
        *,
        future: np.ndarray | None = None,
        columns: Sequence[str] | None = None,
        future_columns: Sequence[str] | None = None,
        segment_id: np.ndarray | None = None,
        session_id: str = "default",
        config: Mapping[str, Any] | None = None,
        device: str | None = None,
        cache: ModelCache | None = None,
        timeout: float = 180.0,
        cancel: threading.Event | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[str, bool]:
        """Train an agent-designed model strictly on causal ``history``/``future`` in a no-network sandbox."""

        if not isinstance(script_source, str) or not script_source.strip():
            raise ValueError("script_source must be a non-empty Python source string")
        script_bytes = script_source.encode("utf-8")
        if len(script_bytes) > MAX_MODEL_DEF_BYTES:
            raise ValueError(f"script_source exceeds {MAX_MODEL_DEF_BYTES} bytes")
        try:
            ast.parse(script_source, filename="custom_model.py")
        except SyntaxError as exc:
            raise ValueError(f"script_source has invalid Python syntax: {exc}") from None

        eff_cache = cache if cache is not None else self.cache
        eff_device = str(device or self.device).strip().lower()
        allow_gpu = eff_device != "cpu"
        hist_arr = _align_target_columns(np.asarray(history, dtype=np.float64), columns, spec)
        spec_dict = jsonable(dict(spec or {}))
        if columns:
            aligned_cols, _ = _column_alignment(
                columns,
                spec or {},
                hist_arr.shape[1] if hist_arr.ndim == 2 else 1,
            )
            spec_dict.setdefault("_history_columns", aligned_cols)
        if future_columns:
            spec_dict.setdefault("_future_columns", [str(c) for c in future_columns])
        cfg_dict = jsonable(dict(config or {}))

        in_arrays: dict[str, np.ndarray] = {"history": hist_arr}
        if future is not None:
            in_arrays["future"] = np.asarray(future, dtype=np.float64)
        if segment_id is not None:
            in_arrays["segment_id"] = _coerce_segment_id_array(segment_id)

        eff_timeout = max(1.0, float(timeout))
        scratch_parent = _sandbox.scratch_root()
        fit_base = Path(tempfile.mkdtemp(prefix="ecogym-custom-fit-", dir=scratch_parent))
        handle_dir: Path | None = None
        try:
            ro_dir = _stage_readonly_dir(
                fit_base / "ro",
                {
                    "custom_model.py": script_bytes,
                    "_ecogym_custom_fit_runner.py": _SANDBOX_CUSTOM_FIT_RUNNER.encode("utf-8"),
                    "_ecogym_models_shim.py": _client_shim_bytes(),
                    _sandbox_py.TRAIN_SDK_FILENAME: _sandbox_py.generate_train_sdk_source().encode("utf-8"),
                },
            )
            work_dir = fit_base / "work"
            out_dir = work_dir / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            in_npz = work_dir / "fit_input.npz"
            meta_json = work_dir / "fit_meta.json"
            _save_npz_safe(in_npz, in_arrays)
            meta_json.write_text(json.dumps({"spec": spec_dict, "config": cfg_dict}) + "\n", encoding="utf-8")
            profile_path = fit_base / "fit.sb"

            py_exe = self._resolve_worker_python()
            rt = _sandbox_runtime_for(py_exe)
            env = _ensure_offline_acquired_env(_sandbox.custom_trainer_env(work_dir, allow_gpu=allow_gpu))
            argv = [
                str(py_exe),
                "-I",
                "-B",
                str(ro_dir / "_ecogym_custom_fit_runner.py"),
                "--script",
                str(ro_dir / "custom_model.py"),
                "--input-npz",
                str(in_npz),
                "--meta-json",
                str(meta_json),
                "--output-dir",
                str(out_dir),
            ]
            cmd = _sandbox.confine_model_inference(
                work_dir, ro_dir, rt, profile_path, argv, allow_gpu=allow_gpu
            )
            slot_cm = (
                self._fair_gpu_slot(timeout=eff_timeout, cancel=cancel)
                if allow_gpu
                else _enter_slot(_cpu_model_slot, cancel=cancel, timeout=eff_timeout)
            )
            with slot_cm:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(work_dir),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                )
                stdout_chunks: list[bytes] = []
                stderr_chunks: list[bytes] = []
                t_out = threading.Thread(
                    target=drain_stream_bounded, args=(proc.stdout, stdout_chunks, 100_000), daemon=True
                )
                t_err = threading.Thread(
                    target=drain_stream_bounded, args=(proc.stderr, stderr_chunks, 100_000), daemon=True
                )
                t_out.start()
                t_err.start()

                deadline = time.monotonic() + eff_timeout
                cancelled = False
                timed_out = False
                while proc.poll() is None:
                    if cancel is not None and cancel.is_set():
                        cancelled = True
                        kill_process_tree(proc, timeout=3.0, graceful=True)
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        timed_out = True
                        kill_process_tree(proc, timeout=3.0)
                        break
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=min(0.15, rem))
                t_out.join(timeout=1.0)
                t_err.join(timeout=1.0)
                if cancelled:
                    raise RuntimeError("fit_custom_model cancelled")
                if timed_out:
                    raise TimeoutError(f"fit_custom_model timed out after {eff_timeout:.1f}s")
                if proc.returncode != 0:
                    err_txt = b"".join(stderr_chunks).decode("utf-8", "replace")
                    out_txt = b"".join(stdout_chunks).decode("utf-8", "replace")
                    tail = (err_txt or out_txt).strip()[-1200:]
                    raise RuntimeError(f"fit_custom_model exited with code {proc.returncode}: {tail}")

            resolved_work = work_dir.resolve()
            if out_dir.is_symlink() or not out_dir.is_dir():
                raise PermissionError("fit_custom_model output directory was replaced with symlink or non-directory")
            resolved_out = out_dir.resolve()
            if not resolved_out.is_relative_to(resolved_work):
                raise PermissionError("fit_custom_model output directory escaped sandbox work_dir")

            res_path = out_dir / "fit_result.json"
            if (
                res_path.is_symlink()
                or not res_path.is_file()
                or not res_path.resolve().is_relative_to(resolved_out)
            ):
                raise RuntimeError("fit_custom_model produced no fit_result.json")
            fit_meta = json.loads(res_path.read_text(encoding="utf-8"))
            wf = str(fit_meta.get("weights_file") or "")
            wpath = out_dir / wf
            if (
                not wf
                or "/" in wf
                or "\\" in wf
                or ".." in wf
                or wpath.is_symlink()
                or not wpath.is_file()
                or not wpath.resolve().is_relative_to(resolved_out)
                or wpath.suffix.lower() in FORBIDDEN_WEIGHT_SUFFIXES
                or wpath.suffix.lower() not in ALLOWED_WEIGHT_SUFFIXES
            ):
                raise ValueError(f"fit_custom_model produced invalid/forbidden weights file {wf!r}")
            if wpath.suffix.lower() in (".safetensors", ".npz"):
                load_weight_tensors(wpath)

            meta_out_path = out_dir / "meta.json"
            if meta_out_path.is_symlink() or (
                meta_out_path.exists() and not meta_out_path.resolve().is_relative_to(resolved_out)
            ):
                raise ValueError("fit_custom_model produced forbidden symlink meta.json")
            weights_sha256 = hashlib.sha256(wpath.read_bytes()).hexdigest()
            meta_bytes = meta_out_path.read_bytes() if meta_out_path.is_file() else b"{}\n"
            handle = f"cust_{uuid.uuid4().hex[:16]}"
            handle_dir = Path(tempfile.mkdtemp(prefix=f"ecogym-{handle}-", dir=scratch_parent))
            staged_files: dict[str, Path | bytes] = {
                "custom_model.py": script_bytes,
                wf: wpath,
                "meta.json": meta_bytes,
                "_ecogym_custom_pred_runner.py": _SANDBOX_CUSTOM_PREDICT_RUNNER.encode("utf-8"),
                "_ecogym_models_shim.py": _client_shim_bytes(),
                _sandbox_py.TRAIN_SDK_FILENAME: _sandbox_py.generate_train_sdk_source().encode("utf-8"),
            }
            ro_handle_dir = _stage_readonly_dir(handle_dir / "ro", staged_files)
            fit_fp = eff_cache.make_key(
                "infer",
                {
                    "op": "fit_custom_model",
                    "script_sha256": hashlib.sha256(script_bytes).hexdigest(),
                    "weights_sha256": weights_sha256,
                    "device": eff_device,
                    "spec": spec_dict,
                    "config": cfg_dict,
                },
                in_arrays,
            )
            fit_dev_used = _normalize_device_label(fit_meta.get("device_used")) or "cpu"
            self._remember_handle(
                str(session_id),
                handle,
                {
                    "kind": "custom",
                    "lane": "sandbox",
                    "fp": fit_fp,
                    "weights_sha256": weights_sha256,
                    "handle_dir": str(handle_dir),
                    "ro_dir": str(ro_handle_dir),
                    "weights_file": wf,
                    "device_used": fit_dev_used,
                    "allow_gpu": allow_gpu,
                },
            )
            _record_meta_device(meta_out, fit_dev_used)
            handle_dir = None  # ownership transferred to session handle table
            return handle, False
        finally:
            _cleanup_readonly_tree(fit_base, scratch_parent)
            if handle_dir is not None:
                _cleanup_readonly_tree(handle_dir, scratch_parent)

    def predict_custom_model(
        self,
        handle: str,
        history: np.ndarray,
        spec: Mapping[str, Any] | None = None,
        *,
        future: np.ndarray | None = None,
        columns: Sequence[str] | None = None,
        future_columns: Sequence[str] | None = None,
        segment_id: np.ndarray | None = None,
        session_id: str = "default",
        cache: ModelCache | None = None,
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[Any, bool]:
        """Run sandboxed no-network inference on a handle produced by ``fit_custom_model``."""

        eff_cache = cache if cache is not None else self.cache
        sid = str(session_id)
        hid = str(handle)
        with self._handles_lock:
            live_rec = self._session_handles.get(sid, {}).get(hid)
            if live_rec is None or live_rec.get("kind") != "custom":
                raise KeyError(f"unknown or expired custom model handle {handle!r}")
            fit_fp = str(live_rec["fp"])
            weights_sha256 = str(live_rec.get("weights_sha256") or "")
            weights_file = str(live_rec["weights_file"])
            allow_gpu = bool(live_rec.get("allow_gpu", False))
            rec_dev_used = _normalize_device_label(live_rec.get("device_used"))

        hist_arr = _align_target_columns(np.asarray(history, dtype=np.float64), columns, spec or {})
        spec_dict = jsonable(dict(spec or {}))
        if columns:
            aligned_cols, _ = _column_alignment(
                columns,
                spec or {},
                hist_arr.shape[1] if hist_arr.ndim == 2 else 1,
            )
            spec_dict.setdefault("_history_columns", aligned_cols)
        if future_columns:
            spec_dict.setdefault("_future_columns", [str(c) for c in future_columns])
        in_arrays: dict[str, np.ndarray] = {"history": hist_arr}
        if future is not None:
            in_arrays["future"] = np.asarray(future, dtype=np.float64)
        if segment_id is not None:
            in_arrays["segment_id"] = _coerce_segment_id_array(segment_id)

        mem_key = eff_cache.make_key(
            "infer",
            {
                "op": "predict_custom_model",
                "cache_root": str(eff_cache.root.resolve()),
                "handle": hid,
                "weights_sha256": weights_sha256,
                "fit_fp": fit_fp,
                "spec": spec_dict,
            },
            in_arrays,
        )
        with self._handle_pred_lock:
            cached = self._handle_pred_lru.get(mem_key)
            if cached is not None:
                self._handle_pred_lru.move_to_end(mem_key)
        if cached is not None:
            c_arrays, c_meta = cached
            c_dev = _extract_device_used(c_meta) or rec_dev_used
            _record_meta_device(meta_out, c_dev)
            if c_meta.get("output_kind") == "forecasts":
                return {k: list(v) for k, v in c_meta["forecasts"].items()}, True
            return c_arrays["predictions"].copy(), True

        py_exe = self._resolve_worker_python()
        worker_key = ("custom", sid, hid, fit_fp, str(py_exe))

        def _make_custom_worker() -> _SandboxedInferenceWorker:
            with self._handles_lock:
                live = self._session_handles.get(sid, {}).get(hid)
                if live is None or live.get("kind") != "custom":
                    raise KeyError(f"unknown or expired custom model handle {handle!r}")
                live_ro = Path(str(live["ro_dir"]))
                if not live_ro.is_dir():
                    raise KeyError(f"unknown or expired custom model handle {handle!r}")
                ro_files = {p.name: p for p in live_ro.iterdir() if p.is_file() and not p.is_symlink()}
            return _SandboxedInferenceWorker(
                python_exe=py_exe,
                ro_files=ro_files,
                runner_filename="_ecogym_custom_pred_runner.py",
                extra_args=["--weights-file", weights_file],
                allow_gpu=allow_gpu,
                prefix=f"ecogym-sbox-cust-{hid[-8:]}-",
            )

        slot_cm = (
            self._fair_gpu_slot(timeout=timeout, cancel=cancel, priority="fast")
            if allow_gpu
            else _enter_slot(_cpu_model_slot, cancel=cancel, timeout=timeout)
        )
        with self._borrow_sandbox_worker(worker_key, _make_custom_worker) as worker, slot_cm:
            res, out_arrays = worker.predict(in_arrays, spec=spec_dict, timeout=timeout, cancel=cancel)
            dev_used = (
                _extract_device_used(res)
                or _normalize_device_label(getattr(worker, "resolved_device", ""))
                or rec_dev_used
                or ("cpu" if not allow_gpu else "")
            )
        _record_meta_device(meta_out, dev_used)

        if res.get("output_kind") == "forecasts":
            restored = {
                str(k): [float("nan") if v is None else float(v) for v in vals]
                for k, vals in (res.get("forecasts") or {}).items()
            }
            with self._handle_pred_lock:
                self._handle_pred_lru[mem_key] = (
                    {},
                    {
                        "output_kind": "forecasts",
                        "forecasts": restored,
                        **({"device": dev_used, "device_used": dev_used} if dev_used else {}),
                    },
                )
                self._handle_pred_lru.move_to_end(mem_key)
                while len(self._handle_pred_lru) > _ARTIFACT_PRED_LRU_MAX:
                    self._handle_pred_lru.popitem(last=False)
            return {k: list(v) for k, v in restored.items()}, False

        pred = out_arrays["predictions"]
        with self._handle_pred_lock:
            self._handle_pred_lru[mem_key] = (
                {"predictions": np.array(pred, copy=True)},
                {
                    "output_kind": "array",
                    **({"device": dev_used, "device_used": dev_used} if dev_used else {}),
                },
            )
            self._handle_pred_lru.move_to_end(mem_key)
            while len(self._handle_pred_lru) > _ARTIFACT_PRED_LRU_MAX:
                self._handle_pred_lru.popitem(last=False)
        return pred, False

    def _resolve_cache_device_for_trainer(self, trainer: str, eff_device: str) -> str:
        if str(trainer) in _CPU_ONLY_MODELS:
            return "cpu"
        explicit = _normalize_device_label(eff_device)
        if explicit:
            return explicit
        for _, gpu_w in self._gpu_pool.iter_workers():
            w_dev = _normalize_device_label(getattr(gpu_w, "resolved_device", ""))
            if w_dev:
                return w_dev
        if self._resolved_gpu_device:
            return self._resolved_gpu_device
        return _detect_default_cache_device()

    def train_standalone(
        self,
        *,
        name: str,
        kind: str,
        trainer: str,
        train_data: Mapping[str, Any],
        feature_schema: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        control_blind: bool | None = None,
        action_policy: Mapping[str, Mapping[str, Any]] | None = None,
        control_mask: Mapping[str, Sequence[str]] | None = None,
        train_tasks: Sequence[str] = (),
        max_stage: str = MAX_STAGE_STANDALONE,
        created_by_run: str = "",
        created_by_gen: int = 0,
        parent_artifact_digest: str = "",
        optimization_note: str = "",
        seed: int = 0,
        device: str | None = None,
        cache: ModelCache | None = None,
        artifacts: ArtifactStore | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Train a standalone model strictly on caller-supplied prefix arrays and store as a safe artifact."""

        eff_config = dict(config or {})
        eff_fschema = dict(feature_schema or {})
        if control_blind is not None:
            eff_config["control_blind"] = bool(control_blind)
        if action_policy is not None or control_mask is not None:
            norm_pol, norm_cm = _tabular_features.normalize_action_policy(action_policy, control_mask)
            if norm_pol:
                eff_config["action_policy"] = norm_pol
                eff_fschema["action_policy"] = norm_pol
            if norm_cm:
                eff_config["control_mask"] = norm_cm
                eff_fschema["control_mask"] = norm_cm
        # Thread per-target causal policy & identity metadata from feature_schema into trainer config.
        for _pk in (
            "action_policy",
            "control_mask",
            "target_onehot_names",
            "target_onehot_indices",
            "shared_targets",
            "trained_targets",
            "slot_future_names",
            "future_channel_metadata",
            "sequence_action_monotonicity",
            "sequence_action_policy_compilable",
            "per_target_masked_indices",
            "per_target_monotone_signs",
            "regime_keys",
            "regime_summary",
            "heterogeneous_regimes",
            "control_blind_omitted_future",
        ):
            if _pk not in eff_config and _pk in eff_fschema and (
                eff_fschema[_pk] or isinstance(eff_fschema[_pk], bool)
            ):
                eff_config[_pk] = jsonable(eff_fschema[_pk])
        feature_schema = eff_fschema

        trainer_spec = ALL_MODEL_TOOLS.get(trainer)
        if trainer_spec is not None and not trainer_spec.supported:
            raise ValueError(
                trainer_spec.unsupported_reason or f"trainer {trainer!r} is experimental and not supported"
            )
        eff_cache = cache if cache is not None else self.cache
        eff_artifacts = artifacts if artifacts is not None else self.artifacts
        eff_device = str(device or self.device).strip().lower()
        raw_series_slices = (
            eff_config.get("series_slices")
            if "series_slices" in eff_config
            else (
                train_data.get("series_slices")
                if isinstance(train_data, Mapping) and train_data.get("series_slices") is not None
                else (feature_schema.get("series_slices") if isinstance(feature_schema, Mapping) else None)
            )
        )
        json_series_slices = jsonable(raw_series_slices) if raw_series_slices else None

        in_arrays: dict[str, np.ndarray] = {}
        spec = train_data.get("spec")
        if "X_train" in train_data and "y_train" in train_data:
            in_arrays["X_train"] = np.asarray(train_data["X_train"], dtype=np.float64)
            in_arrays["y_train"] = np.asarray(train_data["y_train"], dtype=np.float64)
        elif "history" in train_data:
            in_arrays["history"] = np.asarray(train_data["history"], dtype=np.float64)
            if train_data.get("future") is not None:
                in_arrays["future"] = np.asarray(train_data["future"], dtype=np.float64)
            if train_data.get("segment_id") is not None:
                in_arrays["segment_id"] = _coerce_segment_id_array(train_data["segment_id"])
        elif "histories" in train_data:
            for idx, item in enumerate(train_data["histories"]):
                in_arrays[f"history_{idx}"] = np.asarray(item, dtype=np.float64)
            futures_seq = train_data.get("futures")
            if isinstance(futures_seq, Sequence) and not isinstance(futures_seq, (str, bytes)):
                for idx, f_item in enumerate(futures_seq):
                    if f_item is not None:
                        in_arrays[f"future_{idx}"] = np.asarray(f_item, dtype=np.float64)
            seg_seq = train_data.get("segment_ids")
            if isinstance(seg_seq, Sequence) and not isinstance(seg_seq, (str, bytes)):
                for idx, s_item in enumerate(seg_seq):
                    if s_item is not None:
                        in_arrays[f"segment_id_{idx}"] = _coerce_segment_id_array(s_item)
        elif "tasks" in train_data and isinstance(train_data["tasks"], Mapping):
            for idx, (_tid, tdata) in enumerate(sorted(train_data["tasks"].items())):
                if isinstance(tdata, Mapping) and "values" in tdata:
                    in_arrays[f"history_{idx}"] = np.asarray(tdata["values"], dtype=np.float64)
                    fut_val = tdata.get("future")
                    if fut_val is None:
                        fut_val = tdata.get("fit_future")
                    if fut_val is not None:
                        in_arrays[f"future_{idx}"] = np.asarray(fut_val, dtype=np.float64)
                    seg_val = tdata.get("segment_id")
                    if seg_val is not None:
                        in_arrays[f"segment_id_{idx}"] = _coerce_segment_id_array(seg_val)
                    if spec is None and "spec" in tdata:
                        spec = tdata["spec"]
        else:
            for k, v in train_data.items():
                if k != "spec" and isinstance(v, np.ndarray):
                    sk = str(k)
                    in_arrays[sk] = _coerce_segment_id_array(v) if _is_segment_id_key(sk) else v

        if not in_arrays:
            raise ValueError("train_data must provide numeric training arrays (X_train/y_train or history/tasks)")

        code_ver = _trainer_code_version()
        resolved_cache_dev = self._resolve_cache_device_for_trainer(trainer, eff_device)
        train_cache_meta = {
            "op": "train_standalone",
            "trainer": trainer,
            "kind": kind,
            "device": eff_device,
            "resolved_device": resolved_cache_dev,
            "trainer_code_version": code_ver,
            "config": eff_config,
            "seed": int(seed),
            "spec": dict(spec) if isinstance(spec, Mapping) else None,
            **({"series_slices": json_series_slices} if json_series_slices else {}),
        }
        train_cache_key = eff_cache.make_key("trained", train_cache_meta, in_arrays)
        run_tag = str(created_by_run or "").strip()
        fschema_digest = canonical_hash("feature_schema", jsonable(dict(feature_schema or {})))
        dedup_key = (
            run_tag,
            int(created_by_gen),
            str(eff_artifacts.root.resolve()),
            str(name),
            tuple(sorted(str(t) for t in train_tasks)),
            str(max_stage),
            fschema_digest,
            train_cache_key,
        )
        if run_tag:
            with self._gen_train_dedup_lock:
                dedup_digest = self._gen_train_dedup.get(dedup_key)
            if dedup_digest:
                try:
                    verified_info = eff_artifacts.verify(
                        dedup_digest, require_prefix_stage=(max_stage == MAX_STAGE_STANDALONE)
                    )
                    with self._gen_train_dedup_lock:
                        self._gen_train_dedup_hits += 1
                    # Keep ModelCache hit stats truthful when the deduped entry is also backed by disk cache.
                    with contextlib.suppress(Exception):
                        npz_p, meta_p = eff_cache._validate("trained", train_cache_key)
                        if npz_p.is_file() and meta_p.is_file() and not npz_p.is_symlink():
                            with eff_cache._lock:
                                eff_cache._hits += 1
                    dedup_man = dict(verified_info["manifest"])
                    dedup_proof = _policy_contract.extract_compiled_policy_proof(dedup_man)
                    dedup_enf = bool(_policy_contract.extract_compiled_policy_enforced(dedup_man))
                    dedup_man["action_policy_enforced"] = dedup_enf
                    if dedup_proof is not None:
                        dedup_man["compiled_policy_proof"] = dict(dedup_proof)
                    return dedup_man
                except ArtifactError:
                    with self._gen_train_dedup_lock:
                        self._gen_train_dedup.pop(dedup_key, None)

        cached_train = eff_cache.get("trained", train_cache_key)
        if cached_train is not None:
            c_arrays, c_meta = cached_train
            weights_bytes = c_arrays["weights_bytes"].tobytes()
            wf = str(c_meta.get("weights_filename") or "weights.safetensors")
            cached_dev = _extract_device_used(c_meta) or resolved_cache_dev
            cached_cfg = dict(c_meta.get("config") or eff_config)
            cached_metrics = dict(c_meta.get("metrics") or {})
            if cached_dev:
                cached_metrics["device_used"] = cached_dev
            cached_proof = _policy_contract.extract_compiled_policy_proof(c_meta)
            if cached_proof is not None:
                cached_enf = bool(cached_proof["enforced"])
                cached_metrics["compiled_policy_proof"] = dict(cached_proof)
            else:
                cached_enf = bool(
                    c_meta.get(
                        "action_policy_enforced",
                        cached_metrics.get(
                            "action_policy_enforced",
                            cached_cfg.get("action_policy_enforced", False),
                        ),
                    )
                )
            cached_cfg.pop("compiled_policy_proof", None)
            cached_cfg["action_policy_enforced"] = cached_enf
            cached_metrics["action_policy_enforced"] = cached_enf
            manifest = eff_artifacts.save(
                name=name,
                kind=kind,
                trainer=trainer,
                weights=weights_bytes,
                weights_filename=wf,
                config=cached_cfg,
                train_tasks=list(train_tasks),
                max_stage=max_stage,
                feature_schema=feature_schema or {},
                code_digest=canonical_hash("trainer", {"trainer": trainer, "config": eff_config, "code_ver": code_ver}),
                metrics=cached_metrics,
                device_used=cached_dev,
                parent_artifact_digest=parent_artifact_digest,
                optimization_note=optimization_note,
                created_by_run=created_by_run,
                created_by_gen=created_by_gen,
            )
            eff_artifacts.verify(manifest["digest"], require_prefix_stage=(max_stage == MAX_STAGE_STANDALONE))
            manifest["action_policy_enforced"] = cached_enf
            if cached_proof is not None:
                manifest["compiled_policy_proof"] = dict(cached_proof)
            if run_tag:
                with self._gen_train_dedup_lock:
                    self._gen_train_dedup[dedup_key] = manifest["digest"]
            return manifest

        out_dir = Path(tempfile.mkdtemp(prefix="ecogym-train-", dir=self._ipc_root))
        try:
            res, _ = self._worker_call_with_arrays(
                "train_standalone",
                {
                    "trainer": trainer,
                    "kind": kind,
                    "output_dir": str(out_dir),
                    "config": eff_config,
                    "seed": int(seed),
                    "spec": dict(spec) if isinstance(spec, Mapping) else None,
                    **({"series_slices": json_series_slices} if json_series_slices else {}),
                },
                in_arrays,
                expect_out_arrays=False,
                device=eff_device,
                timeout=timeout,
                cancel=cancel,
            )
            weights_path = Path(res["weights_path"])
            wf = res.get("weights_filename") or weights_path.name
            saved_cfg = dict(res.get("config") or eff_config)
            saved_metrics = dict(res.get("metrics") or {})
            proof_dict = _policy_contract.extract_compiled_policy_proof(res)
            if proof_dict is not None:
                policy_enforced = bool(proof_dict["enforced"])
                saved_metrics["compiled_policy_proof"] = dict(proof_dict)
            else:
                policy_enforced = bool(
                    res.get(
                        "action_policy_enforced",
                        saved_metrics.get(
                            "action_policy_enforced",
                            saved_cfg.get("action_policy_enforced", False),
                        ),
                    )
                )
            saved_cfg.pop("compiled_policy_proof", None)
            saved_cfg["action_policy_enforced"] = policy_enforced
            saved_metrics["action_policy_enforced"] = policy_enforced
            resolved_dev = _extract_device_used(res) or resolved_cache_dev
            if resolved_dev:
                saved_metrics["device_used"] = resolved_dev
                if str(trainer) not in _CPU_ONLY_MODELS and eff_device == "auto":
                    self._resolved_gpu_device = resolved_dev
            raw_bytes = weights_path.read_bytes()
            store_cache_key = train_cache_key
            if resolved_dev and resolved_dev != resolved_cache_dev:
                store_cache_key = eff_cache.make_key(
                    "trained",
                    {**train_cache_meta, "resolved_device": resolved_dev},
                    in_arrays,
                )
            eff_cache.put(
                "trained",
                store_cache_key,
                {"weights_bytes": np.frombuffer(raw_bytes, dtype=np.uint8).copy()},
                meta={
                    "weights_filename": wf,
                    "config": saved_cfg,
                    "metrics": saved_metrics,
                    "action_policy_enforced": policy_enforced,
                    **({"compiled_policy_proof": dict(proof_dict)} if proof_dict is not None else {}),
                    "backend": str(res.get("backend") or ""),
                    "trainer_code_version": code_ver,
                    **({"device_used": resolved_dev} if resolved_dev else {}),
                },
            )
            manifest = eff_artifacts.save(
                name=name,
                kind=kind,
                trainer=trainer,
                weights=weights_path,
                weights_filename=wf,
                config=saved_cfg,
                train_tasks=list(train_tasks),
                max_stage=max_stage,
                feature_schema=feature_schema or {},
                code_digest=canonical_hash("trainer", {"trainer": trainer, "config": eff_config, "code_ver": code_ver}),
                metrics=saved_metrics,
                device_used=resolved_dev,
                parent_artifact_digest=parent_artifact_digest,
                optimization_note=optimization_note,
                created_by_run=created_by_run,
                created_by_gen=created_by_gen,
            )
            eff_artifacts.verify(manifest["digest"], require_prefix_stage=(max_stage == MAX_STAGE_STANDALONE))
            manifest["action_policy_enforced"] = policy_enforced
            if proof_dict is not None:
                manifest["compiled_policy_proof"] = dict(proof_dict)
            if run_tag:
                with self._gen_train_dedup_lock:
                    self._gen_train_dedup[dedup_key] = manifest["digest"]
                    if store_cache_key != train_cache_key:
                        alt_dedup_key = (
                            run_tag,
                            int(created_by_gen),
                            str(eff_artifacts.root.resolve()),
                            str(name),
                            tuple(sorted(str(t) for t in train_tasks)),
                            str(max_stage),
                            fschema_digest,
                            store_cache_key,
                        )
                        self._gen_train_dedup[alt_dedup_key] = manifest["digest"]
            return manifest
        finally:
            _safe_rmtree_child(out_dir, self._ipc_root)

    def _borrow_sandbox_model_def_worker(
        self,
        *,
        digest: str,
        weights_path: Path,
        manifest: Mapping[str, Any],
        device: str,
    ):
        py_exe = self._resolve_worker_python()
        key = (
            "model_def",
            str(digest),
            str(manifest.get("weights_sha256") or ""),
            str(manifest.get("model_def_sha256") or ""),
            str(device),
            str(py_exe),
        )

        def _make_worker() -> _SandboxedInferenceWorker:
            art_dir = weights_path.parent
            ro_files: dict[str, Path | bytes] = {
                "manifest.json": art_dir / "manifest.json",
                str(manifest["weights_file"]): weights_path,
                MODEL_DEF_FILENAME: art_dir / MODEL_DEF_FILENAME,
                "_ecogym_infer_runner.py": _SANDBOX_MODEL_DEF_RUNNER.encode("utf-8"),
                "_ecogym_models_shim.py": _client_shim_bytes(),
                _sandbox_py.TRAIN_SDK_FILENAME: _sandbox_py.generate_train_sdk_source().encode("utf-8"),
            }
            for ef_name in sorted((manifest.get("extra_files") or {}).keys()):
                ef_path = art_dir / str(ef_name)
                if ef_path.is_file() and not ef_path.is_symlink():
                    ro_files[str(ef_name)] = ef_path
            return _SandboxedInferenceWorker(
                python_exe=py_exe,
                ro_files=ro_files,
                runner_filename="_ecogym_infer_runner.py",
                extra_args=(),
                allow_gpu=(str(device).lower() != "cpu"),
                prefix=f"ecogym-sbox-art-{digest[:10]}-",
            )

        return self._borrow_sandbox_worker(key, _make_worker)

    def predict_artifact(
        self,
        digest: str,
        payload: Any,
        *,
        future: Any = None,
        spec: Mapping[str, Any] | None = None,
        columns: Sequence[str] | None = None,
        future_columns: Sequence[str] | None = None,
        segment_id: Any = None,
        mask_future_columns: Sequence[str] | None = None,
        control_mask: Mapping[str, Sequence[str]] | None = None,
        device: str | None = None,
        cache: ModelCache | None = None,
        artifacts: ArtifactStore | None = None,
        require_prefix_stage: bool = False,
        allowed_tasks: Sequence[str] | None = None,
        forbidden_tasks: Sequence[str] | None = None,
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[Any, bool]:
        eff_mask_fcols = list(_canonical_mask_future_columns(mask_future_columns))
        eff_ctrl_mask = _canonical_control_mask(control_mask)
        eff_cache = cache if cache is not None else self.cache
        eff_artifacts = artifacts if artifacts is not None else self.artifacts
        eff_device = str(device or self.device).strip().lower()
        info = eff_artifacts.verify(
            digest,
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            require_prefix_stage=require_prefix_stage,
        )
        manifest = info["manifest"]
        weights_path = info["weights_path"]
        is_sandbox_py = bool(
            manifest.get("model_def_file")
            or str(manifest.get("inference_track") or "").strip().lower() == "sandbox_py"
        )
        manifest_kind = str(manifest.get("kind") or "").strip().lower()
        manifest_trainer = str(manifest.get("trainer") or "").strip().lower()
        manifest_cfg = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
        manifest_fschema = (
            manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
        )
        manifest_targets = list(manifest_cfg.get("targets") or manifest_fschema.get("targets") or [])
        spec_targets_raw = list(spec.get("targets") or []) if (spec and spec.get("targets")) else []
        align_targets = manifest_targets or spec_targets_raw
        eff_hist_cols = [str(c) for c in (columns or ())]
        eff_fut_cols = [str(c) for c in (future_columns or ())]
        inferred_seg: np.ndarray | None = None
        inferred_time: np.ndarray | None = None
        aligned_hist_cols: list[str] = []
        is_sequence_kind = manifest_kind.startswith("sequence") or (
            manifest_trainer in _sequence_features.BUILTIN_SEQUENCE_TRAINERS
        )
        is_sequence_featurized = (
            not is_sandbox_py
            and is_sequence_kind
            and _sequence_features.has_sequence_feature_schema(manifest_fschema)
        )
        is_tabular_featurized = (
            not is_sandbox_py
            and not is_sequence_kind
            and _tabular_features.has_tabular_feature_schema(manifest_fschema)
        )
        spec_col_names_raw = _extract_spec_column_names(spec)
        spec_col_names_set = set(spec_col_names_raw) | set(spec_targets_raw)
        explicit_payload_keys = ("X_test", "history_tail", "history", "future", "future_covariates", "payload")

        if isinstance(payload, Mapping):
            is_explicit_payload = (
                any(k in payload for k in explicit_payload_keys)
                or ("values" in payload and "values" not in spec_col_names_set)
                or (not (is_sequence_featurized or is_tabular_featurized) and spec is None)
            )
            if is_explicit_payload:
                in_arrays = {}
                for k, v in payload.items():
                    sk = str(k)
                    if sk in ("history_tail", "history", "values", "payload") and (
                        (hasattr(v, "columns") and hasattr(v, "to_numpy"))
                        or _sequence_features._is_records_sequence(v)
                        or isinstance(v, Mapping)
                    ):
                        mat_i, cols_i, seg_i = _sequence_features.extract_history_matrix_and_cols(
                            v, history_columns=(eff_hist_cols or None), spec=spec
                        )
                        in_arrays[sk] = mat_i
                        if cols_i:
                            eff_hist_cols = cols_i
                        if seg_i is not None and inferred_seg is None:
                            inferred_seg = seg_i
                        if inferred_time is None:
                            t_df = _extract_dataframe_time_coords(v, spec)
                            if t_df is not None and t_df.shape[0] == int(mat_i.shape[0]):
                                inferred_time = t_df
                    elif sk in ("future", "future_covariates"):
                        if v is not None:
                            fut_i, fcols_i = _sequence_features.extract_future_matrix_and_cols(
                                v, future_columns=(eff_fut_cols or None), spec=spec
                            )
                            if fut_i is not None:
                                in_arrays[sk] = fut_i
                                if fcols_i:
                                    eff_fut_cols = fcols_i
                    elif _is_segment_id_key(sk):
                        if v is not None:
                            in_arrays[sk] = _coerce_segment_id_array(v)
                    else:
                        in_arrays[sk] = _coerce_artifact_array(sk, v, preserve_int=is_sandbox_py)
            else:
                mat_d, cols_d, seg_d = _sequence_features.extract_history_matrix_and_cols(
                    payload, history_columns=(eff_hist_cols or None), spec=spec
                )
                in_arrays = {"history_tail": mat_d}
                if cols_d:
                    eff_hist_cols = cols_d
                if seg_d is not None:
                    inferred_seg = seg_d
        elif (hasattr(payload, "columns") and hasattr(payload, "to_numpy")) or _sequence_features._is_records_sequence(
            payload
        ):
            mat_r, cols_r, seg_r = _sequence_features.extract_history_matrix_and_cols(
                payload, history_columns=(eff_hist_cols or None), spec=spec
            )
            if cols_r:
                eff_hist_cols = cols_r
            if seg_r is not None:
                inferred_seg = seg_r
            t_df = _extract_dataframe_time_coords(payload, spec)
            if t_df is not None and t_df.shape[0] == int(mat_r.shape[0]):
                inferred_time = t_df
            key = (
                "history_tail"
                if (is_sequence_kind or is_sequence_featurized or is_tabular_featurized or spec is not None)
                else "X_test"
            )
            in_arrays = {key: mat_r}
        else:
            arr = np.asarray(payload, dtype=np.float64)
            if is_sequence_kind or is_sequence_featurized:
                key = "history_tail"
            elif is_tabular_featurized:
                exp_fdim = manifest_fschema.get("feature_dim")
                looks_prefeaturized = (
                    not eff_hist_cols
                    and arr.ndim == 2
                    and isinstance(exp_fdim, int)
                    and exp_fdim > 0
                    and arr.shape[1] == exp_fdim
                    and len(spec_col_names_raw) != exp_fdim
                    and len(spec_targets_raw) != exp_fdim
                )
                is_raw_history = not looks_prefeaturized and (
                    bool(eff_hist_cols)
                    or arr.ndim == 3
                    or (isinstance(spec, Mapping) and bool(spec.get("targets")))
                )
                key = "history_tail" if is_raw_history else "X_test"
            else:
                key = "X_test"
            in_arrays = {key: arr}

        shim_inferred_time = in_arrays.pop("_ecogym_inferred_time", None)
        if inferred_time is None and shim_inferred_time is not None:
            inferred_time = _coerce_int_meta_array(shim_inferred_time).reshape(-1)

        if future is not None and "future" not in in_arrays:
            fut_kw, fcols_kw = _sequence_features.extract_future_matrix_and_cols(
                future, future_columns=(eff_fut_cols or None), spec=spec
            )
            if fut_kw is not None:
                in_arrays["future"] = fut_kw
                if fcols_kw:
                    eff_fut_cols = fcols_kw
        if segment_id is not None and "segment_id" not in in_arrays:
            in_arrays["segment_id"] = _coerce_segment_id_array(segment_id)
        elif inferred_seg is not None and "segment_id" not in in_arrays:
            in_arrays["segment_id"] = inferred_seg

        if is_sandbox_py:
            # Track-2 sandbox_py model_def.py indexes arrays via spec["columns"]; never reorder
            # columns to targets-first via _align_target_columns. Preserve exact spec["columns"]
            # order across both history_tail and values (mirroring whichever alias was omitted),
            # and enforce the documented time/history_len/context_length/control_blind contract.
            spec_col_names = spec_col_names_raw
            if eff_hist_cols:
                col_list = list(eff_hist_cols)
                if (
                    spec_col_names
                    and len(col_list) == len(spec_col_names)
                    and len(set(col_list)) == len(col_list)
                    and set(col_list) == set(spec_col_names)
                ):
                    if col_list != spec_col_names:
                        for k in ("history_tail", "history", "values", "payload", "X_test"):
                            if k in in_arrays and in_arrays[k].ndim == 2 and in_arrays[k].shape[1] == len(col_list):
                                in_arrays[k] = _align_columns_to_order(in_arrays[k], col_list, spec_col_names)
                    aligned_hist_cols = list(spec_col_names)
                else:
                    aligned_hist_cols = col_list
            if "history_tail" in in_arrays and "values" not in in_arrays:
                in_arrays["values"] = in_arrays["history_tail"]
            elif "values" in in_arrays and "history_tail" not in in_arrays:
                in_arrays["history_tail"] = in_arrays["values"]
            elif (
                "payload" in in_arrays
                and "history_tail" not in in_arrays
                and "values" not in in_arrays
                and in_arrays["payload"].ndim == 2
            ):
                in_arrays["history_tail"] = in_arrays["payload"]
                in_arrays["values"] = in_arrays["payload"]
            elif (
                "X_test" in in_arrays
                and "history_tail" not in in_arrays
                and "values" not in in_arrays
                and in_arrays["X_test"].ndim == 2
            ):
                in_arrays["history_tail"] = in_arrays["X_test"]
                in_arrays["values"] = in_arrays["X_test"]

            hist_ref = in_arrays.get("history_tail")
            if hist_ref is None:
                hist_ref = in_arrays.get("values")
            orig_len = int(hist_ref.shape[0]) if (hist_ref is not None and hist_ref.ndim >= 1) else 0
            if hist_ref is not None:
                if "history_len" not in in_arrays:
                    in_arrays["history_len"] = np.array([orig_len], dtype=np.int64)
                if "time" not in in_arrays:
                    if inferred_time is not None and inferred_time.shape[0] == orig_len:
                        in_arrays["time"] = np.asarray(inferred_time, dtype=np.int64).reshape(-1)
                    else:
                        hl_arr = np.asarray(in_arrays["history_len"]).reshape(-1)
                        total_len = int(hl_arr[0]) if hl_arr.size > 0 else orig_len
                        start_t = max(0, total_len - orig_len)
                        in_arrays["time"] = np.arange(start_t, start_t + orig_len, dtype=np.int64)

            raw_ctx = manifest_fschema.get("context_length", manifest_cfg.get("context_length"))
            ctx_len = (
                int(raw_ctx)
                if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0
                else 0
            )
            if ctx_len > 0 and orig_len > ctx_len:
                for tk in ("history_tail", "values", "history", "payload", "X_test", "time", "segment_id"):
                    if tk in in_arrays and in_arrays[tk].ndim >= 1 and in_arrays[tk].shape[0] == orig_len:
                        in_arrays[tk] = in_arrays[tk][-ctx_len:]

            is_sb_control_blind = bool(
                manifest_fschema.get("control_blind")
                or manifest_cfg.get("control_blind")
                or manifest.get("control_blind")
            )
            if is_sb_control_blind or eff_mask_fcols:
                for fk in ("future", "future_covariates"):
                    if fk in in_arrays:
                        in_arrays[fk] = self._mask_sandbox_future_array(
                            in_arrays[fk],
                            fut_cols=eff_fut_cols,
                            spec=spec,
                            is_control_blind=is_sb_control_blind,
                            mask_future_columns=eff_mask_fcols,
                        )
        elif is_tabular_featurized or is_sequence_featurized:
            # Built-in tabular & sequence artifacts look up columns by exact name in
            # tabular_features / sequence_features; preserve caller column ordering
            # (also supporting 3D batched histories & 'values').
            if eff_hist_cols:
                aligned_hist_cols = list(eff_hist_cols)
        elif eff_hist_cols and align_targets:
            align_spec = {"targets": align_targets}
            align_keys: list[str] = [k for k in ("history_tail", "history") if k in in_arrays]
            if not align_keys and "payload" in in_arrays and (
                is_sequence_kind or bool(manifest_targets)
            ):
                align_keys.append("payload")
            for k in align_keys:
                in_arrays[k] = _align_target_columns(in_arrays[k], eff_hist_cols, align_spec)
                if not aligned_hist_cols and in_arrays[k].ndim == 2:
                    aligned_hist_cols, _ = _column_alignment(eff_hist_cols, align_spec, in_arrays[k].shape[1])
        elif eff_hist_cols:
            aligned_hist_cols = list(eff_hist_cols)

        spec_canonical = _normalize_spec_for_cache(spec)
        spec_targets = list(spec.get("targets") or []) if (spec and spec.get("targets")) else None
        spec_horizons = [int(h) for h in (spec.get("horizons") or [])] if (spec and spec.get("horizons")) else None
        raw_step = spec_canonical.get("step") if isinstance(spec_canonical, dict) else None
        spec_step = str(raw_step).strip() if (raw_step is not None and str(raw_step).strip()) else None
        spec_season_steps = spec_canonical.get("season_steps") if isinstance(spec_canonical, dict) else None
        spec_digest = canonical_hash("spec", spec_canonical) if spec_canonical is not None else ""
        mem_key = eff_cache.make_key(
            "infer",
            {
                "op": "predict_artifact",
                "cache_root": str(eff_cache.root.resolve()),
                "digest": info["digest"],
                "weights_sha256": manifest["weights_sha256"],
                "model_def_sha256": manifest.get("model_def_sha256") or "",
                "device": eff_device,
                "spec_targets": spec_targets,
                "spec_horizons": spec_horizons,
                "spec_step": spec_step,
                "spec_season_steps": spec_season_steps,
                "spec_digest": spec_digest,
                "history_columns": aligned_hist_cols,
                "future_columns": eff_fut_cols,
                **({"mask_future_columns": eff_mask_fcols} if eff_mask_fcols else {}),
                **({"control_mask": eff_ctrl_mask} if eff_ctrl_mask else {}),
            },
            in_arrays,
        )
        # Keep streaming per-origin artifact inference in a bounded in-memory LRU instead of writing
        # tens of thousands of tiny .npz+.json files to disk.
        with self._artifact_pred_lock:
            cached = self._artifact_pred_lru.get(mem_key)
            if cached is not None:
                self._artifact_pred_lru.move_to_end(mem_key)
        if cached is not None:
            c_arrays, c_meta = cached
            c_dev = (
                _extract_device_used(c_meta)
                or _extract_device_used(manifest)
                or _normalize_device_label(eff_device)
            )
            _record_meta_device(meta_out, c_dev)
            if c_meta.get("output_kind") == "forecasts":
                if "forecasts_dict" in c_meta:
                    return {k: list(v) for k, v in c_meta["forecasts_dict"].items()}, True
                return (
                    _forecasts_matrix_to_dict(
                        c_arrays["forecasts"],
                        spec or c_meta,
                        trained_targets=c_meta.get("targets"),
                        trained_horizons=c_meta.get("horizons"),
                    ),
                    True,
                )
            return c_arrays["predictions"].copy(), True

        if is_sandbox_py:
            if not manifest.get("model_def_file") or not info.get("model_def_path"):
                raise ArtifactError(f"artifact {info['digest']}: sandbox_py inference requires verified model_def.py")
            sb_spec = dict(spec) if spec else {}
            if aligned_hist_cols:
                sb_spec.setdefault("_history_columns", aligned_hist_cols)
            if eff_fut_cols:
                sb_spec.setdefault("_future_columns", eff_fut_cols)
                sb_spec.setdefault("known_future_columns", eff_fut_cols)
            has_sb_fut = ("future" in in_arrays) or ("future_covariates" in in_arrays)
            sb_cm_groups = (
                self._resolve_sandbox_control_mask_groups(
                    eff_ctrl_mask,
                    fut_cols=eff_fut_cols,
                    spec=spec,
                )
                if (eff_ctrl_mask and has_sb_fut)
                else [((), False, None)]
            )
            slot_cm = (
                self._fair_gpu_slot(timeout=timeout, cancel=cancel, priority="fast")
                if eff_device != "cpu"
                else _enter_slot(_cpu_model_slot, cancel=cancel, timeout=timeout)
            )
            with (
                self._borrow_sandbox_model_def_worker(
                    digest=info["digest"],
                    weights_path=Path(weights_path),
                    manifest=manifest,
                    device=eff_device,
                ) as sb_worker,
                slot_cm,
            ):
                if len(sb_cm_groups) == 1:
                    dis_0, mall_0, _ = sb_cm_groups[0]
                    call_arrays = in_arrays
                    if dis_0 or mall_0:
                        call_arrays = dict(in_arrays)
                        for fk in ("future", "future_covariates"):
                            if fk in call_arrays:
                                call_arrays[fk] = self._mask_sandbox_future_array(
                                    call_arrays[fk],
                                    fut_cols=eff_fut_cols,
                                    spec=spec,
                                    is_control_blind=False,
                                    mask_future_columns=dis_0,
                                    mask_all_future=mall_0,
                                )
                    res, out_arrays = sb_worker.predict(
                        call_arrays,
                        spec=(sb_spec if sb_spec else None),
                        timeout=timeout,
                        cancel=cancel,
                    )
                else:
                    merged_fc_raw: dict[str, Any] = {}
                    last_res: dict[str, Any] = {}
                    out_arrays = {}
                    for dis_g, mall_g, t_names_g in sb_cm_groups:
                        call_arrays_g = dict(in_arrays)
                        if dis_g or mall_g:
                            for fk in ("future", "future_covariates"):
                                if fk in call_arrays_g:
                                    call_arrays_g[fk] = self._mask_sandbox_future_array(
                                        call_arrays_g[fk],
                                        fut_cols=eff_fut_cols,
                                        spec=spec,
                                        is_control_blind=False,
                                        mask_future_columns=dis_g,
                                        mask_all_future=mall_g,
                                    )
                        res_g, _out_g = sb_worker.predict(
                            call_arrays_g,
                            spec=(sb_spec if sb_spec else None),
                            timeout=timeout,
                            cancel=cancel,
                        )
                        if res_g.get("output_kind") != "forecasts" or not isinstance(res_g.get("forecasts"), Mapping):
                            raise ValueError(
                                "per-target control_mask requires forecast dict output from sandbox_py model_def.py"
                            )
                        last_res = res_g
                        sub_fc_g = res_g["forecasts"]
                        for t_name_g in (t_names_g or ()):
                            if t_name_g not in sub_fc_g:
                                raise ValueError(
                                    f"sandbox_py model_def.py omitted target {t_name_g!r} required by control_mask"
                                )
                            merged_fc_raw[t_name_g] = sub_fc_g[t_name_g]
                    ordered_fc_raw: dict[str, Any] = {}
                    for t_ord in [str(t) for t in ((spec or {}).get("targets") or ())]:
                        if t_ord in merged_fc_raw:
                            ordered_fc_raw[t_ord] = merged_fc_raw[t_ord]
                    for k_rem, v_rem in merged_fc_raw.items():
                        ordered_fc_raw.setdefault(k_rem, v_rem)
                    res = {**last_res, "output_kind": "forecasts", "forecasts": ordered_fc_raw}
                dev_used = (
                    _extract_device_used(res)
                    or _normalize_device_label(getattr(sb_worker, "resolved_device", ""))
                    or _extract_device_used(manifest)
                    or _normalize_device_label(eff_device)
                )
            _record_meta_device(meta_out, dev_used)
            if res.get("output_kind") == "forecasts":
                restored = {
                    str(k): [float("nan") if v is None else float(v) for v in vals]
                    for k, vals in (res.get("forecasts") or {}).items()
                }
                if isinstance(spec, Mapping) and restored:
                    hist_for_post = in_arrays.get("history_tail")
                    if hist_for_post is None:
                        hist_for_post = in_arrays.get("values")
                    if hist_for_post is None:
                        hist_for_post = np.zeros((0, 0), dtype=np.float64)
                    post_fc = _tabular_features.apply_physical_postprocess(
                        restored,
                        hist_for_post,
                        spec=spec,
                        history_columns=(aligned_hist_cols or None),
                        segment_id=in_arrays.get("segment_id"),
                    )
                    if isinstance(post_fc, Mapping):
                        restored = {str(k): [float(x) for x in v] for k, v in post_fc.items()}
                with self._artifact_pred_lock:
                    self._artifact_pred_lru[mem_key] = (
                        {},
                        {
                            "output_kind": "forecasts",
                            "forecasts_dict": restored,
                            **({"device": dev_used, "device_used": dev_used} if dev_used else {}),
                        },
                    )
                    self._artifact_pred_lru.move_to_end(mem_key)
                    while len(self._artifact_pred_lru) > _ARTIFACT_PRED_LRU_MAX:
                        self._artifact_pred_lru.popitem(last=False)
                return {k: list(v) for k, v in restored.items()}, False
            pred = out_arrays["predictions"]
            with self._artifact_pred_lock:
                self._artifact_pred_lru[mem_key] = (
                    {"predictions": np.array(pred, copy=True)},
                    {
                        "output_kind": "array",
                        **({"device": dev_used, "device_used": dev_used} if dev_used else {}),
                    },
                )
                self._artifact_pred_lru.move_to_end(mem_key)
                while len(self._artifact_pred_lru) > _ARTIFACT_PRED_LRU_MAX:
                    self._artifact_pred_lru.popitem(last=False)
            return pred, False

        res, out_arrays = self._worker_call_with_arrays(
            "predict_artifact",
            {
                "weights_path": weights_path,
                "manifest": jsonable(manifest),
                "spec": jsonable(dict(spec)) if spec else None,
                **({"history_columns": aligned_hist_cols} if aligned_hist_cols else {}),
                **({"future_columns": eff_fut_cols} if eff_fut_cols else {}),
                **({"mask_future_columns": eff_mask_fcols} if eff_mask_fcols else {}),
                **({"control_mask": eff_ctrl_mask} if eff_ctrl_mask else {}),
            },
            in_arrays,
            expect_out_arrays=True,
            device=eff_device,
            timeout=timeout,
            cancel=cancel,
        )
        dev_used = (
            _extract_device_used(res)
            or _extract_device_used(manifest)
            or _normalize_device_label(eff_device)
        )
        _record_meta_device(meta_out, dev_used)
        saved_res = dict(res)
        if dev_used:
            saved_res["device"] = dev_used
            saved_res["device_used"] = dev_used
        with self._artifact_pred_lock:
            self._artifact_pred_lru[mem_key] = (
                {k: np.array(v, copy=True) for k, v in out_arrays.items()},
                saved_res,
            )
            self._artifact_pred_lru.move_to_end(mem_key)
            while len(self._artifact_pred_lru) > _ARTIFACT_PRED_LRU_MAX:
                self._artifact_pred_lru.popitem(last=False)
        if res.get("output_kind") == "forecasts":
            return (
                _forecasts_matrix_to_dict(
                    out_arrays["forecasts"],
                    spec or res,
                    trained_targets=res.get("targets"),
                    trained_horizons=res.get("horizons"),
                ),
                False,
            )
        return out_arrays["predictions"], False

    @staticmethod
    def _clone_batch_outputs(items: Sequence[Any]) -> list[Any]:
        out: list[Any] = []
        for it in items:
            if isinstance(it, dict):
                out.append({str(k): list(v) if isinstance(v, list) else v for k, v in it.items()})
            elif isinstance(it, np.ndarray):
                out.append(it.copy())
            else:
                out.append(it)
        return out

    @staticmethod
    def _mask_sandbox_future_array(
        fut_arr: np.ndarray,
        *,
        fut_cols: Sequence[str],
        spec: Mapping[str, Any] | None,
        is_control_blind: bool,
        mask_future_columns: Sequence[str],
        mask_all_future: bool = False,
    ) -> np.ndarray:
        if mask_all_future:
            masked_all = np.array(fut_arr, dtype=np.float64, copy=True)
            return np.where(np.isfinite(masked_all), 0.0, masked_all)
        if not is_control_blind and not mask_future_columns:
            return fut_arr
        froles = _tabular_features.task_future_roles(spec)
        fcols_cb = list(fut_cols)
        if not fcols_cb and isinstance(spec, Mapping):
            fcols_cb = [str(c) for c in (spec.get("known_future_columns") or ())]
            if not fcols_cb:
                fcols_cb = [
                    str(e["name"])
                    for e in (spec.get("known_future_specs") or ())
                    if isinstance(e, Mapping) and e.get("name")
                ]
        safe_cb_buckets = frozenset({"environment", "calendar", "forecast"})
        explicit_mask_set = set(mask_future_columns)
        masked = np.array(fut_arr, dtype=np.float64, copy=True)
        if masked.ndim >= 2:
            n_fc = int(masked.shape[-1])
            for ci in range(n_fc):
                mask_col = False
                if ci < len(fcols_cb):
                    fc_name = fcols_cb[ci]
                    if fc_name in explicit_mask_set:
                        mask_col = True
                    elif is_control_blind:
                        raw_role = froles.get(fc_name, "")
                        bucket = _tabular_features.canonical_role_bucket(raw_role)
                        mask_col = bucket == "action" or (
                            not raw_role
                            and _tabular_features.canonical_role_bucket(fc_name) not in safe_cb_buckets
                        )
                elif is_control_blind:
                    mask_col = True
                if mask_col:
                    masked[..., ci] = np.where(np.isfinite(masked[..., ci]), 0.0, masked[..., ci])
            return masked
        if masked.ndim == 1:
            mask0 = False
            if fcols_cb:
                fc0 = fcols_cb[0]
                if fc0 in explicit_mask_set:
                    mask0 = True
                elif is_control_blind:
                    raw_r0 = froles.get(fc0, "")
                    b0 = _tabular_features.canonical_role_bucket(raw_r0)
                    mask0 = b0 == "action" or (
                        not raw_r0 and _tabular_features.canonical_role_bucket(fc0) not in safe_cb_buckets
                    )
            elif is_control_blind:
                mask0 = True
            if mask0:
                return np.where(np.isfinite(masked), 0.0, masked)
        return masked

    @staticmethod
    def _resolve_sandbox_control_mask_groups(
        control_mask: Mapping[str, Sequence[str]] | None,
        *,
        fut_cols: Sequence[str],
        spec: Mapping[str, Any] | None,
    ) -> list[tuple[tuple[str, ...], bool, list[str] | None]]:
        """Resolve per-target future column masks for ``sandbox_py`` ``control_mask`` enforcement.

        Returns ``[(disallowed_cols, mask_all_future, target_names_or_none), ...]``; fail-closes with
        ``ValueError`` when ``control_mask`` cannot be resolved unambiguously from declared metadata.
        """

        if not control_mask:
            return [((), False, None)]
        _, norm_cm = _tabular_features.normalize_action_policy(None, control_mask)
        if not norm_cm:
            return [((), False, None)]
        fcols_cb = [str(c) for c in fut_cols]
        if not fcols_cb and isinstance(spec, Mapping):
            fcols_cb = [str(c) for c in (spec.get("known_future_columns") or ())]
            if not fcols_cb:
                fcols_cb = [
                    str(e["name"])
                    for e in (spec.get("known_future_specs") or ())
                    if isinstance(e, Mapping) and e.get("name")
                ]
        req_targets = [str(t) for t in ((spec or {}).get("targets") or ())]
        if not fcols_cb:
            all_empty = all(len(v) == 0 for v in norm_cm.values())
            covers_all = ("*" in norm_cm) or (bool(req_targets) and all(t in norm_cm for t in req_targets))
            if all_empty and covers_all:
                return [((), True, None)]
            raise ValueError(
                "control_mask requires known future_columns (or spec['known_future_columns']) "
                "for sandbox_py inference"
            )
        froles = _tabular_features.task_future_roles(spec)
        safe_cb_buckets = frozenset({"environment", "calendar", "forecast"})
        action_cols: list[str] = []
        for fc_name in fcols_cb:
            raw_role = froles.get(fc_name, "")
            bucket = _tabular_features.canonical_role_bucket(raw_role)
            if bucket == "action" or (
                not raw_role and _tabular_features.canonical_role_bucket(fc_name) not in safe_cb_buckets
            ):
                action_cols.append(fc_name)
        if not req_targets:
            if "*" in norm_cm:
                allowed_star = set(norm_cm["*"])
                dis_star = tuple(sorted(c for c in action_cols if c not in allowed_star))
                return [(dis_star, False, None)]
            raise ValueError("per-target control_mask requires spec['targets'] for sandbox_py inference")
        groups: dict[tuple[str, ...], list[str]] = {}
        for t_name in req_targets:
            if t_name in norm_cm:
                allowed_s = set(norm_cm[t_name])
                dis = tuple(sorted(c for c in action_cols if c not in allowed_s))
            elif "*" in norm_cm:
                allowed_s = set(norm_cm["*"])
                dis = tuple(sorted(c for c in action_cols if c not in allowed_s))
            else:
                dis = ()
            groups.setdefault(dis, []).append(t_name)
        if len(groups) == 1:
            only_dis = next(iter(groups))
            return [(only_dis, False, None)]
        return [(dis, False, t_list) for dis, t_list in groups.items()]

    def predict_artifact_prefix_oof(
        self,
        digest: str,
        history: Any,
        origins: Sequence[int] | np.ndarray,
        *,
        future: Any = None,
        segment_id: Any = None,
        time_coords: Sequence[int] | np.ndarray | None = None,
        spec: Mapping[str, Any] | None = None,
        columns: Sequence[str] | None = None,
        future_columns: Sequence[str] | None = None,
        mask_future_columns: Sequence[str] | None = None,
        control_mask: Mapping[str, Sequence[str]] | None = None,
        device: str | None = None,
        cache: ModelCache | None = None,
        artifacts: ArtifactStore | None = None,
        require_prefix_stage: bool = False,
        allowed_tasks: Sequence[str] | None = None,
        forbidden_tasks: Sequence[str] | None = None,
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[list[Any], bool]:
        """Execute cached, strictly causal prefix-OOF batched inference over ``origins`` in ONE RPC.

        Each origin ``o`` sees strictly ``history[:o + 1]`` (zero future leakage: rows ``> max(origins)``
        are discarded prior to hashing, caching, and worker execution). Cached in-memory by
        ``(artifact_id, fit_prefix_digest, origins_sig, mask_sig)`` with exact numerical parity
        against single-origin ``predict_artifact`` for both built-in and ``sandbox_py`` artifacts.
        """

        origins_arr = np.asarray(origins, dtype=np.int64).reshape(-1)
        if origins_arr.size == 0:
            return [], True

        eff_mask_fcols = list(_canonical_mask_future_columns(mask_future_columns))
        eff_ctrl_mask = _canonical_control_mask(control_mask)
        eff_cache = cache if cache is not None else self.cache
        eff_artifacts = artifacts if artifacts is not None else self.artifacts
        eff_device = str(device or self.device).strip().lower()
        info = eff_artifacts.verify(
            digest,
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            require_prefix_stage=require_prefix_stage,
        )
        manifest = info["manifest"]
        weights_path = info["weights_path"]
        is_sandbox_py = bool(
            manifest.get("model_def_file")
            or str(manifest.get("inference_track") or "").strip().lower() == "sandbox_py"
        )
        if is_sandbox_py and (not manifest.get("model_def_file") or not info.get("model_def_path")):
            raise ArtifactError(
                f"artifact {info['digest']}: sandbox_py prefix_oof inference requires verified model_def.py"
            )

        eff_hist_cols = [str(c) for c in (columns or ())]
        eff_fut_cols = [str(c) for c in (future_columns or ())]
        hist_2d, cols_h, inferred_seg = _sequence_features.extract_history_matrix_and_cols(
            history, history_columns=(eff_hist_cols or None), spec=spec
        )
        if hist_2d.ndim == 1:
            hist_2d = hist_2d[:, None]
        if hist_2d.ndim != 2 or hist_2d.shape[0] <= 0:
            raise ValueError(f"predict_artifact_prefix_oof requires a non-empty 2D history, got {hist_2d.shape}")
        if cols_h and not eff_hist_cols:
            eff_hist_cols = cols_h
        n_rows = int(hist_2d.shape[0])
        if int(np.min(origins_arr)) < 0 or int(np.max(origins_arr)) >= n_rows:
            raise IndexError(
                f"origin indices out of bounds for history length {n_rows}: "
                f"min={int(np.min(origins_arr))}, max={int(np.max(origins_arr))}"
            )

        inferred_time: np.ndarray | None = None
        if time_coords is not None:
            t_in = np.asarray(time_coords, dtype=np.int64).reshape(-1)
            if t_in.shape[0] == n_rows:
                inferred_time = t_in
        else:
            t_df = _extract_dataframe_time_coords(history, spec)
            if t_df is not None and t_df.shape[0] == n_rows:
                inferred_time = t_df

        eff_seg: np.ndarray | None = None
        if segment_id is not None:
            eff_seg = _coerce_segment_id_array(segment_id)
        elif inferred_seg is not None:
            eff_seg = _coerce_segment_id_array(inferred_seg)
        if eff_seg is not None and eff_seg.shape[0] != n_rows:
            raise ValueError(f"segment_id length ({eff_seg.shape[0]}) must match history rows ({n_rows})")

        # Strictly discard rows > max(origins) before hashing/caching/worker dispatch (zero leakage!).
        max_origin = int(np.max(origins_arr))
        causal_len = max_origin + 1
        hist_causal = np.ascontiguousarray(hist_2d[:causal_len], dtype=np.float64)
        seg_causal = (
            np.ascontiguousarray(eff_seg[:causal_len], dtype=np.int64) if eff_seg is not None else None
        )
        time_causal = (
            np.ascontiguousarray(inferred_time[:causal_len], dtype=np.int64) if inferred_time is not None else None
        )

        # Normalize future into (N_origins, H, F) strictly aligned to origins_arr.
        n_orig = int(origins_arr.size)
        fut_origins_3d: np.ndarray | None = None
        if future is not None:
            if isinstance(future, Mapping):
                # Dict of {col_name: 2D (T, H) or (N, H) array}
                f_names_d = [str(c) for c in eff_fut_cols] if eff_fut_cols else [str(c) for c in future]
                mats_d: list[np.ndarray] = []
                for fn in f_names_d:
                    if fn not in future:
                        continue
                    fa_c = np.asarray(future[fn], dtype=np.float64)
                    if fa_c.ndim == 1:
                        fa_c = fa_c[:, None]
                    mats_d.append(fa_c)
                if mats_d:
                    if not eff_fut_cols:
                        eff_fut_cols = [fn for fn in f_names_d if fn in future]
                    raw_f3 = np.stack(mats_d, axis=-1)
                else:
                    raw_f3 = np.zeros((0, 0, 0), dtype=np.float64)
            elif (
                isinstance(future, (list, tuple))
                and len(future) == n_orig
                and n_orig > 0
                and not isinstance(future[0], (int, float, np.number))
            ):
                per_o_f: list[np.ndarray] = []
                for f_item in future:
                    fm_i, fc_i = _sequence_features.extract_future_matrix_and_cols(
                        f_item, future_columns=(eff_fut_cols or None), spec=spec
                    )
                    if fm_i is None:
                        raise ValueError("predict_artifact_prefix_oof received None/empty future item in list")
                    if fc_i and not eff_fut_cols:
                        eff_fut_cols = fc_i
                    per_o_f.append(np.asarray(fm_i, dtype=np.float64))
                raw_f3 = np.stack(per_o_f, axis=0)
            else:
                raw_f3 = np.asarray(future, dtype=np.float64)
                if raw_f3.ndim == 2:
                    raw_f3 = raw_f3[:, :, None]
            if raw_f3.ndim == 3 and raw_f3.shape[0] > 0 and raw_f3.shape[1] > 0 and raw_f3.shape[2] > 0:
                if raw_f3.shape[0] == n_rows and (
                    n_orig != n_rows or not np.array_equal(origins_arr, np.arange(n_rows))
                ):
                    fut_origins_3d = np.ascontiguousarray(raw_f3[origins_arr], dtype=np.float64)
                elif raw_f3.shape[0] == n_orig:
                    fut_origins_3d = np.ascontiguousarray(raw_f3, dtype=np.float64)
                elif raw_f3.shape[0] >= causal_len:
                    fut_origins_3d = np.ascontiguousarray(raw_f3[origins_arr], dtype=np.float64)
                else:
                    raise ValueError(
                        f"future leading dimension ({raw_f3.shape[0]}) must match len(origins) ({n_orig}) "
                        f"or history rows ({n_rows})"
                    )

        if not eff_fut_cols and isinstance(spec, Mapping):
            eff_fut_cols = [str(c) for c in (spec.get("known_future_columns") or ())]
            if not eff_fut_cols:
                eff_fut_cols = [
                    str(e["name"])
                    for e in (spec.get("known_future_specs") or ())
                    if isinstance(e, Mapping) and e.get("name")
                ]

        eff_spec = dict(spec) if isinstance(spec, Mapping) else {}
        spec_canonical = _normalize_spec_for_cache(eff_spec) if eff_spec else None
        spec_digest = canonical_hash("spec", spec_canonical) if spec_canonical is not None else ""

        manifest_fschema = (
            manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
        )
        manifest_cfg = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
        is_sb_control_blind = bool(
            is_sandbox_py
            and (
                manifest_fschema.get("control_blind")
                or manifest_cfg.get("control_blind")
                or manifest.get("control_blind")
            )
        )

        # Align sandbox_py column order to spec["columns"] matching single-origin predict_artifact().
        work_hist = hist_causal
        aligned_col_list = list(eff_hist_cols)
        if is_sandbox_py:
            spec_col_names = _extract_spec_column_names(eff_spec)
            if (
                eff_hist_cols
                and spec_col_names
                and len(eff_hist_cols) == len(spec_col_names)
                and len(set(eff_hist_cols)) == len(eff_hist_cols)
                and set(eff_hist_cols) == set(spec_col_names)
            ):
                if eff_hist_cols != spec_col_names and work_hist.shape[1] == len(eff_hist_cols):
                    work_hist = _align_columns_to_order(work_hist, eff_hist_cols, spec_col_names)
                aligned_col_list = list(spec_col_names)

        # In-memory cache key: (artifact_id, fit_prefix_digest, origins_sig, mask_sig)
        key_arrays: dict[str, np.ndarray] = {
            "history": work_hist,
            "origin_indices": origins_arr,
        }
        if fut_origins_3d is not None:
            key_arrays["future"] = fut_origins_3d
        if seg_causal is not None:
            key_arrays["segment_id"] = seg_causal
        if is_sandbox_py and time_causal is not None:
            key_arrays["time"] = time_causal
        batch_key = eff_cache.make_key(
            "infer",
            {
                "op": "predict_artifact_prefix_oof",
                "cache_root": str(eff_cache.root.resolve()),
                "digest": info["digest"],
                "weights_sha256": manifest["weights_sha256"],
                "model_def_sha256": manifest.get("model_def_sha256") or "",
                "device": eff_device,
                "spec_digest": spec_digest,
                "history_columns": aligned_col_list,
                "future_columns": eff_fut_cols,
                **({"control_blind": True} if is_sb_control_blind else {}),
                **({"mask_future_columns": eff_mask_fcols} if eff_mask_fcols else {}),
                **({"control_mask": eff_ctrl_mask} if eff_ctrl_mask else {}),
            },
            key_arrays,
        )
        with self._artifact_batch_lock:
            cached_b = self._artifact_batch_lru.get(batch_key)
            if cached_b is not None:
                self._artifact_batch_lru.move_to_end(batch_key)
        if cached_b is not None:
            c_outs, c_meta = cached_b
            c_dev = (
                _extract_device_used(c_meta)
                or _extract_device_used(manifest)
                or _normalize_device_label(eff_device)
            )
            _record_meta_device(meta_out, c_dev)
            return self._clone_batch_outputs(c_outs), True

        # Exact parity with single-origin predict_artifact(digest, history[:o+1]):
        # keep full prefix tail when sandbox_py or tail-length-sensitive normalization applies.
        if is_sandbox_py or self._artifact_needs_exact_tail_len(manifest) or causal_len <= 1024:
            max_tail = max(2, causal_len)
        else:
            max_tail = self._artifact_stage_max_tail(manifest, eff_spec, causal_len)

        out_targets: list[str] = [str(t) for t in (eff_spec.get("targets") or ())]
        out_horizons: list[int] = [int(h) for h in (eff_spec.get("horizons") or (1,))]
        dev_used = ""

        eff_timeout = max(1.0, float(timeout))
        deadline = time.monotonic() + eff_timeout
        chunk_size = _STAGE_ARTIFACT_CHUNK_ORIGINS

        if is_sandbox_py:
            sb_fut = (
                self._mask_sandbox_future_array(
                    fut_origins_3d,
                    fut_cols=eff_fut_cols,
                    spec=eff_spec,
                    is_control_blind=is_sb_control_blind,
                    mask_future_columns=eff_mask_fcols,
                )
                if fut_origins_3d is not None
                else None
            )
            sb_cm_groups = (
                self._resolve_sandbox_control_mask_groups(
                    eff_ctrl_mask,
                    fut_cols=eff_fut_cols,
                    spec=eff_spec,
                )
                if (sb_fut is not None and eff_ctrl_mask)
                else [((), False, None)]
            )
            if len(sb_cm_groups) == 1 and sb_fut is not None and (sb_cm_groups[0][0] or sb_cm_groups[0][1]):
                sb_fut = self._mask_sandbox_future_array(
                    sb_fut,
                    fut_cols=eff_fut_cols,
                    spec=eff_spec,
                    is_control_blind=False,
                    mask_future_columns=sb_cm_groups[0][0],
                    mask_all_future=sb_cm_groups[0][1],
                )
            sb_spec = dict(eff_spec)
            if aligned_col_list:
                sb_spec.setdefault("_history_columns", aligned_col_list)
            if eff_fut_cols:
                sb_spec.setdefault("_future_columns", eff_fut_cols)
                sb_spec.setdefault("known_future_columns", eff_fut_cols)
            slot_cm = (
                self._fair_gpu_slot(
                    timeout=eff_timeout,
                    cancel=cancel,
                    priority=("fast" if n_orig <= _FAST_TSFM_BATCH_MAX_ORIGINS else "normal"),
                )
                if eff_device != "cpu"
                else _enter_slot(_cpu_model_slot, cancel=cancel, timeout=eff_timeout)
            )
            sb_chunks: list[np.ndarray] = []
            with (
                self._borrow_sandbox_model_def_worker(
                    digest=info["digest"],
                    weights_path=Path(weights_path),
                    manifest=manifest,
                    device=eff_device,
                ) as sb_worker,
                slot_cm,
            ):
                for start in range(0, n_orig, chunk_size):
                    end = min(n_orig, start + chunk_size)
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise TimeoutError(f"predict_artifact_prefix_oof timed out after {eff_timeout:.1f}s")
                    sub_origins = origins_arr[start:end]
                    lo_hist = max(0, int(np.min(sub_origins)) + 1 - max_tail)
                    hi_hist = int(np.max(sub_origins)) + 1
                    hist_slice = np.ascontiguousarray(work_hist[lo_hist:hi_hist], dtype=np.float64)
                    rel_origins = (sub_origins - lo_hist).astype(np.int64)
                    base_in_sb: dict[str, np.ndarray] = {
                        "history": hist_slice,
                        "origin_indices": rel_origins,
                    }
                    if seg_causal is not None:
                        base_in_sb["segment_id"] = np.ascontiguousarray(seg_causal[lo_hist:hi_hist], dtype=np.int64)
                    if time_causal is not None:
                        base_in_sb["time"] = np.ascontiguousarray(time_causal[lo_hist:hi_hist], dtype=np.int64)
                    sub_fut_chunk = (
                        np.ascontiguousarray(sb_fut[start:end], dtype=np.float64) if sb_fut is not None else None
                    )
                    if len(sb_cm_groups) == 1:
                        in_arrays_sb = dict(base_in_sb)
                        if sub_fut_chunk is not None:
                            in_arrays_sb["future"] = sub_fut_chunk
                        res, out_arrays = sb_worker.predict_stage_dense(
                            in_arrays_sb,
                            spec=sb_spec,
                            max_tail=max_tail,
                            base_offset=lo_hist,
                            history_key="history_tail",
                            timeout=rem,
                            cancel=cancel,
                        )
                        chunk_fc = np.asarray(out_arrays["forecasts"], dtype=np.float64).copy()
                        if res.get("targets"):
                            out_targets = [str(t) for t in res["targets"]]
                        if res.get("horizons"):
                            out_horizons = [int(h) for h in res["horizons"]]
                        dev_used = (
                            _extract_device_used(res)
                            or _normalize_device_label(getattr(sb_worker, "resolved_device", ""))
                            or _extract_device_used(manifest)
                            or _normalize_device_label(eff_device)
                            or dev_used
                        )
                    else:
                        comb_chunk_fc: np.ndarray | None = None
                        for dis_g, mall_g, t_names_g in sb_cm_groups:
                            rem_g = deadline - time.monotonic()
                            if rem_g <= 0.0:
                                raise TimeoutError(f"predict_artifact_prefix_oof timed out after {eff_timeout:.1f}s")
                            in_arrays_g = dict(base_in_sb)
                            if sub_fut_chunk is not None:
                                in_arrays_g["future"] = (
                                    self._mask_sandbox_future_array(
                                        sub_fut_chunk,
                                        fut_cols=eff_fut_cols,
                                        spec=eff_spec,
                                        is_control_blind=False,
                                        mask_future_columns=dis_g,
                                        mask_all_future=mall_g,
                                    )
                                    if (dis_g or mall_g)
                                    else sub_fut_chunk
                                )
                            res_g, out_g = sb_worker.predict_stage_dense(
                                in_arrays_g,
                                spec=sb_spec,
                                max_tail=max_tail,
                                base_offset=lo_hist,
                                history_key="history_tail",
                                timeout=rem_g,
                                cancel=cancel,
                            )
                            sub_fc_g = np.asarray(out_g["forecasts"], dtype=np.float64)
                            if res_g.get("targets"):
                                out_targets = [str(t) for t in res_g["targets"]]
                            if res_g.get("horizons"):
                                out_horizons = [int(h) for h in res_g["horizons"]]
                            dev_used = (
                                _extract_device_used(res_g)
                                or _normalize_device_label(getattr(sb_worker, "resolved_device", ""))
                                or _extract_device_used(manifest)
                                or _normalize_device_label(eff_device)
                                or dev_used
                            )
                            if comb_chunk_fc is None:
                                comb_chunk_fc = sub_fc_g.copy()
                            t_idx_map = {t: i for i, t in enumerate(out_targets)}
                            for tn_g in (t_names_g or ()):
                                if tn_g not in t_idx_map:
                                    raise ValueError(
                                        f"sandbox_py model_def.py omitted target {tn_g!r} required by control_mask"
                                    )
                                ti_g = t_idx_map[tn_g]
                                comb_chunk_fc[:, ti_g, :] = sub_fc_g[:, ti_g, :]
                        assert comb_chunk_fc is not None
                        chunk_fc = comb_chunk_fc
                    sb_chunks.append(chunk_fc)
            fc_tensor = (
                np.concatenate(sb_chunks, axis=0)
                if sb_chunks
                else np.zeros((0, len(out_targets), len(out_horizons)), dtype=np.float64)
            )
            if eff_spec and fc_tensor.size > 0 and out_targets:
                for oi, orig_i in enumerate(origins_arr.tolist()):
                    o_end = int(orig_i) + 1
                    o_start = max(0, o_end - max_tail)
                    raw_fc = {
                        out_targets[ti]: [float(x) for x in fc_tensor[oi, ti].tolist()]
                        for ti in range(min(len(out_targets), fc_tensor.shape[1]))
                    }
                    post_fc = _tabular_features.apply_physical_postprocess(
                        raw_fc,
                        work_hist[o_start:o_end],
                        spec=eff_spec,
                        history_columns=(aligned_col_list or None),
                        segment_id=(seg_causal[o_start:o_end] if seg_causal is not None else None),
                    )
                    if isinstance(post_fc, Mapping):
                        for ti, tname in enumerate(out_targets[: fc_tensor.shape[1]]):
                            vals_t = post_fc.get(tname)
                            if vals_t is not None:
                                arr_t = np.asarray(vals_t, dtype=np.float64).reshape(-1)
                                take = min(arr_t.size, fc_tensor.shape[2])
                                if take > 0:
                                    fc_tensor[oi, ti, :take] = arr_t[:take]
        else:
            bi_chunks: list[np.ndarray] = []
            for start in range(0, n_orig, chunk_size):
                end = min(n_orig, start + chunk_size)
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(f"predict_artifact_prefix_oof timed out after {eff_timeout:.1f}s")
                sub_origins = origins_arr[start:end]
                lo_hist = max(0, int(np.min(sub_origins)) + 1 - max_tail)
                hi_hist = int(np.max(sub_origins)) + 1
                hist_slice = np.ascontiguousarray(work_hist[lo_hist:hi_hist], dtype=np.float64)
                rel_origins = (sub_origins - lo_hist).astype(np.int64)
                in_arrays_bi: dict[str, np.ndarray] = {
                    "history": hist_slice,
                    "origin_indices": rel_origins,
                }
                if seg_causal is not None:
                    in_arrays_bi["segment_id"] = np.ascontiguousarray(seg_causal[lo_hist:hi_hist], dtype=np.int64)
                if fut_origins_3d is not None:
                    in_arrays_bi["future"] = np.ascontiguousarray(fut_origins_3d[start:end], dtype=np.float64)
                res, out_arrays = self._worker_call_with_arrays(
                    "predict_artifact_batch",
                    {
                        "mode": "stage_dense",
                        "weights_path": weights_path,
                        "manifest": jsonable(manifest),
                        "spec": jsonable(eff_spec) if eff_spec else None,
                        "history_columns": aligned_col_list,
                        **({"future_columns": eff_fut_cols} if eff_fut_cols else {}),
                        **({"mask_future_columns": eff_mask_fcols} if eff_mask_fcols else {}),
                        **({"control_mask": eff_ctrl_mask} if eff_ctrl_mask else {}),
                        "max_tail": max_tail,
                    },
                    in_arrays_bi,
                    expect_out_arrays=True,
                    device=eff_device,
                    timeout=rem,
                    cancel=cancel,
                )
                bi_chunks.append(np.asarray(out_arrays["forecasts"], dtype=np.float64))
                if res.get("targets"):
                    out_targets = [str(t) for t in res["targets"]]
                if res.get("horizons"):
                    out_horizons = [int(h) for h in res["horizons"]]
                dev_used = (
                    _extract_device_used(res)
                    or _extract_device_used(manifest)
                    or _normalize_device_label(eff_device)
                    or dev_used
                )
            fc_tensor = (
                np.concatenate(bi_chunks, axis=0)
                if bi_chunks
                else np.zeros((0, len(out_targets), len(out_horizons)), dtype=np.float64)
            )

        _record_meta_device(meta_out, dev_used)
        outputs: list[Any] = [
            _forecasts_matrix_to_dict(
                fc_tensor[oi],
                eff_spec or {"targets": out_targets, "horizons": out_horizons},
                trained_targets=out_targets,
                trained_horizons=out_horizons,
            )
            for oi in range(n_orig)
        ]
        with self._artifact_batch_lock:
            self._artifact_batch_lru[batch_key] = (
                self._clone_batch_outputs(outputs),
                {"device": dev_used, "device_used": dev_used} if dev_used else {},
            )
            self._artifact_batch_lru.move_to_end(batch_key)
            while len(self._artifact_batch_lru) > _ARTIFACT_BATCH_LRU_MAX:
                self._artifact_batch_lru.popitem(last=False)
        return outputs, False

    def predict_artifact_batch(
        self,
        digest: str,
        items: Sequence[Mapping[str, Any]],
        *,
        spec: Mapping[str, Any] | None = None,
        history_columns: Sequence[str] | None = None,
        future_columns: Sequence[str] | None = None,
        mask_future_columns: Sequence[str] | None = None,
        control_mask: Mapping[str, Sequence[str]] | None = None,
        device: str | None = None,
        cache: ModelCache | None = None,
        artifacts: ArtifactStore | None = None,
        require_prefix_stage: bool = False,
        allowed_tasks: Sequence[str] | None = None,
        forbidden_tasks: Sequence[str] | None = None,
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[list[Any], bool]:
        """Run cached batched inference against an immutable verified artifact in O(1) worker RPCs."""

        top_mask_fcols = list(_canonical_mask_future_columns(mask_future_columns))
        top_ctrl_mask = _canonical_control_mask(control_mask)
        item_list = list(items)
        if not item_list:
            return [], True
        if len(item_list) == 1:
            it0 = item_list[0]
            out0, hit0 = self.predict_artifact(
                digest,
                it0.get("arrays", it0),
                spec=it0.get("spec") if it0.get("spec") is not None else spec,
                columns=it0.get("history_columns") or history_columns,
                future_columns=it0.get("future_columns") or future_columns,
                mask_future_columns=(
                    it0.get("mask_future_columns")
                    if it0.get("mask_future_columns") is not None
                    else (top_mask_fcols or None)
                ),
                control_mask=(
                    it0.get("control_mask")
                    if it0.get("control_mask") is not None
                    else (top_ctrl_mask or None)
                ),
                device=device,
                cache=cache,
                artifacts=artifacts,
                require_prefix_stage=require_prefix_stage,
                allowed_tasks=allowed_tasks,
                forbidden_tasks=forbidden_tasks,
                timeout=timeout,
                cancel=cancel,
                meta_out=meta_out,
            )
            return [out0], hit0

        eff_cache = cache if cache is not None else self.cache
        eff_artifacts = artifacts if artifacts is not None else self.artifacts
        eff_device = str(device or self.device).strip().lower()
        info = eff_artifacts.verify(
            digest,
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            require_prefix_stage=require_prefix_stage,
        )
        manifest = info["manifest"]
        weights_path = info["weights_path"]
        is_sandbox_py = bool(
            manifest.get("model_def_file")
            or str(manifest.get("inference_track") or "").strip().lower() == "sandbox_py"
        )
        manifest_kind = str(manifest.get("kind") or "").strip().lower()
        manifest_trainer = str(manifest.get("trainer") or "").strip().lower()
        manifest_cfg = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
        manifest_fschema = (
            manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
        )
        is_seq_kind = manifest_kind.startswith("sequence") or (
            manifest_trainer in _sequence_features.BUILTIN_SEQUENCE_TRAINERS
        )
        weights_fn = str(
            manifest.get("weights_file") or manifest.get("weights_filename") or Path(weights_path).name
        ).strip().lower()
        is_onnx_art = bool(
            weights_fn.endswith(".onnx")
            or str(manifest.get("inference_track") or "").strip().lower() == "onnx"
            or manifest_kind == "onnx"
        )
        is_featurized_builtin = (
            not is_sandbox_py
            and not is_onnx_art
            and (
                _sequence_features.has_sequence_feature_schema(manifest_fschema)
                if is_seq_kind
                else _tabular_features.has_tabular_feature_schema(manifest_fschema)
            )
        )

        # Normalize all items first so cache key + batched dispatch share exact arrays & metadata.
        batch_arrays: dict[str, np.ndarray] = {}
        items_meta: list[dict[str, Any]] = []
        item_specs: list[Mapping[str, Any] | None] = []
        item_sub_arrs_list: list[dict[str, np.ndarray]] = []
        item_hcols_list: list[list[str]] = []
        item_fcols_list: list[list[str]] = []
        item_mfcols_list: list[list[str]] = []
        item_cmask_list: list[dict[str, list[str]]] = []

        for idx, it in enumerate(item_list):
            sub_arrs_raw = it.get("arrays") if isinstance(it, Mapping) and "arrays" in it else it
            sub_arrs: dict[str, np.ndarray] = {}
            if isinstance(sub_arrs_raw, Mapping):
                for sk, sv in sub_arrs_raw.items():
                    s_name = str(sk)
                    if _is_segment_id_key(s_name):
                        sub_arrs[s_name] = _coerce_segment_id_array(sv)
                    else:
                        sub_arrs[s_name] = _coerce_artifact_array(s_name, sv, preserve_int=is_sandbox_py)
            else:
                sub_arrs["payload"] = np.asarray(sub_arrs_raw, dtype=np.float64)
            sub_spec = it.get("spec") if isinstance(it, Mapping) and it.get("spec") is not None else spec
            h_cols = (
                [str(c) for c in (it.get("history_columns") or ())]
                if isinstance(it, Mapping) and it.get("history_columns")
                else ([str(c) for c in history_columns] if history_columns else [])
            )
            f_cols = (
                [str(c) for c in (it.get("future_columns") or ())]
                if isinstance(it, Mapping) and it.get("future_columns")
                else ([str(c) for c in future_columns] if future_columns else [])
            )
            it_mask_fcols = (
                list(_canonical_mask_future_columns(it.get("mask_future_columns")))
                if isinstance(it, Mapping) and it.get("mask_future_columns") is not None
                else list(top_mask_fcols)
            )
            it_ctrl_mask = (
                _canonical_control_mask(it.get("control_mask"))
                if isinstance(it, Mapping) and it.get("control_mask") is not None
                else dict(top_ctrl_mask)
            )
            if is_sandbox_py:
                shim_t = sub_arrs.pop("_ecogym_inferred_time", None)
                spec_col_names = _extract_spec_column_names(sub_spec)
                aligned_hcols = list(h_cols)
                if (
                    h_cols
                    and spec_col_names
                    and len(h_cols) == len(spec_col_names)
                    and len(set(h_cols)) == len(h_cols)
                    and set(h_cols) == set(spec_col_names)
                ):
                    if h_cols != spec_col_names:
                        for k in ("history_tail", "history", "values", "payload", "X_test"):
                            if k in sub_arrs and sub_arrs[k].ndim == 2 and sub_arrs[k].shape[1] == len(h_cols):
                                sub_arrs[k] = _align_columns_to_order(sub_arrs[k], h_cols, spec_col_names)
                    aligned_hcols = list(spec_col_names)
                h_cols = aligned_hcols
                if "history_tail" in sub_arrs and "values" not in sub_arrs:
                    sub_arrs["values"] = sub_arrs["history_tail"]
                elif "values" in sub_arrs and "history_tail" not in sub_arrs:
                    sub_arrs["history_tail"] = sub_arrs["values"]
                elif (
                    "payload" in sub_arrs
                    and "history_tail" not in sub_arrs
                    and "values" not in sub_arrs
                    and sub_arrs["payload"].ndim == 2
                ):
                    sub_arrs["history_tail"] = sub_arrs["payload"]
                    sub_arrs["values"] = sub_arrs["payload"]
                elif (
                    "X_test" in sub_arrs
                    and "history_tail" not in sub_arrs
                    and "values" not in sub_arrs
                    and sub_arrs["X_test"].ndim == 2
                ):
                    sub_arrs["history_tail"] = sub_arrs["X_test"]
                    sub_arrs["values"] = sub_arrs["X_test"]
                h_ref = sub_arrs.get("history_tail")
                if h_ref is None:
                    h_ref = sub_arrs.get("values")
                orig_len = int(h_ref.shape[0]) if (h_ref is not None and h_ref.ndim >= 1) else 0
                if h_ref is not None:
                    if "history_len" not in sub_arrs:
                        sub_arrs["history_len"] = np.array([orig_len], dtype=np.int64)
                    if "time" not in sub_arrs:
                        if shim_t is not None and np.asarray(shim_t).reshape(-1).shape[0] == orig_len:
                            sub_arrs["time"] = _coerce_int_meta_array(shim_t).reshape(-1)
                        else:
                            hl_arr = np.asarray(sub_arrs["history_len"]).reshape(-1)
                            total_len = int(hl_arr[0]) if hl_arr.size > 0 else orig_len
                            start_t = max(0, total_len - orig_len)
                            sub_arrs["time"] = np.arange(start_t, start_t + orig_len, dtype=np.int64)
                raw_ctx = manifest_fschema.get("context_length", manifest_cfg.get("context_length"))
                ctx_len = (
                    int(raw_ctx)
                    if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0
                    else 0
                )
                if ctx_len > 0 and orig_len > ctx_len:
                    for tk in ("history_tail", "values", "history", "payload", "X_test", "time", "segment_id"):
                        if tk in sub_arrs and sub_arrs[tk].ndim >= 1 and sub_arrs[tk].shape[0] == orig_len:
                            sub_arrs[tk] = sub_arrs[tk][-ctx_len:]
                is_sb_cb = bool(
                    manifest_fschema.get("control_blind")
                    or manifest_cfg.get("control_blind")
                    or manifest.get("control_blind")
                )
                if is_sb_cb or it_mask_fcols:
                    for fk in ("future", "future_covariates"):
                        if fk in sub_arrs:
                            sub_arrs[fk] = self._mask_sandbox_future_array(
                                sub_arrs[fk],
                                fut_cols=f_cols,
                                spec=sub_spec,
                                is_control_blind=is_sb_cb,
                                mask_future_columns=it_mask_fcols,
                            )
            else:
                sub_arrs.pop("_ecogym_inferred_time", None)

            keys_i: list[str] = []
            for sk, arr in sub_arrs.items():
                batch_arrays[f"b{idx}__{sk}"] = arr
                keys_i.append(sk)
            item_specs.append(sub_spec)
            item_sub_arrs_list.append(sub_arrs)
            item_hcols_list.append(h_cols)
            item_fcols_list.append(f_cols)
            item_mfcols_list.append(it_mask_fcols)
            item_cmask_list.append(it_ctrl_mask)

            sb_spec_i: dict[str, Any] | None = None
            if is_sandbox_py:
                sb_spec_i = dict(sub_spec) if isinstance(sub_spec, Mapping) else {}
                if h_cols:
                    sb_spec_i.setdefault("_history_columns", h_cols)
                if f_cols:
                    sb_spec_i.setdefault("_future_columns", f_cols)
                    sb_spec_i.setdefault("known_future_columns", f_cols)
            im: dict[str, Any] = {"keys": keys_i}
            if is_sandbox_py:
                if sb_spec_i:
                    im["spec"] = jsonable(sb_spec_i)
            elif sub_spec is not None:
                im["spec"] = jsonable(dict(sub_spec))
            if h_cols:
                im["history_columns"] = h_cols
            if f_cols:
                im["future_columns"] = f_cols
            if it_mask_fcols:
                im["mask_future_columns"] = it_mask_fcols
            if it_ctrl_mask:
                im["control_mask"] = it_ctrl_mask
            items_meta.append(im)

        # In-memory LRU batch cache lookup (0 worker RPCs on repeat!).
        batch_key = eff_cache.make_key(
            "infer",
            {
                "op": "predict_artifact_batch",
                "cache_root": str(eff_cache.root.resolve()),
                "digest": info["digest"],
                "weights_sha256": manifest["weights_sha256"],
                "model_def_sha256": manifest.get("model_def_sha256") or "",
                "device": eff_device,
                "spec": jsonable(_normalize_spec_for_cache(spec)) if spec else None,
                "items_meta": items_meta,
                **({"mask_future_columns": top_mask_fcols} if top_mask_fcols else {}),
                **({"control_mask": top_ctrl_mask} if top_ctrl_mask else {}),
            },
            batch_arrays,
        )
        with self._artifact_batch_lock:
            cached_b = self._artifact_batch_lru.get(batch_key)
            if cached_b is not None:
                self._artifact_batch_lru.move_to_end(batch_key)
        if cached_b is not None:
            c_outs, c_meta = cached_b
            c_dev = (
                _extract_device_used(c_meta)
                or _extract_device_used(manifest)
                or _normalize_device_label(eff_device)
            )
            _record_meta_device(meta_out, c_dev)
            return self._clone_batch_outputs(c_outs), True

        if is_sandbox_py:
            if not manifest.get("model_def_file") or not info.get("model_def_path"):
                raise ArtifactError(
                    f"artifact {info['digest']}: sandbox_py batch inference requires verified model_def.py"
                )
            sb_batch_arrays: dict[str, np.ndarray] = {}
            sb_items_meta: list[dict[str, Any]] = []
            sb_item_plan: list[list[tuple[int, list[str] | None]]] = []
            needs_fc_stitch = False
            for idx in range(len(item_list)):
                sub_a_i = item_sub_arrs_list[idx]
                sub_sp_i = item_specs[idx]
                fcols_i = item_fcols_list[idx]
                cm_i = item_cmask_list[idx]
                im_i = items_meta[idx]
                has_fut_i = ("future" in sub_a_i) or ("future_covariates" in sub_a_i)
                cm_groups_i = (
                    self._resolve_sandbox_control_mask_groups(cm_i, fut_cols=fcols_i, spec=sub_sp_i)
                    if (cm_i and has_fut_i)
                    else [((), False, None)]
                )
                if len(cm_groups_i) > 1:
                    needs_fc_stitch = True
                plan_i: list[tuple[int, list[str] | None]] = []
                for dis_g, mall_g, t_names_g in cm_groups_i:
                    sb_idx = len(sb_items_meta)
                    arrs_g = dict(sub_a_i)
                    if dis_g or mall_g:
                        for fk in ("future", "future_covariates"):
                            if fk in arrs_g:
                                arrs_g[fk] = self._mask_sandbox_future_array(
                                    arrs_g[fk],
                                    fut_cols=fcols_i,
                                    spec=sub_sp_i,
                                    is_control_blind=False,
                                    mask_future_columns=dis_g,
                                    mask_all_future=mall_g,
                                )
                    for sk, arr_v in arrs_g.items():
                        sb_batch_arrays[f"b{sb_idx}__{sk}"] = arr_v
                    sb_items_meta.append(dict(im_i))
                    plan_i.append((sb_idx, t_names_g))
                sb_item_plan.append(plan_i)

            slot_cm = (
                self._fair_gpu_slot(timeout=timeout, cancel=cancel, priority="fast")
                if eff_device != "cpu"
                else _enter_slot(_cpu_model_slot, cancel=cancel, timeout=timeout)
            )
            with (
                self._borrow_sandbox_model_def_worker(
                    digest=info["digest"],
                    weights_path=Path(weights_path),
                    manifest=manifest,
                    device=eff_device,
                ) as sb_worker,
                slot_cm,
            ):
                res, out_arrays = sb_worker.predict_items_batch(
                    sb_batch_arrays,
                    items=sb_items_meta,
                    spec=(dict(spec) if spec else None),
                    timeout=timeout,
                    cancel=cancel,
                )
                dev_used = (
                    _extract_device_used(res)
                    or _normalize_device_label(getattr(sb_worker, "resolved_device", ""))
                    or _extract_device_used(manifest)
                    or _normalize_device_label(eff_device)
                )
            _record_meta_device(meta_out, dev_used)
            outputs_sb: list[Any] = []
            is_sb_fc_batch = res.get("output_kind") == "forecasts" and isinstance(res.get("forecasts_batch"), list)
            if needs_fc_stitch and not is_sb_fc_batch:
                raise ValueError(
                    "per-target control_mask requires forecast dict output from sandbox_py model_def.py"
                )
            if is_sb_fc_batch:
                raw_fc_list = res["forecasts_batch"]
                for idx, plan_i in enumerate(sb_item_plan):
                    if len(plan_i) == 1 and plan_i[0][1] is None:
                        raw_fc_d = raw_fc_list[plan_i[0][0]] or {}
                    else:
                        merged_d: dict[str, Any] = {}
                        for sb_idx, t_names_g in plan_i:
                            sub_fc_d = raw_fc_list[sb_idx] or {}
                            for tn_g in (t_names_g or ()):
                                if tn_g not in sub_fc_d:
                                    raise ValueError(
                                        f"sandbox_py model_def.py omitted target {tn_g!r} required by control_mask"
                                    )
                                merged_d[tn_g] = sub_fc_d[tn_g]
                        raw_fc_d = {}
                        sub_sp_ord = item_specs[idx]
                        for t_ord in [str(t) for t in ((sub_sp_ord or {}).get("targets") or ())]:
                            if t_ord in merged_d:
                                raw_fc_d[t_ord] = merged_d[t_ord]
                        for k_rem, v_rem in merged_d.items():
                            raw_fc_d.setdefault(k_rem, v_rem)
                    restored = {
                        str(k): [float("nan") if v is None else float(v) for v in vals]
                        for k, vals in raw_fc_d.items()
                    }
                    sub_sp = item_specs[idx]
                    sub_a = item_sub_arrs_list[idx]
                    if isinstance(sub_sp, Mapping) and restored:
                        h_post = sub_a.get("history_tail")
                        if h_post is None:
                            h_post = sub_a.get("values")
                        if h_post is None:
                            h_post = np.zeros((0, 0), dtype=np.float64)
                        post_fc = _tabular_features.apply_physical_postprocess(
                            restored,
                            h_post,
                            spec=sub_sp,
                            history_columns=(item_hcols_list[idx] or None),
                            segment_id=sub_a.get("segment_id"),
                        )
                        if isinstance(post_fc, Mapping):
                            restored = {str(k): [float(x) for x in v] for k, v in post_fc.items()}
                    outputs_sb.append(restored)
            else:
                for idx in range(len(item_list)):
                    sb_idx = sb_item_plan[idx][0][0]
                    outputs_sb.append(out_arrays[f"pred_{sb_idx}"])
            with self._artifact_batch_lock:
                self._artifact_batch_lru[batch_key] = (
                    self._clone_batch_outputs(outputs_sb),
                    {"device": dev_used, "device_used": dev_used} if dev_used else {},
                )
                self._artifact_batch_lru.move_to_end(batch_key)
                while len(self._artifact_batch_lru) > _ARTIFACT_BATCH_LRU_MAX:
                    self._artifact_batch_lru.popitem(last=False)
            return outputs_sb, False

        # Fast dense batched GPU/worker forward pass for homogeneous featurized built-in items.
        can_pack_dense = False
        dense_arrays: dict[str, np.ndarray] = {}
        if is_featurized_builtin and len(item_list) >= 2:
            sp0 = item_specs[0]
            hc0 = item_hcols_list[0]
            fc0 = item_fcols_list[0]
            mf0 = item_mfcols_list[0]
            cm0 = item_cmask_list[0]
            uniform_meta = (
                all(sp == sp0 for sp in item_specs[1:])
                and all(hc == hc0 for hc in item_hcols_list[1:])
                and all(fc == fc0 for fc in item_fcols_list[1:])
                and all(mf == mf0 for mf in item_mfcols_list[1:])
                and all(cm == cm0 for cm in item_cmask_list[1:])
            )
            if uniform_meta:
                raw_h_list: list[np.ndarray] = []
                raw_f_list: list[np.ndarray | None] = []
                raw_s_list: list[np.ndarray | None] = []
                ok_pack = True
                for sub_a in item_sub_arrs_list:
                    if "X_test" in sub_a:
                        ok_pack = False
                        break
                    h_cand = None
                    for hk in ("history_tail", "history", "values", "payload"):
                        if hk in sub_a:
                            h_cand = sub_a[hk]
                            break
                    if h_cand is None or h_cand.ndim != 2 or h_cand.shape[0] <= 0:
                        ok_pack = False
                        break
                    raw_h_list.append(np.asarray(h_cand, dtype=np.float64))
                    f_cand = sub_a.get("future", sub_a.get("future_covariates"))
                    raw_f_list.append(np.asarray(f_cand, dtype=np.float64) if f_cand is not None else None)
                    s_cand = sub_a.get("segment_id")
                    raw_s_list.append(np.asarray(s_cand, dtype=np.int64).reshape(-1) if s_cand is not None else None)
                if ok_pack and raw_h_list:
                    width0 = int(raw_h_list[0].shape[1])
                    all_same_w = all(h.shape[1] == width0 for h in raw_h_list)
                    has_f_any = any(f is not None for f in raw_f_list)
                    all_f_same = (not has_f_any) or (
                        all(f is not None and f.ndim == 2 and f.shape == raw_f_list[0].shape for f in raw_f_list)  # type: ignore[union-attr]
                    )
                    has_s_any = any(s is not None for s in raw_s_list)
                    all_s_ok = (not has_s_any) or all(
                        s is not None and s.shape[0] == h.shape[0]
                        for s, h in zip(raw_s_list, raw_h_list, strict=True)
                    )
                    if all_same_w and all_f_same and all_s_ok:
                        max_l = max(int(h.shape[0]) for h in raw_h_list)
                        n_b = len(raw_h_list)
                        h3d = np.full((n_b, max_l, width0), np.nan, dtype=np.float64)
                        vlens = np.empty(n_b, dtype=np.int64)
                        for bi, h_b in enumerate(raw_h_list):
                            kl = int(h_b.shape[0])
                            vlens[bi] = kl
                            h3d[bi, max_l - kl :] = h_b
                        dense_arrays = {"history_tail": h3d, "origin_valid_lengths": vlens}
                        if has_f_any:
                            dense_arrays["future"] = np.ascontiguousarray(
                                np.stack([f for f in raw_f_list if f is not None], axis=0), dtype=np.float64
                            )
                        if has_s_any:
                            s2d = np.full((n_b, max_l), -1, dtype=np.int64)
                            for bi, s_b in enumerate(raw_s_list):
                                assert s_b is not None
                                kl = int(s_b.shape[0])
                                s2d[bi, max_l - kl :] = s_b
                            dense_arrays["segment_id"] = s2d
                        can_pack_dense = True

        if can_pack_dense:
            res, out_arrays = self._worker_call_with_arrays(
                "predict_artifact_batch",
                {
                    "mode": "items_dense",
                    "weights_path": weights_path,
                    "manifest": jsonable(manifest),
                    "spec": jsonable(dict(item_specs[0])) if item_specs[0] else None,
                    **({"history_columns": item_hcols_list[0]} if item_hcols_list[0] else {}),
                    **({"future_columns": item_fcols_list[0]} if item_fcols_list[0] else {}),
                    **({"mask_future_columns": item_mfcols_list[0]} if item_mfcols_list[0] else {}),
                    **({"control_mask": item_cmask_list[0]} if item_cmask_list[0] else {}),
                },
                dense_arrays,
                expect_out_arrays=True,
                device=eff_device,
                timeout=timeout,
                cancel=cancel,
            )
        else:
            res, out_arrays = self._worker_call_with_arrays(
                "predict_artifact_batch",
                {
                    "mode": "items",
                    "weights_path": weights_path,
                    "manifest": jsonable(manifest),
                    "spec": jsonable(dict(spec)) if spec else None,
                    "items": items_meta,
                    **({"mask_future_columns": top_mask_fcols} if top_mask_fcols else {}),
                    **({"control_mask": top_ctrl_mask} if top_ctrl_mask else {}),
                },
                batch_arrays,
                expect_out_arrays=True,
                device=eff_device,
                timeout=timeout,
                cancel=cancel,
            )
        dev_used = (
            _extract_device_used(res)
            or _extract_device_used(manifest)
            or _normalize_device_label(eff_device)
        )
        _record_meta_device(meta_out, dev_used)
        is_fc = res.get("output_kind") == "forecasts"
        tr_targets = res.get("targets")
        tr_horizons = res.get("horizons")
        outputs = []
        for idx in range(len(item_list)):
            arr_i = out_arrays[f"pred_{idx}"]
            if is_fc:
                outputs.append(
                    _forecasts_matrix_to_dict(
                        arr_i,
                        item_specs[idx] or res,
                        trained_targets=tr_targets,
                        trained_horizons=tr_horizons,
                    )
                )
            else:
                outputs.append(arr_i)
        with self._artifact_batch_lock:
            self._artifact_batch_lru[batch_key] = (
                self._clone_batch_outputs(outputs),
                {"device": dev_used, "device_used": dev_used} if dev_used else {},
            )
            self._artifact_batch_lru.move_to_end(batch_key)
            while len(self._artifact_batch_lru) > _ARTIFACT_BATCH_LRU_MAX:
                self._artifact_batch_lru.popitem(last=False)
        return outputs, False

    @staticmethod
    def _artifact_stage_max_tail(
        manifest: Mapping[str, Any],
        spec: Mapping[str, Any] | None,
        total_rows: int,
    ) -> int:
        m_cfg = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
        m_fs = manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
        s_steps = int((spec or {}).get("season_steps") or 1)
        h_list = [int(h) for h in ((spec or {}).get("horizons") or (1,))]
        raw_ctx = m_fs.get("context_length", m_cfg.get("context_length"))
        ctx_hint = int(raw_ctx) if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0 else 0
        lb_hint = max(int(m_cfg.get("lookback") or m_fs.get("lookback") or 24), ctx_hint)
        min_tail = max(lb_hint + 32, s_steps * 3 + (max(h_list) if h_list else 1) + 16, 128)
        if total_rows <= 512:
            return max(2, int(total_rows))
        return min(int(total_rows), max(min_tail, 256))

    @staticmethod
    def _artifact_stage_required_lookback(
        manifest: Mapping[str, Any],
        spec: Mapping[str, Any] | None,
    ) -> int:
        """Minimum verified causal suffix length needed to match exact artifact featurization."""

        m_kind = str(manifest.get("kind") or "").strip().lower()
        m_trainer = str(manifest.get("trainer") or "").strip().lower()
        m_cfg = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
        m_fs = manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
        is_seq = m_kind.startswith("sequence") or (m_trainer in _sequence_features.BUILTIN_SEQUENCE_TRAINERS)
        s_steps = int((spec or {}).get("season_steps") or 1)
        h_list = [int(h) for h in ((spec or {}).get("horizons") or (1,))]
        max_h = max(h_list) if h_list else 1
        if is_seq:
            lb_hint = max(1, int(m_cfg.get("lookback") or m_fs.get("lookback") or 24))
            has_seas = bool(m_fs.get("has_seasonal_features") or m_cfg.get("use_seasonal"))
            return max(2, lb_hint + (s_steps if (has_seas and s_steps > 1) else 0))
        lags = _tabular_features.dynamic_lag_offsets(s_steps if s_steps > 1 else 0, max_h)
        return max(lags[-1], s_steps if s_steps > 1 else 0, max_h, 8) + 1

    @staticmethod
    def _tabular_trailing_nan_gap(
        hist_2d: np.ndarray,
        col_names: Sequence[str],
        spec: Mapping[str, Any] | None,
        *,
        seg_arr: np.ndarray | None = None,
        cap: int = 256,
    ) -> int:
        """Maximum trailing non-finite gap on target columns (respecting active segment_id) up to ``cap``."""

        n_rows = int(hist_2d.shape[0]) if hist_2d.ndim == 2 else 0
        if n_rows <= 0 or hist_2d.shape[1] <= 0 or cap <= 0:
            return 0
        col_idx = {str(c): i for i, c in enumerate(col_names)}
        targets = [str(t) for t in ((spec or {}).get("targets") or ())]
        target_cols = [col_idx[t] for t in targets if t in col_idx and col_idx[t] < hist_2d.shape[1]]
        if not target_cols:
            target_cols = list(range(hist_2d.shape[1]))
        use_seg = seg_arr is not None and int(seg_arr.shape[0]) == n_rows
        cur_seg = int(seg_arr[-1]) if use_seg else 0
        lim = min(n_rows, int(cap))
        max_gap = 0
        for ci in target_cols:
            gap = 0
            idx = n_rows - 1
            hit_finite = False
            while idx >= 0 and gap < lim:
                if use_seg and int(seg_arr[idx]) != cur_seg:
                    break
                if np.isfinite(hist_2d[idx, ci]):
                    hit_finite = True
                    break
                gap += 1
                idx -= 1
            if hit_finite:
                if gap > max_gap:
                    max_gap = gap
            elif gap > max_gap:
                max_gap = gap
        return max_gap

    @staticmethod
    def _artifact_needs_exact_tail_len(manifest: Mapping[str, Any]) -> bool:
        """Return True when serve-time normalization depends on the full submitted tail length."""

        m_kind = str(manifest.get("kind") or "").strip().lower()
        m_trainer = str(manifest.get("trainer") or "").strip().lower()
        m_cfg = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
        m_fs = manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
        is_seq = m_kind.startswith("sequence") or (m_trainer in _sequence_features.BUILTIN_SEQUENCE_TRAINERS)
        if is_seq:
            return bool(m_cfg.get("per_series_standardized", False))
        # Legacy tabular manifests without saved role exog stats compute stats over submitted hist_2d.
        if bool(m_fs.get("role_semantic_exog", False)):
            has_saved = bool(m_fs.get("exog_col_stats") or m_fs.get("exog_col_stats_by_task"))
            if not has_saved:
                return True
        return False

    def _record_stage_dense_miss(self, reason: str) -> None:
        key = str(reason or "unknown").strip() or "unknown"
        with self._stage_dense_stats_lock:
            self._stage_dense_misses[key] = self._stage_dense_misses.get(key, 0) + 1

    def stage_dense_diagnostics(self) -> dict[str, Any]:
        """Return counters for ``stage_dense`` hits, probe hits, and explicit fallback miss reasons."""

        with self._stage_dense_stats_lock:
            misses = dict(self._stage_dense_misses)
            return {
                "hits": int(self._stage_dense_hits),
                "probe_hits": int(self._stage_dense_probe_hits),
                "misses_total": int(sum(misses.values())),
                "miss_reasons": misses,
            }

    def warmup_artifact_stage(
        self,
        digest: str,
        *,
        stage: str,
        columns: Sequence[str],
        fit_values: np.ndarray,
        stage_values: np.ndarray,
        spec: Mapping[str, Any],
        stage_future: np.ndarray | None = None,
        future_columns: Sequence[str] = (),
        fit_segment_id: np.ndarray | None = None,
        stage_segment_id: np.ndarray | None = None,
        fit_time: np.ndarray | None = None,
        stage_time: np.ndarray | None = None,
        mask_future_columns: Sequence[str] | None = None,
        control_mask: Mapping[str, Sequence[str]] | None = None,
        probe_positions: Sequence[int] | np.ndarray | None = None,
        max_tail_override: int | None = None,
        history_key: str = "history_tail",
        device: str | None = None,
        cache: ModelCache | None = None,
        artifacts: ArtifactStore | None = None,
        require_prefix_stage: bool = False,
        allowed_tasks: Sequence[str] | None = None,
        forbidden_tasks: Sequence[str] | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Strictly causal dense/probe stage warmup for built-in and ``sandbox_py`` artifacts.

        Computes ALL ``0..len(stage_values)-1`` origins (or explicit non-sealed ``probe_positions``)
        in O(1) batched worker RPCs (never inspecting ``stream.ask`` on sealed stages) and caches
        the resulting ``(N_origins, T, H)`` tensor in a bounded LRU. ``sandbox_py`` artifacts always
        execute inside confined ``_SandboxedInferenceWorker`` subprocesses with strict per-origin
        causal slicing.
        """

        if probe_positions is not None and str(stage) in SEALED_STAGES:
            raise PermissionError(f"warmup_artifact_stage probe_positions cannot run on sealed stage {stage!r}")

        eff_cache = cache if cache is not None else self.cache
        eff_artifacts = artifacts if artifacts is not None else self.artifacts
        eff_device = str(device or self.device).strip().lower()
        eff_mask_fcols = list(_canonical_mask_future_columns(mask_future_columns))
        eff_ctrl_mask = _canonical_control_mask(control_mask)
        eff_history_key = str(history_key or "history_tail")
        info = eff_artifacts.verify(
            digest,
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            require_prefix_stage=require_prefix_stage,
        )
        manifest = info["manifest"]
        weights_path = info["weights_path"]
        is_sandbox_py = bool(
            manifest.get("model_def_file")
            or str(manifest.get("inference_track") or "").strip().lower() == "sandbox_py"
        )
        if is_sandbox_py and (not manifest.get("model_def_file") or not info.get("model_def_path")):
            raise ArtifactError(f"artifact {info['digest']}: sandbox_py stage warmup requires verified model_def.py")

        fit_arr = np.asarray(fit_values, dtype=np.float64)
        stg_arr = np.asarray(stage_values, dtype=np.float64)
        if fit_arr.ndim == 1:
            fit_arr = fit_arr[:, None]
        if stg_arr.ndim == 1:
            stg_arr = stg_arr[:, None]
        n_fit = int(fit_arr.shape[0])
        n_stage = int(stg_arr.shape[0])
        col_list = [str(c) for c in columns]
        fut_cols = [str(c) for c in future_columns]
        full_hist = np.vstack([fit_arr, stg_arr]) if n_fit > 0 else stg_arr
        full_seg = _combine_fit_stage_segments(n_fit, n_stage, fit_segment_id, stage_segment_id)
        full_time: np.ndarray | None = None
        if stage_time is not None:
            st_t = np.asarray(stage_time, dtype=np.int64).reshape(-1)
            if n_fit == 0 and st_t.shape[0] == n_stage:
                full_time = st_t
            elif fit_time is not None:
                ft_t = np.asarray(fit_time, dtype=np.int64).reshape(-1)
                if ft_t.shape[0] == n_fit and st_t.shape[0] == n_stage:
                    full_time = np.concatenate([ft_t, st_t])
        default_max_tail = self._artifact_stage_max_tail(manifest, spec, int(full_hist.shape[0]))
        if max_tail_override is not None and int(max_tail_override) >= 2:
            max_tail = min(int(full_hist.shape[0]), int(max_tail_override))
        else:
            max_tail = default_max_tail

        stage_fut_arr: np.ndarray | None = None
        if stage_future is not None:
            raw_fut = np.asarray(stage_future, dtype=np.float64)
            if raw_fut.ndim == 2:
                raw_fut = raw_fut[:, :, None]
            if raw_fut.ndim == 3 and raw_fut.shape[0] == n_stage and raw_fut.shape[1] > 0 and raw_fut.shape[2] > 0:
                stage_fut_arr = raw_fut

        is_probe = probe_positions is not None
        if is_probe:
            pos_arr = np.unique(np.asarray(probe_positions, dtype=np.int64).reshape(-1))
            pos_arr = pos_arr[(pos_arr >= 0) & (pos_arr < n_stage)]
        else:
            pos_arr = np.arange(n_stage, dtype=np.int64)

        manifest_fschema = (
            manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
        )
        manifest_cfg = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
        is_sb_control_blind = bool(
            is_sandbox_py
            and (
                manifest_fschema.get("control_blind")
                or manifest_cfg.get("control_blind")
                or manifest.get("control_blind")
            )
        )
        spec_canonical = _normalize_spec_for_cache(spec)
        base_meta: dict[str, Any] = {
            "op": "warmup_artifact_stage",
            "digest": info["digest"],
            "weights_sha256": manifest["weights_sha256"],
            "device": eff_device,
            "stage": str(stage),
            "columns": col_list,
            "future_columns": fut_cols,
            "spec_digest": canonical_hash("spec", spec_canonical) if spec_canonical is not None else "",
            "max_tail": max_tail,
            **(
                {
                    "history_key": eff_history_key,
                    "model_def_sha256": str(manifest.get("model_def_sha256") or ""),
                    **({"control_blind": True} if is_sb_control_blind else {}),
                }
                if is_sandbox_py
                else {}
            ),
            **({"mask_future_columns": eff_mask_fcols} if eff_mask_fcols else {}),
            **({"control_mask": eff_ctrl_mask} if eff_ctrl_mask else {}),
        }
        dense_arrays: dict[str, np.ndarray] = {"fit_values": fit_arr, "stage_values": stg_arr}
        if stage_fut_arr is not None:
            dense_arrays["stage_future"] = stage_fut_arr
        if full_seg is not None:
            dense_arrays["segment_id"] = full_seg
        if is_sandbox_py and full_time is not None:
            dense_arrays["time"] = full_time
        dense_stage_key = eff_cache.make_key("infer", base_meta, dense_arrays)
        dense_lru_key = (str(eff_cache.root.resolve()), dense_stage_key)

        if is_probe:
            # Fast-path reuse: if an identical full dense stage warmup is already cached (e.g., base check
            # or unperturbed probe), slice pos_arr directly with zero extra worker RPCs!
            with self._artifact_stage_warmup_lock:
                cached_dense = self._artifact_stage_warmup_lru.get(dense_lru_key)
                if cached_dense is not None:
                    self._artifact_stage_warmup_lru.move_to_end(dense_lru_key)
            if cached_dense is not None:
                sliced_fc = np.ascontiguousarray(cached_dense["forecasts"][pos_arr], dtype=np.float64)
                return {
                    **cached_dense,
                    "forecasts": sliced_fc,
                    "positions": pos_arr,
                    "cache_hit": True,
                    "stage_key": dense_stage_key,
                    "is_probe": True,
                }
            probe_meta = {**base_meta, "op": "warmup_artifact_probe", "probe_positions": pos_arr.tolist()}
            probe_arrays: dict[str, np.ndarray] = {
                "fit_values": fit_arr,
                "stage_values": stg_arr,
                "probe_positions": pos_arr,
            }
            if stage_fut_arr is not None and pos_arr.size > 0:
                probe_arrays["stage_future_probe"] = np.ascontiguousarray(stage_fut_arr[pos_arr], dtype=np.float64)
            if full_seg is not None:
                probe_arrays["segment_id"] = full_seg
            if is_sandbox_py and full_time is not None:
                probe_arrays["time"] = full_time
            stage_key = eff_cache.make_key("infer", probe_meta, probe_arrays)
        else:
            stage_key = dense_stage_key
        lru_key = (str(eff_cache.root.resolve()), stage_key)

        with self._artifact_stage_warmup_lock:
            cached_entry = self._artifact_stage_warmup_lru.get(lru_key)
            if cached_entry is not None:
                self._artifact_stage_warmup_lru.move_to_end(lru_key)
                return {**cached_entry, "cache_hit": True, "stage_key": stage_key, "is_probe": is_probe}

        eff_timeout = max(1.0, float(timeout))
        deadline = time.monotonic() + eff_timeout
        with self._warmup_key_lock(("artifact_stage", stage_key), cancel=cancel, deadline=deadline):
            with self._artifact_stage_warmup_lock:
                cached_entry = self._artifact_stage_warmup_lru.get(lru_key)
                if cached_entry is not None:
                    self._artifact_stage_warmup_lru.move_to_end(lru_key)
                    return {**cached_entry, "cache_hit": True, "stage_key": stage_key, "is_probe": is_probe}

            n_eval = int(pos_arr.size)
            chunks: list[np.ndarray] = []
            out_targets: list[str] = list(spec.get("targets") or ())
            out_horizons: list[int] = [int(h) for h in (spec.get("horizons") or (1,))]
            dev_used = ""
            used_predict_batch = False
            chunk_size = _STAGE_ARTIFACT_CHUNK_ORIGINS
            if is_sandbox_py:
                # Mirror single-origin predict_artifact() column alignment, control_blind, mask_future_columns,
                # control_mask, and time/values/history_len/context_length parity bit-for-bit.
                sb_full_hist = full_hist
                aligned_col_list = list(col_list)
                spec_col_names = _extract_spec_column_names(spec)
                if (
                    col_list
                    and spec_col_names
                    and len(col_list) == len(spec_col_names)
                    and len(set(col_list)) == len(col_list)
                    and set(col_list) == set(spec_col_names)
                ):
                    if col_list != spec_col_names and sb_full_hist.ndim == 2 and sb_full_hist.shape[1] == len(col_list):
                        sb_full_hist = _align_columns_to_order(sb_full_hist, col_list, spec_col_names)
                    aligned_col_list = list(spec_col_names)

                sb_stage_fut_arr = (
                    self._mask_sandbox_future_array(
                        stage_fut_arr,
                        fut_cols=fut_cols,
                        spec=spec,
                        is_control_blind=is_sb_control_blind,
                        mask_future_columns=eff_mask_fcols,
                    )
                    if stage_fut_arr is not None
                    else None
                )
                sb_cm_groups = (
                    self._resolve_sandbox_control_mask_groups(
                        eff_ctrl_mask,
                        fut_cols=fut_cols,
                        spec=spec,
                    )
                    if (sb_stage_fut_arr is not None and eff_ctrl_mask)
                    else [((), False, None)]
                )
                if (
                    len(sb_cm_groups) == 1
                    and sb_stage_fut_arr is not None
                    and (sb_cm_groups[0][0] or sb_cm_groups[0][1])
                ):
                    sb_stage_fut_arr = self._mask_sandbox_future_array(
                        sb_stage_fut_arr,
                        fut_cols=fut_cols,
                        spec=spec,
                        is_control_blind=False,
                        mask_future_columns=sb_cm_groups[0][0],
                        mask_all_future=sb_cm_groups[0][1],
                    )

                sb_spec = dict(spec) if spec else {}
                if aligned_col_list:
                    sb_spec.setdefault("_history_columns", aligned_col_list)
                if fut_cols:
                    sb_spec.setdefault("_future_columns", fut_cols)
                    sb_spec.setdefault("known_future_columns", fut_cols)
                slot_cm = (
                    self._fair_gpu_slot(
                        timeout=eff_timeout,
                        cancel=cancel,
                        priority=("fast" if probe_positions is not None else "bulk"),
                    )
                    if eff_device != "cpu"
                    else _enter_slot(_cpu_model_slot, cancel=cancel, timeout=eff_timeout)
                )
                with (
                    self._borrow_sandbox_model_def_worker(
                        digest=info["digest"],
                        weights_path=Path(weights_path),
                        manifest=manifest,
                        device=eff_device,
                    ) as sb_worker,
                    slot_cm,
                ):
                    for start in range(0, n_eval, chunk_size):
                        end = min(n_eval, start + chunk_size)
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            raise TimeoutError(f"warmup_artifact_stage timed out after {eff_timeout:.1f}s")
                        sub_stage_pos = pos_arr[start:end]
                        sub_origins = (n_fit + sub_stage_pos).astype(np.int64)
                        lo_hist = max(0, int(sub_origins[0]) + 1 - max_tail)
                        hi_hist = int(sub_origins[-1]) + 1
                        hist_slice = np.ascontiguousarray(sb_full_hist[lo_hist:hi_hist], dtype=np.float64)
                        rel_origins = (sub_origins - lo_hist).astype(np.int64)
                        base_in_arrays: dict[str, np.ndarray] = {
                            "history": hist_slice,
                            "origin_indices": rel_origins,
                        }
                        if full_seg is not None:
                            base_in_arrays["segment_id"] = np.ascontiguousarray(
                                full_seg[lo_hist:hi_hist], dtype=np.int64
                            )
                        if full_time is not None:
                            base_in_arrays["time"] = np.ascontiguousarray(full_time[lo_hist:hi_hist], dtype=np.int64)
                        sub_fut_arr = (
                            np.ascontiguousarray(sb_stage_fut_arr[sub_stage_pos], dtype=np.float64)
                            if sb_stage_fut_arr is not None
                            else None
                        )
                        if len(sb_cm_groups) == 1:
                            in_arrays = dict(base_in_arrays)
                            if sub_fut_arr is not None:
                                in_arrays["future"] = sub_fut_arr
                            res, out_arrays = sb_worker.predict_stage_dense(
                                in_arrays,
                                spec=sb_spec,
                                max_tail=max_tail,
                                base_offset=lo_hist,
                                history_key=eff_history_key,
                                timeout=rem,
                                cancel=cancel,
                            )
                            chunk_fc = np.asarray(out_arrays["forecasts"], dtype=np.float64).copy()
                            if res.get("targets"):
                                out_targets = [str(t) for t in res["targets"]]
                            if res.get("horizons"):
                                out_horizons = [int(h) for h in res["horizons"]]
                            if res.get("used_predict_batch"):
                                used_predict_batch = True
                        else:
                            comb_chunk_fc: np.ndarray | None = None
                            res = {}
                            for dis_g, mall_g, t_names_g in sb_cm_groups:
                                rem_g = deadline - time.monotonic()
                                if rem_g <= 0.0:
                                    raise TimeoutError(f"warmup_artifact_stage timed out after {eff_timeout:.1f}s")
                                in_arrays_g = dict(base_in_arrays)
                                if sub_fut_arr is not None:
                                    in_arrays_g["future"] = (
                                        self._mask_sandbox_future_array(
                                            sub_fut_arr,
                                            fut_cols=fut_cols,
                                            spec=spec,
                                            is_control_blind=False,
                                            mask_future_columns=dis_g,
                                            mask_all_future=mall_g,
                                        )
                                        if (dis_g or mall_g)
                                        else sub_fut_arr
                                    )
                                res_g, out_g = sb_worker.predict_stage_dense(
                                    in_arrays_g,
                                    spec=sb_spec,
                                    max_tail=max_tail,
                                    base_offset=lo_hist,
                                    history_key=eff_history_key,
                                    timeout=rem_g,
                                    cancel=cancel,
                                )
                                res = res_g
                                sub_fc_g = np.asarray(out_g["forecasts"], dtype=np.float64)
                                if res_g.get("targets"):
                                    out_targets = [str(t) for t in res_g["targets"]]
                                if res_g.get("horizons"):
                                    out_horizons = [int(h) for h in res_g["horizons"]]
                                if res_g.get("used_predict_batch"):
                                    used_predict_batch = True
                                if comb_chunk_fc is None:
                                    comb_chunk_fc = sub_fc_g.copy()
                                t_idx_map = {t: i for i, t in enumerate(out_targets)}
                                for tn_g in (t_names_g or ()):
                                    if tn_g not in t_idx_map:
                                        raise ValueError(
                                            f"sandbox_py model_def.py omitted target {tn_g!r} required by control_mask"
                                        )
                                    ti_g = t_idx_map[tn_g]
                                    comb_chunk_fc[:, ti_g, :] = sub_fc_g[:, ti_g, :]
                            assert comb_chunk_fc is not None
                            chunk_fc = comb_chunk_fc
                            in_arrays = base_in_arrays
                        # Preserve exact postprocessing parity with single-origin predict_artifact().
                        if isinstance(spec, Mapping) and chunk_fc.size > 0 and out_targets:
                            for oi, rel_o in enumerate(rel_origins.tolist()):
                                o_end = int(rel_o) + 1
                                o_start = max(0, o_end - max_tail)
                                raw_fc = {
                                    out_targets[ti]: [float(x) for x in chunk_fc[oi, ti].tolist()]
                                    for ti in range(min(len(out_targets), chunk_fc.shape[1]))
                                }
                                post_fc = _tabular_features.apply_physical_postprocess(
                                    raw_fc,
                                    hist_slice[o_start:o_end],
                                    spec=spec,
                                    history_columns=(aligned_col_list or None),
                                    segment_id=(
                                        in_arrays["segment_id"][o_start:o_end]
                                        if "segment_id" in in_arrays
                                        else None
                                    ),
                                )
                                if isinstance(post_fc, Mapping):
                                    for ti, tname in enumerate(out_targets[: chunk_fc.shape[1]]):
                                        vals_t = post_fc.get(tname)
                                        if vals_t is not None:
                                            arr_t = np.asarray(vals_t, dtype=np.float64).reshape(-1)
                                            take = min(arr_t.size, chunk_fc.shape[2])
                                            if take > 0:
                                                chunk_fc[oi, ti, :take] = arr_t[:take]
                        chunks.append(chunk_fc)
                        dev_used = (
                            _extract_device_used(res)
                            or _normalize_device_label(getattr(sb_worker, "resolved_device", ""))
                            or _extract_device_used(manifest)
                            or _normalize_device_label(eff_device)
                            or dev_used
                        )
            else:
                for start in range(0, n_eval, chunk_size):
                    end = min(n_eval, start + chunk_size)
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise TimeoutError(f"warmup_artifact_stage timed out after {eff_timeout:.1f}s")
                    sub_stage_pos = pos_arr[start:end]
                    sub_origins = (n_fit + sub_stage_pos).astype(np.int64)
                    # Slice only the causal prefix needed for this chunk (minimizes IPC .npz bytes).
                    lo_hist = max(0, int(sub_origins[0]) + 1 - max_tail)
                    hi_hist = int(sub_origins[-1]) + 1
                    hist_slice = np.ascontiguousarray(full_hist[lo_hist:hi_hist], dtype=np.float64)
                    rel_origins = (sub_origins - lo_hist).astype(np.int64)
                    in_arrays = {
                        "history": hist_slice,
                        "origin_indices": rel_origins,
                    }
                    if full_seg is not None:
                        in_arrays["segment_id"] = np.ascontiguousarray(full_seg[lo_hist:hi_hist], dtype=np.int64)
                    if stage_fut_arr is not None:
                        in_arrays["future"] = np.ascontiguousarray(stage_fut_arr[sub_stage_pos], dtype=np.float64)
                    res, out_arrays = self._worker_call_with_arrays(
                        "predict_artifact_batch",
                        {
                            "mode": "stage_dense",
                            "weights_path": weights_path,
                            "manifest": jsonable(manifest),
                            "spec": jsonable(dict(spec)),
                            "history_columns": col_list,
                            **({"future_columns": fut_cols} if fut_cols else {}),
                            **({"mask_future_columns": eff_mask_fcols} if eff_mask_fcols else {}),
                            **({"control_mask": eff_ctrl_mask} if eff_ctrl_mask else {}),
                            "max_tail": max_tail,
                        },
                        in_arrays,
                        expect_out_arrays=True,
                        device=eff_device,
                        timeout=rem,
                        cancel=cancel,
                    )
                    chunks.append(np.asarray(out_arrays["forecasts"], dtype=np.float64))
                    if res.get("targets"):
                        out_targets = [str(t) for t in res["targets"]]
                    if res.get("horizons"):
                        out_horizons = [int(h) for h in res["horizons"]]
                    dev_used = (
                        _extract_device_used(res)
                        or _extract_device_used(manifest)
                        or _normalize_device_label(eff_device)
                        or dev_used
                    )

            dense_fc = (
                np.concatenate(chunks, axis=0)
                if chunks
                else np.zeros((0, len(out_targets), len(out_horizons)), dtype=np.float64)
            )
            entry: dict[str, Any] = {
                "forecasts": dense_fc,
                "positions": pos_arr,
                "targets": out_targets,
                "horizons": out_horizons,
                "max_tail": max_tail,
                **({"used_predict_batch": used_predict_batch} if is_sandbox_py else {}),
                **({"device": dev_used, "device_used": dev_used} if dev_used else {}),
            }
            with self._artifact_stage_warmup_lock:
                self._artifact_stage_warmup_lru[lru_key] = entry
                self._artifact_stage_warmup_lru.move_to_end(lru_key)
                while len(self._artifact_stage_warmup_lru) > _STAGE_ARTIFACT_LRU_MAX:
                    self._artifact_stage_warmup_lru.popitem(last=False)
            return {**entry, "cache_hit": False, "stage_key": stage_key, "is_probe": is_probe}

    def load_artifact_tensors(
        self,
        digest: str,
        *,
        filename: str | None = None,
        artifacts: ArtifactStore | None = None,
        require_prefix_stage: bool = False,
        allowed_tasks: Sequence[str] | None = None,
        forbidden_tasks: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        eff_artifacts = artifacts if artifacts is not None else self.artifacts
        return eff_artifacts.load_tensors(
            digest,
            filename=filename,
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            require_prefix_stage=require_prefix_stage,
        )

    def _list_available_payload(
        self,
        context: ModelToolsContext | None,
        art_store: ArtifactStore,
        *,
        include_unsafe: bool = False,
    ) -> dict[str, Any]:
        if context is not None:
            raw_allowed = list(context.allowed_models)
            allowed = [
                m
                for m in raw_allowed
                if (m not in ALL_MODEL_TOOLS or ALL_MODEL_TOOLS[m].supported) and context.is_model_allowed(m)
            ]
        else:
            allowed = [m for m in sorted(ALL_MODEL_TOOLS) if ALL_MODEL_TOOLS[m].supported]
        trainers = [
            m for m in allowed if m in ALL_MODEL_TOOLS and ALL_MODEL_TOOLS[m].category == "trainer"
        ]
        return {
            "allowed_models": allowed,
            "pretrained": [
                m for m in allowed if m in ALL_MODEL_TOOLS and ALL_MODEL_TOOLS[m].category == "pretrained"
            ],
            "trainers": trainers,
            "trainer_speed_tiers": {
                m: ALL_MODEL_TOOLS[m].speed_tier for m in trainers if ALL_MODEL_TOOLS[m].speed_tier
            },
            "artifacts": self._list_compliant_artifacts(art_store, context, include_unsafe=include_unsafe),
        }

    def _list_acquired_payload(self) -> dict[str, Any]:
        from .acquire import AcquiredResourceRegistry, _resolve_verified_model_dir

        safe_root = _sandbox._safe_acquired_models_dir(must_exist=False)
        if safe_root is None:
            return {
                "acquired_models_dir": "",
                "models": [],
                "packages": [],
            }
        reg = AcquiredResourceRegistry(safe_root)
        resolved_root = safe_root.resolve()
        models_out: list[dict[str, Any]] = []
        for raw_entry in reg.list_models():
            entry = dict(raw_entry)
            vdir = _resolve_verified_model_dir(safe_root, entry)
            if vdir is not None:
                with contextlib.suppress(ValueError):
                    entry["rel_path"] = vdir.relative_to(resolved_root).as_posix()
                    entry["local_path"] = str(vdir)
            models_out.append(entry)
        return {
            "acquired_models_dir": str(safe_root),
            "models": models_out,
            "packages": reg.list_packages(),
        }

    def _resolve_rpc_context(
        self, context: ModelToolsContext | None
    ) -> tuple[str | None, ModelCache | None, ArtifactStore | None, ArtifactStore]:
        eff_device = context.config.model_device if context is not None else None
        eff_cache = (
            context.cache
            if (context is not None and isinstance(getattr(context, "cache", None), ModelCache))
            else None
        )
        eff_artifacts = (
            context.artifacts
            if (context is not None and isinstance(getattr(context, "artifacts", None), ArtifactStore))
            else None
        )
        return eff_device, eff_cache, eff_artifacts, (eff_artifacts if eff_artifacts is not None else self.artifacts)

    def _dispatch_shared_rpc_method(
        self,
        method: str,
        payload: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray],
        *,
        session_id: str,
        context: ModelToolsContext | None,
        default_spec: Mapping[str, Any] | None,
        timeout: float | None,
        cancel: threading.Event | None,
        check_allowed: Callable[[str, str | None], None],
        meta_out: dict[str, Any] | None = None,
        enforce_train_budget: bool = False,
    ) -> tuple[str, Any, bool | None] | None:
        """Execute RPC methods shared identically between judge reverse-RPC and agent HTTP RPC.

        Returns ``(kind, value, cache_hit)`` where ``kind`` is one of
        ``'json' | 'pred_array' | 'pred_batch' | 'artifact_out' | 'tensors'``, or ``None`` if unhandled.
        """

        eff_device, eff_cache, eff_artifacts, art_store = self._resolve_rpc_context(context)
        to_kw: dict[str, Any] = {"timeout": timeout} if timeout is not None else {}
        meta_kw: dict[str, Any] = {"meta_out": meta_out} if meta_out is not None else {}
        eff_spec = payload.get("spec") or default_spec

        if method == "list_available":
            return (
                "json",
                self._list_available_payload(
                    context,
                    art_store,
                    include_unsafe=bool(payload.get("include_unsafe", False)),
                ),
                None,
            )

        if method == "list_acquired":
            return "json", self._list_acquired_payload(), None

        if method == "fit_tabular":
            model_id = str(payload["model_id"])
            check_allowed(model_id, None)
            handle, hit = self.fit_tabular(
                model_id,
                arrays["X_train"],
                arrays["y_train"],
                action_monotonicity=payload.get("action_monotonicity"),
                session_id=session_id,
                config=payload.get("config") or {},
                seed=int(payload.get("seed", 0)),
                device=eff_device,
                cache=eff_cache,
                cancel=cancel,
                **to_kw,
                **meta_kw,
            )
            return "json", {"handle": handle}, hit

        if method == "predict_tabular":
            pred, hit = self.predict_tabular(
                str(payload["handle"]),
                arrays["X_test"],
                session_id=session_id,
                cache=eff_cache,
                cancel=cancel,
                **to_kw,
                **meta_kw,
            )
            return "pred_array", pred, hit

        if method == "predict_tabular_batch":
            reqs = _extract_tabular_batch_requests(payload, arrays)
            preds, hit = self.predict_tabular_batch(
                reqs,
                session_id=session_id,
                cache=eff_cache,
                cancel=cancel,
                **to_kw,
                **meta_kw,
            )
            return "pred_batch", preds, hit

        if method == "fit_sequence":
            trainer_id = str(payload["trainer_id"])
            check_allowed(trainer_id, "trainer")
            handle, hit = self.fit_sequence(
                trainer_id,
                arrays["history"],
                eff_spec or {},
                future=arrays.get("future"),
                future_columns=payload.get("future_columns"),
                columns=payload.get("history_columns"),
                segment_id=arrays.get("segment_id"),
                action_monotonicity=payload.get("action_monotonicity"),
                two_stage_orthogonal=(
                    bool(payload["two_stage_orthogonal"]) if "two_stage_orthogonal" in payload else None
                ),
                control_blind=(
                    bool(payload["control_blind"]) if "control_blind" in payload else None
                ),
                session_id=session_id,
                config=payload.get("config") or {},
                seed=int(payload.get("seed", 0)),
                device=eff_device,
                cache=eff_cache,
                cancel=cancel,
                **to_kw,
                **meta_kw,
            )
            return "json", {"handle": handle}, hit

        if method == "predict_sequence":
            fc, hit = self.predict_sequence(
                str(payload["handle"]),
                arrays["history_tail"],
                eff_spec,
                columns=payload.get("history_columns"),
                future=arrays.get("future"),
                future_columns=payload.get("future_columns"),
                segment_id=arrays.get("segment_id"),
                session_id=session_id,
                cache=eff_cache,
                cancel=cancel,
                **to_kw,
                **meta_kw,
            )
            return "json", {"forecasts": _json_safe_forecasts(fc)}, hit

        if method == "fit_custom_model":
            if context is not None and (not context.enabled or not context.config.model_training_enabled):
                raise PermissionError("custom model training is disabled in this run configuration")
            req_timeout = float(payload.get("timeout", 180.0))
            if not math.isfinite(req_timeout) or req_timeout <= 0.0:
                req_timeout = 180.0
            eff_custom_to = min(req_timeout, float(timeout)) if timeout is not None else req_timeout
            if enforce_train_budget:
                eff_custom_to = min(eff_custom_to, MAX_HTTP_CUSTOM_FIT_TIMEOUT)
            if context is not None:
                cfg_cap = float(getattr(context.config, "model_train_seconds", MAX_HTTP_CUSTOM_FIT_TIMEOUT))
                if math.isfinite(cfg_cap) and cfg_cap > 0.0:
                    eff_custom_to = min(eff_custom_to, cfg_cap)
            budget_consumed = False
            if enforce_train_budget and context is not None:
                try:
                    context.consume_train_budget(1)
                    budget_consumed = True
                except ValueError as exc:
                    raise PermissionError(str(exc)) from None
            try:
                handle, hit = self.fit_custom_model(
                    str(payload["script_source"]),
                    arrays["history"],
                    eff_spec or {},
                    future=arrays.get("future"),
                    columns=payload.get("history_columns"),
                    future_columns=payload.get("future_columns"),
                    segment_id=arrays.get("segment_id"),
                    session_id=session_id,
                    config=payload.get("config") or {},
                    device=eff_device,
                    cache=eff_cache,
                    timeout=max(1.0, eff_custom_to),
                    cancel=cancel,
                    **meta_kw,
                )
            except BaseException:
                if budget_consumed and context is not None:
                    with contextlib.suppress(Exception):
                        context.refund_train_budget(1)
                raise
            return "json", {"handle": handle}, hit

        if method == "predict_custom_model":
            out, hit = self.predict_custom_model(
                str(payload["handle"]),
                arrays["history"],
                eff_spec,
                future=arrays.get("future"),
                columns=payload.get("history_columns"),
                future_columns=payload.get("future_columns"),
                segment_id=arrays.get("segment_id"),
                session_id=session_id,
                cache=eff_cache,
                cancel=cancel,
                **to_kw,
                **meta_kw,
            )
            return "artifact_out", out, hit

        if method == "predict_artifact":
            req_prefix, allowed_tasks, forbidden_tasks = self._artifact_policy(context)
            out, hit = self.predict_artifact(
                str(payload["digest"]),
                arrays,
                spec=eff_spec,
                columns=payload.get("history_columns"),
                future_columns=payload.get("future_columns"),
                mask_future_columns=payload.get("mask_future_columns"),
                control_mask=payload.get("control_mask"),
                device=eff_device,
                cache=eff_cache,
                artifacts=eff_artifacts,
                require_prefix_stage=req_prefix,
                allowed_tasks=allowed_tasks,
                forbidden_tasks=forbidden_tasks,
                cancel=cancel,
                **to_kw,
                **meta_kw,
            )
            return "artifact_out", out, hit

        if method == "predict_artifact_batch":
            req_prefix, allowed_tasks, forbidden_tasks = self._artifact_policy(context)
            batch_mode = str(payload.get("mode") or "items").strip().lower()
            if batch_mode == "prefix_oof":
                if "history" not in arrays or "origin_indices" not in arrays:
                    raise ValueError("predict_artifact_batch mode='prefix_oof' requires 'history' and 'origin_indices'")
                t_coords = arrays.get("time")
                if t_coords is None:
                    t_coords = arrays.get("_ecogym_inferred_time")
                outs, hit = self.predict_artifact_prefix_oof(
                    str(payload["digest"]),
                    arrays["history"],
                    arrays["origin_indices"],
                    future=arrays.get("future", arrays.get("future_covariates")),
                    segment_id=arrays.get("segment_id"),
                    time_coords=t_coords,
                    spec=eff_spec,
                    columns=payload.get("history_columns"),
                    future_columns=payload.get("future_columns"),
                    mask_future_columns=payload.get("mask_future_columns"),
                    control_mask=payload.get("control_mask"),
                    device=eff_device,
                    cache=eff_cache,
                    artifacts=eff_artifacts,
                    require_prefix_stage=req_prefix,
                    allowed_tasks=allowed_tasks,
                    forbidden_tasks=forbidden_tasks,
                    cancel=cancel,
                    **to_kw,
                    **meta_kw,
                )
                return "artifact_batch", outs, hit
            raw_items = payload.get("items")
            if not isinstance(raw_items, list):
                raise ValueError("predict_artifact_batch payload requires an 'items' list")
            parsed_items: list[dict[str, Any]] = []
            for idx, im in enumerate(raw_items):
                if not isinstance(im, Mapping):
                    raise ValueError(f"predict_artifact_batch item {idx} must be a mapping")
                pfx = f"b{idx}__"
                sub_arrs: dict[str, np.ndarray] = {}
                for sk in (im.get("keys") or ()):
                    full_k = f"{pfx}{sk}"
                    if full_k in arrays:
                        sub_arrs[str(sk)] = arrays[full_k]
                item_entry: dict[str, Any] = {
                    "arrays": sub_arrs,
                    "spec": im.get("spec") if im.get("spec") is not None else eff_spec,
                    "history_columns": im.get("history_columns"),
                    "future_columns": im.get("future_columns"),
                }
                if im.get("mask_future_columns") is not None:
                    item_entry["mask_future_columns"] = im["mask_future_columns"]
                if im.get("control_mask") is not None:
                    item_entry["control_mask"] = im["control_mask"]
                parsed_items.append(item_entry)
            outs, hit = self.predict_artifact_batch(
                str(payload["digest"]),
                parsed_items,
                spec=eff_spec,
                mask_future_columns=payload.get("mask_future_columns"),
                control_mask=payload.get("control_mask"),
                device=eff_device,
                cache=eff_cache,
                artifacts=eff_artifacts,
                require_prefix_stage=req_prefix,
                allowed_tasks=allowed_tasks,
                forbidden_tasks=forbidden_tasks,
                cancel=cancel,
                **to_kw,
                **meta_kw,
            )
            return "artifact_batch", outs, hit

        if method == "load_artifact_tensors":
            req_prefix, allowed_tasks, forbidden_tasks = self._artifact_policy(context)
            tensors = self.load_artifact_tensors(
                str(payload["digest"]),
                filename=(str(payload["filename"]) if payload.get("filename") else None),
                artifacts=eff_artifacts,
                require_prefix_stage=req_prefix,
                allowed_tasks=allowed_tasks,
                forbidden_tasks=forbidden_tasks,
            )
            return "tensors", tensors, True

        return None

    @staticmethod
    def _build_tsfm_stage_dense_cache_bundle(
        *,
        warmed: Mapping[str, Any],
        stage_positions: np.ndarray,
        n_fit: int,
        hist_view: np.ndarray,
        stage_future_for_fp: np.ndarray | None,
        full_seg: np.ndarray | None,
        req_spec: Mapping[str, Any],
        warmup_spec: Mapping[str, Any],
        context_length: int,
        has_future: bool,
        ipc_path: Path,
        known_keys: set[str],
        cache_key_variant: str = "",
    ) -> dict[str, Any] | None:
        """Build a compact collision-free bulk TSFM origin lookup bundle for sandbox local caching."""

        dense_fc = np.asarray(warmed["forecasts"], dtype=np.float64)
        n_orig = int(stage_positions.size)
        if n_orig <= 1 or dense_fc.shape[0] != n_orig:
            return None
        sel_fc, out_targets, out_horizons = _select_dense_forecast_tensor(
            dense_fc,
            req_spec,
            trained_targets=list(warmup_spec.get("targets") or []),
            trained_horizons=[int(h) for h in (warmup_spec.get("horizons") or [1])],
        )
        if int(sel_fc.nbytes) > _TSFM_STAGE_CACHE_MAX_BYTES:
            return None
        base_cache_key = str(warmed.get("stage_key") or "")
        if base_cache_key and cache_key_variant:
            base_cache_key = f"{base_cache_key}#{cache_key_variant}"
        if base_cache_key and base_cache_key in known_keys:
            return None
        eff_ctx = max(1, int(context_length))
        fp_map: dict[bytes, np.ndarray] = {}
        ambiguous: set[bytes] = set()
        for idx_i, raw_p in enumerate(stage_positions.tolist()):
            p = int(raw_p)
            avail_i = n_fit + p + 1
            if avail_i <= 0 or avail_i > hist_view.shape[0]:
                continue
            use_len = min(avail_i, eff_ctx)
            h_sl = hist_view[avail_i - use_len : avail_i]
            f_sl = (
                stage_future_for_fp[p]
                if (stage_future_for_fp is not None and 0 <= p < stage_future_for_fp.shape[0])
                else None
            )
            s_sl = full_seg[avail_i - use_len : avail_i] if full_seg is not None else None
            fp = _tsfm_origin_fingerprint(h_sl, f_sl, s_sl)
            if fp in ambiguous:
                continue
            prev = fp_map.get(fp)
            if prev is None:
                fp_map[fp] = sel_fc[idx_i]
            elif not np.allclose(prev, sel_fc[idx_i], atol=1e-12, rtol=1e-12, equal_nan=True):
                fp_map.pop(fp, None)
                ambiguous.add(fp)
        if not fp_map:
            return None
        fps_list = list(fp_map.keys())
        fps_arr = np.frombuffer(b"".join(fps_list), dtype=np.uint8).reshape(len(fps_list), 16).copy()
        fc_arr = np.ascontiguousarray(np.stack([fp_map[k] for k in fps_list], axis=0), dtype=np.float64)
        cache_key = base_cache_key or hashlib.sha256(fps_arr.tobytes()).hexdigest()[:24]
        if not base_cache_key and cache_key_variant:
            cache_key = f"{cache_key}#{cache_key_variant}"
        if cache_key in known_keys:
            return None
        ipc_path.mkdir(parents=True, exist_ok=True)
        scache_fname = f"tscache_{uuid.uuid4().hex[:12]}.npz"
        _save_npz_safe(ipc_path / scache_fname, {"tsfm_stage_fps": fps_arr, "tsfm_stage_forecasts": fc_arr})
        return {
            "cache_key": cache_key,
            "ipc_file": scache_fname,
            "context_length": eff_ctx,
            "count": len(fps_list),
            "targets": list(out_targets),
            "horizons": [int(h) for h in out_horizons],
            "has_future": bool(has_future),
            "has_segment_id": bool(full_seg is not None),
        }

    @staticmethod
    def _build_stage_dense_cache_bundle(
        *,
        warmed: Mapping[str, Any],
        stage_positions: np.ndarray,
        n_fit: int,
        full_hist: np.ndarray,
        use_stage_fut: np.ndarray | None,
        full_seg: np.ndarray | None,
        req_spec: Mapping[str, Any],
        fp_len: int,
        history_columns: Sequence[str],
        future_columns: Sequence[str],
        mask_future_columns: Sequence[str],
        control_mask: Mapping[str, Sequence[str]],
        ipc_path: Path,
        full_time: np.ndarray | None = None,
        exact_tail: bool = False,
        cache_key_override: str | None = None,
        chunk_range: tuple[int, int] | None = None,
    ) -> dict[str, Any] | None:
        """Build a compact collision-free bulk origin lookup table for sandbox in-process caching."""

        dense_fc = np.asarray(warmed["forecasts"], dtype=np.float64)
        n_orig = int(stage_positions.size)
        if n_orig <= 1 or dense_fc.shape[0] != n_orig:
            return None
        sel_fc, out_targets, out_horizons = _select_dense_forecast_tensor(
            dense_fc,
            req_spec,
            trained_targets=warmed.get("targets"),
            trained_horizons=warmed.get("horizons"),
        )
        fp_map: dict[bytes, np.ndarray] = {}
        ambiguous: set[bytes] = set()
        eff_fp_len = max(1, int(fp_len))
        for idx_i, raw_p in enumerate(stage_positions.tolist()):
            p = int(raw_p)
            avail_i = n_fit + p + 1
            use_len = min(avail_i, eff_fp_len)
            h_sl = full_hist[avail_i - use_len : avail_i]
            f_sl = use_stage_fut[p] if use_stage_fut is not None else None
            s_sl = full_seg[avail_i - use_len : avail_i] if full_seg is not None else None
            t_sl = full_time[avail_i - use_len : avail_i] if full_time is not None else None
            fp = _origin_fingerprint(h_sl, f_sl, s_sl, t_sl)
            if fp in ambiguous:
                continue
            prev = fp_map.get(fp)
            if prev is None:
                fp_map[fp] = sel_fc[idx_i]
            elif not np.allclose(prev, sel_fc[idx_i], atol=1e-12, rtol=1e-12, equal_nan=True):
                fp_map.pop(fp, None)
                ambiguous.add(fp)
        if not fp_map:
            return None
        fps_list = list(fp_map.keys())
        fps_arr = np.frombuffer(b"".join(fps_list), dtype=np.uint8).reshape(len(fps_list), 16).copy()
        fc_arr = np.ascontiguousarray(np.stack([fp_map[k] for k in fps_list], axis=0), dtype=np.float64)
        cache_key = str(cache_key_override or warmed.get("stage_key") or "")
        if not cache_key:
            cache_key = hashlib.sha256(fps_arr.tobytes()).hexdigest()[:24]
        if chunk_range is not None:
            c_start, c_end = int(chunk_range[0]), int(chunk_range[1])
            c_suffix = f"#{c_start}:{c_end}"
            if not cache_key.endswith(c_suffix):
                cache_key = f"{cache_key}{c_suffix}"
        ipc_path.mkdir(parents=True, exist_ok=True)
        scache_fname = f"scache_{uuid.uuid4().hex[:12]}.npz"
        _save_npz_safe(ipc_path / scache_fname, {"stage_fps": fps_arr, "stage_forecasts": fc_arr})
        bundle: dict[str, Any] = {
            "cache_key": cache_key,
            "ipc_file": scache_fname,
            "fp_len": eff_fp_len,
            "exact_tail": bool(exact_tail),
            "count": len(fps_list),
            "targets": list(out_targets),
            "horizons": [int(h) for h in out_horizons],
            "has_future": bool(use_stage_fut is not None),
            "has_segment_id": bool(full_seg is not None),
            "has_time": bool(full_time is not None),
            "history_columns": [str(c) for c in history_columns],
            "future_columns": [str(c) for c in future_columns],
            "mask_future_columns": [str(c) for c in mask_future_columns],
            "control_mask": {str(k): list(v) for k, v in control_mask.items()},
        }
        if chunk_range is not None:
            bundle["chunk_start"] = int(chunk_range[0])
            bundle["chunk_end"] = int(chunk_range[1])
        return bundle

    def _try_stage_batched_judge_artifact(
        self,
        payload: Mapping[str, Any],
        req_arrays: Mapping[str, np.ndarray],
        *,
        stage: str,
        columns: Sequence[str],
        fit_values: np.ndarray,
        stage_values: np.ndarray,
        spec: Mapping[str, Any],
        position: int,
        stage_future: np.ndarray | None,
        future_columns: Sequence[str],
        fit_segment_id: np.ndarray | None,
        stage_segment_id: np.ndarray | None,
        probe_positions: Sequence[int] | np.ndarray | None,
        ipc_path: Path,
        context: ModelToolsContext | None,
        timeout: float,
        cancel: threading.Event | None,
        fit_time: np.ndarray | None = None,
        stage_time: np.ndarray | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Serve verified streaming & probe ``predict_artifact`` calls from O(1) stage-batched warmup.

        Returns ``(hit_dict, None)`` on hit or ``(None, miss_reason)`` on fallback so misses are never silent.
        """

        if not req_arrays or "X_test" in req_arrays:
            return None, "prefeaturized_x_test"
        allowed_req_keys = frozenset({
            "history_tail",
            "history",
            "values",
            "payload",
            "future",
            "future_covariates",
            "segment_id",
            "time",
            "_ecogym_inferred_time",
        })
        if any(str(k) not in allowed_req_keys for k in req_arrays):
            return None, "extra_custom_arrays"
        sub_hist = None
        hist_key = "history_tail"
        for hk in ("history_tail", "history", "values", "payload"):
            if hk in req_arrays:
                sub_hist = req_arrays[hk]
                hist_key = hk
                break
        if sub_hist is None or sub_hist.ndim != 2:
            return None, "missing_or_non2d_history"

        eff_device, eff_cache, eff_artifacts, art_store = self._resolve_rpc_context(context)
        req_prefix, allowed_tasks, forbidden_tasks = self._artifact_policy(context)
        digest = str(payload.get("digest") or "")
        if not digest:
            return None, "missing_digest"
        info = art_store.verify(
            digest,
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            require_prefix_stage=req_prefix,
        )
        manifest = info["manifest"]
        is_sandbox_py = bool(
            manifest.get("model_def_file")
            or str(manifest.get("inference_track") or "").strip().lower() == "sandbox_py"
        )
        if is_sandbox_py:
            if not manifest.get("model_def_file") or not info.get("model_def_path"):
                return None, "missing_model_def"
            is_seq_kind = True
        else:
            m_kind = str(manifest.get("kind") or "").strip().lower()
            m_trainer = str(manifest.get("trainer") or "").strip().lower()
            m_fs = manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
            is_seq_kind = m_kind.startswith("sequence") or (m_trainer in _sequence_features.BUILTIN_SEQUENCE_TRAINERS)
            is_featurized = (
                _sequence_features.has_sequence_feature_schema(m_fs)
                if is_seq_kind
                else _tabular_features.has_tabular_feature_schema(m_fs)
            )
            if not is_featurized:
                return None, "non_featurized_artifact"

        fit_arr = np.asarray(fit_values, dtype=np.float64)
        stg_arr = np.asarray(stage_values, dtype=np.float64)
        if fit_arr.ndim == 1:
            fit_arr = fit_arr[:, None]
        if stg_arr.ndim == 1:
            stg_arr = stg_arr[:, None]
        n_fit = int(fit_arr.shape[0])
        n_stage = int(stg_arr.shape[0])
        pos = int(position)
        if pos < 0 or pos >= n_stage or stg_arr.shape[1] != sub_hist.shape[1]:
            return None, "position_or_width_mismatch"

        req_hcols = [str(c) for c in (payload.get("history_columns") or ())]
        col_list = [str(c) for c in columns]
        if req_hcols and col_list and req_hcols != col_list:
            return None, "history_columns_mismatch"

        avail_len = n_fit + pos + 1
        sub_len = int(sub_hist.shape[0])
        if sub_len <= 0 or sub_len > avail_len:
            return None, "history_length_invalid"
        req_spec = payload.get("spec") if isinstance(payload.get("spec"), Mapping) and payload.get("spec") else spec
        max_tail = self._artifact_stage_max_tail(manifest, req_spec, n_fit + n_stage)
        req_lb = min(max_tail, self._artifact_stage_required_lookback(manifest, req_spec))
        sub_seg = req_arrays.get("segment_id")
        full_seg = _combine_fit_stage_segments(n_fit, n_stage, fit_segment_id, stage_segment_id)
        if is_sandbox_py:
            eff_req_lb = 1
        else:
            eff_req_lb = req_lb
            if not is_seq_kind:
                raw_win_len = min(avail_len, max_tail)
                raw_start = avail_len - raw_win_len
                if raw_start >= n_fit:
                    raw_win_hist = stg_arr[raw_start - n_fit : pos + 1]
                elif n_fit == 0:
                    raw_win_hist = stg_arr[raw_start : pos + 1]
                else:
                    raw_win_hist = np.vstack([fit_arr[raw_start:], stg_arr[: pos + 1]])
                raw_win_seg = (
                    full_seg[raw_start:avail_len] if (sub_seg is not None and full_seg is not None) else None
                )
                cur_nan_gap = self._tabular_trailing_nan_gap(
                    raw_win_hist,
                    req_hcols or col_list,
                    req_spec,
                    seg_arr=raw_win_seg,
                    cap=max_tail,
                )
                eff_req_lb = min(max_tail, req_lb + cur_nan_gap)
        if sub_len < min(avail_len, eff_req_lb):
            return None, "history_shorter_than_lookback"

        # Verify submitted history tail matches the exact raw causal stage suffix (protects counterfactuals).
        start_idx = avail_len - sub_len
        if start_idx >= n_fit:
            expected_hist = stg_arr[start_idx - n_fit : pos + 1]
        elif n_fit == 0:
            expected_hist = stg_arr[start_idx : pos + 1]
        else:
            expected_hist = np.vstack([fit_arr[start_idx:], stg_arr[: pos + 1]])
        if expected_hist.shape != sub_hist.shape or not np.array_equal(expected_hist, sub_hist, equal_nan=True):
            return None, "history_modified"

        use_stage_fut: np.ndarray | None = None
        use_fut_cols: list[str] = []
        sub_fut = req_arrays.get("future")
        if sub_fut is None:
            sub_fut = req_arrays.get("future_covariates")
        if sub_fut is not None:
            if stage_future is None:
                return None, "stage_future_missing"
            sf_arr = np.asarray(stage_future, dtype=np.float64)
            if sf_arr.ndim == 2:
                sf_arr = sf_arr[:, :, None]
            if sf_arr.ndim != 3 or pos >= sf_arr.shape[0]:
                return None, "future_shape_invalid"
            exp_f = sf_arr[pos]
            sub_f_2d = np.asarray(sub_fut, dtype=np.float64)
            if sub_f_2d.ndim == 1:
                sub_f_2d = sub_f_2d[:, None]
            if sub_f_2d.shape != exp_f.shape or not np.array_equal(exp_f, sub_f_2d, equal_nan=True):
                return None, "future_modified"
            req_fcols = [str(c) for c in (payload.get("future_columns") or ())]
            fcol_list = [str(c) for c in future_columns]
            if req_fcols and fcol_list and req_fcols != fcol_list:
                return None, "future_columns_mismatch"
            use_stage_fut = sf_arr
            use_fut_cols = list(req_fcols or fcol_list)

        if sub_seg is not None:
            if full_seg is None:
                return None, "segment_id_mismatch"
            exp_seg = full_seg[start_idx:avail_len]
            if not np.array_equal(exp_seg, _coerce_segment_id_array(sub_seg)):
                return None, "segment_id_mismatch"
        elif full_seg is not None:
            # Caller omitted segment_id; warm up without segments only if caller didn't supply them.
            fit_segment_id = None
            stage_segment_id = None
            full_seg = None

        sub_time = req_arrays.get("time")
        if sub_time is None:
            sub_time = req_arrays.get("_ecogym_inferred_time")
        eff_stage_full_time: np.ndarray | None = None
        if sub_time is not None:
            if stage_time is None or (n_fit > 0 and fit_time is None):
                return None, "time_modified"
            st_t = np.asarray(stage_time, dtype=np.int64).reshape(-1)
            full_t = (
                np.concatenate([np.asarray(fit_time, dtype=np.int64).reshape(-1), st_t])
                if (n_fit > 0 and fit_time is not None)
                else st_t
            )
            if full_t.shape[0] != n_fit + n_stage:
                return None, "time_modified"
            exp_t = full_t[start_idx:avail_len]
            if not np.array_equal(exp_t, np.asarray(sub_time, dtype=np.int64).reshape(-1)):
                return None, "time_modified"
            eff_stage_full_time = full_t

        eff_mask_fcols = list(_canonical_mask_future_columns(payload.get("mask_future_columns")))
        eff_ctrl_mask = _canonical_control_mask(payload.get("control_mask"))
        eff_probe_pos: np.ndarray | None = None
        if probe_positions is not None:
            if str(stage) in SEALED_STAGES:
                return None, "probe_positions_on_sealed_stage"
            pos_u = np.unique(np.asarray(probe_positions, dtype=np.int64).reshape(-1))
            pos_u = pos_u[(pos_u >= 0) & (pos_u < n_stage)]
            loc = int(np.searchsorted(pos_u, pos))
            eff_probe_pos = (
                pos_u if (loc < pos_u.size and int(pos_u[loc]) == pos) else np.array([pos], dtype=np.int64)
            )

        needs_exact_tail = True if is_sandbox_py else self._artifact_needs_exact_tail_len(manifest)
        tail_override: int | None = None
        if is_sandbox_py:
            tail_override = sub_len if sub_len < avail_len else n_fit + n_stage
        elif sub_len < min(avail_len, max_tail) and needs_exact_tail:
            tail_override = sub_len

        warmed = self.warmup_artifact_stage(
            digest,
            stage=stage,
            columns=(req_hcols or col_list),
            fit_values=fit_arr,
            stage_values=stg_arr,
            spec=req_spec,
            stage_future=use_stage_fut,
            future_columns=use_fut_cols,
            fit_segment_id=fit_segment_id,
            stage_segment_id=stage_segment_id,
            fit_time=fit_time,
            stage_time=stage_time,
            mask_future_columns=(eff_mask_fcols or None),
            control_mask=(eff_ctrl_mask or None),
            probe_positions=eff_probe_pos,
            max_tail_override=tail_override,
            history_key=hist_key,
            device=eff_device,
            cache=eff_cache,
            artifacts=eff_artifacts,
            require_prefix_stage=req_prefix,
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            timeout=timeout,
            cancel=cancel,
        )
        dense_fc = warmed["forecasts"]
        warmed_positions = warmed.get("positions")
        if eff_probe_pos is not None and warmed_positions is not None:
            wpos_arr = np.asarray(warmed_positions, dtype=np.int64).reshape(-1)
            pick_idx = int(np.searchsorted(wpos_arr, pos))
            if pick_idx >= wpos_arr.size or int(wpos_arr[pick_idx]) != pos or pick_idx >= dense_fc.shape[0]:
                return None, "position_out_of_range"
            row_fc = dense_fc[pick_idx]
        else:
            if pos >= dense_fc.shape[0]:
                return None, "position_out_of_range"
            row_fc = dense_fc[pos]
            wpos_arr = np.arange(dense_fc.shape[0], dtype=np.int64)

        fc = _forecasts_matrix_to_dict(
            row_fc,
            req_spec,
            trained_targets=warmed.get("targets"),
            trained_horizons=warmed.get("horizons"),
        )
        stage_cache_bundle: dict[str, Any] | None = None
        if bool(payload.get("accept_stage_cache")) and wpos_arr.size > 1:
            known_keys = {str(k) for k in (payload.get("known_stage_cache_keys") or ())}
            skey = str(warmed.get("stage_key") or "")
            if not skey or skey not in known_keys:
                full_hist = np.vstack([fit_arr, stg_arr]) if n_fit > 0 else stg_arr
                if is_sandbox_py:
                    fp_len = int(warmed.get("max_tail") or tail_override or sub_len)
                elif needs_exact_tail:
                    fp_len = sub_len if tail_override is not None else max_tail
                elif not is_seq_kind:
                    eff_hcols = req_hcols or col_list
                    max_stage_nan_gap = 0
                    for raw_p in wpos_arr.tolist():
                        avail_p = n_fit + int(raw_p) + 1
                        win_len_p = min(avail_p, max_tail)
                        g_p = self._tabular_trailing_nan_gap(
                            full_hist[avail_p - win_len_p : avail_p],
                            eff_hcols,
                            req_spec,
                            seg_arr=(full_seg[avail_p - win_len_p : avail_p] if full_seg is not None else None),
                            cap=max_tail,
                        )
                        if g_p > max_stage_nan_gap:
                            max_stage_nan_gap = g_p
                            if max_stage_nan_gap >= max_tail:
                                break
                    fp_len = min(max_tail, req_lb + max_stage_nan_gap)
                else:
                    fp_len = req_lb
                stage_cache_bundle = self._build_stage_dense_cache_bundle(
                    warmed=warmed,
                    stage_positions=wpos_arr,
                    n_fit=n_fit,
                    full_hist=full_hist,
                    use_stage_fut=use_stage_fut,
                    full_seg=full_seg,
                    req_spec=req_spec,
                    fp_len=fp_len,
                    history_columns=(req_hcols or col_list),
                    future_columns=use_fut_cols,
                    mask_future_columns=eff_mask_fcols,
                    control_mask=eff_ctrl_mask,
                    ipc_path=ipc_path,
                    full_time=eff_stage_full_time,
                    exact_tail=needs_exact_tail,
                )

        with self._stage_dense_stats_lock:
            self._stage_dense_hits += 1
            if eff_probe_pos is not None:
                self._stage_dense_probe_hits += 1

        return (
            {
                "forecasts": fc,
                "cache_hit": bool(warmed["cache_hit"]),
                "device_used": _extract_device_used(warmed),
                "mode": "probe" if eff_probe_pos is not None else "stage",
                "stage_dense_cache": stage_cache_bundle,
            },
            None,
        )

    def _try_fit_prefix_batched_judge_artifact(
        self,
        payload: Mapping[str, Any],
        req_arrays: Mapping[str, np.ndarray],
        *,
        columns: Sequence[str],
        fit_values: np.ndarray,
        spec: Mapping[str, Any],
        fit_future: np.ndarray | None,
        future_columns: Sequence[str],
        fit_segment_id: np.ndarray | None,
        fit_time: np.ndarray | None,
        ipc_path: Path,
        context: ModelToolsContext | None,
        timeout: float,
        cancel: threading.Event | None,
    ) -> dict[str, Any] | None:
        """Accelerate ``fit()``-time OOF calibration loops (``position is None``) via cached prefix ``stage_dense``.

        Triggers ONLY on verified unmodified interior causal prefixes of ``fit_values``
        (``0 < len(sub_hist) < len(fit_values)``), returning a compact ``stage_dense_cache`` bundle
        so subsequent calibration origins execute with O(1) zero-IPC cache hits in ``client_shim``.
        """

        if not req_arrays or "X_test" in req_arrays:
            return None
        allowed_req_keys = frozenset({
            "history_tail",
            "history",
            "values",
            "payload",
            "future",
            "future_covariates",
            "segment_id",
            "time",
            "_ecogym_inferred_time",
        })
        if any(str(k) not in allowed_req_keys for k in req_arrays):
            return None
        sub_hist = None
        hist_key = "history_tail"
        for hk in ("history_tail", "history", "values", "payload"):
            if hk in req_arrays:
                sub_hist = req_arrays[hk]
                hist_key = hk
                break
        if sub_hist is None or sub_hist.ndim != 2:
            return None

        fit_arr = np.asarray(fit_values, dtype=np.float64)
        if fit_arr.ndim == 1:
            fit_arr = fit_arr[:, None]
        n_fit = int(fit_arr.shape[0])
        sub_len = int(sub_hist.shape[0])
        # Trigger strictly on interior OOF calibration origins (0 < sub_len < n_fit).
        if n_fit < 2 or sub_len <= 0 or sub_len >= n_fit or fit_arr.shape[1] != sub_hist.shape[1]:
            return None
        pos_fit = sub_len - 1

        req_hcols = [str(c) for c in (payload.get("history_columns") or ())]
        col_list = [str(c) for c in columns]
        if req_hcols and col_list and req_hcols != col_list:
            return None

        eff_device, eff_cache, eff_artifacts, art_store = self._resolve_rpc_context(context)
        req_prefix, allowed_tasks, forbidden_tasks = self._artifact_policy(context)
        digest = str(payload.get("digest") or "")
        if not digest:
            return None
        info = art_store.verify(
            digest,
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            require_prefix_stage=req_prefix,
        )
        manifest = info["manifest"]
        is_sandbox_py = bool(
            manifest.get("model_def_file")
            or str(manifest.get("inference_track") or "").strip().lower() == "sandbox_py"
        )
        if is_sandbox_py:
            if not manifest.get("model_def_file") or not info.get("model_def_path"):
                return None
            is_seq_kind = True
        else:
            m_kind = str(manifest.get("kind") or "").strip().lower()
            m_trainer = str(manifest.get("trainer") or "").strip().lower()
            m_fs = manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
            is_seq_kind = m_kind.startswith("sequence") or (m_trainer in _sequence_features.BUILTIN_SEQUENCE_TRAINERS)
            is_featurized = (
                _sequence_features.has_sequence_feature_schema(m_fs)
                if is_seq_kind
                else _tabular_features.has_tabular_feature_schema(m_fs)
            )
            if not is_featurized:
                return None

        # Verify submitted history is an exact unmodified causal prefix fit_arr[:sub_len].
        if not np.array_equal(fit_arr[:sub_len], sub_hist, equal_nan=True):
            return None

        use_fit_fut: np.ndarray | None = None
        use_fut_cols: list[str] = []
        sub_fut = req_arrays.get("future")
        if sub_fut is None:
            sub_fut = req_arrays.get("future_covariates")
        if sub_fut is not None:
            if fit_future is None:
                return None
            ff_arr = np.asarray(fit_future, dtype=np.float64)
            if ff_arr.ndim == 2:
                ff_arr = ff_arr[:, :, None]
            if ff_arr.ndim != 3 or pos_fit >= ff_arr.shape[0]:
                return None
            exp_f = ff_arr[pos_fit]
            sub_f_2d = np.asarray(sub_fut, dtype=np.float64)
            if sub_f_2d.ndim == 1:
                sub_f_2d = sub_f_2d[:, None]
            if sub_f_2d.shape != exp_f.shape or not np.array_equal(exp_f, sub_f_2d, equal_nan=True):
                return None
            req_fcols = [str(c) for c in (payload.get("future_columns") or ())]
            fcol_list = [str(c) for c in future_columns]
            if req_fcols and fcol_list and req_fcols != fcol_list:
                return None
            use_fit_fut = ff_arr
            use_fut_cols = list(req_fcols or fcol_list)

        sub_seg = req_arrays.get("segment_id")
        eff_fit_seg: np.ndarray | None = None
        if sub_seg is not None:
            if fit_segment_id is None:
                return None
            fseg = _coerce_segment_id_array(fit_segment_id)
            if fseg.shape[0] != n_fit or not np.array_equal(fseg[:sub_len], _coerce_segment_id_array(sub_seg)):
                return None
            eff_fit_seg = fseg

        sub_time = req_arrays.get("time")
        if sub_time is None:
            sub_time = req_arrays.get("_ecogym_inferred_time")
        eff_fit_time: np.ndarray | None = None
        if sub_time is not None:
            if fit_time is None:
                return None
            ft_arr = np.asarray(fit_time, dtype=np.int64).reshape(-1)
            if ft_arr.shape[0] != n_fit or not np.array_equal(
                ft_arr[:sub_len], np.asarray(sub_time, dtype=np.int64).reshape(-1)
            ):
                return None
            eff_fit_time = ft_arr

        req_spec = payload.get("spec") if isinstance(payload.get("spec"), Mapping) and payload.get("spec") else spec
        eff_mask_fcols = list(_canonical_mask_future_columns(payload.get("mask_future_columns")))
        eff_ctrl_mask = _canonical_control_mask(payload.get("control_mask"))
        needs_exact_tail = True if is_sandbox_py else self._artifact_needs_exact_tail_len(manifest)

        if is_sandbox_py:
            chunk_start = pos_fit
            chunk_end = min(n_fit, pos_fit + 512)
            fit_pos_arr: np.ndarray | None = np.arange(chunk_start, chunk_end, dtype=np.int64)
        elif n_fit <= 1024:
            chunk_start = 0
            chunk_end = n_fit
            fit_pos_arr = None
        elif pos_fit >= n_fit - 1024:
            chunk_start = n_fit - 1024
            chunk_end = n_fit
            fit_pos_arr = np.arange(chunk_start, chunk_end, dtype=np.int64)
        else:
            chunk_start = pos_fit
            chunk_end = min(n_fit, pos_fit + 1024)
            fit_pos_arr = np.arange(chunk_start, chunk_end, dtype=np.int64)

        empty_fit = np.zeros((0, fit_arr.shape[1]), dtype=np.float64)
        warmed = self.warmup_artifact_stage(
            digest,
            stage="fit_prefix_oof",
            columns=(req_hcols or col_list),
            fit_values=empty_fit,
            stage_values=fit_arr,
            spec=req_spec,
            stage_future=use_fit_fut,
            future_columns=use_fut_cols,
            fit_segment_id=None,
            stage_segment_id=eff_fit_seg,
            fit_time=None,
            stage_time=eff_fit_time,
            mask_future_columns=(eff_mask_fcols or None),
            control_mask=(eff_ctrl_mask or None),
            probe_positions=fit_pos_arr,
            max_tail_override=(n_fit if (needs_exact_tail or n_fit <= 1024) else None),
            history_key=hist_key,
            device=eff_device,
            cache=eff_cache,
            artifacts=eff_artifacts,
            require_prefix_stage=req_prefix,
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            timeout=timeout,
            cancel=cancel,
        )
        dense_fc = warmed["forecasts"]
        warmed_positions = warmed.get("positions")
        if fit_pos_arr is not None and warmed_positions is not None:
            wpos_arr = np.asarray(warmed_positions, dtype=np.int64).reshape(-1)
            pick_idx = int(np.searchsorted(wpos_arr, pos_fit))
            if pick_idx >= wpos_arr.size or int(wpos_arr[pick_idx]) != pos_fit or pick_idx >= dense_fc.shape[0]:
                return None
            row_fc = dense_fc[pick_idx]
        else:
            if pos_fit >= dense_fc.shape[0]:
                return None
            row_fc = dense_fc[pos_fit]
            wpos_arr = np.arange(dense_fc.shape[0], dtype=np.int64)

        fc = _forecasts_matrix_to_dict(
            row_fc,
            req_spec,
            trained_targets=warmed.get("targets"),
            trained_horizons=warmed.get("horizons"),
        )
        stage_cache_bundle: dict[str, Any] | None = None
        if bool(payload.get("accept_stage_cache")) and wpos_arr.size > 1:
            known_keys = {str(k) for k in (payload.get("known_stage_cache_keys") or ())}
            eff_chunk_start = int(wpos_arr[0])
            eff_chunk_end = int(wpos_arr[-1]) + 1
            base_skey = str(warmed.get("stage_key") or "")
            eff_skey = f"{base_skey}#{eff_chunk_start}:{eff_chunk_end}" if base_skey else ""
            if not eff_skey or eff_skey not in known_keys:
                fp_len = (
                    int(warmed.get("max_tail") or n_fit)
                    if (needs_exact_tail or n_fit <= 1024)
                    else self._artifact_stage_max_tail(manifest, req_spec, n_fit)
                )
                stage_cache_bundle = self._build_stage_dense_cache_bundle(
                    warmed=warmed,
                    stage_positions=wpos_arr,
                    n_fit=0,
                    full_hist=fit_arr,
                    use_stage_fut=use_fit_fut,
                    full_seg=eff_fit_seg,
                    req_spec=req_spec,
                    fp_len=fp_len,
                    history_columns=(req_hcols or col_list),
                    future_columns=use_fut_cols,
                    mask_future_columns=eff_mask_fcols,
                    control_mask=eff_ctrl_mask,
                    ipc_path=ipc_path,
                    full_time=eff_fit_time,
                    exact_tail=needs_exact_tail,
                    cache_key_override=eff_skey or None,
                    chunk_range=(eff_chunk_start, eff_chunk_end),
                )

        with self._stage_dense_stats_lock:
            self._stage_dense_hits += 1

        return {
            "forecasts": fc,
            "cache_hit": bool(warmed["cache_hit"]),
            "device_used": _extract_device_used(warmed),
            "mode": "fit_prefix_oof",
            "stage_dense_cache": stage_cache_bundle,
        }

    def handle_judge_call(
        self,
        method: str,
        payload: Mapping[str, Any],
        *,
        session_id: str,
        ipc_dir: Path | str,
        stage: str,
        columns: Sequence[str],
        fit_time: np.ndarray,
        fit_values: np.ndarray,
        stage_time: np.ndarray,
        stage_values: np.ndarray,
        step: str,
        spec: Mapping[str, Any],
        position: int | None,
        fit_future: np.ndarray | None = None,
        stage_future: np.ndarray | None = None,
        future_columns: Sequence[str] = (),
        future_to_past_col_map: Sequence[int] | None = None,
        fit_segment_id: np.ndarray | None = None,
        stage_segment_id: np.ndarray | None = None,
        probe_positions: Sequence[int] | np.ndarray | None = None,
        context: ModelToolsContext | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Handle one reverse-RPC ``tool_call`` from a sandboxed predictor inside ``judge.py``."""

        ipc_path = Path(ipc_dir)
        eff_device, eff_cache, _, _ = self._resolve_rpc_context(context)

        def _check_allowed(model_id: str, category: str | None = None) -> None:
            if context is not None and not context.is_model_allowed(model_id, category=category):
                raise PermissionError(f"model tool {model_id!r} is not enabled in this run configuration")

        with self._session_scope(session_id):
            return self._handle_judge_call_in_scope(
                method,
                payload,
                session_id=session_id,
                ipc_path=ipc_path,
                stage=stage,
                columns=columns,
                fit_time=fit_time,
                fit_values=fit_values,
                stage_time=stage_time,
                stage_values=stage_values,
                step=step,
                spec=spec,
                position=position,
                fit_future=fit_future,
                stage_future=stage_future,
                future_columns=future_columns,
                future_to_past_col_map=future_to_past_col_map,
                fit_segment_id=fit_segment_id,
                stage_segment_id=stage_segment_id,
                probe_positions=probe_positions,
                context=context,
                eff_device=eff_device,
                eff_cache=eff_cache,
                timeout=timeout,
                cancel=cancel,
                check_allowed=_check_allowed,
            )

    def _handle_judge_call_in_scope(
        self,
        method: str,
        payload: Mapping[str, Any],
        *,
        session_id: str,
        ipc_path: Path,
        stage: str,
        columns: Sequence[str],
        fit_time: np.ndarray,
        fit_values: np.ndarray,
        stage_time: np.ndarray,
        stage_values: np.ndarray,
        step: str,
        spec: Mapping[str, Any],
        position: int | None,
        fit_future: np.ndarray | None,
        stage_future: np.ndarray | None,
        future_columns: Sequence[str],
        future_to_past_col_map: Sequence[int] | None,
        fit_segment_id: np.ndarray | None,
        stage_segment_id: np.ndarray | None,
        probe_positions: Sequence[int] | np.ndarray | None,
        context: ModelToolsContext | None,
        eff_device: str | None,
        eff_cache: ModelCache | None,
        timeout: float,
        cancel: threading.Event | None,
        check_allowed: Callable[[str, str | None], None],
    ) -> dict[str, Any]:
        _check_allowed = check_allowed
        try:
            req_arrays: dict[str, np.ndarray] = {}
            req_ipc_file = payload.get("ipc_file")
            if req_ipc_file:
                ipc_path.mkdir(parents=True, exist_ok=True)
                src = _safe_ipc_file(ipc_path, str(req_ipc_file))
                req_arrays = _load_untrusted_ipc_npz(src)
                with contextlib.suppress(OSError):
                    src.unlink()
            elif "arrays_inline" in payload and payload.get("arrays_inline") is not None:
                req_arrays = _decode_inline_arrays(payload["arrays_inline"])

            stage_dense_miss_reason: str | None = None
            if method == "predict_artifact" and (position is None or position < 0):
                fit_hit = self._try_fit_prefix_batched_judge_artifact(
                    payload,
                    req_arrays,
                    columns=columns,
                    fit_values=fit_values,
                    spec=spec,
                    fit_future=fit_future,
                    future_columns=future_columns,
                    fit_segment_id=fit_segment_id,
                    fit_time=fit_time,
                    ipc_path=ipc_path,
                    context=context,
                    timeout=timeout,
                    cancel=cancel,
                )
                if fit_hit is not None:
                    fc_f = fit_hit["forecasts"]
                    hit_f = bool(fit_hit["cache_hit"])
                    dev_f = str(fit_hit.get("device_used") or "")
                    mode_f = str(fit_hit.get("mode") or "fit_prefix_oof")
                    res_payload_f: dict[str, Any] = {
                        "forecasts": _json_safe_forecasts(fc_f),
                        "output_kind": "forecasts",
                        "stage_dense_hit": True,
                        "stage_dense_mode": mode_f,
                    }
                    if fit_hit.get("stage_dense_cache") is not None:
                        res_payload_f["stage_dense_cache"] = fit_hit["stage_dense_cache"]
                    return {
                        "ok": True,
                        "result": res_payload_f,
                        "error": None,
                        "cache_hit": hit_f,
                        "stage_dense_hit": True,
                        "stage_dense_mode": mode_f,
                        **_thread_gpu_timing_payload(),
                        **({"device": dev_f, "device_used": dev_f} if dev_f else {}),
                    }
            if method == "predict_artifact" and position is not None and position >= 0:
                batched_hit, miss_reason = self._try_stage_batched_judge_artifact(
                    payload,
                    req_arrays,
                    stage=stage,
                    columns=columns,
                    fit_values=fit_values,
                    stage_values=stage_values,
                    spec=spec,
                    position=int(position),
                    stage_future=stage_future,
                    future_columns=future_columns,
                    fit_segment_id=fit_segment_id,
                    stage_segment_id=stage_segment_id,
                    fit_time=fit_time,
                    stage_time=stage_time,
                    probe_positions=probe_positions,
                    ipc_path=ipc_path,
                    context=context,
                    timeout=timeout,
                    cancel=cancel,
                )
                if batched_hit is not None:
                    fc_b = batched_hit["forecasts"]
                    hit_b = bool(batched_hit["cache_hit"])
                    dev_b = str(batched_hit.get("device_used") or "")
                    mode_b = str(batched_hit.get("mode") or "stage")
                    res_payload: dict[str, Any] = {
                        "forecasts": _json_safe_forecasts(fc_b),
                        "output_kind": "forecasts",
                        "stage_dense_hit": True,
                        "stage_dense_mode": mode_b,
                    }
                    if batched_hit.get("stage_dense_cache") is not None:
                        res_payload["stage_dense_cache"] = batched_hit["stage_dense_cache"]
                    return {
                        "ok": True,
                        "result": res_payload,
                        "error": None,
                        "cache_hit": hit_b,
                        "stage_dense_hit": True,
                        "stage_dense_mode": mode_b,
                        **_thread_gpu_timing_payload(),
                        **({"device": dev_b, "device_used": dev_b} if dev_b else {}),
                    }
                stage_dense_miss_reason = miss_reason or "unknown"
                self._record_stage_dense_miss(stage_dense_miss_reason)

            if method == "forecast_tsfm_batch":
                model_id = str(payload["model_id"])
                _check_allowed(model_id, category="pretrained")
                if "history" not in req_arrays or "origin_indices" not in req_arrays:
                    raise ValueError("forecast_tsfm_batch requires 'history' and 'origin_indices' arrays")
                req_spec_b = (
                    payload.get("spec")
                    if isinstance(payload.get("spec"), Mapping) and payload.get("spec")
                    else spec
                )
                params_b = dict(payload.get("params") or {})
                hist_b_arr = np.asarray(req_arrays["history"], dtype=np.float64)
                if (
                    columns
                    and "history_columns" not in params_b
                    and hist_b_arr.ndim == 2
                    and hist_b_arr.shape[1] == len(columns)
                ):
                    params_b["history_columns"] = [str(c) for c in columns]
                fut_b = req_arrays.get("future_covariates")
                if fut_b is None:
                    fut_b = req_arrays.get("future")
                f2p_b = req_arrays.get("future_to_past_col_map")
                if fut_b is not None and f2p_b is None:
                    eff_fc_b = [str(c) for c in (params_b.get("future_columns") or future_columns or ())]
                    n_p_b = hist_b_arr.shape[1] if hist_b_arr.ndim == 2 else 1
                    n_f_b = fut_b.shape[-1] if fut_b.ndim >= 2 else 1
                    f2p_b = _resolve_future_to_past_col_map(
                        n_future_cols=n_f_b,
                        n_past_cols=n_p_b,
                        columns=(params_b.get("history_columns") or columns),
                        future_columns=eff_fc_b,
                        future_to_past_col_map=None,
                        spec=req_spec_b,
                    )
                batch_meta: dict[str, Any] = {}
                fcs_b, hit_b = self.forecast_tsfm_batch(
                    model_id,
                    req_arrays["history"],
                    req_spec_b,
                    req_arrays["origin_indices"],
                    covariates=req_arrays.get("covariates"),
                    future_covariates=fut_b,
                    future_to_past_col_map=f2p_b,
                    future_aligned_to_origins=bool(payload.get("future_aligned_to_origins", False)),
                    segment_id=req_arrays.get("segment_id"),
                    context_length=int(payload.get("context_length", 512)),
                    params=params_b,
                    device=eff_device,
                    cache=eff_cache,
                    timeout=timeout,
                    cancel=cancel,
                    session_id=session_id,
                    meta_out=batch_meta,
                )
                tsfm_dev_b = _extract_device_used(batch_meta)
                gpu_wait_b, lock_wait_b, gpu_comp_b = _thread_gpu_timing_snapshot()
                warmup_wait_b = gpu_wait_b + lock_wait_b
                return {
                    "ok": True,
                    "result": {
                        "forecasts_batch": [_json_safe_forecasts(fc_i) for fc_i in fcs_b],
                        "count": len(fcs_b),
                        "cache_hits": int(batch_meta.get("cache_hits", 0)),
                        "cache_misses": int(batch_meta.get("cache_misses", 0)),
                    },
                    "error": None,
                    "cache_hit": hit_b,
                    "warmup_wait_seconds": round(warmup_wait_b, 4),
                    "gpu_compute_seconds": round(gpu_comp_b, 4),
                    **({"device": tsfm_dev_b, "device_used": tsfm_dev_b} if tsfm_dev_b else {}),
                    **({"gpu_slot_wait_seconds": round(gpu_wait_b, 4)} if gpu_wait_b > 0.0 else {}),
                    **({"warmup_lock_wait_seconds": round(lock_wait_b, 4)} if lock_wait_b > 0.0 else {}),
                }

            if method == "forecast_tsfm":
                model_id = str(payload["model_id"])
                _check_allowed(model_id, category="pretrained")
                context_length = int(payload.get("context_length", 512))
                params = dict(payload.get("params") or {})
                empty_future_flag = bool(payload.get("empty_future", False))
                raw_ukf = payload.get("use_known_future")
                if raw_ukf is None and "use_known_future" in params:
                    raw_ukf = params.pop("use_known_future")
                else:
                    params.pop("use_known_future", None)
                if empty_future_flag and "future_covariates" not in req_arrays:
                    use_known_future = False
                elif raw_ukf is None:
                    req_spec_ukf = (
                        payload.get("spec")
                        if isinstance(payload.get("spec"), Mapping) and payload.get("spec")
                        else spec
                    )
                    has_known_future_cols = bool(
                        (req_spec_ukf.get("known_future_columns") if isinstance(req_spec_ukf, Mapping) else None)
                        or (spec.get("known_future_columns") if isinstance(spec, Mapping) else None)
                        or future_columns
                    )
                    use_known_future = bool(
                        (has_known_future_cols and (stage_future is not None or fit_future is not None))
                        or ("future_covariates" in req_arrays)
                    )
                else:
                    use_known_future = bool(raw_ukf)
                tsfm_warning: str | None = None
                tsfm_storm_meta: dict[str, Any] | None = None
                tsfm_stage_cache_bundle: dict[str, Any] | None = None
                if payload.get("source") == "raw_history":
                    req_spec = (
                        payload.get("spec")
                        if isinstance(payload.get("spec"), Mapping) and payload.get("spec")
                        else spec
                    )
                    sub_raw_fcov = req_arrays.get("future_covariates") if use_known_future else None
                    raw_hist_len = payload.get("raw_history_len")
                    raw_hist_fp = payload.get("raw_history_fp")
                    allow_raw_fallback = bool(payload.get("allow_raw_fallback", False))
                    req_targets_chk = list(req_spec.get("targets") or ())
                    n_req_t_chk = len(req_targets_chk)
                    is_cov_tsfm = model_id in ("chronos2_cov", "chronos3_cov", "tirex2")

                    def _match_raw_tsfm_fp_view(
                        cand_aligned: np.ndarray, cand_raw: np.ndarray, fp_hex: str
                    ) -> str | None:
                        if _tsfm_history_fp(cand_aligned, context_length) == fp_hex:
                            return "aligned"
                        if _tsfm_history_fp(cand_raw, context_length) == fp_hex:
                            return "raw"
                        if (
                            not is_cov_tsfm
                            and 0 < n_req_t_chk < cand_aligned.shape[1]
                            and _tsfm_history_fp(cand_aligned[:, :n_req_t_chk], context_length) == fp_hex
                        ):
                            return "targets_only"
                        return None

                    if position is None or position < 0:
                        stage_desc_fit = self._get_or_build_tsfm_stage_descriptor(
                            columns=columns,
                            fit_time=fit_time,
                            fit_values=fit_values,
                            stage_time=stage_time,
                            stage_values=stage_values,
                            spec=req_spec,
                            fit_segment_id=fit_segment_id,
                            stage_segment_id=stage_segment_id,
                        )
                        fit_raw_2d = stage_desc_fit["fit_raw_2d"]
                        fit_aligned = stage_desc_fit["fit_aligned"]
                        fit_seg_use: np.ndarray | None = stage_desc_fit["fit_seg"]
                        fit_fut_row_idx = -1
                        is_single_row_smoke = bool(
                            raw_hist_len is not None and int(raw_hist_len) == 1 and int(fit_aligned.shape[0]) > 1
                        )
                        if raw_hist_len is not None and raw_hist_fp:
                            rlen = int(raw_hist_len)
                            fp_str = str(raw_hist_fp)
                            n_fit_rows = int(fit_aligned.shape[0])
                            if (
                                0 < rlen <= n_fit_rows
                                and _match_raw_tsfm_fp_view(fit_aligned[:rlen], fit_raw_2d[:rlen], fp_str) is not None
                            ):
                                fit_aligned = fit_aligned[:rlen]
                                if fit_seg_use is not None:
                                    fit_seg_use = fit_seg_use[:rlen]
                                fit_fut_row_idx = rlen - 1
                            elif (
                                0 < rlen < n_fit_rows
                                and _match_raw_tsfm_fp_view(fit_aligned[-rlen:], fit_raw_2d[-rlen:], fp_str) is not None
                            ):
                                fit_aligned = fit_aligned[-rlen:]
                                if fit_seg_use is not None:
                                    fit_seg_use = fit_seg_use[-rlen:]
                                fit_fut_row_idx = n_fit_rows - 1
                            elif "history" in req_arrays:
                                fit_aligned = np.asarray(req_arrays["history"], dtype=np.float64)
                                fit_seg_use = None
                                fit_fut_row_idx = -1
                            elif allow_raw_fallback:
                                return {
                                    "ok": True,
                                    "result": {"raw_history_mismatch": True},
                                    "error": None,
                                    "cache_hit": False,
                                }
                            else:
                                raise ValueError(
                                    "raw_history fingerprint mismatch during fit(); pass use_raw_history=False"
                                )
                        if (
                            fit_seg_use is not None
                            and fit_aligned.shape[0] > 0
                            and fit_seg_use.shape[0] == fit_aligned.shape[0]
                        ):
                            fit_aligned = _trim_window_for_segment(
                                fit_aligned, fit_seg_use, context_length=context_length
                            )
                        fit_fut_last: np.ndarray | None = None
                        fit_f2p: np.ndarray | None = None
                        if sub_raw_fcov is not None:
                            sf_2d = np.asarray(sub_raw_fcov, dtype=np.float64)
                            if sf_2d.ndim == 1:
                                sf_2d = sf_2d[:, None]
                            if sf_2d.size > 0:
                                fit_fut_last = np.ascontiguousarray(sf_2d, dtype=np.float64)
                                eff_fc_fit = [str(c) for c in (params.get("future_columns") or future_columns or ())]
                                req_f2p_fit = (
                                    np.asarray(req_arrays["future_to_past_col_map"], dtype=np.int32).reshape(-1)
                                    if "future_to_past_col_map" in req_arrays
                                    else None
                                )
                                stage_fcols_list = [str(c) for c in future_columns]
                                safe_stage_f2p_fit = (
                                    future_to_past_col_map
                                    if (
                                        future_to_past_col_map is not None
                                        and len(future_to_past_col_map) == fit_fut_last.shape[1]
                                        and (not eff_fc_fit or eff_fc_fit == stage_fcols_list)
                                    )
                                    else None
                                )
                                fit_f2p = (
                                    req_f2p_fit
                                    if (req_f2p_fit is not None and req_f2p_fit.size == fit_fut_last.shape[1])
                                    else _resolve_future_to_past_col_map(
                                        n_future_cols=fit_fut_last.shape[1],
                                        n_past_cols=fit_aligned.shape[1] if fit_aligned.ndim == 2 else 1,
                                        columns=columns,
                                        future_columns=eff_fc_fit,
                                        future_to_past_col_map=safe_stage_f2p_fit,
                                        spec=req_spec,
                                    )
                                )
                        elif (
                            use_known_future
                            and fit_future is not None
                            and not empty_future_flag
                            and not (is_single_row_smoke and raw_ukf is None)
                        ):
                            ff_arr = np.asarray(fit_future, dtype=np.float64)
                            if ff_arr.ndim == 3 and ff_arr.shape[0] > 0 and ff_arr.shape[1] > 0 and ff_arr.shape[2] > 0:
                                raw_f2p = _resolve_future_to_past_col_map(
                                    n_future_cols=ff_arr.shape[2],
                                    n_past_cols=fit_aligned.shape[1] if fit_aligned.ndim == 2 else 1,
                                    columns=columns,
                                    future_columns=future_columns,
                                    future_to_past_col_map=future_to_past_col_map,
                                    spec=req_spec,
                                )
                                keep_ch = _live_future_channel_indices(
                                    fit_aligned,
                                    raw_f2p,
                                    min_coverage=float(req_spec.get("min_coverage", 0.20)),
                                    future_columns=future_columns,
                                    spec=req_spec,
                                )
                                if keep_ch:
                                    eff_ff_idx = (
                                        fit_fut_row_idx
                                        if (0 <= fit_fut_row_idx < ff_arr.shape[0])
                                        else (ff_arr.shape[0] - 1)
                                    )
                                    fit_fut_last = np.ascontiguousarray(
                                        ff_arr[eff_ff_idx][:, keep_ch], dtype=np.float64
                                    )
                                    fit_f2p = np.asarray(raw_f2p[keep_ch], dtype=np.int32)
                                    if future_columns:
                                        kept_fit_fcols = [
                                            str(future_columns[ci])
                                            for ci in keep_ch
                                            if 0 <= ci < len(future_columns)
                                        ]
                                        if kept_fit_fcols:
                                            params = {**params, "future_columns": kept_fit_fcols}
                                else:
                                    params = {k: v for k, v in params.items() if k != "future_columns"}
                        if columns and "history_columns" not in params:
                            params = {**params, "history_columns": [str(c) for c in columns]}
                        tsfm_meta: dict[str, Any] = {}
                        fc, hit = self.forecast_tsfm(
                            model_id,
                            fit_aligned,
                            req_spec,
                            future_covariates=fit_fut_last,
                            future_to_past_col_map=fit_f2p,
                            context_length=context_length,
                            params=params,
                            device=eff_device,
                            cache=eff_cache,
                            timeout=timeout,
                            cancel=cancel,
                            meta_out=tsfm_meta,
                        )
                        tsfm_dev = _extract_device_used(tsfm_meta)
                    else:
                        use_short_raw_tail: np.ndarray | None = None
                        matched_hist_view = "aligned"
                        stage_desc = self._get_or_build_tsfm_stage_descriptor(
                            columns=columns,
                            fit_time=fit_time,
                            fit_values=fit_values,
                            stage_time=stage_time,
                            stage_values=stage_values,
                            spec=req_spec,
                            fit_segment_id=fit_segment_id,
                            stage_segment_id=stage_segment_id,
                        )
                        if raw_hist_len is not None and raw_hist_fp:
                            rlen = int(raw_hist_len)
                            fp_str = str(raw_hist_fp)
                            n_fit_d = int(stage_desc["n_fit"])
                            n_stage_d = int(stage_desc["n_stage"])
                            pos_c = min(max(0, int(position)), max(0, n_stage_d - 1))
                            avail_len = n_fit_d + pos_c + 1
                            avail_al = stage_desc["combined_aligned"][:avail_len]
                            avail_raw = stage_desc["combined_raw"][:avail_len]
                            matched_view = (
                                _match_raw_tsfm_fp_view(
                                    avail_al[avail_len - rlen : avail_len],
                                    avail_raw[avail_len - rlen : avail_len],
                                    fp_str,
                                )
                                if 0 < rlen <= avail_len
                                else None
                            )
                            if matched_view is None:
                                if "history" in req_arrays:
                                    use_short_raw_tail = np.asarray(req_arrays["history"], dtype=np.float64)
                                elif allow_raw_fallback:
                                    return {
                                        "ok": True,
                                        "result": {"raw_history_mismatch": True},
                                        "error": None,
                                        "cache_hit": False,
                                    }
                                else:
                                    raise ValueError(
                                        "raw_history fingerprint mismatch during predict(); pass use_raw_history=False"
                                    )
                            else:
                                matched_hist_view = matched_view
                                full_seg_chk = stage_desc["full_seg"]
                                active_seg_len = avail_len
                                if full_seg_chk is not None and avail_len > 0:
                                    cur_s = int(full_seg_chk[avail_len - 1])
                                    seg_run = 0
                                    for si_b in range(avail_len - 1, -1, -1):
                                        if int(full_seg_chk[si_b]) != cur_s:
                                            break
                                        seg_run += 1
                                    active_seg_len = max(1, seg_run)
                                eff_needed = min(avail_len, max(1, int(context_length)), active_seg_len)
                                if rlen < eff_needed:
                                    tail_sl = avail_al[avail_len - rlen : avail_len]
                                    if full_seg_chk is not None:
                                        tail_sl = _trim_window_for_segment(
                                            tail_sl,
                                            full_seg_chk[avail_len - rlen : avail_len],
                                            context_length=context_length,
                                        )
                                    use_short_raw_tail = tail_sl
                        use_modified_raw_future = False
                        sub_f_2d: np.ndarray | None = None
                        stage_fcols_list = [str(c) for c in future_columns]
                        explicit_masked, explicit_per_target_masked = _resolve_tsfm_future_mask_spec(
                            params, req_spec, stage_fcols_list
                        )
                        detected_masked: list[str] = list(explicit_masked)
                        auto_nan_cols: set[str] = set()
                        submitted_fut_subset_cols: list[str] | None = None
                        auto_mask_key = (str(session_id), str(model_id), str(stage))
                        with self._stage_dense_stats_lock:
                            prev_auto_mask = self._session_tsfm_auto_masks.get(auto_mask_key, ())

                        if sub_raw_fcov is not None:
                            sub_f_2d = np.asarray(sub_raw_fcov, dtype=np.float64)
                            if sub_f_2d.ndim == 1:
                                sub_f_2d = sub_f_2d[:, None]
                            if sub_f_2d.size > 0:
                                raw_fut_matches = False
                                explicit_set = set(explicit_masked)
                                req_fcols_sub = [str(c) for c in (params.get("future_columns") or ())]
                                req_f2p_chk = (
                                    np.asarray(req_arrays["future_to_past_col_map"], dtype=np.int32).reshape(-1)
                                    if "future_to_past_col_map" in req_arrays
                                    else None
                                )
                                if stage_future is not None:
                                    sf_chk = np.asarray(stage_future, dtype=np.float64)
                                    if sf_chk.ndim == 2:
                                        sf_chk = sf_chk[:, :, None]
                                    pos_i_chk = int(position)
                                    if sf_chk.ndim == 3 and 0 <= pos_i_chk < sf_chk.shape[0]:
                                        exp_f_chk = sf_chk[pos_i_chk]
                                        stage_f2p_resolved = (
                                            _resolve_future_to_past_col_map(
                                                n_future_cols=exp_f_chk.shape[1],
                                                n_past_cols=int(stage_desc["combined_aligned"].shape[1]),
                                                columns=columns,
                                                future_columns=stage_fcols_list,
                                                future_to_past_col_map=future_to_past_col_map,
                                                spec=req_spec,
                                            )
                                            if req_f2p_chk is not None
                                            else None
                                        )
                                        if (
                                            sub_f_2d.shape == exp_f_chk.shape
                                            and (not req_fcols_sub or req_fcols_sub == stage_fcols_list)
                                            and (
                                                req_f2p_chk is None
                                                or (
                                                    stage_f2p_resolved is not None
                                                    and np.array_equal(req_f2p_chk, stage_f2p_resolved)
                                                )
                                            )
                                        ):
                                            def _col_name_at(idx_c: int) -> str:
                                                return (
                                                    stage_fcols_list[idx_c]
                                                    if idx_c < len(stage_fcols_list)
                                                    else f"__future_col_{idx_c}"
                                                )

                                            diff_cols = [
                                                j
                                                for j in range(exp_f_chk.shape[1])
                                                if not np.array_equal(
                                                    sub_f_2d[:, j], exp_f_chk[:, j], equal_nan=True
                                                )
                                            ]
                                            if not diff_cols:
                                                raw_fut_matches = True
                                                if prev_auto_mask:
                                                    col_to_j = {
                                                        _col_name_at(j): j for j in range(exp_f_chk.shape[1])
                                                    }
                                                    if all(
                                                        c in col_to_j
                                                        and bool(np.all(np.isnan(sub_f_2d[:, col_to_j[c]])))
                                                        for c in prev_auto_mask
                                                    ):
                                                        detected_masked = sorted(explicit_set | set(prev_auto_mask))
                                                        auto_nan_cols = set(prev_auto_mask) - explicit_set
                                            elif all(
                                                (_col_name_at(j) in explicit_set)
                                                or bool(np.all(np.isnan(sub_f_2d[:, j])))
                                                for j in diff_cols
                                            ):
                                                # Auto-detected column-masked future (e.g. fut_df[action] = np.nan):
                                                # drop those masked columns and route straight to dense warmup!
                                                raw_fut_matches = True
                                                auto_cols = {
                                                    _col_name_at(j)
                                                    for j in diff_cols
                                                    if bool(np.all(np.isnan(sub_f_2d[:, j])))
                                                }
                                                if prev_auto_mask:
                                                    col_to_j = {
                                                        _col_name_at(j): j for j in range(exp_f_chk.shape[1])
                                                    }
                                                    for prev_c in prev_auto_mask:
                                                        if prev_c in col_to_j and bool(
                                                            np.all(np.isnan(sub_f_2d[:, col_to_j[prev_c]]))
                                                        ):
                                                            auto_cols.add(prev_c)
                                                detected_masked = sorted(explicit_set | auto_cols)
                                                auto_nan_cols = auto_cols - explicit_set
                                                if auto_cols:
                                                    with self._stage_dense_stats_lock:
                                                        self._session_tsfm_auto_masks[auto_mask_key] = tuple(
                                                            sorted(auto_cols)
                                                        )
                                        elif (
                                            sub_f_2d.shape[0] == exp_f_chk.shape[0]
                                            and 0 < sub_f_2d.shape[1] < exp_f_chk.shape[1]
                                            and len(req_fcols_sub) == sub_f_2d.shape[1]
                                            and len(set(req_fcols_sub)) == len(req_fcols_sub)
                                            and len(stage_fcols_list) == exp_f_chk.shape[1]
                                            and set(req_fcols_sub).issubset(stage_fcols_list)
                                        ):
                                            stage_idx_map = {c: i for i, c in enumerate(stage_fcols_list)}
                                            sub_f2p_ok = req_f2p_chk is None or (
                                                stage_f2p_resolved is not None
                                                and np.array_equal(
                                                    req_f2p_chk,
                                                    np.asarray(
                                                        [stage_f2p_resolved[stage_idx_map[c]] for c in req_fcols_sub],
                                                        dtype=np.int32,
                                                    ),
                                                )
                                            )
                                            ok_subset = bool(sub_f2p_ok)
                                            nan_subset_cols: set[str] = set()
                                            if ok_subset:
                                                for j, cname in enumerate(req_fcols_sub):
                                                    sj = stage_idx_map[cname]
                                                    if np.array_equal(sub_f_2d[:, j], exp_f_chk[:, sj], equal_nan=True):
                                                        continue
                                                    if cname in explicit_set or bool(np.all(np.isnan(sub_f_2d[:, j]))):
                                                        if bool(np.all(np.isnan(sub_f_2d[:, j]))):
                                                            nan_subset_cols.add(cname)
                                                        continue
                                                    ok_subset = False
                                                    break
                                            if ok_subset:
                                                raw_fut_matches = True
                                                dropped_cols = set(stage_fcols_list) - set(req_fcols_sub)
                                                detected_masked = sorted(explicit_set | dropped_cols | nan_subset_cols)
                                                submitted_fut_subset_cols = list(req_fcols_sub)
                                                auto_nan_cols = nan_subset_cols - explicit_set
                                                auto_sub = sorted(dropped_cols | nan_subset_cols)
                                                if auto_sub:
                                                    with self._stage_dense_stats_lock:
                                                        self._session_tsfm_auto_masks[auto_mask_key] = tuple(auto_sub)
                                if not raw_fut_matches:
                                    use_modified_raw_future = True
                        if (use_modified_raw_future and sub_f_2d is not None) or use_short_raw_tail is not None:
                            if use_short_raw_tail is not None:
                                hist_mod = use_short_raw_tail
                            else:
                                pos_clamped = min(max(0, int(position)), max(0, int(stage_desc["n_stage"]) - 1))
                                avail_mod = int(stage_desc["n_fit"]) + pos_clamped + 1
                                hist_mod = stage_desc["combined_aligned"][:avail_mod]
                                full_seg_mod = stage_desc["full_seg"]
                                if full_seg_mod is not None and hist_mod.shape[0] > 0:
                                    hist_mod = _trim_window_for_segment(
                                        hist_mod,
                                        full_seg_mod[: hist_mod.shape[0]],
                                        context_length=context_length,
                                    )
                            eff_mod_fut: np.ndarray | None = None
                            if sub_f_2d is not None and sub_f_2d.size > 0:
                                eff_mod_fut = np.ascontiguousarray(sub_f_2d, dtype=np.float64)
                            elif use_known_future and stage_future is not None:
                                sf_m = np.asarray(stage_future, dtype=np.float64)
                                if sf_m.ndim == 2:
                                    sf_m = sf_m[:, :, None]
                                pos_m = min(max(0, int(position)), max(0, sf_m.shape[0] - 1))
                                if sf_m.ndim == 3 and sf_m.shape[0] > 0 and sf_m.shape[1] > 0 and sf_m.shape[2] > 0:
                                    eff_mod_fut = np.ascontiguousarray(sf_m[pos_m], dtype=np.float64)
                            mod_f2p: np.ndarray | None = None
                            if eff_mod_fut is not None:
                                eff_fc_mod = [str(c) for c in (params.get("future_columns") or future_columns or ())]
                                req_f2p_mod = (
                                    np.asarray(req_arrays["future_to_past_col_map"], dtype=np.int32).reshape(-1)
                                    if "future_to_past_col_map" in req_arrays
                                    else None
                                )
                                stage_fcols_mod = [str(c) for c in future_columns]
                                safe_stage_f2p_mod = (
                                    future_to_past_col_map
                                    if (
                                        future_to_past_col_map is not None
                                        and len(future_to_past_col_map) == eff_mod_fut.shape[1]
                                        and (not eff_fc_mod or eff_fc_mod == stage_fcols_mod)
                                    )
                                    else None
                                )
                                mod_f2p = (
                                    req_f2p_mod
                                    if (req_f2p_mod is not None and req_f2p_mod.size == eff_mod_fut.shape[1])
                                    else _resolve_future_to_past_col_map(
                                        n_future_cols=eff_mod_fut.shape[1],
                                        n_past_cols=hist_mod.shape[1] if hist_mod.ndim == 2 else 1,
                                        columns=columns,
                                        future_columns=eff_fc_mod,
                                        future_to_past_col_map=safe_stage_f2p_mod,
                                        spec=req_spec,
                                    )
                                )
                            if columns and "history_columns" not in params:
                                params = {**params, "history_columns": [str(c) for c in columns]}
                            tsfm_meta = {}
                            fc, hit = self.forecast_tsfm(
                                model_id,
                                hist_mod,
                                req_spec,
                                future_covariates=eff_mod_fut,
                                future_to_past_col_map=mod_f2p,
                                context_length=context_length,
                                params=params,
                                device=eff_device,
                                cache=eff_cache,
                                timeout=timeout,
                                cancel=cancel,
                                meta_out=tsfm_meta,
                            )
                            tsfm_dev = _extract_device_used(tsfm_meta)
                            if not hit and use_modified_raw_future:
                                with self._stage_dense_stats_lock:
                                    b1_cnt = self._session_tsfm_batch1_misses.get(str(session_id), 0) + 1
                                    self._session_tsfm_batch1_misses[str(session_id)] = b1_cnt
                                if b1_cnt > _TSFM_BATCH1_STORM_THRESHOLD:
                                    self._record_stage_dense_miss("tsfm_batch1_storm")
                                    tsfm_warning = (
                                        f"tsfm_batch1_storm: >{_TSFM_BATCH1_STORM_THRESHOLD} uncached raw_history "
                                        f"batch-1 TSFM fallbacks (model={model_id}, stage={stage}); use "
                                        "forecast_tsfm_batch for multi-origin OOF or pass mask_future_columns/"
                                        "mask_future_roles for batched dense stage warmup"
                                    )
                                    tsfm_storm_meta = {
                                        "misses": b1_cnt,
                                        "threshold": _TSFM_BATCH1_STORM_THRESHOLD,
                                        "model_id": model_id,
                                        "stage": str(stage),
                                    }
                        else:
                            spec_targets = list(spec.get("targets") or [])
                            spec_horizons = [int(h) for h in (spec.get("horizons") or [1])]
                            req_targets = list(req_spec.get("targets") or [])
                            req_horizons = [int(h) for h in (req_spec.get("horizons") or [])]
                            targets_sub = (not req_targets) or (
                                bool(spec_targets) and set(req_targets).issubset(spec_targets)
                            )
                            horizons_sub = (not req_horizons) or set(req_horizons).issubset(spec_horizons)
                            warmup_spec = spec if (targets_sub and horizons_sub) else req_spec
                            warmup_params = dict(params)
                            warmup_params.pop("future_columns", None)
                            warmup_params.pop("mask_future_columns", None)
                            warmup_params.pop("mask_future_roles", None)
                            w_global_m, w_per_target_m = _resolve_tsfm_future_mask_spec(
                                params,
                                warmup_spec,
                                stage_fcols_list,
                                extra=(detected_masked or None),
                            )
                            packed_w_mask = _pack_tsfm_mask_param(w_global_m, w_per_target_m)
                            if packed_w_mask is not None:
                                warmup_params["masked_future_columns"] = packed_w_mask
                            else:
                                warmup_params.pop("masked_future_columns", None)
                            eff_wpos: np.ndarray
                            if probe_positions is not None:
                                pos_arr = np.unique(np.asarray(probe_positions, dtype=np.int64).reshape(-1))
                                pos_i = int(position)
                                loc = int(np.searchsorted(pos_arr, pos_i))
                                if loc < pos_arr.size and int(pos_arr[loc]) == pos_i:
                                    eff_positions = pos_arr
                                    pick_idx = loc
                                else:
                                    eff_positions = np.array([pos_i], dtype=np.int64)
                                    pick_idx = 0
                                warmed = self.warmup_probe_tsfm(
                                    model_id,
                                    stage=stage,
                                    columns=columns,
                                    fit_time=fit_time,
                                    fit_values=fit_values,
                                    stage_time=stage_time,
                                    stage_values=stage_values,
                                    step=step,
                                    spec=warmup_spec,
                                    probe_positions=eff_positions,
                                    stage_future=(stage_future if use_known_future else None),
                                    future_columns=(future_columns if use_known_future else ()),
                                    future_to_past_col_map=(future_to_past_col_map if use_known_future else None),
                                    fit_segment_id=fit_segment_id,
                                    stage_segment_id=stage_segment_id,
                                    context_length=context_length,
                                    params=warmup_params,
                                    device=eff_device,
                                    cache=eff_cache,
                                    timeout=max(1.0, float(timeout)),
                                    cancel=cancel,
                                )
                                sparse = warmed["forecasts"]
                                eff_wpos = eff_positions
                                fc = _forecasts_matrix_to_dict(
                                    sparse[pick_idx],
                                    req_spec,
                                    trained_targets=list(warmup_spec.get("targets") or []),
                                    trained_horizons=[int(h) for h in (warmup_spec.get("horizons") or [1])],
                                )
                                hit = bool(warmed["cache_hit"])
                                tsfm_dev = _extract_device_used(warmed)
                            else:
                                warmed = self.warmup_stage_tsfm(
                                    model_id,
                                    stage=stage,
                                    columns=columns,
                                    fit_time=fit_time,
                                    fit_values=fit_values,
                                    stage_time=stage_time,
                                    stage_values=stage_values,
                                    step=step,
                                    spec=warmup_spec,
                                    stage_future=(stage_future if use_known_future else None),
                                    future_columns=(future_columns if use_known_future else ()),
                                    future_to_past_col_map=(future_to_past_col_map if use_known_future else None),
                                    fit_segment_id=fit_segment_id,
                                    stage_segment_id=stage_segment_id,
                                    context_length=context_length,
                                    params=warmup_params,
                                    device=eff_device,
                                    cache=eff_cache,
                                    timeout=max(1.0, float(timeout)),
                                    cancel=cancel,
                                )
                                dense = warmed["forecasts"]
                                eff_wpos = np.arange(dense.shape[0], dtype=np.int64)
                                idx = min(max(0, int(position)), dense.shape[0] - 1)
                                fc = _forecasts_matrix_to_dict(
                                    dense[idx],
                                    req_spec,
                                    trained_targets=list(warmup_spec.get("targets") or []),
                                    trained_horizons=[int(h) for h in (warmup_spec.get("horizons") or [1])],
                                )
                                hit = bool(warmed["cache_hit"])
                                tsfm_dev = _extract_device_used(warmed)

                            # Compact stage-dense lookup bundle for client_shim subprocess-local cache.
                            # For full stages (probe_positions is None): require >= _TSFM_STAGE_CACHE_MIN_ORIGINS
                            # AND deliver on a cache-hit RPC (origin 0 when warm, origin 1 when cold) so
                            # judge.py's tsfm_dropoff detector observes >=1 subsequent call and small <=15-origin
                            # stages skip .npz bundle overhead. Probe batches (>1 origin) bundle immediately.
                            should_bundle_tsfm = bool(
                                payload.get("accept_tsfm_stage_cache")
                                and (
                                    (probe_positions is not None and eff_wpos.size > 1)
                                    or (
                                        probe_positions is None
                                        and eff_wpos.size >= _TSFM_STAGE_CACHE_MIN_ORIGINS
                                        and hit
                                    )
                                )
                            )
                            if should_bundle_tsfm:
                                caller_sent_fut = bool(sub_f_2d is not None and sub_f_2d.size > 0)
                                eff_stage_fut_raw: np.ndarray | None = None
                                if use_known_future and stage_future is not None:
                                    sf_b = np.asarray(stage_future, dtype=np.float64)
                                    if sf_b.ndim == 2:
                                        sf_b = sf_b[:, :, None]
                                    if sf_b.ndim == 3 and sf_b.shape[1] > 0 and sf_b.shape[2] > 0:
                                        eff_stage_fut_raw = sf_b
                                # Determine whether broker actually consumed any unmasked future columns.
                                broker_used_fut = False
                                if eff_stage_fut_raw is not None:
                                    if detected_masked and stage_fcols_list:
                                        kept_b = [c for c in stage_fcols_list if c not in set(detected_masked)]
                                        broker_used_fut = bool(kept_b)
                                    else:
                                        broker_used_fut = True
                                if caller_sent_fut or not broker_used_fut:
                                    fut_for_fp: np.ndarray | None = None
                                    if caller_sent_fut and eff_stage_fut_raw is not None:
                                        explicit_set_b = set(explicit_masked)
                                        if submitted_fut_subset_cols is not None and stage_fcols_list:
                                            s_idx_map = {c: i for i, c in enumerate(stage_fcols_list)}
                                            keep_cols_b = [
                                                c for c in submitted_fut_subset_cols if c not in explicit_set_b
                                            ]
                                            if keep_cols_b:
                                                fut_for_fp = np.ascontiguousarray(
                                                    eff_stage_fut_raw[:, :, [s_idx_map[c] for c in keep_cols_b]],
                                                    dtype=np.float64,
                                                )
                                                if auto_nan_cols:
                                                    fut_for_fp = fut_for_fp.copy()
                                                    for ki, cname in enumerate(keep_cols_b):
                                                        if cname in auto_nan_cols:
                                                            fut_for_fp[:, :, ki] = np.nan
                                        elif (
                                            explicit_set_b
                                            and stage_fcols_list
                                            and len(stage_fcols_list) == eff_stage_fut_raw.shape[2]
                                        ):
                                            keep_idx_b = [
                                                j for j, c in enumerate(stage_fcols_list) if c not in explicit_set_b
                                            ]
                                            if keep_idx_b:
                                                fut_for_fp = np.ascontiguousarray(
                                                    eff_stage_fut_raw[:, :, keep_idx_b], dtype=np.float64
                                                )
                                                if auto_nan_cols:
                                                    fut_for_fp = fut_for_fp.copy()
                                                    for ki, orig_j in enumerate(keep_idx_b):
                                                        if stage_fcols_list[orig_j] in auto_nan_cols:
                                                            fut_for_fp[:, :, ki] = np.nan
                                        elif not explicit_set_b:
                                            if (
                                                auto_nan_cols
                                                and stage_fcols_list
                                                and len(stage_fcols_list) == eff_stage_fut_raw.shape[2]
                                            ):
                                                fut_for_fp = np.ascontiguousarray(
                                                    eff_stage_fut_raw, dtype=np.float64
                                                ).copy()
                                                for j, cname in enumerate(stage_fcols_list):
                                                    if cname in auto_nan_cols:
                                                        fut_for_fp[:, :, j] = np.nan
                                            else:
                                                fut_for_fp = eff_stage_fut_raw
                                    if matched_hist_view == "raw":
                                        hist_for_fp = stage_desc["combined_raw"]
                                    elif (
                                        matched_hist_view == "targets_only"
                                        and 0 < n_req_t_chk <= stage_desc["combined_aligned"].shape[1]
                                    ):
                                        hist_for_fp = stage_desc["combined_aligned"][:, :n_req_t_chk]
                                    else:
                                        hist_for_fp = stage_desc["combined_aligned"]
                                    caller_has_seg = bool(payload.get("caller_has_segment_id", False))
                                    seg_for_fp = stage_desc["full_seg"] if caller_has_seg else None
                                    known_tsfm_keys = {
                                        str(k) for k in (payload.get("known_tsfm_stage_cache_keys") or ())
                                    }
                                    variant_sig = hashlib.sha256(
                                        json.dumps(
                                            {
                                                "hv": matched_hist_view,
                                                "cf": caller_sent_fut,
                                                "an": sorted(auto_nan_cols),
                                                "sub": list(submitted_fut_subset_cols or ()),
                                                "em": list(explicit_masked),
                                                "empt": {
                                                    k: list(v)
                                                    for k, v in sorted(explicit_per_target_masked.items())
                                                },
                                                "seg": caller_has_seg,
                                            },
                                            sort_keys=True,
                                            separators=(",", ":"),
                                        ).encode("utf-8")
                                    ).hexdigest()[:12]
                                    tsfm_stage_cache_bundle = self._build_tsfm_stage_dense_cache_bundle(
                                        warmed=warmed,
                                        stage_positions=eff_wpos,
                                        n_fit=int(stage_desc["n_fit"]),
                                        hist_view=hist_for_fp,
                                        stage_future_for_fp=fut_for_fp,
                                        full_seg=seg_for_fp,
                                        req_spec=req_spec,
                                        warmup_spec=warmup_spec,
                                        context_length=context_length,
                                        has_future=broker_used_fut,
                                        ipc_path=ipc_path,
                                        known_keys=known_tsfm_keys,
                                        cache_key_variant=variant_sig,
                                    )
                else:
                    hist = req_arrays["history"]
                    tsfm_meta = {}
                    fc, hit = self.forecast_tsfm(
                        model_id,
                        hist,
                        payload.get("spec") or spec,
                        covariates=req_arrays.get("covariates"),
                        future_covariates=req_arrays.get("future_covariates"),
                        future_to_past_col_map=req_arrays.get("future_to_past_col_map"),
                        context_length=context_length,
                        params=params,
                        device=eff_device,
                        cache=eff_cache,
                        timeout=timeout,
                        cancel=cancel,
                        meta_out=tsfm_meta,
                    )
                    tsfm_dev = _extract_device_used(tsfm_meta)
                tsfm_result: dict[str, Any] = {"forecasts": _json_safe_forecasts(fc)}
                if tsfm_stage_cache_bundle is not None:
                    tsfm_result["tsfm_stage_dense_cache"] = tsfm_stage_cache_bundle
                    tsfm_result["ipc_file"] = tsfm_stage_cache_bundle["ipc_file"]
                gpu_wait_s, lock_wait_s, gpu_comp_s = _thread_gpu_timing_snapshot()
                warmup_wait_s = gpu_wait_s + lock_wait_s
                return {
                    "ok": True,
                    "result": tsfm_result,
                    "error": None,
                    "cache_hit": hit,
                    "warmup_wait_seconds": round(warmup_wait_s, 4),
                    "gpu_compute_seconds": round(gpu_comp_s, 4),
                    **({"warning": tsfm_warning} if tsfm_warning else {}),
                    **({"tsfm_batch1_storm": tsfm_storm_meta} if tsfm_storm_meta else {}),
                    **({"device": tsfm_dev, "device_used": tsfm_dev} if tsfm_dev else {}),
                    **({"gpu_slot_wait_seconds": round(gpu_wait_s, 4)} if gpu_wait_s > 0.0 else {}),
                    **({"warmup_lock_wait_seconds": round(lock_wait_s, 4)} if lock_wait_s > 0.0 else {}),
                }

            call_meta: dict[str, Any] = {}
            shared = self._dispatch_shared_rpc_method(
                method,
                payload,
                req_arrays,
                session_id=session_id,
                context=context,
                default_spec=spec,
                timeout=timeout,
                cancel=cancel,
                check_allowed=_check_allowed,
                meta_out=call_meta,
            )
            if shared is None:
                return {
                    "ok": False,
                    "result": None,
                    "error": f"unknown judge RPC method {method!r}",
                    "cache_hit": None,
                    **_thread_gpu_timing_payload(),
                }
            rkind, val, hit = shared
            dev_used = _extract_device_used(call_meta)
            dev_extra: dict[str, Any] = {"device": dev_used, "device_used": dev_used} if dev_used else {}
            timing_extra = _thread_gpu_timing_payload()
            if rkind == "json":
                return {"ok": True, "result": val, "error": None, "cache_hit": hit, **timing_extra, **dev_extra}
            if rkind == "pred_array":
                return {
                    "ok": True,
                    "result": _serialize_judge_prediction(val, ipc_path),
                    "error": None,
                    "cache_hit": hit,
                    **timing_extra,
                    **dev_extra,
                }
            if rkind == "pred_batch":
                return {
                    "ok": True,
                    "result": _serialize_judge_prediction_batch(val, ipc_path),
                    "error": None,
                    "cache_hit": hit,
                    **timing_extra,
                    **dev_extra,
                }
            if rkind == "artifact_out":
                miss_extra: dict[str, Any] = (
                    {"stage_dense_miss_reason": stage_dense_miss_reason}
                    if stage_dense_miss_reason
                    else {}
                )
                if isinstance(val, dict):
                    return {
                        "ok": True,
                        "result": {
                            "forecasts": _json_safe_forecasts(val),
                            "output_kind": "forecasts",
                            **miss_extra,
                        },
                        "error": None,
                        "cache_hit": hit,
                        **timing_extra,
                        **miss_extra,
                        **dev_extra,
                    }
                return {
                    "ok": True,
                    "result": _serialize_judge_prediction(
                        np.asarray(val), ipc_path, extra={"output_kind": "array", **miss_extra}
                    ),
                    "error": None,
                    "cache_hit": hit,
                    **timing_extra,
                    **miss_extra,
                    **dev_extra,
                }
            if rkind == "artifact_batch":
                val_list = list(val)
                if val_list and all(isinstance(v, dict) for v in val_list):
                    return {
                        "ok": True,
                        "result": {
                            "output_kind": "forecasts",
                            "count": len(val_list),
                            "forecasts_batch": [_json_safe_forecasts(v) for v in val_list],
                        },
                        "error": None,
                        "cache_hit": hit,
                        **timing_extra,
                        **dev_extra,
                    }
                return {
                    "ok": True,
                    "result": {
                        "output_kind": "array",
                        **_serialize_judge_prediction_batch([np.asarray(v) for v in val_list], ipc_path),
                    },
                    "error": None,
                    "cache_hit": hit,
                    **timing_extra,
                    **dev_extra,
                }
            # rkind == "tensors"
            resp_name = f"resp_{uuid.uuid4().hex[:12]}.npz"
            _save_npz_safe(ipc_path / resp_name, val)
            return {
                "ok": True,
                "result": {"result_ipc": resp_name},
                "error": None,
                "cache_hit": True,
                **timing_extra,
                **dev_extra,
            }
        except WarmupCircuitBreakerOpen as exc:
            return {
                "ok": False,
                "result": None,
                "error": f"{type(exc).__name__}: {exc}",
                "cache_hit": None,
                "circuit_breaker_open": True,
                "circuit_breaker": exc.to_dict(),
                **_thread_gpu_timing_payload(),
            }
        except Exception as exc:
            return {
                "ok": False,
                "result": None,
                "error": f"{type(exc).__name__}: {exc}",
                "cache_hit": None,
                **_thread_gpu_timing_payload(),
            }

    def _ensure_server_started_locked(self) -> int:
        if self._http_server is not None and self._http_port is not None:
            return self._http_port
        broker = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = HTTP_SOCKET_READ_TIMEOUT

            def setup(self) -> None:
                super().setup()
                with contextlib.suppress(OSError):
                    self.connection.settimeout(HTTP_SOCKET_READ_TIMEOUT)

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, status: int, body: Mapping[str, Any]) -> None:
                raw = json.dumps(body, allow_nan=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _auth_session(self) -> _HttpSession | None:
                auth = self.headers.get("Authorization", "")
                if not auth.startswith("Bearer "):
                    self._send_json(401, {"ok": False, "error": "missing Bearer token"})
                    return None
                token = auth[7:].strip()
                with broker._http_lock:
                    for reg_tok, sess in broker._http_sessions.items():
                        if hmac.compare_digest(reg_tok, token):
                            return sess
                self._send_json(401, {"ok": False, "error": "invalid Bearer token"})
                return None

            def do_GET(self) -> None:
                sess = self._auth_session()
                if sess is None:
                    return
                if sess.cancel is not None and sess.cancel.is_set():
                    self._send_json(503, {"ok": False, "error": "session cancelled"})
                    return
                if self.path == "/health":
                    self._send_json(200, {"ok": True, "device": broker.device})
                    return
                if self.path == "/v1/models":
                    _, _, _, art_store = broker._resolve_rpc_context(sess.context)
                    self._send_json(200, {
                        "ok": True,
                        "result": broker._list_available_payload(sess.context, art_store),
                    })
                    return
                if self.path == "/v1/acquired":
                    self._send_json(200, {
                        "ok": True,
                        "result": broker._list_acquired_payload(),
                    })
                    return
                self._send_json(404, {"ok": False, "error": "not found"})

            def do_POST(self) -> None:
                sess = self._auth_session()
                if sess is None:
                    return
                if sess.cancel is not None and sess.cancel.is_set():
                    self._send_json(503, {"ok": False, "error": "session cancelled"})
                    return
                if self.path != "/v1/rpc":
                    self._send_json(404, {"ok": False, "error": "not found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"ok": False, "error": "invalid Content-Length"})
                    return
                if length <= 0 or length > MAX_HTTP_BODY_BYTES:
                    self._send_json(
                        413, {"ok": False, "error": f"request body exceeds limit ({MAX_HTTP_BODY_BYTES} bytes)"}
                    )
                    return
                try:
                    raw = self.rfile.read(length)
                except TimeoutError:
                    self._send_json(408, {"ok": False, "error": "request body read timed out"})
                    return
                try:
                    req = json.loads(raw.decode("utf-8"))
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": f"invalid JSON: {exc}"})
                    return
                if not isinstance(req, Mapping):
                    self._send_json(400, {"ok": False, "error": "request body must be a JSON object"})
                    return
                status, body = broker._dispatch_http_rpc(req, sess)
                self._send_json(status, body)

        class _BrokerHTTPServer(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 128

        server = _BrokerHTTPServer(("127.0.0.1", 0), _Handler)
        self._http_server = server
        self._http_port = int(server.server_address[1])
        self._http_thread = threading.Thread(target=server.serve_forever, daemon=True, name="ecogym-model-broker-http")
        self._http_thread.start()
        return self._http_port

    def register_http_session(
        self,
        *,
        context: ModelToolsContext | None = None,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Start loopback HTTP server if needed and issue a per-session Bearer token."""

        with self._http_lock:
            port = self._ensure_server_started_locked()
            token = secrets.token_urlsafe(32)
            sess_id = f"http_{uuid.uuid4().hex[:12]}"
            self._http_sessions[token] = _HttpSession(context=context, cancel=cancel, session_id=sess_id)
            if self._default_http_token is None:
                self._default_http_token = token
            return {"url": f"http://127.0.0.1:{port}", "port": port, "token": token, "session_id": sess_id}

    def unregister_http_session(self, token: str) -> None:
        sess: _HttpSession | None = None
        with self._http_lock:
            sess = self._http_sessions.pop(token, None)
            if self._default_http_token == token:
                self._default_http_token = next(iter(self._http_sessions), None)
        if sess is not None:
            self.close_session(sess.session_id)

    def _dispatch_http_rpc(self, req: Mapping[str, Any], sess: _HttpSession) -> tuple[int, dict[str, Any]]:
        """Execute an Agent HTTP RPC strictly on caller-supplied arrays (zero host dataset access)."""

        with self._session_scope(sess.session_id):
            return self._dispatch_http_rpc_in_scope(req, sess)

    def _dispatch_http_rpc_in_scope(self, req: Mapping[str, Any], sess: _HttpSession) -> tuple[int, dict[str, Any]]:
        ctx = sess.context
        cancel = sess.cancel
        eff_device, eff_cache, _, _ = self._resolve_rpc_context(ctx)

        def _check_allowed(model_id: str, category: str | None = None) -> None:
            if ctx is not None and not ctx.is_model_allowed(model_id, category=category):
                raise PermissionError(f"model tool {model_id!r} is not enabled in this session")

        try:
            method = str(req.get("method", ""))
            raw_payload = req.get("payload")
            if raw_payload is None:
                payload: dict[str, Any] = {}
            elif isinstance(raw_payload, Mapping):
                payload = dict(raw_payload)
            else:
                raise ValueError("payload must be a JSON object")
            raw_b64 = req.get("arrays_npz_b64")
            if raw_b64 is not None and not isinstance(raw_b64, str):
                raise ValueError("arrays_npz_b64 must be a base64 string")
            arrays = _decode_npz_b64(raw_b64) if raw_b64 else {}

            if method == "forecast_tsfm_batch":
                if "history" not in arrays or "origin_indices" not in arrays:
                    return 400, {
                        "ok": False,
                        "error": "HTTP broker forecast_tsfm_batch requires explicit 'history' and 'origin_indices'",
                    }
                model_id = str(payload["model_id"])
                _check_allowed(model_id, category="pretrained")
                http_tsfm_b_meta: dict[str, Any] = {}
                fut_hb = arrays.get("future_covariates")
                if fut_hb is None:
                    fut_hb = arrays.get("future")
                fcs_hb, hit_hb = self.forecast_tsfm_batch(
                    model_id,
                    arrays["history"],
                    payload.get("spec") or {},
                    arrays["origin_indices"],
                    covariates=arrays.get("covariates"),
                    future_covariates=fut_hb,
                    future_to_past_col_map=arrays.get("future_to_past_col_map"),
                    future_aligned_to_origins=bool(payload.get("future_aligned_to_origins", False)),
                    segment_id=arrays.get("segment_id"),
                    context_length=int(payload.get("context_length", 512)),
                    params=payload.get("params") or {},
                    device=eff_device,
                    cache=eff_cache,
                    cancel=cancel,
                    session_id=sess.session_id,
                    meta_out=http_tsfm_b_meta,
                )
                tsfm_dev_hb = _extract_device_used(http_tsfm_b_meta)
                gpu_wait_hb, lock_wait_hb, gpu_comp_hb = _thread_gpu_timing_snapshot()
                warmup_wait_hb = gpu_wait_hb + lock_wait_hb
                return 200, {
                    "ok": True,
                    "result": {
                        "forecasts_batch": [_json_safe_forecasts(fc_i) for fc_i in fcs_hb],
                        "count": len(fcs_hb),
                        "cache_hits": int(http_tsfm_b_meta.get("cache_hits", 0)),
                        "cache_misses": int(http_tsfm_b_meta.get("cache_misses", 0)),
                    },
                    "cache_hit": hit_hb,
                    "warmup_wait_seconds": round(warmup_wait_hb, 4),
                    "gpu_compute_seconds": round(gpu_comp_hb, 4),
                    **({"device": tsfm_dev_hb, "device_used": tsfm_dev_hb} if tsfm_dev_hb else {}),
                    **({"gpu_slot_wait_seconds": round(gpu_wait_hb, 4)} if gpu_wait_hb > 0.0 else {}),
                }

            if method == "forecast_tsfm":
                if payload.get("source") == "raw_history" or "history" not in arrays:
                    return 400, {
                        "ok": False,
                        "error": "HTTP broker accepts only explicit caller-supplied visible 'history' arrays",
                    }
                model_id = str(payload["model_id"])
                _check_allowed(model_id, category="pretrained")
                http_tsfm_meta: dict[str, Any] = {}
                fc, hit = self.forecast_tsfm(
                    model_id,
                    arrays["history"],
                    payload.get("spec") or {},
                    covariates=arrays.get("covariates"),
                    future_covariates=arrays.get("future_covariates"),
                    future_to_past_col_map=arrays.get("future_to_past_col_map"),
                    context_length=int(payload.get("context_length", 512)),
                    params=payload.get("params") or {},
                    device=eff_device,
                    cache=eff_cache,
                    cancel=cancel,
                    meta_out=http_tsfm_meta,
                )
                tsfm_dev = _extract_device_used(http_tsfm_meta)
                gpu_wait_h, lock_wait_h, gpu_comp_h = _thread_gpu_timing_snapshot()
                warmup_wait_h = gpu_wait_h + lock_wait_h
                return 200, {
                    "ok": True,
                    "result": {"forecasts": _json_safe_forecasts(fc)},
                    "cache_hit": hit,
                    "warmup_wait_seconds": round(warmup_wait_h, 4),
                    "gpu_compute_seconds": round(gpu_comp_h, 4),
                    **({"device": tsfm_dev, "device_used": tsfm_dev} if tsfm_dev else {}),
                    **({"gpu_slot_wait_seconds": round(gpu_wait_h, 4)} if gpu_wait_h > 0.0 else {}),
                }

            http_meta: dict[str, Any] = {}
            eff_http_timeout = DEFAULT_HTTP_RPC_TIMEOUT
            if ctx is not None:
                raw_ctx_to = getattr(ctx, "tool_call_seconds", DEFAULT_HTTP_RPC_TIMEOUT)
                if isinstance(raw_ctx_to, (int, float)) and math.isfinite(float(raw_ctx_to)) and float(raw_ctx_to) > 0:
                    eff_http_timeout = min(DEFAULT_HTTP_RPC_TIMEOUT, float(raw_ctx_to))
            shared = self._dispatch_shared_rpc_method(
                method,
                payload,
                arrays,
                session_id=sess.session_id,
                context=ctx,
                default_spec=None,
                timeout=eff_http_timeout,
                cancel=cancel,
                check_allowed=_check_allowed,
                meta_out=http_meta,
                enforce_train_budget=True,
            )
            if shared is None:
                return 400, {"ok": False, "error": f"unsupported RPC method {method!r}", **_thread_gpu_timing_payload()}
            rkind, val, hit = shared
            http_dev = _extract_device_used(http_meta)
            http_dev_extra: dict[str, Any] = {"device": http_dev, "device_used": http_dev} if http_dev else {}
            http_timing_extra = _thread_gpu_timing_payload()
            if rkind == "json":
                body: dict[str, Any] = {"ok": True, "result": val, **http_timing_extra, **http_dev_extra}
                if hit is not None:
                    body["cache_hit"] = hit
                return 200, body
            if rkind == "pred_array":
                return 200, {
                    "ok": True,
                    "result": {},
                    "arrays_npz_b64": _encode_npz_b64({"predictions": val}),
                    "cache_hit": hit,
                    **http_timing_extra,
                    **http_dev_extra,
                }
            if rkind == "pred_batch":
                body = {
                    "ok": True,
                    "result": {"count": len(val)},
                    "cache_hit": hit,
                    **http_timing_extra,
                    **http_dev_extra,
                }
                if val:
                    body["arrays_npz_b64"] = _encode_npz_b64({f"pred_{i}": p for i, p in enumerate(val)})
                return 200, body
            if rkind == "artifact_out":
                if isinstance(val, dict):
                    return 200, {
                        "ok": True,
                        "result": {"forecasts": _json_safe_forecasts(val), "output_kind": "forecasts"},
                        "cache_hit": hit,
                        **http_timing_extra,
                        **http_dev_extra,
                    }
                return 200, {
                    "ok": True,
                    "result": {"output_kind": "array"},
                    "arrays_npz_b64": _encode_npz_b64({"predictions": np.asarray(val)}),
                    "cache_hit": hit,
                    **http_timing_extra,
                    **http_dev_extra,
                }
            if rkind == "artifact_batch":
                val_list = list(val)
                if val_list and all(isinstance(v, dict) for v in val_list):
                    return 200, {
                        "ok": True,
                        "result": {
                            "output_kind": "forecasts",
                            "count": len(val_list),
                            "forecasts_batch": [_json_safe_forecasts(v) for v in val_list],
                        },
                        "cache_hit": hit,
                        **http_timing_extra,
                        **http_dev_extra,
                    }
                body_ab: dict[str, Any] = {
                    "ok": True,
                    "result": {"output_kind": "array", "count": len(val_list)},
                    "cache_hit": hit,
                    **http_timing_extra,
                    **http_dev_extra,
                }
                if val_list:
                    body_ab["arrays_npz_b64"] = _encode_npz_b64(
                        {f"pred_{i}": np.asarray(p) for i, p in enumerate(val_list)}
                    )
                return 200, body_ab
            # rkind == "tensors"
            return 200, {
                "ok": True,
                "result": {},
                "arrays_npz_b64": _encode_npz_b64(val),
                "cache_hit": True,
                **http_timing_extra,
                **http_dev_extra,
            }
        except PermissionError as exc:
            return 403, {"ok": False, "error": str(exc), **_thread_gpu_timing_payload()}
        except (ArtifactError, KeyError, ValueError, zipfile.BadZipFile, EOFError) as exc:
            return 400, {"ok": False, "error": f"{type(exc).__name__}: {exc}", **_thread_gpu_timing_payload()}
        except Exception as exc:
            if cancel is not None and cancel.is_set():
                return 503, {"ok": False, "error": "session cancelled", **_thread_gpu_timing_payload()}
            return 500, {"ok": False, "error": f"{type(exc).__name__}: {exc}", **_thread_gpu_timing_payload()}


def get_model_broker(
    *,
    device: str = "auto",
    cache: ModelCache | None = None,
    artifacts: ArtifactStore | None = None,
    python_executable: Path | str | None = None,
) -> ModelBroker:
    """Return the process-wide shared ``ModelBroker``, creating it lazily on first use."""

    global _GLOBAL_BROKER
    with _GLOBAL_BROKER_LOCK:
        if _GLOBAL_BROKER is None or _GLOBAL_BROKER._closed:
            _GLOBAL_BROKER = ModelBroker(
                device=device,
                cache=cache,
                artifacts=artifacts,
                python_executable=python_executable,
            )
        return _GLOBAL_BROKER


def has_active_model_broker_sessions() -> bool:
    """Return True if the process-wide shared ``ModelBroker`` currently has any live HTTP sessions."""

    with _GLOBAL_BROKER_LOCK:
        broker = _GLOBAL_BROKER
    if broker is None or broker._closed:
        return False
    with broker._http_lock:
        return bool(broker._http_sessions)


def recycle_global_broker_workers() -> dict[str, int]:
    """Recycle warm resident/sandbox workers on the global ``ModelBroker`` after package installation."""

    with _GLOBAL_BROKER_LOCK:
        broker = _GLOBAL_BROKER
    if broker is None or broker._closed:
        return {"resident_recycled": 0, "resident_deferred": 0, "sandbox_recycled": 0, "sandbox_deferred": 0}
    return broker.recycle_workers_after_package_install()


def shutdown_model_broker() -> None:
    """Cleanly terminate the resident model worker and loopback HTTP server (frees GPU VRAM)."""

    global _GLOBAL_BROKER
    with _GLOBAL_BROKER_LOCK:
        broker = _GLOBAL_BROKER
        _GLOBAL_BROKER = None
    if broker is not None:
        broker.close()


atexit.register(shutdown_model_broker)

__all__ = [
    "BROKER_AUTH_FILE_ENV",
    "BROKER_TOKEN_ENV",
    "BROKER_URL_ENV",
    "DEFAULT_HTTP_RPC_TIMEOUT",
    "DEFAULT_MAX_TSFM_COVARIATES",
    "HTTP_SOCKET_READ_TIMEOUT",
    "INLINE_IPC_MAX_BYTES",
    "IPC_DIRNAME",
    "MAX_HTTP_BODY_BYTES",
    "MAX_HTTP_CUSTOM_FIT_TIMEOUT",
    "MAX_IPC_NPZ_BYTES",
    "MAX_IPC_UNCOMPRESSED_BYTES",
    "MAX_IPC_ZIP_ENTRIES",
    "WARMUP_FAILURE_TTL",
    "WARMUP_TIMEOUT_FAILURE_TTL",
    "WARMUP_TIMEOUT_MAX_FAILURE_TTL",
    "ModelBroker",
    "WarmupCircuitBreakerOpen",
    "drain_stream_bounded",
    "get_model_broker",
    "has_active_model_broker_sessions",
    "kill_process_tree",
    "recycle_global_broker_workers",
    "shutdown_model_broker",
    "verify_cross_batch_independence",
    "write_broker_auth_file",
]
