"""Host-wide concurrency governor for sandboxed predictor judge subprocesses.

Outer evolution loops limit concurrent episodes, while each episode's local tools,
template screening, template attribution and sealed verification can all launch
judge subprocesses concurrently. A shared host-level governor caps active judge
subprocesses across the whole process so low-load settings actually hold.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager


class SlotCancelled(RuntimeError):
    """Raised when a caller's cancellation event fires while waiting for a compute slot."""


def _default_limit() -> int:
    raw = os.environ.get("ECOGYM_MAX_JUDGES", "").strip()
    if raw.isascii() and raw.isdigit() and int(raw) > 0:
        return int(raw)
    cpus = os.cpu_count() or 2
    return max(2, min(4, cpus))


def _default_gpu_limit() -> int:
    raw = os.environ.get("ECOGYM_MAX_GPU_JOBS", "").strip()
    if raw.isascii() and raw.isdigit() and int(raw) > 0:
        return int(raw)
    return 1


def _default_cpu_model_limit() -> int:
    raw = os.environ.get("ECOGYM_MAX_CPU_MODEL_JOBS", "").strip()
    if raw.isascii() and raw.isdigit() and int(raw) > 0:
        return int(raw)
    cpus = os.cpu_count() or 2
    return max(2, min(4, cpus))


class ComputeGovernor:
    """Reconfigurable, cancel-aware host concurrency gate for judge subprocesses."""

    def __init__(self, limit: int | None = None) -> None:
        self._cond = threading.Condition()
        self._capacity = max(1, int(limit)) if limit is not None else _default_limit()
        self._configured = False
        self._in_use = 0
        self._peak = 0
        self._held: dict[int, list[list[bool]]] = {}

    @property
    def capacity(self) -> int:
        with self._cond:
            return self._capacity

    @property
    def peak(self) -> int:
        with self._cond:
            return self._peak

    @property
    def in_use(self) -> int:
        with self._cond:
            return self._in_use

    def configure(self, limit: int) -> None:
        """Update the concurrent slot cap dynamically (never blocks active holders)."""

        cap = max(1, int(limit))
        with self._cond:
            self._capacity = cap
            self._configured = False
            self._cond.notify_all()

    def configure_min(self, limit: int, *, ceiling: int | None = None) -> int:
        """Set the slot cap on first explicit configuration, then monotonically raise without shrinking
        below an already-configured higher limit (always bounded by ``ceiling`` when provided)."""

        desired = max(1, int(limit))
        cap_ceiling = max(1, int(ceiling)) if ceiling is not None else None
        with self._cond:
            target = max(self._capacity, desired) if self._configured else desired
            if cap_ceiling is not None:
                target = min(target, cap_ceiling)
            self._capacity = max(1, target)
            self._configured = True
            self._cond.notify_all()
            return self._capacity

    @contextmanager
    def slot(
        self,
        cancel: threading.Event | None = None,
        timeout: float | None = None,
    ) -> Iterator[None]:
        deadline: float | None = None
        timeout_val = 0.0
        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                raise ValueError(f"timeout must be a non-negative finite number of seconds, got {timeout!r}")
            timeout_val = float(timeout)
            if not math.isfinite(timeout_val) or timeout_val < 0.0:
                raise ValueError(f"timeout must be a non-negative finite number of seconds, got {timeout!r}")
            deadline = time.monotonic() + timeout_val
        tid = threading.get_ident()
        token = [True]
        with self._cond:
            while self._in_use >= self._capacity:
                if cancel is not None and cancel.is_set():
                    raise SlotCancelled("cancelled while waiting for a judge slot")
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError(
                            f"timed out after {timeout_val:.2f}s waiting for a compute slot "
                            f"(in_use={self._in_use}, capacity={self._capacity})"
                        )
                    wait_s = min(0.2, remaining)
                else:
                    wait_s = 0.2
                self._cond.wait(timeout=wait_s)
            if cancel is not None and cancel.is_set():
                raise SlotCancelled("cancelled while acquiring a judge slot")
            self._in_use += 1
            self._held.setdefault(tid, []).append(token)
            if self._in_use > self._peak:
                self._peak = self._in_use
        try:
            yield
        finally:
            with self._cond:
                stack = self._held.get(tid)
                if stack:
                    for idx in range(len(stack) - 1, -1, -1):
                        if stack[idx] is token:
                            stack.pop(idx)
                            break
                    if not stack:
                        self._held.pop(tid, None)
                if token[0]:
                    token[0] = False
                    self._in_use = max(0, self._in_use - 1)
                    self._cond.notify()

    @contextmanager
    def yield_slot(
        self,
        cancel: threading.Event | None = None,
        timeout: float | None = None,
    ) -> Iterator[None]:
        """Temporarily release a slot held by the current thread and re-acquire it on exit.

        Used by a judge waiting on an external GPU/model broker call so sleeping predictor
        subprocesses never starve other CPU judges. Safe no-op if the current thread does
        not currently hold a slot (e.g. direct test invocations).
        """

        timeout_val: float | None = None
        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                raise ValueError(f"timeout must be a non-negative finite number of seconds, got {timeout!r}")
            timeout_val = float(timeout)
            if not math.isfinite(timeout_val) or timeout_val < 0.0:
                raise ValueError(f"timeout must be a non-negative finite number of seconds, got {timeout!r}")
        tid = threading.get_ident()
        token: list[bool] | None = None
        with self._cond:
            stack = self._held.get(tid)
            if stack:
                for entry in reversed(stack):
                    if entry[0]:
                        token = entry
                        break
            if token is not None:
                token[0] = False
                self._in_use = max(0, self._in_use - 1)
                self._cond.notify()
        if token is None:
            yield
            return
        body_exc = False
        try:
            yield
        except BaseException:
            body_exc = True
            raise
        finally:
            reacquire_deadline = (time.monotonic() + timeout_val) if timeout_val is not None else None
            with self._cond:
                if cancel is not None and cancel.is_set():
                    if not body_exc:
                        raise SlotCancelled("cancelled while reacquiring a judge slot")
                else:
                    reacquire = True
                    while self._in_use >= self._capacity:
                        if cancel is not None and cancel.is_set():
                            reacquire = False
                            if not body_exc:
                                raise SlotCancelled("cancelled while reacquiring a judge slot")
                            break
                        if reacquire_deadline is not None:
                            remaining = reacquire_deadline - time.monotonic()
                            if remaining <= 0.0:
                                reacquire = False
                                if not body_exc:
                                    raise TimeoutError(
                                        f"timed out after {timeout_val:.2f}s reacquiring a compute slot "
                                        f"(in_use={self._in_use}, capacity={self._capacity})"
                                    )
                                break
                            wait_s = min(0.2, remaining)
                        else:
                            wait_s = 0.2
                        self._cond.wait(timeout=wait_s)
                    if reacquire and cancel is not None and cancel.is_set():
                        reacquire = False
                        if not body_exc:
                            raise SlotCancelled("cancelled while reacquiring a judge slot")
                    if reacquire:
                        self._in_use += 1
                        token[0] = True
                        if self._in_use > self._peak:
                            self._peak = self._in_use


_GOVERNOR = ComputeGovernor()
_GPU_GOVERNOR = ComputeGovernor(limit=_default_gpu_limit())
_CPU_MODEL_GOVERNOR = ComputeGovernor(limit=_default_cpu_model_limit())


def judge_governor() -> ComputeGovernor:
    """Return the process-wide judge concurrency governor."""

    return _GOVERNOR


def gpu_governor() -> ComputeGovernor:
    """Return the process-wide GPU/accelerator concurrency governor (default capacity 1)."""

    return _GPU_GOVERNOR


def cpu_model_governor() -> ComputeGovernor:
    """Return the process-wide lightweight CPU model-tool concurrency governor."""

    return _CPU_MODEL_GOVERNOR


def configure_gpu_limit(limit: int) -> None:
    """Set the host-wide GPU job cap unless pinned by ``ECOGYM_MAX_GPU_JOBS``."""

    raw = os.environ.get("ECOGYM_MAX_GPU_JOBS", "").strip()
    if raw.isascii() and raw.isdigit() and int(raw) > 0:
        _GPU_GOVERNOR.configure(int(raw))
        return
    _GPU_GOVERNOR.configure(max(1, int(limit)))


def configure_judge_limit(limit: int) -> None:
    """Set the host-wide judge cap unless pinned by ``ECOGYM_MAX_JUDGES``: monotonically raises to at least
    ``min(limit, cpus)`` without shrinking below an already higher configured limit, and never exceeds the
    machine's CPU count.

    A judge runs one single-threaded program against wall-clock limits (``Limits``: 30 s a forecast, 900 s in all).
    More judges than CPUs only slow every one down until those limits fail programs that pass on an idle machine.
    In evo:173a8ea6a062 (32 episodes on a 12-CPU Mac) the first 32 episodes ended together and were judged together:
    fits took 9-26 s instead of 2.4-3.1 s, and 9 of 31 unchanged start templates timed out, scoring down to -0.74
    where the same program on the same task scored +0.17 to +0.27 when judged later. Runs of 16 or fewer
    concurrent episodes had no such timeouts. Starting a second lower-concurrency run in the same process must not
    shrink the shared process-wide cap underneath an already running higher-concurrency run."""

    raw = os.environ.get("ECOGYM_MAX_JUDGES", "").strip()
    if raw.isascii() and raw.isdigit() and int(raw) > 0:
        _GOVERNOR.configure(int(raw))
        return
    cpus = max(1, os.cpu_count() or 2)
    _GOVERNOR.configure_min(min(int(limit), cpus), ceiling=cpus)


__all__ = [
    "ComputeGovernor",
    "SlotCancelled",
    "configure_gpu_limit",
    "configure_judge_limit",
    "cpu_model_governor",
    "gpu_governor",
    "judge_governor",
]
