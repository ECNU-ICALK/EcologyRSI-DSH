"""The judge: run a submitted predictor on a stage it has never seen, then score it.

For stage S of a single-episode task the predictor is fitted on every row of
the episode before S starts, then receives S one time step at a time (rows
are dense; missing values are nulls). After each row of S it is asked for its
forecasts, regardless of whether that origin has the future labels for scoring.
Scores are the bench's own: per-cell skill against the fit-selected naive
baseline on S's eligible origins, -1 for missing forecasts, forecasts clipped
to the targets' physical bounds, a day-block bootstrap interval.

The predictor runs in the program sandbox (no network, reads only its own
directory); hidden values exist only in this process and the pipe.

Every run gets a fresh copy of the program (``run_predictor``): what a run
writes into its directory never reaches the stored program, so a program
judged again later (a sealed check, a re-judged submission) is byte for byte
the one its digest names. A watchdog holds the run to its total time and to
``cancel`` even where the host blocks writing to a program that stopped
reading its input: it kills the program's whole process group.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from ..evaluation.gates import objective_interval
from ..evaluation.harness import Bench, Evaluation, StageData
from ..protocol.baselines import baseline_values
from ..protocol.origins import blocks, eligible
from ..protocol.partitions import SEALED_STAGES, Partitions
from ..protocol.views import SealedAccess, open_stage
from ..solvers.base import Genome
from .agent import Cancelled
from .governor import SlotCancelled, judge_governor
from .sandbox import Runtime, confine_program, prepare_workspace_tree, scratch_root, thread_limits

JUDGE_PROTOCOL = "causal_stream/2"
JUDGE_PROTOCOL_MODELS = "causal_stream/3"
DEFAULT_TOOL_CALL_SECONDS = 300.0
DEFAULT_TSFM_WARMUP_SECONDS = 600.0
PRE_LOCAL_STAGE = "calibration_pre"
PRE_FIT_SHARE = 0.55
PRE_MIN_BLOCKS = 4
RUNNER = "_ecogym_runner.py"
WRITE_GRACE = 5.0  # seconds past the total deadline before the watchdog kills a program the host cannot reach
CLOSE_SECONDS = 10.0  # a finished run's program gets this long to exit after "end"
REPLY_LIMIT = 1_000_000  # bytes of one reply line; longer ones are an error
REPLY_QUEUE = 64  # replies read ahead of the judge; a program that floods its output waits
# A judged program's numeric threads: fixed, so no score depends on how hot the machine may run. One: these
# programs fit small models, and with two a template's judging took 1.4–1.8 times as long and 3.6–4.6 times the
# CPU (waiting OpenMP threads spin), for the same score to the last digit (2026-11-05, the 2fb9cb template, two
# tasks judged twice each way).
JUDGE_THREADS = 1
EPOCH = np.datetime64("1899-12-30T00:00")
STEP_UNITS = {"1h": "h", "1d": "D"}
_PRE_STAGE_LOCK = threading.Lock()


def judge_protocol_for(model_tools_enabled: bool) -> str:
    """Return the active judge protocol string for Mode A (``False``) or Mode B (``True``)."""

    return JUDGE_PROTOCOL_MODELS if model_tools_enabled else JUDGE_PROTOCOL


@dataclass(frozen=True, slots=True)
class Limits:
    fit_seconds: float = 600.0
    forecast_seconds: float = 60.0  # one forecast
    total_seconds: float = 1800.0  # fit plus the whole stream
    max_error_share: float = 0.2

    def __post_init__(self) -> None:
        for name, val in (
            ("fit_seconds", self.fit_seconds),
            ("forecast_seconds", self.forecast_seconds),
            ("total_seconds", self.total_seconds),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be a positive finite number of seconds")
        if (
            isinstance(self.max_error_share, bool)
            or not isinstance(self.max_error_share, (int, float))
            or not math.isfinite(self.max_error_share)
            or not (0.0 <= self.max_error_share <= 1.0)
        ):
            raise ValueError("max_error_share must lie in [0, 1]")


@dataclass(frozen=True, slots=True, eq=False)
class Stream:
    stage: str
    columns: tuple[str, ...]
    fit_time: np.ndarray
    fit_values: np.ndarray
    time: np.ndarray
    values: np.ndarray
    ask: np.ndarray  # stream positions scored by the host, never sent to the predictor
    future_columns: tuple[str, ...] = ()
    fit_future: np.ndarray | None = None  # (T_fit, max_h, C_fut), NaN when t + h >= fit_end
    stage_future: np.ndarray | None = None  # (T_stage, max_h, C_fut), NaN when t + h >= stage_end


@dataclass(frozen=True, slots=True, eq=False)
class ProbeScenario:
    """One counterfactual probe perturbation group evaluated inside ``run_predictor_scenarios``."""

    ask: np.ndarray  # sorted indices into base_stream.time
    stage_future: np.ndarray | None = None  # (T_stage, max_h, C_fut), same length as base_stream.time


def episode_of(bench: Bench) -> str:
    if len(bench.task.episodes) != 1:
        raise ValueError(f"{bench.task.id}: the judge supports single-episode tasks")
    return bench.task.episodes[0]


def visible_columns(bench: Bench) -> tuple[str, ...]:
    """Targets first, then every column whose role the task admits as an input."""

    task, frame = bench.task, bench.frame
    excluded = {task.strata_column} if task.strata_column else set()
    inputs = sorted(
        name for name, spec in frame.specs.items()
        if spec.role in task.exogenous_roles
        and spec.role != "audit"
        and name not in excluded
        and name not in task.target_names
    )
    return (*task.target_names, *inputs)


def future_columns(bench: Bench) -> tuple[str, ...]:
    """Sorted 1D and 3D vintage columns admitted by ``task.known_future_roles`` (never targets/audit/outcome)."""

    task, frame = bench.task, bench.frame
    if not task.known_future_roles:
        return ()
    allowed = set(task.known_future_roles) - {"audit", "outcome"}
    excluded = set(task.target_names)
    if task.strata_column:
        excluded.add(task.strata_column)
    found: set[str] = set()
    for name, spec in frame.specs.items():
        if spec.role in allowed and name not in excluded:
            found.add(name)
    for name, spec in frame.vintage_specs.items():
        if spec.role in allowed and name not in excluded:
            found.add(name)
    return tuple(sorted(found))


def extract_future_tensor(
    bench: Bench,
    episode: str,
    origin_mask: np.ndarray,
    boundary_end: int,
    fcols: Sequence[str],
) -> np.ndarray:
    """Build ``(T_origins, max_h, C_fut)`` known-future array, strictly NaN whenever ``t + h >= boundary_end``."""

    frame = bench.frame
    max_h = bench.task.max_horizon
    rows = frame.episode_rows(episode)
    times = frame.time[rows]
    ep_len = int(times.shape[0])
    origin_idx = np.flatnonzero(origin_mask)
    out = np.full((origin_idx.size, max_h, len(fcols)), np.nan, dtype=np.float64)
    if origin_idx.size == 0 or not fcols:
        return out
    origin_times = times[origin_idx]
    for h in range(1, max_h + 1):
        target_idx = origin_idx + h
        ok = (target_idx < ep_len) & ((origin_times + h) < boundary_end)
        if not np.any(ok):
            continue
        for c_idx, col in enumerate(fcols):
            if col in frame.vintages:
                vintage = frame.vintages[col][rows]
                if h <= vintage.shape[1]:
                    out[ok, h - 1, c_idx] = vintage[origin_idx[ok], h - 1]
            else:
                out[ok, h - 1, c_idx] = frame.columns[col][rows][target_idx[ok]]
    return out


def timestamps(steps: np.ndarray, step: str) -> np.ndarray:
    return EPOCH + steps.astype(np.int64).astype(f"timedelta64[{STEP_UNITS[step]}]")


def iso(steps: np.ndarray, step: str) -> list[str]:
    return [str(item) for item in np.datetime_as_string(timestamps(steps, step), unit="m")]


def predictor_spec(bench: Bench) -> dict[str, Any]:
    task, frame = bench.task, bench.frame
    out: dict[str, Any] = {
        "task": task.id,
        "title": task.title,
        "targets": list(task.target_names),
        "horizons": list(task.horizons),
        "step": frame.step,
        "season_steps": task.season_steps,
        "history_steps": task.history_steps,
        "baselines": dict(bench.baselines.kinds),
        "bounds": {target.name: [target.lo, target.hi] for target in task.targets},
        "columns": [{"name": name, "role": frame.specs[name].role, "unit": frame.specs[name].unit,
                     "label": frame.specs[name].label, "target": name in task.target_names}
                    for name in visible_columns(bench)],
    }
    fcols = future_columns(bench)
    if fcols:
        out["known_future_columns"] = list(fcols)
        out["known_future_specs"] = [
            {
                "name": name,
                "role": (frame.specs[name] if name in frame.specs else frame.vintage_specs[name]).role,
                "unit": (frame.specs[name] if name in frame.specs else frame.vintage_specs[name]).unit,
                "label": (frame.specs[name] if name in frame.specs else frame.vintage_specs[name]).label,
                "vintage": name in frame.vintages,
            }
            for name in fcols
        ]
    if task.future_pairings:
        out["future_pairings"] = dict(task.future_pairings)
    return out


def _calibration_pre_split(
    bench: Bench, rows: np.ndarray, times: np.ndarray, in_fit: np.ndarray,
) -> tuple[int, int] | None:
    """Compute ``(fit_last, pre_start)`` in ``calibration_fit``, snapping episodic wells to whole-well bounds."""

    min_fit_rows = max(30, bench.task.history_steps + bench.task.max_horizon)
    min_pre_rows = bench.task.max_horizon + max(12, bench.task.block_steps * PRE_MIN_BLOCKS)
    embargo = int(bench.task.protocol.embargo)

    # Detect episodic segment-structured series (e.g. short trajectories separated by all-NaN gaps)
    # so calibration_fit_prefix and calibration_pre never slice through the middle of a contiguous segment.
    target_names = [name for name in bench.task.target_names if name in bench.frame.columns]
    if target_names and in_fit.size >= min_fit_rows + min_pre_rows:
        target_mat = np.column_stack([bench.frame.columns[name][rows][in_fit] for name in target_names])
        any_fin = np.any(np.isfinite(target_mat), axis=1)
        runs: list[tuple[int, int]] = []
        gaps: list[int] = []
        r_start: int | None = None
        for idx, ok in enumerate(any_fin):
            if ok:
                if r_start is None:
                    if runs:
                        gaps.append(idx - runs[-1][1] - 1)
                    r_start = idx
            elif r_start is not None:
                runs.append((r_start, idx - 1))
                r_start = None
        if r_start is not None:
            runs.append((r_start, int(any_fin.size) - 1))
        if len(runs) >= 4 and len(gaps) >= 3:
            run_lens = [b - a + 1 for a, b in runs]
            if float(np.median(gaps)) >= 2.0 and float(np.median(run_lens)) <= 30.0:
                target_k = max(1, min(len(runs) - 1, math.floor(len(runs) * PRE_FIT_SHARE + 0.5)))
                candidates = sorted(
                    range(1, len(runs)),
                    key=lambda k: (abs(k - target_k), -k),
                )
                for k in candidates:
                    end_idx = runs[k - 1][1]
                    next_start_idx = runs[k][0]
                    fit_last_c = int(times[in_fit[end_idx]])
                    pre_start_c = int(times[in_fit[next_start_idx]])
                    if pre_start_c < fit_last_c + embargo:
                        continue
                    prefix_rows = end_idx + 1
                    pre_rows = int(np.count_nonzero(times[in_fit] >= pre_start_c))
                    if prefix_rows >= min_fit_rows and pre_rows >= min_pre_rows:
                        return fit_last_c, pre_start_c

    cut = int(in_fit.size * PRE_FIT_SHARE)
    if cut < min_fit_rows:
        return None
    fit_last = int(times[in_fit[cut - 1]])
    pre_start = fit_last + embargo
    in_pre = in_fit[times[in_fit] >= pre_start]
    if in_pre.size < min_pre_rows:
        return None
    return fit_last, pre_start


def calibration_pre_stage(bench: Bench) -> tuple[tuple[int, int], StageData] | None:
    """Causal pre-check fold carved from the second portion of calibration_fit, fitted on the earlier prefix.

    Returns ``((start, end), StageData)`` when ``calibration_fit`` has enough history rows and calendar blocks
    after an embargo gap; ``None`` on short synthetic or minimal-history tasks.
    """

    episode = episode_of(bench)
    fit_start, fit_end = bench.partitions.intervals["calibration_fit"][episode]
    rows = bench.frame.episode_rows(episode)
    times = bench.frame.time[rows]
    in_fit = np.flatnonzero((times >= fit_start) & (times < fit_end))
    split = _calibration_pre_split(bench, rows, times, in_fit)
    if split is None:
        return None
    _fit_last, pre_start = split
    in_pre = in_fit[times[in_fit] >= pre_start]
    if in_pre.size < bench.task.max_horizon + max(12, bench.task.block_steps * PRE_MIN_BLOCKS):
        return None
    interval = (int(times[in_pre[0]]), int(times[in_pre[-1]]) + 1)
    with _PRE_STAGE_LOCK:
        if PRE_LOCAL_STAGE in bench._stages:
            return interval, bench._stages[PRE_LOCAL_STAGE]
        intervals = {**bench.partitions.intervals, PRE_LOCAL_STAGE: {episode: interval}}
        stage_rows = {**bench.partitions.rows, PRE_LOCAL_STAGE: {episode: int(in_pre.size)}}
        parts = Partitions(bench.task.id, intervals, stage_rows, bench.partitions.calendar, bench.partitions.evidence,
                           "pre")
        opened = open_stage(bench.frame, parts, bench.task, PRE_LOCAL_STAGE)
        origins = opened.take(eligible(opened, bench.task))
        if origins.size == 0:
            return None
        stage_blocks = blocks(origins.time, bench.task.block_steps)
        if np.unique(stage_blocks).size < PRE_MIN_BLOCKS:
            return None
        cells = bench.task.cells
        observed = np.stack([origins.label(cell.target, cell.horizon) for cell in cells])
        naive = baseline_values(origins, bench.task, bench.baselines)
        strata: np.ndarray | None = None
        if bench.task.strata_column and bench.task.strata_column in bench.frame.columns:
            strata = np.stack(
                [
                    origins.audit(bench.task.strata_column, h=cell.horizon, mode=bench.task.strata_mode)
                    for cell in cells
                ]
            )
        data = StageData(
            name=PRE_LOCAL_STAGE,
            origins=origins,
            cells=cells,
            observed=observed,
            baseline=np.stack([naive[cell.key] for cell in cells]),
            blocks=stage_blocks,
            scales=np.array([bench.scales[cell.target] for cell in cells]),
            weights=np.array([bench.task.cell_weight(cell) for cell in cells]),
            strata=strata,
        )
        bench._stages[PRE_LOCAL_STAGE] = data
        return interval, data


def calibration_fit_prefix_data(bench: Bench) -> dict[str, Any]:
    """Extract the zero-leakage ``calibration_fit_prefix`` training data for standalone models.

    Strictly limits rows to ``times <= fit_last`` (earlier than ``calibration_pre`` and its embargo gap),
    falling back to full ``calibration_fit`` ONLY when ``calibration_pre_stage(bench)`` is ``None``.
    Never exposes ``calibration_pre``, ``calibration_uq``, ``model_selection``, ``validation``, or ``final_test``.
    """

    episode = episode_of(bench)
    fit_start, fit_end = bench.partitions.intervals["calibration_fit"][episode]
    rows = bench.frame.episode_rows(episode)
    times = bench.frame.time[rows]
    in_fit = np.flatnonzero((times >= fit_start) & (times < fit_end))
    pre_built = calibration_pre_stage(bench)
    if pre_built is not None and in_fit.size > 0:
        pre_interval, _ = pre_built
        split = _calibration_pre_split(bench, rows, times, in_fit)
        if split is not None:
            fit_last = split[0]
        else:
            cut = max(1, int(in_fit.size * PRE_FIT_SHARE))
            fit_last = int(times[in_fit[cut - 1]])
        cutoff = min(fit_last, int(pre_interval[0]) - int(bench.task.protocol.embargo))
        keep = (times >= fit_start) & (times <= cutoff)
        pre_start: int | None = int(pre_interval[0])
        has_pre = True
    else:
        keep = (times >= fit_start) & (times < fit_end)
        pre_start = None
        has_pre = False
    for forbidden_stage in ("calibration_uq", "model_selection", "validation", "final_test"):
        stage_intervals = bench.partitions.intervals.get(forbidden_stage)
        if stage_intervals and episode in stage_intervals:
            keep &= times < int(stage_intervals[episode][0])
    columns = visible_columns(bench)
    selected_times = times[keep]
    if columns:
        selected_values = np.column_stack(
            [bench.frame.columns[name][rows][keep] for name in columns]
        ).astype(float, copy=False)
    else:
        selected_values = np.empty((selected_times.size, 0), dtype=float)
    result = {
        "task_id": bench.task.id,
        "episode": episode,
        "stage": "calibration_fit_prefix",
        "step": bench.frame.step,
        "columns": columns,
        "time": selected_times.copy(),
        "iso_time": iso(selected_times, bench.frame.step),
        "values": selected_values.copy(),
        "spec": predictor_spec(bench),
        "fit_last": int(selected_times[-1]) if selected_times.size else None,
        "pre_start": pre_start,
        "embargo": int(bench.task.protocol.embargo),
        "has_calibration_pre": has_pre,
        "rows": int(selected_times.size),
    }
    fcols = future_columns(bench)
    if fcols:
        boundary_end = int(selected_times[-1]) + 1 if selected_times.size else int(fit_start)
        result["future_columns"] = fcols
        result["fit_future"] = extract_future_tensor(bench, episode, keep, boundary_end, fcols)
    return result


def stage_stream(bench: Bench, stage: str, *, sealed: SealedAccess | None = None) -> tuple[Stream, StageData]:
    episode = episode_of(bench)
    if stage == PRE_LOCAL_STAGE:
        built = calibration_pre_stage(bench)
        if built is None:
            raise ValueError(f"{bench.task.id}: {PRE_LOCAL_STAGE} has insufficient calibration_fit history")
        (start, end), data = built
    else:
        data = bench.stage(stage, sealed=sealed)  # raises for a sealed stage without access
        start, end = bench.partitions.intervals[stage][episode]
    rows = bench.frame.episode_rows(episode)
    times = bench.frame.time[rows]
    columns = visible_columns(bench)
    values = np.column_stack([bench.frame.columns[name][rows] for name in columns])
    before = times < start
    inside = (times >= start) & (times < end)
    stream_time = times[inside]
    ask = np.searchsorted(stream_time, data.time)
    if ask.size and (ask.max() >= stream_time.size or np.any(stream_time[ask] != data.time)):
        raise ValueError(f"{stage}: eligible origins are not rows of the stage")
    fcols = future_columns(bench)
    fit_future: np.ndarray | None = None
    stage_future: np.ndarray | None = None
    if fcols:
        fit_future = extract_future_tensor(bench, episode, before, start, fcols)
        stage_future = extract_future_tensor(bench, episode, inside, end, fcols)
    return Stream(
        stage,
        columns,
        times[before],
        values[before],
        stream_time,
        values[inside],
        ask,
        future_columns=fcols,
        fit_future=fit_future,
        stage_future=stage_future,
    ), data


def _rows(values: np.ndarray) -> list[list[float | None]]:
    return [[float(item) if np.isfinite(item) else None for item in row] for row in values]


@dataclass(slots=True)
class Run:
    predicted: np.ndarray  # (targets, horizons, origins)
    status: str
    errors: list[str]
    fit_seconds: float | None
    seconds: float
    stderr: str
    protocol: str = JUDGE_PROTOCOL
    model_tool_seconds: float = 0.0
    python_seconds: float | None = None
    model_cache_hits: int = 0
    model_cache_misses: int = 0

    def __post_init__(self) -> None:
        if self.python_seconds is None:
            self.python_seconds = max(0.0, float(self.seconds) - float(self.model_tool_seconds))


class _Program:
    def __init__(self, argv: list[str], cwd: Path, env: dict[str, str], stderr: Path) -> None:
        self._stderr = stderr.open("wb")
        self.process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self._stderr, start_new_session=True)
        self.replies: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=REPLY_QUEUE)
        self._closed = threading.Event()
        threading.Thread(target=self._read, daemon=True, name="judge-reader").start()

    def _put(self, item: dict[str, Any] | None) -> bool:
        """Queue one reply, waiting while the queue is full; False once the run is over (nobody reads it)."""

        while not self._closed.is_set():
            try:
                self.replies.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def _read(self) -> None:
        assert self.process.stdout is not None
        skipping = False  # inside a line longer than REPLY_LIMIT
        while True:
            try:
                chunk = self.process.stdout.readline(REPLY_LIMIT)
            except (OSError, ValueError):  # the pipe was closed under a reader that a leftover process kept waiting
                return
            if not chunk:
                break
            complete = chunk.endswith(b"\n")
            if skipping or (not complete and len(chunk) >= REPLY_LIMIT):
                skipping = not complete
                if not skipping and not self._put({"op": "error", "message": "an oversized reply from the runner"}):
                    return
                continue
            try:
                item = json.loads(chunk)
            except ValueError:  # not JSON, or not UTF-8
                item = None
            if not isinstance(item, dict):
                item = {"op": "error", "message": "unreadable reply from the runner"}
            if not self._put(item):
                return
        self._put(None)

    def kill(self) -> None:
        """Kill the program and whatever it started in its process group (it runs in a session of its own)."""

        with contextlib.suppress(OSError):
            os.killpg(self.process.pid, signal.SIGKILL)
        with contextlib.suppress(OSError):
            self.process.kill()

    def send(self, message: dict[str, Any]) -> bool:
        assert self.process.stdin is not None
        try:
            self.process.stdin.write((json.dumps(message, allow_nan=False) + "\n").encode())
            self.process.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            return False

    def reply(self, timeout: float, cancel: threading.Event | None = None) -> dict[str, Any] | None:
        """The next reply, ``{"op": "timeout"}`` after ``timeout`` or ``{"op": "cancelled"}`` once ``cancel`` is set."""

        end = time.monotonic() + max(timeout, 0.01)
        while True:
            try:
                return self.replies.get(timeout=max(0.01, min(end - time.monotonic(), 0.5)))
            except queue.Empty:
                if cancel is not None and cancel.is_set():
                    return {"op": "cancelled"}
                if time.monotonic() >= end:
                    return {"op": "timeout"}

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                self.send({"op": "end"})
                self.process.wait(timeout=CLOSE_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        finally:
            if self.process.poll() is None:
                self.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=CLOSE_SECONDS)
            self._closed.set()
            for pipe in (self.process.stdin, self.process.stdout):
                if pipe is not None:
                    with contextlib.suppress(OSError):
                        pipe.close()
            self._stderr.close()


def _watch(program: _Program, limit: list[float], cancel: threading.Event | None, stopped: list[str],
           over: threading.Event) -> None:
    """Kill the program once ``cancel`` is set or the clock passes ``limit[0]``, whatever the judge is doing: a
    write to a program that does not read its input blocks, and only the program's death ends that write."""

    while not over.wait(0.2):
        if cancel is not None and cancel.is_set():
            stopped.append("cancelled")
        elif time.monotonic() > limit[0]:
            stopped.append("timeout")
        else:
            continue
        program.kill()
        return


def _fresh_copy(source: Path, target: Path) -> None:
    """Copy a program directory's regular files and folders (never links), so a run cannot change the original."""

    target.mkdir(parents=True)
    for directory, names, files in os.walk(source, followlinks=False):
        here = Path(directory)
        relative = here.relative_to(source)
        for name in list(names):
            if (here / name).is_symlink():
                names.remove(name)
            else:
                (target / relative / name).mkdir()
        for name in files:
            path = here / name
            if path.is_file() and not path.is_symlink():
                shutil.copyfile(path, target / relative / name)


def _prepare_ipc_file(ipc_dir: Path, filename: Any) -> Path | None:
    """Prepare sandbox ownership/permissions on a single host-written IPC file without walking ``ipc_dir``."""

    if not isinstance(filename, str):
        return None
    clean = filename.strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        return None
    base = ipc_dir.resolve()
    target = (base / clean).resolve()
    if target.parent != base or target.is_symlink() or not target.is_file():
        return None
    prepare_workspace_tree(target)
    with contextlib.suppress(OSError):
        mode = target.lstat().st_mode
        if (mode & 0o644) != 0o644:
            os.chmod(target, (mode & 0o777) | 0o644)
    return target


def _execute_judge_tool_call(
    *,
    broker: Any,
    model_context: Any,
    request: dict[str, Any],
    session_id: str,
    ipc_dir: Path,
    stream: Stream,
    step: str,
    spec: dict[str, Any],
    position: int | None,
    timeout: float,
    cancel: threading.Event | None,
    stage_future_override: np.ndarray | None = None,
    probe_positions: np.ndarray | None = None,
) -> dict[str, Any]:
    if broker is None:
        return {"ok": False, "error": "model broker is unavailable"}
    method = str(request.get("method") or "").strip()
    raw_payload = request.get("payload")
    payload = raw_payload if isinstance(raw_payload, dict) else {}
    if not method:
        return {"ok": False, "error": "missing model tool method"}
    try:
        # Normal judging intentionally passes raw stage arrays WITHOUT stream.ask so the broker can
        # never filter dense stage warmup by scored origins. Only non-sealed probe scenarios supply
        # explicit probe_positions.
        extra_future: dict[str, Any] = {}
        eff_stage_future = stage_future_override if stage_future_override is not None else stream.stage_future
        if stream.future_columns or eff_stage_future is not None or stream.fit_future is not None:
            extra_future["future_columns"] = stream.future_columns
            extra_future["fit_future"] = stream.fit_future
            extra_future["stage_future"] = eff_stage_future
        if probe_positions is not None:
            if stream.stage in SEALED_STAGES:
                raise PermissionError(f"probe_positions cannot be used on sealed stage {stream.stage}")
            extra_future["probe_positions"] = probe_positions
        return broker.handle_judge_call(
            method,
            payload,
            session_id=session_id,
            ipc_dir=ipc_dir,
            stage=stream.stage,
            columns=stream.columns,
            fit_time=stream.fit_time,
            fit_values=stream.fit_values,
            stage_time=stream.time,
            stage_values=stream.values,
            step=step,
            spec=spec,
            position=-1 if position is None else position,
            context=model_context,
            timeout=timeout,
            cancel=cancel,
            **extra_future,
        )
    except (Cancelled, SlotCancelled):
        raise
    except Exception as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"[:2000]}


def run_predictor(program_dir: Path, stream: Stream, spec: dict[str, Any], runtime: Runtime, *,
                  limits: Limits | None = None, step: str = "1h", cancel: threading.Event | None = None,
                  model_context: Any | None = None) -> Run:
    """Fit and stream one predictor; forecasts for origins it misses are NaN.

    The predictor runs in a fresh copy of ``program_dir``, removed afterwards; ``program_dir`` itself is never
    written. Setting ``cancel`` kills the predictor within a second and raises ``Cancelled``: a run cut short is
    never scored. The run is killed ``WRITE_GRACE`` seconds after its total time even where the host blocks on it.
    """

    limits = limits or Limits()
    try:
        with judge_governor().slot(cancel=cancel):
            work = Path(tempfile.mkdtemp(prefix="judge-", dir=scratch_root()))
            try:
                run_dir = work / "program"
                _fresh_copy(Path(program_dir).resolve(), run_dir)
                return _run_in(run_dir, work / "program.sb", stream, spec, runtime, limits=limits, step=step,
                               cancel=cancel, model_context=model_context)
            finally:
                shutil.rmtree(work, ignore_errors=True)
    except SlotCancelled:
        raise Cancelled("judging was cancelled") from None


def _run_in(run_dir: Path, profile: Path, stream: Stream, spec: dict[str, Any], runtime: Runtime, *,
            limits: Limits, step: str, cancel: threading.Event | None,
            model_context: Any | None = None) -> Run:
    shutil.copyfile(resources.files("ecogym.episodes").joinpath("predictor_runner.py"), run_dir / RUNNER)
    (run_dir / "tmp").mkdir(exist_ok=True)
    fit_future_file: str | None = None
    if stream.future_columns and stream.fit_future is not None and stream.fit_future.size > 50_000:
        fit_future_file = "_ecogym_fit_future.npz"
        with (run_dir / fit_future_file).open("wb") as fstream:
            np.savez(fstream, values=np.ascontiguousarray(stream.fit_future, dtype=np.float64))
    models_active = bool(model_context is not None and getattr(model_context, "enabled", False))
    protocol = judge_protocol_for(models_active)
    ipc_dir: Path | None = None
    broker: Any = None
    session_id: str | None = None
    tool_call_limit = DEFAULT_TOOL_CALL_SECONDS
    warmup_call_limit = DEFAULT_TSFM_WARMUP_SECONDS
    env = {"PATH": "/usr/bin:/bin", "HOME": str(run_dir), "TMPDIR": str(run_dir / "tmp"), "LANG": "en_US.UTF-8",
           "PYTHONHASHSEED": "0", **thread_limits(JUDGE_THREADS)}
    if models_active:
        from .models import IPC_DIRNAME, JUDGE_IPC_DIR_ENV, JUDGE_RPC_ENV, install_judge_shim

        install_judge_shim(run_dir)
        ipc_dir = run_dir / IPC_DIRNAME
        ipc_dir.mkdir(parents=True, exist_ok=True)
        env[JUDGE_RPC_ENV] = "1"
        env[JUDGE_IPC_DIR_ENV] = str(ipc_dir)
        session_id = f"judge-{uuid.uuid4().hex[:12]}"
        broker = getattr(model_context, "broker", None)
        if broker is None and callable(getattr(model_context, "ensure_broker", None)):
            broker = model_context.ensure_broker(start_http=False, cancel=cancel)
        raw_tc = getattr(model_context, "tool_call_seconds", DEFAULT_TOOL_CALL_SECONDS)
        if isinstance(raw_tc, (int, float)) and not isinstance(raw_tc, bool) and math.isfinite(raw_tc) and raw_tc > 0:
            tool_call_limit = float(raw_tc)
        raw_warmup = getattr(model_context, "warmup_call_seconds", None)
        if (
            isinstance(raw_warmup, (int, float))
            and not isinstance(raw_warmup, bool)
            and math.isfinite(raw_warmup)
            and raw_warmup > 0
        ):
            warmup_call_limit = float(raw_warmup)
        elif tool_call_limit >= 60.0:
            warmup_call_limit = max(tool_call_limit, DEFAULT_TSFM_WARMUP_SECONDS)
        else:
            warmup_call_limit = tool_call_limit
    # The allowlisted environment above sets PYTHONHASHSEED. -I would ignore it. Keep -I's safe import path
    # and disabled user site explicitly, without inheriting any other PYTHON* environment variables.
    stderr = profile.with_suffix(".stderr")  # outside the program's directory: it may stat it, never read it
    argv = confine_program(run_dir, runtime, profile, [str(runtime.python), "-P", "-s", "-B", RUNNER],
                           logs=(stderr,))
    targets, horizons = spec["targets"], spec["horizons"]
    predicted = np.full((len(targets), len(horizons), stream.ask.size), np.nan)
    errors: list[str] = []
    started = time.monotonic()
    deadline = started + limits.total_seconds
    program = _Program(argv, run_dir, env, stderr)
    limit, stopped, over = [deadline + WRITE_GRACE], [], threading.Event()
    threading.Thread(target=_watch, args=(program, limit, cancel, stopped, over), daemon=True,
                     name="judge-watchdog").start()
    status, fit_seconds = "ok", None
    model_tool_seconds = 0.0
    model_cache_hits = 0
    model_cache_misses = 0
    tool_extension_used = 0.0
    max_tool_extension = (
        max(limits.total_seconds, warmup_call_limit * 2.0)
        if limits.total_seconds >= 60.0
        else max(limits.total_seconds, tool_call_limit)
    )

    def stop_if_cancelled() -> None:
        nonlocal status
        if cancel is not None and cancel.is_set():
            status = "cancelled"
            raise Cancelled("judging was cancelled")

    def await_reply(py_budget: float, position: int | None) -> dict[str, Any] | None:
        nonlocal status, deadline, model_tool_seconds, model_cache_hits, model_cache_misses, tool_extension_used
        py_remaining = max(0.01, float(py_budget))
        while True:
            stop_if_cancelled()
            total_remaining = deadline - time.monotonic()
            if py_remaining <= 0 or total_remaining <= 0:
                return {"op": "timeout"}
            wait_started = time.monotonic()
            msg = program.reply(min(py_remaining, total_remaining), cancel)
            py_spent = max(0.0, time.monotonic() - wait_started)
            stop_if_cancelled()
            if msg is None or msg.get("op") != "tool_call":
                return msg
            py_remaining -= py_spent
            if not models_active or ipc_dir is None or session_id is None:
                if not program.send({
                    "op": "tool_result",
                    "call_id": msg.get("call_id"),
                    "ok": False,
                    "error": "model tools are disabled in this run",
                }):
                    return None
                continue
            tc_started = time.monotonic()
            req_method = str(msg.get("method") or "").strip()
            req_payload = msg.get("payload") if isinstance(msg.get("payload"), dict) else {}
            is_stage_warmup = (
                req_method == "forecast_tsfm"
                and req_payload.get("source") == "raw_history"
                and position is not None
                and position >= 0
            )
            per_call_cap = warmup_call_limit if is_stage_warmup else tool_call_limit
            ext_remaining = max(0.0, max_tool_extension - tool_extension_used)
            tc_remaining = (deadline - tc_started) + ext_remaining
            if tc_remaining <= 0:
                return {"op": "timeout"}
            call_timeout = min(per_call_cap, tc_remaining)
            # Extend watchdog deadline while host executes a legitimate broker tool_call (or waits on GPU slot).
            limit[0] = max(limit[0], tc_started + call_timeout + WRITE_GRACE)
            try:
                with judge_governor().yield_slot(cancel=cancel):
                    response = _execute_judge_tool_call(
                        broker=broker,
                        model_context=model_context,
                        request=msg,
                        session_id=session_id,
                        ipc_dir=ipc_dir,
                        stream=stream,
                        step=step,
                        spec=spec,
                        position=position,
                        timeout=call_timeout,
                        cancel=cancel,
                    )
                    # Pause wall-clock watchdog while waiting to re-acquire the host judge CPU slot
                    # in yield_slot.__exit__() (cancel is still polled every 0.2s; finally restores limit[0]).
                    limit[0] = float("inf")
            except SlotCancelled:
                status = "cancelled"
                raise Cancelled("judging was cancelled") from None
            finally:
                tc_elapsed = max(0.0, time.monotonic() - tc_started)
                model_tool_seconds += tc_elapsed
                granted = min(tc_elapsed, max(0.0, max_tool_extension - tool_extension_used))
                tool_extension_used += granted
                deadline += granted
                limit[0] = deadline + WRITE_GRACE
            stop_if_cancelled()
            if isinstance(response, dict):
                hit = response.get("cache_hit")
                if hit is True:
                    model_cache_hits += 1
                elif hit is False:
                    model_cache_misses += 1
            ok = bool(isinstance(response, dict) and response.get("ok"))
            if ok:
                result_obj = response.get("result")
                if isinstance(result_obj, dict):
                    ipc_names = {
                        name.strip()
                        for name in (result_obj.get("result_ipc"), result_obj.get("ipc_file"))
                        if isinstance(name, str) and name.strip()
                    }
                    for ipc_name in ipc_names:
                        _prepare_ipc_file(ipc_dir, ipc_name)
            wire: dict[str, Any] = {
                "op": "tool_result",
                "call_id": msg.get("call_id"),
                "ok": ok,
            }
            if ok:
                wire["result"] = response.get("result")
            else:
                wire["error"] = str(
                    (response.get("error") if isinstance(response, dict) else None)
                    or "model tool call failed"
                )[:2000]
            if not program.send(wire):
                return None

    try:
        start_msg: dict[str, Any] = {
            "op": "start",
            "spec": spec,
            "columns": list(stream.columns),
            "time": iso(stream.fit_time, step),
            "rows": _rows(stream.fit_values),
            "stream": int(stream.time.size),
        }
        if stream.future_columns:
            start_msg["future_columns"] = list(stream.future_columns)
            if fit_future_file is not None:
                start_msg["fit_future_file"] = fit_future_file
            elif stream.fit_future is not None:
                start_msg["fit_future"] = [_rows(slice_2d) for slice_2d in stream.fit_future]
        program.send(start_msg)
        reply = await_reply(limits.fit_seconds, None)
        stop_if_cancelled()
        if not reply or reply.get("op") != "ready":
            status = "fit_failed" if reply and reply.get("op") == "error" else "fit_timeout" if reply else "crashed"
            if reply and reply.get("op") == "error":
                errors.append(str(reply.get("message")))
        else:
            fit_seconds = float(reply.get("seconds", 0.0))
            asked = {int(position): index for index, position in enumerate(stream.ask)}
            stamps = iso(stream.time, step)
            rows = _rows(stream.values)
            has_stage_future = bool(stream.future_columns and stream.stage_future is not None)
            for position, row in enumerate(rows):
                stop_if_cancelled()
                step_msg: dict[str, Any] = {"op": "step", "time": stamps[position], "values": row}
                if has_stage_future:
                    assert stream.stage_future is not None
                    step_msg["future"] = _rows(stream.stage_future[position])
                if not program.send(step_msg):
                    status = "crashed"
                    break
                reply = await_reply(limits.forecast_seconds, position)
                if reply is None:
                    status = "crashed"
                    break
                if reply.get("op") == "timeout":
                    status = "timeout"
                    break
                if reply.get("op") == "error":
                    errors.append(str(reply.get("message")))
                    if len(errors) > limits.max_error_share * stream.time.size:
                        status = "too_many_errors"
                        break
                    continue
                if position not in asked:
                    continue
                values = reply.get("values") if isinstance(reply.get("values"), dict) else {}
                for t, target in enumerate(targets):
                    found = values.get(target)
                    for h, value in enumerate(found[: len(horizons)] if isinstance(found, list) else []):
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            predicted[t, h, asked[position]] = float(value)
            stop_if_cancelled()  # a cancel during the last forecast leaves it missing: not a result either
    finally:
        if program.process.poll() is None and status in ("timeout", "too_many_errors", "fit_timeout", "cancelled"):
            program.kill()
        limit[0] = min(limit[0], time.monotonic() + CLOSE_SECONDS + WRITE_GRACE)  # closing is bounded too
        program.close()
        over.set()
        if models_active and broker is not None and session_id is not None:
            with contextlib.suppress(Exception):
                broker.close_session(session_id)
    if stopped and status not in ("ok", "cancelled"):  # the watchdog ended it: say why, not "crashed"
        status = "cancelled" if stopped[0] == "cancelled" else "fit_timeout" if fit_seconds is None else "timeout"
    if status == "cancelled":
        raise Cancelled("judging was cancelled")
    total_seconds = time.monotonic() - started
    python_seconds = max(0.0, total_seconds - model_tool_seconds)
    return Run(
        predicted,
        status,
        errors[:20],
        fit_seconds,
        total_seconds,
        _tail(stderr),
        protocol=protocol,
        model_tool_seconds=model_tool_seconds,
        python_seconds=python_seconds,
        model_cache_hits=model_cache_hits,
        model_cache_misses=model_cache_misses,
    )


def _extract_reply_matrix(reply: dict[str, Any], targets: Sequence[str], horizons: Sequence[int]) -> np.ndarray:
    mat = np.full((len(targets), len(horizons)), np.nan, dtype=np.float64)
    values = reply.get("values") if isinstance(reply.get("values"), dict) else {}
    for t, target in enumerate(targets):
        found = values.get(target)
        for h, value in enumerate(found[: len(horizons)] if isinstance(found, list) else []):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                mat[t, h] = float(value)
    return mat


def run_predictor_scenarios(
    program_dir: Path,
    base_stream: Stream,
    scenarios: Sequence[ProbeScenario],
    spec: dict[str, Any],
    runtime: Runtime,
    *,
    limits: Limits | None = None,
    step: str = "1h",
    cancel: threading.Event | None = None,
    model_context: Any | None = None,
    base_predicted: dict[int, np.ndarray] | None = None,
) -> list[Run]:
    """Fit ONE predictor in ONE sandbox subprocess and evaluate multiple counterfactual probe scenarios.

    - Strictly prohibited on ``SEALED_STAGES``.
    - Runs ``fit()`` once and clones the fitted predictor across scenarios (with automatic re-fit fallback
      for un-deepcopyable custom predictors).
    - For stateless ``forecast()`` predictors (verified via a 1-point check against ``base_predicted`` when
      available), skips unasked steps via batch ``rows`` append and evaluates ONLY the asked probe origins.
    - For stateful ``forecast()`` or ``forecast_step()`` predictors, streams the unperturbed stage once and
      evaluates each scenario via non-mutating ``probe_at`` clones at asked origins.
    - Passes explicit ``probe_positions`` to ``ModelBroker`` so TSFM GPU inference computes ONLY the asked
      probe origins instead of full 683-1,101 step dense stage warmups per perturbation.
    """

    if base_stream.stage in SEALED_STAGES:
        raise PermissionError(f"run_predictor_scenarios cannot access sealed stage {base_stream.stage}")
    if not scenarios:
        return []
    limits = limits or Limits()
    try:
        with judge_governor().slot(cancel=cancel):
            work = Path(tempfile.mkdtemp(prefix="judge-probes-", dir=scratch_root()))
            try:
                run_dir = work / "program"
                _fresh_copy(Path(program_dir).resolve(), run_dir)
                return _run_scenarios_in(
                    run_dir,
                    work / "program.sb",
                    base_stream,
                    scenarios,
                    spec,
                    runtime,
                    limits=limits,
                    step=step,
                    cancel=cancel,
                    model_context=model_context,
                    base_predicted=base_predicted,
                )
            finally:
                shutil.rmtree(work, ignore_errors=True)
    except SlotCancelled:
        raise Cancelled("judging was cancelled") from None


def _run_scenarios_in(
    run_dir: Path,
    profile: Path,
    base_stream: Stream,
    scenarios: Sequence[ProbeScenario],
    spec: dict[str, Any],
    runtime: Runtime,
    *,
    limits: Limits,
    step: str,
    cancel: threading.Event | None,
    model_context: Any | None = None,
    base_predicted: dict[int, np.ndarray] | None = None,
) -> list[Run]:
    shutil.copyfile(resources.files("ecogym.episodes").joinpath("predictor_runner.py"), run_dir / RUNNER)
    (run_dir / "tmp").mkdir(exist_ok=True)
    fit_future_file: str | None = None
    if base_stream.future_columns and base_stream.fit_future is not None and base_stream.fit_future.size > 50_000:
        fit_future_file = "_ecogym_fit_future.npz"
        with (run_dir / fit_future_file).open("wb") as fstream:
            np.savez(fstream, values=np.ascontiguousarray(base_stream.fit_future, dtype=np.float64))
    models_active = bool(model_context is not None and getattr(model_context, "enabled", False))
    protocol = judge_protocol_for(models_active)
    ipc_dir: Path | None = None
    broker: Any = None
    session_id: str | None = None
    tool_call_limit = DEFAULT_TOOL_CALL_SECONDS
    warmup_call_limit = DEFAULT_TSFM_WARMUP_SECONDS
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(run_dir),
        "TMPDIR": str(run_dir / "tmp"),
        "LANG": "en_US.UTF-8",
        "PYTHONHASHSEED": "0",
        **thread_limits(JUDGE_THREADS),
    }
    if models_active:
        from .models import IPC_DIRNAME, JUDGE_IPC_DIR_ENV, JUDGE_RPC_ENV, install_judge_shim

        install_judge_shim(run_dir)
        ipc_dir = run_dir / IPC_DIRNAME
        ipc_dir.mkdir(parents=True, exist_ok=True)
        env[JUDGE_RPC_ENV] = "1"
        env[JUDGE_IPC_DIR_ENV] = str(ipc_dir)
        session_id = f"judge-probe-{uuid.uuid4().hex[:12]}"
        broker = getattr(model_context, "broker", None)
        if broker is None and callable(getattr(model_context, "ensure_broker", None)):
            broker = model_context.ensure_broker(start_http=False, cancel=cancel)
        raw_tc = getattr(model_context, "tool_call_seconds", DEFAULT_TOOL_CALL_SECONDS)
        if isinstance(raw_tc, (int, float)) and not isinstance(raw_tc, bool) and math.isfinite(raw_tc) and raw_tc > 0:
            tool_call_limit = float(raw_tc)
        raw_warmup = getattr(model_context, "warmup_call_seconds", None)
        if (
            isinstance(raw_warmup, (int, float))
            and not isinstance(raw_warmup, bool)
            and math.isfinite(raw_warmup)
            and raw_warmup > 0
        ):
            warmup_call_limit = float(raw_warmup)
        elif tool_call_limit >= 60.0:
            warmup_call_limit = max(tool_call_limit, DEFAULT_TSFM_WARMUP_SECONDS)
        else:
            warmup_call_limit = tool_call_limit

    stderr = profile.with_suffix(".stderr")
    argv = confine_program(run_dir, runtime, profile, [str(runtime.python), "-P", "-s", "-B", RUNNER], logs=(stderr,))
    targets, horizons = spec["targets"], spec["horizons"]
    predicted_list = [
        np.full((len(targets), len(horizons), int(scen.ask.size)), np.nan, dtype=np.float64)
        for scen in scenarios
    ]
    errors: list[str] = []
    started = time.monotonic()
    deadline = started + limits.total_seconds
    program = _Program(argv, run_dir, env, stderr)
    limit, stopped, over = [deadline + WRITE_GRACE], [], threading.Event()
    threading.Thread(
        target=_watch, args=(program, limit, cancel, stopped, over), daemon=True, name="judge-probe-watchdog"
    ).start()

    status, fit_seconds = "ok", None
    model_tool_seconds = 0.0
    model_cache_hits = 0
    model_cache_misses = 0
    tool_extension_used = 0.0
    max_tool_extension = (
        max(limits.total_seconds, warmup_call_limit * 2.0)
        if limits.total_seconds >= 60.0
        else max(limits.total_seconds, tool_call_limit)
    )
    active_stage_future: np.ndarray | None = base_stream.stage_future
    active_probe_positions: np.ndarray | None = None

    def stop_if_cancelled() -> None:
        nonlocal status
        if cancel is not None and cancel.is_set():
            status = "cancelled"
            raise Cancelled("judging was cancelled")

    def await_reply(py_budget: float, position: int | None) -> dict[str, Any] | None:
        nonlocal status, deadline, model_tool_seconds, model_cache_hits, model_cache_misses, tool_extension_used
        py_remaining = max(0.01, float(py_budget))
        while True:
            stop_if_cancelled()
            total_remaining = deadline - time.monotonic()
            if py_remaining <= 0 or total_remaining <= 0:
                return {"op": "timeout"}
            wait_started = time.monotonic()
            msg = program.reply(min(py_remaining, total_remaining), cancel)
            py_spent = max(0.0, time.monotonic() - wait_started)
            stop_if_cancelled()
            if msg is None or msg.get("op") != "tool_call":
                return msg
            py_remaining -= py_spent
            if not models_active or ipc_dir is None or session_id is None:
                if not program.send({
                    "op": "tool_result",
                    "call_id": msg.get("call_id"),
                    "ok": False,
                    "error": "model tools are disabled in this run",
                }):
                    return None
                continue
            tc_started = time.monotonic()
            req_method = str(msg.get("method") or "").strip()
            req_payload = msg.get("payload") if isinstance(msg.get("payload"), dict) else {}
            is_stage_warmup = (
                req_method == "forecast_tsfm"
                and req_payload.get("source") == "raw_history"
                and position is not None
                and position >= 0
            )
            per_call_cap = warmup_call_limit if is_stage_warmup else tool_call_limit
            ext_remaining = max(0.0, max_tool_extension - tool_extension_used)
            tc_remaining = (deadline - tc_started) + ext_remaining
            if tc_remaining <= 0:
                return {"op": "timeout"}
            call_timeout = min(per_call_cap, tc_remaining)
            limit[0] = max(limit[0], tc_started + call_timeout + WRITE_GRACE)
            try:
                with judge_governor().yield_slot(cancel=cancel):
                    response = _execute_judge_tool_call(
                        broker=broker,
                        model_context=model_context,
                        request=msg,
                        session_id=session_id,
                        ipc_dir=ipc_dir,
                        stream=base_stream,
                        step=step,
                        spec=spec,
                        position=position,
                        timeout=call_timeout,
                        cancel=cancel,
                        stage_future_override=active_stage_future,
                        probe_positions=active_probe_positions,
                    )
                    limit[0] = float("inf")
            except SlotCancelled:
                status = "cancelled"
                raise Cancelled("judging was cancelled") from None
            finally:
                tc_elapsed = max(0.0, time.monotonic() - tc_started)
                model_tool_seconds += tc_elapsed
                granted = min(tc_elapsed, max(0.0, max_tool_extension - tool_extension_used))
                tool_extension_used += granted
                deadline += granted
                limit[0] = deadline + WRITE_GRACE
            stop_if_cancelled()
            if isinstance(response, dict):
                hit = response.get("cache_hit")
                if hit is True:
                    model_cache_hits += 1
                elif hit is False:
                    model_cache_misses += 1
            ok = bool(isinstance(response, dict) and response.get("ok"))
            if ok:
                result_obj = response.get("result")
                if isinstance(result_obj, dict):
                    ipc_names = {
                        name.strip()
                        for name in (result_obj.get("result_ipc"), result_obj.get("ipc_file"))
                        if isinstance(name, str) and name.strip()
                    }
                    for ipc_name in ipc_names:
                        _prepare_ipc_file(ipc_dir, ipc_name)
            wire: dict[str, Any] = {
                "op": "tool_result",
                "call_id": msg.get("call_id"),
                "ok": ok,
            }
            if ok:
                wire["result"] = response.get("result")
            else:
                wire["error"] = str(
                    (response.get("error") if isinstance(response, dict) else None)
                    or "model tool call failed"
                )[:2000]
            if not program.send(wire):
                return None

    def _reset_runner(*, final_scenario: bool = False) -> bool:
        nonlocal status, active_stage_future, active_probe_positions
        active_stage_future = base_stream.stage_future
        active_probe_positions = None
        if not program.send({"op": "reset", "final_scenario": bool(final_scenario)}):
            status = "crashed"
            return False
        rep = await_reply(limits.fit_seconds, None)
        if rep is None:
            status = "crashed"
            return False
        if rep.get("op") == "timeout":
            status = "timeout"
            return False
        if rep.get("op") != "reset_ok":
            status = "fit_failed" if rep.get("op") == "error" else "crashed"
            if rep.get("op") == "error":
                errors.append(str(rep.get("message")))
            return False
        return True

    try:
        start_msg: dict[str, Any] = {
            "op": "start",
            "spec": spec,
            "columns": list(base_stream.columns),
            "time": iso(base_stream.fit_time, step),
            "rows": _rows(base_stream.fit_values),
            "stream": int(base_stream.time.size),
            "keep_fit_snapshot": True,
        }
        if base_stream.future_columns:
            start_msg["future_columns"] = list(base_stream.future_columns)
            if fit_future_file is not None:
                start_msg["fit_future_file"] = fit_future_file
            elif base_stream.fit_future is not None:
                start_msg["fit_future"] = [_rows(slice_2d) for slice_2d in base_stream.fit_future]
        program.send(start_msg)
        reply = await_reply(limits.fit_seconds, None)
        stop_if_cancelled()
        if not reply or reply.get("op") != "ready":
            status = "fit_failed" if reply and reply.get("op") == "error" else "fit_timeout" if reply else "crashed"
            if reply and reply.get("op") == "error":
                errors.append(str(reply.get("message")))
        else:
            fit_seconds = float(reply.get("seconds", 0.0))
            has_step = bool(reply.get("has_step"))
            stamps = iso(base_stream.time, step)
            rows = _rows(base_stream.values)
            has_base_fut = bool(base_stream.future_columns and base_stream.stage_future is not None)
            all_ask_lists = [scen.ask for scen in scenarios if scen.ask.size > 0]
            union_ask = np.unique(np.concatenate(all_ask_lists)) if all_ask_lists else np.empty(0, dtype=np.int64)
            max_err = max(1, int(limits.max_error_share * max(1, int(union_ask.size) * max(1, len(scenarios)))))

            if union_ask.size > 0:
                use_sparse = not has_step
                did_check = False
                if use_sparse and base_predicted is not None:
                    check_pos = int(union_ask[-1])
                    if check_pos > 0 and check_pos in base_predicted:
                        did_check = True
                        if not program.send({"op": "rows", "times": stamps[:check_pos], "rows": rows[:check_pos]}):
                            status = "crashed"
                        if status == "ok":
                            active_stage_future = base_stream.stage_future
                            active_probe_positions = np.array([check_pos], dtype=np.int64)
                            check_msg: dict[str, Any] = {
                                "op": "step",
                                "time": stamps[check_pos],
                                "values": rows[check_pos],
                            }
                            if has_base_fut:
                                assert base_stream.stage_future is not None
                                check_msg["future"] = _rows(base_stream.stage_future[check_pos])
                            if not program.send(check_msg):
                                status = "crashed"
                            else:
                                chk_reply = await_reply(limits.forecast_seconds, check_pos)
                                if chk_reply is None:
                                    status = "crashed"
                                elif chk_reply.get("op") == "timeout":
                                    status = "timeout"
                                elif chk_reply.get("op") == "error":
                                    errors.append(str(chk_reply.get("message")))
                                    use_sparse = False
                                else:
                                    got_mat = _extract_reply_matrix(chk_reply, targets, horizons)
                                    exp_mat = np.asarray(base_predicted[check_pos], dtype=np.float64)
                                    use_sparse = bool(
                                        np.allclose(got_mat, exp_mat, atol=1e-5, rtol=1e-4, equal_nan=True)
                                    )
                        if status == "ok":
                            _reset_runner(final_scenario=False)

                if status == "ok" and use_sparse:
                    for g_idx, scen in enumerate(scenarios):
                        if status != "ok":
                            break
                        if g_idx > 0 and not _reset_runner(final_scenario=(g_idx == len(scenarios) - 1)):
                            break
                        if scen.ask.size == 0:
                            continue
                        active_stage_future = (
                            scen.stage_future if scen.stage_future is not None else base_stream.stage_future
                        )
                        active_probe_positions = scen.ask
                        has_scen_fut = bool(base_stream.future_columns and active_stage_future is not None)
                        prev_pos = -1
                        for ask_idx, raw_pos in enumerate(scen.ask):
                            pos = int(raw_pos)
                            stop_if_cancelled()
                            if pos > prev_pos + 1 and not program.send({
                                "op": "rows",
                                "times": stamps[prev_pos + 1 : pos],
                                "rows": rows[prev_pos + 1 : pos],
                            }):
                                status = "crashed"
                                break
                            step_msg: dict[str, Any] = {"op": "step", "time": stamps[pos], "values": rows[pos]}
                            if has_scen_fut:
                                assert active_stage_future is not None
                                step_msg["future"] = _rows(active_stage_future[pos])
                            if not program.send(step_msg):
                                status = "crashed"
                                break
                            rep = await_reply(limits.forecast_seconds, pos)
                            if rep is None:
                                status = "crashed"
                                break
                            if rep.get("op") == "timeout":
                                status = "timeout"
                                break
                            if rep.get("op") == "error":
                                errors.append(str(rep.get("message")))
                                if len(errors) > max_err:
                                    status = "too_many_errors"
                                    break
                                prev_pos = pos
                                continue
                            predicted_list[g_idx][:, :, ask_idx] = _extract_reply_matrix(rep, targets, horizons)
                            prev_pos = pos
                elif status == "ok":
                    # Single-pass streaming for stateful forecast() or forecast_step() predictors.
                    ask_maps = [{int(p): i for i, p in enumerate(scen.ask)} for scen in scenarios]
                    max_pos = int(union_ask[-1])
                    deepcopy_failed = False
                    for pos in range(max_pos + 1):
                        stop_if_cancelled()
                        wanting = [g_idx for g_idx, am in enumerate(ask_maps) if pos in am]
                        for g_idx in wanting:
                            scen = scenarios[g_idx]
                            active_stage_future = (
                                scen.stage_future if scen.stage_future is not None else base_stream.stage_future
                            )
                            active_probe_positions = scen.ask
                            p_msg: dict[str, Any] = {"op": "probe_at", "time": stamps[pos], "values": rows[pos]}
                            if base_stream.future_columns and active_stage_future is not None:
                                p_msg["future"] = _rows(active_stage_future[pos])
                            if not program.send(p_msg):
                                status = "crashed"
                                break
                            rep = await_reply(limits.forecast_seconds, pos)
                            if rep is None:
                                status = "crashed"
                                break
                            if rep.get("op") == "timeout":
                                status = "timeout"
                                break
                            if rep.get("op") == "deepcopy_failed":
                                deepcopy_failed = True
                                break
                            if rep.get("op") == "error":
                                errors.append(str(rep.get("message")))
                                if len(errors) > max_err:
                                    status = "too_many_errors"
                                    break
                                continue
                            predicted_list[g_idx][:, :, ask_maps[g_idx][pos]] = _extract_reply_matrix(
                                rep, targets, horizons
                            )
                        if status != "ok" or deepcopy_failed:
                            break
                        if pos < max_pos:
                            active_stage_future = base_stream.stage_future
                            active_probe_positions = None
                            adv_msg: dict[str, Any] = {"op": "step", "time": stamps[pos], "values": rows[pos]}
                            if has_base_fut:
                                assert base_stream.stage_future is not None
                                adv_msg["future"] = _rows(base_stream.stage_future[pos])
                            if not program.send(adv_msg):
                                status = "crashed"
                                break
                            adv_rep = await_reply(limits.forecast_seconds, pos)
                            if adv_rep is None:
                                status = "crashed"
                                break
                            if adv_rep.get("op") == "timeout":
                                status = "timeout"
                                break
                            if adv_rep.get("op") == "error":
                                errors.append(str(adv_rep.get("message")))
                                if len(errors) > max_err:
                                    status = "too_many_errors"
                                    break

                    if status == "ok" and deepcopy_failed:
                        # Fallback when a stateful predictor cannot be deep-copied: reset & stream each scenario.
                        for g_idx, scen in enumerate(scenarios):
                            if status != "ok":
                                break
                            if not _reset_runner(final_scenario=(g_idx == len(scenarios) - 1)):
                                break
                            if scen.ask.size == 0:
                                continue
                            ask_map = {int(p): i for i, p in enumerate(scen.ask)}
                            scen_max = int(scen.ask[-1])
                            scen_fut = scen.stage_future if scen.stage_future is not None else base_stream.stage_future
                            has_sf = bool(base_stream.future_columns and scen_fut is not None)
                            for pos in range(scen_max + 1):
                                stop_if_cancelled()
                                active_stage_future = scen_fut if pos in ask_map else base_stream.stage_future
                                active_probe_positions = scen.ask if pos in ask_map else None
                                s_msg: dict[str, Any] = {"op": "step", "time": stamps[pos], "values": rows[pos]}
                                if has_sf:
                                    assert active_stage_future is not None
                                    s_msg["future"] = _rows(active_stage_future[pos])
                                if not program.send(s_msg):
                                    status = "crashed"
                                    break
                                rep = await_reply(limits.forecast_seconds, pos)
                                if rep is None:
                                    status = "crashed"
                                    break
                                if rep.get("op") == "timeout":
                                    status = "timeout"
                                    break
                                if rep.get("op") == "error":
                                    errors.append(str(rep.get("message")))
                                    if len(errors) > max_err:
                                        status = "too_many_errors"
                                        break
                                    continue
                                if pos in ask_map:
                                    predicted_list[g_idx][:, :, ask_map[pos]] = _extract_reply_matrix(
                                        rep, targets, horizons
                                    )
            del did_check
            stop_if_cancelled()
    finally:
        if program.process.poll() is None and status in ("timeout", "too_many_errors", "fit_timeout", "cancelled"):
            program.kill()
        limit[0] = min(limit[0], time.monotonic() + CLOSE_SECONDS + WRITE_GRACE)
        program.close()
        over.set()
        if models_active and broker is not None and session_id is not None:
            with contextlib.suppress(Exception):
                broker.close_session(session_id)

    if stopped and status not in ("ok", "cancelled"):
        status = "cancelled" if stopped[0] == "cancelled" else "fit_timeout" if fit_seconds is None else "timeout"
    if status == "cancelled":
        raise Cancelled("judging was cancelled")
    total_seconds = time.monotonic() - started
    python_seconds = max(0.0, total_seconds - model_tool_seconds)
    stderr_tail = _tail(stderr)
    return [
        Run(
            pred_arr,
            status,
            errors[:20],
            fit_seconds,
            total_seconds,
            stderr_tail,
            protocol=protocol,
            model_tool_seconds=model_tool_seconds,
            python_seconds=python_seconds,
            model_cache_hits=model_cache_hits,
            model_cache_misses=model_cache_misses,
        )
        for pred_arr in predicted_list
    ]


def _tail(path: Path, limit: int = 4000) -> str:
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - limit))
            return stream.read(limit).decode("utf-8", "replace")
    except FileNotFoundError:
        return ""


SUBMISSION = "submission@1"


def score(bench: Bench, data: StageData, run: Run, label: str) -> Evaluation:
    """An ``Evaluation`` of the run's forecasts, clipped like any solver's."""

    task = bench.task
    rows, raw_rows, clipped = [], [], []
    for cell in data.cells:
        values = np.asarray(
            run.predicted[task.target_names.index(cell.target), task.horizons.index(cell.horizon)],
            dtype=np.float64,
        )
        target = task.target(cell.target)
        lo = -np.inf if target.lo is None else target.lo
        hi = np.inf if target.hi is None else target.hi
        bounded = np.clip(values, lo, hi)
        clipped.append(int(np.sum(np.isfinite(values) & (bounded != values))))
        raw_rows.append(values.copy())
        rows.append(bounded)
    return Evaluation(
        Genome(SUBMISSION, {"label": label}),
        data,
        np.stack(rows),
        np.array(clipped),
        raw_predicted=np.stack(raw_rows),
    )


def missing(data: StageData, label: str = "missing") -> Evaluation:
    """The evaluation of no submission at all: every forecast missing (each cell scores -1)."""

    shape = (len(data.cells), data.size)
    return Evaluation(Genome(SUBMISSION, {"label": label}), data, np.full(shape, np.nan),
                      np.zeros(len(data.cells), dtype=np.int64))


def average(evaluations: Sequence[Evaluation], label: str = "average") -> Evaluation:
    """Forecasts averaged over evaluations of one stage; an origin a member missed takes the others' mean."""

    data = evaluations[0].stage
    keys = [cell.key for cell in data.cells]
    if any(item.stage.name != data.name or not np.array_equal(item.stage.time, data.time)
           or [cell.key for cell in item.stage.cells] != keys for item in evaluations):
        raise ValueError("only evaluations of the same stage, origins and cells can be averaged")
    stack = np.stack([item.predicted for item in evaluations])
    count = np.isfinite(stack).sum(axis=0)
    total = np.where(np.isfinite(stack), stack, 0.0).sum(axis=0)
    return Evaluation(Genome(SUBMISSION, {"label": label, "members": len(evaluations)}), data,
                      np.where(count > 0, total / np.maximum(count, 1), np.nan),
                      np.zeros(len(data.cells), dtype=np.int64))


def report_of(bench: Bench, evaluation: Evaluation, run: Run | None, *,
              protocol: str | None = None) -> dict[str, Any]:
    stage = evaluation.stage.name
    low, high = objective_interval(evaluation, None, bench.task.gates, {"judge": stage})
    resolved_protocol = protocol if protocol is not None else (run.protocol if run is not None else JUDGE_PROTOCOL)
    total_seconds = round(run.seconds, 3) if run is not None else 0.0
    tool_seconds = round(run.model_tool_seconds, 3) if run is not None else 0.0
    py_seconds = round(
        run.python_seconds
        if (run is not None and run.python_seconds is not None)
        else max(0.0, (run.seconds - run.model_tool_seconds) if run is not None else 0.0),
        3,
    )
    return {
        "stage": stage,
        "judge_protocol": resolved_protocol,
        "status": run.status if run is not None else "no_program",
        "origins": int(evaluation.stage.size),
        "score": evaluation.score(),
        "interval": [low, high],
        "coverage": float(np.isfinite(evaluation.predicted).mean()) if evaluation.predicted.size else 0.0,
        "cells": evaluation.cells(),
        "fit_seconds": run.fit_seconds if run is not None else None,
        "seconds": total_seconds,
        "python_seconds": py_seconds,
        "model_tool_seconds": tool_seconds,
        "model_cache_hits": int(run.model_cache_hits) if run is not None else 0,
        "model_cache_misses": int(run.model_cache_misses) if run is not None else 0,
        "errors": run.errors if run is not None else [],
        "stderr": run.stderr if run is not None else "",
    }


def judge_program(bench: Bench, program_dir: Path, stage: str, runtime: Runtime, *, limits: Limits | None = None,
                  sealed: SealedAccess | None = None,
                  cancel: threading.Event | None = None,
                  model_context: Any | None = None) -> tuple[dict[str, Any], Evaluation]:
    """Fit and stream one program on ``stage``; the report and the evaluation behind it."""

    limits = limits or Limits()
    stream, data = stage_stream(bench, stage, sealed=sealed)
    run = run_predictor(program_dir, stream, predictor_spec(bench), runtime, limits=limits, step=bench.frame.step,
                        cancel=cancel, model_context=model_context)
    evaluation = score(bench, data, run, str(program_dir))
    return report_of(bench, evaluation, run), evaluation


# results the machine's load can cause: a program slowed past the wall-clock limits, or killed (``judge_steady``)
HOST_SENSITIVE = ("timeout", "fit_timeout", "crashed")


def score_usable(status: str | None, rejudged: Any = None) -> bool:
    """Whether a judging result measures the program itself rather than an unconfirmed host-load timeout or crash.

    Older records without a recorded judging status (``None``) stay usable; a ``HOST_SENSITIVE`` status counts only
    once ``judge_steady`` confirmed it with a second judging (``rejudged``).
    """

    return status not in HOST_SENSITIVE or bool(rejudged)


def judge_steady(bench: Bench, program_dir: Path, stage: str, runtime: Runtime, *, limits: Limits | None = None,
                 sealed: SealedAccess | None = None,
                 cancel: threading.Event | None = None,
                 judge: Any = None,
                 model_context: Any | None = None) -> tuple[dict[str, Any], Evaluation]:
    """``judge_program``, run once more when its result is one the machine's load can cause (``HOST_SENSITIVE``).

    The second result stands, the first kept under ``rejudged``; still not ``ok``, the program is too slow or breaks
    by itself, and its score counts as the program's. A program's forecasts do not depend on the load, its time does:
    in evo:173a8ea6a062, 9 of 31 unchanged start templates timed out while 32 programs were judged at once on 12
    CPUs, scoring down to -0.74 where the same program on the same task scored +0.17 to +0.27 when judged later."""

    fn = judge_program if judge is None else judge
    extra = {"model_context": model_context} if model_context is not None else {}
    report, evaluation = fn(bench, program_dir, stage, runtime, limits=limits, sealed=sealed, cancel=cancel, **extra)
    if report["status"] not in HOST_SENSITIVE:
        return report, evaluation
    first = {key: report.get(key) for key in ("status", "coverage", "score", "fit_seconds", "seconds")}
    report, evaluation = fn(bench, program_dir, stage, runtime, limits=limits, sealed=sealed, cancel=cancel, **extra)
    report["rejudged"] = first
    return report, evaluation


def judge(bench: Bench, program_dir: Path, stage: str, runtime: Runtime, *, limits: Limits | None = None,
          sealed: SealedAccess | None = None, references: bool = True,
          cancel: threading.Event | None = None,
          model_context: Any | None = None) -> dict[str, Any]:
    extra = {"model_context": model_context} if model_context is not None else {}
    report, _ = judge_program(bench, program_dir, stage, runtime, limits=limits, sealed=sealed, cancel=cancel, **extra)
    if references and sealed is None:
        report["references"] = reference_scores(bench, stage)
    return report


def save_predictions(path: Path, bench: Bench, evaluation: Evaluation) -> Path:
    """Store a judged program's forecasts, so comparisons can be recomputed from the record."""

    stage = evaluation.stage
    with path.open("wb") as stream:
        np.savez_compressed(stream, predicted=evaluation.predicted, clipped=evaluation.clipped, time=stage.time,
                            cells=np.array([cell.key for cell in stage.cells]), stage=np.array(stage.name),
                            bench=np.array(bench.digest))
    return path


def file_digest(path: Path) -> str:
    """sha256 of a stored predictions file, recorded next to its path so a changed file is noticed."""

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_predictions(path: Path, bench: Bench, data: StageData | None = None, *,
                     expect: str | None = None) -> Evaluation:
    """An evaluation from stored forecasts; ``data`` must be given for a sealed stage.

    ``expect`` is the file's recorded digest (``file_digest``); a file that no longer matches is refused.
    """

    if expect and file_digest(path) != expect:
        raise ValueError(f"{path} changed after it was recorded")
    with np.load(path, allow_pickle=False) as stored:
        if str(stored["bench"]) != bench.digest:
            raise ValueError(f"{path} was judged on another bench (data, task or partitions changed)")
        data = data if data is not None else bench.stage(str(stored["stage"]))
        if (str(stored["stage"]) != data.name or not np.array_equal(stored["time"], data.time)
                or [str(key) for key in stored["cells"]] != [cell.key for cell in data.cells]):
            raise ValueError(f"{path} does not match the scored origins of {data.name}")
        return Evaluation(Genome(SUBMISSION, {"predictions": str(path)}), data, stored["predicted"].copy(),
                          stored["clipped"].copy())


def reference_scores(bench: Bench, stage: str) -> dict[str, float]:
    """Built-in methods on the same stage (fitted on calibration_fit only), naive baseline = 0."""

    scores = {"naive": 0.0}
    for name in sorted(bench.task.presets):
        scores[name] = bench.evaluate(bench.preset(name), stage).score()
    return scores


__all__ = ["DEFAULT_TOOL_CALL_SECONDS", "HOST_SENSITIVE", "JUDGE_PROTOCOL", "JUDGE_PROTOCOL_MODELS",
           "PRE_LOCAL_STAGE", "SUBMISSION", "Limits", "ProbeScenario", "Run", "Stream", "average",
           "calibration_fit_prefix_data", "calibration_pre_stage", "extract_future_tensor", "file_digest",
           "future_columns", "judge", "judge_program",
           "judge_protocol_for", "judge_steady", "load_predictions",
           "missing", "predictor_spec", "reference_scores", "report_of", "run_predictor",
           "run_predictor_scenarios", "save_predictions",
           "score", "score_usable", "stage_stream", "timestamps", "visible_columns"]
