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

import collections
import contextlib
import hashlib
import inspect
import json
import math
import os
import queue
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from ..data.spec import (
    parse_step_seconds,
    step_numpy_timedelta,
    step_timedelta_str,
    steps_per_day,
)
from ..evaluation.gates import objective_interval
from ..evaluation.harness import Bench, Evaluation, StageData
from ..harness.modules import RUNTIME_MODULES_PACKAGE, materialize_modules_package_isolated
from ..protocol.baselines import baseline_values
from ..protocol.origins import blocks, eligible, eligible_cells
from ..protocol.panel_cv import PanelPreSplit, select_panel_pre_split
from ..protocol.partitions import (
    SEALED_STAGES,
    EpisodeEligibility,
    Partitions,
    episode_eligibility,
    leftmost_cut,
    min_sparse_healthy_fit,
    min_sparse_uq_eligible,
    rightmost_cut,
)
from ..protocol.views import Origins, SealedAccess, open_stage
from ..solvers.base import Genome
from .agent import Cancelled
from .governor import SlotCancelled, judge_governor
from .sandbox import (
    Runtime,
    confine_program,
    prepare_workspace_fd,
    prepare_workspace_tree,
    scratch_root,
    thread_limits,
)

_ORIG_PREPARE_WORKSPACE_TREE = prepare_workspace_tree

JUDGE_PROTOCOL = "causal_stream/2"
JUDGE_PROTOCOL_MODELS = "causal_stream/3"
DEFAULT_TOOL_CALL_SECONDS = 300.0
DEFAULT_TSFM_WARMUP_SECONDS = 600.0
SCORED_STAGE = "model_selection"
PRE_LOCAL_STAGE = "calibration_pre"
PRE_FIT_SHARE = 0.55
PRE_MIN_BLOCKS = 4
INLINE_PROBE_HEADROOM_SECONDS = 60.0
ADVISORY_PROBE_HEADROOM_SECONDS = 20.0
MAX_MODEL_TOOL_ERRORS = 5
MAX_MODEL_TOOL_ERROR_LEN = 300
RUNNER = "_ecogym_runner.py"
SCALE_PROBE_RUNNER = "_ecogym_scale_probe.py"
_SCALE_PROBE_RUNNER_CODE = """\
import copy
import importlib.util
import json
import os
import random
import sys
import time

sys.path.insert(0, os.getcwd())
import _ecogym_runner as r


def main():
    random.seed(0)
    np = r.np
    pd = r.pd
    np.random.seed(0)
    r._setup_judge_model_rpc()
    history = None
    predictor = None
    module = None
    spec = None
    has_step = False
    fit_mode = "none"
    forecast_mode = "none"
    future_columns = []
    step_delta = pd.Timedelta(hours=1)
    fitted_snapshot = None
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        message = json.loads(line)
        op = message.get("op")
        if op == "start":
            try:
                spec = message["spec"]
                loaded = importlib.util.spec_from_file_location("predictor", os.path.join(os.getcwd(), "predictor.py"))
                module = importlib.util.module_from_spec(loaded)
                sys.modules["predictor"] = module
                loaded.loader.exec_module(module)
                history = r.History(
                    message["columns"],
                    message["time"],
                    message["rows"],
                    int(message["stream"]),
                    segment_ids=message.get("segment_id"),
                )
                future_columns = list(message.get("future_columns") or spec.get("known_future_columns") or [])
                step_delta = r._step_delta(spec, history)
                fit_future = r._load_fit_future(message, future_columns)
                predictor = module.Predictor(spec)
                has_step = callable(getattr(predictor, "forecast_step", None))
                fit_mode = r._future_dispatch_mode(predictor.fit, 1)
                forecast_mode = (
                    r._future_dispatch_mode(predictor.forecast_step, 2)
                    if has_step
                    else r._future_dispatch_mode(predictor.forecast, 1)
                )
                fit_started = time.monotonic()
                r._set_current_segment_id(predictor, history.last_segment_id)
                r._invoke_with_future(predictor.fit, fit_mode, (history.frame(),), fit_future)
                r._set_current_segment_id(predictor, history.last_segment_id)
                fit_seconds = round(time.monotonic() - fit_started, 3)
                snapshot_seconds = 0.0
                if message.get("keep_fit_snapshot"):
                    snap_started = time.monotonic()
                    try:
                        fitted_snapshot = copy.deepcopy(predictor)
                    except Exception:
                        fitted_snapshot = None
                    snapshot_seconds = max(0.0, time.monotonic() - snap_started)
                r.send({
                    "op": "ready",
                    "seconds": fit_seconds,
                    "snapshot_seconds": round(snapshot_seconds, 4),
                    "has_step": bool(has_step),
                    "has_fit_snapshot": fitted_snapshot is not None,
                })
            except Exception as error:
                r.send(r.failure(error))
                return
        elif op == "refit_short":
            started = time.monotonic()
            try:
                random.seed(0)
                np.random.seed(0)
                history = r.History(
                    message["columns"],
                    message["time"],
                    message["rows"],
                    int(message["stream"]),
                    segment_ids=message.get("segment_id"),
                )
                step_delta = r._step_delta(spec, history)
                fit_future = r._load_fit_future(message, future_columns)
                predictor = module.Predictor(spec)
                r._set_current_segment_id(predictor, history.last_segment_id)
                r._invoke_with_future(predictor.fit, fit_mode, (history.frame(),), fit_future)
                r._set_current_segment_id(predictor, history.last_segment_id)
                r.send({"op": "refit_ok", "seconds": round(time.monotonic() - started, 4)})
            except Exception as error:
                r.send(r.failure(error))
                return
        elif op == "step_advance":
            started = time.monotonic()
            try:
                times_list = message.get("times") or []
                rows_list = message.get("rows") or []
                futs_list = message.get("futures")
                segs_list = message.get("segment_ids")
                max_sec = float(message.get("max_seconds") or 12.0)
                done_steps = 0
                for idx in range(len(rows_list)):
                    if idx > 0 and (time.monotonic() - started) >= max_sec:
                        break
                    seg_val = segs_list[idx] if (segs_list is not None and idx < len(segs_list)) else None
                    history.append(times_list[idx], rows_list[idx], segment_id=seg_val)
                    fut_raw = futs_list[idx] if (futs_list is not None and idx < len(futs_list)) else None
                    fut_frame = r._build_future_frame(
                        times_list[idx], fut_raw, future_columns, step_delta, tz=history.tz
                    )
                    r._set_current_segment_id(predictor, history.last_segment_id)
                    row_map = dict(zip(history.columns, history.last_values, strict=True))
                    r._invoke_with_future(
                        predictor.forecast_step, forecast_mode, (pd.Timestamp(times_list[idx]), row_map), fut_frame
                    )
                    done_steps += 1
                r.send({"op": "advance_ok", "steps": done_steps, "seconds": round(time.monotonic() - started, 4)})
            except Exception as error:
                r.send(r.failure(error))
                return
        elif op == "set_history":
            started = time.monotonic()
            try:
                random.seed(0)
                np.random.seed(0)
                if fitted_snapshot is not None:
                    if message.get("final_phase"):
                        predictor = fitted_snapshot
                        fitted_snapshot = None
                    else:
                        predictor = copy.deepcopy(fitted_snapshot)
                history = r.History(
                    message["columns"],
                    message["time"],
                    message["rows"],
                    int(message["stream"]),
                    segment_ids=message.get("segment_id"),
                )
                r._set_current_segment_id(predictor, history.last_segment_id)
                r.send({"op": "history_ok", "seconds": round(time.monotonic() - started, 4)})
            except Exception as error:
                r.send(r.failure(error))
                return
        elif op == "step":
            history.append(message["time"], message["values"], segment_id=message.get("segment_id"))
            fut_frame = r._build_future_frame(
                message["time"], message.get("future"), future_columns, step_delta, tz=history.tz
            )
            r._run_forecast(
                predictor, history, spec, use_step=has_step, forecast_mode=forecast_mode, future_frame=fut_frame
            )
        elif op == "end":
            return


if __name__ == "__main__":
    main()
"""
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
QUADRATIC_PROBE_TRIGGER_MS = 15.0
QUADRATIC_PROBE_SHORT_ROWS = 64
QUADRATIC_PROBE_LONG_ROWS = 512
QUADRATIC_PROBE_STEPS = 3
QUADRATIC_PROBE_RATIO_THRESHOLD = 4.0
QUADRATIC_PROBE_PYTHON_FIT_CAP_SECONDS = 30.0
QUADRATIC_PROBE_WALL_CAP_SECONDS = 45.0
QUADRATIC_PROBE_MODE_B_WALL_CAP_SECONDS = 90.0
_QUADRATIC_PROBE_CACHE_MAX = 256
_QUADRATIC_PROBE_CACHE_LOCK = threading.Lock()
_QUADRATIC_PROBE_CACHE: collections.OrderedDict[tuple[Any, ...], dict[str, Any]] = collections.OrderedDict()
_QUADRATIC_PROBE_INFLIGHT: dict[tuple[Any, ...], dict[str, Any]] = {}
FUTURE_SENSITIVITY_ORIGINS = 4
_PRE_STAGE_LOCK = threading.Lock()


def clear_quadratic_probe_cache() -> None:
    """Clear the process-wide cached quadratic-scaling probe results."""

    with _QUADRATIC_PROBE_CACHE_LOCK:
        _QUADRATIC_PROBE_CACHE.clear()


def _program_dir_digest(program_dir: Path) -> str:
    """Return a deterministic content digest of all user Python files inside ``program_dir``."""

    root = Path(program_dir).resolve()
    sha = hashlib.sha256()
    if not root.is_dir():
        sha.update(str(root).encode("utf-8"))
        return sha.hexdigest()[:24]
    py_files: list[tuple[str, Path]] = []
    for path in root.rglob("*.py"):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        parts = rel.split("/")
        if any(
            p.startswith(".") or p in ("__pycache__", "tmp") or p.startswith("_ecogym_")
            for p in parts
        ):
            continue
        py_files.append((rel, path))
    py_files.sort(key=lambda item: item[0])
    for rel, path in py_files:
        sha.update(rel.encode("utf-8"))
        sha.update(b"\0")
        with contextlib.suppress(OSError):
            sha.update(path.read_bytes())
        sha.update(b"\0")
    return sha.hexdigest()[:24]


def _quadratic_probe_cache_key(
    program_dir: Path,
    stream: Stream,
    spec: dict[str, Any],
    *,
    step: str,
    models_active: bool,
) -> tuple[Any, ...]:
    return (
        _program_dir_digest(program_dir),
        tuple(str(c) for c in stream.columns),
        tuple(str(t) for t in (spec.get("targets") or ())),
        tuple(int(h) for h in (spec.get("horizons") or ())),
        tuple(str(c) for c in stream.future_columns),
        bool(stream.fit_segment_id is not None or stream.stage_segment_id is not None),
        bool(models_active),
        str(step),
    )


def _should_trigger_quadratic_probe(run: Run, *, models_active: bool) -> bool:
    """Return True only when a completed run warrants a synthetic 64-vs-512 quadratic scaling probe.

    Suppresses false triggers on fast-Python Mode B predictors whose ``median_ms_per_origin > 15ms``
    stems from RPC/model-tool overhead rather than Python compute (low ``python_seconds / origins``
    and ``step_scaling_ratio < 2.0``), while retaining full sensitivity to true O(T^2) scaling.
    """

    if run.status != "ok" or run.wall_deadline_exceeded:
        return False
    n_origins = max(
        int(run.stage_steps),
        int(run.predicted.shape[2]) if run.predicted.ndim == 3 else 0,
        1,
    )
    used_model_tools = bool(
        models_active
        and (
            float(run.model_tool_seconds or 0.0) > 0.0
            or float(getattr(run, "warmup_wait_seconds", 0.0) or 0.0) > 0.0
            or int(run.model_cache_hits or 0) > 0
            or int(run.model_cache_misses or 0) > 0
        )
    )
    if used_model_tools:
        if run.stage_steps >= 32 and run.step_scaling_ratio >= 2.0 and run.median_ms_per_origin >= 1.0:
            return True
        py_sec = (
            float(run.stage_python_seconds)
            if run.stage_python_seconds is not None
            else (
                float(run.python_seconds)
                if run.python_seconds is not None
                else max(
                    0.0,
                    float(run.seconds)
                    - float(run.model_tool_seconds or 0.0)
                    - float(getattr(run, "warmup_wait_seconds", 0.0) or 0.0),
                )
            )
        )
        py_ms_per_origin = (max(0.0, py_sec) / float(n_origins)) * 1000.0
        if run.step_scaling_ratio < 2.0 and py_ms_per_origin <= QUADRATIC_PROBE_TRIGGER_MS:
            return False
        return bool(run.median_ms_per_origin > QUADRATIC_PROBE_TRIGGER_MS)
    return bool(
        run.median_ms_per_origin > QUADRATIC_PROBE_TRIGGER_MS
        or (
            run.stage_steps >= 64
            and run.step_scaling_ratio >= 3.0
            and run.median_ms_per_origin >= 1.0
        )
    )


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
    fit_segment_id: np.ndarray | None = None  # (T_fit,) int64 aligned to fit_time
    stage_segment_id: np.ndarray | None = None  # (T_stage,) int64 aligned to time


@dataclass(frozen=True, slots=True, eq=False)
class ProbeScenario:
    """One counterfactual probe perturbation group evaluated inside ``run_predictor_scenarios`` or inline."""

    ask: np.ndarray  # sorted indices into base_stream.time
    stage_future: np.ndarray | None = None  # (T_stage, max_h, C_fut), same length as base_stream.time
    stage_values: np.ndarray | None = None  # (T_stage, C_vis), optional perturbed historical columns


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
    seg_raw = getattr(frame, "segment_id", None)
    runs: np.ndarray | None = None
    origin_runs: np.ndarray | None = None
    if seg_raw is not None:
        seg = np.asarray(seg_raw[rows], dtype=np.int64).ravel()
        if seg.shape[0] == ep_len:
            runs = np.zeros(ep_len, dtype=np.int64)
            if ep_len >= 2:
                runs[1:] = np.cumsum(seg[1:] != seg[:-1], dtype=np.int64)
            runs = np.where(seg < 0, -1, runs)
            origin_runs = runs[origin_idx]
    for h in range(1, max_h + 1):
        target_idx = origin_idx + h
        ok = (target_idx < ep_len) & ((origin_times + h) < boundary_end)
        if runs is not None and origin_runs is not None:
            safe_target = np.minimum(target_idx, ep_len - 1)
            ok = ok & (origin_runs >= 0) & (runs[safe_target] == origin_runs)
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
    delta = step_numpy_timedelta(step)
    return EPOCH + np.asarray(steps, dtype=np.int64) * delta


def iso(steps: np.ndarray, step: str) -> list[str]:
    unit = "m" if parse_step_seconds(step) % 60 == 0 else "s"
    return [str(item) for item in np.datetime_as_string(timestamps(steps, step), unit=unit)]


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
    if task.target_covariate_pairings:
        out["target_covariate_pairings"] = dict(task.target_covariate_pairings)
    return out


def _calibration_pre_split(
    bench: Bench, rows: np.ndarray, times: np.ndarray, in_fit: np.ndarray,
) -> tuple[int, int] | None:
    """Compute ``(fit_last, pre_start)`` in ``calibration_fit``, snapping episodic wells to whole-well bounds.

    Under sparse-sensor protocols (``protocol.min_history_finite is not None``), when the default
    ``PRE_FIT_SHARE`` cut yields fewer than ``PRE_MIN_BLOCKS`` eligible blocks or fewer than
    ``min_sparse_uq_eligible(task)`` eligible origins, searches leftward inside ``calibration_fit``
    (respecting ``min_fit_origins``, healthy fit retention, and ``embargo``) to carve a valid
    ``calibration_pre`` fold whenever visible history permits.
    """

    min_fit_rows = max(30, bench.task.history_steps + bench.task.max_horizon)
    min_pre_rows = bench.task.max_horizon + max(12, bench.task.block_steps * PRE_MIN_BLOCKS)
    embargo = int(bench.task.protocol.embargo)

    # Prefer explicit Frame.segment_id boundaries when available so calibration_fit_prefix and
    # calibration_pre never slice through the middle of a contiguous segment.
    raw_seg = getattr(bench.frame, "segment_id", None)
    seg_runs: list[tuple[int, int]] = []
    if raw_seg is not None and in_fit.size >= min_fit_rows + min_pre_rows:
        seg = np.asarray(raw_seg[rows][in_fit], dtype=np.int64)
        s_start: int | None = None
        prev_val: int | None = None
        for idx, sval in enumerate(seg.tolist()):
            if sval >= 0:
                if s_start is None:
                    s_start = idx
                    prev_val = sval
                elif sval != prev_val:
                    seg_runs.append((s_start, idx - 1))
                    s_start = idx
                    prev_val = sval
            elif s_start is not None:
                seg_runs.append((s_start, idx - 1))
                s_start = None
                prev_val = None
        if s_start is not None:
            seg_runs.append((s_start, int(seg.size) - 1))

    def _default_split() -> tuple[int, int] | None:
        if len(seg_runs) >= 2:
            target_k = max(1, min(len(seg_runs) - 1, math.floor(len(seg_runs) * PRE_FIT_SHARE + 0.5)))
            candidates = sorted(range(1, len(seg_runs)), key=lambda k: (abs(k - target_k), -k))
            for k in candidates:
                end_idx = seg_runs[k - 1][1]
                next_start_idx = seg_runs[k][0]
                fit_last_c = int(times[in_fit[end_idx]])
                pre_start_c = int(times[in_fit[next_start_idx]])
                if pre_start_c < fit_last_c + embargo:
                    continue
                prefix_rows = end_idx + 1
                pre_rows = int(np.count_nonzero(times[in_fit] >= pre_start_c))
                if prefix_rows >= min_fit_rows and pre_rows >= min_pre_rows:
                    return fit_last_c, pre_start_c

        # Fallback when segment_id is absent: detect episodic segment-structured series separated by all-NaN gaps.
        target_names = [name for name in bench.task.target_names if name in bench.frame.columns]
        if raw_seg is None and target_names and in_fit.size >= min_fit_rows + min_pre_rows:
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

    default_split = _default_split()
    protocol = bench.task.protocol
    if protocol.min_history_finite is None or in_fit.size < min_fit_rows + min_pre_rows:
        return default_split

    episode = episode_of(bench)
    min_uq_eligible = min_sparse_uq_eligible(bench.task)
    fit_start_time = int(times[in_fit[0]])
    fit_end_time = int(times[in_fit[-1]]) + 1
    empty_elig = EpisodeEligibility(0, {t: 0 for t in bench.task.target_names}, 0)

    def _pre_stats_for(pre_start_t: int) -> tuple[int, EpisodeEligibility]:
        in_pre_c = in_fit[times[in_fit] >= pre_start_t]
        if in_pre_c.size < min_pre_rows:
            return 0, empty_elig
        stats = episode_eligibility(
            bench.frame, episode, int(times[in_pre_c[0]]), fit_end_time, bench.task
        )
        return int(in_pre_c.size), stats

    def _prefix_stats_for(fit_last_t: int) -> EpisodeEligibility:
        return episode_eligibility(bench.frame, episode, fit_start_time, fit_last_t + 1, bench.task)

    def_pre = empty_elig
    if default_split is not None:
        _def_fit_last, def_pre_start = default_split
        _, def_pre = _pre_stats_for(def_pre_start)
        if def_pre.blocks >= PRE_MIN_BLOCKS and def_pre.union >= min_uq_eligible:
            return default_split

    # Leftward search inside calibration_fit respecting min_fit_origins, healthy prefix retention & embargo.
    # On shorter sparse series where default_cut is already below min_origins_cut, fall back to min_fit_rows
    # (still strictly gated by _fit_ok / min_healthy_fit) instead of aborting leftward search prematurely.
    reach = bench.task.history_steps + bench.task.max_horizon
    min_origins_cut = int(protocol.min_fit_origins) + reach - 1
    total_fit_stats = episode_eligibility(bench.frame, episode, fit_start_time, fit_end_time, bench.task)
    min_healthy_fit = min_sparse_healthy_fit(total_fit_stats.union)

    if len(seg_runs) >= 2:
        target_k = max(1, min(len(seg_runs) - 1, math.floor(len(seg_runs) * PRE_FIT_SHARE + 0.5)))
        seg_def_rows = seg_runs[target_k - 1][1] + 1
        seg_min_cut = max(min_fit_rows, min_origins_cut) if seg_def_rows >= min_origins_cut else min_fit_rows
        best_seg: tuple[int, int] | None = None
        best_seg_u = def_pre.union if def_pre.blocks >= PRE_MIN_BLOCKS else 0
        for k in range(target_k - 1, 0, -1):
            end_idx = seg_runs[k - 1][1]
            next_start_idx = seg_runs[k][0]
            if end_idx + 1 < seg_min_cut:
                break
            fit_last_c = int(times[in_fit[end_idx]])
            pre_start_c = int(times[in_fit[next_start_idx]])
            if pre_start_c < fit_last_c + embargo:
                continue
            if _prefix_stats_for(fit_last_c).union < min_healthy_fit:
                break
            pre_rows_c, pre_stats_c = _pre_stats_for(pre_start_c)
            if pre_rows_c < min_pre_rows or pre_stats_c.blocks < PRE_MIN_BLOCKS:
                continue
            if pre_stats_c.union >= min_uq_eligible:
                return fit_last_c, pre_start_c
            if pre_stats_c.union > best_seg_u:
                best_seg_u = pre_stats_c.union
                best_seg = (fit_last_c, pre_start_c)
        return best_seg if best_seg is not None else default_split

    default_cut = int(in_fit.size * PRE_FIT_SHARE)
    max_cut = min(default_cut - 1 if default_split is not None else default_cut, int(in_fit.size) - min_pre_rows)
    min_cut = max(min_fit_rows, min_origins_cut) if default_cut >= min_origins_cut else min_fit_rows
    if min_cut > max_cut:
        return default_split

    pre_cache: dict[int, tuple[int, EpisodeEligibility]] = {}
    prefix_cache: dict[int, EpisodeEligibility] = {}

    def _pre_at(cand_cut: int) -> tuple[int, EpisodeEligibility]:
        val = pre_cache.get(cand_cut)
        if val is None:
            fit_last_c = int(times[in_fit[cand_cut - 1]])
            val = _pre_stats_for(fit_last_c + embargo)
            pre_cache[cand_cut] = val
        return val

    def _prefix_at(cand_cut: int) -> EpisodeEligibility:
        val = prefix_cache.get(cand_cut)
        if val is None:
            fit_last_c = int(times[in_fit[cand_cut - 1]])
            val = _prefix_stats_for(fit_last_c)
            prefix_cache[cand_cut] = val
        return val

    def _fit_ok(cand_cut: int) -> bool:
        return _prefix_at(cand_cut).union >= min_healthy_fit

    def _pre_meets_target(cand_cut: int) -> bool:
        pre_rows_c, pre_stats_c = _pre_at(cand_cut)
        return (
            pre_rows_c >= min_pre_rows
            and pre_stats_c.blocks >= PRE_MIN_BLOCKS
            and pre_stats_c.union >= min_uq_eligible
        )

    c_right = rightmost_cut(min_cut, max_cut, _pre_meets_target)
    if c_right is not None and _fit_ok(c_right):
        fit_last_c = int(times[in_fit[c_right - 1]])
        return fit_last_c, fit_last_c + embargo

    # Bounded partial-improvement fallback when min_uq_eligible cannot be met without starving fit prefix.
    c_fit_floor = leftmost_cut(min_cut, max_cut, _fit_ok)
    if c_fit_floor is not None:
        best_rows, best_pre = _pre_at(c_fit_floor)
        def_union = def_pre.union if (default_split is not None and def_pre.blocks >= PRE_MIN_BLOCKS) else 0
        if best_rows >= min_pre_rows and best_pre.blocks >= PRE_MIN_BLOCKS and best_pre.union > def_union:
            target_u = min(min_uq_eligible, best_pre.union)
            c_best = rightmost_cut(
                c_fit_floor,
                max_cut,
                lambda c: (
                    _pre_at(c)[0] >= min_pre_rows
                    and _pre_at(c)[1].blocks >= PRE_MIN_BLOCKS
                    and _pre_at(c)[1].union >= target_u
                ),
            )
            if c_best is not None:
                fit_last_c = int(times[in_fit[c_best - 1]])
                return fit_last_c, fit_last_c + embargo

    return default_split


def calibration_pre_stage(bench: Bench) -> tuple[tuple[int, int], StageData] | None:
    """Causal pre-check fold carved from ``calibration_fit``, fitted on its disjoint prefix.

    On segmented panel tasks (``frame.segment_id is not None`` with ``>= 4`` distinct
    non-negative segments in ``calibration_fit``), uses grouped stratified panel-CV
    (``select_panel_pre_split``) so both folds balance active targets and covariates
    invariantly to raw segment order. Otherwise uses chronological splitting after an
    embargo gap. Returns ``((start, end), StageData)`` or ``None`` when insufficient.
    """

    episode = episode_of(bench)
    fit_start, fit_end = bench.partitions.intervals["calibration_fit"][episode]
    rows = bench.frame.episode_rows(episode)
    times = bench.frame.time[rows]
    in_fit = np.flatnonzero((times >= fit_start) & (times < fit_end))
    min_pre_rows = bench.task.max_horizon + max(12, bench.task.block_steps * PRE_MIN_BLOCKS)

    panel_split = select_panel_pre_split(bench.frame, episode, in_fit, bench.task)
    if panel_split is not None:
        in_pre_count = int(np.count_nonzero(panel_split.pre_origin_mask))
        if in_pre_count < min_pre_rows:
            return None
        pre_times = times[panel_split.pre_origin_mask]
        interval = (int(pre_times[0]), int(pre_times[-1]) + 1)
    else:
        split = _calibration_pre_split(bench, rows, times, in_fit)
        if split is None:
            return None
        _fit_last, pre_start = split
        in_pre = in_fit[times[in_fit] >= pre_start]
        if in_pre.size < min_pre_rows:
            return None
        interval = (int(times[in_pre[0]]), int(times[in_pre[-1]]) + 1)

    with _PRE_STAGE_LOCK:
        if PRE_LOCAL_STAGE in bench._stages:
            return interval, bench._stages[PRE_LOCAL_STAGE]
        if panel_split is not None:
            frame_pre_mask = np.zeros(len(bench.frame), dtype=bool)
            frame_pre_mask[rows] = panel_split.pre_origin_mask
            # Always isolate panel-CV pre origins from fit_prefix segments so gap-0 panels cannot read across segments.
            history_mask = frame_pre_mask
            opened = Origins(
                bench.frame,
                np.flatnonzero(frame_pre_mask),
                stage=PRE_LOCAL_STAGE,
                history=history_mask,
                labels=frame_pre_mask,
                future_region=frame_pre_mask,
                known_future_roles=bench.task.known_future_roles,
                target_names=bench.task.target_names,
                strata_column=bench.task.strata_column,
            )
        else:
            intervals = {**bench.partitions.intervals, PRE_LOCAL_STAGE: {episode: interval}}
            stage_rows = {**bench.partitions.rows, PRE_LOCAL_STAGE: {episode: int(in_pre.size)}}
            parts = Partitions(
                bench.task.id,
                intervals,
                stage_rows,
                bench.partitions.calendar,
                bench.partitions.evidence,
                "pre",
            )
            opened = open_stage(bench.frame, parts, bench.task, PRE_LOCAL_STAGE)
        if bench.task.protocol.min_history_finite is not None:
            raw_cell_elig = eligible_cells(opened, bench.task)
            mask = np.any(raw_cell_elig, axis=0) if raw_cell_elig.shape[0] > 0 else np.ones(opened.size, dtype=bool)
        else:
            raw_cell_elig = None
            mask = eligible(opened, bench.task)
        origins = opened.take(mask)
        if origins.size == 0:
            return None
        stage_blocks = blocks(origins.time, bench.task.block_steps)
        if np.unique(stage_blocks).size < PRE_MIN_BLOCKS:
            return None
        cells = bench.task.cells
        observed = np.stack([origins.label(cell.target, cell.horizon) for cell in cells])
        naive = baseline_values(origins, bench.task, bench.baselines)
        baseline = np.stack([naive[cell.key] for cell in cells])
        cell_eligible = (
            raw_cell_elig[:, mask] & np.isfinite(observed) & np.isfinite(baseline)
            if raw_cell_elig is not None
            else None
        )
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
            baseline=baseline,
            blocks=stage_blocks,
            scales=np.array([bench.scales[cell.target] for cell in cells]),
            weights=np.array([bench.task.cell_weight(cell) for cell in cells]),
            strata=strata,
            cell_eligible=cell_eligible,
        )
        bench._stages[PRE_LOCAL_STAGE] = data
        return interval, data


def calibration_fit_prefix_data(bench: Bench) -> dict[str, Any]:
    """Extract the zero-leakage ``calibration_fit_prefix`` training data for standalone models.

    Strictly limits rows to the disjoint ``fit_prefix`` fold (grouped panel-CV segments on
    segmented panel tasks, or ``times <= fit_last`` before ``calibration_pre`` and its embargo
    gap on continuous series), falling back to full ``calibration_fit`` ONLY when
    ``calibration_pre_stage(bench)`` is ``None``. Never exposes ``calibration_pre``,
    ``calibration_uq``, ``model_selection``, ``validation``, or ``final_test``.
    """

    episode = episode_of(bench)
    fit_start, fit_end = bench.partitions.intervals["calibration_fit"][episode]
    rows = bench.frame.episode_rows(episode)
    times = bench.frame.time[rows]
    in_fit = np.flatnonzero((times >= fit_start) & (times < fit_end))
    pre_built = calibration_pre_stage(bench)
    panel_split: PanelPreSplit | None = None
    if pre_built is not None and in_fit.size > 0:
        pre_interval, _ = pre_built
        panel_split = select_panel_pre_split(bench.frame, episode, in_fit, bench.task)
        if panel_split is not None:
            keep = (
                panel_split.fit_prefix_mask
                & (times >= fit_start)
                & (times < fit_end)
                & (~panel_split.pre_mask)
            )
        else:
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
        if panel_split is not None:
            boundary_end = int(fit_end)
        else:
            boundary_end = int(selected_times[-1]) + 1 if selected_times.size else int(fit_start)
        result["future_columns"] = fcols
        result["fit_future"] = extract_future_tensor(bench, episode, keep, boundary_end, fcols)
    raw_seg = getattr(bench.frame, "segment_id", None)
    if raw_seg is not None:
        result["segment_id"] = np.asarray(raw_seg[rows][keep], dtype=np.int64).copy()
    return result


_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def _coerce_segment_id(raw: Any) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.dtype == np.int64:
        return arr.reshape(-1)
    if np.issubdtype(arr.dtype, np.integer):
        return np.asarray(arr, dtype=np.int64).reshape(-1)
    if np.issubdtype(arr.dtype, np.floating):
        valid = np.isfinite(arr) & (arr >= float(_INT64_MIN)) & (arr < float(1 << 63))
        return np.where(valid, arr, -1.0).astype(np.int64).reshape(-1)
    out = np.full(arr.size, -1, dtype=np.int64)
    for idx, item in enumerate(arr.reshape(-1).tolist()):
        if isinstance(item, bool) or item is None:
            continue
        if isinstance(item, int):
            if _INT64_MIN <= item <= _INT64_MAX:
                out[idx] = item
        else:
            try:
                fval = float(item)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fval) and float(_INT64_MIN) <= fval < float(1 << 63):
                out[idx] = int(fval)
    return out


def stage_stream(bench: Bench, stage: str, *, sealed: SealedAccess | None = None) -> tuple[Stream, StageData]:
    episode = episode_of(bench)
    rows = bench.frame.episode_rows(episode)
    times = bench.frame.time[rows]
    panel_split: PanelPreSplit | None = None
    if stage == PRE_LOCAL_STAGE:
        built = calibration_pre_stage(bench)
        if built is None:
            raise ValueError(f"{bench.task.id}: {PRE_LOCAL_STAGE} has insufficient calibration_fit history")
        (start, end), data = built
        fit_start, fit_end = bench.partitions.intervals["calibration_fit"][episode]
        in_fit = np.flatnonzero((times >= fit_start) & (times < fit_end))
        panel_split = select_panel_pre_split(bench.frame, episode, in_fit, bench.task)
    else:
        data = bench.stage(stage, sealed=sealed)  # raises for a sealed stage without access
        start, end = bench.partitions.intervals[stage][episode]
    columns = visible_columns(bench)
    values = np.column_stack([bench.frame.columns[name][rows] for name in columns])
    if panel_split is not None:
        before = panel_split.fit_prefix_mask
        inside = panel_split.pre_mask
        fit_boundary_end = int(bench.partitions.intervals["calibration_fit"][episode][1])
        stage_boundary_end = fit_boundary_end
    else:
        before = times < start
        inside = (times >= start) & (times < end)
        fit_boundary_end = start
        stage_boundary_end = end
    fit_time = times[before]
    stream_time = times[inside]
    if panel_split is not None and fit_time.size > 0 and stream_time.size > 0:
        # Interleaved panel-CV segments can have fit_time[-1] >= stream_time[0]. Shift fit_time leftward by an
        # exact multiple of season_steps so History([fit_time, stream_time]) is strictly monotonically increasing
        # while preserving within-segment diffs, seasonal phase, and untouched stream_time == data.time.
        min_gap = max(1, int(bench.task.protocol.embargo))
        if int(fit_time[-1]) + min_gap > int(stream_time[0]):
            season = max(1, int(bench.task.season_steps))
            needed = int(fit_time[-1]) + min_gap - int(stream_time[0])
            shift = ((needed + season - 1) // season) * season
            fit_time = fit_time - np.int64(shift)
    ask = np.searchsorted(stream_time, data.time)
    if ask.size and (ask.max() >= stream_time.size or np.any(stream_time[ask] != data.time)):
        raise ValueError(f"{stage}: eligible origins are not rows of the stage")
    fcols = future_columns(bench)
    fit_future: np.ndarray | None = None
    stage_future: np.ndarray | None = None
    if fcols:
        fit_future = extract_future_tensor(bench, episode, before, fit_boundary_end, fcols)
        stage_future = extract_future_tensor(bench, episode, inside, stage_boundary_end, fcols)
    raw_seg = getattr(bench.frame, "segment_id", None)
    fit_segment_id: np.ndarray | None = None
    stage_segment_id: np.ndarray | None = None
    if raw_seg is not None:
        ep_seg = _coerce_segment_id(raw_seg[rows])
        fit_segment_id = ep_seg[before].copy()
        stage_segment_id = ep_seg[inside].copy()
    return Stream(
        stage,
        columns,
        fit_time,
        values[before],
        stream_time,
        values[inside],
        ask,
        future_columns=fcols,
        fit_future=fit_future,
        stage_future=stage_future,
        fit_segment_id=fit_segment_id,
        stage_segment_id=stage_segment_id,
    ), data


def _rows(values: np.ndarray) -> list[list[float | None]]:
    return [[float(item) if np.isfinite(item) else None for item in row] for row in values]


def _normalize_model_device(raw: Any) -> str:
    txt = str(raw or "").strip().lower()
    if txt.startswith("cuda") or txt == "gpu":
        return "cuda"
    if txt.startswith("mps"):
        return "mps"
    if txt == "cpu":
        return "cpu"
    return ""


def _primary_model_device(devices: Iterable[Any]) -> str | None:
    uniq = sorted({d for d in (_normalize_model_device(x) for x in devices) if d})
    if not uniq:
        return None
    if "cuda" in uniq:
        return "cuda"
    if "mps" in uniq:
        return "mps"
    return uniq[0]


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
    warmup_wait_seconds: float = 0.0
    python_seconds: float | None = None
    stage_python_seconds: float | None = None
    model_cache_hits: int = 0
    model_cache_misses: int = 0
    model_tool_error_count: int = 0
    model_tool_errors: list[str] = field(default_factory=list)
    last_model_tool_error: str | None = None
    model_tool_call_count: int = 0
    model_tool_infra_error_count: int = 0
    model_tool_contaminated: bool = False
    model_tool_contamination_reason: str | None = None
    model_tool_device_used: str | None = None
    model_tool_devices_used: list[str] = field(default_factory=list)
    median_ms_per_origin: float = 0.0
    stage_steps: int = 0
    tabular_calls: int = 0
    tsfm_first_step_calls: int = 0
    tsfm_subsequent_calls: int = 0
    tsfm_first_step_uncached: bool = False
    tsfm_first_step_pos: int | None = None
    last_stage_step_pos: int | None = None
    quadratic_probe: dict[str, Any] | None = None
    future_sensitivity: dict[str, Any] | None = None
    probe_runs: list[Run] | None = None
    step_scaling_ratio: float = 1.0
    probe_error_count: int = 0
    probe_asked_count: int = 0
    probe_error_rate: float = 0.0
    wall_deadline_exceeded: bool = False

    def __post_init__(self) -> None:
        if self.python_seconds is None:
            self.python_seconds = max(
                0.0,
                float(self.seconds) - float(self.model_tool_seconds) - float(self.warmup_wait_seconds),
            )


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

        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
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
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(self.process.pid, signal.SIGKILL)
            if self.process.poll() is None:
                with contextlib.suppress(OSError):
                    self.process.kill()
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
    if (
        source.name == "template"
        and (source.parent / "modules").is_dir()
        and not (target / RUNTIME_MODULES_PACKAGE).exists()
    ):
        with contextlib.suppress(ValueError, OSError):
            materialize_modules_package_isolated(source.parent, target / RUNTIME_MODULES_PACKAGE)


def _is_valid_ipc_dir(ipc_dir: Path, expected_ipc: Path | None = None) -> bool:
    """Return True iff ``ipc_dir`` is a non-symlink directory matching ``expected_ipc`` (when given)."""

    try:
        if ipc_dir.is_symlink():
            return False
        if expected_ipc is not None and expected_ipc.is_symlink():
            return False
        dir_flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        dir_fd = os.open(ipc_dir, dir_flags)
        try:
            dir_st = os.fstat(dir_fd)
            if not stat.S_ISDIR(dir_st.st_mode):
                return False
            if expected_ipc is not None:
                if ipc_dir.resolve() != expected_ipc:
                    return False
                exp_st = expected_ipc.lstat()
                if not stat.S_ISDIR(exp_st.st_mode):
                    return False
                if (dir_st.st_dev, dir_st.st_ino) != (exp_st.st_dev, exp_st.st_ino):
                    return False
        finally:
            with contextlib.suppress(OSError):
                os.close(dir_fd)
        return True
    except OSError:
        return False


def _prepare_ipc_file(ipc_dir: Path, filename: Any, *, expected_ipc: Path | None = None) -> Path | None:
    """Prepare sandbox ownership/permissions on a single host-written IPC file without walking ``ipc_dir``."""

    if not isinstance(filename, str):
        return None
    clean = filename.strip()
    if not clean or clean in (".", "..") or "/" in clean or "\\" in clean or ".." in clean or "\x00" in clean:
        return None
    if ipc_dir.is_symlink() or (expected_ipc is not None and expected_ipc.is_symlink()):
        return None
    dir_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    file_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        dir_fd = os.open(ipc_dir, dir_flags)
    except OSError:
        return None
    try:
        dir_st = os.fstat(dir_fd)
        if not stat.S_ISDIR(dir_st.st_mode):
            return None
        base = ipc_dir.resolve()
        if expected_ipc is not None:
            if base != expected_ipc:
                return None
            exp_st = expected_ipc.lstat()
            if not stat.S_ISDIR(exp_st.st_mode) or (dir_st.st_dev, dir_st.st_ino) != (exp_st.st_dev, exp_st.st_ino):
                return None
        try:
            fd = os.open(clean, file_flags, dir_fd=dir_fd)
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return None
            target = base / clean
            if prepare_workspace_tree is _ORIG_PREPARE_WORKSPACE_TREE:
                prepare_workspace_fd(fd)
            else:
                prepare_workspace_tree(target)
            mode = stat.S_IMODE(st.st_mode)
            if (mode & 0o644) != 0o644:
                with contextlib.suppress(OSError):
                    os.fchmod(fd, mode | 0o644)
            return target
        finally:
            with contextlib.suppress(OSError):
                os.close(fd)
    except OSError:
        return None
    finally:
        with contextlib.suppress(OSError):
            os.close(dir_fd)


def _execute_judge_tool_call(
    *,
    broker: Any,
    model_context: Any,
    request: dict[str, Any],
    session_id: str,
    ipc_dir: Path,
    expected_ipc: Path | None = None,
    stream: Stream,
    step: str,
    spec: dict[str, Any],
    position: int | None,
    timeout: float,
    cancel: threading.Event | None,
    stage_future_override: np.ndarray | None = None,
    stage_values_override: np.ndarray | None = None,
    probe_positions: np.ndarray | None = None,
) -> dict[str, Any]:
    if broker is None:
        return {"ok": False, "error": "model broker is unavailable"}
    if not _is_valid_ipc_dir(ipc_dir, expected_ipc):
        return {"ok": False, "error": "judge IPC directory is invalid or was replaced"}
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
        eff_stage_values = stage_values_override if stage_values_override is not None else stream.values
        if stream.future_columns or eff_stage_future is not None or stream.fit_future is not None:
            extra_future["future_columns"] = stream.future_columns
            extra_future["fit_future"] = stream.fit_future
            extra_future["stage_future"] = eff_stage_future
        if probe_positions is not None:
            if stream.stage in SEALED_STAGES:
                raise PermissionError(f"probe_positions cannot be used on sealed stage {stream.stage}")
            extra_future["probe_positions"] = probe_positions
        if stream.fit_segment_id is not None or stream.stage_segment_id is not None:
            if _accepts_kwarg(broker.handle_judge_call, "fit_segment_id"):
                extra_future["fit_segment_id"] = stream.fit_segment_id
            if _accepts_kwarg(broker.handle_judge_call, "stage_segment_id"):
                extra_future["stage_segment_id"] = stream.stage_segment_id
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
            stage_values=eff_stage_values,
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
        err_resp: dict[str, Any] = {"ok": False, "error": f"{type(error).__name__}: {error}"[:2000]}
        for timing_key in (
            "warmup_wait_seconds",
            "gpu_slot_wait_seconds",
            "warmup_lock_wait_seconds",
            "gpu_compute_seconds",
        ):
            raw_t = getattr(error, timing_key, None)
            if (
                isinstance(raw_t, (int, float))
                and not isinstance(raw_t, bool)
                and math.isfinite(float(raw_t))
                and float(raw_t) >= 0.0
            ):
                err_resp[timing_key] = float(raw_t)
        return err_resp


def _extract_rpc_warmup_wait_seconds(response: Any, tc_elapsed: float) -> float:
    """Extract bounded broker GPU/warmup wait seconds from any RPC response (success or error)."""

    if not isinstance(response, dict) or tc_elapsed <= 0.0:
        return 0.0
    raw_ww = response.get("warmup_wait_seconds")
    if (
        isinstance(raw_ww, (int, float))
        and not isinstance(raw_ww, bool)
        and math.isfinite(float(raw_ww))
        and float(raw_ww) > 0.0
    ):
        return min(tc_elapsed, float(raw_ww))
    comp_sum = 0.0
    for key in ("gpu_slot_wait_seconds", "warmup_lock_wait_seconds"):
        val = response.get(key)
        if (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
            and float(val) > 0.0
        ):
            comp_sum += float(val)
    if comp_sum > 0.0:
        return min(tc_elapsed, comp_sum)
    nested = response.get("result")
    if isinstance(nested, dict):
        return _extract_rpc_warmup_wait_seconds(nested, tc_elapsed)
    return 0.0


class _WallDeadlineExceeded(Exception):
    """Internal control-flow signal when a judge tool call hits its hard ``wall_deadline``."""


class _CompositeCancel:
    """Cancel view triggered whenever either ``primary`` or ``secondary`` is set."""

    __slots__ = ("_primary", "_secondary")

    def __init__(self, primary: Any | None, secondary: threading.Event) -> None:
        self._primary = primary
        self._secondary = secondary

    def is_set(self) -> bool:
        return bool((self._primary is not None and self._primary.is_set()) or self._secondary.is_set())

    def set(self) -> None:
        self._secondary.set()

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        if self._primary is None:
            return self._secondary.wait(timeout=timeout)
        deadline = (time.monotonic() + max(0.0, float(timeout))) if timeout is not None else None
        while not self.is_set():
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return self.is_set()
                self._secondary.wait(timeout=min(0.05, rem))
            else:
                self._secondary.wait(timeout=0.05)
        return True


def _is_model_tool_infra_error(response: Any, raw_error: str) -> tuple[bool, bool]:
    """Classify a failed judge model-tool call -> ``(is_infra_error, is_circuit_breaker)``."""

    err_lo = str(raw_error or "").lower()
    is_cb = bool(isinstance(response, dict) and response.get("circuit_breaker_open")) or (
        "warmupcircuitbreakeropen" in err_lo or "circuit breaker open" in err_lo
    )
    if is_cb:
        return True, True
    if any(
        tok in err_lo
        for tok in (
            "timeouterror",
            "timed out",
            "compute slot",
            "worker lock",
            "warmup lock",
            "worker pool",
            "out of memory",
            "cuda error",
            "modelbroker is shut down",
        )
    ):
        return True, False
    if "model worker" in err_lo and any(
        tok in err_lo for tok in ("exited", "crashed", "broken pipe", "eof", "closed", "shut down", "died")
    ):
        return True, False
    return False, False


def _assess_model_tool_contamination(
    *,
    models_active: bool,
    stage_calls: int,
    stage_infra_errors: int,
    stage_tsfm_calls: int,
    stage_tsfm_infra_errors: int,
    fit_tsfm_calls: int,
    total_calls: int,
    total_infra_errors: int,
    circuit_breaker_errors: int,
    stage_steps: int,
) -> tuple[bool, str | None]:
    """Detect catastrophic TSFM/model-tool infrastructure degradation during judge scoring.

    Leaves non-TSFM runs and isolated transient fallbacks unaffected while preventing silent
    circuit-breaker/timeout fallback storms (e.g. thousands of WarmupCircuitBreakerOpen errors)
    from being marked ``status="ok"`` / ``score_usable=True``.
    """

    if not models_active or total_infra_errors <= 0:
        return False, None
    # 1) High-rate infrastructure failure during stage streaming (>=5 errors AND >=25% stage call failure rate).
    if (
        stage_calls >= MODEL_TOOL_CONTAMINATION_MIN_STAGE_ERRORS
        and stage_infra_errors >= MODEL_TOOL_CONTAMINATION_MIN_STAGE_ERRORS
    ):
        stage_rate = float(stage_infra_errors) / float(stage_calls)
        if stage_rate >= MODEL_TOOL_CONTAMINATION_STAGE_ERROR_RATE:
            return (
                True,
                f"stage_model_tool_infra_failure_rate={stage_rate:.1%} "
                f"({stage_infra_errors}/{stage_calls} stage calls, cb={circuit_breaker_errors})",
            )
    # 2) Complete stage TSFM blackout (0% of stage TSFM calls succeeded due to infra/breaker failures,
    #    catching predictors that trip a breaker or bail out after initial step failures).
    if (
        stage_tsfm_calls >= 1
        and stage_tsfm_infra_errors == stage_tsfm_calls
        and (
            circuit_breaker_errors >= 1
            or stage_tsfm_infra_errors >= 3
            or (stage_steps >= 10 and fit_tsfm_calls >= 1)
        )
    ):
        return (
            True,
            f"stage_tsfm_blackout ({stage_tsfm_infra_errors}/{stage_tsfm_calls} stage TSFM calls failed, "
            f"cb={circuit_breaker_errors})",
        )
    # 3) Severe cumulative infra failure storm across fit()+stage (>=50 errors AND >=25% total failure rate).
    if total_infra_errors >= MODEL_TOOL_CONTAMINATION_MIN_TOTAL_ERRORS and total_calls > 0:
        total_rate = float(total_infra_errors) / float(total_calls)
        if total_rate >= MODEL_TOOL_CONTAMINATION_STAGE_ERROR_RATE:
            return (
                True,
                f"total_model_tool_infra_failure_rate={total_rate:.1%} "
                f"({total_infra_errors}/{total_calls} calls, cb={circuit_breaker_errors})",
            )
    return False, None


def _normalize_wall_deadline(wall_deadline: float | None) -> float | None:
    if wall_deadline is None or isinstance(wall_deadline, bool):
        return None
    if isinstance(wall_deadline, (int, float)):
        val = float(wall_deadline)
        if math.isfinite(val):
            return val
    return None


class _JudgeSession:
    """Shared sandboxed predictor process lifecycle and tool-call reply loop."""

    def __init__(
        self,
        run_dir: Path,
        profile: Path,
        stream: Stream,
        spec: dict[str, Any],
        runtime: Runtime,
        *,
        limits: Limits,
        step: str,
        cancel: threading.Event | None,
        model_context: Any | None = None,
        session_prefix: str = "judge",
        watchdog_name: str = "judge-watchdog",
        runner_script: str = RUNNER,
        wall_deadline: float | None = None,
    ) -> None:
        self.stream = stream
        self.spec = spec
        self.step = step
        self.cancel = cancel
        self.model_context = model_context
        self.wall_deadline: float | None = _normalize_wall_deadline(wall_deadline)
        self.wall_deadline_exceeded: bool = False

        shutil.copyfile(resources.files("ecogym.episodes").joinpath("predictor_runner.py"), run_dir / RUNNER)
        (run_dir / "tmp").mkdir(exist_ok=True)
        self.fit_future_file: str | None = None
        if stream.future_columns and stream.fit_future is not None and stream.fit_future.size > 50_000:
            self.fit_future_file = "_ecogym_fit_future.npz"
            with (run_dir / self.fit_future_file).open("wb") as fstream:
                np.savez(fstream, values=np.ascontiguousarray(stream.fit_future, dtype=np.float64))

        self.models_active = bool(model_context is not None and getattr(model_context, "enabled", False))
        self.protocol = judge_protocol_for(self.models_active)
        self.ipc_dir: Path | None = None
        self.expected_ipc_dir: Path | None = None
        self.broker: Any = None
        self.session_id: str | None = None
        self.tool_call_limit = DEFAULT_TOOL_CALL_SECONDS
        self.warmup_call_limit = DEFAULT_TSFM_WARMUP_SECONDS
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(run_dir),
            "TMPDIR": str(run_dir / "tmp"),
            "LANG": "en_US.UTF-8",
            "PYTHONHASHSEED": "0",
            **thread_limits(JUDGE_THREADS),
        }
        if self.models_active:
            from .models import IPC_DIRNAME, JUDGE_IPC_DIR_ENV, JUDGE_RPC_ENV, install_judge_shim

            install_judge_shim(run_dir)
            self.ipc_dir = run_dir / IPC_DIRNAME
            if self.ipc_dir.is_symlink():
                self.ipc_dir.unlink()
            self.ipc_dir.mkdir(parents=True, exist_ok=True)
            self.expected_ipc_dir = run_dir.resolve() / IPC_DIRNAME
            env[JUDGE_RPC_ENV] = "1"
            env[JUDGE_IPC_DIR_ENV] = str(self.ipc_dir)
            self.session_id = f"{session_prefix}-{uuid.uuid4().hex[:12]}"
            self.broker = getattr(model_context, "broker", None)
            if self.broker is None and callable(getattr(model_context, "ensure_broker", None)):
                self.broker = model_context.ensure_broker(start_http=False, cancel=cancel)
            raw_tc = getattr(model_context, "tool_call_seconds", DEFAULT_TOOL_CALL_SECONDS)
            if (
                isinstance(raw_tc, (int, float))
                and not isinstance(raw_tc, bool)
                and math.isfinite(raw_tc)
                and raw_tc > 0
            ):
                self.tool_call_limit = float(raw_tc)
            raw_warmup = getattr(model_context, "warmup_call_seconds", None)
            if (
                isinstance(raw_warmup, (int, float))
                and not isinstance(raw_warmup, bool)
                and math.isfinite(raw_warmup)
                and raw_warmup > 0
            ):
                self.warmup_call_limit = float(raw_warmup)
            elif self.tool_call_limit >= 60.0:
                self.warmup_call_limit = max(self.tool_call_limit, DEFAULT_TSFM_WARMUP_SECONDS)
            else:
                self.warmup_call_limit = self.tool_call_limit

        # The allowlisted environment above sets PYTHONHASHSEED. -I would ignore it. Keep -I's safe import path
        # and disabled user site explicitly, without inheriting any other PYTHON* environment variables.
        self.stderr = profile.with_suffix(".stderr")  # outside the program's directory: it may stat it, never read it
        argv = confine_program(
            run_dir, runtime, profile, [str(runtime.python), "-P", "-s", "-B", runner_script], logs=(self.stderr,)
        )
        self.started = time.monotonic()
        self.deadline = self.started + limits.total_seconds
        if self.wall_deadline is not None:
            self.deadline = min(self.deadline, self.wall_deadline)
        self.program = _Program(argv, run_dir, env, self.stderr)
        init_limit = self.deadline + WRITE_GRACE
        if self.wall_deadline is not None:
            init_limit = min(init_limit, self.wall_deadline)
        self.limit = [init_limit]
        self.stopped: list[str] = []
        self.over = threading.Event()
        threading.Thread(
            target=_watch,
            args=(self.program, self.limit, cancel, self.stopped, self.over),
            daemon=True,
            name=watchdog_name,
        ).start()

        self.status = "ok"
        self.model_tool_seconds = 0.0
        self.warmup_wait_seconds = 0.0
        self.rpc_wall_seconds = 0.0
        self.slot_wait_seconds = 0.0
        self.model_cache_hits = 0
        self.model_cache_misses = 0
        self.model_tool_error_count = 0
        self.model_tool_errors: list[str] = []
        self.last_model_tool_error: str | None = None
        self.model_tool_call_count = 0
        self.model_tool_infra_error_count = 0
        self.model_tool_circuit_breaker_error_count = 0
        self.stage_model_tool_call_count = 0
        self.stage_model_tool_infra_error_count = 0
        self.stage_tsfm_call_count = 0
        self.stage_tsfm_infra_error_count = 0
        self.fit_tsfm_call_count = 0
        self.model_tool_devices_used: set[str] = set()
        self.tool_extension_used = 0.0
        # Cap default tool extension at min(total_seconds, 1200s) for standard budgets (never doubling
        # 3600s -> 7200s), while preserving short-limit (<60s) test headroom bounded by 1200s.
        default_ext = (
            min(float(limits.total_seconds), 1200.0)
            if float(limits.total_seconds) >= 60.0
            else min(max(float(limits.total_seconds), self.tool_call_limit), 1200.0)
        )
        if self.wall_deadline is not None:
            default_ext = min(default_ext, max(0.0, self.wall_deadline - self.deadline))
        self.max_tool_extension = default_ext
        # Dedicated stage-warmup extension reserve so fit()-time GPU queue contention cannot
        # crush warmup_stage_tsfm's budget down to a tiny shrunk timeout (clamped by wall_deadline).
        warmup_res = (
            min(self.warmup_call_limit, 300.0)
            if (self.models_active and float(limits.total_seconds) >= 60.0)
            else 0.0
        )
        if self.wall_deadline is not None:
            warmup_res = min(warmup_res, max(0.0, self.wall_deadline - (self.deadline + self.max_tool_extension)))
        self.stage_warmup_reserve = max(0.0, float(warmup_res))
        self.stage_warmup_reserve_used = 0.0
        self.active_stage_future: np.ndarray | None = stream.stage_future
        self.active_stage_values: np.ndarray = stream.values
        self.active_probe_positions: np.ndarray | None = None
        self.collect_stage_telemetry: bool = True
        self.tabular_calls: int = 0
        self.tsfm_first_step_calls: int = 0
        self.tsfm_subsequent_calls: int = 0
        self.tsfm_first_step_uncached: bool = False
        self.tsfm_first_step_pos: int | None = None

    def stop_if_cancelled(self) -> None:
        if self.cancel is not None and self.cancel.is_set():
            self.status = "cancelled"
            raise Cancelled("judging was cancelled")

    def build_start_msg(self, *, keep_fit_snapshot: bool = False) -> dict[str, Any]:
        msg: dict[str, Any] = {
            "op": "start",
            "spec": self.spec,
            "columns": list(self.stream.columns),
            "time": iso(self.stream.fit_time, self.step),
            "rows": _rows(self.stream.fit_values),
            "stream": int(self.stream.time.size),
        }
        if keep_fit_snapshot:
            msg["keep_fit_snapshot"] = True
        if self.stream.future_columns:
            msg["future_columns"] = list(self.stream.future_columns)
            if self.fit_future_file is not None:
                msg["fit_future_file"] = self.fit_future_file
            elif self.stream.fit_future is not None:
                msg["fit_future"] = [_rows(slice_2d) for slice_2d in self.stream.fit_future]
        if self.stream.fit_segment_id is not None:
            msg["segment_id"] = [int(v) for v in _coerce_segment_id(self.stream.fit_segment_id).tolist()]
        elif self.stream.stage_segment_id is not None:
            msg["segment_id"] = [-1] * int(self.stream.fit_time.size)
        return msg

    def await_reply(
        self,
        py_budget: float,
        position: int | None,
        *,
        use_probe_overrides: bool = False,
    ) -> dict[str, Any] | None:
        return _await_predictor_reply(self, py_budget, position, use_probe_overrides=use_probe_overrides)

    def close(self) -> None:
        if self.program.process.poll() is None and (
            self.wall_deadline_exceeded
            or self.status in (
                "timeout",
                "too_many_errors",
                "fit_timeout",
                "cancelled",
                MODEL_TOOL_CONTAMINATED_STATUS,
            )
        ):
            self.program.kill()
        self.limit[0] = min(self.limit[0], time.monotonic() + CLOSE_SECONDS + WRITE_GRACE)  # closing is bounded too
        self.program.close()
        self.over.set()
        if self.models_active and self.broker is not None and self.session_id is not None:
            with contextlib.suppress(Exception):
                self.broker.close_session(self.session_id)

    def finalize_status(self, fit_seconds: float | None) -> tuple[float, float, str]:
        if self.stopped and self.status not in (
            "ok",
            "cancelled",
            MODEL_TOOL_CONTAMINATED_STATUS,
        ):  # the watchdog ended it
            self.status = (
                "cancelled"
                if self.stopped[0] == "cancelled"
                else "fit_timeout"
                if fit_seconds is None
                else "timeout"
            )
        if (
            self.wall_deadline is not None
            and self.status in ("timeout", "fit_timeout")
            and time.monotonic() >= self.wall_deadline
        ):
            self.wall_deadline_exceeded = True
        if self.status == "cancelled":
            raise Cancelled("judging was cancelled")
        total_seconds = max(0.0, (time.monotonic() - self.started) - self.slot_wait_seconds)
        python_seconds = max(0.0, total_seconds - self.rpc_wall_seconds)
        return total_seconds, python_seconds, _tail(self.stderr)


def _await_predictor_reply(
    session: _JudgeSession,
    py_budget: float,
    position: int | None,
    *,
    use_probe_overrides: bool = False,
) -> dict[str, Any] | None:
    py_remaining = max(0.01, float(py_budget))
    session_wall_deadline = _normalize_wall_deadline(getattr(session, "wall_deadline", None))
    while True:
        session.stop_if_cancelled()
        now_loop = time.monotonic()
        if session_wall_deadline is not None and now_loop >= session_wall_deadline:
            session.wall_deadline_exceeded = True
            return {"op": "timeout", "wall_deadline_exceeded": True}
        total_remaining = session.deadline - now_loop
        if session_wall_deadline is not None:
            total_remaining = min(total_remaining, session_wall_deadline - now_loop)
        if py_remaining <= 0 or total_remaining <= 0:
            if session_wall_deadline is not None and (session_wall_deadline - now_loop) <= 0.0:
                session.wall_deadline_exceeded = True
                return {"op": "timeout", "wall_deadline_exceeded": True}
            return {"op": "timeout"}
        wait_started = time.monotonic()
        msg = session.program.reply(min(py_remaining, total_remaining), session.cancel)
        py_spent = max(0.0, time.monotonic() - wait_started)
        session.stop_if_cancelled()
        if msg is None or msg.get("op") != "tool_call":
            if (
                isinstance(msg, dict)
                and msg.get("op") == "timeout"
                and session_wall_deadline is not None
                and time.monotonic() >= session_wall_deadline
            ):
                session.wall_deadline_exceeded = True
                return {**msg, "wall_deadline_exceeded": True}
            return msg
        py_remaining -= py_spent
        if not session.models_active or session.ipc_dir is None or session.session_id is None:
            if not session.program.send({
                "op": "tool_result",
                "call_id": msg.get("call_id"),
                "ok": False,
                "error": "model tools are disabled in this run",
            }):
                return None
            continue
        expected_ipc = getattr(session, "expected_ipc_dir", None)
        if (isinstance(session, _JudgeSession) or hasattr(session, "expected_ipc_dir")) and (
            expected_ipc is None or not _is_valid_ipc_dir(session.ipc_dir, expected_ipc)
        ):
            err_msg = "judge IPC directory is invalid or was replaced"
            req_method_bad = str(msg.get("method") or "").strip()
            session.model_tool_error_count = int(getattr(session, "model_tool_error_count", 0)) + 1
            labeled_bad = f"{req_method_bad}: {err_msg}" if req_method_bad else err_msg
            compact_bad = " ".join(labeled_bad.split())[:MAX_MODEL_TOOL_ERROR_LEN]
            session.last_model_tool_error = compact_bad
            errs_list = getattr(session, "model_tool_errors", None)
            if (
                isinstance(errs_list, list)
                and compact_bad not in errs_list
                and len(errs_list) < MAX_MODEL_TOOL_ERRORS
            ):
                errs_list.append(compact_bad)
            if not session.program.send({
                "op": "tool_result",
                "call_id": msg.get("call_id"),
                "ok": False,
                "error": err_msg,
            }):
                return None
            continue
        tc_started = time.monotonic()
        if session_wall_deadline is not None and tc_started >= session_wall_deadline:
            session.wall_deadline_exceeded = True
            return {"op": "timeout", "wall_deadline_exceeded": True}
        req_method = str(msg.get("method") or "").strip()
        req_payload = msg.get("payload") if isinstance(msg.get("payload"), dict) else {}
        is_stage_warmup = (
            req_method == "forecast_tsfm"
            and req_payload.get("source") == "raw_history"
            and position is not None
            and position >= 0
        )
        per_call_cap = session.warmup_call_limit if is_stage_warmup else session.tool_call_limit
        ext_remaining = max(0.0, session.max_tool_extension - session.tool_extension_used)
        warmup_res_rem = (
            max(
                0.0,
                float(getattr(session, "stage_warmup_reserve", 0.0) or 0.0)
                - float(getattr(session, "stage_warmup_reserve_used", 0.0) or 0.0),
            )
            if is_stage_warmup
            else 0.0
        )
        tc_remaining = (session.deadline - tc_started) + ext_remaining + warmup_res_rem
        if session_wall_deadline is not None:
            tc_remaining = min(tc_remaining, session_wall_deadline - tc_started)
        if tc_remaining <= 0:
            if session_wall_deadline is not None and (session_wall_deadline - tc_started) <= 0.0:
                session.wall_deadline_exceeded = True
                return {"op": "timeout", "wall_deadline_exceeded": True}
            return {"op": "timeout"}
        call_timeout = min(per_call_cap, tc_remaining)
        if session_wall_deadline is not None:
            call_timeout = min(call_timeout, max(0.01, session_wall_deadline - tc_started))
        # Extend watchdog deadline while host executes a legitimate broker tool_call (or waits on GPU slot),
        # strictly clamped to wall_deadline when present.
        next_limit = max(session.limit[0], tc_started + call_timeout + WRITE_GRACE)
        if session_wall_deadline is not None:
            next_limit = min(next_limit, session_wall_deadline)
        session.limit[0] = next_limit
        extra_kwargs: dict[str, Any] = {}
        if use_probe_overrides:
            extra_kwargs["stage_future_override"] = session.active_stage_future
            extra_kwargs["stage_values_override"] = session.active_stage_values
            extra_kwargs["probe_positions"] = session.active_probe_positions
        call_done: float | None = None
        response: dict[str, Any] | None = None
        call_box: dict[str, Any] | None = None
        wall_timer: threading.Timer | None = None
        wall_event = threading.Event() if session_wall_deadline is not None else None
        yield_cancel: Any = (
            _CompositeCancel(session.cancel, wall_event)
            if wall_event is not None
            else session.cancel
        )
        try:
            if session_wall_deadline is not None:
                assert wall_event is not None
                wall_timer = threading.Timer(max(0.01, session_wall_deadline - time.monotonic()), wall_event.set)
                wall_timer.daemon = True
                wall_timer.start()
            with judge_governor().yield_slot(cancel=yield_cancel):
                try:
                    if session_wall_deadline is None:
                        response = _execute_judge_tool_call(
                            broker=session.broker,
                            model_context=session.model_context,
                            request=msg,
                            session_id=session.session_id,
                            ipc_dir=session.ipc_dir,
                            expected_ipc=expected_ipc,
                            stream=session.stream,
                            step=session.step,
                            spec=session.spec,
                            position=position,
                            timeout=call_timeout,
                            cancel=session.cancel,
                            **extra_kwargs,
                        )
                    else:
                        call_wall_event = threading.Event()
                        call_cancel = _CompositeCancel(session.cancel, call_wall_event)
                        call_box = {}

                        def _run_tool_call(
                            _box: dict[str, Any] = call_box,
                            _req: dict[str, Any] = msg,
                            _exp_ipc: Path | None = expected_ipc,
                            _to: float = call_timeout,
                            _cancel: Any = call_cancel,
                            _extra: dict[str, Any] = extra_kwargs,
                        ) -> None:
                            try:
                                _box["response"] = _execute_judge_tool_call(
                                    broker=session.broker,
                                    model_context=session.model_context,
                                    request=_req,
                                    session_id=session.session_id,
                                    ipc_dir=session.ipc_dir,
                                    expected_ipc=_exp_ipc,
                                    stream=session.stream,
                                    step=session.step,
                                    spec=session.spec,
                                    position=position,
                                    timeout=_to,
                                    cancel=_cancel,
                                    **_extra,
                                )
                            except BaseException as exc:  # pragma: no cover - propagated below
                                _box["exc"] = exc

                        t_call = threading.Thread(target=_run_tool_call, daemon=True, name="judge-tool-call")
                        t_call.start()
                        while t_call.is_alive():
                            if session.cancel is not None and session.cancel.is_set():
                                call_wall_event.set()
                                if wall_event is not None:
                                    wall_event.set()
                                t_call.join(timeout=0.15)
                                response = call_box.get("response")
                                raise SlotCancelled("judging was cancelled")
                            rem_w = session_wall_deadline - time.monotonic()
                            if rem_w <= 0.0:
                                call_wall_event.set()
                                if wall_event is not None:
                                    wall_event.set()
                                t_call.join(timeout=0.15)
                                response = call_box.get("response")
                                session.wall_deadline_exceeded = True
                                raise _WallDeadlineExceeded()
                            t_call.join(timeout=min(0.05, rem_w))
                        if "exc" in call_box:
                            raise call_box["exc"]
                        response = call_box.get("response")
                finally:
                    call_done = time.monotonic()
                    if response is None and call_box is not None:
                        response = call_box.get("response")
                    # Pause wall-clock watchdog while waiting to re-acquire the host judge CPU slot
                    # in yield_slot.__exit__() (strictly bounded by wall_deadline when present).
                    session.limit[0] = (
                        session_wall_deadline
                        if session_wall_deadline is not None
                        else float("inf")
                    )
        except _WallDeadlineExceeded:
            session.wall_deadline_exceeded = True
            return {"op": "timeout", "wall_deadline_exceeded": True}
        except SlotCancelled:
            if session.cancel is not None and session.cancel.is_set():
                session.status = "cancelled"
                raise Cancelled("judging was cancelled") from None
            if session_wall_deadline is not None and (
                (wall_event is not None and wall_event.is_set()) or time.monotonic() >= session_wall_deadline
            ):
                session.wall_deadline_exceeded = True
                return {"op": "timeout", "wall_deadline_exceeded": True}
            session.status = "cancelled"
            raise Cancelled("judging was cancelled") from None
        finally:
            if wall_timer is not None:
                wall_timer.cancel()
            finished_at = time.monotonic()
            tc_end = finished_at if call_done is None else call_done
            tc_elapsed = max(0.0, tc_end - tc_started)
            slot_wait = max(0.0, finished_at - tc_end)
            if response is None and call_box is not None:
                response = call_box.get("response")
            rpc_wait_s = _extract_rpc_warmup_wait_seconds(response, tc_elapsed)
            active_tool_elapsed = max(0.0, tc_elapsed - rpc_wait_s)
            session.rpc_wall_seconds = float(getattr(session, "rpc_wall_seconds", 0.0) or 0.0) + tc_elapsed
            session.model_tool_seconds = (
                float(getattr(session, "model_tool_seconds", 0.0) or 0.0) + active_tool_elapsed
            )
            session.warmup_wait_seconds = float(getattr(session, "warmup_wait_seconds", 0.0) or 0.0) + rpc_wait_s
            session.slot_wait_seconds = float(getattr(session, "slot_wait_seconds", 0.0)) + slot_wait
            granted_base = min(tc_elapsed, max(0.0, session.max_tool_extension - session.tool_extension_used))
            session.tool_extension_used += granted_base
            granted_extra = 0.0
            if is_stage_warmup and tc_elapsed > granted_base:
                w_rem = max(
                    0.0,
                    float(getattr(session, "stage_warmup_reserve", 0.0) or 0.0)
                    - float(getattr(session, "stage_warmup_reserve_used", 0.0) or 0.0),
                )
                granted_extra = min(tc_elapsed - granted_base, w_rem)
                if granted_extra > 0.0 and hasattr(session, "stage_warmup_reserve_used"):
                    session.stage_warmup_reserve_used += granted_extra
            granted = granted_base + granted_extra
            session.deadline += granted + slot_wait
            if session_wall_deadline is not None:
                session.deadline = min(session.deadline, session_wall_deadline)
                session.limit[0] = min(session.deadline + WRITE_GRACE, session_wall_deadline)
            else:
                session.limit[0] = session.deadline + WRITE_GRACE
        session.stop_if_cancelled()
        if session_wall_deadline is not None and time.monotonic() >= session_wall_deadline:
            session.wall_deadline_exceeded = True
            return {"op": "timeout", "wall_deadline_exceeded": True}
        if isinstance(response, dict):
            hit = response.get("cache_hit")
            if hit is True:
                session.model_cache_hits += 1
            elif hit is False:
                session.model_cache_misses += 1
            raw_dev = response.get("device_used") or response.get("device")
            if not raw_dev and isinstance(response.get("result"), dict):
                raw_dev = response["result"].get("device_used") or response["result"].get("device")
            dev_norm = _normalize_model_device(raw_dev)
            if dev_norm:
                devs_set = getattr(session, "model_tool_devices_used", None)
                if isinstance(devs_set, set):
                    devs_set.add(dev_norm)
            raw_warn = response.get("warning")
            if isinstance(raw_warn, str) and raw_warn.strip():
                compact_warn = " ".join(raw_warn.split())[:MAX_MODEL_TOOL_ERROR_LEN]
                errs_list = getattr(session, "model_tool_errors", None)
                if (
                    isinstance(errs_list, list)
                    and compact_warn not in errs_list
                    and len(errs_list) < MAX_MODEL_TOOL_ERRORS
                ):
                    errs_list.append(compact_warn)
        if session.collect_stage_telemetry and position is not None and position >= 0:
            if req_method in ("predict_tabular", "predict_tabular_batch"):
                session.tabular_calls += 1
            elif req_method in ("forecast_tsfm", "forecast_tsfm_batch"):
                pos_int = int(position)
                if session.tsfm_first_step_pos is None:
                    session.tsfm_first_step_pos = pos_int
                if pos_int == session.tsfm_first_step_pos:
                    session.tsfm_first_step_calls += 1
                    if isinstance(response, dict) and response.get("cache_hit") is False:
                        session.tsfm_first_step_uncached = True
                else:
                    session.tsfm_subsequent_calls += 1
        is_tsfm_method = req_method in ("forecast_tsfm", "forecast_tsfm_batch")
        in_stage_step = bool(position is not None and position >= 0)
        if hasattr(session, "model_tool_call_count"):
            session.model_tool_call_count = int(getattr(session, "model_tool_call_count", 0)) + 1
        if in_stage_step:
            if hasattr(session, "stage_model_tool_call_count"):
                session.stage_model_tool_call_count = int(getattr(session, "stage_model_tool_call_count", 0)) + 1
            if is_tsfm_method and hasattr(session, "stage_tsfm_call_count"):
                session.stage_tsfm_call_count = int(getattr(session, "stage_tsfm_call_count", 0)) + 1
        elif is_tsfm_method and hasattr(session, "fit_tsfm_call_count"):
            session.fit_tsfm_call_count = int(getattr(session, "fit_tsfm_call_count", 0)) + 1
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
                    _prepare_ipc_file(session.ipc_dir, ipc_name, expected_ipc=expected_ipc)
        wire: dict[str, Any] = {
            "op": "tool_result",
            "call_id": msg.get("call_id"),
            "ok": ok,
        }
        if ok:
            wire["result"] = response.get("result")
        else:
            raw_err = str(
                (response.get("error") if isinstance(response, dict) else None)
                or "model tool call failed"
            )[:2000]
            wire["error"] = raw_err
            session.model_tool_error_count += 1
            is_infra_err, is_cb_err = _is_model_tool_infra_error(response, raw_err)
            if is_infra_err:
                if hasattr(session, "model_tool_infra_error_count"):
                    session.model_tool_infra_error_count = (
                        int(getattr(session, "model_tool_infra_error_count", 0)) + 1
                    )
                if is_cb_err and hasattr(session, "model_tool_circuit_breaker_error_count"):
                    session.model_tool_circuit_breaker_error_count = (
                        int(getattr(session, "model_tool_circuit_breaker_error_count", 0)) + 1
                    )
                if in_stage_step:
                    if hasattr(session, "stage_model_tool_infra_error_count"):
                        session.stage_model_tool_infra_error_count = (
                            int(getattr(session, "stage_model_tool_infra_error_count", 0)) + 1
                        )
                    if is_tsfm_method and hasattr(session, "stage_tsfm_infra_error_count"):
                        session.stage_tsfm_infra_error_count = (
                            int(getattr(session, "stage_tsfm_infra_error_count", 0)) + 1
                        )
            labeled_err = f"{req_method}: {raw_err}" if req_method else raw_err
            compact_err = " ".join(labeled_err.split())[:MAX_MODEL_TOOL_ERROR_LEN]
            session.last_model_tool_error = compact_err
            if (
                compact_err not in session.model_tool_errors
                and len(session.model_tool_errors) < MAX_MODEL_TOOL_ERRORS
            ):
                session.model_tool_errors.append(compact_err)
        if not session.program.send(wire):
            return None


def build_joint_future_probe_scenario(
    stream: Stream,
    *,
    max_origins: int = FUTURE_SENSITIVITY_ORIGINS,
) -> ProbeScenario | None:
    """Build one small inline ``ProbeScenario`` perturbing all ``known_future_columns`` jointly."""

    if not stream.future_columns or stream.stage_future is None or stream.ask.size == 0:
        return None
    finite_ask = np.array(
        [int(pos) for pos in stream.ask if np.any(np.isfinite(stream.stage_future[int(pos)]))],
        dtype=np.int64,
    )
    if finite_ask.size == 0:
        return None
    k = max(1, min(int(max_origins), int(finite_ask.size)))
    picks = np.unique(np.linspace(0, finite_ask.size - 1, k, dtype=np.int64))
    ask = finite_ask[picks]
    pert_future = stream.stage_future.copy()
    for ci in range(len(stream.future_columns)):
        parts: list[np.ndarray] = [stream.stage_future[:, :, ci].reshape(-1)]
        if stream.fit_future is not None and stream.fit_future.size > 0:
            parts.append(stream.fit_future[:, :, ci].reshape(-1))
        combined = np.concatenate(parts)
        fin = combined[np.isfinite(combined)]
        sub = pert_future[ask, :, ci]
        is_binary_01 = bool(
            fin.size > 0
            and np.all(np.isclose(fin, 0.0, atol=1e-9) | np.isclose(fin, 1.0, atol=1e-9))
        )
        if is_binary_01:
            # Binary {0, 1} future action/indicator columns (e.g. dilution_event) have std < 0.5 when sparse;
            # flip 0 <-> 1 so every finite entry crosses 0.5 decision thresholds while staying in-domain {0, 1}.
            pert_future[ask, :, ci] = np.where(np.isfinite(sub), np.where(sub >= 0.5, 0.0, 1.0), np.nan)
            continue
        scale = float(np.std(fin)) if fin.size >= 2 else 0.0
        if not math.isfinite(scale) or scale <= 1e-8:
            scale = max(1.0, float(np.max(np.abs(fin)))) if fin.size > 0 else 1.0
        pert_future[ask, :, ci] = np.where(np.isfinite(sub), sub + scale, np.nan)
    return ProbeScenario(ask=ask, stage_future=pert_future)


def _synthetic_scaled_stream(stream: Stream, fit_rows: int, stage_rows: int) -> Stream:
    """Construct a synthetic stream of exact ``fit_rows`` + ``stage_rows`` preserving schema and ranges."""

    total = int(fit_rows) + int(stage_rows)
    src_vals = stream.fit_values if stream.fit_values.shape[0] > 0 else stream.values
    n_cols = len(stream.columns)
    if src_vals.shape[0] == 0:
        vals = np.zeros((total, n_cols), dtype=np.float64)
    elif src_vals.shape[0] >= total:
        vals = np.asarray(src_vals[-total:], dtype=np.float64).copy()
    else:
        reps = (total + src_vals.shape[0] - 1) // src_vals.shape[0]
        tiled = np.tile(np.asarray(src_vals, dtype=np.float64), (reps, 1))[:total].copy()
        # Add deterministic scale-matched micro-jitter on tiled rows to prevent singular constant design matrices.
        idx = np.arange(total, dtype=np.float64)[:, None]
        for ci in range(n_cols):
            fin = tiled[:, ci][np.isfinite(tiled[:, ci])]
            std = float(np.std(fin)) if fin.size >= 2 else 0.0
            eps = (1e-5 * std) if (math.isfinite(std) and std > 0.0) else 0.0
            if eps > 0.0:
                mask = np.isfinite(tiled[:, ci])
                tiled[mask, ci] += eps * np.sin(0.13 * idx[mask, 0] + float(ci))
        vals = tiled

    fit_fut: np.ndarray | None = None
    stg_fut: np.ndarray | None = None
    if stream.future_columns:
        src_fut = stream.fit_future if (stream.fit_future is not None and stream.fit_future.shape[0] > 0) else (
            stream.stage_future
        )
        if src_fut is not None and src_fut.shape[0] > 0:
            if src_fut.shape[0] >= total:
                f_all = np.asarray(src_fut[-total:], dtype=np.float64).copy()
            else:
                reps = (total + src_fut.shape[0] - 1) // src_fut.shape[0]
                f_all = np.tile(np.asarray(src_fut, dtype=np.float64), (reps, 1, 1))[:total].copy()
            fit_fut = f_all[:fit_rows]
            stg_fut = f_all[fit_rows:]

    fit_seg: np.ndarray | None = None
    stg_seg: np.ndarray | None = None
    if stream.fit_segment_id is not None or stream.stage_segment_id is not None:
        src_seg = (
            stream.fit_segment_id
            if (stream.fit_segment_id is not None and stream.fit_segment_id.size > 0)
            else stream.stage_segment_id
        )
        if src_seg is None or src_seg.size == 0:
            seg_all = np.full(total, -1, dtype=np.int64)
        else:
            src_arr = _coerce_segment_id(src_seg)
            if src_arr.size >= total:
                seg_all = src_arr[-total:].copy()
            else:
                reps = (total + src_arr.size - 1) // src_arr.size
                max_id = int(np.max(src_arr)) if src_arr.size > 0 else 0
                stride = max(1, max_id + 1)
                parts = [
                    np.where(src_arr >= 0, src_arr + rep * stride, -1)
                    for rep in range(reps)
                ]
                seg_all = np.concatenate(parts)[:total].astype(np.int64, copy=False)
        fit_seg = seg_all[:fit_rows]
        stg_seg = seg_all[fit_rows:]

    times = np.arange(total, dtype=np.int64)
    return Stream(
        stage="synthetic_scaling_probe",
        columns=stream.columns,
        fit_time=times[:fit_rows],
        fit_values=vals[:fit_rows],
        time=times[fit_rows:],
        values=vals[fit_rows:],
        ask=np.arange(stage_rows, dtype=np.int64),
        future_columns=stream.future_columns,
        fit_future=fit_fut,
        stage_future=stg_fut,
        fit_segment_id=fit_seg,
        stage_segment_id=stg_seg,
    )


def _format_runner_error(reply: dict[str, Any], *, include_trace_tail: bool = False) -> str:
    """Format a predictor_runner error reply without ever collapsing to an empty string."""

    raw_msg = reply.get("message")
    msg = str(raw_msg).strip() if raw_msg is not None else ""
    raw_trace = reply.get("trace")
    trace = str(raw_trace).strip() if raw_trace is not None else ""
    if include_trace_tail and trace:
        trace_lines = [ln.strip() for ln in trace.splitlines() if ln.strip()]
        file_line = next((ln for ln in reversed(trace_lines) if ln.startswith("File ")), "")
        last_line = trace_lines[-1] if trace_lines else ""
        if not msg:
            if file_line and last_line and file_line != last_line:
                msg = f"{last_line} ({file_line})"
            else:
                msg = last_line or file_line
        elif file_line and file_line not in msg:
            msg = f"{msg} [{file_line}]"
    if not msg:
        msg = "runner reported error without message"
    return msg[:2000]


def _probe_quadratic_scaling_in_slot(
    program_dir: Path,
    stream: Stream,
    spec: dict[str, Any],
    runtime: Runtime,
    *,
    limits: Limits,
    step: str,
    cancel: threading.Event | None,
    model_context: Any | None = None,
    wall_deadline: float | None = None,
) -> dict[str, Any]:
    """Single-fit 2-point length probe (64 vs 512 rows, 3 steps each) inside an already-held slot.

    Fits the predictor ONCE on the full long prefix (512 rows), warms up once, and then times ``forecast()``
    on the trailing 64-row history vs the full 512-row history using the identical fitted model instance
    (isolated via deepcopy snapshot when available). This eliminates false-positive O(T^2) flags on O(1)
    ensembles whose ``fit()`` skips model families below minimum-sample guards at 64 rows, while preserving
    full sensitivity to true O(T)/step (O(T^2) total) ``forecast()`` scans or refits.
    """

    models_active = bool(model_context is not None and getattr(model_context, "enabled", False))
    wall_cap_target = (
        max(QUADRATIC_PROBE_WALL_CAP_SECONDS, QUADRATIC_PROBE_MODE_B_WALL_CAP_SECONDS)
        if models_active
        else QUADRATIC_PROBE_WALL_CAP_SECONDS
    )
    eff_probe_wall_cap = min(wall_cap_target, float(limits.total_seconds))
    # Enforce the 30s fit cap strictly on Python compute time (excluding broker model_tool_seconds),
    # while bounding total wall-clock (including GPU/model tool RPCs) by eff_probe_wall_cap / wall_deadline.
    probe_limits = Limits(
        fit_seconds=min(QUADRATIC_PROBE_PYTHON_FIT_CAP_SECONDS, limits.fit_seconds),
        forecast_seconds=min(15.0, limits.forecast_seconds),
        total_seconds=min(QUADRATIC_PROBE_WALL_CAP_SECONDS, limits.total_seconds),
        max_error_share=limits.max_error_share,
    )
    probe_wall_deadline = time.monotonic() + eff_probe_wall_cap
    norm_wd = _normalize_wall_deadline(wall_deadline)
    if norm_wd is not None:
        probe_wall_deadline = min(probe_wall_deadline, norm_wd)
    long_stream = _synthetic_scaled_stream(stream, QUADRATIC_PROBE_LONG_ROWS, QUADRATIC_PROBE_STEPS)
    long_rows = int(long_stream.fit_time.size)
    short_rows = min(QUADRATIC_PROBE_SHORT_ROWS, long_rows)

    def _skipped(
        short_status: str,
        long_status: str,
        *,
        wall_exceeded: bool = False,
        model_tool_s: float = 0.0,
        fit_py_s: float | None = None,
        fit_error: str | None = None,
    ) -> dict[str, Any]:
        return {
            "triggered": True,
            "status": "skipped",
            "short_rows": short_rows,
            "long_rows": long_rows,
            "steps": QUADRATIC_PROBE_STEPS,
            "short_status": short_status,
            "long_status": long_status,
            "is_quadratic": False,
            "wall_cap_seconds": round(eff_probe_wall_cap, 3),
            **({"model_tool_seconds": round(float(model_tool_s), 3)} if (models_active or model_tool_s > 0.0) else {}),
            **({"fit_python_seconds": round(float(fit_py_s), 3)} if fit_py_s is not None else {}),
            **({"fit_error": fit_error} if fit_error else {}),
            **({"wall_deadline_exceeded": True} if wall_exceeded else {}),
        }

    if time.monotonic() >= probe_wall_deadline:
        return _skipped("wall_timeout", "wall_timeout", wall_exceeded=True)

    work = Path(tempfile.mkdtemp(prefix="judge-scale-", dir=scratch_root()))
    try:
        run_dir = work / "program"
        _fresh_copy(Path(program_dir).resolve(), run_dir)
        (run_dir / SCALE_PROBE_RUNNER).write_text(_SCALE_PROBE_RUNNER_CODE, encoding="utf-8")
        session = _JudgeSession(
            run_dir,
            work / "program.sb",
            long_stream,
            spec,
            runtime,
            limits=probe_limits,
            step=step,
            cancel=cancel,
            model_context=model_context,
            session_prefix="judge-scale",
            watchdog_name="judge-scale-watchdog",
            runner_script=SCALE_PROBE_RUNNER,
            wall_deadline=probe_wall_deadline,
        )
        session.collect_stage_telemetry = False

        stamps = iso(long_stream.time, step)
        stage_rows = _rows(long_stream.values)
        stage_seg_list: list[int] | None = (
            [int(v) for v in _coerce_segment_id(long_stream.stage_segment_id).tolist()]
            if long_stream.stage_segment_id is not None
            else None
        )
        has_stage_future = bool(long_stream.future_columns and long_stream.stage_future is not None)

        def _build_step_msg(pos: int) -> dict[str, Any]:
            msg: dict[str, Any] = {"op": "step", "time": stamps[pos], "values": stage_rows[pos]}
            if stage_seg_list is not None:
                msg["segment_id"] = stage_seg_list[pos]
            if has_stage_future:
                assert long_stream.stage_future is not None
                msg["future"] = _rows(long_stream.stage_future[pos])
            return msg

        def _build_set_history_msg(n_rows: int, *, final_phase: bool) -> dict[str, Any]:
            msg: dict[str, Any] = {
                "op": "set_history",
                "columns": list(long_stream.columns),
                "time": iso(long_stream.fit_time[-n_rows:], step),
                "rows": _rows(long_stream.fit_values[-n_rows:]),
                "stream": int(long_stream.time.size),
                "final_phase": bool(final_phase),
            }
            if long_stream.fit_segment_id is not None:
                msg["segment_id"] = [
                    int(v) for v in _coerce_segment_id(long_stream.fit_segment_id[-n_rows:]).tolist()
                ]
            elif long_stream.stage_segment_id is not None:
                msg["segment_id"] = [-1] * n_rows
            return msg

        def _run_phase(n_rows: int, *, final_phase: bool) -> tuple[str, list[float]]:
            if not session.program.send(_build_set_history_msg(n_rows, final_phase=final_phase)):
                session.status = "crashed"
                return "crashed", []
            h_rep = session.await_reply(probe_limits.fit_seconds, None)
            session.stop_if_cancelled()
            if h_rep is None:
                session.status = "crashed"
                return "crashed", []
            if h_rep.get("op") == "timeout":
                session.status = "timeout"
                return "timeout", []
            if h_rep.get("op") != "history_ok":
                status = "error" if h_rep.get("op") == "error" else "crashed"
                session.status = status
                return status, []
            phase_ms: list[float] = []
            for pos in range(len(stage_rows)):
                session.stop_if_cancelled()
                tool_before = session.rpc_wall_seconds
                slot_wait_before = session.slot_wait_seconds
                step_t0 = time.monotonic()
                if not session.program.send(_build_step_msg(pos)):
                    session.status = "crashed"
                    return "crashed", phase_ms
                rep = session.await_reply(probe_limits.forecast_seconds, pos)
                step_py_ms = max(
                    0.0,
                    (time.monotonic() - step_t0)
                    - (session.rpc_wall_seconds - tool_before)
                    - (session.slot_wait_seconds - slot_wait_before),
                ) * 1000.0
                if rep is None:
                    session.status = "crashed"
                    return "crashed", phase_ms
                if rep.get("op") == "timeout":
                    session.status = "timeout"
                    return "timeout", phase_ms
                if rep.get("op") == "error":
                    session.status = "error"
                    return "error", phase_ms
                phase_ms.append(step_py_ms)
            return "ok", phase_ms

        def _run_forecast_step_phases() -> tuple[str, list[float], str, list[float]]:
            """Benchmark ``forecast_step()`` after 64 vs 512+ fresh steps on a single short-fitted model."""

            total_step_rows = QUADRATIC_PROBE_SHORT_ROWS + QUADRATIC_PROBE_LONG_ROWS + (2 * QUADRATIC_PROBE_STEPS) + 2
            step_stream = _synthetic_scaled_stream(stream, short_rows, total_step_rows)
            s_stamps = iso(step_stream.time, step)
            s_rows = _rows(step_stream.values)
            s_segs: list[int] | None = (
                [int(v) for v in _coerce_segment_id(step_stream.stage_segment_id).tolist()]
                if step_stream.stage_segment_id is not None
                else None
            )
            has_s_fut = bool(step_stream.future_columns and step_stream.stage_future is not None)

            def _step_msg_at(idx: int) -> dict[str, Any]:
                msg: dict[str, Any] = {"op": "step", "time": s_stamps[idx], "values": s_rows[idx]}
                if s_segs is not None:
                    msg["segment_id"] = s_segs[idx]
                if has_s_fut:
                    assert step_stream.stage_future is not None
                    msg["future"] = _rows(step_stream.stage_future[idx])
                return msg

            def _advance_range(lo: int, hi: int, max_sec: float) -> tuple[str, int]:
                if hi <= lo:
                    return "ok", 0
                adv_msg: dict[str, Any] = {
                    "op": "step_advance",
                    "times": s_stamps[lo:hi],
                    "rows": s_rows[lo:hi],
                    "max_seconds": max_sec,
                }
                if s_segs is not None:
                    adv_msg["segment_ids"] = s_segs[lo:hi]
                if has_s_fut:
                    assert step_stream.stage_future is not None
                    adv_msg["futures"] = [_rows(step_stream.stage_future[i]) for i in range(lo, hi)]
                if not session.program.send(adv_msg):
                    session.status = "crashed"
                    return "crashed", 0
                adv_rep = session.await_reply(min(probe_limits.total_seconds, max_sec + 5.0), None)
                session.stop_if_cancelled()
                if adv_rep is None:
                    session.status = "crashed"
                    return "crashed", 0
                if adv_rep.get("op") == "timeout":
                    session.status = "timeout"
                    return "timeout", 0
                if adv_rep.get("op") != "advance_ok":
                    st = "error" if adv_rep.get("op") == "error" else "crashed"
                    session.status = st
                    return st, 0
                return "ok", int(adv_rep.get("steps") or 0)

            def _time_range(lo: int, count: int) -> tuple[str, list[float]]:
                out_ms: list[float] = []
                for idx in range(lo, min(len(s_rows), lo + count)):
                    session.stop_if_cancelled()
                    tool_before = session.rpc_wall_seconds
                    slot_wait_before = session.slot_wait_seconds
                    step_t0 = time.monotonic()
                    if not session.program.send(_step_msg_at(idx)):
                        session.status = "crashed"
                        return "crashed", out_ms
                    rep = session.await_reply(probe_limits.forecast_seconds, idx)
                    step_py_ms = max(
                        0.0,
                        (time.monotonic() - step_t0)
                        - (session.rpc_wall_seconds - tool_before)
                        - (session.slot_wait_seconds - slot_wait_before),
                    ) * 1000.0
                    if rep is None:
                        session.status = "crashed"
                        return "crashed", out_ms
                    if rep.get("op") == "timeout":
                        session.status = "timeout"
                        return "timeout", out_ms
                    if rep.get("op") == "error":
                        session.status = "error"
                        return "error", out_ms
                    out_ms.append(step_py_ms)
                return "ok", out_ms

            refit_msg: dict[str, Any] = {
                "op": "refit_short",
                "columns": list(step_stream.columns),
                "time": iso(step_stream.fit_time, step),
                "rows": _rows(step_stream.fit_values),
                "stream": int(step_stream.time.size),
            }
            if step_stream.future_columns and step_stream.fit_future is not None:
                refit_msg["fit_future"] = [_rows(slice_2d) for slice_2d in step_stream.fit_future]
            if step_stream.fit_segment_id is not None:
                refit_msg["segment_id"] = [int(v) for v in _coerce_segment_id(step_stream.fit_segment_id).tolist()]
            elif step_stream.stage_segment_id is not None:
                refit_msg["segment_id"] = [-1] * int(step_stream.fit_time.size)
            if not session.program.send(refit_msg):
                session.status = "crashed"
                return "crashed", [], "crashed", []
            rf_rep = session.await_reply(probe_limits.fit_seconds, None)
            session.stop_if_cancelled()
            if rf_rep is None or rf_rep.get("op") != "refit_ok":
                st = (
                    "timeout"
                    if rf_rep and rf_rep.get("op") == "timeout"
                    else "error"
                    if rf_rep and rf_rep.get("op") == "error"
                    else "crashed"
                )
                session.status = st
                return st, [], st, []

            # Warm up 1 step + advance to depth short_rows (64), then time QUADRATIC_PROBE_STEPS steps.
            adv_short_st, adv_short_done = _advance_range(0, short_rows, min(10.0, probe_limits.forecast_seconds))
            if adv_short_st != "ok":
                return adv_short_st, [], "skipped", []
            s_st, s_ms = _time_range(adv_short_done, QUADRATIC_PROBE_STEPS)
            if s_st != "ok":
                return s_st, s_ms, "skipped", []
            cur_idx = adv_short_done + len(s_ms)
            # Advance another long_rows (512) fresh steps so both empty-init and fit-init buffers scale >=5x.
            target_long_end = min(len(s_rows) - QUADRATIC_PROBE_STEPS, cur_idx + long_rows)
            adv_long_st, adv_long_done = _advance_range(
                cur_idx, target_long_end, min(12.0, probe_limits.forecast_seconds)
            )
            if adv_long_st != "ok":
                return s_st, s_ms, adv_long_st, []
            l_st, l_ms = _time_range(cur_idx + adv_long_done, QUADRATIC_PROBE_STEPS)
            return s_st, s_ms, l_st, l_ms

        short_status = "skipped"
        long_status = "skipped"
        short_ms: list[float] = []
        long_ms: list[float] = []
        fit_seconds: float | None = None
        fit_python_seconds: float | None = None
        fit_error: str | None = None
        probe_mode = "forecast"
        try:
            fit_tool_before = session.rpc_wall_seconds
            fit_slot_before = session.slot_wait_seconds
            session.program.send(session.build_start_msg(keep_fit_snapshot=True))
            reply = session.await_reply(probe_limits.fit_seconds, None)
            session.stop_if_cancelled()
            if not reply or reply.get("op") != "ready":
                fit_status = (
                    "fit_failed"
                    if reply and reply.get("op") == "error"
                    else "fit_timeout"
                    if reply
                    else "crashed"
                )
                if reply and reply.get("op") == "error":
                    fit_error = _format_runner_error(reply, include_trace_tail=True)[:400]
                session.status = fit_status
                short_status = fit_status
                long_status = fit_status
            else:
                fit_seconds = float(reply.get("seconds", 0.0))
                fit_tool_s = max(0.0, session.rpc_wall_seconds - fit_tool_before)
                fit_slot_s = max(0.0, session.slot_wait_seconds - fit_slot_before)
                fit_python_seconds = max(0.0, fit_seconds - fit_tool_s - fit_slot_s)
                has_step = bool(reply.get("has_step"))
                if has_step:
                    probe_mode = "forecast_step"
                    short_status, short_ms, long_status, long_ms = _run_forecast_step_phases()
                else:
                    # 1-step warmup on the fitted model so cold-cache / lazy-import overhead does not skew timing.
                    warm_ok = True
                    if stage_rows:
                        if not session.program.send(_build_step_msg(0)):
                            session.status = "crashed"
                            short_status = long_status = "crashed"
                            warm_ok = False
                        else:
                            warm_rep = session.await_reply(probe_limits.forecast_seconds, 0)
                            session.stop_if_cancelled()
                            if warm_rep is None:
                                session.status = "crashed"
                                short_status = long_status = "crashed"
                                warm_ok = False
                            elif warm_rep.get("op") == "timeout":
                                session.status = "timeout"
                                short_status = long_status = "timeout"
                                warm_ok = False
                            elif warm_rep.get("op") == "error":
                                session.status = "error"
                                short_status = long_status = "error"
                                warm_ok = False
                    if warm_ok:
                        short_status, short_ms = _run_phase(short_rows, final_phase=False)
                        if short_status == "ok":
                            long_status, long_ms = _run_phase(long_rows, final_phase=True)
        finally:
            session.close()
        session.finalize_status(fit_seconds)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    if short_status != "ok" or long_status != "ok" or not short_ms or not long_ms:
        return _skipped(
            short_status,
            long_status,
            wall_exceeded=bool(session.wall_deadline_exceeded),
            model_tool_s=session.model_tool_seconds,
            fit_py_s=fit_python_seconds,
            fit_error=fit_error,
        )
    ms_short = float(np.median(short_ms))
    ms_long = float(np.median(long_ms))
    ratio = ms_long / max(ms_short, 0.05)
    is_quad = bool(math.isfinite(ratio) and ratio >= QUADRATIC_PROBE_RATIO_THRESHOLD)
    return {
        "triggered": True,
        "status": "ok",
        "mode": probe_mode,
        "short_rows": short_rows,
        "long_rows": long_rows,
        "steps": QUADRATIC_PROBE_STEPS,
        "ms_short": round(ms_short, 3),
        "ms_long": round(ms_long, 3),
        "ratio": round(ratio, 3),
        "is_quadratic": is_quad,
        "single_fit": True,
        "wall_cap_seconds": round(eff_probe_wall_cap, 3),
        **(
            {"model_tool_seconds": round(float(session.model_tool_seconds), 3)}
            if (models_active or session.model_tool_seconds > 0.0)
            else {}
        ),
        **({"fit_python_seconds": round(float(fit_python_seconds), 3)} if fit_python_seconds is not None else {}),
    }


def _run_or_reuse_quadratic_probe_in_slot(
    program_dir: Path,
    stream: Stream,
    spec: dict[str, Any],
    runtime: Runtime,
    *,
    limits: Limits,
    step: str,
    cancel: threading.Event | None,
    model_context: Any | None = None,
    wall_deadline: float | None = None,
) -> dict[str, Any] | None:
    """Reuse a cached quadratic-probe verdict or single-flight execute one bounded by hard wall-clock."""

    models_active = bool(model_context is not None and getattr(model_context, "enabled", False))
    qp_key = _quadratic_probe_cache_key(program_dir, stream, spec, step=step, models_active=models_active)
    norm_wd = _normalize_wall_deadline(wall_deadline)
    wait_wall_cap = (
        max(QUADRATIC_PROBE_WALL_CAP_SECONDS, QUADRATIC_PROBE_MODE_B_WALL_CAP_SECONDS)
        if models_active
        else QUADRATIC_PROBE_WALL_CAP_SECONDS
    )
    overall_wait_cap = time.monotonic() + min(wait_wall_cap, float(limits.total_seconds))
    if norm_wd is not None:
        overall_wait_cap = min(overall_wait_cap, norm_wd)

    while True:
        if cancel is not None and cancel.is_set():
            raise Cancelled("judging was cancelled")
        if norm_wd is not None and (norm_wd - time.monotonic()) <= 5.0:
            return None
        inflight_entry: dict[str, Any] | None = None
        own_entry: dict[str, Any] | None = None
        with _QUADRATIC_PROBE_CACHE_LOCK:
            cached = _QUADRATIC_PROBE_CACHE.get(qp_key)
            if cached is not None:
                _QUADRATIC_PROBE_CACHE.move_to_end(qp_key)
                return {**cached, "cached": True}
            inflight_entry = _QUADRATIC_PROBE_INFLIGHT.get(qp_key)
            if inflight_entry is None:
                own_entry = {"event": threading.Event(), "result": None}
                _QUADRATIC_PROBE_INFLIGHT[qp_key] = own_entry

        if inflight_entry is not None:
            inflight_ev: threading.Event = inflight_entry["event"]
            try:
                with judge_governor().yield_slot(cancel=cancel):
                    while not inflight_ev.is_set():
                        if cancel is not None and cancel.is_set():
                            raise Cancelled("judging was cancelled")
                        rem_w = overall_wait_cap - time.monotonic()
                        if rem_w <= 0.0:
                            break
                        inflight_ev.wait(timeout=min(0.1, rem_w))
            except SlotCancelled:
                raise Cancelled("judging was cancelled") from None
            with _QUADRATIC_PROBE_CACHE_LOCK:
                cached_after = _QUADRATIC_PROBE_CACHE.get(qp_key)
                if cached_after is not None:
                    _QUADRATIC_PROBE_CACHE.move_to_end(qp_key)
                    return {**cached_after, "cached": True}
            shared_res = inflight_entry.get("result")
            if isinstance(shared_res, dict):
                return {**shared_res, "cached": True}
            if time.monotonic() >= overall_wait_cap:
                return {
                    "triggered": True,
                    "status": "skipped",
                    "short_rows": QUADRATIC_PROBE_SHORT_ROWS,
                    "long_rows": QUADRATIC_PROBE_LONG_ROWS,
                    "steps": QUADRATIC_PROBE_STEPS,
                    "short_status": "wall_timeout",
                    "long_status": "wall_timeout",
                    "is_quadratic": False,
                    "wall_deadline_exceeded": True,
                }
            if norm_wd is not None and (norm_wd - time.monotonic()) <= 5.0:
                return None
            continue

        assert own_entry is not None
        own_ev: threading.Event = own_entry["event"]
        try:
            res = _probe_quadratic_scaling_in_slot(
                program_dir,
                stream,
                spec,
                runtime,
                limits=limits,
                step=step,
                cancel=cancel,
                model_context=model_context,
                wall_deadline=norm_wd,
            )
            if isinstance(res, dict):
                own_entry["result"] = dict(res)
                if res.get("status") == "ok":
                    with _QUADRATIC_PROBE_CACHE_LOCK:
                        _QUADRATIC_PROBE_CACHE[qp_key] = dict(res)
                        _QUADRATIC_PROBE_CACHE.move_to_end(qp_key)
                        while len(_QUADRATIC_PROBE_CACHE) > _QUADRATIC_PROBE_CACHE_MAX:
                            _QUADRATIC_PROBE_CACHE.popitem(last=False)
            return res
        finally:
            with _QUADRATIC_PROBE_CACHE_LOCK:
                if _QUADRATIC_PROBE_INFLIGHT.get(qp_key) is own_entry:
                    _QUADRATIC_PROBE_INFLIGHT.pop(qp_key, None)
            own_ev.set()


def probe_quadratic_scaling(
    program_dir: Path,
    stream: Stream,
    spec: dict[str, Any],
    runtime: Runtime,
    *,
    limits: Limits | None = None,
    step: str = "1h",
    cancel: threading.Event | None = None,
    model_context: Any | None = None,
    wall_deadline: float | None = None,
) -> dict[str, Any]:
    """Run the black-box 2-point length probe (64 vs 512 rows, 3 steps each) to detect O(T^2) inference."""

    limits = limits or Limits()
    try:
        with judge_governor().slot(cancel=cancel):
            return _probe_quadratic_scaling_in_slot(
                program_dir,
                stream,
                spec,
                runtime,
                limits=limits,
                step=step,
                cancel=cancel,
                model_context=model_context,
                wall_deadline=wall_deadline,
            )
    except SlotCancelled:
        raise Cancelled("judging was cancelled") from None


def _execute_scenarios_on_session(
    session: _JudgeSession,
    base_stream: Stream,
    scenarios: Sequence[ProbeScenario],
    *,
    targets: Sequence[str],
    horizons: Sequence[int],
    limits: Limits,
    step: str,
    has_step: bool,
    base_predicted: dict[int, np.ndarray] | None,
    need_initial_reset: bool,
    release_snapshot_on_last: bool = True,
) -> tuple[list[np.ndarray], str, list[str]]:
    """Run counterfactual ``ProbeScenario`` list on an already-fitted ``_JudgeSession``."""

    predicted_list = [
        np.full((len(targets), len(horizons), int(scen.ask.size)), np.nan, dtype=np.float64)
        for scen in scenarios
    ]
    if not scenarios:
        return predicted_list, "ok", []
    all_ask_lists = [scen.ask for scen in scenarios if scen.ask.size > 0]
    union_ask = np.unique(np.concatenate(all_ask_lists)) if all_ask_lists else np.empty(0, dtype=np.int64)
    if union_ask.size == 0:
        return predicted_list, "ok", []

    prev_collect = session.collect_stage_telemetry
    session.collect_stage_telemetry = False
    scen_status = "ok"
    scen_errors: list[str] = []
    scen_err_counts: list[int] = [0 for _ in scenarios]
    stamps = iso(base_stream.time, step)
    base_rows = _rows(base_stream.values)
    base_seg_list: list[int] | None = (
        [int(v) for v in _coerce_segment_id(base_stream.stage_segment_id).tolist()]
        if base_stream.stage_segment_id is not None
        else None
    )
    has_base_fut = bool(base_stream.future_columns and base_stream.stage_future is not None)
    max_err = max(1, int(limits.max_error_share * max(1, int(union_ask.size) * max(1, len(scenarios)))))

    def await_reply(py_budget: float, position: int | None) -> dict[str, Any] | None:
        return session.await_reply(py_budget, position, use_probe_overrides=True)

    def _reset_runner(*, final_scenario: bool = False) -> bool:
        nonlocal scen_status
        session.active_stage_future = base_stream.stage_future
        session.active_stage_values = base_stream.values
        session.active_probe_positions = None
        if not session.program.send({"op": "reset", "final_scenario": bool(final_scenario)}):
            scen_status = "crashed"
            return False
        rep = await_reply(limits.fit_seconds, None)
        if rep is None:
            scen_status = "crashed"
            return False
        if rep.get("op") == "timeout":
            scen_status = "timeout"
            return False
        if rep.get("op") != "reset_ok":
            scen_status = "fit_failed" if rep.get("op") == "error" else "crashed"
            if rep.get("op") == "error":
                scen_errors.append(_format_runner_error(rep, include_trace_tail=True))
            return False
        return True

    def _stream_single_scenario(g_idx: int, scen: ProbeScenario, *, final_scenario: bool) -> None:
        nonlocal scen_status
        if not _reset_runner(final_scenario=final_scenario):
            return
        if scen.ask.size == 0:
            return
        ask_map = {int(p): i for i, p in enumerate(scen.ask)}
        scen_max = int(scen.ask[-1])
        scen_vals = scen.stage_values if scen.stage_values is not None else base_stream.values
        scen_rows = _rows(scen_vals) if scen.stage_values is not None else base_rows
        scen_fut = scen.stage_future if scen.stage_future is not None else base_stream.stage_future
        has_sf = bool(base_stream.future_columns and scen_fut is not None)
        has_hist_override = scen.stage_values is not None
        for pos in range(scen_max + 1):
            session.stop_if_cancelled()
            session.active_stage_values = scen_vals
            session.active_stage_future = (
                scen_fut if (has_hist_override or pos in ask_map) else base_stream.stage_future
            )
            session.active_probe_positions = scen.ask if pos in ask_map else None
            s_msg: dict[str, Any] = {"op": "step", "time": stamps[pos], "values": scen_rows[pos]}
            if base_seg_list is not None:
                s_msg["segment_id"] = base_seg_list[pos]
            if has_sf:
                assert session.active_stage_future is not None
                s_msg["future"] = _rows(session.active_stage_future[pos])
            if not session.program.send(s_msg):
                scen_status = "crashed"
                return
            rep = await_reply(limits.forecast_seconds, pos)
            if rep is None:
                scen_status = "crashed"
                return
            if rep.get("op") == "timeout":
                scen_status = "timeout"
                return
            if rep.get("op") == "error":
                scen_errors.append(_format_runner_error(rep, include_trace_tail=True))
                if pos in ask_map:
                    scen_err_counts[g_idx] += 1
                if len(scen_errors) > max_err:
                    scen_status = "too_many_errors"
                    return
                continue
            if pos in ask_map:
                predicted_list[g_idx][:, :, ask_map[pos]] = _extract_reply_matrix(rep, targets, horizons)

    try:
        use_sparse = not has_step
        did_dirty = need_initial_reset
        if use_sparse and base_predicted is not None:
            check_pos = int(union_ask[-1])
            if check_pos > 0 and check_pos in base_predicted:
                if did_dirty:
                    if not _reset_runner(final_scenario=False):
                        return predicted_list, scen_status, scen_errors
                    did_dirty = False
                rows_msg: dict[str, Any] = {"op": "rows", "times": stamps[:check_pos], "rows": base_rows[:check_pos]}
                if base_seg_list is not None:
                    rows_msg["segment_ids"] = base_seg_list[:check_pos]
                if not session.program.send(rows_msg):
                    scen_status = "crashed"
                if scen_status == "ok":
                    session.active_stage_values = base_stream.values
                    session.active_stage_future = base_stream.stage_future
                    session.active_probe_positions = np.array([check_pos], dtype=np.int64)
                    check_msg: dict[str, Any] = {
                        "op": "step",
                        "time": stamps[check_pos],
                        "values": base_rows[check_pos],
                    }
                    if base_seg_list is not None:
                        check_msg["segment_id"] = base_seg_list[check_pos]
                    if has_base_fut:
                        assert base_stream.stage_future is not None
                        check_msg["future"] = _rows(base_stream.stage_future[check_pos])
                    if not session.program.send(check_msg):
                        scen_status = "crashed"
                    else:
                        chk_reply = await_reply(limits.forecast_seconds, check_pos)
                        if chk_reply is None:
                            scen_status = "crashed"
                        elif chk_reply.get("op") == "timeout":
                            scen_status = "timeout"
                        elif chk_reply.get("op") == "error":
                            scen_errors.append(_format_runner_error(chk_reply, include_trace_tail=True))
                            use_sparse = False
                        else:
                            got_mat = _extract_reply_matrix(chk_reply, targets, horizons)
                            exp_mat = np.asarray(base_predicted[check_pos], dtype=np.float64)
                            use_sparse = bool(
                                np.allclose(got_mat, exp_mat, atol=1e-5, rtol=1e-4, equal_nan=True)
                            )
                did_dirty = True

        if scen_status == "ok" and use_sparse:
            for g_idx, scen in enumerate(scenarios):
                if scen_status != "ok":
                    break
                if (g_idx > 0 or did_dirty) and not _reset_runner(
                    final_scenario=bool(release_snapshot_on_last and g_idx == len(scenarios) - 1)
                ):
                    break
                did_dirty = True
                if scen.ask.size == 0:
                    continue
                scen_vals = scen.stage_values if scen.stage_values is not None else base_stream.values
                scen_rows = _rows(scen_vals) if scen.stage_values is not None else base_rows
                session.active_stage_values = scen_vals
                session.active_stage_future = (
                    scen.stage_future if scen.stage_future is not None else base_stream.stage_future
                )
                session.active_probe_positions = scen.ask
                has_scen_fut = bool(base_stream.future_columns and session.active_stage_future is not None)
                prev_pos = -1
                for ask_idx, raw_pos in enumerate(scen.ask):
                    pos = int(raw_pos)
                    session.stop_if_cancelled()
                    if pos > prev_pos + 1:
                        rows_chunk: dict[str, Any] = {
                            "op": "rows",
                            "times": stamps[prev_pos + 1 : pos],
                            "rows": scen_rows[prev_pos + 1 : pos],
                        }
                        if base_seg_list is not None:
                            rows_chunk["segment_ids"] = base_seg_list[prev_pos + 1 : pos]
                        if not session.program.send(rows_chunk):
                            scen_status = "crashed"
                            break
                    step_msg: dict[str, Any] = {"op": "step", "time": stamps[pos], "values": scen_rows[pos]}
                    if base_seg_list is not None:
                        step_msg["segment_id"] = base_seg_list[pos]
                    if has_scen_fut:
                        assert session.active_stage_future is not None
                        step_msg["future"] = _rows(session.active_stage_future[pos])
                    if not session.program.send(step_msg):
                        scen_status = "crashed"
                        break
                    rep = await_reply(limits.forecast_seconds, pos)
                    if rep is None:
                        scen_status = "crashed"
                        break
                    if rep.get("op") == "timeout":
                        scen_status = "timeout"
                        break
                    if rep.get("op") == "error":
                        scen_errors.append(_format_runner_error(rep, include_trace_tail=True))
                        scen_err_counts[g_idx] += 1
                        if len(scen_errors) > max_err:
                            scen_status = "too_many_errors"
                            break
                        prev_pos = pos
                        continue
                    predicted_list[g_idx][:, :, ask_idx] = _extract_reply_matrix(rep, targets, horizons)
                    prev_pos = pos
        elif scen_status == "ok":
            # Stateful forecast() or forecast_step() predictors:
            # 1) Future-only scenarios share one unperturbed streaming pass via non-mutating probe_at clones.
            # 2) Historical stage_values overrides stream their own perturbed history after reset_to_fit.
            fut_only_indices = [i for i, sc in enumerate(scenarios) if sc.stage_values is None and sc.ask.size > 0]
            hist_pert_indices = [i for i, sc in enumerate(scenarios) if sc.stage_values is not None and sc.ask.size > 0]

            if fut_only_indices:
                if did_dirty:
                    if not _reset_runner(final_scenario=False):
                        return predicted_list, scen_status, scen_errors
                    did_dirty = False
                ask_maps = {
                    g_idx: {int(p): i for i, p in enumerate(scenarios[g_idx].ask)}
                    for g_idx in fut_only_indices
                }
                max_pos = max(int(scenarios[g_idx].ask[-1]) for g_idx in fut_only_indices)
                deepcopy_failed = False
                for pos in range(max_pos + 1):
                    session.stop_if_cancelled()
                    wanting = [g_idx for g_idx in fut_only_indices if pos in ask_maps[g_idx]]
                    for g_idx in wanting:
                        scen = scenarios[g_idx]
                        session.active_stage_values = base_stream.values
                        session.active_stage_future = (
                            scen.stage_future if scen.stage_future is not None else base_stream.stage_future
                        )
                        session.active_probe_positions = scen.ask
                        p_msg: dict[str, Any] = {"op": "probe_at", "time": stamps[pos], "values": base_rows[pos]}
                        if base_seg_list is not None:
                            p_msg["segment_id"] = base_seg_list[pos]
                        if base_stream.future_columns and session.active_stage_future is not None:
                            p_msg["future"] = _rows(session.active_stage_future[pos])
                        if not session.program.send(p_msg):
                            scen_status = "crashed"
                            break
                        rep = await_reply(limits.forecast_seconds, pos)
                        if rep is None:
                            scen_status = "crashed"
                            break
                        if rep.get("op") == "timeout":
                            scen_status = "timeout"
                            break
                        if rep.get("op") == "deepcopy_failed":
                            deepcopy_failed = True
                            break
                        if rep.get("op") == "error":
                            scen_errors.append(_format_runner_error(rep, include_trace_tail=True))
                            scen_err_counts[g_idx] += 1
                            if len(scen_errors) > max_err:
                                scen_status = "too_many_errors"
                                break
                            continue
                        predicted_list[g_idx][:, :, ask_maps[g_idx][pos]] = _extract_reply_matrix(
                            rep, targets, horizons
                        )
                    if scen_status != "ok" or deepcopy_failed:
                        break
                    if pos < max_pos:
                        session.active_stage_values = base_stream.values
                        session.active_stage_future = base_stream.stage_future
                        session.active_probe_positions = None
                        adv_msg: dict[str, Any] = {"op": "step", "time": stamps[pos], "values": base_rows[pos]}
                        if base_seg_list is not None:
                            adv_msg["segment_id"] = base_seg_list[pos]
                        if has_base_fut:
                            assert base_stream.stage_future is not None
                            adv_msg["future"] = _rows(base_stream.stage_future[pos])
                        if not session.program.send(adv_msg):
                            scen_status = "crashed"
                            break
                        adv_rep = await_reply(limits.forecast_seconds, pos)
                        if adv_rep is None:
                            scen_status = "crashed"
                            break
                        if adv_rep.get("op") == "timeout":
                            scen_status = "timeout"
                            break
                        if adv_rep.get("op") == "error":
                            scen_errors.append(_format_runner_error(adv_rep, include_trace_tail=True))
                            if len(scen_errors) > max_err:
                                scen_status = "too_many_errors"
                                break
                did_dirty = True
                if scen_status == "ok" and deepcopy_failed:
                    for k_idx, g_idx in enumerate(fut_only_indices):
                        if scen_status != "ok":
                            break
                        is_last = bool(
                            release_snapshot_on_last
                            and (k_idx == len(fut_only_indices) - 1)
                            and not hist_pert_indices
                        )
                        _stream_single_scenario(g_idx, scenarios[g_idx], final_scenario=is_last)

            if scen_status == "ok" and hist_pert_indices:
                for k_idx, g_idx in enumerate(hist_pert_indices):
                    if scen_status != "ok":
                        break
                    is_last = bool(release_snapshot_on_last and k_idx == len(hist_pert_indices) - 1)
                    _stream_single_scenario(g_idx, scenarios[g_idx], final_scenario=is_last)

        session.stop_if_cancelled()
    finally:
        session.collect_stage_telemetry = prev_collect
    session._last_scenario_error_counts = list(scen_err_counts)  # type: ignore[attr-defined]
    return predicted_list, scen_status, scen_errors


def run_predictor(
    program_dir: Path,
    stream: Stream,
    spec: dict[str, Any],
    runtime: Runtime,
    *,
    limits: Limits | None = None,
    step: str = "1h",
    cancel: threading.Event | None = None,
    model_context: Any | None = None,
    probe_scenarios: Sequence[ProbeScenario] | None = None,
    check_runtime_diagnostics: bool = True,
    wall_deadline: float | None = None,
) -> Run:
    """Fit and stream one predictor; forecasts for origins it misses are NaN.

    When ``probe_scenarios`` is provided (strictly non-sealed stages only), counterfactual scenarios run
    inline inside the SAME sandbox session using ``keep_fit_snapshot=True`` so ``fit()`` executes once.
    """

    if probe_scenarios is not None and stream.stage in SEALED_STAGES:
        raise PermissionError(f"run_predictor probe_scenarios cannot access sealed stage {stream.stage}")
    limits = limits or Limits()
    eff_wall_deadline = _normalize_wall_deadline(wall_deadline)
    models_active = bool(model_context is not None and getattr(model_context, "enabled", False))
    proto = judge_protocol_for(models_active)

    def _wall_timeout_run() -> Run:
        targets, horizons = spec["targets"], spec["horizons"]
        p_runs = (
            [
                Run(
                    np.full((len(targets), len(horizons), int(scen.ask.size)), np.nan, dtype=np.float64),
                    "timeout",
                    [],
                    None,
                    0.0,
                    "",
                    protocol=proto,
                    wall_deadline_exceeded=True,
                )
                for scen in probe_scenarios
            ]
            if probe_scenarios is not None
            else None
        )
        return Run(
            np.full((len(targets), len(horizons), stream.ask.size), np.nan, dtype=np.float64),
            "timeout",
            [],
            None,
            0.0,
            "",
            protocol=proto,
            probe_runs=p_runs,
            wall_deadline_exceeded=True,
        )

    if eff_wall_deadline is not None and time.monotonic() >= eff_wall_deadline:
        return _wall_timeout_run()

    run_diags = bool(
        check_runtime_diagnostics
        and stream.stage not in SEALED_STAGES
        and stream.stage != SCORED_STAGE
    )
    gov = judge_governor()
    slot_kwargs: dict[str, Any] = {"cancel": cancel}
    if eff_wall_deadline is not None and _accepts_kwarg(gov.slot, "timeout"):
        slot_rem = eff_wall_deadline - time.monotonic()
        if slot_rem <= 0.0:
            return _wall_timeout_run()
        slot_kwargs["timeout"] = max(0.05, slot_rem)
    try:
        with gov.slot(**slot_kwargs):
            if eff_wall_deadline is not None and time.monotonic() >= eff_wall_deadline:
                return _wall_timeout_run()
            work = Path(tempfile.mkdtemp(prefix="judge-", dir=scratch_root()))
            try:
                run_dir = work / "program"
                _fresh_copy(Path(program_dir).resolve(), run_dir)
                run = _run_in(
                    run_dir,
                    work / "program.sb",
                    stream,
                    spec,
                    runtime,
                    limits=limits,
                    step=step,
                    cancel=cancel,
                    model_context=model_context,
                    probe_scenarios=probe_scenarios,
                    check_runtime_diagnostics=run_diags,
                    wall_deadline=eff_wall_deadline,
                )
            finally:
                shutil.rmtree(work, ignore_errors=True)
            if (
                run_diags
                and (eff_wall_deadline is None or (eff_wall_deadline - time.monotonic()) > 5.0)
                and _should_trigger_quadratic_probe(run, models_active=models_active)
            ):
                run.quadratic_probe = _run_or_reuse_quadratic_probe_in_slot(
                    program_dir,
                    stream,
                    spec,
                    runtime,
                    limits=limits,
                    step=step,
                    cancel=cancel,
                    model_context=model_context,
                    wall_deadline=eff_wall_deadline,
                )
            return run
    except TimeoutError:
        if eff_wall_deadline is not None:
            return _wall_timeout_run()
        raise
    except SlotCancelled:
        raise Cancelled("judging was cancelled") from None


def _run_in(
    run_dir: Path,
    profile: Path,
    stream: Stream,
    spec: dict[str, Any],
    runtime: Runtime,
    *,
    limits: Limits,
    step: str,
    cancel: threading.Event | None,
    model_context: Any | None = None,
    probe_scenarios: Sequence[ProbeScenario] | None = None,
    check_runtime_diagnostics: bool = False,
    wall_deadline: float | None = None,
) -> Run:
    session = _JudgeSession(
        run_dir,
        profile,
        stream,
        spec,
        runtime,
        limits=limits,
        step=step,
        cancel=cancel,
        model_context=model_context,
        session_prefix="judge",
        watchdog_name="judge-watchdog",
        wall_deadline=wall_deadline,
    )
    targets, horizons = spec["targets"], spec["horizons"]
    predicted = np.full((len(targets), len(horizons), stream.ask.size), np.nan)
    errors: list[str] = []
    fit_seconds: float | None = None
    step_ms: list[float] = []
    stage_steps = 0
    last_stage_step_pos: int | None = None

    user_scenarios = list(probe_scenarios) if probe_scenarios is not None else []
    joint_future_scen = (
        build_joint_future_probe_scenario(stream)
        if (
            check_runtime_diagnostics
            and stream.stage not in SEALED_STAGES
            and stream.stage != SCORED_STAGE
            and stream.future_columns
        )
        else None
    )
    need_snapshot = bool(user_scenarios or joint_future_scen is not None)
    main_status = "ok"
    main_stopped: list[str] = []
    main_wall_deadline_exceeded: bool | None = None
    main_total_seconds: float | None = None
    main_python_seconds: float | None = None
    main_stage_python_seconds: float | None = None
    main_model_tool_seconds: float | None = None
    main_warmup_wait_seconds: float | None = None
    main_model_cache_hits: int | None = None
    main_model_cache_misses: int | None = None
    main_model_tool_error_count: int | None = None
    main_model_tool_errors: list[str] | None = None
    main_last_model_tool_error: str | None = None
    main_model_tool_call_count: int | None = None
    main_model_tool_infra_error_count: int | None = None
    main_model_tool_contaminated: bool = False
    main_model_tool_contamination_reason: str | None = None
    main_model_tool_devices_used: list[str] | None = None
    inline_probe_preds: list[np.ndarray] | None = None
    inline_probe_status = "ok"
    inline_probe_errors: list[str] = []
    inline_probe_err_counts: list[int] = []
    probe_total_seconds: float | None = None
    probe_python_seconds: float | None = None
    probe_model_tool_seconds: float | None = None
    probe_warmup_wait_seconds: float | None = None
    probe_model_cache_hits: int | None = None
    probe_model_cache_misses: int | None = None
    probe_model_tool_error_count: int | None = None
    probe_model_tool_errors: list[str] | None = None
    probe_last_model_tool_error: str | None = None
    probe_model_tool_devices_used: list[str] | None = None
    user_probes_completed_cleanly = False
    future_sensitivity: dict[str, Any] | None = None

    try:
        session.program.send(session.build_start_msg(keep_fit_snapshot=need_snapshot))
        reply = session.await_reply(limits.fit_seconds, None)
        session.stop_if_cancelled()
        if not reply or reply.get("op") != "ready":
            if isinstance(reply, dict) and reply.get("wall_deadline_exceeded"):
                session.wall_deadline_exceeded = True
            session.status = (
                "fit_failed" if reply and reply.get("op") == "error" else "fit_timeout" if reply else "crashed"
            )
            if reply and reply.get("op") == "error":
                errors.append(_format_runner_error(reply, include_trace_tail=True))
            main_status = session.status
        else:
            fit_seconds = float(reply.get("seconds", 0.0))
            snapshot_seconds = max(0.0, float(reply.get("snapshot_seconds") or 0.0))
            has_step = bool(reply.get("has_step"))
            has_fit_snapshot = bool(reply.get("has_fit_snapshot"))
            asked = {int(position): index for index, position in enumerate(stream.ask)}
            stamps = iso(stream.time, step)
            rows = _rows(stream.values)
            stage_seg_list: list[int] | None = (
                [int(v) for v in _coerce_segment_id(stream.stage_segment_id).tolist()]
                if stream.stage_segment_id is not None
                else None
            )
            has_stage_future = bool(stream.future_columns and stream.stage_future is not None)
            stage_t0 = time.monotonic()
            stage_rpc_before = session.rpc_wall_seconds
            stage_slot_wait_before = session.slot_wait_seconds
            for position, row in enumerate(rows):
                session.stop_if_cancelled()
                step_msg: dict[str, Any] = {"op": "step", "time": stamps[position], "values": row}
                if stage_seg_list is not None:
                    step_msg["segment_id"] = stage_seg_list[position]
                if has_stage_future:
                    assert stream.stage_future is not None
                    step_msg["future"] = _rows(stream.stage_future[position])
                rpc_before = session.rpc_wall_seconds
                slot_wait_before = session.slot_wait_seconds
                step_t0 = time.monotonic()
                if not session.program.send(step_msg):
                    session.status = "crashed"
                    break
                reply = session.await_reply(limits.forecast_seconds, position)
                step_py_ms = max(
                    0.0,
                    (time.monotonic() - step_t0)
                    - (session.rpc_wall_seconds - rpc_before)
                    - (session.slot_wait_seconds - slot_wait_before),
                ) * 1000.0
                if reply is None:
                    session.status = "crashed"
                    break
                if reply.get("op") == "timeout":
                    if reply.get("wall_deadline_exceeded"):
                        session.wall_deadline_exceeded = True
                    session.status = "timeout"
                    break
                if reply.get("op") == "error":
                    errors.append(_format_runner_error(reply, include_trace_tail=True))
                    if len(errors) > limits.max_error_share * stream.time.size:
                        session.status = "too_many_errors"
                        break
                    continue
                stage_steps += 1
                last_stage_step_pos = position
                step_ms.append(step_py_ms)
                if position not in asked:
                    continue
                predicted[:, :, asked[position]] = _extract_reply_matrix(reply, targets, horizons)
            session.stop_if_cancelled()  # a cancel during the last forecast leaves it missing: not a result either
            main_status = session.status
            main_stopped = list(session.stopped)
            main_wall_deadline_exceeded = bool(session.wall_deadline_exceeded)
            # Capture main-stage timing and cache telemetry strictly BEFORE inline probes or advisory diagnostics.
            main_total_seconds = max(
                0.0, (time.monotonic() - session.started) - snapshot_seconds - session.slot_wait_seconds
            )
            main_model_tool_seconds = session.model_tool_seconds
            main_warmup_wait_seconds = session.warmup_wait_seconds
            main_python_seconds = max(0.0, main_total_seconds - session.rpc_wall_seconds)
            main_stage_python_seconds = max(
                0.0,
                (time.monotonic() - stage_t0)
                - (session.rpc_wall_seconds - stage_rpc_before)
                - (session.slot_wait_seconds - stage_slot_wait_before),
            )
            main_model_cache_hits = session.model_cache_hits
            main_model_cache_misses = session.model_cache_misses
            main_model_tool_error_count = session.model_tool_error_count
            main_model_tool_errors = list(session.model_tool_errors)
            main_last_model_tool_error = session.last_model_tool_error
            main_model_tool_call_count = session.model_tool_call_count
            main_model_tool_infra_error_count = session.model_tool_infra_error_count
            main_model_tool_devices_used = sorted(session.model_tool_devices_used)
            contaminated, contam_reason = _assess_model_tool_contamination(
                models_active=session.models_active,
                stage_calls=session.stage_model_tool_call_count,
                stage_infra_errors=session.stage_model_tool_infra_error_count,
                stage_tsfm_calls=session.stage_tsfm_call_count,
                stage_tsfm_infra_errors=session.stage_tsfm_infra_error_count,
                fit_tsfm_calls=session.fit_tsfm_call_count,
                total_calls=session.model_tool_call_count,
                total_infra_errors=session.model_tool_infra_error_count,
                circuit_breaker_errors=session.model_tool_circuit_breaker_error_count,
                stage_steps=stage_steps,
            )
            if contaminated and main_status in ("ok", "timeout"):
                main_model_tool_contaminated = True
                main_model_tool_contamination_reason = contam_reason
                main_status = MODEL_TOOL_CONTAMINATED_STATUS
                session.status = MODEL_TOOL_CONTAMINATED_STATUS
            session.model_tool_errors.clear()
            session.last_model_tool_error = None

            # Inline single-fit counterfactual probes + isolated advisory joint all-future sensitivity check
            if main_status == "ok" and main_stopped and user_scenarios:
                inline_probe_status = "timeout"
            if main_status == "ok" and not main_stopped:
                run_joint_future = joint_future_scen is not None and (
                    has_fit_snapshot or (fit_seconds is not None and fit_seconds <= 5.0)
                )
                base_pred_map = (
                    {int(pos): predicted[:, :, idx] for idx, pos in enumerate(stream.ask)}
                    if (user_scenarios or run_joint_future)
                    else None
                )
                if user_scenarios:
                    if session.wall_deadline is not None and time.monotonic() >= session.wall_deadline:
                        session.wall_deadline_exceeded = True
                        inline_probe_status = "timeout"
                    else:
                        # Grant dedicated bounded probe headroom so inline probes are not starved when the main
                        # stage completes close to limits.total_seconds, strictly clamped to wall_deadline.
                        probe_headroom = min(INLINE_PROBE_HEADROOM_SECONDS, float(limits.total_seconds))
                        next_probe_dl = max(session.deadline, time.monotonic() + probe_headroom)
                        if session.wall_deadline is not None:
                            next_probe_dl = min(next_probe_dl, session.wall_deadline)
                            session.deadline = next_probe_dl
                            session.limit[0] = min(
                                max(session.limit[0], session.deadline + WRITE_GRACE),
                                session.wall_deadline,
                            )
                        else:
                            session.deadline = next_probe_dl
                            session.limit[0] = max(session.limit[0], session.deadline + WRITE_GRACE)
                        probe_t0 = time.monotonic()
                        probe_tool_before = session.model_tool_seconds
                        probe_wait_before = session.warmup_wait_seconds
                        probe_rpc_before = session.rpc_wall_seconds
                        probe_slot_wait_before = session.slot_wait_seconds
                        probe_hits_before = session.model_cache_hits
                        probe_misses_before = session.model_cache_misses
                        probe_err_count_before = session.model_tool_error_count
                        probe_errs_len_before = len(session.model_tool_errors)
                        saved_main_devs = set(session.model_tool_devices_used)
                        session.model_tool_devices_used = set()
                        try:
                            (
                                inline_probe_preds,
                                inline_probe_status,
                                inline_probe_errors,
                            ) = _execute_scenarios_on_session(
                                session,
                                stream,
                                user_scenarios,
                                targets=targets,
                                horizons=horizons,
                                limits=limits,
                                step=step,
                                has_step=has_step,
                                base_predicted=base_pred_map,
                                need_initial_reset=True,
                                release_snapshot_on_last=not run_joint_future,
                            )
                        finally:
                            inline_probe_err_counts = list(getattr(session, "_last_scenario_error_counts", ()))
                            probe_model_tool_devices_used = sorted(session.model_tool_devices_used)
                            session.model_tool_devices_used = saved_main_devs | session.model_tool_devices_used
                        probe_total_seconds = max(
                            0.0, (time.monotonic() - probe_t0) - (session.slot_wait_seconds - probe_slot_wait_before)
                        )
                        probe_model_tool_seconds = max(0.0, session.model_tool_seconds - probe_tool_before)
                        probe_warmup_wait_seconds = max(0.0, session.warmup_wait_seconds - probe_wait_before)
                        probe_python_seconds = max(
                            0.0, probe_total_seconds - max(0.0, session.rpc_wall_seconds - probe_rpc_before)
                        )
                        probe_model_cache_hits = max(0, session.model_cache_hits - probe_hits_before)
                        probe_model_cache_misses = max(0, session.model_cache_misses - probe_misses_before)
                        probe_model_tool_error_count = max(0, session.model_tool_error_count - probe_err_count_before)
                        probe_new_errs = list(session.model_tool_errors[probe_errs_len_before:])
                        if probe_model_tool_error_count > 0 and not probe_new_errs and session.last_model_tool_error:
                            probe_new_errs = [session.last_model_tool_error]
                        probe_model_tool_errors = probe_new_errs
                        probe_last_model_tool_error = (
                            session.last_model_tool_error if probe_model_tool_error_count > 0 else None
                        )
                        user_probes_completed_cleanly = bool(inline_probe_status == "ok" and not session.stopped)
                if (
                    run_joint_future
                    and joint_future_scen is not None
                    and (not user_scenarios or inline_probe_status == "ok")
                    and (session.wall_deadline is None or time.monotonic() < session.wall_deadline)
                ):
                    advisory_headroom = min(ADVISORY_PROBE_HEADROOM_SECONDS, float(limits.total_seconds))
                    next_adv_dl = max(session.deadline, time.monotonic() + advisory_headroom)
                    if session.wall_deadline is not None:
                        next_adv_dl = min(next_adv_dl, session.wall_deadline)
                        session.deadline = next_adv_dl
                        session.limit[0] = min(
                            max(session.limit[0], session.deadline + WRITE_GRACE),
                            session.wall_deadline,
                        )
                    else:
                        session.deadline = next_adv_dl
                        session.limit[0] = max(session.limit[0], session.deadline + WRITE_GRACE)
                    jf_preds, jf_status, _jf_errors = _execute_scenarios_on_session(
                        session,
                        stream,
                        [joint_future_scen],
                        targets=targets,
                        horizons=horizons,
                        limits=limits,
                        step=step,
                        has_step=has_step,
                        base_predicted=base_pred_map,
                        need_initial_reset=True,
                        release_snapshot_on_last=True,
                    )
                    if jf_status == "ok":
                        pert_mat = jf_preds[0]
                        base_mat = np.stack(
                            [predicted[:, :, asked[int(pos)]] for pos in joint_future_scen.ask], axis=2
                        )
                        valid_mask = np.isfinite(base_mat) & np.isfinite(pert_mat)
                        if np.any(valid_mask):
                            max_abs = float(np.max(np.abs(pert_mat[valid_mask] - base_mat[valid_mask])))
                            future_sensitivity = {
                                "checked": True,
                                "origins": int(joint_future_scen.ask.size),
                                "max_abs_delta": round(max_abs, 8) if math.isfinite(max_abs) else None,
                                "future_ignored": bool(math.isfinite(max_abs) and max_abs <= 1e-12),
                            }
    finally:
        session.close()

    # Preserve main stage (and already-succeeded user probes) when a later phase triggered a watchdog timeout.
    if main_status == "ok" and not main_stopped and session.stopped and session.stopped[0] != "cancelled":
        if user_scenarios and not user_probes_completed_cleanly and inline_probe_status in ("ok", "crashed"):
            inline_probe_status = "timeout"
        session.stopped.clear()
        session.status = "ok"
    session_total_seconds, session_python_seconds, stderr_tail = session.finalize_status(fit_seconds)
    total_seconds = main_total_seconds if main_total_seconds is not None else session_total_seconds
    model_tool_seconds = (
        main_model_tool_seconds if main_model_tool_seconds is not None else session.model_tool_seconds
    )
    warmup_wait_seconds = (
        main_warmup_wait_seconds if main_warmup_wait_seconds is not None else session.warmup_wait_seconds
    )
    python_seconds = main_python_seconds if main_python_seconds is not None else session_python_seconds
    model_cache_hits = (
        main_model_cache_hits if main_model_cache_hits is not None else session.model_cache_hits
    )
    model_cache_misses = (
        main_model_cache_misses if main_model_cache_misses is not None else session.model_cache_misses
    )
    model_tool_error_count = (
        main_model_tool_error_count
        if main_model_tool_error_count is not None
        else session.model_tool_error_count
    )
    model_tool_errors = (
        list(main_model_tool_errors)
        if main_model_tool_errors is not None
        else list(session.model_tool_errors)
    )
    last_model_tool_error = (
        main_last_model_tool_error
        if main_model_tool_error_count is not None
        else session.last_model_tool_error
    )
    model_tool_call_count = (
        main_model_tool_call_count
        if main_model_tool_call_count is not None
        else session.model_tool_call_count
    )
    model_tool_infra_error_count = (
        main_model_tool_infra_error_count
        if main_model_tool_infra_error_count is not None
        else session.model_tool_infra_error_count
    )
    model_tool_devices_used = (
        list(main_model_tool_devices_used)
        if main_model_tool_devices_used is not None
        else sorted(session.model_tool_devices_used)
    )
    model_tool_device_used = _primary_model_device(model_tool_devices_used)

    built_probe_runs: list[Run] | None = None
    if probe_scenarios is not None:
        if inline_probe_preds is None:
            built_probe_runs = [
                Run(
                    np.full((len(targets), len(horizons), int(scen.ask.size)), np.nan, dtype=np.float64),
                    session.status if session.status != "ok" else inline_probe_status,
                    (errors or inline_probe_errors)[:20],
                    fit_seconds,
                    total_seconds,
                    stderr_tail,
                    protocol=session.protocol,
                    model_tool_seconds=model_tool_seconds,
                    warmup_wait_seconds=warmup_wait_seconds,
                    python_seconds=python_seconds,
                    model_cache_hits=model_cache_hits,
                    model_cache_misses=model_cache_misses,
                    model_tool_error_count=model_tool_error_count,
                    model_tool_errors=list(model_tool_errors),
                    last_model_tool_error=last_model_tool_error,
                    model_tool_device_used=model_tool_device_used,
                    model_tool_devices_used=list(model_tool_devices_used),
                    wall_deadline_exceeded=bool(session.wall_deadline_exceeded),
                )
                for scen in user_scenarios
            ]
        else:
            p_total = probe_total_seconds if probe_total_seconds is not None else total_seconds
            p_tool = probe_model_tool_seconds if probe_model_tool_seconds is not None else model_tool_seconds
            p_wait = probe_warmup_wait_seconds if probe_warmup_wait_seconds is not None else warmup_wait_seconds
            p_py = probe_python_seconds if probe_python_seconds is not None else python_seconds
            p_hits = probe_model_cache_hits if probe_model_cache_hits is not None else model_cache_hits
            p_misses = probe_model_cache_misses if probe_model_cache_misses is not None else model_cache_misses
            p_err_cnt = (
                probe_model_tool_error_count
                if probe_model_tool_error_count is not None
                else model_tool_error_count
            )
            p_errs = (
                list(probe_model_tool_errors)
                if probe_model_tool_errors is not None
                else list(model_tool_errors)
            )
            p_last_err = (
                probe_last_model_tool_error
                if probe_model_tool_error_count is not None
                else last_model_tool_error
            )
            p_devs = (
                list(probe_model_tool_devices_used)
                if probe_model_tool_devices_used is not None
                else list(model_tool_devices_used)
            )
            p_dev = _primary_model_device(p_devs)
            built_probe_runs = [
                Run(
                    pred_arr,
                    inline_probe_status,
                    inline_probe_errors[:20],
                    fit_seconds,
                    p_total,
                    stderr_tail,
                    protocol=session.protocol,
                    model_tool_seconds=p_tool,
                    warmup_wait_seconds=p_wait,
                    python_seconds=p_py,
                    model_cache_hits=p_hits,
                    model_cache_misses=p_misses,
                    model_tool_error_count=p_err_cnt,
                    model_tool_errors=list(p_errs),
                    last_model_tool_error=p_last_err,
                    model_tool_device_used=p_dev,
                    model_tool_devices_used=list(p_devs),
                    probe_error_count=(
                        int(inline_probe_err_counts[idx]) if idx < len(inline_probe_err_counts) else 0
                    ),
                    probe_asked_count=int(user_scenarios[idx].ask.size) if idx < len(user_scenarios) else 0,
                    probe_error_rate=round(
                        (
                            float(inline_probe_err_counts[idx])
                            / float(max(1, int(user_scenarios[idx].ask.size)))
                        )
                        if (idx < len(inline_probe_err_counts) and idx < len(user_scenarios))
                        else 0.0,
                        4,
                    ),
                    wall_deadline_exceeded=bool(session.wall_deadline_exceeded and inline_probe_status == "timeout"),
                )
                for idx, pred_arr in enumerate(inline_probe_preds)
            ]

    median_ms = float(np.median(step_ms)) if step_ms else 0.0
    step_scaling_ratio = 1.0
    if len(step_ms) >= 32:
        q_len = max(4, len(step_ms) // 4)
        early_med = float(np.median(step_ms[:q_len]))
        late_med = float(np.median(step_ms[-q_len:]))
        if math.isfinite(early_med) and math.isfinite(late_med):
            step_scaling_ratio = late_med / max(early_med, 0.05)
    return Run(
        predicted,
        session.status,
        errors[:20],
        fit_seconds,
        total_seconds,
        stderr_tail,
        protocol=session.protocol,
        model_tool_seconds=model_tool_seconds,
        warmup_wait_seconds=warmup_wait_seconds,
        python_seconds=python_seconds,
        stage_python_seconds=main_stage_python_seconds,
        model_cache_hits=model_cache_hits,
        model_cache_misses=model_cache_misses,
        model_tool_error_count=model_tool_error_count,
        model_tool_errors=model_tool_errors,
        last_model_tool_error=last_model_tool_error,
        model_tool_call_count=model_tool_call_count,
        model_tool_infra_error_count=model_tool_infra_error_count,
        model_tool_contaminated=main_model_tool_contaminated,
        model_tool_contamination_reason=main_model_tool_contamination_reason,
        model_tool_device_used=model_tool_device_used,
        model_tool_devices_used=model_tool_devices_used,
        median_ms_per_origin=median_ms,
        stage_steps=stage_steps,
        tabular_calls=session.tabular_calls,
        tsfm_first_step_calls=session.tsfm_first_step_calls,
        tsfm_subsequent_calls=session.tsfm_subsequent_calls,
        tsfm_first_step_uncached=session.tsfm_first_step_uncached,
        tsfm_first_step_pos=session.tsfm_first_step_pos,
        last_stage_step_pos=last_stage_step_pos,
        future_sensitivity=future_sensitivity,
        probe_runs=built_probe_runs,
        step_scaling_ratio=round(step_scaling_ratio, 3),
        wall_deadline_exceeded=bool(
            main_wall_deadline_exceeded
            if main_wall_deadline_exceeded is not None
            else session.wall_deadline_exceeded
        ),
    )


def _extract_reply_matrix(reply: dict[str, Any], targets: Sequence[str], horizons: Sequence[int]) -> np.ndarray:
    mat = np.full((len(targets), len(horizons)), np.nan, dtype=np.float64)
    values = reply.get("values") if isinstance(reply.get("values"), dict) else {}
    for t, target in enumerate(targets):
        found = values.get(target)
        for h, value in enumerate(found[: len(horizons)] if isinstance(found, list) else []):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                try:
                    fval = float(value)
                except OverflowError:
                    continue
                if math.isfinite(fval):
                    mat[t, h] = fval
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
    wall_deadline: float | None = None,
) -> list[Run]:
    """Fit ONE predictor in ONE sandbox subprocess and evaluate multiple counterfactual probe scenarios.

    - Strictly prohibited on ``SEALED_STAGES``.
    - Runs ``fit()`` once and clones the fitted predictor across scenarios (with automatic re-fit fallback
      for un-deepcopyable custom predictors).
    - Supports both ``stage_future`` and ``stage_values`` (historical column) perturbations.
    - Passes explicit ``probe_positions`` to ``ModelBroker`` so TSFM GPU inference computes ONLY the asked
      probe origins instead of full dense stage warmups per perturbation.
    """

    if base_stream.stage in SEALED_STAGES:
        raise PermissionError(f"run_predictor_scenarios cannot access sealed stage {base_stream.stage}")
    if not scenarios:
        return []
    limits = limits or Limits()
    eff_wall_deadline = _normalize_wall_deadline(wall_deadline)
    models_active = bool(model_context is not None and getattr(model_context, "enabled", False))
    proto = judge_protocol_for(models_active)

    def _wall_timeout_runs() -> list[Run]:
        targets, horizons = spec["targets"], spec["horizons"]
        return [
            Run(
                np.full((len(targets), len(horizons), int(scen.ask.size)), np.nan, dtype=np.float64),
                "timeout",
                [],
                None,
                0.0,
                "",
                protocol=proto,
                wall_deadline_exceeded=True,
            )
            for scen in scenarios
        ]

    if eff_wall_deadline is not None and time.monotonic() >= eff_wall_deadline:
        return _wall_timeout_runs()

    gov = judge_governor()
    slot_kwargs: dict[str, Any] = {"cancel": cancel}
    if eff_wall_deadline is not None and _accepts_kwarg(gov.slot, "timeout"):
        slot_rem = eff_wall_deadline - time.monotonic()
        if slot_rem <= 0.0:
            return _wall_timeout_runs()
        slot_kwargs["timeout"] = max(0.05, slot_rem)
    try:
        with gov.slot(**slot_kwargs):
            if eff_wall_deadline is not None and time.monotonic() >= eff_wall_deadline:
                return _wall_timeout_runs()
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
                    wall_deadline=eff_wall_deadline,
                )
            finally:
                shutil.rmtree(work, ignore_errors=True)
    except TimeoutError:
        if eff_wall_deadline is not None:
            return _wall_timeout_runs()
        raise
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
    wall_deadline: float | None = None,
) -> list[Run]:
    session = _JudgeSession(
        run_dir,
        profile,
        base_stream,
        spec,
        runtime,
        limits=limits,
        step=step,
        cancel=cancel,
        model_context=model_context,
        session_prefix="judge-probe",
        watchdog_name="judge-probe-watchdog",
        wall_deadline=wall_deadline,
    )
    session.collect_stage_telemetry = False
    targets, horizons = spec["targets"], spec["horizons"]
    predicted_list = [
        np.full((len(targets), len(horizons), int(scen.ask.size)), np.nan, dtype=np.float64)
        for scen in scenarios
    ]
    errors: list[str] = []
    fit_seconds: float | None = None

    try:
        session.program.send(session.build_start_msg(keep_fit_snapshot=True))
        reply = session.await_reply(limits.fit_seconds, None, use_probe_overrides=True)
        session.stop_if_cancelled()
        if not reply or reply.get("op") != "ready":
            session.status = (
                "fit_failed" if reply and reply.get("op") == "error" else "fit_timeout" if reply else "crashed"
            )
            if reply and reply.get("op") == "error":
                errors.append(_format_runner_error(reply, include_trace_tail=True))
        else:
            fit_seconds = float(reply.get("seconds", 0.0))
            has_step = bool(reply.get("has_step"))
            predicted_list, scen_status, scen_errors = _execute_scenarios_on_session(
                session,
                base_stream,
                scenarios,
                targets=targets,
                horizons=horizons,
                limits=limits,
                step=step,
                has_step=has_step,
                base_predicted=base_predicted,
                need_initial_reset=False,
            )
            session.status = scen_status
            errors.extend(scen_errors)
    finally:
        session.close()

    total_seconds, python_seconds, stderr_tail = session.finalize_status(fit_seconds)
    scen_devs = sorted(session.model_tool_devices_used)
    scen_dev = _primary_model_device(scen_devs)
    scen_err_counts = list(getattr(session, "_last_scenario_error_counts", ()))
    return [
        Run(
            pred_arr,
            session.status,
            errors[:20],
            fit_seconds,
            total_seconds,
            stderr_tail,
            protocol=session.protocol,
            model_tool_seconds=session.model_tool_seconds,
            warmup_wait_seconds=session.warmup_wait_seconds,
            python_seconds=python_seconds,
            model_cache_hits=session.model_cache_hits,
            model_cache_misses=session.model_cache_misses,
            model_tool_error_count=session.model_tool_error_count,
            model_tool_errors=list(session.model_tool_errors),
            last_model_tool_error=session.last_model_tool_error,
            model_tool_device_used=scen_dev,
            model_tool_devices_used=list(scen_devs),
            probe_error_count=int(scen_err_counts[idx]) if idx < len(scen_err_counts) else 0,
            probe_asked_count=int(scenarios[idx].ask.size) if idx < len(scenarios) else 0,
            probe_error_rate=round(
                (float(scen_err_counts[idx]) / float(max(1, int(scenarios[idx].ask.size))))
                if (idx < len(scen_err_counts) and idx < len(scenarios))
                else 0.0,
                4,
            ),
            wall_deadline_exceeded=bool(session.wall_deadline_exceeded),
        )
        for idx, pred_arr in enumerate(predicted_list)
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
    warmup_wait_seconds = (
        round(float(getattr(run, "warmup_wait_seconds", 0.0) or 0.0), 3) if run is not None else 0.0
    )
    py_seconds = round(
        run.python_seconds
        if (run is not None and run.python_seconds is not None)
        else max(
            0.0,
            (run.seconds - run.model_tool_seconds - float(getattr(run, "warmup_wait_seconds", 0.0) or 0.0))
            if run is not None
            else 0.0,
        ),
        3,
    )
    run_devs = sorted({
        d
        for d in (
            _normalize_model_device(x)
            for x in (run.model_tool_devices_used if run is not None else ())
        )
        if d
    })
    run_dev = (
        _normalize_model_device(run.model_tool_device_used) or None
        if (run is not None and run.model_tool_device_used)
        else _primary_model_device(run_devs)
    )
    if run_dev and run_dev not in run_devs:
        run_devs = sorted({*run_devs, run_dev})
    cell_elig = getattr(evaluation.stage, "cell_eligible", None)
    if cell_elig is not None:
        elig_count = int(np.count_nonzero(cell_elig))
        coverage = (
            float(np.count_nonzero(np.isfinite(evaluation.predicted) & cell_elig)) / float(elig_count)
            if elig_count > 0
            else 0.0
        )
    else:
        coverage = float(np.isfinite(evaluation.predicted).mean()) if evaluation.predicted.size else 0.0
    out: dict[str, Any] = {
        "stage": stage,
        "judge_protocol": resolved_protocol,
        "status": run.status if run is not None else "no_program",
        "origins": int(evaluation.stage.size),
        "target_count": len(bench.task.target_names),
        "score": evaluation.score(),
        "interval": [low, high],
        "coverage": coverage,
        "cells": evaluation.cells(),
        "fit_seconds": run.fit_seconds if run is not None else None,
        "seconds": total_seconds,
        "python_seconds": py_seconds,
        "model_tool_seconds": tool_seconds,
        **({"warmup_wait_seconds": warmup_wait_seconds} if warmup_wait_seconds > 0.0 else {}),
        "model_cache_hits": int(run.model_cache_hits) if run is not None else 0,
        "model_cache_misses": int(run.model_cache_misses) if run is not None else 0,
        "model_tool_error_count": int(run.model_tool_error_count) if run is not None else 0,
        "model_tool_device_used": run_dev,
        "model_tool_devices_used": run_devs,
        "median_ms_per_origin": round(float(run.median_ms_per_origin), 3) if run is not None else 0.0,
        "stage_steps": int(run.stage_steps) if run is not None else 0,
        "tabular_calls": int(run.tabular_calls) if run is not None else 0,
        "tsfm_first_step_calls": int(run.tsfm_first_step_calls) if run is not None else 0,
        "tsfm_subsequent_calls": int(run.tsfm_subsequent_calls) if run is not None else 0,
        "tsfm_first_step_uncached": bool(run.tsfm_first_step_uncached) if run is not None else False,
        "tsfm_dropoff": bool(
            run is not None
            and (
                run.last_stage_step_pos > run.tsfm_first_step_pos
                if (run.tsfm_first_step_pos is not None and run.last_stage_step_pos is not None)
                else run.stage_steps >= 2
            )
            and run.tsfm_first_step_calls > 0
            and run.tsfm_subsequent_calls == 0
            and run.tsfm_first_step_uncached
        ),
        "errors": run.errors if run is not None else [],
        "stderr": run.stderr if run is not None else "",
    }
    if run is not None and (run.model_tool_error_count > 0 or run.model_tool_errors):
        out["model_tool_errors"] = list(run.model_tool_errors[:MAX_MODEL_TOOL_ERRORS])
        if run.last_model_tool_error:
            out["last_model_tool_error"] = run.last_model_tool_error
    if run is not None and (run.model_tool_infra_error_count > 0 or run.model_tool_contaminated):
        out["model_tool_call_count"] = int(run.model_tool_call_count)
        out["model_tool_infra_error_count"] = int(run.model_tool_infra_error_count)
        if run.model_tool_call_count > 0:
            out["model_tool_infra_error_rate"] = round(
                float(run.model_tool_infra_error_count) / float(run.model_tool_call_count), 4
            )
    if run is not None and run.model_tool_contaminated:
        out["model_tool_contaminated"] = True
        if run.model_tool_contamination_reason:
            out["model_tool_contamination_reason"] = str(run.model_tool_contamination_reason)
    if run is not None and run.quadratic_probe is not None:
        out["quadratic_probe"] = dict(run.quadratic_probe)
    if run is not None and run.future_sensitivity is not None:
        out["future_sensitivity"] = dict(run.future_sensitivity)
    if run is not None and run.probe_error_count > 0:
        out["probe_error_count"] = int(run.probe_error_count)
        out["probe_error_rate"] = float(run.probe_error_rate)
    if run is not None and run.wall_deadline_exceeded:
        out["wall_deadline_exceeded"] = True
    return out


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def judge_program(
    bench: Bench,
    program_dir: Path,
    stage: str,
    runtime: Runtime,
    *,
    limits: Limits | None = None,
    sealed: SealedAccess | None = None,
    cancel: threading.Event | None = None,
    model_context: Any | None = None,
    probe_scenarios: Sequence[ProbeScenario] | None = None,
    check_runtime_diagnostics: bool = True,
    wall_deadline: float | None = None,
) -> tuple[dict[str, Any], Evaluation] | tuple[dict[str, Any], Evaluation, list[Run]]:
    """Fit and stream one program on ``stage``; returns ``(report, evaluation)`` or
    ``(report, evaluation, probe_runs)`` when ``probe_scenarios`` is provided."""

    if probe_scenarios is not None and stage in SEALED_STAGES:
        raise PermissionError(f"judge_program probe_scenarios cannot access sealed stage {stage}")
    limits = limits or Limits()
    run_diags = bool(
        check_runtime_diagnostics
        and stage not in SEALED_STAGES
        and stage != SCORED_STAGE
    )
    stream, data = stage_stream(bench, stage, sealed=sealed)
    run = run_predictor(
        program_dir,
        stream,
        predictor_spec(bench),
        runtime,
        limits=limits,
        step=bench.frame.step,
        cancel=cancel,
        model_context=model_context,
        probe_scenarios=probe_scenarios,
        check_runtime_diagnostics=run_diags,
        wall_deadline=wall_deadline,
    )
    evaluation = score(bench, data, run, str(program_dir))
    report = report_of(bench, evaluation, run)
    if probe_scenarios is not None:
        return report, evaluation, list(run.probe_runs or ())
    return report, evaluation


# results the machine's load or transient worker crashes can cause (``judge_steady``)
HOST_SENSITIVE = ("timeout", "fit_timeout", "crashed", "fit_failed")
MODEL_TOOL_CONTAMINATED_STATUS = "model_tool_degraded"
ALWAYS_UNUSABLE_STATUSES = (MODEL_TOOL_CONTAMINATED_STATUS,)
MODEL_TOOL_CONTAMINATION_MIN_STAGE_ERRORS = 5
MODEL_TOOL_CONTAMINATION_STAGE_ERROR_RATE = 0.25
MODEL_TOOL_CONTAMINATION_MIN_TOTAL_ERRORS = 50


def score_usable(status: str | None, rejudged: Any = None) -> bool:
    """Whether a judging result measures the program itself rather than an unconfirmed host-load timeout or crash.

    Older records without a recorded judging status (``None``) stay usable; a ``HOST_SENSITIVE`` status counts only
    once ``judge_steady`` confirmed it with a second judging (``rejudged``). Catastrophic model-tool infrastructure
    degradation (``MODEL_TOOL_CONTAMINATED_STATUS``) is NEVER usable, even after rejudging.
    """

    if status in ALWAYS_UNUSABLE_STATUSES:
        return False
    return status not in HOST_SENSITIVE or bool(rejudged)


def judge_steady(bench: Bench, program_dir: Path, stage: str, runtime: Runtime, *, limits: Limits | None = None,
                 sealed: SealedAccess | None = None,
                 cancel: threading.Event | None = None,
                 judge: Any = None,
                 model_context: Any | None = None,
                 check_runtime_diagnostics: bool | None = None,
                 wall_deadline: float | None = None) -> tuple[dict[str, Any], Evaluation]:
    """``judge_program``, run once more when its result is one the machine's load or a transient worker failure
    can cause (``HOST_SENSITIVE`` or ``ALWAYS_UNUSABLE_STATUSES``).

    The second result stands when it improves or matches coverage (keeping the better run if both fail), the
    replaced attempt recorded under ``rejudged``; still not ``ok``, the program is too slow or breaks by itself,
    and its score counts as the program's (except ``ALWAYS_UNUSABLE_STATUSES`` such as catastrophic TSFM
    circuit-breaker degradation, which remain unusable until a clean retry succeeds). A program's forecasts do not
    depend on the load, its time does: in evo:173a8ea6a062, 9 of 31 unchanged start templates timed out while 32
    programs were judged at once on 12 CPUs, scoring down to -0.74 where the same program on the same task scored
    +0.17 to +0.27 when judged later."""

    fn = judge_program if judge is None else judge
    eff_wall_deadline = _normalize_wall_deadline(wall_deadline)
    extra: dict[str, Any] = {"model_context": model_context} if model_context is not None else {}
    if check_runtime_diagnostics is not None and (
        fn is judge_program or _accepts_kwarg(fn, "check_runtime_diagnostics")
    ):
        extra["check_runtime_diagnostics"] = check_runtime_diagnostics
    if eff_wall_deadline is not None and (fn is judge_program or _accepts_kwarg(fn, "wall_deadline")):
        extra["wall_deadline"] = eff_wall_deadline
    retryable = HOST_SENSITIVE + ALWAYS_UNUSABLE_STATUSES
    report, evaluation = fn(bench, program_dir, stage, runtime, limits=limits, sealed=sealed, cancel=cancel, **extra)
    if report["status"] not in retryable:
        return report, evaluation
    if report.get("wall_deadline_exceeded") or (
        eff_wall_deadline is not None and time.monotonic() >= eff_wall_deadline
    ):
        return report, evaluation
    first = {key: report.get(key) for key in ("status", "coverage", "score", "fit_seconds", "seconds")}
    report2, evaluation2 = fn(bench, program_dir, stage, runtime, limits=limits, sealed=sealed, cancel=cancel, **extra)
    cov1 = float(report.get("coverage") or 0.0)
    cov2 = float(report2.get("coverage") or 0.0)
    if report["status"] in ALWAYS_UNUSABLE_STATUSES and report2["status"] in retryable:
        second = {key: report2.get(key) for key in ("status", "coverage", "score", "fit_seconds", "seconds")}
        if report2["status"] in ALWAYS_UNUSABLE_STATUSES:
            report2["rejudged"] = first
            return report2, evaluation2
        report["rejudged"] = second
        return report, evaluation
    if report2["status"] in HOST_SENSITIVE and cov1 > cov2:
        second = {key: report2.get(key) for key in ("status", "coverage", "score", "fit_seconds", "seconds")}
        report["rejudged"] = second
        return report, evaluation
    report2["rejudged"] = first
    return report2, evaluation2


def judge(bench: Bench, program_dir: Path, stage: str, runtime: Runtime, *, limits: Limits | None = None,
          sealed: SealedAccess | None = None, references: bool = True,
          cancel: threading.Event | None = None,
          model_context: Any | None = None,
          check_runtime_diagnostics: bool | None = None,
          wall_deadline: float | None = None) -> dict[str, Any]:
    extra: dict[str, Any] = {"model_context": model_context} if model_context is not None else {}
    if check_runtime_diagnostics is not None:
        extra["check_runtime_diagnostics"] = check_runtime_diagnostics
    if wall_deadline is not None:
        extra["wall_deadline"] = wall_deadline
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
    """Built-in methods on the same stage (delegates to ``bench.reference_scores`` when available)."""

    bench_fn = getattr(bench, "reference_scores", None)
    if callable(bench_fn):
        return bench_fn(stage)
    scores = {"naive": 0.0}
    for name in sorted(bench.task.presets):
        scores[name] = bench.evaluate(bench.preset(name), stage).score()
    return scores


__all__ = ["ALWAYS_UNUSABLE_STATUSES", "DEFAULT_TOOL_CALL_SECONDS", "FUTURE_SENSITIVITY_ORIGINS",
           "HOST_SENSITIVE", "JUDGE_PROTOCOL", "JUDGE_PROTOCOL_MODELS", "MODEL_TOOL_CONTAMINATED_STATUS",
           "PRE_LOCAL_STAGE", "QUADRATIC_PROBE_LONG_ROWS", "QUADRATIC_PROBE_MODE_B_WALL_CAP_SECONDS",
           "QUADRATIC_PROBE_PYTHON_FIT_CAP_SECONDS", "QUADRATIC_PROBE_RATIO_THRESHOLD",
           "QUADRATIC_PROBE_SHORT_ROWS", "QUADRATIC_PROBE_STEPS", "QUADRATIC_PROBE_TRIGGER_MS",
           "QUADRATIC_PROBE_WALL_CAP_SECONDS", "SUBMISSION",
           "Limits", "ProbeScenario", "Run", "Stream", "average", "build_joint_future_probe_scenario",
           "calibration_fit_prefix_data", "calibration_pre_stage", "clear_quadratic_probe_cache",
           "extract_future_tensor", "file_digest",
           "future_columns", "judge", "judge_program",
           "judge_protocol_for", "judge_steady", "load_predictions",
           "missing", "parse_step_seconds", "predictor_spec", "probe_quadratic_scaling", "reference_scores",
           "report_of", "run_predictor",
           "run_predictor_scenarios", "save_predictions",
           "score", "score_usable", "stage_stream", "step_numpy_timedelta", "step_timedelta_str", "steps_per_day",
           "timestamps", "visible_columns"]
