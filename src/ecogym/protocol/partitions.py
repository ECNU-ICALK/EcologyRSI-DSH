"""Time-forward partitions.

``four_stage`` cuts every episode into five stages separated by embargoes:

    calibration_fit | calibration_uq | model_selection | validation | final_test

Methods are fitted on calibration_fit and compared on model_selection;
calibration_uq is an untouched development check. validation and final_test
are sealed: only ``ecogym.arena.sealed`` may open them, once per method.

The cut rules reproduce ``time-forward-four-stage@2`` of v0.10.33 exactly.
A calendar computed over all optimization episodes of the dataset fixes the
training, development and test boundaries for every episode, so one team's
test dates are never another team's training dates. Within the training
range, calibration_fit takes the first ``calibration_percent`` of the
episode's observed rows. Each stage is stored as a half-open time interval
per episode.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..data.frame import Frame
from ..kernel.canonical import digest
from ..task.spec import TaskSpec

STAGES = ("calibration_fit", "calibration_uq", "model_selection", "validation", "final_test")
DEVELOPMENT_STAGES = ("calibration_fit", "calibration_uq", "model_selection")
SEALED_STAGES = frozenset({"validation", "final_test"})
MIN_SPARSE_UQ_ELIGIBLE = 10
MIN_SPARSE_FIT_ELIGIBLE = 20


class ProtocolError(ValueError):
    """The data cannot support the protocol (too short, too sparse)."""


@dataclass(frozen=True, slots=True)
class Partitions:
    task_id: str
    intervals: dict[str, dict[str, tuple[int, int]]]  # stage -> episode -> [start, end)
    rows: dict[str, dict[str, int]]  # observed rows per stage and episode
    calendar: dict[str, int]
    evidence: dict[str, dict[str, int]]
    digest: str

    def mask(self, frame: Frame, stage: str) -> np.ndarray:
        if stage not in self.intervals:
            raise KeyError(f"unknown stage {stage}")
        mask = np.zeros(len(frame), dtype=bool)
        for episode, (start, end) in self.intervals[stage].items():
            code = frame.episode_code(episode)
            mask |= (frame.episode == code) & (frame.time >= start) & (frame.time < end)
        return mask

    def summary(self) -> dict[str, Any]:
        return {
            stage: {
                episode: {"start": start, "end": end, "rows": self.rows[stage][episode]}
                for episode, (start, end) in by_episode.items()
            }
            for stage, by_episode in self.intervals.items()
        }


def _calendar(times: Sequence[np.ndarray], task: TaskSpec) -> dict[str, int]:
    protocol = task.protocol
    start = min(int(item[0]) for item in times)
    end = max(int(item[-1]) for item in times) + 1
    duration = end - start
    return {
        "start": start,
        "end": end,
        "train": start + int(duration * protocol.train_fraction),
        "fit": start + int(duration * protocol.train_fraction * (1 - protocol.feedback_fraction)),
        "development": start + int(duration * (protocol.train_fraction + protocol.development_fraction)),
    }


def _episode_ranges(
    ts: list[int], calendar: dict[str, int], task: TaskSpec
) -> tuple[dict[str, tuple[int, int]], dict[str, int]]:
    """Row ranges into one episode's observed times ``ts``."""

    protocol = task.protocol
    n = len(ts)
    train_end = bisect_left(ts, calendar["train"])
    development_end = bisect_left(ts, calendar["development"])
    fit_end = max(0, min(bisect_left(ts, calendar["fit"]), train_end))
    feedback = (min(bisect_left(ts, calendar["fit"] + protocol.feedback_gap), train_end), train_end)
    development = (min(bisect_left(ts, calendar["train"] + protocol.embargo), development_end), development_end)
    final = (min(bisect_left(ts, calendar["development"] + protocol.embargo), n), n)
    a, b = 0, fit_end
    cut = a + (b - a) * protocol.calibration_percent // 100
    if not a < cut < b:
        raise ProtocolError("calibration range is too short to split")
    uq_start = max(cut, bisect_left(ts, ts[cut - 1] + protocol.embargo))
    if uq_start >= b:
        raise ProtocolError("calibration_uq is empty after the embargo")
    selection_start = max(b, feedback[0], bisect_left(ts, ts[b - 1] + protocol.embargo))
    if selection_start >= feedback[1]:
        raise ProtocolError("model_selection is empty after the embargo")
    ranges = {
        "calibration_fit": (a, cut),
        "calibration_uq": (uq_start, b),
        "model_selection": (selection_start, feedback[1]),
        "validation": development,
        "final_test": final,
    }
    block = task.block_steps
    reach = task.history_steps + task.max_horizon
    evidence = {
        "fit_origins": max(0, (cut - a) - reach + 1),
        "fit_blocks": len({ts[index] // block for index in range(min(cut, a + reach), cut)}),
        "uq_rows": b - uq_start,
        "uq_blocks": len({ts[index] // block for index in range(uq_start, b)}),
    }
    if evidence["fit_origins"] < protocol.min_fit_origins or evidence["fit_blocks"] < protocol.min_fit_blocks:
        raise ProtocolError(f"calibration_fit evidence is insufficient: {evidence}")
    if evidence["uq_rows"] < protocol.min_uq_rows or evidence["uq_blocks"] < protocol.min_uq_blocks:
        raise ProtocolError(f"calibration_uq evidence is insufficient: {evidence}")
    return ranges, evidence


def _recompute_calibration_evidence(
    ts: list[int],
    a: int,
    cut: int,
    uq_start: int,
    b: int,
    task: TaskSpec,
) -> dict[str, int]:
    block = task.block_steps
    reach = task.history_steps + task.max_horizon
    return {
        "fit_origins": max(0, (cut - a) - reach + 1),
        "fit_blocks": len({ts[index] // block for index in range(min(cut, a + reach), cut)}),
        "uq_rows": b - uq_start,
        "uq_blocks": len({ts[index] // block for index in range(uq_start, b)}),
    }


def _episode_eligible_count(
    frame: Frame,
    episode: str,
    start_time: int,
    end_time: int,
    task: TaskSpec,
) -> int:
    """Exact ``eligible()`` origin count for one episode on half-open interval ``[start_time, end_time)``."""

    if start_time >= end_time:
        return 0
    from .origins import eligible
    from .views import Origins

    ep_rows = frame.episode_rows(episode)
    ep_times = frame.time[ep_rows]
    local_mask = (ep_times >= start_time) & (ep_times < end_time)
    if not np.any(local_mask):
        return 0
    stage_mask = np.zeros(len(frame), dtype=bool)
    stage_mask[ep_rows] = local_mask
    history = stage_mask if task.history_scope == "partition" else np.ones(len(frame), dtype=bool)
    origins = Origins(
        frame,
        np.flatnonzero(stage_mask),
        stage="partition_guard",
        history=history,
        labels=stage_mask,
        future_region=stage_mask,
        known_future_roles=task.known_future_roles,
        target_names=task.target_names,
        strata_column=task.strata_column,
    )
    return int(np.count_nonzero(eligible(origins, task)))


def _guard_sparse_calibration_split(
    frame: Frame,
    episode: str,
    ts: list[int],
    ranges: dict[str, tuple[int, int]],
    evidence: dict[str, int],
    task: TaskSpec,
) -> tuple[dict[str, tuple[int, int]], dict[str, int]]:
    """Minimally adjust the episode-local ``calibration_fit | calibration_uq`` split when sparse gaps
    leave ``calibration_fit`` empty or ``calibration_uq`` below the sparse origin floor.

    Strictly preserves:
    - Legacy boundaries whenever ``fit_n > 0`` and ``uq_n >= min_uq_eligible`` (or ``min_history_finite is None``).
    - Healthy ``calibration_fit`` retention (at least ``min(MIN_SPARSE_FIT_ELIGIBLE, visible_elig // 2)``)
      when widening tiny non-zero ``calibration_uq`` windows.
    - Cross-episode calendar boundaries (``a = 0`` and ``b = fit_end`` never move; ``model_selection``,
      ``validation``, and ``final_test`` are never touched).
    - Embargo separation ``ts[uq_start] >= ts[cut - 1] + protocol.embargo``.
    """

    protocol = task.protocol
    a, cut = ranges["calibration_fit"]
    _uq_start, b = ranges["calibration_uq"]
    after_last = ts[-1] + 1

    def _time_bounds(start_idx: int, end_idx: int) -> tuple[int, int]:
        return (
            ts[start_idx] if start_idx < len(ts) else after_last,
            ts[end_idx] if end_idx < len(ts) else after_last,
        )

    def _uq_start_for(cand_cut: int) -> int:
        return max(cand_cut, bisect_left(ts, ts[cand_cut - 1] + protocol.embargo))

    fit_cache: dict[int, int] = {}
    uq_cache: dict[int, int] = {}

    def _fit_elig(cand_cut: int) -> int:
        val = fit_cache.get(cand_cut)
        if val is None:
            val = _episode_eligible_count(frame, episode, *_time_bounds(a, cand_cut), task)
            fit_cache[cand_cut] = val
        return val

    def _uq_elig(cand_cut: int) -> int:
        val = uq_cache.get(cand_cut)
        if val is None:
            cand_uq = _uq_start_for(cand_cut)
            val = (
                0
                if cand_uq >= b
                else _episode_eligible_count(frame, episode, *_time_bounds(cand_uq, b), task)
            )
            uq_cache[cand_cut] = val
        return val

    fit_n = _fit_elig(cut)
    uq_n = _uq_elig(cut)
    min_uq_eligible = min(MIN_SPARSE_UQ_ELIGIBLE, max(1, int(protocol.min_uq_rows)))
    if fit_n > 0 and uq_n >= min_uq_eligible:
        return ranges, evidence

    chosen_cut: int | None = None

    if fit_n > 0 and uq_n < min_uq_eligible and cut - 1 > a:
        # uq_elig(c) is monotonically non-increasing in c; fit_elig(c) is monotonically non-decreasing in c.
        # Binary search finds the largest c < cut (minimal shift) satisfying uq_elig(c) >= target.
        def _largest_cut_for_uq(target_uq: int) -> int | None:
            lo, hi = a + 1, cut - 1
            best: int | None = None
            while lo <= hi:
                mid = (lo + hi) // 2
                if _uq_elig(mid) >= target_uq:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            return best

        def _smallest_cut_for_fit_left(target_fit: int) -> int | None:
            lo, hi = a + 1, cut - 1
            best: int | None = None
            while lo <= hi:
                mid = (lo + hi) // 2
                if _fit_elig(mid) >= target_fit:
                    best = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            return best

        total_visible_elig = _episode_eligible_count(frame, episode, *_time_bounds(a, b), task)
        min_healthy_fit = min(MIN_SPARSE_FIT_ELIGIBLE, max(1, total_visible_elig // 2))
        c_target = _largest_cut_for_uq(min_uq_eligible)
        c_fit_floor = _smallest_cut_for_fit_left(min_healthy_fit)
        c_bounded: int | None = None
        if c_fit_floor is not None:
            max_achievable_uq = _uq_elig(c_fit_floor)
            if max_achievable_uq > uq_n:
                c_bounded = _largest_cut_for_uq(max_achievable_uq)

        def _fit_meets_evidence(cand: int) -> bool:
            cand_ev = _recompute_calibration_evidence(ts, a, cand, _uq_start_for(cand), b, task)
            return (
                cand_ev["fit_origins"] >= protocol.min_fit_origins
                and cand_ev["fit_blocks"] >= protocol.min_fit_blocks
            )

        candidates: list[tuple[int | None, int, bool]] = [
            (c_target, min_healthy_fit, True),
            (c_target, min_healthy_fit, False),
            (c_bounded, min_healthy_fit, True),
            (c_bounded, min_healthy_fit, False),
        ]
        if uq_n == 0:
            c_any = _largest_cut_for_uq(1)
            candidates.extend([
                (c_target, 1, True),
                (c_any, 1, True),
                (c_target, 1, False),
                (c_any, 1, False),
            ])

        for cand, req_fit, require_ev in candidates:
            if cand is None:
                continue
            if _uq_elig(cand) <= uq_n:
                continue
            if _fit_elig(cand) < req_fit:
                continue
            if require_ev and not _fit_meets_evidence(cand):
                continue
            chosen_cut = cand
            break

    elif fit_n == 0 and uq_n > 0 and cut + 1 < b:
        # Mirror case: staggered sensor deployment left calibration_fit empty while calibration_uq has origins.
        # Binary search finds the smallest c > cut (minimal shift) satisfying fit_elig(c) >= target.
        def _smallest_cut_for_fit(target_fit: int) -> int | None:
            lo, hi = cut + 1, b - 1
            best: int | None = None
            while lo <= hi:
                mid = (lo + hi) // 2
                if _fit_elig(mid) >= target_fit:
                    best = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            return best

        desired_fit = max(1, protocol.min_fit_blocks)
        c_desired = _smallest_cut_for_fit(desired_fit) if desired_fit > 1 else None
        c_any = _smallest_cut_for_fit(1)

        def _uq_meets_evidence(cand: int) -> bool:
            cand_uq = _uq_start_for(cand)
            if cand_uq >= b:
                return False
            cand_ev = _recompute_calibration_evidence(ts, a, cand, cand_uq, b, task)
            return (
                cand_ev["uq_rows"] >= protocol.min_uq_rows
                and cand_ev["uq_blocks"] >= protocol.min_uq_blocks
            )

        for cand, req_uq, require_ev in (
            (c_desired, min_uq_eligible, True),
            (c_any, min_uq_eligible, True),
            (c_desired, min_uq_eligible, False),
            (c_any, min_uq_eligible, False),
            (c_desired, 1, True),
            (c_any, 1, True),
            (c_desired, 1, False),
            (c_any, 1, False),
        ):
            if cand is None:
                continue
            if _uq_elig(cand) < req_uq:
                continue
            if require_ev and not _uq_meets_evidence(cand):
                continue
            chosen_cut = cand
            break

    if chosen_cut is None:
        return ranges, evidence

    new_uq_start = _uq_start_for(chosen_cut)
    updated_ranges = {
        **ranges,
        "calibration_fit": (a, chosen_cut),
        "calibration_uq": (new_uq_start, b),
    }
    updated_evidence = _recompute_calibration_evidence(ts, a, chosen_cut, new_uq_start, b, task)
    return updated_ranges, updated_evidence


def four_stage(frame: Frame, task: TaskSpec, optimization_episodes: Sequence[str]) -> Partitions:
    """Partition the task's episodes; the calendar spans ``optimization_episodes``."""

    if not optimization_episodes:
        raise ProtocolError("the dataset has no optimization episodes")
    calendar = _calendar([frame.present_times(name) for name in optimization_episodes], task)
    intervals: dict[str, dict[str, tuple[int, int]]] = {stage: {} for stage in STAGES}
    rows: dict[str, dict[str, int]] = {stage: {} for stage in STAGES}
    evidence: dict[str, dict[str, int]] = {}
    for episode in task.episodes:
        ts = [int(value) for value in frame.present_times(episode)]
        ranges, ep_evidence = _episode_ranges(ts, calendar, task)
        if task.protocol.min_history_finite is not None:
            ranges, ep_evidence = _guard_sparse_calibration_split(
                frame, episode, ts, ranges, ep_evidence, task
            )
        evidence[episode] = ep_evidence
        after_last = ts[-1] + 1
        for stage, (start, end) in ranges.items():
            intervals[stage][episode] = (
                ts[start] if start < len(ts) else after_last,
                ts[end] if end < len(ts) else after_last,
            )
            rows[stage][episode] = end - start
    body = {
        "schema": "ecogym.partitions/1",
        "protocol": task.protocol.identity(),
        "frame": frame.digest,
        "calendar": calendar,
        "intervals": intervals,
    }
    return Partitions(task.id, intervals, rows, calendar, evidence, digest(body))


__all__ = [
    "DEVELOPMENT_STAGES",
    "SEALED_STAGES",
    "STAGES",
    "Partitions",
    "ProtocolError",
    "four_stage",
]
