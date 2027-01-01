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
from collections.abc import Callable, Sequence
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


def _evaluate_development_split(
    ts: list[int],
    fit_end: int,
    train_end: int,
    feedback_start: int,
    task: TaskSpec,
    block_rank: list[int] | None = None,
) -> tuple[dict[str, tuple[int, int]] | None, dict[str, int] | None, str | None]:
    """Validate one ``fit_end`` candidate strictly inside ``[0, train_end)``."""

    protocol = task.protocol
    a, b = 0, fit_end
    cut = a + (b - a) * protocol.calibration_percent // 100
    if not a < cut < b:
        return None, None, "calibration range is too short to split"
    uq_start = max(cut, bisect_left(ts, ts[cut - 1] + protocol.embargo))
    if uq_start >= b:
        return None, None, "calibration_uq is empty after the embargo"
    selection_start = max(b, feedback_start, bisect_left(ts, ts[b - 1] + protocol.embargo))
    if selection_start >= train_end:
        return None, None, "model_selection is empty after the embargo"

    reach = task.history_steps + task.max_horizon
    fit_block_lo = min(cut, a + reach)
    if block_rank is not None:
        fit_blocks = (block_rank[cut - 1] - block_rank[fit_block_lo] + 1) if fit_block_lo < cut else 0
        uq_blocks = (block_rank[b - 1] - block_rank[uq_start] + 1) if uq_start < b else 0
    else:
        block = task.block_steps
        fit_blocks = len({ts[index] // block for index in range(fit_block_lo, cut)})
        uq_blocks = len({ts[index] // block for index in range(uq_start, b)})

    evidence = {
        "fit_origins": max(0, (cut - a) - reach + 1),
        "fit_blocks": fit_blocks,
        "uq_rows": b - uq_start,
        "uq_blocks": uq_blocks,
    }
    if evidence["fit_origins"] < protocol.min_fit_origins or evidence["fit_blocks"] < protocol.min_fit_blocks:
        return None, evidence, f"calibration_fit evidence is insufficient: {evidence}"
    if evidence["uq_rows"] < protocol.min_uq_rows or evidence["uq_blocks"] < protocol.min_uq_blocks:
        return None, evidence, f"calibration_uq evidence is insufficient: {evidence}"

    ranges = {
        "calibration_fit": (a, cut),
        "calibration_uq": (uq_start, b),
        "model_selection": (selection_start, train_end),
    }
    return ranges, evidence, None


def _select_local_fit_end(
    ts: list[int],
    global_fit_end: int,
    train_end: int,
    task: TaskSpec,
) -> tuple[dict[str, tuple[int, int]], dict[str, int]] | None:
    """Find an episode-local ``fit_end`` strictly inside ``(global_fit_end, train_end)`` for staggered or
    early-sparse episodes while keeping ``calendar['train']``, ``validation``, and ``final_test`` locked.

    Every candidate preserves ``embargo``, ``feedback_gap``, calibration evidence minimums, and a viable
    non-empty ``model_selection`` slice strictly before ``train_end``.
    """

    lo = max(1, global_fit_end + 1)
    hi = train_end - 1
    if lo > hi:
        return None

    protocol = task.protocol
    block = task.block_steps
    reach = task.history_steps + task.max_horizon
    min_sel_rows = max(reach, protocol.min_uq_rows)
    min_sel_blocks = protocol.min_uq_blocks

    # ``ts`` is strictly increasing, so ``ts[i] // block`` is monotonically non-decreasing:
    # unique block counts on any contiguous slice [i, j) take O(1) via prefix ranks.
    block_rank = [0] * train_end
    for idx in range(1, train_end):
        block_rank[idx] = block_rank[idx - 1] + (1 if (ts[idx] // block) != (ts[idx - 1] // block) else 0)

    def _try_candidate(b: int) -> tuple[dict[str, tuple[int, int]] | None, dict[str, int] | None, str]:
        local_fit_time = ts[b - 1] + 1
        local_feedback_start = min(bisect_left(ts, local_fit_time + protocol.feedback_gap), train_end)
        dev_ranges, ev, err = _evaluate_development_split(
            ts, b, train_end, local_feedback_start, task, block_rank=block_rank
        )
        if dev_ranges is None or ev is None:
            if err == "model_selection is empty after the embargo":
                return None, None, "selection_short"
            return None, None, "calibration_short"
        sel_start, sel_end = dev_ranges["model_selection"]
        sel_rows = sel_end - sel_start
        sel_blocks = (block_rank[sel_end - 1] - block_rank[sel_start] + 1) if sel_start < sel_end else 0
        if sel_rows < min_sel_rows or sel_blocks < min_sel_blocks:
            return None, None, "selection_short"
        return dev_ranges, ev, "ok"

    fit_share = max(0.0, min(1.0, 1.0 - protocol.feedback_fraction))
    prop_b = max(lo, min(hi, round(train_end * fit_share)))

    dev_ranges, ev, status = _try_candidate(prop_b)
    if status == "ok" and dev_ranges is not None and ev is not None:
        return dev_ranges, ev

    if status == "calibration_short":
        for cand_b in range(prop_b + 1, hi + 1):
            if train_end - cand_b < min_sel_rows:
                break
            c_ranges, c_ev, c_status = _try_candidate(cand_b)
            if c_status == "ok" and c_ranges is not None and c_ev is not None:
                return c_ranges, c_ev
    else:
        for cand_b in range(prop_b - 1, lo - 1, -1):
            cand_cut = (cand_b * protocol.calibration_percent) // 100
            if (cand_cut - reach + 1) < protocol.min_fit_origins:
                break
            c_ranges, c_ev, c_status = _try_candidate(cand_b)
            if c_status == "ok" and c_ranges is not None and c_ev is not None:
                return c_ranges, c_ev
    return None


def _episode_ranges(
    ts: list[int], calendar: dict[str, int], task: TaskSpec
) -> tuple[dict[str, tuple[int, int]], dict[str, int]]:
    """Row ranges into one episode's observed times ``ts``."""

    protocol = task.protocol
    n = len(ts)
    train_end = bisect_left(ts, calendar["train"])
    development_end = bisect_left(ts, calendar["development"])
    global_fit_end = max(0, min(bisect_left(ts, calendar["fit"]), train_end))
    global_feedback_start = min(bisect_left(ts, calendar["fit"] + protocol.feedback_gap), train_end)
    development = (min(bisect_left(ts, calendar["train"] + protocol.embargo), development_end), development_end)
    final = (min(bisect_left(ts, calendar["development"] + protocol.embargo), n), n)

    dev_ranges, evidence, err = _evaluate_development_split(
        ts, global_fit_end, train_end, global_feedback_start, task
    )
    if dev_ranges is not None and evidence is not None:
        return {**dev_ranges, "validation": development, "final_test": final}, evidence

    fit_share = max(0.0, min(1.0, 1.0 - protocol.feedback_fraction))
    staggered_start = n > 0 and ts[0] > calendar["start"]
    sparse_early_coverage = train_end > 0 and global_fit_end < int(train_end * fit_share * 0.9)
    if train_end > global_fit_end and (staggered_start or sparse_early_coverage):
        rescued = _select_local_fit_end(ts, global_fit_end, train_end, task)
        if rescued is not None:
            local_ranges, local_evidence = rescued
            return {**local_ranges, "validation": development, "final_test": final}, local_evidence

    raise ProtocolError(err or "calibration evidence is insufficient")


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


@dataclass(frozen=True, slots=True)
class EpisodeEligibility:
    """Exact origin eligibility summary for one episode slice."""

    union: int
    per_target: dict[str, int]
    blocks: int


def min_sparse_uq_eligible(task: TaskSpec) -> int:
    """Minimum sparse eligible origin floor for calibration evaluation folds."""

    return min(MIN_SPARSE_UQ_ELIGIBLE, max(1, int(task.protocol.min_uq_rows)))


def min_sparse_healthy_fit(total_visible_elig: int) -> int:
    """Healthy calibration_fit eligible origin retention floor during sparse boundary shifts."""

    return min(MIN_SPARSE_FIT_ELIGIBLE, max(1, int(total_visible_elig) // 2))


def rightmost_cut(lo: int, hi: int, predicate: Callable[[int], bool]) -> int | None:
    """Binary search for the largest cut in ``[lo, hi]`` satisfying a downward-closed ``predicate``."""

    best: int | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if predicate(mid):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def leftmost_cut(lo: int, hi: int, predicate: Callable[[int], bool]) -> int | None:
    """Binary search for the smallest cut in ``[lo, hi]`` satisfying an upward-closed ``predicate``."""

    best: int | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if predicate(mid):
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return best


def episode_eligibility(
    frame: Frame,
    episode: str,
    start_time: int,
    end_time: int,
    task: TaskSpec,
) -> EpisodeEligibility:
    """Exact ``eligible()``, ``eligible_per_target()``, and unique block counts on ``[start_time, end_time)``."""

    if start_time >= end_time:
        return EpisodeEligibility(0, {t: 0 for t in task.target_names}, 0)
    from .origins import blocks as origin_blocks
    from .origins import eligible, eligible_per_target
    from .views import Origins

    ep_rows = frame.episode_rows(episode)
    ep_times = frame.time[ep_rows]
    local_mask = (ep_times >= start_time) & (ep_times < end_time)
    if not np.any(local_mask):
        return EpisodeEligibility(0, {t: 0 for t in task.target_names}, 0)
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
    per_t_masks = eligible_per_target(origins, task)
    if task.protocol.min_history_finite is not None:
        if task.target_names and task.horizons:
            union_mask = np.zeros(origins.size, dtype=bool)
            for target in task.target_names:
                union_mask |= per_t_masks[target]
        else:
            union_mask = np.ones(origins.size, dtype=bool)
    else:
        union_mask = eligible(origins, task)
    union_n = int(np.count_nonzero(union_mask))
    n_blocks = int(np.unique(origin_blocks(origins.time[union_mask], task.block_steps)).size) if union_n > 0 else 0
    return EpisodeEligibility(
        union=union_n,
        per_target={t: int(np.count_nonzero(per_t_masks[t])) for t in task.target_names},
        blocks=n_blocks,
    )


def _episode_eligible_count(
    frame: Frame,
    episode: str,
    start_time: int,
    end_time: int,
    task: TaskSpec,
) -> int:
    """Exact ``eligible()`` origin count for one episode on half-open interval ``[start_time, end_time)``."""

    return episode_eligibility(frame, episode, start_time, end_time, task).union


def _guard_sparse_calibration_split(
    frame: Frame,
    episode: str,
    ts: list[int],
    ranges: dict[str, tuple[int, int]],
    evidence: dict[str, int],
    task: TaskSpec,
) -> tuple[dict[str, tuple[int, int]], dict[str, int]]:
    """Minimally adjust the episode-local ``calibration_fit | calibration_uq`` split under sparse sensors.

    When ``protocol.min_history_finite is not None``, computes per-target visible eligible counts
    ``vis_t`` and protects all ``active_targets = [t for t in targets if vis_t[t] >= min_uq_eligible]``:
    1. First searches for the rightmost valid cut where ``min(uq_elig_t[t] for t in active_targets) >= min_uq_eligible``
       subject to ``fit_elig >= min_healthy_fit`` and embargo.
    2. Disjoint-window fallback: if active targets have non-overlapping sensor windows so no single
       valid cut satisfies all simultaneously, selects the rightmost valid cut maximizing
       ``(count(uq_t >= min_uq_eligible), sum(min(uq_t, min_uq_eligible)))`` subject to
       ``fit_elig >= min_healthy_fit`` and embargo.

    Strictly preserves:
    - Legacy boundaries whenever ``min_history_finite is None`` or default split is already healthy.
    - Cross-episode calendar boundaries (``a = 0`` and ``b = fit_end`` never move; ``model_selection``,
      ``validation``, and ``final_test`` are never touched).
    - Embargo separation ``ts[uq_start] >= ts[cut - 1] + protocol.embargo``.
    """

    protocol = task.protocol
    if protocol.min_history_finite is None:
        return ranges, evidence

    a, cut = ranges["calibration_fit"]
    _uq_start, b = ranges["calibration_uq"]
    after_last = ts[-1] + 1
    empty_elig = EpisodeEligibility(0, {t: 0 for t in task.target_names}, 0)

    def _time_bounds(start_idx: int, end_idx: int) -> tuple[int, int]:
        return (
            ts[start_idx] if start_idx < len(ts) else after_last,
            ts[end_idx] if end_idx < len(ts) else after_last,
        )

    def _uq_start_for(cand_cut: int) -> int:
        return max(cand_cut, bisect_left(ts, ts[cand_cut - 1] + protocol.embargo))

    fit_cache: dict[int, EpisodeEligibility] = {}
    uq_cache: dict[int, EpisodeEligibility] = {}

    def _fit_stats(cand_cut: int) -> EpisodeEligibility:
        val = fit_cache.get(cand_cut)
        if val is None:
            val = episode_eligibility(frame, episode, *_time_bounds(a, cand_cut), task)
            fit_cache[cand_cut] = val
        return val

    def _uq_stats(cand_cut: int) -> EpisodeEligibility:
        val = uq_cache.get(cand_cut)
        if val is None:
            cand_uq = _uq_start_for(cand_cut)
            val = (
                empty_elig
                if cand_uq >= b
                else episode_eligibility(frame, episode, *_time_bounds(cand_uq, b), task)
            )
            uq_cache[cand_cut] = val
        return val

    fit_cur = _fit_stats(cut)
    uq_cur = _uq_stats(cut)
    fit_n = fit_cur.union
    uq_n = uq_cur.union
    min_uq_eligible = min_sparse_uq_eligible(task)
    vis_stats = episode_eligibility(frame, episode, *_time_bounds(a, b), task)
    active_targets = tuple(t for t in task.target_names if vis_stats.per_target.get(t, 0) >= min_uq_eligible)

    per_target_ok = (
        all(uq_cur.per_target.get(t, 0) >= min_uq_eligible for t in active_targets)
        if active_targets
        else (uq_n >= min_uq_eligible)
    )
    if fit_n > 0 and uq_n >= min_uq_eligible and per_target_ok:
        return ranges, evidence

    chosen_cut: int | None = None

    if fit_n > 0 and cut - 1 > a and (not per_target_ok or uq_n < min_uq_eligible):
        # For every target t, uq_elig_t(c) is monotonically non-increasing in c and
        # fit_elig(c) is monotonically non-decreasing in c.
        min_healthy_fit = min_sparse_healthy_fit(vis_stats.union)

        def _fit_meets_evidence(cand: int) -> bool:
            cand_ev = _recompute_calibration_evidence(ts, a, cand, _uq_start_for(cand), b, task)
            return (
                cand_ev["fit_origins"] >= protocol.min_fit_origins
                and cand_ev["fit_blocks"] >= protocol.min_fit_blocks
            )

        c_fit_floor = leftmost_cut(a + 1, cut - 1, lambda c: _fit_stats(c).union >= min_healthy_fit)
        c_fit_ev_floor = leftmost_cut(
            a + 1,
            cut - 1,
            lambda c: _fit_stats(c).union >= min_healthy_fit and _fit_meets_evidence(c),
        )

        if active_targets:
            def _target_score(cand_cut: int) -> tuple[int, int]:
                per_t = _uq_stats(cand_cut).per_target
                n_ok = sum(1 for t in active_targets if per_t.get(t, 0) >= min_uq_eligible)
                capped_sum = sum(min(per_t.get(t, 0), min_uq_eligible) for t in active_targets)
                return (n_ok, capped_sum)

            full_score = (len(active_targets), len(active_targets) * min_uq_eligible)
            cur_score = _target_score(cut)

            # 1) First search for rightmost valid cut where ALL active targets >= min_uq_eligible.
            if c_fit_ev_floor is not None and _target_score(c_fit_ev_floor) >= full_score:
                chosen_cut = rightmost_cut(
                    c_fit_ev_floor, cut - 1, lambda c: _target_score(c) >= full_score
                )
            elif c_fit_floor is not None and _target_score(c_fit_floor) >= full_score:
                chosen_cut = rightmost_cut(
                    c_fit_floor, cut - 1, lambda c: _target_score(c) >= full_score
                )
            # 2) Disjoint-window / bounded fallback: maximize (count(uq_t >= floor), sum(min(uq_t, floor))).
            elif c_fit_floor is not None:
                best_score = _target_score(c_fit_floor)
                if best_score > cur_score:
                    if c_fit_ev_floor is not None and _target_score(c_fit_ev_floor) >= best_score:
                        chosen_cut = rightmost_cut(
                            c_fit_ev_floor, cut - 1, lambda c: _target_score(c) >= best_score
                        )
                    else:
                        chosen_cut = rightmost_cut(
                            c_fit_floor, cut - 1, lambda c: _target_score(c) >= best_score
                        )
        elif c_fit_floor is not None:
            # All targets individually below min_uq_eligible: fall back to maximizing union uq origins.
            best_uq = _uq_stats(c_fit_floor).union
            if best_uq > uq_n:
                target_u = min(min_uq_eligible, best_uq)
                if c_fit_ev_floor is not None and _uq_stats(c_fit_ev_floor).union >= target_u:
                    chosen_cut = rightmost_cut(
                        c_fit_ev_floor, cut - 1, lambda c: _uq_stats(c).union >= target_u
                    )
                else:
                    chosen_cut = rightmost_cut(
                        c_fit_floor, cut - 1, lambda c: _uq_stats(c).union >= target_u
                    )

        # Last-resort rescue when default calibration_uq is completely empty (uq_n == 0).
        if chosen_cut is None and uq_n == 0:
            c_target = rightmost_cut(a + 1, cut - 1, lambda c: _uq_stats(c).union >= min_uq_eligible)
            c_any = rightmost_cut(a + 1, cut - 1, lambda c: _uq_stats(c).union >= 1)
            for cand, require_ev in (
                (c_target, True),
                (c_any, True),
                (c_target, False),
                (c_any, False),
            ):
                if cand is None:
                    continue
                if _uq_stats(cand).union <= 0 or _fit_stats(cand).union < 1:
                    continue
                if require_ev and not _fit_meets_evidence(cand):
                    continue
                chosen_cut = cand
                break

    elif fit_n == 0 and uq_n > 0 and cut + 1 < b:
        # Mirror case: staggered sensor deployment left calibration_fit empty while calibration_uq has origins.
        desired_fit = max(1, protocol.min_fit_blocks)
        c_desired = (
            leftmost_cut(cut + 1, b - 1, lambda c: _fit_stats(c).union >= desired_fit)
            if desired_fit > 1
            else None
        )
        c_any = leftmost_cut(cut + 1, b - 1, lambda c: _fit_stats(c).union >= 1)

        def _uq_meets_evidence(cand: int) -> bool:
            cand_uq = _uq_start_for(cand)
            if cand_uq >= b:
                return False
            cand_ev = _recompute_calibration_evidence(ts, a, cand, cand_uq, b, task)
            return (
                cand_ev["uq_rows"] >= protocol.min_uq_rows
                and cand_ev["uq_blocks"] >= protocol.min_uq_blocks
            )

        mirror_checks: list[tuple[int | None, str, bool]] = []
        if active_targets:
            mirror_checks.extend([
                (c_desired, "all_active", True),
                (c_any, "all_active", True),
                (c_desired, "all_active", False),
                (c_any, "all_active", False),
            ])
        mirror_checks.extend([
            (c_desired, "union_floor", True),
            (c_any, "union_floor", True),
            (c_desired, "union_floor", False),
            (c_any, "union_floor", False),
            (c_desired, "union_any", True),
            (c_any, "union_any", True),
            (c_desired, "union_any", False),
            (c_any, "union_any", False),
        ])

        for cand, mode, require_ev in mirror_checks:
            if cand is None:
                continue
            cand_uq_stats = _uq_stats(cand)
            if mode == "all_active":
                if any(cand_uq_stats.per_target.get(t, 0) < min_uq_eligible for t in active_targets):
                    continue
            elif mode == "union_floor":
                if cand_uq_stats.union < min_uq_eligible:
                    continue
            elif cand_uq_stats.union < 1:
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
    "EpisodeEligibility",
    "Partitions",
    "ProtocolError",
    "episode_eligibility",
    "four_stage",
    "leftmost_cut",
    "min_sparse_healthy_fit",
    "min_sparse_uq_eligible",
    "rightmost_cut",
]
