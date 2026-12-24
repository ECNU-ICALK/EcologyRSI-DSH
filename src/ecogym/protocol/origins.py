"""Which origins of a stage are scored.

By default (``protocol.min_history_finite is None``), an origin is eligible
when, for every target, all ``history_steps`` lookback values
(lags ``0 .. history_steps - 1``) are finite and readable and every horizon's
label is finite inside the stage.

When ``protocol.min_history_finite`` is set (an integer in
``[1, history_steps]``) for irregular/sparse real-world sensor networks,
eligibility is evaluated per target: target ``j`` is eligible at origin ``t``
when:
1. lag-0 (the current origin step ``t``) of target ``j`` is finite and readable
   (guaranteeing a well-defined persistence baseline),
2. at least ``min_history_finite`` observations of target ``j`` inside the
   readable ``history_steps`` lookback window (lags ``0 .. history_steps - 1``)
   are finite, and
3. every horizon's label for target ``j`` is finite inside the stage.

``eligible()`` then admits origin ``t`` when at least one target is eligible at
``t``, while ``eligible_per_target()`` and ``eligible_cells()`` supply exact
per-target / per-cell masks so scoring evaluates each cell strictly on its
eligible origins without cross-target sensor outages zeroing out healthy
targets.

Fixing one origin set (and per-cell eligibility mask) per stage means every
method is scored on the exact same forecasts, however much history it reads,
and no method can buy an easier cohort by needing less history.
"""

from __future__ import annotations

import numpy as np

from ..task.spec import TaskSpec
from .views import Origins


def _validate_min_history(task: TaskSpec) -> int | None:
    min_hist = task.protocol.min_history_finite
    if min_hist is not None and (min_hist < 1 or min_hist > task.history_steps):
        raise ValueError(
            f"protocol.min_history_finite ({min_hist}) must lie in [1, history_steps={task.history_steps}]"
        )
    return min_hist


def eligible_per_target(origins: Origins, task: TaskSpec) -> dict[str, np.ndarray]:
    """Per-target boolean eligibility mask over ``origins`` (which must carry labels)."""

    min_hist = _validate_min_history(task)
    per_target: dict[str, np.ndarray] = {}
    for target in task.target_names:
        ok = np.ones(origins.size, dtype=bool)
        if min_hist is None or min_hist >= task.history_steps:
            for k in range(task.history_steps):
                ok &= np.isfinite(origins.past(target, k))
        else:
            lag0_ok = np.isfinite(origins.past(target, 0))
            ok &= lag0_ok
            finite_count = lag0_ok.astype(np.int64)
            for k in range(1, task.history_steps):
                finite_count += np.isfinite(origins.past(target, k))
            ok &= finite_count >= min_hist
        for horizon in task.horizons:
            ok &= np.isfinite(origins.label(target, horizon))
        per_target[target] = ok
    return per_target


def eligible_cells(origins: Origins, task: TaskSpec) -> np.ndarray:
    """Boolean mask of shape ``(len(task.cells), origins.size)`` over ``origins``."""

    if task.protocol.min_history_finite is None:
        joint = eligible(origins, task)
        if not task.cells:
            return np.zeros((0, origins.size), dtype=bool)
        return np.broadcast_to(joint[None, :], (len(task.cells), origins.size)).copy()
    per_target = eligible_per_target(origins, task)
    if not task.cells:
        return np.zeros((0, origins.size), dtype=bool)
    return np.stack([per_target[cell.target] for cell in task.cells], axis=0)


def eligible(origins: Origins, task: TaskSpec) -> np.ndarray:
    """Boolean mask over ``origins`` (which must carry labels).

    Preserves strict cross-target conjunction when ``protocol.min_history_finite is None``;
    when ``protocol.min_history_finite is not None``, admits an origin if at least one target
    is eligible at that origin.
    """

    min_hist = _validate_min_history(task)
    if min_hist is None:
        ok = np.ones(origins.size, dtype=bool)
        for target in task.target_names:
            for k in range(task.history_steps):
                ok &= np.isfinite(origins.past(target, k))
            for horizon in task.horizons:
                ok &= np.isfinite(origins.label(target, horizon))
        return ok

    if not task.target_names:
        return np.ones(origins.size, dtype=bool)
    per_target = eligible_per_target(origins, task)
    any_ok = np.zeros(origins.size, dtype=bool)
    for target in task.target_names:
        any_ok |= per_target[target]
    return any_ok


def blocks(time: np.ndarray, block_steps: int) -> np.ndarray:
    """Calendar block (for hourly data with 24-step blocks: the day) of each origin."""

    return np.floor_divide(time, block_steps)


__all__ = ["blocks", "eligible", "eligible_cells", "eligible_per_target"]
