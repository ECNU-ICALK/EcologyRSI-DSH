"""Which origins of a stage are scored.

By default (``protocol.min_history_finite is None``), an origin is eligible
when, for every target, all ``history_steps`` lookback values
(lags ``0 .. history_steps - 1``) are finite and readable and every horizon's
label is finite inside the stage.

When ``protocol.min_history_finite`` is set (an integer in
``[1, history_steps]``) for irregular/sparse real-world sensor networks, an
origin is eligible when, for every target:
1. lag-0 (the current origin step ``t``) is finite and readable (guaranteeing a
   well-defined persistence baseline),
2. at least ``min_history_finite`` observations inside the readable
   ``history_steps`` lookback window (lags ``0 .. history_steps - 1``) are
   finite, and
3. every horizon's label is finite inside the stage.

Fixing one origin set per stage means every method is scored on the exact same
forecasts, however much history it reads, and no method can buy an easier
cohort by needing less history.
"""

from __future__ import annotations

import numpy as np

from ..task.spec import TaskSpec
from .views import Origins


def eligible(origins: Origins, task: TaskSpec) -> np.ndarray:
    """Boolean mask over ``origins`` (which must carry labels)."""

    min_hist = task.protocol.min_history_finite
    if min_hist is not None and (min_hist < 1 or min_hist > task.history_steps):
        raise ValueError(
            f"protocol.min_history_finite ({min_hist}) must lie in [1, history_steps={task.history_steps}]"
        )

    ok = np.ones(origins.size, dtype=bool)
    for target in task.target_names:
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
    return ok


def blocks(time: np.ndarray, block_steps: int) -> np.ndarray:
    """Calendar block (for hourly data with 24-step blocks: the day) of each origin."""

    return np.floor_divide(time, block_steps)


__all__ = ["blocks", "eligible"]
