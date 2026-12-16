"""Shared deterministic synoptic-cycle coherent NWP vintage helpers across ecological domains."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping

import numpy as np


def hash_seed(*parts: object) -> int:
    token = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def cycle_run_ar1(seed_parts: tuple[object, ...], length: int, rho_time: float) -> np.ndarray:
    """Deterministic unit-variance temporal AR(1) trajectory seeded from ``seed_parts``."""

    rng = np.random.default_rng(hash_seed(*seed_parts))
    eta = rng.standard_normal(length)
    innov_scale = math.sqrt(max(0.0, 1.0 - rho_time * rho_time))
    out = np.empty(length, dtype=np.float64)
    out[0] = eta[0]
    for idx in range(1, length):
        out[idx] = rho_time * out[idx - 1] + innov_scale * eta[idx]
    return out


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def synoptic_error_matrix(
    seed_prefix: tuple[object, ...],
    steps: np.ndarray,
    max_horizon: int,
    *,
    cycle_steps: int,
    cycle_memory: int,
    rho_cycle: float,
    rho_time: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice-invariant, synoptic-cycle coherent AR(1) error matrix ``(N, max_horizon)`` and cycle leads."""

    n = steps.shape[0]
    if n == 0:
        empty = np.zeros((0, max_horizon), dtype=np.float64)
        return empty, empty

    horizons = np.arange(1, max_horizon + 1, dtype=np.int64)
    cycles = (steps // cycle_steps) * cycle_steps if cycle_steps > 1 else steps
    target_steps = steps[:, None] + horizons[None, :]
    cycle_leads = target_steps - cycles[:, None]
    max_lead = int(max_horizon + cycle_steps - 1)
    run_length = max_lead + cycle_memory * cycle_steps

    weights = rho_cycle ** np.arange(cycle_memory + 1, dtype=np.float64)
    weights = weights / math.sqrt(float(np.sum(weights * weights)))

    unique_cycles = np.unique(cycles)
    needed_runs: set[int] = set()
    for c in unique_cycles:
        c_int = int(c)
        for m in range(cycle_memory + 1):
            needed_runs.add(c_int - m * cycle_steps)

    runs = {
        c_run: cycle_run_ar1((*seed_prefix, int(c_run)), run_length, rho_time=rho_time)
        for c_run in sorted(needed_runs)
    }

    lead_grid = np.arange(1, max_lead + 1, dtype=np.int64)
    combined_by_cycle: dict[int, np.ndarray] = {}
    for c in unique_cycles:
        c_int = int(c)
        acc = np.zeros(max_lead, dtype=np.float64)
        for m in range(cycle_memory + 1):
            src = runs[c_int - m * cycle_steps]
            acc += float(weights[m]) * src[lead_grid + m * cycle_steps - 1]
        combined_by_cycle[c_int] = acc

    err_mat = np.empty((n, max_horizon), dtype=np.float64)
    for idx in range(n):
        traj = combined_by_cycle[int(cycles[idx])]
        err_mat[idx] = traj[cycle_leads[idx] - 1]
    return err_mat, cycle_leads.astype(np.float64)


def make_horizon_gatherer(
    steps: np.ndarray,
    max_horizon: int,
    weather: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, Callable[[str], np.ndarray | None]]:
    """Build exact timestamp-matched ``gather(col) -> (N, max_horizon)`` lookup (DST/gap safe)."""

    n = steps.shape[0]
    horizons = np.arange(1, max_horizon + 1, dtype=np.int64)
    target_steps = steps[:, None] + horizons[None, :]

    t0 = int(steps[0])
    span = int(steps[-1] - t0) + 1
    lookup = np.full(span, -1, dtype=np.int64)
    lookup[steps - t0] = np.arange(n, dtype=np.int64)

    rel = target_steps - t0
    in_span = (rel >= 0) & (rel < span)
    safe_rel = np.where(in_span, rel, 0)
    target_idx = np.where(in_span, lookup[safe_rel], -1)
    valid_target = target_idx >= 0
    safe_idx = np.where(valid_target, target_idx, 0)

    def gather(col: str) -> np.ndarray | None:
        arr = weather.get(col)
        if arr is None:
            return None
        values = np.asarray(arr, dtype=np.float64)
        out = np.full((n, max_horizon), np.nan, dtype=np.float64)
        out[valid_target] = values[safe_idx[valid_target]]
        return out

    return target_steps, gather
