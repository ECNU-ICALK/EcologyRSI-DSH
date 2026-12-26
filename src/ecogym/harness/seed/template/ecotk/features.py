"""Causal features on a time-indexed history (every value uses rows at or before its own row)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

try:
    import pandas as pd
except ImportError:  # pragma: no cover - host environments without pandas
    pd = None  # type: ignore[assignment]


def lag(series: pd.Series, k: int) -> pd.Series:
    """The value ``k`` steps before each row (k >= 0)."""

    if k < 0:
        raise ValueError("lags look back only")
    return series.shift(k)


def seasonal(series: pd.Series, period: int, horizon: int, cycles: int = 1) -> pd.Series:
    """y(t + horizon - cycles * period): the same phase as the target time, ``cycles`` periods back."""

    back = cycles * period - horizon
    if back < 0:
        raise ValueError("cycles * period must be at least the horizon")
    return series.shift(back)


def profile(series: pd.Series, period: int, horizon: int, cycles=(1, 2)) -> pd.Series:
    """Mean of ``seasonal`` over several cycles (a diurnal profile for hourly data)."""

    parts = [seasonal(series, period, horizon, cycle) for cycle in cycles]
    return pd.concat(parts, axis=1).mean(axis=1)


def time_of_day(index: pd.DatetimeIndex, period_hours: float = 24.0) -> pd.DataFrame:
    if period_hours <= 24.0:
        hours = index.hour + index.minute / 60.0 + index.second / 3600.0
    elif abs(period_hours - 168.0) < 1e-6:
        hours = index.dayofweek * 24.0 + index.hour + index.minute / 60.0 + index.second / 3600.0
    else:
        epoch = pd.Timestamp("1970-01-01", tz=index.tz)
        hours = ((index - epoch) / pd.Timedelta(hours=1)) % period_hours
    angle = 2 * np.pi * hours / period_hours
    return pd.DataFrame({"tod_sin": np.sin(angle), "tod_cos": np.cos(angle)}, index=index)


def direct_target(series: pd.Series, horizon: int) -> pd.Series:
    """y(t + horizon) aligned to origin t, for building training sets (NaN in the last rows)."""

    return series.shift(-horizon)


def baseline_anchor_lag(horizon: int, season_steps: int, baseline_kind: str = "persistence") -> int:
    """Return the causal lag ``k >= 0`` (relative to origin ``t``) matching a cell's naive baseline.

    For a ``"seasonal"`` baseline with ``1 <= horizon <= season_steps``, the naive baseline is
    ``y(t + horizon - season_steps) = y(t - (season_steps - horizon))``, so known-future control or
    exogenous deltas must be anchored at ``lag = season_steps - horizon`` (same seasonal phase)
    rather than ``lag = 0`` (current step ``t``), preventing diurnal/seasonal schedule double-counting.
    Otherwise returns ``0`` (persistence anchor at ``t``).
    """

    h = int(horizon)
    season = int(season_steps)
    if str(baseline_kind or "").strip().lower() == "seasonal" and season >= 1 and 1 <= h <= season:
        return season - h
    return 0


def cell_baseline_anchor_lag(spec: Mapping[str, Any], target: str, horizon: int) -> int:
    """Wrapper around :func:`baseline_anchor_lag` reading ``spec['season_steps']`` and ``spec['baselines']``."""

    season = int(spec.get("season_steps") or 1)
    baselines = spec.get("baselines") or {}
    kind = str(baselines.get(f"{target}@{int(horizon)}", "persistence") or "persistence")
    return baseline_anchor_lag(int(horizon), season, kind)


def safe_past_series(
    values,
    *,
    lag: int = 0,
    max_fill_age: int = 6,
    fallback: float | None = None,
    segment_id: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized causal lookup of ``values[t - lag]`` with bounded backward fill and fit-median fallback.

    For each row ``t``, inspects ``values[t - lag]``, then causally backfills from
    ``t - lag - 1 .. t - lag - max_fill_age`` while respecting optional ``segment_id`` boundaries
    (negative segment ids act as barrier rows). Any entry still non-finite falls back to ``fallback``
    (when finite) or ``np.nan``.
    """

    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        if segment_id is not None:
            seg_raw = np.asarray(segment_id, dtype=np.int64).reshape(-1)
            if seg_raw.size != 0:
                raise ValueError(f"segment_id length {seg_raw.size} != values length 0")
        return out
    lag_i = max(0, int(lag))
    fill_age = max(0, int(max_fill_age))
    seg: np.ndarray | None = None
    run_id: np.ndarray | None = None
    if segment_id is not None:
        seg_raw = np.asarray(segment_id, dtype=np.int64).reshape(-1)
        if seg_raw.size != n:
            raise ValueError(f"segment_id length {seg_raw.size} != values length {n}")
        seg = seg_raw
        # Contiguous segment run IDs enforce intervening -1 barriers and repeated segment IDs
        # identically to streaming safe_past_value().
        run_change = np.empty(n, dtype=bool)
        run_change[0] = False
        run_change[1:] = seg[1:] != seg[:-1]
        run_id = np.cumsum(run_change, dtype=np.int64)
    for age in range(fill_age + 1):
        shift = lag_i + age
        if shift >= n:
            break
        src = arr[: n - shift]
        dst = out[shift:]
        need = ~np.isfinite(dst)
        if not np.any(need):
            break
        ok = need & np.isfinite(src)
        if seg is not None and run_id is not None:
            dst_seg = seg[shift:]
            ok = ok & (dst_seg >= 0) & (run_id[: n - shift] == run_id[shift:])
        if np.any(ok):
            dst[ok] = src[ok]
    if fallback is not None and math.isfinite(float(fallback)):
        out = np.where(np.isfinite(out), out, float(fallback))
    return out


def safe_past_value(
    values,
    *,
    lag: int = 0,
    max_fill_age: int = 6,
    fallback: float | None = None,
    segment_id: np.ndarray | None = None,
) -> float:
    """O(max_fill_age) single-origin causal lookup at the tail row ``t = len(values) - 1``.

    Avoids O(N) array copies during streaming ``forecast()`` calls and matches
    ``float(safe_past_series(...)[-1])`` identically.
    """

    n = len(values)
    fb = float(fallback) if (fallback is not None and math.isfinite(float(fallback))) else float("nan")
    if n == 0:
        if segment_id is not None:
            seg_raw = np.asarray(segment_id, dtype=np.int64).reshape(-1)
            if seg_raw.size != 0:
                raise ValueError(f"segment_id length {seg_raw.size} != values length 0")
        return fb
    lag_i = max(0, int(lag))
    fill_age = max(0, int(max_fill_age))
    cur_idx = n - 1
    seg: np.ndarray | None = None
    cur_seg: int | None = None
    if segment_id is not None:
        seg_raw = np.asarray(segment_id, dtype=np.int64).reshape(-1)
        if seg_raw.size != n:
            raise ValueError(f"segment_id length {seg_raw.size} != values length {n}")
        seg = seg_raw
        cur_seg = int(seg[cur_idx])
        if cur_seg < 0:
            return fb
        if cur_idx - lag_i < 0:
            return fb
        # Verify no segment boundary or -1 barrier intervenes between cur_idx and cur_idx - lag_i.
        if lag_i > 0 and not bool(np.all(seg[cur_idx - lag_i : cur_idx + 1] == cur_seg)):
            return fb
    is_series = pd is not None and isinstance(values, pd.Series)
    raw_arr = values.to_numpy(dtype=np.float64, copy=False) if is_series else np.asarray(values, dtype=np.float64)
    for age in range(fill_age + 1):
        idx = cur_idx - lag_i - age
        if idx < 0:
            break
        if seg is not None and int(seg[idx]) != cur_seg:
            break
        val = float(raw_arr[idx])
        if math.isfinite(val):
            return val
    return fb


def phase_aligned_control_delta(
    past_values,
    future_values,
    *,
    horizon: int,
    season_steps: int = 1,
    baseline_kind: str = "persistence",
    max_fill_age: int = 6,
    fallback: float | None = None,
    clamp: float | None = None,
    path_weight: float = 0.0,
    segment_id: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized phase-aligned known-future delta ``a_eff(t, h) - anchor(t, h)`` for ``fit()``.

    When ``baseline_kind == "seasonal"`` (and ``1 <= horizon <= season_steps``), anchors relative to the
    same seasonal phase ``t + h - season_steps`` with causal fallback to ``t`` (when the seasonal lag is
    unavailable or missing) and finally to ``fallback`` (e.g., fit-time causal median for sparse sensors).
    Non-finite deltas (including masked stage-end future values) are returned as ``0.0``.
    """

    past_arr = np.asarray(past_values, dtype=np.float64).reshape(-1)
    n = int(past_arr.size)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    h = max(1, int(horizon))
    anchor_lag = baseline_anchor_lag(h, season_steps, baseline_kind)
    if anchor_lag > 0:
        ref = safe_past_series(
            past_arr, lag=anchor_lag, max_fill_age=max_fill_age, fallback=None, segment_id=segment_id
        )
        cur = safe_past_series(
            past_arr, lag=0, max_fill_age=max_fill_age, fallback=fallback, segment_id=segment_id
        )
        anchor = np.where(np.isfinite(ref), ref, cur)
    else:
        anchor = safe_past_series(
            past_arr, lag=0, max_fill_age=max_fill_age, fallback=fallback, segment_id=segment_id
        )

    fut_raw = np.asarray(future_values, dtype=np.float64)
    if fut_raw.ndim == 2:
        if fut_raw.shape[0] != n or fut_raw.shape[1] < h:
            raise ValueError(
                f"future_values shape {fut_raw.shape} incompatible with past length {n} and horizon {h}"
            )
        fut_end = fut_raw[:, h - 1]
        pw = float(min(1.0, max(0.0, float(path_weight)))) if math.isfinite(float(path_weight)) else 0.0
        if pw > 0.0 and h > 1:
            window = fut_raw[:, :h]
            fin_cnt = np.sum(np.isfinite(window), axis=1)
            fin_sum = np.sum(np.where(np.isfinite(window), window, 0.0), axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                path_mean = np.where(fin_cnt > 0, fin_sum / np.maximum(fin_cnt, 1), np.nan)
            fut_eff = np.where(
                np.isfinite(fut_end),
                (1.0 - pw) * fut_end + pw * np.where(np.isfinite(path_mean), path_mean, fut_end),
                np.nan,
            )
        else:
            fut_eff = fut_end
    else:
        fut_1d = fut_raw.reshape(-1)
        if fut_1d.size != n:
            raise ValueError(f"1D future_values length {fut_1d.size} != past length {n}")
        fut_eff = fut_1d

    with np.errstate(invalid="ignore", over="ignore"):
        delta = fut_eff - anchor
    if clamp is not None and math.isfinite(float(clamp)) and float(clamp) > 0.0:
        c = float(clamp)
        delta = np.clip(delta, -c, c)
    return np.where(np.isfinite(delta), delta, 0.0)


def phase_aligned_control_delta_step(
    past_values,
    future_values,
    *,
    horizon: int,
    season_steps: int = 1,
    baseline_kind: str = "persistence",
    max_fill_age: int = 6,
    fallback: float | None = None,
    clamp: float | None = None,
    path_weight: float = 0.0,
    segment_id: np.ndarray | None = None,
) -> float:
    """O(max_fill_age) single-origin streaming counterpart to :func:`phase_aligned_control_delta`.

    Accepts ``future_values`` as a scalar float (the value at step ``horizon``), a 1D array/Series of
    length ``>= horizon`` (e.g., ``future[col]`` inside ``Predictor.forecast``), or ``None`` (returns ``0.0``).
    """

    if future_values is None or len(past_values) == 0:
        return 0.0
    h = max(1, int(horizon))
    pw = float(min(1.0, max(0.0, float(path_weight)))) if math.isfinite(float(path_weight)) else 0.0
    if np.ndim(future_values) == 0:
        fut_eff = float(future_values)
    else:
        f_arr = (
            future_values.to_numpy(dtype=np.float64, copy=False)
            if (pd is not None and isinstance(future_values, pd.Series))
            else np.asarray(future_values, dtype=np.float64).reshape(-1)
        )
        if f_arr.size < h:
            return 0.0
        fut_end = float(f_arr[h - 1])
        if not math.isfinite(fut_end):
            return 0.0
        if pw > 0.0 and h > 1:
            win = f_arr[:h]
            fin = win[np.isfinite(win)]
            path_mean = float(np.mean(fin)) if fin.size > 0 else fut_end
            fut_eff = (1.0 - pw) * fut_end + pw * path_mean
        else:
            fut_eff = fut_end
    if not math.isfinite(fut_eff):
        return 0.0

    anchor_lag = baseline_anchor_lag(h, season_steps, baseline_kind)
    if anchor_lag > 0:
        anchor = safe_past_value(
            past_values, lag=anchor_lag, max_fill_age=max_fill_age, fallback=None, segment_id=segment_id
        )
        if not math.isfinite(anchor):
            anchor = safe_past_value(
                past_values, lag=0, max_fill_age=max_fill_age, fallback=fallback, segment_id=segment_id
            )
    else:
        anchor = safe_past_value(
            past_values, lag=0, max_fill_age=max_fill_age, fallback=fallback, segment_id=segment_id
        )
    if not math.isfinite(anchor):
        return 0.0
    delta = fut_eff - anchor
    if clamp is not None and math.isfinite(float(clamp)) and float(clamp) > 0.0:
        c = float(clamp)
        delta = max(-c, min(c, delta))
    return float(delta) if math.isfinite(delta) else 0.0


__all__ = [
    "baseline_anchor_lag",
    "cell_baseline_anchor_lag",
    "direct_target",
    "lag",
    "phase_aligned_control_delta",
    "phase_aligned_control_delta_step",
    "profile",
    "safe_past_series",
    "safe_past_value",
    "seasonal",
    "time_of_day",
]
