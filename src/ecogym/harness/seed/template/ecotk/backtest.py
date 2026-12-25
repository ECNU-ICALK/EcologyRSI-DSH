"""Replay the judge's protocol in your own process, for quick experiments on visible data.

The official local score comes from the ``evaluate_local`` tool; this is for fast
iteration over non-overlapping causal windows inside the fitting period (excluding
the ``evaluate_local`` check tail by default so you do not fit to the local check
twice). Same rules as the judge: fit on the rows before ``start``, stream every row
of ``[start, end)`` through ``forecast`` in order, and score eligible origins:
skill per cell = (RMSE_baseline - RMSE) / max(both), and a missing forecast counts
like the judge counts it (coverage q: objective = q * skill - (1 - q)).

    import json, pandas as pd
    from predictor import Predictor
    from ecotk import backtest
    spec = json.load(open("../data/spec.json"))
    history = pd.read_csv("../data/history.csv", index_col="time", parse_dates=True)
    print(backtest.rolling(Predictor, spec, history, count=3))
"""

import contextlib
import inspect
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

_FIT_END_RE = re.compile(r"拟合用\s+([0-9T:-]+)\s+之前的行")
_SKILL_EPSILON = 1e-12
_STEP_RE = re.compile(r"^\s*([+-]?\d*)\s*([a-zA-Z]+)\s*$")
_STEP_UNIT_MAP = {
    "ns": "ns", "nsec": "ns", "nsecs": "ns", "nanosecond": "ns", "nanoseconds": "ns",
    "us": "us", "usec": "us", "usecs": "us", "microsecond": "us", "microseconds": "us",
    "ms": "ms", "msec": "ms", "msecs": "ms", "millisecond": "ms", "milliseconds": "ms",
    "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "m": "min", "t": "min", "min": "min", "mins": "min", "minute": "min", "minutes": "min",
    "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
    "d": "D", "day": "D", "days": "D",
    "w": "W", "wk": "W", "wks": "W", "week": "W", "weeks": "W",
}


def _normalize_step(step: str) -> str:
    """Normalize step strings to pandas-3.x-safe timedelta literals without warnings."""

    raw = str(step).strip()
    match = _STEP_RE.match(raw)
    if match is not None:
        count_str, unit_raw = match.group(1), match.group(2)
        canon = _STEP_UNIT_MAP.get(unit_raw.lower())
        if canon is not None:
            if count_str in ("", "+"):
                count = 1
            elif count_str == "-":
                count = -1
            else:
                count = int(count_str)
            return f"{count}{canon}"
    return raw


def _parse_step(step, index: pd.Index | None = None) -> pd.Timedelta:
    if step is None or (isinstance(step, str) and not step.strip()):
        if index is None or len(index) < 2:
            return pd.NaT
        diffs = pd.Series(index).diff()
        pos = diffs[diffs > pd.Timedelta(0)]
        return pos.median() if len(pos) > 0 else pd.NaT
    if isinstance(step, str):
        return pd.Timedelta(_normalize_step(step))
    return pd.Timedelta(step)


def _finite_number(value) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _same_segment(seg_arr: np.ndarray | None, pos_a: int, pos_b: int) -> bool:
    if seg_arr is None:
        return True
    sa = int(seg_arr[pos_a])
    return sa >= 0 and int(seg_arr[pos_b]) == sa


def _baseline(values, position, spec, target, horizon, *, ts=None, ts_to_pos=None, step=None, start=None,
              history_scope="partition", segment_id: np.ndarray | None = None):
    now = values[position]
    season = spec.get("season_steps", 1)
    baselines = spec.get("baselines") or {}
    if baselines.get(f"{target}@{horizon}") == "seasonal" and horizon <= season:
        offset = season - horizon
        if ts is not None and ts_to_pos is not None and step is not None and pd.notna(step) and step > pd.Timedelta(0):
            back_ts = ts - step * offset
            if history_scope != "partition" or start is None or back_ts >= start:
                back = ts_to_pos.get(back_ts)
                if back is not None and _same_segment(segment_id, position, back) and np.isfinite(values[back]):
                    return values[back]
        else:
            back = position - offset
            if back >= 0 and _same_segment(segment_id, position, back) and np.isfinite(values[back]):
                return values[back]
    return now


def _detect_fit_end(spec=None) -> pd.Timestamp | None:
    if isinstance(spec, dict) and spec.get("local_fit_end"):
        try:
            return pd.Timestamp(spec["local_fit_end"])
        except ValueError:
            pass
    for candidate in (Path("data/spec.json"), Path("../data/spec.json")):
        if candidate.is_file():
            try:
                loaded = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("local_fit_end"):
                    return pd.Timestamp(loaded["local_fit_end"])
            except (OSError, ValueError):
                pass
    for candidate in (Path("data/README.md"), Path("../data/README.md")):
        if candidate.is_file():
            match = _FIT_END_RE.search(candidate.read_text(encoding="utf-8", errors="ignore"))
            if match:
                return pd.Timestamp(match.group(1))
    return None


def _clip(value: float, bounds: dict, target: str) -> float:
    pair = bounds.get(target) if isinstance(bounds, dict) else None
    if not pair or len(pair) != 2:
        return value
    lo, hi = pair
    if lo is not None and value < lo:
        value = float(lo)
    if hi is not None and value > hi:
        value = float(hi)
    return value


def _align_timestamp(value, index: pd.Index) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    tz = getattr(index, "tz", None)
    if tz is not None and ts.tzinfo is None:
        return ts.tz_localize(tz)
    if tz is None and ts.tzinfo is not None:
        return ts.tz_convert("UTC").tz_localize(None)
    return ts


def _min_window_steps(spec=None) -> int:
    horizons = (spec or {}).get("horizons") or (1,)
    max_h = max((int(h) for h in horizons), default=1)
    hist_s = max(1, int((spec or {}).get("history_steps") or 1))
    return max(12, max_h + hist_s + 4)


def _default_window_days(one: pd.Timedelta, *, span: pd.Timedelta | None = None, count: int = 3, spec=None) -> float:
    if pd.isna(one) or one <= pd.Timedelta(0):
        return 5.0
    min_steps = _min_window_steps(spec)
    min_days = float((one * min_steps) / pd.Timedelta(days=1))
    if one <= pd.Timedelta(hours=6):
        if span is None or pd.isna(span) or span >= pd.Timedelta(days=10):
            return 5.0
        span_days = float(span / pd.Timedelta(days=1))
        if span_days <= 0.0:
            return 5.0
        denom = max(2, count + max(2, math.ceil(count * 0.35)))
        scaled = span_days / denom
        if scaled >= min_days:
            return min(5.0, scaled)
        alt = span_days / max(2, count + 1)
        return min(5.0, max(min_days, alt))
    horizons = (spec or {}).get("horizons") or (1,)
    max_h = max((int(h) for h in horizons), default=1)
    hist_s = max(1, int((spec or {}).get("history_steps") or 1))
    target_steps = max(30, 5 * (max_h + hist_s))
    target_days = float((one * target_steps) / pd.Timedelta(days=1))
    if span is not None and pd.notna(span) and span > pd.Timedelta(0):
        max_fit_days = float((span / max(2, count + 1)) / pd.Timedelta(days=1))
        if max_fit_days < target_days:
            target_days = max(min_days, max_fit_days)
    return target_days


def _min_train_delta(length: pd.Timedelta, span: pd.Timedelta, one: pd.Timedelta, spec=None) -> pd.Timedelta:
    if pd.isna(span) or span >= pd.Timedelta(days=10):
        return max(length, pd.Timedelta(days=5))
    step_floor = (
        one * _min_window_steps(spec)
        if (pd.notna(one) and one > pd.Timedelta(0))
        else pd.Timedelta(0)
    )
    return max(length, step_floor, span * 0.25)


def _forecast_items(raw) -> list:
    if isinstance(raw, (list, tuple)):
        return list(raw)
    if isinstance(raw, np.ndarray) and raw.ndim >= 1:
        return list(raw)
    return []


def load_segment_id(path=None) -> np.ndarray | None:
    """Load optional ``segment_id.npy`` (1D int64 segment ids aligned to ``history.csv``)."""

    candidates = [Path(path)] if path is not None else [Path("data/segment_id.npy"), Path("../data/segment_id.npy")]
    for candidate in candidates:
        if candidate.is_file():
            arr = np.asarray(np.load(candidate, allow_pickle=False), dtype=np.int64)
            if arr.ndim == 1:
                return arr
    return None


def _resolve_segment_id(history: pd.DataFrame, segment_id=None) -> np.ndarray | None:
    arr: np.ndarray | None = None
    if isinstance(segment_id, (str, Path)):
        arr = load_segment_id(segment_id)
    elif segment_id is not None:
        raw = np.asarray(segment_id, dtype=np.int64)
        if raw.ndim == 1:
            arr = raw.copy()
    elif isinstance(getattr(history, "attrs", None), dict) and history.attrs.get("segment_id") is not None:
        raw = np.asarray(history.attrs["segment_id"], dtype=np.int64)
        if raw.ndim == 1:
            arr = raw.copy()
    else:
        arr = load_segment_id(None)
    if arr is None or arr.shape[0] != len(history):
        return None
    return arr


def _prepare_history(
    history: pd.DataFrame,
    segment_id: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    if history.index.isna().any():
        na_count = int(history.index.isna().sum())
        raise ValueError(
            f"history index contains {na_count} missing (NaT/NA) timestamp(s); drop or fix before backtesting"
        )
    if history.index.has_duplicates:
        dup_count = int(history.index.duplicated().sum())
        raise ValueError(
            f"history index contains {dup_count} duplicate timestamp(s); deduplicate before backtesting"
        )
    if not history.index.is_monotonic_increasing:
        order = np.argsort(history.index.to_numpy(), kind="mergesort")
        history = history.iloc[order]
        if segment_id is not None:
            segment_id = segment_id[order]
    return history, segment_id


def _future_dispatch_mode(fn, base_positional: int) -> str:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return "none"
    params = list(sig.parameters.values())
    for param in params:
        if param.name == "future":
            if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                return "pos"
            return "kw"
    pos_params = [
        param for param in params
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(pos_params) > base_positional or any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in params):
        return "pos"
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params):
        return "kw_if_present"
    return "none"


def _invoke_with_future(fn, mode: str, base_args: tuple, future_val):
    if mode == "kw":
        return fn(*base_args, future=future_val)
    if mode == "pos":
        return fn(*base_args, future_val)
    if mode == "kw_if_present" and future_val is not None:
        return fn(*base_args, future=future_val)
    return fn(*base_args)


def load_future(path=None) -> dict | None:
    """Load ``future_known.npz`` into ``{"time", "columns", "horizons", "values"}``."""

    candidates = [Path(path)] if path is not None else [Path("data/future_known.npz"), Path("../data/future_known.npz")]
    for candidate in candidates:
        if candidate.is_file():
            with np.load(candidate, allow_pickle=False) as stored:
                times = pd.DatetimeIndex(pd.to_datetime([str(t) for t in stored["time"]]), name="time")
                cols = [str(c) for c in stored["columns"]]
                horizons = np.asarray(stored["horizons"], dtype=np.int64)
                values = np.asarray(stored["values"], dtype=np.float64)
                return {"time": times, "columns": cols, "horizons": horizons, "values": values}
    return None


def _future_role_map(spec: dict) -> dict[str, str]:
    roles: dict[str, str] = {}
    for entry in spec.get("columns") or ():
        if isinstance(entry, dict) and entry.get("name") and entry.get("role"):
            roles[str(entry["name"])] = str(entry["role"])
    for entry in spec.get("known_future_specs") or ():
        if isinstance(entry, dict) and entry.get("name") and entry.get("role"):
            roles[str(entry["name"])] = str(entry["role"])
    return roles


def _align_index(values, target_index: pd.Index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(values))
    tz = getattr(target_index, "tz", None)
    if tz is not None and idx.tz is None:
        return idx.tz_localize(tz)
    if tz is None and idx.tz is not None:
        return idx.tz_convert("UTC").tz_localize(None)
    if tz is not None and idx.tz != tz:
        return idx.tz_convert(tz)
    return idx


def _align_future_tensor(
    spec: dict,
    history: pd.DataFrame,
    future,
    step,
    use_ts_lookup: bool,
    ts_to_pos: dict | None,
    segment_id: np.ndarray | None = None,
) -> tuple[list[str], int, np.ndarray | None]:
    if isinstance(future, (str, Path)):
        future = load_future(future)
    if future is None and spec.get("known_future_columns"):
        loaded = load_future(None)
        if (
            loaded is not None
            and len(loaded["time"]) > 0
            and set(spec["known_future_columns"]).issubset(set(loaded["columns"]))
        ):
            aligned_idx = _align_index(loaded["time"], history.index)
            if aligned_idx.isin(history.index).any():
                future = {**loaded, "time": aligned_idx}
    if isinstance(future, dict) and "values" in future and "columns" in future:
        fcols = [str(c) for c in future["columns"]]
        raw_vals = np.asarray(future["values"], dtype=np.float64)
        if raw_vals.ndim != 3 or not fcols:
            return [], 0, None
        max_h = int(raw_vals.shape[1])
        aligned = np.full((len(history), max_h, len(fcols)), np.nan, dtype=np.float64)
        ftimes = future.get("time")
        if ftimes is not None:
            src_index = _align_index(ftimes, history.index)
            pos_map = {ts: idx for idx, ts in enumerate(history.index)}
            for src_i, ts in enumerate(src_index):
                dst_i = pos_map.get(ts)
                if dst_i is not None and src_i < raw_vals.shape[0]:
                    aligned[dst_i] = raw_vals[src_i]
        elif raw_vals.shape[0] == len(history):
            aligned[:] = raw_vals
        return fcols, max_h, aligned

    spec_fcols = [str(c) for c in (spec.get("known_future_columns") or ())]
    if not spec_fcols:
        return [], 0, None
    max_h = max((int(h) for h in (spec.get("horizons") or (1,))), default=1)
    aligned = np.full((len(history), max_h, len(spec_fcols)), np.nan, dtype=np.float64)
    col_arrays = {
        col: history[col].to_numpy(dtype=np.float64)
        for col in spec_fcols
        if col in history.columns
    }
    if not col_arrays:
        return spec_fcols, max_h, aligned
    n = len(history)
    for pos in range(n):
        ts = history.index[pos]
        for h in range(1, max_h + 1):
            if use_ts_lookup and ts_to_pos is not None:
                tgt_pos = ts_to_pos.get(ts + step * h)
            else:
                tgt_pos = pos + h if pos + h < n else None
            if tgt_pos is None or not _same_segment(segment_id, pos, tgt_pos):
                continue
            for c_idx, col in enumerate(spec_fcols):
                arr = col_arrays.get(col)
                if arr is not None:
                    aligned[pos, h - 1, c_idx] = arr[tgt_pos]
    return spec_fcols, max_h, aligned


def run(
    predictor_class,
    spec,
    history: pd.DataFrame,
    start,
    end,
    *,
    future=None,
    stale_future: bool = False,
    stale_roles: tuple[str, ...] = ("action",),
    segment_id=None,
) -> dict:
    """Score one causal window [start, end) of ``history`` using the streaming protocol.

    When ``spec`` declares ``known_future_columns`` (or ``future`` is supplied as a path/dict from
    ``data/future_known.npz``), known-future arrays are strictly masked at ``fit_cutoff`` (during ``fit``)
    and at ``end`` (during streaming). When ``segment_id`` is supplied, attached on
    ``history.attrs["segment_id"]``, or present in ``data/segment_id.npy``, segment boundaries are strictly
    enforced (eliminating cross-segment feature, baseline, future, and label leakage). Set ``stale_future=True``
    to replace ``stale_roles`` future columns with yesterday's causal schedule ``x(t + h - season_steps)``
    during streaming.
    """

    seg_arr = _resolve_segment_id(history, segment_id)
    history, seg_arr = _prepare_history(history, seg_arr)
    start = _align_timestamp(start, history.index)
    end = _align_timestamp(end, history.index)
    if pd.isna(start) or pd.isna(end):
        raise ValueError("start and end must be valid non-null timestamps")
    embargo_steps = max(0, int(spec.get("embargo") or 0))
    step = _parse_step(spec.get("step"), history.index)
    use_ts_lookup = pd.notna(step) and step > pd.Timedelta(0)
    fit_cutoff = start - step * embargo_steps if embargo_steps and use_ts_lookup else start
    fit_mask = history.index < fit_cutoff
    fit_indices = np.flatnonzero(fit_mask)
    fit_part = history[fit_mask].copy()
    if seg_arr is not None:
        fit_part.attrs["segment_id"] = seg_arr[fit_indices].copy()
    embargo_mask = (
        (history.index >= fit_cutoff) & (history.index < start) if (embargo_steps and use_ts_lookup) else None
    )
    has_embargo_gap = bool(embargo_mask is not None and embargo_mask.any())
    stream_history = (
        history.mask(pd.Series(embargo_mask, index=history.index)) if has_embargo_gap else history
    )
    window = np.flatnonzero((history.index >= start) & (history.index < end))
    ts_to_pos = {ts: idx for idx, ts in enumerate(history.index)} if use_ts_lookup else None
    fcols, max_h, future_aligned = _align_future_tensor(
        spec, history, future, step, use_ts_lookup, ts_to_pos, segment_id=seg_arr
    )
    fit_future_dict: dict[str, np.ndarray] | None = None
    if future_aligned is not None and fcols:
        fit_tensor = future_aligned[fit_indices].copy()
        fit_end_pos = int(fit_indices[-1]) + 1 if fit_indices.size else 0
        if use_ts_lookup:
            fit_times = history.index[fit_indices]
            for h in range(1, max_h + 1):
                over = (fit_times + step * h) >= fit_cutoff
                if np.any(over):
                    fit_tensor[over, h - 1, :] = np.nan
        else:
            for h in range(1, max_h + 1):
                over = (fit_indices + h) >= fit_end_pos
                if np.any(over):
                    fit_tensor[over, h - 1, :] = np.nan
        if seg_arr is not None and fit_indices.size:
            for fi_idx, pos in enumerate(fit_indices):
                pos_int = int(pos)
                ts_f = history.index[pos_int]
                for h in range(1, max_h + 1):
                    if use_ts_lookup and ts_to_pos is not None:
                        tgt_pos = ts_to_pos.get(ts_f + step * h)
                    else:
                        tgt_pos = pos_int + h if pos_int + h < len(history) else None
                    if tgt_pos is not None and not _same_segment(seg_arr, pos_int, tgt_pos):
                        fit_tensor[fi_idx, h - 1, :] = np.nan
        fit_future_dict = {col: fit_tensor[:, :, idx].copy() for idx, col in enumerate(fcols)}

    predictor = predictor_class(spec)
    fit_mode = _future_dispatch_mode(predictor.fit, 1)
    if seg_arr is not None and fit_indices.size:
        with contextlib.suppress(AttributeError, TypeError):
            predictor.current_segment_id = int(seg_arr[int(fit_indices[-1])])
    _invoke_with_future(predictor.fit, fit_mode, (fit_part,), fit_future_dict)
    horizons, targets = spec["horizons"], spec["targets"]
    bounds = spec.get("bounds") or {}
    target_weights = spec.get("target_weights") or {}
    history_steps = max(1, int(spec.get("history_steps", 1)))
    raw_min_hist = spec.get("min_history_finite")
    min_history_finite: int | None = None
    if raw_min_hist is not None and not isinstance(raw_min_hist, bool):
        min_history_finite = int(raw_min_hist)
        if min_history_finite < 1 or min_history_finite > history_steps:
            raise ValueError(
                f"min_history_finite ({min_history_finite}) must lie in [1, history_steps={history_steps}]"
            )
    history_scope = str(spec.get("history_scope") or "partition")
    season_steps = max(1, int(spec.get("season_steps", 24)))
    role_map = _future_role_map(spec)
    stale_role_set = set(stale_roles)
    stale_col_arrays = (
        {
            col: stream_history[col].to_numpy(dtype=np.float64)
            for col in fcols
            if col in stream_history.columns and role_map.get(col) in stale_role_set
        }
        if stale_future and fcols
        else {}
    )
    errors = {(t, h): [] for t in targets for h in horizons}
    base = {(t, h): [] for t in targets for h in horizons}
    asked = {(t, h): 0 for t in targets for h in horizons}
    columns = {t: stream_history[t].to_numpy(dtype=float) for t in targets}
    has_step = callable(getattr(predictor, "forecast_step", None))
    forecast_mode = (
        _future_dispatch_mode(predictor.forecast_step, 2)
        if has_step
        else _future_dispatch_mode(predictor.forecast, 1)
    )
    first = int(window[0]) if window.size else 0
    last = int(window[-1]) if window.size else -1
    step_for_idx = step if use_ts_lookup else pd.Timedelta(hours=1)
    for position in window:
        ts = history.index[position]
        fut_df: pd.DataFrame | None = None
        if future_aligned is not None and fcols:
            step_vals = future_aligned[position].copy()
            for h in range(1, max_h + 1):
                if (use_ts_lookup and ts + step * h >= end) or (not use_ts_lookup and position + h > last):
                    step_vals[h - 1, :] = np.nan
                    continue
                if seg_arr is not None:
                    tgt_pos = (
                        ts_to_pos.get(ts + step * h)
                        if (use_ts_lookup and ts_to_pos is not None)
                        else (position + h if position + h <= last else None)
                    )
                    if tgt_pos is not None and not _same_segment(seg_arr, int(position), int(tgt_pos)):
                        step_vals[h - 1, :] = np.nan
                        continue
                if stale_col_arrays:
                    for c_idx, col in enumerate(fcols):
                        col_arr = stale_col_arrays.get(col)
                        if col_arr is None:
                            continue
                        if h > season_steps:
                            step_vals[h - 1, c_idx] = np.nan
                            continue
                        lag = season_steps - h
                        if use_ts_lookup and ts_to_pos is not None:
                            prev_ts = ts - step * lag
                            if history_scope == "partition" and prev_ts < start:
                                step_vals[h - 1, c_idx] = np.nan
                            else:
                                prev_pos = ts_to_pos.get(prev_ts)
                                step_vals[h - 1, c_idx] = (
                                    col_arr[prev_pos]
                                    if (prev_pos is not None and _same_segment(seg_arr, int(position), prev_pos))
                                    else np.nan
                                )
                        else:
                            min_p = first if history_scope == "partition" else 0
                            prev_pos = position - lag
                            step_vals[h - 1, c_idx] = (
                                col_arr[prev_pos]
                                if (prev_pos >= min_p and _same_segment(seg_arr, int(position), prev_pos))
                                else np.nan
                            )
            fut_index = pd.DatetimeIndex([ts + step_for_idx * h for h in range(1, max_h + 1)], name="time")
            fut_df = pd.DataFrame(step_vals, index=fut_index, columns=fcols)
        if seg_arr is not None:
            with contextlib.suppress(AttributeError, TypeError):
                predictor.current_segment_id = int(seg_arr[int(position)])
        if has_step:
            forecast = _invoke_with_future(
                predictor.forecast_step, forecast_mode, (ts, stream_history.iloc[position].to_dict()), fut_df
            )
        else:
            prefix = stream_history.iloc[: position + 1].copy()
            if seg_arr is not None:
                prefix.attrs["segment_id"] = seg_arr[: position + 1].copy()
            forecast = _invoke_with_future(
                predictor.forecast, forecast_mode, (prefix,), fut_df
            )
        if seg_arr is not None and int(seg_arr[int(position)]) < 0:
            continue
        if min_history_finite is not None:
            # Sparse/irregular per-(target, horizon) cell eligibility matching protocol.origins.eligible_cells().
            readable_hist_positions: list[int | None] = []
            if use_ts_lookup and ts_to_pos is not None:
                for k in range(history_steps):
                    prev_ts = ts - step * k
                    if history_scope == "partition" and prev_ts < start:
                        readable_hist_positions.append(None)
                        continue
                    prev_pos = ts_to_pos.get(prev_ts)
                    if prev_pos is None or not _same_segment(seg_arr, int(position), prev_pos):
                        readable_hist_positions.append(None)
                    else:
                        readable_hist_positions.append(prev_pos)
                sparse_label_positions: dict[int, int | None] = {}
                for h in horizons:
                    fut_ts = ts + step * h
                    if fut_ts >= end:
                        sparse_label_positions[h] = None
                        continue
                    fut_pos = ts_to_pos.get(fut_ts)
                    if fut_pos is None or not _same_segment(seg_arr, int(position), fut_pos):
                        sparse_label_positions[h] = None
                    else:
                        sparse_label_positions[h] = fut_pos
            else:
                min_pos = first if history_scope == "partition" else 0
                for k in range(history_steps):
                    prev_pos = int(position) - k
                    if prev_pos < min_pos or not _same_segment(seg_arr, int(position), prev_pos):
                        readable_hist_positions.append(None)
                    else:
                        readable_hist_positions.append(prev_pos)
                sparse_label_positions = {}
                for h in horizons:
                    fut_pos = int(position) + int(h)
                    if fut_pos > last or not _same_segment(seg_arr, int(position), fut_pos):
                        sparse_label_positions[h] = None
                    else:
                        sparse_label_positions[h] = fut_pos
            lag0_pos = readable_hist_positions[0] if readable_hist_positions else None
            target_hist_ok: dict[str, bool] = {}
            for t in targets:
                col_arr = columns[t]
                if min_history_finite >= history_steps:
                    target_hist_ok[t] = all(
                        p is not None and bool(np.isfinite(col_arr[p])) for p in readable_hist_positions
                    )
                else:
                    lag0_ok = lag0_pos is not None and bool(np.isfinite(col_arr[lag0_pos]))
                    if not lag0_ok:
                        target_hist_ok[t] = False
                    else:
                        fin_cnt = sum(
                            1 for p in readable_hist_positions if p is not None and bool(np.isfinite(col_arr[p]))
                        )
                        target_hist_ok[t] = fin_cnt >= min_history_finite
            if not any(target_hist_ok.values()):
                continue
            for t in targets:
                if not target_hist_ok[t]:
                    continue
                raw = forecast.get(t) if isinstance(forecast, dict) else None
                values = _forecast_items(raw)
                for i, h in enumerate(horizons):
                    lpos = sparse_label_positions.get(h)
                    if lpos is None or not np.isfinite(columns[t][lpos]):
                        continue
                    truth = columns[t][lpos]
                    asked[(t, h)] += 1
                    value = values[i] if i < len(values) else None
                    numeric = _finite_number(value)
                    if numeric is not None:
                        clipped = _clip(numeric, bounds, t)
                        errors[(t, h)].append(clipped - truth)
                        base[(t, h)].append(
                            _baseline(
                                columns[t], position, spec, t, h,
                                ts=ts, ts_to_pos=ts_to_pos, step=step if use_ts_lookup else None,
                                start=start, history_scope=history_scope, segment_id=seg_arr,
                            )
                            - truth
                        )
            continue
        if use_ts_lookup and ts_to_pos is not None:
            hist_positions = []
            hist_ok = True
            for k in range(history_steps):
                prev_ts = ts - step * k
                if history_scope == "partition" and prev_ts < start:
                    hist_ok = False
                    break
                prev_pos = ts_to_pos.get(prev_ts)
                if prev_pos is None or not _same_segment(seg_arr, int(position), prev_pos):
                    hist_ok = False
                    break
                hist_positions.append(prev_pos)
            if not hist_ok:
                continue
            if not all(all(np.isfinite(columns[t][p]) for p in hist_positions) for t in targets):
                continue
            label_positions: dict[int, int] = {}
            labels_ok = True
            for h in horizons:
                fut_ts = ts + step * h
                if fut_ts >= end:
                    labels_ok = False
                    break
                fut_pos = ts_to_pos.get(fut_ts)
                if fut_pos is None or not _same_segment(seg_arr, int(position), fut_pos):
                    labels_ok = False
                    break
                label_positions[h] = fut_pos
            if not labels_ok:
                continue
            if not all(np.isfinite(columns[t][label_positions[h]]) for t in targets for h in horizons):
                continue
        else:
            min_pos = first if history_scope == "partition" else 0
            if position + max(horizons) > last or position - history_steps + 1 < min_pos:
                continue
            if seg_arr is not None:
                if any(
                    not _same_segment(seg_arr, int(position), int(position) - k)
                    for k in range(history_steps)
                ):
                    continue
                if any(
                    not _same_segment(seg_arr, int(position), int(position) + int(h))
                    for h in horizons
                ):
                    continue
            if not all(np.all(np.isfinite(columns[t][position - history_steps + 1 : position + 1])) for t in targets):
                continue
            if not all(np.isfinite(columns[t][position + h]) for t in targets for h in horizons):
                continue
            label_positions = {h: position + h for h in horizons}
        for t in targets:
            raw = forecast.get(t) if isinstance(forecast, dict) else None
            values = _forecast_items(raw)
            for i, h in enumerate(horizons):
                truth = columns[t][label_positions[h]]
                asked[(t, h)] += 1
                value = values[i] if i < len(values) else None
                numeric = _finite_number(value)
                if numeric is not None:
                    clipped = _clip(numeric, bounds, t)
                    errors[(t, h)].append(clipped - truth)
                    base[(t, h)].append(
                        _baseline(
                            columns[t], position, spec, t, h,
                            ts=ts, ts_to_pos=ts_to_pos, step=step if use_ts_lookup else None,
                            start=start, history_scope=history_scope, segment_id=seg_arr,
                        )
                        - truth
                    )
    cells = {}
    scored: list[tuple[float, float]] = []
    by_horizon: dict[int, list[tuple[float, float]]] = {h: [] for h in horizons}
    for (t, h), values in errors.items():
        if not asked[(t, h)]:
            cells[f"{t}@{h}"] = None
            continue
        weight = float(target_weights.get(t, 1.0))
        coverage = len(values) / asked[(t, h)]
        if not values:
            obj = -1.0
            cells[f"{t}@{h}"] = {"n": 0, "coverage": 0.0, "skill": None, "objective": obj}
            scored.append((obj, weight))
            by_horizon[h].append((obj, weight))
            continue
        err_arr = np.asarray(values, dtype=np.float64)
        base_arr = np.asarray(base[(t, h)], dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            rmse = float(np.sqrt(np.mean(np.square(err_arr))))
            base_rmse = float(np.sqrt(np.mean(np.square(base_arr))))
        if not np.isfinite(rmse) or not np.isfinite(base_rmse):
            skill = -1.0
        else:
            denominator = max(rmse, base_rmse)
            if denominator <= _SKILL_EPSILON:
                skill = 0.0
            else:
                skill = float(np.clip((base_rmse - rmse) / denominator, -1.0, 1.0))
        obj = coverage * skill - (1.0 - coverage)
        if not math.isfinite(obj):
            obj = -1.0
        cells[f"{t}@{h}"] = {
            "n": len(values),
            "coverage": coverage,
            "rmse": rmse,
            "baseline_rmse": base_rmse,
            "skill": skill,
            "objective": obj,
        }
        scored.append((obj, weight))
        by_horizon[h].append((obj, weight))
    total_w = sum(w for _, w in scored)
    horizons_summary = {
        str(h): float(sum(v * w for v, w in pairs) / sum(w for _, w in pairs))
        for h, pairs in by_horizon.items()
        if pairs and sum(w for _, w in pairs) > 0
    }
    return {
        "start": str(start),
        "end": str(end),
        "score": float(sum(v * w for v, w in scored) / total_w) if total_w > 0 else None,
        "horizons": horizons_summary,
        "cells": cells,
    }


def windows(
    history: pd.DataFrame,
    count: int = 3,
    days: float | None = None,
    step: str | None = None,
    *,
    before=None,
    fit_only: bool = True,
    spec=None,
):
    """``count`` consecutive causal windows before the local check period when ``fit_only`` is true.

    When ``days`` is omitted, adapts automatically to ``step`` (5 days for hourly tasks; ~30 steps for daily tasks).
    """

    if history.empty or count <= 0:
        return []
    if days is not None and float(days) <= 0:
        return []
    history, _ = _prepare_history(history)
    step_val = step if step is not None else (spec.get("step") if isinstance(spec, dict) else None)
    one = _parse_step(step_val, history.index)
    if pd.isna(one) or one <= pd.Timedelta(0):
        return []
    full_end = history.index[-1] + one
    end = full_end
    if before is not None:
        end = min(full_end, _align_timestamp(before, history.index))
    elif fit_only:
        detected = _detect_fit_end(spec)
        if detected is not None:
            # Never leak past local_fit_end into the held-out evaluate_local check period.
            end = min(full_end, _align_timestamp(detected, history.index))
        else:
            span = full_end - history.index[0]
            default_days = _default_window_days(one, span=span, count=count, spec=spec) if days is None else float(days)
            fallback_len = pd.Timedelta(days=default_days)
            fallback_min = _min_train_delta(fallback_len, span, one, spec=spec)
            tail = max(fallback_len, span * 0.2)
            if full_end - tail > history.index[0] + fallback_min:
                end = full_end - tail
    fit_span = end - history.index[0]
    chosen_days = _default_window_days(one, span=fit_span, count=count, spec=spec) if days is None else float(days)
    if chosen_days <= 0:
        return []
    length = pd.Timedelta(days=chosen_days)
    min_train = _min_train_delta(length, fit_span, one, spec=spec)
    available = end - (history.index[0] + min_train)
    if pd.isna(available) or available <= pd.Timedelta(0):
        return []
    actual_count = min(count, max(1, int(available // length))) if available >= length else 1
    actual_length = min(length, available)
    return [(end - actual_length * (actual_count - i), end - actual_length * (actual_count - i - 1))
            for i in range(actual_count)]


def rolling(
    predictor_class,
    spec,
    history: pd.DataFrame,
    count: int = 3,
    days: float | None = None,
    *,
    before=None,
    fit_only: bool = True,
    future=None,
    stale_future: bool = False,
    stale_roles: tuple[str, ...] = ("action",),
    segment_id=None,
) -> dict:
    spans = windows(history, count, days, spec.get("step"), before=before, fit_only=fit_only, spec=spec)
    results = [
        run(
            predictor_class,
            spec,
            history,
            start,
            end,
            future=future,
            stale_future=stale_future,
            stale_roles=stale_roles,
            segment_id=segment_id,
        )
        for start, end in spans
    ]
    scores = [item["score"] for item in results if item["score"] is not None]
    horizons: dict[str, list[float]] = {}
    for item in results:
        for h, val in (item.get("horizons") or {}).items():
            horizons.setdefault(h, []).append(val)
    return {
        "mean": float(np.mean(scores)) if scores else None,
        "horizons": {h: float(np.mean(vals)) for h, vals in horizons.items()},
        "windows": results,
    }
