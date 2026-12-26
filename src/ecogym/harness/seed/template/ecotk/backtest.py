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


def _build_synthetic_smoke_fixture(
    *,
    spec: dict | None = None,
    with_future: bool = True,
    with_sparse_past: bool = True,
    with_segments: bool = False,
    horizons: tuple[int, ...] = (1, 6, 24),
    season_steps: int = 24,
    step: str = "1h",
    n_targets: int = 3,
    n_steps: int = 168,
    seed: int = 0,
) -> tuple[dict, pd.DataFrame, dict | None, np.ndarray | None, pd.Timestamp, pd.Timestamp]:
    """Build a lightweight schema-matching synthetic fixture for local predictor self-checks."""

    rng = np.random.default_rng(int(seed))
    eff_step = str((spec or {}).get("step") or step or "1h")
    delta = _parse_step(eff_step)
    if pd.isna(delta) or delta <= pd.Timedelta(0):
        delta = pd.Timedelta(hours=1)
    eff_horizons = [int(h) for h in ((spec or {}).get("horizons") or horizons)]
    max_h = max(eff_horizons, default=1)
    eff_season = max(1, int((spec or {}).get("season_steps") or season_steps))
    eff_hist = max(1, int((spec or {}).get("history_steps") or min(eff_season, 24)))
    eff_targets = list((spec or {}).get("targets") or [f"y{i}" for i in range(max(1, int(n_targets)))])
    min_rows = max(int(n_steps), eff_season * 4 + max_h * 3 + eff_hist + 24)
    index = pd.date_range("2025-01-01", periods=min_rows, freq=delta, name="time")
    t_grid = np.arange(min_rows, dtype=np.float64)
    period = float(eff_season if eff_season > 1 else 7)
    phase = 2.0 * np.pi * t_grid / period

    env_0 = 12.0 + 4.0 * np.sin(phase) + 0.5 * rng.normal(size=min_rows)
    state_0 = 50.0 + 8.0 * np.cos(phase) + 0.6 * rng.normal(size=min_rows)
    act_0 = 20.0 + 2.5 * np.sin(phase - 0.5) + rng.choice([0.0, 0.0, 0.0, 2.0, -2.0], size=min_rows)
    act_sparse_true = 18.0 + 1.5 * np.cos(phase) + rng.choice([0.0, 0.0, 1.5, -1.5], size=min_rows)
    act_sparse_past = act_sparse_true.copy()
    if with_sparse_past:
        drop_mask = rng.random(min_rows) < 0.65
        act_sparse_past[drop_mask] = np.nan

    fcst_0_true = env_0 + 0.3 * rng.normal(size=min_rows)
    fut_cols = (
        list((spec or {}).get("known_future_columns") or ())
        if isinstance(spec, dict) and (spec or {}).get("known_future_columns")
        else (["act_0", "act_sparse", "fcst_0"] if with_future else [])
    )
    custom_spec = isinstance(spec, dict)
    spec_role_map: dict[str, str] = {}
    if custom_spec:
        spec_role_map.update(_future_role_map(spec))
        for col_entry in spec.get("columns") or ():
            if isinstance(col_entry, dict) and col_entry.get("name"):
                spec_role_map.setdefault(str(col_entry["name"]), str(col_entry.get("role") or "").strip().lower())
    custom_action_cols = (
        [c for c in fut_cols if spec_role_map.get(c) == "action"]
        if custom_spec and with_future
        else []
    )
    if custom_spec and with_future and fut_cols and not custom_action_cols:
        custom_action_cols = list(fut_cols)

    data: dict[str, np.ndarray] = {
        "state_0": state_0,
        "env_0": env_0,
    }
    if with_future and not custom_spec:
        data["act_0"] = act_0
        data["act_sparse"] = act_sparse_past

    custom_fut_true: dict[str, np.ndarray] = {}
    primary_driver = act_0 - 20.0
    secondary_driver = act_sparse_true - 18.0
    if custom_spec and with_future and fut_cols:
        for idx_a, acol in enumerate(custom_action_cols):
            if idx_a == 0:
                a_true = act_0.copy()
                if len(custom_action_cols) == 1 and with_sparse_past:
                    a_past = a_true.copy()
                    a_past[rng.random(min_rows) < 0.65] = np.nan
                    data[acol] = a_past
                else:
                    data[acol] = a_true.copy()
                custom_fut_true[acol] = a_true
                primary_driver = a_true - float(np.mean(a_true))
            elif idx_a == 1:
                a_true = act_sparse_true.copy()
                a_past = a_true.copy()
                if with_sparse_past:
                    a_past[rng.random(min_rows) < 0.65] = np.nan
                data[acol] = a_past
                custom_fut_true[acol] = a_true
                secondary_driver = a_true - float(np.mean(a_true))
            else:
                a_true = (
                    15.0
                    + 2.0 * np.sin(phase + 0.4 * idx_a)
                    + rng.choice([0.0, 0.0, 1.5, -1.5], size=min_rows)
                )
                data[acol] = a_true.copy()
                custom_fut_true[acol] = a_true
        for fcol in fut_cols:
            if fcol in custom_fut_true:
                continue
            f_true = env_0 + 0.3 * rng.normal(size=min_rows)
            custom_fut_true[fcol] = f_true
            if fcol not in data:
                data[fcol] = f_true.copy()
        if len(custom_action_cols) == 1:
            secondary_driver = np.zeros(min_rows, dtype=np.float64)

    for ti, tname in enumerate(eff_targets):
        base_wave = (15.0 + 3.0 * ti) + (2.0 + 0.4 * ti) * np.sin(phase + 0.3 * ti)
        y_vals = (
            base_wave
            + 0.45 * primary_driver
            + 0.35 * secondary_driver
            + 0.25 * (env_0 - 12.0)
            + 0.25 * rng.normal(size=min_rows)
        )
        data[tname] = y_vals

    # Include any extra columns declared in a custom spec so predictors referencing them never KeyError.
    if custom_spec:
        for col_entry in spec.get("columns") or ():
            cname = str(col_entry.get("name") or "") if isinstance(col_entry, dict) else ""
            if cname and cname not in data:
                data[cname] = rng.normal(0.0, 1.0, size=min_rows)

    history = pd.DataFrame(data, index=index)
    seg_id: np.ndarray | None = None
    if with_segments:
        seg_id = np.zeros(min_rows, dtype=np.int64)
        mid = min_rows // 2
        barrier_end = min(min_rows, mid + max(2, min(4, max_h)))
        seg_id[mid:barrier_end] = -1
        seg_id[barrier_end:] = 1
        history.iloc[mid:barrier_end] = np.nan
        history.attrs["segment_id"] = seg_id.copy()

    fut_obj: dict | None = None
    if with_future and fut_cols:
        f_vals = np.full((min_rows, max_h, len(fut_cols)), np.nan, dtype=np.float64)
        src_map = {
            "act_0": act_0,
            "act_sparse": act_sparse_true,
            "fcst_0": fcst_0_true,
            **custom_fut_true,
        }
        for c_idx, col in enumerate(fut_cols):
            arr_c = src_map.get(col)
            if arr_c is None:
                arr_c = history[col].to_numpy(dtype=np.float64) if col in history.columns else rng.normal(size=min_rows)
            for pos in range(min_rows):
                for h_step in range(1, max_h + 1):
                    tgt = pos + h_step
                    if tgt < min_rows and _same_segment(seg_id, pos, tgt):
                        f_vals[pos, h_step - 1, c_idx] = arr_c[tgt]
        fut_obj = {
            "time": index,
            "columns": fut_cols,
            "horizons": np.arange(1, max_h + 1, dtype=np.int64),
            "values": f_vals,
        }

    if isinstance(spec, dict):
        eff_spec = dict(spec)
        eff_spec.setdefault("targets", eff_targets)
        eff_spec.setdefault("horizons", eff_horizons)
        eff_spec.setdefault("step", eff_step)
        eff_spec.setdefault("season_steps", eff_season)
        eff_spec.setdefault("history_steps", eff_hist)
        eff_spec.setdefault("embargo", 0)
        eff_spec.setdefault(
            "baselines",
            {
                f"{t}@{h}": ("seasonal" if (eff_season > 1 and 1 < h <= eff_season) else "persistence")
                for t in eff_targets
                for h in eff_horizons
            },
        )
    else:
        columns_meta = [
            *({"name": t, "role": "target"} for t in eff_targets),
            {"name": "state_0", "role": "state"},
            {"name": "env_0", "role": "environment"},
        ]
        kf_specs = []
        if with_future:
            columns_meta.extend([
                {"name": "act_0", "role": "action"},
                {"name": "act_sparse", "role": "action"},
            ])
            kf_specs = [
                {"name": "act_0", "role": "action"},
                {"name": "act_sparse", "role": "action"},
                {"name": "fcst_0", "role": "weather_forecast"},
            ]
        eff_spec = {
            "targets": eff_targets,
            "horizons": eff_horizons,
            "step": eff_step,
            "season_steps": eff_season,
            "history_steps": eff_hist,
            "embargo": 0,
            "baselines": {
                f"{t}@{h}": ("seasonal" if (eff_season > 1 and 1 < h <= eff_season) else "persistence")
                for t in eff_targets
                for h in eff_horizons
            },
            "bounds": {t: [-100.0, 200.0] for t in eff_targets},
            "target_weights": {t: 1.0 / len(eff_targets) for t in eff_targets},
            "columns": columns_meta,
            "known_future_columns": fut_cols,
            "known_future_specs": kf_specs,
        }

    eval_len = max(max_h + 12, min_rows // 4)
    start_pos = max(eff_hist + eff_season, min_rows - eval_len)
    start_ts = index[start_pos]
    end_ts = index[-1] + delta
    return eff_spec, history, fut_obj, seg_id, start_ts, end_ts


def synthetic_smoke(
    predictor_class,
    *,
    spec: dict | None = None,
    with_future: bool = True,
    with_sparse_past: bool = True,
    with_segments: bool = False,
    horizons: tuple[int, ...] = (1, 6, 24),
    season_steps: int = 24,
    step: str = "1h",
    n_targets: int = 3,
    n_steps: int = 168,
    seed: int = 0,
) -> dict:
    """Fast (<0.2s) schema-matching local smoke test for a ``Predictor`` before screening.

    Exercises ``fit(history, future=dict[str, ndarray(N, max_h)])`` and streaming
    ``forecast(history, future=DataFrame(max_h, C_fut))`` with realistic seasonal baselines,
    stage-end ``NaN`` future masks, and (optionally) sparse-past controls where ``past(t)`` is ``NaN``
    while ``future(t+h)`` is finite. Surfaces exceptions, silent zero-delta fallbacks, and
    counterfactual responsiveness without touching any real dataset.
    """

    import time as _time

    t0 = _time.monotonic()
    eff_spec, history, fut_obj, seg_id, start_ts, end_ts = _build_synthetic_smoke_fixture(
        spec=spec,
        with_future=with_future,
        with_sparse_past=with_sparse_past,
        with_segments=with_segments,
        horizons=horizons,
        season_steps=season_steps,
        step=step,
        n_targets=n_targets,
        n_steps=n_steps,
        seed=seed,
    )
    warnings: list[str] = []
    try:
        report = run(
            predictor_class,
            eff_spec,
            history,
            start_ts,
            end_ts,
            future=fut_obj,
            segment_id=seg_id,
        )
    except Exception as exc:
        return {
            "ok": False,
            "score": None,
            "coverage": 0.0,
            "horizons": {},
            "cells": {},
            "silent_zero_delta": False,
            "future_action_responsive": False,
            "sparse_past_responsive": False,
            "action_delta_max": 0.0,
            "sparse_past_delta_max": 0.0,
            "elapsed_seconds": round(_time.monotonic() - t0, 4),
            "error": f"{type(exc).__name__}: {exc}",
            "warnings": warnings,
        }

    cells = report.get("cells") or {}
    valid_cells = [c for c in cells.values() if isinstance(c, dict)]
    covs = [float(c.get("coverage", 0.0)) for c in valid_cells]
    min_cov = min(covs) if covs else 0.0
    skills = [float(c["skill"]) for c in valid_cells if c.get("skill") is not None and math.isfinite(float(c["skill"]))]
    silent_zero = bool(skills) and all(abs(s) <= 1e-9 for s in skills)
    if silent_zero:
        warnings.append(
            "silent_zero_delta: all cell skills are 0.0 (predictions identical to naive baseline; "
            "check for swallowed exceptions or inactive residual branch)."
        )

    action_delta_max = 0.0
    sparse_delta_max = 0.0
    if with_future and fut_obj is not None and min_cov > 0.0:
        try:
            import copy as _copy

            fit_mask = history.index < start_ts
            fit_idx = np.flatnonzero(fit_mask)
            fit_hist = history[fit_mask].copy()
            if seg_id is not None:
                fit_hist.attrs["segment_id"] = seg_id[fit_idx].copy()
            fcols = list(fut_obj["columns"])
            fvals = np.asarray(fut_obj["values"], dtype=np.float64)
            step_td = _parse_step(eff_spec.get("step"), history.index)
            if pd.isna(step_td) or step_td <= pd.Timedelta(0):
                step_td = pd.Timedelta(hours=1)
            max_h_f = int(fvals.shape[1])
            # Causally mask fit_fut entries reaching >= start_ts or crossing segments (zero eval leakage into fit()).
            fit_tensor = fvals[fit_idx].copy()
            for fi_idx, pos in enumerate(fit_idx):
                pos_int = int(pos)
                ts_f = history.index[pos_int]
                for h_step in range(1, max_h_f + 1):
                    tgt_pos = pos_int + h_step
                    if (
                        ts_f + step_td * h_step >= start_ts
                        or tgt_pos >= len(history)
                        or (seg_id is not None and not _same_segment(seg_id, pos_int, tgt_pos))
                    ):
                        fit_tensor[fi_idx, h_step - 1, :] = np.nan
            fit_fut = {col: fit_tensor[:, :, ci].copy() for ci, col in enumerate(fcols)}

            pred_probe = predictor_class(eff_spec)
            fit_mode = _future_dispatch_mode(pred_probe.fit, 1)
            if seg_id is not None and fit_idx.size:
                with contextlib.suppress(AttributeError, TypeError):
                    pred_probe.current_segment_id = int(seg_id[int(fit_idx[-1])])
            _invoke_with_future(pred_probe.fit, fit_mode, (fit_hist,), fit_fut)
            has_step = callable(getattr(pred_probe, "forecast_step", None))
            f_mode = (
                _future_dispatch_mode(pred_probe.forecast_step, 2)
                if has_step
                else _future_dispatch_mode(pred_probe.forecast, 1)
            )

            role_map_p = _future_role_map(eff_spec)
            for col_entry in eff_spec.get("columns") or ():
                if isinstance(col_entry, dict) and col_entry.get("name"):
                    role_map_p.setdefault(str(col_entry["name"]), str(col_entry.get("role") or "").strip().lower())
            action_fut_cols = [c for c in fcols if role_map_p.get(c) == "action"]
            probe_fut_cols = action_fut_cols if action_fut_cols else list(fcols)

            eval_positions = np.flatnonzero(history.index >= start_ts)
            valid_eval_positions = [
                int(p)
                for p in eval_positions
                if p < len(history) - max(eff_spec["horizons"], default=1)
                and (seg_id is None or int(seg_id[int(p)]) >= 0)
            ]
            probe_pos = (
                valid_eval_positions[0]
                if valid_eval_positions
                else (int(eval_positions[0]) if eval_positions.size else (len(history) - 1))
            )
            sparse_probe_cols = [
                c for c in probe_fut_cols if c in history.columns
            ]
            if "act_sparse" in sparse_probe_cols:
                sparse_probe_cols.remove("act_sparse")
                sparse_probe_cols.insert(0, "act_sparse")
            for sp_col in sparse_probe_cols:
                sp_ci = fcols.index(sp_col)
                nan_eval = [
                    p
                    for p in valid_eval_positions
                    if not np.isfinite(history[sp_col].iloc[p])
                    and bool(np.any(np.isfinite(fvals[p, :, sp_ci])))
                ]
                if nan_eval:
                    probe_pos = nan_eval[0]
                    break

            def _make_step_fut_df(pos_i: int) -> pd.DataFrame:
                ts_i = history.index[pos_i]
                step_vals = fvals[pos_i].copy()
                for h_step in range(1, max_h_f + 1):
                    if (
                        ts_i + step_td * h_step >= end_ts
                        or pos_i + h_step >= len(history)
                        or (seg_id is not None and not _same_segment(seg_id, pos_i, pos_i + h_step))
                    ):
                        step_vals[h_step - 1, :] = np.nan
                f_idx_i = pd.DatetimeIndex([ts_i + step_td * k for k in range(1, max_h_f + 1)], name="time")
                return pd.DataFrame(step_vals, index=f_idx_i, columns=fcols)

            if has_step:
                for prev_p in eval_positions:
                    prev_int = int(prev_p)
                    if prev_int >= probe_pos:
                        break
                    if seg_id is not None:
                        with contextlib.suppress(AttributeError, TypeError):
                            pred_probe.current_segment_id = int(seg_id[prev_int])
                    _invoke_with_future(
                        pred_probe.forecast_step,
                        f_mode,
                        (history.index[prev_int], history.iloc[prev_int].to_dict()),
                        _make_step_fut_df(prev_int),
                    )
                if seg_id is not None:
                    with contextlib.suppress(AttributeError, TypeError):
                        pred_probe.current_segment_id = int(seg_id[probe_pos])

                def _invoke_probe_at(fut_df_arg: pd.DataFrame):
                    try:
                        clone = _copy.deepcopy(pred_probe)
                    except Exception:
                        clone = pred_probe
                    return _invoke_with_future(
                        clone.forecast_step,
                        f_mode,
                        (history.index[probe_pos], history.iloc[probe_pos].to_dict()),
                        fut_df_arg,
                    )
            else:
                prefix = history.iloc[: probe_pos + 1].copy()
                if seg_id is not None:
                    prefix.attrs["segment_id"] = seg_id[: probe_pos + 1].copy()

                def _invoke_probe_at(fut_df_arg: pd.DataFrame):
                    return _invoke_with_future(pred_probe.forecast, f_mode, (prefix,), fut_df_arg)

            base_fut_df = _make_step_fut_df(probe_pos)
            base_out = _invoke_probe_at(base_fut_df)

            def _max_output_diff(out_a, out_b) -> float:
                if not isinstance(out_a, dict) or not isinstance(out_b, dict):
                    return 0.0
                best = 0.0
                for tname in eff_spec["targets"]:
                    va = _forecast_items(out_a.get(tname))
                    vb = _forecast_items(out_b.get(tname))
                    for a_i, b_i in zip(va, vb, strict=False):
                        fa = _finite_number(a_i)
                        fb = _finite_number(b_i)
                        if fa is not None and fb is not None:
                            best = max(best, abs(fa - fb))
                return best

            for col in probe_fut_cols:
                if col not in base_fut_df.columns:
                    continue
                pert_df = base_fut_df.copy()
                pert_df[col] = pert_df[col] + 3.0
                pert_out = _invoke_probe_at(pert_df)
                diff_val = _max_output_diff(base_out, pert_out)
                action_delta_max = max(action_delta_max, diff_val)
                is_sparse_origin = (
                    col in history.columns and not np.isfinite(history[col].iloc[probe_pos])
                )
                if is_sparse_origin or col == "act_sparse":
                    sparse_delta_max = max(sparse_delta_max, diff_val)
        except Exception as exc:
            warnings.append(f"counterfactual_probe_error: {type(exc).__name__}: {exc}")

    return {
        "ok": bool(min_cov >= 0.999 and report.get("score") is not None),
        "score": report.get("score"),
        "coverage": round(min_cov, 4),
        "horizons": dict(report.get("horizons") or {}),
        "cells": cells,
        "silent_zero_delta": silent_zero,
        "future_action_responsive": bool(action_delta_max > 1e-9),
        "sparse_past_responsive": bool(sparse_delta_max > 1e-9),
        "action_delta_max": round(action_delta_max, 6),
        "sparse_past_delta_max": round(sparse_delta_max, 6),
        "elapsed_seconds": round(_time.monotonic() - t0, 4),
        "error": None if min_cov >= 0.999 else f"incomplete coverage ({min_cov:.2%})",
        "warnings": warnings,
    }
