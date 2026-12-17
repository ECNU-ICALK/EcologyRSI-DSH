"""Runs a submitted predictor for the judge; executed inside the program sandbox.

This file is copied next to the submission and run by the agent runtime's
Python (stdlib, numpy and pandas only; it never imports ecogym). It speaks
JSON lines on stdin/stdout:

    -> {"op": "start", "spec": {...}, "columns": [...], "time": [...], "rows": [[...], ...], "stream": N}
    <- {"op": "ready", "seconds": s}                     fit finished
    -> {"op": "step", "time": "...", "values": [...]}    append one observation and forecast (single IPC)
    <- {"op": "forecast", "values": {target: [v_h, ...]}, "seconds": s}
    -> {"op": "row", "time": "...", "values": [...]}     legacy two-message form (still supported)
    -> {"op": "forecast"}
    <- {"op": "forecast", "values": {target: [v_h, ...]}, "seconds": s}
    -> {"op": "end"}

Any failure is answered with {"op": "error", "message": ..., "trace": ...}.
The predictor's own prints go to stderr so they cannot corrupt the protocol.
"""

import contextlib
import copy
import importlib.util
import inspect
import json
import math
import os
import random
import sys
import threading
import time
import traceback
import types

import numpy as np
import pandas as pd

# Detach OS fd 1 from the protocol pipe so native C/Fortran/subprocess writes to stdout go to stderr instead
# of corrupting the JSON IPC stream.
_proto_fd = os.dup(1)
os.dup2(2, 1)
PROTOCOL = os.fdopen(_proto_fd, "w", encoding="utf-8", buffering=1)
sys.stdout = sys.stderr
_RPC_LOCK = threading.Lock()
_RPC_SEQ = 0


def send(message):
    PROTOCOL.write(json.dumps(message, allow_nan=False) + "\n")
    PROTOCOL.flush()


def _rpc_call(method, payload=None):
    """Synchronously issue a causal_stream/3 reverse RPC ``tool_call`` over the judge pipe."""

    global _RPC_SEQ
    with _RPC_LOCK:
        _RPC_SEQ += 1
        call_id = f"c{_RPC_SEQ}"
        send({
            "op": "tool_call",
            "call_id": call_id,
            "method": str(method),
            "payload": {} if payload is None else payload,
        })
        while True:
            raw = sys.stdin.readline()
            if not raw:
                raise RuntimeError("judge closed the protocol pipe while waiting for tool_result")
            msg = json.loads(raw)
            op = msg.get("op")
            if op == "tool_result":
                if msg.get("call_id") is not None and msg.get("call_id") != call_id:
                    raise RuntimeError(
                        f"mismatched tool_result call_id: expected {call_id}, got {msg.get('call_id')}"
                    )
                return msg
            if op == "end":
                raise RuntimeError("judge terminated session during tool_call")
            raise RuntimeError(f"unexpected judge message {op!r} while waiting for tool_result")


def _setup_judge_model_rpc():
    """Install ``_ecogym_judge_rpc`` and preload ``ecogym_models`` when ``ECOGYM_JUDGE_MODEL_RPC=1``."""

    if os.environ.get("ECOGYM_JUDGE_MODEL_RPC") != "1":
        return
    rpc_mod = types.ModuleType("_ecogym_judge_rpc")
    rpc_mod.call = _rpc_call
    rpc_mod.send = send
    rpc_mod.ipc_dir = os.environ.get("ECOGYM_JUDGE_IPC_DIR") or os.path.join(os.getcwd(), "_ecogym_ipc")
    sys.modules["_ecogym_judge_rpc"] = rpc_mod
    shim_path = os.path.join(os.getcwd(), "_ecogym_models_shim.py")
    if os.path.isfile(shim_path):
        loaded = importlib.util.spec_from_file_location("ecogym_models", shim_path)
        if loaded is not None and loaded.loader is not None:
            mod = importlib.util.module_from_spec(loaded)
            sys.modules["ecogym_models"] = mod
            loaded.loader.exec_module(mod)


def failure(error):
    return {"op": "error", "message": f"{type(error).__name__}: {error}"[:2000],
            "trace": traceback.format_exc()[-4000:]}


def number(value):
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _to_ns(when):
    if isinstance(when, str) and "Z" not in when and "+" not in when and "-" not in when.partition("T")[2]:
        try:
            return np.datetime64(when, "ns")
        except ValueError:
            pass
    ts = pd.Timestamp(when)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.asm8


class History:
    """Rows seen so far, as a time-indexed DataFrame backed by preallocated NumPy buffers."""

    def __init__(self, columns, times, rows, capacity):
        self.columns = list(columns)
        total = len(times) + capacity
        self.values = np.full((total, len(self.columns)), np.nan, dtype=float)
        if rows:
            block = np.array([[np.nan if item is None else item for item in row] for row in rows], dtype=float)
            self.values[: len(rows)] = block
        self.times = np.empty(total, dtype="datetime64[ns]")
        self.tz = None
        if times:
            parsed = pd.to_datetime(times)
            if parsed.tz is not None:
                self.tz = parsed.tz
                parsed = parsed.tz_convert("UTC").tz_localize(None)
            self.times[: len(times)] = parsed.to_numpy(dtype="datetime64[ns]")
        self.size = len(times)
        self.last_time = times[-1] if times else None
        self.last_values = None
        self._fit_size = self.size
        self._fit_last_time = self.last_time

    def append(self, when, values):
        row = [np.nan if item is None else float(item) for item in values]
        if self.size >= self.values.shape[0]:
            new_cap = max(self.size + 1, self.values.shape[0] * 2)
            new_vals = np.full((new_cap, len(self.columns)), np.nan, dtype=float)
            new_vals[: self.size] = self.values[: self.size]
            self.values = new_vals
            new_times = np.empty(new_cap, dtype="datetime64[ns]")
            new_times[: self.size] = self.times[: self.size]
            self.times = new_times
        self.values[self.size] = row
        self.times[self.size] = _to_ns(when)
        self.size += 1
        self.last_time = when
        self.last_values = row

    def append_many(self, times_list, rows_list):
        if not times_list:
            return
        k = len(times_list)
        end = self.size + k
        if end > self.values.shape[0]:
            new_cap = max(end, self.values.shape[0] * 2)
            new_vals = np.full((new_cap, len(self.columns)), np.nan, dtype=float)
            new_vals[: self.size] = self.values[: self.size]
            self.values = new_vals
            new_times = np.empty(new_cap, dtype="datetime64[ns]")
            new_times[: self.size] = self.times[: self.size]
            self.times = new_times
        block = np.array(
            [[np.nan if item is None else float(item) for item in row] for row in rows_list],
            dtype=float,
        )
        self.values[self.size : end] = block
        self.times[self.size : end] = [_to_ns(w) for w in times_list]
        self.size = end
        self.last_time = times_list[-1]
        self.last_values = block[-1].tolist()

    def reset_to_fit(self):
        self.size = self._fit_size
        self.last_time = self._fit_last_time
        self.last_values = None

    def frame(self):
        # Contiguous datetime64[ns] avoids O(N) Python Timestamp conversion on every streaming step.
        index = pd.DatetimeIndex(self.times[: self.size], name="time")
        if self.tz is not None:
            index = index.tz_localize("UTC").tz_convert(self.tz)
        return pd.DataFrame(self.values[: self.size].copy(), index=index, columns=self.columns)


def _future_dispatch_mode(fn, base_positional):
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


def _invoke_with_future(fn, mode, base_args, future_val):
    if mode == "kw":
        return fn(*base_args, future=future_val)
    if mode == "pos":
        return fn(*base_args, future_val)
    if mode == "kw_if_present" and future_val is not None:
        return fn(*base_args, future=future_val)
    return fn(*base_args)


def _step_delta(spec, history):
    raw = spec.get("step") if isinstance(spec, dict) else None
    if raw:
        raw_str = str(raw).strip()
        split_at = 0
        while split_at < len(raw_str) and raw_str[split_at].isdigit():
            split_at += 1
        if 0 < split_at < len(raw_str):
            count = int(raw_str[:split_at])
            unit = raw_str[split_at:].strip().lower()
            canon = {
                "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
                "m": "min", "min": "min", "mins": "min", "minute": "min", "minutes": "min",
                "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
                "d": "D", "day": "D", "days": "D",
                "w": "W", "wk": "W", "wks": "W", "week": "W", "weeks": "W",
            }.get(unit)
            if count > 0 and canon is not None:
                return pd.Timedelta(f"{count}{canon}")
        with contextlib.suppress(ValueError):
            delta = pd.Timedelta(raw_str)
            if pd.notna(delta) and delta > pd.Timedelta(0):
                return delta
    if history is not None and history.size >= 2:
        diffs = np.diff(history.times[: history.size])
        pos = diffs[diffs > np.timedelta64(0, "ns")]
        if pos.size > 0:
            return pd.Timedelta(int(np.median(pos.astype(np.int64))), unit="ns")
    return pd.Timedelta(hours=1)


def _load_fit_future(message, future_columns):
    if not future_columns:
        return None
    arr = None
    fname = message.get("fit_future_file")
    if isinstance(fname, str) and fname and "/" not in fname and "\\" not in fname and ".." not in fname:
        path = os.path.join(os.getcwd(), fname)
        if os.path.isfile(path):
            with np.load(path, allow_pickle=False) as loaded:
                arr = np.array(loaded["values"], dtype=float)
            with contextlib.suppress(OSError):
                os.unlink(path)
    elif message.get("fit_future") is not None:
        raw = message["fit_future"]
        if raw:
            arr = np.array(
                [[[np.nan if v is None else float(v) for v in row] for row in slice_2d] for slice_2d in raw],
                dtype=float,
            )
        else:
            horizons = message.get("spec", {}).get("horizons") or [1]
            max_h = max((int(h) for h in horizons), default=1)
            arr = np.empty((0, max_h, len(future_columns)), dtype=float)
    if arr is None:
        return None
    return {col: arr[:, :, idx].copy() for idx, col in enumerate(future_columns)}


def _build_future_frame(when, raw_rows, future_columns, step_delta, tz=None):
    if raw_rows is None or not future_columns:
        return None
    max_h = len(raw_rows)
    if max_h:
        arr = np.array(
            [[np.nan if item is None else float(item) for item in row] for row in raw_rows],
            dtype=float,
        )
    else:
        arr = np.empty((0, len(future_columns)), dtype=float)
    origin_ts = pd.Timestamp(when)
    if tz is not None and origin_ts.tzinfo is None:
        origin_ts = origin_ts.tz_localize(tz)
    index = pd.DatetimeIndex([origin_ts + step_delta * h for h in range(1, max_h + 1)], name="time")
    return pd.DataFrame(arr, index=index, columns=list(future_columns))


def _forecast_items(raw):
    if isinstance(raw, (list, tuple)):
        return list(raw)
    if isinstance(raw, np.ndarray) and raw.ndim >= 1:
        return list(raw)
    return []


def _run_forecast(
    predictor,
    history,
    spec,
    *,
    use_step=False,
    forecast_mode="none",
    future_frame=None,
    step_time=None,
    step_row=None,
    started=None,
):
    started = time.monotonic() if started is None else started
    try:
        if use_step and (step_row is not None or history.last_values is not None):
            row_map = (
                step_row
                if step_row is not None
                else dict(zip(history.columns, history.last_values, strict=True))
            )
            when = step_time if step_time is not None else history.last_time
            result = _invoke_with_future(
                predictor.forecast_step, forecast_mode, (pd.Timestamp(when), row_map), future_frame
            )
        else:
            result = _invoke_with_future(predictor.forecast, forecast_mode, (history.frame(),), future_frame)
        values = {}
        width = len(spec["horizons"])
        for target in spec["targets"]:
            items = _forecast_items(result.get(target)) if isinstance(result, dict) else []
            values[target] = [number(items[i]) if i < len(items) else None for i in range(width)]
        send({"op": "forecast", "values": values, "seconds": round(time.monotonic() - started, 4)})
    except Exception as error:  # every failure is reported to the judge, never raised
        send(failure(error))


def main():
    random.seed(0)
    np.random.seed(0)
    sys.path.insert(0, os.getcwd())
    _setup_judge_model_rpc()
    history = None
    predictor = None
    module = None
    spec = None
    has_step = False
    fit_mode = "none"
    forecast_mode = "none"
    future_columns = []
    step_delta = pd.Timedelta(hours=1)
    last_future = None
    fitted_snapshot = None
    fit_future_cache = None
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        message = json.loads(line)
        op = message.get("op")
        if op == "start":
            started = time.monotonic()
            try:
                spec = message["spec"]
                loaded = importlib.util.spec_from_file_location("predictor", os.path.join(os.getcwd(), "predictor.py"))
                module = importlib.util.module_from_spec(loaded)
                loaded.loader.exec_module(module)
                history = History(message["columns"], message["time"], message["rows"], int(message["stream"]))
                future_columns = list(message.get("future_columns") or spec.get("known_future_columns") or [])
                step_delta = _step_delta(spec, history)
                fit_future = _load_fit_future(message, future_columns)
                predictor = module.Predictor(spec)
                has_step = callable(getattr(predictor, "forecast_step", None))
                fit_mode = _future_dispatch_mode(predictor.fit, 1)
                forecast_mode = (
                    _future_dispatch_mode(predictor.forecast_step, 2)
                    if has_step
                    else _future_dispatch_mode(predictor.forecast, 1)
                )
                _invoke_with_future(predictor.fit, fit_mode, (history.frame(),), fit_future)
                if message.get("keep_fit_snapshot"):
                    try:
                        fitted_snapshot = copy.deepcopy(predictor)
                        fit_future_cache = None
                    except Exception:
                        fitted_snapshot = None
                        fit_future_cache = fit_future
                send({
                    "op": "ready",
                    "seconds": round(time.monotonic() - started, 3),
                    "has_step": bool(has_step),
                    "has_fit_snapshot": fitted_snapshot is not None,
                })
            except Exception as error:  # every failure is reported to the judge, never raised
                send(failure(error))
                return
        elif op == "step":
            history.append(message["time"], message["values"])
            fut_frame = _build_future_frame(
                message["time"], message.get("future"), future_columns, step_delta, tz=history.tz
            )
            last_future = None
            _run_forecast(
                predictor, history, spec, use_step=has_step, forecast_mode=forecast_mode, future_frame=fut_frame
            )
        elif op == "row":
            history.append(message["time"], message["values"])
            last_future = _build_future_frame(
                message["time"], message.get("future"), future_columns, step_delta, tz=history.tz
            )
        elif op == "rows":
            history.append_many(message.get("times") or [], message.get("rows") or [])
            last_future = None
        elif op == "reset":
            started = time.monotonic()
            try:
                random.seed(0)
                np.random.seed(0)
                history.reset_to_fit()
                last_future = None
                if fitted_snapshot is not None:
                    if message.get("final_scenario"):
                        predictor = fitted_snapshot
                        fitted_snapshot = None
                    else:
                        predictor = copy.deepcopy(fitted_snapshot)
                else:
                    predictor = module.Predictor(spec)
                    _invoke_with_future(predictor.fit, fit_mode, (history.frame(),), fit_future_cache)
                send({"op": "reset_ok", "seconds": round(time.monotonic() - started, 4)})
            except Exception as error:
                send(failure(error))
                return
        elif op == "probe_at":
            started = time.monotonic()
            try:
                tmp_pred = copy.deepcopy(predictor)
            except Exception as error:
                send({"op": "deepcopy_failed", "message": f"{type(error).__name__}: {error}"[:500]})
                continue
            fut_frame = _build_future_frame(
                message["time"], message.get("future"), future_columns, step_delta, tz=history.tz
            )
            if has_step:
                row_vals = [np.nan if item is None else float(item) for item in message["values"]]
                row_map = dict(zip(history.columns, row_vals, strict=True))
                _run_forecast(
                    tmp_pred,
                    history,
                    spec,
                    use_step=True,
                    forecast_mode=forecast_mode,
                    future_frame=fut_frame,
                    step_time=message["time"],
                    step_row=row_map,
                    started=started,
                )
            else:
                saved_size = history.size
                saved_time = history.last_time
                saved_vals = history.last_values
                history.append(message["time"], message["values"])
                try:
                    _run_forecast(
                        tmp_pred,
                        history,
                        spec,
                        use_step=False,
                        forecast_mode=forecast_mode,
                        future_frame=fut_frame,
                        started=started,
                    )
                finally:
                    history.size = saved_size
                    history.last_time = saved_time
                    history.last_values = saved_vals
        elif op == "forecast":
            _run_forecast(
                predictor, history, spec, use_step=has_step, forecast_mode=forecast_mode, future_frame=last_future
            )
            last_future = None
        elif op == "end":
            return


if __name__ == "__main__":
    main()
