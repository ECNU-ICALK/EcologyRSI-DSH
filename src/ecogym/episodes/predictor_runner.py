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

import importlib.util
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

    def append(self, when, values):
        row = [np.nan if item is None else float(item) for item in values]
        self.values[self.size] = row
        self.times[self.size] = _to_ns(when)
        self.size += 1
        self.last_time = when
        self.last_values = row

    def frame(self):
        # Contiguous datetime64[ns] avoids O(N) Python Timestamp conversion on every streaming step.
        index = pd.DatetimeIndex(self.times[: self.size], name="time")
        if self.tz is not None:
            index = index.tz_localize("UTC").tz_convert(self.tz)
        return pd.DataFrame(self.values[: self.size].copy(), index=index, columns=self.columns)


def _forecast_items(raw):
    if isinstance(raw, (list, tuple)):
        return list(raw)
    if isinstance(raw, np.ndarray) and raw.ndim >= 1:
        return list(raw)
    return []


def _run_forecast(predictor, history, spec, *, use_step=False):
    started = time.monotonic()
    try:
        if use_step and history.last_values is not None:
            row_map = dict(zip(history.columns, history.last_values, strict=True))
            result = predictor.forecast_step(pd.Timestamp(history.last_time), row_map)
        else:
            result = predictor.forecast(history.frame())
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
    spec = None
    has_step = False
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
                predictor = module.Predictor(spec)
                has_step = callable(getattr(predictor, "forecast_step", None))
                predictor.fit(history.frame())
                send({"op": "ready", "seconds": round(time.monotonic() - started, 3)})
            except Exception as error:  # every failure is reported to the judge, never raised
                send(failure(error))
                return
        elif op == "step":
            history.append(message["time"], message["values"])
            _run_forecast(predictor, history, spec, use_step=has_step)
        elif op == "row":
            history.append(message["time"], message["values"])
        elif op == "forecast":
            _run_forecast(predictor, history, spec, use_step=has_step)
        elif op == "end":
            return


if __name__ == "__main__":
    main()
