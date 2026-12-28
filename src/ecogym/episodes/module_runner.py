"""Sandboxed execution for Mode A harness capability modules, contract tests, and invariance probes.

All untrusted harness code runs inside ``confine_program()`` (zero network, isolated temporary
directory, single-threaded BLAS/OpenMP, deterministic seeds, bounded wall timeout, process-group
``SIGKILL`` cleanup, detached fd-1 JSON protocol so stray prints go to stderr).
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..harness.modules import (
    RUNTIME_MODULES_PACKAGE,
    ModuleSpec,
    copy_module_python_tree,
    load_modules,
    load_modules_from_dir,
    materialize_modules_from_dir,
    materialize_modules_package,
)
from ..kernel.canonical import jsonable
from ..kernel.fs import CopyError, copy_regular_tree
from .sandbox import Runtime, SandboxUnavailable, confine_program, scratch_root, thread_limits

MAX_MODULE_OUTPUT_BYTES = 65_536
MAX_AUDIT_WARNINGS_PER_MODULE = 8
MAX_AUDIT_WARNING_CHARS = 300
MAX_STAGED_DATA_FILES = 64
MAX_STAGED_DATA_BYTES = 40_000_000
INVARIANCE_ATOL = 1e-7
_INVARIANCE_MAX_TARGETS = 16
_INVARIANCE_MAX_ACTIONS = 12
_INVARIANCE_MAX_EXOG = 16
_INVARIANCE_MAX_HORIZONS = 3
_INVARIANCE_MAX_HORIZON_STEPS = 240

_CONTRACT_TEST_RUNNER = r"""
import importlib
import importlib.machinery
import importlib.util
import inspect
import os
import random
import runpy
import sys
import unittest

test_path, mod_dir, stage_dir, mod_id = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.path[:0] = [stage_dir, mod_dir]
random.seed(0)
try:
    import numpy as np
    np.random.seed(0)
except Exception:
    pass

pkg_name = f"harness_modules.{mod_id}"
local_stems = {
    os.path.splitext(fn)[0]
    for fn in os.listdir(mod_dir)
    if fn.endswith(".py") and fn not in ("__init__.py", "contract_test.py") and not fn.startswith(".")
}


class _AliasLoader:
    def __init__(self, target_name):
        self._target_name = target_name

    def create_module(self, spec):
        return importlib.import_module(self._target_name)

    def exec_module(self, module):
        pass


class _LocalPkgAliasFinder:
    def find_spec(self, fullname, path=None, target=None):
        if path is None and "." not in fullname and fullname in local_stems:
            real_name = f"{pkg_name}.{fullname}"
            if importlib.util.find_spec(real_name) is not None:
                return importlib.machinery.ModuleSpec(fullname, _AliasLoader(real_name))
        return None


importlib.import_module(pkg_name)
sys.meta_path.insert(0, _LocalPkgAliasFinder())

ran_exit = False
ns = {}
try:
    ns = runpy.run_module(f"{pkg_name}.contract_test", run_name="__main__")
except SystemExit as exc:
    ran_exit = True
    code = exc.code
    if code not in (None, 0):
        raise

if not ran_exit:
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for obj in list(ns.values()):
        if isinstance(obj, type) and issubclass(obj, unittest.TestCase) and obj is not unittest.TestCase:
            if getattr(obj, "__module__", "") == "__main__":
                suite.addTests(loader.loadTestsFromTestCase(obj))
    if suite.countTestCases() > 0:
        res = unittest.TextTestRunner(stream=sys.stderr, verbosity=0).run(suite)
        if not res.wasSuccessful():
            sys.exit(1)
    else:
        for name, obj in sorted(ns.items()):
            if name.startswith("test_") and callable(obj):
                sig = inspect.signature(obj)
                req = [
                    p for p in sig.parameters.values()
                    if p.default is inspect.Parameter.empty
                    and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]
                if not req:
                    obj()
"""

_MODULE_EXEC_RUNNER = r"""
import importlib
import inspect
import json
import math
import os
import random
import sys
import traceback

proto_fd = os.dup(1)
os.dup2(2, 1)
proto = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
sys.stdout = sys.stderr

mod_dir, stage_dir = sys.argv[1], sys.argv[2]
sys.path[:0] = [stage_dir, mod_dir]
random.seed(0)
try:
    import numpy as np
    np.random.seed(0)
except Exception:
    np = None


def _clean(value):
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if np is not None:
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            f = float(value)
            return f if math.isfinite(f) else None
        if isinstance(value, np.ndarray):
            return _clean(value.tolist())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return str(value)


def _send(obj):
    proto.write(json.dumps(_clean(obj), ensure_ascii=False, allow_nan=False) + "\n")
    proto.flush()


try:
    payload = json.load(sys.stdin)
    ep = str(payload.get("entrypoint") or "impl:run")
    mod_id = str(payload.get("module_id") or "").strip()
    mod_stem, fn_name = ep.split(":", 1)
    pkg_mod_name = f"harness_modules.{mod_id}.{mod_stem}" if mod_id else mod_stem
    mod = importlib.import_module(pkg_mod_name)
    fn = getattr(mod, fn_name, None)
    if not callable(fn):
        raise RuntimeError(f"entrypoint {ep!r} is not callable")
    args = payload.get("args")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise TypeError("args must be a JSON object")
    data_dir = payload.get("data_dir")
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    named = {
        p.name
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    pos_params = [
        p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    call_kw = dict(args)
    if data_dir is not None and "data_dir" in named and "data_dir" not in call_kw:
        call_kw["data_dir"] = data_dir
    all_pos_default = (not pos_params) or all(p.default is not inspect.Parameter.empty for p in pos_params)
    if has_var_kw or (set(call_kw.keys()).issubset(named) and (call_kw or all_pos_default)):
        result = fn(**call_kw)
    elif len(pos_params) == 1:
        result = fn(args)
    elif len(pos_params) == 2 and pos_params[1].name == "data_dir":
        result = fn(args, data_dir)
    else:
        result = fn(**call_kw)
    _send({"ok": True, "result": result})
except Exception as exc:
    _send({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:1000], "trace": traceback.format_exc()[-2000:]})
"""

_AUDIT_RULE_RUNNER = r"""
import importlib
import inspect
import json
import os
import random
import sys

proto_fd = os.dup(1)
os.dup2(2, 1)
proto = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
sys.stdout = sys.stderr

mod_dir, stage_dir = sys.argv[1], sys.argv[2]
sys.path[:0] = [stage_dir, mod_dir]
random.seed(0)

try:
    payload = json.load(sys.stdin)
    ep = str(payload.get("entrypoint") or "impl:run")
    mod_id = str(payload.get("module_id") or "").strip()
    mod_stem, fn_name = ep.split(":", 1)
    pkg_mod_name = f"harness_modules.{mod_id}.{mod_stem}" if mod_id else mod_stem
    mod = importlib.import_module(pkg_mod_name)
    fn = getattr(mod, fn_name, None)
    if not callable(fn):
        raise RuntimeError(f"audit_rule entrypoint {ep!r} is not callable")
    summary = payload.get("summary") or {}
    selection = payload.get("selection") or {}
    files = payload.get("files")
    if files is None:
        files = []
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    kw_names = {
        p.name
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    if has_var_kw or {"summary", "selection", "files"}.issubset(kw_names):
        out = fn(summary=summary, selection=selection, files=files)
    else:
        out = fn(summary, selection, files)
    if out is None:
        out = []
    if not isinstance(out, (list, tuple)):
        raise TypeError("audit_rule module must return a list of warning strings")
    cleaned = [str(x).strip()[:300] for x in out[:8] if str(x).strip()]
    proto.write(json.dumps({"ok": True, "warnings": cleaned}, ensure_ascii=False) + "\n")
    proto.flush()
except Exception as exc:
    proto.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:600]}, ensure_ascii=False) + "\n")
    proto.flush()
"""

_INVARIANCE_PROBE_RUNNER = r"""
import importlib.util
import inspect
import json
import math
import os
import random
import sys
import traceback

import numpy as np
import pandas as pd

proto_fd = os.dup(1)
os.dup2(2, 1)
proto = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
sys.stdout = sys.stderr

stage_dir = sys.argv[1]
sys.path.insert(0, stage_dir)


def _send(obj):
    proto.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
    proto.flush()


def _is_mode_b_missing_error(exc):
    msg = f"{type(exc).__name__}: {exc}".lower()
    if isinstance(exc, (ImportError, ModuleNotFoundError)) and "ecogym_models" in msg:
        return True
    if "ecogym_models" in msg and ("broker" in msg or "rpc" in msg or "not available" in msg or "no module" in msg):
        return True
    if "ecogym_model_broker" in msg:
        return True
    return False


def _future_dispatch_mode(fn, base_positional):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return "none"
    params = list(sig.parameters.values())
    for param in params:
        if param.name == "future":
            return "pos" if param.kind == inspect.Parameter.POSITIONAL_ONLY else "kw"
    pos_params = [
        p for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(pos_params) > base_positional or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return "pos"
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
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


def _parse_step_timedelta(step_str):
    raw = str(step_str or "1h").strip()
    if raw.lower().endswith("w") and raw[:-1].isdigit():
        return pd.Timedelta(days=7 * int(raw[:-1]))
    try:
        td = pd.Timedelta(raw)
        if td > pd.Timedelta(0):
            return td
    except Exception:
        pass
    return pd.Timedelta(hours=1)


def _build_synthetic_arrays():
    rng = np.random.default_rng(12345)
    n_total = 56
    t = np.arange(n_total, dtype=np.float64)
    phase = 2.0 * np.pi * (t % 24.0) / 24.0
    x0 = 10.0 + 2.5 * np.sin(phase) + rng.normal(0.0, 0.3, size=n_total)
    x1 = 5.0 + 1.2 * np.cos(phase - 0.5) + rng.normal(0.0, 0.2, size=n_total)
    u0 = 1.5 + 0.8 * np.sin(phase + 0.3) + rng.normal(0.0, 0.25, size=n_total)
    y0 = 20.0 + 3.0 * np.sin(phase - 0.2) + 1.4 * u0 + 0.5 * x0 + rng.normal(0.0, 0.15, size=n_total)
    y1 = -2.0 + 1.8 * np.cos(phase) - 0.6 * u0 + 0.4 * x1 + 0.2 * y0 + rng.normal(0.0, 0.15, size=n_total)
    times = pd.date_range("2025-01-01", periods=n_total, freq="1h")
    return times, np.column_stack([y0, y1, x0, x1, u0])


def _run_world(module, times, mat, names, task_id):
    t0, t1, x0, x1, u0 = names
    targets = [t0, t1]
    horizons = [1, 3]
    max_h = max(horizons)
    fit_len = 48
    origins = [48, 50]

    spec = {
        "task": task_id,
        "title": f"synthetic invariance {task_id}",
        "targets": list(targets),
        "horizons": list(horizons),
        "step": "1h",
        "season_steps": 24,
        "history_steps": 24,
        "baselines": {
            f"{t0}@1": "persistence",
            f"{t0}@3": "seasonal",
            f"{t1}@1": "persistence",
            f"{t1}@3": "persistence",
        },
        "bounds": {t0: [None, None], t1: [None, None]},
        "columns": [
            {"name": t0, "role": "target", "unit": "u", "label": "t0", "target": True},
            {"name": t1, "role": "target", "unit": "u", "label": "t1", "target": True},
            {"name": x0, "role": "environment", "unit": "u", "label": "x0", "target": False},
            {"name": x1, "role": "state", "unit": "u", "label": "x1", "target": False},
            {"name": u0, "role": "action", "unit": "u", "label": "u0", "target": False},
        ],
        "known_future_columns": [u0],
        "known_future_specs": [
            {"name": u0, "role": "action", "unit": "u", "label": "u0", "vintage": False},
        ],
        "future_pairings": {u0: u0},
    }

    fit_df = pd.DataFrame(mat[:fit_len].copy(), index=times[:fit_len], columns=list(names))
    fit_fut_arr = np.full((fit_len, max_h), np.nan, dtype=np.float64)
    u_col = mat[:, 4]
    for i in range(fit_len):
        for h in range(1, max_h + 1):
            if i + h < fit_len:
                fit_fut_arr[i, h - 1] = u_col[i + h]
    fit_future = {u0: fit_fut_arr}

    random.seed(0)
    np.random.seed(0)
    predictor = module.Predictor(spec)
    has_step = callable(getattr(predictor, "forecast_step", None))
    fit_mode = _future_dispatch_mode(predictor.fit, 1)
    forecast_mode = (
        _future_dispatch_mode(predictor.forecast_step, 2)
        if has_step
        else _future_dispatch_mode(predictor.forecast, 1)
    )
    _invoke_with_future(predictor.fit, fit_mode, (fit_df,), fit_future)

    preds = np.full((len(origins), len(targets), len(horizons)), np.nan, dtype=np.float64)
    origin_map = {pos: idx for idx, pos in enumerate(origins)}
    for pos in range(fit_len, max(origins) + 1):
        fut_vals = np.array([[u_col[pos + h]] for h in range(1, max_h + 1)], dtype=np.float64)
        fut_idx = pd.DatetimeIndex([times[pos] + pd.Timedelta(hours=h) for h in range(1, max_h + 1)], name="time")
        fut_df = pd.DataFrame(fut_vals, index=fut_idx, columns=[u0])
        if has_step:
            row_map = dict(zip(names, mat[pos].tolist(), strict=True))
            raw = _invoke_with_future(predictor.forecast_step, forecast_mode, (times[pos], row_map), fut_df)
        else:
            hist_df = pd.DataFrame(mat[: pos + 1].copy(), index=times[: pos + 1], columns=list(names))
            raw = _invoke_with_future(predictor.forecast, forecast_mode, (hist_df,), fut_df)
        if pos in origin_map:
            oi = origin_map[pos]
            if not isinstance(raw, dict):
                raise TypeError(f"forecast must return dict, got {type(raw).__name__}")
            for ti, tname in enumerate(targets):
                vals = raw.get(tname)
                if vals is None or len(vals) < len(horizons):
                    raise ValueError(f"missing forecast for target {tname!r}")
                for hi in range(len(horizons)):
                    preds[oi, ti, hi] = float(vals[hi])
    return preds


def _fit_bounds(arr, bound):
    if not isinstance(bound, (list, tuple)) or len(bound) < 2:
        return arr
    lo, hi = bound[0], bound[1]
    out = arr.copy()
    if lo is not None and hi is not None and float(hi) > float(lo):
        span = float(hi) - float(lo)
        mn = float(np.min(out))
        mx = float(np.max(out))
        norm = (out - mn) / max(mx - mn, 1e-6)
        return float(lo) + (0.15 + 0.70 * norm) * span
    if lo is not None:
        mn = float(np.min(out))
        if mn < float(lo) + 0.5:
            out = out - mn + float(lo) + 1.0
    if hi is not None:
        mx = float(np.max(out))
        if mx > float(hi) - 0.5:
            out = out - mx + float(hi) - 1.0
    return out


def _build_reference_twin_data(ref):
    hist_cols = list(ref["history_columns"])
    fut_cols = list(ref["future_columns"])
    pairings = dict(ref.get("future_pairings") or {})
    horizons = [int(h) for h in ref["horizons"]]
    max_h = max(horizons)
    season_steps = max(1, int(ref.get("season_steps") or 24))
    step_str = str(ref.get("step") or "1h")
    step_td = _parse_step_timedelta(step_str)
    fit_len = max(48, min(96, 2 * min(season_steps, 48)), max_h + 24)
    origins = [fit_len, fit_len + 2]
    n_total = max(origins) + max_h + 2

    rng = np.random.default_rng(12345)
    t = np.arange(n_total, dtype=np.float64)
    period = float(max(4, min(season_steps, 48)))
    phase = 2.0 * np.pi * (t % period) / period

    n_hist = len(hist_cols)
    hist_mat = np.zeros((n_total, n_hist), dtype=np.float64)
    hist_idx_by_name = {c["name"]: i for i, c in enumerate(hist_cols)}

    target_indices = []
    action_indices = []
    exog_indices = []
    for i, col in enumerate(hist_cols):
        if col.get("target"):
            target_indices.append(i)
        elif col.get("role") == "action":
            action_indices.append(i)
        else:
            exog_indices.append(i)

    for rank, idx in enumerate(action_indices):
        hist_mat[:, idx] = (
            1.5
            + 0.4 * (rank % 3)
            + (0.7 + 0.15 * (rank % 4)) * np.sin(phase + 0.35 * (rank + 1))
            + rng.normal(0.0, 0.22, size=n_total)
        )
    for rank, idx in enumerate(exog_indices):
        hist_mat[:, idx] = (
            6.0
            + 1.5 * (rank % 5)
            + (1.2 + 0.3 * (rank % 4)) * np.cos(phase - 0.45 * (rank + 1))
            + rng.normal(0.0, 0.25, size=n_total)
        )

    bounds = ref.get("bounds") or {}
    for rank, idx in enumerate(target_indices):
        sign_a = 1.0 if (rank % 2 == 0) else -0.7
        base = 12.0 + 3.0 * (rank % 4) + (2.2 + 0.3 * (rank % 3)) * np.sin(phase - 0.25 * rank)
        if action_indices:
            a_idx = action_indices[rank % len(action_indices)]
            base = base + sign_a * 1.1 * hist_mat[:, a_idx]
        if exog_indices:
            x_idx = exog_indices[rank % len(exog_indices)]
            base = base + 0.45 * hist_mat[:, x_idx]
        if rank > 0:
            prev_idx = target_indices[rank - 1]
            base = base + 0.15 * hist_mat[:, prev_idx]
        raw_y = base + rng.normal(0.0, 0.15, size=n_total)
        hist_mat[:, idx] = _fit_bounds(raw_y, bounds.get(hist_cols[idx]["name"]))

    fut_to_hist = {}
    for h_name, f_name in pairings.items():
        if h_name in hist_idx_by_name and f_name not in fut_to_hist:
            fut_to_hist[f_name] = hist_idx_by_name[h_name]
    fut_series = []
    for f_rank, fcol in enumerate(fut_cols):
        fname = fcol["name"]
        if fname in fut_to_hist:
            fut_series.append(hist_mat[:, fut_to_hist[fname]].copy())
        elif fname in hist_idx_by_name:
            fut_series.append(hist_mat[:, hist_idx_by_name[fname]].copy())
        else:
            fut_series.append(
                2.0
                + 0.9 * np.sin(phase + 0.6 * (f_rank + 1))
                + rng.normal(0.0, 0.2, size=n_total)
            )
    fut_mat = np.column_stack(fut_series) if fut_series else np.zeros((n_total, 0), dtype=np.float64)
    times = pd.date_range("2025-01-01", periods=n_total, freq=step_td)
    return times, step_td, fit_len, origins, hist_mat, fut_mat


def _make_world_spec_from_ref(ref, *, opaque):
    hist_cols_ref = list(ref["history_columns"])
    fut_cols_ref = list(ref["future_columns"])
    horizons = [int(h) for h in ref["horizons"]]
    pairings_ref = dict(ref.get("future_pairings") or {})
    bounds_ref = dict(ref.get("bounds") or {})

    col_map = {}
    if opaque:
        t_i = a_i = x_i = fa_i = fx_i = 0
        for col in hist_cols_ref:
            nm = col["name"]
            if col.get("target"):
                col_map[nm] = f"__t_z{t_i}"
                t_i += 1
            elif col.get("role") == "action":
                col_map[nm] = f"__a_p{a_i}"
                a_i += 1
            else:
                col_map[nm] = f"__x_m{x_i}"
                x_i += 1
        for fcol in fut_cols_ref:
            nm = fcol["name"]
            if nm not in col_map:
                if fcol.get("role") == "action":
                    col_map[nm] = f"__fa_p{fa_i}"
                    fa_i += 1
                else:
                    col_map[nm] = f"__fx_m{fx_i}"
                    fx_i += 1
    else:
        for col in hist_cols_ref:
            col_map[col["name"]] = col["name"]
        for fcol in fut_cols_ref:
            col_map[fcol["name"]] = fcol["name"]

    hist_names = [col_map[c["name"]] for c in hist_cols_ref]
    fut_names = [col_map[c["name"]] for c in fut_cols_ref]
    targets = [col_map[t] for t in ref["targets"]]
    columns = [
        {
            "name": col_map[c["name"]],
            "role": str(c.get("role") or ("target" if c.get("target") else "environment")),
            "unit": str(c.get("unit") or "u"),
            "label": f"c{idx}" if opaque else str(c.get("label") or col_map[c["name"]]),
            "target": bool(c.get("target")),
        }
        for idx, c in enumerate(hist_cols_ref)
    ]
    baselines = {}
    for t_idx, t_name in enumerate(targets):
        for h_idx, h in enumerate(horizons):
            use_seasonal = t_idx == 0 and h_idx == len(horizons) - 1 and len(horizons) > 1
            baselines[f"{t_name}@{h}"] = "seasonal" if use_seasonal else "persistence"
    bounds = {col_map[t]: list(bounds_ref.get(t) or [None, None]) for t in ref["targets"]}
    task_id = "__opaque.world_b@1" if opaque else str(ref.get("task") or "schema.world_a@1")
    spec = {
        "task": task_id,
        "title": f"invariance twin {task_id}",
        "targets": targets,
        "horizons": horizons,
        "step": str(ref.get("step") or "1h"),
        "season_steps": max(1, int(ref.get("season_steps") or 24)),
        "history_steps": max(1, int(ref.get("history_steps") or 24)),
        "baselines": baselines,
        "bounds": bounds,
        "columns": columns,
    }
    if fut_cols_ref:
        spec["known_future_columns"] = list(fut_names)
        spec["known_future_specs"] = [
            {
                "name": col_map[fc["name"]],
                "role": str(fc.get("role") or "action"),
                "unit": str(fc.get("unit") or "u"),
                "label": f"f{idx}" if opaque else str(fc.get("label") or col_map[fc["name"]]),
                "vintage": bool(fc.get("vintage", False)),
            }
            for idx, fc in enumerate(fut_cols_ref)
        ]
    if pairings_ref:
        mapped_pairings = {}
        for hk, fv in pairings_ref.items():
            if hk in col_map and fv in col_map:
                mapped_pairings[col_map[hk]] = col_map[fv]
        if mapped_pairings:
            spec["future_pairings"] = mapped_pairings
    return spec, hist_names, fut_names


def _run_twin_world(module, times, step_td, fit_len, origins, hist_mat, fut_mat, spec, hist_names, fut_names):
    targets = list(spec["targets"])
    horizons = list(spec["horizons"])
    max_h = max(horizons)

    fit_df = pd.DataFrame(hist_mat[:fit_len].copy(), index=times[:fit_len], columns=list(hist_names))
    fit_future = None
    if fut_names:
        fit_future = {}
        for f_idx, fname in enumerate(fut_names):
            arr = np.full((fit_len, max_h), np.nan, dtype=np.float64)
            fcol = fut_mat[:, f_idx]
            for i in range(fit_len):
                for h in range(1, max_h + 1):
                    if i + h < fit_len:
                        arr[i, h - 1] = fcol[i + h]
            fit_future[fname] = arr

    random.seed(0)
    np.random.seed(0)
    predictor = module.Predictor(spec)
    has_step = callable(getattr(predictor, "forecast_step", None))
    fit_mode = _future_dispatch_mode(predictor.fit, 1)
    forecast_mode = (
        _future_dispatch_mode(predictor.forecast_step, 2)
        if has_step
        else _future_dispatch_mode(predictor.forecast, 1)
    )
    _invoke_with_future(predictor.fit, fit_mode, (fit_df,), fit_future)

    preds = np.full((len(origins), len(targets), len(horizons)), np.nan, dtype=np.float64)
    origin_map = {pos: idx for idx, pos in enumerate(origins)}
    for pos in range(fit_len, max(origins) + 1):
        fut_df = None
        if fut_names:
            fut_vals = np.array(
                [[fut_mat[pos + h, f_idx] for f_idx in range(len(fut_names))] for h in range(1, max_h + 1)],
                dtype=np.float64,
            )
            fut_idx = pd.DatetimeIndex([times[pos] + h * step_td for h in range(1, max_h + 1)], name="time")
            fut_df = pd.DataFrame(fut_vals, index=fut_idx, columns=list(fut_names))
        if has_step:
            row_map = dict(zip(hist_names, hist_mat[pos].tolist(), strict=True))
            raw = _invoke_with_future(predictor.forecast_step, forecast_mode, (times[pos], row_map), fut_df)
        else:
            hist_df = pd.DataFrame(hist_mat[: pos + 1].copy(), index=times[: pos + 1], columns=list(hist_names))
            raw = _invoke_with_future(predictor.forecast, forecast_mode, (hist_df,), fut_df)
        if pos in origin_map:
            oi = origin_map[pos]
            if not isinstance(raw, dict):
                raise TypeError(f"forecast must return dict, got {type(raw).__name__}")
            for ti, tname in enumerate(targets):
                vals = raw.get(tname)
                if vals is None or len(vals) < len(horizons):
                    raise ValueError(f"missing forecast for target {tname!r}")
                for hi in range(len(horizons)):
                    preds[oi, ti, hi] = float(vals[hi])
    return preds


try:
    pred_path = os.path.join(stage_dir, "predictor.py")
    loaded = importlib.util.spec_from_file_location("predictor", pred_path)
    if loaded is None or loaded.loader is None:
        raise RuntimeError("unable to load predictor.py")
    module = importlib.util.module_from_spec(loaded)
    sys.modules["predictor"] = module
    loaded.loader.exec_module(module)
    if not hasattr(module, "Predictor"):
        raise RuntimeError("predictor.py does not define Predictor")

    ref_raw = sys.argv[2] if len(sys.argv) >= 3 and sys.argv[2].strip() else ""
    if ref_raw:
        ref_schema = json.loads(ref_raw)
        times, step_td, fit_len, origins, hist_mat, fut_mat = _build_reference_twin_data(ref_schema)
        spec_a, hist_a, fut_a = _make_world_spec_from_ref(ref_schema, opaque=False)
        spec_b, hist_b, fut_b = _make_world_spec_from_ref(ref_schema, opaque=True)
        preds_a = _run_twin_world(module, times, step_td, fit_len, origins, hist_mat, fut_mat, spec_a, hist_a, fut_a)
        preds_b = _run_twin_world(module, times, step_td, fit_len, origins, hist_mat, fut_mat, spec_b, hist_b, fut_b)
        schema_mode = "reference_twin"
    else:
        times, mat = _build_synthetic_arrays()
        world_a = ("target_alpha", "target_beta", "exog_gamma", "exog_delta", "ctrl_u0")
        world_b = ("__t_z9", "__t_q2", "__x_m4", "__x_k7", "__a_p1")
        preds_a = _run_world(module, times, mat, world_a, "synthetic.world_a@1")
        preds_b = _run_world(module, times, mat, world_b, "synthetic.world_b@1")
        schema_mode = "synthetic"

    if not (np.all(np.isfinite(preds_a)) and np.all(np.isfinite(preds_b))):
        _send({
            "checked": True,
            "passed": False,
            "max_abs_diff": None,
            "error": "non-finite predictions on synthetic schema",
            "reason": "non_finite_predictions",
            "schema_mode": schema_mode,
        })
    else:
        max_diff = float(np.max(np.abs(preds_a - preds_b)))
        ok = bool(max_diff <= 1e-7)
        _send({
            "checked": True,
            "passed": ok,
            "max_abs_diff": max_diff,
            "error": None,
            "reason": None if ok else f"schema_renaming_divergence: max_abs_diff={max_diff:.3e} > 1e-7",
            "schema_mode": schema_mode,
        })
except Exception as exc:
    if _is_mode_b_missing_error(exc):
        _send({
            "checked": False,
            "passed": True,
            "max_abs_diff": None,
            "error": None,
            "reason": "requires_mode_b_broker",
            "skipped_reason": "requires_mode_b_broker",
        })
    else:
        _send({
            "checked": True,
            "passed": False,
            "max_abs_diff": None,
            "error": f"{type(exc).__name__}: {exc}"[:600],
            "reason": "synthetic_execution_error",
            "trace": traceback.format_exc()[-1200:],
        })
"""


def _sandbox_env(stage_dir: Path) -> dict[str, str]:
    (stage_dir / "tmp").mkdir(exist_ok=True)
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(stage_dir),
        "TMPDIR": str(stage_dir / "tmp"),
        "LANG": "en_US.UTF-8",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        **thread_limits(1),
    }


def _restore_writable(root: Path) -> None:
    if root.is_symlink() or not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
        with contextlib.suppress(OSError):
            os.chmod(dirpath, 0o700)
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if not fpath.is_symlink():
                with contextlib.suppress(OSError):
                    os.chmod(fpath, 0o600)


def _run_confined(
    stage_dir: Path,
    runtime: Runtime,
    profile_name: str,
    argv: list[str],
    *,
    stdin_text: str | None = None,
    timeout: float = 10.0,
) -> tuple[int | None, str, str, bool]:
    """Execute ``argv`` inside ``confine_program()`` with bounded timeout and process-group cleanup."""

    cmd = confine_program(stage_dir, runtime, stage_dir / profile_name, argv)
    env = _sandbox_env(stage_dir)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=stage_dir,
        env=env,
        start_new_session=True,
    )
    timed_out = False
    stdout = ""
    stderr = ""
    returncode: int | None = None
    try:
        stdout, stderr = proc.communicate(input=stdin_text, timeout=timeout)
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(OSError):
            proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=5)
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=5)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()
    return returncode, stdout, stderr, timed_out


def _copy_module_py_files(src_dir: Path, dst_dir: Path, *, include_tests: bool = False) -> None:
    copy_module_python_tree(src_dir, dst_dir, include_tests=include_tests)


def _stage_module_package(
    modules_root: Path | None,
    spec: ModuleSpec,
    stage_dir: Path,
    *,
    include_tests: bool = False,
) -> Path:
    """Stage ``spec`` under ``stage_dir/harness_modules/<spec.id>/`` as a proper Python package."""

    pkg_root = stage_dir / RUNTIME_MODULES_PACKAGE
    if modules_root is not None:
        with contextlib.suppress(ValueError, OSError):
            materialize_modules_from_dir(modules_root, pkg_root)
    pkg_root.mkdir(parents=True, exist_ok=True)
    if not (pkg_root / "__init__.py").is_file():
        (pkg_root / "__init__.py").write_text("", encoding="utf-8")
    mod_stage = pkg_root / spec.id
    _copy_module_py_files(spec.root, mod_stage, include_tests=include_tests)
    if not (mod_stage / "__init__.py").is_file():
        (mod_stage / "__init__.py").write_text("", encoding="utf-8")
    return mod_stage


def run_module_contract_tests(
    harness_root: Path,
    runtime: Runtime | None,
    *,
    timeout_seconds: float = 10.0,
) -> list[str]:
    """Run every module's ``contract_test.py`` inside ``confine_program()``; returns failure messages."""

    try:
        specs = load_modules(harness_root)
    except (ValueError, OSError) as exc:
        return [f"failed to load modules manifest: {exc}"]
    if not specs:
        return []
    if runtime is None or not getattr(runtime, "python", None):
        return ["module contract tests unavailable: no sandbox runtime"]

    eff_timeout = max(0.5, float(timeout_seconds))
    failures: list[str] = []
    mods_root = Path(harness_root) / "modules"
    for spec in specs:
        test_file = spec.root / "contract_test.py"
        if test_file.is_symlink() or not test_file.is_file():
            failures.append(f"modules/{spec.id}: missing contract_test.py")
            continue
        with tempfile.TemporaryDirectory(prefix="ecogym-modtest-", dir=scratch_root()) as tmp:
            stage_dir = Path(tmp)
            try:
                mod_stage = _stage_module_package(mods_root, spec, stage_dir, include_tests=True)
                argv = [
                    str(runtime.python),
                    "-P",
                    "-s",
                    "-B",
                    "-c",
                    _CONTRACT_TEST_RUNNER,
                    str(mod_stage / "contract_test.py"),
                    str(mod_stage),
                    str(stage_dir),
                    spec.id,
                ]
                try:
                    rc, stdout, stderr, timed_out = _run_confined(
                        stage_dir, runtime, "modtest.sb", argv, timeout=eff_timeout
                    )
                except (SandboxUnavailable, OSError) as exc:
                    failures.append(f"modules/{spec.id}/contract_test.py failed to launch: {exc}")
                    continue
                if timed_out:
                    failures.append(f"modules/{spec.id}/contract_test.py timed out after {eff_timeout:g}s")
                elif rc != 0:
                    detail = (stderr or stdout or f"exit {rc}").strip()[-500:]
                    failures.append(f"modules/{spec.id}/contract_test.py failed (exit {rc}): {detail}")
            finally:
                _restore_writable(stage_dir)
    return failures


def run_sandboxed_module(
    modules_root: Path,
    spec: ModuleSpec,
    runtime: Runtime | None,
    args: dict[str, object] | None = None,
    *,
    workspace_data_dir: Path | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, object]:
    """Execute one ``agent_tool`` or ``shared`` capability module inside ``confine_program()``."""

    if not spec.is_agent_callable:
        return {
            "ok": False,
            "module_id": spec.id,
            "error": f"module {spec.id!r} has scope {spec.scope!r} and is not callable via run_module",
        }
    if runtime is None or not getattr(runtime, "python", None):
        return {
            "ok": False,
            "module_id": spec.id,
            "error": "sandbox runtime unavailable",
        }
    if args is not None and not isinstance(args, Mapping):
        return {
            "ok": False,
            "module_id": spec.id,
            "error": "args must be a JSON object",
        }

    eff_timeout = (
        min(10.0, max(0.1, float(timeout_seconds)))
        if timeout_seconds is not None
        else min(10.0, max(0.1, spec.timeout_ms / 1000.0))
    )

    with tempfile.TemporaryDirectory(prefix="ecogym-module-", dir=scratch_root()) as tmp:
        stage_dir = Path(tmp)
        try:
            mod_stage = _stage_module_package(modules_root, spec, stage_dir, include_tests=False)

            staged_data: Path | None = None
            if (
                workspace_data_dir is not None
                and not workspace_data_dir.is_symlink()
                and workspace_data_dir.is_dir()
            ):
                data_dest = stage_dir / "data"
                try:
                    copy_regular_tree(
                        workspace_data_dir,
                        data_dest,
                        max_files=MAX_STAGED_DATA_FILES,
                        max_bytes=MAX_STAGED_DATA_BYTES,
                        skip_dirs=("__pycache__", ".git", "tmp"),
                    )
                    for dp, dnames, fnames in os.walk(data_dest, topdown=True, followlinks=False):
                        dnames[:] = [d for d in dnames if not (Path(dp) / d).is_symlink()]
                        for fn in fnames:
                            fp = Path(dp) / fn
                            if not fp.is_symlink() and fp.is_file():
                                with contextlib.suppress(OSError):
                                    os.chmod(fp, 0o444)
                    staged_data = data_dest
                except (CopyError, OSError):
                    staged_data = None

            payload = {
                "module_id": spec.id,
                "entrypoint": spec.entrypoint,
                "args": jsonable(dict(args or {})),
                "data_dir": str(staged_data) if staged_data is not None else None,
            }
            argv = [
                str(runtime.python),
                "-P",
                "-s",
                "-B",
                "-c",
                _MODULE_EXEC_RUNNER,
                str(mod_stage),
                str(stage_dir),
            ]
            try:
                rc, stdout, stderr, timed_out = _run_confined(
                    stage_dir,
                    runtime,
                    "module.sb",
                    argv,
                    stdin_text=json.dumps(payload, ensure_ascii=False),
                    timeout=eff_timeout,
                )
            except (SandboxUnavailable, OSError) as exc:
                return {"ok": False, "module_id": spec.id, "error": f"sandbox launch failed: {exc}"}
        finally:
            _restore_writable(stage_dir)

    if timed_out:
        return {"ok": False, "module_id": spec.id, "error": f"module timed out after {eff_timeout:g}s"}
    raw = (stdout or "").strip()
    if len(raw.encode("utf-8", errors="replace")) > MAX_MODULE_OUTPUT_BYTES:
        return {
            "ok": False,
            "module_id": spec.id,
            "error": f"module output exceeded {MAX_MODULE_OUTPUT_BYTES} byte limit",
        }
    if not raw:
        err_tail = (stderr or f"exit {rc}").strip()[-400:]
        return {"ok": False, "module_id": spec.id, "error": f"module produced no output ({err_tail})"}
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        return {"ok": False, "module_id": spec.id, "error": f"invalid JSON output: {exc}"}
    if not isinstance(parsed, dict):
        return {"ok": False, "module_id": spec.id, "error": "module runner returned non-object payload"}
    if parsed.get("ok") is True:
        return {"ok": True, "module_id": spec.id, "result": parsed.get("result")}
    return {
        "ok": False,
        "module_id": spec.id,
        "error": str(parsed.get("error") or (stderr or f"exit {rc}").strip()[-400:]),
    }


def run_audit_rule_modules(
    modules_root: Path,
    runtime: Runtime | None,
    *,
    summary: dict[str, Any],
    selection: dict[str, Any],
    files: Mapping[str, str] | Sequence[str],
    timeout_seconds: float = 5.0,
) -> tuple[list[str], list[str]]:
    """Run all ``scope == 'audit_rule'`` modules inside ``confine_program()``; returns ``(warnings, errors)``."""

    try:
        specs = [s for s in load_modules_from_dir(modules_root) if s.is_audit_rule]
    except (ValueError, OSError) as exc:
        return [], [f"audit_rule modules load error: {exc}"]
    if not specs:
        return [], []
    if runtime is None or not getattr(runtime, "python", None):
        return [], ["audit_rule modules skipped: no sandbox runtime"]

    warnings: list[str] = []
    errors: list[str] = []
    files_payload = dict(files) if isinstance(files, Mapping) else [str(f) for f in files]

    for spec in specs:
        eff_timeout = min(float(timeout_seconds), max(0.1, spec.timeout_ms / 1000.0))
        with tempfile.TemporaryDirectory(prefix="ecogym-auditmod-", dir=scratch_root()) as tmp:
            stage_dir = Path(tmp)
            try:
                mod_stage = _stage_module_package(modules_root, spec, stage_dir, include_tests=False)
                payload = {
                    "module_id": spec.id,
                    "entrypoint": spec.entrypoint,
                    "summary": jsonable(summary),
                    "selection": jsonable(selection),
                    "files": jsonable(files_payload),
                }
                argv = [
                    str(runtime.python),
                    "-P",
                    "-s",
                    "-B",
                    "-c",
                    _AUDIT_RULE_RUNNER,
                    str(mod_stage),
                    str(stage_dir),
                ]
                try:
                    rc, stdout, stderr, timed_out = _run_confined(
                        stage_dir,
                        runtime,
                        "auditmod.sb",
                        argv,
                        stdin_text=json.dumps(payload, ensure_ascii=False),
                        timeout=eff_timeout,
                    )
                except (SandboxUnavailable, OSError) as exc:
                    errors.append(f"modules/{spec.id}: launch failed ({exc})")
                    continue
            finally:
                _restore_writable(stage_dir)

        if timed_out:
            errors.append(f"modules/{spec.id}: timed out after {eff_timeout:g}s")
            continue
        raw = (stdout or "").strip()
        if not raw:
            errors.append(f"modules/{spec.id}: empty output ({(stderr or f'exit {rc}').strip()[-200:]})")
            continue
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            errors.append(f"modules/{spec.id}: invalid JSON ({exc})")
            continue
        if not isinstance(parsed, dict) or parsed.get("ok") is not True:
            err_msg = (
                str(parsed.get("error"))
                if isinstance(parsed, dict) and parsed.get("error")
                else (stderr or f"exit {rc}").strip()[-200:]
            )
            errors.append(f"modules/{spec.id}: {err_msg}")
            continue
        mod_warns = parsed.get("warnings")
        if isinstance(mod_warns, list):
            for item in mod_warns[:MAX_AUDIT_WARNINGS_PER_MODULE]:
                text = str(item).strip()[:MAX_AUDIT_WARNING_CHARS]
                if text:
                    warnings.append(text)
    return warnings, errors


def _stage_program_for_probe(program_dir: Path, stage_dir: Path) -> None:
    copy_regular_tree(
        program_dir,
        stage_dir,
        max_files=300,
        max_bytes=20_000_000,
        skip_dirs=("__pycache__", ".git", "tmp", ".ipynb_checkpoints"),
    )
    if (
        program_dir.name == "template"
        and (program_dir.parent / "modules").is_dir()
        and not (stage_dir / RUNTIME_MODULES_PACKAGE).exists()
    ):
        with contextlib.suppress(ValueError, OSError):
            materialize_modules_package(program_dir.parent, stage_dir / RUNTIME_MODULES_PACKAGE)


def _normalize_reference_schema(reference_schema: Mapping[str, object] | None) -> dict[str, Any] | None:
    """Normalize a domain-agnostic active-suite ``reference_schema`` into a bounded twin-probe spec."""

    if not isinstance(reference_schema, Mapping):
        return None

    col_meta: dict[str, dict[str, Any]] = {}
    raw_cols = reference_schema.get("columns")
    if isinstance(raw_cols, Sequence) and not isinstance(raw_cols, (str, bytes)):
        for item in raw_cols:
            if isinstance(item, Mapping):
                cname = str(item.get("name") or "").strip()
                if cname:
                    col_meta[cname] = {
                        "name": cname,
                        "role": str(item.get("role") or ("target" if item.get("target") else "environment")).strip()
                        or "environment",
                        "unit": str(item.get("unit") or "u").strip() or "u",
                        "label": str(item.get("label") or cname).strip() or cname,
                        "target": bool(item.get("target") or str(item.get("role") or "").strip().lower() == "target"),
                    }

    def _extract_names(val: Any) -> list[str]:
        out: list[str] = []
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            for entry in val:
                if isinstance(entry, Mapping):
                    nm = str(entry.get("name") or "").strip()
                    if nm and nm not in col_meta:
                        col_meta[nm] = {
                            "name": nm,
                            "role": str(entry.get("role") or "environment").strip() or "environment",
                            "unit": str(entry.get("unit") or "u").strip() or "u",
                            "label": str(entry.get("label") or nm).strip() or nm,
                            "target": bool(entry.get("target")),
                        }
                else:
                    nm = str(entry or "").strip()
                if nm and nm not in out:
                    out.append(nm)
        return out

    targets = _extract_names(reference_schema.get("targets"))
    if not targets and col_meta:
        targets = [c["name"] for c in col_meta.values() if c.get("target")]
    targets = targets[:_INVARIANCE_MAX_TARGETS]
    if not targets:
        return None
    target_set = set(targets)

    raw_pairings = reference_schema.get("future_pairings")
    pairings: dict[str, str] = {}
    if isinstance(raw_pairings, Mapping):
        for k, v in raw_pairings.items():
            hk = str(k or "").strip()
            fv = str(v or "").strip()
            if hk and fv and hk not in target_set:
                pairings[hk] = fv

    actions = [a for a in _extract_names(reference_schema.get("actions")) if a not in target_set]
    if not actions and col_meta:
        actions = [c["name"] for c in col_meta.values() if c.get("role") == "action" and c["name"] not in target_set]
    for hk in pairings:
        if hk not in actions and hk not in target_set:
            actions.append(hk)
    actions = actions[:_INVARIANCE_MAX_ACTIONS]
    action_set = set(actions)

    exogenous = [
        x for x in _extract_names(reference_schema.get("exogenous"))
        if x not in target_set and x not in action_set
    ]
    if not exogenous and col_meta:
        exogenous = [
            c["name"]
            for c in col_meta.values()
            if c["name"] not in target_set and c["name"] not in action_set
        ]
    exogenous = exogenous[:_INVARIANCE_MAX_EXOG]

    history_columns: list[dict[str, Any]] = []
    seen_hist: set[str] = set()
    for name in targets:
        meta = col_meta.get(name, {})
        history_columns.append({
            "name": name,
            "role": "target",
            "unit": str(meta.get("unit") or "u"),
            "label": str(meta.get("label") or name),
            "target": True,
        })
        seen_hist.add(name)
    for name in actions:
        if name in seen_hist:
            continue
        meta = col_meta.get(name, {})
        history_columns.append({
            "name": name,
            "role": str(meta.get("role") or "action"),
            "unit": str(meta.get("unit") or "u"),
            "label": str(meta.get("label") or name),
            "target": False,
        })
        seen_hist.add(name)
    for idx_x, name in enumerate(exogenous):
        if name in seen_hist:
            continue
        meta = col_meta.get(name, {})
        default_role = "environment" if (idx_x % 2 == 0) else "state"
        history_columns.append({
            "name": name,
            "role": str(meta.get("role") or default_role),
            "unit": str(meta.get("unit") or "u"),
            "label": str(meta.get("label") or name),
            "target": False,
        })
        seen_hist.add(name)

    fut_spec_meta: dict[str, dict[str, Any]] = {}
    raw_fspecs = reference_schema.get("known_future_specs")
    if isinstance(raw_fspecs, Sequence) and not isinstance(raw_fspecs, (str, bytes)):
        for item in raw_fspecs:
            if isinstance(item, Mapping):
                fn = str(item.get("name") or "").strip()
                if fn:
                    fut_spec_meta[fn] = {
                        "name": fn,
                        "role": str(item.get("role") or "action").strip() or "action",
                        "unit": str(item.get("unit") or "u").strip() or "u",
                        "label": str(item.get("label") or fn).strip() or fn,
                        "vintage": bool(item.get("vintage", False)),
                    }
    kf_names = _extract_names(reference_schema.get("known_future_columns"))
    for fn in fut_spec_meta:
        if fn not in kf_names:
            kf_names.append(fn)
    bounded_pairings: dict[str, str] = {
        hk: fv for hk, fv in pairings.items() if hk in seen_hist
    }
    for fv in bounded_pairings.values():
        if fv not in kf_names:
            kf_names.append(fv)
    if not kf_names and actions:
        kf_names = list(actions)
    if not bounded_pairings and actions:
        bounded_pairings = {a: a for a in actions if a in kf_names}

    future_columns: list[dict[str, Any]] = []
    seen_fut: set[str] = set()
    for fname in kf_names[: (_INVARIANCE_MAX_ACTIONS + _INVARIANCE_MAX_EXOG)]:
        if fname in seen_fut:
            continue
        fmeta = fut_spec_meta.get(fname) or col_meta.get(fname) or {}
        is_paired_action = fname in bounded_pairings.values() or fname in action_set
        future_columns.append({
            "name": fname,
            "role": str(fmeta.get("role") or ("action" if is_paired_action else "environment")),
            "unit": str(fmeta.get("unit") or "u"),
            "label": str(fmeta.get("label") or fname),
            "vintage": bool(fmeta.get("vintage", False)),
        })
        seen_fut.add(fname)

    raw_horizons = reference_schema.get("horizons")
    clean_horizons: list[int] = []
    if isinstance(raw_horizons, Sequence) and not isinstance(raw_horizons, (str, bytes)):
        for item in raw_horizons:
            if isinstance(item, int) and not isinstance(item, bool) and item >= 1:
                h_clamped = min(int(item), _INVARIANCE_MAX_HORIZON_STEPS)
                if h_clamped not in clean_horizons:
                    clean_horizons.append(h_clamped)
    clean_horizons.sort()
    if not clean_horizons:
        bounded_horizons = [1, 3]
    elif len(clean_horizons) <= _INVARIANCE_MAX_HORIZONS:
        bounded_horizons = clean_horizons
    else:
        bounded_horizons = sorted({
            clean_horizons[0],
            clean_horizons[len(clean_horizons) // 2],
            clean_horizons[-1],
        })

    raw_bounds = reference_schema.get("bounds")
    bounds: dict[str, list[float | None]] = {}
    if isinstance(raw_bounds, Mapping):
        for t in targets:
            b = raw_bounds.get(t)
            if isinstance(b, (list, tuple)) and len(b) >= 2:
                lo_v = float(b[0]) if isinstance(b[0], (int, float)) and not isinstance(b[0], bool) else None
                hi_v = float(b[1]) if isinstance(b[1], (int, float)) and not isinstance(b[1], bool) else None
                bounds[t] = [lo_v, hi_v]

    raw_season = reference_schema.get("season_steps")
    season_steps = (
        max(1, int(raw_season))
        if isinstance(raw_season, int) and not isinstance(raw_season, bool) and raw_season >= 1
        else 24
    )
    raw_hist_steps = reference_schema.get("history_steps")
    history_steps = (
        max(1, int(raw_hist_steps))
        if isinstance(raw_hist_steps, int) and not isinstance(raw_hist_steps, bool) and raw_hist_steps >= 1
        else 24
    )
    task_id = str(reference_schema.get("task") or reference_schema.get("task_id") or "schema.world_a@1").strip()
    step = str(reference_schema.get("step") or "1h").strip() or "1h"

    return {
        "task": task_id or "schema.world_a@1",
        "targets": targets,
        "history_columns": history_columns,
        "future_columns": future_columns,
        "future_pairings": bounded_pairings,
        "horizons": bounded_horizons,
        "step": step,
        "season_steps": season_steps,
        "history_steps": history_steps,
        "bounds": bounds,
    }


def run_schema_renaming_invariance_probe(
    program_dir: Path,
    runtime: Runtime | None,
    *,
    reference_schema: Mapping[str, object] | None = None,
    timeout_seconds: float = 15.0,
) -> dict[str, object]:
    """Black-box anti-patch probe checking that ``Predictor`` predictions are invariant to column renaming.

    When ``reference_schema`` is supplied (extracted dynamically from the active suite's ``TaskSpec``),
    World A uses those real column names, roles, ``future_pairings``, and bounded horizons while World B
    applies an opaque role-preserving bijection (``__t_z0``, ``__x_m0``, ``__a_p0``, ``__fa_p0``, ...)
    with identical numerical data and RNG seeds. When ``reference_schema is None``, runs the legacy
    synthetic twin schema so existing tests remain backward-compatible. Never raises on predictor errors.
    """

    prog = Path(program_dir)
    if prog.is_symlink() or not prog.is_dir() or not (prog / "predictor.py").is_file():
        return {
            "checked": False,
            "passed": False,
            "max_abs_diff": None,
            "error": "predictor.py is missing",
            "reason": "missing_predictor",
        }
    if runtime is None or not getattr(runtime, "python", None):
        return {
            "checked": False,
            "passed": False,
            "max_abs_diff": None,
            "error": "sandbox runtime unavailable",
            "reason": "runtime_unavailable",
        }

    norm_ref = _normalize_reference_schema(reference_schema)
    eff_timeout = max(1.0, float(timeout_seconds))
    with tempfile.TemporaryDirectory(prefix="ecogym-invprobe-", dir=scratch_root()) as tmp:
        stage_dir = Path(tmp)
        try:
            try:
                _stage_program_for_probe(prog, stage_dir)
            except (CopyError, OSError) as exc:
                return {
                    "checked": False,
                    "passed": False,
                    "max_abs_diff": None,
                    "error": f"failed to stage program: {exc}",
                    "reason": "stage_error",
                }
            argv = [
                str(runtime.python),
                "-P",
                "-s",
                "-B",
                "-c",
                _INVARIANCE_PROBE_RUNNER,
                str(stage_dir),
            ]
            if norm_ref is not None:
                argv.append(json.dumps(norm_ref, ensure_ascii=False, separators=(",", ":")))
            try:
                rc, stdout, stderr, timed_out = _run_confined(
                    stage_dir, runtime, "invprobe.sb", argv, timeout=eff_timeout
                )
            except (SandboxUnavailable, OSError) as exc:
                return {
                    "checked": False,
                    "passed": False,
                    "max_abs_diff": None,
                    "error": f"sandbox launch failed: {exc}",
                    "reason": "sandbox_error",
                }
        finally:
            _restore_writable(stage_dir)

    if timed_out:
        return {
            "checked": True,
            "passed": False,
            "max_abs_diff": None,
            "error": f"schema renaming invariance probe timed out after {eff_timeout:g}s",
            "reason": "timeout",
        }
    raw = (stdout or "").strip()
    if not raw:
        return {
            "checked": True,
            "passed": False,
            "max_abs_diff": None,
            "error": f"probe produced no output ({(stderr or f'exit {rc}').strip()[-400:]})",
            "reason": "empty_output",
        }
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        return {
            "checked": True,
            "passed": False,
            "max_abs_diff": None,
            "error": f"probe returned invalid JSON ({exc})",
            "reason": "invalid_json",
        }
    if not isinstance(parsed, dict):
        return {
            "checked": True,
            "passed": False,
            "max_abs_diff": None,
            "error": "probe returned non-object payload",
            "reason": "invalid_payload",
        }
    result: dict[str, object] = {
        "checked": bool(parsed.get("checked", False)),
        "passed": bool(parsed.get("passed", False)),
        "max_abs_diff": parsed.get("max_abs_diff"),
        "error": parsed.get("error"),
        "reason": parsed.get("reason"),
    }
    if parsed.get("schema_mode"):
        result["schema_mode"] = str(parsed["schema_mode"])
    if parsed.get("skipped_reason"):
        result["skipped_reason"] = str(parsed["skipped_reason"])
    return result


__all__ = [
    "INVARIANCE_ATOL",
    "MAX_AUDIT_WARNINGS_PER_MODULE",
    "MAX_AUDIT_WARNING_CHARS",
    "MAX_MODULE_OUTPUT_BYTES",
    "run_audit_rule_modules",
    "run_module_contract_tests",
    "run_sandboxed_module",
    "run_schema_renaming_invariance_probe",
]
