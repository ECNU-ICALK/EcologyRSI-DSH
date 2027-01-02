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
    load_modules_isolated,
    load_modules_isolated_from_dir,
    materialize_modules_from_dir_isolated,
    materialize_modules_package_isolated,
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
import types

import numpy as np
import pandas as pd

proto_fd = os.dup(1)
os.dup2(2, 1)
proto = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
sys.stdout = sys.stderr

stage_dir = sys.argv[1]
sys.path.insert(0, stage_dir)

_MODE_B_STUB_STATE = {"used": False, "accessed_keys": set()}


def _send(obj):
    proto.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
    proto.flush()


def _is_mode_b_missing_error(exc):
    msg = f"{type(exc).__name__}: {exc}".lower()
    if "ecogym_model_broker" in msg:
        return True
    if "ecogym_models" in msg and ("broker" in msg or "rpc" in msg) and "unmockable" in msg:
        return True
    return False


def _install_mode_b_stub():
    if os.environ.get("ECOGYM_MODEL_BROKER"):
        return False
    if "ecogym_models" in sys.modules:
        return False

    stub = types.ModuleType("ecogym_models")

    class ModelToolError(RuntimeError):
        pass

    def _record_keys(raw):
        if isinstance(raw, str):
            _MODE_B_STUB_STATE["accessed_keys"].add(raw)
        elif isinstance(raw, (list, tuple, set)):
            for item in raw:
                if isinstance(item, str):
                    _MODE_B_STUB_STATE["accessed_keys"].add(item)
        elif isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(k, str):
                    _MODE_B_STUB_STATE["accessed_keys"].add(k)
                _record_keys(v)

    def _extract_hist(obj, spec=None, history_columns=None):
        _record_keys(history_columns)
        if hasattr(obj, "columns") and hasattr(obj, "to_numpy"):
            cols = [str(c) for c in obj.columns]
            mat = obj.to_numpy(dtype=np.float64, copy=False)
            return np.atleast_2d(mat), cols
        if isinstance(obj, dict):
            for k in ("history", "history_tail", "values", "payload", "X_test"):
                if k in obj and obj[k] is not None:
                    return _extract_hist(obj[k], spec=spec, history_columns=history_columns)
            cols = [str(k) for k in obj.keys()]
            arrs = [np.asarray(v, dtype=np.float64).reshape(-1) for v in obj.values()]
            if arrs:
                return np.column_stack(arrs), cols
        arr = np.asarray(obj, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        cols = [str(c) for c in (history_columns or ())]
        if not cols and isinstance(spec, dict):
            cols = [str(c["name"]) if isinstance(c, dict) else str(c) for c in (spec.get("columns") or ())]
        return arr, cols

    def _last_finite_slice(arr):
        if arr.shape[0] <= 0:
            return None
        for idx in range(arr.shape[0] - 1, -1, -1):
            if np.any(np.isfinite(arr[idx])):
                return arr[idx]
        return arr[-1]

    def _extract_fut(obj, future_columns=None):
        _record_keys(future_columns)
        if obj is None:
            return None, []
        if hasattr(obj, "columns") and hasattr(obj, "to_numpy"):
            cols = [str(c) for c in obj.columns]
            mat = obj.to_numpy(dtype=np.float64, copy=False)
            return np.atleast_2d(mat), cols
        if isinstance(obj, dict):
            cols = [str(c) for c in (future_columns or ())] if future_columns else [str(k) for k in obj.keys()]
            raw_vals = []
            used_cols = []
            for k in cols:
                if k in obj and obj[k] is not None:
                    raw_vals.append(np.asarray(obj[k], dtype=np.float64))
                    used_cols.append(k)
            if not raw_vals:
                return None, []
            if any(v.ndim >= 2 for v in raw_vals):
                arrs_2d = [v if v.ndim >= 2 else v[:, None] for v in raw_vals]
                min_t = min(v.shape[0] for v in arrs_2d)
                if min_t <= 0:
                    return None, used_cols
                pick_t = min_t - 1
                for idx in range(min_t - 1, -1, -1):
                    if any(np.any(np.isfinite(v[idx])) for v in arrs_2d):
                        pick_t = idx
                        break
                slices = [np.asarray(v[pick_t], dtype=np.float64).reshape(-1) for v in arrs_2d]
                min_h = min(s.size for s in slices)
                if min_h <= 0:
                    return None, used_cols
                return np.column_stack([s[:min_h] for s in slices]), used_cols
            arrs_1d = [v.reshape(-1) for v in raw_vals]
            min_len = min(a.size for a in arrs_1d)
            if min_len <= 0:
                return None, used_cols
            return np.column_stack([a[:min_len] for a in arrs_1d]), used_cols
        if (
            isinstance(obj, (list, tuple))
            and len(obj) > 0
            and not isinstance(obj[0], (int, float, np.number))
            and (hasattr(obj[0], "columns") or isinstance(obj[0], dict))
        ):
            for item in reversed(obj):
                if item is not None:
                    return _extract_fut(item, future_columns=future_columns)
            return None, []
        arr = np.asarray(obj, dtype=np.float64)
        cols = [str(c) for c in (future_columns or ())]
        if arr.ndim == 0:
            return arr.reshape(1, 1), cols
        if arr.ndim == 1:
            return arr[:, None], cols
        if arr.ndim == 3:
            sliced = _last_finite_slice(arr)
            if sliced is None:
                return None, cols
            return np.atleast_2d(sliced), cols
        if arr.ndim > 3:
            return arr.reshape(-1, arr.shape[-1]), cols
        return arr, cols

    def _iter_mask_col_names(raw):
        if raw is None:
            return []
        if isinstance(raw, str):
            s = raw.strip()
            return [s] if s else []
        if isinstance(raw, (list, tuple, set)):
            return [str(c).strip() for c in raw if str(c).strip()]
        return []

    def _merge_mask_specs(*sources):
        global_cols = []
        per_target = {}
        for src in sources:
            if src is None:
                continue
            if isinstance(src, dict):
                for tk, cols in src.items():
                    tk_s = str(tk).strip()
                    if not tk_s:
                        continue
                    c_list = _iter_mask_col_names(cols)
                    if tk_s == "*":
                        global_cols.extend(c_list)
                    else:
                        per_target.setdefault(tk_s, []).extend(c_list)
            else:
                global_cols.extend(_iter_mask_col_names(src))
        if per_target:
            merged = {tk: sorted(set(v)) for tk, v in per_target.items()}
            if global_cols:
                merged["*"] = sorted(set(global_cols))
            return merged
        return sorted(set(global_cols)) if global_cols else None

    def _resolve_mask_indices(spec, fut_cols, mask_future_columns=None, mask_future_roles=None):
        _record_keys(mask_future_columns)
        masked = set()
        per_target_masked = {}
        f_idx = {c: i for i, c in enumerate(fut_cols)}
        if isinstance(mask_future_columns, dict):
            for tk, cols in mask_future_columns.items():
                tk_s = str(tk).strip()
                idx_set = {f_idx[sc] for sc in _iter_mask_col_names(cols) if sc in f_idx}
                if tk_s == "*":
                    masked.update(idx_set)
                elif tk_s:
                    per_target_masked.setdefault(tk_s, set()).update(idx_set)
        elif mask_future_columns:
            for sc in _iter_mask_col_names(mask_future_columns):
                if sc in f_idx:
                    masked.add(f_idx[sc])
        if mask_future_roles and isinstance(spec, dict):
            role_set = {str(r).strip().lower() for r in mask_future_roles if str(r).strip()}
            for fspec in (spec.get("known_future_specs") or ()):
                if isinstance(fspec, dict):
                    fn = str(fspec.get("name") or "")
                    fr = str(fspec.get("role") or "").strip().lower()
                    if fn in f_idx and fr in role_set:
                        masked.add(f_idx[fn])
        return masked, per_target_masked

    def _positional_forecast(
        hist_mat,
        hist_cols,
        fut_mat,
        fut_cols,
        spec,
        *,
        mask_future_columns=None,
        mask_future_roles=None,
        control_mask=None,
        use_known_future=None,
    ):
        _MODE_B_STUB_STATE["used"] = True
        _record_keys(control_mask)
        targets = list(spec.get("targets") or ()) if isinstance(spec, dict) else []
        horizons = [int(h) for h in (spec.get("horizons") or (1,))] if isinstance(spec, dict) else [1]
        h_idx = {c: i for i, c in enumerate(hist_cols)}
        f_idx = {c: i for i, c in enumerate(fut_cols)}
        global_masked, per_target_fut_masked = _resolve_mask_indices(
            spec, fut_cols, mask_future_columns=mask_future_columns, mask_future_roles=mask_future_roles
        )
        ctrl_mask_map = {}
        if isinstance(control_mask, dict):
            for tk, cols in control_mask.items():
                ctrl_mask_map[str(tk)] = {
                    f_idx[str(c)] for c in _iter_mask_col_names(cols) if str(c) in f_idx
                }
        wildcard_ctrl = ctrl_mask_map.get("*", set())

        if not targets:
            row = hist_mat[-1] if hist_mat.shape[0] > 0 else np.zeros(1, dtype=np.float64)
            finite_vals = row[np.isfinite(row)]
            base = float(np.mean(finite_vals)) if finite_vals.size else 0.0
            return np.full((len(horizons),), base, dtype=np.float64)

        out = {}
        for ti, tname in enumerate(targets):
            c_idx = h_idx.get(tname, ti if ti < hist_mat.shape[1] else 0)
            col_vals = hist_mat[:, c_idx] if hist_mat.shape[1] > c_idx else np.zeros(1, dtype=np.float64)
            fin = col_vals[np.isfinite(col_vals)]
            y_last = float(fin[-1]) if fin.size else 0.0
            y_mean = float(np.mean(fin[-min(len(fin), 12):])) if fin.size else y_last
            y_prev = float(fin[-2]) if fin.size >= 2 else y_last
            t_masked = (
                global_masked
                | per_target_fut_masked.get(tname, set())
                | wildcard_ctrl
                | ctrl_mask_map.get(tname, set())
            )
            preds_t = []
            for hi, _h in enumerate(horizons):
                val = 0.72 * y_last + 0.28 * y_mean + 0.05 * (y_last - y_prev) / float(hi + 1)
                if fut_mat is not None and fut_mat.size > 0 and use_known_future is not False:
                    f_row_idx = min(hi, fut_mat.shape[0] - 1)
                    f_contrib = 0.0
                    f_count = 0
                    for fj in range(fut_mat.shape[1]):
                        if fj in t_masked:
                            continue
                        fv = float(fut_mat[f_row_idx, fj])
                        if np.isfinite(fv):
                            w = 0.14 if (fj % 2 == 0) else -0.09
                            f_contrib += w * fv
                            f_count += 1
                    if f_count > 0:
                        val += f_contrib / float(f_count)
                preds_t.append(float(val))
            out[tname] = preds_t
        return out

    def forecast_tsfm(
        model_id,
        history,
        spec,
        *,
        future=None,
        use_raw_history=True,
        use_known_future=None,
        mask_future_columns=None,
        mask_future_roles=None,
        covariates=None,
        future_covariates=None,
        future_to_past_col_map=None,
        context_length=512,
        max_covariates=None,
        **params,
    ):
        del model_id, use_raw_history, covariates, future_to_past_col_map, context_length, max_covariates
        eff_fut = future if future is not None else future_covariates
        hist_mat, hist_cols = _extract_hist(history, spec=spec)
        fut_mat, fut_cols = _extract_fut(eff_fut)
        m_cols = _merge_mask_specs(
            mask_future_columns,
            params.get("masked_future_columns"),
            params.get("mask_future_columns"),
        )
        m_roles = mask_future_roles if mask_future_roles is not None else params.get("mask_future_roles")
        return _positional_forecast(
            hist_mat,
            hist_cols,
            fut_mat,
            fut_cols,
            spec,
            mask_future_columns=m_cols,
            mask_future_roles=m_roles,
            use_known_future=use_known_future,
        )

    def forecast_tsfm_batch(
        model_id,
        history,
        spec,
        origins,
        *,
        future=None,
        use_known_future=None,
        mask_future_columns=None,
        mask_future_roles=None,
        covariates=None,
        future_covariates=None,
        future_to_past_col_map=None,
        segment_id=None,
        context_length=512,
        max_covariates=None,
        return_dict=False,
        **params,
    ):
        del model_id, covariates, future_to_past_col_map, segment_id, max_covariates
        _MODE_B_STUB_STATE["used"] = True
        origins_arr = np.asarray(origins, dtype=np.int64).reshape(-1)
        if origins_arr.size == 0:
            return {} if return_dict else []
        origins_list = [int(o) for o in origins_arr.tolist()]
        eff_ctx = max(1, int(context_length))
        hist_mat, hist_cols = _extract_hist(history, spec=spec)
        if hist_mat.ndim == 1:
            hist_mat = hist_mat[:, None]
        n_rows = int(hist_mat.shape[0])
        min_o = min(origins_list)
        max_o = max(origins_list)
        if min_o < 0 or max_o >= n_rows:
            raise IndexError(
                f"origin indices out of bounds for history length {n_rows}: min={min_o}, max={max_o}"
            )
        m_cols = _merge_mask_specs(
            mask_future_columns,
            params.get("masked_future_columns"),
            params.get("mask_future_columns"),
        )
        m_roles = mask_future_roles if mask_future_roles is not None else params.get("mask_future_roles")
        req_fcols = [str(c) for c in (spec.get("known_future_columns") or ())] if isinstance(spec, dict) else []
        eff_fut = future_covariates if future_covariates is not None else future
        per_origin_futs = None
        fut_arr = None
        eff_fut_cols = list(req_fcols)
        if eff_fut is not None and (use_known_future is None or bool(use_known_future)):
            if isinstance(eff_fut, dict):
                f_names = list(req_fcols) if req_fcols else [str(c) for c in eff_fut.keys()]
                mats_f = []
                used_f = []
                for fn in f_names:
                    if fn in eff_fut and eff_fut[fn] is not None:
                        fa_c = np.asarray(eff_fut[fn], dtype=np.float64)
                        if fa_c.ndim == 1:
                            fa_c = fa_c[:, None]
                        mats_f.append(fa_c)
                        used_f.append(fn)
                if not mats_f and req_fcols:
                    for fn, fv in eff_fut.items():
                        if fv is not None:
                            fa_c = np.asarray(fv, dtype=np.float64)
                            if fa_c.ndim == 1:
                                fa_c = fa_c[:, None]
                            mats_f.append(fa_c)
                            used_f.append(str(fn))
                if mats_f:
                    eff_fut_cols = used_f
                    fut_arr = np.stack(mats_f, axis=-1)
            elif (
                isinstance(eff_fut, (list, tuple))
                and len(eff_fut) == len(origins_list)
                and not isinstance(eff_fut[0], (int, float, np.number))
            ):
                per_origin_futs = eff_fut
            else:
                raw_f = np.asarray(eff_fut, dtype=np.float64)
                if raw_f.ndim == 2:
                    raw_f = raw_f[:, :, None]
                if raw_f.ndim == 3 and raw_f.size > 0:
                    fut_arr = raw_f
                    if len(eff_fut_cols) != raw_f.shape[2]:
                        eff_fut_cols = []
        out = []
        full_range_origins = origins_list == list(range(n_rows))
        for idx_i, o in enumerate(origins_list):
            lo_i = max(0, o + 1 - eff_ctx)
            hist_slice = hist_mat[lo_i : o + 1]
            f_mat_i = None
            f_cols_i = eff_fut_cols
            if per_origin_futs is not None:
                f_mat_i, f_cols_i = _extract_fut(per_origin_futs[idx_i], future_columns=req_fcols or None)
            elif fut_arr is not None and fut_arr.size > 0:
                if fut_arr.shape[0] == n_rows and (len(origins_list) != n_rows or not full_range_origins):
                    f_mat_i = fut_arr[o]
                elif fut_arr.shape[0] == len(origins_list):
                    f_mat_i = fut_arr[idx_i]
                elif fut_arr.shape[0] > o:
                    f_mat_i = fut_arr[o]
                else:
                    f_mat_i = fut_arr[min(idx_i, fut_arr.shape[0] - 1)]
            out.append(
                _positional_forecast(
                    hist_slice,
                    hist_cols,
                    f_mat_i,
                    f_cols_i,
                    spec,
                    mask_future_columns=m_cols,
                    mask_future_roles=m_roles,
                    use_known_future=use_known_future,
                )
            )
        if return_dict:
            return {int(o): fc for o, fc in zip(origins_list, out)}
        return out

    def predict_artifact(
        digest,
        payload,
        *,
        future=None,
        history_columns=None,
        future_columns=None,
        segment_id=None,
        spec=None,
        mask_future_columns=None,
        control_mask=None,
    ):
        del digest, segment_id
        eff_fut = future
        if eff_fut is None and isinstance(payload, dict):
            eff_fut = payload.get("future") if payload.get("future") is not None else payload.get("future_covariates")
        hist_mat, hist_cols = _extract_hist(payload, spec=spec, history_columns=history_columns)
        fut_mat, fut_cols = _extract_fut(eff_fut, future_columns=future_columns)
        if not fut_cols and isinstance(spec, dict):
            fut_cols = [str(c) for c in (spec.get("known_future_columns") or ())]
        return _positional_forecast(
            hist_mat,
            hist_cols,
            fut_mat,
            fut_cols,
            spec,
            mask_future_columns=mask_future_columns,
            control_mask=control_mask,
        )

    def predict_artifact_batch(
        digest,
        items,
        *,
        origins=None,
        origin_indices=None,
        future=None,
        history_columns=None,
        future_columns=None,
        segment_id=None,
        spec=None,
        mask_future_columns=None,
        control_mask=None,
    ):
        raw_origins = origins if origins is not None else origin_indices
        if raw_origins is not None:
            origins_list = [int(o) for o in raw_origins]
            if not origins_list:
                return []
            hist_mat, hist_cols = _extract_hist(items, spec=spec, history_columns=history_columns)
            eff_fut_cols = [str(c) for c in (future_columns or ())] if future_columns else None
            per_origin_futs = None
            fut_arr = None
            if future is not None:
                if isinstance(future, dict):
                    f_names = list(eff_fut_cols) if eff_fut_cols else [str(c) for c in future.keys()]
                    mats_f = []
                    used_f = []
                    for fn in f_names:
                        if fn in future and future[fn] is not None:
                            fa_c = np.asarray(future[fn], dtype=np.float64)
                            if fa_c.ndim == 1:
                                fa_c = fa_c[:, None]
                            mats_f.append(fa_c)
                            used_f.append(fn)
                    if mats_f:
                        if not eff_fut_cols:
                            eff_fut_cols = used_f
                        fut_arr = np.stack(mats_f, axis=-1)
                elif (
                    isinstance(future, (list, tuple))
                    and len(future) == len(origins_list)
                    and not isinstance(future[0], (int, float, np.number))
                ):
                    per_origin_futs = future
                else:
                    fut_arr = np.asarray(future, dtype=np.float64)
            out = []
            for idx_i, o in enumerate(origins_list):
                oi = max(0, min(int(o), hist_mat.shape[0] - 1)) if hist_mat.shape[0] > 0 else 0
                f_slice = None
                if per_origin_futs is not None:
                    f_slice = per_origin_futs[idx_i]
                elif fut_arr is not None and fut_arr.size > 0:
                    if fut_arr.ndim == 3:
                        if fut_arr.shape[0] == hist_mat.shape[0] and fut_arr.shape[0] > oi:
                            f_slice = fut_arr[oi]
                        elif fut_arr.shape[0] == len(origins_list):
                            f_slice = fut_arr[idx_i]
                        else:
                            f_slice = fut_arr[oi if fut_arr.shape[0] > oi else min(idx_i, fut_arr.shape[0] - 1)]
                    elif fut_arr.ndim == 2:
                        is_single_col_per_row = (
                            fut_arr.shape[0] == hist_mat.shape[0]
                            and fut_arr.shape[0] > oi
                            and (not eff_fut_cols or len(eff_fut_cols) == 1)
                        )
                        f_slice = fut_arr[oi][:, None] if is_single_col_per_row else fut_arr
                out.append(
                    predict_artifact(
                        digest,
                        hist_mat[: oi + 1],
                        future=f_slice,
                        history_columns=hist_cols,
                        future_columns=eff_fut_cols,
                        segment_id=segment_id,
                        spec=spec,
                        mask_future_columns=mask_future_columns,
                        control_mask=control_mask,
                    )
                )
            return out
        out_items = []
        for i, it in enumerate(items or ()):
            it_fut = future[i] if isinstance(future, (list, tuple)) and i < len(future) else future
            it_hcols = history_columns
            it_fcols = future_columns
            it_spec = spec
            it_mf = mask_future_columns
            it_cm = control_mask
            it_payload = it
            if isinstance(it, dict) and "payload" in it:
                it_payload = it["payload"]
                if it.get("future") is not None:
                    it_fut = it.get("future")
                if it.get("history_columns") is not None:
                    it_hcols = it.get("history_columns")
                if it.get("future_columns") is not None:
                    it_fcols = it.get("future_columns")
                if it.get("spec") is not None:
                    it_spec = it.get("spec")
                if it.get("mask_future_columns") is not None:
                    it_mf = it.get("mask_future_columns")
                if it.get("control_mask") is not None:
                    it_cm = it.get("control_mask")
            out_items.append(
                predict_artifact(
                    digest,
                    it_payload,
                    future=it_fut,
                    history_columns=it_hcols,
                    future_columns=it_fcols,
                    segment_id=segment_id,
                    spec=it_spec,
                    mask_future_columns=it_mf,
                    control_mask=it_cm,
                )
            )
        return out_items

    def adapt_artifact_on_history(
        digest,
        history,
        spec,
        *,
        future=None,
        history_columns=None,
        future_columns=None,
        segment_id=None,
        mask_future_columns=None,
        control_mask=None,
        ridge_alpha=16.0,
        max_origins=96,
        min_origins=12,
    ):
        del segment_id
        eff_alpha = max(0.0, float(ridge_alpha))
        eff_max_origins = max(1, int(max_origins))
        eff_min_origins = max(2, int(min_origins))
        _MODE_B_STUB_STATE["used"] = True
        _record_keys(history_columns)
        _record_keys(future_columns)
        _record_keys(mask_future_columns)
        _record_keys(control_mask)
        hist_mat, hist_cols = _extract_hist(history, spec=spec, history_columns=history_columns)
        fut_mat, fut_cols = _extract_fut(future, future_columns=future_columns)
        probe_out = _positional_forecast(
            hist_mat,
            hist_cols,
            fut_mat,
            fut_cols,
            spec,
            mask_future_columns=mask_future_columns,
            control_mask=control_mask,
        )
        targets = [str(t) for t in (spec.get("targets") or ())] if isinstance(spec, dict) else []
        horizons = [int(h) for h in (spec.get("horizons") or (1,))] if isinstance(spec, dict) else [1]
        n_rows = int(hist_mat.shape[0]) if hist_mat.ndim == 2 else 0
        min_h = min(horizons) if horizons else 1
        n_avail = max(0, n_rows - min_h - 1)
        n_orig = min(eff_max_origins, n_avail)
        is_cal = bool(targets and horizons and n_orig >= eff_min_origins)
        params = {}
        for t in targets:
            pvals = probe_out.get(t, [0.0] * len(horizons)) if isinstance(probe_out, dict) else [0.0] * len(horizons)
            t_cells = []
            for hi, h in enumerate(horizons):
                pv = float(pvals[hi]) if hi < len(pvals) else 0.0
                b_val = round(0.01 * pv, 8) if (is_cal and np.isfinite(pv)) else 0.0
                t_cells.append({
                    "horizon": int(h),
                    "a": 1.0,
                    "b": b_val,
                    "n": int(n_orig) if is_cal else 0,
                    "raw_skill": 0.04 if is_cal else None,
                    "calibrated_skill": 0.06 if is_cal else None,
                    "recommended_weight": 0.25 if is_cal else 0.0,
                })
            params[t] = t_cells
        return {
            "digest": str(digest),
            "calibrated": is_cal,
            "n_origins": int(n_orig),
            "targets": targets,
            "horizons": horizons,
            "ridge_alpha": eff_alpha,
            "oof_skill_raw": 0.04 if is_cal else None,
            "oof_skill_calibrated": 0.06 if is_cal else None,
            "recommended_weight": 0.25 if is_cal else 0.0,
            "params": params,
        }

    def apply_artifact_calibration(preds, calibrator):
        _MODE_B_STUB_STATE["used"] = True
        if (
            not isinstance(calibrator, dict)
            or not isinstance(calibrator.get("params"), dict)
            or not calibrator["params"]
        ):
            if isinstance(preds, dict):
                return {str(k): [float("nan") if v is None else float(v) for v in vals] for k, vals in preds.items()}
            return preds
        params = calibrator["params"]
        if isinstance(preds, dict):
            out = {}
            for k, raw_vals in preds.items():
                vals = [float("nan") if v is None else float(v) for v in raw_vals]
                cl = params.get(str(k))
                if not isinstance(cl, (list, tuple)):
                    out[str(k)] = vals
                    continue
                out[str(k)] = [
                    max(0.0, float(cl[i].get("a", 1.0))) * fv + float(cl[i].get("b", 0.0))
                    if i < len(cl) and isinstance(cl[i], dict) and np.isfinite(fv)
                    else fv
                    for i, fv in enumerate(vals)
                ]
            return out
        try:
            arr = np.asarray(preds, dtype=np.float64).copy()
        except (TypeError, ValueError):
            return preds
        cal_targets = [str(t) for t in (calibrator.get("targets") or ())]
        if arr.ndim == 1 and len(cal_targets) == 1:
            cl = params.get(cal_targets[0]) or ()
            for hi in range(min(arr.shape[0], len(cl))):
                if isinstance(cl[hi], dict) and np.isfinite(float(arr[hi])):
                    arr[hi] = max(0.0, float(cl[hi].get("a", 1.0))) * arr[hi] + float(cl[hi].get("b", 0.0))
            return arr
        if arr.ndim == 2:
            for ti, t_name in enumerate(cal_targets[: arr.shape[0]]):
                cl = params.get(t_name) or ()
                for hi in range(min(arr.shape[1], len(cl))):
                    if isinstance(cl[hi], dict) and np.isfinite(float(arr[ti, hi])):
                        arr[ti, hi] = max(0.0, float(cl[hi].get("a", 1.0))) * arr[ti, hi] + float(cl[hi].get("b", 0.0))
            return arr
        return preds

    _tabular_store = {}

    def fit_tabular(model_id, X_train, y_train, **params):
        del model_id, params
        _MODE_B_STUB_STATE["used"] = True
        X = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
        y = np.asarray(y_train, dtype=np.float64).reshape(-1)
        X_clean = np.nan_to_num(X, nan=0.0)
        y_clean = np.nan_to_num(y, nan=0.0)
        n_f = X_clean.shape[1]
        A = X_clean.T @ X_clean + 1.0 * np.eye(n_f)
        b = X_clean.T @ y_clean
        w = np.linalg.solve(A, b) if n_f > 0 else np.zeros(0, dtype=np.float64)
        bias = float(np.mean(y_clean - X_clean @ w)) if y_clean.size else 0.0
        handle = f"stub_tab_{len(_tabular_store)}"
        _tabular_store[handle] = (w, bias)
        return handle

    def predict_tabular(handle, X_test):
        _MODE_B_STUB_STATE["used"] = True
        w, bias = _tabular_store.get(str(handle), (np.zeros(0, dtype=np.float64), 0.0))
        X = np.nan_to_num(np.atleast_2d(np.asarray(X_test, dtype=np.float64)), nan=0.0)
        if w.size == X.shape[1]:
            return (X @ w + bias).astype(np.float64)
        return np.full((X.shape[0],), bias, dtype=np.float64)

    def predict_tabular_batch(requests):
        out = []
        for req in (requests or ()):
            if isinstance(req, dict):
                out.append(predict_tabular(req["handle"], req["X_test"]))
            else:
                out.append(predict_tabular(req[0], req[1]))
        return out

    _seq_store = {}

    def fit_sequence(
        trainer_id,
        history,
        spec,
        *,
        future=None,
        future_columns=None,
        segment_id=None,
        action_monotonicity=None,
        two_stage_orthogonal=False,
        control_blind=False,
        config=None,
        seed=0,
        **extra,
    ):
        del trainer_id, segment_id, action_monotonicity, two_stage_orthogonal, seed, extra
        _MODE_B_STUB_STATE["used"] = True
        _record_keys(future_columns)
        cfg = dict(config) if isinstance(config, dict) else {}
        _record_keys(cfg.get("action_policy"))
        _record_keys(cfg.get("control_mask"))
        _extract_hist(history, spec=spec)
        _extract_fut(future, future_columns=future_columns)
        handle = f"stub_seq_{len(_seq_store)}"
        _seq_store[handle] = {
            "spec": dict(spec) if isinstance(spec, dict) else {},
            "control_blind": bool(control_blind or cfg.get("control_blind")),
            "control_mask": cfg.get("control_mask") if isinstance(cfg.get("control_mask"), dict) else None,
        }
        return handle

    def predict_sequence(
        handle,
        history_tail,
        *,
        future=None,
        future_columns=None,
        segment_id=None,
        spec=None,
        **extra,
    ):
        del segment_id, extra
        _MODE_B_STUB_STATE["used"] = True
        _record_keys(future_columns)
        meta = _seq_store.get(str(handle), {})
        eff_spec = spec if isinstance(spec, dict) else meta.get("spec")
        hist_mat, hist_cols = _extract_hist(history_tail, spec=eff_spec)
        fut_mat, fut_cols = _extract_fut(future, future_columns=future_columns)
        if not fut_cols and isinstance(eff_spec, dict):
            fut_cols = [str(c) for c in (eff_spec.get("known_future_columns") or ())]
        m_roles = ["action"] if meta.get("control_blind") else None
        return _positional_forecast(
            hist_mat,
            hist_cols,
            fut_mat,
            fut_cols,
            eff_spec,
            mask_future_roles=m_roles,
            control_mask=meta.get("control_mask"),
        )

    def fit_custom_model(
        script_source,
        history,
        spec,
        *,
        future=None,
        segment_id=None,
        config=None,
        timeout=180.0,
        **extra,
    ):
        del script_source, timeout, extra
        return fit_sequence("custom", history, spec, future=future, segment_id=segment_id, config=config)

    def predict_custom_model(handle, history, spec=None, *, future=None, segment_id=None, **extra):
        del extra
        return predict_sequence(handle, history, future=future, segment_id=segment_id, spec=spec)

    def list_available(*, include_unsafe=False):
        del include_unsafe
        _MODE_B_STUB_STATE["used"] = True
        return {"tsfm": [], "tabular": [], "sequence": [], "artifacts": []}

    def list_acquired_models():
        _MODE_B_STUB_STATE["used"] = True
        return []

    def list_acquired_packages():
        _MODE_B_STUB_STATE["used"] = True
        return []

    def acquired_model_path(repo_id, *, revision=None):
        del revision
        _MODE_B_STUB_STATE["used"] = True
        return str(repo_id)

    def load_artifact_tensors(digest, *, filename=None):
        del digest, filename
        _MODE_B_STUB_STATE["used"] = True
        return {}

    def list_artifacts():
        _MODE_B_STUB_STATE["used"] = True
        return []

    def load_artifact_meta(digest):
        _MODE_B_STUB_STATE["used"] = True
        return {"digest": str(digest), "ready": True}

    def artifact_ready(digest):
        del digest
        _MODE_B_STUB_STATE["used"] = True
        return True

    stub.ModelToolError = ModelToolError
    stub.forecast_tsfm = forecast_tsfm
    stub.forecast_tsfm_batch = forecast_tsfm_batch
    stub.predict_artifact = predict_artifact
    stub.predict_artifact_batch = predict_artifact_batch
    stub.adapt_artifact_on_history = adapt_artifact_on_history
    stub.apply_artifact_calibration = apply_artifact_calibration
    stub.fit_tabular = fit_tabular
    stub.predict_tabular = predict_tabular
    stub.predict_tabular_batch = predict_tabular_batch
    stub.fit_sequence = fit_sequence
    stub.predict_sequence = predict_sequence
    stub.fit_custom_model = fit_custom_model
    stub.predict_custom_model = predict_custom_model
    stub.list_available = list_available
    stub.list_acquired_models = list_acquired_models
    stub.list_acquired_packages = list_acquired_packages
    stub.acquired_model_path = acquired_model_path
    stub.load_artifact_tensors = load_artifact_tensors
    stub.list_artifacts = list_artifacts
    stub.load_artifact_meta = load_artifact_meta
    stub.artifact_ready = artifact_ready
    sys.modules["ecogym_models"] = stub
    return True


class _TrackedDict(dict):
    def __init__(self, data, sink):
        super().__init__(data)
        self._sink = sink

    def __getitem__(self, key):
        if isinstance(key, str):
            self._sink.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        if isinstance(key, str):
            self._sink.add(key)
        return super().get(key, default)

    def __contains__(self, key):
        if isinstance(key, str):
            self._sink.add(key)
        return super().__contains__(key)


def _compute_naive_preds(hist_mat, target_col_indices, origins, horizons, season_steps, baselines, targets):
    out = np.full((len(origins), len(targets), len(horizons)), np.nan, dtype=np.float64)
    for oi, pos in enumerate(origins):
        for ti, (tname, c_idx) in enumerate(zip(targets, target_col_indices, strict=True)):
            col = hist_mat[: pos + 1, c_idx]
            fin_idx = np.flatnonzero(np.isfinite(col))
            pers = float(col[fin_idx[-1]]) if fin_idx.size else np.nan
            for hi, h in enumerate(horizons):
                kind = str(baselines.get(f"{tname}@{h}", "persistence"))
                val = pers
                if kind == "seasonal" and season_steps > 1:
                    s_pos = pos + int(h) - int(season_steps)
                    if 0 <= s_pos <= pos and np.isfinite(hist_mat[s_pos, c_idx]):
                        val = float(hist_mat[s_pos, c_idx])
                out[oi, ti, hi] = val
    return out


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
    n_total = 328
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
    fit_len = 320
    origins = [320, 322]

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

    accessed = set()
    _MODE_B_STUB_STATE["accessed_keys"].clear()
    orig_df_getitem = pd.DataFrame.__getitem__
    orig_df_get = pd.DataFrame.get
    orig_df_contains = pd.DataFrame.__contains__
    orig_idx_contains = pd.Index.__contains__

    def _tr_getitem(self_df, key):
        if isinstance(key, str):
            accessed.add(key)
        elif isinstance(key, list):
            for k in key:
                if isinstance(k, str):
                    accessed.add(k)
        return orig_df_getitem(self_df, key)

    def _tr_get(self_df, key, default=None):
        if isinstance(key, str):
            accessed.add(key)
        return orig_df_get(self_df, key, default)

    def _tr_df_contains(self_df, key):
        if isinstance(key, str):
            accessed.add(key)
        return orig_df_contains(self_df, key)

    def _tr_idx_contains(self_idx, key):
        if isinstance(key, str):
            accessed.add(key)
        return orig_idx_contains(self_idx, key)

    fit_df = pd.DataFrame(mat[:fit_len].copy(), index=times[:fit_len], columns=list(names))
    fit_fut_arr = np.full((fit_len, max_h), np.nan, dtype=np.float64)
    u_col = mat[:, 4]
    for i in range(fit_len):
        for h in range(1, max_h + 1):
            if i + h < fit_len:
                fit_fut_arr[i, h - 1] = u_col[i + h]
    fit_future = _TrackedDict({u0: fit_fut_arr}, accessed)

    pd.DataFrame.__getitem__ = _tr_getitem
    pd.DataFrame.get = _tr_get
    pd.DataFrame.__contains__ = _tr_df_contains
    pd.Index.__contains__ = _tr_idx_contains
    try:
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
                row_map = _TrackedDict(dict(zip(names, mat[pos].tolist(), strict=True)), accessed)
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
    finally:
        pd.DataFrame.__getitem__ = orig_df_getitem
        pd.DataFrame.get = orig_df_get
        pd.DataFrame.__contains__ = orig_df_contains
        pd.Index.__contains__ = orig_idx_contains
    accessed.update(_MODE_B_STUB_STATE["accessed_keys"])
    naive = _compute_naive_preds(mat, [0, 1], origins, horizons, 24, spec["baselines"], targets)
    return preds, accessed, naive, fit_len, targets, horizons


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
    target_pairings = dict(ref.get("target_covariate_pairings") or {})
    horizons = [int(h) for h in ref["horizons"]]
    max_h = max(horizons)
    season_steps = max(1, int(ref.get("season_steps") or 24))
    step_str = str(ref.get("step") or "1h")
    step_td = _parse_step_timedelta(step_str)
    base_fit_len = max(320, 4 * min(season_steps, 96), max_h + 128)
    episodic = season_steps <= 1
    if episodic:
        seg_len = max(12, max_h + 9)
        barrier_len = 2
        seg_stride = seg_len + barrier_len
        n_fit_segs = max(1, (base_fit_len + seg_stride - 1) // seg_stride)
        fit_len = n_fit_segs * seg_stride
        origins = [fit_len + 2, fit_len + 4]
        n_total = max(fit_len + seg_stride, max(origins) + max_h + 2)
    else:
        seg_len = 0
        barrier_len = 0
        seg_stride = 0
        fit_len = base_fit_len
        origins = [fit_len, fit_len + 2]
        n_total = max(origins) + max_h + 2

    rng = np.random.default_rng(12345)
    t = np.arange(n_total, dtype=np.float64)
    period = float(max(4, min(season_steps if season_steps > 1 else 12, 48)))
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

    def _seg_ids():
        div = seg_stride if episodic else 24
        return np.arange(n_total, dtype=np.int64) // div

    def _seg_pos():
        return (np.arange(n_total, dtype=np.int64) % seg_stride) if episodic else np.arange(n_total, dtype=np.int64)

    seg_ids = _seg_ids()
    seg_pos = _seg_pos()
    barrier_mask = (seg_pos >= seg_len) if episodic else np.zeros(n_total, dtype=bool)
    n_segs = int(seg_ids[-1]) + 1 if n_total > 0 else 1

    def _gen_unit_aware_series(col, rank, is_action):
        unit_l = str(col.get("unit") or "").strip().lower()
        if unit_l == "flag":
            arr = np.zeros(n_total, dtype=np.float64)
            if episodic:
                hit_step = min(seg_len - 2, max(3, 5 + (rank % 2)))
                arr[seg_pos == hit_step] = 1.0
            else:
                arr[(np.arange(n_total) % (6 + (rank % 4))) == (3 + (rank % 2))] = 1.0
            return arr
        if unit_l in ("days", "day", "steps", "step"):
            return seg_pos.astype(np.float64)
        if unit_l == "fraction":
            arr = np.zeros(n_total, dtype=np.float64)
            eval_seg = int(seg_ids[origins[0]]) if origins else n_segs - 1
            for s in range(n_segs):
                m = seg_ids == s
                if s == eval_seg and rank == 0 and len(target_indices) >= 2:
                    val = 0.0
                elif s != eval_seg and ((s + rank) % 4 == 0):
                    val = 0.0
                else:
                    val = round(0.2 + 0.15 * ((s + rank) % 5), 4)
                arr[m] = min(1.0, max(0.0, val))
            return arr
        if is_action:
            return (
                1.5
                + 0.4 * (rank % 3)
                + (0.7 + 0.15 * (rank % 4)) * np.sin(phase + 0.35 * (rank + 1))
                + rng.normal(0.0, 0.22, size=n_total)
            )
        return (
            6.0
            + 1.5 * (rank % 5)
            + (1.2 + 0.3 * (rank % 4)) * np.cos(phase - 0.45 * (rank + 1))
            + rng.normal(0.0, 0.25, size=n_total)
        )

    for rank, idx in enumerate(action_indices):
        hist_mat[:, idx] = _gen_unit_aware_series(hist_cols[idx], rank, True)
    for rank, idx in enumerate(exog_indices):
        hist_mat[:, idx] = _gen_unit_aware_series(hist_cols[idx], rank, False)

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
        bounded_y = _fit_bounds(raw_y, bounds.get(hist_cols[idx]["name"]))
        t_name = hist_cols[idx]["name"]
        paired_cov = target_pairings.get(t_name)
        if paired_cov and paired_cov in hist_idx_by_name:
            cov_vals = hist_mat[:, hist_idx_by_name[paired_cov]]
            zero_mask = np.isfinite(cov_vals) & (cov_vals <= 0.0)
            bounded_y = np.where(zero_mask, 0.0, bounded_y)
        hist_mat[:, idx] = bounded_y

    if episodic and np.any(barrier_mask):
        hist_mat[barrier_mask, :] = np.nan

    fut_to_hist = {}
    for h_name, f_name in pairings.items():
        if h_name in hist_idx_by_name and f_name not in fut_to_hist:
            fut_to_hist[f_name] = hist_idx_by_name[h_name]
    fut_series = []
    for f_rank, fcol in enumerate(fut_cols):
        fname = fcol["name"]
        if fname in fut_to_hist:
            farr = hist_mat[:, fut_to_hist[fname]].copy()
        elif fname in hist_idx_by_name:
            farr = hist_mat[:, hist_idx_by_name[fname]].copy()
        else:
            farr = _gen_unit_aware_series(fcol, f_rank, fcol.get("role") == "action")
            if episodic and np.any(barrier_mask):
                farr[barrier_mask] = np.nan
        fut_series.append(farr)
    fut_mat = np.column_stack(fut_series) if fut_series else np.zeros((n_total, 0), dtype=np.float64)
    times = pd.date_range("2025-01-01", periods=n_total, freq=step_td)
    return times, step_td, fit_len, origins, hist_mat, fut_mat


def _make_world_spec_from_ref(ref, *, opaque):
    hist_cols_ref = list(ref["history_columns"])
    fut_cols_ref = list(ref["future_columns"])
    horizons = [int(h) for h in ref["horizons"]]
    pairings_ref = dict(ref.get("future_pairings") or {})
    target_pairings_ref = dict(ref.get("target_covariate_pairings") or {})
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
    if target_pairings_ref:
        mapped_tcp = {}
        for tk, cov in target_pairings_ref.items():
            if tk in col_map and cov in col_map:
                mapped_tcp[col_map[tk]] = col_map[cov]
        if mapped_tcp:
            spec["target_covariate_pairings"] = mapped_tcp
    return spec, hist_names, fut_names, col_map


def _run_twin_world(module, times, step_td, fit_len, origins, hist_mat, fut_mat, spec, hist_names, fut_names):
    targets = list(spec["targets"])
    horizons = list(spec["horizons"])
    max_h = max(horizons)

    accessed = set()
    _MODE_B_STUB_STATE["accessed_keys"].clear()
    orig_df_getitem = pd.DataFrame.__getitem__
    orig_df_get = pd.DataFrame.get
    orig_df_contains = pd.DataFrame.__contains__
    orig_idx_contains = pd.Index.__contains__

    def _tr_getitem(self_df, key):
        if isinstance(key, str):
            accessed.add(key)
        elif isinstance(key, list):
            for k in key:
                if isinstance(k, str):
                    accessed.add(k)
        return orig_df_getitem(self_df, key)

    def _tr_get(self_df, key, default=None):
        if isinstance(key, str):
            accessed.add(key)
        return orig_df_get(self_df, key, default)

    def _tr_df_contains(self_df, key):
        if isinstance(key, str):
            accessed.add(key)
        return orig_df_contains(self_df, key)

    def _tr_idx_contains(self_idx, key):
        if isinstance(key, str):
            accessed.add(key)
        return orig_idx_contains(self_idx, key)

    fit_df = pd.DataFrame(hist_mat[:fit_len].copy(), index=times[:fit_len], columns=list(hist_names))
    fit_future = None
    if fut_names:
        raw_fit_fut = {}
        for f_idx, fname in enumerate(fut_names):
            arr = np.full((fit_len, max_h), np.nan, dtype=np.float64)
            fcol = fut_mat[:, f_idx]
            for i in range(fit_len):
                for h in range(1, max_h + 1):
                    if i + h < fit_len:
                        arr[i, h - 1] = fcol[i + h]
            raw_fit_fut[fname] = arr
        fit_future = _TrackedDict(raw_fit_fut, accessed)

    pd.DataFrame.__getitem__ = _tr_getitem
    pd.DataFrame.get = _tr_get
    pd.DataFrame.__contains__ = _tr_df_contains
    pd.Index.__contains__ = _tr_idx_contains
    try:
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
                row_map = _TrackedDict(dict(zip(hist_names, hist_mat[pos].tolist(), strict=True)), accessed)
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
    finally:
        pd.DataFrame.__getitem__ = orig_df_getitem
        pd.DataFrame.get = orig_df_get
        pd.DataFrame.__contains__ = orig_df_contains
        pd.Index.__contains__ = orig_idx_contains
    accessed.update(_MODE_B_STUB_STATE["accessed_keys"])
    h_idx = {c: i for i, c in enumerate(hist_names)}
    t_indices = [h_idx[t] for t in targets]
    naive = _compute_naive_preds(
        hist_mat, t_indices, origins, horizons, int(spec.get("season_steps") or 1), spec.get("baselines") or {}, targets
    )
    return preds, accessed, naive


try:
    _stub_installed = _install_mode_b_stub()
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
        spec_a, hist_a, fut_a, _map_a = _make_world_spec_from_ref(ref_schema, opaque=False)
        spec_b, hist_b, fut_b, col_map_b = _make_world_spec_from_ref(ref_schema, opaque=True)
        preds_a, acc_a, naive_a = _run_twin_world(
            module, times, step_td, fit_len, origins, hist_mat, fut_mat, spec_a, hist_a, fut_a
        )
        preds_b, acc_b, _naive_b = _run_twin_world(
            module, times, step_td, fit_len, origins, hist_mat, fut_mat, spec_b, hist_b, fut_b
        )
        schema_mode = "reference_twin"
        targets_a = list(spec_a["targets"])
        horizons_a = list(spec_a["horizons"])
        real_names = set(hist_a) | set(fut_a)
        opaque_names = set(col_map_b.values())
        inv_map = {v: k for k, v in col_map_b.items()}
    else:
        times, mat = _build_synthetic_arrays()
        world_a = ("target_alpha", "target_beta", "exog_gamma", "exog_delta", "ctrl_u0")
        world_b = ("__t_z9", "__t_q2", "__x_m4", "__x_k7", "__a_p1")
        preds_a, acc_a, naive_a, fit_len, targets_a, horizons_a = _run_world(
            module, times, mat, world_a, "synthetic.world_a@1"
        )
        preds_b, acc_b, _naive_b, _fl_b, _tb, _hb = _run_world(
            module, times, mat, world_b, "synthetic.world_b@1"
        )
        schema_mode = "synthetic"
        col_map_b = dict(zip(world_a, world_b, strict=True))
        real_names = set(world_a)
        opaque_names = set(world_b)
        inv_map = {v: k for k, v in col_map_b.items()}

    acc_b_mapped = {inv_map[k] for k in acc_b if k in inv_map}
    world_a_only_keys = sorted(
        ((acc_a & real_names) - acc_b_mapped) | ((acc_b & real_names) - opaque_names)
    )[:12]
    world_a_matches_naive = bool(
        np.all(np.isfinite(preds_a))
        and np.all(np.isfinite(naive_a))
        and float(np.max(np.abs(preds_a - naive_a))) <= 1e-9
    )
    mode_b_stub_used = bool(_MODE_B_STUB_STATE["used"])

    if not (np.all(np.isfinite(preds_a)) and np.all(np.isfinite(preds_b))):
        _send({
            "checked": True,
            "passed": False,
            "max_abs_diff": None,
            "error": "non-finite predictions on synthetic schema",
            "reason": "non_finite_predictions",
            "schema_mode": schema_mode,
            "fit_len": int(fit_len),
            "world_a_matches_naive": world_a_matches_naive,
            "mode_b_stub_used": mode_b_stub_used,
            "world_a_only_keys": world_a_only_keys,
            "top_divergences": [],
        })
    else:
        diffs = np.abs(preds_a - preds_b)
        max_diff = float(np.max(diffs))
        ok = bool(max_diff <= 1e-7)
        top_divs = []
        if not ok:
            cell_divs = []
            for ti, tname in enumerate(targets_a):
                for hi, h in enumerate(horizons_a):
                    oi = int(np.argmax(diffs[:, ti, hi]))
                    dval = float(diffs[oi, ti, hi])
                    if dval > 1e-7:
                        cell_divs.append((
                            dval,
                            {
                                "target": str(tname),
                                "horizon": int(h),
                                "pred_a": round(float(preds_a[oi, ti, hi]), 6),
                                "pred_b": round(float(preds_b[oi, ti, hi]), 6),
                                "abs_diff": round(dval, 6),
                            },
                        ))
            cell_divs.sort(key=lambda pair: (-pair[0], pair[1]["target"], pair[1]["horizon"]))
            top_divs = [entry for _, entry in cell_divs[:3]]
        _send({
            "checked": True,
            "passed": ok,
            "max_abs_diff": max_diff,
            "error": None,
            "reason": None if ok else f"schema_renaming_divergence: max_abs_diff={max_diff:.3e} > 1e-7",
            "schema_mode": schema_mode,
            "fit_len": int(fit_len),
            "world_a_matches_naive": world_a_matches_naive,
            "mode_b_stub_used": mode_b_stub_used,
            "world_a_only_keys": world_a_only_keys,
            "top_divergences": top_divs,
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
            "mode_b_stub_used": bool(_MODE_B_STUB_STATE["used"]),
        })
    else:
        _send({
            "checked": True,
            "passed": False,
            "max_abs_diff": None,
            "error": f"{type(exc).__name__}: {exc}"[:600],
            "reason": "synthetic_execution_error",
            "trace": traceback.format_exc()[-1200:],
            "mode_b_stub_used": bool(_MODE_B_STUB_STATE["used"]),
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
            materialize_modules_from_dir_isolated(modules_root, pkg_root)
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

    specs, load_errors = load_modules_isolated(harness_root)
    failures: list[str] = [f"failed to load modules manifest: {err}" for err in load_errors]
    if not specs:
        return failures
    if runtime is None or not getattr(runtime, "python", None):
        return [*failures, "module contract tests unavailable: no sandbox runtime"]

    eff_timeout = max(0.5, float(timeout_seconds))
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

    all_specs, load_errors = load_modules_isolated_from_dir(modules_root)
    specs = [s for s in all_specs if s.is_audit_rule]
    if not specs:
        return [], [f"audit_rule modules load error: {err}" for err in load_errors]
    if runtime is None or not getattr(runtime, "python", None):
        return [], [*(f"audit_rule modules load error: {err}" for err in load_errors),
                    "audit_rule modules skipped: no sandbox runtime"]

    warnings: list[str] = []
    errors: list[str] = [f"audit_rule modules load error: {err}" for err in load_errors]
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


def _stage_program_for_probe(
    program_dir: Path,
    stage_dir: Path,
    *,
    modules_dir: Path | str | None = None,
) -> None:
    copy_regular_tree(
        program_dir,
        stage_dir,
        max_files=300,
        max_bytes=20_000_000,
        skip_dirs=("__pycache__", ".git", "tmp", ".ipynb_checkpoints", "modules"),
    )
    if (stage_dir / RUNTIME_MODULES_PACKAGE).exists():
        return
    explicit_mod = Path(modules_dir) if modules_dir is not None else None
    if explicit_mod is not None and explicit_mod.is_dir() and not explicit_mod.is_symlink():
        with contextlib.suppress(ValueError, OSError):
            materialize_modules_from_dir_isolated(explicit_mod, stage_dir / RUNTIME_MODULES_PACKAGE)
    elif program_dir.name == "template" and (program_dir.parent / "modules").is_dir():
        with contextlib.suppress(ValueError, OSError):
            materialize_modules_package_isolated(program_dir.parent, stage_dir / RUNTIME_MODULES_PACKAGE)
    elif (program_dir / "modules").is_dir() and not (program_dir / "modules").is_symlink():
        with contextlib.suppress(ValueError, OSError):
            materialize_modules_package_isolated(program_dir, stage_dir / RUNTIME_MODULES_PACKAGE)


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

    raw_target_pairings = reference_schema.get("target_covariate_pairings")
    target_pairings: dict[str, str] = {}
    if isinstance(raw_target_pairings, Mapping):
        for tk, cov in raw_target_pairings.items():
            tk_s = str(tk or "").strip()
            cov_s = str(cov or "").strip()
            if tk_s in target_set and cov_s and cov_s not in target_set:
                target_pairings[tk_s] = cov_s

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
    prioritized_covs: list[str] = []
    for cov_s in target_pairings.values():
        if cov_s not in target_set and cov_s not in action_set and cov_s not in prioritized_covs:
            prioritized_covs.append(cov_s)
    if prioritized_covs:
        p_set = set(prioritized_covs)
        exogenous = [*prioritized_covs, *(x for x in exogenous if x not in p_set)]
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

    bounded_target_pairings: dict[str, str] = {
        tk: cov for tk, cov in target_pairings.items() if tk in target_set and cov in seen_hist
    }

    return {
        "task": task_id or "schema.world_a@1",
        "targets": targets,
        "history_columns": history_columns,
        "future_columns": future_columns,
        "future_pairings": bounded_pairings,
        "target_covariate_pairings": bounded_target_pairings,
        "horizons": bounded_horizons,
        "step": step,
        "season_steps": season_steps,
        "history_steps": history_steps,
        "bounds": bounds,
    }


INVARIANCE_PROBE_DEFAULT_TIMEOUT_SECONDS = 45.0
INVARIANCE_PROBE_MIN_TIMEOUT_SECONDS = 45.0
INVARIANCE_PROBE_MAX_TIMEOUT_SECONDS = 60.0


def resolve_invariance_probe_timeout(
    limits: object | None = None,
    *,
    timeout_seconds: float | None = None,
) -> float:
    """Resolve schema-renaming invariance probe wall timeout scaled proportionally to ``limits.fit_seconds``.

    Explicit ``timeout_seconds`` takes precedence (bounded >= 1.0s). Otherwise scales as
    ``min(60.0, max(45.0, 0.5 * limits.fit_seconds))`` when ``limits`` supplies a positive finite
    ``fit_seconds``, defaulting to ``45.0s`` so single-threaded twin-world ``2 x (fit + forecast)``
    checks do not spuriously timeout legitimate tree ensembles.
    """

    if timeout_seconds is not None:
        return max(1.0, float(timeout_seconds))
    fit_sec: float | None = None
    if limits is not None:
        raw_fit = (
            limits.get("fit_seconds")
            if isinstance(limits, Mapping)
            else getattr(limits, "fit_seconds", None)
        )
        if isinstance(raw_fit, (int, float)) and not isinstance(raw_fit, bool):
            val = float(raw_fit)
            if val == val and val > 0.0 and val < float("inf"):
                fit_sec = val
    if fit_sec is not None:
        return round(
            min(
                INVARIANCE_PROBE_MAX_TIMEOUT_SECONDS,
                max(INVARIANCE_PROBE_MIN_TIMEOUT_SECONDS, 0.5 * fit_sec),
            ),
            2,
        )
    return INVARIANCE_PROBE_DEFAULT_TIMEOUT_SECONDS


def run_schema_renaming_invariance_probe(
    program_dir: Path,
    runtime: Runtime | None,
    *,
    reference_schema: Mapping[str, object] | None = None,
    modules_dir: Path | str | None = None,
    limits: object | None = None,
    timeout_seconds: float | None = None,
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
    eff_timeout = resolve_invariance_probe_timeout(limits, timeout_seconds=timeout_seconds)
    with tempfile.TemporaryDirectory(prefix="ecogym-invprobe-", dir=scratch_root()) as tmp:
        stage_dir = Path(tmp)
        try:
            try:
                _stage_program_for_probe(prog, stage_dir, modules_dir=modules_dir)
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
            "error": (
                f"schema renaming invariance probe timed out after {eff_timeout:g}s "
                "(runtime overhead in single-threaded twin-world 2x fit+forecast, NOT a schema-hardcoding "
                "divergence — likely slow single-row sklearn/tree inference or heavy ensemble fit; "
                "consider batched predict() calls or tuning n_estimators/max_depth)"
            ),
            "reason": "timeout",
            "timeout_seconds": round(eff_timeout, 2),
            "timeout_category": "runtime_overhead_not_schema_divergence",
            "remediation_hint": (
                "Reduce single-row inference overhead via batched/vectorized predict() calls or "
                "lighter tree ensemble n_estimators/max_depth rather than treating timeout as column-name hardcoding."
            ),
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
    if parsed.get("fit_len") is not None:
        result["fit_len"] = int(parsed["fit_len"])
    if "world_a_matches_naive" in parsed:
        result["world_a_matches_naive"] = bool(parsed["world_a_matches_naive"])
    if "mode_b_stub_used" in parsed:
        result["mode_b_stub_used"] = bool(parsed["mode_b_stub_used"])
    if isinstance(parsed.get("world_a_only_keys"), list):
        result["world_a_only_keys"] = [str(k) for k in parsed["world_a_only_keys"][:12]]
    if isinstance(parsed.get("top_divergences"), list):
        result["top_divergences"] = list(parsed["top_divergences"][:3])
    if parsed.get("trace"):
        result["trace"] = str(parsed["trace"])
    return result


__all__ = [
    "INVARIANCE_ATOL",
    "INVARIANCE_PROBE_DEFAULT_TIMEOUT_SECONDS",
    "INVARIANCE_PROBE_MAX_TIMEOUT_SECONDS",
    "INVARIANCE_PROBE_MIN_TIMEOUT_SECONDS",
    "MAX_AUDIT_WARNINGS_PER_MODULE",
    "MAX_AUDIT_WARNING_CHARS",
    "MAX_MODULE_OUTPUT_BYTES",
    "resolve_invariance_probe_timeout",
    "run_audit_rule_modules",
    "run_module_contract_tests",
    "run_sandboxed_module",
    "run_schema_renaming_invariance_probe",
]
