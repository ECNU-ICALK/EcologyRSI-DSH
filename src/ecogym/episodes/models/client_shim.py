"""Generator and installer for the self-contained numpy-only ``ecogym_models`` client shim.

The generated module works transparently inside both execution sandboxes:
1. Judge sandbox (``ECOGYM_JUDGE_MODEL_RPC=1``): speaks ``causal_stream/3`` reverse RPC via
   ``_ecogym_judge_rpc`` and exchanges large tensors through ``run_dir/_ecogym_ipc/<id>.npz``.
2. Agent sandbox (``ECOGYM_MODEL_BROKER_URL`` + ``ECOGYM_MODEL_BROKER_API_TOKEN``): communicates
   with the host loopback HTTP broker submitting explicit visible arrays only.
"""

from __future__ import annotations

from pathlib import Path

from .broker import BROKER_AUTH_FILE_ENV, BROKER_TOKEN_ENV, BROKER_URL_ENV, IPC_DIRNAME

JUDGE_RPC_ENV = "ECOGYM_JUDGE_MODEL_RPC"
JUDGE_IPC_DIR_ENV = "ECOGYM_JUDGE_IPC_DIR"
JUDGE_SHIM_FILENAME = "_ecogym_models_shim.py"

_CLIENT_SHIM_SOURCE = f'''"""Unified Model-as-Tool client for EcologyRSI-DSH predictors and agent experiments.

Zero heavy dependencies (stdlib + numpy only). Automatically routes calls through:
- Judge reverse-RPC pipe + ``_ecogym_ipc/*.npz`` during sandboxed evaluation (Mode B).
- Authenticated loopback HTTP broker during interactive agent workspace experiments (Mode B).
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

JUDGE_RPC_ENV = {JUDGE_RPC_ENV!r}
JUDGE_IPC_DIR_ENV = {JUDGE_IPC_DIR_ENV!r}
BROKER_URL_ENV = {BROKER_URL_ENV!r}
BROKER_TOKEN_ENV = {BROKER_TOKEN_ENV!r}
BROKER_AUTH_FILE_ENV = {BROKER_AUTH_FILE_ENV!r}
ACQUIRED_MODELS_DIR_ENV = "ECOGYM_ACQUIRED_MODELS_DIR"
IPC_DIRNAME = {IPC_DIRNAME!r}
_INLINE_REQ_MAX_BYTES = 65536  # 64 KB raw nbytes cap for fast inline inference RPCs (zero .npz I/O)
_INLINE_REQ_MAX_JSON_BYTES = 262144
_INLINE_REQ_MAX_WIRE_BYTES = 327680
_COMPACT_WIRE_METHODS = frozenset({{"fit_tabular", "fit_sequence", "fit_custom_model", "predict_tabular"}})
_COMPACT_INLINE_REQ_MAX_BYTES = 1024  # keep fit_* / single predict_tabular control frames < 2 KB
_COMPACT_INLINE_REQ_MAX_JSON_BYTES = 1600
_COMPACT_INLINE_REQ_MAX_WIRE_BYTES = 1900
_STAGE_DENSE_CACHE_MAX = 8
_STAGE_DENSE_CACHE: dict[str, dict[str, Any]] = {{}}
_STAGE_DENSE_CACHE_STATS: dict[str, int] = {{"hits": 0, "misses": 0, "tables_loaded": 0}}
_MAX_TSFM_LOCAL_CACHE_ENTRIES = 8
_TSFM_STAGE_DENSE_CACHE: dict[str, dict[str, Any]] = {{}}
_TSFM_STAGE_DENSE_CACHE_STATS: dict[str, int] = {{
    "hits": 0,
    "misses": 0,
    "tables_loaded": 0,
    "local_tsfm_cache_hits": 0,
}}


def _clear_stage_dense_cache() -> None:
    _STAGE_DENSE_CACHE.clear()
    _STAGE_DENSE_CACHE_STATS["hits"] = 0
    _STAGE_DENSE_CACHE_STATS["misses"] = 0
    _STAGE_DENSE_CACHE_STATS["tables_loaded"] = 0


def _stage_dense_cache_stats() -> dict[str, int]:
    return dict(_STAGE_DENSE_CACHE_STATS)


def _clear_tsfm_stage_dense_cache() -> None:
    _TSFM_STAGE_DENSE_CACHE.clear()
    _TSFM_STAGE_DENSE_CACHE_STATS["hits"] = 0
    _TSFM_STAGE_DENSE_CACHE_STATS["misses"] = 0
    _TSFM_STAGE_DENSE_CACHE_STATS["tables_loaded"] = 0
    _TSFM_STAGE_DENSE_CACHE_STATS["local_tsfm_cache_hits"] = 0


def _tsfm_stage_dense_cache_stats() -> dict[str, int]:
    return dict(_TSFM_STAGE_DENSE_CACHE_STATS)


def _canonical_mask_future_columns(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        c = raw.strip()
        return [c] if c else []
    if isinstance(raw, (Sequence, set, frozenset)):
        return sorted({{str(c).strip() for c in raw if str(c).strip()}})
    return []


_ROLE_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")
_AUDIT_ROLE_TOKENS = frozenset({{
    "audit", "strata", "stratum", "outcome", "diagnostic", "diagnostics", "meta", "metadata", "eval", "evaluation",
}})
_TARGET_ROLE_TOKENS = frozenset({{"target", "targets", "response", "dependent"}})
_FORECAST_ROLE_TOKENS = frozenset({{
    "forecast", "forecasts", "forecasted", "prediction", "predictions", "predicted", "outlook", "nwp",
}})
_ACTION_ROLE_TOKENS = frozenset({{
    "action", "actions", "control", "controls", "controller", "actuator", "actuators", "setpoint", "setpoints",
    "intervention", "interventions", "treatment", "treatments", "command", "commands", "policy", "decision",
    "manipulation", "manipulated", "vip",
}})
_CALENDAR_ROLE_TOKENS = frozenset({{
    "calendar", "time", "temporal", "clock", "cyclical", "seasonal", "seasonality", "date",
}})
_ENVIRONMENT_ROLE_TOKENS = frozenset({{
    "environment", "environmental", "env", "weather", "forcing", "forcings", "driver", "drivers", "exogenous",
    "external", "ambient", "boundary", "climate", "meteo", "meteorological", "disturbance", "input", "inputs",
    "resource", "resources",
}})
_STATE_ROLE_TOKENS = frozenset({{
    "state", "states", "status", "stock", "stocks", "inventory", "level", "levels", "sensor", "observation",
    "observations", "internal", "endogenous", "population", "composition", "static",
}})


def _canonical_role(role: Any) -> str:
    if role is None:
        return "other"
    raw = str(role).strip().lower()
    if not raw:
        return "other"
    tokens = frozenset(tok for tok in _ROLE_TOKEN_SPLIT.split(raw) if tok)
    if not tokens:
        return "other"
    if tokens & _AUDIT_ROLE_TOKENS:
        return "audit"
    if tokens & _TARGET_ROLE_TOKENS:
        return "target"
    if tokens & _FORECAST_ROLE_TOKENS:
        return "forecast"
    if tokens & _ACTION_ROLE_TOKENS:
        return "action"
    if tokens & _CALENDAR_ROLE_TOKENS:
        return "calendar"
    if tokens & _ENVIRONMENT_ROLE_TOKENS:
        return "environment"
    if tokens & _STATE_ROLE_TOKENS:
        return "state"
    return "other"


def _resolve_masked_future_columns_spec(
    spec: Mapping[str, Any] | None,
    mask_future_columns: Any = None,
    mask_future_roles: Any = None,
    *,
    extra_masks: Sequence[Any] = (),
    candidate_future_cols: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, list[str]]]:
    """Resolve global or per-target ``mask_future_columns`` + ``mask_future_roles``.

    Returns ``(global_masked, per_target_masked)`` where ``global_masked`` contains columns
    masked for every target (safely droppable across all targets) and ``per_target_masked``
    maps individual target names to their additional target-specific masked future columns.
    """

    global_set: set[str] = set()
    target_sets: dict[str, set[str]] = {{}}
    for raw in (mask_future_columns, *extra_masks):
        if raw is None:
            continue
        if isinstance(raw, Mapping):
            for k, v in raw.items():
                tk = str(k or "").strip()
                if not tk:
                    continue
                cols_k = set(_canonical_mask_future_columns(v))
                if tk == "*":
                    global_set.update(cols_k)
                else:
                    target_sets.setdefault(tk, set()).update(cols_k)
        else:
            global_set.update(_canonical_mask_future_columns(raw))

    if mask_future_roles is not None:
        if isinstance(mask_future_roles, str):
            raw_roles = [mask_future_roles]
        elif isinstance(mask_future_roles, (Sequence, set, frozenset)):
            raw_roles = list(mask_future_roles)
        else:
            raw_roles = []
        target_roles = {{_canonical_role(r) for r in raw_roles if str(r or "").strip()}}
        raw_role_names = {{str(r).strip().lower() for r in raw_roles if str(r or "").strip()}}
        if target_roles or raw_role_names:
            role_by_col: dict[str, str] = {{}}
            known_fcols: list[str] = []
            pairings: dict[str, str] = {{}}
            if isinstance(spec, Mapping):
                for entry in spec.get("columns") or ():
                    if isinstance(entry, Mapping) and entry.get("name"):
                        role_by_col[str(entry["name"])] = str(entry.get("role") or "")
                for entry in spec.get("known_future_specs") or ():
                    if isinstance(entry, Mapping) and entry.get("name"):
                        fname = str(entry["name"])
                        known_fcols.append(fname)
                        if entry.get("role"):
                            role_by_col[fname] = str(entry["role"])
                for col in spec.get("known_future_columns") or ():
                    cname = str(col).strip()
                    if cname and cname not in known_fcols:
                        known_fcols.append(cname)
                raw_pairings = spec.get("future_pairings")
                if isinstance(raw_pairings, Mapping):
                    pairings = {{str(k): str(v) for k, v in raw_pairings.items()}}
            if candidate_future_cols:
                for col in candidate_future_cols:
                    cname = str(col).strip()
                    if cname and cname not in known_fcols:
                        known_fcols.append(cname)

            check_cols = known_fcols if known_fcols else list(role_by_col.keys())
            for cname in check_cols:
                raw_r = role_by_col.get(cname, "")
                if not raw_r and cname in pairings:
                    raw_r = role_by_col.get(pairings[cname], "")
                if not raw_r:
                    continue
                if _canonical_role(raw_r) in target_roles or str(raw_r).strip().lower() in raw_role_names:
                    global_set.add(cname)

    if not target_sets:
        return sorted(global_set), {{}}

    spec_targets = (
        [str(t).strip() for t in (spec.get("targets") or ()) if str(t).strip()]
        if isinstance(spec, Mapping)
        else []
    )
    if spec_targets:
        full_by_t = {{t: set(global_set) | target_sets.get(t, set()) for t in spec_targets}}
        common = set.intersection(*full_by_t.values())
        residual = {{
            t: sorted(full_by_t[t] - common)
            for t in sorted(spec_targets)
            if full_by_t[t] - common
        }}
        return sorted(common), residual

    residual = {{
        t: sorted(cols - global_set)
        for t, cols in sorted(target_sets.items())
        if cols - global_set
    }}
    return sorted(global_set), residual


def _pack_masked_future_columns_wire(
    global_masked: Sequence[str],
    per_target_masked: Mapping[str, Sequence[str]],
) -> list[str] | dict[str, list[str]] | None:
    g_list = sorted({{str(c).strip() for c in global_masked if str(c).strip()}})
    if not per_target_masked:
        return g_list if g_list else None
    g_set = set(g_list)
    packed: dict[str, list[str]] = {{}}
    if g_list:
        packed["*"] = g_list
    for t in sorted(per_target_masked):
        t_clean = str(t or "").strip()
        if not t_clean:
            continue
        cols_t = sorted(g_set | {{str(c).strip() for c in per_target_masked[t] if str(c).strip()}})
        if cols_t:
            packed[t_clean] = cols_t
    return packed if packed else None


def _resolve_masked_future_columns(
    spec: Mapping[str, Any] | None,
    mask_future_columns: Any = None,
    mask_future_roles: Any = None,
    *,
    candidate_future_cols: Sequence[str] | None = None,
) -> list[str]:
    global_masked, _ = _resolve_masked_future_columns_spec(
        spec,
        mask_future_columns,
        mask_future_roles,
        candidate_future_cols=candidate_future_cols,
    )
    return global_masked


def _canonical_control_mask(raw: Any) -> dict[str, list[str]]:
    if not isinstance(raw, Mapping):
        return {{}}
    out: dict[str, list[str]] = {{}}
    for k in sorted(raw, key=str):
        t_name = str(k or "").strip()
        if not t_name:
            continue
        v = raw[k]
        if v is None:
            out[t_name] = []
        elif isinstance(v, str):
            c = v.strip()
            out[t_name] = [c] if c else []
        elif isinstance(v, (Sequence, set, frozenset)):
            out[t_name] = sorted({{str(c).strip() for c in v if str(c).strip()}})
    return out


_STAGE_CACHE_ALLOWED_REQ_KEYS = frozenset({{
    "history_tail",
    "history",
    "values",
    "payload",
    "future",
    "future_covariates",
    "segment_id",
    "time",
    "_ecogym_inferred_time",
}})


def _origin_fingerprint(
    hist_tail: np.ndarray,
    fut_2d: np.ndarray | None,
    seg_tail: np.ndarray | None,
    time_tail: np.ndarray | None = None,
) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    arr_h = np.ascontiguousarray(hist_tail, dtype=np.float64)
    if np.isnan(arr_h).any():
        arr_h = arr_h.copy()
        arr_h[np.isnan(arr_h)] = np.nan
    h.update(b"H")
    h.update(str(arr_h.shape).encode("ascii"))
    h.update(arr_h.tobytes())
    if fut_2d is not None:
        arr_f = np.ascontiguousarray(fut_2d, dtype=np.float64)
        if arr_f.ndim == 1:
            arr_f = arr_f[:, None]
        if np.isnan(arr_f).any():
            arr_f = arr_f.copy()
            arr_f[np.isnan(arr_f)] = np.nan
        h.update(b"F")
        h.update(str(arr_f.shape).encode("ascii"))
        h.update(arr_f.tobytes())
    else:
        h.update(b"F0")
    if seg_tail is not None:
        arr_s = np.ascontiguousarray(seg_tail, dtype=np.int64).reshape(-1)
        h.update(b"S")
        h.update(str(arr_s.shape).encode("ascii"))
        h.update(arr_s.tobytes())
    else:
        h.update(b"S0")
    if time_tail is not None:
        arr_t = np.ascontiguousarray(time_tail, dtype=np.int64).reshape(-1)
        h.update(b"T")
        h.update(str(arr_t.shape).encode("ascii"))
        h.update(arr_t.tobytes())
    return h.digest()


def _tsfm_history_fp(arr: np.ndarray, context_length: int) -> str:
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    eff_ctx = max(1, int(context_length))
    if mat.shape[0] > eff_ctx:
        mat = mat[-eff_ctx:]
    mat = np.ascontiguousarray(mat, dtype=np.float64)
    if np.isnan(mat).any():
        mat = mat.copy()
        mat[np.isnan(mat)] = np.nan
    h = hashlib.blake2b(digest_size=16)
    h.update(b"TSFMH")
    h.update(str(mat.shape).encode("ascii"))
    h.update(mat.tobytes())
    return h.hexdigest()


def _tsfm_origin_fingerprint(
    hist_tail: np.ndarray,
    fut_2d: np.ndarray | None,
    seg_tail: np.ndarray | None = None,
) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    arr_h = np.ascontiguousarray(hist_tail, dtype=np.float64)
    if arr_h.ndim == 1:
        arr_h = arr_h[:, None]
    if np.isnan(arr_h).any():
        arr_h = arr_h.copy()
        arr_h[np.isnan(arr_h)] = np.nan
    h.update(b"TSFMH")
    h.update(str(arr_h.shape).encode("ascii"))
    h.update(arr_h.tobytes())
    if fut_2d is not None:
        arr_f = np.ascontiguousarray(fut_2d, dtype=np.float64)
        if arr_f.ndim == 1:
            arr_f = arr_f[:, None]
        if np.isnan(arr_f).any():
            arr_f = arr_f.copy()
            arr_f[np.isnan(arr_f)] = np.nan
        h.update(b"TSFMF")
        h.update(str(arr_f.shape).encode("ascii"))
        h.update(arr_f.tobytes())
    else:
        h.update(b"TSFMF0")
    if seg_tail is not None:
        arr_s = np.ascontiguousarray(seg_tail, dtype=np.int64).reshape(-1)
        h.update(b"TSFMS")
        h.update(str(arr_s.shape).encode("ascii"))
        h.update(arr_s.tobytes())
    else:
        h.update(b"TSFMS0")
    return h.digest()


def _tsfm_stage_cache_context_sig(
    model_id: str,
    spec: Mapping[str, Any] | None,
    hist_cols: Sequence[str],
    fut_cols: Sequence[str],
    mask_cols: Sequence[str],
    use_known_future: bool | None,
    context_length: int,
    has_future: bool,
    has_segment: bool,
    f2p_list: list[int] | None,
    extra_params: Mapping[str, Any],
    empty_future: bool = False,
    mask_cols_by_target: Mapping[str, Sequence[str]] | None = None,
) -> str:
    canonical_targets: list[str] = []
    canonical_horizons: list[int] = [1]
    spec_fields: dict[str, Any] = {{}}
    if isinstance(spec, Mapping) and spec:
        canonical_targets = [str(t) for t in (spec.get("targets") or ())]
        raw_h = spec.get("horizons")
        if raw_h:
            canonical_horizons = [int(h) for h in raw_h]
        for sk in (
            "step",
            "min_coverage",
            "columns",
            "known_future_columns",
            "known_future_specs",
            "future_pairings",
            "target_covariate_pairings",
            "exogenous_roles",
            "known_future_roles",
            "fill_age",
            "history_steps",
        ):
            if sk in spec:
                spec_fields[sk] = spec[sk]
    clean_extra = {{
        str(k): v
        for k, v in extra_params.items()
        if str(k) not in ("masked_future_columns", "mask_future_columns", "mask_future_roles", "future_columns")
    }}
    try:
        extra_digest = hashlib.sha256(
            json.dumps(
                {{"extra": clean_extra, "spec_fields": spec_fields}},
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()[:24]
    except Exception:
        extra_digest = hashlib.sha256(
            repr((sorted(clean_extra.items()), sorted(spec_fields.items()))).encode("utf-8")
        ).hexdigest()[:24]
    canon_pt_mask = {{
        str(k): sorted({{str(c) for c in v if str(c).strip()}})
        for k, v in sorted((mask_cols_by_target or {{}}).items())
        if v
    }}
    sig_obj: dict[str, Any] = {{
        "model_id": str(model_id),
        "targets": canonical_targets,
        "horizons": canonical_horizons,
        "mask_cols": sorted({{str(c) for c in mask_cols}}),
        "use_known_future": (None if use_known_future is None else bool(use_known_future)),
        "context_length": int(context_length),
        "hist_cols": [str(c) for c in hist_cols],
        "fut_cols": [str(c) for c in fut_cols],
        "has_future": bool(has_future),
        "empty_future": bool(empty_future),
        "has_segment": bool(has_segment),
        "f2p": f2p_list,
        "extra_options_digest": extra_digest,
    }}
    if canon_pt_mask:
        sig_obj["mask_cols_by_target"] = canon_pt_mask
    raw_sig = json.dumps(
        sig_obj,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:24]


def _stage_cache_context_sig(
    digest: str,
    spec: Mapping[str, Any] | None,
    hist_cols: Sequence[str],
    fut_cols: Sequence[str],
    mask_fcols: Sequence[str],
    ctrl_mask: Mapping[str, Sequence[str]],
    has_future: bool,
    has_segment: bool,
    has_time: bool = False,
) -> str:
    spec_sig = ""
    if isinstance(spec, Mapping) and spec:
        try:
            spec_sig = json.dumps(dict(spec), sort_keys=True, separators=(",", ":"), default=str)
        except Exception:
            spec_sig = repr(sorted(spec.items(), key=lambda kv: str(kv[0])))
    raw_sig = json.dumps(
        {{
            "digest": str(digest),
            "spec": spec_sig,
            "hist_cols": [str(c) for c in hist_cols],
            "fut_cols": [str(c) for c in fut_cols],
            "mask_fcols": list(mask_fcols),
            "ctrl_mask": {{str(k): list(v) for k, v in ctrl_mask.items()}},
            "has_future": bool(has_future),
            "has_segment": bool(has_segment),
            "has_time": bool(has_time),
        }},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:24]


class ModelToolError(RuntimeError):
    """Raised when a model-tool call fails or model tools are disabled."""

    def __init__(self, message: str, *, circuit_breaker: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.circuit_breaker = circuit_breaker


def _is_judge_mode() -> bool:
    return os.environ.get(JUDGE_RPC_ENV) == "1"


_STEP_RE = re.compile(r"^\\s*([0-9]+)\\s*([a-zA-Z]+)\\s*$")
_STEP_UNITS = {{
    "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
    "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
    "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
    "d": 86400, "day": 86400, "days": 86400,
    "w": 604800, "wk": 604800, "wks": 604800, "week": 604800, "weeks": 604800,
}}


def _parse_step_seconds(step: Any) -> int:
    m = _STEP_RE.match(str(step or "").strip())
    if m:
        n_val = int(m.group(1))
        u_val = _STEP_UNITS.get(m.group(2).lower())
        if n_val > 0 and u_val:
            return n_val * u_val
    return 3600


def _extract_dataframe_time_coords(obj: Any, spec: dict[str, Any] | None = None) -> np.ndarray | None:
    if obj is None or not (hasattr(obj, "columns") and hasattr(obj, "to_numpy")):
        return None
    idx = getattr(obj, "index", None)
    if idx is None:
        return None
    dtype = getattr(idx, "dtype", None)
    is_dt = (
        (isinstance(dtype, np.dtype) and np.issubdtype(dtype, np.datetime64))
        or (getattr(dtype, "kind", None) == "M")
        or ("datetime64" in str(dtype or ""))
    )
    dt_s: np.ndarray | None = None
    if is_dt:
        if getattr(idx, "tz", None) is not None and hasattr(idx, "tz_convert"):
            idx = idx.tz_convert("UTC").tz_localize(None)
        if hasattr(idx, "to_numpy"):
            dt_s = np.asarray(idx.to_numpy(dtype="datetime64[s]"), dtype=np.int64).reshape(-1)
        elif hasattr(idx, "asi8"):
            dt_s = (np.asarray(idx.asi8, dtype=np.int64) // 1_000_000_000).reshape(-1)
    elif dtype is None and hasattr(idx, "asi8"):
        dt_s = (np.asarray(idx.asi8, dtype=np.int64) // 1_000_000_000).reshape(-1)
    if dt_s is None:
        return None
    epoch_s = int(np.datetime64("1899-12-30T00:00", "s").astype(np.int64))
    step_s = _parse_step_seconds(spec.get("step") if isinstance(spec, Mapping) else "1h")
    return ((dt_s - epoch_s) // step_s).astype(np.int64)


def _is_records_sequence(obj: Any) -> bool:
    return (
        isinstance(obj, Sequence)
        and not isinstance(obj, (str, bytes, bytearray, np.ndarray))
        and len(obj) > 0
        and isinstance(obj[0], Mapping)
    )


def _try_numeric_array(val: Any) -> np.ndarray | None:
    if val is None or isinstance(val, (str, bytes, bytearray)):
        return None
    val_dtype = getattr(val, "dtype", None)
    if val_dtype is not None:
        dt_kind = getattr(val_dtype, "kind", None)
        dt_str = str(val_dtype).lower()
        if dt_kind in ("M", "m", "U", "S") or any(
            tok in dt_str for tok in ("datetime", "timedelta", "period", "string", "category")
        ):
            return None
    if hasattr(val, "to_numpy"):
        try:
            raw = np.asarray(val.to_numpy(dtype=np.float64, na_value=np.nan))
        except (TypeError, ValueError):
            try:
                raw = np.asarray(val.to_numpy())
            except Exception:
                raw = np.asarray(val)
    else:
        raw = np.asarray(val)
    if raw.dtype.kind in ("M", "m", "U", "S"):
        return None
    try:
        return np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None


def _try_numeric_1d(val: Any) -> np.ndarray | None:
    arr = _try_numeric_array(val)
    if arr is None:
        return None
    return arr.reshape(-1)


def _records_to_matrix_and_cols(
    records: Sequence[Mapping[str, Any]],
    *,
    requested_columns: Sequence[str] | None = None,
    extract_seg: bool = True,
) -> tuple[np.ndarray, list[str], np.ndarray | None]:
    n_rows = len(records)
    has_seg = extract_seg and any("segment_id" in rec for rec in records if isinstance(rec, Mapping))
    seg_arr: np.ndarray | None = None
    if has_seg:
        raw_seg = [rec.get("segment_id") if isinstance(rec, Mapping) else None for rec in records]
        seg_arr = _to_segment_id_array(raw_seg)
        if seg_arr.shape[0] != n_rows:
            seg_arr = None

    seen: set[str] = set()
    present_cols: list[str] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        for k in rec:
            sk = str(k)
            if sk == "segment_id" or sk in seen:
                continue
            seen.add(sk)
            present_cols.append(sk)

    if requested_columns:
        req = [str(c) for c in requested_columns if str(c) != "segment_id" and str(c) in seen]
        cols = req if req else present_cols
    else:
        cols = present_cols

    if not cols:
        return np.zeros((n_rows, 0), dtype=np.float64), [], seg_arr

    numeric_cols: list[str] = []
    col_arrays: list[np.ndarray] = []
    for col in cols:
        vec = np.full(n_rows, np.nan, dtype=np.float64)
        any_valid = False
        any_non_numeric = False
        for ri, rec in enumerate(records):
            if not isinstance(rec, Mapping) or col not in rec:
                continue
            val = rec[col]
            if val is None:
                continue
            if isinstance(val, (bool, np.bool_)):
                vec[ri] = 1.0 if val else 0.0
                any_valid = True
                continue
            if isinstance(val, (np.datetime64, np.timedelta64, bytes, bytearray)):
                any_non_numeric = True
                continue
            try:
                fv = float(val)
                vec[ri] = fv
                if math.isfinite(fv):
                    any_valid = True
            except (TypeError, ValueError):
                any_non_numeric = True
        if any_valid or not any_non_numeric:
            numeric_cols.append(col)
            col_arrays.append(vec)

    if not col_arrays:
        return np.zeros((n_rows, 0), dtype=np.float64), [], seg_arr
    return np.column_stack(col_arrays), numeric_cols, seg_arr


def _df_to_float64(obj: Any) -> np.ndarray:
    """Convert a DataFrame/Series slice to float64, mapping nullable pandas NA values to NaN."""

    try:
        return np.asarray(obj.to_numpy(dtype=np.float64, na_value=np.nan, copy=False), dtype=np.float64)
    except TypeError:
        return np.asarray(obj.to_numpy(dtype=np.float64, copy=False), dtype=np.float64)


def _to_numeric_matrix_with_cols(
    obj: Any,
    spec: dict[str, Any] | None = None,
    *,
    align_targets: bool = True,
    requested_columns: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    if isinstance(obj, np.ndarray):
        arr = obj.astype(np.float64, copy=False)
        cols_out = [str(c) for c in requested_columns] if requested_columns else []
        return (arr[:, None] if arr.ndim == 1 else arr), cols_out
    if _is_records_sequence(obj):
        mat, cols_out, _ = _records_to_matrix_and_cols(
            obj, requested_columns=requested_columns, extract_seg=False
        )
        if (
            align_targets
            and not requested_columns
            and spec
            and isinstance(spec.get("targets"), (list, tuple))
            and cols_out
        ):
            targets = [str(t) for t in spec["targets"] if str(t) in cols_out]
            rest = [c for c in cols_out if c not in targets]
            ordered = targets + rest
            if ordered != cols_out:
                cidx = {{c: i for i, c in enumerate(cols_out)}}
                mat = mat[:, [cidx[c] for c in ordered]]
                cols_out = ordered
        return mat, cols_out
    if hasattr(obj, "columns") and hasattr(obj, "to_numpy"):
        col_map = {{str(c): c for c in obj.columns}}
        raw_cols = list(col_map.keys())
        numeric_cols = [c for c in raw_cols if c != "segment_id"]
        if hasattr(obj, "select_dtypes"):
            try:
                numeric_cols = [
                    str(c)
                    for c in obj.select_dtypes(include=[np.number, "bool"]).columns
                    if str(c) != "segment_id"
                ]
            except Exception:
                numeric_cols = [c for c in raw_cols if c != "segment_id"]
        numeric_set = set(numeric_cols)
        target_set = (
            {{str(t) for t in spec["targets"] if str(t) != "segment_id"}}
            if (spec and isinstance(spec.get("targets"), (list, tuple)))
            else set()
        )
        allowed_set = numeric_set | (target_set & set(raw_cols))
        if requested_columns:
            req = [str(c) for c in requested_columns if str(c) != "segment_id"]
            keep = [c for c in req if c in allowed_set]
            if keep:
                return _df_to_float64(obj[[col_map[c] for c in keep]]), keep
            if (
                numeric_cols
                and len(req) == len(numeric_cols)
                and all(isinstance(col_map[c], (int, np.integer)) for c in numeric_cols)
            ):
                return _df_to_float64(obj[[col_map[c] for c in numeric_cols]]), req
        if spec and isinstance(spec.get("targets"), (list, tuple)):
            if align_targets:
                targets = [str(t) for t in spec["targets"] if str(t) in allowed_set]
                rest = [c for c in numeric_cols if c not in targets]
                ordered = targets + rest
                if not ordered:
                    n_rows = len(obj) if hasattr(obj, "__len__") else 0
                    return np.zeros((n_rows, 0), dtype=np.float64), []
                return _df_to_float64(obj[[col_map[c] for c in ordered]]), ordered
            preserved = [c for c in raw_cols if c in allowed_set]
            if not preserved:
                n_rows = len(obj) if hasattr(obj, "__len__") else 0
                return np.zeros((n_rows, 0), dtype=np.float64), []
            return _df_to_float64(obj[[col_map[c] for c in preserved]]), preserved
        if not numeric_cols:
            n_rows = len(obj) if hasattr(obj, "__len__") else 0
            return np.zeros((n_rows, 0), dtype=np.float64), []
        return _df_to_float64(obj[[col_map[c] for c in numeric_cols]]), numeric_cols
    if isinstance(obj, Mapping):
        if "values" in obj and (
            isinstance(obj.get("columns"), (list, tuple))
            or (
                isinstance(obj["values"], np.ndarray)
                and obj["values"].ndim == 2
                and (not spec or "values" not in (spec.get("targets") or ()))
            )
        ):
            vals_arr = np.asarray(obj["values"], dtype=np.float64)
            if vals_arr.ndim == 1:
                vals_arr = vals_arr[:, None]
            raw_cols = [str(c) for c in (obj.get("columns") or ())]
            if not raw_cols and spec and isinstance(spec.get("columns"), (list, tuple)):
                raw_cols = [
                    str(c["name"]) if isinstance(c, Mapping) and "name" in c else str(c)
                    for c in spec["columns"]
                ]
            if raw_cols and vals_arr.ndim == 2 and len(raw_cols) == vals_arr.shape[1]:
                keep_idx = [i for i, c in enumerate(raw_cols) if c != "segment_id"]
                keep_cols = [raw_cols[i] for i in keep_idx]
                mat = vals_arr[:, keep_idx]
                if requested_columns:
                    req = [str(c) for c in requested_columns if str(c) != "segment_id"]
                    cidx = {{c: i for i, c in enumerate(keep_cols)}}
                    picked = [c for c in req if c in cidx]
                    if picked:
                        return mat[:, [cidx[c] for c in picked]], picked
                if align_targets and not requested_columns and spec and isinstance(spec.get("targets"), (list, tuple)):
                    targets = [str(t) for t in spec["targets"] if str(t) in keep_cols]
                    rest = [c for c in keep_cols if c not in targets]
                    ordered = targets + rest
                    if ordered != keep_cols:
                        cidx = {{c: i for i, c in enumerate(keep_cols)}}
                        return mat[:, [cidx[c] for c in ordered]], ordered
                return mat, keep_cols
            cols_out = [str(c) for c in requested_columns] if requested_columns else raw_cols
            return vals_arr, cols_out
        key_map = {{str(k): k for k in obj.keys() if str(k) != "segment_id"}}
        if requested_columns:
            req = [str(c) for c in requested_columns if str(c) != "segment_id" and str(c) in key_map]
            cand_keys = req if req else list(key_map.keys())
        else:
            cand_keys = list(key_map.keys())
            if align_targets and spec and isinstance(spec.get("targets"), (list, tuple)):
                targets = [str(t) for t in spec["targets"] if str(t) in cand_keys]
                rest = [k for k in cand_keys if k not in targets]
                cand_keys = targets + rest
        valid_keys: list[str] = []
        cols_arr: list[np.ndarray] = []
        for sk in cand_keys:
            vec = _try_numeric_1d(obj[key_map[sk]])
            if vec is not None:
                valid_keys.append(sk)
                cols_arr.append(vec)
        if not cols_arr:
            return np.zeros((0, 0), dtype=np.float64), []
        return np.column_stack(cols_arr), valid_keys
    arr = np.asarray(obj, dtype=np.float64)
    cols_out = [str(c) for c in requested_columns] if requested_columns else []
    return (arr[:, None] if arr.ndim == 1 else arr), cols_out


def _to_numeric_matrix(obj: Any, spec: dict[str, Any] | None = None) -> np.ndarray:
    mat, _ = _to_numeric_matrix_with_cols(obj, spec)
    return mat


def _to_array(obj: Any) -> np.ndarray:
    if isinstance(obj, np.ndarray):
        return obj.astype(np.float64, copy=False)
    if hasattr(obj, "to_numpy"):
        return _df_to_float64(obj)
    return np.asarray(obj, dtype=np.float64)


def _to_future_array_with_cols(
    obj: Any,
    *,
    requested_columns: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    if isinstance(obj, np.ndarray):
        return (
            obj.astype(np.float64, copy=False),
            [str(c) for c in requested_columns] if requested_columns else [],
        )
    if _is_records_sequence(obj):
        mat, cols_out, _ = _records_to_matrix_and_cols(
            obj, requested_columns=requested_columns, extract_seg=False
        )
        return mat, cols_out
    if hasattr(obj, "columns") and hasattr(obj, "to_numpy"):
        return _to_numeric_matrix_with_cols(
            obj, align_targets=False, requested_columns=requested_columns
        )
    if isinstance(obj, Mapping):
        if "values" in obj and isinstance(obj.get("columns"), (list, tuple)):
            return _to_numeric_matrix_with_cols(
                obj, align_targets=False, requested_columns=requested_columns
            )
        key_map = {{str(k): k for k in obj.keys() if str(k) != "segment_id"}}
        if requested_columns:
            req = [str(c) for c in requested_columns if str(c) != "segment_id" and str(c) in key_map]
            cand_keys = req if req else list(key_map.keys())
        else:
            cand_keys = list(key_map.keys())
        valid_keys: list[str] = []
        raw_arrs: list[np.ndarray] = []
        for sk in cand_keys:
            arr = _try_numeric_array(obj[key_map[sk]])
            if arr is not None:
                valid_keys.append(sk)
                raw_arrs.append(arr)
        if not raw_arrs:
            return np.zeros((0, 0), dtype=np.float64), []
        if all(a.ndim == 2 for a in raw_arrs):
            shapes = {{a.shape for a in raw_arrs}}
            if len(shapes) != 1:
                raise ValueError(
                    f"future mapping 2D arrays must share identical (N, H) shape; got {{sorted(shapes)}}"
                )
            return np.stack(raw_arrs, axis=-1), valid_keys
        if any(a.ndim >= 2 for a in raw_arrs):
            dims = {{k: tuple(a.shape) for k, a in zip(valid_keys, raw_arrs)}}
            raise ValueError(
                f"future mapping contains inconsistent array ranks/shapes: {{dims}}"
            )
        return np.column_stack([a.reshape(-1) for a in raw_arrs]), valid_keys
    return (
        np.asarray(obj, dtype=np.float64),
        [str(c) for c in requested_columns] if requested_columns else [],
    )


_INT64_MIN_F = -9223372036854775808.0
_INT64_MAX_BOUND_F = 9223372036854775808.0
_INT64_MAX_I = 9223372036854775807
_FLOAT_DATA_ARRAY_KEYS = frozenset({{
    "X_test",
    "history_tail",
    "history",
    "values",
    "future",
    "future_covariates",
    "payload",
}})


def _is_segment_id_key(key: str) -> bool:
    return key == "segment_id" or key.startswith("segment_id_")


def _is_int_meta_key(key: str) -> bool:
    return key in ("time", "history_len", "_ecogym_inferred_time") or key.startswith(("time_", "history_len_"))


def _raw_array(obj: Any) -> np.ndarray:
    if isinstance(obj, np.ndarray):
        return obj
    if hasattr(obj, "to_numpy"):
        try:
            return np.asarray(obj.to_numpy())
        except Exception:
            return np.asarray(obj)
    return np.asarray(obj)


def _to_int_meta_array(obj: Any) -> np.ndarray:
    """Preserve or coerce integer metadata arrays (``time``, ``history_len``) as ``int64``."""

    arr = _raw_array(obj)
    if arr.size == 0:
        return arr.astype(np.int64, copy=False)
    if np.issubdtype(arr.dtype, np.integer):
        if arr.dtype == np.uint64:
            return arr.astype(np.int64) if int(np.max(arr)) <= _INT64_MAX_I else arr
        return arr.astype(np.int64, copy=False)
    if arr.dtype == np.bool_:
        return arr.astype(np.int64)
    if np.issubdtype(arr.dtype, np.floating):
        ok = (
            np.isfinite(arr)
            & (arr == np.trunc(arr))
            & (arr >= _INT64_MIN_F)
            & (arr < _INT64_MAX_BOUND_F)
        )
        if bool(np.all(ok)):
            return arr.astype(np.int64)
        return arr.astype(np.float64, copy=False)
    try:
        return np.asarray(arr, dtype=np.int64)
    except (TypeError, ValueError, OverflowError):
        return np.asarray(arr, dtype=np.float64)


def _to_artifact_array(key: str, obj: Any) -> np.ndarray:
    if _is_segment_id_key(key):
        return _to_segment_id_array(obj)
    if _is_int_meta_key(key):
        return _to_int_meta_array(obj)
    if key not in _FLOAT_DATA_ARRAY_KEYS:
        arr = _raw_array(obj)
        if np.issubdtype(arr.dtype, np.integer):
            if arr.dtype == np.uint64:
                return arr.astype(np.int64) if (arr.size == 0 or int(np.max(arr)) <= _INT64_MAX_I) else arr
            return arr.astype(np.int64, copy=False)
        if arr.dtype == np.bool_:
            return arr
    return _to_array(obj)


def _to_segment_id_array(obj: Any) -> np.ndarray:
    """Coerce a 1D ``segment_id`` sequence/array to ``int64``, mapping non-finite/None values to ``-1``."""

    if isinstance(obj, np.ndarray):
        arr = obj
    elif hasattr(obj, "to_numpy"):
        try:
            arr = np.asarray(obj.to_numpy())
        except Exception:
            arr = np.asarray(obj)
    else:
        arr = np.asarray(obj)

    flat = arr.reshape(-1)
    if flat.size == 0:
        return np.zeros(0, dtype=np.int64)
    if np.issubdtype(flat.dtype, np.integer) or flat.dtype == np.bool_:
        return flat.astype(np.int64, copy=False)
    if np.issubdtype(flat.dtype, np.floating):
        ok = np.isfinite(flat) & (flat >= _INT64_MIN_F) & (flat < _INT64_MAX_BOUND_F)
        return np.where(ok, flat, -1.0).astype(np.int64)
    out = np.empty(flat.shape[0], dtype=np.int64)
    for idx, val in enumerate(flat.tolist()):
        if val is None or type(val).__name__ == "NAType":
            out[idx] = -1
        elif isinstance(val, (bool, np.bool_, int, np.integer)):
            out[idx] = int(val)
        else:
            fval = float(val)
            out[idx] = int(fval) if (math.isfinite(fval) and _INT64_MIN_F <= fval < _INT64_MAX_BOUND_F) else -1
    return out


def _encode_npz_b64(arrays: dict[str, np.ndarray]) -> str:
    buf = io.BytesIO()
    clean = {{}}
    for k, v in arrays.items():
        arr = np.asarray(v)
        if arr.dtype == object:
            raise ModelToolError(f"object dtype array {{k!r}} is forbidden")
        clean[str(k)] = arr
    np.savez(buf, **clean)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_npz_b64(encoded: str) -> dict[str, np.ndarray]:
    buf = io.BytesIO(base64.b64decode(encoded.encode("ascii")))
    out: dict[str, np.ndarray] = {{}}
    with np.load(buf, allow_pickle=False) as loaded:
        for name in loaded.files:
            out[name] = loaded[name].copy()
    return out


def _decode_inline_array(raw: Any, shape: Any = None, dtype: Any = None) -> np.ndarray:
    dt = np.dtype(str(dtype)) if dtype else np.float64
    arr = np.asarray(raw, dtype=dt)
    if shape is not None:
        arr = arr.reshape(tuple(int(d) for d in shape))
    return arr


def _try_encode_inline_arrays(
    arrays: dict[str, np.ndarray],
    *,
    max_bytes: int | None = None,
    max_json_bytes: int | None = None,
) -> dict[str, dict[str, Any]] | None:
    """Encode small numeric arrays directly into RFC JSON (NaN -> None) to avoid per-call .npz disk I/O."""

    byte_cap = _INLINE_REQ_MAX_BYTES if max_bytes is None else int(max_bytes)
    json_cap = _INLINE_REQ_MAX_JSON_BYTES if max_json_bytes is None else int(max_json_bytes)
    total_bytes = 0
    encoded: dict[str, dict[str, Any]] = {{}}
    for k, v in arrays.items():
        arr = np.asarray(v)
        if arr.dtype == object:
            raise ModelToolError(f"object dtype array {{k!r}} is forbidden")
        total_bytes += int(arr.nbytes)
        if total_bytes >= byte_cap or np.issubdtype(arr.dtype, np.complexfloating):
            return None
        if np.issubdtype(arr.dtype, np.floating):
            if np.isinf(arr).any():
                return None
            if np.isnan(arr).any():
                def _clean(obj: Any) -> Any:
                    if isinstance(obj, list):
                        return [_clean(x) for x in obj]
                    if isinstance(obj, float) and math.isnan(obj):
                        return None
                    return obj

                data = _clean(arr.tolist())
            else:
                data = arr.tolist()
        elif np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
            data = arr.tolist()
        else:
            return None
        encoded[str(k)] = {{"data": data, "shape": list(arr.shape), "dtype": str(arr.dtype)}}
    if len(json.dumps(encoded, allow_nan=False).encode("utf-8")) > json_cap:
        return None
    return encoded


def _ipc_dir() -> Path:
    configured = os.environ.get(JUDGE_IPC_DIR_ENV, "").strip()
    path = Path(configured) if configured else Path.cwd() / IPC_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def _call_judge_rpc(
    method: str,
    payload: dict[str, Any],
    arrays: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    rpc = sys.modules.get("_ecogym_judge_rpc")
    if rpc is None or not callable(getattr(rpc, "call", None)):
        raise ModelToolError("judge reverse-RPC bridge (_ecogym_judge_rpc) is unavailable")

    ipc: Path | None = None
    req_path: Path | None = None
    wire_payload = dict(payload)
    try:
        if arrays:
            compact_wire = str(method) in _COMPACT_WIRE_METHODS
            max_b = _COMPACT_INLINE_REQ_MAX_BYTES if compact_wire else _INLINE_REQ_MAX_BYTES
            max_jb = _COMPACT_INLINE_REQ_MAX_JSON_BYTES if compact_wire else _INLINE_REQ_MAX_JSON_BYTES
            max_wb = _COMPACT_INLINE_REQ_MAX_WIRE_BYTES if compact_wire else _INLINE_REQ_MAX_WIRE_BYTES
            inline_req = _try_encode_inline_arrays(arrays, max_bytes=max_b, max_json_bytes=max_jb)
            use_inline = False
            if inline_req is not None:
                wire_payload["arrays_inline"] = inline_req
                if len(json.dumps(wire_payload, allow_nan=False).encode("utf-8")) <= max_wb:
                    use_inline = True
                else:
                    wire_payload.pop("arrays_inline", None)
            if not use_inline:
                ipc = _ipc_dir()
                fname = f"req_{{uuid.uuid4().hex[:12]}}.npz"
                req_path = ipc / fname
                clean = {{}}
                for k, v in arrays.items():
                    arr = np.asarray(v)
                    if arr.dtype == object:
                        raise ModelToolError(f"object dtype array {{k!r}} is forbidden")
                    clean[str(k)] = arr
                with req_path.open("wb") as stream:
                    np.savez(stream, **clean)
                wire_payload["ipc_file"] = fname

        resp = rpc.call(method, wire_payload)
        if not isinstance(resp, dict) or not resp.get("ok"):
            cb_meta = (
                resp.get("circuit_breaker")
                if isinstance(resp, dict) and resp.get("circuit_breaker_open")
                else None
            )
            err_text = str((resp or {{}}).get("error") or f"judge tool_call {{method!r}} failed")
            if cb_meta is not None and "[circuit_breaker_open]" not in err_text:
                err_text = f"[circuit_breaker_open] {{err_text}}"
            raise ModelToolError(err_text, circuit_breaker=cb_meta)

        result = dict(resp.get("result") or {{}})
        out_arrays: dict[str, np.ndarray] = {{}}
        resp_ipc_name = result.pop("result_ipc", None)
        if resp_ipc_name:
            if ipc is None:
                ipc = _ipc_dir()
            resp_path = ipc / str(resp_ipc_name)
            try:
                with np.load(resp_path, allow_pickle=False) as loaded:
                    for name in loaded.files:
                        out_arrays[name] = loaded[name].copy()
            finally:
                with contextlib.suppress(OSError):
                    resp_path.unlink()
        scache_meta = result.get("stage_dense_cache")
        if isinstance(scache_meta, Mapping) and scache_meta.get("ipc_file"):
            if ipc is None:
                ipc = _ipc_dir()
            scache_path = ipc / str(scache_meta["ipc_file"])
            try:
                with np.load(scache_path, allow_pickle=False) as loaded_sc:
                    for name in loaded_sc.files:
                        out_arrays[name] = loaded_sc[name].copy()
            finally:
                with contextlib.suppress(OSError):
                    scache_path.unlink()
        tscache_meta = result.get("tsfm_stage_dense_cache")
        if isinstance(tscache_meta, Mapping) and tscache_meta.get("ipc_file"):
            if result.get("ipc_file") == tscache_meta.get("ipc_file"):
                result.pop("ipc_file", None)
            if ipc is None:
                ipc = _ipc_dir()
            tscache_path = ipc / str(tscache_meta["ipc_file"])
            try:
                with np.load(tscache_path, allow_pickle=False) as loaded_tsc:
                    for name in loaded_tsc.files:
                        out_arrays[name] = loaded_tsc[name].copy()
            finally:
                with contextlib.suppress(OSError):
                    tscache_path.unlink()
        if "predictions_inline" in result and "predictions" not in out_arrays:
            out_arrays["predictions"] = _decode_inline_array(
                result.pop("predictions_inline"),
                result.pop("shape", None),
                result.pop("dtype", None),
            )
        return result, out_arrays
    finally:
        if req_path is not None and req_path.exists():
            with contextlib.suppress(OSError):
                req_path.unlink()


def _resolve_broker_credentials() -> tuple[str, str]:
    url = os.environ.get(BROKER_URL_ENV, "").strip().rstrip("/")
    token = os.environ.get(BROKER_TOKEN_ENV, "").strip()
    auth_file = os.environ.get(BROKER_AUTH_FILE_ENV, "").strip()
    if auth_file:
        try:
            raw = Path(auth_file).read_text(encoding="utf-8").strip()
            if raw:
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    file_tok = str(parsed.get(BROKER_TOKEN_ENV) or parsed.get("token") or "").strip()
                    file_url = str(parsed.get(BROKER_URL_ENV) or parsed.get("url") or "").strip().rstrip("/")
                    if file_tok:
                        token = file_tok
                    if file_url and not url:
                        url = file_url
                elif not token:
                    token = raw
        except OSError:
            pass
    return url, token


def _call_http_broker(
    method: str,
    payload: dict[str, Any],
    arrays: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    url, token = _resolve_broker_credentials()
    if not url or not token:
        raise ModelToolError(
            "ecogym_models is disabled (Mode A) or broker credentials are missing; "
            "enable model_tools_enabled=True to use model tools"
        )
    body: dict[str, Any] = {{"method": method, "payload": payload}}
    if arrays:
        body["arrays_npz_b64"] = _encode_npz_b64(arrays)
    raw = json.dumps(body, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(
        f"{{url}}/v1/rpc",
        data=raw,
        method="POST",
        headers={{
            "Content-Type": "application/json",
            "Authorization": f"Bearer {{token}}",
        }},
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        try:
            err_msg = json.loads(detail).get("error", detail)
        except ValueError:
            err_msg = detail
        raise ModelToolError(f"broker HTTP {{exc.code}}: {{err_msg}}") from None
    except Exception as exc:
        raise ModelToolError(f"broker HTTP call failed: {{type(exc).__name__}}: {{exc}}") from None

    if not parsed.get("ok"):
        raise ModelToolError(str(parsed.get("error") or f"broker call {{method!r}} failed"))
    result = dict(parsed.get("result") or {{}})
    out_arrays = _decode_npz_b64(parsed["arrays_npz_b64"]) if parsed.get("arrays_npz_b64") else {{}}
    if "predictions_inline" in result and "predictions" not in out_arrays:
        out_arrays["predictions"] = _decode_inline_array(
            result.pop("predictions_inline"),
            result.pop("shape", None),
            result.pop("dtype", None),
        )
    return result, out_arrays


def _dispatch(
    method: str,
    payload: dict[str, Any],
    arrays: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if _is_judge_mode():
        return _call_judge_rpc(method, payload, arrays)
    return _call_http_broker(method, payload, arrays)


def _restore_forecasts(raw: dict[str, Any]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {{}}
    for k, vals in raw.items():
        out[str(k)] = [float("nan") if v is None else float(v) for v in vals]
    return out


def forecast_tsfm(
    model_id: str,
    history: Any,
    spec: dict[str, Any],
    *,
    future: Any = None,
    use_raw_history: bool = True,
    use_known_future: bool | None = None,
    mask_future_columns: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
    mask_future_roles: Sequence[str] | None = None,
    covariates: Any = None,
    future_covariates: Any = None,
    future_to_past_col_map: Any = None,
    context_length: int = 512,
    max_covariates: int | None = None,
    **params: Any,
) -> dict[str, list[float]]:
    """Forecast targets using a pretrained Time Series Foundation Model.

    Accepts optional ``future`` as a first-class alias for ``future_covariates`` so templates can
    call ``forecast_tsfm(model_id, history, spec, future=future)`` seamlessly in both judge mode
    (preserving fast stage/probe dense warmup when ``future`` is unmodified) and array/HTTP mode.
    Pass ``mask_future_columns`` (either a global ``Sequence[str]`` or a per-target mapping
    ``{{target_name: [col, ...], "*": [default_col, ...]}}``) or ``mask_future_roles`` (e.g.
    ``mask_future_roles=["action"]``) to drop specific known-future columns cleanly inside the
    broker's batched dense stage warmup cache while keeping ``source="raw_history"`` (zero
    per-origin batch-1 GPU serialization).
    When ``use_known_future`` is ``None`` (the default), the broker automatically enables
    known-future covariates on tasks whose spec declares ``known_future_columns``. Pass
    ``use_known_future=False`` explicitly to force a past-only ablation.
    For multi-origin OOF calibration inside ``fit()``, prefer ``forecast_tsfm_batch(model_id,
    history, spec, origins, future=...)`` so all cache misses execute in ONE batched GPU forward pass.
    """

    wire_params = dict(params)
    if max_covariates is not None:
        wire_params["max_covariates"] = int(max_covariates)
    req_fcols = list(spec.get("known_future_columns") or ()) if isinstance(spec, dict) else None
    param_masked = wire_params.pop("masked_future_columns", None)
    param_mask_alt = wire_params.pop("mask_future_columns", None)
    param_roles_alt = wire_params.pop("mask_future_roles", None)
    extra_mask_sources = (param_masked, param_mask_alt)
    eff_roles = mask_future_roles if mask_future_roles is not None else param_roles_alt
    sorted_masked, per_target_masked = _resolve_masked_future_columns_spec(
        spec if isinstance(spec, Mapping) else None,
        mask_future_columns,
        eff_roles,
        extra_masks=extra_mask_sources,
        candidate_future_cols=req_fcols,
    )
    packed_mask = _pack_masked_future_columns_wire(sorted_masked, per_target_masked)
    if packed_mask is not None:
        wire_params["masked_future_columns"] = packed_mask

    if _is_judge_mode() and use_raw_history and covariates is None and future_covariates is None:
        raw_payload: dict[str, Any] = {{
            "model_id": str(model_id),
            "source": "raw_history",
            "context_length": int(context_length),
            "params": wire_params,
        }}
        if use_known_future is not None:
            raw_payload["use_known_future"] = bool(use_known_future)
        if isinstance(spec, dict) and spec:
            raw_payload["spec"] = dict(spec)
        raw_hmat: np.ndarray | None = None
        raw_hcols: list[str] = []
        sub_seg_cache: np.ndarray | None = None
        if history is not None:
            try:
                raw_hmat, raw_hcols = _to_numeric_matrix_with_cols(history, spec)
                if raw_hmat.ndim == 2 and raw_hmat.shape[0] > 0:
                    raw_payload["raw_history_len"] = int(raw_hmat.shape[0])
                    raw_payload["raw_history_fp"] = _tsfm_history_fp(raw_hmat, int(context_length))
                    raw_payload["allow_raw_fallback"] = True
                    sub_seg_cache = _extract_embedded_segment_id(
                        history, expected_len=int(raw_hmat.shape[0])
                    )
                else:
                    raw_hmat = None
            except Exception:
                raw_hmat = None
        raw_arrays: dict[str, np.ndarray] | None = None
        fcov_mat: np.ndarray | None = None
        fcov_cols: list[str] = []
        f2p_raw_list: list[int] | None = None
        caller_passed_future = False
        if future is not None and (use_known_future is None or bool(use_known_future)):
            fcov_mat, fcov_cols = _to_future_array_with_cols(future, requested_columns=req_fcols)
            if eff_roles is not None and fcov_cols:
                sorted_masked, per_target_masked = _resolve_masked_future_columns_spec(
                    spec if isinstance(spec, Mapping) else None,
                    mask_future_columns,
                    eff_roles,
                    extra_masks=extra_mask_sources,
                    candidate_future_cols=fcov_cols,
                )
                packed_mask = _pack_masked_future_columns_wire(sorted_masked, per_target_masked)
                if packed_mask is not None:
                    wire_params["masked_future_columns"] = packed_mask
                else:
                    wire_params.pop("masked_future_columns", None)
            if fcov_mat.size > 0:
                caller_passed_future = True
                raw_arrays = {{"future_covariates": fcov_mat}}
                if fcov_cols and "future_columns" not in wire_params:
                    wire_params["future_columns"] = fcov_cols
                if future_to_past_col_map is not None:
                    f2p_arr_raw = np.asarray(future_to_past_col_map, dtype=np.int32).reshape(-1)
                    raw_arrays["future_to_past_col_map"] = f2p_arr_raw
                    f2p_raw_list = [int(v) for v in f2p_arr_raw.tolist()]
            else:
                raw_payload["empty_future"] = True

        # Subprocess-local O(1) TSFM stage-dense cache (strictly causal: incorporates history tail,
        # unmasked future slice, segment_id, mask cols, targets, horizons, and extra options).
        tsfm_ctx_sig: str | None = None
        fp_fut_mat: np.ndarray | None = None
        fp_fcols: list[str] = []
        can_use_tsfm_local_cache = bool(
            raw_hmat is not None and raw_hmat.ndim == 2 and raw_hmat.shape[0] > 0
        )
        if can_use_tsfm_local_cache and caller_passed_future and fcov_mat is not None:
            mat_f = np.asarray(fcov_mat, dtype=np.float64)
            if mat_f.ndim == 1:
                mat_f = mat_f[:, None]
            if sorted_masked:
                if fcov_cols and len(fcov_cols) == mat_f.shape[-1]:
                    mask_set = set(sorted_masked)
                    keep_idx = [j for j, c in enumerate(fcov_cols) if c not in mask_set]
                    if keep_idx:
                        fp_fut_mat = np.ascontiguousarray(mat_f[:, keep_idx], dtype=np.float64)
                        fp_fcols = [fcov_cols[j] for j in keep_idx]
                    else:
                        fp_fut_mat = None
                        fp_fcols = []
                else:
                    can_use_tsfm_local_cache = False
            else:
                fp_fut_mat = mat_f
                fp_fcols = list(fcov_cols)

        if can_use_tsfm_local_cache and raw_hmat is not None:
            tsfm_ctx_sig = _tsfm_stage_cache_context_sig(
                str(model_id),
                spec if isinstance(spec, Mapping) else None,
                raw_hcols,
                fp_fcols,
                sorted_masked,
                use_known_future,
                int(context_length),
                caller_passed_future,
                sub_seg_cache is not None,
                f2p_raw_list,
                wire_params,
                empty_future=bool(raw_payload.get("empty_future", False)),
                mask_cols_by_target=per_target_masked,
            )
            eff_ctx_local = max(1, int(context_length))
            use_len_local = min(int(raw_hmat.shape[0]), eff_ctx_local)
            seg_sl_local = (
                sub_seg_cache[-use_len_local:]
                if (sub_seg_cache is not None and int(sub_seg_cache.shape[0]) >= use_len_local)
                else sub_seg_cache
            )
            origin_fp = _tsfm_origin_fingerprint(raw_hmat[-use_len_local:], fp_fut_mat, seg_sl_local)
            for c_key in reversed(list(_TSFM_STAGE_DENSE_CACHE.keys())):
                entry = _TSFM_STAGE_DENSE_CACHE.get(c_key)
                if entry is None or entry.get("ctx_sig") != tsfm_ctx_sig:
                    continue
                if bool(entry.get("has_segment", False)) != (sub_seg_cache is not None):
                    continue
                if bool(entry.get("caller_passed_future", False)) != caller_passed_future:
                    continue
                # Strict causal safety: never serve local cache when future=None while broker used stage_future.
                if not caller_passed_future and bool(entry.get("has_future", True)):
                    continue
                row_fc = entry["lookup"].get(origin_fp)
                if row_fc is not None:
                    _TSFM_STAGE_DENSE_CACHE.pop(c_key, None)
                    _TSFM_STAGE_DENSE_CACHE[c_key] = entry
                    _TSFM_STAGE_DENSE_CACHE_STATS["hits"] += 1
                    _TSFM_STAGE_DENSE_CACHE_STATS["local_tsfm_cache_hits"] += 1
                    targets_c = entry["targets"]
                    return {{
                        str(t): [
                            float("nan") if not math.isfinite(float(v)) else float(v)
                            for v in row_fc[ti].tolist()
                        ]
                        for ti, t in enumerate(targets_c)
                    }}
            _TSFM_STAGE_DENSE_CACHE_STATS["misses"] += 1
            raw_payload["accept_tsfm_stage_cache"] = True
            raw_payload["caller_has_segment_id"] = sub_seg_cache is not None
            known_tsfm_keys = [
                str(ent.get("broker_cache_key") or "")
                for ent in _TSFM_STAGE_DENSE_CACHE.values()
                if ent.get("ctx_sig") == tsfm_ctx_sig and ent.get("broker_cache_key")
            ]
            if known_tsfm_keys:
                raw_payload["known_tsfm_stage_cache_keys"] = known_tsfm_keys

        result, out_tsfm = _dispatch("forecast_tsfm", raw_payload, raw_arrays)
        if not result.get("raw_history_mismatch"):
            tscache_meta = result.get("tsfm_stage_dense_cache")
            if (
                tsfm_ctx_sig is not None
                and isinstance(tscache_meta, Mapping)
                and "tsfm_stage_fps" in out_tsfm
                and "tsfm_stage_forecasts" in out_tsfm
            ):
                broker_has_fut = bool(tscache_meta.get("has_future", False))
                if caller_passed_future or not broker_has_fut:
                    fps_arr = np.asarray(out_tsfm["tsfm_stage_fps"], dtype=np.uint8)
                    fc_arr = np.asarray(out_tsfm["tsfm_stage_forecasts"], dtype=np.float64)
                    broker_sc_key = str(tscache_meta.get("cache_key") or "")
                    sc_targets = [str(t) for t in (tscache_meta.get("targets") or ())]
                    if (
                        broker_sc_key
                        and sc_targets
                        and fps_arr.ndim == 2
                        and fps_arr.shape[1] == 16
                        and fc_arr.shape[0] == fps_arr.shape[0]
                    ):
                        lookup_map: dict[bytes, np.ndarray] = {{
                            fps_arr[i].tobytes(): fc_arr[i] for i in range(int(fps_arr.shape[0]))
                        }}
                        local_key = f"{{broker_sc_key}}@{{tsfm_ctx_sig}}"
                        _TSFM_STAGE_DENSE_CACHE.pop(local_key, None)
                        _TSFM_STAGE_DENSE_CACHE[local_key] = {{
                            "ctx_sig": tsfm_ctx_sig,
                            "broker_cache_key": broker_sc_key,
                            "stage_fingerprint": broker_sc_key,
                            "context_length": int(context_length),
                            "has_future": broker_has_fut,
                            "caller_passed_future": caller_passed_future,
                            "has_segment": bool(tscache_meta.get("has_segment_id", False)),
                            "targets": sc_targets,
                            "horizons": [int(h) for h in (tscache_meta.get("horizons") or (1,))],
                            "lookup": lookup_map,
                        }}
                        while len(_TSFM_STAGE_DENSE_CACHE) > _MAX_TSFM_LOCAL_CACHE_ENTRIES:
                            oldest_k = next(iter(_TSFM_STAGE_DENSE_CACHE))
                            _TSFM_STAGE_DENSE_CACHE.pop(oldest_k, None)
                        _TSFM_STAGE_DENSE_CACHE_STATS["tables_loaded"] += 1
            return _restore_forecasts(result["forecasts"])

    hist_mat, hist_cols = _to_numeric_matrix_with_cols(history, spec)
    if hist_cols and "history_columns" not in wire_params:
        wire_params["history_columns"] = list(hist_cols)
    arrays: dict[str, np.ndarray] = {{"history": hist_mat}}
    if covariates is not None:
        arrays["covariates"] = _to_numeric_matrix(covariates)
    eff_future = future_covariates if future_covariates is not None else future
    if eff_future is not None and (use_known_future is None or bool(use_known_future)):
        fcov_mat, fcov_cols = _to_future_array_with_cols(eff_future, requested_columns=req_fcols)
        if eff_roles is not None and fcov_cols:
            sorted_masked, per_target_masked = _resolve_masked_future_columns_spec(
                spec if isinstance(spec, Mapping) else None,
                mask_future_columns,
                eff_roles,
                extra_masks=extra_mask_sources,
                candidate_future_cols=fcov_cols,
            )
            packed_mask = _pack_masked_future_columns_wire(sorted_masked, per_target_masked)
            if packed_mask is not None:
                wire_params["masked_future_columns"] = packed_mask
            else:
                wire_params.pop("masked_future_columns", None)
        f2p_arr = (
            np.asarray(future_to_past_col_map, dtype=np.int32).reshape(-1)
            if future_to_past_col_map is not None
            else None
        )
        if fcov_mat.size > 0 and sorted_masked and fcov_cols:
            mask_set = set(sorted_masked)
            if fcov_mat.ndim == 1:
                fcov_mat = fcov_mat[:, None]
            keep_idx = [
                j for j in range(fcov_mat.shape[-1])
                if not (j < len(fcov_cols) and fcov_cols[j] in mask_set)
            ]
            if keep_idx:
                fcov_mat = np.ascontiguousarray(fcov_mat[..., keep_idx], dtype=np.float64)
                fcov_cols = [fcov_cols[j] for j in keep_idx if j < len(fcov_cols)]
                if f2p_arr is not None and f2p_arr.size >= max(keep_idx) + 1:
                    f2p_arr = np.asarray(f2p_arr[keep_idx], dtype=np.int32)
            else:
                fcov_mat = np.zeros((0, 0), dtype=np.float64)
                fcov_cols = []
                f2p_arr = None
        if fcov_mat.size > 0:
            arrays["future_covariates"] = fcov_mat
            if fcov_cols:
                wire_params["future_columns"] = fcov_cols
            if f2p_arr is not None:
                arrays["future_to_past_col_map"] = f2p_arr
            elif covariates is None and hist_cols and fcov_cols:
                pairings = (spec.get("future_pairings") or {{}}) if isinstance(spec, dict) else {{}}
                h_idx = {{str(c): i for i, c in enumerate(hist_cols)}}
                inferred = [h_idx.get(str(pairings.get(c, c)), -1) for c in fcov_cols]
                if any(idx >= 0 for idx in inferred):
                    arrays["future_to_past_col_map"] = np.asarray(inferred, dtype=np.int32)
        else:
            wire_params.pop("future_columns", None)
    result, _ = _dispatch(
        "forecast_tsfm",
        {{
            "model_id": str(model_id),
            "source": "array",
            "spec": dict(spec),
            "context_length": int(context_length),
            "params": wire_params,
        }},
        arrays,
    )
    return _restore_forecasts(result["forecasts"])


def forecast_tsfm_batch(
    model_id: str,
    history: Any,
    spec: dict[str, Any],
    origins: Sequence[int] | np.ndarray,
    *,
    future: Any = None,
    use_known_future: bool | None = None,
    mask_future_columns: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
    mask_future_roles: Sequence[str] | None = None,
    covariates: Any = None,
    future_covariates: Any = None,
    future_to_past_col_map: Any = None,
    segment_id: Any = None,
    context_length: int = 512,
    max_covariates: int | None = None,
    return_dict: bool = False,
    **params: Any,
) -> list[dict[str, list[float]]] | dict[int, dict[str, list[float]]]:
    """Batched strictly-causal OOF TSFM forecasting over ``origins`` in ONE batched GPU call.

    Each 0-based origin ``o`` in ``origins`` sees strictly ``history[max(0, o + 1 - context_length) : o + 1]``
    (rows ``> max(origins)`` are never transmitted or accessed). Checks the broker's per-origin
    ``eff_cache`` for every origin, batches all unique cache misses into ONE GPU worker call using
    the same batched ``predict_quantiles`` path as stage warmup, writes back per-origin cache
    entries (interoperable with single-origin ``forecast_tsfm``), and returns forecasts aligned to
    ``origins`` (a ``list`` by default, or ``{{origin: forecasts}}`` when ``return_dict=True``).

    Accepts ``future`` in any of:
    - ``dict[col_name, 2D (T, H) or (N, H) array]`` (the exact ``future`` passed into ``fit()``),
    - 3D ``(T, H, F)`` or ``(N, H, F)`` array, or
    - sequence of ``N`` per-origin future DataFrames / dicts / 2D arrays.
    Pass ``mask_future_columns`` (global ``Sequence[str]`` or per-target mapping
    ``{{target_name: [col, ...], "*": [default_col, ...]}}``) or ``mask_future_roles`` (e.g.
    ``mask_future_roles=["action"]``) for global or per-target masked batched OOF calibration.
    """

    origins_arr = np.asarray(origins, dtype=np.int64).reshape(-1)
    if origins_arr.size == 0:
        return {{}} if return_dict else []

    eff_ctx = max(1, int(context_length))
    wire_params = dict(params)
    if max_covariates is not None:
        wire_params["max_covariates"] = int(max_covariates)
    req_fcols = list(spec.get("known_future_columns") or ()) if isinstance(spec, Mapping) else None
    param_masked = wire_params.pop("masked_future_columns", None)
    param_mask_alt = wire_params.pop("mask_future_columns", None)
    param_roles_alt = wire_params.pop("mask_future_roles", None)
    extra_mask_sources = (param_masked, param_mask_alt)
    eff_roles = mask_future_roles if mask_future_roles is not None else param_roles_alt
    sorted_masked, per_target_masked = _resolve_masked_future_columns_spec(
        spec if isinstance(spec, Mapping) else None,
        mask_future_columns,
        eff_roles,
        extra_masks=extra_mask_sources,
        candidate_future_cols=req_fcols,
    )
    packed_mask = _pack_masked_future_columns_wire(sorted_masked, per_target_masked)
    if packed_mask is not None:
        wire_params["masked_future_columns"] = packed_mask

    hist_mat, hist_cols = _to_numeric_matrix_with_cols(history, spec)
    if hist_mat.ndim == 1:
        hist_mat = hist_mat[:, None]
    if hist_mat.ndim != 2 or hist_mat.shape[0] <= 0:
        raise ModelToolError(
            f"forecast_tsfm_batch requires non-empty 2D history, got {{hist_mat.shape}}"
        )
    n_rows = int(hist_mat.shape[0])
    min_o = int(np.min(origins_arr))
    max_o = int(np.max(origins_arr))
    if min_o < 0 or max_o >= n_rows:
        raise IndexError(
            f"origin indices out of bounds for history length {{n_rows}}: min={{min_o}}, max={{max_o}}"
        )
    lo_row = max(0, min_o + 1 - eff_ctx)
    hi_row = max_o + 1
    rebased_origins = (origins_arr - lo_row).astype(np.int64)
    if hist_cols and "history_columns" not in wire_params:
        wire_params["history_columns"] = list(hist_cols)

    arrays: dict[str, np.ndarray] = {{
        "history": np.ascontiguousarray(hist_mat[lo_row:hi_row], dtype=np.float64),
        "origin_indices": rebased_origins,
    }}
    eff_seg = (
        _to_segment_id_array(segment_id)
        if segment_id is not None
        else _extract_embedded_segment_id(history, expected_len=n_rows)
    )
    if eff_seg is not None:
        if eff_seg.shape[0] != n_rows:
            raise ModelToolError(
                f"segment_id length ({{eff_seg.shape[0]}}) must match history rows ({{n_rows}})"
            )
        arrays["segment_id"] = np.ascontiguousarray(eff_seg[lo_row:hi_row], dtype=np.int64)

    if covariates is not None:
        cov_arr = _to_array(covariates)
        if cov_arr.ndim == 1:
            cov_arr = cov_arr[:, None]
        if cov_arr.ndim == 2:
            if cov_arr.shape[0] < hi_row:
                raise ModelToolError(
                    f"2D covariates rows ({{cov_arr.shape[0]}}) shorter than max(origins)+1 ({{hi_row}})"
                )
            arrays["covariates"] = np.ascontiguousarray(cov_arr[lo_row:hi_row], dtype=np.float64)
        elif cov_arr.ndim == 3:
            if cov_arr.shape[0] != int(origins_arr.size):
                raise ModelToolError(
                    f"3D covariates leading dim ({{cov_arr.shape[0]}}) must match len(origins) ({{origins_arr.size}})"
                )
            arrays["covariates"] = np.ascontiguousarray(cov_arr, dtype=np.float64)
        else:
            raise ModelToolError(f"unsupported covariates rank {{cov_arr.ndim}}")

    eff_future = future_covariates if future_covariates is not None else future
    if eff_future is not None and (use_known_future is None or bool(use_known_future)):
        n_orig = int(origins_arr.size)
        fcov_cols: list[str] = []
        raw_f3: np.ndarray
        future_is_per_origin_list = False
        if isinstance(eff_future, Mapping):
            f_names = list(req_fcols) if req_fcols else [str(c) for c in eff_future.keys()]
            mats_f: list[np.ndarray] = []
            used_f: list[str] = []
            for fn in f_names:
                if fn not in eff_future:
                    continue
                fa_c = _to_array(eff_future[fn])
                if fa_c.ndim == 1:
                    fa_c = fa_c[:, None]
                mats_f.append(fa_c)
                used_f.append(fn)
            if not mats_f and req_fcols:
                for fn in eff_future.keys():
                    fa_c = _to_array(eff_future[fn])
                    if fa_c.ndim == 1:
                        fa_c = fa_c[:, None]
                    mats_f.append(fa_c)
                    used_f.append(str(fn))
            if mats_f:
                fcov_cols = used_f
                raw_f3 = np.stack(mats_f, axis=-1)
            else:
                raw_f3 = np.zeros((0, 0, 0), dtype=np.float64)
        elif (
            isinstance(eff_future, (list, tuple))
            and len(eff_future) == n_orig
            and n_orig > 0
            and not isinstance(eff_future[0], (int, float, np.number))
        ):
            per_o_f: list[np.ndarray] = []
            for f_item in eff_future:
                fa_i, fc_i = _to_future_array_with_cols(f_item, requested_columns=req_fcols)
                if fc_i and not fcov_cols:
                    fcov_cols = fc_i
                arr_i = np.asarray(fa_i, dtype=np.float64)
                if arr_i.ndim == 1:
                    arr_i = arr_i[:, None]
                per_o_f.append(arr_i)
            raw_f3 = np.stack(per_o_f, axis=0)
            future_is_per_origin_list = True
        else:
            raw_f3 = _to_array(eff_future)
            if raw_f3.ndim == 2:
                raw_f3 = raw_f3[:, :, None]
            if req_fcols and raw_f3.ndim == 3 and len(req_fcols) == raw_f3.shape[2]:
                fcov_cols = list(req_fcols)

        if raw_f3.ndim == 3 and raw_f3.shape[0] > 0 and raw_f3.shape[1] > 0 and raw_f3.shape[2] > 0:
            if future_is_per_origin_list:
                fcov_3d = np.ascontiguousarray(raw_f3, dtype=np.float64)
            elif raw_f3.shape[0] == n_rows and (
                n_orig != n_rows or not np.array_equal(origins_arr, np.arange(n_rows))
            ):
                fcov_3d = np.ascontiguousarray(raw_f3[origins_arr], dtype=np.float64)
            elif raw_f3.shape[0] == n_orig:
                fcov_3d = np.ascontiguousarray(raw_f3, dtype=np.float64)
            elif raw_f3.shape[0] >= hi_row:
                fcov_3d = np.ascontiguousarray(raw_f3[origins_arr], dtype=np.float64)
            else:
                raise ModelToolError(
                    f"future leading dimension ({{raw_f3.shape[0]}}) must match len(origins) ({{n_orig}}) "
                    f"or history rows ({{n_rows}})"
                )
            if eff_roles is not None and fcov_cols:
                sorted_masked, per_target_masked = _resolve_masked_future_columns_spec(
                    spec if isinstance(spec, Mapping) else None,
                    mask_future_columns,
                    eff_roles,
                    extra_masks=extra_mask_sources,
                    candidate_future_cols=fcov_cols,
                )
                packed_mask = _pack_masked_future_columns_wire(sorted_masked, per_target_masked)
                if packed_mask is not None:
                    wire_params["masked_future_columns"] = packed_mask
                else:
                    wire_params.pop("masked_future_columns", None)
            f2p_arr = (
                np.asarray(future_to_past_col_map, dtype=np.int32).reshape(-1)
                if future_to_past_col_map is not None
                else None
            )
            if sorted_masked and fcov_cols:
                mask_set = set(sorted_masked)
                keep_idx = [
                    j for j in range(fcov_3d.shape[2])
                    if not (j < len(fcov_cols) and fcov_cols[j] in mask_set)
                ]
                if keep_idx:
                    fcov_3d = np.ascontiguousarray(fcov_3d[:, :, keep_idx], dtype=np.float64)
                    fcov_cols = [fcov_cols[j] for j in keep_idx if j < len(fcov_cols)]
                    if f2p_arr is not None and f2p_arr.size >= max(keep_idx) + 1:
                        f2p_arr = np.asarray(f2p_arr[keep_idx], dtype=np.int32)
                else:
                    fcov_3d = np.zeros((0, 0, 0), dtype=np.float64)
                    fcov_cols = []
                    f2p_arr = None
            if fcov_3d.size > 0:
                arrays["future_covariates"] = fcov_3d
                if fcov_cols:
                    wire_params["future_columns"] = fcov_cols
                if f2p_arr is not None:
                    arrays["future_to_past_col_map"] = f2p_arr
                elif covariates is None and hist_cols and fcov_cols:
                    pairings = (spec.get("future_pairings") or {{}}) if isinstance(spec, Mapping) else {{}}
                    h_idx = {{str(c): i for i, c in enumerate(hist_cols)}}
                    inferred = [h_idx.get(str(pairings.get(c, c)), -1) for c in fcov_cols]
                    if any(idx >= 0 for idx in inferred):
                        arrays["future_to_past_col_map"] = np.asarray(inferred, dtype=np.int32)
            else:
                wire_params.pop("future_columns", None)

    result, _ = _dispatch(
        "forecast_tsfm_batch",
        {{
            "model_id": str(model_id),
            "spec": dict(spec),
            "context_length": eff_ctx,
            "params": wire_params,
            "future_aligned_to_origins": True,
        }},
        arrays,
    )
    restored = [_restore_forecasts(fc) for fc in (result.get("forecasts_batch") or [])]
    if return_dict:
        return {{int(o): fc for o, fc in zip(origins_arr.tolist(), restored)}}
    return restored


def fit_tabular(
    model_id: str,
    X_train: Any,
    y_train: Any,
    *,
    action_monotonicity: list[list[int | None]] | list[int | None] | None = None,
    config: dict[str, Any] | None = None,
    seed: int = 0,
) -> str:
    """Fit a tabular foundation model or tabular trainer in the host broker; returns an opaque handle."""

    eff_cfg = dict(config or {{}})
    if action_monotonicity is not None:
        eff_cfg["action_monotonicity"] = action_monotonicity
    result, _ = _dispatch(
        "fit_tabular",
        {{"model_id": str(model_id), "config": eff_cfg, "seed": int(seed)}},
        {{"X_train": _to_array(X_train), "y_train": _to_array(y_train)}},
    )
    return str(result["handle"])


def predict_tabular(handle: str, X_test: Any) -> np.ndarray:
    """Predict with a previously fitted tabular model handle."""

    _res, out = _dispatch("predict_tabular", {{"handle": str(handle)}}, {{"X_test": _to_array(X_test)}})
    return out["predictions"]


def predict_tabular_batch(requests: Any) -> list[np.ndarray]:
    """Predict with multiple fitted tabular handles in one IPC round-trip.

    Accepts a sequence of ``(handle, X_test)`` pairs or ``{{"handle": ..., "X_test": ...}}`` dicts.
    Returns a list of prediction arrays matching the input order.
    """

    items: list[tuple[str, np.ndarray]] = []
    for item in requests:
        if isinstance(item, dict):
            if "handle" not in item or "X_test" not in item:
                raise ModelToolError("predict_tabular_batch dict item must contain 'handle' and 'X_test'")
            items.append((str(item["handle"]), _to_array(item["X_test"])))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            items.append((str(item[0]), _to_array(item[1])))
        else:
            raise ModelToolError("predict_tabular_batch items must be (handle, X_test) pairs")
    if not items:
        return []
    if len(items) == 1:
        return [predict_tabular(items[0][0], items[0][1])]
    handles = [h for h, _ in items]
    arrays = {{f"X_{{i}}": x for i, (_, x) in enumerate(items)}}
    res, out = _dispatch("predict_tabular_batch", {{"handles": handles}}, arrays)
    inline_batch = res.get("predictions_inline_batch")
    if isinstance(inline_batch, list):
        return [
            _decode_inline_array(entry.get("data"), entry.get("shape"), entry.get("dtype"))
            for entry in inline_batch
        ]
    count = int(res.get("count", len(items)))
    return [out[f"pred_{{i}}"] for i in range(count)]


def fit_sequence(
    trainer_id: str,
    history: Any,
    spec: dict[str, Any],
    *,
    future: Any = None,
    future_columns: list[str] | tuple[str, ...] | None = None,
    segment_id: Any = None,
    action_monotonicity: list[list[int | None]] | list[int | None] | None = None,
    two_stage_orthogonal: bool = False,
    control_blind: bool = False,
    config: dict[str, Any] | None = None,
    seed: int = 0,
) -> str:
    """Fit a sequence/SciML trainer strictly on causal history (and optional known future); returns a handle."""

    hist_mat, hist_cols = _to_numeric_matrix_with_cols(history, spec)
    arrays: dict[str, np.ndarray] = {{"history": hist_mat}}
    eff_cfg = dict(config or {{}})
    if action_monotonicity is not None:
        eff_cfg["action_monotonicity"] = action_monotonicity
    if two_stage_orthogonal:
        eff_cfg["two_stage_orthogonal"] = True
    if control_blind:
        eff_cfg["control_blind"] = True
    payload: dict[str, Any] = {{
        "trainer_id": str(trainer_id),
        "spec": dict(spec),
        "config": eff_cfg,
        "seed": int(seed),
    }}
    if hist_cols:
        payload["history_columns"] = hist_cols
    if future is not None:
        fut_arr, eff_fut_cols = _to_future_array_with_cols(future, requested_columns=future_columns)
        arrays["future"] = fut_arr
        if eff_fut_cols:
            payload["future_columns"] = eff_fut_cols
    elif future_columns:
        payload["future_columns"] = [str(c) for c in future_columns]
    if segment_id is not None:
        arrays["segment_id"] = _to_segment_id_array(segment_id)
    else:
        inferred_seg = _extract_embedded_segment_id(history, expected_len=int(hist_mat.shape[0]))
        if inferred_seg is not None:
            arrays["segment_id"] = inferred_seg
    result, _ = _dispatch("fit_sequence", payload, arrays)
    return str(result["handle"])


def predict_sequence(
    handle: str,
    history_tail: Any,
    *,
    future: Any = None,
    future_columns: list[str] | tuple[str, ...] | None = None,
    segment_id: Any = None,
    spec: dict[str, Any] | None = None,
) -> dict[str, list[float]]:
    """Predict multi-horizon target forecasts from a fitted sequence handle."""

    payload: dict[str, Any] = {{"handle": str(handle)}}
    if spec is not None:
        payload["spec"] = dict(spec)
    hist_mat, hist_cols = _to_numeric_matrix_with_cols(history_tail, spec)
    arrays: dict[str, np.ndarray] = {{"history_tail": hist_mat}}
    if hist_cols:
        payload["history_columns"] = hist_cols
    if future is not None:
        fut_arr, eff_fut_cols = _to_future_array_with_cols(future, requested_columns=future_columns)
        arrays["future"] = fut_arr
        if eff_fut_cols:
            payload["future_columns"] = eff_fut_cols
    elif future_columns:
        payload["future_columns"] = [str(c) for c in future_columns]
    if segment_id is not None:
        arrays["segment_id"] = _to_segment_id_array(segment_id)
    else:
        inferred_seg = _extract_embedded_segment_id(history_tail, expected_len=int(hist_mat.shape[0]))
        if inferred_seg is not None:
            arrays["segment_id"] = inferred_seg
    result, _ = _dispatch("predict_sequence", payload, arrays)
    return _restore_forecasts(result["forecasts"])


def fit_custom_model(
    script_source: str,
    history: Any,
    spec: dict[str, Any],
    *,
    future: Any = None,
    segment_id: Any = None,
    config: dict[str, Any] | None = None,
    timeout: float = 180.0,
) -> str:
    """Train an agent-designed model strictly on causal history/future in a no-network GPU sandbox."""

    hist_mat, hist_cols = _to_numeric_matrix_with_cols(history, spec)
    arrays: dict[str, np.ndarray] = {{"history": hist_mat}}
    payload: dict[str, Any] = {{
        "script_source": str(script_source),
        "spec": dict(spec),
        "config": dict(config or {{}}),
        "timeout": float(timeout),
    }}
    if hist_cols:
        payload["history_columns"] = hist_cols
    if future is not None:
        fut_arr, fut_cols = _to_future_array_with_cols(future)
        arrays["future"] = fut_arr
        if fut_cols:
            payload["future_columns"] = fut_cols
    if segment_id is not None:
        arrays["segment_id"] = _to_segment_id_array(segment_id)
    else:
        inferred_seg = _extract_embedded_segment_id(history, expected_len=int(hist_mat.shape[0]))
        if inferred_seg is not None:
            arrays["segment_id"] = inferred_seg
    result, _ = _dispatch("fit_custom_model", payload, arrays)
    return str(result["handle"])


def predict_custom_model(
    handle: str,
    history: Any,
    spec: dict[str, Any],
    *,
    future: Any = None,
    segment_id: Any = None,
) -> dict[str, list[float]] | np.ndarray:
    """Run sandboxed inference against a handle produced by ``fit_custom_model``."""

    hist_mat, hist_cols = _to_numeric_matrix_with_cols(history, spec)
    arrays: dict[str, np.ndarray] = {{"history": hist_mat}}
    payload: dict[str, Any] = {{"handle": str(handle), "spec": dict(spec)}}
    if hist_cols:
        payload["history_columns"] = hist_cols
    if future is not None:
        fut_arr, fut_cols = _to_future_array_with_cols(future)
        arrays["future"] = fut_arr
        if fut_cols:
            payload["future_columns"] = fut_cols
    if segment_id is not None:
        arrays["segment_id"] = _to_segment_id_array(segment_id)
    else:
        inferred_seg = _extract_embedded_segment_id(history, expected_len=int(hist_mat.shape[0]))
        if inferred_seg is not None:
            arrays["segment_id"] = inferred_seg
    result, out = _dispatch("predict_custom_model", payload, arrays)
    if result.get("output_kind") == "forecasts" or "forecasts" in result:
        return _restore_forecasts(result["forecasts"])
    return out["predictions"]


def _extract_embedded_segment_id(obj: Any, expected_len: int | None = None) -> np.ndarray | None:
    if obj is None:
        return None
    if _is_records_sequence(obj):
        if any("segment_id" in rec for rec in obj if isinstance(rec, Mapping)):
            raw_seg = [rec.get("segment_id") if isinstance(rec, Mapping) else None for rec in obj]
            seg = _to_segment_id_array(raw_seg)
            if expected_len is None or seg.shape[0] == expected_len:
                return seg
        return None
    attrs = getattr(obj, "attrs", None)
    if isinstance(attrs, dict) and attrs.get("segment_id") is not None:
        seg = _to_segment_id_array(attrs["segment_id"])
        if expected_len is None or seg.shape[0] == expected_len:
            return seg
    if hasattr(obj, "columns") and "segment_id" in obj.columns:
        try:
            seg = _to_segment_id_array(obj["segment_id"])
            if expected_len is None or seg.shape[0] == expected_len:
                return seg
        except Exception:
            return None
    if isinstance(obj, Mapping) and "segment_id" in obj and obj["segment_id"] is not None:
        seg = _to_segment_id_array(obj["segment_id"])
        if expected_len is None or seg.shape[0] == expected_len:
            return seg
    return None


def predict_artifact(
    digest: str,
    payload: Any,
    *,
    future: Any = None,
    history_columns: list[str] | tuple[str, ...] | None = None,
    future_columns: list[str] | tuple[str, ...] | None = None,
    segment_id: Any = None,
    spec: dict[str, Any] | None = None,
    mask_future_columns: list[str] | tuple[str, ...] | None = None,
    control_mask: Mapping[str, Sequence[str]] | None = None,
) -> np.ndarray | dict[str, list[float]]:
    """Run inference against an immutable verified standalone model artifact."""

    _explicit_keys = ("X_test", "history_tail", "history", "future", "future_covariates", "payload")
    _spec_col_names: set[str] = set()
    if isinstance(spec, dict):
        for _c in (spec.get("columns") or ()):
            if isinstance(_c, dict) and _c.get("name"):
                _spec_col_names.add(str(_c["name"]))
            elif isinstance(_c, str) and _c:
                _spec_col_names.add(_c)
        for _t in (spec.get("targets") or ()):
            _spec_col_names.add(str(_t))
    hist_cols: list[str] = []
    fut_cols: list[str] = []
    inferred_seg: np.ndarray | None = None
    inferred_time: np.ndarray | None = None
    if isinstance(payload, Mapping):
        if not payload:
            raise ModelToolError("predict_artifact payload dict must not be empty")
        is_explicit_payload = any(k in payload for k in _explicit_keys) or (
            "values" in payload and "values" not in _spec_col_names
        )
        if is_explicit_payload:
            arrays = {{}}
            for k, v in payload.items():
                sk = str(k)
                if sk in ("history", "history_tail", "values", "payload") and (
                    (hasattr(v, "columns") and hasattr(v, "to_numpy"))
                    or _is_records_sequence(v)
                    or isinstance(v, Mapping)
                ):
                    mat, cols = _to_numeric_matrix_with_cols(
                        v, spec, align_targets=False, requested_columns=history_columns
                    )
                    arrays[sk] = mat
                    if cols and not hist_cols:
                        hist_cols = cols
                    if inferred_seg is None:
                        inferred_seg = _extract_embedded_segment_id(v, expected_len=int(mat.shape[0]))
                    if inferred_time is None:
                        t_df = _extract_dataframe_time_coords(v, spec)
                        if t_df is not None and t_df.shape[0] == int(mat.shape[0]):
                            inferred_time = t_df
                elif sk in ("future", "future_covariates"):
                    if v is not None:
                        fut_arr, cols = _to_future_array_with_cols(v, requested_columns=future_columns)
                        arrays[sk] = fut_arr
                        if cols and not fut_cols:
                            fut_cols = cols
                elif _is_segment_id_key(sk):
                    if v is not None:
                        arrays[sk] = _to_segment_id_array(v)
                else:
                    arrays[sk] = _to_artifact_array(sk, v)
        elif spec is not None or history_columns is not None:
            mat, hist_cols = _to_numeric_matrix_with_cols(
                payload, spec, align_targets=False, requested_columns=history_columns
            )
            arrays = {{"history_tail": mat}}
            inferred_seg = _extract_embedded_segment_id(payload, expected_len=int(mat.shape[0]))
        else:
            arrays = {{
                str(k): _to_artifact_array(str(k), v)
                for k, v in payload.items()
                if not (_is_segment_id_key(str(k)) and v is None)
            }}
    elif hasattr(payload, "columns") and hasattr(payload, "to_numpy"):
        mat, hist_cols = _to_numeric_matrix_with_cols(
            payload, spec, align_targets=False, requested_columns=history_columns
        )
        arrays = {{"history_tail": mat}} if spec is not None else {{"payload": mat}}
        inferred_seg = _extract_embedded_segment_id(payload, expected_len=int(mat.shape[0]))
        t_df = _extract_dataframe_time_coords(payload, spec)
        if t_df is not None and t_df.shape[0] == int(mat.shape[0]):
            inferred_time = t_df
    elif _is_records_sequence(payload):
        mat, hist_cols, inferred_seg = _records_to_matrix_and_cols(
            payload, requested_columns=history_columns, extract_seg=True
        )
        arrays = {{"history_tail": mat}} if spec is not None else {{"payload": mat}}
    else:
        arr = _to_array(payload)
        arrays = {{"payload": arr}}
    if future is not None and "future" not in arrays:
        fut_arr, inferred_fut_cols = _to_future_array_with_cols(future, requested_columns=future_columns)
        arrays["future"] = fut_arr
        if inferred_fut_cols and not fut_cols:
            fut_cols = inferred_fut_cols
    if history_columns and not hist_cols:
        hist_cols = [str(c) for c in history_columns]
    if future_columns and not fut_cols:
        fut_cols = [str(c) for c in future_columns]
    if segment_id is not None and "segment_id" not in arrays:
        arrays["segment_id"] = _to_segment_id_array(segment_id)
    elif inferred_seg is not None and "segment_id" not in arrays:
        arrays["segment_id"] = inferred_seg
    if inferred_time is not None and "time" not in arrays and "_ecogym_inferred_time" not in arrays:
        arrays["_ecogym_inferred_time"] = inferred_time
    eff_mask_fcols = _canonical_mask_future_columns(mask_future_columns)
    eff_ctrl_mask = _canonical_control_mask(control_mask)

    # Sandbox-side O(1) in-process stage dense lookup cache (judge mode only, zero .npz I/O on hit).
    cache_ctx_sig: str | None = None
    sub_hist_cache: np.ndarray | None = None
    sub_fut_cache: np.ndarray | None = None
    sub_seg_cache: np.ndarray | None = None
    sub_time_cache: np.ndarray | None = None
    if (
        _is_judge_mode()
        and "X_test" not in arrays
        and all(str(k) in _STAGE_CACHE_ALLOWED_REQ_KEYS for k in arrays)
    ):
        for _hk in ("history_tail", "history", "values", "payload"):
            cand_h = arrays.get(_hk)
            if isinstance(cand_h, np.ndarray) and cand_h.ndim == 2 and cand_h.shape[0] > 0:
                sub_hist_cache = cand_h
                break
        if sub_hist_cache is not None:
            sub_fut_cache = arrays.get("future")
            if sub_fut_cache is None:
                sub_fut_cache = arrays.get("future_covariates")
            sub_seg_cache = arrays.get("segment_id")
            raw_tc = arrays.get("time")
            if raw_tc is None:
                raw_tc = arrays.get("_ecogym_inferred_time")
            if raw_tc is not None:
                tc_arr = np.asarray(raw_tc, dtype=np.int64).reshape(-1)
                if tc_arr.shape[0] == int(sub_hist_cache.shape[0]):
                    sub_time_cache = tc_arr
                else:
                    sub_hist_cache = None
        if sub_hist_cache is not None:
            cache_ctx_sig = _stage_cache_context_sig(
                str(digest),
                spec,
                hist_cols,
                fut_cols,
                eff_mask_fcols,
                eff_ctrl_mask,
                sub_fut_cache is not None,
                sub_seg_cache is not None,
                sub_time_cache is not None,
            )
            for c_key in reversed(list(_STAGE_DENSE_CACHE.keys())):
                entry = _STAGE_DENSE_CACHE.get(c_key)
                if entry is None or entry.get("ctx_sig") != cache_ctx_sig:
                    continue
                if bool(entry.get("has_time", False)) != (sub_time_cache is not None):
                    continue
                ent_fp_len = int(entry["fp_len"])
                if bool(entry.get("exact_tail", False)) and int(sub_hist_cache.shape[0]) > ent_fp_len:
                    continue
                use_len = min(int(sub_hist_cache.shape[0]), ent_fp_len)
                seg_sl = (
                    sub_seg_cache[-use_len:]
                    if (sub_seg_cache is not None and int(sub_seg_cache.shape[0]) >= use_len)
                    else sub_seg_cache
                )
                time_sl = sub_time_cache[-use_len:] if sub_time_cache is not None else None
                fp = _origin_fingerprint(sub_hist_cache[-use_len:], sub_fut_cache, seg_sl, time_sl)
                row_fc = entry["lookup"].get(fp)
                if row_fc is not None:
                    _STAGE_DENSE_CACHE.pop(c_key, None)
                    _STAGE_DENSE_CACHE[c_key] = entry
                    _STAGE_DENSE_CACHE_STATS["hits"] += 1
                    targets_c = entry["targets"]
                    return {{
                        str(t): [float("nan") if not math.isfinite(float(v)) else float(v) for v in row_fc[ti].tolist()]
                        for ti, t in enumerate(targets_c)
                    }}
            _STAGE_DENSE_CACHE_STATS["misses"] += 1

    wire: dict[str, Any] = {{"digest": str(digest)}}
    if spec is not None:
        wire["spec"] = dict(spec)
    if hist_cols:
        wire["history_columns"] = hist_cols
    if fut_cols:
        wire["future_columns"] = fut_cols
    if eff_mask_fcols:
        wire["mask_future_columns"] = eff_mask_fcols
    if eff_ctrl_mask:
        wire["control_mask"] = eff_ctrl_mask
    if cache_ctx_sig is not None:
        wire["accept_stage_cache"] = True
        if _STAGE_DENSE_CACHE:
            wire["known_stage_cache_keys"] = list(_STAGE_DENSE_CACHE.keys())
    result, out = _dispatch("predict_artifact", wire, arrays)
    scache_meta = result.get("stage_dense_cache")
    if (
        cache_ctx_sig is not None
        and isinstance(scache_meta, Mapping)
        and "stage_fps" in out
        and "stage_forecasts" in out
    ):
        fps_arr = np.asarray(out["stage_fps"], dtype=np.uint8)
        fc_arr = np.asarray(out["stage_forecasts"], dtype=np.float64)
        sc_key = str(scache_meta.get("cache_key") or "")
        raw_cstart = scache_meta.get("chunk_start")
        raw_cend = scache_meta.get("chunk_end")
        chunk_bounds: tuple[int, int] | None = None
        if raw_cstart is not None and raw_cend is not None:
            chunk_bounds = (int(raw_cstart), int(raw_cend))
            c_suffix = f"#{{chunk_bounds[0]}}:{{chunk_bounds[1]}}"
            if sc_key and not sc_key.endswith(c_suffix):
                sc_key = f"{{sc_key}}{{c_suffix}}"
        sc_targets = [str(t) for t in (scache_meta.get("targets") or ())]
        sc_fp_len = max(1, int(scache_meta.get("fp_len") or 1))
        if (
            sc_key
            and sc_targets
            and fps_arr.ndim == 2
            and fps_arr.shape[1] == 16
            and fc_arr.shape[0] == fps_arr.shape[0]
        ):
            lookup_map: dict[bytes, np.ndarray] = {{
                fps_arr[i].tobytes(): fc_arr[i] for i in range(int(fps_arr.shape[0]))
            }}
            _STAGE_DENSE_CACHE.pop(sc_key, None)
            cache_entry: dict[str, Any] = {{
                "ctx_sig": cache_ctx_sig,
                "fp_len": sc_fp_len,
                "exact_tail": bool(scache_meta.get("exact_tail", False)),
                "has_time": bool(scache_meta.get("has_time", False)),
                "targets": sc_targets,
                "lookup": lookup_map,
            }}
            if chunk_bounds is not None:
                cache_entry["chunk_start"] = chunk_bounds[0]
                cache_entry["chunk_end"] = chunk_bounds[1]
            _STAGE_DENSE_CACHE[sc_key] = cache_entry
            while len(_STAGE_DENSE_CACHE) > _STAGE_DENSE_CACHE_MAX:
                oldest_k = next(iter(_STAGE_DENSE_CACHE))
                _STAGE_DENSE_CACHE.pop(oldest_k, None)
            _STAGE_DENSE_CACHE_STATS["tables_loaded"] += 1
    if result.get("output_kind") == "forecasts" or "forecasts" in result:
        return _restore_forecasts(result["forecasts"])
    return out["predictions"]


def predict_artifact_batch(
    digest: str,
    items: Any,
    *,
    origins: Sequence[int] | np.ndarray | None = None,
    origin_indices: Sequence[int] | np.ndarray | None = None,
    future: Any = None,
    history_columns: list[str] | tuple[str, ...] | None = None,
    future_columns: list[str] | tuple[str, ...] | None = None,
    segment_id: Any = None,
    spec: dict[str, Any] | None = None,
    mask_future_columns: list[str] | tuple[str, ...] | None = None,
    control_mask: Mapping[str, Sequence[str]] | None = None,
) -> list[np.ndarray | dict[str, list[float]]]:
    """Run cached batched inference against an immutable verified standalone model artifact in ONE RPC.

    Supports two calling conventions:
    1. Prefix-OOF mode (``origins=[o0, o1, ...]`` or ``origin_indices=...``): pass the full ``fit``
       history once as ``items`` plus 0-based origin row indices and optional ``future`` (``(T, H, F)``
       or ``(N, H, F)`` or per-origin list). Origin ``o`` strictly sees only ``history[:o + 1]``!
    2. Explicit items mode (``origins=None``): pass a sequence of per-origin histories or payload dicts.
    """

    top_mask_fcols = _canonical_mask_future_columns(mask_future_columns)
    top_ctrl_mask = _canonical_control_mask(control_mask)

    raw_origins = origins if origins is not None else origin_indices
    if raw_origins is not None:
        origins_arr = np.asarray(raw_origins, dtype=np.int64).reshape(-1)
        if origins_arr.size == 0:
            return []
        hist_cols_p: list[str] = [str(c) for c in (history_columns or ())]
        fut_cols_p: list[str] = [str(c) for c in (future_columns or ())]
        inferred_seg_p: np.ndarray | None = None
        inferred_time_p: np.ndarray | None = None
        if hasattr(items, "columns") and hasattr(items, "to_numpy"):
            hist_2d, cols_p = _to_numeric_matrix_with_cols(
                items, spec, align_targets=False, requested_columns=history_columns
            )
            if cols_p and not hist_cols_p:
                hist_cols_p = cols_p
            inferred_seg_p = _extract_embedded_segment_id(items, expected_len=int(hist_2d.shape[0]))
            t_df_p = _extract_dataframe_time_coords(items, spec)
            if t_df_p is not None and t_df_p.shape[0] == int(hist_2d.shape[0]):
                inferred_time_p = t_df_p
        elif _is_records_sequence(items):
            hist_2d, cols_p, inferred_seg_p = _records_to_matrix_and_cols(
                items, requested_columns=history_columns, extract_seg=True
            )
            if cols_p and not hist_cols_p:
                hist_cols_p = cols_p
        elif isinstance(items, Mapping):
            hist_2d, cols_p = _to_numeric_matrix_with_cols(
                items, spec, align_targets=False, requested_columns=history_columns
            )
            if cols_p and not hist_cols_p:
                hist_cols_p = cols_p
            inferred_seg_p = _extract_embedded_segment_id(items, expected_len=int(hist_2d.shape[0]))
        else:
            hist_2d = np.asarray(items, dtype=np.float64)
            if hist_2d.ndim == 1:
                hist_2d = hist_2d[:, None]
        if hist_2d.ndim != 2 or hist_2d.shape[0] <= 0:
            raise ModelToolError(
                f"predict_artifact_batch prefix_oof requires non-empty 2D history, got {{hist_2d.shape}}"
            )
        n_rows_p = int(hist_2d.shape[0])
        if int(np.min(origins_arr)) < 0 or int(np.max(origins_arr)) >= n_rows_p:
            raise IndexError(
                f"origin indices out of bounds for history length {{n_rows_p}}: "
                f"min={{int(np.min(origins_arr))}}, max={{int(np.max(origins_arr))}}"
            )
        max_o = int(np.max(origins_arr))
        causal_len = max_o + 1
        arrays_p: dict[str, np.ndarray] = {{
            "history": np.ascontiguousarray(hist_2d[:causal_len], dtype=np.float64),
            "origin_indices": origins_arr,
        }}
        eff_seg_p = _to_segment_id_array(segment_id) if segment_id is not None else inferred_seg_p
        if eff_seg_p is not None:
            if eff_seg_p.shape[0] != n_rows_p:
                raise ModelToolError(
                    f"segment_id length ({{eff_seg_p.shape[0]}}) must match history rows ({{n_rows_p}})"
                )
            arrays_p["segment_id"] = np.ascontiguousarray(eff_seg_p[:causal_len], dtype=np.int64)
        if inferred_time_p is not None:
            arrays_p["_ecogym_inferred_time"] = np.ascontiguousarray(inferred_time_p[:causal_len], dtype=np.int64)
        if future is not None:
            n_orig_p = int(origins_arr.size)
            if isinstance(future, Mapping):
                f_names_p = list(fut_cols_p) if fut_cols_p else [str(c) for c in future.keys()]
                mats_fp: list[np.ndarray] = []
                used_fnames: list[str] = []
                for fn in f_names_p:
                    if fn not in future:
                        continue
                    fa_c = np.asarray(future[fn], dtype=np.float64)
                    if fa_c.ndim == 1:
                        fa_c = fa_c[:, None]
                    mats_fp.append(fa_c)
                    used_fnames.append(fn)
                if mats_fp:
                    if not fut_cols_p:
                        fut_cols_p = used_fnames
                    raw_f3p = np.stack(mats_fp, axis=-1)
                else:
                    raw_f3p = np.zeros((0, 0, 0), dtype=np.float64)
            elif (
                isinstance(future, (list, tuple))
                and len(future) == n_orig_p
                and n_orig_p > 0
                and not isinstance(future[0], (int, float, np.number))
            ):
                per_o_fp: list[np.ndarray] = []
                for f_it in future:
                    fa_i, fc_i = _to_future_array_with_cols(f_it, requested_columns=future_columns)
                    if fc_i and not fut_cols_p:
                        fut_cols_p = fc_i
                    per_o_fp.append(np.asarray(fa_i, dtype=np.float64))
                raw_f3p = np.stack(per_o_fp, axis=0)
            else:
                raw_f3p = np.asarray(future, dtype=np.float64)
                if raw_f3p.ndim == 2:
                    raw_f3p = raw_f3p[:, :, None]
            if raw_f3p.ndim == 3 and raw_f3p.shape[0] > 0 and raw_f3p.shape[1] > 0 and raw_f3p.shape[2] > 0:
                if raw_f3p.shape[0] == n_rows_p and (
                    n_orig_p != n_rows_p or not np.array_equal(origins_arr, np.arange(n_rows_p))
                ):
                    arrays_p["future"] = np.ascontiguousarray(raw_f3p[origins_arr], dtype=np.float64)
                elif raw_f3p.shape[0] == n_orig_p:
                    arrays_p["future"] = np.ascontiguousarray(raw_f3p, dtype=np.float64)
                elif raw_f3p.shape[0] >= causal_len:
                    arrays_p["future"] = np.ascontiguousarray(raw_f3p[origins_arr], dtype=np.float64)
                else:
                    raise ModelToolError(
                        f"future leading dimension ({{raw_f3p.shape[0]}}) must match len(origins) ({{n_orig_p}}) "
                        f"or history rows ({{n_rows_p}})"
                    )
        wire_p: dict[str, Any] = {{"digest": str(digest), "mode": "prefix_oof"}}
        if spec is not None:
            wire_p["spec"] = dict(spec)
        if hist_cols_p:
            wire_p["history_columns"] = hist_cols_p
        if fut_cols_p:
            wire_p["future_columns"] = fut_cols_p
        if top_mask_fcols:
            wire_p["mask_future_columns"] = top_mask_fcols
        if top_ctrl_mask:
            wire_p["control_mask"] = top_ctrl_mask
        res_p, out_p = _dispatch("predict_artifact_batch", wire_p, arrays_p)
        if res_p.get("output_kind") == "forecasts" or isinstance(res_p.get("forecasts_batch"), list):
            return [_restore_forecasts(fc) for fc in (res_p.get("forecasts_batch") or [])]
        count_p = int(res_p.get("count", int(origins_arr.size)))
        return [out_p[f"pred_{{i}}"] for i in range(count_p)]

    item_list = list(items)
    if not item_list:
        return []
    if len(item_list) == 1:
        it0 = item_list[0]
        if isinstance(it0, Mapping) and ("payload" in it0 or "history_tail" in it0):
            return [
                predict_artifact(
                    digest,
                    it0.get("payload", it0),
                    future=it0.get("future"),
                    history_columns=it0.get("history_columns") or history_columns,
                    future_columns=it0.get("future_columns") or future_columns,
                    segment_id=it0.get("segment_id"),
                    spec=it0.get("spec") or spec,
                    mask_future_columns=(
                        it0.get("mask_future_columns")
                        if it0.get("mask_future_columns") is not None
                        else (top_mask_fcols or None)
                    ),
                    control_mask=(
                        it0.get("control_mask")
                        if it0.get("control_mask") is not None
                        else (top_ctrl_mask or None)
                    ),
                )
            ]
        return [
            predict_artifact(
                digest,
                it0,
                history_columns=history_columns,
                future_columns=future_columns,
                spec=spec,
                mask_future_columns=(top_mask_fcols or None),
                control_mask=(top_ctrl_mask or None),
            )
        ]

    arrays: dict[str, np.ndarray] = {{}}
    item_meta: list[dict[str, Any]] = []
    for idx, raw_item in enumerate(item_list):
        sub_spec = dict(spec) if isinstance(spec, Mapping) else None
        sub_hist_cols = history_columns
        sub_fut_cols = future_columns
        sub_fut = None
        sub_seg = None
        sub_time: np.ndarray | None = None
        payload_obj = raw_item
        if isinstance(raw_item, Mapping) and "payload" in raw_item:
            payload_obj = raw_item["payload"]
            sub_fut = raw_item.get("future")
            sub_seg = raw_item.get("segment_id")
            if raw_item.get("spec") is not None:
                sub_spec = dict(raw_item["spec"])
            if raw_item.get("history_columns") is not None:
                sub_hist_cols = raw_item["history_columns"]
            if raw_item.get("future_columns") is not None:
                sub_fut_cols = raw_item["future_columns"]
        if isinstance(payload_obj, Mapping) and any(
            k in payload_obj for k in ("history_tail", "history", "X_test", "values", "payload")
        ):
            sub_arrs: dict[str, np.ndarray] = {{}}
            h_cols: list[str] = []
            f_cols: list[str] = []
            for k, v in payload_obj.items():
                sk = str(k)
                if sk in ("history_tail", "history", "values", "payload") and (
                    (hasattr(v, "columns") and hasattr(v, "to_numpy"))
                    or _is_records_sequence(v)
                    or isinstance(v, Mapping)
                ):
                    mat, cols = _to_numeric_matrix_with_cols(
                        v, sub_spec, align_targets=False, requested_columns=sub_hist_cols
                    )
                    sub_arrs[sk] = mat
                    if cols and not h_cols:
                        h_cols = cols
                    if sub_seg is None:
                        sub_seg = _extract_embedded_segment_id(v, expected_len=int(mat.shape[0]))
                    if sub_time is None:
                        t_df_s = _extract_dataframe_time_coords(v, sub_spec)
                        if t_df_s is not None and t_df_s.shape[0] == int(mat.shape[0]):
                            sub_time = t_df_s
                elif sk in ("future", "future_covariates") and v is not None:
                    fa, fc = _to_future_array_with_cols(v, requested_columns=sub_fut_cols)
                    sub_arrs[sk] = fa
                    if fc and not f_cols:
                        f_cols = fc
                elif _is_segment_id_key(sk) and v is not None:
                    sub_arrs[sk] = _to_segment_id_array(v)
                elif v is not None:
                    sub_arrs[sk] = _to_artifact_array(sk, v)
        else:
            mat, h_cols = _to_numeric_matrix_with_cols(
                payload_obj, sub_spec, align_targets=False, requested_columns=sub_hist_cols
            )
            sub_arrs = {{"history_tail": mat}} if sub_spec is not None else {{"payload": mat}}
            if sub_seg is None:
                sub_seg = _extract_embedded_segment_id(payload_obj, expected_len=int(mat.shape[0]))
            t_df_p2 = _extract_dataframe_time_coords(payload_obj, sub_spec)
            if t_df_p2 is not None and t_df_p2.shape[0] == int(mat.shape[0]):
                sub_time = t_df_p2
            f_cols = []
        if sub_fut is not None and "future" not in sub_arrs:
            fa, fc = _to_future_array_with_cols(sub_fut, requested_columns=sub_fut_cols)
            sub_arrs["future"] = fa
            if fc and not f_cols:
                f_cols = fc
        if sub_seg is not None and "segment_id" not in sub_arrs:
            sub_arrs["segment_id"] = _to_segment_id_array(sub_seg)
        if sub_time is not None and "time" not in sub_arrs and "_ecogym_inferred_time" not in sub_arrs:
            sub_arrs["_ecogym_inferred_time"] = sub_time
        if sub_hist_cols and not h_cols:
            h_cols = [str(c) for c in sub_hist_cols]
        if sub_fut_cols and not f_cols:
            f_cols = [str(c) for c in sub_fut_cols]
        keys_map: list[str] = []
        for sk, arr in sub_arrs.items():
            arrays[f"b{{idx}}__{{sk}}"] = arr
            keys_map.append(sk)
        meta: dict[str, Any] = {{"keys": keys_map}}
        if sub_spec is not None:
            meta["spec"] = sub_spec
        if h_cols:
            meta["history_columns"] = h_cols
        if f_cols:
            meta["future_columns"] = f_cols
        if isinstance(raw_item, Mapping):
            sub_mf = _canonical_mask_future_columns(raw_item.get("mask_future_columns"))
            sub_cm = _canonical_control_mask(raw_item.get("control_mask"))
            if sub_mf:
                meta["mask_future_columns"] = sub_mf
            if sub_cm:
                meta["control_mask"] = sub_cm
        item_meta.append(meta)

    wire: dict[str, Any] = {{"digest": str(digest), "items": item_meta}}
    if spec is not None:
        wire["spec"] = dict(spec)
    if top_mask_fcols:
        wire["mask_future_columns"] = top_mask_fcols
    if top_ctrl_mask:
        wire["control_mask"] = top_ctrl_mask
    res, out = _dispatch("predict_artifact_batch", wire, arrays)
    if res.get("output_kind") == "forecasts" or isinstance(res.get("forecasts_batch"), list):
        return [_restore_forecasts(fc) for fc in (res.get("forecasts_batch") or [])]
    count = int(res.get("count", len(item_list)))
    return [out[f"pred_{{i}}"] for i in range(count)]


def load_artifact_tensors(digest: str, *, filename: str | None = None) -> dict[str, np.ndarray]:
    """Load verified pickle-free weight tensors from a standalone model artifact."""

    payload: dict[str, Any] = {{"digest": str(digest)}}
    if filename is not None:
        payload["filename"] = str(filename)
    _res, out = _dispatch("load_artifact_tensors", payload, None)
    return out


def list_available(*, include_unsafe: bool = False) -> dict[str, Any]:
    """Return allowed pretrained models, trainers, and verified artifacts for this session."""

    payload: dict[str, Any] = {{"include_unsafe": True}} if include_unsafe else {{}}
    result, _ = _dispatch("list_available", payload, None)
    return result


def _read_local_acquired_registry() -> dict[str, Any]:
    raw_dir = os.environ.get(ACQUIRED_MODELS_DIR_ENV, "").strip()
    if not raw_dir:
        return {{"acquired_models_dir": "", "models": [], "packages": []}}
    root = Path(raw_dir).expanduser().resolve()
    reg_path = root / "registry.json"
    models: list[dict[str, Any]] = []
    packages: list[dict[str, Any]] = []
    if reg_path.is_file() and not reg_path.is_symlink():
        try:
            data = json.loads(reg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {{}}
        if isinstance(data, dict):
            raw_models = data.get("models")
            if isinstance(raw_models, dict):
                for key in sorted(raw_models):
                    entry = raw_models[key]
                    if isinstance(entry, dict):
                        models.append(dict(entry))
            elif isinstance(raw_models, list):
                models = [dict(x) for x in raw_models if isinstance(x, dict)]
            raw_pkgs = data.get("packages")
            if isinstance(raw_pkgs, dict):
                for key in sorted(raw_pkgs):
                    entry = raw_pkgs[key]
                    if isinstance(entry, dict):
                        packages.append(dict(entry))
            elif isinstance(raw_pkgs, list):
                packages = [dict(x) for x in raw_pkgs if isinstance(x, dict)]
    return {{"acquired_models_dir": str(root), "models": models, "packages": packages}}


def _fetch_acquired_state() -> dict[str, Any]:
    if _is_judge_mode():
        result, _ = _dispatch("list_acquired", {{}}, None)
        return result
    url, token = _resolve_broker_credentials()
    if url and token:
        result, _ = _dispatch("list_acquired", {{}}, None)
        return result
    if os.environ.get(ACQUIRED_MODELS_DIR_ENV, "").strip():
        return _read_local_acquired_registry()
    raise ModelToolError(
        "ecogym_models acquired-resource lookup unavailable: neither broker credentials "
        "nor ECOGYM_ACQUIRED_MODELS_DIR is configured"
    )


def list_acquired_models() -> list[dict[str, Any]]:
    """Return locally acquired pretrained model weight records (read-only, offline)."""

    state = _fetch_acquired_state()
    raw = state.get("models") or []
    return [dict(item) for item in raw if isinstance(item, dict)]


def list_acquired_packages() -> list[dict[str, Any]]:
    """Return dynamically acquired PyPI package records installed in model-python."""

    state = _fetch_acquired_state()
    raw = state.get("packages") or []
    return [dict(item) for item in raw if isinstance(item, dict)]


def acquired_model_path(repo_id: str, *, revision: str | None = None) -> str:
    """Resolve the read-only local directory path for an acquired HuggingFace model repo."""

    clean_repo = str(repo_id or "").strip()
    if not clean_repo or "/" not in clean_repo or ".." in clean_repo or "\\\\" in clean_repo:
        raise ModelToolError(f"invalid repo_id {{repo_id!r}}")
    clean_rev = str(revision).strip() if revision is not None else ""
    state = _fetch_acquired_state()
    acq_dir_str = str(state.get("acquired_models_dir") or os.environ.get(ACQUIRED_MODELS_DIR_ENV, "")).strip()
    acq_root = Path(acq_dir_str).expanduser().resolve() if acq_dir_str else None
    def _canonical_slug_dir(rev_val: str) -> str:
        if acq_root is None:
            return ""
        owner, repo = clean_repo.split("/", 1)
        base_name = f"{{owner}}__{{repo}}"
        if rev_val:
            safe_rev = re.sub(r"[^A-Za-z0-9._-]", "_", rev_val)
            if safe_rev != rev_val or len(rev_val) > 16:
                rev_sha = hashlib.sha256(rev_val.encode("utf-8")).hexdigest()[:10]
                rev_part = f"{{safe_rev[:16]}}_{{rev_sha}}"
            else:
                rev_part = safe_rev
            cand = acq_root / f"{{base_name}}@{{rev_part}}"
        else:
            cand = acq_root / base_name
        if cand.is_dir() and not cand.is_symlink() and cand.resolve().is_relative_to(acq_root):
            return str(cand.resolve())
        return ""

    fallback_path = ""
    saw_escaping_local = False
    clean_repo_low = clean_repo.lower()
    for entry in state.get("models") or []:
        if not isinstance(entry, dict) or str(entry.get("repo_id") or "").strip().lower() != clean_repo_low:
            continue
        if clean_rev:
            raw_aliases = entry.get("revision_aliases")
            rev_aliases = (
                {{str(a).strip() for a in raw_aliases if str(a).strip()}}
                if isinstance(raw_aliases, (list, tuple))
                else set()
            )
            entry_revs = {{
                str(entry.get("revision") or "").strip(),
                str(entry.get("resolved_revision") or "").strip(),
                str(entry.get("requested_revision") or "").strip(),
                *rev_aliases,
            }}
            if clean_rev not in entry_revs:
                continue
        resolved_candidate = ""
        rel_path = str(entry.get("rel_path") or "").strip()
        if rel_path and acq_root is not None:
            if rel_path.startswith(("/", "\\\\")) or "\\\\" in rel_path or ".." in Path(rel_path).parts:
                raise ModelToolError(f"acquired model path for {{clean_repo!r}} escapes acquired_models_dir")
            cand_rel = acq_root / rel_path
            resolved_rel = cand_rel.resolve()
            if not resolved_rel.is_relative_to(acq_root):
                raise ModelToolError(f"acquired model path for {{clean_repo!r}} escapes acquired_models_dir")
            if cand_rel.is_dir() and not cand_rel.is_symlink():
                resolved_candidate = str(resolved_rel)
        if not resolved_candidate:
            local_path = str(entry.get("local_path") or "").strip()
            if local_path:
                lp_path = Path(local_path).expanduser()
                if acq_root is not None:
                    resolved_lp = lp_path.resolve()
                    if resolved_lp.is_relative_to(acq_root):
                        if (
                            lp_path.is_dir()
                            and not lp_path.is_symlink()
                            and resolved_lp.is_dir()
                            and not resolved_lp.is_symlink()
                        ):
                            resolved_candidate = str(resolved_lp)
                    else:
                        # Legacy pre-V26 registry.json after root relocation: check verified in-root slug
                        # child before failing on a stale pre-relocation absolute local_path.
                        req_rev = str(entry.get("requested_revision") or clean_rev or "").strip()
                        slug_hit = _canonical_slug_dir(req_rev)
                        if not slug_hit and not req_rev:
                            slug_hit = _canonical_slug_dir("")
                        if slug_hit:
                            resolved_candidate = slug_hit
                        else:
                            saw_escaping_local = True
                elif lp_path.is_dir() and not lp_path.is_symlink():
                    resolved_candidate = str(lp_path.resolve())
        if resolved_candidate:
            if clean_rev or not entry.get("requested_revision"):
                return resolved_candidate
            if not fallback_path:
                fallback_path = resolved_candidate
    if fallback_path:
        return fallback_path
    if saw_escaping_local:
        raise ModelToolError(f"acquired model path for {{clean_repo!r}} escapes acquired_models_dir")
    if acq_root is not None and not _is_judge_mode():
        slug_hit = _canonical_slug_dir(clean_rev)
        if slug_hit:
            return slug_hit
    raise ModelToolError(
        f"acquired model {{clean_repo!r}} not found locally; download it on the host via download_model_weights first"
    )


def _bounded_oof_skill(method_rmse: float, base_rmse: float) -> float:
    if not math.isfinite(method_rmse):
        return -1.0
    if not math.isfinite(base_rmse):
        return 0.0
    denom = max(method_rmse, base_rmse)
    if denom <= 1e-12:
        return 0.0
    return float((base_rmse - method_rmse) / denom)


def _fit_nonneg_ridge_affine(
    p_vals: np.ndarray,
    y_vals: np.ndarray,
    *,
    ridge_alpha: float,
    prior_a: float,
) -> tuple[float, float]:
    p_mean = float(np.mean(p_vals))
    y_mean = float(np.mean(y_vals))
    dp = p_vals - p_mean
    dy = y_vals - y_mean
    s_pp = float(np.dot(dp, dp))
    s_py = float(np.dot(dp, dy))
    if s_pp <= 1e-12 or s_py <= 0.0:
        return 0.0, y_mean
    n_pts = max(1.0, float(p_vals.size))
    pen = max(0.0, float(ridge_alpha)) * (s_pp / n_pts)
    a_val = max(0.0, min(10.0, (s_py + pen * float(prior_a)) / (s_pp + pen)))
    b_val = y_mean - a_val * p_mean
    return float(a_val), float(b_val)


def adapt_artifact_on_history(
    digest: str,
    history: Any,
    spec: dict[str, Any],
    *,
    future: Any = None,
    history_columns: list[str] | tuple[str, ...] | None = None,
    future_columns: list[str] | tuple[str, ...] | None = None,
    segment_id: Any = None,
    mask_future_columns: list[str] | tuple[str, ...] | None = None,
    control_mask: Mapping[str, Sequence[str]] | None = None,
    ridge_alpha: float = 16.0,
    max_origins: int = 96,
    min_origins: int = 12,
) -> dict[str, Any]:
    """Fit a strictly-causal non-negative-slope affine recalibrator for a frozen artifact on target ``history``.

    Uses ``predict_artifact_batch(..., origins=...)`` (strictly causal ``predict_artifact_prefix_oof``)
    over the target task's own ``fit`` history to fit ``y_cal = a * p + b`` with ``a >= 0`` per
    ``(target, horizon)``. Because ``a >= 0``, counterfactual action sign monotonicity is provably
    preserved. Evaluates out-of-fold skill via contiguous blocked CV and returns ``recommended_weight=0.0``
    automatically whenever calibrated OOF skill on the target task is non-positive.
    """

    eff_alpha = max(0.0, float(ridge_alpha))
    eff_max_origins = max(1, int(max_origins))
    eff_min_origins = max(2, int(min_origins))
    targets = [str(t) for t in (spec.get("targets") or ())] if isinstance(spec, Mapping) else []
    horizons = [int(h) for h in (spec.get("horizons") or (1,))] if isinstance(spec, Mapping) else [1]

    hist_2d, hist_cols = _to_numeric_matrix_with_cols(
        history, spec, align_targets=False, requested_columns=history_columns
    )
    if hist_2d.ndim == 1:
        hist_2d = hist_2d[:, None]
    n_rows = int(hist_2d.shape[0]) if hist_2d.ndim == 2 else 0
    seg_arr = (
        _to_segment_id_array(segment_id)
        if segment_id is not None
        else _extract_embedded_segment_id(history, expected_len=n_rows)
    )
    if seg_arr is not None and seg_arr.shape[0] != n_rows:
        seg_arr = None

    default_params: dict[str, list[dict[str, Any]]] = {{
        t: [
            {{
                "horizon": int(h),
                "a": 1.0,
                "b": 0.0,
                "n": 0,
                "raw_skill": None,
                "calibrated_skill": None,
                "recommended_weight": 0.0,
            }}
            for h in horizons
        ]
        for t in targets
    }}
    if n_rows <= 1 or not targets or not horizons:
        return {{
            "digest": str(digest),
            "calibrated": False,
            "n_origins": 0,
            "targets": targets,
            "horizons": horizons,
            "ridge_alpha": eff_alpha,
            "oof_skill_raw": None,
            "oof_skill_calibrated": None,
            "recommended_weight": 0.0,
            "params": default_params,
        }}

    col_idx_map = {{str(c): i for i, c in enumerate(hist_cols)}}
    target_col_indices: list[int | None] = []
    for ti, t_name in enumerate(targets):
        if t_name in col_idx_map:
            target_col_indices.append(col_idx_map[t_name])
        elif not hist_cols and ti < hist_2d.shape[1]:
            target_col_indices.append(ti)
        else:
            target_col_indices.append(None)

    # Precompute causal last-observed persistence value per (row, target) within the same segment.
    last_obs = np.full((n_rows, len(targets)), np.nan, dtype=np.float64)
    for ti, col_i in enumerate(target_col_indices):
        if col_i is None or col_i >= hist_2d.shape[1]:
            continue
        cur_val = float("nan")
        prev_seg: int | None = None
        for r in range(n_rows):
            if seg_arr is not None:
                s_now = int(seg_arr[r])
                if prev_seg is not None and s_now != prev_seg:
                    cur_val = float("nan")
                prev_seg = s_now
            v = float(hist_2d[r, col_i])
            if math.isfinite(v):
                cur_val = v
            last_obs[r, ti] = cur_val

    min_h = min(horizons)
    cand_origins: list[int] = []
    for o in range(1, max(1, n_rows - min_h)):
        if seg_arr is not None and int(seg_arr[o]) != int(seg_arr[o - 1]):
            continue
        has_any_label = False
        for ti, col_i in enumerate(target_col_indices):
            if col_i is None or not math.isfinite(float(last_obs[o, ti])):
                continue
            for h in horizons:
                fut_i = o + int(h)
                if fut_i >= n_rows:
                    continue
                if seg_arr is not None and int(seg_arr[fut_i]) != int(seg_arr[o]):
                    continue
                if math.isfinite(float(hist_2d[fut_i, col_i])):
                    has_any_label = True
                    break
            if has_any_label:
                break
        if has_any_label:
            cand_origins.append(o)

    if len(cand_origins) < eff_min_origins:
        return {{
            "digest": str(digest),
            "calibrated": False,
            "n_origins": len(cand_origins),
            "targets": targets,
            "horizons": horizons,
            "ridge_alpha": eff_alpha,
            "oof_skill_raw": None,
            "oof_skill_calibrated": None,
            "recommended_weight": 0.0,
            "params": default_params,
        }}

    if len(cand_origins) > eff_max_origins:
        pick_idx = np.unique(np.linspace(0, len(cand_origins) - 1, eff_max_origins, dtype=np.int64))
        origins_arr = np.asarray([cand_origins[int(i)] for i in pick_idx], dtype=np.int64)
    else:
        origins_arr = np.asarray(cand_origins, dtype=np.int64)

    oof_outputs = predict_artifact_batch(
        digest,
        history,
        origins=origins_arr,
        future=future,
        history_columns=history_columns,
        future_columns=future_columns,
        segment_id=segment_id,
        spec=spec,
        mask_future_columns=mask_future_columns,
        control_mask=control_mask,
    )

    n_orig = int(origins_arr.size)
    n_t = len(targets)
    n_h = len(horizons)
    pred_tensor = np.full((n_orig, n_t, n_h), np.nan, dtype=np.float64)
    for oi, item in enumerate(oof_outputs[:n_orig]):
        if isinstance(item, Mapping):
            for ti, t_name in enumerate(targets):
                vals = item.get(t_name)
                if vals is None:
                    continue
                arr_v = np.asarray(vals, dtype=np.float64).reshape(-1)
                take = min(arr_v.size, n_h)
                if take > 0:
                    pred_tensor[oi, ti, :take] = arr_v[:take]
        else:
            arr_i = np.asarray(item, dtype=np.float64)
            if arr_i.ndim == 1 and n_t == 1:
                take = min(arr_i.size, n_h)
                pred_tensor[oi, 0, :take] = arr_i[:take]
            elif arr_i.ndim == 2:
                take_t = min(arr_i.shape[0], n_t)
                take_h = min(arr_i.shape[1], n_h)
                pred_tensor[oi, :take_t, :take_h] = arr_i[:take_t, :take_h]

    params_out: dict[str, list[dict[str, Any]]] = {{t: [] for t in targets}}
    raw_skills: list[float] = []
    cal_skills: list[float] = []
    calibrated_cells = 0

    for ti, t_name in enumerate(targets):
        col_i = target_col_indices[ti]
        for hi, h_val in enumerate(horizons):
            p_list: list[float] = []
            y_list: list[float] = []
            b_list: list[float] = []
            if col_i is not None:
                for oi, orig_i in enumerate(origins_arr.tolist()):
                    fut_i = int(orig_i) + int(h_val)
                    if fut_i >= n_rows:
                        continue
                    if seg_arr is not None and int(seg_arr[fut_i]) != int(seg_arr[orig_i]):
                        continue
                    pv = float(pred_tensor[oi, ti, hi])
                    yv = float(hist_2d[fut_i, col_i])
                    bv = float(last_obs[orig_i, ti])
                    if math.isfinite(pv) and math.isfinite(yv) and math.isfinite(bv):
                        p_list.append(pv)
                        y_list.append(yv)
                        b_list.append(bv)
            n_cell = len(p_list)
            if n_cell < eff_min_origins:
                params_out[t_name].append({{
                    "horizon": int(h_val),
                    "a": 1.0,
                    "b": 0.0,
                    "n": n_cell,
                    "raw_skill": None,
                    "calibrated_skill": None,
                    "recommended_weight": 0.0,
                }})
                continue

            p_arr = np.asarray(p_list, dtype=np.float64)
            y_arr = np.asarray(y_list, dtype=np.float64)
            b_arr = np.asarray(b_list, dtype=np.float64)
            base_rmse = float(np.sqrt(np.mean((b_arr - y_arr) ** 2)))
            raw_rmse = float(np.sqrt(np.mean((p_arr - y_arr) ** 2)))
            raw_sk = _bounded_oof_skill(raw_rmse, base_rmse)

            k_folds = min(4, max(2, n_cell // max(3, eff_min_origins // 3)))
            fold_edges = np.linspace(0, n_cell, k_folds + 1, dtype=np.int64)
            const_cv_preds = np.empty(n_cell, dtype=np.float64)
            for fi in range(k_folds):
                lo_f = int(fold_edges[fi])
                hi_f = int(fold_edges[fi + 1])
                if hi_f <= lo_f:
                    continue
                tr_mask = np.ones(n_cell, dtype=bool)
                tr_mask[lo_f:hi_f] = False
                const_cv_preds[lo_f:hi_f] = float(np.mean(y_arr[tr_mask])) if np.any(tr_mask) else float(np.mean(y_arr))
            const_mean_cv_rmse = float(np.sqrt(np.mean((const_cv_preds - y_arr) ** 2)))

            best_prior = 1.0
            best_cv_rmse = float("inf")
            for cand_prior in (1.0, 0.0):
                cv_preds = np.empty(n_cell, dtype=np.float64)
                for fi in range(k_folds):
                    lo_f = int(fold_edges[fi])
                    hi_f = int(fold_edges[fi + 1])
                    if hi_f <= lo_f:
                        continue
                    tr_mask = np.ones(n_cell, dtype=bool)
                    tr_mask[lo_f:hi_f] = False
                    if not np.any(tr_mask):
                        cv_preds[lo_f:hi_f] = p_arr[lo_f:hi_f]
                        continue
                    a_f, b_f = _fit_nonneg_ridge_affine(
                        p_arr[tr_mask], y_arr[tr_mask], ridge_alpha=eff_alpha, prior_a=cand_prior
                    )
                    cv_preds[lo_f:hi_f] = a_f * p_arr[lo_f:hi_f] + b_f
                cv_rmse = float(np.sqrt(np.mean((cv_preds - y_arr) ** 2)))
                if cv_rmse < best_cv_rmse - 1e-12:
                    best_cv_rmse = cv_rmse
                    best_prior = cand_prior

            if raw_rmse <= best_cv_rmse + 1e-12:
                a_full, b_full = 1.0, 0.0
                cal_sk = raw_sk
                has_signal = (raw_rmse < base_rmse - 1e-12) and (a_full > 1e-6)
            else:
                a_full, b_full = _fit_nonneg_ridge_affine(
                    p_arr, y_arr, ridge_alpha=eff_alpha, prior_a=best_prior
                )
                cal_sk = _bounded_oof_skill(best_cv_rmse, base_rmse)
                has_signal = (
                    (best_cv_rmse < base_rmse - 1e-12)
                    and (a_full > 1e-6)
                    and (best_cv_rmse < const_mean_cv_rmse - 1e-12)
                )

            if not has_signal:
                cal_sk = min(cal_sk, 0.0)
                cell_w = 0.0
            else:
                cell_w = round(min(0.5, max(0.0, cal_sk)), 4) if cal_sk > 0.0 else 0.0
            calibrated_cells += 1
            raw_skills.append(raw_sk)
            cal_skills.append(cal_sk)
            params_out[t_name].append({{
                "horizon": int(h_val),
                "a": float(max(0.0, a_full)),
                "b": float(b_full),
                "n": n_cell,
                "raw_skill": round(raw_sk, 6),
                "calibrated_skill": round(cal_sk, 6),
                "recommended_weight": float(cell_w),
            }})

    oof_raw_mean = float(np.mean(raw_skills)) if raw_skills else None
    oof_cal_mean = float(np.mean(cal_skills)) if cal_skills else None
    any_pos_cell = any(
        float(entry.get("recommended_weight") or 0.0) > 0.0
        for cell_entries in params_out.values()
        for entry in cell_entries
    )
    if oof_cal_mean is None or oof_cal_mean <= 0.0 or not any_pos_cell:
        rec_weight = 0.0
    else:
        rec_weight = round(min(0.5, max(0.0, oof_cal_mean)), 4)

    return {{
        "digest": str(digest),
        "calibrated": bool(calibrated_cells > 0),
        "n_origins": n_orig,
        "targets": targets,
        "horizons": horizons,
        "ridge_alpha": eff_alpha,
        "oof_skill_raw": (round(oof_raw_mean, 6) if oof_raw_mean is not None else None),
        "oof_skill_calibrated": (round(oof_cal_mean, 6) if oof_cal_mean is not None else None),
        "recommended_weight": float(rec_weight),
        "params": params_out,
    }}


def apply_artifact_calibration(
    preds: Any,
    calibrator: Mapping[str, Any] | None,
) -> Any:
    """Apply a fitted non-negative-slope calibrator from ``adapt_artifact_on_history`` to ``preds``."""

    if calibrator is None or not isinstance(calibrator, Mapping):
        if isinstance(preds, Mapping):
            return _restore_forecasts(dict(preds))
        return preds
    params = calibrator.get("params")
    if not isinstance(params, Mapping) or not params:
        if isinstance(preds, Mapping):
            return _restore_forecasts(dict(preds))
        return preds

    if isinstance(preds, Mapping):
        out: dict[str, list[float]] = {{}}
        for k, raw_vals in preds.items():
            t_name = str(k)
            vals = [float("nan") if v is None else float(v) for v in raw_vals]
            cell_list = params.get(t_name)
            if not isinstance(cell_list, Sequence) or isinstance(cell_list, (str, bytes)):
                out[t_name] = vals
                continue
            cal_vals: list[float] = []
            for hi, fv in enumerate(vals):
                if hi < len(cell_list) and isinstance(cell_list[hi], Mapping) and math.isfinite(fv):
                    a_val = max(0.0, float(cell_list[hi].get("a", 1.0)))
                    b_val = float(cell_list[hi].get("b", 0.0))
                    cal_vals.append(float(a_val * fv + b_val))
                else:
                    cal_vals.append(fv)
            out[t_name] = cal_vals
        return out

    arr = np.asarray(preds, dtype=np.float64).copy()
    cal_targets = [str(t) for t in (calibrator.get("targets") or ())]
    if arr.ndim == 1 and len(cal_targets) == 1:
        cell_list = params.get(cal_targets[0]) or ()
        for hi in range(min(arr.shape[0], len(cell_list))):
            if isinstance(cell_list[hi], Mapping) and math.isfinite(float(arr[hi])):
                a_val = max(0.0, float(cell_list[hi].get("a", 1.0)))
                b_val = float(cell_list[hi].get("b", 0.0))
                arr[hi] = a_val * arr[hi] + b_val
        return arr
    if arr.ndim == 2:
        for ti, t_name in enumerate(cal_targets[: arr.shape[0]]):
            cell_list = params.get(t_name) or ()
            for hi in range(min(arr.shape[1], len(cell_list))):
                if isinstance(cell_list[hi], Mapping) and math.isfinite(float(arr[ti, hi])):
                    a_val = max(0.0, float(cell_list[hi].get("a", 1.0)))
                    b_val = float(cell_list[hi].get("b", 0.0))
                    arr[ti, hi] = a_val * arr[ti, hi] + b_val
        return arr
    return arr


__all__ = [
    "ModelToolError",
    "acquired_model_path",
    "adapt_artifact_on_history",
    "apply_artifact_calibration",
    "fit_custom_model",
    "fit_sequence",
    "fit_tabular",
    "forecast_tsfm",
    "forecast_tsfm_batch",
    "list_acquired_models",
    "list_acquired_packages",
    "list_available",
    "load_artifact_tensors",
    "predict_artifact",
    "predict_artifact_batch",
    "predict_custom_model",
    "predict_sequence",
    "predict_tabular",
    "predict_tabular_batch",
]
'''


def generate_client_shim_source() -> str:
    """Return the complete Python source of the self-contained ``ecogym_models.py`` client."""

    return _CLIENT_SHIM_SOURCE


def install_pyshim(root: Path | str) -> Path:
    """Write ``<root>/pyshims/ecogym_models.py`` for Agent workspace PYTHONPATH injection."""

    target = Path(root) / "pyshims" / "ecogym_models.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_CLIENT_SHIM_SOURCE, encoding="utf-8")
    return target


def install_judge_shim(run_dir: Path | str) -> Path:
    """Write ``<run_dir>/_ecogym_models_shim.py`` and create ``<run_dir>/_ecogym_ipc/``."""

    run_path = Path(run_dir)
    (run_path / IPC_DIRNAME).mkdir(parents=True, exist_ok=True)
    target = run_path / JUDGE_SHIM_FILENAME
    target.write_text(_CLIENT_SHIM_SOURCE, encoding="utf-8")
    return target


__all__ = [
    "JUDGE_IPC_DIR_ENV",
    "JUDGE_RPC_ENV",
    "JUDGE_SHIM_FILENAME",
    "generate_client_shim_source",
    "install_judge_shim",
    "install_pyshim",
]
