"""Shared zero-leakage tabular featurizer and physical post-processing for Mode B models.

Strictly self-contained (Python stdlib + NumPy only; zero ``ecogym.*`` imports) so it can be
imported identically from:
- Host evolution/training code (``ecogym.evolution.evolver``)
- Isolated ``model-python`` resident workers (``worker_main.py``)

Domain-agnostic by construction: contains zero domain-specific identifiers or column assumptions.
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np

TABULAR_FEATURE_VERSION = 2

ACTION_POLICY_MODES: frozenset[str] = frozenset({"positive", "negative", "free", "masked"})
_ACTION_POLICY_ALIASES: dict[str, str] = {
    "positive": "positive",
    "pos": "positive",
    "+": "positive",
    "+1": "positive",
    "1": "positive",
    "increasing": "positive",
    "negative": "negative",
    "neg": "negative",
    "-": "negative",
    "-1": "negative",
    "decreasing": "negative",
    "free": "free",
    "allow": "free",
    "allowed": "free",
    "open": "free",
    "unconstrained": "free",
    "masked": "masked",
    "mask": "masked",
    "zero": "masked",
    "0": "masked",
    "neutral": "masked",
    "blind": "masked",
    "none": "masked",
    "blocked": "masked",
}

ROLE_BUCKETS: tuple[str, ...] = ("action", "environment", "state", "other")
MAX_ACTION_FUTURE_SLOTS = 8
MAX_ENV_FUTURE_SLOTS = 12
MAX_STATE_FUTURE_SLOTS = 4
MAX_OTHER_FUTURE_SLOTS = 4
ROLE_FUTURE_SLOT_CAPS: dict[str, int] = {
    "action": MAX_ACTION_FUTURE_SLOTS,
    "environment": MAX_ENV_FUTURE_SLOTS,
    "state": MAX_STATE_FUTURE_SLOTS,
    "other": MAX_OTHER_FUTURE_SLOTS,
}

DEFAULT_MAX_EXOG = 24
DEFAULT_MAX_SAMPLES_PER_SERIES = 512
DEFAULT_RESIDUAL_CLIP = 5.0

_ROLE_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")
_ROLE_GROUPS: tuple[tuple[str, frozenset[str]], ...] = (
    (
        "audit",
        frozenset({
            "audit",
            "strata",
            "stratum",
            "outcome",
            "diagnostic",
            "diagnostics",
            "meta",
            "metadata",
            "eval",
            "evaluation",
        }),
    ),
    ("target", frozenset({"target", "targets", "response", "dependent"})),
    (
        "forecast",
        frozenset({
            "forecast",
            "forecasts",
            "forecasted",
            "prediction",
            "predictions",
            "predicted",
            "outlook",
            "nwp",
        }),
    ),
    (
        "action",
        frozenset({
            "action",
            "actions",
            "control",
            "controls",
            "controller",
            "actuator",
            "actuators",
            "setpoint",
            "setpoints",
            "intervention",
            "interventions",
            "treatment",
            "treatments",
            "command",
            "commands",
            "policy",
            "decision",
            "manipulation",
            "manipulated",
            "vip",
        }),
    ),
    (
        "calendar",
        frozenset({
            "calendar",
            "time",
            "temporal",
            "clock",
            "cyclical",
            "seasonal",
            "seasonality",
            "date",
        }),
    ),
    (
        "environment",
        frozenset({
            "environment",
            "environmental",
            "env",
            "weather",
            "forcing",
            "forcings",
            "driver",
            "drivers",
            "exogenous",
            "external",
            "ambient",
            "boundary",
            "climate",
            "meteo",
            "meteorological",
            "disturbance",
            "input",
            "inputs",
            "resource",
            "resources",
        }),
    ),
    (
        "state",
        frozenset({
            "state",
            "states",
            "status",
            "stock",
            "stocks",
            "inventory",
            "level",
            "levels",
            "sensor",
            "observation",
            "observations",
            "internal",
            "endogenous",
            "population",
            "composition",
            "static",
        }),
    ),
)

_TABULAR_SCHEMA_SENTINEL_KEYS = frozenset({
    "tabular_feature_version",
    "feature_dim",
    "shared_targets",
    "shared_exog",
    "target_scales",
    "global_target_scale",
    "role_semantic_exog",
    "role_semantic_future",
    "role_future_slots",
    "has_seasonal_features",
    "exog_med",
    "exog_std",
})

_INT64_MIN_F = -9223372036854774784.0
_INT64_MAX_F = 9223372036854774784.0


def canonical_role(role: str | None) -> str:
    """Map an arbitrary column role label to a canonical role token without domain vocab."""

    if role is None:
        return "other"
    raw = str(role).strip().lower()
    if not raw:
        return "other"
    tokens = frozenset(tok for tok in _ROLE_TOKEN_SPLIT.split(raw) if tok)
    if not tokens:
        return "other"
    for canon_name, group_tokens in _ROLE_GROUPS:
        if tokens & group_tokens:
            return canon_name
    return "other"


def canonical_role_bucket(role: Any) -> str:
    """Map an arbitrary column role string into one of ``ROLE_BUCKETS``."""

    canon = canonical_role(str(role) if role is not None else None)
    if canon == "forecast":
        return "environment"
    return canon if canon in ROLE_BUCKETS else "other"


def task_column_roles(spec: Mapping[str, Any] | None) -> dict[str, str]:
    """Extract ``{column_name: role_str}`` from ``spec['columns']``."""

    roles: dict[str, str] = {}
    if not isinstance(spec, Mapping):
        return roles
    for entry in spec.get("columns") or ():
        if isinstance(entry, Mapping) and entry.get("name"):
            roles[str(entry["name"])] = str(entry.get("role") or "")
    return roles


def task_future_roles(spec: Mapping[str, Any] | None) -> dict[str, str]:
    """Extract known-future column roles from ``spec['columns']`` overlaid with ``known_future_specs``."""

    roles = task_column_roles(spec)
    if not isinstance(spec, Mapping):
        return roles
    for key in ("known_future_specs", "future_columns"):
        for entry in spec.get(key) or ():
            if isinstance(entry, Mapping) and entry.get("name"):
                roles[str(entry["name"])] = str(entry.get("role") or "")
    return roles


def has_tabular_feature_schema(feature_schema: Mapping[str, Any] | None) -> bool:
    """Return True when ``feature_schema`` describes a built-in tabular featurizer layout."""

    if not isinstance(feature_schema, Mapping) or not feature_schema:
        return False
    return any(k in feature_schema for k in _TABULAR_SCHEMA_SENTINEL_KEYS)


def _normalize_policy_mode(raw: Any) -> str:
    if isinstance(raw, bool):
        return "free" if raw else "masked"
    if isinstance(raw, (int, np.integer)):
        iv = int(raw)
        if iv > 0:
            return "positive"
        if iv < 0:
            return "negative"
        return "masked"
    if isinstance(raw, (float, np.floating)) and math.isfinite(float(raw)) and float(raw).is_integer():
        iv = round(float(raw))
        if iv > 0:
            return "positive"
        if iv < 0:
            return "negative"
        return "masked"
    tok = str(raw if raw is not None else "").strip().lower()
    canon = _ACTION_POLICY_ALIASES.get(tok)
    if canon is None:
        raise ValueError(
            f"invalid action_policy mode {raw!r}; expected one of {sorted(ACTION_POLICY_MODES)}"
        )
    return canon


def normalize_action_policy(
    action_policy: Mapping[str, Mapping[str, Any]] | None = None,
    control_mask: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    """Validate and canonicalize optional per-target ``action_policy`` and ``control_mask`` mappings."""

    norm_policy: dict[str, dict[str, str]] = {}
    if isinstance(action_policy, Mapping):
        for raw_target, raw_actions in action_policy.items():
            t_name = str(raw_target or "").strip()
            if not t_name or not isinstance(raw_actions, Mapping):
                continue
            t_map: dict[str, str] = {}
            for raw_act, raw_mode in raw_actions.items():
                a_name = str(raw_act or "").strip()
                if not a_name:
                    continue
                t_map[a_name] = _normalize_policy_mode(raw_mode)
            if t_map:
                norm_policy[t_name] = t_map

    norm_mask: dict[str, list[str]] = {}
    if isinstance(control_mask, Mapping):
        for raw_target, raw_allowed in control_mask.items():
            t_name = str(raw_target or "").strip()
            if not t_name:
                continue
            if raw_allowed is None:
                norm_mask[t_name] = []
            elif isinstance(raw_allowed, str):
                cleaned = raw_allowed.strip()
                norm_mask[t_name] = [cleaned] if cleaned else []
            elif isinstance(raw_allowed, (Sequence, set, frozenset)):
                seen: set[str] = set()
                ordered: list[str] = []
                for item in raw_allowed:
                    s_item = str(item or "").strip()
                    if s_item and s_item not in seen:
                        seen.add(s_item)
                        ordered.append(s_item)
                norm_mask[t_name] = ordered
    return norm_policy, norm_mask


def infer_action_policy_from_specs(
    specs: Sequence[Mapping[str, Any] | None],
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    """Infer neutral/explicit per-target ``action_policy`` and ``control_mask`` from task specs."""

    inferred_policy: dict[str, dict[str, str]] = {}
    inferred_mask: dict[str, list[str]] = {}
    for spec in specs:
        if not isinstance(spec, Mapping):
            continue
        sp_pol, sp_mask = normalize_action_policy(spec.get("action_policy"), spec.get("control_mask"))
        for t_name, a_map in sp_pol.items():
            inferred_policy.setdefault(t_name, {}).update(a_map)
        for t_name, allowed in sp_mask.items():
            if t_name not in inferred_mask:
                inferred_mask[t_name] = list(allowed)
            else:
                merged = list(inferred_mask[t_name])
                for col in allowed:
                    if col not in merged:
                        merged.append(col)
                inferred_mask[t_name] = merged
        raw_probes = spec.get("probes")
        if isinstance(raw_probes, Sequence) and not isinstance(raw_probes, (str, bytes)):
            for probe in raw_probes:
                if not isinstance(probe, Mapping):
                    continue
                p_tgt = str(probe.get("target") or "").strip()
                p_col = str(probe.get("column") or "").strip()
                if not p_tgt or not p_col:
                    continue
                raw_sign = probe.get("expected_sign")
                if raw_sign is None or isinstance(raw_sign, bool):
                    continue
                try:
                    sgn = float(raw_sign)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(sgn) and sgn == 0.0:
                    inferred_policy.setdefault(p_tgt, {}).setdefault(p_col, "masked")
    return inferred_policy, inferred_mask


def _merge_action_policies(
    base_policy: Mapping[str, Mapping[str, str]] | None,
    base_mask: Mapping[str, Sequence[str]] | None,
    override_policy: Mapping[str, Mapping[str, Any]] | None,
    override_mask: Mapping[str, Sequence[str]] | None,
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    merged_pol: dict[str, dict[str, str]] = {
        str(t): dict(m) for t, m in (base_policy or {}).items() if isinstance(m, Mapping)
    }
    merged_mask: dict[str, list[str]] = {
        str(t): list(v) for t, v in (base_mask or {}).items()
    }
    ov_pol, ov_mask = normalize_action_policy(override_policy, override_mask)
    for t_name, a_map in ov_pol.items():
        merged_pol.setdefault(t_name, {}).update(a_map)
    for t_name, allowed in ov_mask.items():
        merged_mask[t_name] = list(allowed)
    return merged_pol, merged_mask


def resolve_action_mode(
    target_name: str,
    col_name: str,
    *,
    action_policy: Mapping[str, Mapping[str, str]] | None = None,
    control_mask: Mapping[str, Sequence[str]] | None = None,
    mask_future_columns: Collection[str] | None = None,
    control_blind: bool = False,
    is_action_col: bool = True,
) -> str:
    """Resolve effective causal policy mode in ``{'positive', 'negative', 'free', 'masked'}``."""

    if mask_future_columns and col_name in mask_future_columns:
        return "masked"
    if control_blind and is_action_col:
        return "masked"
    if action_policy:
        for t_key in (target_name, "*"):
            t_map = action_policy.get(t_key)
            if isinstance(t_map, Mapping):
                if col_name in t_map:
                    return _normalize_policy_mode(t_map[col_name])
                if "*" in t_map:
                    return _normalize_policy_mode(t_map["*"])
    if is_action_col and control_mask:
        if target_name in control_mask:
            return "free" if col_name in control_mask[target_name] else "masked"
        if "*" in control_mask:
            return "free" if col_name in control_mask["*"] else "masked"
    return "free"


def dynamic_lag_offsets(season_steps: int, max_horizon: int) -> tuple[int, int, int, int]:
    """Return 4 strictly increasing log-spaced positive lag offsets from ``season_steps`` & ``max_horizon``."""

    s_val = int(season_steps) if int(season_steps) > 1 else 0
    h_val = max(1, int(max_horizon))
    cap = max(4, min(256, s_val if s_val > 1 else max(4, h_val)))
    raw = [
        1,
        max(2, round(cap ** (1.0 / 3.0))),
        max(3, round(cap ** (2.0 / 3.0))),
        cap,
    ]
    out: list[int] = []
    for val in raw:
        v = int(val)
        if out and v <= out[-1]:
            v = out[-1] + 1
        out.append(v)
    return (out[0], out[1], out[2], out[3])


def _coerce_segment_id(raw: Any, expected_len: int | None = None) -> np.ndarray | None:
    if raw is None:
        return None
    if hasattr(raw, "to_numpy") and not isinstance(raw, np.ndarray):
        try:
            arr = np.asarray(raw.to_numpy())
        except Exception:
            arr = np.asarray(raw)
    else:
        arr = np.asarray(raw)
    flat = arr.reshape(-1)
    if expected_len is not None and flat.shape[0] != expected_len:
        return None
    n = flat.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if np.issubdtype(flat.dtype, np.integer) and not np.issubdtype(flat.dtype, np.bool_):
        return flat.astype(np.int64, copy=True)
    if flat.dtype == np.bool_:
        return flat.astype(np.int64)
    if np.issubdtype(flat.dtype, np.floating):
        ok = np.isfinite(flat) & (flat >= _INT64_MIN_F) & (flat <= _INT64_MAX_F)
        return np.where(ok, flat, -1.0).astype(np.int64)
    out = np.full(n, -1, dtype=np.int64)
    for i, v in enumerate(flat.tolist()):
        if v is None or isinstance(v, bool) or type(v).__name__ == "NAType":
            continue
        try:
            if isinstance(v, (int, np.integer)):
                iv = int(v)
                if -9223372036854775808 <= iv <= 9223372036854775807:
                    out[i] = iv
            else:
                fv = float(v)
                if math.isfinite(fv) and _INT64_MIN_F <= fv <= _INT64_MAX_F:
                    out[i] = int(fv)
        except (TypeError, ValueError, OverflowError):
            continue
    return out


def extract_segment_id(history: Any) -> np.ndarray | None:
    """Extract 1D ``int64`` segment_id from ``history.attrs['segment_id']`` or a ``'segment_id'`` column."""

    if history is None:
        return None
    try:
        n = len(history)
    except TypeError:
        return None
    attrs = getattr(history, "attrs", None)
    if isinstance(attrs, Mapping) and attrs.get("segment_id") is not None:
        seg = _coerce_segment_id(attrs["segment_id"], expected_len=n)
        if seg is not None:
            return seg
    if hasattr(history, "columns") and "segment_id" in history.columns:
        try:
            seg = _coerce_segment_id(history["segment_id"], expected_len=n)
            if seg is not None:
                return seg
        except Exception:
            return None
    if isinstance(history, Mapping) and "segment_id" in history:
        seg = _coerce_segment_id(history["segment_id"], expected_len=n)
        if seg is not None:
            return seg
    return None


def segment_ids_or_runs(
    series: np.ndarray,
    segment_id: np.ndarray | Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(finite_mask, seg_ids)`` using explicit ``segment_id`` or multi-step NaN-gap runs."""

    arr = np.asarray(series, dtype=np.float64).reshape(-1)
    fin = np.isfinite(arr)
    n = arr.shape[0]
    if segment_id is not None:
        seg = _coerce_segment_id(segment_id, expected_len=n)
        if seg is not None:
            if n == 0:
                return fin, seg
            runs = np.zeros(n, dtype=np.int64)
            if n >= 2:
                runs[1:] = np.cumsum(seg[1:] != seg[:-1], dtype=np.int64)
            runs = np.where(seg < 0, -1, runs)
            return fin, runs
    seg_fallback = np.zeros(n, dtype=np.int64)
    if n >= 2:
        seg_fallback[1:] = np.cumsum((~fin[:-1]) & (~fin[1:]), dtype=np.int64)
    return fin, seg_fallback


def _locate_segment_start(
    series: np.ndarray,
    idx: int,
    scan_floor: int,
    seg_arr: np.ndarray | None,
) -> int:
    seg_start = scan_floor
    if seg_arr is not None:
        cur_seg = int(seg_arr[idx])
        if cur_seg < 0:
            return idx
        for pos in range(idx - 1, scan_floor - 1, -1):
            if int(seg_arr[pos]) != cur_seg:
                return pos + 1
        return seg_start
    nan_run = 0
    for pos in range(idx - 1, scan_floor - 1, -1):
        if not math.isfinite(float(series[pos])):
            nan_run += 1
            if nan_run >= 2:
                return pos + nan_run
        else:
            nan_run = 0
    return seg_start


def _latest_valid_index(series: np.ndarray, seg_arr: np.ndarray | None) -> int:
    idx = int(series.shape[0]) - 1
    if idx < 0:
        return -1
    has_seg = seg_arr is not None and seg_arr.shape[0] == series.shape[0]
    latest_seg = int(seg_arr[idx]) if has_seg else None
    if latest_seg is not None and latest_seg < 0:
        return -1
    while idx >= 0 and not math.isfinite(float(series[idx])):
        if latest_seg is not None and int(seg_arr[idx]) != latest_seg:
            return -1
        idx -= 1
    if idx >= 0 and latest_seg is not None and int(seg_arr[idx]) != latest_seg:
        return -1
    return idx


def parse_target_bounds(
    spec: Mapping[str, Any] | None,
    target_name: str,
) -> tuple[float | None, float | None]:
    """Parse ``spec['bounds'][target_name]`` supporting ``[lo, hi]`` or ``{'min': lo, 'max': hi}``."""

    if not isinstance(spec, Mapping):
        return None, None
    bounds_map = spec.get("bounds")
    if not isinstance(bounds_map, Mapping):
        return None, None
    raw = bounds_map.get(target_name)
    if raw is None:
        return None, None
    raw_lo: Any = None
    raw_hi: Any = None
    if isinstance(raw, Mapping):
        raw_lo = raw.get("min", raw.get("lo", raw.get("low")))
        raw_hi = raw.get("max", raw.get("hi", raw.get("high")))
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        raw_lo, raw_hi = raw[0], raw[1]
    else:
        return None, None

    def _to_bound(v: Any) -> float | None:
        if v is None or isinstance(v, bool):
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        return fv if math.isfinite(fv) else None

    lo = _to_bound(raw_lo)
    hi = _to_bound(raw_hi)
    if lo is not None and hi is not None and lo > hi:
        lo, hi = hi, lo
    return lo, hi


def is_constant_zero_target_segment(
    series: np.ndarray,
    *,
    idx: int | None = None,
    segment_id: np.ndarray | Sequence[int] | None = None,
    lower_bound: float | None = None,
    tail_window: int = 8,
    zero_tol: float = 1e-12,
) -> bool:
    """Return True when the current target segment tail is identically zero on a non-negative domain.

    Trigger conditions (strictly domain-agnostic):
    1. ``last == 0.0`` (within ``zero_tol``) and ``std == 0.0`` over the current segment's history tail.
    2. Either the declared lower bound is non-negative (``lower_bound >= 0.0``) OR no lower bound is
       declared and every finite value observed in ``series`` is non-negative (``>= 0.0``).
    """

    arr = np.asarray(series, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return False
    seg_arr = _coerce_segment_id(segment_id, expected_len=arr.shape[0]) if segment_id is not None else None
    cur_idx = _latest_valid_index(arr, seg_arr) if idx is None else int(idx)
    if cur_idx < 0 or cur_idx >= arr.shape[0]:
        return False
    last = float(arr[cur_idx])
    if not math.isfinite(last) or abs(last) > zero_tol:
        return False

    # Never clamp signed targets (e.g. lower_bound < 0) to exact zero.
    if lower_bound is not None:
        if not math.isfinite(lower_bound) or lower_bound < -zero_tol:
            return False
    else:
        finite_all = arr[: cur_idx + 1]
        finite_all = finite_all[np.isfinite(finite_all)]
        if finite_all.size == 0 or float(np.min(finite_all)) < -zero_tol:
            return False

    w_span = max(1, int(tail_window))
    scan_floor = max(0, cur_idx - w_span)
    seg_start = _locate_segment_start(arr, cur_idx, scan_floor, seg_arr)
    win = arr[max(seg_start, scan_floor) : cur_idx + 1]
    fin_win = win[np.isfinite(win)]
    if fin_win.size == 0:
        return False
    if float(np.max(np.abs(fin_win))) > zero_tol:
        return False
    return float(np.std(fin_win)) <= zero_tol


def _try_numeric_1d(val: Any) -> np.ndarray | None:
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
        return np.asarray(raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None


def _select_dataframe_numeric_cols(df: Any, *, skip_segment_id: bool = True) -> tuple[dict[str, Any], list[str]]:
    col_map: dict[str, Any] = {str(c): c for c in df.columns}
    raw_cols = list(col_map.keys())
    if hasattr(df, "select_dtypes"):
        try:
            selected = [
                str(c)
                for c in df.select_dtypes(include=[np.number, "bool"]).columns
                if (not skip_segment_id or str(c) != "segment_id")
            ]
            return col_map, selected
        except Exception:
            pass
    return col_map, [c for c in raw_cols if (not skip_segment_id or c != "segment_id")]


def _extract_history_matrix_and_cols(
    history: Any,
    *,
    history_columns: Sequence[str] | None = None,
    spec: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray | None]:
    """Normalize DataFrame / dict / 2D / 3D history into ``(arr, cols, extracted_seg_id)``."""

    seg_from_hist: np.ndarray | None = None
    if hasattr(history, "columns") and hasattr(history, "to_numpy"):
        seg_from_hist = extract_segment_id(history)
        col_map, numeric_cols = _select_dataframe_numeric_cols(history, skip_segment_id=True)
        raw_cols = list(col_map.keys())
        numeric_set = set(numeric_cols)
        target_set = (
            {str(t) for t in spec["targets"] if str(t) != "segment_id"}
            if (isinstance(spec, Mapping) and isinstance(spec.get("targets"), (list, tuple)))
            else set()
        )
        allowed_set = numeric_set | (target_set & set(raw_cols))
        if history_columns:
            req = [str(c) for c in history_columns if str(c) != "segment_id"]
            keep = [c for c in req if c in allowed_set]
            if keep:
                return _df_to_float64(history[[col_map[c] for c in keep]]), keep, seg_from_hist
            if (
                numeric_cols
                and len(req) == len(numeric_cols)
                and all(isinstance(col_map[c], (int, np.integer)) for c in numeric_cols)
            ):
                return _df_to_float64(history[[col_map[c] for c in numeric_cols]]), req, seg_from_hist
        cols = [c for c in raw_cols if c in allowed_set]
        if not cols:
            n_rows = len(history) if hasattr(history, "__len__") else 0
            return np.zeros((n_rows, 0), dtype=np.float64), [], seg_from_hist
        return _df_to_float64(history[[col_map[c] for c in cols]]), cols, seg_from_hist

    if isinstance(history, Mapping):
        seg_from_hist = extract_segment_id(history)
        key_map = {str(k): k for k in history if str(k) != "segment_id"}
        if history_columns:
            req = [str(c) for c in history_columns if str(c) != "segment_id" and str(c) in key_map]
            cand_keys = req if req else list(key_map.keys())
        else:
            cand_keys = list(key_map.keys())
        valid_keys: list[str] = []
        cols_arr: list[np.ndarray] = []
        for sk in cand_keys:
            vec = _try_numeric_1d(history[key_map[sk]])
            if vec is not None:
                valid_keys.append(sk)
                cols_arr.append(vec)
        mat = np.column_stack(cols_arr) if cols_arr else np.zeros((0, 0), dtype=np.float64)
        return mat, valid_keys, seg_from_hist

    arr = np.asarray(history, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_cols = int(arr.shape[-1]) if arr.ndim >= 2 else 0
    cols = [str(c) for c in history_columns] if history_columns else _infer_spec_columns(spec, n_cols)
    if "segment_id" in cols and arr.ndim == 2:
        si = cols.index("segment_id")
        if si < arr.shape[1]:
            seg_from_hist = _coerce_segment_id(arr[:, si], expected_len=arr.shape[0])
    return arr, cols, seg_from_hist


def _df_to_float64(obj: Any) -> np.ndarray:
    """Convert a DataFrame/Series slice to float64, mapping nullable pandas NA values to NaN."""

    try:
        return np.asarray(obj.to_numpy(dtype=np.float64, na_value=np.nan, copy=False), dtype=np.float64)
    except TypeError:
        return np.asarray(obj.to_numpy(dtype=np.float64, copy=False), dtype=np.float64)


def _infer_spec_columns(spec: Mapping[str, Any] | None, n_cols: int) -> list[str]:
    if isinstance(spec, Mapping):
        raw_cols = spec.get("columns") or ()
        names: list[str] = []
        for entry in raw_cols:
            if isinstance(entry, Mapping) and entry.get("name"):
                names.append(str(entry["name"]))
            elif isinstance(entry, str) and entry:
                names.append(entry)
        if len(names) == n_cols:
            return names
        targets = [str(t) for t in (spec.get("targets") or ())]
        if len(targets) == n_cols:
            return targets
    return [f"col_{i}" for i in range(n_cols)]


def _extract_future_matrix_and_cols(
    future: Any,
    *,
    future_columns: Sequence[str] | None = None,
    spec: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray | None, list[str]]:
    if future is None:
        return None, []
    if hasattr(future, "columns") and hasattr(future, "to_numpy"):
        col_map, numeric_cols = _select_dataframe_numeric_cols(future, skip_segment_id=True)
        numeric_set = set(numeric_cols)
        if future_columns:
            req = [str(c) for c in future_columns if str(c) != "segment_id"]
            keep = [c for c in req if c in numeric_set]
            if keep:
                arr = _df_to_float64(future[[col_map[c] for c in keep]])
                return (arr if arr.size > 0 else None), (keep if arr.size > 0 else [])
            if (
                numeric_cols
                and len(req) == len(numeric_cols)
                and all(isinstance(col_map[c], (int, np.integer)) for c in numeric_cols)
            ):
                arr = _df_to_float64(future[[col_map[c] for c in numeric_cols]])
                return (arr if arr.size > 0 else None), (req if arr.size > 0 else [])
        if not numeric_cols:
            return None, []
        arr = _df_to_float64(future[[col_map[c] for c in numeric_cols]])
        return (arr if arr.size > 0 else None), (numeric_cols if arr.size > 0 else [])
    if isinstance(future, Mapping):
        key_map = {str(k): k for k in future if str(k) != "segment_id"}
        if not key_map:
            return None, []
        if future_columns:
            req = [str(c) for c in future_columns if str(c) != "segment_id" and str(c) in key_map]
            cand_keys = req if req else list(key_map.keys())
        else:
            cand_keys = list(key_map.keys())
        valid_keys: list[str] = []
        cols_arr: list[np.ndarray] = []
        for sk in cand_keys:
            vec = _try_numeric_1d(future[key_map[sk]])
            if vec is not None:
                valid_keys.append(sk)
                cols_arr.append(vec)
        if not cols_arr:
            return None, []
        mat = np.column_stack(cols_arr)
        return (mat if mat.size > 0 else None), (valid_keys if mat.size > 0 else [])
    arr = np.asarray(future, dtype=np.float64)
    if arr.size == 0:
        return None, []
    if arr.ndim == 1:
        arr = arr[:, None]
    n_f = int(arr.shape[-1])
    if future_columns:
        return arr, [str(c) for c in future_columns]
    if isinstance(spec, Mapping):
        kfc = [str(c) for c in (spec.get("known_future_columns") or ())]
        if len(kfc) == n_f:
            return arr, kfc
        kfs = [
            str(e["name"])
            for e in (spec.get("known_future_specs") or ())
            if isinstance(e, Mapping) and e.get("name")
        ]
        if len(kfs) == n_f:
            return arr, kfs
    return arr, [f"fut_{i}" for i in range(n_f)]


def apply_physical_postprocess(
    forecasts: Mapping[str, Sequence[float]] | np.ndarray,
    history: Any,
    spec: Mapping[str, Any] | None = None,
    *,
    history_columns: Sequence[str] | None = None,
    segment_id: np.ndarray | Sequence[int] | None = None,
    tail_window: int | None = None,
    target_layout: str = "targets_first",
    targets: Sequence[str] | None = None,
) -> dict[str, list[float]] | np.ndarray:
    """Preserve exact ``0.0`` on constant-zero non-negative target segments and clip to ``spec['bounds']``.

    Supports:
    - ``dict[str, list[float]]`` forecast dicts (single origin)
    - 1D ``(H,)`` / 2D ``(n_targets, H)`` or ``(H, n_targets)`` forecast arrays (single origin)
    - 3D ``(N, H, n_targets)`` or ``(N, n_targets, H)`` batched forecast arrays
    """

    hist_arr, hist_cols, hist_seg = _extract_history_matrix_and_cols(
        history, history_columns=history_columns, spec=spec
    )
    eff_seg = segment_id if segment_id is not None else hist_seg
    col_idx = {c: i for i, c in enumerate(hist_cols)}

    if tail_window is None:
        raw_s = (spec or {}).get("season_steps") if isinstance(spec, Mapping) else None
        s_val = int(raw_s) if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and int(raw_s) > 1 else 0
        raw_hs = [int(h) for h in ((spec or {}).get("horizons") or (1,))] if isinstance(spec, Mapping) else [1]
        lags = dynamic_lag_offsets(s_val, max(raw_hs) if raw_hs else 1)
        eff_tail_window = max(lags[-1], 8)
    else:
        eff_tail_window = max(1, int(tail_window))

    def _clip_scalar(v: float, lo: float | None, hi: float | None) -> float:
        if not math.isfinite(v):
            return v
        if lo is not None and v < lo:
            v = lo
        if hi is not None and v > hi:
            v = hi
        return v

    def _postprocess_one_target_vec(
        vals: Sequence[float] | np.ndarray,
        t_name: str,
        hist_2d: np.ndarray,
        seg_1d: np.ndarray | Sequence[int] | None,
    ) -> list[float]:
        lo, hi = parse_target_bounds(spec, t_name)
        is_cz = False
        if t_name in col_idx and hist_2d.ndim == 2 and col_idx[t_name] < hist_2d.shape[1]:
            is_cz = is_constant_zero_target_segment(
                hist_2d[:, col_idx[t_name]],
                segment_id=seg_1d,
                lower_bound=lo,
                tail_window=eff_tail_window,
            )
        out_list: list[float] = []
        for raw_v in vals:
            fv = 0.0 if is_cz else float(raw_v)
            out_list.append(_clip_scalar(fv, lo, hi))
        return out_list

    if isinstance(forecasts, Mapping):
        hist_2d = hist_arr[-1] if hist_arr.ndim == 3 else hist_arr
        seg_1d = eff_seg[-1] if (isinstance(eff_seg, np.ndarray) and eff_seg.ndim == 2) else eff_seg
        return {
            str(t_name): _postprocess_one_target_vec(vec, str(t_name), hist_2d, seg_1d)
            for t_name, vec in forecasts.items()
        }

    fc = np.asarray(forecasts, dtype=np.float64).copy()
    eff_targets = (
        [str(t) for t in targets]
        if targets
        else [str(t) for t in ((spec or {}).get("targets") or ())]
        if isinstance(spec, Mapping)
        else []
    )

    if fc.ndim == 1:
        hist_2d = hist_arr[-1] if hist_arr.ndim == 3 else hist_arr
        seg_1d = eff_seg[-1] if (isinstance(eff_seg, np.ndarray) and eff_seg.ndim == 2) else eff_seg
        t_name = eff_targets[0] if eff_targets else (hist_cols[0] if hist_cols else "target_0")
        fc[:] = _postprocess_one_target_vec(fc, t_name, hist_2d, seg_1d)
        return fc

    if fc.ndim == 2:
        hist_2d = hist_arr[-1] if hist_arr.ndim == 3 else hist_arr
        seg_1d = eff_seg[-1] if (isinstance(eff_seg, np.ndarray) and eff_seg.ndim == 2) else eff_seg
        horizons_first = target_layout in ("horizons_first", "batch_horizons_targets")
        n_t = fc.shape[1] if horizons_first else fc.shape[0]
        names = eff_targets if len(eff_targets) == n_t else [
            eff_targets[i] if i < len(eff_targets) else (hist_cols[i] if i < len(hist_cols) else f"target_{i}")
            for i in range(n_t)
        ]
        for ti, t_name in enumerate(names):
            if horizons_first:
                fc[:, ti] = _postprocess_one_target_vec(fc[:, ti], t_name, hist_2d, seg_1d)
            else:
                fc[ti, :] = _postprocess_one_target_vec(fc[ti, :], t_name, hist_2d, seg_1d)
        return fc

    if fc.ndim == 3:
        n_orig = fc.shape[0]
        horizons_first = target_layout in ("horizons_first", "batch_horizons_targets")
        n_t = fc.shape[2] if horizons_first else fc.shape[1]
        names = eff_targets if len(eff_targets) == n_t else [
            eff_targets[i] if i < len(eff_targets) else (hist_cols[i] if i < len(hist_cols) else f"target_{i}")
            for i in range(n_t)
        ]
        for oi in range(n_orig):
            hist_2d = hist_arr[oi] if (hist_arr.ndim == 3 and oi < hist_arr.shape[0]) else hist_arr
            if isinstance(eff_seg, np.ndarray) and eff_seg.ndim == 2 and oi < eff_seg.shape[0]:
                seg_1d: Any = eff_seg[oi]
            else:
                seg_1d = eff_seg
            for ti, t_name in enumerate(names):
                if horizons_first:
                    fc[oi, :, ti] = _postprocess_one_target_vec(fc[oi, :, ti], t_name, hist_2d, seg_1d)
                else:
                    fc[oi, ti, :] = _postprocess_one_target_vec(fc[oi, ti, :], t_name, hist_2d, seg_1d)
        return fc

    return fc


def channel_lag_features(
    series: np.ndarray,
    idx: int,
    horizon: int,
    *,
    scale_floor: float = 0.0,
    season_steps: int = 0,
    max_horizon: int = 1,
    use_seasonal_anchor: bool = False,
    include_seasonal_slots: bool = False,
    segment_id: np.ndarray | Sequence[int] | None = None,
    origin_gap: int = 0,
) -> tuple[np.ndarray, float, float] | None:
    """Build affine-invariant causal lag features strictly up to ``idx``.

    Returns ``(feat_1d, anchor, scale)`` or ``None`` if ``series[idx]`` is non-finite.
    When trailing NaNs place the latest finite sample ``origin_gap > 0`` steps before the
    true origin, seasonal anchor lookup and elapsed-horizon features are aligned to the
    true origin ``idx + origin_gap`` without phase drift.
    """

    arr = np.asarray(series, dtype=np.float64).reshape(-1)
    if idx < 0 or idx >= arr.shape[0]:
        return None
    last = float(arr[idx])
    if not math.isfinite(last):
        return None
    gap = max(0, int(origin_gap))
    eff_h = int(horizon) + gap
    s_steps = int(season_steps) if int(season_steps) > 1 else 0
    eff_max_h = max(1, int(max_horizon), int(horizon))
    lags = dynamic_lag_offsets(s_steps, eff_max_h)
    lookback_span = max(lags[-1], s_steps, eff_max_h, 8)
    scan_floor = max(0, idx - lookback_span)
    seg_arr = _coerce_segment_id(segment_id, expected_len=arr.shape[0]) if segment_id is not None else None
    seg_start = _locate_segment_start(arr, idx, scan_floor, seg_arr)

    win_span = max(lags[-1], 8)
    win = arr[max(seg_start, max(0, idx - win_span)) : idx + 1]
    finite_win = win[np.isfinite(win)]
    if finite_win.size == 0:
        return None
    w_mean = float(np.mean(finite_win))
    w_std = float(np.std(finite_win))
    floor_v = float(scale_floor) if math.isfinite(scale_floor) and scale_floor > 0.0 else 0.0
    scale = max(w_std, floor_v, 1e-6)

    def _val(offset: int) -> float:
        pos = idx - offset
        if pos < seg_start:
            return last
        v = float(arr[pos])
        return v if math.isfinite(v) else last

    p_l0, p_l1, p_l2, p_l3 = _val(lags[0]), _val(lags[1]), _val(lags[2]), _val(lags[3])
    run_cap = max(8, lookback_span)
    run_len = 0
    k = idx
    while k >= seg_start and run_len < run_cap and math.isfinite(float(arr[k])):
        run_len += 1
        k -= 1
    h_scale = float(max(eff_max_h, s_steps if s_steps > 1 else 1))
    raw_feats = [
        (last - w_mean) / scale,
        (last - p_l0) / scale,
        (last - p_l1) / scale,
        (last - p_l2) / scale,
        (last - p_l3) / scale,
        (p_l0 - p_l1) / scale,
        float(run_len) / float(run_cap),
        math.log1p(float(eff_h)),
        float(eff_h) / h_scale,
    ]
    anchor = last
    if s_steps > 1:
        s_anc = _val(s_steps - eff_h) if 0 < eff_h <= s_steps else last
        s_prev = _val(s_steps)
        if use_seasonal_anchor:
            anchor = s_anc
        raw_feats.extend([
            (s_anc - last) / scale,
            (last - s_prev) / scale,
            (s_anc - w_mean) / scale,
            1.0 if use_seasonal_anchor else 0.0,
        ])
    elif include_seasonal_slots:
        raw_feats.extend([0.0, 0.0, 0.0, 0.0])
    feat = np.clip(np.asarray(raw_feats, dtype=np.float64), -10.0, 10.0)
    return feat, anchor, scale


def _shared_column_intersection(
    prefix_items: Sequence[Mapping[str, Any]],
    feature_schema: Mapping[str, Any],
    *,
    max_exog: int = DEFAULT_MAX_EXOG,
) -> tuple[list[str], list[str]]:
    if not prefix_items:
        return [], []
    first_spec = dict(prefix_items[0].get("spec") or {})
    first_targets = [str(t) for t in (first_spec.get("targets") or ())]
    target_sets = [
        {str(t) for t in ((it.get("spec") or {}).get("targets") or ()) if str(t) in (it.get("columns") or ())}
        for it in prefix_items
    ]
    shared_targets = [t for t in first_targets if all(t in ts for ts in target_sets)]

    exog_sets: list[set[str]] = []
    for it in prefix_items:
        cols = [str(c) for c in (it.get("columns") or ())]
        t_set = {str(t) for t in ((it.get("spec") or {}).get("targets") or ())}
        exog_sets.append({c for c in cols if c not in t_set and c != "segment_id"})
    common_exog = sorted(set.intersection(*exog_sets)) if exog_sets else []

    requested = feature_schema.get("exog_columns")
    if isinstance(requested, (list, tuple)):
        common_exog = [str(c) for c in requested if str(c) in common_exog]

    if feature_schema.get("univariate_only") is True:
        common_exog = []
    elif len(common_exog) > max_exog:
        common_exog = common_exog[:max_exog]
    return shared_targets, common_exog


def _fit_task_exog_stats(
    cols: Sequence[str],
    vals: np.ndarray,
    target_set: set[str] | frozenset[str],
    col_roles: Mapping[str, str],
) -> tuple[dict[str, list[tuple[int, str, float, float]]], dict[str, tuple[int, float, float]]]:
    """Per-task causal fit stats for exogenous columns grouped by canonical role bucket."""

    buckets: dict[str, list[tuple[int, str, float, float]]] = {b: [] for b in ROLE_BUCKETS}
    col_stats: dict[str, tuple[int, float, float]] = {}
    if vals.ndim != 2 or vals.shape[0] == 0:
        return buckets, col_stats
    for ci, col in enumerate(cols):
        if col in target_set or ci >= vals.shape[1] or col == "segment_id":
            continue
        bucket = canonical_role_bucket(col_roles.get(col, ""))
        arr = vals[:, ci]
        fin = arr[np.isfinite(arr)]
        if fin.size == 0:
            if bucket == "action":
                buckets[bucket].append((ci, col, 0.0, 0.0))
                col_stats[col] = (ci, 0.0, 0.0)
            continue
        med_v = float(np.median(fin))
        std_v = float(np.std(fin))
        if not math.isfinite(std_v) or std_v <= 1e-8:
            if bucket == "action":
                buckets[bucket].append((ci, col, med_v, 0.0))
                col_stats[col] = (ci, med_v, 0.0)
            continue
        buckets[bucket].append((ci, col, med_v, std_v))
        col_stats[col] = (ci, med_v, std_v)
    return buckets, col_stats


def _fit_task_future_stats(
    fcols: Sequence[str],
    fit_future: np.ndarray | None,
    future_roles: Mapping[str, str],
    pairings: Mapping[str, str],
    past_col_stats: Mapping[str, tuple[int, float, float]],
    *,
    preserve_all_placeholders: bool = True,
) -> dict[str, list[tuple[int, str, int | None, float, float]]]:
    """Per-task causal fit stats for known-future columns grouped by canonical role bucket.

    Preserves declaration order across ALL role buckets via zero-std placeholders when
    ``preserve_all_placeholders=True`` so per-column slot indices never shift between prefix
    training and serving.
    """

    buckets: dict[str, list[tuple[int, str, int | None, float, float]]] = {b: [] for b in ROLE_BUCKETS}
    if not fcols or fit_future is None:
        return buckets
    arr = np.asarray(fit_future, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] == 0:
        return buckets
    for fci, fcol in enumerate(fcols):
        if fci >= arr.shape[2]:
            continue
        bucket = canonical_role_bucket(future_roles.get(fcol, ""))
        past_name = pairings.get(fcol, fcol)
        p_stat = past_col_stats.get(past_name)
        if p_stat is not None and math.isfinite(p_stat[2]) and p_stat[2] > 1e-8:
            past_ci, med_v, std_v = p_stat
            buckets[bucket].append((fci, fcol, past_ci, med_v, std_v))
            continue
        past_ci_opt = p_stat[0] if p_stat is not None else None
        sl = arr[:, :, fci]
        fin = sl[np.isfinite(sl)]
        if fin.size == 0:
            if preserve_all_placeholders or bucket == "action":
                med_p = p_stat[1] if p_stat is not None else 0.0
                buckets[bucket].append((fci, fcol, past_ci_opt, med_p, 0.0))
            continue
        med_v = float(np.median(fin))
        std_v = float(np.std(fin))
        if not math.isfinite(std_v) or std_v <= 1e-8:
            if preserve_all_placeholders or bucket == "action":
                buckets[bucket].append((fci, fcol, past_ci_opt, med_v, 0.0))
            continue
        buckets[bucket].append((fci, fcol, past_ci_opt, med_v, std_v))
    return buckets


def _role_exog_vector(
    vals: np.ndarray,
    idx: int,
    buckets: Mapping[str, Sequence[tuple[int, str, float, float]]],
    *,
    role_buckets: Sequence[str] = ROLE_BUCKETS,
    segment_id: np.ndarray | None = None,
) -> np.ndarray:
    """Fixed-width ``(len(role_buckets)*4,)`` role summary: ``[mean(z), std(z), mean(dz), max|dz|]``."""

    same_prev = idx > 0 and (
        segment_id is None
        or (
            segment_id.shape[0] == vals.shape[0]
            and int(segment_id[idx]) >= 0
            and int(segment_id[idx - 1]) == int(segment_id[idx])
        )
    )
    prev = (idx - 1) if same_prev else idx
    out = np.zeros(len(role_buckets) * 4, dtype=np.float64)
    for bi, b in enumerate(role_buckets):
        entries = buckets.get(b) or ()
        if not entries:
            continue
        zs: list[float] = []
        dzs: list[float] = []
        for ci, _cname, med_v, std_v in entries:
            if ci >= vals.shape[1] or not math.isfinite(std_v) or std_v <= 1e-8:
                continue
            c0 = float(vals[idx, ci])
            if not math.isfinite(c0):
                continue
            z = max(-10.0, min(10.0, (c0 - med_v) / std_v))
            zs.append(z)
            c1 = float(vals[prev, ci])
            dz = max(-10.0, min(10.0, (c0 - c1) / std_v)) if math.isfinite(c1) else 0.0
            dzs.append(dz)
        if zs:
            base = bi * 4
            out[base] = float(np.mean(zs))
            out[base + 1] = float(np.std(zs)) if len(zs) >= 2 else 0.0
            out[base + 2] = float(np.mean(dzs)) if dzs else 0.0
            out[base + 3] = float(max(abs(v) for v in dzs)) if dzs else 0.0
    return out


def _pack_role_future_slots(
    future_buckets: Mapping[str, Sequence[tuple[int, str, int | None, float, float]]],
    role_future_slots: Mapping[str, int],
    *,
    role_buckets: Sequence[str] = ROLE_BUCKETS,
    shared_future_columns: Mapping[str, Sequence[str]] | None = None,
    control_blind: bool = False,
) -> list[Sequence[tuple[int, str, int | None, float, float]]]:
    """Pack per-role future entries into fixed-width per-column slots cleanly bounded per role."""

    groups: list[Sequence[tuple[int, str, int | None, float, float]]] = []
    for b in role_buckets:
        n_slots = max(0, int(role_future_slots.get(b, 0)))
        if n_slots == 0:
            continue
        if control_blind and b == "action":
            groups.extend(() for _ in range(n_slots))
            continue
        raw_entries = list(future_buckets.get(b) or ())
        shared_names = list((shared_future_columns or {}).get(b) or ())
        if shared_names and raw_entries:
            by_name = {entry[1]: entry for entry in raw_entries}
            if any(name in by_name for name in shared_names):
                ordered: list[tuple[int, str, int | None, float, float]] = []
                used: set[str] = set()
                for name in shared_names:
                    if name in by_name:
                        ordered.append(by_name[name])
                        used.add(name)
                    else:
                        ordered.append((-1, name, None, 0.0, 0.0))
                for entry in raw_entries:
                    if entry[1] not in used:
                        ordered.append(entry)
                raw_entries = ordered
        if n_slots == 1:
            groups.append(tuple(raw_entries))
        elif len(raw_entries) <= n_slots:
            target_len = len(groups) + n_slots
            for entry in raw_entries:
                groups.append((entry,))
            while len(groups) < target_len:
                groups.append(())
        else:
            for entry in raw_entries[: n_slots - 1]:
                groups.append((entry,))
            groups.append(tuple(raw_entries[n_slots - 1 :]))
    return groups


def _future_slot_features_from_2d(
    vals: np.ndarray,
    idx: int,
    horizon: int,
    fut_2d: np.ndarray | None,
    slot_groups: Sequence[Sequence[tuple[int, str, int | None, float, float]]],
    *,
    masked_columns: Collection[str] | None = None,
) -> np.ndarray:
    """Compute ``[fz, fdz, pdz]`` per slot from a 2D ``(H_fut, F)`` future matrix at origin ``idx``.

    Any future column present in ``masked_columns`` is strictly hard-zeroed before feature computation,
    guaranteeing exact zero sensitivity (``∂feat / ∂u_masked ≡ 0``).
    """

    out = np.zeros(len(slot_groups) * 3, dtype=np.float64)
    if fut_2d is None or fut_2d.ndim != 2 or horizon < 1 or horizon > fut_2d.shape[0]:
        return out
    for slot_idx, entries in enumerate(slot_groups):
        if not entries:
            continue
        fzs: list[float] = []
        fdzs: list[float] = []
        pdzs: list[float] = []
        for fci, fname, past_ci, med_v, std_v in entries:
            if masked_columns and fname in masked_columns:
                continue
            if fci < 0 or fci >= fut_2d.shape[1] or not math.isfinite(std_v) or std_v <= 1e-8:
                continue
            fv = float(fut_2d[horizon - 1, fci])
            if not math.isfinite(fv):
                continue
            fz = max(-10.0, min(10.0, (fv - med_v) / std_v))
            pv: float | None = None
            if past_ci is not None and 0 <= idx < vals.shape[0] and 0 <= past_ci < vals.shape[1]:
                raw_pv = float(vals[idx, past_ci])
                if math.isfinite(raw_pv):
                    pv = raw_pv
            if pv is not None:
                fdz = max(-10.0, min(10.0, (fv - pv) / std_v))
            elif horizon > 1 and math.isfinite(float(fut_2d[0, fci])):
                fdz = max(-10.0, min(10.0, (fv - float(fut_2d[0, fci])) / std_v))
            else:
                fdz = fz
            path_sl = fut_2d[:horizon, fci]
            fin_p = path_sl[np.isfinite(path_sl)]
            p_mean = float(np.mean(fin_p)) if fin_p.size else fv
            ref = pv if pv is not None else med_v
            pdz = max(-10.0, min(10.0, (p_mean - ref) / std_v))
            fzs.append(fz)
            fdzs.append(fdz)
            pdzs.append(pdz)
        if fzs:
            base = slot_idx * 3
            out[base] = float(np.mean(fzs))
            out[base + 1] = float(np.mean(fdzs))
            out[base + 2] = float(np.mean(pdzs))
    return out


def _resolve_role_future_slots(feature_schema: Mapping[str, Any]) -> dict[str, int]:
    """Resolve per-role future slot counts for both V2 (per-column) and legacy V1 manifests."""

    role_buckets = tuple(str(b) for b in (feature_schema.get("role_buckets") or ROLE_BUCKETS))
    raw_slots = feature_schema.get("role_future_slots")
    if isinstance(raw_slots, Mapping):
        return {b: max(0, int(raw_slots.get(b, 0))) for b in role_buckets}
    # Legacy V1 fallback: action_future_slots for 'action' (capped at 6) and 1 pooled slot per remaining bucket.
    act_slots = max(1, min(6, int(feature_schema.get("action_future_slots", 1))))
    out: dict[str, int] = {}
    for i, b in enumerate(role_buckets):
        out[b] = act_slots if i == 0 else 1
    return out


def _resolve_task_season_cfg(
    spec: Mapping[str, Any] | None,
    feature_schema: Mapping[str, Any],
) -> tuple[int, tuple[int, ...]]:
    if not bool(feature_schema.get("has_seasonal_features", False)):
        return 1, ()
    raw_s = (spec or {}).get("season_steps") if isinstance(spec, Mapping) else None
    schema_s_raw = feature_schema.get("season_steps", 0)
    schema_s = (
        int(schema_s_raw)
        if isinstance(schema_s_raw, int) and not isinstance(schema_s_raw, bool) and schema_s_raw > 1
        else 0
    )
    if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool):
        task_s = int(raw_s) if int(raw_s) > 1 else 1
    else:
        task_s = schema_s if schema_s > 1 else 1
    if task_s <= 1:
        return 1, ()
    tid = str((spec or {}).get("task") or "") if isinstance(spec, Mapping) else ""
    sh_by_task = feature_schema.get("seasonal_horizons_by_task") or {}
    if tid and isinstance(sh_by_task, Mapping) and tid in sh_by_task:
        return task_s, tuple(int(h) for h in sh_by_task[tid])
    sh_by_season = feature_schema.get("seasonal_horizons_by_season") or {}
    if isinstance(sh_by_season, Mapping) and str(task_s) in sh_by_season:
        return task_s, tuple(int(h) for h in sh_by_season[str(task_s)])
    if task_s == schema_s:
        return task_s, tuple(int(h) for h in (feature_schema.get("seasonal_horizons") or ()))
    return task_s, ()


def build_tabular_train_dataset(
    prefix_items: Sequence[Mapping[str, Any]],
    feature_schema: Mapping[str, Any] | None = None,
    *,
    action_policy: Mapping[str, Mapping[str, Any]] | None = None,
    control_mask: Mapping[str, Sequence[str]] | None = None,
    max_exog: int = DEFAULT_MAX_EXOG,
    max_samples_per_series: int = DEFAULT_MAX_SAMPLES_PER_SERIES,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build strictly causal tabular training ``(X_train, y_train, resolved_schema)`` from prefix items.

    Fixes V20's future environment scalar averaging bug by allocating dedicated per-column future
    slots for every canonical role bucket (up to ``ROLE_FUTURE_SLOT_CAPS``), supports per-target
    causal ``action_policy`` / ``control_mask`` hard-zeroing before feature projection, preserves
    per-target identity across heterogeneous multi-target suites, and records full causal prefix
    statistics in ``resolved_schema`` for exact train/serve parity.
    """

    fschema = dict(feature_schema or {})
    shared_targets, shared_exog = _shared_column_intersection(prefix_items, fschema, max_exog=max_exog)
    resolved_schema: dict[str, Any] = dict(fschema)
    control_blind = bool(fschema.get("control_blind", False))
    if control_blind:
        resolved_schema["control_blind"] = True

    spec_inferred_pol, spec_inferred_mask = infer_action_policy_from_specs(
        [it.get("spec") if isinstance(it.get("spec"), Mapping) else None for it in prefix_items]
    )
    eff_action_policy, eff_control_mask = _merge_action_policies(
        spec_inferred_pol,
        spec_inferred_mask,
        fschema.get("action_policy"),
        fschema.get("control_mask"),
    )
    if action_policy is not None or control_mask is not None:
        eff_action_policy, eff_control_mask = _merge_action_policies(
            eff_action_policy,
            eff_control_mask,
            action_policy,
            control_mask,
        )
    has_per_target_policy = bool(eff_action_policy or eff_control_mask)
    univariate_only = fschema.get("univariate_only") is True
    explicit_empty_exog = (
        isinstance(fschema.get("exog_columns"), (list, tuple)) and len(fschema["exog_columns"]) == 0
    )
    has_any_exog = any(
        any(
            str(c) not in {str(t) for t in ((it.get("spec") or {}).get("targets") or ())}
            and str(c) != "segment_id"
            for c in (it.get("columns") or ())
        )
        for it in prefix_items
    )
    use_role_exog = (
        not univariate_only
        and not explicit_empty_exog
        and ((not shared_exog and has_any_exog) or fschema.get("role_semantic_exog") is True)
    )
    use_role_future = not univariate_only and any(
        it.get("fit_future") is not None and bool(it.get("future_columns")) for it in prefix_items
    )

    # 1. Past shared exogenous pooled stats (when homogeneous)
    active_exog = [] if use_role_exog else list(shared_exog)
    exog_med: list[float] = []
    exog_std: list[float] = []
    if active_exog:
        pooled_cols: list[list[np.ndarray]] = [[] for _ in active_exog]
        for it in prefix_items:
            cols = [str(c) for c in (it.get("columns") or ())]
            vals = np.asarray(it["values"], dtype=np.float64)
            if vals.ndim != 2 or vals.shape[0] == 0:
                continue
            col_idx = {c: i for i, c in enumerate(cols)}
            for ei, ec in enumerate(active_exog):
                if ec in col_idx and col_idx[ec] < vals.shape[1]:
                    v = vals[:, col_idx[ec]]
                    fin = v[np.isfinite(v)]
                    if fin.size:
                        pooled_cols[ei].append(fin)
        live_exog: list[str] = []
        for ei, ec in enumerate(active_exog):
            if not pooled_cols[ei]:
                continue
            cat_v = np.concatenate(pooled_cols[ei])
            med_v = float(np.median(cat_v))
            std_v = float(np.std(cat_v))
            if not math.isfinite(std_v) or std_v <= 1e-8:
                continue
            live_exog.append(ec)
            exog_med.append(med_v)
            exog_std.append(std_v)
        active_exog = live_exog

    # 2. Prefix-only per-target robust scales + trained target/horizon inventory
    pooled_targets: dict[str, list[np.ndarray]] = {}
    trained_targets_order: list[str] = []
    trained_horizons_set: set[int] = set()
    for it in prefix_items:
        cols = [str(c) for c in (it.get("columns") or ())]
        vals = np.asarray(it["values"], dtype=np.float64)
        spec = dict(it.get("spec") or {})
        for h in spec.get("horizons") or (1,):
            trained_horizons_set.add(int(h))
        if vals.ndim != 2 or vals.shape[0] == 0:
            continue
        col_idx = {c: i for i, c in enumerate(cols)}
        for t_name in spec.get("targets") or ():
            ts = str(t_name)
            if ts not in trained_targets_order:
                trained_targets_order.append(ts)
            if ts in col_idx and col_idx[ts] < vals.shape[1]:
                v = vals[:, col_idx[ts]]
                fin = v[np.isfinite(v)]
                if fin.size:
                    pooled_targets.setdefault(ts, []).append(fin)
    target_scales: dict[str, float] = {}
    for t_name, chunks in pooled_targets.items():
        std_t = float(np.std(np.concatenate(chunks)))
        if math.isfinite(std_t) and std_t > 1e-8:
            target_scales[t_name] = std_t
    global_target_scale = float(np.median(list(target_scales.values()))) if target_scales else 0.0
    include_target_identity = bool(fschema.get("include_target_identity", False)) or has_per_target_policy
    if len(shared_targets) > 1:
        target_onehot_names = list(shared_targets)
    elif include_target_identity and len(trained_targets_order) > 1:
        target_onehot_names = list(trained_targets_order)
    else:
        target_onehot_names = []
    target_onehot_idx = {t: i for i, t in enumerate(target_onehot_names)}

    # 3. Prefix-only per-task & per-regime seasonal anchor detection
    task_season_map: dict[str, int] = {}
    task_seasonal_horizons_map: dict[str, list[int]] = {}
    regime_h_sq_err: dict[int, dict[int, list[tuple[float, float]]]] = {}
    task_h_sq_err_map: dict[str, dict[int, list[tuple[float, float]]]] = {}
    for it in prefix_items:
        tid = str(it.get("task_id") or "")
        spec = dict(it.get("spec") or {})
        raw_s = spec.get("season_steps")
        task_s = (
            int(raw_s)
            if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and int(raw_s) > 1
            else 1
        )
        task_season_map[tid] = task_s
        if task_s <= 1:
            task_seasonal_horizons_map[tid] = []
            continue
        cols = [str(c) for c in (it.get("columns") or ())]
        vals = np.asarray(it["values"], dtype=np.float64)
        if vals.ndim != 2 or vals.shape[0] <= task_s + 2:
            task_seasonal_horizons_map[tid] = []
            continue
        col_idx = {c: i for i, c in enumerate(cols)}
        t_err: dict[int, list[tuple[float, float]]] = {}
        r_err = regime_h_sq_err.setdefault(task_s, {})
        for t_name in spec.get("targets") or ():
            if t_name not in col_idx:
                continue
            series = vals[:, col_idx[t_name]]
            fin, seg_ids = segment_ids_or_runs(series, it.get("segment_id"))
            t_sc = target_scales.get(str(t_name), global_target_scale)
            inv_sc = 1.0 / max(t_sc, 1e-6)
            for h in (int(x) for x in (spec.get("horizons") or (1,))):
                if not (0 < h < task_s) or series.shape[0] <= h + task_s:
                    continue
                t_pairs = t_err.setdefault(h, [])
                r_pairs = r_err.setdefault(h, [])
                start_s = max(task_s - h, series.shape[0] - h - max_samples_per_series)
                for idx in range(start_s, series.shape[0] - h):
                    s_pos = idx + h - task_s
                    if not (fin[idx] and fin[idx + h] and fin[s_pos]):
                        continue
                    if seg_ids[idx] < 0 or seg_ids[idx + h] != seg_ids[idx] or seg_ids[s_pos] != seg_ids[idx]:
                        continue
                    yf = float(series[idx + h])
                    pair_v = (
                        ((float(series[idx]) - yf) * inv_sc) ** 2,
                        ((float(series[s_pos]) - yf) * inv_sc) ** 2,
                    )
                    t_pairs.append(pair_v)
                    r_pairs.append(pair_v)
        task_h_sq_err_map[tid] = t_err

    seasonal_horizons_by_season: dict[str, list[int]] = {}
    for s_val in sorted(set(task_season_map.values())):
        if s_val <= 1:
            seasonal_horizons_by_season["1"] = []
            continue
        sh_list: list[int] = []
        for h, pairs in sorted((regime_h_sq_err.get(s_val) or {}).items()):
            if len(pairs) >= 16:
                p_mse = sum(p for p, _ in pairs) / len(pairs)
                s_mse = sum(s for _, s in pairs) / len(pairs)
                if s_mse < p_mse:
                    sh_list.append(h)
        seasonal_horizons_by_season[str(s_val)] = sh_list

    for tid, task_s in task_season_map.items():
        if task_s <= 1:
            task_seasonal_horizons_map[tid] = []
            continue
        t_err = task_h_sq_err_map.get(tid) or {}
        regime_sh = set(seasonal_horizons_by_season.get(str(task_s), ()))
        chosen_sh: list[int] = []
        for h in sorted(set(t_err) | regime_sh):
            pairs = t_err.get(h) or ()
            if len(pairs) >= 16:
                p_mse = sum(p for p, _ in pairs) / len(pairs)
                s_mse = sum(s for _, s in pairs) / len(pairs)
                if s_mse < p_mse:
                    chosen_sh.append(h)
            elif h in regime_sh:
                chosen_sh.append(h)
        task_seasonal_horizons_map[tid] = chosen_sh

    distinct_seasons = sorted(set(task_season_map.values()))
    has_any_season = any(s > 1 for s in distinct_seasons)
    single_season = distinct_seasons[0] if len(distinct_seasons) == 1 else None

    # 4. Prepare per-task role exog & per-column future stats (with pooled prefix fallback stats)
    exog_med_arr = np.asarray(exog_med, dtype=np.float64)
    exog_std_arr = np.asarray(exog_std, dtype=np.float64)
    tab_prepared: list[
        tuple[
            str,
            dict[str, Any],
            np.ndarray,
            dict[str, int],
            list[int],
            dict[str, list[tuple[int, str, float, float]]],
            dict[str, list[tuple[int, str, int | None, float, float]]],
            np.ndarray | None,
            Any,
        ]
    ] = []

    role_max_fut_cols: dict[str, int] = {b: 0 for b in ROLE_BUCKETS}
    exog_col_stats_by_task: dict[str, dict[str, list[float]]] = {}
    future_col_stats_by_task: dict[str, dict[str, list[float]]] = {}
    pooled_exog_chunks: dict[str, list[np.ndarray]] = {}
    pooled_fut_chunks: dict[str, list[np.ndarray]] = {}
    per_task_fut_names_by_role: dict[str, list[list[str]]] = {b: [] for b in ROLE_BUCKETS}

    for it in prefix_items:
        tid = str(it.get("task_id") or "")
        cols = [str(c) for c in (it.get("columns") or ())]
        vals = np.asarray(it["values"], dtype=np.float64)
        spec = dict(it.get("spec") or {})
        if vals.ndim != 2 or vals.shape[0] < 8:
            continue
        col_idx = {c: i for i, c in enumerate(cols)}
        ex_indices = [col_idx[c] for c in active_exog] if active_exog else []
        role_buckets_t: dict[str, list[tuple[int, str, float, float]]] = {b: [] for b in ROLE_BUCKETS}
        future_buckets_t: dict[str, list[tuple[int, str, int | None, float, float]]] = {b: [] for b in ROLE_BUCKETS}
        fit_fut_t: np.ndarray | None = None
        if use_role_exog or use_role_future:
            t_set = {str(t) for t in (spec.get("targets") or ())}
            role_buckets_t, past_stats_t = _fit_task_exog_stats(cols, vals, t_set, task_column_roles(spec))
            if use_role_exog:
                t_ex_stats: dict[str, list[float]] = {}
                for cname, (ci_p, mv, sv) in past_stats_t.items():
                    if math.isfinite(sv) and sv > 1e-8:
                        t_ex_stats[cname] = [mv, sv]
                    fin_p = vals[:, ci_p]
                    fin_p = fin_p[np.isfinite(fin_p)]
                    if fin_p.size:
                        pooled_exog_chunks.setdefault(cname, []).append(fin_p)
                if tid and t_ex_stats:
                    exog_col_stats_by_task[tid] = t_ex_stats
            if use_role_future:
                fcols_t = [str(c) for c in (it.get("future_columns") or ())]
                if it.get("fit_future") is not None and fcols_t:
                    fit_fut_t = np.asarray(it["fit_future"], dtype=np.float64)
                    future_buckets_t = _fit_task_future_stats(
                        fcols_t,
                        fit_fut_t,
                        task_future_roles(spec),
                        dict(spec.get("future_pairings") or {}),
                        past_stats_t,
                        preserve_all_placeholders=True,
                    )
                    if control_blind:
                        future_buckets_t["action"] = []
                    t_fut_stats: dict[str, list[float]] = {}
                    for b in ROLE_BUCKETS:
                        b_entries = future_buckets_t.get(b) or []
                        role_max_fut_cols[b] = max(role_max_fut_cols[b], len(b_entries))
                        per_task_fut_names_by_role[b].append([e[1] for e in b_entries])
                        for fci, fname, _pci, mv, sv in b_entries:
                            if math.isfinite(sv) and sv > 1e-8:
                                t_fut_stats[fname] = [mv, sv]
                            if fci < fit_fut_t.shape[2]:
                                sl = fit_fut_t[:, :, fci]
                                fin_f = sl[np.isfinite(sl)]
                                if fin_f.size:
                                    pooled_fut_chunks.setdefault(fname, []).append(fin_f)
                    if tid and t_fut_stats:
                        future_col_stats_by_task[tid] = t_fut_stats
        tab_prepared.append((
            tid,
            spec,
            vals,
            col_idx,
            ex_indices,
            role_buckets_t,
            future_buckets_t,
            fit_fut_t,
            it.get("segment_id"),
        ))

    # Pooled prefix stats so a future column constant in one task's prefix still standardizes cleanly
    # using cross-task prefix scale when variable in another training task.
    exog_col_stats_pooled: dict[str, list[float]] = {}
    for cname, chunks in pooled_exog_chunks.items():
        cat_c = np.concatenate(chunks)
        mv, sv = float(np.median(cat_c)), float(np.std(cat_c))
        if math.isfinite(sv) and sv > 1e-8:
            exog_col_stats_pooled[cname] = [mv, sv]

    future_col_stats_pooled: dict[str, list[float]] = {}
    for fname, chunks in pooled_fut_chunks.items():
        cat_f = np.concatenate(chunks)
        mv, sv = float(np.median(cat_f)), float(np.std(cat_f))
        if math.isfinite(sv) and sv > 1e-8:
            future_col_stats_pooled[fname] = [mv, sv]
    # Also fill any future stats taken from paired past columns
    for t_map in future_col_stats_by_task.values():
        for fname, pair_ms in t_map.items():
            future_col_stats_pooled.setdefault(fname, list(pair_ms))

    # Backfill zero-std task entries with pooled stats when available
    for tid, _spec, _vals, _cidx, _exi, _rb, future_buckets_t, _ff, _seg in tab_prepared:
        if not use_role_future:
            continue
        for b in ROLE_BUCKETS:
            updated: list[tuple[int, str, int | None, float, float]] = []
            for fci, fname, pci, mv, sv in future_buckets_t.get(b) or ():
                if (not math.isfinite(sv) or sv <= 1e-8) and fname in future_col_stats_pooled:
                    pm, ps = future_col_stats_pooled[fname]
                    updated.append((fci, fname, pci, pm, ps))
                    if tid:
                        future_col_stats_by_task.setdefault(tid, {})[fname] = [pm, ps]
                else:
                    updated.append((fci, fname, pci, mv, sv))
            future_buckets_t[b] = updated

    role_future_slots: dict[str, int] = {}
    shared_future_columns: dict[str, list[str]] = {}
    if use_role_future:
        for b in ROLE_BUCKETS:
            if control_blind and b == "action":
                role_future_slots[b] = 0
                continue
            cap_b = ROLE_FUTURE_SLOT_CAPS[b]
            role_future_slots[b] = min(cap_b, role_max_fut_cols[b]) if role_max_fut_cols[b] > 0 else 0
            name_lists = [nl for nl in per_task_fut_names_by_role[b] if nl]
            if name_lists and role_future_slots[b] > 0:
                common_set = set(name_lists[0])
                for nl in name_lists[1:]:
                    common_set &= set(nl)
                if common_set and all(len(nl) == len(common_set) for nl in name_lists):
                    shared_future_columns[b] = [c for c in name_lists[0] if c in common_set]

    # 5. Materialize training rows (recording causal per-(task, target, horizon) slice boundaries)
    base_len_train = 13 if has_any_season else 9
    oh_offset_train = base_len_train
    exog_len_train = (
        len(ROLE_BUCKETS) * 4 if use_role_exog else (len(active_exog) * 2 if active_exog else 0)
    )
    fut_offset_train = oh_offset_train + len(target_onehot_names) + exog_len_train

    # Track per-target masked & monotone feature column indices across all tasks containing each target.
    per_target_slot_mask_sets: dict[str, list[set[int]]] = {}
    per_target_slot_sign_maps: dict[str, list[dict[int, int]]] = {}

    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    series_slices: list[list[int]] = []
    for (
        tid,
        spec,
        vals,
        col_idx,
        ex_indices,
        role_buckets_t,
        future_buckets_t,
        fit_fut_t,
        seg_id_t,
    ) in tab_prepared:
        task_s = task_season_map.get(tid, 1)
        task_sh_set = set(task_seasonal_horizons_map.get(tid, ()))
        horizons = [int(h) for h in (spec.get("horizons") or (1,))]
        max_h_task = max(horizons) if horizons else 1
        slot_groups_t = (
            _pack_role_future_slots(
                future_buckets_t,
                role_future_slots,
                role_buckets=ROLE_BUCKETS,
                shared_future_columns=shared_future_columns,
                control_blind=control_blind,
            )
            if use_role_future
            else []
        )
        fut_roles_t = task_future_roles(spec) if use_role_future else {}
        for t_name in spec.get("targets") or ():
            if t_name not in col_idx:
                continue
            t_str = str(t_name)
            masked_cols_t: set[str] = set()
            if use_role_future and (has_per_target_policy or control_blind):
                slot_masked_idx: set[int] = set()
                slot_sign_map: dict[int, int] = {}
                for slot_idx, entries in enumerate(slot_groups_t):
                    if not entries:
                        continue
                    slot_modes: list[str] = []
                    for _fci, fname, _pci, _mv, _sv in entries:
                        is_act = canonical_role_bucket(fut_roles_t.get(fname, "")) == "action"
                        mode = resolve_action_mode(
                            t_str,
                            fname,
                            action_policy=eff_action_policy,
                            control_mask=eff_control_mask,
                            control_blind=control_blind,
                            is_action_col=is_act,
                        )
                        slot_modes.append(mode)
                        if mode == "masked":
                            masked_cols_t.add(fname)
                    if slot_modes and all(m == "masked" for m in slot_modes):
                        for k_off in range(3):
                            slot_masked_idx.add(fut_offset_train + slot_idx * 3 + k_off)
                    elif slot_modes and all(m == "positive" for m in slot_modes):
                        for k_off in range(3):
                            slot_sign_map[fut_offset_train + slot_idx * 3 + k_off] = 1
                    elif slot_modes and all(m == "negative" for m in slot_modes):
                        for k_off in range(3):
                            slot_sign_map[fut_offset_train + slot_idx * 3 + k_off] = -1
                per_target_slot_mask_sets.setdefault(t_str, []).append(slot_masked_idx)
                per_target_slot_sign_maps.setdefault(t_str, []).append(slot_sign_map)
            series = vals[:, col_idx[t_name]]
            n = series.shape[0]
            fin, seg_ids = segment_ids_or_runs(series, seg_id_t)
            t_scale = target_scales.get(t_str, global_target_scale)
            s_floor = 0.20 * t_scale if t_scale > 0.0 else 0.0
            for h in horizons:
                if n <= h + 4:
                    continue
                slice_start = len(y_rows)
                start = max(2, n - h - max_samples_per_series)
                use_s_anchor = task_s > 1 and h in task_sh_set
                for idx in range(start, n - h):
                    if not (fin[idx] and fin[idx + h]) or seg_ids[idx] < 0 or seg_ids[idx + h] != seg_ids[idx]:
                        continue
                    y_fut = float(series[idx + h])
                    built = channel_lag_features(
                        series,
                        idx,
                        h,
                        scale_floor=s_floor,
                        season_steps=task_s,
                        max_horizon=max_h_task,
                        use_seasonal_anchor=use_s_anchor,
                        include_seasonal_slots=has_any_season,
                        segment_id=seg_ids,
                    )
                    if built is None:
                        continue
                    feat, anchor, scale = built
                    parts: list[np.ndarray] = [feat]
                    if target_onehot_names:
                        oh = np.zeros(len(target_onehot_names), dtype=np.float64)
                        if t_str in target_onehot_idx:
                            oh[target_onehot_idx[t_str]] = 1.0
                        parts.append(oh)
                    if use_role_exog:
                        parts.append(
                            _role_exog_vector(vals, idx, role_buckets_t, role_buckets=ROLE_BUCKETS, segment_id=seg_ids)
                        )
                    elif ex_indices:
                        cur_ex = vals[idx, ex_indices]
                        prev_idx = (
                            (idx - 1)
                            if (idx > 0 and seg_ids[idx] >= 0 and seg_ids[idx - 1] == seg_ids[idx])
                            else idx
                        )
                        prev_ex = vals[prev_idx, ex_indices]
                        cur_imp = np.where(np.isfinite(cur_ex), cur_ex, exog_med_arr)
                        prev_imp = np.where(np.isfinite(prev_ex), prev_ex, cur_imp)
                        ex_z = np.clip((cur_imp - exog_med_arr) / exog_std_arr, -10.0, 10.0)
                        ex_dz = np.clip((cur_imp - prev_imp) / exog_std_arr, -10.0, 10.0)
                        parts.append(ex_z)
                        parts.append(ex_dz)
                    if use_role_future:
                        fut_2d = (
                            fit_fut_t[idx]
                            if (fit_fut_t is not None and fit_fut_t.ndim == 3 and 0 <= idx < fit_fut_t.shape[0])
                            else None
                        )
                        parts.append(
                            _future_slot_features_from_2d(
                                vals,
                                idx,
                                h,
                                fut_2d,
                                slot_groups_t,
                                masked_columns=(masked_cols_t or None),
                            )
                        )
                    x_rows.append(np.concatenate(parts, axis=0))
                    y_rows.append(max(-DEFAULT_RESIDUAL_CLIP, min(DEFAULT_RESIDUAL_CLIP, (y_fut - anchor) / scale)))
                slice_end = len(y_rows)
                if slice_end > slice_start:
                    series_slices.append([int(slice_start), int(slice_end), int(h)])

    if len(y_rows) < 8:
        raise ValueError("insufficient calibration_fit_prefix samples for tabular standalone training")

    x_mat = np.asarray(x_rows, dtype=np.float64)
    y_vec = np.asarray(y_rows, dtype=np.float64)

    resolved_schema["tabular_feature_version"] = TABULAR_FEATURE_VERSION
    resolved_schema["feature_dim"] = int(x_mat.shape[1])
    resolved_schema["shared_exog"] = active_exog
    resolved_schema["series_slices"] = series_slices
    if trained_targets_order:
        resolved_schema["trained_targets"] = trained_targets_order
    if trained_horizons_set:
        resolved_schema["trained_horizons"] = sorted(trained_horizons_set)
    if len(shared_targets) > 1:
        resolved_schema["shared_targets"] = list(shared_targets)
    if target_onehot_names:
        resolved_schema["target_onehot_names"] = list(target_onehot_names)
        resolved_schema["target_onehot_indices"] = [
            oh_offset_train + i for i in range(len(target_onehot_names))
        ]
    if eff_action_policy:
        resolved_schema["action_policy"] = {t: dict(m) for t, m in eff_action_policy.items()}
    if eff_control_mask:
        resolved_schema["control_mask"] = {t: list(v) for t, v in eff_control_mask.items()}
    if per_target_slot_mask_sets:
        resolved_pt_masked: dict[str, list[int]] = {}
        for t_str, sets_list in per_target_slot_mask_sets.items():
            if not sets_list:
                continue
            inter = set(sets_list[0])
            for s_other in sets_list[1:]:
                inter &= s_other
            if inter:
                resolved_pt_masked[t_str] = sorted(inter)
        if resolved_pt_masked:
            resolved_schema["per_target_masked_indices"] = resolved_pt_masked
    if per_target_slot_sign_maps:
        resolved_pt_signs: dict[str, dict[str, int]] = {}
        for t_str, maps_list in per_target_slot_sign_maps.items():
            if not maps_list:
                continue
            common_cols = set(maps_list[0].keys())
            for m_other in maps_list[1:]:
                common_cols &= set(m_other.keys())
            agreed: dict[str, int] = {}
            for c_idx in sorted(common_cols):
                vals_s = {m[c_idx] for m in maps_list}
                if len(vals_s) == 1:
                    agreed[str(c_idx)] = next(iter(vals_s))
            if agreed:
                resolved_pt_signs[t_str] = agreed
        if resolved_pt_signs:
            resolved_schema["per_target_monotone_signs"] = resolved_pt_signs
    if target_scales:
        resolved_schema["target_scales"] = target_scales
    if global_target_scale > 0.0:
        resolved_schema["global_target_scale"] = global_target_scale
    if has_any_season:
        resolved_schema["has_seasonal_features"] = True
        resolved_schema["season_steps_by_task"] = task_season_map
        resolved_schema["seasonal_horizons_by_task"] = task_seasonal_horizons_map
        resolved_schema["seasonal_horizons_by_season"] = seasonal_horizons_by_season
        if single_season is not None and single_season > 1:
            resolved_schema["season_steps"] = single_season
            resolved_schema["seasonal_horizons"] = seasonal_horizons_by_season.get(str(single_season), [])
        else:
            resolved_schema["per_task_season"] = True
    if use_role_exog:
        resolved_schema["role_semantic_exog"] = True
        resolved_schema["role_buckets"] = list(ROLE_BUCKETS)
        resolved_schema["column_agnostic"] = True
        if exog_col_stats_pooled:
            resolved_schema["exog_col_stats"] = exog_col_stats_pooled
        if exog_col_stats_by_task:
            resolved_schema["exog_col_stats_by_task"] = exog_col_stats_by_task
    elif active_exog:
        resolved_schema["exog_med"] = exog_med
        resolved_schema["exog_std"] = exog_std
    if use_role_future:
        resolved_schema["role_semantic_future"] = True
        resolved_schema["role_buckets"] = list(ROLE_BUCKETS)
        resolved_schema["role_future_slots"] = dict(role_future_slots)
        resolved_schema["action_future_slots"] = int(role_future_slots.get("action", 0))
        resolved_schema["column_agnostic"] = True
        if shared_future_columns:
            resolved_schema["shared_future_columns"] = shared_future_columns
        if future_col_stats_pooled:
            resolved_schema["future_col_stats"] = future_col_stats_pooled
        if future_col_stats_by_task:
            resolved_schema["future_col_stats_by_task"] = future_col_stats_by_task

    return x_mat, y_vec, resolved_schema


def _build_serve_exog_and_future_buckets(
    hist_2d: np.ndarray,
    hist_cols: Sequence[str],
    fut_2d: np.ndarray | None,
    fut_cols: Sequence[str],
    spec: Mapping[str, Any] | None,
    feature_schema: Mapping[str, Any],
    *,
    role_buckets: Sequence[str],
    target_set: set[str],
    use_role_exog: bool,
    use_role_future: bool,
    control_blind: bool,
    is_v2: bool,
    mask_future_columns: Collection[str] | None = None,
) -> tuple[
    dict[str, list[tuple[int, str, float, float]]],
    dict[str, list[tuple[int, str, int | None, float, float]]],
]:
    tid = str((spec or {}).get("task") or "") if isinstance(spec, Mapping) else ""
    saved_ex_task = ((feature_schema.get("exog_col_stats_by_task") or {}).get(tid)) if tid else None
    saved_ex_pool = feature_schema.get("exog_col_stats") or {}
    saved_fut_task = ((feature_schema.get("future_col_stats_by_task") or {}).get(tid)) if tid else None
    saved_fut_pool = feature_schema.get("future_col_stats") or {}

    col_roles = task_column_roles(spec)
    ex_buckets: dict[str, list[tuple[int, str, float, float]]] = {b: [] for b in role_buckets}
    past_stats: dict[str, tuple[int, float, float]] = {}

    if (use_role_exog or use_role_future) and hist_2d.ndim == 2 and hist_2d.shape[0] > 0:
        for ci, col in enumerate(hist_cols):
            if col in target_set or ci >= hist_2d.shape[1] or col == "segment_id":
                continue
            bucket = canonical_role_bucket(col_roles.get(col, ""))
            if bucket not in ex_buckets:
                bucket = role_buckets[-1]
            saved_ms = None
            if isinstance(saved_ex_task, Mapping) and col in saved_ex_task:
                saved_ms = saved_ex_task[col]
            elif isinstance(saved_ex_pool, Mapping) and col in saved_ex_pool:
                saved_ms = saved_ex_pool[col]
            if isinstance(saved_ms, (list, tuple)) and len(saved_ms) == 2:
                mv, sv = float(saved_ms[0]), float(saved_ms[1])
                if math.isfinite(sv) and sv > 1e-8:
                    ex_buckets[bucket].append((ci, col, mv, sv))
                    past_stats[col] = (ci, mv, sv)
                    continue
            arr = hist_2d[:, ci]
            fin = arr[np.isfinite(arr)]
            if fin.size == 0:
                if bucket == "action":
                    ex_buckets[bucket].append((ci, col, 0.0, 0.0))
                    past_stats[col] = (ci, 0.0, 0.0)
                continue
            mv = float(np.median(fin))
            sv = float(np.std(fin))
            if not math.isfinite(sv) or sv <= 1e-8:
                if bucket == "action":
                    ex_buckets[bucket].append((ci, col, mv, 0.0))
                    past_stats[col] = (ci, mv, 0.0)
                continue
            ex_buckets[bucket].append((ci, col, mv, sv))
            past_stats[col] = (ci, mv, sv)

    fut_buckets: dict[str, list[tuple[int, str, int | None, float, float]]] = {b: [] for b in role_buckets}
    if use_role_future and fut_cols:
        fut_roles = task_future_roles(spec)
        pairings = dict((spec or {}).get("future_pairings") or {}) if isinstance(spec, Mapping) else {}
        hist_col_idx = {c: i for i, c in enumerate(hist_cols)}
        for fci, fcol in enumerate(fut_cols):
            raw_role = fut_roles.get(fcol, "")
            bucket = canonical_role_bucket(raw_role)
            if bucket not in fut_buckets:
                bucket = role_buckets[-1]
            if control_blind:
                # Fail closed: mask declared action columns AND any undeclared future column whose role is unknown.
                if bucket == "action":
                    continue
                if not raw_role and canonical_role_bucket(fcol) not in ("environment", "calendar", "forecast"):
                    continue
            past_name = pairings.get(fcol, fcol)
            past_ci_opt = hist_col_idx.get(past_name)
            if mask_future_columns and fcol in mask_future_columns:
                # Keep placeholder to preserve per-column slot alignment without touching fut_2d values.
                fut_buckets[bucket].append((fci, fcol, past_ci_opt, 0.0, 0.0))
                continue

            # 1. Exact saved causal prefix stats (ensures 0% skew even on short history tails!)
            saved_fms = None
            if isinstance(saved_fut_task, Mapping) and fcol in saved_fut_task:
                saved_fms = saved_fut_task[fcol]
            elif isinstance(saved_fut_pool, Mapping) and fcol in saved_fut_pool:
                saved_fms = saved_fut_pool[fcol]
            if isinstance(saved_fms, (list, tuple)) and len(saved_fms) == 2:
                mv, sv = float(saved_fms[0]), float(saved_fms[1])
                if math.isfinite(sv) and sv > 1e-8:
                    fut_buckets[bucket].append((fci, fcol, past_ci_opt, mv, sv))
                    continue

            # 2. Paired past column stats from history
            p_stat = past_stats.get(past_name)
            if p_stat is not None and math.isfinite(p_stat[2]) and p_stat[2] > 1e-8:
                fut_buckets[bucket].append((fci, fcol, p_stat[0], p_stat[1], p_stat[2]))
                continue

            # 3. Unseen-domain causal fallback: NEVER leak horizon-H stats into h=1 and NEVER zero
            #    out constant counterfactual step actions when past action was constant.
            if p_stat is not None:
                med_p = float(p_stat[1]) if math.isfinite(float(p_stat[1])) else 0.0
                sv_p = max(abs(med_p), 1.0)
                fut_buckets[bucket].append((fci, fcol, p_stat[0], med_p, sv_p))
                continue
            if is_v2 or bucket == "action":
                if bucket == "action":
                    fut_buckets[bucket].append((fci, fcol, past_ci_opt, 0.0, 1.0))
                    continue
                if fut_2d is not None and fut_2d.ndim == 2 and fut_2d.shape[0] > 0 and fci < fut_2d.shape[1]:
                    v0 = float(fut_2d[0, fci])
                    if math.isfinite(v0):
                        fut_buckets[bucket].append((fci, fcol, past_ci_opt, v0, max(abs(v0), 1.0)))
                        continue
                fut_buckets[bucket].append((fci, fcol, past_ci_opt, 0.0, 1.0))

    return ex_buckets, fut_buckets


def featurize_tabular_inference(
    history: Any,
    future: Any = None,
    spec: Mapping[str, Any] | None = None,
    feature_schema: Mapping[str, Any] | None = None,
    *,
    history_columns: Sequence[str] | None = None,
    future_columns: Sequence[str] | None = None,
    segment_id: np.ndarray | Sequence[int] | None = None,
    origin_valid_lengths: Sequence[int] | np.ndarray | None = None,
    horizons: Sequence[int] | None = None,
    targets: Sequence[str] | None = None,
    action_policy: Mapping[str, Mapping[str, Any]] | None = None,
    control_mask: Mapping[str, Sequence[str]] | None = None,
    mask_future_columns: Collection[str] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Featurize raw ``(history, future, spec)`` using ``feature_schema`` for serve-time inference.

    Supports both single-origin 2D ``(T, C)`` / DataFrame inputs and batched 3D ``(N, T, C)`` inputs,
    and is backward-compatible with both V2 (per-column future slots) and legacy V1 manifests.
    """

    fs = dict(feature_schema or {})
    hist_arr, hist_cols, hist_seg = _extract_history_matrix_and_cols(
        history, history_columns=history_columns, spec=spec
    )
    fut_arr, fut_cols = _extract_future_matrix_and_cols(future, future_columns=future_columns, spec=spec)
    if not fut_cols and isinstance(spec, Mapping):
        fut_cols = [str(c) for c in (spec.get("known_future_columns") or ())]

    eff_targets = (
        [str(t) for t in targets]
        if targets
        else [str(t) for t in ((spec or {}).get("targets") or ())]
        if (isinstance(spec, Mapping) and spec.get("targets"))
        else [str(t) for t in (fs.get("trained_targets") or fs.get("shared_targets") or ())]
    )
    if not eff_targets and hist_cols:
        eff_targets = [hist_cols[0]]

    eff_horizons = (
        [int(h) for h in horizons]
        if horizons
        else [int(h) for h in ((spec or {}).get("horizons") or ())]
        if (isinstance(spec, Mapping) and spec.get("horizons"))
        else [int(h) for h in (fs.get("trained_horizons") or (1,))]
    )
    if not eff_horizons:
        eff_horizons = [1]

    v_lens = (
        np.asarray(origin_valid_lengths, dtype=np.int64).reshape(-1)
        if origin_valid_lengths is not None
        else None
    )
    if hist_arr.ndim == 3:
        n_origins = int(hist_arr.shape[0])
        hist_list: list[np.ndarray] = []
        for oi in range(n_origins):
            h_oi = hist_arr[oi]
            if v_lens is not None and oi < v_lens.size:
                k_len = int(v_lens[oi])
                if 0 < k_len < h_oi.shape[0]:
                    h_oi = h_oi[-k_len:]
            hist_list.append(h_oi)
    else:
        n_origins = 1
        hist_list = [hist_arr]

    eff_seg_raw = segment_id if segment_id is not None else hist_seg
    seg_list: list[np.ndarray | None] = []
    for oi in range(n_origins):
        n_r = hist_list[oi].shape[0]
        if eff_seg_raw is None:
            seg_list.append(None)
        elif isinstance(eff_seg_raw, np.ndarray) and eff_seg_raw.ndim == 2 and oi < eff_seg_raw.shape[0]:
            s_oi = eff_seg_raw[oi]
            if v_lens is not None and oi < v_lens.size:
                k_len = int(v_lens[oi])
                if 0 < k_len < s_oi.shape[0]:
                    s_oi = s_oi[-k_len:]
            seg_list.append(_coerce_segment_id(s_oi, expected_len=n_r))
        else:
            seg_list.append(_coerce_segment_id(eff_seg_raw, expected_len=n_r))

    fut_list: list[np.ndarray | None] = []
    for oi in range(n_origins):
        if fut_arr is None:
            fut_list.append(None)
        elif fut_arr.ndim == 3 and oi < fut_arr.shape[0]:
            fut_list.append(fut_arr[oi])
        elif fut_arr.ndim == 2:
            fut_list.append(fut_arr)
        else:
            fut_list.append(None)

    raw_oh_names = fs.get("target_onehot_names")
    if isinstance(raw_oh_names, (list, tuple)) and len(raw_oh_names) > 1:
        target_onehot = [str(c) for c in raw_oh_names]
    else:
        shared_targets = [str(c) for c in (fs.get("shared_targets") or ())]
        target_onehot = shared_targets if len(shared_targets) > 1 else []
    target_onehot_idx = {t: i for i, t in enumerate(target_onehot)}

    spec_inferred_pol, spec_inferred_mask = infer_action_policy_from_specs([spec])
    eff_action_policy, eff_control_mask = _merge_action_policies(
        spec_inferred_pol,
        spec_inferred_mask,
        fs.get("action_policy"),
        fs.get("control_mask"),
    )
    if action_policy is not None or control_mask is not None:
        eff_action_policy, eff_control_mask = _merge_action_policies(
            eff_action_policy,
            eff_control_mask,
            action_policy,
            control_mask,
        )
    global_mask_fut: set[str] = {str(c).strip() for c in (mask_future_columns or ()) if str(c).strip()}
    has_any_future_mask = bool(eff_action_policy or eff_control_mask or global_mask_fut)

    shared_exog = [str(c) for c in (fs.get("shared_exog") or ())]
    exog_med = np.asarray(fs.get("exog_med") or (), dtype=np.float64)
    exog_std = np.asarray(fs.get("exog_std") or (), dtype=np.float64)
    has_shared_exog = bool(shared_exog) and exog_med.size == len(shared_exog) and exog_std.size == len(shared_exog)

    target_scales = {
        str(k): float(v)
        for k, v in (fs.get("target_scales") or {}).items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0.0
    }
    raw_gscale = fs.get("global_target_scale", 0.0)
    global_target_scale = (
        float(raw_gscale)
        if isinstance(raw_gscale, (int, float))
        and not isinstance(raw_gscale, bool)
        and math.isfinite(float(raw_gscale))
        and float(raw_gscale) > 0.0
        else 0.0
    )

    has_seasonal = bool(fs.get("has_seasonal_features", False))
    task_s, task_sh = _resolve_task_season_cfg(spec, fs)
    task_sh_set = set(task_sh)

    role_buckets = tuple(str(b) for b in (fs.get("role_buckets") or ROLE_BUCKETS))
    use_role_exog = bool(fs.get("role_semantic_exog", False))
    use_role_future = bool(fs.get("role_semantic_future", False))
    control_blind = bool(fs.get("control_blind", False))
    is_v2 = int(fs.get("tabular_feature_version", 1) or 1) >= 2 or isinstance(fs.get("role_future_slots"), Mapping)
    role_future_slots = _resolve_role_future_slots(fs) if use_role_future else {}
    shared_fut_cols = fs.get("shared_future_columns") if isinstance(fs.get("shared_future_columns"), Mapping) else None

    col_idx = {c: i for i, c in enumerate(hist_cols)}
    target_set = set(eff_targets)
    max_h_val = max(eff_horizons)
    lags_for_cz = dynamic_lag_offsets(task_s, max_h_val)
    cz_tail_window = max(lags_for_cz[-1], 8)

    rows: list[np.ndarray] = []
    row_meta: list[dict[str, Any]] = []
    base_len = 13 if has_seasonal else 9

    for oi in range(n_origins):
        hist_2d = hist_list[oi]
        fut_2d = fut_list[oi]
        seg_raw = seg_list[oi]
        n_rows = int(hist_2d.shape[0]) if hist_2d.ndim == 2 else 0

        ex_buckets, fut_buckets = _build_serve_exog_and_future_buckets(
            hist_2d,
            hist_cols,
            fut_2d,
            fut_cols,
            spec,
            fs,
            role_buckets=role_buckets,
            target_set=target_set,
            use_role_exog=use_role_exog,
            use_role_future=use_role_future,
            control_blind=control_blind,
            is_v2=is_v2,
            mask_future_columns=(global_mask_fut or None),
        )

        # Past exogenous tail vector (shared across targets/horizons at this origin)
        ex_tail: np.ndarray | None = None
        if use_role_exog:
            if n_rows > 0:
                any_fin = np.any(np.isfinite(hist_2d), axis=1) if hist_2d.shape[1] > 0 else np.ones(n_rows, dtype=bool)
                ex_marker = np.where(any_fin, 0.0, np.nan)
                _, seg_ex = segment_ids_or_runs(ex_marker, seg_raw)
                ex_tail = _role_exog_vector(
                    hist_2d, n_rows - 1, ex_buckets, role_buckets=role_buckets, segment_id=seg_ex
                )
            else:
                ex_tail = np.zeros(len(role_buckets) * 4, dtype=np.float64)
        elif has_shared_exog:
            cur_v: list[float] = []
            prev_v: list[float] = []
            same_prev = n_rows >= 2 and (
                seg_raw is None
                or len(seg_raw) != n_rows
                or (int(seg_raw[-1]) >= 0 and int(seg_raw[-2]) == int(seg_raw[-1]))
            )
            for ei, col in enumerate(shared_exog):
                if col in col_idx and n_rows > 0 and col_idx[col] < hist_2d.shape[1]:
                    ci_e = col_idx[col]
                    c0 = float(hist_2d[-1, ci_e])
                    c1 = float(hist_2d[-2, ci_e]) if same_prev else c0
                else:
                    c0 = float(exog_med[ei])
                    c1 = c0
                c0 = c0 if math.isfinite(c0) else float(exog_med[ei])
                c1 = c1 if math.isfinite(c1) else c0
                cur_v.append(c0)
                prev_v.append(c1)
            cur_a = np.asarray(cur_v, dtype=np.float64)
            prev_a = np.asarray(prev_v, dtype=np.float64)
            ex_z = np.clip((cur_a - exog_med) / exog_std, -10.0, 10.0)
            ex_dz = np.clip((cur_a - prev_a) / exog_std, -10.0, 10.0)
            ex_tail = np.concatenate([ex_z, ex_dz], axis=0)

        # Known-future tail vectors indexed by horizon (or per-(target, horizon) when per-target policy is active)
        slot_groups = (
            _pack_role_future_slots(
                fut_buckets,
                role_future_slots,
                role_buckets=role_buckets,
                shared_future_columns=shared_fut_cols,
                control_blind=control_blind,
            )
            if use_role_future
            else []
        )
        fut_roles_serve = task_future_roles(spec) if (use_role_future and has_any_future_mask) else {}
        fut_by_h = (
            {
                h: _future_slot_features_from_2d(
                    hist_2d,
                    max(0, n_rows - 1),
                    h,
                    fut_2d,
                    slot_groups,
                    masked_columns=(global_mask_fut or None),
                )
                for h in eff_horizons
            }
            if (use_role_future and not (eff_action_policy or eff_control_mask))
            else {}
        )

        for ti, t_name in enumerate(eff_targets):
            masked_cols_serve_t: set[str] | None = None
            fut_by_h_t = fut_by_h
            if use_role_future and (eff_action_policy or eff_control_mask):
                m_t: set[str] = set(global_mask_fut)
                for entries in slot_groups:
                    for _fci, fname, _pci, _mv, _sv in entries:
                        is_act = canonical_role_bucket(fut_roles_serve.get(fname, "")) == "action"
                        if (
                            resolve_action_mode(
                                t_name,
                                fname,
                                action_policy=eff_action_policy,
                                control_mask=eff_control_mask,
                                mask_future_columns=global_mask_fut,
                                control_blind=control_blind,
                                is_action_col=is_act,
                            )
                            == "masked"
                        ):
                            m_t.add(fname)
                masked_cols_serve_t = m_t or None
                fut_by_h_t = {
                    h: _future_slot_features_from_2d(
                        hist_2d,
                        max(0, n_rows - 1),
                        h,
                        fut_2d,
                        slot_groups,
                        masked_columns=masked_cols_serve_t,
                    )
                    for h in eff_horizons
                }
            bounds = parse_target_bounds(spec, t_name)
            if t_name in col_idx and n_rows > 0 and col_idx[t_name] < hist_2d.shape[1]:
                series = hist_2d[:, col_idx[t_name]]
                _, seg_ids_t = segment_ids_or_runs(series, seg_raw)
                latest_idx = _latest_valid_index(series, seg_ids_t)
                is_cz = is_constant_zero_target_segment(
                    series,
                    idx=latest_idx,
                    segment_id=seg_ids_t,
                    lower_bound=bounds[0],
                    tail_window=cz_tail_window,
                )
            else:
                series = np.zeros(0, dtype=np.float64)
                seg_ids_t = None
                latest_idx = -1
                is_cz = False
            t_scale = float(target_scales.get(t_name, global_target_scale))
            s_floor = 0.20 * t_scale if t_scale > 0.0 else 0.0
            origin_gap = max(0, (n_rows - 1) - latest_idx) if latest_idx >= 0 else 0

            for hi, h in enumerate(eff_horizons):
                use_s_anchor = task_s > 1 and h in task_sh_set
                built = (
                    channel_lag_features(
                        series,
                        latest_idx,
                        h,
                        scale_floor=s_floor,
                        season_steps=task_s,
                        max_horizon=max_h_val,
                        use_seasonal_anchor=use_s_anchor,
                        include_seasonal_slots=has_seasonal,
                        segment_id=seg_ids_t,
                        origin_gap=origin_gap,
                    )
                    if latest_idx >= 0
                    else None
                )
                if built is None:
                    base_f = np.zeros(base_len, dtype=np.float64)
                    anchor = 0.0
                    scale = 1.0
                else:
                    base_f, anchor, scale = built
                parts = [base_f]
                if target_onehot:
                    oh = np.zeros(len(target_onehot), dtype=np.float64)
                    if t_name in target_onehot_idx:
                        oh[target_onehot_idx[t_name]] = 1.0
                    parts.append(oh)
                if ex_tail is not None:
                    parts.append(ex_tail)
                if use_role_future:
                    parts.append(fut_by_h_t[h])
                rows.append(np.concatenate(parts, axis=0))
                row_meta.append({
                    "origin_idx": oi,
                    "target_idx": ti,
                    "target": t_name,
                    "horizon_idx": hi,
                    "horizon": h,
                    "anchor": float(anchor),
                    "scale": float(scale),
                    "is_constant_zero": bool(is_cz),
                    "bounds": bounds,
                })

    x_out = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 0), dtype=np.float64)
    expected_dim = fs.get("feature_dim")
    if isinstance(expected_dim, int) and expected_dim > 0 and x_out.shape[0] > 0 and x_out.shape[1] != expected_dim:
        raise ValueError(
            f"tabular_features dimension mismatch: built {x_out.shape[1]} features but artifact "
            f"feature_schema expects {expected_dim}"
        )
    meta_info = {
        "n_origins": n_origins,
        "targets": eff_targets,
        "horizons": eff_horizons,
        "feature_dim": int(x_out.shape[1]) if x_out.ndim == 2 else 0,
    }
    return x_out, row_meta, meta_info


def reconstruct_tabular_forecast_array(
    raw_predictions: np.ndarray | Sequence[float],
    row_meta: Sequence[Mapping[str, Any]],
    targets: Sequence[str],
    horizons: Sequence[int],
    *,
    n_origins: int = 1,
    spec: Mapping[str, Any] | None = None,
    apply_postprocess: bool = True,
    residual_clip: float = DEFAULT_RESIDUAL_CLIP,
    layout: str = "targets_first",
) -> np.ndarray:
    """Reconstruct forecast tensor from tabular residual predictions with optional physical post-processing.

    - ``n_origins == 1`` & ``layout == 'targets_first'`` -> shape ``(n_targets, n_horizons)``
    - ``n_origins == 1`` & ``layout == 'horizons_first'`` -> shape ``(n_horizons, n_targets)``
    - ``n_origins > 1`` & ``layout in ('horizons_first', 'batch_horizons_targets')`` -> ``(N, H, n_targets)``
    - ``n_origins > 1`` & ``layout == 'targets_first'`` -> ``(N, n_targets, H)``
    """

    preds = np.asarray(raw_predictions, dtype=np.float64).reshape(-1)
    n_t = len(targets)
    n_h = len(horizons)
    n_o = max(1, int(n_origins))
    clip_abs = abs(float(residual_clip))
    mat = np.zeros((n_o, n_t, n_h), dtype=np.float64)

    for i, meta in enumerate(row_meta):
        oi = int(meta.get("origin_idx", 0))
        ti = int(meta.get("target_idx", 0))
        hi = int(meta.get("horizon_idx", 0))
        if not (0 <= oi < n_o and 0 <= ti < n_t and 0 <= hi < n_h):
            continue
        anchor = float(meta.get("anchor", 0.0))
        scale = float(meta.get("scale", 1.0))
        raw_dz = float(preds[i]) if i < preds.size else 0.0
        dz = raw_dz if math.isfinite(raw_dz) else 0.0
        dz = max(-clip_abs, min(clip_abs, dz))
        val = anchor + dz * scale
        if apply_postprocess:
            if bool(meta.get("is_constant_zero", False)):
                val = 0.0
            bounds = meta.get("bounds")
            if bounds is None and spec is not None:
                bounds = parse_target_bounds(spec, str(meta.get("target") or targets[ti]))
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                lo, hi_b = bounds[0], bounds[1]
                if lo is not None and math.isfinite(float(lo)) and val < float(lo):
                    val = float(lo)
                if hi_b is not None and math.isfinite(float(hi_b)) and val > float(hi_b):
                    val = float(hi_b)
        mat[oi, ti, hi] = val

    horizons_first = layout in ("horizons_first", "batch_horizons_targets")
    if n_o == 1:
        single = mat[0]
        return single.T.copy() if horizons_first else single
    return np.transpose(mat, (0, 2, 1)).copy() if horizons_first else mat


def reconstruct_tabular_forecasts(
    raw_predictions: np.ndarray | Sequence[float],
    row_meta: Sequence[Mapping[str, Any]],
    targets: Sequence[str],
    horizons: Sequence[int],
    *,
    spec: Mapping[str, Any] | None = None,
    apply_postprocess: bool = True,
    residual_clip: float = DEFAULT_RESIDUAL_CLIP,
) -> dict[str, list[float]]:
    """Reconstruct single-origin ``{target: [y_h1, ...]}`` forecast dict from tabular predictions."""

    fc_mat = reconstruct_tabular_forecast_array(
        raw_predictions,
        row_meta,
        targets,
        horizons,
        n_origins=1,
        spec=spec,
        apply_postprocess=apply_postprocess,
        residual_clip=residual_clip,
        layout="targets_first",
    )
    return {str(t): [float(v) for v in fc_mat[ti].tolist()] for ti, t in enumerate(targets)}


__all__ = [
    "ACTION_POLICY_MODES",
    "DEFAULT_MAX_EXOG",
    "DEFAULT_MAX_SAMPLES_PER_SERIES",
    "DEFAULT_RESIDUAL_CLIP",
    "MAX_ACTION_FUTURE_SLOTS",
    "MAX_ENV_FUTURE_SLOTS",
    "MAX_OTHER_FUTURE_SLOTS",
    "MAX_STATE_FUTURE_SLOTS",
    "ROLE_BUCKETS",
    "ROLE_FUTURE_SLOT_CAPS",
    "TABULAR_FEATURE_VERSION",
    "apply_physical_postprocess",
    "build_tabular_train_dataset",
    "canonical_role",
    "canonical_role_bucket",
    "channel_lag_features",
    "dynamic_lag_offsets",
    "extract_segment_id",
    "featurize_tabular_inference",
    "has_tabular_feature_schema",
    "infer_action_policy_from_specs",
    "is_constant_zero_target_segment",
    "normalize_action_policy",
    "parse_target_bounds",
    "reconstruct_tabular_forecast_array",
    "reconstruct_tabular_forecasts",
    "resolve_action_mode",
    "segment_ids_or_runs",
    "task_column_roles",
    "task_future_roles",
]
