"""Shared zero-leakage sequence featurizer for Mode B built-in sequence models.

Strictly self-contained (Python stdlib + NumPy + sibling ``tabular_features``; zero
``ecogym.evolution.*`` or ``pandas`` runtime imports) so it can be imported identically from:
- Host evolution/training code (``ecogym.evolution.evolver``)
- Broker request preparation (``ecogym.episodes.models.broker``)
- Isolated ``model-python`` resident workers (``worker_main.py``)

Domain-agnostic by construction: contains zero domain-specific identifiers or column assumptions.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

try:
    from . import tabular_features as _tf
except ImportError:  # standalone isolated model-python worker
    import tabular_features as _tf  # type: ignore[import-not-found,no-redef]

SEQUENCE_FEATURE_VERSION = 2
DEFAULT_MAX_EXOG = _tf.DEFAULT_MAX_EXOG
MAX_ACTION_FUTURE_SLOTS = 6
MAX_ENV_FUTURE_SLOTS = 8
ROLE_BUCKETS: tuple[str, ...] = _tf.ROLE_BUCKETS

BUILTIN_SEQUENCE_TRAINERS: frozenset[str] = frozenset({
    "patchtst_revin",
    "dlinear_revin",
    "itransformer_revin",
    "timexer_revin",
    "mirnn_masked",
    "nsm_ude_pulse",
})

_SEQUENCE_SCHEMA_SENTINEL_KEYS: frozenset[str] = frozenset({
    "sequence_feature_version",
    "channel_independent",
    "shared_targets",
    "shared_exog",
    "role_semantic_exog",
    "role_semantic_future",
    "future_tensor_mode",
    "action_future_slots",
    "env_future_slots",
    "role_future_slots",
    "shared_future_columns",
    "shared_future_columns_by_role",
    "strip_action_from_exog",
    "slot_future_names",
    "future_channel_metadata",
    "action_policy",
    "control_mask",
    "sequence_action_monotonicity",
    "regime_keys",
    "control_blind_omitted_future",
    "role_buckets",
})

_SAFE_CONTROL_BLIND_ROLES: frozenset[str] = frozenset({"environment", "calendar", "forecast"})
_STEP_STR_RE = re.compile(
    r"^(?:pt)?\s*(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days|w|wk|wks|week|weeks)$",
    re.IGNORECASE,
)
_STEP_UNIT_SECONDS: dict[str, float] = {
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
    "w": 604800.0,
    "wk": 604800.0,
    "wks": 604800.0,
    "week": 604800.0,
    "weeks": 604800.0,
}


def parse_step_seconds(step: Any) -> float | None:
    """Parse a cadence string (e.g. ``'1h'``, ``'60m'``, ``'1d'``, ``'3600s'``) or numeric seconds."""

    if step is None or isinstance(step, bool):
        return None
    if isinstance(step, (int, float, np.integer, np.floating)):
        fv = float(step)
        return fv if (math.isfinite(fv) and fv > 0.0) else None
    raw = str(step).strip()
    if not raw:
        return None
    m = _STEP_STR_RE.match(raw)
    if m is not None:
        qty = float(m.group(1))
        unit = m.group(2).lower()
        sec = qty * _STEP_UNIT_SECONDS[unit]
        return sec if (math.isfinite(sec) and sec > 0.0) else None
    try:
        fv = float(raw)
        return fv if (math.isfinite(fv) and fv > 0.0) else None
    except ValueError:
        return None


def _format_step_seconds_tag(step_seconds: float | None, fallback_step: Any = "") -> str:
    if step_seconds is not None and math.isfinite(step_seconds) and step_seconds > 0.0:
        if float(step_seconds).is_integer():
            return f"{round(step_seconds)}s"
        return f"{step_seconds:g}s"
    return str(fallback_step or "").strip().lower()


def canonical_regime_key(
    step: Any = "",
    horizons: Sequence[int] = (),
    *,
    step_seconds: float | None = None,
    is_seasonal: bool | None = None,
    has_segments: bool | None = None,
) -> str:
    """Return canonical multi-scale cadence/horizon regime key ``<step_seconds>:<h1,h2,...>``."""

    eff_sec = parse_step_seconds(step_seconds) if step_seconds is not None else parse_step_seconds(step)
    step_tag = _format_step_seconds_tag(eff_sec, fallback_step=step)
    h_sorted = sorted({int(h) for h in horizons})
    base = f"{step_tag}:{','.join(str(h) for h in h_sorted)}"
    if is_seasonal is None and has_segments is None:
        return base
    s_tag = "1" if is_seasonal else "0"
    g_tag = "1" if has_segments else "0"
    return f"{base}:s{s_tag}:g{g_tag}"


def summarize_regime_partitions(prefix_items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Group ``prefix_items`` by canonical ``(step_seconds, tuple(horizons))`` cadence/horizon regimes."""

    groups: dict[str, dict[str, Any]] = {}
    for idx, it in enumerate(prefix_items):
        if not isinstance(it, Mapping):
            continue
        sp = it.get("spec") if isinstance(it.get("spec"), Mapping) else {}
        raw_step = str(it.get("step") or sp.get("step") or "").strip()
        raw_sec = it.get("step_seconds") if it.get("step_seconds") is not None else sp.get("step_seconds")
        step_sec = parse_step_seconds(raw_sec) if raw_sec is not None else parse_step_seconds(raw_step)
        hs = sorted({int(h) for h in (sp.get("horizons") or (1,))})
        rkey = canonical_regime_key(raw_step, hs, step_seconds=step_sec)
        grp = groups.setdefault(
            rkey,
            {
                "regime_key": rkey,
                "step": raw_step,
                "step_seconds": step_sec,
                "horizons": hs,
                "task_ids": [],
            },
        )
        tid = str(it.get("task_id") or sp.get("task") or f"task_{idx}")
        if tid not in grp["task_ids"]:
            grp["task_ids"].append(tid)
    regimes = [
        {**grp, "n_tasks": len(grp["task_ids"])}
        for _k, grp in sorted(groups.items())
    ]
    regime_keys = [r["regime_key"] for r in regimes]
    return {
        "regime_keys": regime_keys,
        "heterogeneous_regimes": len(regime_keys) > 1,
        "regimes": regimes,
    }


def _extract_finite_segment_lengths(
    arr: np.ndarray,
    target_col_indices: Sequence[int] | None = None,
    segment_id: Any = None,
) -> list[int]:
    """Return lengths of contiguous finite segments matching ``worker_main._extract_segment_runs``."""

    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    if mat.ndim != 2 or mat.shape[0] == 0:
        return []
    n_rows, n_cols = int(mat.shape[0]), int(mat.shape[1])
    if target_col_indices is not None:
        t_idx = [int(i) for i in target_col_indices if 0 <= int(i) < n_cols]
    else:
        t_idx = list(range(n_cols))
    t_sub = mat[:, t_idx] if t_idx else mat

    if segment_id is not None:
        seg = _tf._coerce_segment_id(segment_id, expected_len=n_rows)
        if seg is not None:
            valid = seg >= 0
            lens: list[int] = []
            r_start: int | None = None
            cur_val: int | None = None
            for idx_r in range(n_rows):
                if bool(valid[idx_r]):
                    val = int(seg[idx_r])
                    if r_start is None:
                        r_start = idx_r
                        cur_val = val
                    elif val != cur_val:
                        if t_sub.shape[1] == 0 or bool(np.any(np.isfinite(t_sub[r_start:idx_r]))):
                            lens.append(idx_r - r_start)
                        r_start = idx_r
                        cur_val = val
                elif r_start is not None:
                    if t_sub.shape[1] == 0 or bool(np.any(np.isfinite(t_sub[r_start:idx_r]))):
                        lens.append(idx_r - r_start)
                    r_start = None
                    cur_val = None
            if r_start is not None and (t_sub.shape[1] == 0 or bool(np.any(np.isfinite(t_sub[r_start:n_rows])))):
                lens.append(n_rows - r_start)
            return lens

    fin_mask = (
        np.any(np.isfinite(t_sub), axis=1)
        if t_sub.shape[1] > 0
        else np.ones(n_rows, dtype=bool)
    )
    lens_fin: list[int] = []
    r_start_f: int | None = None
    last_fin: int | None = None
    nan_run = 0
    for idx_r, ok in enumerate(fin_mask):
        if bool(ok):
            if r_start_f is None:
                r_start_f = idx_r
            last_fin = idx_r
            nan_run = 0
        else:
            nan_run += 1
            if nan_run >= 2 and r_start_f is not None and last_fin is not None:
                lens_fin.append(last_fin - r_start_f + 1)
                r_start_f = None
                last_fin = None
    if r_start_f is not None and last_fin is not None:
        lens_fin.append(last_fin - r_start_f + 1)
    return lens_fin


def check_sequence_panel_feasibility(
    prefix_items: Sequence[Mapping[str, Any] | np.ndarray],
    *,
    lookback: int = 24,
    horizons: Sequence[int] = (1,),
    min_lookback: int = 4,
    min_usable_windows: int = 64,
) -> dict[str, Any]:
    """Assess whether panel segment lengths can support meaningful sequence temporal windows.

    Computes contiguous finite-segment length distribution across ``prefix_items`` (respecting
    explicit ``segment_id`` boundaries or ``>=2`` consecutive all-target-NaN barriers), clamps
    ``effective_lookback`` to ``<= min(floor(0.65 * p90_segment_len), floor(p90_segment_len) - max_h)``,
    and marks short panels infeasible (``reason='short_segmented_panel'``) whenever the clamped
    lookback falls below ``min_lookback`` (default ``4``) or unpadded ``usable_windows < min_usable_windows``
    (default ``64``).
    """

    req_lb = max(1, int(lookback))
    min_lb = max(1, int(min_lookback))
    min_win = max(1, int(min_usable_windows))

    h_list = [int(h) for h in (horizons or ()) if int(h) > 0]
    inferred_h: list[int] = []
    seg_lens: list[int] = []

    for item in prefix_items or ():
        if isinstance(item, Mapping):
            raw_vals = item.get("values")
            if raw_vals is None:
                raw_vals = item.get("history")
            spec = item.get("spec") if isinstance(item.get("spec"), Mapping) else {}
            for h_sp in spec.get("horizons") or ():
                if int(h_sp) > 0:
                    inferred_h.append(int(h_sp))
            if raw_vals is None:
                continue
            vals = np.asarray(raw_vals, dtype=np.float64)
            if vals.ndim == 1:
                vals = vals[:, None]
            if vals.ndim != 2 or vals.shape[0] == 0:
                continue
            cols = [str(c) for c in (item.get("columns") or ())]
            seg_raw = item.get("segment_id")
            if seg_raw is None and "segment_id" in cols:
                s_col_i = cols.index("segment_id")
                if s_col_i < vals.shape[1]:
                    seg_raw = vals[:, s_col_i]
            target_names = [str(t) for t in (spec.get("targets") or ())]
            t_indices: list[int] | None = None
            if cols and target_names:
                matched = [cols.index(t) for t in target_names if t in cols and cols.index(t) < vals.shape[1]]
                if matched:
                    t_indices = matched
            elif isinstance(item.get("n_targets"), (int, np.integer)) and not isinstance(item.get("n_targets"), bool):
                nt = max(1, min(int(item["n_targets"]), vals.shape[1]))
                t_indices = list(range(nt))
            elif cols and "segment_id" in cols:
                t_indices = [i for i, c in enumerate(cols) if c != "segment_id" and i < vals.shape[1]]
            seg_lens.extend(_extract_finite_segment_lengths(vals, t_indices, seg_raw))
        else:
            vals = np.asarray(item, dtype=np.float64)
            seg_lens.extend(_extract_finite_segment_lengths(vals))

    max_h = max(h_list) if h_list else (max(inferred_h) if inferred_h else 1)
    if not seg_lens:
        return {
            "feasible": False,
            "effective_lookback": 0,
            "median_segment_len": 0.0,
            "p90_segment_len": 0.0,
            "usable_windows": 0,
            "reason": "short_segmented_panel",
        }

    median_seg = float(np.median(seg_lens))
    p90_seg = float(np.percentile(seg_lens, 90))
    p90_cap = math.floor(0.65 * p90_seg)
    horizon_cap = max(0, math.floor(p90_seg) - max_h)
    max_supported_lb = min(p90_cap, horizon_cap)
    eff_lb = max(0, min(req_lb, max_supported_lb))
    usable_windows = (
        int(sum(max(0, int(seg_l) - max_h - eff_lb + 1) for seg_l in seg_lens))
        if eff_lb >= 1
        else 0
    )

    lb_floor = min(min_lb, req_lb)
    is_segmented_or_clamped = len(seg_lens) > 1 or eff_lb < req_lb
    eff_min_win = min_win if is_segmented_or_clamped else min(min_win, 4)
    if max_supported_lb < min_lb or eff_lb < lb_floor or usable_windows < eff_min_win:
        return {
            "feasible": False,
            "effective_lookback": int(eff_lb),
            "median_segment_len": median_seg,
            "p90_segment_len": p90_seg,
            "usable_windows": usable_windows,
            "reason": "short_segmented_panel",
        }

    reason = "clamped_lookback" if eff_lb < req_lb else "ok"
    return {
        "feasible": True,
        "effective_lookback": int(eff_lb),
        "median_segment_len": median_seg,
        "p90_segment_len": p90_seg,
        "usable_windows": usable_windows,
        "reason": reason,
    }


def _is_safe_control_blind_future_col(col_name: str, raw_role: str | None) -> bool:
    """Fail-closed check: keep ONLY declared (or canonically named) environment/calendar/forecast columns."""

    r_str = str(raw_role or "").strip()
    if r_str:
        return _tf.canonical_role(r_str) in _SAFE_CONTROL_BLIND_ROLES
    return _tf.canonical_role(col_name) in _SAFE_CONTROL_BLIND_ROLES


def _filter_future_buckets_control_blind(
    fut_buckets: Mapping[str, Sequence[tuple[Any, ...]]],
    fut_roles: Mapping[str, str],
    *,
    role_buckets: Sequence[str] = ROLE_BUCKETS,
) -> dict[str, list[tuple[Any, ...]]]:
    """Fail-closed control_blind filter aligned identically between training and serving."""

    out: dict[str, list[tuple[Any, ...]]] = {}
    for b in role_buckets:
        b_name = str(b)
        if b_name == "action":
            out[b_name] = []
            continue
        kept: list[tuple[Any, ...]] = []
        for entry in fut_buckets.get(b_name) or ():
            fname = _entry_future_name(entry)
            raw_r = fut_roles.get(fname, "")
            if _is_safe_control_blind_future_col(fname, raw_r):
                kept.append(entry)
        out[b_name] = kept
    return out


def infer_sequence_sign_policy_from_specs(
    specs: Sequence[Mapping[str, Any] | None],
    *,
    include_signed_probes: bool = True,
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    """Extract explicit agent-authored per-(target, covariate) causal sign policies from task specs.

    Reads strictly explicit ``action_policy`` / ``control_mask`` / ``covariate_signs`` /
    ``monotone_policy`` declarations. Evaluation ``spec["probes"]`` definitions are NEVER
    inspected or auto-compiled into model weights (preventing evaluation-oracle leakage).
    The ``include_signed_probes`` parameter is retained solely for call-site backward compatibility.
    """

    del include_signed_probes
    explicit_pol: dict[str, dict[str, str]] = {}
    inferred_mask: dict[str, list[str]] = {}

    for spec in specs:
        if not isinstance(spec, Mapping):
            continue
        sp_pol, sp_mask = _tf.normalize_action_policy(spec.get("action_policy"), spec.get("control_mask"))
        for t_name, a_map in sp_pol.items():
            explicit_pol.setdefault(t_name, {}).update(a_map)
        for t_name, allowed in sp_mask.items():
            if t_name not in inferred_mask:
                inferred_mask[t_name] = list(allowed)
            else:
                merged = list(inferred_mask[t_name])
                for col in allowed:
                    if col not in merged:
                        merged.append(col)
                inferred_mask[t_name] = merged

        # Optional declarative sign maps: spec["covariate_signs"] / spec["monotone_policy"]
        for alt_key in ("covariate_signs", "monotone_policy"):
            raw_alt = spec.get(alt_key)
            if isinstance(raw_alt, Mapping):
                # Accept either {target: {col: sign}} or flat {col: sign} (mapped to "*")
                nested: dict[str, dict[str, Any]] = {}
                for k_a, v_a in raw_alt.items():
                    if isinstance(v_a, Mapping):
                        nested[str(k_a)] = dict(v_a)
                    else:
                        nested.setdefault("*", {})[str(k_a)] = v_a
                alt_pol, _ = _tf.normalize_action_policy(nested, None)
                for t_name, a_map in alt_pol.items():
                    for cname, mode in a_map.items():
                        explicit_pol.setdefault(t_name, {}).setdefault(cname, mode)

    return {t: dict(m) for t, m in explicit_pol.items()}, inferred_mask


def build_future_channel_metadata(
    future_columns: Sequence[str],
    *,
    future_specs: Sequence[Mapping[str, Any]] | None = None,
    slot_column_names: Sequence[Sequence[str]] | None = None,
    source_roles: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build explicit per-channel metadata mapping every known-future feature back to its source column(s)."""

    f_list = [str(c) for c in future_columns]
    n_fut = len(f_list)
    spec_roles: dict[str, str] = {}
    if future_specs:
        for item in future_specs:
            if isinstance(item, Mapping) and item.get("name"):
                spec_roles[str(item["name"])] = str(item.get("role") or "")
    src_roles_map = {str(k): str(v) for k, v in (source_roles or {}).items()}
    is_slot_paired = bool(slot_column_names and len(slot_column_names) * 2 == n_fut)

    meta: list[dict[str, Any]] = []
    for j, cname in enumerate(f_list):
        if is_slot_paired and slot_column_names is not None:
            slot_idx = j // 2
            src_cols = [str(c) for c in slot_column_names[slot_idx] if str(c).strip()]
            feat_kind = "step_dz" if (j % 2 == 0) else "path_dz"
        else:
            slot_idx = j
            src_cols = [cname]
            feat_kind = "raw"
        raw_role = ""
        if len(src_cols) == 1:
            raw_role = src_roles_map.get(src_cols[0], "") or spec_roles.get(src_cols[0], "")
        if not raw_role:
            raw_role = spec_roles.get(cname, "")
        canon_bucket = _tf.canonical_role_bucket(raw_role or (src_cols[0] if len(src_cols) == 1 else cname))
        meta.append({
            "channel_index": j,
            "channel_name": cname,
            "role": canon_bucket,
            "raw_role": raw_role,
            "source_columns": list(src_cols),
            "source_column": src_cols[0] if len(src_cols) == 1 else None,
            "identity_preserved": len(src_cols) == 1,
            "feature_kind": feat_kind,
            "slot_index": slot_idx,
        })
    return meta

_EXPLICIT_PAYLOAD_KEYS: frozenset[str] = frozenset({
    "X_test",
    "history_tail",
    "history",
    "future",
    "future_covariates",
    "payload",
})


def has_sequence_feature_schema(feature_schema: Mapping[str, Any] | None) -> bool:
    """Return True when ``feature_schema`` describes a built-in sequence featurizer layout."""

    if not isinstance(feature_schema, Mapping) or not feature_schema:
        return False
    return any(k in feature_schema for k in _SEQUENCE_SCHEMA_SENTINEL_KEYS)


def _is_records_sequence(obj: Any) -> bool:
    return (
        isinstance(obj, Sequence)
        and not isinstance(obj, (str, bytes, bytearray, np.ndarray))
        and len(obj) > 0
        and isinstance(obj[0], Mapping)
    )


def _records_to_matrix_and_cols(
    records: Sequence[Mapping[str, Any]],
    *,
    requested_columns: Sequence[str] | None = None,
    extract_seg: bool = True,
) -> tuple[np.ndarray, list[str], np.ndarray | None]:
    """Convert a sequence of record dicts into ``(2D float64 matrix, col_names, segment_id)``."""

    n_rows = len(records)
    has_seg = extract_seg and any("segment_id" in rec for rec in records if isinstance(rec, Mapping))
    seg_arr: np.ndarray | None = None
    if has_seg:
        raw_seg = [rec.get("segment_id") if isinstance(rec, Mapping) else None for rec in records]
        seg_arr = _tf._coerce_segment_id(raw_seg, expected_len=n_rows)

    if requested_columns:
        cols = [str(c) for c in requested_columns if str(c) != "segment_id"]
    else:
        seen: set[str] = set()
        cols = []
        for rec in records:
            if not isinstance(rec, Mapping):
                continue
            for k in rec:
                sk = str(k)
                if sk == "segment_id" or sk in seen:
                    continue
                seen.add(sk)
                cols.append(sk)

    if not cols:
        return np.zeros((n_rows, 0), dtype=np.float64), [], seg_arr

    # Keep numeric/convertible columns (skip pure string metadata columns such as timestamps).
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
            if isinstance(val, bool):
                vec[ri] = 1.0 if val else 0.0
                any_valid = True
                continue
            try:
                fv = float(val)
                vec[ri] = fv
                if math.isfinite(fv):
                    any_valid = True
            except (TypeError, ValueError):
                any_non_numeric = True
        if requested_columns or any_valid or not any_non_numeric:
            numeric_cols.append(col)
            col_arrays.append(vec)

    if not col_arrays:
        return np.zeros((n_rows, 0), dtype=np.float64), [], seg_arr
    return np.column_stack(col_arrays), numeric_cols, seg_arr


def extract_history_matrix_and_cols(
    history: Any,
    *,
    history_columns: Sequence[str] | None = None,
    spec: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray | None]:
    """Normalize DataFrame / records list / column dict / ndarray into ``(arr, cols, seg_id)``."""

    if _is_records_sequence(history):
        return _records_to_matrix_and_cols(history, requested_columns=history_columns, extract_seg=True)
    return _tf._extract_history_matrix_and_cols(history, history_columns=history_columns, spec=spec)


def extract_future_matrix_and_cols(
    future: Any,
    *,
    future_columns: Sequence[str] | None = None,
    spec: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray | None, list[str]]:
    """Normalize DataFrame / records list / column dict / ndarray future into ``(arr, cols)``.

    Unlike ``tabular_features._extract_future_matrix_and_cols``, never fabricates synthetic
    ``fut_0`` placeholder column names for unnamed raw ndarrays (which would break name-based
    alignment against trained sequence future columns in ``_normalize_predict_future``).
    """

    if future is None:
        return None, []
    if _is_records_sequence(future):
        mat, cols, _ = _records_to_matrix_and_cols(
            future, requested_columns=future_columns, extract_seg=False
        )
        return (mat if mat.size > 0 else None), cols
    if (hasattr(future, "columns") and hasattr(future, "to_numpy")) or isinstance(future, Mapping):
        return _tf._extract_future_matrix_and_cols(future, future_columns=future_columns, spec=spec)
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
    return arr, []


def shared_column_intersection(
    prefix_items: Sequence[Mapping[str, Any]],
    feature_schema: Mapping[str, Any],
    *,
    max_exog: int = DEFAULT_MAX_EXOG,
) -> tuple[list[str], list[str]]:
    """Compute strictly shared target and exogenous columns across all prefix tasks."""

    return _tf._shared_column_intersection(prefix_items, feature_schema, max_exog=max_exog)


def fit_task_exog_stats(
    cols: Sequence[str],
    vals: np.ndarray,
    target_set: set[str] | frozenset[str],
    col_roles: Mapping[str, str],
) -> tuple[dict[str, list[tuple[int, str, float, float]]], dict[str, tuple[int, float, float]]]:
    """Per-task causal fit statistics for exogenous columns grouped by canonical role bucket."""

    return _tf._fit_task_exog_stats(cols, vals, target_set, col_roles)


def fit_task_future_stats(
    fcols: Sequence[str],
    fit_future: np.ndarray | None,
    future_roles: Mapping[str, str],
    pairings: Mapping[str, str],
    past_col_stats: Mapping[str, tuple[int, float, float]],
) -> dict[str, list[tuple[int, str, int | None, float, float]]]:
    """Per-task causal fit statistics for known-future columns grouped by canonical role bucket.

    Preserves declaration order across all role buckets via zero-std placeholders when constant or
    inactive on a prefix so dedicated action and environment slot indices never shift between
    training tasks or between training and serving.
    """

    return _tf._fit_task_future_stats(
        fcols,
        fit_future,
        future_roles,
        pairings,
        past_col_stats,
        preserve_all_placeholders=True,
    )


def role_exog_series(
    vals: np.ndarray,
    buckets: Mapping[str, Sequence[tuple[Any, ...]]],
    *,
    role_buckets: Sequence[str] = ROLE_BUCKETS,
) -> np.ndarray:
    """Fixed-width ``(T, len(role_buckets))`` standardized exogenous role-mean time series."""

    t_len = vals.shape[0]
    out = np.zeros((t_len, len(role_buckets)), dtype=np.float64)
    if t_len == 0 or vals.ndim != 2:
        return out
    for bi, b in enumerate(role_buckets):
        entries = buckets.get(b) or ()
        if not entries:
            continue
        acc = np.zeros(t_len, dtype=np.float64)
        cnt = np.zeros(t_len, dtype=np.float64)
        for entry in entries:
            if len(entry) == 4:
                ci, _cname, med_v, std_v = entry
            else:
                ci, med_v, std_v = entry[0], entry[1], entry[2]
            ci_i = int(ci)
            med_f = float(med_v)
            std_f = float(std_v)
            if ci_i < 0 or ci_i >= vals.shape[1] or not math.isfinite(std_f) or std_f <= 1e-8:
                continue
            col = vals[:, ci_i]
            fin = np.isfinite(col)
            if np.any(fin):
                z = np.clip((np.where(fin, col, med_f) - med_f) / std_f, -10.0, 10.0)
                acc += np.where(fin, z, 0.0)
                cnt += fin.astype(np.float64)
        ok = cnt > 0
        out[ok, bi] = acc[ok] / cnt[ok]
    return out


def _entry_future_name(entry: tuple[Any, ...]) -> str:
    return str(entry[1]) if len(entry) == 5 else ""


def _pack_role_slot_entries(
    raw_entries: Sequence[tuple[Any, ...]],
    n_slots: int,
    shared_names: Sequence[str] | None = None,
) -> list[Sequence[tuple[Any, ...]]]:
    """Pack per-role future entries into ``n_slots`` dedicated columns with overflow pooled into the last slot."""

    if n_slots <= 0:
        return []
    entries = list(raw_entries)
    if shared_names and entries:
        by_name = {_entry_future_name(e): e for e in entries if _entry_future_name(e)}
        if any(name in by_name for name in shared_names):
            ordered: list[tuple[Any, ...]] = []
            used: set[str] = set()
            for name in shared_names:
                if name in by_name:
                    ordered.append(by_name[name])
                    used.add(name)
                else:
                    ordered.append((-1, name, None, 0.0, 0.0))
            for entry in entries:
                ename = _entry_future_name(entry)
                if not ename or ename not in used:
                    ordered.append(entry)
            entries = ordered
    if n_slots == 1:
        return [tuple(entries)]
    if len(entries) <= n_slots:
        groups: list[Sequence[tuple[Any, ...]]] = [(e,) for e in entries]
        while len(groups) < n_slots:
            groups.append(())
        return groups
    groups = [(e,) for e in entries[: n_slots - 1]]
    groups.append(tuple(entries[n_slots - 1 :]))
    return groups


def role_future_slot_groups(
    future_buckets: Mapping[str, Sequence[tuple[Any, ...]]],
    *,
    action_slots: int | None = None,
    env_slots: int | None = None,
    role_buckets: Sequence[str] = ROLE_BUCKETS,
    shared_future_columns: Mapping[str, Sequence[str]] | None = None,
    include_action_slots: bool = True,
) -> tuple[int, list[Sequence[tuple[Any, ...]]]]:
    """Build sequence known-future role slot groups matching training and serve-time layouts.

    Both ``action`` and ``environment`` (weather/forcing) buckets receive dedicated per-column
    slots (bounded by ``MAX_ACTION_FUTURE_SLOTS`` and ``MAX_ENV_FUTURE_SLOTS``) so distinct
    physical drivers never collapse into one scalar channel.
    """

    action_entries = list(future_buckets.get("action") or ())
    if not include_action_slots:
        eff_action_slots = 0
    elif action_slots is None:
        eff_action_slots = max(1, min(MAX_ACTION_FUTURE_SLOTS, len(action_entries)))
    else:
        eff_action_slots = max(0, min(MAX_ACTION_FUTURE_SLOTS, int(action_slots)))

    groups: list[Sequence[tuple[Any, ...]]] = []
    if eff_action_slots > 0:
        groups.extend(
            _pack_role_slot_entries(
                action_entries,
                eff_action_slots,
                (shared_future_columns or {}).get("action"),
            )
        )
    for b in role_buckets[1:]:
        b_name = str(b)
        b_entries = list(future_buckets.get(b_name) or ())
        if b_name == "environment":
            if env_slots is None:
                eff_env_slots = max(1, min(MAX_ENV_FUTURE_SLOTS, len(b_entries)))
            else:
                eff_env_slots = max(1, min(MAX_ENV_FUTURE_SLOTS, int(env_slots)))
            groups.extend(
                _pack_role_slot_entries(
                    b_entries,
                    eff_env_slots,
                    (shared_future_columns or {}).get("environment"),
                )
            )
        else:
            groups.append(tuple(b_entries))
    return eff_action_slots, groups


def role_future_tensor_specs(
    action_slots: int = 1,
    role_buckets: Sequence[str] = ROLE_BUCKETS,
    *,
    env_slots: int = 1,
) -> tuple[list[str], list[dict[str, str]]]:
    """Build domain-agnostic column names and role specs for 3D horizon-indexed sequence futures."""

    eff_action_slots = max(0, min(MAX_ACTION_FUTURE_SLOTS, int(action_slots)))
    eff_env_slots = max(1, min(MAX_ENV_FUTURE_SLOTS, int(env_slots)))
    cols: list[str] = []
    specs: list[dict[str, str]] = []
    for si in range(eff_action_slots):
        for suffix in ("step_dz", "path_dz"):
            cname = f"role_action_{si}_{suffix}"
            cols.append(cname)
            specs.append({"name": cname, "role": "action"})
    for b in role_buckets[1:]:
        b_role = str(b)
        if b_role == "environment" and eff_env_slots > 1:
            for ei in range(eff_env_slots):
                for suffix in ("step_dz", "path_dz"):
                    cname = f"role_environment_{ei}_{suffix}"
                    cols.append(cname)
                    specs.append({"name": cname, "role": "environment"})
        else:
            for suffix in ("step_dz", "path_dz"):
                cname = f"role_{b_role}_{suffix}"
                cols.append(cname)
                specs.append({"name": cname, "role": b_role})
    return cols, specs


def compile_sequence_action_policy(
    targets: Sequence[str],
    future_columns: Sequence[str],
    *,
    future_specs: Sequence[Mapping[str, Any]] | None = None,
    action_policy: Mapping[str, Mapping[str, Any]] | None = None,
    control_mask: Mapping[str, Sequence[str]] | None = None,
    control_blind: bool = False,
    slot_column_names: Sequence[Sequence[str]] | None = None,
    future_channel_metadata: Sequence[Mapping[str, Any]] | None = None,
    trained_targets: Sequence[str] | None = None,
) -> tuple[list[list[int | None]] | None, bool]:
    """Compile per-target ``action_policy`` / ``control_mask`` into ``(action_monotonicity, enforced)``.

    Returns ``(matrix, enforced)`` where:
    - ``matrix`` has shape ``(len(future_columns), len(targets))`` with cells in ``{-1, 0, +1, None}``:
      ``+1`` (``positive``), ``-1`` (``negative``), ``0`` (``masked`` / exact zero sensitivity),
      ``None`` (``free`` / unconstrained).
    - ``enforced`` is ``True`` ONLY when every applicable policy constraint for the suite's targets
      and future columns was compiled without cross-target contradiction or ``control_blind`` override.
    """

    norm_pol, norm_mask = _tf.normalize_action_policy(action_policy, control_mask)
    if not norm_pol and not norm_mask:
        return None, False

    t_list = [str(t) for t in targets]
    f_list = [str(c) for c in future_columns]
    n_targets = len(t_list)
    n_fut = len(f_list)
    if n_targets <= 0 or n_fut <= 0:
        return None, False

    role_by_name: dict[str, str] = {}
    if future_specs:
        for item in future_specs:
            if isinstance(item, Mapping) and item.get("name"):
                role_by_name[str(item["name"])] = str(item.get("role") or "")

    # Map each future channel index j to the physical column name(s) and role it carries.
    channel_phys_names: list[list[str]] = []
    channel_meta_roles: list[str] = [""] * n_fut
    if (
        isinstance(future_channel_metadata, Sequence)
        and not isinstance(future_channel_metadata, (str, bytes))
        and len(future_channel_metadata) == n_fut
        and all(isinstance(m, Mapping) for m in future_channel_metadata)
    ):
        for j, m in enumerate(future_channel_metadata):
            raw_srcs = m.get("source_columns")
            if isinstance(raw_srcs, Sequence) and not isinstance(raw_srcs, (str, bytes)):
                clean_sc = [str(c).strip() for c in raw_srcs if str(c).strip()]
            else:
                one_sc = str(m.get("source_column") or "").strip()
                clean_sc = [one_sc] if one_sc else []
            channel_phys_names.append(clean_sc)
            channel_meta_roles[j] = str(m.get("raw_role") or m.get("role") or "")
    elif slot_column_names and len(slot_column_names) * 2 == n_fut:
        for slot_cols in slot_column_names:
            clean_sc = [str(c) for c in slot_cols if str(c).strip()]
            channel_phys_names.append(clean_sc)
            channel_phys_names.append(clean_sc)
    else:
        for fc in f_list:
            channel_phys_names.append([fc])

    # Determine which policy targets must be checked against each head target index.
    # For channel-independent single-head models (targets == ["y"]), check consistency across all
    # real suite targets so target-varying policies are NEVER falsely claimed as enforced.
    is_ci_single_head = n_targets == 1 and t_list == ["y"]
    if is_ci_single_head:
        real_targets = [str(t) for t in (trained_targets or ()) if str(t) != "y"]
        if not real_targets:
            real_targets = sorted(
                t for t in (set(norm_pol.keys()) | set(norm_mask.keys())) if t != "*"
            )
        head_target_groups: list[list[str]] = [real_targets if real_targets else ["y"]]
    else:
        head_target_groups = [[t] for t in t_list]

    def _mode_to_cell(mode: str) -> int | None:
        if mode == "positive":
            return 1
        if mode == "negative":
            return -1
        if mode == "masked":
            return 0
        return None

    matrix: list[list[int | None]] = [[None for _ in range(n_targets)] for _ in range(n_fut)]
    contradiction = False
    control_blind_override = False
    any_constrained = False
    any_explicit_policy_match = False

    def _has_explicit_rule(t_name: str, col_name: str, is_act: bool) -> bool:
        for tk in (t_name, "*"):
            t_map = norm_pol.get(tk)
            if isinstance(t_map, Mapping) and (col_name in t_map or ("*" in t_map and is_act)):
                return True
        return bool(is_act and (t_name in norm_mask or "*" in norm_mask))

    for j in range(n_fut):
        phys_names = channel_phys_names[j]
        if not phys_names:
            continue
        fallback_role = channel_meta_roles[j] or role_by_name.get(f_list[j], "")
        for k, t_group in enumerate(head_target_groups):
            resolved_cells: set[int | None] = set()
            for t_name in t_group:
                for cname in phys_names:
                    raw_role = role_by_name.get(cname, fallback_role)
                    is_act = _tf.canonical_role_bucket(raw_role) == "action"
                    if _has_explicit_rule(t_name, cname, is_act):
                        any_explicit_policy_match = True
                    # Resolve without control_blind first so we detect if control_blind overrides +/-1.
                    raw_mode = _tf.resolve_action_mode(
                        t_name,
                        cname,
                        action_policy=norm_pol,
                        control_mask=norm_mask,
                        control_blind=False,
                        is_action_col=is_act,
                    )
                    if control_blind and is_act and raw_mode in ("positive", "negative"):
                        control_blind_override = True
                    eff_mode = _tf.resolve_action_mode(
                        t_name,
                        cname,
                        action_policy=norm_pol,
                        control_mask=norm_mask,
                        control_blind=control_blind,
                        is_action_col=is_act,
                    )
                    resolved_cells.add(_mode_to_cell(eff_mode))
            if len(resolved_cells) == 1:
                cell = next(iter(resolved_cells))
                matrix[j][k] = cell
                if cell is not None:
                    any_constrained = True
            elif len(resolved_cells) > 1:
                contradiction = True

    if contradiction:
        return None, False
    enforced = bool(any_explicit_policy_match and any_constrained and not control_blind_override)
    return (matrix if any_constrained else None), enforced


def _policy_constrained_future_names(
    action_policy: Mapping[str, Mapping[str, str]] | None,
    control_mask: Mapping[str, Sequence[str]] | None,
) -> set[str]:
    """Return explicit future column names governed by ``action_policy`` or ``control_mask`` (``"*"`` = all)."""

    names: set[str] = set()
    if isinstance(action_policy, Mapping):
        for t_map in action_policy.values():
            if isinstance(t_map, Mapping):
                for cname in t_map:
                    sc = str(cname).strip()
                    if sc:
                        names.add(sc)
    if isinstance(control_mask, Mapping):
        for allowed in control_mask.values():
            for cname in allowed or ():
                sc = str(cname).strip()
                if sc and sc != "*":
                    names.add(sc)
    return names


def _strip_exog_future_buckets(
    future_buckets: Mapping[str, Sequence[tuple[Any, ...]]],
    *,
    strip_action: bool,
    strip_names: set[str] | frozenset[str] = frozenset(),
    role_buckets: Sequence[str] = ROLE_BUCKETS,
) -> dict[str, list[tuple[Any, ...]]]:
    """Return a copy of ``future_buckets`` with action / policy-governed columns removed for ``exog``."""

    strip_all = "*" in strip_names
    out: dict[str, list[tuple[Any, ...]]] = {}
    for b in role_buckets:
        b_name = str(b)
        if strip_all or (strip_action and b_name == "action"):
            out[b_name] = []
            continue
        entries = list(future_buckets.get(b_name) or ())
        if strip_names:
            entries = [e for e in entries if _entry_future_name(e) not in strip_names]
        out[b_name] = entries
    return out


def _unpack_future_entry(entry: tuple[Any, ...]) -> tuple[int, int | None, float, float]:
    if len(entry) == 5:
        fci, _fname, past_ci, med_v, std_v = entry
    else:
        fci, past_ci, med_v, std_v = entry[0], entry[1], entry[2], entry[3]
    return int(fci), (int(past_ci) if past_ci is not None else None), float(med_v), float(std_v)


def role_future_tensor_3d(
    vals: np.ndarray,
    fit_future: np.ndarray | None,
    future_buckets: Mapping[str, Sequence[tuple[Any, ...]]],
    *,
    action_slots: int = 1,
    env_slots: int | None = None,
    min_horizons: int = 1,
    role_buckets: Sequence[str] = ROLE_BUCKETS,
    shared_future_columns: Mapping[str, Sequence[str]] | None = None,
) -> np.ndarray | None:
    """Build 3D horizon-indexed known-future tensor ``(T, H_fut, F)`` for sequence conditioners."""

    t_len = vals.shape[0]
    if fit_future is None or fit_future.ndim != 3 or fit_future.shape[0] != t_len or fit_future.shape[1] < 1:
        return None
    has_live = False
    for b in role_buckets:
        for e in future_buckets.get(b) or ():
            _, _, _, sd = _unpack_future_entry(e)
            if math.isfinite(sd) and sd > 1e-8:
                has_live = True
                break
        if has_live:
            break
    if not has_live:
        return None

    _eff_action_slots, groups = role_future_slot_groups(
        future_buckets,
        action_slots=action_slots,
        env_slots=env_slots,
        role_buckets=role_buckets,
        shared_future_columns=shared_future_columns,
    )
    h_raw = int(fit_future.shape[1])
    h_out = max(h_raw, max(1, int(min_horizons)))
    out = np.zeros((t_len, h_out, len(groups) * 2), dtype=np.float64)
    for slot_idx, entries in enumerate(groups):
        if not entries:
            continue
        acc_step = np.zeros((t_len, h_out), dtype=np.float64)
        cnt_step = np.zeros((t_len, h_out), dtype=np.float64)
        acc_path = np.zeros((t_len, h_out), dtype=np.float64)
        cnt_path = np.zeros((t_len, h_out), dtype=np.float64)
        for raw_entry in entries:
            fci, past_ci, med_v, std_v = _unpack_future_entry(raw_entry)
            if fci < 0 or fci >= fit_future.shape[2] or not math.isfinite(std_v) or std_v <= 1e-8:
                continue
            fa = fit_future[:, :, fci]
            if h_out > h_raw:
                pad = np.repeat(fa[:, -1:], h_out - h_raw, axis=1)
                fa = np.concatenate([fa, pad], axis=1)
            ok = np.isfinite(fa)
            if not np.any(ok):
                continue
            if past_ci is not None and 0 <= past_ci < vals.shape[1]:
                pv = vals[:, past_ci]
                ref = np.where(np.isfinite(pv), pv, med_v)[:, None]
            else:
                ref = np.full((t_len, 1), med_v, dtype=np.float64)
            step_dz = np.clip((np.where(ok, fa, ref) - ref) / std_v, -10.0, 10.0)
            acc_step += np.where(ok, step_dz, 0.0)
            cnt_step += ok.astype(np.float64)
            cum_cnt = np.cumsum(ok.astype(np.float64), axis=1)
            cum_sum = np.cumsum(np.where(ok, fa, 0.0), axis=1)
            has_cum = cum_cnt > 0.0
            path_mean = np.where(has_cum, cum_sum / np.maximum(cum_cnt, 1.0), ref)
            path_dz = np.clip((path_mean - ref) / std_v, -10.0, 10.0)
            acc_path += np.where(has_cum, path_dz, 0.0)
            cnt_path += has_cum.astype(np.float64)
        base = slot_idx * 2
        good_s = cnt_step > 0.0
        if np.any(good_s):
            out[good_s, base] = acc_step[good_s] / cnt_step[good_s]
        good_p = cnt_path > 0.0
        if np.any(good_p):
            out[good_p, base + 1] = acc_path[good_p] / cnt_path[good_p]
    return out


def role_future_series(
    vals: np.ndarray,
    fit_future: np.ndarray | None,
    future_buckets: Mapping[str, Sequence[tuple[Any, ...]]],
    *,
    action_slots: int | None = None,
    env_slots: int | None = None,
    role_buckets: Sequence[str] = ROLE_BUCKETS,
    shared_future_columns: Mapping[str, Sequence[str]] | None = None,
    include_action_slots: bool = True,
) -> np.ndarray:
    """Fixed-width multi-horizon known-future delta series: ``[h1_dz, path_mean_dz, far_dz]`` per slot."""

    t_len = vals.shape[0]
    _eff_action_slots, groups = role_future_slot_groups(
        future_buckets,
        action_slots=action_slots,
        env_slots=env_slots,
        role_buckets=role_buckets,
        shared_future_columns=shared_future_columns,
        include_action_slots=include_action_slots,
    )
    out = np.zeros((t_len, len(groups) * 3), dtype=np.float64)
    if (
        fit_future is None
        or fit_future.ndim != 3
        or fit_future.shape[0] != t_len
        or fit_future.shape[1] < 1
        or t_len == 0
    ):
        return out
    row_idx = np.arange(t_len, dtype=np.int64)
    for slot_idx, entries in enumerate(groups):
        if not entries:
            continue
        acc_near = np.zeros(t_len, dtype=np.float64)
        cnt_near = np.zeros(t_len, dtype=np.float64)
        acc_mean = np.zeros(t_len, dtype=np.float64)
        cnt_mean = np.zeros(t_len, dtype=np.float64)
        acc_far = np.zeros(t_len, dtype=np.float64)
        cnt_far = np.zeros(t_len, dtype=np.float64)
        for raw_entry in entries:
            fci, past_ci, med_v, std_v = _unpack_future_entry(raw_entry)
            if fci < 0 or fci >= fit_future.shape[2] or not math.isfinite(std_v) or std_v <= 1e-8:
                continue
            fa = fit_future[:, :, fci]
            ok_all = np.isfinite(fa)
            cnt_all = ok_all.sum(axis=1)
            has_any = cnt_all > 0
            if not np.any(has_any):
                continue
            if past_ci is not None and 0 <= past_ci < vals.shape[1]:
                pv = vals[:, past_ci]
                ref = np.where(np.isfinite(pv), pv, med_v)
            else:
                ref = np.full(t_len, med_v, dtype=np.float64)

            f_near = fa[:, 0]
            ok_near = np.isfinite(f_near)
            if np.any(ok_near):
                dz_n = np.clip((np.where(ok_near, f_near, ref) - ref) / std_v, -10.0, 10.0)
                acc_near += np.where(ok_near, dz_n, 0.0)
                cnt_near += ok_near.astype(np.float64)

            f_mean = np.where(has_any, np.where(ok_all, fa, 0.0).sum(axis=1) / np.maximum(cnt_all, 1), ref)
            dz_m = np.clip((f_mean - ref) / std_v, -10.0, 10.0)
            acc_mean += np.where(has_any, dz_m, 0.0)
            cnt_mean += has_any.astype(np.float64)

            rev_idx = fa.shape[1] - 1 - np.argmax(ok_all[:, ::-1], axis=1)
            f_far = np.where(has_any, fa[row_idx, rev_idx], ref)
            dz_f = np.clip((f_far - ref) / std_v, -10.0, 10.0)
            acc_far += np.where(has_any, dz_f, 0.0)
            cnt_far += has_any.astype(np.float64)

        base = slot_idx * 3
        good_n = cnt_near > 0
        if np.any(good_n):
            out[good_n, base] = acc_near[good_n] / cnt_near[good_n]
        good_m = cnt_mean > 0
        if np.any(good_m):
            out[good_m, base + 1] = acc_mean[good_m] / cnt_mean[good_m]
        good_f = cnt_far > 0
        if np.any(good_f):
            out[good_f, base + 2] = acc_far[good_f] / cnt_far[good_f]
    return out


def step_role_future_matrix(
    hist_2d: np.ndarray,
    fut_2d: np.ndarray | None,
    future_buckets: Mapping[str, Sequence[tuple[Any, ...]]],
    *,
    action_slots: int = 1,
    env_slots: int | None = None,
    max_horizon: int = 1,
    role_buckets: Sequence[str] = ROLE_BUCKETS,
    shared_future_columns: Mapping[str, Sequence[str]] | None = None,
) -> np.ndarray:
    """Build single-origin ``(H_out, total_slots * 2)`` horizon-indexed role-future tensor."""

    h_out = max(1, int(max_horizon))
    _eff_action_slots, groups = role_future_slot_groups(
        future_buckets,
        action_slots=action_slots,
        env_slots=env_slots,
        role_buckets=role_buckets,
        shared_future_columns=shared_future_columns,
    )
    mat = np.zeros((h_out, len(groups) * 2), dtype=np.float64)
    if fut_2d is None or fut_2d.ndim != 2 or fut_2d.shape[0] < 1:
        return mat
    n_rows = int(hist_2d.shape[0]) if hist_2d.ndim == 2 else 0
    for slot_idx, entries in enumerate(groups):
        if not entries:
            continue
        acc_s = np.zeros(h_out, dtype=np.float64)
        cnt_s = np.zeros(h_out, dtype=np.float64)
        acc_p = np.zeros(h_out, dtype=np.float64)
        cnt_p = np.zeros(h_out, dtype=np.float64)
        for raw_entry in entries:
            fci, past_ci, med_v, std_v = _unpack_future_entry(raw_entry)
            if fci < 0 or fci >= fut_2d.shape[1] or not math.isfinite(std_v) or std_v <= 1e-8:
                continue
            farr = np.asarray(fut_2d[:, fci], dtype=np.float64).reshape(-1)
            if farr.size == 0:
                continue
            if farr.size < h_out:
                tail_pad = np.full(h_out - farr.size, farr[-1], dtype=np.float64)
                farr = np.concatenate([farr, tail_pad])
            else:
                farr = farr[:h_out]
            ok = np.isfinite(farr)
            if not np.any(ok):
                continue
            ref = med_v
            if past_ci is not None and n_rows > 0 and 0 <= past_ci < hist_2d.shape[1]:
                pv = float(hist_2d[-1, past_ci])
                if math.isfinite(pv):
                    ref = pv
            step_dz = np.clip((np.where(ok, farr, ref) - ref) / std_v, -10.0, 10.0)
            acc_s += np.where(ok, step_dz, 0.0)
            cnt_s += ok.astype(np.float64)
            cum_c = np.cumsum(ok.astype(np.float64))
            cum_s = np.cumsum(np.where(ok, farr, 0.0))
            has_c = cum_c > 0.0
            p_mean = np.where(has_c, cum_s / np.maximum(cum_c, 1.0), ref)
            path_dz = np.clip((p_mean - ref) / std_v, -10.0, 10.0)
            acc_p += np.where(has_c, path_dz, 0.0)
            cnt_p += has_c.astype(np.float64)
        base = slot_idx * 2
        gs = cnt_s > 0.0
        if np.any(gs):
            mat[gs, base] = acc_s[gs] / cnt_s[gs]
        gp = cnt_p > 0.0
        if np.any(gp):
            mat[gp, base + 1] = acc_p[gp] / cnt_p[gp]
    return mat


def build_sequence_train_payload(
    prefix_items: Sequence[Mapping[str, Any]],
    feature_schema: Mapping[str, Any] | None = None,
    *,
    action_policy: Mapping[str, Mapping[str, Any]] | None = None,
    control_mask: Mapping[str, Sequence[str]] | None = None,
    max_exog: int = DEFAULT_MAX_EXOG,
    stage: str = "calibration_fit_prefix",
) -> tuple[dict[str, Any], bool, dict[str, Any]]:
    """Build strictly causal sequence training ``(payload, channel_independent, resolved_schema)``.

    Single source of truth shared between host training (``evolver.py``) and worker serve-time
    featurization (``worker_main.py``). Records causal prefix column statistics in
    ``resolved_schema`` so short-tail serve-time inference matches training standardization with
    zero skew.

    V29 upgrades:
    - Preserves per-column ``environment`` future forcing slots (no collapse of weather vars).
    - Auto-selects multivariate ``channel_independent=False`` on homogeneous/shared-target suites
      whenever ``action_policy``/``control_mask`` is supplied OR multiple shared targets have
      known-future forcings (while strictly respecting explicit ``channel_independent`` overrides).
    - Strips known-future action / policy-governed columns from unconstrained ``exog`` whenever
      ``action_policy``/``control_mask`` or ``control_blind=True`` is active.
    - Compiles ``action_policy`` / ``control_mask`` into ``sequence_action_monotonicity`` for
      ``_FutureConditionedSeqNet``.
    """

    fschema = dict(feature_schema or {})
    shared_targets, shared_exog = shared_column_intersection(prefix_items, fschema, max_exog=max_exog)
    resolved_schema: dict[str, Any] = dict(fschema)
    control_blind = bool(fschema.get("control_blind", False))
    if control_blind:
        resolved_schema["control_blind"] = True

    spec_inferred_pol, spec_inferred_mask = infer_sequence_sign_policy_from_specs(
        [it.get("spec") if isinstance(it.get("spec"), Mapping) else None for it in prefix_items]
    )
    regime_info = summarize_regime_partitions(prefix_items)
    resolved_schema["regime_keys"] = list(regime_info["regime_keys"])
    resolved_schema["heterogeneous_regimes"] = bool(regime_info["heterogeneous_regimes"])
    resolved_schema["regime_summary"] = list(regime_info["regimes"])
    eff_action_policy, eff_control_mask = _tf._merge_action_policies(
        spec_inferred_pol,
        spec_inferred_mask,
        fschema.get("action_policy"),
        fschema.get("control_mask"),
    )
    if action_policy is not None or control_mask is not None:
        eff_action_policy, eff_control_mask = _tf._merge_action_policies(
            eff_action_policy,
            eff_control_mask,
            action_policy,
            control_mask,
        )
    has_action_policy = bool(eff_action_policy or eff_control_mask)
    if eff_action_policy:
        resolved_schema["action_policy"] = {t: dict(m) for t, m in eff_action_policy.items()}
    if eff_control_mask:
        resolved_schema["control_mask"] = {t: list(v) for t, v in eff_control_mask.items()}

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

    raw_ci = fschema.get("channel_independent")
    explicit_ci: bool | None = bool(raw_ci) if isinstance(raw_ci, bool) else None
    auto_multi = (
        explicit_ci is None
        and bool(shared_targets)
        and (has_action_policy or (len(shared_targets) > 1 and use_role_future))
    )
    force_multi = (explicit_ci is False) or auto_multi

    horizons_union: set[int] = set()
    trained_targets_order: list[str] = []
    for it in prefix_items:
        sp_it = it.get("spec") or {}
        for h in sp_it.get("horizons") or (1,):
            horizons_union.add(int(h))
        for t in sp_it.get("targets") or ():
            ts = str(t)
            if ts not in trained_targets_order:
                trained_targets_order.append(ts)
    horizons_sorted = sorted(horizons_union) or [1]

    multi_targets = (
        list(trained_targets_order)
        if (trained_targets_order and not fschema.get("shared_targets"))
        else (list(shared_targets) or list(trained_targets_order))
    )

    if force_multi and shared_targets and multi_targets:
        tasks_map: dict[str, dict[str, Any]] = {}
        kept_items: dict[str, Mapping[str, Any]] = {}
        max_h_multi = max(horizons_sorted) if horizons_sorted else 1
        primary_spec: dict[str, Any] = {
            **dict(prefix_items[0].get("spec") or {}),
            "targets": list(multi_targets),
            "horizons": horizons_sorted,
        }
        if eff_action_policy:
            primary_spec["action_policy"] = {t: dict(m) for t, m in eff_action_policy.items()}
        if eff_control_mask:
            primary_spec["control_mask"] = {t: list(v) for t, v in eff_control_mask.items()}

        multi_exog_stats_by_task: dict[str, dict[str, list[float]]] = {}
        multi_pooled_exog_chunks: dict[str, list[np.ndarray]] = {}
        multi_role_ex_buckets: dict[str, dict[str, list[tuple[int, str, float, float]]]] = {}
        multi_past_stats: dict[str, dict[str, tuple[int, float, float]]] = {}

        if use_role_exog:
            # First pass: collect per-task and pooled causal past exog stats for role_exog_series.
            for it in prefix_items:
                cols = [str(c) for c in (it.get("columns") or ())]
                vals = np.asarray(it["values"], dtype=np.float64)
                if vals.ndim != 2 or vals.shape[0] < 6:
                    continue
                col_idx = {c: i for i, c in enumerate(cols)}
                if not any(t in col_idx for t in multi_targets):
                    continue
                tid_s = str(it["task_id"])
                spec_i = dict(it.get("spec") or {})
                t_set = {str(t) for t in (spec_i.get("targets") or multi_targets)} | set(multi_targets)
                b_i, p_stats_i = fit_task_exog_stats(cols, vals, t_set, _tf.task_column_roles(spec_i))
                multi_role_ex_buckets[tid_s] = b_i
                multi_past_stats[tid_s] = p_stats_i
                t_ex_st: dict[str, list[float]] = {}
                for cname, (ci_p, mv, sv) in p_stats_i.items():
                    if math.isfinite(sv) and sv > 1e-8:
                        t_ex_st[cname] = [mv, sv]
                    if ci_p < vals.shape[1]:
                        fin_p = vals[:, ci_p]
                        fin_p = fin_p[np.isfinite(fin_p)]
                        if fin_p.size:
                            multi_pooled_exog_chunks.setdefault(cname, []).append(fin_p)
                if tid_s and t_ex_st:
                    multi_exog_stats_by_task[tid_s] = t_ex_st

            multi_exog_stats_pooled: dict[str, list[float]] = {}
            for cname, chunks in multi_pooled_exog_chunks.items():
                cat_c = np.concatenate(chunks)
                mv, sv = float(np.median(cat_c)), float(np.std(cat_c))
                if math.isfinite(sv) and sv > 1e-8:
                    multi_exog_stats_pooled[cname] = [mv, sv]
            if multi_exog_stats_pooled:
                for tid_s, b_i in multi_role_ex_buckets.items():
                    for b in ROLE_BUCKETS:
                        entries_b = b_i.get(b)
                        if not entries_b:
                            continue
                        upd_b: list[tuple[int, str, float, float]] = []
                        for ci_b, cname_b, mv_b, sv_b in entries_b:
                            if not (math.isfinite(sv_b) and sv_b > 1e-8) and cname_b in multi_exog_stats_pooled:
                                pmv, psv = multi_exog_stats_pooled[cname_b]
                                upd_b.append((ci_b, cname_b, float(pmv), float(psv)))
                                multi_exog_stats_by_task.setdefault(tid_s, {})[cname_b] = [float(pmv), float(psv)]
                            else:
                                upd_b.append((ci_b, cname_b, mv_b, sv_b))
                        b_i[b] = upd_b
        else:
            multi_exog_stats_pooled = {}

        for it in prefix_items:
            cols = [str(c) for c in (it.get("columns") or ())]
            vals = np.asarray(it["values"], dtype=np.float64)
            if vals.ndim != 2 or vals.shape[0] < 6:
                continue
            col_idx = {c: i for i, c in enumerate(cols)}
            if not any(t in col_idx for t in multi_targets):
                continue
            ex_order_m: list[int] = []
            if not use_role_exog and shared_exog:
                ex_order_m = [col_idx[c] for c in shared_exog if c in col_idx]
                if len(ex_order_m) != len(shared_exog):
                    continue
            tid_s = str(it["task_id"])
            # Retain the full union target space across asymmetric tasks by NaN-padding
            # absent target channels (masked out cleanly in worker sequence loss).
            target_cols_m = [
                vals[:, col_idx[t]].copy()
                if (t in col_idx and col_idx[t] < vals.shape[1])
                else np.full(vals.shape[0], np.nan, dtype=np.float64)
                for t in multi_targets
            ]
            val_mat = np.column_stack(target_cols_m)
            if not use_role_exog and ex_order_m:
                val_mat = np.concatenate([val_mat, vals[:, ex_order_m].copy()], axis=1)
            elif use_role_exog and tid_s in multi_role_ex_buckets:
                val_mat = np.concatenate(
                    [val_mat, role_exog_series(vals, multi_role_ex_buckets[tid_s], role_buckets=ROLE_BUCKETS)],
                    axis=1,
                )
            task_entry: dict[str, Any] = {
                "values": val_mat,
                "spec": primary_spec,
                "stage": stage,
            }
            seg_arr = _tf._coerce_segment_id(it.get("segment_id"), expected_len=vals.shape[0])
            if seg_arr is not None:
                task_entry["segment_id"] = seg_arr
            tasks_map[tid_s] = task_entry
            kept_items[tid_s] = it

        if tasks_map:
            shared_fcols: list[str] = []
            shared_fspecs: list[dict[str, str]] = []
            multi_slot_future_names: list[list[str]] | None = None
            multi_channel_meta: list[dict[str, Any]] | None = None
            if use_role_future:
                fcol_lists = [
                    [str(c) for c in (kept_items[tid_s].get("future_columns") or ())]
                    for tid_s in sorted(tasks_map)
                    if kept_items[tid_s].get("fit_future") is not None
                    and bool(kept_items[tid_s].get("future_columns"))
                ]
                if len(fcol_lists) == len(tasks_map) and fcol_lists:
                    common_fset = set(fcol_lists[0])
                    for fl in fcol_lists[1:]:
                        common_fset &= set(fl)
                    shared_fcols = [c for c in fcol_lists[0] if c in common_fset]
                had_shared_fcols_pre_blind = bool(shared_fcols)
                first_roles: dict[str, str] = {}
                if shared_fcols:
                    first_roles = _tf.task_future_roles(dict(kept_items[sorted(tasks_map)[0]].get("spec") or {}))
                    if control_blind:
                        all_task_froles = [
                            _tf.task_future_roles(dict(kept_items[tid_s].get("spec") or {}))
                            for tid_s in sorted(tasks_map)
                        ]
                        shared_fcols = [
                            fc
                            for fc in shared_fcols
                            if all(_is_safe_control_blind_future_col(fc, fr.get(fc)) for fr in all_task_froles)
                        ]
                if shared_fcols:
                    shared_fspecs = [
                        {"name": fc, "role": str(first_roles.get(fc) or "")} for fc in shared_fcols
                    ]
                    valid_all_futs = True
                    sliced_futs: dict[str, np.ndarray] = {}
                    for tid_s in sorted(tasks_map):
                        t_it = kept_items[tid_s]
                        ff_raw = np.asarray(t_it["fit_future"], dtype=np.float64)
                        t_fcols = [str(c) for c in (t_it.get("future_columns") or ())]
                        f_idx = {c: i for i, c in enumerate(t_fcols)}
                        if (
                            ff_raw.ndim != 3
                            or ff_raw.shape[0] != tasks_map[tid_s]["values"].shape[0]
                            or ff_raw.shape[1] < 1
                            or any(c not in f_idx or f_idx[c] >= ff_raw.shape[2] for c in shared_fcols)
                        ):
                            valid_all_futs = False
                            break
                        ff_sel = ff_raw[:, :, [f_idx[c] for c in shared_fcols]].copy()
                        if ff_sel.shape[1] < max_h_multi:
                            pad = np.repeat(ff_sel[:, -1:, :], max_h_multi - ff_sel.shape[1], axis=1)
                            ff_sel = np.concatenate([ff_sel, pad], axis=1)
                        sliced_futs[tid_s] = ff_sel
                    if valid_all_futs and sliced_futs:
                        for tid_s, ff_sel in sliced_futs.items():
                            tasks_map[tid_s]["fit_future"] = ff_sel
                        multi_channel_meta = build_future_channel_metadata(
                            shared_fcols,
                            future_specs=shared_fspecs,
                            source_roles=first_roles,
                        )
                        primary_spec["known_future_columns"] = list(shared_fcols)
                        primary_spec["known_future_specs"] = list(shared_fspecs)
                        primary_spec["future_channel_metadata"] = multi_channel_meta
                        resolved_schema["shared_future_columns"] = list(shared_fcols)
                        resolved_schema["future_specs"] = list(shared_fspecs)
                        resolved_schema["future_channel_metadata"] = multi_channel_meta
                        resolved_schema["trained_max_horizon"] = max_h_multi
                elif control_blind and had_shared_fcols_pre_blind:
                    # All shared known-future columns were control/unverified channels and stripped by
                    # control_blind=True -> cleanly omit fit_future for decoupled f_obs modeling.
                    resolved_schema["control_blind_omitted_future"] = True
                else:
                    # Shared targets but heterogeneous future column names: build per-column role 3D futures
                    # (never collapsing environment columns and never leaking actions into exog).
                    mfut_buckets: dict[str, dict[str, list[tuple[int, str, int | None, float, float]]]] = {}
                    mfut_stats_by_task: dict[str, dict[str, list[float]]] = {}
                    mfut_pooled_chunks: dict[str, list[np.ndarray]] = {}
                    mfut_src_roles: dict[str, str] = {}
                    max_act_m = 1
                    max_env_m = 1
                    for tid_s in sorted(tasks_map):
                        t_it = kept_items[tid_s]
                        t_cols = [str(c) for c in (t_it.get("columns") or ())]
                        t_vals = np.asarray(t_it["values"], dtype=np.float64)
                        t_sp = dict(t_it.get("spec") or {})
                        t_froles = _tf.task_future_roles(t_sp)
                        mfut_src_roles.update(t_froles)
                        p_st = multi_past_stats.get(tid_s)
                        if p_st is None:
                            t_set = {str(t) for t in (t_sp.get("targets") or multi_targets)} | set(multi_targets)
                            _, p_st = fit_task_exog_stats(t_cols, t_vals, t_set, _tf.task_column_roles(t_sp))
                        fcols_t = [str(c) for c in (t_it.get("future_columns") or ())]
                        ff_t = (
                            np.asarray(t_it["fit_future"], dtype=np.float64)
                            if t_it.get("fit_future") is not None
                            else None
                        )
                        fb_t = fit_task_future_stats(
                            fcols_t,
                            ff_t,
                            t_froles,
                            dict(t_sp.get("future_pairings") or {}),
                            p_st,
                        )
                        if control_blind:
                            fb_t = _filter_future_buckets_control_blind(
                                fb_t, t_froles, role_buckets=ROLE_BUCKETS
                            )
                        max_act_m = max(max_act_m, len(fb_t.get("action") or ()))
                        max_env_m = max(max_env_m, len(fb_t.get("environment") or ()))
                        mfut_buckets[tid_s] = fb_t
                        t_fst: dict[str, list[float]] = {}
                        for b in ROLE_BUCKETS:
                            for fci, fname, _pci, mv, sv in fb_t.get(b) or ():
                                if math.isfinite(sv) and sv > 1e-8:
                                    t_fst[fname] = [mv, sv]
                                if ff_t is not None and ff_t.ndim == 3 and fci < ff_t.shape[2]:
                                    sl = ff_t[:, :, fci]
                                    fin_f = sl[np.isfinite(sl)]
                                    if fin_f.size:
                                        mfut_pooled_chunks.setdefault(fname, []).append(fin_f)
                        if tid_s and t_fst:
                            mfut_stats_by_task[tid_s] = t_fst
                    mfut_pooled: dict[str, list[float]] = {}
                    for fname, chunks in mfut_pooled_chunks.items():
                        cat_f = np.concatenate(chunks)
                        mv, sv = float(np.median(cat_f)), float(np.std(cat_f))
                        if math.isfinite(sv) and sv > 1e-8:
                            mfut_pooled[fname] = [mv, sv]
                    for t_map in mfut_stats_by_task.values():
                        for fname, pair_ms in t_map.items():
                            mfut_pooled.setdefault(fname, list(pair_ms))
                    if mfut_pooled:
                        for tid_s, fb_t in mfut_buckets.items():
                            for b in ROLE_BUCKETS:
                                upd_fb = []
                                for fci_b, fname_b, pci_b, mv_b, sv_b in fb_t.get(b) or ():
                                    if not (math.isfinite(sv_b) and sv_b > 1e-8) and fname_b in mfut_pooled:
                                        pmv, psv = mfut_pooled[fname_b]
                                        upd_fb.append((fci_b, fname_b, pci_b, float(pmv), float(psv)))
                                        mfut_stats_by_task.setdefault(tid_s, {})[fname_b] = [float(pmv), float(psv)]
                                    else:
                                        upd_fb.append((fci_b, fname_b, pci_b, mv_b, sv_b))
                                fb_t[b] = upd_fb
                    act_slots_m = max(1, min(MAX_ACTION_FUTURE_SLOTS, max_act_m))
                    env_slots_m = max(1, min(MAX_ENV_FUTURE_SLOTS, max_env_m))
                    any_m_fut = False
                    slot_name_acc_m: list[list[str]] = []
                    for tid_s in sorted(tasks_map):
                        t_it = kept_items[tid_s]
                        t_vals = np.asarray(t_it["values"], dtype=np.float64)
                        ff_t = (
                            np.asarray(t_it["fit_future"], dtype=np.float64)
                            if t_it.get("fit_future") is not None
                            else None
                        )
                        ft_3d = role_future_tensor_3d(
                            t_vals,
                            ff_t,
                            mfut_buckets[tid_s],
                            action_slots=act_slots_m,
                            env_slots=env_slots_m,
                            min_horizons=max_h_multi,
                            role_buckets=ROLE_BUCKETS,
                        )
                        if ft_3d is not None:
                            tasks_map[tid_s]["fit_future"] = ft_3d
                            any_m_fut = True
                            _, grps_m = role_future_slot_groups(
                                mfut_buckets[tid_s],
                                action_slots=act_slots_m,
                                env_slots=env_slots_m,
                                role_buckets=ROLE_BUCKETS,
                            )
                            if not slot_name_acc_m:
                                slot_name_acc_m = [[] for _ in grps_m]
                            for si_m, grp_m in enumerate(grps_m):
                                for e_m in grp_m:
                                    en = _entry_future_name(e_m)
                                    if en and en not in slot_name_acc_m[si_m]:
                                        slot_name_acc_m[si_m].append(en)
                    if any_m_fut:
                        fcols_m, fspecs_m = role_future_tensor_specs(
                            action_slots=act_slots_m, env_slots=env_slots_m, role_buckets=ROLE_BUCKETS
                        )
                        shared_fcols = list(fcols_m)
                        shared_fspecs = list(fspecs_m)
                        multi_slot_future_names = slot_name_acc_m
                        multi_channel_meta = build_future_channel_metadata(
                            fcols_m,
                            future_specs=fspecs_m,
                            slot_column_names=slot_name_acc_m,
                            source_roles=mfut_src_roles,
                        )
                        primary_spec["known_future_columns"] = list(fcols_m)
                        primary_spec["known_future_specs"] = list(fspecs_m)
                        primary_spec["future_channel_metadata"] = multi_channel_meta
                        resolved_schema["role_semantic_future"] = True
                        resolved_schema["role_buckets"] = list(ROLE_BUCKETS)
                        resolved_schema["action_future_slots"] = act_slots_m
                        resolved_schema["env_future_slots"] = env_slots_m
                        resolved_schema["future_tensor_mode"] = "horizon_3d"
                        resolved_schema["future_columns"] = list(fcols_m)
                        resolved_schema["future_specs"] = list(fspecs_m)
                        resolved_schema["slot_future_names"] = slot_name_acc_m
                        resolved_schema["future_channel_metadata"] = multi_channel_meta
                        resolved_schema["trained_max_horizon"] = max_h_multi
                        if mfut_pooled:
                            resolved_schema["future_col_stats"] = mfut_pooled
                        if mfut_stats_by_task:
                            resolved_schema["future_col_stats_by_task"] = mfut_stats_by_task
                    elif control_blind:
                        resolved_schema["control_blind_omitted_future"] = True

            if has_action_policy and shared_fcols:
                comp_mono, comp_ok = compile_sequence_action_policy(
                    multi_targets,
                    shared_fcols,
                    future_specs=shared_fspecs,
                    action_policy=eff_action_policy,
                    control_mask=eff_control_mask,
                    control_blind=control_blind,
                    slot_column_names=multi_slot_future_names,
                    future_channel_metadata=multi_channel_meta,
                    trained_targets=multi_targets,
                )
                resolved_schema["sequence_action_policy_compilable"] = bool(comp_ok)
                if comp_mono is not None:
                    resolved_schema["sequence_action_monotonicity"] = comp_mono

            series_parts_multi: list[dict[str, Any]] = []
            for tid_m in sorted(tasks_map):
                t_it = kept_items[tid_m]
                t_sp = dict(t_it.get("spec") or {})
                p_step_m = str(t_it.get("step") or t_sp.get("step") or "").strip()
                raw_sec_m = (
                    t_it.get("step_seconds")
                    if t_it.get("step_seconds") is not None
                    else t_sp.get("step_seconds")
                )
                p_sec_m = parse_step_seconds(raw_sec_m) if raw_sec_m is not None else parse_step_seconds(p_step_m)
                p_hs_m = sorted({int(h) for h in (t_sp.get("horizons") or horizons_sorted)})
                p_seas_m = int(t_sp.get("season_steps") or 1)
                seg_m = tasks_map[tid_m].get("segment_id")
                has_seg_m = bool(
                    seg_m is not None
                    and (bool(np.any(seg_m < 0)) or int(np.unique(seg_m).size) > 1)
                )
                series_parts_multi.append({
                    "step": p_step_m,
                    "step_seconds": p_sec_m,
                    "horizons": p_hs_m,
                    "season_steps": p_seas_m,
                    "has_segments": has_seg_m,
                    "regime_key": canonical_regime_key(
                        p_step_m,
                        p_hs_m,
                        step_seconds=p_sec_m,
                    ),
                })
            primary_spec["series_partitions"] = series_parts_multi
            resolved_schema["sequence_feature_version"] = SEQUENCE_FEATURE_VERSION
            resolved_schema["channel_independent"] = False
            resolved_schema["shared_targets"] = list(shared_targets)
            resolved_schema["shared_exog"] = [] if use_role_exog else list(shared_exog)
            resolved_schema["trained_targets"] = list(multi_targets)
            resolved_schema["trained_horizons"] = list(horizons_sorted)
            first_mat_m = tasks_map[sorted(tasks_map)[0]]["values"]
            resolved_schema["expected_input_cols"] = int(first_mat_m.shape[1])
            if use_role_exog:
                resolved_schema["role_semantic_exog"] = True
                resolved_schema["role_buckets"] = list(ROLE_BUCKETS)
                if multi_exog_stats_pooled:
                    resolved_schema["exog_col_stats"] = multi_exog_stats_pooled
                if multi_exog_stats_by_task:
                    resolved_schema["exog_col_stats_by_task"] = multi_exog_stats_by_task
            return (
                {"tasks": tasks_map, "spec": primary_spec, "stage": stage},
                False,
                resolved_schema,
            )

    # Channel-independent sequence training
    use_exog = (
        not use_role_exog
        and bool(shared_exog)
        and (force_multi or fschema.get("use_shared_exog", True))
    )
    active_exog = list(shared_exog) if use_exog else []
    seq_prepared: list[
        tuple[
            str,
            dict[str, Any],
            np.ndarray,
            dict[str, int],
            list[int],
            dict[str, list[tuple[int, str, float, float]]] | None,
            np.ndarray | None,
            dict[str, list[tuple[int, str, int | None, float, float]]] | None,
            np.ndarray | None,
        ]
    ] = []
    max_action_cols = 1
    max_env_cols = 1
    exog_col_stats_by_task: dict[str, dict[str, list[float]]] = {}
    future_col_stats_by_task: dict[str, dict[str, list[float]]] = {}
    pooled_exog_chunks: dict[str, list[np.ndarray]] = {}
    pooled_fut_chunks: dict[str, list[np.ndarray]] = {}
    per_task_fut_names_by_role: dict[str, list[list[str]]] = {b: [] for b in ROLE_BUCKETS}
    ci_src_fut_roles: dict[str, str] = {}
    item_step_hints: dict[int, tuple[str, float | None]] = {}

    for it in prefix_items:
        tid = str(it.get("task_id") or "")
        cols = [str(c) for c in (it.get("columns") or ())]
        vals = np.asarray(it["values"], dtype=np.float64)
        spec = dict(it.get("spec") or {})
        if vals.ndim != 2 or vals.shape[0] < 6:
            continue
        col_idx = {c: i for i, c in enumerate(cols)}
        ex_order = [col_idx[c] for c in active_exog if c in col_idx]
        if len(ex_order) != len(active_exog):
            continue
        buckets_i: dict[str, list[tuple[int, str, float, float]]] | None = None
        fit_fut_i: np.ndarray | None = None
        fut_buckets_i: dict[str, list[tuple[int, str, int | None, float, float]]] | None = None
        if use_role_exog or use_role_future:
            t_set = {str(t) for t in (spec.get("targets") or ())}
            buckets_i, past_stats = fit_task_exog_stats(cols, vals, t_set, _tf.task_column_roles(spec))
            t_ex_stats: dict[str, list[float]] = {}
            for cname, (ci_p, mv, sv) in past_stats.items():
                if math.isfinite(sv) and sv > 1e-8:
                    t_ex_stats[cname] = [mv, sv]
                if ci_p < vals.shape[1]:
                    fin_p = vals[:, ci_p]
                    fin_p = fin_p[np.isfinite(fin_p)]
                    if fin_p.size:
                        pooled_exog_chunks.setdefault(cname, []).append(fin_p)
            if tid and t_ex_stats:
                exog_col_stats_by_task[tid] = t_ex_stats
            if use_role_future:
                fcols = [str(c) for c in (it.get("future_columns") or ())]
                fit_fut_i = (
                    np.asarray(it["fit_future"], dtype=np.float64)
                    if it.get("fit_future") is not None
                    else None
                )
                froles_i = _tf.task_future_roles(spec)
                ci_src_fut_roles.update(froles_i)
                fut_buckets_i = fit_task_future_stats(
                    fcols,
                    fit_fut_i,
                    froles_i,
                    dict(spec.get("future_pairings") or {}),
                    past_stats,
                )
                if control_blind:
                    fut_buckets_i = _filter_future_buckets_control_blind(
                        fut_buckets_i, froles_i, role_buckets=ROLE_BUCKETS
                    )
                max_action_cols = max(max_action_cols, len(fut_buckets_i.get("action") or ()))
                max_env_cols = max(max_env_cols, len(fut_buckets_i.get("environment") or ()))
                t_fut_stats: dict[str, list[float]] = {}
                for b in ROLE_BUCKETS:
                    b_entries = fut_buckets_i.get(b) or []
                    per_task_fut_names_by_role[b].append([e[1] for e in b_entries])
                    for fci, fname, _pci, mv, sv in b_entries:
                        if math.isfinite(sv) and sv > 1e-8:
                            t_fut_stats[fname] = [mv, sv]
                        if fit_fut_i is not None and fit_fut_i.ndim == 3 and fci < fit_fut_i.shape[2]:
                            sl = fit_fut_i[:, :, fci]
                            fin_f = sl[np.isfinite(sl)]
                            if fin_f.size:
                                pooled_fut_chunks.setdefault(fname, []).append(fin_f)
                if tid and t_fut_stats:
                    future_col_stats_by_task[tid] = t_fut_stats
        seg_i = _tf._coerce_segment_id(it.get("segment_id"), expected_len=vals.shape[0])
        p_step_raw = str(it.get("step") or spec.get("step") or "").strip()
        raw_sec_i = it.get("step_seconds") if it.get("step_seconds") is not None else spec.get("step_seconds")
        p_sec_i = parse_step_seconds(raw_sec_i) if raw_sec_i is not None else parse_step_seconds(p_step_raw)
        item_step_hints[len(seq_prepared)] = (p_step_raw, p_sec_i)
        seq_prepared.append((tid, spec, vals, col_idx, ex_order, buckets_i, fit_fut_i, fut_buckets_i, seg_i))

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
    for t_map in future_col_stats_by_task.values():
        for fname, pair_ms in t_map.items():
            future_col_stats_pooled.setdefault(fname, list(pair_ms))

    # Backfill zero-std entries in per-task buckets from pooled stats BEFORE building role tensors
    # so constant-action/constant-weather tasks inherit healthy cross-task normalization scale.
    for tid_p, _spec_p, _vals_p, _cidx_p, _exo_p, buckets_p, _ffut_p, fut_buckets_p, _seg_p in seq_prepared:
        if buckets_p is not None and exog_col_stats_pooled:
            for b in ROLE_BUCKETS:
                entries_b = buckets_p.get(b)
                if not entries_b:
                    continue
                updated_b: list[tuple[int, str, float, float]] = []
                for ci_b, cname_b, mv_b, sv_b in entries_b:
                    if not (math.isfinite(sv_b) and sv_b > 1e-8) and cname_b in exog_col_stats_pooled:
                        pmv, psv = exog_col_stats_pooled[cname_b]
                        updated_b.append((ci_b, cname_b, float(pmv), float(psv)))
                        if tid_p:
                            exog_col_stats_by_task.setdefault(tid_p, {})[cname_b] = [float(pmv), float(psv)]
                    else:
                        updated_b.append((ci_b, cname_b, mv_b, sv_b))
                buckets_p[b] = updated_b
        if fut_buckets_p is not None and future_col_stats_pooled:
            for b in ROLE_BUCKETS:
                entries_fb = fut_buckets_p.get(b)
                if not entries_fb:
                    continue
                updated_fb: list[tuple[int, str, int | None, float, float]] = []
                for fci_b, fname_b, pci_b, mv_b, sv_b in entries_fb:
                    if not (math.isfinite(sv_b) and sv_b > 1e-8) and fname_b in future_col_stats_pooled:
                        pmv, psv = future_col_stats_pooled[fname_b]
                        updated_fb.append((fci_b, fname_b, pci_b, float(pmv), float(psv)))
                        if tid_p:
                            future_col_stats_by_task.setdefault(tid_p, {})[fname_b] = [float(pmv), float(psv)]
                    else:
                        updated_fb.append((fci_b, fname_b, pci_b, mv_b, sv_b))
                fut_buckets_p[b] = updated_fb

    action_future_slots = max(1, min(MAX_ACTION_FUTURE_SLOTS, max_action_cols)) if use_role_future else 1
    env_future_slots = max(1, min(MAX_ENV_FUTURE_SLOTS, max_env_cols)) if use_role_future else 1
    shared_fut_by_role: dict[str, list[str]] = {}
    if use_role_future:
        for b in ("action", "environment"):
            name_lists = [nl for nl in per_task_fut_names_by_role.get(b, ()) if nl]
            if name_lists:
                common_set = set(name_lists[0])
                for nl in name_lists[1:]:
                    common_set &= set(nl)
                if common_set and all(len(nl) == len(common_set) for nl in name_lists):
                    shared_fut_by_role[b] = [c for c in name_lists[0] if c in common_set]

    # Strip known-future action (and policy-governed) columns from unconstrained exog (role_future_series)
    # whenever action_policy/control_mask or control_blind=True is active so they NEVER leak around
    # _FutureConditionedSeqNet into unconstrained exog_proj.
    strip_action_from_exog = bool(control_blind or has_action_policy)
    strip_policy_names = (
        _policy_constrained_future_names(eff_action_policy, eff_control_mask) if has_action_policy else set()
    )

    histories: list[np.ndarray] = []
    futures_seq: list[np.ndarray | None] = []
    series_partitions: list[dict[str, Any]] = []
    segment_ids_seq: list[np.ndarray | None] = []
    slot_future_names_acc: list[list[str]] = []
    max_h_all = max(horizons_sorted) if horizons_sorted else 1
    for prep_idx, (_tid, spec, vals, col_idx, ex_order, buckets_i, fit_fut_i, fut_buckets_i, seg_i) in enumerate(
        seq_prepared
    ):
        extra_blocks: list[np.ndarray] = []
        if use_role_exog and buckets_i is not None:
            extra_blocks.append(role_exog_series(vals, buckets_i, role_buckets=ROLE_BUCKETS))
        if use_role_future and fut_buckets_i is not None:
            exog_fut_b = (
                _strip_exog_future_buckets(
                    fut_buckets_i,
                    strip_action=True,
                    strip_names=strip_policy_names,
                    role_buckets=ROLE_BUCKETS,
                )
                if strip_action_from_exog
                else fut_buckets_i
            )
            extra_blocks.append(
                role_future_series(
                    vals,
                    fit_fut_i,
                    exog_fut_b,
                    action_slots=action_future_slots,
                    env_slots=env_future_slots,
                    role_buckets=ROLE_BUCKETS,
                    shared_future_columns=shared_fut_by_role or None,
                    include_action_slots=(not strip_action_from_exog),
                )
            )
            _, slot_grps_i = role_future_slot_groups(
                fut_buckets_i,
                action_slots=action_future_slots,
                env_slots=env_future_slots,
                role_buckets=ROLE_BUCKETS,
                shared_future_columns=shared_fut_by_role or None,
            )
            if not slot_future_names_acc:
                slot_future_names_acc = [[] for _ in slot_grps_i]
            for si_c, grp_c in enumerate(slot_grps_i):
                for e_c in grp_c:
                    en = _entry_future_name(e_c)
                    if en and en not in slot_future_names_acc[si_c]:
                        slot_future_names_acc[si_c].append(en)
        task_horizons = sorted({int(h) for h in (spec.get("horizons") or horizons_sorted)})
        fut_tensor_i = (
            role_future_tensor_3d(
                vals,
                fit_fut_i,
                fut_buckets_i,
                action_slots=action_future_slots,
                env_slots=env_future_slots,
                min_horizons=max(max(task_horizons) if task_horizons else 1, max_h_all),
                role_buckets=ROLE_BUCKETS,
                shared_future_columns=shared_fut_by_role or None,
            )
            if (use_role_future and fut_buckets_i is not None)
            else None
        )
        has_seg_i = bool(
            seg_i is not None
            and (bool(np.any(seg_i < 0)) or int(np.unique(seg_i).size) > 1)
        )
        p_step_c, p_sec_c = item_step_hints.get(prep_idx, (str(spec.get("step") or "").strip(), None))
        part_meta = {
            "step": p_step_c,
            "step_seconds": p_sec_c,
            "horizons": task_horizons,
            "season_steps": int(spec.get("season_steps") or 1),
            "has_segments": has_seg_i,
            "regime_key": canonical_regime_key(
                p_step_c,
                task_horizons,
                step_seconds=p_sec_c,
            ),
        }
        for t_name in spec.get("targets") or ():
            if t_name in col_idx:
                parts = [vals[:, [col_idx[t_name]]].copy()]
                if ex_order:
                    parts.append(vals[:, ex_order].copy())
                parts.extend(extra_blocks)
                histories.append(np.concatenate(parts, axis=1))
                futures_seq.append(fut_tensor_i.copy() if fut_tensor_i is not None else None)
                series_partitions.append(dict(part_meta))
                segment_ids_seq.append(seg_i.copy() if seg_i is not None else None)
    if not histories:
        raise ValueError("insufficient calibration_fit_prefix history for sequence standalone training")

    has_horizon_3d_futures = bool(use_role_future and any(f is not None for f in futures_seq))
    fut_cols, fut_specs = (
        role_future_tensor_specs(
            action_slots=action_future_slots, env_slots=env_future_slots, role_buckets=ROLE_BUCKETS
        )
        if has_horizon_3d_futures
        else ([], [])
    )
    ci_channel_meta = (
        build_future_channel_metadata(
            fut_cols,
            future_specs=fut_specs,
            slot_column_names=slot_future_names_acc or None,
            source_roles=ci_src_fut_roles,
        )
        if has_horizon_3d_futures
        else None
    )
    resolved_schema["sequence_feature_version"] = SEQUENCE_FEATURE_VERSION
    resolved_schema["channel_independent"] = True
    resolved_schema["shared_exog"] = active_exog
    if trained_targets_order:
        resolved_schema["trained_targets"] = trained_targets_order
    resolved_schema["trained_horizons"] = list(horizons_sorted)
    resolved_schema["expected_input_cols"] = int(histories[0].shape[1])
    if use_role_exog:
        resolved_schema["role_semantic_exog"] = True
        resolved_schema["role_buckets"] = list(ROLE_BUCKETS)
        resolved_schema["column_agnostic"] = True
    if exog_col_stats_pooled:
        resolved_schema["exog_col_stats"] = exog_col_stats_pooled
    if exog_col_stats_by_task:
        resolved_schema["exog_col_stats_by_task"] = exog_col_stats_by_task
    if use_role_future:
        resolved_schema["role_semantic_future"] = True
        resolved_schema["role_buckets"] = list(ROLE_BUCKETS)
        resolved_schema["action_future_slots"] = action_future_slots
        resolved_schema["env_future_slots"] = env_future_slots
        resolved_schema["strip_action_from_exog"] = strip_action_from_exog
        resolved_schema["column_agnostic"] = True
        if shared_fut_by_role:
            resolved_schema["shared_future_columns_by_role"] = shared_fut_by_role
        if slot_future_names_acc:
            resolved_schema["slot_future_names"] = slot_future_names_acc
        if future_col_stats_pooled:
            resolved_schema["future_col_stats"] = future_col_stats_pooled
        if future_col_stats_by_task:
            resolved_schema["future_col_stats_by_task"] = future_col_stats_by_task
    if has_horizon_3d_futures:
        resolved_schema["future_tensor_mode"] = "horizon_3d"
        resolved_schema["future_columns"] = fut_cols
        resolved_schema["future_specs"] = fut_specs
        if ci_channel_meta is not None:
            resolved_schema["future_channel_metadata"] = ci_channel_meta
        resolved_schema["trained_max_horizon"] = max_h_all
        if has_action_policy:
            comp_mono_ci, comp_ok_ci = compile_sequence_action_policy(
                ["y"],
                fut_cols,
                future_specs=fut_specs,
                action_policy=eff_action_policy,
                control_mask=eff_control_mask,
                control_blind=control_blind,
                slot_column_names=slot_future_names_acc or None,
                future_channel_metadata=ci_channel_meta,
                trained_targets=trained_targets_order or None,
            )
            resolved_schema["sequence_action_policy_compilable"] = bool(comp_ok_ci)
            if comp_mono_ci is not None:
                resolved_schema["sequence_action_monotonicity"] = comp_mono_ci
    elif control_blind and use_role_future:
        resolved_schema["control_blind_omitted_future"] = True

    ci_spec: dict[str, Any] = {
        "targets": ["y"],
        "horizons": horizons_sorted,
        "series_partitions": series_partitions,
    }
    if eff_action_policy:
        ci_spec["action_policy"] = {t: dict(m) for t, m in eff_action_policy.items()}
    if eff_control_mask:
        ci_spec["control_mask"] = {t: list(v) for t, v in eff_control_mask.items()}
    if has_horizon_3d_futures:
        ci_spec["known_future_columns"] = fut_cols
        ci_spec["known_future_specs"] = fut_specs
        if ci_channel_meta is not None:
            ci_spec["future_channel_metadata"] = ci_channel_meta
    ci_payload: dict[str, Any] = {
        "histories": histories,
        "spec": ci_spec,
        "stage": stage,
    }
    if has_horizon_3d_futures:
        ci_payload["futures"] = futures_seq
    if any(s is not None for s in segment_ids_seq):
        ci_payload["segment_ids"] = segment_ids_seq
    return ci_payload, True, resolved_schema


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
) -> tuple[
    dict[str, list[tuple[int, str, float, float]]],
    dict[str, list[tuple[int, str, int | None, float, float]]],
]:
    tid = str((spec or {}).get("task") or "") if isinstance(spec, Mapping) else ""
    saved_ex_task = ((feature_schema.get("exog_col_stats_by_task") or {}).get(tid)) if tid else None
    saved_ex_pool = feature_schema.get("exog_col_stats") or {}
    saved_fut_task = ((feature_schema.get("future_col_stats_by_task") or {}).get(tid)) if tid else None
    saved_fut_pool = feature_schema.get("future_col_stats") or {}

    col_roles = _tf.task_column_roles(spec)
    ex_buckets: dict[str, list[tuple[int, str, float, float]]] = {b: [] for b in role_buckets}
    past_stats: dict[str, tuple[int, float, float]] = {}

    if (use_role_exog or use_role_future) and hist_2d.ndim == 2 and hist_2d.shape[0] > 0:
        for ci, col in enumerate(hist_cols):
            if col in target_set or ci >= hist_2d.shape[1] or col == "segment_id":
                continue
            bucket = _tf.canonical_role_bucket(col_roles.get(col, ""))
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
        fut_roles = _tf.task_future_roles(spec)
        pairings = dict((spec or {}).get("future_pairings") or {}) if isinstance(spec, Mapping) else {}
        hist_col_idx = {c: i for i, c in enumerate(hist_cols)}
        for fci, fcol in enumerate(fut_cols):
            raw_role = fut_roles.get(fcol, "")
            bucket = _tf.canonical_role_bucket(raw_role)
            if bucket not in fut_buckets:
                bucket = role_buckets[-1]
            if control_blind and not _is_safe_control_blind_future_col(fcol, raw_role):
                continue
            past_name = pairings.get(fcol, fcol)
            past_ci_opt = hist_col_idx.get(past_name)

            # 1. Saved causal prefix statistics (zero train/serve skew even on short tails)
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

            # 2. Paired past column statistics from history
            p_stat = past_stats.get(past_name)
            if p_stat is not None and math.isfinite(p_stat[2]) and p_stat[2] > 1e-8:
                fut_buckets[bucket].append((fci, fcol, p_stat[0], p_stat[1], p_stat[2]))
                continue

            # 3. Strictly causal constant-past / unseen-domain fallback: avoid leaking horizon H>1 stats
            #    into h=1 and never zero out constant counterfactual step actions when past was constant.
            if p_stat is not None:
                med_p = float(p_stat[1]) if math.isfinite(float(p_stat[1])) else 0.0
                sv_p = max(abs(med_p), 1.0)
                fut_buckets[bucket].append((fci, fcol, p_stat[0], med_p, sv_p))
                continue
            if bucket == "action":
                fut_buckets[bucket].append((fci, fcol, past_ci_opt, 0.0, 1.0))
                continue
            if fut_2d is not None and fut_2d.ndim >= 2 and fci < fut_2d.shape[-1]:
                first_step = fut_2d[..., 0, fci] if fut_2d.ndim >= 3 else fut_2d[0:1, fci]
                fin0 = first_step[np.isfinite(first_step)]
                if fin0.size > 0:
                    mv0 = float(np.median(fin0))
                    sv0 = max(abs(mv0), 1.0)
                    fut_buckets[bucket].append((fci, fcol, past_ci_opt, mv0, sv0))
                    continue
            if bucket == "environment":
                fut_buckets[bucket].append((fci, fcol, past_ci_opt, 0.0, 0.0))

    return ex_buckets, fut_buckets


def _row_segment_ids_for_history(
    hist_2d: np.ndarray,
    segment_id: np.ndarray | None,
) -> np.ndarray:
    """Compute per-row segment IDs respecting explicit ``segment_id`` or ``>=2`` all-NaN row barriers."""

    n_rows = int(hist_2d.shape[0])
    if n_rows == 0:
        return np.zeros(0, dtype=np.int64)
    if segment_id is not None:
        seg = _tf._coerce_segment_id(segment_id, expected_len=n_rows)
        if seg is not None:
            runs = np.zeros(n_rows, dtype=np.int64)
            if n_rows >= 2:
                runs[1:] = np.cumsum(seg[1:] != seg[:-1], dtype=np.int64)
            return np.where(seg < 0, -1, runs)
    any_fin = np.any(np.isfinite(hist_2d), axis=1) if hist_2d.shape[1] > 0 else np.ones(n_rows, dtype=bool)
    runs_fb = np.zeros(n_rows, dtype=np.int64)
    if n_rows >= 2:
        runs_fb[1:] = np.cumsum((~any_fin[:-1]) & (~any_fin[1:]), dtype=np.int64)
    return np.where(any_fin, runs_fb, -1)


def _build_causal_pseudo_future_3d(
    hist_tail: np.ndarray,
    hist_cols: Sequence[str],
    fut_2d: np.ndarray | None,
    fut_cols: Sequence[str],
    spec: Mapping[str, Any] | None,
    *,
    segment_id: np.ndarray | None,
    h_eff: int,
) -> np.ndarray | None:
    """Build strictly causal ``(T_tail, h_eff, F)`` role-future array without crossing segment/NaN barriers."""

    t_len = int(hist_tail.shape[0])
    n_f = len(fut_cols)
    if t_len == 0 or n_f == 0 or h_eff < 1:
        return None
    pairings = dict((spec or {}).get("future_pairings") or {}) if isinstance(spec, Mapping) else {}
    hist_col_idx = {c: i for i, c in enumerate(hist_cols)}
    row_seg = _row_segment_ids_for_history(hist_tail, segment_id)
    last_seg = int(row_seg[-1]) if t_len > 0 else -1

    pseudo = np.full((t_len, h_eff, n_f), np.nan, dtype=np.float64)
    has_fut_2d = fut_2d is not None and fut_2d.ndim == 2 and fut_2d.shape[0] > 0
    fut_h = int(fut_2d.shape[0]) if has_fut_2d and fut_2d is not None else 0
    fut_w = int(fut_2d.shape[1]) if has_fut_2d and fut_2d is not None else 0

    for fci, fcol in enumerate(fut_cols):
        past_ci = hist_col_idx.get(pairings.get(fcol, fcol))
        has_past = past_ci is not None and 0 <= past_ci < hist_tail.shape[1]
        has_cur_fut = has_fut_2d and fci < fut_w
        if not has_past and not has_cur_fut:
            continue
        for r in range(t_len):
            seg_r = int(row_seg[r])
            if seg_r < 0:
                continue
            for k in range(h_eff):
                pos = r + 1 + k
                if pos < t_len:
                    if has_past and int(row_seg[pos]) == seg_r:
                        pseudo[r, k, fci] = hist_tail[pos, past_ci]  # type: ignore[index]
                elif has_cur_fut and fut_2d is not None:
                    fk = pos - t_len
                    if fk < fut_h and (r == t_len - 1 or (last_seg >= 0 and seg_r == last_seg)):
                        pseudo[r, k, fci] = fut_2d[fk, fci]
    return pseudo


def is_prebuilt_sequence_payload(
    hist_arr: np.ndarray,
    *,
    feature_schema: Mapping[str, Any] | None,
    expected_cols: int,
    trained_targets: Sequence[str] = (),
    trained_future_columns: Sequence[str] = (),
    fut_arr: np.ndarray | None = None,
    spec: Mapping[str, Any] | None = None,
    history_columns: Sequence[str] | None = None,
    future_columns: Sequence[str] | None = None,
) -> bool:
    """Return True only when caller explicitly supplied a pre-built numeric model input matrix."""

    if not has_sequence_feature_schema(feature_schema):
        return True
    arr = np.asarray(hist_arr)
    if arr.ndim != 2 or expected_cols <= 0 or arr.shape[1] != expected_cols:
        return False

    fs = dict(feature_schema or {})
    channel_independent = bool(fs.get("channel_independent", False))
    role_exog = bool(fs.get("role_semantic_exog", False))
    role_fut = bool(fs.get("role_semantic_future", False))
    tr_targets = [str(t) for t in trained_targets]
    tr_fcols = [str(c) for c in trained_future_columns]
    req_targets = [str(t) for t in ((spec or {}).get("targets") or ())] if isinstance(spec, Mapping) else []

    if channel_independent:
        # Any call supplying raw DataFrame/dict column names or requesting real task targets
        # (differing from trained_targets=["y"]) MUST go through sequence featurization.
        if req_targets and tr_targets and req_targets != tr_targets:
            return False
        if history_columns:
            hcols = [str(c) for c in history_columns]
            if role_exog or role_fut:
                return False
            shared_exog = [str(c) for c in (fs.get("shared_exog") or ())]
            expected_order = [*tr_targets, *shared_exog]
            if hcols != expected_order:
                return False
    else:
        if role_exog:
            return False
        model_targets = tr_targets or [
            str(c) for c in (fs.get("trained_targets") or fs.get("shared_targets") or ())
        ]
        shared_exog = [str(c) for c in (fs.get("shared_exog") or ())]
        expected_order = [*model_targets, *shared_exog]
        if history_columns:
            # Named raw columns can always be extracted/aligned cleanly by featurize_sequence_inference.
            return False
        if isinstance(spec, Mapping):
            spec_cols = _tf._infer_spec_columns(spec, arr.shape[1])
            raw_spec_cols = spec.get("columns") or ()
            if raw_spec_cols and len(raw_spec_cols) == arr.shape[1] and spec_cols != expected_order:
                return False

    if fut_arr is not None and tr_fcols:
        f_np = np.asarray(fut_arr)
        if f_np.ndim >= 2 and f_np.shape[-1] != len(tr_fcols):
            return False
        if future_columns:
            fcols = [str(c) for c in future_columns]
            if fcols != tr_fcols:
                return False
    return True


def featurize_sequence_inference(
    history: Any,
    future: Any = None,
    spec: Mapping[str, Any] | None = None,
    feature_schema: Mapping[str, Any] | None = None,
    *,
    history_columns: Sequence[str] | None = None,
    future_columns: Sequence[str] | None = None,
    segment_id: np.ndarray | Sequence[int] | None = None,
    origin_valid_lengths: Sequence[int] | np.ndarray | None = None,
    trained_targets: Sequence[str] = (),
    trained_horizons: Sequence[int] = (),
    trained_future_columns: Sequence[str] = (),
    expected_input_cols: int | None = None,
    expected_n_fut: int | None = None,
    lookback: int | None = None,
    season_steps: int | None = None,
) -> dict[str, Any]:
    """Assemble exact model-ready sequence input matrices from raw ``(history, future, spec)``.

    Handles:
    - ``channel_independent=True`` (returns one input matrix per requested target so EVERY target
      in ``spec['targets']`` receives its own forecast, plus optional 3D role-semantic futures).
    - ``channel_independent=False`` (multivariate ``[*shared_targets, *shared_exog]`` extraction +
      shared known-future alignment).
    - DataFrame, column dict, list of record dicts, 2D single-origin, and 3D batched histories.
    - Missing/extra columns imputed via ``np.nan`` (filled by manifest ``col_med`` in worker) or
      neutral zeros for role-semantic blocks.
    - Strict NaN panel barrier and explicit ``segment_id`` isolation.
    """

    fs = dict(feature_schema or {})
    hist_arr, hist_cols, hist_seg = extract_history_matrix_and_cols(
        history, history_columns=history_columns, spec=spec
    )
    fut_arr, fut_cols = extract_future_matrix_and_cols(
        future, future_columns=future_columns, spec=spec
    )
    if not fut_cols and isinstance(spec, Mapping):
        fut_cols = [str(c) for c in (spec.get("known_future_columns") or ())]
        if not fut_cols:
            fut_cols = [
                str(e["name"])
                for e in (spec.get("known_future_specs") or ())
                if isinstance(e, Mapping) and e.get("name")
            ]

    channel_independent = bool(fs.get("channel_independent", False))
    shared_targets = [str(c) for c in (fs.get("shared_targets") or ())]
    shared_exog = [str(c) for c in (fs.get("shared_exog") or ())]
    role_semantic_exog = bool(fs.get("role_semantic_exog", False))
    role_semantic_future = bool(fs.get("role_semantic_future", False))
    control_blind = bool(fs.get("control_blind", False))
    role_buckets = tuple(str(b) for b in (fs.get("role_buckets") or ROLE_BUCKETS))
    action_future_slots = max(1, min(MAX_ACTION_FUTURE_SLOTS, int(fs.get("action_future_slots", 1) or 1)))
    env_future_slots = max(1, min(MAX_ENV_FUTURE_SLOTS, int(fs.get("env_future_slots", 1) or 1)))
    strip_action_from_exog = bool(fs.get("strip_action_from_exog", False))
    shared_fut_by_role_raw = fs.get("shared_future_columns_by_role")
    shared_fut_by_role: dict[str, list[str]] | None = (
        {str(k): [str(c) for c in v] for k, v in shared_fut_by_role_raw.items() if isinstance(v, (list, tuple))}
        if isinstance(shared_fut_by_role_raw, Mapping)
        else None
    )
    eff_action_policy, eff_control_mask = _tf.normalize_action_policy(
        fs.get("action_policy"), fs.get("control_mask")
    )
    strip_policy_names = (
        _policy_constrained_future_names(eff_action_policy, eff_control_mask)
        if strip_action_from_exog and (eff_action_policy or eff_control_mask)
        else set()
    )
    future_tensor_mode = str(fs.get("future_tensor_mode") or "")
    shared_future_columns = [str(c) for c in (fs.get("shared_future_columns") or ())]
    schema_future_columns = [str(c) for c in (fs.get("future_columns") or ())]
    trained_max_h = max(1, int(fs.get("trained_max_horizon", 1) or 1))
    tr_targets = [str(t) for t in trained_targets]
    tr_horizons = [int(h) for h in trained_horizons] if trained_horizons else [
        int(h) for h in (fs.get("trained_horizons") or (1,))
    ]

    has_horizon_spec = bool(
        (isinstance(spec, Mapping) and spec.get("horizons"))
        or trained_horizons
        or fs.get("trained_horizons")
    )
    if isinstance(spec, Mapping) and spec.get("horizons"):
        eff_horizons = [int(h) for h in spec["horizons"]]
    else:
        eff_horizons = list(tr_horizons) or [1]
    max_h_req = max(eff_horizons) if eff_horizons else 1

    # Resolve target list
    if channel_independent:
        if isinstance(spec, Mapping) and spec.get("targets"):
            eff_targets = [str(t) for t in spec["targets"]]
        else:
            schema_tr_t = [str(t) for t in (fs.get("trained_targets") or ())]
            matched_tr = [t for t in schema_tr_t if t in hist_cols]
            if matched_tr:
                eff_targets = matched_tr
            elif shared_exog and hist_cols:
                ex_set = set(shared_exog) | {"segment_id"}
                non_ex = [c for c in hist_cols if c not in ex_set]
                eff_targets = non_ex or (hist_cols[:1] if hist_cols else (tr_targets or ["y"]))
            elif hist_cols:
                eff_targets = [hist_cols[0]]
            else:
                eff_targets = tr_targets or ["y"]
    else:
        schema_tr_t = [str(c) for c in (fs.get("trained_targets") or ())]
        model_targets = tr_targets or schema_tr_t or shared_targets or [
            str(t) for t in ((spec or {}).get("targets") or ())
        ]
        eff_targets = list(model_targets)

    # Normalize single-origin 2D vs batched 3D history/future/segment inputs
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
        n_r = int(hist_list[oi].shape[0]) if hist_list[oi].ndim == 2 else 0
        if eff_seg_raw is None:
            seg_list.append(None)
        elif isinstance(eff_seg_raw, np.ndarray) and eff_seg_raw.ndim == 2 and oi < eff_seg_raw.shape[0]:
            s_oi = eff_seg_raw[oi]
            if v_lens is not None and oi < v_lens.size:
                k_len = int(v_lens[oi])
                if 0 < k_len < s_oi.shape[0]:
                    s_oi = s_oi[-k_len:]
            seg_list.append(_tf._coerce_segment_id(s_oi, expected_len=n_r))
        else:
            seg_list.append(_tf._coerce_segment_id(eff_seg_raw, expected_len=n_r))

    fut_list: list[np.ndarray | None] = []
    fut_is_per_step_3d = False
    if n_origins == 1 and fut_arr is not None and fut_arr.ndim == 3 and fut_arr.shape[0] == hist_list[0].shape[0]:
        fut_is_per_step_3d = True
        fut_list = [fut_arr]
    else:
        for oi in range(n_origins):
            if fut_arr is None:
                fut_list.append(None)
            elif fut_arr.ndim == 3 and oi < fut_arr.shape[0]:
                fut_list.append(fut_arr[oi])
            elif fut_arr.ndim == 2:
                fut_list.append(fut_arr)
            else:
                fut_list.append(None)

    col_idx = {c: i for i, c in enumerate(hist_cols)}
    eff_lb = max(2, int(lookback or 24))
    eff_seas = max(1, int(season_steps or (spec or {}).get("season_steps") or 1))
    tail_cap = max(eff_lb + 4, eff_seas + max(max_h_req, trained_max_h) + 4, 64)

    if channel_independent:
        need_horizon_3d_fut = bool(
            role_semantic_future
            and (
                future_tensor_mode == "horizon_3d"
                or (expected_n_fut is not None and int(expected_n_fut) > 0)
            )
        )
        if need_horizon_3d_fut:
            model_fut_cols = (
                list(trained_future_columns)
                or list(schema_future_columns)
                or role_future_tensor_specs(
                    action_slots=action_future_slots, env_slots=env_future_slots, role_buckets=role_buckets
                )[0]
            )
        else:
            model_fut_cols = list(trained_future_columns)

        target_set = set(eff_targets)
        model_histories_ci: list[list[np.ndarray]] = []
        model_segments_ci: list[np.ndarray | None] = []
        model_futures_ci: list[np.ndarray | None] = []

        for oi in range(n_origins):
            hist_2d = hist_list[oi]
            fut_o = fut_list[oi]
            seg_o = seg_list[oi]
            n_rows = int(hist_2d.shape[0]) if hist_2d.ndim == 2 else 0

            # Compute role buckets on full passed history first (so legacy manifests without saved
            # prefix stats see full column distribution), then slice bounded tail for O(1) assembly.
            ex_buckets, fut_buckets = _build_serve_exog_and_future_buckets(
                hist_2d,
                hist_cols,
                fut_o,
                fut_cols,
                spec,
                fs,
                role_buckets=role_buckets,
                target_set=target_set,
                use_role_exog=role_semantic_exog,
                use_role_future=role_semantic_future,
                control_blind=control_blind,
            )

            if n_rows > tail_cap:
                hist_tail = hist_2d[-tail_cap:]
                seg_tail = seg_o[-tail_cap:] if seg_o is not None else None
                fut_tail_3d = fut_o[-tail_cap:] if (fut_is_per_step_3d and fut_o is not None) else None
            else:
                hist_tail = hist_2d
                seg_tail = seg_o
                fut_tail_3d = fut_o if fut_is_per_step_3d else None
            t_tail = int(hist_tail.shape[0])

            extra_blocks: list[np.ndarray] = []
            if shared_exog and not role_semantic_exog:
                ex_cols_arr = [
                    hist_tail[:, col_idx[c]]
                    if (c in col_idx and col_idx[c] < hist_tail.shape[1])
                    else np.full(t_tail, np.nan, dtype=np.float64)
                    for c in shared_exog
                ]
                if ex_cols_arr:
                    extra_blocks.append(np.column_stack(ex_cols_arr))
            if role_semantic_exog:
                extra_blocks.append(role_exog_series(hist_tail, ex_buckets, role_buckets=role_buckets))
            if role_semantic_future:
                exog_fut_b = (
                    _strip_exog_future_buckets(
                        fut_buckets,
                        strip_action=True,
                        strip_names=strip_policy_names,
                        role_buckets=role_buckets,
                    )
                    if strip_action_from_exog
                    else fut_buckets
                )
                if fut_tail_3d is not None:
                    fmat_series = role_future_series(
                        hist_tail,
                        fut_tail_3d,
                        exog_fut_b,
                        action_slots=action_future_slots,
                        env_slots=env_future_slots,
                        role_buckets=role_buckets,
                        shared_future_columns=shared_fut_by_role,
                        include_action_slots=(not strip_action_from_exog),
                    )
                else:
                    fut_h = (
                        int(fut_o.shape[0])
                        if (fut_o is not None and fut_o.ndim == 2 and fut_o.shape[0] > 0)
                        else 0
                    )
                    if fut_h > 0 or has_horizon_spec:
                        h_eff_s = max(1, fut_h, max_h_req if has_horizon_spec else 0)
                    else:
                        h_eff_s = trained_max_h
                    pseudo_3d = _build_causal_pseudo_future_3d(
                        hist_tail,
                        hist_cols,
                        fut_o if (fut_o is not None and fut_o.ndim == 2) else None,
                        fut_cols,
                        spec,
                        segment_id=seg_tail,
                        h_eff=h_eff_s,
                    )
                    fmat_series = role_future_series(
                        hist_tail,
                        pseudo_3d,
                        exog_fut_b,
                        action_slots=action_future_slots,
                        env_slots=env_future_slots,
                        role_buckets=role_buckets,
                        shared_future_columns=shared_fut_by_role,
                        include_action_slots=(not strip_action_from_exog),
                    )
                extra_blocks.append(fmat_series)

            per_target_mats: list[np.ndarray] = []
            for t_name in eff_targets:
                if t_name in col_idx and col_idx[t_name] < hist_tail.shape[1]:
                    t_col = hist_tail[:, [col_idx[t_name]]].copy()
                else:
                    t_col = np.full((t_tail, 1), np.nan, dtype=np.float64)
                mat_t = np.concatenate([t_col, *extra_blocks], axis=1) if extra_blocks else t_col
                if (
                    expected_input_cols is not None
                    and expected_input_cols > 0
                    and mat_t.shape[1] != expected_input_cols
                ):
                    raise ValueError(
                        f"sequence_features channel_independent width mismatch: built {mat_t.shape[1]} "
                        f"columns (target=1, shared_exog={len(shared_exog) if not role_semantic_exog else 0}, "
                        f"role_exog={role_semantic_exog}, role_future={role_semantic_future}) "
                        f"but artifact expects {expected_input_cols}"
                    )
                per_target_mats.append(mat_t)
            model_histories_ci.append(per_target_mats)
            model_segments_ci.append(seg_tail)

            if need_horizon_3d_fut:
                fut_step_2d = (
                    fut_o[-1]
                    if (fut_is_per_step_3d and fut_o is not None and fut_o.ndim == 3 and fut_o.shape[0] > 0)
                    else (fut_o if (fut_o is not None and fut_o.ndim == 2) else None)
                )
                fmat_3d_step = step_role_future_matrix(
                    hist_tail,
                    fut_step_2d,
                    fut_buckets,
                    action_slots=action_future_slots,
                    env_slots=env_future_slots,
                    max_horizon=max(max_h_req, trained_max_h),
                    role_buckets=role_buckets,
                    shared_future_columns=shared_fut_by_role,
                )
                model_futures_ci.append(fmat_3d_step)
            elif expected_n_fut is not None and int(expected_n_fut) > 0:
                model_futures_ci.append(
                    _align_shared_future_matrix(
                        fut_o[-1] if (fut_is_per_step_3d and fut_o is not None and fut_o.ndim == 3) else fut_o,
                        fut_cols,
                        model_fut_cols,
                        max_horizon=max(max_h_req, trained_max_h),
                        expected_n_fut=int(expected_n_fut),
                    )
                )
            else:
                model_futures_ci.append(None)

        return {
            "channel_independent": True,
            "n_origins": n_origins,
            "targets": eff_targets,
            "horizons": eff_horizons,
            "raw_histories": hist_list,
            "raw_history_columns": hist_cols,
            "raw_segments": seg_list,
            "model_histories": model_histories_ci,
            "model_segments": model_segments_ci,
            "model_futures": model_futures_ci,
            "model_future_columns": model_fut_cols,
        }

    # Multivariate (channel_independent=False)
    model_cols = list(eff_targets) if role_semantic_exog else [*eff_targets, *shared_exog]
    use_multi_role_3d_fut = bool(
        role_semantic_future
        and not shared_future_columns
        and (
            future_tensor_mode == "horizon_3d"
            or (expected_n_fut is not None and int(expected_n_fut) > 0)
        )
    )
    if use_multi_role_3d_fut:
        eff_shared_fcols = (
            list(trained_future_columns)
            or list(schema_future_columns)
            or role_future_tensor_specs(
                action_slots=action_future_slots, env_slots=env_future_slots, role_buckets=role_buckets
            )[0]
        )
    else:
        eff_shared_fcols = shared_future_columns or list(trained_future_columns)
    target_set_m = set(eff_targets)
    model_histories_multi: list[np.ndarray] = []
    model_segments_multi: list[np.ndarray | None] = []
    model_futures_multi: list[np.ndarray | None] = []

    for oi in range(n_origins):
        hist_2d = hist_list[oi]
        fut_o = fut_list[oi]
        seg_o = seg_list[oi]
        n_rows = int(hist_2d.shape[0]) if hist_2d.ndim == 2 else 0
        ex_buckets_m: dict[str, list[tuple[int, str, float, float]]] = {}
        fut_buckets_m: dict[str, list[tuple[int, str, int | None, float, float]]] = {}
        if role_semantic_exog or use_multi_role_3d_fut:
            ex_buckets_m, fut_buckets_m = _build_serve_exog_and_future_buckets(
                hist_2d,
                hist_cols,
                fut_o,
                fut_cols,
                spec,
                fs,
                role_buckets=role_buckets,
                target_set=target_set_m,
                use_role_exog=role_semantic_exog,
                use_role_future=use_multi_role_3d_fut,
                control_blind=control_blind,
            )
        if n_rows > tail_cap:
            hist_tail = hist_2d[-tail_cap:]
            seg_tail = seg_o[-tail_cap:] if seg_o is not None else None
        else:
            hist_tail = hist_2d
            seg_tail = seg_o
        t_tail = int(hist_tail.shape[0])

        cols_out = [
            hist_tail[:, col_idx[c]]
            if (c in col_idx and col_idx[c] < hist_tail.shape[1])
            else np.full(t_tail, np.nan, dtype=np.float64)
            for c in model_cols
        ]
        mat = np.column_stack(cols_out) if cols_out else np.zeros((t_tail, 0), dtype=np.float64)
        if role_semantic_exog:
            mat = np.concatenate([mat, role_exog_series(hist_tail, ex_buckets_m, role_buckets=role_buckets)], axis=1)
        if expected_input_cols is not None and expected_input_cols > 0 and mat.shape[1] != expected_input_cols:
            raise ValueError(
                f"sequence_features multivariate width mismatch: built {mat.shape[1]} columns "
                f"(targets={len(eff_targets)}, shared_exog={len(shared_exog)}, role_exog={role_semantic_exog}) "
                f"but artifact expects {expected_input_cols}"
            )
        model_histories_multi.append(mat)
        model_segments_multi.append(seg_tail)

        if use_multi_role_3d_fut:
            fut_step_2d = (
                fut_o[-1]
                if (fut_is_per_step_3d and fut_o is not None and fut_o.ndim == 3 and fut_o.shape[0] > 0)
                else (fut_o if (fut_o is not None and fut_o.ndim == 2) else None)
            )
            model_futures_multi.append(
                step_role_future_matrix(
                    hist_tail,
                    fut_step_2d,
                    fut_buckets_m,
                    action_slots=action_future_slots,
                    env_slots=env_future_slots,
                    max_horizon=max(max_h_req, trained_max_h),
                    role_buckets=role_buckets,
                    shared_future_columns=shared_fut_by_role,
                )
            )
        elif eff_shared_fcols or (expected_n_fut is not None and int(expected_n_fut) > 0):
            fut_step_2d = (
                fut_o[-1]
                if (fut_is_per_step_3d and fut_o is not None and fut_o.ndim == 3 and fut_o.shape[0] > 0)
                else (fut_o if (fut_o is not None and fut_o.ndim == 2) else None)
            )
            model_futures_multi.append(
                _align_shared_future_matrix(
                    fut_step_2d,
                    fut_cols,
                    eff_shared_fcols,
                    max_horizon=max(max_h_req, trained_max_h),
                    expected_n_fut=expected_n_fut,
                )
            )
        else:
            model_futures_multi.append(None)

    return {
        "channel_independent": False,
        "n_origins": n_origins,
        "targets": eff_targets,
        "horizons": eff_horizons,
        "raw_histories": hist_list,
        "raw_history_columns": hist_cols,
        "raw_segments": seg_list,
        "model_histories": model_histories_multi,
        "model_segments": model_segments_multi,
        "model_futures": model_futures_multi,
        "model_future_columns": eff_shared_fcols,
    }


def _align_shared_future_matrix(
    fut_2d: np.ndarray | None,
    req_cols: Sequence[str],
    expected_cols: Sequence[str],
    *,
    max_horizon: int,
    expected_n_fut: int | None = None,
) -> np.ndarray | None:
    n_f = len(expected_cols) if expected_cols else int(expected_n_fut or 0)
    if n_f <= 0:
        return None
    h_out = max(1, int(max_horizon))
    mat = np.full((h_out, n_f), np.nan, dtype=np.float64)
    if fut_2d is None:
        return mat
    arr = np.asarray(fut_2d, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :] if arr.shape[0] == n_f else arr[:, None]
    if arr.ndim != 2 or arr.shape[0] < 1:
        return mat
    if expected_cols and req_cols:
        r_idx = {str(c): i for i, c in enumerate(req_cols)}
        for fi, fc in enumerate(expected_cols):
            src_i = r_idx.get(str(fc))
            if src_i is None or src_i >= arr.shape[1]:
                continue
            col_v = arr[:, src_i]
            if col_v.size < h_out:
                pad = np.full(h_out - col_v.size, col_v[-1], dtype=np.float64)
                col_v = np.concatenate([col_v, pad])
            else:
                col_v = col_v[:h_out]
            mat[:, fi] = col_v
        return mat
    w = min(n_f, arr.shape[1])
    h_copy = min(h_out, arr.shape[0])
    mat[:h_copy, :w] = arr[:h_copy, :w]
    if h_copy < h_out:
        mat[h_copy:, :w] = arr[h_copy - 1 : h_copy, :w]
    return mat


__all__ = [
    "BUILTIN_SEQUENCE_TRAINERS",
    "DEFAULT_MAX_EXOG",
    "MAX_ACTION_FUTURE_SLOTS",
    "MAX_ENV_FUTURE_SLOTS",
    "ROLE_BUCKETS",
    "SEQUENCE_FEATURE_VERSION",
    "build_future_channel_metadata",
    "build_sequence_train_payload",
    "canonical_regime_key",
    "check_sequence_panel_feasibility",
    "compile_sequence_action_policy",
    "extract_future_matrix_and_cols",
    "extract_history_matrix_and_cols",
    "featurize_sequence_inference",
    "fit_task_exog_stats",
    "fit_task_future_stats",
    "has_sequence_feature_schema",
    "infer_sequence_sign_policy_from_specs",
    "is_prebuilt_sequence_payload",
    "parse_step_seconds",
    "role_exog_series",
    "role_future_series",
    "role_future_slot_groups",
    "role_future_tensor_3d",
    "role_future_tensor_specs",
    "shared_column_intersection",
    "step_role_future_matrix",
    "summarize_regime_partitions",
]
