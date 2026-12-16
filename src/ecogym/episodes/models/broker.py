"""Host-side trusted ModelBroker: resident worker, GPU governor, causal cache, and Agent HTTP API.

Security & anti-leakage invariants:
- Main ecogym process remains strictly numpy-only; heavy models execute inside the resident
  ``model-python`` subprocess (falling back to host Python for built-in NumPy trainers).
- Stage-wide dense TSFM warmup computes ALL ``0..len(stage_time)-1`` rows strictly causally
  (``<= position``) and NEVER accepts or inspects ``stream.ask`` (eliminating timing side channels).
- Loopback HTTP server (``127.0.0.1:0``) for Agent sandboxes requires per-session Bearer auth
  (``ECOGYM_MODEL_BROKER_API_TOKEN``), caps request bodies, respects session cancel events, and
  accepts ONLY caller-supplied visible arrays (ZERO host-dataset endpoints).
"""

from __future__ import annotations

import atexit
import base64
import collections
import contextlib
import hmac
import io
import json
import math
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from ...kernel.canonical import jsonable
from ...protocol.partitions import SEALED_STAGES
from .artifacts import MAX_STAGE_STANDALONE, ArtifactError, ArtifactStore, _safe_rmtree_child
from .cache import ModelCache, canonical_hash
from .catalog import ALL_MODEL_TOOLS, resolve_model_python
from .config import ModelToolsContext

BROKER_TOKEN_ENV = "ECOGYM_MODEL_BROKER_API_TOKEN"
BROKER_AUTH_FILE_ENV = "ECOGYM_MODEL_BROKER_AUTH_FILE"
BROKER_URL_ENV = "ECOGYM_MODEL_BROKER_URL"
IPC_DIRNAME = "_ecogym_ipc"
INLINE_IPC_MAX_BYTES = 65536  # 64 KB: inline small prediction arrays in JSON (no .npz write/chmod)
MAX_HTTP_BODY_BYTES = 64 * 1024 * 1024  # 64 MB cap for loopback Agent HTTP
DEFAULT_MAX_TSFM_COVARIATES = 10
WARMUP_FAILURE_TTL = 1800.0
_STAGE_LRU_MAX = 64
_ARTIFACT_PRED_LRU_MAX = 4096

_CPU_ONLY_MODELS: frozenset[str] = frozenset({"builtin_ridge_mlp", "lightgbm", "xgboost", "catboost"})
_CPU_ARTIFACT_SUFFIXES: frozenset[str] = frozenset({".lgb", ".ubj", ".cbm", ".npz"})

_FALLBACK_GPU_LOCK = threading.Lock()
_FALLBACK_CPU_MODEL_LOCK = threading.Lock()
_GLOBAL_BROKER_LOCK = threading.Lock()
_GLOBAL_BROKER: ModelBroker | None = None


def write_broker_auth_file(
    root: Path | str,
    *,
    url: str,
    token: str,
    filename: str = ".ecogym_broker_auth",
) -> Path:
    """Write session-private ``0600`` broker credentials outside ``work/`` (survives DSH env scrubbing).

    Uses key ``ECOGYM_MODEL_BROKER_API_TOKEN`` inside the JSON payload so ``export.py``'s ``REDACT`` regex
    automatically scrubs the secret even if an agent prints the file to stdout.
    """

    target = Path(root) / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            BROKER_TOKEN_ENV: str(token),
            BROKER_URL_ENV: str(url),
        },
        separators=(",", ":"),
    ) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(target), flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
    except BaseException:
        with contextlib.suppress(OSError):
            target.unlink()
        raise
    with contextlib.suppress(OSError):
        os.chmod(target, 0o600)
    return target


@contextlib.contextmanager
def _governor_slot(
    governor_attr: str,
    fallback_lock: threading.Lock,
    cancel: threading.Event | None = None,
):
    """Acquire the process-wide compute governor ``governor_attr`` if available, else ``fallback_lock``."""

    gov_fn = None
    try:
        from .. import governor as _gov_mod

        gov_fn = getattr(_gov_mod, governor_attr, None)
    except Exception:
        gov_fn = None

    if callable(gov_fn):
        with gov_fn().slot(cancel=cancel):
            yield
        return

    if cancel is not None and cancel.is_set():
        raise RuntimeError("model broker call cancelled")
    with fallback_lock:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("model broker call cancelled")
        yield


def _gpu_slot(cancel: threading.Event | None = None):
    """Acquire the process-wide ``gpu_governor()`` if available, else a local fallback lock."""

    return _governor_slot("gpu_governor", _FALLBACK_GPU_LOCK, cancel=cancel)


def _cpu_model_slot(cancel: threading.Event | None = None):
    """Acquire the process-wide ``cpu_model_governor()`` for lightweight CPU model-tool work."""

    return _governor_slot("cpu_model_governor", _FALLBACK_CPU_MODEL_LOCK, cancel=cancel)


def _classify_worker_lane(op: str, meta: Mapping[str, Any]) -> str:
    """Route lightweight CPU models/artifacts away from the heavy GPU worker lane."""

    if op in ("fit_tabular", "predict_tabular", "predict_tabular_batch"):
        mid = str(meta.get("model_id") or "")
        if mid in _CPU_ONLY_MODELS:
            return "cpu"
        return "gpu"
    if op in ("fit_sequence", "predict_sequence"):
        tid = str(meta.get("trainer_id") or "")
        return "cpu" if tid == "builtin_ridge_mlp" else "gpu"
    if op == "train_standalone":
        trainer = str(meta.get("trainer") or "")
        return "cpu" if trainer in _CPU_ONLY_MODELS else "gpu"
    if op == "predict_artifact":
        wpath = str(meta.get("weights_path") or "")
        suffix = Path(wpath).suffix.lower() if wpath else ""
        manifest = meta.get("manifest") if isinstance(meta.get("manifest"), Mapping) else {}
        trainer = str(manifest.get("trainer") or "")
        if suffix in _CPU_ARTIFACT_SUFFIXES or trainer == "builtin_ridge_mlp":
            return "cpu"
        return "gpu"
    if op == "forecast_tsfm":
        return "gpu"
    return "cpu"


def _perturb_item(item: Any, delta: float = 1000.0) -> Any:
    if isinstance(item, dict):
        out = {}
        for k, v in item.items():
            if isinstance(v, np.ndarray):
                arr = v.astype(np.float64, copy=True)
                out[k] = np.where(np.isfinite(arr), arr + delta, arr)
            elif isinstance(v, dict):
                out[k] = {
                    ck: np.where(np.isfinite(cv), np.asarray(cv, dtype=np.float64) + delta, cv)
                    for ck, cv in v.items()
                }
            else:
                out[k] = v
        return out
    arr = np.asarray(item, dtype=np.float64).copy()
    return np.where(np.isfinite(arr), arr + delta, arr)


def verify_cross_batch_independence(
    items: Sequence[Any],
    run_chunk: Callable[[Sequence[Any], int], np.ndarray],
    requested_batch_size: int,
    *,
    tol: float = 1e-5,
) -> tuple[int, float]:
    """Adversarial 2-sample batch-perturbation check guaranteeing zero cross-origin coupling."""

    bs = max(1, int(requested_batch_size))
    if bs <= 1 or len(items) < 2:
        return 1, 0.0
    out_a = np.asarray(run_chunk([items[0], items[1]], 2), dtype=np.float64)
    out_b = np.asarray(run_chunk([items[0], _perturb_item(items[1])], 2), dtype=np.float64)
    diff = np.abs(out_a[0] - out_b[0])
    max_diff = float(np.nanmax(diff)) if np.any(np.isfinite(diff)) else float("inf")
    scale = max(1.0, float(np.nanmax(np.abs(out_a[0])))) if np.any(np.isfinite(out_a[0])) else 1.0
    if not math.isfinite(max_diff) or max_diff > tol * scale:
        return 1, max_diff
    return bs, max_diff


def _safe_ipc_file(ipc_dir: Path, filename: str) -> Path:
    clean = str(filename).strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        raise ValueError(f"invalid IPC filename {filename!r}")
    base = ipc_dir.resolve()
    target = (base / clean).resolve()
    if target.parent != base:
        raise ValueError(f"IPC path escapes directory: {filename!r}")
    return target


def _read_npz_source(source: Path | io.BytesIO) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with np.load(source, allow_pickle=False) as loaded:
        for name in loaded.files:
            arr = loaded[name].copy()
            if arr.dtype == object:
                raise ValueError(f"object dtype array {name!r} is forbidden")
            out[name] = arr
    return out


def _validate_npz_arrays(arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    clean: dict[str, np.ndarray] = {}
    for name, value in arrays.items():
        arr = np.asarray(value)
        if arr.dtype == object:
            raise ValueError(f"object dtype array {name!r} is forbidden")
        clean[str(name)] = arr
    return clean


def _load_npz_safe(path: Path) -> dict[str, np.ndarray]:
    return _read_npz_source(path)


def _save_npz_safe(path: Path, arrays: Mapping[str, np.ndarray]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _validate_npz_arrays(arrays)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        with tmp.open("wb") as stream:
            np.savez(stream, **clean)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
    return path


def _encode_npz_b64(arrays: Mapping[str, np.ndarray]) -> str:
    buf = io.BytesIO()
    np.savez(buf, **_validate_npz_arrays(arrays))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_npz_b64(encoded: str) -> dict[str, np.ndarray]:
    return _read_npz_source(io.BytesIO(base64.b64decode(encoded.encode("ascii"))))


def _decode_inline_arrays(raw_map: Any) -> dict[str, np.ndarray]:
    """Decode small request arrays sent via JSON ``arrays_inline`` (zero disk I/O)."""

    if not isinstance(raw_map, Mapping):
        raise ValueError("arrays_inline must be a JSON object")
    out: dict[str, np.ndarray] = {}
    for name, item in raw_map.items():
        if not isinstance(item, Mapping) or "data" not in item:
            raise ValueError(f"invalid inline array entry for {name!r}")
        raw_dt = str(item.get("dtype") or "float64")
        try:
            dt = np.dtype(raw_dt)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unsupported inline array dtype {raw_dt!r} for {name!r}") from exc
        if (
            dt.kind == "O"
            or dt.hasobject
            or np.issubdtype(dt, np.complexfloating)
            or not (np.issubdtype(dt, np.number) or dt == np.bool_)
        ):
            raise ValueError(f"unsupported inline array dtype {dt} for {name!r}")
        arr = np.asarray(item["data"], dtype=dt)
        shape = item.get("shape")
        if shape is not None:
            if not isinstance(shape, (list, tuple)):
                raise ValueError(f"invalid inline array shape for {name!r}")
            arr = arr.reshape(tuple(int(d) for d in shape))
        out[str(name)] = arr
    return out


def _extract_tabular_batch_requests(
    payload: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
) -> list[tuple[str, np.ndarray]]:
    """Parse ``predict_tabular_batch`` ``handles`` + ``X_0..X_{k-1}`` arrays."""

    raw_handles = payload.get("handles")
    if not isinstance(raw_handles, list):
        raise ValueError("predict_tabular_batch payload requires a 'handles' list")
    reqs: list[tuple[str, np.ndarray]] = []
    for idx, raw_h in enumerate(raw_handles):
        key = f"X_{idx}"
        if key not in arrays:
            raise ValueError(f"predict_tabular_batch missing input array {key!r}")
        reqs.append((str(raw_h), arrays[key]))
    return reqs


def _json_safe_inline_value(arr: np.ndarray) -> tuple[bool, Any]:
    """Convert a small numeric array to a JSON-compliant value (``allow_nan=False``), or ``(False, None)``."""

    if arr.dtype == object or arr.nbytes >= INLINE_IPC_MAX_BYTES:
        return False, None
    if np.issubdtype(arr.dtype, np.complexfloating):
        return False, None
    if np.issubdtype(arr.dtype, np.floating):
        if np.isinf(arr).any():
            return False, None
        if np.isnan(arr).any():
            def _clean(obj: Any) -> Any:
                if isinstance(obj, list):
                    return [_clean(x) for x in obj]
                if isinstance(obj, float) and math.isnan(obj):
                    return None
                return obj

            return True, _clean(arr.tolist())
    return True, arr.tolist()


def _serialize_judge_prediction(
    arr: np.ndarray,
    ipc_path: Path,
    *,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a prediction array inline in JSON when ``nbytes < 64 KB``, else write ``result_ipc`` ``.npz``."""

    a = np.asarray(arr)
    base = dict(extra or {})
    ok, inline_val = _json_safe_inline_value(a)
    if ok:
        return {
            **base,
            "predictions_inline": inline_val,
            "shape": list(a.shape),
            "dtype": str(a.dtype),
        }
    resp_name = f"resp_{uuid.uuid4().hex[:12]}.npz"
    _save_npz_safe(ipc_path / resp_name, {"predictions": a})
    return {**base, "result_ipc": resp_name}


def _serialize_judge_prediction_batch(
    preds: Sequence[np.ndarray],
    ipc_path: Path,
) -> dict[str, Any]:
    """Serialize a batch of prediction arrays inline when total bytes ``< 64 KB``, else one ``result_ipc`` ``.npz``."""

    arrs = [np.asarray(p) for p in preds]
    if not arrs:
        return {"count": 0, "predictions_inline_batch": []}
    total_bytes = sum(int(a.nbytes) for a in arrs)
    if total_bytes < INLINE_IPC_MAX_BYTES:
        inline_items: list[dict[str, Any]] = []
        all_ok = True
        for a in arrs:
            ok, inline_val = _json_safe_inline_value(a)
            if not ok:
                all_ok = False
                break
            inline_items.append({
                "data": inline_val,
                "shape": list(a.shape),
                "dtype": str(a.dtype),
            })
        if all_ok:
            return {"count": len(arrs), "predictions_inline_batch": inline_items}
    resp_name = f"resp_{uuid.uuid4().hex[:12]}.npz"
    _save_npz_safe(ipc_path / resp_name, {f"pred_{i}": a for i, a in enumerate(arrs)})
    return {"count": len(arrs), "result_ipc": resp_name}


def _forecasts_matrix_to_dict(
    mat: np.ndarray,
    spec: Mapping[str, Any],
    *,
    trained_targets: Sequence[str] | None = None,
    trained_horizons: Sequence[int] | None = None,
) -> dict[str, list[float]]:
    targets = list(spec.get("targets") or [])
    horizons = [int(h) for h in (spec.get("horizons") or [])]
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if horizons and trained_horizons:
        h_map = {int(h): idx for idx, h in enumerate(trained_horizons)}
        if all(h in h_map for h in horizons):
            arr = arr[:, [h_map[h] for h in horizons]]
        elif len(trained_horizons) == arr.shape[1]:
            missing = [h for h in horizons if h not in h_map]
            raise ValueError(
                f"requested horizon(s) {missing} are not present in trained horizons {list(trained_horizons)}"
            )
    if targets and trained_targets:
        t_map = {str(t): idx for idx, t in enumerate(trained_targets)}
        if all(t in t_map for t in targets):
            arr = arr[[t_map[t] for t in targets], :]
    n_targets = len(targets) if targets else arr.shape[0]
    n_horizons = len(horizons) if horizons else arr.shape[1]
    result: dict[str, list[float]] = {}
    for ti in range(n_targets):
        tname = targets[ti] if ti < len(targets) else f"target_{ti}"
        row = arr[ti, :n_horizons] if ti < arr.shape[0] else np.full(n_horizons, np.nan)
        result[tname] = [float(v) if math.isfinite(float(v)) else float("nan") for v in row]
    return result


def _column_alignment(
    columns: Sequence[str] | None,
    spec: Mapping[str, Any],
    n_cols: int,
) -> tuple[list[str], list[int] | None]:
    """Return ``(aligned_column_names, orig_to_aligned_index)`` matching ``_align_target_columns``."""

    if not columns:
        return [], None
    col_list = [str(c) for c in columns]
    if len(col_list) != n_cols:
        return col_list, None
    targets = [str(t) for t in (spec.get("targets") or [])]
    if not targets:
        return col_list, None
    col_idx = {c: i for i, c in enumerate(col_list)}
    if not all(t in col_idx for t in targets):
        return col_list, None
    target_indices = [col_idx[t] for t in targets]
    if target_indices == list(range(len(targets))):
        return col_list, None
    target_set = set(target_indices)
    order = target_indices + [i for i in range(len(col_list)) if i not in target_set]
    aligned = [col_list[i] for i in order]
    inv = [0] * len(order)
    for new_i, old_i in enumerate(order):
        inv[old_i] = new_i
    return aligned, inv


def _resolve_future_to_past_col_map(
    *,
    n_future_cols: int,
    n_past_cols: int,
    columns: Sequence[str] | None,
    future_columns: Sequence[str] = (),
    future_to_past_col_map: Sequence[int] | None = None,
    spec: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Resolve each future covariate channel to its aligned past column index (or ``-1`` if unpaired)."""

    aligned_names, orig_to_aligned = _column_alignment(columns, spec or {}, n_past_cols)
    if future_to_past_col_map is not None:
        raw = [int(v) for v in future_to_past_col_map]
        if len(raw) != n_future_cols:
            raise ValueError(
                f"future_to_past_col_map length {len(raw)} does not match future covariate channels {n_future_cols}"
            )
        mapped: list[int] = []
        for idx in raw:
            if idx < 0:
                mapped.append(-1)
            elif orig_to_aligned is not None and idx < len(orig_to_aligned):
                mapped.append(orig_to_aligned[idx])
            elif idx < n_past_cols:
                mapped.append(idx)
            else:
                mapped.append(-1)
        return np.asarray(mapped, dtype=np.int32)
    if future_columns and aligned_names:
        if len(future_columns) != n_future_cols:
            raise ValueError(
                f"future_columns length {len(future_columns)} does not match future covariate channels {n_future_cols}"
            )
        pairings_raw = (spec or {}).get("future_pairings") if isinstance(spec, Mapping) else None
        pairings = {str(k): str(v) for k, v in pairings_raw.items()} if isinstance(pairings_raw, Mapping) else {}
        name_to_idx = {name: i for i, name in enumerate(aligned_names)}
        return np.asarray(
            [name_to_idx.get(pairings.get(str(fc), str(fc)), -1) for fc in future_columns],
            dtype=np.int32,
        )
    return np.full(n_future_cols, -1, dtype=np.int32)


def _live_future_channel_indices(
    fit_aligned: np.ndarray,
    col_map: np.ndarray,
    *,
    min_coverage: float = 0.20,
) -> list[int]:
    """Filter paired future channels using strictly fit-only coverage (>= ``min_coverage``) and variance."""

    n_fit_rows = fit_aligned.shape[0]
    n_past_cols = fit_aligned.shape[1] if fit_aligned.ndim == 2 else 1
    keep: list[int] = []
    for ci in range(col_map.size):
        p_idx = int(col_map[ci])
        if n_fit_rows > 0 and 0 <= p_idx < n_past_cols:
            col_fit = fit_aligned[:, p_idx]
            fin = col_fit[np.isfinite(col_fit)]
            cov = float(fin.size) / float(n_fit_rows)
            std = float(np.std(fin)) if fin.size > 0 else 0.0
            if cov < min_coverage or not math.isfinite(std) or std <= 1e-8:
                continue
        keep.append(ci)
    return keep


def _align_target_columns(
    values: np.ndarray,
    columns: Sequence[str] | None,
    spec: Mapping[str, Any],
) -> np.ndarray:
    """Ensure ``spec['targets']`` occupy leading columns ``0..n_targets-1`` when ``columns`` is provided."""

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or not columns:
        return arr
    targets = [str(t) for t in (spec.get("targets") or [])]
    if not targets:
        return arr
    col_list = [str(c) for c in columns]
    if len(col_list) != arr.shape[1]:
        return arr
    col_idx = {c: i for i, c in enumerate(col_list)}
    if not all(t in col_idx for t in targets):
        return arr
    target_indices = [col_idx[t] for t in targets]
    if target_indices == list(range(len(targets))):
        return arr
    target_set = set(target_indices)
    order = target_indices + [i for i in range(len(col_list)) if i not in target_set]
    return np.ascontiguousarray(arr[:, order], dtype=np.float64)


def _json_safe_forecasts(fc: Mapping[str, Sequence[float]]) -> dict[str, list[float | None]]:
    out: dict[str, list[float | None]] = {}
    for k, vals in fc.items():
        out[str(k)] = [float(v) if (v is not None and math.isfinite(float(v))) else None for v in vals]
    return out


def _fit_tsfm_stats(fit_values: np.ndarray, n_targets: int) -> dict[str, np.ndarray]:
    """Compute strictly fit-only per-column medians, Winsor bounds, and live-exog mask."""

    arr = np.asarray(fit_values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_rows, n_cols = arr.shape
    fit_medians = np.zeros(n_cols, dtype=np.float64)
    fit_lo = np.full(n_cols, -np.inf, dtype=np.float64)
    fit_hi = np.full(n_cols, np.inf, dtype=np.float64)
    live_mask = np.ones(n_cols, dtype=np.int8)
    for ci in range(n_cols):
        col = arr[:, ci]
        fin = col[np.isfinite(col)]
        if fin.size == 0:
            fit_medians[ci] = 0.0
            if ci >= n_targets:
                live_mask[ci] = 0
            continue
        fit_medians[ci] = float(np.median(fin))
        if fin.size >= 20:
            lo, hi = np.quantile(fin, [0.005, 0.995])
            if math.isfinite(float(lo)) and math.isfinite(float(hi)) and float(hi) > float(lo):
                fit_lo[ci] = float(lo)
                fit_hi[ci] = float(hi)
        if ci >= n_targets:
            cov = float(fin.size) / float(max(1, n_rows))
            std = float(np.std(fin))
            if cov < 0.05 or not math.isfinite(std) or std <= 1e-8:
                live_mask[ci] = 0
    return {
        "fit_medians": fit_medians,
        "fit_lo": fit_lo,
        "fit_hi": fit_hi,
        "live_exog_mask": live_mask,
    }


def _safe_abs_corr(a: np.ndarray, b: np.ndarray, min_overlap: int = 8) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(np.count_nonzero(mask)) < min_overlap:
        return 0.0
    xa = a[mask]
    xb = b[mask]
    sa = float(np.std(xa))
    sb = float(np.std(xb))
    if not math.isfinite(sa) or not math.isfinite(sb) or sa <= 1e-12 or sb <= 1e-12:
        return 0.0
    c = float(np.mean((xa - np.mean(xa)) * (xb - np.mean(xb))) / (sa * sb))
    return abs(c) if math.isfinite(c) else 0.0


def _select_tsfm_covariates(
    fit_values: np.ndarray,
    n_targets: int,
    live_mask: np.ndarray,
    *,
    max_covariates: int,
    columns: Sequence[str] | None = None,
    spec: Mapping[str, Any] | None = None,
) -> np.ndarray | None:
    """Strictly fit-only Top-K physical covariate selector per target (zero leakage from stage rows).

    Ranks live covariates by causal relevance ``max(|corr(x_t, y_t)|, |corr(x_t, y_{t+1})|) * sqrt(coverage)``
    plus a mild domain-agnostic column-role bonus, and greedily deduplicates near-collinear columns
    (``|corr| > 0.985``) before selecting up to ``max_covariates`` indices per target.
    """

    k = int(max_covariates)
    if k <= 0:
        return None
    arr = np.asarray(fit_values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_rows, n_cols = arr.shape
    if n_cols <= 1:
        return None

    role_by_col: dict[str, str] = {}
    if isinstance(spec, Mapping):
        for item in spec.get("columns") or ():
            if isinstance(item, Mapping) and item.get("name"):
                role_by_col[str(item["name"])] = str(item.get("role") or "").strip().lower()
    aligned_names: list[str] = []
    if columns:
        col_list = [str(c) for c in columns]
        targets = [str(t) for t in ((spec or {}).get("targets") or ())]
        if len(col_list) == n_cols:
            if targets and all(t in col_list for t in targets):
                rest = [c for c in col_list if c not in targets]
                aligned_names = [*targets, *rest]
            else:
                aligned_names = col_list

    preferred_roles = frozenset({"target", "state", "driver", "control", "weather", "exogenous", "input", "forcing"})
    min_ov = max(8, min(24, int(0.08 * n_rows)))
    selected = np.full((max(1, int(n_targets)), k), -1, dtype=np.int32)

    for ti in range(max(1, int(n_targets))):
        if ti >= n_cols:
            continue
        cands = [ci for ci in range(n_cols) if ci != ti and ci < live_mask.size and int(live_mask[ci]) == 1]
        if not cands:
            continue
        if len(cands) <= k:
            selected[ti, : len(cands)] = np.asarray(cands, dtype=np.int32)
            continue

        y_col = arr[:, ti]
        scored: list[tuple[float, int]] = []
        for ci in cands:
            x_col = arr[:, ci]
            fin_x = x_col[np.isfinite(x_col)]
            cov = float(fin_x.size) / float(max(1, n_rows))
            if cov < 0.05 or fin_x.size < min_ov:
                continue
            std_x = float(np.std(fin_x))
            if not math.isfinite(std_x) or std_x <= 1e-8:
                continue
            r0 = _safe_abs_corr(x_col, y_col, min_overlap=min_ov)
            r1 = _safe_abs_corr(x_col[:-1], y_col[1:], min_overlap=min_ov) if n_rows > min_ov + 1 else 0.0
            role = role_by_col.get(aligned_names[ci], "") if ci < len(aligned_names) else ""
            role_bonus = 0.02 if (ci < n_targets or role in preferred_roles) else 0.0
            score = max(r0, r1) * math.sqrt(max(0.0, cov)) + role_bonus
            scored.append((score, ci))
        if not scored:
            continue
        scored.sort(key=lambda pair: (-pair[0], pair[1]))

        chosen: list[int] = []
        deferred: list[int] = []
        for _sc, ci in scored:
            if len(chosen) >= k:
                break
            col_c = arr[:, ci]
            collinear = any(_safe_abs_corr(col_c, arr[:, prev], min_overlap=min_ov) > 0.985 for prev in chosen)
            if collinear:
                deferred.append(ci)
            else:
                chosen.append(ci)
        for ci in deferred:
            if len(chosen) >= k:
                break
            chosen.append(ci)
        selected[ti, : len(chosen)] = np.asarray(chosen, dtype=np.int32)
    return selected


def _build_dense_causal_windows(
    fit_values: np.ndarray,
    stage_values: np.ndarray,
    context_length: int,
) -> np.ndarray:
    """Build strictly causal ``<= position`` lookback windows for ALL ``0..len(stage_values)-1`` rows.

    Intentionally NEVER reads or accepts ``stream.ask``: every dense stage position receives an
    identical causal window ending at that position.
    """

    fit_arr = np.asarray(fit_values, dtype=np.float64)
    stg_arr = np.asarray(stage_values, dtype=np.float64)
    n_fit = fit_arr.shape[0]
    n_stage = stg_arr.shape[0]
    n_cols = stg_arr.shape[1] if stg_arr.ndim == 2 else fit_arr.shape[1]
    full = np.vstack([fit_arr, stg_arr]) if n_fit > 0 else stg_arr
    lb = max(2, min(int(context_length), max(2, full.shape[0])))

    windows = np.full((n_stage, lb, n_cols), np.nan, dtype=np.float64)
    for pos in range(n_stage):
        end_idx = n_fit + pos + 1
        start_idx = max(0, end_idx - lb)
        chunk = full[start_idx:end_idx]
        windows[pos, lb - chunk.shape[0] :, :] = chunk
    return windows


def _build_sparse_causal_windows(
    fit_values: np.ndarray,
    stage_values: np.ndarray,
    positions: Sequence[int] | np.ndarray,
    context_length: int,
) -> np.ndarray:
    """Build strictly causal ``<= pos`` lookback windows ONLY for explicit probe ``positions``."""

    fit_arr = np.asarray(fit_values, dtype=np.float64)
    stg_arr = np.asarray(stage_values, dtype=np.float64)
    pos_arr = np.asarray(positions, dtype=np.int64).reshape(-1)
    n_fit = fit_arr.shape[0]
    n_cols = stg_arr.shape[1] if stg_arr.ndim == 2 else fit_arr.shape[1]
    full = np.vstack([fit_arr, stg_arr]) if n_fit > 0 else stg_arr
    lb = max(2, min(int(context_length), max(2, full.shape[0])))

    windows = np.full((pos_arr.size, lb, n_cols), np.nan, dtype=np.float64)
    for out_i, pos in enumerate(pos_arr):
        end_idx = n_fit + int(pos) + 1
        start_idx = max(0, end_idx - lb)
        chunk = full[start_idx:end_idx]
        windows[out_i, lb - chunk.shape[0] :, :] = chunk
    return windows


class _ResidentWorker:
    """Manages one persistent ``worker_main.py`` subprocess with JSON-line control + ``.npz`` IPC."""

    def __init__(
        self,
        python_exe: Path,
        device: str,
        ipc_root: Path,
        *,
        on_reset: Callable[[], None] | None = None,
    ) -> None:
        self.python_exe = Path(python_exe)
        self.device = device
        self.ipc_root = ipc_root
        self._on_reset = on_reset
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_lock = threading.Lock()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=128)
        self._stderr_thread: threading.Thread | None = None
        self._worker_script = Path(__file__).resolve().with_name("worker_main.py")

    def _drain_stderr(self, stream: Any) -> None:
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if line:
                    with self._stderr_lock:
                        self._stderr_tail.append(line[:500])
        except Exception:
            return
        finally:
            with contextlib.suppress(OSError):
                stream.close()

    def _recent_stderr(self, max_chars: int = 800) -> str:
        with self._stderr_lock:
            text = "\n".join(self._stderr_tail)
        return text[-max_chars:] if text else ""

    def _read_line_bounded(
        self,
        stream: Any,
        *,
        timeout: float,
        cancel: threading.Event | None = None,
    ) -> tuple[bool, bytes | Exception | None]:
        """Read one line from ``stream`` polling ``cancel`` and ``timeout``; returns ``(completed, value)``."""

        reply_box: list[bytes | Exception] = []

        def _reader(src: Any, box: list[bytes | Exception]) -> None:
            try:
                box.append(src.readline())
            except Exception as exc:
                box.append(exc)

        t = threading.Thread(target=_reader, args=(stream, reply_box), daemon=True)
        t.start()
        eff_timeout = max(0.5, float(timeout))
        deadline = time.monotonic() + eff_timeout
        while t.is_alive():
            if cancel is not None and cancel.is_set():
                self._kill_locked(force=True)
                raise RuntimeError("model broker call cancelled")
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            t.join(timeout=min(0.2, rem))
        if t.is_alive():
            return False, None
        return True, (reply_box[0] if reply_box else b"")

    def _start_locked(
        self,
        *,
        timeout: float = 30.0,
        cancel: threading.Event | None = None,
    ) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                return
            self._kill_locked()
        self.ipc_root.mkdir(parents=True, exist_ok=True)
        with self._stderr_lock:
            self._stderr_tail.clear()
        env = dict(os.environ)
        env.setdefault("PYTHONUNBUFFERED", "1")
        self._proc = subprocess.Popen(
            [str(self.python_exe), str(self._worker_script), "--device", self.device],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        assert self._proc.stdout is not None
        if self._proc.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(self._proc.stderr,),
                daemon=True,
                name="ecogym-model-worker-stderr",
            )
            self._stderr_thread.start()
        start_timeout = min(max(1.0, float(timeout)), 60.0)
        done, ready_line = self._read_line_bounded(
            self._proc.stdout,
            timeout=start_timeout,
            cancel=cancel,
        )
        if not done:
            err = self._recent_stderr(500)
            self._kill_locked(force=True)
            suffix = f": {err}" if err else ""
            raise TimeoutError(
                f"model worker startup timed out after {start_timeout:.1f}s ({self.python_exe}){suffix}"
            )
        if not ready_line or isinstance(ready_line, Exception):
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=0.5)
            err = self._recent_stderr(500)
            self._kill_locked()
            raise RuntimeError(f"model worker failed to start ({self.python_exe}): {err}")
        parsed = json.loads(ready_line.decode("utf-8"))
        if parsed.get("op") != "ready":
            self._kill_locked()
            raise RuntimeError(f"unexpected worker handshake: {parsed!r}")

    def _kill_locked(self, *, force: bool = False) -> None:
        proc = self._proc
        self._proc = None
        stderr_thread = self._stderr_thread
        self._stderr_thread = None
        if proc is None:
            return
        try:
            if not force and proc.poll() is None and proc.stdin is not None:
                with contextlib.suppress(OSError):
                    proc.stdin.write((json.dumps({"id": "shutdown", "op": "shutdown"}) + "\n").encode("utf-8"))
                    proc.stdin.flush()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=3.0)
            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=3.0)
        finally:
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None:
                    with contextlib.suppress(OSError):
                        pipe.close()
            if stderr_thread is not None:
                stderr_thread.join(timeout=0.2)
            elif proc.stderr is not None:
                with contextlib.suppress(OSError):
                    proc.stderr.close()
            if self._on_reset is not None:
                with contextlib.suppress(Exception):
                    self._on_reset()

    def is_alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    def try_call_nonblocking(
        self,
        payload: Mapping[str, Any],
        *,
        timeout: float = 5.0,
    ) -> dict[str, Any] | None:
        """Execute ``payload`` only if the worker lock is immediately free and the worker is alive."""

        if not self._lock.acquire(blocking=False):
            return None
        try:
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None or proc.stdout is None:
                return {"closed": 0}
            req_id = uuid.uuid4().hex[:12]
            envelope = {"id": req_id, **payload}
            try:
                proc.stdin.write((json.dumps(envelope, allow_nan=False) + "\n").encode("utf-8"))
                proc.stdin.flush()
                done, raw = self._read_line_bounded(proc.stdout, timeout=max(1.0, float(timeout)))
                if not done:
                    self._kill_locked(force=True)
                    return {"closed": 0}
                if not raw or isinstance(raw, Exception):
                    self._kill_locked()
                    return {"closed": 0}
                resp = json.loads(raw.decode("utf-8"))
                if not resp.get("ok"):
                    return {"closed": 0}
                return dict(resp.get("result") or {})
            except (BrokenPipeError, OSError, ValueError):
                self._kill_locked()
                return {"closed": 0}
        finally:
            self._lock.release()

    def call(
        self,
        payload: Mapping[str, Any],
        *,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        eff_timeout = max(1.0, float(timeout))
        deadline = time.monotonic() + eff_timeout
        acquired = False
        while not acquired:
            if cancel is not None and cancel.is_set():
                raise RuntimeError("model broker call cancelled")
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError(
                    f"model worker op {payload.get('op')!r} timed out waiting for worker lock after {eff_timeout:.1f}s"
                )
            acquired = self._lock.acquire(timeout=min(0.2, rem))
        try:
            for attempt in range(2):
                if cancel is not None and cancel.is_set():
                    raise RuntimeError("model broker call cancelled")
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(f"model worker op {payload.get('op')!r} timed out after {eff_timeout:.1f}s")
                step_timeout = max(0.5, rem)
                self._start_locked(timeout=step_timeout, cancel=cancel)
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                req_id = uuid.uuid4().hex[:12]
                envelope = {"id": req_id, **payload}
                try:
                    self._proc.stdin.write((json.dumps(envelope, allow_nan=False) + "\n").encode("utf-8"))
                    self._proc.stdin.flush()
                    read_rem = deadline - time.monotonic()
                    if read_rem <= 0.0:
                        self._kill_locked(force=True)
                        raise TimeoutError(f"model worker op {payload.get('op')!r} timed out after {eff_timeout:.1f}s")
                    done, raw = self._read_line_bounded(
                        self._proc.stdout,
                        timeout=max(0.5, read_rem),
                        cancel=cancel,
                    )
                    if not done:
                        self._kill_locked(force=True)
                        raise TimeoutError(f"model worker op {payload.get('op')!r} timed out after {eff_timeout:.1f}s")
                    if not raw or isinstance(raw, Exception):
                        stderr_tail = self._recent_stderr(500)
                        self._kill_locked()
                        if attempt == 0 and payload.get("op") not in (
                            "predict_tabular",
                            "predict_tabular_batch",
                            "predict_sequence",
                        ):
                            continue
                        suffix = f": {stderr_tail}" if stderr_tail else ""
                        raise RuntimeError(f"model worker crashed during op {payload.get('op')!r}{suffix}")
                    resp = json.loads(raw.decode("utf-8"))
                    if not resp.get("ok"):
                        raise RuntimeError(str(resp.get("error") or "model worker returned error"))
                    return dict(resp.get("result") or {})
                except (BrokenPipeError, OSError):
                    self._kill_locked()
                    if attempt == 0 and payload.get("op") not in (
                        "predict_tabular",
                        "predict_tabular_batch",
                        "predict_sequence",
                    ):
                        continue
                    raise
            raise RuntimeError("model worker failed after restart")
        finally:
            self._lock.release()

    def stop(self) -> None:
        with self._lock:
            self._kill_locked()


class _HttpSession:
    __slots__ = ("cancel", "context", "session_id")

    def __init__(self, context: ModelToolsContext | None, cancel: threading.Event | None, session_id: str) -> None:
        self.context = context
        self.cancel = cancel
        self.session_id = session_id


class ModelBroker:
    """Trusted host-side orchestrator for pretrained model tools, causal trainers, and artifacts."""

    def __init__(
        self,
        *,
        device: str = "auto",
        cache: ModelCache | None = None,
        artifacts: ArtifactStore | None = None,
        python_executable: Path | str | None = None,
        worker_timeout: float = 300.0,
    ) -> None:
        self.device = str(device or "auto").strip().lower()
        self.cache = cache if cache is not None else ModelCache()
        self.artifacts = artifacts if artifacts is not None else ArtifactStore()
        self.worker_timeout = float(worker_timeout)
        self._explicit_python = Path(python_executable).expanduser() if python_executable is not None else None
        self._ipc_parent = Path(tempfile.gettempdir()).resolve()
        self._ipc_root = Path(tempfile.mkdtemp(prefix="ecogym-broker-ipc-", dir=self._ipc_parent))
        self._worker_lock = threading.Lock()
        self._worker: _ResidentWorker | None = None
        self._gpu_worker: _ResidentWorker | None = None
        self._handles_lock = threading.Lock()
        self._session_handles: dict[str, dict[str, dict[str, Any]]] = {}
        self._pending_close_sessions: dict[str, set[str]] = {"cpu": set(), "gpu": set()}

        self._warmup_lock = threading.Lock()
        self._stage_warmup_lru: collections.OrderedDict[tuple[str, str], np.ndarray] = collections.OrderedDict()
        # lru_key -> (expires_at, error_msg, failed_timeout_or_None_for_non_timeout)
        self._warmup_failures: dict[tuple[str, str], tuple[float, str, float | None]] = {}
        self._warmup_inflight_lock = threading.Lock()
        self._warmup_inflight: dict[tuple[str, str], list[Any]] = {}

        self._artifact_pred_lock = threading.Lock()
        self._artifact_pred_lru: collections.OrderedDict[
            str, tuple[dict[str, np.ndarray], dict[str, Any]]
        ] = collections.OrderedDict()
        self._handle_pred_lock = threading.Lock()
        self._handle_pred_lru: collections.OrderedDict[
            str, tuple[dict[str, np.ndarray], dict[str, Any]]
        ] = collections.OrderedDict()

        self._http_lock = threading.Lock()
        self._http_server: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._http_port: int | None = None
        self._http_sessions: dict[str, _HttpSession] = {}
        self._default_http_token: str | None = None
        self._closed = False

    def _resolve_worker_python(self) -> Path:
        if self._explicit_python is not None:
            return self._explicit_python
        resolved = resolve_model_python()
        if resolved is not None:
            return resolved
        return Path(sys.executable)

    def _clear_lane_session_handles(self, lane: str) -> None:
        with self._handles_lock:
            for sid in list(self._session_handles):
                handles = self._session_handles[sid]
                for hid in list(handles):
                    if handles[hid].get("lane", "cpu") == lane:
                        handles.pop(hid, None)
                if not handles:
                    self._session_handles.pop(sid, None)
            self._pending_close_sessions.get(lane, set()).clear()

    def _remember_handle(self, session_id: str, handle: str, record: dict[str, Any]) -> None:
        sid = str(session_id)
        lane = str(record.get("lane") or "cpu")
        with self._handles_lock:
            self._pending_close_sessions.setdefault(lane, set()).discard(sid)
            self._session_handles.setdefault(sid, {})[str(handle)] = {**record, "lane": lane}

    def _get_handle_record(self, session_id: str, handle: str, *, kind: str) -> dict[str, Any] | None:
        with self._handles_lock:
            rec = self._session_handles.get(str(session_id), {}).get(str(handle))
            if rec is None or rec.get("kind") != kind:
                return None
            return dict(rec)

    @staticmethod
    def _validate_model_interface(model_id: str, op: str) -> None:
        spec = ALL_MODEL_TOOLS.get(model_id)
        if spec is None:
            raise ValueError(f"unknown model_id {model_id!r} for {op}")
        if not spec.supported:
            raise ValueError(spec.unsupported_reason or f"model {model_id!r} is experimental and not supported")
        if op == "forecast_tsfm" and spec.interface != "tsfm":
            raise ValueError(f"model {model_id!r} (interface={spec.interface!r}) cannot be used with forecast_tsfm")
        if op == "fit_tabular" and spec.interface != "tabular":
            raise ValueError(f"model {model_id!r} (interface={spec.interface!r}) cannot be used with fit_tabular")
        if op == "fit_sequence" and spec.interface != "sequence" and model_id != "builtin_ridge_mlp":
            raise ValueError(f"model {model_id!r} (interface={spec.interface!r}) cannot be used with fit_sequence")

    @staticmethod
    def _artifact_policy(
        context: ModelToolsContext | None,
    ) -> tuple[bool, Sequence[str] | None, Sequence[str] | None]:
        if context is None:
            return True, None, None
        allowed = getattr(context, "allowed_train_tasks", ()) or ()
        forbidden = getattr(context, "forbidden_tasks", ()) or ()
        return True, (allowed if allowed else None), (forbidden if forbidden else None)

    def _list_compliant_artifacts(
        self,
        art_store: ArtifactStore,
        context: ModelToolsContext | None,
    ) -> list[dict[str, Any]]:
        req_prefix, allowed_tasks, forbidden_tasks = self._artifact_policy(context)
        out: list[dict[str, Any]] = []
        for item in art_store.list():
            dig = str(item.get("digest") or "")
            if not dig:
                continue
            try:
                art_store.verify(
                    dig,
                    allowed_tasks=allowed_tasks,
                    forbidden_tasks=forbidden_tasks,
                    require_prefix_stage=req_prefix,
                )
            except ArtifactError:
                continue
            out.append({
                "digest": item["digest"],
                "name": item["name"],
                "kind": item["kind"],
                "trainer": item["trainer"],
            })
        return out

    def _get_worker(self, lane: str = "cpu") -> _ResidentWorker:
        target_py = self._resolve_worker_python()
        eff_lane = "gpu" if lane == "gpu" else "cpu"
        attr = "_gpu_worker" if eff_lane == "gpu" else "_worker"
        worker_dev = self.device if eff_lane == "gpu" else "cpu"
        with self._worker_lock:
            if self._closed:
                raise RuntimeError("ModelBroker is shut down")
            cur: _ResidentWorker | None = getattr(self, attr)
            if cur is not None and cur.python_exe != target_py:
                setattr(self, attr, None)
                cur.stop()
                cur = None
            if cur is None:
                cur = _ResidentWorker(
                    target_py,
                    worker_dev,
                    self._ipc_root,
                    on_reset=lambda _l=eff_lane: self._clear_lane_session_handles(_l),
                )
                setattr(self, attr, cur)
            return cur

    def _flush_pending_closes(
        self,
        *,
        lane: str | None = None,
        blocking: bool = False,
        timeout: float = 10.0,
        cancel: threading.Event | None = None,
    ) -> int:
        lanes = [lane] if lane in ("cpu", "gpu") else ["cpu", "gpu"]
        total_closed = 0
        eff_close_timeout = max(0.5, min(10.0, float(timeout)))
        for ln in lanes:
            with self._handles_lock:
                pending = self._pending_close_sessions.setdefault(ln, set())
                if not pending:
                    continue
                sids = sorted(pending)
                pending.clear()
            with self._worker_lock:
                worker = self._gpu_worker if ln == "gpu" else self._worker
            if worker is None or not worker.is_alive():
                continue
            if blocking:
                try:
                    res = worker.call(
                        {"op": "close_session", "session_ids": sids},
                        timeout=eff_close_timeout,
                        cancel=cancel,
                    )
                    total_closed += int(res.get("closed", 0))
                except Exception:
                    with self._handles_lock:
                        for sid in sids:
                            sess_h = self._session_handles.get(sid) or {}
                            if not any(h.get("lane", "cpu") == ln for h in sess_h.values()):
                                self._pending_close_sessions.setdefault(ln, set()).add(sid)
                continue
            res = worker.try_call_nonblocking(
                {"op": "close_session", "session_ids": sids},
                timeout=min(5.0, eff_close_timeout),
            )
            if res is None:
                with self._handles_lock:
                    for sid in sids:
                        sess_h = self._session_handles.get(sid) or {}
                        if not any(h.get("lane", "cpu") == ln for h in sess_h.values()):
                            self._pending_close_sessions.setdefault(ln, set()).add(sid)
                continue
            total_closed += int(res.get("closed", 0))
        return total_closed

    def _worker_call_with_arrays(
        self,
        op: str,
        meta: Mapping[str, Any],
        in_arrays: Mapping[str, np.ndarray] | None = None,
        *,
        expect_out_arrays: bool = True,
        device: str | None = None,
        lane: str | None = None,
        timeout: float | None = None,
        cancel: threading.Event | None = None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        eff_lane = lane if lane in ("cpu", "gpu") else _classify_worker_lane(op, meta)
        eff_timeout = max(1.0, float(timeout if timeout is not None else self.worker_timeout))
        call_deadline = time.monotonic() + eff_timeout
        call_id = uuid.uuid4().hex[:14]
        req_path = self._ipc_root / f"{call_id}_req.npz"
        resp_path = self._ipc_root / f"{call_id}_resp.npz"
        try:
            payload = dict(meta)
            payload["op"] = op
            payload["device"] = (
                "cpu" if eff_lane == "cpu" else str(device or payload.get("device") or self.device).strip().lower()
            )
            if in_arrays is not None:
                _save_npz_safe(req_path, in_arrays)
                payload["req_ipc"] = str(req_path)
            if expect_out_arrays:
                payload["resp_ipc"] = str(resp_path)

            slot_cm = _gpu_slot(cancel=cancel) if eff_lane == "gpu" else _cpu_model_slot(cancel=cancel)
            with slot_cm:
                if cancel is None or not cancel.is_set():
                    flush_rem = call_deadline - time.monotonic()
                    with contextlib.suppress(Exception):
                        if flush_rem >= 1.5:
                            self._flush_pending_closes(
                                lane=eff_lane,
                                blocking=True,
                                timeout=min(10.0, flush_rem * 0.5),
                                cancel=cancel,
                            )
                        else:
                            self._flush_pending_closes(lane=eff_lane, blocking=False, cancel=cancel)
                rem = call_deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(f"model worker op {op!r} timed out after {eff_timeout:.1f}s")
                result = self._get_worker(lane=eff_lane).call(
                    payload,
                    timeout=rem,
                    cancel=cancel,
                )

            out_arrays: dict[str, np.ndarray] = {}
            if expect_out_arrays and resp_path.is_file():
                out_arrays = _load_npz_safe(resp_path)
            return result, out_arrays
        finally:
            for p in (req_path, resp_path):
                if p.exists():
                    with contextlib.suppress(OSError):
                        p.unlink()

    @property
    def http_port(self) -> int | None:
        return self._http_port

    @property
    def http_url(self) -> str | None:
        return f"http://127.0.0.1:{self._http_port}" if self._http_port is not None else None

    @property
    def http_token(self) -> str | None:
        return self._default_http_token

    def stop_worker(self) -> None:
        with self._worker_lock:
            workers = [w for w in (self._worker, self._gpu_worker) if w is not None]
            self._worker = None
            self._gpu_worker = None
        for worker in workers:
            worker.stop()

    def close_session(self, session_id: str) -> int:
        sid = str(session_id)
        with self._handles_lock:
            removed = self._session_handles.pop(sid, None)
            if not removed:
                return 0
            lanes = {str(rec.get("lane") or "cpu") for rec in removed.values()}
            for ln in lanes:
                self._pending_close_sessions.setdefault(ln, set()).add(sid)
        return self._flush_pending_closes(blocking=False)

    def close(self) -> None:
        self._closed = True
        with self._http_lock:
            self._http_sessions.clear()
            self._default_http_token = None
            server = self._http_server
            self._http_server = None
            self._http_port = None
        if server is not None:
            with contextlib.suppress(Exception):
                server.shutdown()
            with contextlib.suppress(Exception):
                server.server_close()
        self.stop_worker()
        with self._warmup_lock:
            self._stage_warmup_lru.clear()
            self._warmup_failures.clear()
        with self._artifact_pred_lock:
            self._artifact_pred_lru.clear()
        with self._handle_pred_lock:
            self._handle_pred_lru.clear()
        with contextlib.suppress(ArtifactError):
            _safe_rmtree_child(self._ipc_root, self._ipc_parent)

    @staticmethod
    def _prepare_tsfm_params(
        model_id: str, context_length: int, params: Mapping[str, Any] | None
    ) -> tuple[dict[str, Any], bool, int]:
        eff_params = dict(params or {})
        eff_params["context_length"] = int(context_length)
        uses_cov = model_id in ("chronos3_cov", "chronos2_cov", "tirex2")
        if not uses_cov:
            return eff_params, False, 0
        raw_mc = eff_params.get("max_covariates")
        eff_max_cov = DEFAULT_MAX_TSFM_COVARIATES if raw_mc is None else int(raw_mc)
        if eff_max_cov < 0:
            raise ValueError(f"max_covariates must be >= 0, got {eff_max_cov}")
        eff_params["max_covariates"] = eff_max_cov
        return eff_params, True, eff_max_cov

    def forecast_tsfm(
        self,
        model_id: str,
        history: np.ndarray,
        spec: Mapping[str, Any],
        *,
        covariates: np.ndarray | None = None,
        future_covariates: np.ndarray | None = None,
        future_to_past_col_map: Sequence[int] | None = None,
        context_length: int = 512,
        params: Mapping[str, Any] | None = None,
        cache_meta: Mapping[str, Any] | None = None,
        device: str | None = None,
        cache: ModelCache | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
    ) -> tuple[dict[str, list[float]], bool]:
        eff_cache = cache if cache is not None else self.cache
        eff_device = str(device or self.device).strip().lower()
        self._validate_model_interface(str(model_id), "forecast_tsfm")
        hist = np.asarray(history, dtype=np.float64)
        if hist.ndim == 1:
            hist = hist[:, None]
        if hist.shape[0] > context_length:
            hist = hist[-int(context_length) :]
        eff_params, _, _ = self._prepare_tsfm_params(model_id, context_length, params)

        in_arrays: dict[str, np.ndarray] = {"history": hist}
        if covariates is not None:
            cov_arr = np.asarray(covariates, dtype=np.float64)
            if cov_arr.ndim == 1:
                cov_arr = cov_arr[:, None]
            if cov_arr.ndim == 2 and cov_arr.shape[0] > hist.shape[0]:
                cov_arr = cov_arr[-hist.shape[0] :]
            elif cov_arr.ndim == 3 and cov_arr.shape[1] > hist.shape[0]:
                cov_arr = cov_arr[:, -hist.shape[0] :, :]
            in_arrays["covariates"] = cov_arr
        if future_covariates is not None:
            fcov_arr = np.asarray(future_covariates, dtype=np.float64)
            if fcov_arr.ndim == 1:
                fcov_arr = fcov_arr[:, None]
            in_arrays["future_covariates"] = fcov_arr
            if future_to_past_col_map is not None:
                in_arrays["future_to_past_col_map"] = np.asarray(
                    future_to_past_col_map, dtype=np.int32
                ).reshape(-1)

        key_meta = {
            "op": "forecast_tsfm",
            "model_id": model_id,
            "device": eff_device,
            "targets": list(spec.get("targets") or []),
            "horizons": [int(h) for h in (spec.get("horizons") or [1])],
            "params": eff_params,
            **(dict(cache_meta or {})),
        }
        cache_key = eff_cache.make_key("infer", key_meta, in_arrays)
        cached = eff_cache.get("infer", cache_key)
        if cached is not None:
            arrays, _meta = cached
            return _forecasts_matrix_to_dict(arrays["forecasts"], spec), True

        _res, out_arrays = self._worker_call_with_arrays(
            "forecast_tsfm",
            {"model_id": model_id, "spec": dict(spec), "params": eff_params},
            in_arrays,
            expect_out_arrays=True,
            device=eff_device,
            timeout=timeout,
            cancel=cancel,
        )
        fc_mat = out_arrays["forecasts"]
        eff_cache.put("infer", cache_key, {"forecasts": fc_mat}, meta=key_meta)
        return _forecasts_matrix_to_dict(fc_mat, spec), False

    def warmup_stage_tsfm(
        self,
        model_id: str,
        *,
        stage: str,
        columns: Sequence[str],
        fit_time: np.ndarray,
        fit_values: np.ndarray,
        stage_time: np.ndarray,
        stage_values: np.ndarray,
        step: str,
        spec: Mapping[str, Any],
        stage_future: np.ndarray | None = None,
        future_columns: Sequence[str] = (),
        future_to_past_col_map: Sequence[int] | None = None,
        context_length: int = 512,
        params: Mapping[str, Any] | None = None,
        device: str | None = None,
        cache: ModelCache | None = None,
        timeout: float = 600.0,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Dense causal warmup over ALL ``0..len(stage_time)-1`` rows (never filtering by ``stream.ask``)."""

        eff_cache = cache if cache is not None else self.cache
        eff_device = str(device or self.device).strip().lower()
        self._validate_model_interface(str(model_id), "forecast_tsfm")
        fit_aligned = _align_target_columns(fit_values, columns, spec)
        stage_aligned = _align_target_columns(stage_values, columns, spec)
        eff_params, uses_cov, eff_max_cov = self._prepare_tsfm_params(model_id, context_length, params)

        stage_fut_arr: np.ndarray | None = None
        col_map_arr: np.ndarray | None = None
        if stage_future is not None:
            raw_fut = np.asarray(stage_future, dtype=np.float64)
            if raw_fut.ndim == 2:
                raw_fut = raw_fut[:, :, None]
            if raw_fut.ndim != 3 or raw_fut.shape[0] != stage_aligned.shape[0]:
                raise ValueError(
                    f"stage_future shape {raw_fut.shape} is incompatible with stage rows {stage_aligned.shape[0]}"
                )
            if raw_fut.shape[1] > 0 and raw_fut.shape[2] > 0:
                stage_fut_arr = raw_fut
                n_past_cols = stage_aligned.shape[1] if stage_aligned.ndim == 2 else 1
                col_map_arr = _resolve_future_to_past_col_map(
                    n_future_cols=stage_fut_arr.shape[2],
                    n_past_cols=n_past_cols,
                    columns=columns,
                    future_columns=future_columns,
                    future_to_past_col_map=future_to_past_col_map,
                    spec=spec,
                )

        key_meta: dict[str, Any] = {
            "op": "warmup_stage_tsfm",
            "tsfm_prep_version": 4 if stage_fut_arr is not None else 3,
            "model_id": model_id,
            "device": eff_device,
            "stage": str(stage),
            "step": str(step),
            "columns": list(columns),
            "targets": list(spec.get("targets") or []),
            "horizons": [int(h) for h in (spec.get("horizons") or [1])],
            "params": eff_params,
        }
        key_arrays: dict[str, np.ndarray] = {
            "fit_time": np.asarray(fit_time),
            "fit_values": fit_aligned,
            "stage_time": np.asarray(stage_time),
            "stage_values": stage_aligned,
        }
        if stage_fut_arr is not None and col_map_arr is not None:
            key_meta["future_columns"] = [str(c) for c in future_columns]
            key_meta["future_to_past_col_map"] = col_map_arr.tolist()
            key_arrays["stage_future"] = stage_fut_arr
        stage_key = eff_cache.make_key("infer", key_meta, key_arrays)
        lru_key = (str(eff_cache.root.resolve()), stage_key)
        eff_timeout = max(1.0, float(timeout))
        warmup_deadline = time.monotonic() + eff_timeout

        def _check_warmup_circuit_locked() -> None:
            fail_rec = self._warmup_failures.get(lru_key)
            if fail_rec is None:
                return
            expires_at, err_msg, failed_timeout = fail_rec
            if time.monotonic() >= expires_at:
                self._warmup_failures.pop(lru_key, None)
                return
            if failed_timeout is None or eff_timeout <= failed_timeout + 1e-6:
                raise RuntimeError(f"warmup_stage_tsfm circuit breaker open (prior failure): {err_msg}")

        with self._warmup_lock:
            if lru_key in self._stage_warmup_lru:
                self._stage_warmup_lru.move_to_end(lru_key)
                return {"forecasts": self._stage_warmup_lru[lru_key], "cache_hit": True, "stage_key": stage_key}
            _check_warmup_circuit_locked()

        with self._warmup_key_lock(lru_key, cancel=cancel, deadline=warmup_deadline):
            with self._warmup_lock:
                if lru_key in self._stage_warmup_lru:
                    self._stage_warmup_lru.move_to_end(lru_key)
                    return {"forecasts": self._stage_warmup_lru[lru_key], "cache_hit": True, "stage_key": stage_key}
                _check_warmup_circuit_locked()

            cached = eff_cache.get("infer", stage_key)
            if cached is not None:
                dense = cached[0]["forecasts"]
                self._remember_stage_warmup(lru_key, dense)
                return {"forecasts": dense, "cache_hit": True, "stage_key": stage_key}

            windows = _build_dense_causal_windows(fit_aligned, stage_aligned, int(context_length))
            n_targets = len(spec.get("targets") or []) or (fit_aligned.shape[1] if fit_aligned.ndim == 2 else 1)
            fit_stats = _fit_tsfm_stats(fit_aligned, n_targets) if fit_aligned.shape[0] > 0 else {}
            if uses_cov and eff_max_cov > 0 and fit_aligned.shape[0] > 0 and "live_exog_mask" in fit_stats:
                sel_cov = _select_tsfm_covariates(
                    fit_aligned,
                    n_targets,
                    fit_stats["live_exog_mask"],
                    max_covariates=eff_max_cov,
                    columns=columns,
                    spec=spec,
                )
                if sel_cov is not None:
                    fit_stats["selected_cov_indices"] = sel_cov
            in_arrays: dict[str, np.ndarray] = {
                "batch_windows": windows,
                "origin_steps": np.asarray(stage_time, dtype=np.int64),
                **fit_stats,
            }
            if stage_fut_arr is not None and col_map_arr is not None:
                # Strictly fit-only live filter for paired future channels (>= min_coverage, default 0.20)
                # so sparse/regime-shifting columns are dropped rather than emitted as all-NaN fext_*.
                min_fut_cov = float(spec.get("min_coverage", 0.20))
                keep_ch = _live_future_channel_indices(fit_aligned, col_map_arr, min_coverage=min_fut_cov)
                if keep_ch:
                    in_arrays["future_covariates"] = np.ascontiguousarray(
                        stage_fut_arr[:, :, keep_ch], dtype=np.float64
                    )
                    in_arrays["future_to_past_col_map"] = np.asarray(
                        col_map_arr[keep_ch], dtype=np.int32
                    )
            call_rem = warmup_deadline - time.monotonic()
            if call_rem <= 0.0:
                raise TimeoutError(f"warmup_stage_tsfm timed out after {eff_timeout:.1f}s")
            try:
                res, out_arrays = self._worker_call_with_arrays(
                    "forecast_tsfm",
                    {"model_id": model_id, "spec": dict(spec), "params": eff_params},
                    in_arrays,
                    expect_out_arrays=True,
                    device=eff_device,
                    timeout=call_rem,
                    cancel=cancel,
                )
            except (TimeoutError, RuntimeError) as exc:
                is_lock_wait_timeout = (
                    isinstance(exc, TimeoutError)
                    and "waiting for" in str(exc).lower()
                    and "lock" in str(exc).lower()
                )
                if (cancel is None or not cancel.is_set()) and not is_lock_wait_timeout:
                    recorded_timeout: float | None = eff_timeout if isinstance(exc, TimeoutError) else None
                    with self._warmup_lock:
                        prev = self._warmup_failures.get(lru_key)
                        if (
                            prev is not None
                            and time.monotonic() < prev[0]
                            and prev[2] is not None
                            and recorded_timeout is not None
                        ):
                            recorded_timeout = max(prev[2], recorded_timeout)
                        self._warmup_failures[lru_key] = (
                            time.monotonic() + WARMUP_FAILURE_TTL,
                            f"{type(exc).__name__}: {exc}"[:400],
                            recorded_timeout,
                        )
                raise
            dense = out_arrays["forecasts"]
            eff_cache.put("infer", stage_key, {"forecasts": dense}, meta={**key_meta, "guard": res.get("guard")})
            with self._warmup_lock:
                self._warmup_failures.pop(lru_key, None)
            self._remember_stage_warmup(lru_key, dense)
            return {"forecasts": dense, "cache_hit": False, "stage_key": stage_key, "guard": res.get("guard")}

    def warmup_probe_tsfm(
        self,
        model_id: str,
        *,
        stage: str,
        columns: Sequence[str],
        fit_time: np.ndarray,
        fit_values: np.ndarray,
        stage_time: np.ndarray,
        stage_values: np.ndarray,
        step: str,
        spec: Mapping[str, Any],
        probe_positions: Sequence[int] | np.ndarray,
        stage_future: np.ndarray | None = None,
        future_columns: Sequence[str] = (),
        future_to_past_col_map: Sequence[int] | None = None,
        context_length: int = 512,
        params: Mapping[str, Any] | None = None,
        device: str | None = None,
        cache: ModelCache | None = None,
        timeout: float = 600.0,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Sparse causal TSFM inference ONLY on explicit non-sealed probe ``probe_positions``.

        Eliminates 683-1,101 step dense GPU warmup amplification per counterfactual perturbation while
        producing bit-identical per-origin lookback windows, fit-only stats, and covariate selection.
        Strictly prohibited on ``SEALED_STAGES``.
        """

        if str(stage) in SEALED_STAGES:
            raise PermissionError(f"warmup_probe_tsfm cannot run on sealed stage {stage!r}")
        eff_cache = cache if cache is not None else self.cache
        eff_device = str(device or self.device).strip().lower()
        self._validate_model_interface(str(model_id), "forecast_tsfm")
        fit_aligned = _align_target_columns(fit_values, columns, spec)
        stage_aligned = _align_target_columns(stage_values, columns, spec)
        n_stage = int(stage_aligned.shape[0])
        pos_arr = np.unique(np.asarray(probe_positions, dtype=np.int64).reshape(-1))
        if pos_arr.size == 0:
            n_t = len(spec.get("targets") or []) or 1
            n_h = len(spec.get("horizons") or [1])
            return {
                "forecasts": np.empty((0, n_t, n_h), dtype=np.float64),
                "positions": pos_arr,
                "cache_hit": True,
                "stage_key": "",
            }
        if int(pos_arr[0]) < 0 or int(pos_arr[-1]) >= n_stage:
            raise ValueError(f"probe_positions out of range [0, {n_stage}): {pos_arr[:4].tolist()}..{pos_arr[-1]}")
        eff_params, uses_cov, eff_max_cov = self._prepare_tsfm_params(model_id, context_length, params)

        stage_fut_arr: np.ndarray | None = None
        col_map_arr: np.ndarray | None = None
        if stage_future is not None:
            raw_fut = np.asarray(stage_future, dtype=np.float64)
            if raw_fut.ndim == 2:
                raw_fut = raw_fut[:, :, None]
            if raw_fut.ndim != 3 or raw_fut.shape[0] != n_stage:
                raise ValueError(
                    f"stage_future shape {raw_fut.shape} is incompatible with stage rows {n_stage}"
                )
            if raw_fut.shape[1] > 0 and raw_fut.shape[2] > 0:
                stage_fut_arr = raw_fut
                n_past_cols = stage_aligned.shape[1] if stage_aligned.ndim == 2 else 1
                col_map_arr = _resolve_future_to_past_col_map(
                    n_future_cols=stage_fut_arr.shape[2],
                    n_past_cols=n_past_cols,
                    columns=columns,
                    future_columns=future_columns,
                    future_to_past_col_map=future_to_past_col_map,
                    spec=spec,
                )

        # Fast-path reuse: if an identical full dense stage warmup is ALREADY cached (e.g. unperturbed
        # univariate/past-only TSFM, or unperturbed base check), slice pos_arr directly with 0 GPU work!
        dense_meta: dict[str, Any] = {
            "op": "warmup_stage_tsfm",
            "tsfm_prep_version": 4 if stage_fut_arr is not None else 3,
            "model_id": model_id,
            "device": eff_device,
            "stage": str(stage),
            "step": str(step),
            "columns": list(columns),
            "targets": list(spec.get("targets") or []),
            "horizons": [int(h) for h in (spec.get("horizons") or [1])],
            "params": eff_params,
        }
        dense_arrays: dict[str, np.ndarray] = {
            "fit_time": np.asarray(fit_time),
            "fit_values": fit_aligned,
            "stage_time": np.asarray(stage_time),
            "stage_values": stage_aligned,
        }
        if stage_fut_arr is not None and col_map_arr is not None:
            dense_meta["future_columns"] = [str(c) for c in future_columns]
            dense_meta["future_to_past_col_map"] = col_map_arr.tolist()
            dense_arrays["stage_future"] = stage_fut_arr
        dense_key = eff_cache.make_key("infer", dense_meta, dense_arrays)
        dense_lru_key = (str(eff_cache.root.resolve()), dense_key)
        with self._warmup_lock:
            cached_dense = self._stage_warmup_lru.get(dense_lru_key)
            if cached_dense is not None:
                self._stage_warmup_lru.move_to_end(dense_lru_key)
        if cached_dense is None:
            disk_dense = eff_cache.get("infer", dense_key)
            if disk_dense is not None:
                cached_dense = disk_dense[0]["forecasts"]
                self._remember_stage_warmup(dense_lru_key, cached_dense)
        if cached_dense is not None:
            return {
                "forecasts": np.ascontiguousarray(cached_dense[pos_arr]),
                "positions": pos_arr,
                "cache_hit": True,
                "stage_key": dense_key,
            }

        probe_meta: dict[str, Any] = {
            "op": "warmup_probe_tsfm",
            "tsfm_prep_version": 4 if stage_fut_arr is not None else 3,
            "model_id": model_id,
            "device": eff_device,
            "stage": str(stage),
            "step": str(step),
            "columns": list(columns),
            "targets": list(spec.get("targets") or []),
            "horizons": [int(h) for h in (spec.get("horizons") or [1])],
            "params": eff_params,
            "probe_positions": pos_arr.tolist(),
        }
        probe_arrays: dict[str, np.ndarray] = {
            "fit_time": np.asarray(fit_time),
            "fit_values": fit_aligned,
            "stage_time": np.asarray(stage_time)[pos_arr],
            "stage_values": stage_aligned,
        }
        if stage_fut_arr is not None and col_map_arr is not None:
            probe_meta["future_columns"] = [str(c) for c in future_columns]
            probe_meta["future_to_past_col_map"] = col_map_arr.tolist()
            probe_arrays["stage_future_probe"] = np.ascontiguousarray(stage_fut_arr[pos_arr])
        probe_key = eff_cache.make_key("infer", probe_meta, probe_arrays)
        lru_key = (str(eff_cache.root.resolve()), probe_key)
        eff_timeout = max(1.0, float(timeout))
        warmup_deadline = time.monotonic() + eff_timeout

        with self._warmup_lock:
            if lru_key in self._stage_warmup_lru:
                self._stage_warmup_lru.move_to_end(lru_key)
                return {
                    "forecasts": self._stage_warmup_lru[lru_key],
                    "positions": pos_arr,
                    "cache_hit": True,
                    "stage_key": probe_key,
                }

        with self._warmup_key_lock(lru_key, cancel=cancel, deadline=warmup_deadline):
            with self._warmup_lock:
                if lru_key in self._stage_warmup_lru:
                    self._stage_warmup_lru.move_to_end(lru_key)
                    return {
                        "forecasts": self._stage_warmup_lru[lru_key],
                        "positions": pos_arr,
                        "cache_hit": True,
                        "stage_key": probe_key,
                    }

            windows = _build_sparse_causal_windows(fit_aligned, stage_aligned, pos_arr, int(context_length))
            n_targets = len(spec.get("targets") or []) or (fit_aligned.shape[1] if fit_aligned.ndim == 2 else 1)
            fit_stats = _fit_tsfm_stats(fit_aligned, n_targets) if fit_aligned.shape[0] > 0 else {}
            if uses_cov and eff_max_cov > 0 and fit_aligned.shape[0] > 0 and "live_exog_mask" in fit_stats:
                sel_cov = _select_tsfm_covariates(
                    fit_aligned,
                    n_targets,
                    fit_stats["live_exog_mask"],
                    max_covariates=eff_max_cov,
                    columns=columns,
                    spec=spec,
                )
                if sel_cov is not None:
                    fit_stats["selected_cov_indices"] = sel_cov
            in_arrays: dict[str, np.ndarray] = {
                "batch_windows": windows,
                "origin_steps": np.asarray(stage_time, dtype=np.int64)[pos_arr],
                **fit_stats,
            }
            if stage_fut_arr is not None and col_map_arr is not None:
                min_fut_cov = float(spec.get("min_coverage", 0.20))
                keep_ch = _live_future_channel_indices(fit_aligned, col_map_arr, min_coverage=min_fut_cov)
                if keep_ch:
                    in_arrays["future_covariates"] = np.ascontiguousarray(
                        stage_fut_arr[pos_arr][:, :, keep_ch], dtype=np.float64
                    )
                    in_arrays["future_to_past_col_map"] = np.asarray(
                        col_map_arr[keep_ch], dtype=np.int32
                    )
            call_rem = warmup_deadline - time.monotonic()
            if call_rem <= 0.0:
                raise TimeoutError(f"warmup_probe_tsfm timed out after {eff_timeout:.1f}s")
            res, out_arrays = self._worker_call_with_arrays(
                "forecast_tsfm",
                {"model_id": model_id, "spec": dict(spec), "params": eff_params},
                in_arrays,
                expect_out_arrays=True,
                device=eff_device,
                timeout=call_rem,
                cancel=cancel,
            )
            sparse_fc = out_arrays["forecasts"]
            self._remember_stage_warmup(lru_key, sparse_fc)
            return {
                "forecasts": sparse_fc,
                "positions": pos_arr,
                "cache_hit": False,
                "stage_key": probe_key,
                "guard": res.get("guard"),
            }

    @contextlib.contextmanager
    def _warmup_key_lock(
        self,
        lru_key: tuple[str, str],
        *,
        cancel: threading.Event | None = None,
        deadline: float | None = None,
    ) -> Any:
        with self._warmup_inflight_lock:
            entry = self._warmup_inflight.get(lru_key)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._warmup_inflight[lru_key] = entry
            entry[1] += 1
            key_lock: threading.Lock = entry[0]
        acquired = False
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    raise RuntimeError("model broker call cancelled")
                wait_slice = 0.2
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise TimeoutError("warmup_stage_tsfm timed out waiting for warmup lock")
                    wait_slice = min(0.2, rem)
                if key_lock.acquire(timeout=wait_slice):
                    break
            acquired = True
            yield
        finally:
            if acquired:
                key_lock.release()
            with self._warmup_inflight_lock:
                entry[1] -= 1
                if entry[1] <= 0:
                    self._warmup_inflight.pop(lru_key, None)

    def _remember_stage_warmup(self, key: tuple[str, str], dense: np.ndarray) -> None:
        with self._warmup_lock:
            self._stage_warmup_lru[key] = dense
            self._stage_warmup_lru.move_to_end(key)
            while len(self._stage_warmup_lru) > _STAGE_LRU_MAX:
                self._stage_warmup_lru.popitem(last=False)

    def fit_tabular(
        self,
        model_id: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        session_id: str = "default",
        config: Mapping[str, Any] | None = None,
        seed: int = 0,
        device: str | None = None,
        cache: ModelCache | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
    ) -> tuple[str, bool]:
        eff_cache = cache if cache is not None else self.cache
        eff_device = str(device or self.device).strip().lower()
        self._validate_model_interface(str(model_id), "fit_tabular")
        x_arr = np.asarray(X_train, dtype=np.float64)
        y_arr = np.asarray(y_train, dtype=np.float64)
        cfg_dict = dict(config or {})
        tab_lane = _classify_worker_lane("fit_tabular", {"model_id": model_id})
        res, _ = self._worker_call_with_arrays(
            "fit_tabular",
            {
                "model_id": model_id,
                "session_id": str(session_id),
                "config": cfg_dict,
                "seed": int(seed),
            },
            {"X_train": x_arr, "y_train": y_arr},
            expect_out_arrays=False,
            device=eff_device,
            lane=tab_lane,
            timeout=timeout,
            cancel=cancel,
        )
        handle = str(res["handle"])
        fit_fp = eff_cache.make_key(
            "infer",
            {
                "op": "fit_tabular",
                "model_id": model_id,
                "device": eff_device,
                "config": cfg_dict,
                "seed": int(seed),
            },
            {"X_train": x_arr, "y_train": y_arr},
        )
        self._remember_handle(str(session_id), handle, {"kind": "tabular", "fp": fit_fp, "lane": tab_lane})
        return handle, False

    def predict_tabular(
        self,
        handle: str,
        X_test: np.ndarray,
        *,
        session_id: str = "default",
        cache: ModelCache | None = None,
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
    ) -> tuple[np.ndarray, bool]:
        eff_cache = cache if cache is not None else self.cache
        rec = self._get_handle_record(str(session_id), str(handle), kind="tabular")
        if rec is None:
            raise KeyError(f"unknown or expired tabular handle {handle!r}")
        x_arr = np.asarray(X_test, dtype=np.float64)
        mem_key = eff_cache.make_key(
            "infer",
            {
                "op": "predict_tabular",
                "cache_root": str(eff_cache.root.resolve()),
                "fit_fp": rec["fp"],
            },
            {"X_test": x_arr},
        )
        # Keep streaming per-origin handle predictions in a bounded in-memory LRU (zero per-origin disk files).
        with self._handle_pred_lock:
            cached = self._handle_pred_lru.get(mem_key)
            if cached is not None:
                self._handle_pred_lru.move_to_end(mem_key)
        if cached is not None:
            return cached[0]["predictions"].copy(), True
        _res, out = self._worker_call_with_arrays(
            "predict_tabular",
            {"handle": str(handle), "session_id": str(session_id)},
            {"X_test": x_arr},
            expect_out_arrays=True,
            lane=str(rec.get("lane") or "cpu"),
            timeout=timeout,
            cancel=cancel,
        )
        pred = out["predictions"]
        with self._handle_pred_lock:
            self._handle_pred_lru[mem_key] = ({"predictions": np.array(pred, copy=True)}, {})
            self._handle_pred_lru.move_to_end(mem_key)
            while len(self._handle_pred_lru) > _ARTIFACT_PRED_LRU_MAX:
                self._handle_pred_lru.popitem(last=False)
        return pred, False

    def predict_tabular_batch(
        self,
        requests: Sequence[tuple[str, np.ndarray]],
        *,
        session_id: str = "default",
        cache: ModelCache | None = None,
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
    ) -> tuple[list[np.ndarray], bool]:
        if not requests:
            return [], True
        if len(requests) == 1:
            pred, hit = self.predict_tabular(
                requests[0][0],
                requests[0][1],
                session_id=session_id,
                cache=cache,
                timeout=timeout,
                cancel=cancel,
            )
            return [pred], hit

        eff_cache = cache if cache is not None else self.cache
        cache_root = str(eff_cache.root.resolve())
        sid = str(session_id)

        results: list[np.ndarray | None] = [None] * len(requests)
        misses_by_lane: dict[str, list[tuple[str, str, np.ndarray, list[int]]]] = {}
        miss_index: dict[tuple[str, str], list[int]] = {}
        any_miss = False

        prepared: list[tuple[int, str, str, str, np.ndarray]] = []
        for idx, (handle, x_test) in enumerate(requests):
            h_str = str(handle)
            rec = self._get_handle_record(sid, h_str, kind="tabular")
            if rec is None:
                raise KeyError(f"unknown or expired tabular handle {h_str!r}")
            x_arr = np.asarray(x_test, dtype=np.float64)
            mem_key = eff_cache.make_key(
                "infer",
                {
                    "op": "predict_tabular",
                    "cache_root": cache_root,
                    "fit_fp": rec["fp"],
                },
                {"X_test": x_arr},
            )
            lane = str(rec.get("lane") or "cpu")
            prepared.append((idx, h_str, lane, mem_key, x_arr))

        with self._handle_pred_lock:
            for idx, h_str, lane, mem_key, x_arr in prepared:
                cached = self._handle_pred_lru.get(mem_key)
                if cached is not None:
                    self._handle_pred_lru.move_to_end(mem_key)
                    results[idx] = cached[0]["predictions"].copy()
                else:
                    any_miss = True
                    dedup_key = (lane, mem_key)
                    existing_targets = miss_index.get(dedup_key)
                    if existing_targets is not None:
                        existing_targets.append(idx)
                    else:
                        targets = [idx]
                        miss_index[dedup_key] = targets
                        misses_by_lane.setdefault(lane, []).append((mem_key, h_str, x_arr, targets))

        if not any_miss:
            return [r for r in results if r is not None], True

        for lane, lane_misses in misses_by_lane.items():
            in_arrays = {f"X_{j}": x_arr for j, (_, _, x_arr, _) in enumerate(lane_misses)}
            handles = [h_str for _, h_str, _, _ in lane_misses]
            _res, out = self._worker_call_with_arrays(
                "predict_tabular_batch",
                {"handles": handles, "session_id": sid},
                in_arrays,
                expect_out_arrays=True,
                lane=lane,
                timeout=timeout,
                cancel=cancel,
            )
            with self._handle_pred_lock:
                for j, (mem_key, _, _, targets) in enumerate(lane_misses):
                    pred = out[f"pred_{j}"]
                    self._handle_pred_lru[mem_key] = ({"predictions": np.array(pred, copy=True)}, {})
                    self._handle_pred_lru.move_to_end(mem_key)
                    for orig_idx in targets:
                        results[orig_idx] = np.array(pred, copy=True)
                while len(self._handle_pred_lru) > _ARTIFACT_PRED_LRU_MAX:
                    self._handle_pred_lru.popitem(last=False)

        return [r for r in results if r is not None], False

    def fit_sequence(
        self,
        trainer_id: str,
        history: np.ndarray,
        spec: Mapping[str, Any],
        *,
        columns: Sequence[str] | None = None,
        session_id: str = "default",
        config: Mapping[str, Any] | None = None,
        seed: int = 0,
        device: str | None = None,
        cache: ModelCache | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
    ) -> tuple[str, bool]:
        eff_cache = cache if cache is not None else self.cache
        eff_device = str(device or self.device).strip().lower()
        self._validate_model_interface(str(trainer_id), "fit_sequence")
        hist_arr = _align_target_columns(np.asarray(history, dtype=np.float64), columns, spec)
        cfg_dict = dict(config or {})
        spec_dict = dict(spec)
        seq_lane = _classify_worker_lane("fit_sequence", {"trainer_id": trainer_id})
        res, _ = self._worker_call_with_arrays(
            "fit_sequence",
            {
                "trainer_id": trainer_id,
                "session_id": str(session_id),
                "spec": spec_dict,
                "config": cfg_dict,
                "seed": int(seed),
            },
            {"history": hist_arr},
            expect_out_arrays=False,
            device=eff_device,
            lane=seq_lane,
            timeout=timeout,
            cancel=cancel,
        )
        handle = str(res["handle"])
        fit_fp = eff_cache.make_key(
            "infer",
            {
                "op": "fit_sequence",
                "trainer_id": trainer_id,
                "device": eff_device,
                "spec": spec_dict,
                "config": cfg_dict,
                "seed": int(seed),
            },
            {"history": hist_arr},
        )
        self._remember_handle(
            str(session_id),
            handle,
            {
                "kind": "sequence",
                "fp": fit_fp,
                "lane": seq_lane,
                "targets": list(spec_dict.get("targets") or []),
                "horizons": [int(h) for h in (spec_dict.get("horizons") or [])],
            },
        )
        return handle, False

    def predict_sequence(
        self,
        handle: str,
        history_tail: np.ndarray,
        spec: Mapping[str, Any] | None = None,
        *,
        session_id: str = "default",
        cache: ModelCache | None = None,
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
    ) -> tuple[dict[str, list[float]], bool]:
        eff_cache = cache if cache is not None else self.cache
        rec = self._get_handle_record(str(session_id), str(handle), kind="sequence")
        if rec is None:
            raise KeyError(f"unknown or expired sequence handle {handle!r}")
        arr = np.asarray(history_tail, dtype=np.float64)
        mem_key = eff_cache.make_key(
            "infer",
            {
                "op": "predict_sequence",
                "cache_root": str(eff_cache.root.resolve()),
                "fit_fp": rec["fp"],
            },
            {"history_tail": arr},
        )
        with self._handle_pred_lock:
            cached = self._handle_pred_lru.get(mem_key)
            if cached is not None:
                self._handle_pred_lru.move_to_end(mem_key)
        if cached is not None:
            c_arrays, c_meta = cached
            trained_targets = list(c_meta.get("targets") or rec.get("targets") or [])
            trained_horizons = [int(h) for h in (c_meta.get("horizons") or rec.get("horizons") or [])]
            eff_spec = spec or {"targets": trained_targets, "horizons": trained_horizons}
            return (
                _forecasts_matrix_to_dict(
                    c_arrays["forecasts"],
                    eff_spec,
                    trained_targets=trained_targets,
                    trained_horizons=trained_horizons,
                ),
                True,
            )
        res, out = self._worker_call_with_arrays(
            "predict_sequence",
            {"handle": str(handle), "session_id": str(session_id)},
            {"history_tail": arr},
            expect_out_arrays=True,
            lane=str(rec.get("lane") or "cpu"),
            timeout=timeout,
            cancel=cancel,
        )
        fc_mat = out["forecasts"]
        trained_targets = list(res.get("targets") or rec.get("targets") or [])
        trained_horizons = [int(h) for h in (res.get("horizons") or rec.get("horizons") or [])]
        eff_spec = spec or {"targets": trained_targets, "horizons": trained_horizons}
        with self._handle_pred_lock:
            self._handle_pred_lru[mem_key] = (
                {"forecasts": np.array(fc_mat, copy=True)},
                {"targets": trained_targets, "horizons": trained_horizons},
            )
            self._handle_pred_lru.move_to_end(mem_key)
            while len(self._handle_pred_lru) > _ARTIFACT_PRED_LRU_MAX:
                self._handle_pred_lru.popitem(last=False)
        return (
            _forecasts_matrix_to_dict(
                fc_mat,
                eff_spec,
                trained_targets=trained_targets,
                trained_horizons=trained_horizons,
            ),
            False,
        )

    def train_standalone(
        self,
        *,
        name: str,
        kind: str,
        trainer: str,
        train_data: Mapping[str, Any],
        feature_schema: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        train_tasks: Sequence[str] = (),
        max_stage: str = MAX_STAGE_STANDALONE,
        created_by_run: str = "",
        created_by_gen: int = 0,
        parent_artifact_digest: str = "",
        optimization_note: str = "",
        seed: int = 0,
        device: str | None = None,
        cache: ModelCache | None = None,
        artifacts: ArtifactStore | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Train a standalone model strictly on caller-supplied prefix arrays and store as a safe artifact."""

        trainer_spec = ALL_MODEL_TOOLS.get(trainer)
        if trainer_spec is not None and not trainer_spec.supported:
            raise ValueError(
                trainer_spec.unsupported_reason or f"trainer {trainer!r} is experimental and not supported"
            )
        eff_cache = cache if cache is not None else self.cache
        eff_artifacts = artifacts if artifacts is not None else self.artifacts
        eff_device = str(device or self.device).strip().lower()

        in_arrays: dict[str, np.ndarray] = {}
        spec = train_data.get("spec")
        if "X_train" in train_data and "y_train" in train_data:
            in_arrays["X_train"] = np.asarray(train_data["X_train"], dtype=np.float64)
            in_arrays["y_train"] = np.asarray(train_data["y_train"], dtype=np.float64)
        elif "history" in train_data:
            in_arrays["history"] = np.asarray(train_data["history"], dtype=np.float64)
        elif "histories" in train_data:
            for idx, item in enumerate(train_data["histories"]):
                in_arrays[f"history_{idx}"] = np.asarray(item, dtype=np.float64)
        elif "tasks" in train_data and isinstance(train_data["tasks"], Mapping):
            for idx, (_tid, tdata) in enumerate(sorted(train_data["tasks"].items())):
                if isinstance(tdata, Mapping) and "values" in tdata:
                    in_arrays[f"history_{idx}"] = np.asarray(tdata["values"], dtype=np.float64)
                    if spec is None and "spec" in tdata:
                        spec = tdata["spec"]
        else:
            for k, v in train_data.items():
                if k != "spec" and isinstance(v, np.ndarray):
                    in_arrays[str(k)] = v

        if not in_arrays:
            raise ValueError("train_data must provide numeric training arrays (X_train/y_train or history/tasks)")

        train_cache_meta = {
            "op": "train_standalone",
            "trainer": trainer,
            "kind": kind,
            "device": eff_device,
            "config": dict(config or {}),
            "seed": int(seed),
            "spec": dict(spec) if isinstance(spec, Mapping) else None,
        }
        train_cache_key = eff_cache.make_key("trained", train_cache_meta, in_arrays)
        cached_train = eff_cache.get("trained", train_cache_key)
        if cached_train is not None:
            c_arrays, c_meta = cached_train
            weights_bytes = c_arrays["weights_bytes"].tobytes()
            wf = str(c_meta.get("weights_filename") or "weights.safetensors")
            manifest = eff_artifacts.save(
                name=name,
                kind=kind,
                trainer=trainer,
                weights=weights_bytes,
                weights_filename=wf,
                config=c_meta.get("config") or dict(config or {}),
                train_tasks=list(train_tasks),
                max_stage=max_stage,
                feature_schema=feature_schema or {},
                code_digest=canonical_hash("trainer", {"trainer": trainer, "config": dict(config or {})}),
                metrics=c_meta.get("metrics") or {},
                parent_artifact_digest=parent_artifact_digest,
                optimization_note=optimization_note,
                created_by_run=created_by_run,
                created_by_gen=created_by_gen,
            )
            eff_artifacts.verify(manifest["digest"], require_prefix_stage=(max_stage == MAX_STAGE_STANDALONE))
            return manifest

        out_dir = Path(tempfile.mkdtemp(prefix="ecogym-train-", dir=self._ipc_root))
        try:
            res, _ = self._worker_call_with_arrays(
                "train_standalone",
                {
                    "trainer": trainer,
                    "kind": kind,
                    "output_dir": str(out_dir),
                    "config": dict(config or {}),
                    "seed": int(seed),
                    "spec": dict(spec) if isinstance(spec, Mapping) else None,
                },
                in_arrays,
                expect_out_arrays=False,
                device=eff_device,
                timeout=timeout,
                cancel=cancel,
            )
            weights_path = Path(res["weights_path"])
            wf = res.get("weights_filename") or weights_path.name
            saved_cfg = res.get("config") or dict(config or {})
            saved_metrics = res.get("metrics") or {}
            raw_bytes = weights_path.read_bytes()
            eff_cache.put(
                "trained",
                train_cache_key,
                {"weights_bytes": np.frombuffer(raw_bytes, dtype=np.uint8).copy()},
                meta={"weights_filename": wf, "config": saved_cfg, "metrics": saved_metrics},
            )
            manifest = eff_artifacts.save(
                name=name,
                kind=kind,
                trainer=trainer,
                weights=weights_path,
                weights_filename=wf,
                config=saved_cfg,
                train_tasks=list(train_tasks),
                max_stage=max_stage,
                feature_schema=feature_schema or {},
                code_digest=canonical_hash("trainer", {"trainer": trainer, "config": dict(config or {})}),
                metrics=saved_metrics,
                parent_artifact_digest=parent_artifact_digest,
                optimization_note=optimization_note,
                created_by_run=created_by_run,
                created_by_gen=created_by_gen,
            )
            eff_artifacts.verify(manifest["digest"], require_prefix_stage=(max_stage == MAX_STAGE_STANDALONE))
            return manifest
        finally:
            _safe_rmtree_child(out_dir, self._ipc_root)

    def predict_artifact(
        self,
        digest: str,
        payload: np.ndarray | Mapping[str, np.ndarray],
        *,
        spec: Mapping[str, Any] | None = None,
        device: str | None = None,
        cache: ModelCache | None = None,
        artifacts: ArtifactStore | None = None,
        require_prefix_stage: bool = False,
        allowed_tasks: Sequence[str] | None = None,
        forbidden_tasks: Sequence[str] | None = None,
        timeout: float = 120.0,
        cancel: threading.Event | None = None,
    ) -> tuple[Any, bool]:
        eff_cache = cache if cache is not None else self.cache
        eff_artifacts = artifacts if artifacts is not None else self.artifacts
        eff_device = str(device or self.device).strip().lower()
        info = eff_artifacts.verify(
            digest,
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            require_prefix_stage=require_prefix_stage,
        )
        manifest = info["manifest"]
        weights_path = info["weights_path"]

        if isinstance(payload, Mapping):
            in_arrays = {str(k): np.asarray(v, dtype=np.float64) for k, v in payload.items()}
        else:
            arr = np.asarray(payload, dtype=np.float64)
            key = "history_tail" if str(manifest.get("kind", "")).startswith("sequence") else "X_test"
            in_arrays = {key: arr}

        spec_targets = list(spec.get("targets") or []) if (spec and spec.get("targets")) else None
        spec_horizons = [int(h) for h in (spec.get("horizons") or [])] if (spec and spec.get("horizons")) else None
        mem_key = eff_cache.make_key(
            "infer",
            {
                "op": "predict_artifact",
                "cache_root": str(eff_cache.root.resolve()),
                "digest": info["digest"],
                "weights_sha256": manifest["weights_sha256"],
                "device": eff_device,
                "spec_targets": spec_targets,
                "spec_horizons": spec_horizons,
            },
            in_arrays,
        )
        # Keep streaming per-origin artifact inference in a bounded in-memory LRU instead of writing
        # tens of thousands of tiny .npz+.json files to disk.
        with self._artifact_pred_lock:
            cached = self._artifact_pred_lru.get(mem_key)
            if cached is not None:
                self._artifact_pred_lru.move_to_end(mem_key)
        if cached is not None:
            c_arrays, c_meta = cached
            if c_meta.get("output_kind") == "forecasts":
                return (
                    _forecasts_matrix_to_dict(
                        c_arrays["forecasts"],
                        spec or c_meta,
                        trained_targets=c_meta.get("targets"),
                        trained_horizons=c_meta.get("horizons"),
                    ),
                    True,
                )
            return c_arrays["predictions"].copy(), True

        res, out_arrays = self._worker_call_with_arrays(
            "predict_artifact",
            {
                "weights_path": weights_path,
                "manifest": jsonable(manifest),
                "spec": jsonable(dict(spec)) if spec else None,
            },
            in_arrays,
            expect_out_arrays=True,
            device=eff_device,
            timeout=timeout,
            cancel=cancel,
        )
        with self._artifact_pred_lock:
            self._artifact_pred_lru[mem_key] = (
                {k: np.array(v, copy=True) for k, v in out_arrays.items()},
                dict(res),
            )
            self._artifact_pred_lru.move_to_end(mem_key)
            while len(self._artifact_pred_lru) > _ARTIFACT_PRED_LRU_MAX:
                self._artifact_pred_lru.popitem(last=False)
        if res.get("output_kind") == "forecasts":
            return (
                _forecasts_matrix_to_dict(
                    out_arrays["forecasts"],
                    spec or res,
                    trained_targets=res.get("targets"),
                    trained_horizons=res.get("horizons"),
                ),
                False,
            )
        return out_arrays["predictions"], False

    def load_artifact_tensors(
        self,
        digest: str,
        *,
        filename: str | None = None,
        artifacts: ArtifactStore | None = None,
        require_prefix_stage: bool = False,
        allowed_tasks: Sequence[str] | None = None,
        forbidden_tasks: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        eff_artifacts = artifacts if artifacts is not None else self.artifacts
        return eff_artifacts.load_tensors(
            digest,
            filename=filename,
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            require_prefix_stage=require_prefix_stage,
        )

    def _list_available_payload(
        self,
        context: ModelToolsContext | None,
        art_store: ArtifactStore,
    ) -> dict[str, Any]:
        raw_allowed = list(context.allowed_models) if context is not None else sorted(ALL_MODEL_TOOLS)
        allowed = [m for m in raw_allowed if m not in ALL_MODEL_TOOLS or ALL_MODEL_TOOLS[m].supported]
        trainers = [
            m for m in allowed if m in ALL_MODEL_TOOLS and ALL_MODEL_TOOLS[m].category == "trainer"
        ]
        return {
            "allowed_models": allowed,
            "pretrained": [
                m for m in allowed if m in ALL_MODEL_TOOLS and ALL_MODEL_TOOLS[m].category == "pretrained"
            ],
            "trainers": trainers,
            "trainer_speed_tiers": {
                m: ALL_MODEL_TOOLS[m].speed_tier for m in trainers if ALL_MODEL_TOOLS[m].speed_tier
            },
            "artifacts": self._list_compliant_artifacts(art_store, context),
        }

    def _resolve_rpc_context(
        self, context: ModelToolsContext | None
    ) -> tuple[str | None, ModelCache | None, ArtifactStore | None, ArtifactStore]:
        eff_device = context.config.model_device if context is not None else None
        eff_cache = (
            context.cache
            if (context is not None and isinstance(getattr(context, "cache", None), ModelCache))
            else None
        )
        eff_artifacts = (
            context.artifacts
            if (context is not None and isinstance(getattr(context, "artifacts", None), ArtifactStore))
            else None
        )
        return eff_device, eff_cache, eff_artifacts, (eff_artifacts if eff_artifacts is not None else self.artifacts)

    def _dispatch_shared_rpc_method(
        self,
        method: str,
        payload: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray],
        *,
        session_id: str,
        context: ModelToolsContext | None,
        default_spec: Mapping[str, Any] | None,
        timeout: float | None,
        cancel: threading.Event | None,
        check_allowed: Callable[[str, str | None], None],
    ) -> tuple[str, Any, bool | None] | None:
        """Execute RPC methods shared identically between judge reverse-RPC and agent HTTP RPC.

        Returns ``(kind, value, cache_hit)`` where ``kind`` is one of
        ``'json' | 'pred_array' | 'pred_batch' | 'artifact_out' | 'tensors'``, or ``None`` if unhandled.
        """

        eff_device, eff_cache, eff_artifacts, art_store = self._resolve_rpc_context(context)
        to_kw: dict[str, Any] = {"timeout": timeout} if timeout is not None else {}
        eff_spec = payload.get("spec") or default_spec

        if method == "list_available":
            return "json", self._list_available_payload(context, art_store), None

        if method == "fit_tabular":
            model_id = str(payload["model_id"])
            check_allowed(model_id, None)
            handle, hit = self.fit_tabular(
                model_id,
                arrays["X_train"],
                arrays["y_train"],
                session_id=session_id,
                config=payload.get("config") or {},
                seed=int(payload.get("seed", 0)),
                device=eff_device,
                cache=eff_cache,
                cancel=cancel,
                **to_kw,
            )
            return "json", {"handle": handle}, hit

        if method == "predict_tabular":
            pred, hit = self.predict_tabular(
                str(payload["handle"]),
                arrays["X_test"],
                session_id=session_id,
                cache=eff_cache,
                cancel=cancel,
                **to_kw,
            )
            return "pred_array", pred, hit

        if method == "predict_tabular_batch":
            reqs = _extract_tabular_batch_requests(payload, arrays)
            preds, hit = self.predict_tabular_batch(
                reqs,
                session_id=session_id,
                cache=eff_cache,
                cancel=cancel,
                **to_kw,
            )
            return "pred_batch", preds, hit

        if method == "fit_sequence":
            trainer_id = str(payload["trainer_id"])
            check_allowed(trainer_id, "trainer")
            handle, hit = self.fit_sequence(
                trainer_id,
                arrays["history"],
                eff_spec or {},
                session_id=session_id,
                config=payload.get("config") or {},
                seed=int(payload.get("seed", 0)),
                device=eff_device,
                cache=eff_cache,
                cancel=cancel,
                **to_kw,
            )
            return "json", {"handle": handle}, hit

        if method == "predict_sequence":
            fc, hit = self.predict_sequence(
                str(payload["handle"]),
                arrays["history_tail"],
                eff_spec,
                session_id=session_id,
                cache=eff_cache,
                cancel=cancel,
                **to_kw,
            )
            return "json", {"forecasts": _json_safe_forecasts(fc)}, hit

        if method == "predict_artifact":
            req_prefix, allowed_tasks, forbidden_tasks = self._artifact_policy(context)
            out, hit = self.predict_artifact(
                str(payload["digest"]),
                arrays,
                spec=eff_spec,
                device=eff_device,
                cache=eff_cache,
                artifacts=eff_artifacts,
                require_prefix_stage=req_prefix,
                allowed_tasks=allowed_tasks,
                forbidden_tasks=forbidden_tasks,
                cancel=cancel,
                **to_kw,
            )
            return "artifact_out", out, hit

        if method == "load_artifact_tensors":
            req_prefix, allowed_tasks, forbidden_tasks = self._artifact_policy(context)
            tensors = self.load_artifact_tensors(
                str(payload["digest"]),
                filename=(str(payload["filename"]) if payload.get("filename") else None),
                artifacts=eff_artifacts,
                require_prefix_stage=req_prefix,
                allowed_tasks=allowed_tasks,
                forbidden_tasks=forbidden_tasks,
            )
            return "tensors", tensors, True

        return None

    def handle_judge_call(
        self,
        method: str,
        payload: Mapping[str, Any],
        *,
        session_id: str,
        ipc_dir: Path | str,
        stage: str,
        columns: Sequence[str],
        fit_time: np.ndarray,
        fit_values: np.ndarray,
        stage_time: np.ndarray,
        stage_values: np.ndarray,
        step: str,
        spec: Mapping[str, Any],
        position: int | None,
        fit_future: np.ndarray | None = None,
        stage_future: np.ndarray | None = None,
        future_columns: Sequence[str] = (),
        future_to_past_col_map: Sequence[int] | None = None,
        probe_positions: Sequence[int] | np.ndarray | None = None,
        context: ModelToolsContext | None = None,
        timeout: float = 300.0,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Handle one reverse-RPC ``tool_call`` from a sandboxed predictor inside ``judge.py``."""

        ipc_path = Path(ipc_dir)
        eff_device, eff_cache, _, _ = self._resolve_rpc_context(context)

        def _check_allowed(model_id: str, category: str | None = None) -> None:
            if context is not None and not context.is_model_allowed(model_id, category=category):
                raise PermissionError(f"model tool {model_id!r} is not enabled in this run configuration")

        try:
            req_arrays: dict[str, np.ndarray] = {}
            req_ipc_file = payload.get("ipc_file")
            if req_ipc_file:
                ipc_path.mkdir(parents=True, exist_ok=True)
                src = _safe_ipc_file(ipc_path, str(req_ipc_file))
                req_arrays = _load_npz_safe(src)
                with contextlib.suppress(OSError):
                    src.unlink()
            elif "arrays_inline" in payload and payload.get("arrays_inline") is not None:
                req_arrays = _decode_inline_arrays(payload["arrays_inline"])

            if method == "forecast_tsfm":
                model_id = str(payload["model_id"])
                _check_allowed(model_id, category="pretrained")
                context_length = int(payload.get("context_length", 512))
                params = dict(payload.get("params") or {})
                use_known_future = bool(payload.get("use_known_future") or params.pop("use_known_future", False))
                if payload.get("source") == "raw_history":
                    req_spec = (
                        payload.get("spec")
                        if isinstance(payload.get("spec"), Mapping) and payload.get("spec")
                        else spec
                    )
                    if position is None or position < 0:
                        fit_aligned = _align_target_columns(fit_values, columns, req_spec)
                        fit_fut_last: np.ndarray | None = None
                        fit_f2p: np.ndarray | None = None
                        if use_known_future and fit_future is not None:
                            ff_arr = np.asarray(fit_future, dtype=np.float64)
                            if ff_arr.ndim == 3 and ff_arr.shape[0] > 0 and ff_arr.shape[1] > 0 and ff_arr.shape[2] > 0:
                                raw_f2p = _resolve_future_to_past_col_map(
                                    n_future_cols=ff_arr.shape[2],
                                    n_past_cols=fit_aligned.shape[1] if fit_aligned.ndim == 2 else 1,
                                    columns=columns,
                                    future_columns=future_columns,
                                    future_to_past_col_map=future_to_past_col_map,
                                    spec=req_spec,
                                )
                                keep_ch = _live_future_channel_indices(
                                    fit_aligned, raw_f2p, min_coverage=float(req_spec.get("min_coverage", 0.20))
                                )
                                if keep_ch:
                                    fit_fut_last = np.ascontiguousarray(ff_arr[-1][:, keep_ch], dtype=np.float64)
                                    fit_f2p = np.asarray(raw_f2p[keep_ch], dtype=np.int32)
                        fc, hit = self.forecast_tsfm(
                            model_id,
                            fit_aligned,
                            req_spec,
                            future_covariates=fit_fut_last,
                            future_to_past_col_map=fit_f2p,
                            context_length=context_length,
                            params=params,
                            device=eff_device,
                            cache=eff_cache,
                            timeout=timeout,
                            cancel=cancel,
                        )
                    else:
                        spec_targets = list(spec.get("targets") or [])
                        spec_horizons = [int(h) for h in (spec.get("horizons") or [1])]
                        req_targets = list(req_spec.get("targets") or [])
                        req_horizons = [int(h) for h in (req_spec.get("horizons") or [])]
                        targets_sub = (not req_targets) or (
                            bool(spec_targets) and set(req_targets).issubset(spec_targets)
                        )
                        horizons_sub = (not req_horizons) or set(req_horizons).issubset(spec_horizons)
                        warmup_spec = spec if (targets_sub and horizons_sub) else req_spec
                        if probe_positions is not None:
                            pos_arr = np.unique(np.asarray(probe_positions, dtype=np.int64).reshape(-1))
                            pos_i = int(position)
                            loc = int(np.searchsorted(pos_arr, pos_i))
                            if loc < pos_arr.size and int(pos_arr[loc]) == pos_i:
                                eff_positions = pos_arr
                                pick_idx = loc
                            else:
                                eff_positions = np.array([pos_i], dtype=np.int64)
                                pick_idx = 0
                            warmed = self.warmup_probe_tsfm(
                                model_id,
                                stage=stage,
                                columns=columns,
                                fit_time=fit_time,
                                fit_values=fit_values,
                                stage_time=stage_time,
                                stage_values=stage_values,
                                step=step,
                                spec=warmup_spec,
                                probe_positions=eff_positions,
                                stage_future=(stage_future if use_known_future else None),
                                future_columns=(future_columns if use_known_future else ()),
                                future_to_past_col_map=(future_to_past_col_map if use_known_future else None),
                                context_length=context_length,
                                params=params,
                                device=eff_device,
                                cache=eff_cache,
                                timeout=max(1.0, float(timeout)),
                                cancel=cancel,
                            )
                            sparse = warmed["forecasts"]
                            fc = _forecasts_matrix_to_dict(
                                sparse[pick_idx],
                                req_spec,
                                trained_targets=list(warmup_spec.get("targets") or []),
                                trained_horizons=[int(h) for h in (warmup_spec.get("horizons") or [1])],
                            )
                            hit = bool(warmed["cache_hit"])
                        else:
                            warmed = self.warmup_stage_tsfm(
                                model_id,
                                stage=stage,
                                columns=columns,
                                fit_time=fit_time,
                                fit_values=fit_values,
                                stage_time=stage_time,
                                stage_values=stage_values,
                                step=step,
                                spec=warmup_spec,
                                stage_future=(stage_future if use_known_future else None),
                                future_columns=(future_columns if use_known_future else ()),
                                future_to_past_col_map=(future_to_past_col_map if use_known_future else None),
                                context_length=context_length,
                                params=params,
                                device=eff_device,
                                cache=eff_cache,
                                timeout=max(1.0, float(timeout)),
                                cancel=cancel,
                            )
                            dense = warmed["forecasts"]
                            idx = min(max(0, int(position)), dense.shape[0] - 1)
                            fc = _forecasts_matrix_to_dict(
                                dense[idx],
                                req_spec,
                                trained_targets=list(warmup_spec.get("targets") or []),
                                trained_horizons=[int(h) for h in (warmup_spec.get("horizons") or [1])],
                            )
                            hit = bool(warmed["cache_hit"])
                else:
                    hist = req_arrays["history"]
                    fc, hit = self.forecast_tsfm(
                        model_id,
                        hist,
                        payload.get("spec") or spec,
                        covariates=req_arrays.get("covariates"),
                        future_covariates=req_arrays.get("future_covariates"),
                        future_to_past_col_map=req_arrays.get("future_to_past_col_map"),
                        context_length=context_length,
                        params=params,
                        device=eff_device,
                        cache=eff_cache,
                        timeout=timeout,
                        cancel=cancel,
                    )
                return {"ok": True, "result": {"forecasts": _json_safe_forecasts(fc)}, "error": None, "cache_hit": hit}

            shared = self._dispatch_shared_rpc_method(
                method,
                payload,
                req_arrays,
                session_id=session_id,
                context=context,
                default_spec=spec,
                timeout=timeout,
                cancel=cancel,
                check_allowed=_check_allowed,
            )
            if shared is None:
                return {"ok": False, "result": None, "error": f"unknown judge RPC method {method!r}", "cache_hit": None}
            rkind, val, hit = shared
            if rkind == "json":
                return {"ok": True, "result": val, "error": None, "cache_hit": hit}
            if rkind == "pred_array":
                return {
                    "ok": True,
                    "result": _serialize_judge_prediction(val, ipc_path),
                    "error": None,
                    "cache_hit": hit,
                }
            if rkind == "pred_batch":
                return {
                    "ok": True,
                    "result": _serialize_judge_prediction_batch(val, ipc_path),
                    "error": None,
                    "cache_hit": hit,
                }
            if rkind == "artifact_out":
                if isinstance(val, dict):
                    return {
                        "ok": True,
                        "result": {"forecasts": _json_safe_forecasts(val), "output_kind": "forecasts"},
                        "error": None,
                        "cache_hit": hit,
                    }
                return {
                    "ok": True,
                    "result": _serialize_judge_prediction(
                        np.asarray(val), ipc_path, extra={"output_kind": "array"}
                    ),
                    "error": None,
                    "cache_hit": hit,
                }
            # rkind == "tensors"
            resp_name = f"resp_{uuid.uuid4().hex[:12]}.npz"
            _save_npz_safe(ipc_path / resp_name, val)
            return {"ok": True, "result": {"result_ipc": resp_name}, "error": None, "cache_hit": True}
        except Exception as exc:
            return {"ok": False, "result": None, "error": f"{type(exc).__name__}: {exc}", "cache_hit": None}

    def _ensure_server_started_locked(self) -> int:
        if self._http_server is not None and self._http_port is not None:
            return self._http_port
        broker = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, status: int, body: Mapping[str, Any]) -> None:
                raw = json.dumps(body, allow_nan=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _auth_session(self) -> _HttpSession | None:
                auth = self.headers.get("Authorization", "")
                if not auth.startswith("Bearer "):
                    self._send_json(401, {"ok": False, "error": "missing Bearer token"})
                    return None
                token = auth[7:].strip()
                with broker._http_lock:
                    for reg_tok, sess in broker._http_sessions.items():
                        if hmac.compare_digest(reg_tok, token):
                            return sess
                self._send_json(401, {"ok": False, "error": "invalid Bearer token"})
                return None

            def do_GET(self) -> None:
                sess = self._auth_session()
                if sess is None:
                    return
                if sess.cancel is not None and sess.cancel.is_set():
                    self._send_json(503, {"ok": False, "error": "session cancelled"})
                    return
                if self.path == "/health":
                    self._send_json(200, {"ok": True, "device": broker.device})
                    return
                if self.path == "/v1/models":
                    _, _, _, art_store = broker._resolve_rpc_context(sess.context)
                    self._send_json(200, {
                        "ok": True,
                        "result": broker._list_available_payload(sess.context, art_store),
                    })
                    return
                self._send_json(404, {"ok": False, "error": "not found"})

            def do_POST(self) -> None:
                sess = self._auth_session()
                if sess is None:
                    return
                if sess.cancel is not None and sess.cancel.is_set():
                    self._send_json(503, {"ok": False, "error": "session cancelled"})
                    return
                if self.path != "/v1/rpc":
                    self._send_json(404, {"ok": False, "error": "not found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"ok": False, "error": "invalid Content-Length"})
                    return
                if length <= 0 or length > MAX_HTTP_BODY_BYTES:
                    self._send_json(
                        413, {"ok": False, "error": f"request body exceeds limit ({MAX_HTTP_BODY_BYTES} bytes)"}
                    )
                    return
                raw = self.rfile.read(length)
                try:
                    req = json.loads(raw.decode("utf-8"))
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": f"invalid JSON: {exc}"})
                    return
                if not isinstance(req, Mapping):
                    self._send_json(400, {"ok": False, "error": "request body must be a JSON object"})
                    return
                status, body = broker._dispatch_http_rpc(req, sess)
                self._send_json(status, body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        server.daemon_threads = True
        self._http_server = server
        self._http_port = int(server.server_address[1])
        self._http_thread = threading.Thread(target=server.serve_forever, daemon=True, name="ecogym-model-broker-http")
        self._http_thread.start()
        return self._http_port

    def register_http_session(
        self,
        *,
        context: ModelToolsContext | None = None,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Start loopback HTTP server if needed and issue a per-session Bearer token."""

        with self._http_lock:
            port = self._ensure_server_started_locked()
            token = secrets.token_urlsafe(32)
            sess_id = f"http_{uuid.uuid4().hex[:12]}"
            self._http_sessions[token] = _HttpSession(context=context, cancel=cancel, session_id=sess_id)
            if self._default_http_token is None:
                self._default_http_token = token
            return {"url": f"http://127.0.0.1:{port}", "port": port, "token": token, "session_id": sess_id}

    def unregister_http_session(self, token: str) -> None:
        sess: _HttpSession | None = None
        with self._http_lock:
            sess = self._http_sessions.pop(token, None)
            if self._default_http_token == token:
                self._default_http_token = next(iter(self._http_sessions), None)
        if sess is not None:
            self.close_session(sess.session_id)

    def _dispatch_http_rpc(self, req: Mapping[str, Any], sess: _HttpSession) -> tuple[int, dict[str, Any]]:
        """Execute an Agent HTTP RPC strictly on caller-supplied arrays (zero host dataset access)."""

        ctx = sess.context
        cancel = sess.cancel
        eff_device, eff_cache, _, _ = self._resolve_rpc_context(ctx)

        def _check_allowed(model_id: str, category: str | None = None) -> None:
            if ctx is not None and not ctx.is_model_allowed(model_id, category=category):
                raise PermissionError(f"model tool {model_id!r} is not enabled in this session")

        try:
            method = str(req.get("method", ""))
            raw_payload = req.get("payload")
            if raw_payload is None:
                payload: dict[str, Any] = {}
            elif isinstance(raw_payload, Mapping):
                payload = dict(raw_payload)
            else:
                raise ValueError("payload must be a JSON object")
            raw_b64 = req.get("arrays_npz_b64")
            if raw_b64 is not None and not isinstance(raw_b64, str):
                raise ValueError("arrays_npz_b64 must be a base64 string")
            arrays = _decode_npz_b64(raw_b64) if raw_b64 else {}

            if method == "forecast_tsfm":
                if payload.get("source") == "raw_history" or "history" not in arrays:
                    return 400, {
                        "ok": False,
                        "error": "HTTP broker accepts only explicit caller-supplied visible 'history' arrays",
                    }
                model_id = str(payload["model_id"])
                _check_allowed(model_id, category="pretrained")
                fc, hit = self.forecast_tsfm(
                    model_id,
                    arrays["history"],
                    payload.get("spec") or {},
                    covariates=arrays.get("covariates"),
                    future_covariates=arrays.get("future_covariates"),
                    future_to_past_col_map=arrays.get("future_to_past_col_map"),
                    context_length=int(payload.get("context_length", 512)),
                    params=payload.get("params") or {},
                    device=eff_device,
                    cache=eff_cache,
                    cancel=cancel,
                )
                return 200, {"ok": True, "result": {"forecasts": _json_safe_forecasts(fc)}, "cache_hit": hit}

            shared = self._dispatch_shared_rpc_method(
                method,
                payload,
                arrays,
                session_id=sess.session_id,
                context=ctx,
                default_spec=None,
                timeout=None,
                cancel=cancel,
                check_allowed=_check_allowed,
            )
            if shared is None:
                return 400, {"ok": False, "error": f"unsupported RPC method {method!r}"}
            rkind, val, hit = shared
            if rkind == "json":
                body: dict[str, Any] = {"ok": True, "result": val}
                if hit is not None:
                    body["cache_hit"] = hit
                return 200, body
            if rkind == "pred_array":
                return 200, {
                    "ok": True,
                    "result": {},
                    "arrays_npz_b64": _encode_npz_b64({"predictions": val}),
                    "cache_hit": hit,
                }
            if rkind == "pred_batch":
                body = {"ok": True, "result": {"count": len(val)}, "cache_hit": hit}
                if val:
                    body["arrays_npz_b64"] = _encode_npz_b64({f"pred_{i}": p for i, p in enumerate(val)})
                return 200, body
            if rkind == "artifact_out":
                if isinstance(val, dict):
                    return 200, {
                        "ok": True,
                        "result": {"forecasts": _json_safe_forecasts(val), "output_kind": "forecasts"},
                        "cache_hit": hit,
                    }
                return 200, {
                    "ok": True,
                    "result": {"output_kind": "array"},
                    "arrays_npz_b64": _encode_npz_b64({"predictions": np.asarray(val)}),
                    "cache_hit": hit,
                }
            # rkind == "tensors"
            return 200, {"ok": True, "result": {}, "arrays_npz_b64": _encode_npz_b64(val), "cache_hit": True}
        except PermissionError as exc:
            return 403, {"ok": False, "error": str(exc)}
        except (ArtifactError, KeyError, ValueError, zipfile.BadZipFile, EOFError) as exc:
            return 400, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        except Exception as exc:
            if cancel is not None and cancel.is_set():
                return 503, {"ok": False, "error": "session cancelled"}
            return 500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def get_model_broker(
    *,
    device: str = "auto",
    cache: ModelCache | None = None,
    artifacts: ArtifactStore | None = None,
    python_executable: Path | str | None = None,
) -> ModelBroker:
    """Return the process-wide shared ``ModelBroker``, creating it lazily on first use."""

    global _GLOBAL_BROKER
    with _GLOBAL_BROKER_LOCK:
        if _GLOBAL_BROKER is None or _GLOBAL_BROKER._closed:
            _GLOBAL_BROKER = ModelBroker(
                device=device,
                cache=cache,
                artifacts=artifacts,
                python_executable=python_executable,
            )
        return _GLOBAL_BROKER


def has_active_model_broker_sessions() -> bool:
    """Return True if the process-wide shared ``ModelBroker`` currently has any live HTTP sessions."""

    with _GLOBAL_BROKER_LOCK:
        broker = _GLOBAL_BROKER
    if broker is None or broker._closed:
        return False
    with broker._http_lock:
        return bool(broker._http_sessions)


def shutdown_model_broker() -> None:
    """Cleanly terminate the resident model worker and loopback HTTP server (frees GPU VRAM)."""

    global _GLOBAL_BROKER
    with _GLOBAL_BROKER_LOCK:
        broker = _GLOBAL_BROKER
        _GLOBAL_BROKER = None
    if broker is not None:
        broker.close()


atexit.register(shutdown_model_broker)

__all__ = [
    "BROKER_AUTH_FILE_ENV",
    "BROKER_TOKEN_ENV",
    "BROKER_URL_ENV",
    "DEFAULT_MAX_TSFM_COVARIATES",
    "INLINE_IPC_MAX_BYTES",
    "IPC_DIRNAME",
    "MAX_HTTP_BODY_BYTES",
    "WARMUP_FAILURE_TTL",
    "ModelBroker",
    "get_model_broker",
    "has_active_model_broker_sessions",
    "shutdown_model_broker",
    "verify_cross_batch_independence",
    "write_broker_auth_file",
]
