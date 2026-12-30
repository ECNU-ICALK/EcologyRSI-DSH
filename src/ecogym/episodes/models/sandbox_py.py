"""Host-provided read-only ``ecogym_train_sdk`` helpers for Track-2 custom trainers and ``sandbox_py`` inference.

Eliminates recurring Track-2 boilerplate bugs observed across Mode B evolution runs:
- Cross-segment history tail leakage (``slice_segment_tail`` clamps strictly to the active segment);
- PyTorch ``Linear.weight`` ``(out, in)`` vs NumPy ``x @ W`` ``(in, out)`` transpose mismatches
  (``export_torch_linear`` + ``linear_forward``);
- ``.npz`` metadata serialization colliding with float weight casts (``save_weights_npz`` / ``load_weights_npz``);
- Silent feature-dimension drift between trainer and ``model_def.py`` (``validate_feature_matrix``).

Strictly domain-agnostic and self-contained (Python stdlib + NumPy only inside the installed shim).
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

TRAIN_SDK_FILENAME = "ecogym_train_sdk.py"

_TRAIN_SDK_SOURCE = '''"""Read-only host-provided Mode B Track-2 custom trainer & sandbox_py inference SDK."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

META_NPZ_KEY = "__ecogym_meta_json__"


def slice_segment_tail(
    values: Any,
    *,
    segment_id: Any = None,
    lookback: int = 16,
    origin: int = -1,
    pad_value: float = float("nan"),
) -> tuple[np.ndarray, int]:
    """Return a strictly segment-bounded ``(lookback, C)`` tail ending at ``origin`` (never crossing segments).

    Returns ``(tail_2d, valid_rows)`` where ``tail_2d`` has shape ``(lookback, C)`` left-padded with
    ``pad_value`` when the active segment has fewer than ``lookback`` rows up to ``origin``.
    """

    mat = np.asarray(values, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    n_rows, n_cols = int(mat.shape[0]), int(mat.shape[1]) if mat.ndim == 2 else 1
    lb = max(1, int(lookback))
    if n_rows == 0:
        return np.full((lb, n_cols), float(pad_value), dtype=np.float64), 0

    end_idx = (n_rows + int(origin)) if int(origin) < 0 else int(origin)
    end_idx = max(0, min(n_rows - 1, end_idx))
    seg_lo = 0

    if segment_id is not None:
        seg = np.asarray(segment_id).reshape(-1)
        if seg.shape[0] == n_rows:
            cur_seg = seg[end_idx]
            cur_valid = not (isinstance(cur_seg, (float, np.floating)) and not np.isfinite(float(cur_seg)))
            if cur_valid and (not isinstance(cur_seg, (int, np.integer)) or int(cur_seg) >= 0):
                lo = end_idx
                while lo > 0 and seg[lo - 1] == cur_seg:
                    lo -= 1
                seg_lo = lo
            else:
                seg_lo = end_idx
    else:
        # Respect all-NaN segment barriers automatically when explicit segment_id is absent.
        lo = end_idx
        while lo > 0 and bool(np.any(np.isfinite(mat[lo - 1]))):
            lo -= 1
        seg_lo = lo

    start_idx = max(seg_lo, end_idx - lb + 1)
    chunk = mat[start_idx : end_idx + 1]
    valid_rows = int(chunk.shape[0])
    if valid_rows >= lb:
        return chunk[-lb:].copy(), lb
    out = np.full((lb, n_cols), float(pad_value), dtype=np.float64)
    out[lb - valid_rows :] = chunk
    return out, valid_rows


def export_torch_linear(layer: Any) -> tuple[np.ndarray, np.ndarray]:
    """Export a PyTorch ``nn.Linear`` layer to NumPy ``(W_in_out, bias)`` for direct ``x @ W + b`` inference."""

    weight = layer.weight.detach().cpu().numpy().astype(np.float32, copy=True)
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D Linear.weight, got shape {weight.shape}")
    w_t = np.ascontiguousarray(weight.T)
    if getattr(layer, "bias", None) is not None:
        bias = layer.bias.detach().cpu().numpy().astype(np.float32, copy=True).reshape(-1)
    else:
        bias = np.zeros((w_t.shape[1],), dtype=np.float32)
    if bias.shape[0] != w_t.shape[1]:
        raise ValueError(f"Linear bias length {bias.shape[0]} != out_features {w_t.shape[1]}")
    return w_t, bias


def linear_forward(x: Any, weight_in_out: Any, bias: Any | None = None) -> np.ndarray:
    """Compute ``x @ weight_in_out + bias`` with explicit feature-dimension verification."""

    x_arr = np.asarray(x, dtype=np.float64)
    w_arr = np.asarray(weight_in_out, dtype=np.float64)
    if w_arr.ndim != 2:
        raise ValueError(f"weight_in_out must be 2D (in_features, out_features), got {w_arr.shape}")
    if x_arr.shape[-1] != w_arr.shape[0]:
        raise ValueError(
            f"Feature dim mismatch in linear_forward: x has last dim {x_arr.shape[-1]}, "
            f"expected {w_arr.shape[0]} (weight shape={w_arr.shape})"
        )
    out = x_arr @ w_arr
    if bias is not None:
        b_arr = np.asarray(bias, dtype=np.float64).reshape(-1)
        if b_arr.shape[0] != w_arr.shape[1]:
            raise ValueError(f"Bias dim {b_arr.shape[0]} != weight out dim {w_arr.shape[1]}")
        out = out + b_arr
    return out


def validate_feature_matrix(
    x: Any,
    *,
    expected_dim: int | None = None,
    name: str = "X",
    allow_nan: bool = False,
) -> np.ndarray:
    """Coerce ``x`` to 2D float64 and fail fast with a clear error on shape or finiteness mismatch."""

    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (N, D), got shape {arr.shape}")
    if expected_dim is not None and int(arr.shape[1]) != int(expected_dim):
        raise ValueError(
            f"{name} feature dimension mismatch: got {arr.shape[1]}, expected {int(expected_dim)}"
        )
    if not allow_nan and not bool(np.all(np.isfinite(arr))):
        bad = int(np.sum(~np.isfinite(arr)))
        raise ValueError(f"{name} contains {bad} non-finite values")
    return arr


def save_weights_npz(
    path: str | Path,
    weights: Mapping[str, Any],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save numeric weight arrays alongside JSON-encoded metadata without corrupting float array dtypes."""

    dst = Path(path)
    arrays: dict[str, np.ndarray] = {}
    for key, val in weights.items():
        k = str(key)
        if k == META_NPZ_KEY:
            raise ValueError(f"weight key {META_NPZ_KEY!r} is reserved for SDK metadata")
        arrays[k] = np.asarray(val, dtype=np.float32)
    if metadata is not None:
        raw_meta = json.dumps(dict(metadata), ensure_ascii=False, sort_keys=True).encode("utf-8")
        arrays[META_NPZ_KEY] = np.frombuffer(raw_meta, dtype=np.uint8).copy()
    np.savez(dst, **arrays)
    return dst


def load_weights_npz(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load ``(weights_dict, metadata_dict)`` saved by ``save_weights_npz`` cleanly."""

    weights: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {}
    with np.load(Path(path), allow_pickle=False) as data:
        for key in data.files:
            if key == META_NPZ_KEY:
                raw_bytes = np.asarray(data[key], dtype=np.uint8).tobytes()
                parsed = json.loads(raw_bytes.decode("utf-8"))
                if isinstance(parsed, dict):
                    metadata = parsed
            else:
                weights[key] = np.asarray(data[key], dtype=np.float64)
    return weights, metadata


__all__ = [
    "META_NPZ_KEY",
    "export_torch_linear",
    "linear_forward",
    "load_weights_npz",
    "save_weights_npz",
    "slice_segment_tail",
    "validate_feature_matrix",
]
'''


def generate_train_sdk_source() -> str:
    """Return the complete Python source for the self-contained ``ecogym_train_sdk.py`` helper module."""

    return _TRAIN_SDK_SOURCE


def install_train_sdk(target_dir: Path | str) -> Path:
    """Write read-only ``ecogym_train_sdk.py`` into ``target_dir`` for sandboxed training/inference."""

    dst_dir = Path(target_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    target = dst_dir / TRAIN_SDK_FILENAME
    if target.exists():
        with contextlib.suppress(OSError):
            os.chmod(target, 0o644)
    target.write_text(_TRAIN_SDK_SOURCE, encoding="utf-8")
    with contextlib.suppress(OSError):
        os.chmod(target, 0o444)
    return target


__all__ = [
    "TRAIN_SDK_FILENAME",
    "generate_train_sdk_source",
    "install_train_sdk",
]
