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
import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path

TRAIN_SDK_FILENAME = "ecogym_train_sdk.py"
TABPFN_CACHE_DIR_ENV = "TABPFN_MODEL_CACHE_DIR"
TABPFN_CKPT_PATH_ENV = "ECOGYM_TABPFN_CKPT_PATH"
_TABPFN_V2_REPO_SLUGS: tuple[str, ...] = (
    "Prior-Labs__TabPFN-v2-reg",
    "Prior-Labs__TabPFN-v2",
    "Prior-Labs__tabpfn-v2-regressor",
)
_TABPFN_25_REPO_SLUGS: tuple[str, ...] = (
    "Prior-Labs__tabpfn_2_5",
    "Prior-Labs__TabPFN-2.5",
)

_TRAIN_SDK_SOURCE = '''"""Read-only host-provided Mode B Track-2 custom trainer & sandbox_py inference SDK."""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

META_NPZ_KEY = "__ecogym_meta_json__"
TABPFN_CACHE_DIR_ENV = "TABPFN_MODEL_CACHE_DIR"
TABPFN_CKPT_PATH_ENV = "ECOGYM_TABPFN_CKPT_PATH"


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


def _safe_tabpfn_ckpt_in_dir(base_dir: Path, allowed_roots: tuple[Path, ...]) -> str | None:
    if not base_dir.is_dir() or base_dir.is_symlink():
        return None
    try:
        base_res = base_dir.resolve()
    except OSError:
        return None
    roots = (*allowed_roots, base_res)
    if base_res.parent.name == "snapshots" and base_res.parent.parent.name.startswith("models--"):
        try:
            roots = (*roots, base_res.parent.parent.resolve())
        except OSError:
            pass
    found: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(base_res, followlinks=False):
        bd = Path(dirpath)
        dirnames[:] = [d for d in sorted(dirnames) if not d.startswith(".") and not (bd / d).is_symlink()]
        for fname in sorted(filenames):
            if fname.startswith(".") or not fname.lower().endswith(".ckpt"):
                continue
            fp = bd / fname
            try:
                if fp.is_symlink():
                    target = fp.resolve(strict=True)
                    if not any(target.is_relative_to(r) for r in roots):
                        continue
                    st = target.stat()
                    if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                        found.append((fname.lower(), str(fp.parent.resolve() / fp.name)))
                else:
                    st = fp.lstat()
                    if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                        res_fp = fp.resolve()
                        if any(res_fp.is_relative_to(r) for r in roots):
                            found.append((fname.lower(), str(res_fp)))
            except (OSError, ValueError):
                continue
    if not found:
        return None
    reg = [p for nm, p in found if "regressor" in nm or "reg" in nm]
    return reg[0] if reg else found[0][1]


def resolve_acquired_tabpfn_ckpt(
    version: str = "v2",
    *,
    acquired_dir: str | Path | None = None,
) -> str | None:
    """Locate a local acquired TabPFN ``.ckpt`` file under ``ECOGYM_ACQUIRED_MODELS_DIR`` (offline-safe)."""

    is_25 = str(version or "v2").strip().lower() in ("2.5", "2_5", "v25", "tabpfn_25")
    env_ckpt = os.environ.get(TABPFN_CKPT_PATH_ENV, "").strip()
    if env_ckpt:
        ep = Path(env_ckpt).expanduser()
        nm_low = ep.name.lower()
        name_is_25 = any(tok in nm_low for tok in ("2.5", "2_5", "v25"))
        if name_is_25 == is_25 and ep.suffix.lower() == ".ckpt":
            try:
                st = ep.stat()
                if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                    return str(ep.parent.resolve() / ep.name)
            except OSError:
                pass
    raw_acq = (
        str(acquired_dir)
        if acquired_dir is not None
        else os.environ.get("ECOGYM_ACQUIRED_MODELS_DIR", "").strip()
    )
    if not raw_acq:
        return None
    acq_root = Path(raw_acq).expanduser()
    if not acq_root.is_dir() or acq_root.is_symlink():
        return None
    try:
        acq_res = acq_root.resolve()
    except OSError:
        return None
    allowed_list: list[Path] = [acq_res]
    hf_hub_raw = os.environ.get("HF_HUB_CACHE", "").strip()
    hf_home_raw = os.environ.get("HF_HOME", "").strip()
    hf_hub_p = (
        Path(hf_hub_raw).expanduser()
        if hf_hub_raw
        else ((Path(hf_home_raw).expanduser() if hf_home_raw else (Path.home() / ".cache" / "huggingface")) / "hub")
    )
    if hf_hub_p.is_dir():
        try:
            allowed_list.append(hf_hub_p.resolve())
        except OSError:
            pass
    allowed = tuple(allowed_list)
    slugs = (
        ("prior-labs__tabpfn_2_5", "prior-labs__tabpfn-2.5")
        if is_25
        else ("prior-labs__tabpfn-v2-reg", "prior-labs__tabpfn-v2", "prior-labs__tabpfn-v2-regressor")
    )
    try:
        children = sorted(acq_res.iterdir(), key=lambda p: p.name)
    except OSError:
        return None
    for slug in slugs:
        for child in children:
            cname = child.name.lower()
            if cname == slug or cname.startswith(slug + "@"):
                hit = _safe_tabpfn_ckpt_in_dir(child, allowed)
                if hit is not None:
                    return hit
    return None


def configure_offline_tabpfn_env(version: str = "v2") -> dict[str, str]:
    """Populate ``TABPFN_MODEL_CACHE_DIR`` and ``ECOGYM_TABPFN_CKPT_PATH`` when acquired weights exist."""

    exported: dict[str, str] = {}
    ckpt = resolve_acquired_tabpfn_ckpt(version=version)
    if ckpt:
        cache_dir = str(Path(ckpt).parent)
        os.environ.setdefault(TABPFN_CACHE_DIR_ENV, cache_dir)
        os.environ.setdefault(TABPFN_CKPT_PATH_ENV, ckpt)
        exported[TABPFN_CACHE_DIR_ENV] = os.environ[TABPFN_CACHE_DIR_ENV]
        exported[TABPFN_CKPT_PATH_ENV] = os.environ[TABPFN_CKPT_PATH_ENV]
    return exported


try:
    configure_offline_tabpfn_env("v2")
except Exception:
    pass


__all__ = [
    "META_NPZ_KEY",
    "TABPFN_CACHE_DIR_ENV",
    "TABPFN_CKPT_PATH_ENV",
    "configure_offline_tabpfn_env",
    "export_torch_linear",
    "linear_forward",
    "load_weights_npz",
    "resolve_acquired_tabpfn_ckpt",
    "save_weights_npz",
    "slice_segment_tail",
    "validate_feature_matrix",
]
'''


def _safe_ckpt_candidates_in_dir(base_dir: Path, allowed_roots: tuple[Path, ...]) -> list[tuple[str, Path]]:
    if not base_dir.is_dir() or base_dir.is_symlink():
        return []
    try:
        base_res = base_dir.resolve()
    except OSError:
        return []
    roots = (*allowed_roots, base_res)
    if base_res.parent.name == "snapshots" and base_res.parent.parent.name.startswith("models--"):
        with contextlib.suppress(OSError):
            roots = (*roots, base_res.parent.parent.resolve())
    found: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(base_res, followlinks=False):
        bd = Path(dirpath)
        dirnames[:] = [d for d in sorted(dirnames) if not d.startswith(".") and not (bd / d).is_symlink()]
        for fname in sorted(filenames):
            if fname.startswith(".") or not fname.lower().endswith(".ckpt"):
                continue
            fp = bd / fname
            try:
                if fp.is_symlink():
                    target = fp.resolve(strict=True)
                    if not any(target.is_relative_to(r) for r in roots):
                        continue
                    st = target.stat()
                    if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                        found.append((fname.lower(), fp.parent.resolve() / fp.name))
                else:
                    st = fp.lstat()
                    if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                        res_fp = fp.resolve()
                        if any(res_fp.is_relative_to(r) for r in roots):
                            found.append((fname.lower(), res_fp))
            except (OSError, ValueError):
                continue
    return found


def resolve_acquired_tabpfn_paths(
    acquired_dir: Path | str | None = None,
    *,
    version: str = "v2",
) -> tuple[Path | None, Path | None]:
    """Locate ``(cache_dir, ckpt_path)`` for acquired TabPFN weights under ``acquired_dir``.

    Allows regular ``.ckpt`` files and valid resolved symlinks staying within ``acquired_dir`` or
    the HuggingFace hub cache root; rejects symlinks escaping outside those roots.
    """

    raw_acq = (
        str(acquired_dir).strip()
        if acquired_dir is not None
        else os.environ.get("ECOGYM_ACQUIRED_MODELS_DIR", "").strip()
    )
    if not raw_acq:
        return None, None
    acq_root = Path(raw_acq).expanduser()
    if not acq_root.is_dir() or acq_root.is_symlink():
        return None, None
    try:
        acq_res = acq_root.resolve()
    except OSError:
        return None, None
    allowed_list: list[Path] = [acq_res]
    hf_hub_raw = os.environ.get("HF_HUB_CACHE", "").strip()
    hf_home_raw = os.environ.get("HF_HOME", "").strip()
    hf_hub_p = (
        Path(hf_hub_raw).expanduser()
        if hf_hub_raw
        else ((Path(hf_home_raw).expanduser() if hf_home_raw else (Path.home() / ".cache" / "huggingface")) / "hub")
    )
    if hf_hub_p.is_dir():
        with contextlib.suppress(OSError):
            allowed_list.append(hf_hub_p.resolve())
    allowed = tuple(allowed_list)

    is_25 = str(version or "v2").strip().lower() in ("2.5", "2_5", "v25", "tabpfn_25")
    slugs_low = tuple(s.lower() for s in (_TABPFN_25_REPO_SLUGS if is_25 else _TABPFN_V2_REPO_SLUGS))
    repo_lows = (
        ("prior-labs/tabpfn_2_5", "prior-labs/tabpfn-2.5")
        if is_25
        else ("prior-labs/tabpfn-v2-reg", "prior-labs/tabpfn-v2", "prior-labs/tabpfn-v2-regressor")
    )

    candidate_dirs: list[Path] = []
    reg_path = acq_res / "registry.json"
    if reg_path.is_file() and not reg_path.is_symlink():
        with contextlib.suppress(OSError, ValueError):
            data = json.loads(reg_path.read_text(encoding="utf-8"))
            models = data.get("models") if isinstance(data, dict) else None
            if isinstance(models, dict):
                for entry in models.values():
                    if not isinstance(entry, dict):
                        continue
                    rid = str(entry.get("repo_id") or "").strip().lower()
                    if rid not in repo_lows:
                        continue
                    rel_p = str(entry.get("rel_path") or "").strip()
                    if (
                        rel_p
                        and not rel_p.startswith(("/", "\\"))
                        and "\\" not in rel_p
                        and ".." not in Path(rel_p).parts
                    ):
                        candidate_dirs.append(acq_res / rel_p)
                    lp = str(entry.get("local_path") or "").strip()
                    if lp:
                        candidate_dirs.append(Path(lp).expanduser())
    with contextlib.suppress(OSError):
        children = sorted(acq_res.iterdir(), key=lambda p: p.name)
        for slug in slugs_low:
            for child in children:
                cname = child.name.lower()
                if cname == slug or cname.startswith(slug + "@"):
                    candidate_dirs.append(child)

    seen_dirs: set[Path] = set()
    for cand in candidate_dirs:
        if not cand.is_dir() or cand.is_symlink():
            continue
        try:
            cand_res = cand.resolve()
        except OSError:
            continue
        if cand_res in seen_dirs:
            continue
        if not any(cand_res.is_relative_to(r) for r in allowed):
            continue
        seen_dirs.add(cand_res)
        ckpts = _safe_ckpt_candidates_in_dir(cand_res, allowed)
        if ckpts:
            reg = [p for nm, p in ckpts if "regressor" in nm or "reg" in nm]
            chosen = reg[0] if reg else ckpts[0][1]
            return chosen.parent, chosen
    return None, None


def enrich_offline_tabpfn_env(env: Mapping[str, str]) -> dict[str, str]:
    """Export ``TABPFN_MODEL_CACHE_DIR`` and ``ECOGYM_TABPFN_CKPT_PATH`` when acquired TabPFN weights exist."""

    out = dict(env)
    acq_dir = out.get("ECOGYM_ACQUIRED_MODELS_DIR", "").strip()
    if not acq_dir:
        return out
    cache_dir, ckpt_path = resolve_acquired_tabpfn_paths(acq_dir, version="v2")
    if cache_dir is None:
        cache_dir, ckpt_path = resolve_acquired_tabpfn_paths(acq_dir, version="2.5")
    if cache_dir is not None and not out.get(TABPFN_CACHE_DIR_ENV):
        out[TABPFN_CACHE_DIR_ENV] = str(cache_dir)
    if ckpt_path is not None and not out.get(TABPFN_CKPT_PATH_ENV):
        out[TABPFN_CKPT_PATH_ENV] = str(ckpt_path)
    return out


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
    "TABPFN_CACHE_DIR_ENV",
    "TABPFN_CKPT_PATH_ENV",
    "TRAIN_SDK_FILENAME",
    "enrich_offline_tabpfn_env",
    "generate_train_sdk_source",
    "install_train_sdk",
    "resolve_acquired_tabpfn_paths",
]
