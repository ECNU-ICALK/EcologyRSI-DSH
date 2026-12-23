"""Content-addressed causal inference and training cache for model tools.

Entries are stored atomically under ``$ECOGYM_MODEL_CACHE_DIR/{infer,trained}/<sha[:2]>/<sha>.npz``
alongside ``<sha>.meta.json`` using ``allow_pickle=False`` exclusively.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

CACHE_KINDS: frozenset[str] = frozenset({"infer", "trained"})
_HEX_RE = re.compile(r"^[0-9a-f]{16,64}$")


def _sanitize_cache_meta(obj: Any) -> Any:
    """Recursively sanitize non-finite floats and NumPy scalars for strict JSON cache metadata."""

    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_cache_meta(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_cache_meta(v) for v in obj]
    return obj


def model_cache_root() -> Path:
    """Resolve the model-tool cache directory (``ECOGYM_MODEL_CACHE_DIR`` or ``$ECOGYM_HOME/model_cache``)."""

    configured = os.environ.get("ECOGYM_MODEL_CACHE_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    home = Path(os.environ.get("ECOGYM_HOME") or Path.home() / ".ecogym").expanduser()
    return home / "model_cache"


def canonical_hash(
    namespace: str,
    payload: Mapping[str, Any] | Any,
    arrays: Mapping[str, np.ndarray] | None = None,
) -> str:
    """Compute a deterministic SHA-256 hex digest over JSON metadata and NumPy arrays."""

    sha = hashlib.sha256()
    sha.update(f"ecogym.model-cache/1:{namespace}\n".encode())
    sha.update(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    if arrays:
        for name in sorted(arrays):
            arr = np.ascontiguousarray(np.asarray(arrays[name]))
            if arr.dtype == object:
                raise ValueError(f"object dtype arrays are forbidden in model cache ({name!r})")
            sha.update(f"\narray:{name}:{arr.dtype.str}:{arr.shape}\n".encode())
            sha.update(arr.tobytes())
    return sha.hexdigest()


class ModelCache:
    """Thread-safe, atomic, content-addressed cache for inference outputs and trained states."""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root).expanduser() if root is not None else model_cache_root()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._writes = 0

    def _validate(self, kind: str, key: str) -> tuple[Path, Path]:
        if kind not in CACHE_KINDS:
            raise ValueError(f"cache kind must be one of {sorted(CACHE_KINDS)}, got {kind!r}")
        if not isinstance(key, str) or not _HEX_RE.match(key):
            raise ValueError(f"invalid cache key {key!r}")
        bucket = self.root / kind / key[:2]
        return bucket / f"{key}.npz", bucket / f"{key}.meta.json"

    def make_key(
        self,
        kind: str,
        meta: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray] | None = None,
    ) -> str:
        if kind not in CACHE_KINDS:
            raise ValueError(f"cache kind must be one of {sorted(CACHE_KINDS)}, got {kind!r}")
        return canonical_hash(kind, meta, arrays)

    def get(self, kind: str, key: str) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
        """Load cached arrays and metadata; returns ``None`` on miss or corrupted entry."""

        npz_path, meta_path = self._validate(kind, key)
        if npz_path.is_symlink() or meta_path.is_symlink() or not npz_path.is_file() or not meta_path.is_file():
            with self._lock:
                self._misses += 1
            return None
        try:
            root_resolved = self.root.resolve()
            if not npz_path.resolve().is_relative_to(root_resolved) or not meta_path.resolve().is_relative_to(
                root_resolved
            ):
                raise PermissionError("cache entry escapes cache root")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("cache metadata is not a JSON object")
            arrays: dict[str, np.ndarray] = {}
            with np.load(npz_path, allow_pickle=False) as loaded:
                for name in loaded.files:
                    arr = loaded[name].copy()
                    if arr.dtype == object:
                        raise ValueError("object dtype array found in cache")
                    arrays[name] = arr
        except Exception:
            with self._lock:
                self._misses += 1
            return None
        with self._lock:
            self._hits += 1
        return arrays, meta

    def put(
        self,
        kind: str,
        key: str,
        arrays: Mapping[str, np.ndarray],
        meta: Mapping[str, Any] | None = None,
    ) -> Path:
        """Atomically persist arrays (``allow_pickle=False``) and JSON metadata."""

        npz_path, meta_path = self._validate(kind, key)
        clean_arrays: dict[str, np.ndarray] = {}
        for name, value in arrays.items():
            arr = np.asarray(value)
            if arr.dtype == object:
                raise ValueError(f"object dtype arrays are forbidden in model cache ({name!r})")
            clean_arrays[str(name)] = arr

        npz_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = f".{os.getpid()}-{threading.get_ident()}.tmp"
        tmp_npz = npz_path.with_name(f"{npz_path.name}{suffix}")
        tmp_meta = meta_path.with_name(f"{meta_path.name}{suffix}")
        try:
            with tmp_npz.open("wb") as handle:
                np.savez_compressed(handle, **clean_arrays)
            meta_obj = _sanitize_cache_meta(dict(meta or {}))
            meta_obj.setdefault("cache_key", key)
            meta_obj.setdefault("cache_kind", kind)
            tmp_meta.write_text(json.dumps(meta_obj, sort_keys=True, allow_nan=False), encoding="utf-8")
            os.replace(tmp_npz, npz_path)
            os.replace(tmp_meta, meta_path)
        finally:
            for leftover in (tmp_npz, tmp_meta):
                if leftover.exists():
                    with contextlib.suppress(OSError):
                        leftover.unlink()
        with self._lock:
            self._writes += 1
        return npz_path

    def clear(self, kind: str | None = None) -> int:
        kinds = [kind] if kind is not None else sorted(CACHE_KINDS)
        count = 0
        for item in kinds:
            if item not in CACHE_KINDS:
                raise ValueError(f"cache kind must be one of {sorted(CACHE_KINDS)}, got {item!r}")
            target = self.root / item
            if not target.is_dir():
                continue
            for path in target.rglob("*.npz"):
                try:
                    path.unlink()
                    count += 1
                except OSError:
                    pass
                meta = path.with_suffix(".meta.json")
                if meta.exists():
                    with contextlib.suppress(OSError):
                        meta.unlink()
        return count

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"hits": self._hits, "misses": self._misses, "writes": self._writes}


__all__ = [
    "CACHE_KINDS",
    "ModelCache",
    "canonical_hash",
    "model_cache_root",
]
