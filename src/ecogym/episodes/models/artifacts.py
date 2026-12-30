"""Immutable pickle-free model artifact store, manifest validation, and portable harness bundles.

Artifacts live under ``$ECOGYM_MODEL_ARTIFACT_DIR/<digest>/`` (default ``$ECOGYM_HOME/model_artifacts``).
Pickle formats (``.pkl``, ``.pickle``, ``.pt``, ``.pth``, ``.ckpt``, ``.joblib``) are strictly forbidden.
Only ``.safetensors``, ``.cbm``, ``.ubj``, ``.lgb``, ``.onnx``, and ``.npz`` (``allow_pickle=False``)
are accepted.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import copy
import hashlib
import io
import json
import os
import re
import shutil
import stat
import struct
import tarfile
import tempfile
import threading
import zipfile
import zlib
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ...harness import Harness, HarnessError, content_files
from ...harness import resolve as resolve_harness
from ...harness import store as store_harness
from ...kernel.canonical import jsonable
from .catalog import ALL_MODEL_TOOLS, MODEL_CATALOG

ARTIFACT_SCHEMA = "ecogym.model-artifact/1"
MODEL_TOOLS_MANIFEST_SCHEMA = "ecogym.model-tools/1"
BUNDLE_SCHEMA = "ecogym.harness-bundle/1"
MODEL_TOOLS_RELPATH = "template/model_tools.json"
MAX_STAGE_STANDALONE = "calibration_fit_prefix"
TRAINER_SOURCE_FILENAME = "trainer_source.py"
MODEL_DEF_FILENAME = "model_def.py"
MAX_TRAINER_SOURCE_BYTES = 1_048_576  # 1 MiB cap for archived read-only trainer source
MAX_MODEL_DEF_BYTES = 1_048_576  # 1 MiB cap for archived read-only Track-2 model_def.py
_MAX_TRAINER_SOURCE_BYTES = MAX_TRAINER_SOURCE_BYTES
_MAX_OPTIMIZATION_NOTE_CHARS = 1000
_MAX_ACQUIRED_PROVENANCE_ITEMS = 64
VALID_INFERENCE_TRACKS: frozenset[str] = frozenset({"onnx", "sandbox_py", "builtin"})
VALID_DEVICES_USED: frozenset[str] = frozenset({"cuda", "mps", "cpu"})

ALLOWED_WEIGHT_SUFFIXES: frozenset[str] = frozenset({
    ".safetensors",
    ".cbm",
    ".ubj",
    ".lgb",
    ".onnx",
    ".npz",
})
ALLOWED_EXTRA_SUFFIXES: frozenset[str] = ALLOWED_WEIGHT_SUFFIXES | frozenset({".json"})
_VERIFY_CACHE_MAX = 256
FORBIDDEN_WEIGHT_SUFFIXES: frozenset[str] = frozenset({
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".ckpt",
    ".joblib",
    ".dill",
    ".bin",
})

_DIGEST_RE = re.compile(r"^[0-9a-f]{8,64}$")
_ALIAS_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")
_KIND_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,63}$")
_CUSTOM_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_MAX_SAFETENSORS_HEADER = 64 * 1024 * 1024  # 64 MB safety cap

_DTYPE_TO_ST: dict[str, tuple[str, str]] = {
    "float64": ("F64", "<f8"),
    "float32": ("F32", "<f4"),
    "float16": ("F16", "<f2"),
    "int64": ("I64", "<i8"),
    "int32": ("I32", "<i4"),
    "int16": ("I16", "<i2"),
    "int8": ("I8", "|i1"),
    "uint64": ("U64", "<u8"),
    "uint32": ("U32", "<u4"),
    "uint16": ("U16", "<u2"),
    "uint8": ("U8", "|u1"),
    "bool": ("BOOL", "|b1"),
}
_ST_TO_DTYPE: dict[str, str] = {st: np_dt for (_, (st, np_dt)) in _DTYPE_TO_ST.items()}


class ArtifactError(ValueError):
    """Raised when an artifact or manifest fails schema, integrity, or security checks."""


def _safe_rmtree_child(path: Path | None, root: Path) -> None:
    """Safely remove ``path`` ONLY if it is a strict child directory strictly inside ``root``.

    Never removes ``None``, ``root`` itself, ``Path()``/CWD, or any path outside ``root``.
    """

    if path is None:
        return
    resolved_root = Path(root).resolve()
    resolved_path = Path(path).resolve()
    if resolved_path == resolved_root or not resolved_path.is_relative_to(resolved_root):
        raise ArtifactError(f"refusing to delete path {resolved_path} outside {resolved_root}")
    if resolved_path.exists():
        shutil.rmtree(resolved_path, ignore_errors=True)


def artifact_store_root() -> Path:
    """Resolve the model artifact root (``ECOGYM_MODEL_ARTIFACT_DIR`` or ``$ECOGYM_HOME/model_artifacts``)."""

    configured = os.environ.get("ECOGYM_MODEL_ARTIFACT_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    home = Path(os.environ.get("ECOGYM_HOME") or Path.home() / ".ecogym").expanduser()
    return home / "model_artifacts"


def _validate_weight_filename(filename: str) -> str:
    clean = str(filename).strip()
    if not clean or "/" in clean or "\\" in clean or clean in (".", "..") or ".." in clean:
        raise ArtifactError(f"invalid weights filename {filename!r}")
    suffix = Path(clean).suffix.lower()
    if suffix in FORBIDDEN_WEIGHT_SUFFIXES or suffix not in ALLOWED_WEIGHT_SUFFIXES:
        raise ArtifactError(
            f"forbidden weight format {suffix or '(none)'!r}; allowed: {sorted(ALLOWED_WEIGHT_SUFFIXES)}"
        )
    return clean


def _validate_extra_filename(filename: str, primary_filename: str) -> str:
    clean = str(filename).strip()
    if not clean or "/" in clean or "\\" in clean or clean in (".", "..") or ".." in clean:
        raise ArtifactError(f"invalid extra artifact filename {filename!r}")
    if clean in ("manifest.json", primary_filename, TRAINER_SOURCE_FILENAME, MODEL_DEF_FILENAME):
        raise ArtifactError(f"extra artifact filename {clean!r} collides with reserved file")
    suffix = Path(clean).suffix.lower()
    if suffix in FORBIDDEN_WEIGHT_SUFFIXES or suffix not in ALLOWED_EXTRA_SUFFIXES:
        raise ArtifactError(
            f"forbidden extra artifact file format {suffix or '(none)'!r}; allowed: {sorted(ALLOWED_EXTRA_SUFFIXES)}"
        )
    return clean


def _tensor_schema_of(tensors: Mapping[str, np.ndarray], *, max_keys: int = 64) -> dict[str, dict[str, Any]]:
    schema: dict[str, dict[str, Any]] = {}
    for name in sorted(tensors)[:max_keys]:
        arr = np.asarray(tensors[name])
        schema[str(name)] = {"shape": [int(d) for d in arr.shape], "dtype": str(arr.dtype)}
    return schema


def save_safetensors(
    path: Path | str,
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write a spec-compliant SafeTensors file using pure NumPy (zero pickle, zero extra deps)."""

    target = Path(path)
    if target.suffix.lower() != ".safetensors":
        raise ArtifactError(f"save_safetensors requires a .safetensors path, got {target.name!r}")

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = np.asarray(tensors[name])
        if arr.dtype == object:
            raise ArtifactError(f"object dtype tensor {name!r} is forbidden in SafeTensors")
        dtype_name = arr.dtype.name
        if dtype_name not in _DTYPE_TO_ST:
            raise ArtifactError(f"unsupported SafeTensors dtype {dtype_name!r} for tensor {name!r}")
        st_code, le_dtype = _DTYPE_TO_ST[dtype_name]
        raw = np.ascontiguousarray(arr, dtype=le_dtype).tobytes()
        end = offset + len(raw)
        header[str(name)] = {
            "dtype": st_code,
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        with tmp.open("wb") as stream:
            stream.write(struct.pack("<Q", len(header_bytes)))
            stream.write(header_bytes)
            for chunk in chunks:
                stream.write(chunk)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
    return target


def load_safetensors(path: Path | str) -> dict[str, np.ndarray]:
    """Read a SafeTensors file safely using pure NumPy (zero pickle)."""

    source = Path(path)
    data = source.read_bytes()
    if len(data) < 8:
        raise ArtifactError(f"{source.name}: truncated SafeTensors file")
    header_len = struct.unpack("<Q", data[:8])[0]
    if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER or 8 + header_len > len(data):
        raise ArtifactError(f"{source.name}: invalid SafeTensors header length ({header_len})")
    try:
        header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ArtifactError(f"{source.name}: malformed SafeTensors JSON header: {exc}") from None
    if not isinstance(header, dict):
        raise ArtifactError(f"{source.name}: SafeTensors header must be a JSON object")

    payload_start = 8 + header_len
    payload_len = len(data) - payload_start
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ArtifactError(f"{source.name}: invalid tensor entry {name!r}")
        st_code = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if st_code not in _ST_TO_DTYPE:
            raise ArtifactError(f"{source.name}: unsupported SafeTensors dtype {st_code!r}")
        if not isinstance(shape, list) or any(not isinstance(d, int) or d < 0 for d in shape):
            raise ArtifactError(f"{source.name}: invalid shape {shape!r} for {name!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(v, int) for v in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > payload_len
        ):
            raise ArtifactError(f"{source.name}: out-of-bounds offsets {offsets!r} for {name!r}")
        np_dt = np.dtype(_ST_TO_DTYPE[st_code])
        expected_elems = 1
        for dim in shape:
            expected_elems *= dim
        expected_bytes = expected_elems * np_dt.itemsize
        if (offsets[1] - offsets[0]) != expected_bytes:
            raise ArtifactError(
                f"{source.name}: byte size mismatch for {name!r}: "
                f"got {offsets[1] - offsets[0]}, expected {expected_bytes}"
            )
        buf = memoryview(data)[payload_start + offsets[0] : payload_start + offsets[1]]
        tensors[name] = np.frombuffer(buf, dtype=np_dt).reshape(tuple(shape)).copy()
    return tensors


def load_weight_tensors(path: Path | str) -> dict[str, np.ndarray]:
    """Load raw NumPy tensors from a verified ``.safetensors`` or ``.npz`` artifact file."""

    source = Path(path)
    _validate_weight_filename(source.name)
    suffix = source.suffix.lower()
    if suffix == ".safetensors":
        return load_safetensors(source)
    if suffix == ".npz":
        out: dict[str, np.ndarray] = {}
        try:
            with np.load(source, allow_pickle=False) as loaded:
                for name in loaded.files:
                    arr = loaded[name].copy()
                    if arr.dtype == object:
                        raise ArtifactError(f"{source.name}: object dtype array {name!r} is forbidden")
                    out[name] = arr
        except ArtifactError:
            raise
        except (ValueError, EOFError, zipfile.BadZipFile, OSError) as exc:
            raise ArtifactError(f"{source.name}: invalid or pickled .npz archive ({exc})") from None
        return out
    raise ArtifactError(
        f"cannot load raw tensors directly from native format {suffix!r}; use predict_artifact() instead"
    )


def _sha256_file(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1 << 20)
            if not block:
                break
            sha.update(block)
    return sha.hexdigest()


def _normalize_python_source(
    source: str | bytes | bytearray | Path | None,
    *,
    label: str,
    max_bytes: int,
    check_syntax: bool = False,
) -> bytes | None:
    """Validate and normalize optional Python source into UTF-8 bytes."""

    if source is None:
        return None
    if isinstance(source, Path):
        if source.is_symlink() or not source.is_file():
            raise ArtifactError(f"{label} file {source} is not a regular file")
        st = source.lstat()
        if st.st_size > max_bytes:
            raise ArtifactError(f"{label} file exceeds {max_bytes} bytes ({st.st_size})")
        raw = source.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        if len(raw) > max_bytes:
            raise ArtifactError(f"{label} exceeds {max_bytes} bytes ({len(raw)})")
    elif isinstance(source, str):
        raw = source.encode("utf-8")
        if len(raw) > max_bytes:
            raise ArtifactError(f"{label} exceeds {max_bytes} bytes ({len(raw)})")
    else:
        raise ArtifactError(f"{label} must be str, bytes, Path, or None, got {type(source).__name__}")
    if not raw:
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ArtifactError(f"{label} must be valid UTF-8 text: {exc}") from None
    if check_syntax:
        try:
            ast.parse(text, filename=f"{label}.py")
        except SyntaxError as exc:
            raise ArtifactError(f"{label} has invalid Python syntax: {exc}") from None
    return raw


def _normalize_trainer_source(trainer_source: str | bytes | bytearray | Path | None) -> bytes | None:
    """Validate and normalize optional custom trainer source into UTF-8 bytes (non-weight metadata)."""

    return _normalize_python_source(
        trainer_source, label="trainer_source", max_bytes=_MAX_TRAINER_SOURCE_BYTES, check_syntax=False
    )


def _normalize_model_def(model_def: str | bytes | bytearray | Path | None) -> bytes | None:
    """Validate and normalize optional Track-2 ``model_def.py`` source into UTF-8 bytes."""

    return _normalize_python_source(
        model_def, label="model_def", max_bytes=MAX_MODEL_DEF_BYTES, check_syntax=True
    )


def _resolve_inference_track(
    inference_track: str | None,
    *,
    weights_filename: str,
    has_model_def: bool,
) -> str:
    if inference_track is None or not str(inference_track).strip():
        if has_model_def:
            return "sandbox_py"
        if Path(weights_filename).suffix.lower() == ".onnx":
            return "onnx"
        return "builtin"
    clean = str(inference_track).strip().lower()
    if clean not in VALID_INFERENCE_TRACKS:
        raise ArtifactError(
            f"invalid inference_track {inference_track!r}; expected one of {sorted(VALID_INFERENCE_TRACKS)}"
        )
    if clean == "sandbox_py" and not has_model_def:
        raise ArtifactError("inference_track='sandbox_py' requires model_def source (model_def.py)")
    if clean == "onnx" and Path(weights_filename).suffix.lower() != ".onnx":
        raise ArtifactError(
            f"inference_track='onnx' requires a .onnx primary weights file, got {weights_filename!r}"
        )
    return clean


def _normalize_device_used(device_used: str | None) -> str:
    clean = str(device_used or "").strip().lower()
    if not clean:
        return ""
    if clean not in VALID_DEVICES_USED:
        raise ArtifactError(
            f"invalid device_used {device_used!r}; expected one of {sorted(VALID_DEVICES_USED)} or empty"
        )
    return clean


def _normalize_acquired_models(items: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Validate and canonicalize optional acquired pretrained model provenance records."""

    if items is None:
        return []
    if isinstance(items, (str, bytes, bytearray, Mapping)) or not isinstance(items, Sequence):
        raise ArtifactError("acquired_models must be a sequence of JSON-object mappings or None")
    raw_list = list(items)
    if len(raw_list) > _MAX_ACQUIRED_PROVENANCE_ITEMS:
        raise ArtifactError(f"acquired_models exceeds maximum entries ({_MAX_ACQUIRED_PROVENANCE_ITEMS})")
    cleaned: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for entry in raw_list:
        if not isinstance(entry, Mapping):
            raise ArtifactError(f"acquired_models entry must be a mapping, got {type(entry).__name__}")
        obj = jsonable(dict(entry))
        if not isinstance(obj, dict) or not obj:
            raise ArtifactError("acquired_models entry must be a non-empty JSON object")
        canon = json.dumps(obj, sort_keys=True, separators=(",", ":"))
        if canon not in seen_keys:
            seen_keys.add(canon)
            cleaned.append(obj)
    cleaned.sort(key=lambda d: (str(d.get("repo_id", "")), str(d.get("revision", "")), json.dumps(d, sort_keys=True)))
    return cleaned


def _normalize_acquired_packages(items: Sequence[str] | None) -> list[str]:
    """Validate and canonicalize optional acquired PyPI package provenance strings."""

    if items is None:
        return []
    if isinstance(items, (str, bytes, bytearray)) or not isinstance(items, Sequence):
        raise ArtifactError("acquired_packages must be a sequence of strings or None")
    raw_list = list(items)
    if len(raw_list) > _MAX_ACQUIRED_PROVENANCE_ITEMS:
        raise ArtifactError(f"acquired_packages exceeds maximum entries ({_MAX_ACQUIRED_PROVENANCE_ITEMS})")
    cleaned: set[str] = set()
    for item in raw_list:
        if not isinstance(item, str):
            raise ArtifactError(f"acquired_packages entry must be a string, got {type(item).__name__}")
        text = item.strip()
        if text:
            cleaned.add(text)
    return sorted(cleaned)


class ArtifactStore:
    """Content-addressed, immutable, pickle-free store for trained standalone model artifacts."""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root).expanduser() if root is not None else artifact_store_root()
        self._verify_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._verify_cache: collections.OrderedDict[str, tuple[tuple[Any, ...], dict[str, Any]]] = (
            collections.OrderedDict()
        )

    def _resolve_dir(self, digest: str) -> Path:
        ref = str(digest).strip().lower()
        if not _DIGEST_RE.match(ref):
            raise ArtifactError(f"invalid artifact digest {digest!r}")
        exact = self.root / ref
        if exact.is_dir() and not exact.is_symlink():
            return exact
        if not self.root.is_dir():
            raise ArtifactError(f"artifact {digest!r} not found")
        matches = sorted(
            item for item in self.root.glob(f"{ref}*")
            if item.is_dir() and not item.is_symlink() and not item.name.endswith(".tmp")
        )
        if len(matches) != 1:
            raise ArtifactError(f"artifact {digest!r} matches {len(matches)} stored artifacts")
        return matches[0]

    def artifact_dir(self, digest: str) -> Path:
        return self._resolve_dir(digest)

    def weights_path(self, digest: str) -> Path:
        target = self._resolve_dir(digest)
        manifest = self._read_manifest(target)
        wf = _validate_weight_filename(str(manifest.get("weights_file", "")))
        return target / wf

    def _read_manifest(self, target: Path) -> dict[str, Any]:
        manifest_path = target / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise ArtifactError(f"artifact {target.name}: missing manifest.json")
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ArtifactError(f"artifact {target.name}: unreadable manifest.json ({exc})") from None
        if not isinstance(data, dict):
            raise ArtifactError(f"artifact {target.name}: manifest.json must be a JSON object")
        return data

    def save(
        self,
        *,
        name: str,
        kind: str,
        trainer: str,
        weights: Path | str | bytes | Mapping[str, np.ndarray],
        weights_filename: str | None = None,
        extra_files: Sequence[Path | str] | Mapping[str, Path | str | bytes] | None = None,
        config: Mapping[str, Any] | None = None,
        train_tasks: Sequence[str] = (),
        max_stage: str = MAX_STAGE_STANDALONE,
        feature_schema: Mapping[str, Any] | None = None,
        code_digest: str = "",
        metrics: Mapping[str, Any] | None = None,
        trainer_source: str | bytes | bytearray | Path | None = None,
        model_def: str | bytes | bytearray | Path | None = None,
        inference_track: str | None = None,
        device_used: str = "",
        parent_artifact_digest: str = "",
        optimization_note: str = "",
        acquired_models: Sequence[Mapping[str, Any]] | None = None,
        acquired_packages: Sequence[str] | None = None,
        created_by_run: str = "",
        created_by_gen: int = 0,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Save a verified pickle-free model artifact atomically and return its manifest."""

        clean_name = str(name).strip()
        if not clean_name:
            raise ArtifactError("artifact name must be non-empty")
        clean_kind = str(kind).strip()
        if not clean_kind or not _KIND_RE.match(clean_kind):
            raise ArtifactError(f"invalid artifact kind {kind!r}; expected identifier matching {_KIND_RE.pattern}")
        clean_trainer = str(trainer).strip()
        if not clean_trainer:
            raise ArtifactError("artifact trainer must be non-empty")
        clean_stage = str(max_stage).strip()
        if not clean_stage:
            raise ArtifactError("artifact max_stage must be non-empty")
        clean_parent = str(parent_artifact_digest or "").strip().lower()
        if clean_parent and not _DIGEST_RE.match(clean_parent):
            raise ArtifactError(f"invalid parent_artifact_digest {parent_artifact_digest!r}")
        clean_opt_note = " ".join(str(optimization_note or "").split())[:_MAX_OPTIMIZATION_NOTE_CHARS]
        trainer_src_bytes = _normalize_trainer_source(trainer_source)
        model_def_bytes = _normalize_model_def(model_def)
        clean_device_used = _normalize_device_used(device_used)
        norm_acquired_models = _normalize_acquired_models(acquired_models)
        norm_acquired_packages = _normalize_acquired_packages(acquired_packages)

        self.root.mkdir(parents=True, exist_ok=True)
        staging: Path | None = Path(tempfile.mkdtemp(prefix="artifact-", suffix=".tmp", dir=self.root))
        try:
            if isinstance(weights, Mapping):
                wf = _validate_weight_filename(weights_filename or "weights.safetensors")
                dest = staging / wf
                if dest.suffix.lower() == ".safetensors":
                    save_safetensors(dest, weights)
                elif dest.suffix.lower() == ".npz":
                    clean_arrays = {}
                    for k, v in weights.items():
                        arr = np.asarray(v)
                        if arr.dtype == object:
                            raise ArtifactError(f"object dtype array {k!r} is forbidden")
                        clean_arrays[str(k)] = arr
                    with dest.open("wb") as stream:
                        np.savez_compressed(stream, **clean_arrays)
                else:
                    raise ArtifactError(f"tensor mapping cannot be saved with suffix {dest.suffix!r}")
            elif isinstance(weights, (bytes, bytearray)):
                if not weights_filename:
                    raise ArtifactError("weights_filename is required when passing raw weight bytes")
                wf = _validate_weight_filename(weights_filename)
                dest = staging / wf
                dest.write_bytes(bytes(weights))
            else:
                src = Path(weights)
                if not src.is_file() or src.is_symlink():
                    raise ArtifactError(f"weights source {src} is not a regular file")
                wf = _validate_weight_filename(weights_filename or src.name)
                dest = staging / wf
                shutil.copyfile(src, dest)

            tensor_schema: dict[str, dict[str, Any]] = {}
            if dest.suffix.lower() in (".safetensors", ".npz"):
                loaded_tensors = load_weight_tensors(dest)
                tensor_schema = _tensor_schema_of(loaded_tensors)

            extra_sha_map: dict[str, str] = {}
            if extra_files:
                entries: list[tuple[str, Path | str | bytes]] = []
                if isinstance(extra_files, Mapping):
                    for ename, eval_src in extra_files.items():
                        entries.append((str(ename), eval_src))
                else:
                    for item in extra_files:
                        p = Path(item)
                        entries.append((p.name, p))
                for raw_ename, eval_src in sorted(entries, key=lambda kv: kv[0]):
                    ename = _validate_extra_filename(raw_ename, wf)
                    edest = staging / ename
                    if isinstance(eval_src, (bytes, bytearray)):
                        edest.write_bytes(bytes(eval_src))
                    else:
                        esrc = Path(eval_src)
                        if not esrc.is_file() or esrc.is_symlink():
                            raise ArtifactError(f"extra artifact file {esrc} is not a regular file")
                        shutil.copyfile(esrc, edest)
                    if edest.suffix.lower() in (".safetensors", ".npz"):
                        load_weight_tensors(edest)
                    elif edest.suffix.lower() == ".json":
                        try:
                            json.loads(edest.read_text(encoding="utf-8"))
                        except ValueError as exc:
                            raise ArtifactError(f"extra JSON artifact file {ename!r} is invalid: {exc}") from None
                    extra_sha_map[ename] = _sha256_file(edest)

            trainer_source_sha = ""
            if trainer_src_bytes is not None:
                ts_dest = staging / TRAINER_SOURCE_FILENAME
                ts_dest.write_bytes(trainer_src_bytes)
                os.chmod(ts_dest, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
                trainer_source_sha = _sha256_file(ts_dest)

            model_def_sha = ""
            if model_def_bytes is not None:
                md_dest = staging / MODEL_DEF_FILENAME
                md_dest.write_bytes(model_def_bytes)
                os.chmod(md_dest, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
                model_def_sha = _sha256_file(md_dest)

            resolved_track = _resolve_inference_track(
                inference_track,
                weights_filename=wf,
                has_model_def=bool(model_def_sha),
            )

            weights_sha = _sha256_file(dest)
            tasks_list = sorted({str(t) for t in train_tasks if str(t).strip()})
            cfg_dict = dict(config or {})
            schema_dict = dict(feature_schema or {})
            metrics_dict = jsonable(dict(metrics or {}))
            created_ts = created_at or datetime.now(UTC).isoformat()

            identity_payload: dict[str, Any] = {
                "schema": ARTIFACT_SCHEMA,
                "name": clean_name,
                "kind": clean_kind,
                "trainer": clean_trainer,
                "config": cfg_dict,
                "train_tasks": tasks_list,
                "max_stage": clean_stage,
                "feature_schema": schema_dict,
                "weights_file": wf,
                "weights_sha256": weights_sha,
                "code_digest": str(code_digest),
            }
            if extra_sha_map:
                identity_payload["extra_files"] = extra_sha_map
            if trainer_source_sha:
                identity_payload["trainer_source_file"] = TRAINER_SOURCE_FILENAME
                identity_payload["trainer_source_sha256"] = trainer_source_sha
            if model_def_sha:
                identity_payload["model_def_file"] = MODEL_DEF_FILENAME
                identity_payload["model_def_sha256"] = model_def_sha
            if clean_parent:
                identity_payload["parent_artifact_digest"] = clean_parent
            if clean_opt_note:
                identity_payload["optimization_note"] = clean_opt_note
            if norm_acquired_models:
                identity_payload["acquired_models"] = norm_acquired_models
            if norm_acquired_packages:
                identity_payload["acquired_packages"] = norm_acquired_packages
            digest = hashlib.sha256(
                b"ecogym.model-artifact/1\n"
                + json.dumps(identity_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()

            manifest: dict[str, Any] = {
                "schema": ARTIFACT_SCHEMA,
                "digest": digest,
                **identity_payload,
                "inference_track": resolved_track,
                "metrics": metrics_dict,
                "created_by_run": str(created_by_run),
                "created_by_gen": int(created_by_gen),
                "created_at": created_ts,
            }
            if clean_device_used:
                manifest["device_used"] = clean_device_used
            if tensor_schema:
                manifest["tensor_schema"] = tensor_schema
            (staging / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

            target = self.root / digest
            if not target.exists():
                try:
                    staging.rename(target)
                    staging = None
                except OSError:
                    pass
            return self._read_manifest(target)
        finally:
            _safe_rmtree_child(staging, self.root)

    def get(self, digest: str) -> dict[str, Any] | None:
        """Return artifact manifest for ``digest`` (full or unique prefix), or ``None`` if absent."""

        try:
            target = self._resolve_dir(digest)
            return self._read_manifest(target)
        except ArtifactError:
            return None

    def list(self) -> list[dict[str, Any]]:
        """List all stored artifact manifests sorted newest-first."""

        if not self.root.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for entry in sorted(self.root.iterdir()):
            if not entry.is_dir() or entry.is_symlink() or entry.name.endswith(".tmp"):
                continue
            try:
                manifest = self._read_manifest(entry)
                if manifest.get("schema") == ARTIFACT_SCHEMA:
                    items.append(manifest)
            except ArtifactError:
                continue
        items.sort(key=lambda m: (str(m.get("created_at", "")), str(m.get("digest", ""))), reverse=True)
        return items

    def update_metrics(self, digest: str, metrics: Mapping[str, Any]) -> dict[str, Any]:
        """Atomically persist additional evaluation metrics onto an existing artifact's manifest.

        ``metrics`` is intentionally excluded from the immutable identity digest, so updating it
        preserves the artifact's content address and integrity checks.
        """

        with self._metrics_lock:
            info = self.verify(digest, require_prefix_stage=False)
            target = Path(info["weights_path"]).parent
            manifest = dict(info["manifest"])
            merged_metrics = jsonable(dict(manifest.get("metrics") or {}))
            merged_metrics.update(jsonable(dict(metrics)))
            manifest["metrics"] = merged_metrics
            manifest_path = target / "manifest.json"
            tmp = target / f".manifest.{os.getpid()}-{threading.get_ident()}.tmp"
            try:
                tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                os.replace(tmp, manifest_path)
                with self._verify_lock:
                    self._verify_cache.pop(target.name, None)
            finally:
                if tmp.exists():
                    with contextlib.suppress(OSError):
                        tmp.unlink()
            return self._read_manifest(target)

    @staticmethod
    def _file_stamp(path: Path) -> tuple[int, int, int, int] | None:
        try:
            st = path.lstat()
        except OSError:
            return None
        if not stat.S_ISREG(st.st_mode):
            return None
        return (int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_size), int(st.st_ino))

    def verify(
        self,
        digest: str,
        *,
        allowed_tasks: Iterable[str] | None = None,
        forbidden_tasks: Iterable[str] | None = None,
        require_prefix_stage: bool = True,
    ) -> dict[str, Any]:
        """Audit an artifact's schema, pickle-free suffix, SHA-256 checksum, stage, and task sets.

        Integrity results (SHA-256 + format validation) are cached per ``(digest, manifest/weight stat stamps)``
        to avoid repeating full weight deserialization on every streaming inference origin, while task/stage
        policies are always enforced fresh on every call.
        """

        target = self._resolve_dir(digest)
        manifest_path = target / "manifest.json"
        m_stamp = self._file_stamp(manifest_path)
        if m_stamp is None:
            raise ArtifactError(f"artifact {target.name}: missing manifest.json")

        cached_entry: dict[str, Any] | None = None
        with self._verify_lock:
            hit = self._verify_cache.get(target.name)
            if hit is not None:
                c_stamp, c_payload = hit
                if c_stamp[0] == m_stamp:
                    c_wpath = Path(c_payload["weights_path"])
                    w_stamp = self._file_stamp(c_wpath)
                    if w_stamp is not None and c_stamp[1] == w_stamp:
                        extra_stamps_expected = c_stamp[2]
                        extras_ok = True
                        for ef_name, ef_stamp_exp in extra_stamps_expected:
                            if self._file_stamp(target / ef_name) != ef_stamp_exp:
                                extras_ok = False
                                break
                        if extras_ok:
                            ts_stamp_exp = c_stamp[3]
                            ts_ok = (
                                True
                                if ts_stamp_exp is None
                                else (self._file_stamp(target / TRAINER_SOURCE_FILENAME) == ts_stamp_exp)
                            )
                            md_stamp_exp = c_stamp[4]
                            md_ok = (
                                True
                                if md_stamp_exp is None
                                else (self._file_stamp(target / MODEL_DEF_FILENAME) == md_stamp_exp)
                            )
                            if ts_ok and md_ok:
                                self._verify_cache.move_to_end(target.name)
                                cached_entry = c_payload

        if cached_entry is not None:
            manifest = copy.deepcopy(cached_entry["manifest"])
            wpath = Path(cached_entry["weights_path"])
            md_path_str: str | None = cached_entry.get("model_def_path")
            train_tasks = manifest["train_tasks"]
        else:
            manifest = self._read_manifest(target)
            if manifest.get("schema") != ARTIFACT_SCHEMA:
                raise ArtifactError(
                    f"artifact {target.name}: unexpected schema {manifest.get('schema')!r}, "
                    f"expected {ARTIFACT_SCHEMA!r}"
                )
            if manifest.get("digest") != target.name:
                raise ArtifactError(f"artifact {target.name}: manifest digest {manifest.get('digest')!r} mismatch")

            wf = _validate_weight_filename(str(manifest.get("weights_file", "")))
            wpath = target / wf
            w_stamp = self._file_stamp(wpath)
            if w_stamp is None:
                raise ArtifactError(f"artifact {target.name}: weights file {wf!r} missing or symlink")

            actual_sha = _sha256_file(wpath)
            expected_sha = str(manifest.get("weights_sha256", ""))
            if actual_sha != expected_sha:
                raise ArtifactError(
                    f"artifact {target.name}: weights SHA-256 mismatch "
                    f"(got {actual_sha[:12]}, expected {expected_sha[:12]})"
                )

            train_tasks = manifest.get("train_tasks")
            if not isinstance(train_tasks, list) or not all(isinstance(t, str) for t in train_tasks):
                raise ArtifactError(f"artifact {target.name}: train_tasks must be a list of task ids")

            extra_files_raw = manifest.get("extra_files")
            extra_stamps: list[tuple[str, tuple[int, int, int, int]]] = []
            extra_sha_verified: dict[str, str] | None = None
            if extra_files_raw is not None:
                if not isinstance(extra_files_raw, dict):
                    raise ArtifactError(f"artifact {target.name}: extra_files must be a JSON object")
                extra_sha_verified = {}
                for raw_ef_name, expected_ef_sha in sorted(extra_files_raw.items()):
                    ef_name = _validate_extra_filename(str(raw_ef_name), wf)
                    ef_path = target / ef_name
                    ef_stamp = self._file_stamp(ef_path)
                    if ef_stamp is None:
                        raise ArtifactError(f"artifact {target.name}: extra file {ef_name!r} missing or symlink")
                    ef_sha = _sha256_file(ef_path)
                    if ef_sha != str(expected_ef_sha):
                        raise ArtifactError(
                            f"artifact {target.name}: extra file {ef_name!r} SHA-256 mismatch "
                            f"(got {ef_sha[:12]}, expected {str(expected_ef_sha)[:12]})"
                        )
                    if ef_path.suffix.lower() in (".safetensors", ".npz"):
                        load_weight_tensors(ef_path)
                    elif ef_path.suffix.lower() == ".json":
                        try:
                            json.loads(ef_path.read_text(encoding="utf-8"))
                        except (OSError, UnicodeDecodeError, ValueError) as exc:
                            raise ArtifactError(
                                f"artifact {target.name}: extra JSON file {ef_name!r} is invalid ({exc})"
                            ) from None
                    extra_sha_verified[ef_name] = str(expected_ef_sha)
                    extra_stamps.append((ef_name, ef_stamp))

            raw_ts_file = manifest.get("trainer_source_file")
            raw_ts_sha = manifest.get("trainer_source_sha256")
            ts_stamp: tuple[int, int, int, int] | None = None
            verified_ts_sha = ""
            if (raw_ts_file is not None) != (raw_ts_sha is not None):
                raise ArtifactError(
                    f"artifact {target.name}: manifest must set both trainer_source_file and trainer_source_sha256"
                )
            if raw_ts_file is not None:
                if str(raw_ts_file) != TRAINER_SOURCE_FILENAME:
                    raise ArtifactError(
                        f"artifact {target.name}: invalid trainer_source_file {raw_ts_file!r}, "
                        f"expected {TRAINER_SOURCE_FILENAME!r}"
                    )
                ts_path = target / TRAINER_SOURCE_FILENAME
                ts_stamp = self._file_stamp(ts_path)
                if ts_stamp is None:
                    raise ArtifactError(
                        f"artifact {target.name}: trainer source {TRAINER_SOURCE_FILENAME!r} missing or symlink"
                    )
                if ts_stamp[2] > _MAX_TRAINER_SOURCE_BYTES:
                    raise ArtifactError(
                        f"artifact {target.name}: trainer_source.py exceeds {_MAX_TRAINER_SOURCE_BYTES} bytes "
                        f"({ts_stamp[2]})"
                    )
                actual_ts_sha = _sha256_file(ts_path)
                if actual_ts_sha != str(raw_ts_sha):
                    raise ArtifactError(
                        f"artifact {target.name}: trainer_source.py SHA-256 mismatch "
                        f"(got {actual_ts_sha[:12]}, expected {str(raw_ts_sha)[:12]})"
                    )
                verified_ts_sha = str(raw_ts_sha)

            raw_md_file = manifest.get("model_def_file")
            raw_md_sha = manifest.get("model_def_sha256")
            md_stamp: tuple[int, int, int, int] | None = None
            md_path_str = None
            verified_md_sha = ""
            if (raw_md_file is not None) != (raw_md_sha is not None):
                raise ArtifactError(
                    f"artifact {target.name}: manifest must set both model_def_file and model_def_sha256"
                )
            if raw_md_file is not None:
                if str(raw_md_file) != MODEL_DEF_FILENAME:
                    raise ArtifactError(
                        f"artifact {target.name}: invalid model_def_file {raw_md_file!r}, "
                        f"expected {MODEL_DEF_FILENAME!r}"
                    )
                md_path = target / MODEL_DEF_FILENAME
                md_stamp = self._file_stamp(md_path)
                if md_stamp is None:
                    raise ArtifactError(
                        f"artifact {target.name}: model definition {MODEL_DEF_FILENAME!r} missing or symlink"
                    )
                if md_stamp[2] > MAX_MODEL_DEF_BYTES:
                    raise ArtifactError(
                        f"artifact {target.name}: model_def.py exceeds {MAX_MODEL_DEF_BYTES} bytes ({md_stamp[2]})"
                    )
                actual_md_sha = _sha256_file(md_path)
                if actual_md_sha != str(raw_md_sha):
                    raise ArtifactError(
                        f"artifact {target.name}: model_def.py SHA-256 mismatch "
                        f"(got {actual_md_sha[:12]}, expected {str(raw_md_sha)[:12]})"
                    )
                verified_md_sha = str(raw_md_sha)
                md_path_str = str(md_path)

            raw_track = manifest.get("inference_track")
            if raw_track is not None:
                _resolve_inference_track(
                    str(raw_track),
                    weights_filename=wf,
                    has_model_def=bool(verified_md_sha),
                )
            raw_dev_used = manifest.get("device_used")
            if raw_dev_used is not None:
                _normalize_device_used(str(raw_dev_used))

            parent_dig_raw = manifest.get("parent_artifact_digest")
            verified_parent_dig = ""
            if parent_dig_raw is not None:
                if not isinstance(parent_dig_raw, str):
                    raise ArtifactError(f"artifact {target.name}: parent_artifact_digest must be a string")
                verified_parent_dig = parent_dig_raw.strip().lower()
                if verified_parent_dig and not _DIGEST_RE.match(verified_parent_dig):
                    raise ArtifactError(
                        f"artifact {target.name}: invalid parent_artifact_digest {parent_dig_raw!r}"
                    )

            opt_note_raw = manifest.get("optimization_note")
            verified_opt_note = ""
            if opt_note_raw is not None:
                if not isinstance(opt_note_raw, str):
                    raise ArtifactError(f"artifact {target.name}: optimization_note must be a string")
                verified_opt_note = opt_note_raw

            acq_models_raw = manifest.get("acquired_models")
            verified_acq_models: list[dict[str, Any]] = []
            if acq_models_raw is not None:
                if not isinstance(acq_models_raw, list) or not all(isinstance(x, dict) for x in acq_models_raw):
                    raise ArtifactError(f"artifact {target.name}: acquired_models must be a list of JSON objects")
                verified_acq_models = acq_models_raw

            acq_pkgs_raw = manifest.get("acquired_packages")
            verified_acq_pkgs: list[str] = []
            if acq_pkgs_raw is not None:
                if not isinstance(acq_pkgs_raw, list) or not all(isinstance(x, str) for x in acq_pkgs_raw):
                    raise ArtifactError(f"artifact {target.name}: acquired_packages must be a list of strings")
                verified_acq_pkgs = acq_pkgs_raw

            identity_payload: dict[str, Any] = {
                "schema": manifest.get("schema"),
                "name": manifest.get("name"),
                "kind": manifest.get("kind"),
                "trainer": manifest.get("trainer"),
                "config": manifest.get("config") or {},
                "train_tasks": train_tasks,
                "max_stage": manifest.get("max_stage"),
                "feature_schema": manifest.get("feature_schema") or {},
                "weights_file": wf,
                "weights_sha256": expected_sha,
                "code_digest": str(manifest.get("code_digest", "")),
            }
            if extra_sha_verified:
                identity_payload["extra_files"] = extra_sha_verified
            if verified_ts_sha:
                identity_payload["trainer_source_file"] = TRAINER_SOURCE_FILENAME
                identity_payload["trainer_source_sha256"] = verified_ts_sha
            if verified_md_sha:
                identity_payload["model_def_file"] = MODEL_DEF_FILENAME
                identity_payload["model_def_sha256"] = verified_md_sha
            if verified_parent_dig:
                identity_payload["parent_artifact_digest"] = verified_parent_dig
            if verified_opt_note:
                identity_payload["optimization_note"] = verified_opt_note
            if verified_acq_models:
                identity_payload["acquired_models"] = verified_acq_models
            if verified_acq_pkgs:
                identity_payload["acquired_packages"] = verified_acq_pkgs
            recomputed_digest = hashlib.sha256(
                b"ecogym.model-artifact/1\n"
                + json.dumps(identity_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if recomputed_digest != target.name:
                raise ArtifactError(
                    f"artifact {target.name}: manifest identity digest mismatch "
                    f"(got {recomputed_digest[:12]}, expected {target.name[:12]})"
                )

            if wpath.suffix.lower() in (".safetensors", ".npz"):
                load_weight_tensors(wpath)

            full_stamp = (m_stamp, w_stamp, tuple(extra_stamps), ts_stamp, md_stamp)
            with self._verify_lock:
                self._verify_cache[target.name] = (
                    full_stamp,
                    {
                        "manifest": copy.deepcopy(manifest),
                        "weights_path": str(wpath),
                        "model_def_path": md_path_str,
                    },
                )
                self._verify_cache.move_to_end(target.name)
                while len(self._verify_cache) > _VERIFY_CACHE_MAX:
                    self._verify_cache.popitem(last=False)

        max_stage = str(manifest.get("max_stage", ""))
        if require_prefix_stage and max_stage != MAX_STAGE_STANDALONE:
            raise ArtifactError(
                f"artifact {target.name}: max_stage is {max_stage!r}, required {MAX_STAGE_STANDALONE!r}"
            )

        train_set = set(train_tasks)

        if allowed_tasks is not None:
            allowed_set = {str(t) for t in allowed_tasks}
            extra = sorted(train_set - allowed_set)
            if extra:
                raise ArtifactError(
                    f"artifact {target.name}: trained on tasks outside allowed set: {', '.join(extra)}"
                )

        if forbidden_tasks is not None:
            forbidden_set = {str(t) for t in forbidden_tasks}
            overlap = sorted(train_set & forbidden_set)
            if overlap:
                raise ArtifactError(
                    f"artifact {target.name}: trained on forbidden/holdout tasks: {', '.join(overlap)}"
                )

        return {
            "ok": True,
            "digest": target.name,
            "manifest": manifest,
            "weights_path": str(wpath),
            "model_def_path": md_path_str,
        }

    def load_tensors(
        self,
        digest: str,
        *,
        filename: str | None = None,
        allowed_tasks: Iterable[str] | None = None,
        forbidden_tasks: Iterable[str] | None = None,
        require_prefix_stage: bool = False,
    ) -> dict[str, np.ndarray]:
        info = self.verify(
            digest,
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            require_prefix_stage=require_prefix_stage,
        )
        wpath = Path(info["weights_path"])
        if filename is None or str(filename).strip() == wpath.name:
            return load_weight_tensors(wpath)
        ef_name = _validate_extra_filename(str(filename), wpath.name)
        extra_map = info["manifest"].get("extra_files") or {}
        if ef_name not in extra_map:
            raise ArtifactError(f"artifact {info['digest']}: extra file {ef_name!r} not in manifest")
        return load_weight_tensors(wpath.parent / ef_name)

    def _read_verified_text_asset(
        self,
        digest: str,
        *,
        filename: str,
        manifest_key: str | None = None,
        info_path_key: str | None = None,
        allowed_tasks: Iterable[str] | None = None,
        forbidden_tasks: Iterable[str] | None = None,
        require_prefix_stage: bool = False,
    ) -> str | None:
        info = self.verify(
            digest,
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            require_prefix_stage=require_prefix_stage,
        )
        if manifest_key is not None:
            if info["manifest"].get(manifest_key) != filename:
                return None
            target_path = Path(info["weights_path"]).parent / filename
        else:
            assert info_path_key is not None
            raw_path = info.get(info_path_key)
            if not raw_path:
                return None
            target_path = Path(raw_path)
        try:
            return target_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ArtifactError(f"artifact {info['digest']}: unreadable {filename} ({exc})") from None

    def read_trainer_source(
        self,
        digest: str,
        *,
        allowed_tasks: Iterable[str] | None = None,
        forbidden_tasks: Iterable[str] | None = None,
        require_prefix_stage: bool = False,
    ) -> str | None:
        """Read verified read-only ``trainer_source.py`` provenance text if archived with this artifact."""

        return self._read_verified_text_asset(
            digest,
            filename=TRAINER_SOURCE_FILENAME,
            manifest_key="trainer_source_file",
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            require_prefix_stage=require_prefix_stage,
        )

    def read_model_def(
        self,
        digest: str,
        *,
        allowed_tasks: Iterable[str] | None = None,
        forbidden_tasks: Iterable[str] | None = None,
        require_prefix_stage: bool = False,
    ) -> str | None:
        """Read verified read-only ``model_def.py`` source if archived with this artifact."""

        return self._read_verified_text_asset(
            digest,
            filename=MODEL_DEF_FILENAME,
            info_path_key="model_def_path",
            allowed_tasks=allowed_tasks,
            forbidden_tasks=forbidden_tasks,
            require_prefix_stage=require_prefix_stage,
        )


def save_artifact(*, store: ArtifactStore | None = None, **kwargs: Any) -> dict[str, Any]:
    return (store or ArtifactStore()).save(**kwargs)


def verify_artifact(
    digest: str,
    *,
    allowed_tasks: Iterable[str] | None = None,
    forbidden_tasks: Iterable[str] | None = None,
    require_prefix_stage: bool = True,
    store: ArtifactStore | None = None,
) -> dict[str, Any]:
    return (store or ArtifactStore()).verify(
        digest,
        allowed_tasks=allowed_tasks,
        forbidden_tasks=forbidden_tasks,
        require_prefix_stage=require_prefix_stage,
    )


def list_artifacts(*, store: ArtifactStore | None = None) -> list[dict[str, Any]]:
    return (store or ArtifactStore()).list()


def get_artifact(digest: str, *, store: ArtifactStore | None = None) -> dict[str, Any] | None:
    return (store or ArtifactStore()).get(digest)


def _resolve_template_dir(root: Path) -> Path:
    if (root / "template").is_dir():
        return root / "template"
    return root


def _collect_string_bindings(tree: ast.AST) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Collect simple string-literal variable and attribute bindings (e.g. ``MODEL_ID = '...'``)."""

    name_vals: dict[str, set[str]] = {}
    attr_vals: dict[str, set[str]] = {}

    def _record_target(target: ast.AST, value: ast.AST | None) -> None:
        if not (isinstance(value, ast.Constant) and isinstance(value.value, str)):
            return
        text = value.value.strip()
        if not text:
            return
        if isinstance(target, ast.Name):
            name_vals.setdefault(target.id, set()).add(text)
        elif isinstance(target, ast.Attribute):
            attr_vals.setdefault(target.attr, set()).add(text)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                _record_target(tgt, node.value)
        elif isinstance(node, ast.AnnAssign):
            _record_target(node.target, node.value)
    return name_vals, attr_vals


def _resolve_ast_str_values(
    expr: ast.AST,
    name_vals: Mapping[str, set[str]],
    attr_vals: Mapping[str, set[str]],
) -> set[str]:
    """Resolve an AST call argument to literal string values (direct constant or bound constant)."""

    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        val = expr.value.strip()
        return {val} if val else set()
    if isinstance(expr, ast.Name):
        return set(name_vals.get(expr.id, ()))
    if isinstance(expr, ast.Attribute):
        return set(attr_vals.get(expr.attr, ()))
    return set()


def _scan_python_model_calls(template_dir: Path) -> tuple[bool, list[str], list[str], bool]:
    """Two-pass AST scan of Python files for ``ecogym_models`` imports and model/artifact arguments."""

    imports_models = False
    has_custom_model = False
    model_ids: set[str] = set()
    artifact_digests: set[str] = set()
    if not template_dir.is_dir():
        return False, [], [], False

    model_call_names = {"forecast_tsfm", "forecast_tsfm_batch", "fit_tabular", "fit_sequence"}
    artifact_call_names = {"predict_artifact", "load_artifact_tensors"}
    custom_call_names = {"fit_custom_model", "predict_custom_model"}
    all_call_names = model_call_names | artifact_call_names | custom_call_names | {
        "acquired_model_path",
        "list_acquired_models",
        "list_acquired_packages",
        "list_available",
        "predict_tabular",
        "predict_tabular_batch",
        "predict_sequence",
    }

    for py_path in sorted(template_dir.rglob("*.py")):
        if not py_path.is_file() or py_path.is_symlink():
            continue
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8", errors="replace"), filename=py_path.name)
        except (OSError, SyntaxError):
            continue
        aliases: set[str] = set()
        direct_fns: dict[str, str] = {}
        # Pass 1: collect all imports (including nested imports and star imports) and string-constant bindings
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ecogym_models" or alias.name.startswith("ecogym_models."):
                        imports_models = True
                        aliases.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and (
                node.module == "ecogym_models" or (node.module or "").startswith("ecogym_models.")
            ):
                imports_models = True
                for alias in node.names:
                    if alias.name == "*":
                        for fn in all_call_names:
                            direct_fns[fn] = fn
                    else:
                        direct_fns[alias.asname or alias.name] = alias.name
        name_vals, attr_vals = _collect_string_bindings(tree)

        # Pass 2: inspect calls with complete import & constant tables
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn_name: str | None = None
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id in aliases or node.func.value.id == "ecogym_models":
                    fn_name = node.func.attr
            elif isinstance(node.func, ast.Name) and node.func.id in direct_fns:
                fn_name = direct_fns[node.func.id]

            if fn_name in model_call_names:
                arg_nodes = [
                    *node.args[:1],
                    *(kw.value for kw in node.keywords if kw.arg in ("model_id", "trainer_id")),
                ]
                for arg_node in arg_nodes:
                    model_ids.update(_resolve_ast_str_values(arg_node, name_vals, attr_vals))
            elif fn_name in artifact_call_names:
                arg_nodes = [
                    *node.args[:1],
                    *(kw.value for kw in node.keywords if kw.arg == "digest"),
                ]
                for arg_node in arg_nodes:
                    artifact_digests.update(_resolve_ast_str_values(arg_node, name_vals, attr_vals))
            elif fn_name in custom_call_names:
                has_custom_model = True

    return imports_models, sorted(model_ids), sorted(artifact_digests), has_custom_model


def resolve_artifact_family(
    meta_or_digest: Mapping[str, Any] | str,
    *,
    store: ArtifactStore | None = None,
) -> str | None:
    """Resolve a standalone artifact's metadata or digest to its trainer-specific canonical family."""

    meta: Mapping[str, Any] | None = None
    if isinstance(meta_or_digest, Mapping):
        meta = meta_or_digest
    elif isinstance(meta_or_digest, str) and meta_or_digest.strip():
        art_store = store or ArtifactStore()
        try:
            target = art_store.artifact_dir(meta_or_digest.strip())
            meta = art_store._read_manifest(target)
        except ArtifactError:
            return None
    if not isinstance(meta, Mapping):
        return None
    trainer = str(meta.get("trainer") or meta.get("model_id") or "").strip()
    if trainer:
        spec = ALL_MODEL_TOOLS.get(trainer) or ALL_MODEL_TOOLS.get(trainer.lower())
        if spec is not None:
            return spec.family
    if (
        meta.get("model_def_file")
        or str(meta.get("inference_track") or "").strip().lower() in ("sandbox_py", "onnx")
        or trainer.lower().startswith("custom")
        or str(meta.get("kind") or "").strip().lower().startswith("custom")
        or bool(meta.get("acquired_models"))
    ):
        return "custom_model"
    return None


def _lookup_digest_family(digest: str, family_map: Mapping[str, str] | None) -> str | None:
    if not family_map or not digest:
        return None
    ref = str(digest).strip().lower()
    if not ref:
        return None
    if ref in family_map:
        fam = str(family_map[ref] or "").strip()
        return fam or None
    for key, val in family_map.items():
        k_norm = str(key).strip().lower()
        if k_norm and (k_norm.startswith(ref) or ref.startswith(k_norm)):
            fam = str(val or "").strip()
            if fam:
                return fam
    return None


def _families_from_ids(
    model_ids: Iterable[str],
    has_artifacts: bool,
    *,
    has_custom_model: bool = False,
    artifact_families: Iterable[str] = (),
    include_generic_artifact_tag: bool = True,
) -> set[str]:
    fams: set[str] = set()
    for mid in model_ids:
        spec = ALL_MODEL_TOOLS.get(mid)
        if spec is not None:
            fams.add(spec.family)
    resolved_art_fams = {str(f).strip() for f in artifact_families if str(f).strip()}
    fams.update(resolved_art_fams)
    if has_artifacts and (include_generic_artifact_tag or not resolved_art_fams):
        fams.add("standalone_artifact")
    if has_custom_model:
        fams.add("custom_model")
    return fams


def scan_harness_model_tools(
    harness_root: Path | str,
    *,
    store: ArtifactStore | None = None,
    artifact_family_map: Mapping[str, str] | None = None,
    resolve_artifacts: bool = False,
) -> dict[str, Any]:
    """Inspect a harness or template directory for ``model_tools.json`` and ``ecogym_models`` usage."""

    root = Path(harness_root)
    template_dir = _resolve_template_dir(root)
    manifest_path = template_dir / "model_tools.json"
    has_manifest = manifest_path.is_file() and not manifest_path.is_symlink()

    manifest: dict[str, Any] | None = None
    manifest_error: str | None = None
    pretrained_ids: list[str] = []
    trainer_ids: list[str] = []
    artifact_digests: list[str] = []
    inline_artifact_families: set[str] = set()

    if has_manifest:
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest = loaded
                for item in loaded.get("pretrained") or []:
                    if isinstance(item, dict) and isinstance(item.get("model_id"), str):
                        pretrained_ids.append(item["model_id"])
                for item in loaded.get("trainers") or []:
                    if isinstance(item, dict) and isinstance(item.get("model_id"), str):
                        trainer_ids.append(item["model_id"])
                for item in loaded.get("artifacts") or []:
                    if isinstance(item, dict) and isinstance(item.get("digest"), str):
                        artifact_digests.append(item["digest"])
                        if item.get("trainer") or item.get("model_id"):
                            inline_fam = resolve_artifact_family(item)
                            if inline_fam:
                                inline_artifact_families.add(inline_fam)
            else:
                manifest_error = "model_tools.json must contain a JSON object"
        except (OSError, ValueError) as exc:
            manifest_error = f"failed to parse model_tools.json: {exc}"

    imports_models, code_models, code_artifacts, has_custom_model = _scan_python_model_calls(template_dir)
    all_models = sorted(set(pretrained_ids) | set(trainer_ids) | set(code_models))
    all_artifacts = sorted(set(artifact_digests) | set(code_artifacts))

    resolved_artifact_fams: set[str] = set(inline_artifact_families)
    explicit_artifact_fams: set[str] = set(inline_artifact_families)
    if all_artifacts:
        art_store = store if store is not None else ArtifactStore()
        for dig in all_artifacts:
            mapped_fam = _lookup_digest_family(dig, artifact_family_map)
            if mapped_fam:
                resolved_artifact_fams.add(mapped_fam)
                explicit_artifact_fams.add(mapped_fam)
                continue
            store_fam = resolve_artifact_family(dig, store=art_store)
            if store_fam:
                resolved_artifact_fams.add(store_fam)
                if store is not None or resolve_artifacts:
                    explicit_artifact_fams.add(store_fam)

    families = sorted(
        _families_from_ids(
            all_models,
            bool(all_artifacts),
            has_custom_model=has_custom_model,
            artifact_families=explicit_artifact_fams,
        )
    )

    return {
        "has_manifest": has_manifest,
        "manifest_path": str(manifest_path) if has_manifest else None,
        "manifest": manifest,
        "manifest_error": manifest_error,
        "imports_ecogym_models": imports_models,
        "uses_model_tools": bool(has_manifest or imports_models),
        "uses_custom_model": has_custom_model,
        "pretrained_ids": sorted(set(pretrained_ids)),
        "trainer_ids": sorted(set(trainer_ids)),
        "artifact_digests": all_artifacts,
        "artifact_families": sorted(resolved_artifact_fams),
        "code_referenced_models": code_models,
        "code_referenced_artifacts": code_artifacts,
        "families": families,
    }


def validate_model_tools_manifest(
    data: Any,
    *,
    allowed_models: Iterable[str] | None = None,
    require_artifacts: bool = True,
    allowed_tasks: Iterable[str] | None = None,
    forbidden_tasks: Iterable[str] | None = None,
    require_prefix_stage: bool = True,
    store: ArtifactStore | None = None,
    model_context: Any | None = None,
    allow_acquired_pretrained: bool = False,
) -> list[str]:
    """Validate a ``template/model_tools.json`` object; returns a list of problem descriptions."""

    problems: list[str] = []
    if not isinstance(data, dict):
        return ["model_tools.json must be a JSON object"]

    if data.get("schema") != MODEL_TOOLS_MANIFEST_SCHEMA:
        problems.append(
            f"model_tools.json schema must be {MODEL_TOOLS_MANIFEST_SCHEMA!r}, got {data.get('schema')!r}"
        )

    known_keys = {"schema", "pretrained", "trainers", "artifacts"}
    unknown = sorted(set(data.keys()) - known_keys)
    if unknown:
        problems.append(f"model_tools.json has unknown top-level keys: {', '.join(unknown)}")

    allowed_set = {str(m) for m in allowed_models} if allowed_models is not None else None
    acquired_pretrained_ids: set[str] | None = None
    if allow_acquired_pretrained:
        acquired_pretrained_ids = set()
        with contextlib.suppress(Exception):
            from .acquire import acquired_repo_ids
            from .catalog import catalog_ids_for_repo

            for rid in acquired_repo_ids():
                acquired_pretrained_ids.update(catalog_ids_for_repo(rid))
    seen_aliases: set[str] = set()

    def check_alias(entry: dict[str, Any], section: str) -> None:
        alias = entry.get("alias")
        if not isinstance(alias, str) or not _ALIAS_RE.match(alias):
            problems.append(f"{section}: invalid alias {alias!r}")
        elif alias in seen_aliases:
            problems.append(f"{section}: duplicate alias {alias!r}")
        else:
            seen_aliases.add(alias)

    pretrained = data.get("pretrained", [])
    if not isinstance(pretrained, list):
        problems.append("pretrained must be a list")
    else:
        for item in pretrained:
            if not isinstance(item, dict):
                example_id = item if isinstance(item, str) and item.strip() else "<model_id>"
                problems.append(
                    f'pretrained entry must be an object matching {{"alias": "...", "model_id": "{example_id}"}}, '
                    f"got {type(item).__name__}: {item!r}"
                )
                continue
            check_alias(item, "pretrained")
            mid = item.get("model_id")
            if not isinstance(mid, str) or mid not in MODEL_CATALOG:
                problems.append(f"pretrained: unknown model_id {mid!r}")
            elif not MODEL_CATALOG[mid].supported:
                problems.append(f"pretrained: model_id {mid!r} is experimental and not supported")
            elif allowed_set is not None and mid not in allowed_set:
                ctx_ok = (
                    model_context is not None
                    and callable(getattr(model_context, "is_model_allowed", None))
                    and bool(model_context.is_model_allowed(mid, category="pretrained"))
                )
                acq_ok = acquired_pretrained_ids is not None and mid in acquired_pretrained_ids
                if not (ctx_ok or acq_ok):
                    problems.append(f"pretrained: model_id {mid!r} is not enabled in allowed_models")
            if "params" in item and not isinstance(item["params"], dict):
                problems.append(f"pretrained {mid!r}: params must be an object")

    trainers = data.get("trainers", [])
    if not isinstance(trainers, list):
        problems.append("trainers must be a list")
    else:
        for item in trainers:
            if not isinstance(item, dict):
                example_id = item if isinstance(item, str) and item.strip() else "<trainer_id>"
                problems.append(
                    f'trainers entry must be an object matching {{"alias": "...", "model_id": "{example_id}"}}, '
                    f"got {type(item).__name__}: {item!r}"
                )
                continue
            check_alias(item, "trainers")
            mid = item.get("model_id")
            if not isinstance(mid, str) or not _CUSTOM_ID_RE.fullmatch(mid):
                if mid is None and "trainer_id" in item:
                    wrong_val = item.get("trainer_id")
                    example_id = wrong_val if isinstance(wrong_val, str) and wrong_val.strip() else "<trainer_id>"
                    problems.append(
                        f'trainers: invalid trainer model_id {mid!r}; use key "model_id" instead of "trainer_id" '
                        f'(expected object schema {{"alias": "...", "model_id": "{example_id}"}})'
                    )
                else:
                    problems.append(
                        f"trainers: invalid trainer model_id {mid!r} "
                        '(expected object schema {"alias": "...", "model_id": "..."})'
                    )
            elif mid in MODEL_CATALOG:
                problems.append(
                    f"trainers: model_id {mid!r} is a pretrained model and must be declared under 'pretrained'"
                )
            elif mid in ALL_MODEL_TOOLS and not ALL_MODEL_TOOLS[mid].supported:
                problems.append(f"trainers: model_id {mid!r} is experimental and not supported")
            elif allowed_set is not None and mid in ALL_MODEL_TOOLS and mid not in allowed_set:
                problems.append(f"trainers: model_id {mid!r} is not enabled in allowed_models")
            if "config" in item and not isinstance(item["config"], dict):
                problems.append(f"trainers {mid!r}: config must be an object")
            if "params" in item and not isinstance(item["params"], dict):
                problems.append(f"trainers {mid!r}: params must be an object")

    artifacts = data.get("artifacts", [])
    if not isinstance(artifacts, list):
        problems.append("artifacts must be a list")
    else:
        art_store = store or ArtifactStore()
        for item in artifacts:
            if not isinstance(item, dict):
                example_dig = item if isinstance(item, str) and item.strip() else "<digest>"
                problems.append(
                    f'artifacts entry must be an object matching {{"alias": "...", "digest": "{example_dig}"}}, '
                    f"got {type(item).__name__}: {item!r}"
                )
                continue
            check_alias(item, "artifacts")
            digest = item.get("digest")
            if not isinstance(digest, str) or not _DIGEST_RE.match(digest.strip().lower()):
                problems.append(f"artifacts: invalid digest {digest!r}")
                continue
            if require_artifacts:
                try:
                    art_store.verify(
                        digest,
                        allowed_tasks=allowed_tasks,
                        forbidden_tasks=forbidden_tasks,
                        require_prefix_stage=require_prefix_stage,
                    )
                except ArtifactError as exc:
                    problems.append(f"artifacts: {exc}")

    return problems


def extract_model_tools_families(
    harness_root: Path | str,
    *,
    store: ArtifactStore | None = None,
    artifact_family_map: Mapping[str, str] | None = None,
    resolve_artifacts: bool = False,
    include_generic_artifact_tag: bool = True,
) -> set[str]:
    """Extract canonical Pareto model families from ``model_tools.json`` and ``ecogym_models.*`` calls."""

    scan = scan_harness_model_tools(
        harness_root,
        store=store,
        artifact_family_map=artifact_family_map,
        resolve_artifacts=resolve_artifacts,
    )
    fams = set(scan["families"])
    if not include_generic_artifact_tag and scan.get("artifact_families"):
        fams.update(scan["artifact_families"])
        fams.discard("standalone_artifact")
    return fams


def bundle_harness_with_artifacts(
    harness_ref: str | Path,
    output_path: str | Path,
    *,
    store: ArtifactStore | None = None,
) -> dict[str, Any]:
    """Bundle a harness directory and every referenced model artifact into a portable ``.tar.gz``."""

    harness = resolve_harness(str(harness_ref))
    art_store = store or ArtifactStore()
    scan = scan_harness_model_tools(harness.root)
    digests = list(scan["artifact_digests"])

    verified_artifacts: list[tuple[str, Path, str, tuple[str, ...], bool, bool]] = []
    seen_full_digests: set[str] = set()
    for digest in digests:
        info = art_store.verify(digest, require_prefix_stage=False)
        full_digest = info["digest"]
        if full_digest in seen_full_digests:
            continue
        seen_full_digests.add(full_digest)
        art_dir = art_store.artifact_dir(full_digest)
        wf = str(info["manifest"]["weights_file"])
        extras = tuple(sorted((info["manifest"].get("extra_files") or {}).keys()))
        has_ts = info["manifest"].get("trainer_source_file") == TRAINER_SOURCE_FILENAME
        has_md = info["manifest"].get("model_def_file") == MODEL_DEF_FILENAME
        verified_artifacts.append((full_digest, art_dir, wf, extras, has_ts, has_md))

    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    bundle_manifest = {
        "schema": BUNDLE_SCHEMA,
        "harness_digest": harness.digest,
        "harness_name": harness.name,
        "artifacts": [d for d, _, _, _, _, _ in verified_artifacts],
        "created_at": datetime.now(UTC).isoformat(),
    }

    try:
        with tarfile.open(tmp, "w:gz") as archive:
            meta_bytes = (json.dumps(bundle_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
            meta_info = tarfile.TarInfo(name="bundle_manifest.json")
            meta_info.size = len(meta_bytes)
            archive.addfile(meta_info, io.BytesIO(meta_bytes))

            for rel in content_files(harness.root):
                archive.add(harness.root / rel, arcname=f"harness/{rel.as_posix()}", recursive=False)

            for full_digest, art_dir, wf, extras, has_ts, has_md in verified_artifacts:
                archive.add(
                    art_dir / "manifest.json",
                    arcname=f"artifacts/{full_digest}/manifest.json",
                    recursive=False,
                )
                archive.add(art_dir / wf, arcname=f"artifacts/{full_digest}/{wf}", recursive=False)
                for ef in extras:
                    archive.add(art_dir / ef, arcname=f"artifacts/{full_digest}/{ef}", recursive=False)
                if has_ts:
                    archive.add(
                        art_dir / TRAINER_SOURCE_FILENAME,
                        arcname=f"artifacts/{full_digest}/{TRAINER_SOURCE_FILENAME}",
                        recursive=False,
                    )
                if has_md:
                    archive.add(
                        art_dir / MODEL_DEF_FILENAME,
                        arcname=f"artifacts/{full_digest}/{MODEL_DEF_FILENAME}",
                        recursive=False,
                    )

        os.replace(tmp, out)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()

    return {
        "output": str(out),
        "harness_digest": harness.digest,
        "harness_name": harness.name,
        "artifacts": [d for d, _, _, _, _, _ in verified_artifacts],
    }


def _safe_extract_tar(bundle_path: Path, dest_dir: Path) -> None:
    """Safely extract a bundle tarball: rejects links, traversal, and forbidden weight suffixes."""

    dest_resolved = dest_dir.resolve()
    try:
        with tarfile.open(bundle_path, "r:*") as archive:
            for member in archive.getmembers():
                if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                    raise ArtifactError(f"bundle contains forbidden special entry {member.name!r}")
                rel = Path(member.name)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ArtifactError(f"bundle contains unsafe path {member.name!r}")
                target = (dest_resolved / rel).resolve()
                if target != dest_resolved and dest_resolved not in target.parents:
                    raise ArtifactError(f"bundle entry escapes destination: {member.name!r}")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    raise ArtifactError(f"bundle contains non-regular entry {member.name!r}")
                if rel.suffix.lower() in FORBIDDEN_WEIGHT_SUFFIXES:
                    raise ArtifactError(f"bundle contains forbidden pickle/checkpoint file {member.name!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                src = archive.extractfile(member)
                if src is None:
                    raise ArtifactError(f"cannot read bundle entry {member.name!r}")
                with src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)
                os.chmod(target, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
    except ArtifactError:
        raise
    except (tarfile.TarError, EOFError, OSError, zlib.error) as exc:
        raise ArtifactError(f"unreadable bundle archive: {exc}") from None


def import_harness_bundle(
    bundle_path: str | Path,
    *,
    store: ArtifactStore | None = None,
) -> dict[str, Any]:
    """Import a portable harness+artifacts bundle after full integrity & no-pickle verification.

    All artifacts and the harness are fully verified in an isolated temporary staging store
    before anything is written to ``store`` or the harness repository, so a tampered bundle
    never leaves stray directories behind.
    """

    bundle = Path(bundle_path).expanduser()
    if not bundle.is_file():
        raise ArtifactError(f"bundle not found: {bundle}")

    art_store = store or ArtifactStore()
    with tempfile.TemporaryDirectory(prefix="ecogym-import-") as tmp_str:
        tmp_dir = Path(tmp_str)
        _safe_extract_tar(bundle, tmp_dir)

        meta_path = tmp_dir / "bundle_manifest.json"
        if not meta_path.is_file():
            raise ArtifactError("bundle missing bundle_manifest.json")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise ArtifactError(f"bundle has unreadable bundle_manifest.json: {exc}") from None
        if not isinstance(meta, dict):
            raise ArtifactError("bundle_manifest.json must be a JSON object")
        if meta.get("schema") != BUNDLE_SCHEMA:
            raise ArtifactError(f"unsupported bundle schema {meta.get('schema')!r}")

        harness_dir = tmp_dir / "harness"
        if not harness_dir.is_dir():
            raise ArtifactError("bundle missing harness/ directory")
        try:
            loaded = Harness.load(harness_dir)
        except (HarnessError, OSError, ValueError) as exc:
            raise ArtifactError(f"invalid bundled harness: {exc}") from None
        expected_digest = meta.get("harness_digest")
        if expected_digest is not None:
            if not isinstance(expected_digest, str) or not _DIGEST_RE.match(expected_digest.strip().lower()):
                raise ArtifactError(f"bundle has invalid harness_digest {expected_digest!r}")
            exp_clean = expected_digest.strip().lower()
            if loaded.digest != exp_clean:
                raise ArtifactError(
                    f"bundled harness digest mismatch: got {loaded.digest[:12]}, expected {exp_clean[:12]}"
                )

        staging_store = ArtifactStore(tmp_dir / "_staging_artifacts")
        staged_specs: list[tuple[str, dict[str, Any]]] = []
        staged_digests: set[str] = set()
        art_root = tmp_dir / "artifacts"
        if art_root.is_dir():
            for entry in sorted(art_root.iterdir()):
                if not entry.is_dir():
                    continue
                if not _DIGEST_RE.match(entry.name):
                    raise ArtifactError(f"bundled artifact has invalid directory digest {entry.name!r}")
                mpath = entry / "manifest.json"
                if not mpath.is_file():
                    raise ArtifactError(f"bundled artifact {entry.name} missing manifest.json")
                try:
                    am = json.loads(mpath.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError, ValueError) as exc:
                    raise ArtifactError(f"bundled artifact {entry.name} has unreadable manifest.json: {exc}") from None
                if not isinstance(am, dict) or am.get("schema") != ARTIFACT_SCHEMA:
                    raise ArtifactError(f"bundled artifact {entry.name} has invalid manifest schema")
                if am.get("digest") is not None and str(am.get("digest")) != entry.name:
                    raise ArtifactError(
                        f"bundled artifact digest mismatch: directory {entry.name} vs manifest {am.get('digest')!r}"
                    )
                for req_key in ("name", "kind", "trainer"):
                    if not isinstance(am.get(req_key), str) or not str(am[req_key]).strip():
                        raise ArtifactError(f"bundled artifact {entry.name} missing required field {req_key!r}")
                raw_wf = am.get("weights_file")
                if not isinstance(raw_wf, str):
                    raise ArtifactError(f"bundled artifact {entry.name} weights_file must be a string")
                wf = _validate_weight_filename(raw_wf)
                wpath = entry / wf
                if not wpath.is_file():
                    raise ArtifactError(f"bundled artifact {entry.name} missing weights {wf!r}")
                raw_wsha = am.get("weights_sha256")
                if not isinstance(raw_wsha, str):
                    raise ArtifactError(f"bundled artifact {entry.name} weights_sha256 must be a string")
                actual_sha = _sha256_file(wpath)
                if actual_sha != raw_wsha:
                    raise ArtifactError(f"bundled artifact {entry.name} weights SHA-256 mismatch")
                extra_paths: dict[str, Path] = {}
                raw_extras = am.get("extra_files")
                if raw_extras is not None and not isinstance(raw_extras, dict):
                    raise ArtifactError(f"bundled artifact {entry.name} extra_files must be a JSON object")
                if isinstance(raw_extras, dict):
                    for ef_key, expected_ef_sha in sorted(raw_extras.items()):
                        ef_clean = _validate_extra_filename(str(ef_key), wf)
                        ef_path = entry / ef_clean
                        if not ef_path.is_file():
                            raise ArtifactError(f"bundled artifact {entry.name} missing extra file {ef_clean!r}")
                        if _sha256_file(ef_path) != str(expected_ef_sha):
                            raise ArtifactError(
                                f"bundled artifact {entry.name} extra file {ef_clean!r} SHA-256 mismatch"
                            )
                        extra_paths[ef_clean] = ef_path
                raw_ts_file = am.get("trainer_source_file")
                raw_ts_sha = am.get("trainer_source_sha256")
                ts_path: Path | None = None
                if (raw_ts_file is not None) != (raw_ts_sha is not None):
                    raise ArtifactError(
                        f"bundled artifact {entry.name} has inconsistent trainer_source metadata"
                    )
                if raw_ts_file is not None:
                    if str(raw_ts_file) != TRAINER_SOURCE_FILENAME:
                        raise ArtifactError(
                            f"bundled artifact {entry.name} has invalid trainer_source_file {raw_ts_file!r}"
                        )
                    ts_cand = entry / TRAINER_SOURCE_FILENAME
                    if not ts_cand.is_file() or ts_cand.is_symlink():
                        raise ArtifactError(
                            f"bundled artifact {entry.name} missing trainer_source.py"
                        )
                    if ts_cand.lstat().st_size > _MAX_TRAINER_SOURCE_BYTES:
                        raise ArtifactError(
                            f"bundled artifact {entry.name} trainer_source.py exceeds "
                            f"{_MAX_TRAINER_SOURCE_BYTES} bytes"
                        )
                    if _sha256_file(ts_cand) != str(raw_ts_sha):
                        raise ArtifactError(
                            f"bundled artifact {entry.name} trainer_source.py SHA-256 mismatch"
                        )
                    ts_path = ts_cand
                raw_md_file = am.get("model_def_file")
                raw_md_sha = am.get("model_def_sha256")
                md_path: Path | None = None
                if (raw_md_file is not None) != (raw_md_sha is not None):
                    raise ArtifactError(
                        f"bundled artifact {entry.name} has inconsistent model_def metadata"
                    )
                if raw_md_file is not None:
                    if str(raw_md_file) != MODEL_DEF_FILENAME:
                        raise ArtifactError(
                            f"bundled artifact {entry.name} has invalid model_def_file {raw_md_file!r}"
                        )
                    md_cand = entry / MODEL_DEF_FILENAME
                    if not md_cand.is_file() or md_cand.is_symlink():
                        raise ArtifactError(f"bundled artifact {entry.name} missing model_def.py")
                    if md_cand.lstat().st_size > MAX_MODEL_DEF_BYTES:
                        raise ArtifactError(
                            f"bundled artifact {entry.name} model_def.py exceeds {MAX_MODEL_DEF_BYTES} bytes"
                        )
                    if _sha256_file(md_cand) != str(raw_md_sha):
                        raise ArtifactError(f"bundled artifact {entry.name} model_def.py SHA-256 mismatch")
                    md_path = md_cand
                raw_gen = am.get("created_by_gen", 0)
                if isinstance(raw_gen, bool) or not isinstance(raw_gen, int):
                    raise ArtifactError(f"bundled artifact {entry.name} has invalid created_by_gen {raw_gen!r}")
                for dict_key in ("config", "feature_schema", "metrics"):
                    dict_val = am.get(dict_key)
                    if dict_val is not None and not isinstance(dict_val, dict):
                        raise ArtifactError(f"bundled artifact {entry.name} {dict_key} must be a JSON object")
                raw_tasks = am.get("train_tasks")
                if raw_tasks is not None and (
                    not isinstance(raw_tasks, list) or not all(isinstance(t, str) for t in raw_tasks)
                ):
                    raise ArtifactError(f"bundled artifact {entry.name} train_tasks must be a list of task ids")
                raw_acq_models = am.get("acquired_models")
                if raw_acq_models is not None and (
                    not isinstance(raw_acq_models, list) or not all(isinstance(m, dict) for m in raw_acq_models)
                ):
                    raise ArtifactError(
                        f"bundled artifact {entry.name} acquired_models must be a list of JSON objects"
                    )
                raw_acq_pkgs = am.get("acquired_packages")
                if raw_acq_pkgs is not None and (
                    not isinstance(raw_acq_pkgs, list) or not all(isinstance(p, str) for p in raw_acq_pkgs)
                ):
                    raise ArtifactError(f"bundled artifact {entry.name} acquired_packages must be a list of strings")
                for str_key in (
                    "max_stage",
                    "code_digest",
                    "inference_track",
                    "device_used",
                    "parent_artifact_digest",
                    "optimization_note",
                    "created_by_run",
                    "created_at",
                ):
                    str_val = am.get(str_key)
                    if str_val is not None and not isinstance(str_val, str):
                        raise ArtifactError(f"bundled artifact {entry.name} {str_key} must be a string")
                save_kwargs: dict[str, Any] = {
                    "name": am["name"],
                    "kind": am["kind"],
                    "trainer": am["trainer"],
                    "weights": wpath,
                    "weights_filename": wf,
                    "extra_files": extra_paths or None,
                    "config": am.get("config") or {},
                    "train_tasks": raw_tasks or [],
                    "max_stage": am.get("max_stage") if am.get("max_stage") is not None else MAX_STAGE_STANDALONE,
                    "feature_schema": am.get("feature_schema") or {},
                    "code_digest": am.get("code_digest") or "",
                    "metrics": am.get("metrics") or {},
                    "trainer_source": ts_path,
                    "model_def": md_path,
                    "inference_track": am.get("inference_track"),
                    "device_used": am.get("device_used") or "",
                    "parent_artifact_digest": am.get("parent_artifact_digest") or "",
                    "optimization_note": am.get("optimization_note") or "",
                    "acquired_models": raw_acq_models,
                    "acquired_packages": raw_acq_pkgs,
                    "created_by_run": am.get("created_by_run") or "",
                    "created_by_gen": raw_gen,
                    "created_at": am.get("created_at"),
                }
                staged = staging_store.save(**save_kwargs)
                if staged["digest"] != entry.name:
                    raise ArtifactError(
                        f"bundled artifact digest mismatch: directory {entry.name} vs computed {staged['digest']}"
                    )
                staging_store.verify(staged["digest"], require_prefix_stage=False)
                staged_specs.append((entry.name, save_kwargs))
                staged_digests.add(staged["digest"])

        declared_artifacts = meta.get("artifacts")
        if declared_artifacts is not None:
            if not isinstance(declared_artifacts, list) or not all(isinstance(d, str) for d in declared_artifacts):
                raise ArtifactError("bundle_manifest.json artifacts must be a list of digest strings")
            declared_set = {d.strip().lower() for d in declared_artifacts}
            missing_declared = [d for d in declared_artifacts if d.strip().lower() not in staged_digests]
            if missing_declared:
                raise ArtifactError(
                    f"bundle missing declared artifact(s): {', '.join(d[:12] for d in missing_declared)}"
                )
            extra_undeclared = sorted(staged_digests - declared_set)
            if extra_undeclared:
                raise ArtifactError(
                    f"bundle contains undeclared artifact(s): {', '.join(d[:12] for d in extra_undeclared)}"
                )

        # Commit ONLY after every artifact and the harness pass full verification in staging.
        imported_artifacts: list[str] = []
        for expected_art_digest, save_kwargs in staged_specs:
            saved = art_store.save(**save_kwargs)
            if saved["digest"] != expected_art_digest:
                raise ArtifactError(
                    f"bundled artifact digest mismatch: directory {expected_art_digest} vs computed {saved['digest']}"
                )
            art_store.verify(saved["digest"], require_prefix_stage=False)
            imported_artifacts.append(saved["digest"])
        stored = store_harness(loaded)

    return {
        "harness_digest": stored.digest,
        "harness_name": stored.name,
        "artifacts_imported": imported_artifacts,
    }


__all__ = [
    "ALLOWED_WEIGHT_SUFFIXES",
    "ARTIFACT_SCHEMA",
    "BUNDLE_SCHEMA",
    "FORBIDDEN_WEIGHT_SUFFIXES",
    "MAX_MODEL_DEF_BYTES",
    "MAX_STAGE_STANDALONE",
    "MAX_TRAINER_SOURCE_BYTES",
    "MODEL_DEF_FILENAME",
    "MODEL_TOOLS_MANIFEST_SCHEMA",
    "MODEL_TOOLS_RELPATH",
    "TRAINER_SOURCE_FILENAME",
    "VALID_DEVICES_USED",
    "VALID_INFERENCE_TRACKS",
    "ArtifactError",
    "ArtifactStore",
    "_safe_rmtree_child",
    "artifact_store_root",
    "bundle_harness_with_artifacts",
    "extract_model_tools_families",
    "get_artifact",
    "import_harness_bundle",
    "list_artifacts",
    "load_safetensors",
    "load_weight_tensors",
    "resolve_artifact_family",
    "save_artifact",
    "save_safetensors",
    "scan_harness_model_tools",
    "validate_model_tools_manifest",
    "verify_artifact",
]
