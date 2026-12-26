"""Dataset registry, data-root resolution and a load cache.

Domain packs register their dataset specs here. Source files live under a
data root: ``$ECOGYM_DATA_ROOT`` if set, otherwise ``~/.ecogym/data``.
Parsed frames are cached as ``.npz`` under ``$ECOGYM_CACHE_DIR`` (default
``~/.cache/ecogym``), keyed by the spec digest, the loader version, the
registered loader revision/code fingerprint, and the size and modification
time of every source file.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

from ..kernel.canonical import digest
from .frame import Frame, _frame_digest, _readonly
from .loaders import LOADERS, loader_fingerprint, source_files
from .spec import ColumnSpec, DatasetSpec, load_dataset_spec

LOADER_VERSION = "ecogym.loaders/6"
_SPECS: dict[str, DatasetSpec] = {}


def register_dataset(path: str | Path) -> DatasetSpec:
    spec = load_dataset_spec(path)
    existing = _SPECS.get(spec.id)
    if existing is not None and existing.digest != spec.digest:
        raise ValueError(f"dataset {spec.id} is registered twice with different specs")
    _SPECS[spec.id] = spec
    return spec


def dataset_spec(dataset_id: str) -> DatasetSpec:
    try:
        return _SPECS[dataset_id]
    except KeyError:
        raise KeyError(f"unknown dataset {dataset_id}; known: {', '.join(sorted(_SPECS)) or 'none'}") from None


def dataset_specs() -> list[DatasetSpec]:
    return [_SPECS[key] for key in sorted(_SPECS)]


def data_root() -> Path:
    configured = os.environ.get("ECOGYM_DATA_ROOT")
    return Path(configured).expanduser() if configured else Path.home() / ".ecogym" / "data"


def dataset_dir(spec: DatasetSpec, root: Path | None = None) -> Path:
    primary = (root or data_root()) / spec.path
    if primary.is_dir():
        return primary
    if root is None and spec.bundled_dir is not None and spec.bundled_dir.is_dir():
        return spec.bundled_dir
    return primary


def cache_dir() -> Path:
    """Where parsed frames are cached (whole datasets, sealed periods included)."""

    return Path(os.environ.get("ECOGYM_CACHE_DIR") or Path.home() / ".cache" / "ecogym").expanduser()


_cache_dir = cache_dir


def _cache_key(spec: DatasetSpec, directory: Path) -> str:
    files = []
    for path in source_files(spec, directory):
        stat = path.stat()
        files.append([str(path.relative_to(directory)), stat.st_size, stat.st_mtime_ns])
    return digest({
        "spec": spec.digest,
        "loader": LOADER_VERSION,
        "loader_fingerprint": loader_fingerprint(spec),
        "files": files,
    })


def _save(frame: Frame, path: Path) -> None:
    """Write the cache file atomically. Each writer has a temporary file of its own: two processes (or threads)
    opening the same dataset at a cold start shared one temporary name, and the second rename failed with
    FileNotFoundError (2026-11-18 review). A cache that cannot be written is skipped; the frame is loaded."""

    names = sorted(frame.columns)
    values = np.stack([frame.columns[name] for name in names], axis=1) if names else np.zeros((len(frame), 0))
    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp.npz", dir=path.parent)
        temporary = Path(name)
        with os.fdopen(descriptor, "wb") as stream:
            payload: dict[str, np.ndarray] = {
                "time": frame.time,
                "episode": frame.episode,
                "present": frame.present,
                "episode_ids": np.array(frame.episode_ids, dtype=str),
                "names": np.array(names, dtype=str),
                "values": values,
                "digest": np.array(frame.digest),
            }
            if frame.vintages:
                vnames = sorted(frame.vintages)
                payload["format"] = np.array("ecogym.frame/2")
                payload["vintage_names"] = np.array(vnames, dtype=str)
                for idx, vname in enumerate(vnames):
                    payload[f"vintage_{idx}"] = np.ascontiguousarray(frame.vintages[vname], dtype=np.float64)
            if frame.segment_id is not None:
                payload["segment_id"] = np.ascontiguousarray(frame.segment_id, dtype=np.int64)
            np.savez_compressed(stream, **payload)
        temporary.replace(path)
        temporary = None
    except OSError:
        pass
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _load(path: Path, spec: DatasetSpec) -> Frame | None:
    try:
        with np.load(path, allow_pickle=False) as stored:
            names = [str(name) for name in stored["names"]]
            values = stored["values"]
            columns = {name: _readonly(np.ascontiguousarray(values[:, index])) for index, name in enumerate(names)}
            time = _readonly(stored["time"].astype(np.int64))
            episode = _readonly(stored["episode"].astype(np.int32))
            present = _readonly(stored["present"].astype(bool))
            episode_ids = tuple(str(name) for name in stored["episode_ids"])
            expected = str(stored["digest"])
            vintages: dict[str, np.ndarray] = {}
            if "vintage_names" in stored.files or "format" in stored.files:
                fmt = str(stored["format"]) if "format" in stored.files else ""
                if fmt != "ecogym.frame/2" or "vintage_names" not in stored.files:
                    return None
                vnames = [str(name) for name in stored["vintage_names"]]
                for idx, vname in enumerate(vnames):
                    key = f"vintage_{idx}"
                    if key not in stored.files:
                        return None
                    arr = np.ascontiguousarray(stored[key], dtype=np.float64)
                    if arr.ndim != 2 or arr.shape[0] != time.shape[0] or arr.shape[1] < 1:
                        return None
                    vintages[vname] = _readonly(arr)
            segment_id: np.ndarray | None = None
            if "segment_id" in stored.files:
                seg_arr = np.ascontiguousarray(stored["segment_id"], dtype=np.int64)
                if seg_arr.ndim != 1 or seg_arr.shape != time.shape:
                    return None
                segment_id = _readonly(seg_arr)
    except (OSError, KeyError, ValueError):
        return None
    try:
        specs = {name: spec.column(name) for name in names}
        vintage_specs: dict[str, ColumnSpec] = {name: spec.column(name) for name in vintages}
    except KeyError:
        return None
    actual = _frame_digest(
        spec.id,
        spec.step,
        episode_ids,
        time,
        episode,
        present,
        columns,
        specs,
        vintages=vintages,
        vintage_specs=vintage_specs,
        segment_id=segment_id,
    )
    if actual != expected:
        return None
    return Frame(
        spec.id,
        spec.step,
        time,
        episode,
        episode_ids,
        present,
        columns,
        specs,
        actual,
        vintages=vintages,
        vintage_specs=vintage_specs,
        segment_id=segment_id,
    )


def load_frame(dataset: str | DatasetSpec, *, root: Path | None = None, cache: bool = True) -> Frame:
    spec = dataset if isinstance(dataset, DatasetSpec) else dataset_spec(dataset)
    directory = dataset_dir(spec, root)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"data for {spec.id} not found at {directory}; set ECOGYM_DATA_ROOT to the directory holding {spec.path}"
        )
    try:
        loader = LOADERS[spec.loader]
    except KeyError:
        raise ValueError(f"{spec.id} names unknown loader {spec.loader}") from None
    cached = _cache_dir() / f"{spec.id}-{_cache_key(spec, directory)[:20]}.npz" if cache else None
    if cached is not None and cached.is_file():
        frame = _load(cached, spec)
        if frame is not None:
            return frame
    frame = loader(spec, directory)
    if cached is not None:
        _save(frame, cached)
    return frame


__all__ = [
    "LOADER_VERSION",
    "cache_dir",
    "data_root",
    "dataset_dir",
    "dataset_spec",
    "dataset_specs",
    "load_frame",
    "register_dataset",
]
