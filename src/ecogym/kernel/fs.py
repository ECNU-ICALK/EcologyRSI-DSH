"""Safe directory copying without symlinks, hardlinks, or unbounded file trees."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Callable, Collection
from pathlib import Path


class CopyError(RuntimeError):
    """A directory tree violates regular-file, link, or size limits."""


def _walk_regular_tree(
    source: Path,
    target: Path | None,
    *,
    max_files: int,
    max_bytes: int,
    skip_dirs: Collection[str] = (),
    skip_file: Callable[[str], bool] | None = None,
    hash_header: bytes | None = None,
) -> str:
    if source.is_symlink() or not source.is_dir():
        raise CopyError(f"{source.name} must be a directory")
    sha = hashlib.sha256(hash_header) if hash_header is not None else None
    skip_set = set(skip_dirs)
    count = total = 0
    for directory, names, filenames in os.walk(source, followlinks=False):
        kept = sorted(name for name in names if name not in skip_set and not name.startswith("."))
        for name in kept:
            if os.path.islink(os.path.join(directory, name)):
                raise CopyError(f"{name}: symlinks are not allowed")
        names[:] = kept
        for name in sorted(filenames):
            if skip_file is not None and skip_file(name):
                continue
            path = Path(directory) / name
            relative = path.relative_to(source)
            try:
                info = os.lstat(path)
            except OSError as error:
                raise CopyError(f"{relative}: {error}") from None
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
                raise CopyError(f"{relative}: only regular files are allowed")
            if info.st_nlink > 1:
                raise CopyError(f"{relative}: hard links are not allowed")
            count += 1
            if count > max_files or total + info.st_size > max_bytes:
                raise CopyError(f"more than {max_files} files or {max_bytes} bytes")
            open_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
            try:
                descriptor = os.open(path, open_flags)
            except OSError as error:
                raise CopyError(f"{relative}: {error}") from None
            try:
                try:
                    finfo = os.fstat(descriptor)
                except OSError as error:
                    raise CopyError(f"{relative}: {error}") from None
                if not stat.S_ISREG(finfo.st_mode):
                    raise CopyError(f"{relative}: only regular files are allowed")
                if finfo.st_nlink > 1:
                    raise CopyError(f"{relative}: hard links are not allowed")
            except BaseException:
                os.close(descriptor)
                raise
            remaining = max_bytes - total
            try:
                stream = os.fdopen(descriptor, "rb")
            except OSError as error:
                os.close(descriptor)
                raise CopyError(f"{relative}: {error}") from None
            except BaseException:
                os.close(descriptor)
                raise
            try:
                with stream:
                    data = stream.read(remaining + 1)
            except OSError as error:
                raise CopyError(f"{relative}: {error}") from None
            if len(data) > remaining:
                raise CopyError(f"more than {max_files} files or {max_bytes} bytes")
            total += len(data)
            if target is not None:
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
            if sha is not None:
                sha.update(f"{relative.as_posix()}\n{len(data)}\n".encode())
                sha.update(data)
    return sha.hexdigest() if sha is not None else ""


def copy_regular_tree(
    source: Path,
    target: Path,
    *,
    max_files: int,
    max_bytes: int,
    skip_dirs: Collection[str] = (),
    skip_file: Callable[[str], bool] | None = None,
    hash_header: bytes | None = None,
) -> str:
    """Copy regular files from ``source`` to ``target`` without following links; returns SHA-256 when ``hash_header``
    is provided, else an empty string."""

    return _walk_regular_tree(
        source,
        target,
        max_files=max_files,
        max_bytes=max_bytes,
        skip_dirs=skip_dirs,
        skip_file=skip_file,
        hash_header=hash_header,
    )


def hash_regular_tree(
    source: Path,
    *,
    max_files: int,
    max_bytes: int,
    skip_dirs: Collection[str] = (),
    skip_file: Callable[[str], bool] | None = None,
    hash_header: bytes,
) -> str:
    """Hash regular files under ``source`` with the exact same traversal and link/size checks as
    ``copy_regular_tree`` without copying files to disk."""

    return _walk_regular_tree(
        source,
        None,
        max_files=max_files,
        max_bytes=max_bytes,
        skip_dirs=skip_dirs,
        skip_file=skip_file,
        hash_header=hash_header,
    )


__all__ = ["CopyError", "copy_regular_tree", "hash_regular_tree"]
