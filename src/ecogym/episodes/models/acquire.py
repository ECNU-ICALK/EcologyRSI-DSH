"""Host-side controlled dynamic acquisition of ML packages and pretrained model weights.

Design & security invariants:
- What to install or download is NEVER hardcoded or pre-downloaded ahead of time; the Agent
  decides dynamically during research/evolution whether to design & train from scratch, install
  open-source PyPI frameworks, and/or download HuggingFace weights.
- All installs and downloads execute strictly on the HOST. Sandboxed training/inference runs
  100% network-isolated with ``HF_HUB_OFFLINE=1`` and read-only access to ``acquired_models_root()``.
- ``HF_TOKEN`` / ``HUGGING_FACE_HUB_TOKEN`` may be used ONLY in host-side HuggingFace API calls
  and NEVER enter sandbox environments.
- Package specs undergo strict PEP 508 validation (rejecting flags, URLs, paths, shell
  metacharacters, and the protected ``ecogym`` package), and installed ``torch`` is protected via
  constraints (``protect_torch=True``) so CUDA wheels are never silently clobbered by CPU wheels.
"""

from __future__ import annotations

import contextlib
import copy
import fnmatch
import inspect
import json
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..sandbox import ecogym_home

ACQUIRED_MODELS_DIR_ENV = "ECOGYM_ACQUIRED_MODELS_DIR"
MAX_ACQUIRED_REPO_GB_ENV = "ECOGYM_MAX_ACQUIRED_REPO_GB"
MAX_ACQUIRED_TOTAL_GB_ENV = "ECOGYM_MAX_ACQUIRED_TOTAL_GB"

DEFAULT_MAX_ACQUIRED_REPO_GB = 6.0
DEFAULT_MAX_ACQUIRED_TOTAL_GB = 12.0
MAX_PACKAGES_PER_CALL = 8
MAX_GLOB_PATTERNS = 64
ACQUIRED_REGISTRY_SCHEMA = "ecogym.acquired-resources/1"
PROTECTED_PACKAGES: frozenset[str] = frozenset({"ecogym"})
_DOWNLOAD_META_FILENAME = ".ecogym_download_meta.json"

_FORBIDDEN_SPEC_SUBSTRINGS: tuple[str, ...] = (
    "://",
    "git+",
    "hg+",
    "svn+",
    "bzr+",
    "..",
    "/",
    "\\",
    "@",
)
_SHELL_META_CHARS: frozenset[str] = frozenset(";|&$`(){}\"'#?^*\\")
_PEP508_SPEC_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9])?)"
    r"(?:\[(?P<extras>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
    r"(?:[ ]*,[ ]*[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)*)\])?"
    r"(?:[ ]*(?P<specifiers>"
    r"(?:==|!=|>=|<=|~=|>(?!=)|<(?!=))[ ]*[0-9][A-Za-z0-9._+-]*"
    r"(?:[ ]*,[ ]*(?:==|!=|>=|<=|~=|>(?!=)|<(?!=))[ ]*[0-9][A-Za-z0-9._+-]*)*"
    r"))?$"
)
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_REVISION_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
_SYSTEM_UNSAFE_CHMOD_ROOTS: frozenset[Path] = frozenset({
    Path("/"),
    Path("/bin"),
    Path("/etc"),
    Path("/lib"),
    Path("/opt"),
    Path("/sbin"),
    Path("/System"),
    Path("/usr"),
    Path("/usr/local"),
    Path("/var"),
})

_REGISTRY_LOCK = threading.Lock()


def acquired_models_root() -> Path:
    """Resolve the acquired models directory (``ECOGYM_ACQUIRED_MODELS_DIR`` or ``$ECOGYM_HOME/acquired_models``)."""

    configured = os.environ.get(ACQUIRED_MODELS_DIR_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    return ecogym_home() / "acquired_models"


def _normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _extract_pkg_name(validated_spec: str) -> str:
    match = _PEP508_SPEC_RE.match(validated_spec)
    if match is None:
        raise ValueError(f"invalid package spec {validated_spec!r}")
    return _normalize_pkg_name(match.group("name"))


def validate_package_spec(spec: str) -> str:
    """Strictly validate a PEP 508 PyPI package requirement string.

    Allows package names ``[A-Za-z0-9][A-Za-z0-9._-]*``, optional extras ``[...]``, and
    optional version specifiers ``==, !=, >=, <=, >, <, ~=``. Strictly rejects CLI flags
    (leading ``-``), direct URLs (``@``, ``http://``, ``https://``, ``git+``, ``file://``),
    path separators / traversal, shell metacharacters, newlines, and the protected ``ecogym``
    package.
    """

    if not isinstance(spec, str):
        raise ValueError(f"package spec must be a string, got {type(spec).__name__}")
    if any(ch in spec for ch in ("\n", "\r", "\x00", "\t")):
        raise ValueError(f"package spec contains forbidden control/newline characters: {spec!r}")
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("package spec must not be empty")
    if len(cleaned) > 256:
        raise ValueError(f"package spec exceeds maximum length (256): {cleaned[:40]!r}...")
    if cleaned.startswith("-"):
        raise ValueError(f"package spec must not start with '-' (CLI flag injection rejected): {cleaned!r}")
    lowered = cleaned.lower()
    for bad in _FORBIDDEN_SPEC_SUBSTRINGS:
        if bad in lowered:
            raise ValueError(f"package spec contains forbidden URL/path token {bad!r}: {cleaned!r}")
    if any(ch in _SHELL_META_CHARS for ch in cleaned):
        raise ValueError(f"package spec contains forbidden shell metacharacter: {cleaned!r}")
    match = _PEP508_SPEC_RE.match(cleaned)
    if match is None:
        raise ValueError(
            f"invalid PEP 508 PyPI requirement {cleaned!r}; expected '<name>[extras][==|!=|>=|<=|>|<|~=version]'"
        )
    norm_name = _normalize_pkg_name(match.group("name"))
    if norm_name in PROTECTED_PACKAGES:
        raise ValueError(f"cannot install or override protected core package {norm_name!r}")
    return cleaned


def validate_repo_id(repo_id: str) -> str:
    """Strictly validate a HuggingFace ``owner/repo`` identifier (rejecting path traversal)."""

    if not isinstance(repo_id, str):
        raise ValueError(f"repo_id must be a string, got {type(repo_id).__name__}")
    if any(ch in repo_id for ch in ("\n", "\r", "\x00", "\t")):
        raise ValueError(f"repo_id contains forbidden control/newline characters: {repo_id!r}")
    cleaned = repo_id.strip()
    if not cleaned:
        raise ValueError("repo_id must not be empty")
    if len(cleaned) > 200:
        raise ValueError(f"repo_id exceeds maximum length (200): {cleaned[:40]!r}...")
    if ".." in cleaned or "\\" in cleaned or "://" in cleaned:
        raise ValueError(f"repo_id contains forbidden path/URL sequence: {cleaned!r}")
    if not _REPO_ID_RE.match(cleaned):
        raise ValueError(
            f"invalid HuggingFace repo_id {cleaned!r}; expected 'owner/repo' matching {_REPO_ID_RE.pattern}"
        )
    return cleaned


def validate_revision(revision: str | None) -> str | None:
    """Strictly validate an optional HuggingFace git revision (branch, tag, or commit SHA)."""

    if revision is None:
        return None
    if not isinstance(revision, str):
        raise ValueError(f"revision must be a string or None, got {type(revision).__name__}")
    if any(ch in revision for ch in ("\n", "\r", "\x00", "\t")):
        raise ValueError(f"revision contains forbidden control/newline characters: {revision!r}")
    cleaned = revision.strip()
    if not cleaned:
        return None
    if cleaned.startswith("-") or cleaned.startswith("/") or cleaned.endswith("/"):
        raise ValueError(f"invalid revision {cleaned!r}: must not start with '-' or start/end with '/'")
    if ".." in cleaned or "//" in cleaned or "\\" in cleaned:
        raise ValueError(f"invalid revision {cleaned!r}: path traversal or repeated slashes rejected")
    if not _REVISION_RE.match(cleaned):
        raise ValueError(f"invalid revision {cleaned!r}; expected pattern {_REVISION_RE.pattern}")
    if any(seg in ("", ".", "..") for seg in cleaned.split("/")):
        raise ValueError(f"invalid revision {cleaned!r}: unsafe path segment")
    return cleaned


def validate_glob_patterns(
    patterns: Sequence[str] | str | None,
    *,
    label: str = "patterns",
) -> list[str] | None:
    """Validate optional HuggingFace snapshot glob patterns, rejecting traversal and absolute paths."""

    if patterns is None:
        return None
    if isinstance(patterns, str):
        raw_items = [patterns] if patterns.strip() else []
    elif isinstance(patterns, Sequence) and not isinstance(patterns, (bytes, bytearray)):
        raw_items = list(patterns)
    else:
        raise ValueError(f"{label} must be a sequence of glob strings or None, got {type(patterns).__name__}")
    if not raw_items:
        return None
    if len(raw_items) > MAX_GLOB_PATTERNS:
        raise ValueError(f"{label} exceeds maximum count ({MAX_GLOB_PATTERNS})")
    cleaned_list: list[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            raise ValueError(f"{label} entries must be strings, got {type(item).__name__}")
        if any(ch in item for ch in ("\n", "\r", "\x00", "\t")):
            raise ValueError(f"{label} entry contains forbidden control characters: {item!r}")
        clean = item.strip()
        if not clean:
            raise ValueError(f"{label} must not contain empty patterns")
        if len(clean) > 256:
            raise ValueError(f"{label} entry exceeds maximum length (256): {clean[:40]!r}...")
        if clean.startswith("/") or clean.startswith("\\") or clean.startswith("~") or "\\" in clean:
            raise ValueError(f"{label} entry must be a relative POSIX glob (absolute/backslash rejected): {clean!r}")
        if ".." in clean or ":" in clean:
            raise ValueError(f"{label} entry contains forbidden traversal or URI token: {clean!r}")
        cleaned_list.append(clean)
    return cleaned_list


def _chmod_readable_tree(root: Path) -> None:
    """Apply world-readable/traversable ``a+rX`` permissions recursively without following symlinks."""

    if not root.exists() or root.is_symlink():
        return

    def _apply(path: Path, *, is_dir: bool) -> None:
        try:
            st = path.lstat()
        except OSError:
            return
        if stat.S_ISLNK(st.st_mode):
            return
        cur = stat.S_IMODE(st.st_mode)
        add = 0o555 if is_dir else (0o555 if (cur & 0o111) else 0o444)
        new_mode = cur | add
        if new_mode != cur:
            with contextlib.suppress(OSError):
                os.chmod(path, new_mode)

    _apply(root, is_dir=root.is_dir())
    if not root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        for dname in dirnames:
            _apply(base / dname, is_dir=True)
        for fname in filenames:
            _apply(base / fname, is_dir=False)


def _verify_no_escaping_symlinks(target_dir: Path) -> None:
    """Ensure ``target_dir`` and every entry inside it contain zero escaping or absolute symlinks."""

    if target_dir.is_symlink():
        raise ValueError(f"acquired model directory {target_dir} must not be a symlink")
    root_resolved = target_dir.resolve()
    if not root_resolved.is_dir():
        raise ValueError(f"acquired model directory {target_dir} does not exist")

    def _check_entry(entry: Path) -> None:
        if not entry.is_symlink():
            return
        try:
            raw_link = os.readlink(entry)
        except OSError as exc:
            raise ValueError(f"unreadable symlink in downloaded model tree ({entry.name!r}): {exc}") from None
        if os.path.isabs(raw_link):
            raise ValueError(
                f"downloaded model tree contains forbidden absolute symlink {entry.name!r} -> {raw_link!r}"
            )
        try:
            resolved_target = (entry.parent / raw_link).resolve()
        except (OSError, RuntimeError) as exc:
            raise ValueError(
                f"downloaded model tree contains unresolvable/cyclic symlink {entry.name!r}: {exc}"
            ) from None
        if not resolved_target.is_relative_to(root_resolved):
            raise ValueError(
                f"downloaded model tree contains symlink escaping target directory: {entry.name!r} -> {raw_link!r}"
            )

    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        base = Path(dirpath)
        for dname in dirnames:
            _check_entry(base / dname)
        for fname in filenames:
            _check_entry(base / fname)


def _tree_stats(root: Path, *, exclude_names: frozenset[str] = frozenset()) -> tuple[int, int]:
    """Return ``(total_bytes, files_count)`` for regular files under ``root`` without following symlinks."""

    if not root.is_dir() or root.is_symlink():
        return 0, 0
    total_bytes = 0
    files_count = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        if Path(dirpath) == root and exclude_names:
            dirnames[:] = [d for d in dirnames if d not in exclude_names and not d.startswith(".staging-")]
        else:
            dirnames[:] = [d for d in dirnames if not d.startswith(".staging-")]
        base = Path(dirpath)
        for fname in filenames:
            if Path(dirpath) == root and fname in exclude_names:
                continue
            fpath = base / fname
            try:
                st = fpath.lstat()
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                total_bytes += int(st.st_size)
                files_count += 1
    return total_bytes, files_count


class AcquiredResourceRegistry:
    """Thread-safe, atomically persisted manifest of dynamically acquired packages and model weights."""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root).expanduser() if root is not None else acquired_models_root()

    @property
    def registry_path(self) -> Path:
        return self.root / "registry.json"

    def _empty_state(self) -> dict[str, Any]:
        return {
            "schema": ACQUIRED_REGISTRY_SCHEMA,
            "updated_at": "",
            "packages": {},
            "models": {},
        }

    def _read_locked(self) -> dict[str, Any]:
        path = self.registry_path
        if not path.is_file() or path.is_symlink():
            return self._empty_state()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return self._empty_state()
        if not isinstance(data, dict):
            return self._empty_state()
        packages = data.get("packages") if isinstance(data.get("packages"), dict) else {}
        models = data.get("models") if isinstance(data.get("models"), dict) else {}
        return {
            "schema": str(data.get("schema") or ACQUIRED_REGISTRY_SCHEMA),
            "updated_at": str(data.get("updated_at") or ""),
            "packages": copy.deepcopy(packages),
            "models": copy.deepcopy(models),
        }

    def _write_locked(self, state: Mapping[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(self.root, stat.S_IMODE(self.root.stat().st_mode) | 0o555)
        payload = {
            "schema": ACQUIRED_REGISTRY_SCHEMA,
            "updated_at": datetime.now(UTC).isoformat(),
            "packages": dict(state.get("packages") or {}),
            "models": dict(state.get("models") or {}),
        }
        tmp = self.root / f".registry.{os.getpid()}-{threading.get_ident()}.tmp"
        try:
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with contextlib.suppress(OSError):
                os.chmod(tmp, 0o644)
            os.replace(tmp, self.registry_path)
        finally:
            if tmp.exists():
                with contextlib.suppress(OSError):
                    tmp.unlink()

    def snapshot(self) -> dict[str, Any]:
        with _REGISTRY_LOCK:
            state = self._read_locked()
        return {
            "schema": state["schema"],
            "root": str(self.root),
            "updated_at": state["updated_at"],
            "packages": state["packages"],
            "models": state["models"],
        }

    def list_packages(self) -> list[dict[str, Any]]:
        with _REGISTRY_LOCK:
            state = self._read_locked()
        pkgs = state["packages"]
        return [copy.deepcopy(pkgs[k]) for k in sorted(pkgs) if isinstance(pkgs[k], dict)]

    def list_models(self) -> list[dict[str, Any]]:
        with _REGISTRY_LOCK:
            state = self._read_locked()
        models = state["models"]
        return [copy.deepcopy(models[k]) for k in sorted(models) if isinstance(models[k], dict)]

    def get_model(self, repo_id: str, *, revision: str | None = None) -> dict[str, Any] | None:
        clean_repo = validate_repo_id(repo_id)
        clean_rev = validate_revision(revision)
        with _REGISTRY_LOCK:
            state = self._read_locked()
        entry = state["models"].get(clean_repo)
        if not isinstance(entry, dict):
            return None
        if (
            clean_rev is not None
            and entry.get("revision") != clean_rev
            and entry.get("resolved_revision") != clean_rev
        ):
            return None
        return copy.deepcopy(entry)

    def record_package(
        self,
        name: str,
        *,
        spec: str = "",
        version: str = "",
        reason: str = "",
        model_python: Path | str | None = None,
        installed_at: str | None = None,
    ) -> dict[str, Any]:
        norm_name = _normalize_pkg_name(str(name).strip())
        if not norm_name:
            raise ValueError("package name must be non-empty")
        entry = {
            "name": norm_name,
            "spec": str(spec or norm_name),
            "version": str(version or ""),
            "reason": str(reason or ""),
            "model_python": str(model_python) if model_python is not None else "",
            "installed_at": installed_at or datetime.now(UTC).isoformat(),
        }
        with _REGISTRY_LOCK:
            state = self._read_locked()
            state["packages"][norm_name] = entry
            self._write_locked(state)
        return copy.deepcopy(entry)

    def record_model(
        self,
        repo_id: str,
        *,
        local_path: Path | str,
        revision: str | None = None,
        resolved_revision: str | None = None,
        size_bytes: int = 0,
        files_count: int = 0,
        reason: str = "",
        allow_patterns: Sequence[str] | None = None,
        ignore_patterns: Sequence[str] | None = None,
        downloaded_at: str | None = None,
    ) -> dict[str, Any]:
        clean_repo = validate_repo_id(repo_id)
        clean_rev = validate_revision(revision)
        clean_resolved = validate_revision(resolved_revision) if resolved_revision else None
        size_i = max(0, int(size_bytes))
        entry: dict[str, Any] = {
            "repo_id": clean_repo,
            "revision": clean_rev or clean_resolved or "main",
            "resolved_revision": clean_resolved or clean_rev or "",
            "local_path": str(Path(local_path).expanduser().resolve()),
            "size_bytes": size_i,
            "size_mb": round(size_i / (1024 * 1024), 2),
            "files_count": max(0, int(files_count)),
            "reason": str(reason or ""),
            "downloaded_at": downloaded_at or datetime.now(UTC).isoformat(),
        }
        if allow_patterns:
            entry["allow_patterns"] = list(allow_patterns)
        if ignore_patterns:
            entry["ignore_patterns"] = list(ignore_patterns)
        with _REGISTRY_LOCK:
            state = self._read_locked()
            state["models"][clean_repo] = entry
            self._write_locked(state)
        return copy.deepcopy(entry)


_PROBE_DIST_VERSIONS_SCRIPT = r"""
import importlib.metadata as md, json, sys
out = {}
for name in sys.argv[1:]:
    try:
        out[name] = md.version(name)
    except Exception:
        out[name] = None
print(json.dumps(out))
"""


def _probe_dist_versions(model_python: Path, names: Sequence[str]) -> dict[str, str | None]:
    if not names:
        return {}
    try:
        res = subprocess.run(
            [str(model_python), "-I", "-c", _PROBE_DIST_VERSIONS_SCRIPT, *names],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0:
            return {str(n): None for n in names}
        parsed = json.loads(res.stdout.strip() or "{}")
        if isinstance(parsed, dict):
            return {str(n): (str(parsed[n]) if parsed.get(n) is not None else None) for n in names}
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return {str(n): None for n in names}


def _probe_venv_prefix(model_python: Path) -> Path | None:
    try:
        res = subprocess.run(
            [str(model_python), "-I", "-c", "import sys; print(sys.prefix)"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode == 0 and res.stdout.strip():
            prefix = Path(res.stdout.strip()).resolve()
            if prefix.is_dir():
                return prefix
    except (OSError, subprocess.SubprocessError):
        pass
    fallback = model_python.expanduser().resolve().parent.parent
    return fallback if fallback.is_dir() else None


def _safe_chmod_venv_prefix(model_python: Path) -> None:
    prefix = _probe_venv_prefix(model_python)
    if prefix is None or prefix in _SYSTEM_UNSAFE_CHMOD_ROOTS or len(prefix.parts) < 2:
        return
    # Only walk virtual environments (pyvenv.cfg present) or explicit non-system env roots
    if not (prefix / "pyvenv.cfg").is_file() and prefix.parts[:2] in (("/", "usr"), ("/", "System")):
        return
    _chmod_readable_tree(prefix)


def install_model_package(
    packages: Sequence[str],
    *,
    model_python: Path | str | None = None,
    reason: str = "",
    timeout: float = 300.0,
    protect_torch: bool = True,
    root: Path | str | None = None,
) -> dict[str, Any]:
    """Install Agent-chosen PyPI packages into ``model_python`` on the HOST with strict PEP 508 validation.

    When ``protect_torch=True`` and ``torch`` is already installed inside ``model_python``, passes
    a temporary constraints file ``torch==<installed_version>`` so pip/uv never silently overwrites
    a CUDA PyTorch wheel with a CPU wheel.
    """

    t0 = time.monotonic()
    if isinstance(packages, (str, bytes, bytearray)) or not isinstance(packages, Sequence):
        raise ValueError("packages must be a non-empty sequence of PEP 508 requirement strings")
    raw_list = list(packages)
    if not raw_list:
        raise ValueError("packages must not be empty")
    if len(raw_list) > MAX_PACKAGES_PER_CALL:
        raise ValueError(f"too many packages in one call ({len(raw_list)} > {MAX_PACKAGES_PER_CALL})")

    validated_specs: list[str] = []
    seen_specs: set[str] = set()
    for raw in raw_list:
        clean = validate_package_spec(raw)
        if clean not in seen_specs:
            seen_specs.add(clean)
            validated_specs.append(clean)

    clean_reason = str(reason or "").strip()
    if model_python is None:
        resolved_py: Path | None = None
        with contextlib.suppress(Exception):
            from .catalog import resolve_model_python

            resolved_py = resolve_model_python()
        if resolved_py is None:
            return {
                "ok": False,
                "packages": validated_specs,
                "installed_versions": {},
                "protected_torch": None,
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "reason": clean_reason,
                "error": "model_python runtime not found; run `ecogym setup --with-models` or pass model_python",
            }
        py_path = resolved_py
    else:
        py_path = Path(model_python).expanduser()
    if not py_path.is_file() or not os.access(py_path, os.X_OK):
        return {
            "ok": False,
            "packages": validated_specs,
            "installed_versions": {},
            "protected_torch": None,
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "reason": clean_reason,
            "error": f"model_python not found or not executable: {py_path}",
        }

    protected_torch: str | None = None
    constraints_path: Path | None = None
    try:
        if protect_torch:
            torch_ver = _probe_dist_versions(py_path, ["torch"]).get("torch")
            if torch_ver:
                protected_torch = torch_ver
                fd, tmp_name = tempfile.mkstemp(prefix="ecogym-torch-constraints-", suffix=".txt")
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as stream:
                        stream.write(f"torch=={torch_ver}\n")
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_name)
                    raise
                constraints_path = Path(tmp_name)

        uv_bin = shutil.which("uv")
        cmd = (
            [uv_bin, "pip", "install", "--python", str(py_path)]
            if uv_bin
            else [str(py_path), "-m", "pip", "install"]
        )
        if constraints_path is not None:
            cmd += ["-c", str(constraints_path)]
        cmd += ["--", *validated_specs]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(5.0, float(timeout)),
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "packages": validated_specs,
                "installed_versions": {},
                "protected_torch": protected_torch,
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "reason": clean_reason,
                "error": f"package installation timed out after {float(timeout):.1f}s",
            }
        except OSError as exc:
            return {
                "ok": False,
                "packages": validated_specs,
                "installed_versions": {},
                "protected_torch": protected_torch,
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "reason": clean_reason,
                "error": f"package installer failed to start: {exc}",
            }

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()[-1200:]
            return {
                "ok": False,
                "packages": validated_specs,
                "installed_versions": {},
                "protected_torch": protected_torch,
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "reason": clean_reason,
                "error": f"package installation failed (code {proc.returncode}): {err_tail}",
            }

        _safe_chmod_venv_prefix(py_path)

        pkg_names = [_extract_pkg_name(s) for s in validated_specs]
        probed = _probe_dist_versions(py_path, pkg_names)
        installed_versions = {name: ver for name, ver in probed.items() if ver is not None}

        reg = AcquiredResourceRegistry(root=root)
        for spec_str, pkg_name in zip(validated_specs, pkg_names, strict=True):
            reg.record_package(
                pkg_name,
                spec=spec_str,
                version=str(installed_versions.get(pkg_name) or ""),
                reason=clean_reason,
                model_python=py_path,
            )

        with contextlib.suppress(Exception):
            from .catalog import invalidate_capability_cache

            invalidate_capability_cache()

        return {
            "ok": True,
            "packages": validated_specs,
            "installed_versions": installed_versions,
            "protected_torch": protected_torch,
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "reason": clean_reason,
        }
    finally:
        if constraints_path is not None and constraints_path.exists():
            with contextlib.suppress(OSError):
                constraints_path.unlink()


def _resolve_quota_gb(explicit: float | None, env_var: str, default: float) -> float:
    raw: Any = explicit
    if raw is None:
        env_val = os.environ.get(env_var, "").strip()
        raw = env_val if env_val else default
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid disk quota value {raw!r} ({env_var})") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"disk quota must be a positive finite number, got {raw!r}")
    return val


def _filter_hf_rfilename(
    rfilename: str,
    allow_patterns: Sequence[str] | None,
    ignore_patterns: Sequence[str] | None,
) -> bool:
    if allow_patterns and not any(fnmatch.fnmatch(rfilename, pat) for pat in allow_patterns):
        return False
    return not (ignore_patterns and any(fnmatch.fnmatch(rfilename, pat) for pat in ignore_patterns))


def _host_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    cleaned = token.strip()
    return cleaned if cleaned else None


def _host_has_huggingface_hub() -> bool:
    try:
        import huggingface_hub  # noqa: F401

        return True
    except ImportError:
        return False


def _resolve_hf_subprocess_python(model_python: Path | str | None) -> Path | None:
    if model_python is not None:
        cand = Path(model_python).expanduser()
        return cand if (cand.is_file() and os.access(cand, os.X_OK)) else None
    with contextlib.suppress(Exception):
        from .catalog import resolve_model_python

        return resolve_model_python()
    return None


_HF_MODEL_INFO_SUBPROCESS = r"""
import json, os, sys
from huggingface_hub import HfApi

cfg = json.loads(sys.argv[1])
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
api = HfApi(token=token)
info = api.model_info(cfg["repo_id"], revision=cfg.get("revision"), files_metadata=True)
siblings = []
for sib in getattr(info, "siblings", None) or []:
    rfn = getattr(sib, "rfilename", None)
    size = getattr(sib, "size", None)
    if rfn is not None:
        siblings.append({"rfilename": str(rfn), "size": int(size) if size is not None else None})
print(json.dumps({"sha": getattr(info, "sha", None), "siblings": siblings}))
"""

_HF_SNAPSHOT_SUBPROCESS = r"""
import inspect, json, os, sys
from huggingface_hub import snapshot_download

cfg = json.loads(sys.argv[1])
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
params = inspect.signature(snapshot_download).parameters
kwargs = {
    "repo_id": cfg["repo_id"],
    "local_dir": cfg["local_dir"],
}
if cfg.get("revision") is not None:
    kwargs["revision"] = cfg["revision"]
if cfg.get("allow_patterns") is not None:
    kwargs["allow_patterns"] = cfg["allow_patterns"]
if cfg.get("ignore_patterns") is not None:
    kwargs["ignore_patterns"] = cfg["ignore_patterns"]
if token and "token" in params:
    kwargs["token"] = token
if "local_dir_use_symlinks" in params:
    kwargs["local_dir_use_symlinks"] = False
out = snapshot_download(**kwargs)
print(json.dumps({"local_path": str(out)}))
"""


def _fetch_hf_model_info(
    repo_id: str,
    *,
    revision: str | None,
    allow_patterns: list[str] | None,
    ignore_patterns: list[str] | None,
    model_python: Path | str | None,
) -> dict[str, Any] | None:
    """Best-effort host-side metadata probe via ``HfApi.model_info(..., files_metadata=True)``."""

    raw_sha: str | None = None
    siblings: list[tuple[str, int | None]] = []

    if _host_has_huggingface_hub():
        try:
            from huggingface_hub import HfApi  # type: ignore[import-not-found]

            api = HfApi(token=_host_hf_token())
            info = api.model_info(repo_id, revision=revision, files_metadata=True)
            raw_sha = str(info.sha) if getattr(info, "sha", None) else None
            for sib in getattr(info, "siblings", None) or ():
                rfn = getattr(sib, "rfilename", None)
                size = getattr(sib, "size", None)
                if rfn is not None:
                    siblings.append((str(rfn), int(size) if size is not None else None))
        except Exception:
            return None
    else:
        py_exe = _resolve_hf_subprocess_python(model_python)
        if py_exe is None:
            return None
        payload = json.dumps({"repo_id": repo_id, "revision": revision})
        try:
            proc = subprocess.run(
                [str(py_exe), "-I", "-c", _HF_MODEL_INFO_SUBPROCESS, payload],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode != 0:
                return None
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            raw_sha = str(parsed["sha"]) if parsed.get("sha") else None
            for sib in parsed.get("siblings") or ():
                if isinstance(sib, dict) and sib.get("rfilename") is not None:
                    sz = sib.get("size")
                    siblings.append((str(sib["rfilename"]), int(sz) if sz is not None else None))
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None

    filtered_sizes: list[int] = []
    matched_count = 0
    for rfn, size in siblings:
        if _filter_hf_rfilename(rfn, allow_patterns, ignore_patterns):
            matched_count += 1
            if size is not None and size >= 0:
                filtered_sizes.append(size)
    return {
        "sha": raw_sha,
        "estimated_bytes": sum(filtered_sizes) if filtered_sizes else None,
        "files_count": matched_count,
    }


def _download_hf_snapshot(
    repo_id: str,
    *,
    revision: str | None,
    local_dir: Path,
    allow_patterns: list[str] | None,
    ignore_patterns: list[str] | None,
    model_python: Path | str | None,
    timeout: float = 900.0,
) -> tuple[bool, str]:
    """Execute ``huggingface_hub.snapshot_download`` strictly on the host into ``local_dir``."""

    if _host_has_huggingface_hub():
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

            params = inspect.signature(snapshot_download).parameters
            kwargs: dict[str, Any] = {
                "repo_id": repo_id,
                "local_dir": str(local_dir),
            }
            if revision is not None:
                kwargs["revision"] = revision
            if allow_patterns is not None:
                kwargs["allow_patterns"] = allow_patterns
            if ignore_patterns is not None:
                kwargs["ignore_patterns"] = ignore_patterns
            token = _host_hf_token()
            if token and "token" in params:
                kwargs["token"] = token
            if "local_dir_use_symlinks" in params:
                kwargs["local_dir_use_symlinks"] = False
            snapshot_download(**kwargs)
            return True, ""
        except Exception as exc:
            return False, f"huggingface_hub download failed: {type(exc).__name__}: {exc}"

    py_exe = _resolve_hf_subprocess_python(model_python)
    if py_exe is None:
        return (
            False,
            "huggingface_hub is not available in host Python or model_python; "
            "install it via install_model_package(['huggingface_hub'])",
        )
    payload = json.dumps({
        "repo_id": repo_id,
        "revision": revision,
        "local_dir": str(local_dir),
        "allow_patterns": allow_patterns,
        "ignore_patterns": ignore_patterns,
    })
    try:
        proc = subprocess.run(
            [str(py_exe), "-I", "-c", _HF_SNAPSHOT_SUBPROCESS, payload],
            capture_output=True,
            text=True,
            timeout=max(30.0, float(timeout)),
        )
    except subprocess.TimeoutExpired:
        return False, f"huggingface_hub download timed out after {float(timeout):.1f}s"
    except OSError as exc:
        return False, f"failed to invoke model_python for download: {exc}"
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()[-1200:]
        return False, f"huggingface_hub download failed (code {proc.returncode}): {err_tail}"
    return True, ""


def _read_download_meta(target_dir: Path) -> dict[str, Any] | None:
    meta_path = target_dir / _DOWNLOAD_META_FILENAME
    if not meta_path.is_file() or meta_path.is_symlink():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _target_dir_name(repo_id: str, revision: str | None) -> str:
    owner, repo = repo_id.split("/", 1)
    if revision is not None:
        short_rev = re.sub(r"[^A-Za-z0-9._-]", "_", revision)[:24]
        return f"{owner}__{repo}@{short_rev}"
    return f"{owner}__{repo}"


def _swap_dir_atomic(staging_dir: Path, target_dir: Path, dest_root: Path) -> None:
    """Replace ``target_dir`` with ``staging_dir`` strictly inside ``dest_root``."""

    resolved_root = dest_root.resolve()
    resolved_staging = staging_dir.resolve()
    resolved_target = target_dir.resolve()
    if resolved_staging.parent != resolved_root or resolved_target.parent != resolved_root:
        raise ValueError("refusing to move directories outside acquired_models_root")

    backup: Path | None = None
    try:
        if target_dir.exists() or target_dir.is_symlink():
            if target_dir.is_symlink():
                target_dir.unlink()
            else:
                backup = dest_root / f".backup-{target_dir.name}-{os.getpid()}-{threading.get_ident()}"
                target_dir.rename(backup)
        staging_dir.rename(target_dir)
    except BaseException:
        if backup is not None and backup.exists() and not target_dir.exists():
            with contextlib.suppress(OSError):
                backup.rename(target_dir)
        raise
    else:
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)


def download_model_weights(
    repo_id: str,
    *,
    revision: str | None = None,
    allow_patterns: Sequence[str] | None = None,
    ignore_patterns: Sequence[str] | None = None,
    reason: str = "",
    max_repo_gb: float | None = None,
    max_total_gb: float | None = None,
    model_python: Path | str | None = None,
    root: Path | str | None = None,
) -> dict[str, Any]:
    """Download Agent-chosen HuggingFace model weights on the HOST into a read-only offline directory.

    Enforces strict ``repo_id`` / ``revision`` / glob validation, per-repo and total disk quotas,
    symlink-escape rejection on the downloaded tree, and ``a+rX`` permissions so sandboxed
    training/inference can load the weights offline via ``ECOGYM_ACQUIRED_MODELS_DIR``.
    """

    clean_repo = validate_repo_id(repo_id)
    clean_rev = validate_revision(revision)
    clean_allow = validate_glob_patterns(allow_patterns, label="allow_patterns")
    clean_ignore = validate_glob_patterns(ignore_patterns, label="ignore_patterns")
    clean_reason = str(reason or "").strip()

    eff_max_repo_gb = _resolve_quota_gb(max_repo_gb, MAX_ACQUIRED_REPO_GB_ENV, DEFAULT_MAX_ACQUIRED_REPO_GB)
    eff_max_total_gb = _resolve_quota_gb(max_total_gb, MAX_ACQUIRED_TOTAL_GB_ENV, DEFAULT_MAX_ACQUIRED_TOTAL_GB)
    max_repo_bytes = int(eff_max_repo_gb * (1024**3))
    max_total_bytes = int(eff_max_total_gb * (1024**3))

    dest_root = Path(root).expanduser() if root is not None else acquired_models_root()
    dest_root.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(dest_root, stat.S_IMODE(dest_root.stat().st_mode) | 0o555)
    resolved_root = dest_root.resolve()

    dir_name = _target_dir_name(clean_repo, clean_rev)
    target_dir = dest_root / dir_name
    if target_dir.is_symlink():
        raise ValueError(f"target model path {target_dir} must not be a symlink")
    if target_dir.resolve().parent != resolved_root:
        raise ValueError(f"target directory escapes acquired_models_root: {dir_name!r}")

    reg = AcquiredResourceRegistry(dest_root)
    info = _fetch_hf_model_info(
        clean_repo,
        revision=clean_rev,
        allow_patterns=clean_allow,
        ignore_patterns=clean_ignore,
        model_python=model_python,
    )
    remote_sha = validate_revision(info.get("sha")) if (info and info.get("sha")) else None
    resolved_rev = remote_sha or clean_rev

    # Reuse existing cached directory if same (repo_id, resolved_revision) and patterns match.
    if target_dir.is_dir() and not target_dir.is_symlink():
        meta = _read_download_meta(target_dir)
        reg_entry = reg.get_model(clean_repo)
        cached_meta = meta or (
            reg_entry
            if (reg_entry and Path(str(reg_entry.get("local_path", ""))).resolve() == target_dir.resolve())
            else None
        )
        if cached_meta is not None and cached_meta.get("repo_id") == clean_repo:
            cached_allow = cached_meta.get("allow_patterns") or None
            cached_ignore = cached_meta.get("ignore_patterns") or None
            cached_rev = cached_meta.get("resolved_revision") or cached_meta.get("revision")
            patterns_match = (cached_allow == clean_allow) and (cached_ignore == clean_ignore)
            rev_match = (
                (resolved_rev is None)
                or (cached_rev == resolved_rev)
                or (clean_rev is not None and cached_meta.get("revision") == clean_rev)
            )
            if patterns_match and rev_match:
                _verify_no_escaping_symlinks(target_dir)
                size_bytes, files_count = _tree_stats(target_dir, exclude_names=frozenset({_DOWNLOAD_META_FILENAME}))
                if files_count > 0:
                    _chmod_readable_tree(target_dir)
                    recorded = reg.record_model(
                        clean_repo,
                        local_path=target_dir,
                        revision=clean_rev or str(cached_meta.get("revision") or "main"),
                        resolved_revision=resolved_rev or str(cached_meta.get("resolved_revision") or ""),
                        size_bytes=size_bytes,
                        files_count=files_count,
                        reason=clean_reason or str(cached_meta.get("reason") or ""),
                        allow_patterns=clean_allow,
                        ignore_patterns=clean_ignore,
                    )
                    return {
                        "ok": True,
                        "repo_id": clean_repo,
                        "revision": recorded["revision"],
                        "resolved_revision": recorded["resolved_revision"],
                        "local_path": recorded["local_path"],
                        "size_bytes": size_bytes,
                        "size_mb": recorded["size_mb"],
                        "files_count": files_count,
                        "cached": True,
                        "reason": clean_reason,
                    }

    # Disk quota pre-check before starting any download.
    current_total_bytes, _ = _tree_stats(
        dest_root,
        exclude_names=frozenset({dir_name, "registry.json"}),
    )
    if current_total_bytes >= max_total_bytes:
        return {
            "ok": False,
            "repo_id": clean_repo,
            "revision": resolved_rev or "main",
            "resolved_revision": resolved_rev or "",
            "local_path": "",
            "size_bytes": 0,
            "size_mb": 0.0,
            "files_count": 0,
            "cached": False,
            "reason": clean_reason,
            "error": (
                f"acquired models total disk quota exceeded "
                f"({current_total_bytes / (1024**3):.2f} GiB >= {eff_max_total_gb:.2f} GiB)"
            ),
        }

    estimated_bytes = info.get("estimated_bytes") if info else None
    if estimated_bytes is not None:
        if estimated_bytes > max_repo_bytes:
            return {
                "ok": False,
                "repo_id": clean_repo,
                "revision": resolved_rev or "main",
                "resolved_revision": resolved_rev or "",
                "local_path": "",
                "size_bytes": int(estimated_bytes),
                "size_mb": round(int(estimated_bytes) / (1024 * 1024), 2),
                "files_count": 0,
                "cached": False,
                "reason": clean_reason,
                "error": (
                    f"repo {clean_repo!r} estimated size ({estimated_bytes / (1024**3):.2f} GiB) "
                    f"exceeds per-repo quota ({eff_max_repo_gb:.2f} GiB)"
                ),
            }
        if current_total_bytes + estimated_bytes > max_total_bytes:
            return {
                "ok": False,
                "repo_id": clean_repo,
                "revision": resolved_rev or "main",
                "resolved_revision": resolved_rev or "",
                "local_path": "",
                "size_bytes": int(estimated_bytes),
                "size_mb": round(int(estimated_bytes) / (1024 * 1024), 2),
                "files_count": 0,
                "cached": False,
                "reason": clean_reason,
                "error": (
                    f"downloading {clean_repo!r} ({estimated_bytes / (1024**3):.2f} GiB) would exceed "
                    f"total disk quota ({eff_max_total_gb:.2f} GiB; "
                    f"currently {current_total_bytes / (1024**3):.2f} GiB)"
                ),
            }

    staging_dir: Path | None = Path(tempfile.mkdtemp(prefix=f".staging-{dir_name}-", dir=dest_root))
    try:
        ok, err_msg = _download_hf_snapshot(
            clean_repo,
            revision=clean_rev,
            local_dir=staging_dir,
            allow_patterns=clean_allow,
            ignore_patterns=clean_ignore,
            model_python=model_python,
        )
        if not ok:
            return {
                "ok": False,
                "repo_id": clean_repo,
                "revision": resolved_rev or "main",
                "resolved_revision": resolved_rev or "",
                "local_path": "",
                "size_bytes": 0,
                "size_mb": 0.0,
                "files_count": 0,
                "cached": False,
                "reason": clean_reason,
                "error": err_msg,
            }

        # Strictly reject any symlink inside the downloaded tree that escapes staging_dir.
        _verify_no_escaping_symlinks(staging_dir)

        # Post-download actual disk quota enforcement (guards when model_info lacked sizes).
        size_bytes, files_count = _tree_stats(staging_dir, exclude_names=frozenset({_DOWNLOAD_META_FILENAME}))
        if size_bytes > max_repo_bytes:
            return {
                "ok": False,
                "repo_id": clean_repo,
                "revision": resolved_rev or "main",
                "resolved_revision": resolved_rev or "",
                "local_path": "",
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "files_count": files_count,
                "cached": False,
                "reason": clean_reason,
                "error": (
                    f"downloaded repo {clean_repo!r} ({size_bytes / (1024**3):.2f} GiB) "
                    f"exceeds per-repo quota ({eff_max_repo_gb:.2f} GiB)"
                ),
            }
        if current_total_bytes + size_bytes > max_total_bytes:
            return {
                "ok": False,
                "repo_id": clean_repo,
                "revision": resolved_rev or "main",
                "resolved_revision": resolved_rev or "",
                "local_path": "",
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "files_count": files_count,
                "cached": False,
                "reason": clean_reason,
                "error": (
                    f"downloaded repo {clean_repo!r} ({size_bytes / (1024**3):.2f} GiB) exceeds "
                    f"total disk quota ({eff_max_total_gb:.2f} GiB; "
                    f"currently {current_total_bytes / (1024**3):.2f} GiB)"
                ),
            }

        downloaded_at = datetime.now(UTC).isoformat()
        meta_payload = {
            "repo_id": clean_repo,
            "revision": clean_rev or resolved_rev or "main",
            "resolved_revision": resolved_rev or "",
            "allow_patterns": clean_allow,
            "ignore_patterns": clean_ignore,
            "reason": clean_reason,
            "downloaded_at": downloaded_at,
        }
        (staging_dir / _DOWNLOAD_META_FILENAME).write_text(
            json.dumps(meta_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        _chmod_readable_tree(staging_dir)
        _swap_dir_atomic(staging_dir, target_dir, dest_root)
        staging_dir = None

        with contextlib.suppress(OSError):
            os.chmod(dest_root, stat.S_IMODE(dest_root.stat().st_mode) | 0o555)
        _chmod_readable_tree(target_dir)

        recorded = reg.record_model(
            clean_repo,
            local_path=target_dir,
            revision=clean_rev or resolved_rev or "main",
            resolved_revision=resolved_rev or "",
            size_bytes=size_bytes,
            files_count=files_count,
            reason=clean_reason,
            allow_patterns=clean_allow,
            ignore_patterns=clean_ignore,
            downloaded_at=downloaded_at,
        )
        return {
            "ok": True,
            "repo_id": clean_repo,
            "revision": recorded["revision"],
            "resolved_revision": recorded["resolved_revision"],
            "local_path": recorded["local_path"],
            "size_bytes": size_bytes,
            "size_mb": recorded["size_mb"],
            "files_count": files_count,
            "cached": False,
            "reason": clean_reason,
        }
    finally:
        if staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


__all__ = [
    "ACQUIRED_MODELS_DIR_ENV",
    "ACQUIRED_REGISTRY_SCHEMA",
    "DEFAULT_MAX_ACQUIRED_REPO_GB",
    "DEFAULT_MAX_ACQUIRED_TOTAL_GB",
    "MAX_ACQUIRED_REPO_GB_ENV",
    "MAX_ACQUIRED_TOTAL_GB_ENV",
    "MAX_PACKAGES_PER_CALL",
    "PROTECTED_PACKAGES",
    "AcquiredResourceRegistry",
    "acquired_models_root",
    "download_model_weights",
    "install_model_package",
    "validate_glob_patterns",
    "validate_package_spec",
    "validate_repo_id",
    "validate_revision",
]
