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
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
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
# Strict CUDA/C-ABI packages pinned to exact installed versions so CPU wheels never clobber GPU/ABI stacks.
_CORE_ABI_PIN_PACKAGES: tuple[str, ...] = (
    "torch",
    "numpy",
    "onnxruntime",
)
# Pure-Python / semver-flexible scientific packages guarded by compatible major-version ranges instead of exact pins
# so companion frameworks (e.g. granite-tsfm requiring scikit-learn<1.8) can resolve cleanly.
_CORE_RANGE_GUARD_SPECS: dict[str, str] = {
    "scipy": "scipy>=1.10,<2.0",
    "scikit-learn": "scikit-learn>=1.5,<2.0",
    "safetensors": "safetensors>=0.4,<1.0",
}
_CORE_PROTECTED_PACKAGES: tuple[str, ...] = (
    *_CORE_ABI_PIN_PACKAGES,
    *tuple(_CORE_RANGE_GUARD_SPECS.keys()),
)


def _core_constraint_spec(pkg: str, installed_version: str) -> str:
    """Return exact ABI pin for ``_CORE_ABI_PIN_PACKAGES`` or semver range guard for flexible core packages."""

    if pkg in _CORE_ABI_PIN_PACKAGES:
        return f"{pkg}=={installed_version}"
    default_range = _CORE_RANGE_GUARD_SPECS.get(pkg)
    if default_range:
        m = re.match(r"^(\d+)", str(installed_version).strip())
        if m:
            maj = int(m.group(1))
            if pkg == "safetensors" and maj >= 1:
                return f"{pkg}>={maj}.0,<{maj + 1}.0"
            if pkg in ("scikit-learn", "scipy") and maj >= 2:
                return f"{pkg}>={maj}.0,<{maj + 1}.0"
        return default_range
    return f"{pkg}=={installed_version}"
# Known HuggingFace repo prefixes -> (import_module_name, pip_package_hint) for non-blocking runtime checks.
_REPO_COMPANION_FRAMEWORKS: tuple[tuple[str, str, str], ...] = (
    ("ibm-granite/granite-timeseries-ttm", "tsfm_public", "granite-tsfm"),
    ("ibm-granite/granite-timeseries", "tsfm_public", "granite-tsfm"),
    ("ibm/ttm", "tsfm_public", "granite-tsfm"),
    ("google/timesfm", "timesfm", "timesfm[torch]"),
    ("amazon/chronos", "chronos", "chronos-forecasting"),
    ("autogluon/chronos", "chronos", "chronos-forecasting"),
    ("nx-ai/tirex", "tirex2", "tirex-2"),
    ("jingang/tabicl", "tabicl", "tabicl"),
    ("prior-labs/tabpfn", "tabpfn", "tabpfn"),
    ("salesforce/moirai", "uni2ts", "uni2ts"),
    ("autonlab/moment", "momentfm", "momentfm"),
)
_COMPANION_IMPORT_PROBE_SCRIPT = (
    "import importlib, importlib.util, json, sys\n"
    "mod = sys.argv[1]\n"
    "if importlib.util.find_spec(mod) is None:\n"
    "    print(json.dumps({'importable': False, 'error': f'ModuleNotFoundError: No module named {mod!r}'}))\n"
    "else:\n"
    "    try:\n"
    "        importlib.import_module(mod)\n"
    "        print(json.dumps({'importable': True}))\n"
    "    except Exception as exc:\n"
    "        print(json.dumps({'importable': False, 'error': f'{type(exc).__name__}: {exc}'[:240]}))\n"
)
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
_INSTALL_LOCK = threading.Lock()
_DOWNLOAD_LOCK = threading.Lock()
_REAL_SUBPROCESS_RUN = subprocess.run
_HF_JSON_SENTINEL = "__ECOGYM_HF_JSON__:"

_HF_TOKEN_ENV_NAMES: frozenset[str] = frozenset({
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_TOKEN_PATH",
})
_SECRET_ENV_TOKENS: frozenset[str] = frozenset({
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "CREDENTIALS",
    "APIKEY",
    "BEARER",
})
_SECRET_ENV_SUBSTRINGS: tuple[str, ...] = (
    "API_KEY",
    "PRIVATE_KEY",
    "ACCESS_KEY",
    "SECRET_KEY",
    "AUTH_KEY",
    "SIGNING_KEY",
    "CLIENT_SECRET",
)


def _is_secret_env_name(name: str) -> bool:
    upper = str(name or "").strip().upper()
    if not upper:
        return False
    if any(sub in upper for sub in _SECRET_ENV_SUBSTRINGS):
        return True
    parts = [p for p in re.split(r"[^A-Z0-9]+", upper) if p]
    return any(part in _SECRET_ENV_TOKENS for part in parts)


def sanitize_subprocess_env(
    env: Mapping[str, str] | None = None,
    *,
    allow_hf_token: bool = False,
) -> dict[str, str]:
    """Return a copy of ``env`` (default ``os.environ``) with host secret/credential variables stripped.

    Strips any variable whose name indicates an API key, secret, token, password, credential, or
    private/access key (preserving safe non-secret flags such as ``TOKENIZERS_PARALLELISM``).
    When ``allow_hf_token=True`` (exclusively for host-side HuggingFace metadata/weight download
    subprocesses), ``HF_TOKEN``, ``HUGGING_FACE_HUB_TOKEN``, and ``HF_TOKEN_PATH`` are preserved.
    """

    src = os.environ if env is None else env
    out: dict[str, str] = {}
    for k, v in src.items():
        ks = str(k)
        upper = ks.upper()
        if upper in _HF_TOKEN_ENV_NAMES:
            if allow_hf_token:
                out[ks] = str(v)
            continue
        if _is_secret_env_name(ks):
            continue
        out[ks] = str(v)
    return out


def _acquire_lock_bounded(
    lock: threading.Lock,
    *,
    timeout: float,
    cancel: threading.Event | None = None,
) -> tuple[bool, bool]:
    """Acquire ``lock`` with bounded ``timeout`` and ``cancel`` polling -> ``(acquired, cancelled)``."""

    deadline = time.monotonic() + max(0.1, float(timeout))
    while True:
        if cancel is not None and cancel.is_set():
            return False, True
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return False, False
        if lock.acquire(timeout=min(0.15, rem)):
            if cancel is not None and cancel.is_set():
                lock.release()
                return False, True
            return True, False


def _run_subprocess_bounded(
    cmd: Sequence[str],
    *,
    timeout: float,
    cancel: threading.Event | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str] | None, bool, bool]:
    """Run ``cmd`` enforcing ``timeout`` and optional ``cancel`` -> ``(completed, timed_out, cancelled)``.

    Uses a process-group ``subprocess.Popen(..., start_new_session=True)`` with reader threads and
    ``os.killpg(..., SIGKILL)`` on timeout/cancel so grandchild processes are never orphaned. Delegates
    to ``subprocess.run`` only when a unit test has monkeypatched ``subprocess.run`` and ``cancel is None``.
    """

    eff_timeout = max(0.5, float(timeout))
    if cancel is None and subprocess.run is not _REAL_SUBPROCESS_RUN:
        run_kw: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": eff_timeout,
        }
        if env is not None:
            run_kw["env"] = dict(env)
        try:
            proc = subprocess.run(list(cmd), **run_kw)
            return proc, False, False
        except subprocess.TimeoutExpired:
            return None, True, False

    if cancel is not None and cancel.is_set():
        return None, False, True

    popen_kw: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "start_new_session": True,
    }
    if env is not None:
        popen_kw["env"] = dict(env)
    proc_p = subprocess.Popen(list(cmd), **popen_kw)
    out_chunks: list[str] = []
    err_chunks: list[str] = []

    def _drain(stream: Any, sink: list[str]) -> None:
        if stream is None:
            return
        try:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                sink.append(chunk)
        except Exception:
            return
        finally:
            with contextlib.suppress(OSError):
                stream.close()

    t_out = threading.Thread(target=_drain, args=(proc_p.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc_p.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    def _kill() -> None:
        if proc_p.poll() is None:
            with contextlib.suppress(OSError):
                os.killpg(proc_p.pid, signal.SIGKILL)
            with contextlib.suppress(OSError):
                proc_p.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc_p.wait(timeout=3.0)

    deadline = time.monotonic() + eff_timeout
    timed_out = False
    cancelled = False
    while proc_p.poll() is None:
        if cancel is not None and cancel.is_set():
            cancelled = True
            _kill()
            break
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            timed_out = True
            _kill()
            break
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc_p.wait(timeout=min(0.15, rem))

    t_out.join(timeout=1.0)
    t_err.join(timeout=1.0)
    if cancelled:
        return None, False, True
    if timed_out:
        return None, True, False
    return (
        subprocess.CompletedProcess(
            args=list(cmd),
            returncode=int(proc_p.returncode or 0),
            stdout="".join(out_chunks),
            stderr="".join(err_chunks),
        ),
        False,
        False,
    )


def _call_optional_kwargs(fn: Any, *args: Any, optional_kwargs: Mapping[str, Any], **kwargs: Any) -> Any:
    """Pass entries of ``optional_kwargs`` only when accepted by ``fn``'s signature (mock-safe)."""

    call_kw = dict(kwargs)
    target = getattr(fn, "side_effect", None)
    sig_fn = target if callable(target) else fn
    try:
        params = inspect.signature(sig_fn).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        has_var_kw = False
    for k, v in optional_kwargs.items():
        if v is not None and (has_var_kw or k in params):
            call_kw[k] = v
    return fn(*args, **call_kw)


def _model_registry_key(clean_repo: str, clean_rev: str | None) -> str:
    return f"{clean_repo}@{clean_rev}" if clean_rev is not None else clean_repo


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
            dirnames[:] = [
                d
                for d in dirnames
                if d not in exclude_names and not d.startswith(".staging-") and not d.startswith(".backup-")
            ]
        else:
            dirnames[:] = [
                d for d in dirnames if not d.startswith(".staging-") and not d.startswith(".backup-")
            ]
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

    def _entry_dir_exists(self, entry: Mapping[str, Any]) -> bool:
        """True when ``entry`` resolves to an existing non-symlink directory on disk."""

        rel_raw = str(entry.get("rel_path") or "").strip()
        if rel_raw and not rel_raw.startswith(("/", "\\")) and "\\" not in rel_raw:
            rel_p = Path(rel_raw)
            if ".." not in rel_p.parts:
                cand = self.root.expanduser() / rel_p
                if cand.is_dir() and not cand.is_symlink():
                    return True
        local_raw = str(entry.get("local_path") or "").strip()
        if local_raw:
            cand_lp = Path(local_raw).expanduser()
            if cand_lp.is_dir() and not cand_lp.is_symlink():
                return True
        return False

    def _pick_best_model_entry(self, candidates: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
        """Prefer verified on-disk entries (non-empty inside root), then any existing dir, else first metadata match."""

        if not candidates:
            return None
        acq_root = self.root.expanduser()
        if acq_root.is_dir() and not acq_root.is_symlink():
            for entry in candidates:
                if _resolve_verified_model_dir(acq_root, entry) is not None:
                    return copy.deepcopy(entry)
        for entry in candidates:
            if self._entry_dir_exists(entry):
                return copy.deepcopy(entry)
        return copy.deepcopy(candidates[0])

    def get_model(self, repo_id: str, *, revision: str | None = None) -> dict[str, Any] | None:
        clean_repo = validate_repo_id(repo_id)
        clean_rev = validate_revision(revision)
        with _REGISTRY_LOCK:
            state = self._read_locked()
        models = state["models"]
        candidates: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        if clean_rev is not None:
            exact_key = _model_registry_key(clean_repo, clean_rev)
            exact = models.get(exact_key)
            if isinstance(exact, dict):
                candidates.append(exact)
                seen_keys.add(exact_key)
            for key in sorted(models):
                if key in seen_keys:
                    continue
                entry = models.get(key)
                if not isinstance(entry, dict) or entry.get("repo_id") != clean_repo:
                    continue
                if entry.get("revision") == clean_rev or entry.get("resolved_revision") == clean_rev:
                    candidates.append(entry)
                    seen_keys.add(key)
            return self._pick_best_model_entry(candidates)

        default_entry = models.get(clean_repo)
        if isinstance(default_entry, dict):
            candidates.append(default_entry)
            seen_keys.add(clean_repo)
        for key in sorted(models):
            if key in seen_keys:
                continue
            entry = models.get(key)
            if isinstance(entry, dict) and entry.get("repo_id") == clean_repo:
                candidates.append(entry)
                seen_keys.add(key)
        return self._pick_best_model_entry(candidates)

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

    def remove_package(self, name: str) -> bool:
        """Atomically remove a package entry (e.g. if post-install import smoke fails)."""

        norm_name = _normalize_pkg_name(str(name).strip())
        if not norm_name:
            return False
        with _REGISTRY_LOCK:
            state = self._read_locked()
            if norm_name not in state["packages"]:
                return False
            state["packages"].pop(norm_name, None)
            self._write_locked(state)
        return True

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
        reg_key = _model_registry_key(clean_repo, clean_rev)
        size_i = max(0, int(size_bytes))
        resolved_lp = Path(local_path).expanduser().resolve()
        resolved_root = self.root.expanduser().resolve()
        try:
            rel_path = resolved_lp.relative_to(resolved_root).as_posix()
        except ValueError:
            rel_path = _target_dir_name(clean_repo, clean_rev)
        entry: dict[str, Any] = {
            "repo_id": clean_repo,
            "requested_revision": clean_rev or "",
            "revision": clean_rev or clean_resolved or "main",
            "resolved_revision": clean_resolved or clean_rev or "",
            "local_path": str(resolved_lp),
            "rel_path": rel_path,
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
            state["models"][reg_key] = entry
            self._write_locked(state)
        return copy.deepcopy(entry)


def _resolve_verified_model_dir(acq_root: Path, entry: Mapping[str, Any]) -> Path | None:
    """Resolve and verify an acquired model directory strictly inside ``acq_root``."""

    resolved_root = acq_root.expanduser().resolve()
    candidates: list[Path] = []
    rel_raw = str(entry.get("rel_path") or "").strip()
    if rel_raw and not rel_raw.startswith(("/", "\\")) and "\\" not in rel_raw:
        rel_p = Path(rel_raw)
        if ".." not in rel_p.parts:
            cand = resolved_root / rel_p
            with contextlib.suppress(OSError, RuntimeError):
                if cand.resolve().is_relative_to(resolved_root):
                    candidates.append(cand)

    local_raw = str(entry.get("local_path") or "").strip()
    if local_raw:
        cand_lp = Path(local_raw).expanduser()
        with contextlib.suppress(OSError, RuntimeError):
            if cand_lp.resolve().is_relative_to(resolved_root):
                candidates.append(cand_lp)

    repo_raw = str(entry.get("repo_id") or "").strip()
    if repo_raw:
        with contextlib.suppress(ValueError):
            clean_repo = validate_repo_id(repo_raw)
            req_rev = str(entry.get("requested_revision") or "").strip() or None
            if req_rev is not None:
                req_rev = validate_revision(req_rev)
            cand_slug = resolved_root / _target_dir_name(clean_repo, req_rev)
            with contextlib.suppress(OSError, RuntimeError):
                if cand_slug.resolve().is_relative_to(resolved_root):
                    candidates.append(cand_slug)

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if not cand.is_dir() or cand.is_symlink():
            continue
        try:
            _verify_no_escaping_symlinks(cand)
        except ValueError:
            continue
        _size_bytes, files_count = _tree_stats(cand, exclude_names=frozenset({_DOWNLOAD_META_FILENAME}))
        if files_count > 0:
            return cand.resolve()
    return None


def acquired_repo_ids(root: Path | str | None = None) -> frozenset[str]:
    """Return verified HuggingFace ``owner/repo`` IDs recorded in ``AcquiredResourceRegistry`` on disk.

    Resolves ``rel_path`` relative to ``acquired_models_root()`` first so relocated model stores
    continue to verify cleanly, and confirms each directory is non-symlink, symlink-safe, and
    contains at least one regular payload file.
    """

    reg = AcquiredResourceRegistry(root=root)
    acq_root = reg.root.expanduser()
    if not acq_root.is_dir() or acq_root.is_symlink():
        return frozenset()
    verified: set[str] = set()
    for entry in reg.list_models():
        raw_repo = str(entry.get("repo_id") or "").strip()
        if not raw_repo:
            continue
        try:
            clean_repo = validate_repo_id(raw_repo)
        except ValueError:
            continue
        if _resolve_verified_model_dir(acq_root, entry) is not None:
            verified.add(clean_repo)
    return frozenset(verified)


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
            env=sanitize_subprocess_env(os.environ, allow_hf_token=False),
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
            env=sanitize_subprocess_env(os.environ, allow_hf_token=False),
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


IMPORT_SMOKE_TIMEOUT_SECONDS = 45.0

_PEP508_DIST_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")

_IMPORT_SMOKE_SNIPPET = (
    "import importlib, importlib.metadata as im, json, sys\n"
    "specs = json.loads(sys.argv[1])\n"
    "pkg_map = {}\n"
    "try:\n"
    "    for mod, dists in im.packages_distributions().items():\n"
    "        for d in dists:\n"
    "            pkg_map.setdefault(d.lower().replace('_', '-'), []).append(mod)\n"
    "except Exception:\n"
    "    pass\n"
    "results = []\n"
    "for dist in specs:\n"
    "    norm = dist.lower().replace('_', '-')\n"
    "    mods = []\n"
    "    try:\n"
    "        d_obj = im.distribution(dist)\n"
    "        tl = d_obj.read_text('top_level.txt') or ''\n"
    "        mods = [ln.strip() for ln in tl.splitlines() if ln.strip() and not ln.strip().startswith('_')]\n"
    "    except Exception:\n"
    "        pass\n"
    "    if not mods:\n"
    "        mods = [m for m in pkg_map.get(norm, []) if m and not m.startswith('_')]\n"
    "    if not mods:\n"
    "        mods = [dist.replace('-', '_')]\n"
    "    target_mod = mods[0]\n"
    "    try:\n"
    "        importlib.import_module(target_mod)\n"
    "        results.append({'distribution': dist, 'module': target_mod, 'ok': True})\n"
    "    except Exception as exc:\n"
    "        err_s = f'{type(exc).__name__}: {exc}'[:240]\n"
    "        results.append({'distribution': dist, 'module': target_mod, 'ok': False, 'error': err_s})\n"
    "print(json.dumps(results))\n"
)


def smoke_check_installed_packages(
    py_exe: Path | str,
    packages: Sequence[str],
    *,
    timeout: float = IMPORT_SMOKE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Run a bounded isolated ``import`` smoke check in ``model-python`` for installed PEP 508 specs.

    Distinguishes three explicit outcomes via ``status``:
    - ``"passed"``: every requested package imported cleanly.
    - ``"timeout"``: cold-import exceeded ``timeout`` seconds (heavy transitive imports, not an ``ImportError``).
    - ``"failed"``: genuine ``ImportError`` / module load crash / process launch failure.
    """

    dist_names: list[str] = []
    seen: set[str] = set()
    for spec in packages:
        m = _PEP508_DIST_RE.match(str(spec or ""))
        if not m:
            continue
        dn = m.group(1)
        key = dn.lower().replace("_", "-")
        if key not in seen:
            seen.add(key)
            dist_names.append(dn)
    if not dist_names:
        return {"checked": 0, "status": "passed", "passed": True, "failed": [], "results": []}
    clean_env = {
        k: v
        for k, v in sanitize_subprocess_env(os.environ, allow_hf_token=False).items()
        if k not in ("PYTHONPATH", "PYTHONHOME")
    }
    clean_env["HF_HUB_OFFLINE"] = "1"
    clean_env["TRANSFORMERS_OFFLINE"] = "1"
    try:
        proc = subprocess.run(
            [str(py_exe), "-I", "-B", "-c", _IMPORT_SMOKE_SNIPPET, json.dumps(dist_names)],
            capture_output=True,
            text=True,
            timeout=max(2.0, float(timeout)),
            env=clean_env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "checked": len(dist_names),
            "status": "timeout",
            "passed": False,
            "failed": dist_names,
            "error": f"import smoke check timed out after {float(timeout):.0f}s",
            "results": [],
        }
    except OSError as exc:
        return {
            "checked": len(dist_names),
            "status": "failed",
            "passed": False,
            "failed": dist_names,
            "error": f"import smoke check failed to launch: {exc}",
            "results": [],
        }
    raw_out = (proc.stdout or "").strip()
    parsed: list[dict[str, Any]] = []
    if raw_out:
        with contextlib.suppress(ValueError):
            last_line = raw_out.splitlines()[-1]
            obj = json.loads(last_line)
            if isinstance(obj, list):
                parsed = [dict(r) for r in obj if isinstance(r, Mapping)]
    if not parsed:
        err_tail = (proc.stderr or raw_out or f"exit_code={proc.returncode}").strip()[-300:]
        return {
            "checked": len(dist_names),
            "status": "failed",
            "passed": False,
            "failed": dist_names,
            "error": err_tail,
            "results": [],
        }
    failed_rows = [r for r in parsed if not r.get("ok")]
    failed = [str(r.get("distribution") or r.get("module") or "") for r in failed_rows]
    if failed:
        err_summary = "; ".join(
            f"{r.get('distribution') or r.get('module')}: {r.get('error') or 'import failed'}"
            for r in failed_rows
        )[:480]
        return {
            "checked": len(parsed),
            "status": "failed",
            "passed": False,
            "failed": failed,
            "error": err_summary,
            "results": parsed,
        }
    return {
        "checked": len(parsed),
        "status": "passed",
        "passed": True,
        "failed": [],
        "results": parsed,
    }


def install_model_package(
    packages: Sequence[str],
    *,
    model_python: Path | str | None = None,
    reason: str = "",
    timeout: float = 300.0,
    protect_torch: bool = True,
    root: Path | str | None = None,
    cancel: threading.Event | None = None,
    verify_import: bool = True,
    smoke_timeout: float = IMPORT_SMOKE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Install Agent-chosen PyPI packages into ``model_python`` on the HOST with strict PEP 508 validation.

    Serialized process-wide via ``_INSTALL_LOCK``. When ``protect_torch=True``, probes and pins
    all already-installed core runtime packages (``torch``, ``numpy``, ``scipy``, ``scikit-learn``,
    ``onnxruntime``, ``safetensors``) in a temporary constraints file so transitive deps never
    silently break CUDA wheels or binary ABI mid-run. Recycles warm broker workers on success.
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
                "protected_packages": {},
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
            "protected_packages": {},
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "reason": clean_reason,
            "error": f"model_python not found or not executable: {py_path}",
        }

    eff_timeout = max(5.0, float(timeout))
    deadline = t0 + eff_timeout
    acquired, cancelled_wait = _acquire_lock_bounded(_INSTALL_LOCK, timeout=eff_timeout, cancel=cancel)
    if not acquired:
        err_msg = (
            "package installation cancelled"
            if cancelled_wait
            else f"package installation timed out waiting for install lock after {float(timeout):.1f}s"
        )
        return {
            "ok": False,
            "packages": validated_specs,
            "installed_versions": {},
            "protected_torch": None,
            "protected_packages": {},
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "reason": clean_reason,
            "error": err_msg,
        }

    protected_torch: str | None = None
    protected_packages: dict[str, str] = {}
    protected_constraints: dict[str, str] = {}
    constraints_path: Path | None = None
    try:
        if protect_torch:
            probed_core = _probe_dist_versions(py_path, _CORE_PROTECTED_PACKAGES)
            for pkg in _CORE_PROTECTED_PACKAGES:
                ver = probed_core.get(pkg)
                if ver:
                    protected_packages[pkg] = ver
                    protected_constraints[pkg] = _core_constraint_spec(pkg, ver)
            protected_torch = protected_packages.get("torch")
            if protected_constraints:
                fd, tmp_name = tempfile.mkstemp(prefix="ecogym-core-constraints-", suffix=".txt")
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as stream:
                        for cspec in protected_constraints.values():
                            stream.write(f"{cspec}\n")
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_name)
                    raise
                constraints_path = Path(tmp_name)

        uv_bin = shutil.which("uv")
        base_cmd = (
            [uv_bin, "pip", "install", "--python", str(py_path)]
            if uv_bin
            else [str(py_path), "-m", "pip", "install"]
        )
        if constraints_path is not None:
            base_cmd += ["-c", str(constraints_path)]
        cmd = [*base_cmd, "--", *validated_specs]

        rem = max(1.0, deadline - time.monotonic())
        install_env = sanitize_subprocess_env(os.environ, allow_hf_token=False)
        if uv_bin:
            install_env["UV_LINK_MODE"] = os.environ.get("UV_LINK_MODE") or "copy"
        try:
            proc, timed_out, was_cancelled = _run_subprocess_bounded(
                cmd,
                timeout=rem,
                cancel=cancel,
                env=install_env,
            )
        except OSError as exc:
            return {
                "ok": False,
                "packages": validated_specs,
                "installed_versions": {},
                "protected_torch": protected_torch,
                "protected_packages": dict(protected_packages),
                "protected_constraints": dict(protected_constraints),
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "reason": clean_reason,
                "error": f"package installer failed to start: {exc}",
            }

        if was_cancelled:
            return {
                "ok": False,
                "packages": validated_specs,
                "installed_versions": {},
                "protected_torch": protected_torch,
                "protected_packages": dict(protected_packages),
                "protected_constraints": dict(protected_constraints),
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "reason": clean_reason,
                "error": "package installation cancelled",
            }
        if timed_out or proc is None:
            return {
                "ok": False,
                "packages": validated_specs,
                "installed_versions": {},
                "protected_torch": protected_torch,
                "protected_packages": dict(protected_packages),
                "protected_constraints": dict(protected_constraints),
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "reason": clean_reason,
                "error": f"package installation timed out after {float(timeout):.1f}s",
            }

        if proc.returncode != 0:
            batch_err_tail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()[-1200:]
            # Per-package isolated fallback when a multi-package batch fails dependency resolution atomically:
            # install every compatible package and report the exact conflicting package(s) clearly.
            if len(validated_specs) > 1:
                succeeded_specs: list[str] = []
                succeeded_names: list[str] = []
                installed_versions_fb: dict[str, str] = {}
                failed_packages: dict[str, str] = {}
                smoke_results_fb: dict[str, Any] = {}
                for single_spec in validated_specs:
                    single_rem = deadline - time.monotonic()
                    if cancel is not None and cancel.is_set():
                        failed_packages[single_spec] = "package installation cancelled"
                        continue
                    if single_rem <= 1.0:
                        failed_packages[single_spec] = "package installation timed out before isolated fallback"
                        continue
                    try:
                        s_proc, s_to, s_cancel = _run_subprocess_bounded(
                            [*base_cmd, "--", single_spec],
                            timeout=max(1.0, single_rem),
                            cancel=cancel,
                            env=install_env,
                        )
                    except OSError as exc:
                        failed_packages[single_spec] = f"installer failed to start: {exc}"
                        continue
                    if s_cancel:
                        failed_packages[single_spec] = "package installation cancelled"
                        continue
                    if s_to or s_proc is None:
                        failed_packages[single_spec] = f"package installation timed out after {float(timeout):.1f}s"
                        continue
                    if s_proc.returncode != 0:
                        s_tail = (s_proc.stderr or s_proc.stdout or f"exit code {s_proc.returncode}").strip()[-600:]
                        failed_packages[single_spec] = f"exit code {s_proc.returncode}: {s_tail}"
                        continue
                    pkg_name_i = _extract_pkg_name(single_spec)
                    probed_i = _probe_dist_versions(py_path, [pkg_name_i])
                    ver_i = probed_i.get(pkg_name_i)
                    if not ver_i:
                        failed_packages[single_spec] = (
                            f"installer exited 0 but {pkg_name_i!r} was not verified in target environment"
                        )
                        continue
                    if verify_import:
                        sm_i = smoke_check_installed_packages(
                            py_path, [single_spec], timeout=float(smoke_timeout)
                        )
                        smoke_results_fb[single_spec] = sm_i
                        if sm_i.get("status") == "failed":
                            err_d = str(
                                sm_i.get("error")
                                or ", ".join(str(x) for x in (sm_i.get("failed") or ()))
                                or "import failed"
                            )[:360]
                            failed_packages[single_spec] = f"import smoke check failed: {err_d}"
                            continue
                    succeeded_specs.append(single_spec)
                    succeeded_names.append(pkg_name_i)
                    installed_versions_fb[pkg_name_i] = ver_i

                if succeeded_specs:
                    _safe_chmod_venv_prefix(py_path)
                    reg = AcquiredResourceRegistry(root=root)
                    for spec_str, pkg_name in zip(succeeded_specs, succeeded_names, strict=True):
                        reg.record_package(
                            pkg_name,
                            spec=spec_str,
                            version=str(installed_versions_fb.get(pkg_name) or ""),
                            reason=clean_reason,
                            model_python=py_path,
                        )
                    with contextlib.suppress(Exception):
                        from .catalog import invalidate_capability_cache

                        invalidate_capability_cache()
                    with contextlib.suppress(Exception):
                        from .broker import recycle_global_broker_workers

                        recycle_global_broker_workers()
                    fail_summary = "; ".join(f"{k}: {v[:200]}" for k, v in failed_packages.items())
                    return {
                        "ok": True,
                        "partial": bool(failed_packages),
                        "fallback_mode": "per_package",
                        "packages": succeeded_specs,
                        "requested_packages": validated_specs,
                        "installed_versions": installed_versions_fb,
                        "failed_packages": failed_packages,
                        "protected_torch": protected_torch,
                        "protected_packages": dict(protected_packages),
                        "protected_constraints": dict(protected_constraints),
                        **({"import_smoke": smoke_results_fb} if smoke_results_fb else {}),
                        "warning": (
                            f"Atomic multi-package install failed; per-package fallback installed "
                            f"{len(succeeded_specs)}/{len(validated_specs)} package(s) "
                            f"({', '.join(succeeded_specs)})."
                            + (f" Conflicting/failed package(s): {fail_summary}" if fail_summary else "")
                        ),
                        "elapsed_seconds": round(time.monotonic() - t0, 3),
                        "reason": clean_reason,
                    }
                return {
                    "ok": False,
                    "partial": False,
                    "fallback_mode": "per_package",
                    "packages": validated_specs,
                    "installed_versions": {},
                    "failed_packages": failed_packages,
                    "protected_torch": protected_torch,
                    "protected_packages": dict(protected_packages),
                    "protected_constraints": dict(protected_constraints),
                    "elapsed_seconds": round(time.monotonic() - t0, 3),
                    "reason": clean_reason,
                    "error": (
                        f"package installation failed (code {proc.returncode}) and per-package fallback "
                        f"installed 0/{len(validated_specs)} packages: {batch_err_tail}"
                    ),
                }

            return {
                "ok": False,
                "packages": validated_specs,
                "installed_versions": {},
                "failed_packages": {validated_specs[0]: batch_err_tail},
                "protected_torch": protected_torch,
                "protected_packages": dict(protected_packages),
                "protected_constraints": dict(protected_constraints),
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "reason": clean_reason,
                "error": f"package installation failed (code {proc.returncode}): {batch_err_tail}",
            }

        _safe_chmod_venv_prefix(py_path)

        pkg_names = [_extract_pkg_name(s) for s in validated_specs]
        probed = _probe_dist_versions(py_path, pkg_names)
        installed_versions = {name: ver for name, ver in probed.items() if ver is not None}
        if pkg_names and not installed_versions:
            return {
                "ok": False,
                "packages": validated_specs,
                "installed_versions": {},
                "protected_torch": protected_torch,
                "protected_packages": dict(protected_packages),
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "reason": clean_reason,
                "error": (
                    "package installer exited 0 but zero requested packages were verified in target environment: "
                    + ", ".join(pkg_names)
                ),
            }

        import_smoke: dict[str, Any] | None = None
        if verify_import:
            import_smoke = smoke_check_installed_packages(
                py_path, validated_specs, timeout=float(smoke_timeout)
            )
            if import_smoke.get("status") == "failed":
                err_detail = str(
                    import_smoke.get("error")
                    or ", ".join(str(x) for x in (import_smoke.get("failed") or ()))
                    or "import failed"
                )[:480]
                return {
                    "ok": False,
                    "packages": validated_specs,
                    "installed_versions": installed_versions,
                    "protected_torch": protected_torch,
                    "protected_packages": dict(protected_packages),
                    "import_smoke": import_smoke,
                    "elapsed_seconds": round(time.monotonic() - t0, 3),
                    "reason": clean_reason,
                    "error": f"package import smoke check failed: {err_detail}",
                }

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

        with contextlib.suppress(Exception):
            from .broker import recycle_global_broker_workers

            recycle_global_broker_workers()

        return {
            "ok": True,
            "packages": validated_specs,
            "installed_versions": installed_versions,
            "protected_torch": protected_torch,
            "protected_packages": dict(protected_packages),
            "protected_constraints": dict(protected_constraints),
            **({"import_smoke": import_smoke} if import_smoke is not None else {}),
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "reason": clean_reason,
        }
    finally:
        _INSTALL_LOCK.release()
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
    if "huggingface_hub" in sys.modules:
        return sys.modules["huggingface_hub"] is not None
    try:
        return importlib.util.find_spec("huggingface_hub") is not None
    except (ImportError, ValueError):
        return False


def _is_synthetic_inmemory_hf() -> bool:
    mod = sys.modules.get("huggingface_hub")
    return mod is not None and getattr(mod, "__spec__", None) is None and getattr(mod, "__file__", None) is None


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
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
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
print("__ECOGYM_HF_JSON__:" + json.dumps({"sha": getattr(info, "sha", None), "siblings": siblings}), flush=True)
"""

_HF_SNAPSHOT_SUBPROCESS = r"""
import inspect, json, os, sys
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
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
print("__ECOGYM_HF_JSON__:" + json.dumps({"local_path": str(out)}), flush=True)
"""


def _parse_hf_model_info_stdout(stdout: str) -> dict[str, Any] | None:
    """Extract JSON payload emitted by ``_HF_MODEL_INFO_SUBPROCESS``, tolerant of stray stdout lines."""

    lines = [ln.strip() for ln in (stdout or "").splitlines() if ln.strip()]
    for ln in reversed(lines):
        if _HF_JSON_SENTINEL in ln:
            raw = ln.split(_HF_JSON_SENTINEL, 1)[1].strip()
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                continue
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            try:
                parsed = json.loads(ln)
                if isinstance(parsed, dict) and ("sha" in parsed or "siblings" in parsed):
                    return parsed
            except ValueError:
                continue
    return None


def _fetch_hf_model_info(
    repo_id: str,
    *,
    revision: str | None,
    allow_patterns: list[str] | None,
    ignore_patterns: list[str] | None,
    model_python: Path | str | None,
    timeout: float = 60.0,
    cancel: threading.Event | None = None,
) -> dict[str, Any] | None:
    """Best-effort host-side metadata probe via bounded, timeout-enforced subprocess."""

    raw_sha: str | None = None
    siblings: list[tuple[str, int | None]] = []

    if _is_synthetic_inmemory_hf():
        if cancel is not None and cancel.is_set():
            return None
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
        py_exe: Path | None = Path(sys.executable) if _host_has_huggingface_hub() else _resolve_hf_subprocess_python(
            model_python
        )
        if py_exe is None:
            return None
        payload = json.dumps({"repo_id": repo_id, "revision": revision})
        try:
            proc, timed_out, cancelled = _run_subprocess_bounded(
                [str(py_exe), "-I", "-c", _HF_MODEL_INFO_SUBPROCESS, payload],
                timeout=max(5.0, float(timeout)),
                cancel=cancel,
                env=sanitize_subprocess_env(os.environ, allow_hf_token=True),
            )
            if cancelled or timed_out or proc is None or proc.returncode != 0:
                return None
            parsed = _parse_hf_model_info_stdout(proc.stdout)
            if parsed is None:
                return None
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
    cancel: threading.Event | None = None,
) -> tuple[bool, str]:
    """Execute ``huggingface_hub.snapshot_download`` on the host inside a bounded cancellable subprocess."""

    if _is_synthetic_inmemory_hf():
        if cancel is not None and cancel.is_set():
            return False, "huggingface_hub download cancelled"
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

    py_exe: Path | None = Path(sys.executable) if _host_has_huggingface_hub() else _resolve_hf_subprocess_python(
        model_python
    )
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
    eff_timeout = max(5.0, float(timeout))
    try:
        proc, timed_out, cancelled = _run_subprocess_bounded(
            [str(py_exe), "-I", "-c", _HF_SNAPSHOT_SUBPROCESS, payload],
            timeout=eff_timeout,
            cancel=cancel,
            env=sanitize_subprocess_env(os.environ, allow_hf_token=True),
        )
    except OSError as exc:
        return False, f"failed to invoke Python for download: {exc}"
    if cancelled:
        return False, "huggingface_hub download cancelled"
    if timed_out or proc is None:
        return False, f"huggingface_hub download timed out after {float(timeout):.1f}s"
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


def _companion_framework_for_repo(repo_id: str) -> tuple[str, str] | None:
    """Return ``(import_module, pip_package_hint)`` for a known HuggingFace repo prefix, or None."""

    low = str(repo_id or "").strip().lower()
    for prefix, mod_name, pip_hint in _REPO_COMPANION_FRAMEWORKS:
        if low.startswith(prefix):
            return mod_name, pip_hint
    return None


def _check_companion_framework_warning(
    repo_id: str,
    *,
    model_python: Path | str | None,
    timeout: float = 15.0,
    cancel: threading.Event | None = None,
) -> str | None:
    """Non-blocking check whether a known repo's companion Python framework is importable in ``model_python``."""

    companion = _companion_framework_for_repo(repo_id)
    if companion is None:
        return None
    mod_name, pip_hint = companion
    py_exe = _resolve_hf_subprocess_python(model_python)
    if py_exe is None:
        # No isolated model_python found: fall back to host find_spec without blocking or crashing.
        in_host = mod_name in sys.modules and sys.modules[mod_name] is not None
        if not in_host:
            with contextlib.suppress(ImportError, ValueError):
                in_host = importlib.util.find_spec(mod_name) is not None
        if in_host:
            return None
        return (
            f"Companion framework module {mod_name!r} (pip package {pip_hint!r}) for {repo_id!r} "
            "is not currently importable (model_python runtime not found or package not installed). "
            f"Weights are cached offline, but loading this checkpoint requires installing {pip_hint!r} "
            "or reading the safetensors weights with custom PyTorch code."
        )

    clean_env = {
        k: v
        for k, v in sanitize_subprocess_env(os.environ, allow_hf_token=False).items()
        if k not in ("PYTHONPATH", "PYTHONHOME")
    }
    clean_env["HF_HUB_OFFLINE"] = "1"
    clean_env["TRANSFORMERS_OFFLINE"] = "1"
    try:
        proc, timed_out, cancelled = _run_subprocess_bounded(
            [str(py_exe), "-I", "-B", "-c", _COMPANION_IMPORT_PROBE_SCRIPT, mod_name],
            timeout=max(2.0, float(timeout)),
            cancel=cancel,
            env=clean_env,
        )
    except OSError:
        return None
    if cancelled or timed_out or proc is None:
        return None
    raw_out = (proc.stdout or "").strip()
    if not raw_out:
        return None
    parsed: dict[str, Any] | None = None
    with contextlib.suppress(ValueError):
        obj = json.loads(raw_out.splitlines()[-1])
        if isinstance(obj, dict):
            parsed = obj
    if parsed is None or parsed.get("importable") is True:
        return None
    detail = str(parsed.get("error") or f"module {mod_name!r} not importable")[:240]
    return (
        f"Companion framework module {mod_name!r} (pip package {pip_hint!r}) for {repo_id!r} "
        f"is not importable in model_python ({detail}). "
        f"Weights are available locally, but loading this checkpoint requires installing {pip_hint!r} "
        "without violating protected core ABI constraints, or loading the safetensors weights directly in PyTorch."
    )


def _target_dir_name(repo_id: str, revision: str | None) -> str:
    owner, repo = repo_id.split("/", 1)
    if revision is not None:
        safe_rev = re.sub(r"[^A-Za-z0-9._-]", "_", revision)
        if safe_rev != revision or len(revision) > 16:
            rev_sha = hashlib.sha256(revision.encode("utf-8")).hexdigest()[:10]
            rev_part = f"{safe_rev[:16]}_{rev_sha}"
        else:
            rev_part = safe_rev
        return f"{owner}__{repo}@{rev_part}"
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
    timeout: float = 900.0,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Download Agent-chosen HuggingFace model weights on the HOST into a read-only offline directory.

    Serialized process-wide via ``_DOWNLOAD_LOCK`` for race-free quota enforcement and atomic swaps.
    Enforces strict ``repo_id`` / ``revision`` / glob validation, per-repo and fresh post-download
    total disk quotas, symlink-escape rejection on the downloaded tree, and ``a+rX`` permissions so
    sandboxed training/inference can load weights offline via ``ECOGYM_ACQUIRED_MODELS_DIR``.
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

    eff_timeout = max(5.0, float(timeout))
    deadline = time.monotonic() + eff_timeout
    acquired, cancelled_wait = _acquire_lock_bounded(_DOWNLOAD_LOCK, timeout=eff_timeout, cancel=cancel)
    if not acquired:
        err_msg = (
            "huggingface_hub download cancelled"
            if cancelled_wait
            else f"huggingface_hub download timed out waiting for download lock after {float(timeout):.1f}s"
        )
        return {
            "ok": False,
            "repo_id": clean_repo,
            "revision": clean_rev or "main",
            "resolved_revision": clean_rev or "",
            "local_path": "",
            "size_bytes": 0,
            "size_mb": 0.0,
            "files_count": 0,
            "cached": False,
            "reason": clean_reason,
            "error": err_msg,
        }

    try:
        reg = AcquiredResourceRegistry(dest_root)
        info_timeout = min(60.0, max(5.0, deadline - time.monotonic()))
        info = _call_optional_kwargs(
            _fetch_hf_model_info,
            clean_repo,
            revision=clean_rev,
            allow_patterns=clean_allow,
            ignore_patterns=clean_ignore,
            model_python=model_python,
            optional_kwargs={"timeout": info_timeout, "cancel": cancel},
        )
        if cancel is not None and cancel.is_set():
            return {
                "ok": False,
                "repo_id": clean_repo,
                "revision": clean_rev or "main",
                "resolved_revision": clean_rev or "",
                "local_path": "",
                "size_bytes": 0,
                "size_mb": 0.0,
                "files_count": 0,
                "cached": False,
                "reason": clean_reason,
                "error": "huggingface_hub download cancelled",
            }
        remote_sha = validate_revision(info.get("sha")) if (info and info.get("sha")) else None
        resolved_rev = remote_sha or clean_rev

        # Reuse existing cached directory if same (repo_id, resolved_revision) and patterns match.
        if target_dir.is_dir() and not target_dir.is_symlink():
            meta = _read_download_meta(target_dir)
            reg_entry = reg.get_model(clean_repo, revision=clean_rev)
            reg_matches_target = False
            if reg_entry is not None:
                rel_p = str(reg_entry.get("rel_path") or "").strip()
                if rel_p and not rel_p.startswith(("/", "\\")) and ".." not in Path(rel_p).parts:
                    with contextlib.suppress(OSError, RuntimeError):
                        reg_matches_target = (resolved_root / rel_p).resolve() == target_dir.resolve()
                if not reg_matches_target:
                    with contextlib.suppress(OSError, RuntimeError):
                        reg_matches_target = (
                            Path(str(reg_entry.get("local_path", ""))).resolve() == target_dir.resolve()
                        )
            cached_meta = meta or (reg_entry if reg_matches_target else None)
            if cached_meta is not None and cached_meta.get("repo_id") == clean_repo:
                cached_allow = cached_meta.get("allow_patterns") or None
                cached_ignore = cached_meta.get("ignore_patterns") or None
                cached_resolved = str(cached_meta.get("resolved_revision") or "").strip() or None
                cached_rev = cached_resolved or (str(cached_meta.get("revision") or "").strip() or None)
                patterns_match = (cached_allow == clean_allow) and (cached_ignore == clean_ignore)
                if remote_sha is not None:
                    rev_match = cached_rev == remote_sha
                else:
                    rev_match = (
                        (resolved_rev is None)
                        or (cached_rev == resolved_rev)
                        or (clean_rev is not None and cached_meta.get("revision") == clean_rev)
                    )
                if patterns_match and rev_match:
                    _verify_no_escaping_symlinks(target_dir)
                    size_bytes, files_count = _tree_stats(
                        target_dir, exclude_names=frozenset({_DOWNLOAD_META_FILENAME})
                    )
                    if files_count > 0:
                        _chmod_readable_tree(target_dir)
                        eff_resolved_rev = remote_sha or cached_resolved or resolved_rev or ""
                        recorded = reg.record_model(
                            clean_repo,
                            local_path=target_dir,
                            revision=clean_rev,
                            resolved_revision=eff_resolved_rev,
                            size_bytes=size_bytes,
                            files_count=files_count,
                            reason=clean_reason or str(cached_meta.get("reason") or ""),
                            allow_patterns=clean_allow,
                            ignore_patterns=clean_ignore,
                        )
                        companion_warn = _check_companion_framework_warning(
                            clean_repo,
                            model_python=model_python,
                            timeout=min(15.0, max(2.0, deadline - time.monotonic())),
                            cancel=cancel,
                        )
                        return {
                            "ok": True,
                            "repo_id": clean_repo,
                            "revision": recorded["revision"],
                            "resolved_revision": recorded["resolved_revision"],
                            "local_path": recorded["local_path"],
                            "rel_path": recorded["rel_path"],
                            "size_bytes": size_bytes,
                            "size_mb": recorded["size_mb"],
                            "files_count": files_count,
                            "cached": True,
                            "reason": clean_reason,
                            **({"warning": companion_warn} if companion_warn else {}),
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
                "revision": clean_rev or resolved_rev or "main",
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
                    "revision": clean_rev or resolved_rev or "main",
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
                    "revision": clean_rev or resolved_rev or "main",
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
            dl_timeout = max(5.0, deadline - time.monotonic())
            ok, err_msg = _call_optional_kwargs(
                _download_hf_snapshot,
                clean_repo,
                revision=clean_rev,
                local_dir=staging_dir,
                allow_patterns=clean_allow,
                ignore_patterns=clean_ignore,
                model_python=model_python,
                optional_kwargs={"timeout": dl_timeout, "cancel": cancel},
            )
            if not ok:
                return {
                    "ok": False,
                    "repo_id": clean_repo,
                    "revision": clean_rev or resolved_rev or "main",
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

            # Post-download actual disk quota enforcement using fresh root size (guards concurrent/external writes).
            size_bytes, files_count = _tree_stats(staging_dir, exclude_names=frozenset({_DOWNLOAD_META_FILENAME}))
            if files_count == 0:
                return {
                    "ok": False,
                    "repo_id": clean_repo,
                    "revision": clean_rev or resolved_rev or "main",
                    "resolved_revision": resolved_rev or "",
                    "local_path": "",
                    "size_bytes": 0,
                    "size_mb": 0.0,
                    "files_count": 0,
                    "cached": False,
                    "reason": clean_reason,
                    "error": (
                        f"downloaded repo {clean_repo!r} yielded 0 files "
                        f"(check revision or allow_patterns/ignore_patterns)"
                    ),
                }
            if size_bytes > max_repo_bytes:
                return {
                    "ok": False,
                    "repo_id": clean_repo,
                    "revision": clean_rev or resolved_rev or "main",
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
            fresh_total_bytes, _ = _tree_stats(
                dest_root,
                exclude_names=frozenset({dir_name, "registry.json"}),
            )
            if fresh_total_bytes + size_bytes > max_total_bytes:
                return {
                    "ok": False,
                    "repo_id": clean_repo,
                    "revision": clean_rev or resolved_rev or "main",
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
                        f"currently {fresh_total_bytes / (1024**3):.2f} GiB)"
                    ),
                }

            downloaded_at = datetime.now(UTC).isoformat()
            meta_payload = {
                "repo_id": clean_repo,
                "requested_revision": clean_rev or "",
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
                revision=clean_rev,
                resolved_revision=resolved_rev or "",
                size_bytes=size_bytes,
                files_count=files_count,
                reason=clean_reason,
                allow_patterns=clean_allow,
                ignore_patterns=clean_ignore,
                downloaded_at=downloaded_at,
            )
            with contextlib.suppress(Exception):
                from .catalog import invalidate_capability_cache

                invalidate_capability_cache()
            companion_warn = _check_companion_framework_warning(
                clean_repo,
                model_python=model_python,
                timeout=min(15.0, max(2.0, deadline - time.monotonic())),
                cancel=cancel,
            )
            return {
                "ok": True,
                "repo_id": clean_repo,
                "revision": recorded["revision"],
                "resolved_revision": recorded["resolved_revision"],
                "local_path": recorded["local_path"],
                "rel_path": recorded["rel_path"],
                "size_bytes": size_bytes,
                "size_mb": recorded["size_mb"],
                "files_count": files_count,
                "cached": False,
                "reason": clean_reason,
                **({"warning": companion_warn} if companion_warn else {}),
            }
        finally:
            if staging_dir is not None and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
    finally:
        _DOWNLOAD_LOCK.release()


__all__ = [
    "ACQUIRED_MODELS_DIR_ENV",
    "ACQUIRED_REGISTRY_SCHEMA",
    "DEFAULT_MAX_ACQUIRED_REPO_GB",
    "DEFAULT_MAX_ACQUIRED_TOTAL_GB",
    "IMPORT_SMOKE_TIMEOUT_SECONDS",
    "MAX_ACQUIRED_REPO_GB_ENV",
    "MAX_ACQUIRED_TOTAL_GB_ENV",
    "MAX_PACKAGES_PER_CALL",
    "PROTECTED_PACKAGES",
    "AcquiredResourceRegistry",
    "acquired_models_root",
    "acquired_repo_ids",
    "download_model_weights",
    "install_model_package",
    "sanitize_subprocess_env",
    "smoke_check_installed_packages",
    "validate_glob_patterns",
    "validate_package_spec",
    "validate_repo_id",
    "validate_revision",
]
