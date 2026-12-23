"""Process confinement for agents and submitted programs (macOS Seatbelt, Linux bubblewrap, Linux user isolation).

Two confinement modes, both preserving ordinary runtimes while isolating secrets and hidden data:

* ``agent_profile`` / ``confine_agent``: the DSH agent and everything it spawns. Reads only its
  episode directory, the runtimes (Node, Python) and system locations; writes
  only its episode directory; connects only to the given loopback ports on macOS (the
  episode's LLM gateway and tool server). Everything else under /Users and
  /Volumes (or /home, /root, /mnt, /media on Linux) is unreadable.
* ``program_profile`` / ``confine_program``: a submitted predictor. Reads its own directory and the
  Python runtime, writes its own directory, no network at all (``(deny network*)`` on macOS,
  ``--unshare-net`` on Linux). Hidden data reaches it only through the judge's pipe, one time step at a time.

Reads are denied under user/removable roots, the scratch root, and wherever ecogym keeps what no
session may see, configured anywhere: ``$ECOGYM_HOME`` (ledger, trajectories, sealed predictions),
the data root and the frame cache (``protected_roots``). A data root moved to /opt or /private/tmp
stays unreadable. On macOS, ancestors of allowed paths get metadata access only, so path resolution
works without listing directories. On Linux, ``BubblewrapBackend`` provides mount/PID/IPC/network
namespace isolation via ``bwrap`` when namespaces are permitted; in restricted root containers where
namespaces are blocked (e.g. Google Colab or unprivileged Docker), ``UserIsolationBackend`` drops
privileges via ``setpriv`` to a dedicated unprivileged user (``ECOGYM_SANDBOX_USER``, default
``ecogym-agent``) with ``--no-new-privs`` and locks down protected roots to owner-only permissions.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

try:
    import pwd
except ImportError:  # pragma: no cover - non-POSIX
    pwd = None  # type: ignore[assignment]

from ..data.catalog import cache_dir, data_root

DENIED_ROOTS = ("/Users", "/Volumes", "/private/var/folders", "/private/var/tmp", "/var/tmp")
LINUX_DENIED_ROOTS = ("/home", "/root", "/mnt", "/media")
DEFAULT_SANDBOX_USER = "ecogym-agent"
DEFAULT_SERVE_LOG = Path("/tmp/ecogym_serve.log")
_UNSAFE_PROTECT_ROOTS: tuple[str, ...] = (
    "/",
    "/bin",
    "/sbin",
    "/usr",
    "/usr/local",
    "/opt",
    "/content",
    "/lib",
    "/lib64",
    "/etc",
    "/var",
    "/tmp",
    "/private",
    "/private/tmp",
    "/private/var",
    "/dev",
    "/proc",
    "/sys",
    "/Users",
    "/Volumes",
    "/Library",
    "/System",
    "/Applications",
    "/home",
    "/root",
    "/mnt",
    "/media",
)
_REPO_ROOT_MARKERS: tuple[str, ...] = ("pyproject.toml", "benchmarks", "reports", ".git")
_NVIDIA_LIB_DIRS: tuple[str, ...] = (
    "/usr/lib64-nvidia",
    "/usr/local/nvidia/lib",
    "/usr/local/nvidia/lib64",
    "/usr/local/cuda/lib64",
)
_SAFE_NVIDIA_DIR_RE = re.compile(
    r"^(/usr/lib64-nvidia(?:/[A-Za-z0-9._+-]+)*"
    r"|/usr/local/nvidia/lib(?:64)?(?:/[A-Za-z0-9._+-]+)*"
    r"|/usr/local/cuda(?:-[0-9]+(?:\.[0-9]+)*)?/(?:lib64|targets/[A-Za-z0-9._+-]+/lib))$"
)
_NVIDIA_PASSTHROUGH_ENV_VARS: tuple[str, ...] = (
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES",
)


class SandboxUnavailable(RuntimeError):
    """This platform has no supported confinement."""


@dataclass(frozen=True, slots=True)
class Runtime:
    """Interpreters the agent and its programs may run."""

    python: Path  # the agent runtime's python (a venv with the scientific stack)
    python_roots: tuple[Path, ...]  # venv prefix and base interpreter prefix
    node_root: Path | None  # the Node installation holding dsh
    dsh: Path | None
    links: tuple[Path, ...] = ()  # symlinks met while resolving the interpreters (readable as literals)
    dsh_root: Path | None = None  # resolved package root when dsh lives outside node_root
    model_python: Path | None = None  # optional isolated model-runtime python (Mode B)
    model_python_roots: tuple[Path, ...] = ()  # model venv prefix and base interpreter prefix

    @property
    def read_roots(self) -> tuple[Path, ...]:
        extra = tuple(root for root in (self.node_root, self.dsh_root) if root is not None)
        return tuple(dict.fromkeys(self.python_roots + extra))


def symlinks(path: Path, limit: int = 40) -> list[Path]:
    """Every symlink met while resolving ``path`` component by component."""

    found: list[Path] = []
    pending = list(Path(os.path.abspath(path)).parts[1:])
    current = Path("/")
    while pending and len(found) < limit:
        candidate = current / pending.pop(0)
        if candidate.is_symlink():
            found.append(candidate)
            target = Path(os.readlink(candidate))
            if target.is_absolute():
                current, pending = Path("/"), list(target.parts[1:]) + pending
            else:
                pending = list(target.parts) + pending
        elif candidate.name == "..":
            current = current.parent
        else:
            current = candidate
    return found


def ecogym_home() -> Path:
    return Path(os.environ.get("ECOGYM_HOME") or Path.home() / ".ecogym").expanduser()


def acquired_models_dir() -> Path:
    """Resolve the acquired models directory (``ECOGYM_ACQUIRED_MODELS_DIR`` or ``$ECOGYM_HOME/acquired_models``)."""

    configured = os.environ.get("ECOGYM_ACQUIRED_MODELS_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    return ecogym_home() / "acquired_models"


def _safe_acquired_models_dir(*, must_exist: bool = True) -> Path | None:
    """Return a validated, non-sensitive acquired models directory path, or ``None`` if unsafe/absent.

    Strictly refuses to expose ``ECOGYM_HOME`` root, ``data_root()``, ``cache_dir()``, ``scratch_root()``,
    ``trajectories``, ``ledger.sqlite3``, ``/``, or any ancestor of those sensitive roots.
    """

    raw = acquired_models_dir()
    if must_exist:
        if raw.is_symlink() or not _path_exists(raw):
            return None
    elif raw.is_symlink():
        return None
    try:
        resolved = Path(os.path.abspath(raw)).resolve()
    except OSError:
        return None
    if must_exist and (not resolved.is_dir() or not os.access(resolved, os.R_OK | os.X_OK)):
        return None

    home_res = ecogym_home().resolve()
    data_res = data_root().resolve()
    cache_res = cache_dir().resolve()
    default_scratch = "/private/tmp/ecogym" if sys.platform == "darwin" else "/tmp/ecogym"
    scratch_res = Path(os.path.abspath(os.environ.get("ECOGYM_SCRATCH") or default_scratch)).resolve()
    traj_res = (home_res / "trajectories").resolve()
    ledger_res = (home_res / "ledger.sqlite3").resolve()

    for sens in (Path("/"), home_res, data_res, cache_res, scratch_res, traj_res, ledger_res):
        if resolved == sens or resolved in sens.parents:
            return None
    if resolved in {Path(p).resolve() for p in (*DENIED_ROOTS, *LINUX_DENIED_ROOTS, "/etc")}:
        return None
    for strictly_private in (data_res, cache_res, traj_res):
        if strictly_private in resolved.parents:
            return None
    return resolved


THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT")


def _count(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value.isascii() and value.isdigit() and int(value) > 0 else default


def thread_limits(count: int | None = None) -> dict[str, str]:
    """Numeric-library threads of a sandboxed process: ``count``, else ``ECOGYM_THREADS`` (1 by default) for the
    agents' own experiments. Unlimited, each of several sessions at once used every core (2026-11-04: six episodes
    at a time kept a 12-core laptop hot); with two, the small models fitted here ran slower than with one and used
    3.6–4.6 times the CPU (2026-11-05). ``LOKY_MAX_CPU_COUNT`` caps joblib's workers (scikit-learn's ``n_jobs=-1``)
    the same way. The judge passes a fixed count, so a score never depends on the setting."""

    value = str(count or _count("ECOGYM_THREADS", 1))
    return {name: value for name in THREAD_VARIABLES}


def check_workers(default: int = 4) -> int:
    """How many training tasks a template check judges at the same time: ``ECOGYM_CHECK_WORKERS`` when set, else
    ``default``. An evolution run passes its concurrency, the load chosen for its episodes: at four at a time, a
    low-load run's template checks still kept eight cores busy (2026-11-05)."""

    return _count("ECOGYM_CHECK_WORKERS", max(1, default))


def runtime_python() -> Path:
    configured = os.environ.get("ECOGYM_RUNTIME_PYTHON")
    return Path(configured).expanduser() if configured else ecogym_home() / "runtime" / "python" / "bin" / "python"


def _resolve_model_python() -> Path | None:
    try:
        from .models import resolve_model_python

        resolved = resolve_model_python()
        if resolved is not None:
            return resolved
    except ImportError:
        configured = os.environ.get("ECOGYM_MODEL_RUNTIME_PYTHON", "").strip()
        candidate = Path(configured).expanduser() if configured else (
            ecogym_home() / "runtime" / "model-python" / "bin" / "python"
        )
        if candidate.exists():
            return candidate
    return None


def _probe_python_roots(python: Path) -> tuple[Path, ...]:
    probe = subprocess.run(
        [str(python), "-I", "-c", "import json, sys; print(json.dumps([sys.prefix, sys.base_prefix]))"],
        capture_output=True, text=True, check=True, timeout=15,
    )
    return tuple(dict.fromkeys(Path(item).resolve() for item in json.loads(probe.stdout)))


@lru_cache(maxsize=1)
def discover_runtime() -> Runtime:
    python = runtime_python()
    if not python.exists():
        raise SandboxUnavailable(f"agent runtime not found at {python}; run `ecogym setup`")
    roots = _probe_python_roots(python)
    model_python = _resolve_model_python()
    model_roots: tuple[Path, ...] = ()
    if model_python is not None and model_python.exists():
        try:
            model_roots = _probe_python_roots(model_python)
        except (OSError, subprocess.SubprocessError, ValueError):
            model_roots = (model_python.resolve().parent.parent,)
    else:
        model_python = None
    dsh = os.environ.get("ECOGYM_DSH_BIN") or shutil.which("dsh")
    node_root = None
    dsh_root = None
    dsh_path = None
    links = symlinks(python)
    if dsh:
        dsh_path = Path(dsh).expanduser()
        resolved_dsh = dsh_path.resolve()
        for parent in resolved_dsh.parents:
            if (parent / "package.json").is_file():
                dsh_root = parent
                break
        links += symlinks(dsh_path)
        node = shutil.which("node", path=str(dsh_path.parent)) or shutil.which("node")
        if node:
            node_root = Path(node).resolve().parent.parent
            links += symlinks(Path(node))
    return Runtime(python=python, python_roots=roots, node_root=node_root, dsh=dsh_path,
                   links=tuple(dict.fromkeys(links)), dsh_root=dsh_root,
                   model_python=model_python, model_python_roots=model_roots)


def _env_prefix(assignments: Sequence[str], argv: list[str]) -> list[str]:
    if not assignments:
        return list(argv)
    env_bin = shutil.which("env") or "/usr/bin/env"
    return [env_bin, *assignments, *argv]


def _nvidia_device_nodes(dev_root: Path = Path("/dev")) -> list[Path]:
    if not dev_root.is_dir():
        return []
    gpus: list[Path] = []
    try:
        for entry in sorted(dev_root.iterdir()):
            name = entry.name
            if name.startswith("nvidia") and name[6:].isdigit():
                gpus.append(entry)
    except OSError:
        return []
    if not gpus:
        return []
    nodes = list(gpus)
    for extra in ("nvidiactl", "nvidia-uvm", "nvidia-uvm-tools"):
        candidate = dev_root / extra
        if _path_exists(candidate):
            nodes.append(candidate)
    return nodes


def _mode_allows_rw(st: os.stat_result, uid: int, gid: int) -> bool:
    return (_mode_allows(st, uid, gid, 0o400, 0o040, 0o004)
            and _mode_allows(st, uid, gid, 0o200, 0o020, 0o002))


def _is_safe_nvidia_lib_dir(raw: str) -> bool:
    text = str(raw or "").strip()
    if not text or not text.startswith("/") or ".." in text.split("/"):
        return False
    normalized = text.rstrip("/")
    return bool(_SAFE_NVIDIA_DIR_RE.match(normalized))


def _safe_nvidia_ld_library_path(raw_ld_path: str | None = None) -> str:
    """Collect safe NVIDIA/CUDA library directories from ``LD_LIBRARY_PATH`` and standard host locations."""

    source = os.environ.get("LD_LIBRARY_PATH", "") if raw_ld_path is None else str(raw_ld_path)
    ordered: list[str] = []
    seen: set[str] = set()
    for part in source.split(":"):
        cleaned = part.strip().rstrip("/")
        if cleaned and cleaned not in seen and _is_safe_nvidia_lib_dir(cleaned):
            seen.add(cleaned)
            ordered.append(cleaned)
    for default_dir in _NVIDIA_LIB_DIRS:
        if default_dir not in seen and _path_exists(Path(default_dir)):
            seen.add(default_dir)
            ordered.append(default_dir)
    return ":".join(ordered)


def _linux_gpu_env_vars(gpu_ok: bool) -> dict[str, str]:
    """Return safe Linux GPU environment variables when ``gpu_ok`` is True, else mask CUDA devices."""

    if not gpu_ok:
        return {"CUDA_VISIBLE_DEVICES": ""}
    out: dict[str, str] = {}
    ld_path = _safe_nvidia_ld_library_path()
    if ld_path:
        out["LD_LIBRARY_PATH"] = ld_path
    for key in _NVIDIA_PASSTHROUGH_ENV_VARS:
        val = os.environ.get(key)
        if val is not None and val.strip():
            out[key] = val
    return out


def _linux_gpu_env_assignments(gpu_ok: bool) -> tuple[str, ...]:
    env_map = _linux_gpu_env_vars(gpu_ok)
    return tuple(f"{k}={v}" for k, v in env_map.items())


def nvidia_devices_diagnostic(uid: int | None = None, gid: int | None = None, *,
                              dev_root: Path = Path("/dev")) -> tuple[bool, str]:
    """Check Linux NVIDIA device node rw accessibility for ``(uid, gid)`` and return ``(ok, reason)``."""

    nodes = _nvidia_device_nodes(dev_root)
    if not nodes:
        return False, f"no NVIDIA GPU device nodes (/dev/nvidia[0-9]*) found under {dev_root}"
    inaccessible: list[str] = []
    for node in nodes:
        try:
            st = node.stat()
        except OSError as exc:
            inaccessible.append(f"{node} (stat failed: {exc})")
            continue
        if uid is not None and gid is not None:
            if not _mode_allows_rw(st, uid, gid):
                inaccessible.append(f"{node} (mode=0o{stat.S_IMODE(st.st_mode):o}, uid={st.st_uid}, gid={st.st_gid})")
        elif not os.access(node, os.R_OK | os.W_OK):
            inaccessible.append(f"{node} (mode=0o{stat.S_IMODE(st.st_mode):o})")
    if inaccessible:
        actor = f"sandbox user (uid={uid}, gid={gid})" if (uid is not None and gid is not None) else "current process"
        return (
            False,
            f"{actor} lacks rw access to {', '.join(inaccessible)}; "
            "fix permissions with `chmod a+rw /dev/nvidia* /dev/nvidiactl /dev/nvidia-uvm*` "
            "(or grant the sandbox user video/render device access)",
        )
    return True, f"NVIDIA devices accessible ({', '.join(n.name for n in nodes)})"


def nvidia_devices_accessible(uid: int | None = None, gid: int | None = None, *,
                              dev_root: Path = Path("/dev")) -> bool:
    """Return True iff Linux NVIDIA device nodes exist and are read/write accessible to ``(uid, gid)``."""

    ok, _reason = nvidia_devices_diagnostic(uid=uid, gid=gid, dev_root=dev_root)
    return ok


class SandboxBackend(Protocol):
    name: str

    def available(self) -> bool: ...

    def confine_program(self, program_dir: Path, runtime: Runtime, profile_path: Path,
                        argv: list[str], logs: Sequence[Path] = ()) -> list[str]: ...

    def confine_agent(self, episode_dir: Path, ports: list[int], runtime: Runtime, profile_path: Path,
                      argv: list[str], logs: Sequence[Path] = ()) -> list[str]: ...


class SeatbeltBackend:
    """macOS ``sandbox-exec`` confinement using Seatbelt SBPL profiles."""

    name = "seatbelt"

    def available(self) -> bool:
        return sys.platform == "darwin" and shutil.which("sandbox-exec") is not None

    def confine_program(self, program_dir: Path, runtime: Runtime, profile_path: Path, argv: list[str],
                        logs: Sequence[Path] = ()) -> list[str]:
        profile = program_profile(program_dir, runtime, logs)
        return confine(profile, profile_path, argv)

    def confine_agent(self, episode_dir: Path, ports: list[int], runtime: Runtime, profile_path: Path,
                      argv: list[str], logs: Sequence[Path] = ()) -> list[str]:
        profile = agent_profile(episode_dir, ports, runtime, logs)
        return confine(profile, profile_path, argv)

    def confine_custom_trainer(self, work_dir: Path, runtime: Runtime, profile_path: Path, argv: list[str],
                               logs: Sequence[Path] = (), *, allow_gpu: bool = True) -> list[str]:
        del allow_gpu
        profile = custom_trainer_profile(work_dir, runtime, logs)
        wrapped = _env_prefix(("MTL_SHADER_CACHE_DISABLE=1",), argv)
        return confine(profile, profile_path, wrapped)

    def confine_model_inference(
        self,
        work_dir: Path,
        artifact_dir: Path | None,
        runtime: Runtime,
        profile_path: Path,
        argv: list[str],
        logs: Sequence[Path] = (),
        *,
        allow_gpu: bool = True,
    ) -> list[str]:
        del allow_gpu
        profile = model_inference_profile(work_dir, artifact_dir, runtime, logs)
        wrapped = _env_prefix(("MTL_SHADER_CACHE_DISABLE=1",), argv)
        return confine(profile, profile_path, wrapped)


def _path_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def _is_safe_protect_dir(path: Path) -> bool:
    """True when ``path`` is a specific non-system directory safe to deny or chmod ``0o700``."""

    try:
        given = Path(os.path.abspath(path.expanduser()))
        resolved = given.resolve()
    except OSError:
        return False
    unsafe = {Path(item) for item in _UNSAFE_PROTECT_ROOTS}
    for item in _UNSAFE_PROTECT_ROOTS:
        with contextlib.suppress(OSError):
            unsafe.add(Path(item).resolve())
    if given in unsafe or resolved in unsafe:
        return False
    return len(resolved.parts) >= 3


def _ecogym_package_dir() -> Path:
    """Resolved root directory of the installed ``ecogym`` package (``Path(ecogym.__file__).resolve().parent``)."""

    return Path(__file__).resolve().parents[1]


def _host_venv_root(runtime: Runtime | None = None) -> Path | None:
    """Return the host Python virtualenv prefix when distinct from agent/model runtimes and safe to protect."""

    try:
        prefix = Path(sys.prefix).resolve()
        base_prefix = Path(sys.base_prefix).resolve()
    except OSError:
        return None
    if prefix == base_prefix and not (prefix / "pyvenv.cfg").is_file():
        return None
    if not _is_safe_protect_dir(prefix):
        return None

    protected_runtimes: list[Path] = []
    if runtime is not None:
        protected_runtimes.extend(p.resolve() for p in (*runtime.python_roots, *runtime.model_python_roots))
    else:
        for candidate in (runtime_python(), _resolve_model_python()):
            if candidate is None:
                continue
            with contextlib.suppress(OSError):
                protected_runtimes.append(Path(os.path.abspath(candidate)).parent.parent)
                if candidate.exists():
                    protected_runtimes.append(candidate.resolve().parent.parent)
    for rt_root in protected_runtimes:
        if prefix == rt_root or prefix in rt_root.parents or rt_root in prefix.parents:
            return None
    return prefix


def _ecogym_repo_root(pkg_dir: Path | None = None) -> Path | None:
    """Return the ``ecogym`` source checkout root (e.g. ``/opt/ecogym/repo``) when running from a repo checkout."""

    configured = os.environ.get("ECOGYM_REPO_ROOT", "").strip()
    if configured:
        candidate = Path(configured).expanduser()
        if _is_safe_protect_dir(candidate) and _path_exists(candidate) and candidate.is_dir():
            return candidate.resolve()

    pkg = (pkg_dir or _ecogym_package_dir()).resolve()
    candidates: list[Path] = []
    if pkg.parent.name == "src":
        candidates.append(pkg.parent.parent)
    # Also detect a sibling ``repo/`` checkout next to a non-editable host venv
    # (e.g. /opt/ecogym/venv alongside /opt/ecogym/repo).
    try:
        prefix = Path(sys.prefix).resolve()
        if (prefix.parent / "repo" / "src" / "ecogym").is_dir():
            candidates.append(prefix.parent / "repo")
    except OSError:
        pass
    for candidate in candidates:
        if not _is_safe_protect_dir(candidate) or not _path_exists(candidate) or not candidate.is_dir():
            continue
        if any(_path_exists(candidate / marker) for marker in _REPO_ROOT_MARKERS):
            return candidate.resolve()
    return None


def _serve_log_paths(*, include_missing_configured: bool = False) -> list[Path]:
    """Return known host serve log file paths (``ECOGYM_SERVE_LOG`` and default ``/tmp/ecogym_serve.log``)."""

    paths: list[Path] = []
    configured = os.environ.get("ECOGYM_SERVE_LOG", "").strip()
    if configured:
        cand = Path(configured).expanduser()
        if include_missing_configured or (_path_exists(cand) and not cand.is_dir()):
            paths.append(cand)
    if _path_exists(DEFAULT_SERVE_LOG) and not DEFAULT_SERVE_LOG.is_dir():
        paths.append(DEFAULT_SERVE_LOG)
    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        key = Path(os.path.abspath(path))
        if key not in seen:
            seen.add(key)
            deduped.append(path)
    return deduped


def _is_under_tmp(path: Path) -> bool:
    resolved = path.resolve() if _path_exists(path) else Path(os.path.abspath(path))
    tmp_roots = (Path("/tmp"), Path("/tmp").resolve())
    return any(resolved == root or root in resolved.parents for root in tmp_roots)


def _probe_bwrap_cmd(bwrap: str, *, unshare_net: bool) -> bool:
    probe_bin = shutil.which("true")
    probe_cmd = [probe_bin] if probe_bin else [sys.executable, "-c", "pass"]
    cmd = [bwrap, "--die-with-parent", "--new-session", "--unshare-pid", "--unshare-ipc"]
    if unshare_net:
        cmd.append("--unshare-net")
    cmd += ["--ro-bind", "/", "/", "--", *probe_cmd]
    try:
        done = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return done.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@lru_cache(maxsize=4)
def _bwrap_capabilities(bwrap: str) -> tuple[bool, bool]:
    """Probe ``bwrap`` namespace support: returns ``(usable, unshare_net_supported)``.

    First tries full confinement including ``--unshare-net``. When ``CLONE_NEWNET`` is blocked
    (e.g. restricted containers lacking ``CAP_SYS_ADMIN``), falls back to probing mount/PID/IPC
    confinement without ``--unshare-net`` so programs retain filesystem and PID isolation instead
    of failing outright.
    """

    if _probe_bwrap_cmd(bwrap, unshare_net=True):
        return True, True
    if _probe_bwrap_cmd(bwrap, unshare_net=False):
        return True, False
    return False, False


@lru_cache(maxsize=4)
def _bwrap_usable(bwrap: str) -> bool:
    """Verify ``bwrap`` can create namespaces (restricted containers like Google Colab block them)."""

    return _bwrap_capabilities(bwrap)[0]


_orig_bwrap_usable_cache_clear = _bwrap_usable.cache_clear


def _clear_bwrap_caches() -> None:
    _bwrap_capabilities.cache_clear()
    _orig_bwrap_usable_cache_clear()


_bwrap_usable.cache_clear = _clear_bwrap_caches  # type: ignore[method-assign]


class BubblewrapBackend:
    """Linux ``bwrap`` namespace confinement (mount/PID/IPC isolation; unshared network when permitted)."""

    name = "bubblewrap"

    def available(self) -> bool:
        if not sys.platform.startswith("linux"):
            return False
        bwrap = shutil.which("bwrap")
        return bwrap is not None and _bwrap_usable(bwrap)

    @staticmethod
    def _supports_unshare_net() -> bool:
        bwrap = shutil.which("bwrap")
        if bwrap is None:
            return True
        return _bwrap_capabilities(bwrap)[1]

    @staticmethod
    def _base_args(
        reads: list[Path],
        writes: list[Path],
        *,
        unshare_net: bool,
        links: Sequence[Path] = (),
    ) -> list[str]:
        args = ["bwrap", "--die-with-parent", "--new-session", "--unshare-pid", "--unshare-ipc"]
        if unshare_net:
            args.append("--unshare-net")
        args += ["--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
        denied = sorted(
            (Path(root) for root in (*LINUX_DENIED_ROOTS, *protected_roots())),
            key=lambda p: len(p.parts),
        )
        masked: list[Path] = []
        dev_null = Path("/dev/null")
        for path in denied:
            if _is_under_tmp(path):
                continue
            if any(path == prior or prior in path.parents for prior in masked):
                continue
            if path.is_symlink():
                continue
            if _path_exists(path):
                if path.is_dir():
                    args += ["--tmpfs", str(path)]
                    masked.append(path)
                elif path.is_file() and _path_exists(dev_null):
                    args += ["--ro-bind", str(dev_null), str(path)]
        resolved_reads = sorted(dict.fromkeys(p.resolve() for p in reads), key=lambda p: len(p.parts))
        resolved_writes = sorted(dict.fromkeys(p.resolve() for p in writes), key=lambda p: len(p.parts))
        for path in resolved_reads:
            if _path_exists(path):
                args += ["--ro-bind", str(path), str(path)]
        # Re-mask any protected_roots() entry (including ecogym package source) exposed by a broad read root
        # (e.g. /usr, /usr/local, /opt/homebrew, or a shared host venv), then re-bind deeper read roots if nested.
        pkg_dir = _ecogym_package_dir()
        remask_prot: list[Path] = []
        seen_remask: set[Path] = set()
        for raw_prot in (*protected_roots(), pkg_dir):
            prot_path = Path(raw_prot)
            if prot_path.is_symlink() or not _path_exists(prot_path):
                continue
            try:
                prot = prot_path.resolve()
            except OSError:
                continue
            if prot in seen_remask or prot.is_symlink() or not _path_exists(prot):
                continue
            if any(prot == w or w in prot.parents for w in resolved_writes):
                continue
            if prot == pkg_dir:
                if not (
                    prot.is_dir()
                    and any(prot == r or r in prot.parents for r in resolved_reads)
                    and not any(prot in w.parents for w in resolved_writes)
                ):
                    continue
            else:
                if not any(r in prot.parents for r in resolved_reads):
                    continue
                if any(prot == r for r in resolved_reads):
                    continue
            seen_remask.add(prot)
            remask_prot.append(prot)
        remask_dirs = [p for p in remask_prot if p.is_dir()]
        rebind_reads = [r for r in resolved_reads if _path_exists(r) and any(d in r.parents for d in remask_dirs)]
        overlay_ops: list[tuple[int, int, str, Path]] = []
        for p in remask_prot:
            overlay_ops.append((len(p.parts), 2 if p == pkg_dir else 0, "mask", p))
        for r in rebind_reads:
            overlay_ops.append((len(r.parts), 1, "read", r))
        overlay_ops.sort(key=lambda item: (item[0], item[1], str(item[3])))
        remasked_dirs: list[Path] = []
        for _depth, _order, kind, target_path in overlay_ops:
            if kind == "mask":
                already_hidden = any(
                    (target_path == d or d in target_path.parents)
                    and not any(
                        d in r.parents and (target_path == r or r in target_path.parents)
                        for r in rebind_reads
                    )
                    for d in remasked_dirs
                )
                if already_hidden:
                    continue
                if target_path.is_dir():
                    args += ["--tmpfs", str(target_path)]
                    remasked_dirs.append(target_path)
                elif target_path.is_file() and _path_exists(dev_null):
                    args += ["--ro-bind", str(dev_null), str(target_path)]
            else:
                args += ["--ro-bind", str(target_path), str(target_path)]
        for path in resolved_writes:
            if _path_exists(path):
                args += ["--bind", str(path), str(path)]
        masked_roots = [Path("/tmp"), *masked, *remasked_dirs]
        bound_roots = (*resolved_reads, *resolved_writes)
        seen_links: set[Path] = set()
        for raw_link in links:
            link_path = Path(os.path.abspath(raw_link))
            if link_path in seen_links or not link_path.is_symlink():
                continue
            seen_links.add(link_path)
            if not any(mask in link_path.parents for mask in masked_roots):
                continue
            if any(
                link_path == bound or bound in link_path.parents or link_path in bound.parents
                for bound in bound_roots
            ):
                continue
            try:
                target = os.readlink(link_path)
            except OSError:
                continue
            args += ["--symlink", target, str(link_path)]
        return args

    @staticmethod
    def _argv_links(argv: Sequence[str]) -> tuple[Path, ...]:
        if not argv:
            return ()
        head = Path(argv[0])
        if not head.is_absolute():
            return ()
        return tuple(symlinks(head))

    def confine_program(self, program_dir: Path, runtime: Runtime, profile_path: Path, argv: list[str],
                        logs: Sequence[Path] = ()) -> list[str]:
        # ``logs`` needs nothing here, as for the agent (``confine_agent``)
        if not self.available():
            raise SandboxUnavailable("bubblewrap (bwrap) is not available on this Linux host")
        links = tuple(dict.fromkeys([*getattr(runtime, "links", ()), *self._argv_links(argv)]))
        use_unshare_net = self._supports_unshare_net()
        cmd = [
            *self._base_args(list(runtime.python_roots), [program_dir], unshare_net=use_unshare_net, links=links),
            "--",
            *argv,
        ]
        profile_path.write_text(" ".join(cmd) + "\n", encoding="utf-8")
        return cmd

    def confine_agent(self, episode_dir: Path, ports: list[int], runtime: Runtime, profile_path: Path,
                      argv: list[str], logs: Sequence[Path] = ()) -> list[str]:
        # ``logs`` needs nothing here: masking a path with a tmpfs does not affect descriptors already open on it
        if not self.available():
            raise SandboxUnavailable("bubblewrap (bwrap) is not available on this Linux host")
        links = tuple(dict.fromkeys([*getattr(runtime, "links", ()), *self._argv_links(argv)]))
        cmd = [*self._base_args(list(runtime.read_roots), [episode_dir], unshare_net=False, links=links), "--", *argv]
        profile_path.write_text(" ".join(cmd) + "\n", encoding="utf-8")
        return cmd

    def confine_custom_trainer(self, work_dir: Path, runtime: Runtime, profile_path: Path, argv: list[str],
                               logs: Sequence[Path] = (), *, allow_gpu: bool = True) -> list[str]:
        return self.confine_model_inference(
            work_dir, None, runtime, profile_path, argv, logs=logs, allow_gpu=allow_gpu
        )

    def confine_model_inference(
        self,
        work_dir: Path,
        artifact_dir: Path | None,
        runtime: Runtime,
        profile_path: Path,
        argv: list[str],
        logs: Sequence[Path] = (),
        *,
        allow_gpu: bool = True,
    ) -> list[str]:
        if not self.available():
            raise SandboxUnavailable("bubblewrap (bwrap) is not available on this Linux host")
        acq_dir = _safe_acquired_models_dir(must_exist=True)
        reads = list(dict.fromkeys([
            *runtime.python_roots,
            *runtime.model_python_roots,
            *([artifact_dir] if artifact_dir is not None else []),
            *([acq_dir] if acq_dir is not None else []),
        ]))
        model_py = getattr(runtime, "model_python", None)
        extra_links = tuple(symlinks(model_py)) if model_py is not None else ()
        if artifact_dir is not None:
            extra_links = (*extra_links, *symlinks(artifact_dir))
        if acq_dir is not None:
            extra_links = (*extra_links, *symlinks(acq_dir))
        links = tuple(dict.fromkeys([*getattr(runtime, "links", ()), *extra_links, *self._argv_links(argv)]))
        use_unshare_net = self._supports_unshare_net()
        base = self._base_args(reads, [work_dir], unshare_net=use_unshare_net, links=links)
        gpu_ok = bool(allow_gpu and nvidia_devices_accessible())
        if gpu_ok:
            for node in _nvidia_device_nodes():
                base += ["--dev-bind", str(node), str(node)]
        wrapped = _env_prefix(_linux_gpu_env_assignments(gpu_ok), argv)
        cmd = [*base, "--", *wrapped]
        profile_path.write_text(" ".join(cmd) + "\n", encoding="utf-8")
        return cmd


def _sandbox_identity() -> tuple[str, int, int] | None:
    """Resolve ``ECOGYM_SANDBOX_USER`` (default ``ecogym-agent``) to ``(name, uid, gid)`` if unprivileged."""

    if pwd is None:
        return None
    user = os.environ.get("ECOGYM_SANDBOX_USER", DEFAULT_SANDBOX_USER).strip() or DEFAULT_SANDBOX_USER
    try:
        entry = pwd.getpwnam(user)
    except KeyError:
        return None
    if entry.pw_uid == 0:
        return None
    return user, int(entry.pw_uid), int(entry.pw_gid)


def _mode_allows(st: os.stat_result, uid: int, gid: int, bit_owner: int, bit_group: int, bit_other: int) -> bool:
    mode = stat.S_IMODE(st.st_mode)
    if st.st_uid == uid:
        return bool(mode & bit_owner)
    if st.st_gid == gid:
        return bool(mode & bit_group)
    return bool(mode & bit_other)


def _check_runtime_accessible(paths: Sequence[Path], user: str, uid: int, gid: int) -> None:
    """Ensure ``user`` can traverse every ancestor and execute each runtime binary."""

    checked: set[Path] = set()
    for raw in paths:
        candidates = [Path(os.path.abspath(raw)), raw.resolve(), *symlinks(raw)]
        for target in candidates:
            if target in checked:
                continue
            checked.add(target)
            for parent in reversed(target.parents):
                if parent == Path("/"):
                    continue
                try:
                    st = parent.stat()
                except OSError:
                    break
                if not _mode_allows(st, uid, gid, 0o100, 0o010, 0o001):
                    raise SandboxUnavailable(
                        f"sandbox user {user} cannot traverse {parent} to run {raw}; "
                        "install the runtime in a world-traversable directory (e.g. /opt/ecogym/runtime)"
                    )
        try:
            resolved = raw.resolve()
            st = resolved.stat()
        except OSError as error:
            raise SandboxUnavailable(f"sandbox runtime executable not accessible at {raw}: {error}") from None
        if not _mode_allows(st, uid, gid, 0o100, 0o010, 0o001):
            raise SandboxUnavailable(
                f"sandbox user {user} cannot execute {resolved}; ensure runtime files are world-readable/executable"
            )


_REAL_OS_CHOWN = os.chown
_REAL_OS_FCHOWN = os.fchown


def _chown_tree(root: Path, uid: int, gid: int, *, root_mode: int | None = 0o700) -> None:
    """Recursively assign ``(uid, gid)`` to non-symlink entries under ``root`` without following symlinks."""

    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        root_fd = os.open(root, open_flags)
    except OSError:
        return
    try:
        st = os.fstat(root_fd)
        if stat.S_ISLNK(st.st_mode):
            return
        use_fchown = (os.fchown is not _REAL_OS_FCHOWN) or (os.chown is _REAL_OS_CHOWN)
        if st.st_uid != uid or st.st_gid != gid:
            if use_fchown:
                os.fchown(root_fd, uid, gid)
            else:
                os.chown(root, uid, gid, follow_symlinks=False)
        if root_mode is not None and stat.S_ISDIR(st.st_mode):
            os.fchmod(root_fd, root_mode)
        if not stat.S_ISDIR(st.st_mode):
            return
        for dirpath, dirnames, filenames, dirfd in os.fwalk(".", follow_symlinks=False, dir_fd=root_fd):
            rel_base = root if dirpath == "." else (root / Path(dirpath))
            for name in (*dirnames, *filenames):
                try:
                    est = os.stat(name, dir_fd=dirfd, follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISLNK(est.st_mode):
                    continue
                if est.st_uid != uid or est.st_gid != gid:
                    with contextlib.suppress(FileNotFoundError):
                        if os.chown is _REAL_OS_CHOWN:
                            os.chown(name, uid, gid, dir_fd=dirfd, follow_symlinks=False)
                        else:
                            try:
                                os.chown(name, uid, gid, dir_fd=dirfd, follow_symlinks=False)
                            except TypeError:
                                os.chown(rel_base / name, uid, gid, follow_symlinks=False)
    finally:
        with contextlib.suppress(OSError):
            os.close(root_fd)


def _ensure_scratch_parents_traversable(work_dir: Path, scratch: Path) -> None:
    """Allow the sandbox user to traverse ``scratch`` and intermediate parents without listing them (``0o711``)."""

    euid = os.geteuid() if hasattr(os, "geteuid") else -1
    resolved_scratch = scratch.resolve()
    resolved_work = work_dir.resolve()
    if resolved_scratch.is_dir() and not resolved_scratch.is_symlink():
        try:
            if resolved_scratch.lstat().st_uid == euid:
                os.chmod(resolved_scratch, 0o711)
        except OSError:
            pass
    for parent in resolved_work.parents:
        if parent == resolved_scratch or parent == Path("/"):
            break
        if resolved_scratch in parent.parents and not parent.is_symlink():
            try:
                if parent.lstat().st_uid == euid:
                    os.chmod(parent, 0o711)
            except OSError:
                pass


def _harden_protected_roots(runtime: Runtime) -> None:
    """Lock down host-owned sensitive directories and serve logs so the unprivileged sandbox user cannot read them."""

    euid = os.geteuid() if hasattr(os, "geteuid") else -1
    acq_dir = _safe_acquired_models_dir(must_exist=True)
    keep_open = tuple(
        dict.fromkeys(
            p.resolve()
            for p in (*runtime.read_roots, *runtime.model_python_roots, *([acq_dir] if acq_dir is not None else []))
        )
    )
    pkg_dir = _ecogym_package_dir()
    repo_root = _ecogym_repo_root(pkg_dir)
    host_venv = _host_venv_root(runtime)
    dir_targets: list[Path] = [ecogym_home(), data_root(), cache_dir()]
    if _is_safe_protect_dir(pkg_dir):
        dir_targets.append(pkg_dir)
    if repo_root is not None:
        dir_targets.append(repo_root)
    if host_venv is not None:
        dir_targets.append(host_venv)

    seen_dirs: set[Path] = set()
    for raw in dir_targets:
        if raw.is_symlink() or not _path_exists(raw):
            continue
        try:
            resolved = raw.resolve()
        except OSError:
            continue
        if resolved in seen_dirs or not _is_safe_protect_dir(resolved):
            continue
        seen_dirs.add(resolved)
        try:
            st = resolved.lstat()
        except OSError:
            continue
        can_manage = (euid == 0) or (st.st_uid == euid)
        if not can_manage or not stat.S_ISDIR(st.st_mode):
            continue
        # Never chmod a runtime root itself or acquired_models_dir (nor paths inside acquired_models_dir),
        # while still hardening protected roots nested under broad system read roots (e.g. /usr, /usr/local).
        if resolved in keep_open or (acq_dir is not None and (resolved == acq_dir or acq_dir in resolved.parents)):
            continue
        contains_runtime = any(resolved in keep.parents for keep in keep_open)
        if not contains_runtime:
            if euid == 0 and st.st_uid != 0:
                with contextlib.suppress(OSError):
                    os.chown(resolved, 0, 0)
            with contextlib.suppress(OSError):
                os.chmod(resolved, 0o700)
            continue
        # Runtime lives under this root (e.g. default $ECOGYM_HOME/runtime): keep root traversable (not listable)
        # and lock down every sibling that is not an ancestor of the runtime.
        if euid == 0 and st.st_uid != 0:
            with contextlib.suppress(OSError):
                os.chown(resolved, 0, 0)
        with contextlib.suppress(OSError):
            os.chmod(resolved, 0o711)
        try:
            children = list(resolved.iterdir())
        except OSError:
            continue
        for child in children:
            if child.is_symlink():
                continue
            try:
                cst = child.lstat()
            except OSError:
                continue
            if not (euid == 0 or cst.st_uid == euid):
                continue
            child_resolved = child.resolve()
            if any(keep == child_resolved or child_resolved in keep.parents for keep in keep_open):
                continue
            if euid == 0 and cst.st_uid != 0:
                with contextlib.suppress(OSError):
                    os.chown(child, 0, 0, follow_symlinks=False)
            with contextlib.suppress(OSError):
                os.chmod(child, 0o700 if stat.S_ISDIR(cst.st_mode) else 0o600)

    # Explicitly harden $ECOGYM_HOME ledger files (including SQLite WAL/SHM sidecars) and sensitive subdirs
    # whenever owned by euid, even when $ECOGYM_HOME is 0o711 (traversable for nested runtime).
    eco_home_raw = ecogym_home()
    if _path_exists(eco_home_raw):
        try:
            eco_home_res: Path | None = eco_home_raw.resolve()
        except OSError:
            eco_home_res = None
        if eco_home_res is not None and eco_home_res.is_dir():
            sensitive_home_entries: tuple[tuple[str, bool, int], ...] = (
                ("ledger.sqlite3", False, 0o600),
                ("ledger.sqlite3-wal", False, 0o600),
                ("ledger.sqlite3-shm", False, 0o600),
                ("ledger.sqlite3-journal", False, 0o600),
                ("trajectories", True, 0o700),
                ("harnesses", True, 0o700),
            )
            for rel_name, expect_dir, target_mode in sensitive_home_entries:
                entry = eco_home_res / rel_name
                if entry.is_symlink() or not _path_exists(entry):
                    continue
                try:
                    est = entry.lstat()
                except OSError:
                    continue
                if expect_dir and not stat.S_ISDIR(est.st_mode):
                    continue
                if not expect_dir and not stat.S_ISREG(est.st_mode):
                    continue
                if not (euid == 0 or est.st_uid == euid):
                    continue
                try:
                    entry_res = entry.resolve()
                except OSError:
                    continue
                if any(keep == entry_res or entry_res in keep.parents for keep in keep_open):
                    continue
                if euid == 0 and est.st_uid != 0:
                    with contextlib.suppress(OSError):
                        os.chown(entry, 0, 0, follow_symlinks=False)
                with contextlib.suppress(OSError):
                    os.chmod(entry, target_mode)

    # Lock down known host serve logs (ECOGYM_SERVE_LOG or /tmp/ecogym_serve.log) to owner-only 0o600.
    for raw_log in _serve_log_paths(include_missing_configured=False):
        if raw_log.is_symlink() or not _path_exists(raw_log):
            continue
        try:
            lst = raw_log.lstat()
        except OSError:
            continue
        if not stat.S_ISREG(lst.st_mode):
            continue
        if not (euid == 0 or lst.st_uid == euid):
            continue
        if euid == 0 and lst.st_uid != 0:
            with contextlib.suppress(OSError):
                os.chown(raw_log, 0, 0, follow_symlinks=False)
        with contextlib.suppress(OSError):
            os.chmod(raw_log, 0o600)


def _can_user_read_path(path: Path, uid: int, gid: int) -> bool:
    """Return True iff POSIX permission bits allow ``(uid, gid)`` to traverse every ancestor and read ``path``."""

    try:
        resolved = path.resolve()
    except OSError:
        return False
    for parent in reversed(resolved.parents):
        if parent == Path("/"):
            continue
        try:
            pst = parent.stat()
        except OSError:
            return False
        if not _mode_allows(pst, uid, gid, 0o100, 0o010, 0o001):
            return False
    try:
        st = resolved.stat()
    except OSError:
        return False
    return _mode_allows(st, uid, gid, 0o400, 0o040, 0o004)


def _sensitive_isolation_targets(runtime: Runtime | None = None) -> list[tuple[str, Path]]:
    """Return labeled sensitive files/directories that no sandboxed session may read."""

    pkg_dir = _ecogym_package_dir()
    targets: list[tuple[str, Path]] = []
    init_py = pkg_dir / "__init__.py"
    if _path_exists(init_py):
        targets.append(("ecogym_init", init_py))
    probes_py = pkg_dir / "evaluation" / "probes.py"
    if _path_exists(probes_py):
        targets.append(("probes_py", probes_py))
    domains_dir = pkg_dir / "domains"
    if domains_dir.is_dir():
        first_toml = next(iter(sorted(domains_dir.rglob("*.toml"))), None)
        if first_toml is not None:
            targets.append(("benchmark_toml", first_toml))
    repo_root = _ecogym_repo_root(pkg_dir)
    if repo_root is not None:
        targets.append(("repo_root", repo_root))
        repo_bench = repo_root / "benchmarks"
        if repo_bench.is_dir():
            bench_toml = next(repo_bench.rglob("*.toml"), None)
            targets.append(("repo_benchmark", bench_toml if bench_toml is not None else repo_bench))
    host_venv = _host_venv_root(runtime)
    if host_venv is not None and _path_exists(host_venv):
        targets.append(("host_venv", host_venv))
    d_root = data_root()
    if _path_exists(d_root):
        targets.append(("data_root", d_root))
    eco_home = ecogym_home()
    for label, rel in (
        ("ledger_db", "ledger.sqlite3"),
        ("ledger_wal", "ledger.sqlite3-wal"),
        ("ledger_shm", "ledger.sqlite3-shm"),
        ("trajectories_dir", "trajectories"),
    ):
        candidate = eco_home / rel
        if _path_exists(candidate):
            targets.append((label, candidate))
    for idx, log_path in enumerate(_serve_log_paths(include_missing_configured=False)):
        targets.append((f"serve_log_{idx}", log_path))
    return targets


def verify_isolation(
    runtime: Runtime | None = None,
    *,
    backend: SandboxBackend | None = None,
    run_subprocess: bool = False,
    raise_on_failure: bool = False,
) -> dict[str, Any]:
    """Verify the active sandbox backend blocks reads of ``ecogym`` source, benchmark TOMLs, repo, and serve logs.

    Callable at startup or in audits. Under ``UserIsolationBackend``, hardens protected roots (when ``runtime`` is
    given), validates POSIX ancestor traversal + read bits for the sandbox user on every sensitive target, and
    when ``run_subprocess=True`` executes a live ``setpriv`` probe confirming ``PermissionError``.
    """

    active = backend if backend is not None else active_backend()
    if active is None:
        result: dict[str, Any] = {
            "ok": False,
            "backend": "none",
            "checked": [],
            "exposed": [{"label": "backend", "path": "", "reason": "no sandbox backend available"}],
        }
        if raise_on_failure:
            raise SandboxUnavailable("no sandbox backend available for isolation verification")
        return result

    targets = _sensitive_isolation_targets(runtime)
    checked = [f"{label}:{path}" for label, path in targets]
    exposed: list[dict[str, str]] = []

    if isinstance(active, UserIsolationBackend):
        if runtime is not None:
            _harden_protected_roots(runtime)
        identity = _sandbox_identity()
        if identity is None:
            exposed.append({"label": "sandbox_user", "path": "", "reason": "sandbox user identity unavailable"})
        else:
            user, uid, gid = identity
            for label, target in targets:
                if _can_user_read_path(target, uid, gid):
                    exposed.append({
                        "label": label,
                        "path": str(target),
                        "reason": f"sandbox user {user} (uid={uid}, gid={gid}) can read {target}",
                    })
            if run_subprocess and active.available() and runtime is not None and runtime.python.exists():
                probe_targets = [
                    (label, str(path))
                    for label, path in targets
                    if label in (
                        "ecogym_init",
                        "benchmark_toml",
                        "probes_py",
                        "repo_benchmark",
                        "ledger_db",
                        "ledger_wal",
                        "ledger_shm",
                        "trajectories_dir",
                    )
                    or label.startswith("serve_log_")
                ]
                probe_code = (
                    "import json, os, sys\n"
                    "items = json.loads(sys.argv[1])\n"
                    "leaks = []\n"
                    "for label, p in items:\n"
                    "    try:\n"
                    "        if os.path.isdir(p):\n"
                    "            os.listdir(p)\n"
                    "        else:\n"
                    "            with open(p, 'rb') as fh:\n"
                    "                fh.read(1)\n"
                    "        leaks.append({'label': label, 'path': p, 'reason': 'setpriv probe read succeeded'})\n"
                    "    except OSError:\n"
                    "        pass\n"
                    "print(json.dumps(leaks))\n"
                )
                cmd = [
                    "setpriv",
                    f"--reuid={uid}",
                    f"--regid={gid}",
                    "--clear-groups",
                    "--no-new-privs",
                    "--",
                    str(runtime.python),
                    "-I",
                    "-B",
                    "-c",
                    probe_code,
                    json.dumps(probe_targets),
                ]
                try:
                    done = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                    if done.returncode != 0:
                        exposed.append({
                            "label": "setpriv_probe",
                            "path": str(runtime.python),
                            "reason": f"setpriv probe exited {done.returncode}: {done.stderr.strip()[:200]}",
                        })
                    else:
                        leaks = json.loads(done.stdout.strip() or "[]")
                        exposed.extend(leaks)
                except (OSError, subprocess.SubprocessError, ValueError) as exc:
                    exposed.append({
                        "label": "setpriv_probe",
                        "path": str(runtime.python),
                        "reason": f"setpriv probe failed: {exc}",
                    })
    else:
        prot = [p.resolve() if _path_exists(p) else Path(os.path.abspath(p)) for p in protected_roots()]
        for label, target in targets:
            res = target.resolve() if _path_exists(target) else Path(os.path.abspath(target))
            covered = any(res == root or root in res.parents for root in prot)
            if not covered and isinstance(active, BubblewrapBackend) and _is_under_tmp(res):
                covered = True
            if not covered:
                exposed.append({
                    "label": label,
                    "path": str(target),
                    "reason": f"{target} is not covered by protected_roots()",
                })
        if (
            run_subprocess
            and isinstance(active, SeatbeltBackend)
            and active.available()
            and runtime is not None
            and runtime.python.exists()
        ):
            import tempfile

            probe_targets = [
                (label, str(path))
                for label, path in targets
                if label in (
                    "ecogym_init",
                    "benchmark_toml",
                    "probes_py",
                    "ledger_db",
                    "ledger_wal",
                    "ledger_shm",
                    "trajectories_dir",
                )
            ]
            probe_code = (
                "import json, os, sys\n"
                "leaks = []\n"
                "for label, p in json.loads(sys.argv[1]):\n"
                "    try:\n"
                "        if os.path.isdir(p):\n"
                "            os.listdir(p)\n"
                "        else:\n"
                "            with open(p, 'rb') as fh:\n"
                "                fh.read(1)\n"
                "        leaks.append({'label': label, 'path': p, 'reason': 'seatbelt probe read succeeded'})\n"
                "    except OSError:\n"
                "        pass\n"
                "print(json.dumps(leaks))\n"
            )
            with tempfile.TemporaryDirectory(dir=scratch_root()) as tmp:
                prog = Path(tmp) / "probe"
                prog.mkdir()
                cmd = active.confine_program(
                    prog,
                    runtime,
                    Path(tmp) / "probe.sb",
                    [str(runtime.python), "-I", "-B", "-c", probe_code, json.dumps(probe_targets)],
                )
                try:
                    done = subprocess.run(cmd, cwd=prog, capture_output=True, text=True, timeout=30)
                    if done.returncode != 0:
                        exposed.append({
                            "label": "seatbelt_probe",
                            "path": str(runtime.python),
                            "reason": f"seatbelt probe exited {done.returncode}: {done.stderr.strip()[:200]}",
                        })
                    else:
                        exposed.extend(json.loads(done.stdout.strip() or "[]"))
                except (OSError, subprocess.SubprocessError, ValueError) as exc:
                    exposed.append({
                        "label": "seatbelt_probe",
                        "path": str(runtime.python),
                        "reason": f"seatbelt probe failed: {exc}",
                    })

    ok = len(exposed) == 0
    result = {
        "ok": ok,
        "backend": getattr(active, "name", str(active)),
        "checked": checked,
        "exposed": exposed,
    }
    if raise_on_failure and not ok:
        summary = "; ".join(f"{item['label']} ({item['reason']})" for item in exposed[:5])
        raise SandboxUnavailable(f"sandbox isolation verification failed: {summary}")
    return result


class UserIsolationBackend:
    """Linux UID/GID privilege-drop confinement via ``setpriv`` for containers without namespaces (e.g. Colab).

    Requires running the host as root with ``setpriv`` and a dedicated unprivileged user (``ECOGYM_SANDBOX_USER``,
    default ``ecogym-agent``). Isolates protected host directories (``$ECOGYM_HOME``, data root, frame cache,
    host ``/proc/<pid>/environ``) via filesystem ownership/modes and ``--no-new-privs``. Does not create a
    separate network namespace (unavailable in restricted containers); programs still run with a minimal env and
    agents route model/tool traffic through the local gateway and MCP server.
    """

    name = "user"

    def available(self) -> bool:
        return (
            sys.platform.startswith("linux")
            and hasattr(os, "geteuid")
            and os.geteuid() == 0
            and shutil.which("setpriv") is not None
            and _sandbox_identity() is not None
        )

    def prepare_workspace(self, path: Path) -> None:
        if not self.available():
            return
        identity = _sandbox_identity()
        if identity is None:
            return
        _, uid, gid = identity
        _chown_tree(path, uid, gid, root_mode=None)

    def _confine(self, work_dir: Path, runtime: Runtime, runtime_bins: Sequence[Path],
                 profile_path: Path, argv: list[str]) -> list[str]:
        if not self.available():
            user = os.environ.get("ECOGYM_SANDBOX_USER", DEFAULT_SANDBOX_USER).strip() or DEFAULT_SANDBOX_USER
            raise SandboxUnavailable(
                "user isolation requires Linux root, setpriv, and an unprivileged user "
                f"(create with `useradd -M -s /bin/bash {user}` or set ECOGYM_SANDBOX_USER)"
            )
        identity = _sandbox_identity()
        assert identity is not None
        user, uid, gid = identity
        _harden_protected_roots(runtime)
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            for label, target in _sensitive_isolation_targets(runtime):
                if (
                    label in (
                        "ecogym_init",
                        "benchmark_toml",
                        "probes_py",
                        "data_root",
                        "repo_benchmark",
                        "ledger_db",
                        "ledger_wal",
                        "ledger_shm",
                        "trajectories_dir",
                    )
                    and _can_user_read_path(target, uid, gid)
                ):
                    raise SandboxUnavailable(
                        f"sandbox isolation self-check failed: user {user} (uid={uid}) can still read {target}"
                    )
        _check_runtime_accessible(runtime_bins, user, uid, gid)
        _ensure_scratch_parents_traversable(work_dir, scratch_root())
        cmd = ["setpriv", f"--reuid={uid}", f"--regid={gid}", "--clear-groups", "--no-new-privs", "--", *argv]
        profile_path.write_text(" ".join(cmd) + "\n", encoding="utf-8")
        _chown_tree(work_dir, uid, gid, root_mode=0o700)
        return cmd

    def confine_program(self, program_dir: Path, runtime: Runtime, profile_path: Path, argv: list[str],
                        logs: Sequence[Path] = ()) -> list[str]:
        return self._confine(program_dir, runtime, [runtime.python], profile_path, argv)

    def confine_agent(self, episode_dir: Path, ports: list[int], runtime: Runtime, profile_path: Path,
                      argv: list[str], logs: Sequence[Path] = ()) -> list[str]:
        bins = [runtime.python]
        if runtime.dsh is not None:
            bins.append(runtime.dsh)
        if runtime.node_root is not None:
            node = runtime.node_root / "bin" / "node"
            if node.exists():
                bins.append(node)
        return self._confine(episode_dir, runtime, bins, profile_path, argv)

    def _resolve_gpu_wrapped(self, argv: list[str], *, allow_gpu: bool) -> list[str]:
        identity = _sandbox_identity()
        if not allow_gpu:
            gpu_ok = False
        elif identity is not None:
            _, uid, gid = identity
            gpu_ok = nvidia_devices_accessible(uid, gid)
        else:
            gpu_ok = nvidia_devices_accessible()
        return _env_prefix(_linux_gpu_env_assignments(gpu_ok), argv)

    def confine_custom_trainer(self, work_dir: Path, runtime: Runtime, profile_path: Path, argv: list[str],
                               logs: Sequence[Path] = (), *, allow_gpu: bool = True) -> list[str]:
        acq_dir = _safe_acquired_models_dir(must_exist=True)
        if acq_dir is not None:
            resolved_scratch = scratch_root()
            if acq_dir == resolved_scratch or resolved_scratch in acq_dir.parents:
                _ensure_scratch_parents_traversable(acq_dir, resolved_scratch)
        wrapped = self._resolve_gpu_wrapped(argv, allow_gpu=allow_gpu)
        bins = [runtime.model_python] if runtime.model_python is not None else [runtime.python]
        return self._confine(work_dir, runtime, bins, profile_path, wrapped)

    def confine_model_inference(
        self,
        work_dir: Path,
        artifact_dir: Path | None,
        runtime: Runtime,
        profile_path: Path,
        argv: list[str],
        logs: Sequence[Path] = (),
        *,
        allow_gpu: bool = True,
    ) -> list[str]:
        del logs
        resolved_scratch = scratch_root()
        if artifact_dir is not None:
            resolved_art = artifact_dir.resolve()
            if resolved_art == resolved_scratch or resolved_scratch in resolved_art.parents:
                _ensure_scratch_parents_traversable(resolved_art, resolved_scratch)
        acq_dir = _safe_acquired_models_dir(must_exist=True)
        if acq_dir is not None and (acq_dir == resolved_scratch or resolved_scratch in acq_dir.parents):
            _ensure_scratch_parents_traversable(acq_dir, resolved_scratch)
        wrapped = self._resolve_gpu_wrapped(argv, allow_gpu=allow_gpu)
        bins = [runtime.model_python] if runtime.model_python is not None else [runtime.python]
        return self._confine(work_dir, runtime, bins, profile_path, wrapped)


_SEATBELT = SeatbeltBackend()
_BUBBLEWRAP = BubblewrapBackend()
_USER_ISOLATION = UserIsolationBackend()


def active_backend() -> SandboxBackend | None:
    """Return the first available confinement backend for the current platform."""

    forced = os.environ.get("ECOGYM_SANDBOX_BACKEND", "").strip().lower()
    if forced == "seatbelt":
        return _SEATBELT if _SEATBELT.available() else None
    if forced == "bubblewrap":
        return _BUBBLEWRAP if _BUBBLEWRAP.available() else None
    if forced in ("user", "user-isolation"):
        return _USER_ISOLATION if _USER_ISOLATION.available() else None
    for backend in (_SEATBELT, _BUBBLEWRAP, _USER_ISOLATION):
        if backend.available():
            return backend
    return None


def prepare_workspace_tree(path: Path) -> None:
    """Adjust ownership of host-written files inside an active sandboxed workspace when required by the backend."""

    backend = active_backend()
    prepare = getattr(backend, "prepare_workspace", None)
    if callable(prepare):
        prepare(path)


def prepare_workspace_fd(fd: int) -> None:
    """Adjust ownership on an already-open file descriptor when required by the active sandbox backend."""

    backend = active_backend()
    if not isinstance(backend, UserIsolationBackend) or not backend.available():
        return
    identity = _sandbox_identity()
    if identity is None:
        return
    _, uid, gid = identity
    try:
        st = os.fstat(fd)
    except OSError:
        return
    if stat.S_ISLNK(st.st_mode):
        return
    if st.st_uid != uid or st.st_gid != gid:
        with contextlib.suppress(OSError):
            os.fchown(fd, uid, gid)


def available() -> bool:
    return active_backend() is not None


def _quote(path: Path | str) -> str:
    return json.dumps(str(path), ensure_ascii=False)


def _ancestors(paths: list[Path]) -> list[Path]:
    seen: dict[Path, None] = {}
    for path in paths:
        for parent in path.parents:
            seen.setdefault(parent, None)
    return list(seen)


def _spellings(path: Path) -> list[Path]:
    """A path as given (absolute) and resolved: a profile names both, whichever the system matches."""

    given = Path(os.path.abspath(path.expanduser()))
    return list(dict.fromkeys([given, given.resolve()]))


def protected_roots() -> list[Path]:
    """What no session may read wherever it is configured: ecogym's home, the data root, the frame cache,
    the scratch root (other sessions' directories), the ``ecogym`` package source & repo checkout, the host
    virtualenv (when distinct from agent/model runtimes), and any configured host serve logs. Allowed paths
    inside them (a session's own directory, a runtime installed under ``$ECOGYM_HOME``) are opened again
    explicitly after these denials."""

    found: list[Path] = []
    pkg_dir = _ecogym_package_dir()
    repo_root = _ecogym_repo_root(pkg_dir)
    host_venv = _host_venv_root()
    roots: list[Path] = [ecogym_home(), data_root(), cache_dir(), scratch_root()]
    if _is_safe_protect_dir(pkg_dir):
        roots.append(pkg_dir)
    if repo_root is not None:
        roots.append(repo_root)
    if host_venv is not None:
        roots.append(host_venv)
    roots.extend(_serve_log_paths(include_missing_configured=True))
    for root in roots:
        found.extend(_spellings(root))
    return list(dict.fromkeys(found))


def _profile(reads: list[Path], writes: list[Path], links: tuple[Path, ...], network: str,
             metadata: Sequence[Path] = ()) -> str:
    reads = [path.resolve() for path in reads]
    writes = [path.resolve() for path in writes]
    serve_logs = {
        spelling
        for log_path in _serve_log_paths(include_missing_configured=True)
        for spelling in _spellings(log_path)
    }
    prot_roots = protected_roots()
    denied_exprs: list[str] = []
    for root in [*DENIED_ROOTS, *prot_roots]:
        root_path = Path(root)
        is_file_target = (root_path in serve_logs and not root_path.is_dir()) or (
            _path_exists(root_path) and not root_path.is_dir()
        )
        kind = "literal" if is_file_target else "subpath"
        denied_exprs.append(f"({kind} {_quote(root)})")
    denied = " ".join(denied_exprs)
    literals = list(links) + _ancestors(reads + writes + list(links))
    literals += [spelling for path in metadata for spelling in _spellings(path)]
    write_allows = " ".join(
        [
            *(f"(subpath {_quote(path)})" for path in writes),
            '(literal "/dev/null")',
            '(literal "/dev/zero")',
            '(literal "/dev/tty")',
            '(literal "/dev/dtracehelper")',
        ]
    )
    lines = [
        "(version 1)",
        "(allow default)",
        f"(deny file-read* {denied})",
        "(deny file-write*)",
        "(allow file-read-metadata " + " ".join(f"(literal {_quote(path)})" for path in literals) + ")",
        "(allow file-read* " + " ".join(f"(literal {_quote(path)})" for path in links)
        + " " + " ".join(f"(subpath {_quote(path)})" for path in reads + writes) + ")",
        f"(allow file-write* {write_allows})",
    ]
    # Re-deny any protected_roots() entry (including ecogym package source) exposed by a broad read root
    # (e.g. /usr, /usr/local, /opt/homebrew, or a shared host venv), while preserving nested read/write/metadata paths.
    pkg_dir = _ecogym_package_dir()
    remask_map: dict[Path, tuple[bool, list[Path]]] = {}
    for raw_prot in [*prot_roots, pkg_dir]:
        raw_path = Path(raw_prot)
        try:
            prot_res = raw_path.resolve() if _path_exists(raw_path) else Path(os.path.abspath(raw_path))
        except OSError:
            continue
        is_file_target = (raw_path in serve_logs and not raw_path.is_dir()) or (
            _path_exists(raw_path) and not raw_path.is_dir()
        )
        if any(prot_res == w or w in prot_res.parents for w in writes):
            continue
        if prot_res == pkg_dir:
            if not (
                _is_safe_protect_dir(pkg_dir)
                and any(pkg_dir == r or r in pkg_dir.parents for r in reads)
                and not any(pkg_dir in w.parents for w in writes)
            ):
                continue
        else:
            if not any(r in prot_res.parents for r in reads):
                continue
            if any(prot_res == r for r in reads):
                continue
        prev = remask_map.get(prot_res)
        spellings = list(dict.fromkeys([*(prev[1] if prev else ()), *_spellings(raw_path), *_spellings(prot_res)]))
        remask_map[prot_res] = (is_file_target if prev is None else (prev[0] and is_file_target), spellings)
    if remask_map:
        remask_dirs = [p for p, (is_f, _sp) in remask_map.items() if not is_f]
        nested_rw = list(
            dict.fromkeys(
                rw for rw in (*reads, *writes) if any(d in rw.parents for d in remask_dirs)
            )
        )
        nested_links = list(
            dict.fromkeys(
                lk for lk in links
                if any(
                    d in (lk.resolve() if _path_exists(lk) else Path(os.path.abspath(lk))).parents
                    or d in Path(os.path.abspath(lk)).parents
                    for d in remask_dirs
                )
            )
        )
        sb_ops: list[tuple[int, int, str, Path]] = []
        for p in remask_map:
            sb_ops.append((len(p.parts), 2 if p == pkg_dir else 0, "deny", p))
        for rw in nested_rw:
            sb_ops.append((len(rw.parts), 1, "allow", rw))
        sb_ops.sort(key=lambda item: (item[0], item[1], str(item[3])))
        for _depth, _order, kind, target_path in sb_ops:
            if kind == "deny":
                is_f, spellings = remask_map[target_path]
                match_kind = "literal" if is_f else "subpath"
                expr = " ".join(f"({match_kind} {_quote(sp)})" for sp in spellings)
                lines.append(f"(deny file-read* {expr})")
            else:
                lines.append(f"(allow file-read* (subpath {_quote(target_path)}))")
        if nested_links:
            lines.append("(allow file-read* " + " ".join(f"(literal {_quote(lk)})" for lk in nested_links) + ")")
        affected_literals: list[Path] = []
        seen_lit: set[Path] = set()
        for lit in literals:
            lit_abs = Path(os.path.abspath(lit))
            lit_res = lit.resolve() if _path_exists(lit) else lit_abs
            if (
                any(
                    lit_abs == d or d in lit_abs.parents or lit_res == d or d in lit_res.parents
                    for d in remask_dirs
                )
                and lit not in seen_lit
            ):
                seen_lit.add(lit)
                affected_literals.append(lit)
        if affected_literals:
            lines.append(
                "(allow file-read-metadata " + " ".join(f"(literal {_quote(lit)})" for lit in affected_literals) + ")"
            )
    lines.append(network)
    return "\n".join(lines) + "\n"


def scratch_root() -> Path:
    default = "/private/tmp/ecogym" if sys.platform == "darwin" else "/tmp/ecogym"
    root = Path(os.environ.get("ECOGYM_SCRATCH") or default)
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def agent_profile(episode_dir: Path, ports: list[int], runtime: Runtime, logs: Sequence[Path] = ()) -> str:
    """``logs``: the files the host opened as the agent's stdout and stderr. They lie in the trajectory, under the
    protected ecogym home; the agent may stat them (never read them). On macOS 27.2.1 the sandbox refuses
    ``fstat`` on a descriptor whose file the process may not read (measured: ``fstat`` fails with EPERM), and node
    aborts at startup when ``fstat`` on its stdio fails with anything but EBADF. The same profile without this
    allowance ran agents until the update on 2026-11-30 14:03 and failed every session within two seconds after
    it; the system before the update was not tested, so the change in the sandbox is inferred from the timing."""

    allowed = " ".join(f'(remote ip "localhost:{int(port)}")' for port in ports)
    network = f"(deny network-outbound)\n(allow network-outbound {allowed})" if allowed else "(deny network*)"
    return _profile(list(runtime.read_roots), [episode_dir], runtime.links, network, metadata=logs)


def program_profile(program_dir: Path, runtime: Runtime, logs: Sequence[Path] = ()) -> str:
    """``logs``: the file the host opened as the judged program's stderr, outside its directory: the program may
    stat it, as the agent may its output (``agent_profile``). Python starts without it; a program that runs node,
    or anything else that checks its stdio, would not."""

    return _profile(list(runtime.python_roots), [program_dir], runtime.links, "(deny network*)", metadata=logs)


def custom_trainer_profile(work_dir: Path, runtime: Runtime, logs: Sequence[Path] = ()) -> str:
    """No-network Seatbelt profile for sandboxed custom training scripts with read access to ``model_python_roots``."""

    acq_dir = _safe_acquired_models_dir(must_exist=True)
    reads = list(dict.fromkeys([
        *runtime.python_roots,
        *runtime.model_python_roots,
        *([acq_dir] if acq_dir is not None else []),
    ]))
    extra_links = tuple(symlinks(runtime.model_python)) if runtime.model_python is not None else ()
    if acq_dir is not None:
        extra_links = (*extra_links, *symlinks(acq_dir))
    links = tuple(dict.fromkeys([*runtime.links, *extra_links]))
    return _profile(reads, [work_dir], links, "(deny network*)", metadata=logs)


def model_inference_profile(
    work_dir: Path,
    artifact_dir: Path | None,
    runtime: Runtime,
    logs: Sequence[Path] = (),
) -> str:
    """No-network Seatbelt profile for sandboxed custom model inference / causal training.

    Grants read-only access to ``runtime.model_python_roots`` / ``runtime.python_roots``, optional
    ``artifact_dir``, and read-only ``acquired_models_dir()`` (when present & safe), write access ONLY
    to ``work_dir``, and denies all network access and protected roots.
    """

    acq_dir = _safe_acquired_models_dir(must_exist=True)
    reads = list(dict.fromkeys([
        *runtime.python_roots,
        *runtime.model_python_roots,
        *([artifact_dir] if artifact_dir is not None else []),
        *([acq_dir] if acq_dir is not None else []),
    ]))
    extra_links = tuple(symlinks(runtime.model_python)) if runtime.model_python is not None else ()
    if artifact_dir is not None:
        extra_links = (*extra_links, *symlinks(artifact_dir))
    if acq_dir is not None:
        extra_links = (*extra_links, *symlinks(acq_dir))
    links = tuple(dict.fromkeys([*runtime.links, *extra_links]))
    return _profile(reads, [work_dir], links, "(deny network*)", metadata=logs)


def custom_trainer_env(work_dir: Path, *, allow_gpu: bool = False, threads: int | None = None) -> dict[str, str]:
    """Minimal environment for a sandboxed no-network custom training or inference script.

    Enforces strict offline HuggingFace/Transformers mode (``HF_HUB_OFFLINE=1``, ``TRANSFORMERS_OFFLINE=1``,
    ``HF_HUB_DISABLE_TELEMETRY=1``), exports safe ``ECOGYM_ACQUIRED_MODELS_DIR``, and NEVER forwards
    host credentials such as ``HF_TOKEN``.
    """

    tmp_dir = work_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(work_dir),
        "TMPDIR": str(tmp_dir),
        "LANG": "en_US.UTF-8",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        **thread_limits(threads),
    }
    acq_dir = _safe_acquired_models_dir(must_exist=False)
    if acq_dir is not None:
        env["ECOGYM_ACQUIRED_MODELS_DIR"] = str(acq_dir)
    if sys.platform == "darwin":
        env["MTL_SHADER_CACHE_DISABLE"] = "1"
    elif sys.platform.startswith("linux"):
        identity = _sandbox_identity() if isinstance(active_backend(), UserIsolationBackend) else None
        gpu_ok = allow_gpu and (
            nvidia_devices_accessible(identity[1], identity[2]) if identity is not None
            else nvidia_devices_accessible()
        )
        env.update(_linux_gpu_env_vars(gpu_ok))
    return env


def confine(profile: str, profile_path: Path, argv: list[str]) -> list[str]:
    """Write a Seatbelt profile and return the confined command line (macOS)."""

    if not _SEATBELT.available():
        raise SandboxUnavailable("Seatbelt confinement needs macOS sandbox-exec")
    profile_path.write_text(profile, encoding="utf-8")
    return ["sandbox-exec", "-f", str(profile_path), *argv]


def confine_program(program_dir: Path, runtime: Runtime, profile_path: Path, argv: list[str],
                    logs: Sequence[Path] = ()) -> list[str]:
    """Confine a submitted predictor using the active platform backend (Seatbelt, Bubblewrap, or Linux user
    isolation); ``logs`` is the file its stderr goes to (``program_profile``)."""

    backend = active_backend()
    if backend is None:
        raise SandboxUnavailable(
            "no supported process confinement backend (needs macOS sandbox-exec, Linux bwrap, "
            "or Linux root + setpriv + unprivileged ECOGYM_SANDBOX_USER)"
        )
    return backend.confine_program(program_dir, runtime, profile_path, argv, logs)


def confine_agent(episode_dir: Path, ports: list[int], runtime: Runtime, profile_path: Path,
                  argv: list[str], logs: Sequence[Path] = ()) -> list[str]:
    """Confine an agent session using the active platform backend (Seatbelt, Bubblewrap, or Linux user
    isolation); ``logs`` are the files its stdout and stderr go to (``agent_profile``)."""

    backend = active_backend()
    if backend is None:
        raise SandboxUnavailable(
            "no supported process confinement backend (needs macOS sandbox-exec, Linux bwrap, "
            "or Linux root + setpriv + unprivileged ECOGYM_SANDBOX_USER)"
        )
    return backend.confine_agent(episode_dir, ports, runtime, profile_path, argv, logs)


def confine_custom_trainer(work_dir: Path, runtime: Runtime, profile: Path, argv: list[str], *,
                           logs: Sequence[Path] = (), allow_gpu: bool = True) -> list[str]:
    """Confine a no-network custom model training script under the active platform backend.

    Grants read-only access to ``runtime.model_python_roots`` (and ``runtime.python_roots``), write access only
    to ``work_dir``, and no network access. On macOS, sets ``MTL_SHADER_CACHE_DISABLE=1`` so Metal shader cache
    writes outside ``work_dir`` do not fail under Seatbelt; on Linux, verifies ``/dev/nvidia*`` device permissions
    and hides inaccessible GPU devices cleanly so scripts fall back to CPU instead of crashing.
    """

    backend = active_backend()
    if backend is None:
        raise SandboxUnavailable(
            "no supported process confinement backend (needs macOS sandbox-exec, Linux bwrap, "
            "or Linux root + setpriv + unprivileged ECOGYM_SANDBOX_USER)"
        )
    confine_fn = getattr(backend, "confine_custom_trainer", None)
    if callable(confine_fn):
        try:
            return confine_fn(work_dir, runtime, profile, argv, logs, allow_gpu=allow_gpu)
        except TypeError:
            return confine_fn(work_dir, runtime, profile, argv, logs)
    wrapped = _env_prefix(("MTL_SHADER_CACHE_DISABLE=1",), argv) if sys.platform == "darwin" else list(argv)
    return backend.confine_program(work_dir, runtime, profile, wrapped, logs)


def confine_model_inference(
    work_dir: Path,
    artifact_dir: Path | None,
    runtime: Runtime,
    profile_path: Path,
    argv: list[str],
    *,
    logs: Sequence[Path] = (),
    allow_gpu: bool = True,
) -> list[str]:
    """Confine a no-network custom model inference or single-task causal training process.

    Grants read-only access to ``runtime.model_python_roots`` (and ``runtime.python_roots``) and optional
    ``artifact_dir``, write access ONLY to ``work_dir``, and zero access to protected roots or network.
    """

    backend = active_backend()
    if backend is None:
        raise SandboxUnavailable(
            "no supported process confinement backend (needs macOS sandbox-exec, Linux bwrap, "
            "or Linux root + setpriv + unprivileged ECOGYM_SANDBOX_USER)"
        )
    confine_fn = getattr(backend, "confine_model_inference", None)
    if callable(confine_fn):
        return confine_fn(work_dir, artifact_dir, runtime, profile_path, argv, logs, allow_gpu=allow_gpu)
    raise SandboxUnavailable(f"sandbox backend {getattr(backend, 'name', backend)!r} does not support model inference")


__all__ = [
    "DEFAULT_SANDBOX_USER",
    "DEFAULT_SERVE_LOG",
    "BubblewrapBackend",
    "Runtime",
    "SandboxBackend",
    "SandboxUnavailable",
    "SeatbeltBackend",
    "UserIsolationBackend",
    "acquired_models_dir",
    "active_backend",
    "agent_profile",
    "available",
    "check_workers",
    "confine",
    "confine_agent",
    "confine_custom_trainer",
    "confine_model_inference",
    "confine_program",
    "custom_trainer_env",
    "custom_trainer_profile",
    "discover_runtime",
    "ecogym_home",
    "model_inference_profile",
    "nvidia_devices_accessible",
    "nvidia_devices_diagnostic",
    "prepare_workspace_fd",
    "prepare_workspace_tree",
    "program_profile",
    "protected_roots",
    "runtime_python",
    "scratch_root",
    "thread_limits",
    "verify_isolation",
]
