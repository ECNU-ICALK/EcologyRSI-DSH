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
from . import policy_contract as _policy_contract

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
    ("ibm-granite/granite-timeseries-ttm-r2", "tsfm_public", "granite-tsfm>=0.3"),
    ("ibm-granite/granite-timeseries-ttm", "tsfm_public", "granite-tsfm>=0.3"),
    ("ibm-granite/granite-timeseries", "tsfm_public", "granite-tsfm>=0.3"),
    ("ibm/ttm", "tsfm_public", "granite-tsfm>=0.3"),
    ("google/timesfm", "timesfm", "timesfm[torch]"),
    ("amazon/chronos", "chronos", "chronos-forecasting"),
    ("autogluon/chronos", "chronos", "chronos-forecasting"),
    ("nx-ai/tirex", "tirex2", "tirex-2"),
    ("jingang/tabicl", "tabicl", "tabicl"),
    ("prior-labs/tabpfn", "tabpfn", "tabpfn"),
    ("salesforce/moirai", "uni2ts", "uni2ts"),
    ("autonlab/moment", "momentfm", "momentfm"),
)

EXECUTION_BRIDGE_KINDS: tuple[str, ...] = (
    "builtin_pretrained",
    "builtin_tabular",
    "builtin_sequence",
    "sandbox_worker_callable",
    "unbridged_model_python",
)

# Canonical PyPI package -> execution contract metadata.
_PACKAGE_EXECUTION_CONTRACTS: dict[str, dict[str, Any]] = {
    "chronos-forecasting": {
        "bridge_kind": "builtin_pretrained",
        "family": "tsfm_foundation",
        "model_ids": (
            "chronos2_cov",
            "chronos2_univar",
            "chronos3_cov",
            "chronos3_univar",
            "chronos_bolt",
            "chronos_bolt_base",
            "chronos_bolt_mini",
            "chronos_bolt_tiny",
        ),
        "import_module": "chronos",
        "ecogym_models_api": "ecogym_models.forecast_tsfm(model_id, ...)",
        "predictor_invocable": True,
        "sandbox_worker_invocable": True,
    },
    "timesfm": {
        "bridge_kind": "builtin_pretrained",
        "family": "tsfm_foundation",
        "model_ids": ("timesfm25",),
        "import_module": "timesfm",
        "ecogym_models_api": "ecogym_models.forecast_tsfm('timesfm25', ...)",
        "predictor_invocable": True,
        "sandbox_worker_invocable": True,
    },
    "tirex-2": {
        "bridge_kind": "builtin_pretrained",
        "family": "tsfm_foundation",
        "model_ids": ("tirex2",),
        "import_module": "tirex2",
        "ecogym_models_api": "ecogym_models.forecast_tsfm('tirex2', ...)",
        "predictor_invocable": True,
        "sandbox_worker_invocable": True,
    },
    "tabicl": {
        "bridge_kind": "builtin_pretrained",
        "family": "tabfm_foundation",
        "model_ids": ("tabicl_v2",),
        "import_module": "tabicl",
        "ecogym_models_api": "ecogym_models.fit_tabular('tabicl_v2', ...)",
        "predictor_invocable": True,
        "sandbox_worker_invocable": True,
    },
    "tabpfn": {
        "bridge_kind": "builtin_pretrained",
        "family": "tabfm_foundation",
        "model_ids": ("tabpfn_v2", "tabpfn_25"),
        "import_module": "tabpfn",
        "ecogym_models_api": "ecogym_models.fit_tabular('tabpfn_v2', ...)",
        "predictor_invocable": True,
        "sandbox_worker_invocable": True,
    },
    "lightgbm": {
        "bridge_kind": "builtin_tabular",
        "family": "gbdt",
        "model_ids": ("lightgbm",),
        "import_module": "lightgbm",
        "ecogym_models_api": "ecogym_models.fit_tabular('lightgbm', ...)",
        "predictor_invocable": True,
        "sandbox_worker_invocable": True,
    },
    "xgboost": {
        "bridge_kind": "builtin_tabular",
        "family": "gbdt",
        "model_ids": ("xgboost",),
        "import_module": "xgboost",
        "ecogym_models_api": "ecogym_models.fit_tabular('xgboost', ...)",
        "predictor_invocable": True,
        "sandbox_worker_invocable": True,
    },
    "catboost": {
        "bridge_kind": "builtin_tabular",
        "family": "gbdt",
        "model_ids": ("catboost",),
        "import_module": "catboost",
        "ecogym_models_api": "ecogym_models.fit_tabular('catboost', ...)",
        "predictor_invocable": True,
        "sandbox_worker_invocable": True,
    },
    "pytabkit": {
        "bridge_kind": "builtin_tabular",
        "family": "deep_tabular",
        "model_ids": ("tabm", "realmlp"),
        "import_module": "pytabkit",
        "ecogym_models_api": "ecogym_models.fit_tabular('tabm'|'realmlp', ...)",
        "predictor_invocable": True,
        "sandbox_worker_invocable": True,
    },
    "torch": {
        "bridge_kind": "builtin_sequence",
        "family": "deep_ts",
        "model_ids": (
            "dlinear_revin",
            "patchtst_revin",
            "itransformer_revin",
            "timexer_revin",
            "mirnn_masked",
            "nsm_ude_pulse",
        ),
        "import_module": "torch",
        "ecogym_models_api": "ecogym_models.predict_artifact(digest, ...)",
        "predictor_invocable": True,
        "sandbox_worker_invocable": True,
    },
    "torchdiffeq": {
        "bridge_kind": "builtin_sequence",
        "family": "sciml_neural",
        "model_ids": ("nsm_ude_pulse",),
        "import_module": "torchdiffeq",
        "ecogym_models_api": "ecogym_models.predict_artifact(digest, ...)",
        "predictor_invocable": True,
        "sandbox_worker_invocable": True,
    },
}

_CATALOG_SANDBOX_SYNCED = [False]
_SANDBOX_WORKER_PACKAGES: dict[str, dict[str, Any]] = {
    "granite-tsfm": {"family": "tsfm_foundation", "import_module": "tsfm_public"},
    "uni2ts": {"family": "tsfm_foundation", "import_module": "uni2ts"},
    "momentfm": {"family": "tsfm_foundation", "import_module": "momentfm"},
    "einops": {"family": "custom_model", "import_module": "einops"},
    "huggingface-hub": {"family": "custom_model", "import_module": "huggingface_hub"},
    "safetensors": {"family": "custom_model", "import_module": "safetensors"},
    "onnx": {"family": "custom_model", "import_module": "onnx"},
    "onnxruntime": {"family": "custom_model", "import_module": "onnxruntime"},
    "transformers": {"family": "custom_model", "import_module": "transformers"},
    "accelerate": {"family": "custom_model", "import_module": "accelerate"},
    "peft": {"family": "custom_model", "import_module": "peft"},
    "pytorch-lightning": {"family": "custom_model", "import_module": "pytorch_lightning"},
    "lightning": {"family": "custom_model", "import_module": "lightning"},
    "scipy": {"family": "custom_model", "import_module": "scipy"},
    "scikit-learn": {"family": "custom_model", "import_module": "sklearn"},
    "pandas": {"family": "custom_model", "import_module": "pandas"},
    "numpy": {"family": "custom_model", "import_module": "numpy"},
}

# Canonical HuggingFace repo rules & companion probe script sourced from policy_contract SSoT.
_WEIGHT_EXECUTION_CONTRACTS = _policy_contract.WEIGHT_EXECUTION_CONTRACTS

_MODEL_WEIGHT_EXTS: frozenset[str] = frozenset({
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".msgpack",
    ".h5",
    ".gguf",
    ".ot",
    ".npz",
    ".joblib",
    ".pkl",
})

_COMPANION_IMPORT_PROBE_SCRIPT = _policy_contract.COMPANION_IMPORT_PROBE_SCRIPT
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


def canonical_model_key(repo_id: str, resolved_revision: str | None = None) -> str:
    """Return canonical HuggingFace cache/registry key ``repo_id@resolved_revision`` (or ``repo_id``)."""

    clean_repo = validate_repo_id(repo_id)
    clean_rev = validate_revision(resolved_revision)
    return f"{clean_repo}@{clean_rev}" if clean_rev is not None else clean_repo


def _pattern_signature(entry: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    allow = tuple(str(p) for p in (entry.get("allow_patterns") or ()))
    ignore = tuple(str(p) for p in (entry.get("ignore_patterns") or ()))
    return allow, ignore


def _path_is_within_root(path_val: Path | str | None, root: Path) -> bool:
    """Return True when ``path_val`` resolves strictly within ``root``."""

    if not path_val:
        return False
    try:
        resolved_root = root.expanduser().resolve()
        resolved_lp = Path(path_val).expanduser().resolve()
        return bool(resolved_lp.is_relative_to(resolved_root))
    except (OSError, RuntimeError, ValueError):
        return False


def _entry_resolved_revision(entry: Mapping[str, Any]) -> str:
    resolved = str(entry.get("resolved_revision") or "").strip()
    if resolved:
        return resolved
    rev = str(entry.get("revision") or "").strip()
    return "" if rev.lower() in ("", "main", "master", "default") else rev


def _entry_revision_aliases(entry: Mapping[str, Any]) -> list[str]:
    aliases: list[str] = []
    seen: set[str] = set()
    raw_candidates: list[Any] = [
        *(entry.get("revision_aliases") or ()),
        entry.get("requested_revision"),
        entry.get("revision"),
        entry.get("resolved_revision"),
    ]
    for item in raw_candidates:
        s = str(item or "").strip()
        if s and s not in seen:
            seen.add(s)
            aliases.append(s)
    return aliases


def _sandbox_worker_packages() -> dict[str, dict[str, Any]]:
    if not _CATALOG_SANDBOX_SYNCED[0]:
        with contextlib.suppress(Exception):
            from .catalog import sandbox_worker_packages_from_catalog

            _SANDBOX_WORKER_PACKAGES.update(sandbox_worker_packages_from_catalog())
            _CATALOG_SANDBOX_SYNCED[0] = True
    return _SANDBOX_WORKER_PACKAGES


def classify_package_execution_contract(
    package_spec: str,
    *,
    sandbox_py_intended: bool = False,
) -> dict[str, Any]:
    """Classify a PyPI package spec into its verified Mode B runtime execution contract.

    Explicitly reports whether ``template/predictor.py`` (core Python sandbox) can invoke the
    package through ``ecogym_models`` and via which exact API/family, vs requiring a custom
    ``sandbox_py`` trainer + ``model_def.py`` artifact.
    """

    clean_spec = validate_package_spec(package_spec)
    norm_name = _extract_pkg_name(clean_spec)
    builtin = _PACKAGE_EXECUTION_CONTRACTS.get(norm_name)
    if builtin is not None:
        return {
            "package": norm_name,
            "spec": clean_spec,
            "bridge_kind": str(builtin["bridge_kind"]),
            "family": str(builtin["family"]),
            "model_ids": list(builtin["model_ids"]),
            "import_module": str(builtin["import_module"]),
            "ecogym_models_api": str(builtin["ecogym_models_api"]),
            "predictor_invocable": bool(builtin["predictor_invocable"]),
            "sandbox_worker_invocable": bool(builtin["sandbox_worker_invocable"]),
            "requires_sandbox_py_wrapper": False,
            "sandbox_py_declared": bool(sandbox_py_intended),
            "warning": None,
        }

    worker_meta = _sandbox_worker_packages().get(norm_name)
    if worker_meta is not None:
        return {
            "package": norm_name,
            "spec": clean_spec,
            "bridge_kind": "sandbox_worker_callable",
            "family": str(worker_meta["family"]),
            "model_ids": [],
            "import_module": str(worker_meta["import_module"]),
            "ecogym_models_api": (
                "train_standalone_model(custom_script, inference_track='sandbox_py') -> "
                "ecogym_models.predict_artifact(digest, ...)"
            ),
            "predictor_invocable": False,
            "sandbox_worker_invocable": True,
            "requires_sandbox_py_wrapper": True,
            "sandbox_py_declared": bool(sandbox_py_intended),
            "warning": (
                f"Package {norm_name!r} installs into isolated model-python only: template/predictor.py "
                "cannot import it directly. Invoke it via a custom sandbox_py trainer + model_def.py "
                "artifact and call ecogym_models.predict_artifact(digest, ...)."
            ),
        }

    return {
        "package": norm_name,
        "spec": clean_spec,
        "bridge_kind": "unbridged_model_python",
        "family": "unbridged",
        "model_ids": [],
        "import_module": norm_name.replace("-", "_"),
        "ecogym_models_api": None,
        "predictor_invocable": False,
        "sandbox_worker_invocable": True,
        "requires_sandbox_py_wrapper": True,
        "sandbox_py_declared": bool(sandbox_py_intended),
        "warning": (
            f"Unbridged package {norm_name!r}: installs into isolated model-python with NO built-in "
            "ecogym_models bridge and is unreachable from template/predictor.py. Only install if you "
            "will explicitly invoke it inside a sandbox_py custom trainer + model_def.py artifact."
        ),
    }


def _reconcile_tabpfn_weight_contract(clean_repo: str, base: Mapping[str, Any]) -> dict[str, Any] | None:
    """Reconcile Prior-Labs/TabPFN* regressor repos with the built-in ``tabpfn`` bridge contract."""

    low = clean_repo.lower()
    if not low.startswith("prior-labs/tabpfn"):
        return None
    if any(tok in low for tok in ("-clf", "_clf", "classifier")):
        return {
            **base,
            "repo_id": clean_repo,
            "bridge_kind": "sandbox_worker_callable",
            "family": "tabfm_foundation",
            "ecogym_models_api": (
                "train_standalone_model(custom_script, inference_track='sandbox_py') -> "
                "ecogym_models.predict_artifact(digest, ...)"
            ),
            "predictor_invocable": False,
            "sandbox_worker_invocable": True,
            "requires_sandbox_py_wrapper": True,
            "companion_module": "tabpfn",
            "companion_package": "tabpfn",
            "loader_kind": "tabpfn",
            "warning": None,
        }
    is_25 = any(tok in low for tok in ("2_5", "2.5", "2-5"))
    model_id = "tabpfn_25" if is_25 else "tabpfn_v2"
    return {
        **base,
        "repo_id": clean_repo,
        "bridge_kind": "builtin_pretrained",
        "family": "tabfm_foundation",
        "model_ids": [model_id],
        "primary_model_id": model_id,
        "ecogym_models_api": f"ecogym_models.fit_tabular('{model_id}', ...)",
        "predictor_invocable": True,
        "sandbox_worker_invocable": True,
        "requires_sandbox_py_wrapper": False,
        "supports_known_future_covariates": True,
        "supports_past_covariates": True,
        "cuda_only": False,
        "min_cuda_sm": None,
        "companion_module": "tabpfn",
        "companion_package": "tabpfn",
        "min_companion_version": None,
        "min_companion_spec": None,
        "loader_kind": "tabpfn",
        "warning": None,
    }


def classify_weight_execution_contract(repo_id: str) -> dict[str, Any]:
    """Classify a HuggingFace ``owner/repo`` into its verified Mode B execution contract."""

    clean_repo = validate_repo_id(repo_id)
    base = _policy_contract.classify_weight_contract(clean_repo)
    if base["bridge_kind"] != "unbridged_model_python":
        return base

    tabpfn_contract = _reconcile_tabpfn_weight_contract(clean_repo, base)
    if tabpfn_contract is not None:
        return tabpfn_contract

    companion = _companion_framework_for_repo(clean_repo)
    if companion is not None:
        mod_name, pip_hint = companion
        pkg_meta = _PACKAGE_EXECUTION_CONTRACTS.get(_normalize_pkg_name(pip_hint.split("[", 1)[0]))
        family = str(pkg_meta["family"]) if pkg_meta is not None else "tsfm_foundation"
        return {
            **base,
            "bridge_kind": "sandbox_worker_callable",
            "family": family,
            "ecogym_models_api": (
                "train_standalone_model(custom_script, inference_track='sandbox_py') -> "
                "ecogym_models.predict_artifact(digest, ...)"
            ),
            "sandbox_worker_invocable": True,
            "companion_module": mod_name,
            "companion_package": pip_hint,
            "loader_kind": mod_name,
            "warning": None,
        }
    return base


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
            "failed_packages": {},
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
        failed_packages = data.get("failed_packages") if isinstance(data.get("failed_packages"), dict) else {}
        return {
            "schema": str(data.get("schema") or ACQUIRED_REGISTRY_SCHEMA),
            "updated_at": str(data.get("updated_at") or ""),
            "packages": copy.deepcopy(packages),
            "models": copy.deepcopy(models),
            "failed_packages": copy.deepcopy(failed_packages),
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
            "failed_packages": dict(state.get("failed_packages") or {}),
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

    def _reconcile_models_map(self, models: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """Canonically deduplicate split registry entries sharing ``(repo_id, resolved_revision, patterns)`` or path."""

        acq_root = self.root.expanduser()
        has_root = acq_root.is_dir() and not acq_root.is_symlink()
        groups: dict[tuple[Any, ...], list[tuple[str, dict[str, Any], bool, bool]]] = {}
        passthrough: dict[str, dict[str, Any]] = {}

        for raw_key in sorted(models):
            raw_entry = models.get(raw_key)
            if not isinstance(raw_entry, dict):
                continue
            entry = copy.deepcopy(raw_entry)
            raw_repo = str(entry.get("repo_id") or "").strip()
            if not raw_repo:
                passthrough[str(raw_key)] = entry
                continue
            try:
                clean_repo = validate_repo_id(raw_repo)
            except ValueError:
                passthrough[str(raw_key)] = entry
                continue
            entry["repo_id"] = clean_repo
            resolved_rev = _entry_resolved_revision(entry)
            if resolved_rev and not entry.get("resolved_revision"):
                entry["resolved_revision"] = resolved_rev
            entry["canonical_key"] = canonical_model_key(clean_repo, resolved_rev or None)
            aliases = _entry_revision_aliases(entry)
            if aliases:
                entry["revision_aliases"] = aliases
            verified_dir = _resolve_verified_model_dir(acq_root, entry) if has_root else None
            is_verified = verified_dir is not None
            dir_exists = is_verified or self._entry_dir_exists(entry)
            pat_sig = _pattern_signature(entry)
            if resolved_rev:
                group_key: tuple[Any, ...] = ("rev", clean_repo.lower(), resolved_rev, pat_sig)
            elif verified_dir is not None:
                group_key = ("dir", clean_repo.lower(), str(verified_dir), pat_sig)
            else:
                group_key = ("key", clean_repo.lower(), str(raw_key).lower(), pat_sig)
            groups.setdefault(group_key, []).append((str(raw_key), entry, is_verified, dir_exists))

        reconciled: dict[str, dict[str, Any]] = dict(passthrough)

        def _rank(item: tuple[str, dict[str, Any], bool, bool]) -> tuple[int, int, int, int, str]:
            k_str, ent, is_ver, exists = item
            is_unpinned_key = 1 if ("@" not in k_str and k_str.lower() == ent["repo_id"].lower()) else 0
            has_resolved = 1 if bool(_entry_resolved_revision(ent)) else 0
            dl_ts = str(ent.get("downloaded_at") or "")
            return (1 if is_ver else 0, 1 if exists else 0, is_unpinned_key, has_resolved, dl_ts)

        def _group_priority(
            g_pair: tuple[tuple[Any, ...], list[tuple[str, dict[str, Any], bool, bool]]],
        ) -> tuple[Any, ...]:
            g_key, g_items = g_pair
            best = max(g_items, key=_rank)
            # Full unfiltered snapshots (empty allow/ignore patterns) get priority for the bare repo_id key.
            is_unfiltered = 1 if g_key[-1] == ((), ()) else 0
            return (is_unfiltered, _rank(best))

        for g_key, items in sorted(groups.items(), key=_group_priority, reverse=True):
            winner_key, winner, _w_ver, _w_ex = max(items, key=_rank)
            merged = copy.deepcopy(winner)
            all_aliases: list[str] = []
            seen_aliases: set[str] = set()
            has_unpinned_alias = False
            for k_str, ent, _iv, _ex in items:
                if "@" not in k_str and k_str.lower() == merged["repo_id"].lower():
                    has_unpinned_alias = True
                if "requested_revision" in ent and not str(ent.get("requested_revision") or "").strip():
                    has_unpinned_alias = True
                for al in _entry_revision_aliases(ent):
                    if al not in seen_aliases:
                        seen_aliases.add(al)
                        all_aliases.append(al)
                if not merged.get("reason") and ent.get("reason"):
                    merged["reason"] = str(ent["reason"])
                if not merged.get("execution_contract") and isinstance(ent.get("execution_contract"), Mapping):
                    merged["execution_contract"] = copy.deepcopy(dict(ent["execution_contract"]))
                if not merged.get("capability_probe") and isinstance(ent.get("capability_probe"), Mapping):
                    merged["capability_probe"] = copy.deepcopy(dict(ent["capability_probe"]))
            if all_aliases:
                merged["revision_aliases"] = all_aliases
            if isinstance(merged.get("sandbox_accessible"), bool):
                eff_sandbox_accessible = bool(merged["sandbox_accessible"])
                if not eff_sandbox_accessible and _w_ver:
                    eff_sandbox_accessible = True
                    merged["sandbox_accessible"] = True
                    merged["storage_scope"] = "acquired_models_dir"
            else:
                eff_sandbox_accessible = bool(
                    _w_ver or _path_is_within_root(merged.get("local_path"), acq_root)
                )
                merged["sandbox_accessible"] = eff_sandbox_accessible
            if not str(merged.get("storage_scope") or "").strip():
                merged["storage_scope"] = (
                    "acquired_models_dir" if eff_sandbox_accessible else "host_hf_cache_only"
                )
            # Keep unpinned repo_id key when an unpinned acquisition exists, while NEVER silently
            # overwriting another distinct (repo_id, resolved_revision, pat_sig) group that already claimed it.
            candidate_key = merged["repo_id"] if has_unpinned_alias else winner_key
            if candidate_key in reconciled:
                alt_keys = [winner_key, str(merged.get("canonical_key") or "")]
                pat_hash = hashlib.sha256(repr(g_key[-1]).encode("utf-8")).hexdigest()[:8]
                resolved_tag = _entry_resolved_revision(merged) or "unpinned"
                alt_keys.append(f"{merged['repo_id']}@{resolved_tag[:16]}#{pat_hash}")
                final_key = next((ak for ak in alt_keys if ak and ak not in reconciled), alt_keys[-1])
                if final_key in reconciled:
                    seq_i = 2
                    while f"{final_key}_{seq_i}" in reconciled:
                        seq_i += 1
                    final_key = f"{final_key}_{seq_i}"
            else:
                final_key = candidate_key
                if has_unpinned_alias:
                    merged["requested_revision"] = ""
            # Heal stale persisted contracts/probes (e.g. V40 Prior-Labs/TabPFN-v2-reg recorded as
            # sandbox_worker_callable) when current contract upgrades the repo to builtin_pretrained.
            repo_raw = str(merged.get("repo_id") or "").strip()
            if repo_raw:
                with contextlib.suppress(ValueError):
                    fresh_contract = classify_weight_execution_contract(repo_raw)
                    if fresh_contract.get("bridge_kind") == "builtin_pretrained":
                        old_ec = merged.get("execution_contract")
                        if not isinstance(old_ec, Mapping) or old_ec.get("bridge_kind") != "builtin_pretrained":
                            merged["execution_contract"] = fresh_contract
                        old_cp = merged.get("capability_probe")
                        if isinstance(old_cp, Mapping) and old_cp.get("bridge_kind") != "builtin_pretrained":
                            saved_probe = {
                                "importable": old_cp.get("companion_importable"),
                                "version": old_cp.get("companion_version"),
                                "error": old_cp.get("companion_error"),
                                "loader_matched": old_cp.get("loader_matched"),
                                "loader_symbol": old_cp.get("loader_symbol"),
                                "xreg_available": old_cp.get("xreg_available"),
                                "device": old_cp.get("device") or "cpu",
                                "cuda_available": bool(old_cp.get("cuda_available", False)),
                                "cuda_sm": old_cp.get("cuda_sm"),
                            }
                            refreshed_cp = _policy_contract.evaluate_weight_capability(
                                fresh_contract,
                                saved_probe if saved_probe["importable"] is not None else None,
                                has_weight_files=bool(old_cp.get("has_weight_files", True)),
                            )
                            merged["capability_probe"] = {
                                **dict(old_cp),
                                **refreshed_cp,
                            }
            reconciled[final_key] = merged
        return reconciled

    def reconcile_models(self) -> dict[str, dict[str, Any]]:
        """Reconcile and persist canonically deduplicated model entries in ``registry.json``."""

        with _REGISTRY_LOCK:
            state = self._read_locked()
            before = state["models"]
            after = self._reconcile_models_map(before)
            if after != before:
                state["models"] = after
                self._write_locked(state)
        return copy.deepcopy(after)

    def snapshot(self) -> dict[str, Any]:
        with _REGISTRY_LOCK:
            state = self._read_locked()
            models = self._reconcile_models_map(state["models"])
        return {
            "schema": state["schema"],
            "root": str(self.root),
            "updated_at": state["updated_at"],
            "packages": state["packages"],
            "models": models,
        }

    def list_packages(self) -> list[dict[str, Any]]:
        with _REGISTRY_LOCK:
            state = self._read_locked()
        pkgs = state["packages"]
        return [copy.deepcopy(pkgs[k]) for k in sorted(pkgs) if isinstance(pkgs[k], dict)]

    def list_models(self) -> list[dict[str, Any]]:
        with _REGISTRY_LOCK:
            state = self._read_locked()
            models = self._reconcile_models_map(state["models"])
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
        clean_repo_low = clean_repo.lower()
        clean_rev = validate_revision(revision)
        with _REGISTRY_LOCK:
            state = self._read_locked()
            models = self._reconcile_models_map(state["models"])
        candidates: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        if clean_rev is not None:
            exact_key = _model_registry_key(clean_repo, clean_rev)
            exact = models.get(exact_key)
            if isinstance(exact, dict):
                candidates.append(exact)
                seen_keys.add(exact_key)
            canon_target = canonical_model_key(clean_repo, clean_rev).lower()
            for key in sorted(models):
                if key in seen_keys:
                    continue
                entry = models.get(key)
                if not isinstance(entry, dict) or str(entry.get("repo_id") or "").lower() != clean_repo_low:
                    continue
                aliases = _entry_revision_aliases(entry)
                if (
                    entry.get("revision") == clean_rev
                    or entry.get("resolved_revision") == clean_rev
                    or clean_rev in aliases
                    or str(entry.get("canonical_key") or "").lower() == canon_target
                ):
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
            if isinstance(entry, dict) and str(entry.get("repo_id") or "").lower() == clean_repo_low:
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
        execution_contract: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        norm_name = _normalize_pkg_name(str(name).strip())
        if not norm_name:
            raise ValueError("package name must be non-empty")
        entry: dict[str, Any] = {
            "name": norm_name,
            "spec": str(spec or norm_name),
            "version": str(version or ""),
            "reason": str(reason or ""),
            "model_python": str(model_python) if model_python is not None else "",
            "installed_at": installed_at or datetime.now(UTC).isoformat(),
        }
        if isinstance(execution_contract, Mapping):
            entry["execution_contract"] = copy.deepcopy(dict(execution_contract))
        with _REGISTRY_LOCK:
            state = self._read_locked()
            state["packages"][norm_name] = entry
            state["failed_packages"].pop(norm_name, None)
            self._write_locked(state)
        return copy.deepcopy(entry)

    def record_failed_package(
        self,
        name: str,
        *,
        spec: str = "",
        error: str = "",
        protected_torch: str | None = None,
        protected_packages: Mapping[str, str] | None = None,
        source: str = "install",
        abi_conflict: bool = True,
    ) -> dict[str, Any]:
        """Persist a dependency/ABI-incompatible package failure across sessions & generations."""

        norm_name = _normalize_pkg_name(_extract_pkg_name(str(name).strip()))
        if not norm_name:
            raise ValueError("package name must be non-empty")
        entry: dict[str, Any] = {
            "name": norm_name,
            "spec": str(spec or norm_name),
            "error": str(error or "")[:800],
            "protected_torch": str(protected_torch or ""),
            "protected_packages": {
                str(k): str(v) for k, v in (protected_packages or {}).items() if str(k).strip()
            },
            "source": str(source or "install"),
            "abi_conflict": bool(abi_conflict),
            "failed_at": datetime.now(UTC).isoformat(),
        }
        with _REGISTRY_LOCK:
            state = self._read_locked()
            state["failed_packages"][norm_name] = entry
            self._write_locked(state)
        return copy.deepcopy(entry)

    def clear_failed_package(self, name: str) -> bool:
        norm_name = _normalize_pkg_name(_extract_pkg_name(str(name).strip()))
        if not norm_name:
            return False
        with _REGISTRY_LOCK:
            state = self._read_locked()
            if norm_name not in state["failed_packages"]:
                return False
            state["failed_packages"].pop(norm_name, None)
            self._write_locked(state)
        return True

    def list_failed_packages(self) -> dict[str, dict[str, Any]]:
        with _REGISTRY_LOCK:
            state = self._read_locked()
        return copy.deepcopy(state.get("failed_packages") or {})

    def get_failed_package(
        self,
        name: str,
        *,
        protected_torch: str | None = None,
    ) -> dict[str, Any] | None:
        norm_name = _normalize_pkg_name(_extract_pkg_name(str(name).strip()))
        if not norm_name:
            return None
        with _REGISTRY_LOCK:
            state = self._read_locked()
        raw = (state.get("failed_packages") or {}).get(norm_name)
        if not isinstance(raw, dict):
            return None
        rec_torch = str(raw.get("protected_torch") or "").strip()
        cur_torch = str(protected_torch or "").strip()
        if rec_torch and cur_torch and rec_torch != cur_torch:
            return None
        return copy.deepcopy(raw)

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
        execution_contract: Mapping[str, Any] | None = None,
        capability_probe: Mapping[str, Any] | None = None,
        sandbox_accessible: bool | None = None,
        storage_scope: str | None = None,
    ) -> dict[str, Any]:
        clean_repo = validate_repo_id(repo_id)
        clean_rev = validate_revision(revision)
        clean_resolved = validate_revision(resolved_revision) if resolved_revision else None
        eff_resolved = clean_resolved or clean_rev or ""
        reg_key = _model_registry_key(clean_repo, clean_rev)
        canon_key = canonical_model_key(clean_repo, eff_resolved or None)
        size_i = max(0, int(size_bytes))
        resolved_lp = Path(local_path).expanduser().resolve()
        resolved_root = self.root.expanduser().resolve()
        inferred_accessible = _path_is_within_root(resolved_lp, resolved_root)
        eff_sandbox_accessible = (
            inferred_accessible if sandbox_accessible is None else bool(sandbox_accessible)
        )
        eff_storage_scope = (
            str(storage_scope).strip()
            if storage_scope and str(storage_scope).strip()
            else ("acquired_models_dir" if eff_sandbox_accessible else "host_hf_cache_only")
        )
        try:
            rel_path = resolved_lp.relative_to(resolved_root).as_posix()
        except ValueError:
            rel_path = _target_dir_name(clean_repo, clean_rev)
        entry: dict[str, Any] = {
            "repo_id": clean_repo,
            "canonical_key": canon_key,
            "requested_revision": clean_rev or "",
            "revision": clean_rev or clean_resolved or "main",
            "resolved_revision": eff_resolved,
            "local_path": str(resolved_lp),
            "rel_path": rel_path,
            "sandbox_accessible": eff_sandbox_accessible,
            "storage_scope": eff_storage_scope,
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
        if isinstance(execution_contract, Mapping):
            entry["execution_contract"] = copy.deepcopy(dict(execution_contract))
        if isinstance(capability_probe, Mapping):
            entry["capability_probe"] = copy.deepcopy(dict(capability_probe))
        aliases = _entry_revision_aliases(entry)
        if aliases:
            entry["revision_aliases"] = aliases

        new_pat_sig = _pattern_signature(entry)
        with _REGISTRY_LOCK:
            state = self._read_locked()
            models = self._reconcile_models_map(state["models"])
            merged_aliases: list[str] = list(aliases)
            seen_al: set[str] = set(merged_aliases)
            target_key = reg_key
            has_unpinned = clean_rev is None
            keys_to_drop: list[str] = []
            for k_old, old_ent in list(models.items()):
                if not isinstance(old_ent, dict):
                    continue
                if str(old_ent.get("repo_id") or "").lower() != clean_repo.lower():
                    continue
                if _pattern_signature(old_ent) != new_pat_sig:
                    continue
                old_resolved = _entry_resolved_revision(old_ent)
                same_rev = bool(eff_resolved and old_resolved and old_resolved == eff_resolved)
                same_path = False
                old_lp_s = str(old_ent.get("local_path") or "").strip()
                if old_lp_s:
                    with contextlib.suppress(OSError, RuntimeError):
                        same_path = Path(old_lp_s).expanduser().resolve() == resolved_lp
                if not (same_rev or same_path or k_old == reg_key):
                    continue
                if "@" not in k_old and k_old.lower() == clean_repo.lower():
                    has_unpinned = True
                if "requested_revision" in old_ent and not str(old_ent.get("requested_revision") or "").strip():
                    has_unpinned = True
                for al in _entry_revision_aliases(old_ent):
                    if al not in seen_al:
                        seen_al.add(al)
                        merged_aliases.append(al)
                if not entry.get("execution_contract") and isinstance(old_ent.get("execution_contract"), Mapping):
                    entry["execution_contract"] = copy.deepcopy(dict(old_ent["execution_contract"]))
                if not entry.get("capability_probe") and isinstance(old_ent.get("capability_probe"), Mapping):
                    entry["capability_probe"] = copy.deepcopy(dict(old_ent["capability_probe"]))
                keys_to_drop.append(k_old)
            for k_drop in keys_to_drop:
                models.pop(k_drop, None)
            if has_unpinned:
                target_key = clean_repo
                entry["requested_revision"] = ""
            if merged_aliases:
                entry["revision_aliases"] = merged_aliases
            models[target_key] = entry
            state["models"] = models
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


def _summarize_package_contracts(
    contracts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize execution bridge status across a batch of installed packages."""

    items = list(contracts.values())
    bridge_kinds = sorted({str(c.get("bridge_kind") or "unbridged_model_python") for c in items})
    predictor_invocable_pkgs = [str(c["package"]) for c in items if bool(c.get("predictor_invocable"))]
    sandbox_only_pkgs = [
        str(c["package"])
        for c in items
        if not bool(c.get("predictor_invocable")) and str(c.get("bridge_kind")) == "sandbox_worker_callable"
    ]
    unbridged_pkgs = [
        str(c["package"]) for c in items if str(c.get("bridge_kind")) == "unbridged_model_python"
    ]
    model_ids: list[str] = []
    apis: list[str] = []
    for c in items:
        for mid in c.get("model_ids") or ():
            sm = str(mid)
            if sm and sm not in model_ids:
                model_ids.append(sm)
        api = str(c.get("ecogym_models_api") or "").strip()
        if api and api not in apis:
            apis.append(api)
    primary_kind = bridge_kinds[0] if len(bridge_kinds) == 1 else (
        "unbridged_model_python" if unbridged_pkgs else (bridge_kinds[0] if bridge_kinds else "unbridged_model_python")
    )
    warnings_list = [str(c["warning"]) for c in items if c.get("warning")]
    return {
        "bridge_kind": primary_kind,
        "bridge_kinds": bridge_kinds,
        "predictor_invocable": bool(predictor_invocable_pkgs) and not unbridged_pkgs and not sandbox_only_pkgs,
        "predictor_invocable_packages": predictor_invocable_pkgs,
        "sandbox_worker_only_packages": sandbox_only_pkgs,
        "unbridged_packages": unbridged_pkgs,
        "model_ids": model_ids,
        "ecogym_models_apis": apis,
        "packages": {k: copy.deepcopy(dict(v)) for k, v in contracts.items()},
        "bridge_warning": " ".join(warnings_list) if warnings_list else None,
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
    allow_unbridged: bool | None = None,
    sandbox_py_intended: bool = False,
) -> dict[str, Any]:
    """Install Agent-chosen PyPI packages into ``model_python`` on the HOST with strict PEP 508 validation.

    Serialized process-wide via ``_INSTALL_LOCK``. When ``protect_torch=True``, probes and pins
    all already-installed core runtime packages (``torch``, ``numpy``, ``scipy``, ``scikit-learn``,
    ``onnxruntime``, ``safetensors``) in a temporary constraints file so transitive deps never
    silently break CUDA wheels or binary ABI mid-run. Recycles warm broker workers on success.

    Classifies every package with a verified Mode B execution contract (``bridge_kind``,
    ``predictor_invocable``, ``ecogym_models_api``). When ``allow_unbridged=False`` and
    ``sandbox_py_intended=False``, rejects ``unbridged_model_python`` packages before running pip;
    otherwise warn-gates them with an explicit ``bridge_warning``.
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
    reason_mentions_sandbox_py = any(
        tok in clean_reason.lower() for tok in ("sandbox_py", "model_def.py", "custom_trainer", "custom trainer")
    )
    eff_sandbox_py = bool(sandbox_py_intended or reason_mentions_sandbox_py)
    pkg_contracts: dict[str, dict[str, Any]] = {}
    for spec_s in validated_specs:
        contract_i = classify_package_execution_contract(spec_s, sandbox_py_intended=eff_sandbox_py)
        pkg_contracts[contract_i["package"]] = contract_i
    contract_summary = _summarize_package_contracts(pkg_contracts)
    unbridged_names = list(contract_summary["unbridged_packages"])

    if allow_unbridged is False and unbridged_names and not eff_sandbox_py:
        return {
            "ok": False,
            "packages": validated_specs,
            "installed_versions": {},
            "protected_torch": None,
            "protected_packages": {},
            "execution_contract": contract_summary,
            "package_contracts": pkg_contracts,
            "unbridged_packages": unbridged_names,
            "rejected_unbridged": unbridged_names,
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "reason": clean_reason,
            "error": (
                f"Rejected unbridged model-python package(s) {', '.join(unbridged_names)}: "
                "template/predictor.py runs in isolated core Python and cannot import arbitrary "
                "model-python packages without an ecogym_models bridge. Pass sandbox_py_intended=True "
                "(or declare sandbox_py/model_def.py usage) only if building a custom sandbox_py trainer."
            ),
        }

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
                "execution_contract": contract_summary,
                "package_contracts": pkg_contracts,
                "unbridged_packages": unbridged_names,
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
            "execution_contract": contract_summary,
            "package_contracts": pkg_contracts,
            "unbridged_packages": unbridged_names,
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
            "execution_contract": contract_summary,
            "package_contracts": pkg_contracts,
            "unbridged_packages": unbridged_names,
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
                "execution_contract": contract_summary,
                "package_contracts": pkg_contracts,
                "unbridged_packages": unbridged_names,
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
                "execution_contract": contract_summary,
                "package_contracts": pkg_contracts,
                "unbridged_packages": unbridged_names,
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
                "execution_contract": contract_summary,
                "package_contracts": pkg_contracts,
                "unbridged_packages": unbridged_names,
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
                            with contextlib.suppress(Exception):
                                AcquiredResourceRegistry(root=root).remove_package(pkg_name_i)
                            with contextlib.suppress(Exception):
                                from .catalog import invalidate_capability_cache

                                invalidate_capability_cache()
                            with contextlib.suppress(Exception):
                                from .broker import recycle_global_broker_workers

                                recycle_global_broker_workers()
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
                    succ_contracts = {
                        n: pkg_contracts[n] for n in succeeded_names if n in pkg_contracts
                    }
                    succ_summary = _summarize_package_contracts(succ_contracts)
                    for spec_str, pkg_name in zip(succeeded_specs, succeeded_names, strict=True):
                        reg.record_package(
                            pkg_name,
                            spec=spec_str,
                            version=str(installed_versions_fb.get(pkg_name) or ""),
                            reason=clean_reason,
                            model_python=py_path,
                            execution_contract=pkg_contracts.get(pkg_name),
                        )
                    for fail_spec, fail_err in failed_packages.items():
                        if _is_abi_or_solver_conflict_error(fail_err):
                            with contextlib.suppress(Exception):
                                reg.record_failed_package(
                                    fail_spec,
                                    spec=fail_spec,
                                    error=fail_err,
                                    protected_torch=protected_torch,
                                    protected_packages=protected_packages,
                                    source="install_fallback",
                                )
                    with contextlib.suppress(Exception):
                        from .catalog import invalidate_capability_cache

                        invalidate_capability_cache()
                    with contextlib.suppress(Exception):
                        from .broker import recycle_global_broker_workers

                        recycle_global_broker_workers()
                    fail_summary = "; ".join(f"{k}: {v[:200]}" for k, v in failed_packages.items())
                    fb_warn = (
                        f"Atomic multi-package install failed; per-package fallback installed "
                        f"{len(succeeded_specs)}/{len(validated_specs)} package(s) "
                        f"({', '.join(succeeded_specs)})."
                        + (f" Conflicting/failed package(s): {fail_summary}" if fail_summary else "")
                    )
                    if succ_summary.get("bridge_warning") and not eff_sandbox_py:
                        fb_warn = f"{fb_warn} {succ_summary['bridge_warning']}"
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
                        "execution_contract": succ_summary,
                        "package_contracts": succ_contracts,
                        "unbridged_packages": list(succ_summary["unbridged_packages"]),
                        **(
                            {"bridge_warning": succ_summary["bridge_warning"]}
                            if succ_summary.get("bridge_warning")
                            else {}
                        ),
                        **({"import_smoke": smoke_results_fb} if smoke_results_fb else {}),
                        "warning": fb_warn,
                        "elapsed_seconds": round(time.monotonic() - t0, 3),
                        "reason": clean_reason,
                    }
                reg_fail_all = AcquiredResourceRegistry(root=root)
                for fail_spec, fail_err in failed_packages.items():
                    if _is_abi_or_solver_conflict_error(fail_err):
                        with contextlib.suppress(Exception):
                            reg_fail_all.record_failed_package(
                                fail_spec,
                                spec=fail_spec,
                                error=fail_err,
                                protected_torch=protected_torch,
                                protected_packages=protected_packages,
                                source="install_fallback",
                            )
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
                    "execution_contract": contract_summary,
                    "package_contracts": pkg_contracts,
                    "unbridged_packages": unbridged_names,
                    "elapsed_seconds": round(time.monotonic() - t0, 3),
                    "reason": clean_reason,
                    "error": (
                        f"package installation failed (code {proc.returncode}) and per-package fallback "
                        f"installed 0/{len(validated_specs)} packages: {batch_err_tail}"
                    ),
                }

            if _is_abi_or_solver_conflict_error(batch_err_tail):
                with contextlib.suppress(Exception):
                    AcquiredResourceRegistry(root=root).record_failed_package(
                        validated_specs[0],
                        spec=validated_specs[0],
                        error=batch_err_tail,
                        protected_torch=protected_torch,
                        protected_packages=protected_packages,
                        source="install",
                    )
            return {
                "ok": False,
                "packages": validated_specs,
                "installed_versions": {},
                "failed_packages": {validated_specs[0]: batch_err_tail},
                "protected_torch": protected_torch,
                "protected_packages": dict(protected_packages),
                "protected_constraints": dict(protected_constraints),
                "execution_contract": contract_summary,
                "package_contracts": pkg_contracts,
                "unbridged_packages": unbridged_names,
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
                "execution_contract": contract_summary,
                "package_contracts": pkg_contracts,
                "unbridged_packages": unbridged_names,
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
                reg_fail = AcquiredResourceRegistry(root=root)
                failed_smoke_keys = {
                    _normalize_pkg_name(_extract_pkg_name(str(x)))
                    for x in (import_smoke.get("failed") or ())
                    if str(x).strip()
                }
                matched_smoke_names = {
                    _normalize_pkg_name(p)
                    for p in pkg_names
                    if _normalize_pkg_name(p) in failed_smoke_keys
                }
                for spec_str, pkg_name in zip(validated_specs, pkg_names, strict=True):
                    reg_fail.remove_package(pkg_name)
                    if not matched_smoke_names or _normalize_pkg_name(pkg_name) in matched_smoke_names:
                        with contextlib.suppress(Exception):
                            reg_fail.record_failed_package(
                                pkg_name,
                                spec=spec_str,
                                error=f"package import smoke check failed: {err_detail}",
                                protected_torch=protected_torch,
                                protected_packages=protected_packages,
                                source="import_smoke",
                                abi_conflict=True,
                            )
                with contextlib.suppress(Exception):
                    from .catalog import invalidate_capability_cache

                    invalidate_capability_cache()
                with contextlib.suppress(Exception):
                    from .broker import recycle_global_broker_workers

                    recycle_global_broker_workers()
                return {
                    "ok": False,
                    "packages": validated_specs,
                    "installed_versions": installed_versions,
                    "protected_torch": protected_torch,
                    "protected_packages": dict(protected_packages),
                    "execution_contract": contract_summary,
                    "package_contracts": pkg_contracts,
                    "unbridged_packages": unbridged_names,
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
                execution_contract=pkg_contracts.get(pkg_name),
            )

        with contextlib.suppress(Exception):
            from .catalog import invalidate_capability_cache

            invalidate_capability_cache()

        with contextlib.suppress(Exception):
            from .broker import recycle_global_broker_workers

            recycle_global_broker_workers()

        bridge_warn = contract_summary.get("bridge_warning")
        return {
            "ok": True,
            "packages": validated_specs,
            "installed_versions": installed_versions,
            "protected_torch": protected_torch,
            "protected_packages": dict(protected_packages),
            "protected_constraints": dict(protected_constraints),
            "execution_contract": contract_summary,
            "package_contracts": pkg_contracts,
            "unbridged_packages": unbridged_names,
            **({"bridge_warning": bridge_warn} if bridge_warn else {}),
            **({"warning": bridge_warn} if (bridge_warn and unbridged_names and not eff_sandbox_py) else {}),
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


def _inspect_local_weight_snapshot(local_dir: Path) -> dict[str, Any]:
    """Fast local inspection of downloaded weight files and optional ``config.json``.

    Safely resolves in-root symlinks and HuggingFace Hub snapshot symlinks (``snapshots/<rev>/* ->
    ../../blobs/<sha>``) while strictly ignoring symlinks escaping allowed roots and deduplicating
    shared blob inodes.
    """

    weight_files: list[str] = []
    has_config_json = False
    config_model_type: str | None = None
    if local_dir.is_dir() and not local_dir.is_symlink():
        root_res = local_dir.resolve()
        allowed_roots: list[Path] = [root_res]
        if root_res.parent.name == "snapshots" and root_res.parent.parent.name.startswith("models--"):
            with contextlib.suppress(OSError):
                allowed_roots.append(root_res.parent.parent.resolve())
        hf_hub_raw = os.environ.get("HF_HUB_CACHE", "").strip()
        hf_home_raw = os.environ.get("HF_HOME", "").strip()
        hf_hub_p = (
            Path(hf_hub_raw).expanduser()
            if hf_hub_raw
            else (
                (Path(hf_home_raw).expanduser() if hf_home_raw else (Path.home() / ".cache" / "huggingface"))
                / "hub"
            )
        )
        if hf_hub_p.is_dir():
            with contextlib.suppress(OSError, ValueError):
                hf_hub_res = hf_hub_p.resolve()
                if root_res.is_relative_to(hf_hub_res):
                    allowed_roots.append(hf_hub_res)
        seen_weight_inodes: set[tuple[int, int]] = set()
        for dirpath, dirnames, filenames in os.walk(root_res, followlinks=False):
            base = Path(dirpath)
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and not (base / d).is_symlink()]
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                fpath = base / fname
                try:
                    lst = fpath.lstat()
                    if stat.S_ISREG(lst.st_mode):
                        st = lst
                        read_path = fpath
                    elif stat.S_ISLNK(lst.st_mode):
                        target = fpath.resolve(strict=True)
                        if not any(target.is_relative_to(r) for r in allowed_roots):
                            continue
                        st = target.stat()
                        if not stat.S_ISREG(st.st_mode):
                            continue
                        read_path = target
                    else:
                        continue
                except (OSError, RuntimeError, ValueError):
                    continue
                if st.st_size <= 0:
                    continue
                rel_name = fpath.relative_to(root_res).as_posix()
                if fname == "config.json" and not has_config_json:
                    has_config_json = True
                    with contextlib.suppress(OSError, ValueError):
                        cfg_obj = json.loads(read_path.read_text(encoding="utf-8"))
                        if isinstance(cfg_obj, dict):
                            mt = cfg_obj.get("model_type")
                            if isinstance(mt, str) and mt.strip():
                                config_model_type = mt.strip()
                            elif isinstance(cfg_obj.get("architectures"), list) and cfg_obj["architectures"]:
                                config_model_type = str(cfg_obj["architectures"][0]).strip() or None
                if Path(fname.lower()).suffix in _MODEL_WEIGHT_EXTS:
                    inode_key = (int(st.st_dev), int(st.st_ino))
                    if inode_key not in seen_weight_inodes:
                        seen_weight_inodes.add(inode_key)
                        weight_files.append(rel_name)
    return {
        "has_weight_files": bool(weight_files),
        "weight_files_count": len(weight_files),
        "weight_files_sample": weight_files[:5],
        "has_config_json": has_config_json,
        "config_model_type": config_model_type,
    }


def probe_acquired_weights_contract(
    repo_id: str,
    local_dir: Path | str,
    *,
    model_python: Path | str | None = None,
    timeout: float = 15.0,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Run a fast post-acquire capability/smoke contract check for locally cached weights.

    Delegates contract evaluation to ``policy_contract.evaluate_weight_capability`` (unified SSoT
    shared with ``worker_main.py`` and ``catalog.py``) without performing any network access.
    """

    contract = classify_weight_execution_contract(repo_id)
    dir_path = Path(local_dir).expanduser()
    disk_info = _inspect_local_weight_snapshot(dir_path)

    mod_name = contract.get("companion_module")
    pip_hint = contract.get("companion_package")
    loader_kind = str(contract.get("loader_kind") or "")
    parsed: dict[str, Any] | None = None

    if mod_name:
        py_exe = _resolve_hf_subprocess_python(model_python)
        if py_exe is None:
            parsed = _policy_contract.probe_companion_in_process(
                mod_name,
                package=pip_hint or mod_name,
                loader_kind=loader_kind,
            )
        else:
            clean_env = {
                k: v
                for k, v in sanitize_subprocess_env(os.environ, allow_hf_token=False).items()
                if k not in ("PYTHONPATH", "PYTHONHOME")
            }
            clean_env["HF_HUB_OFFLINE"] = "1"
            clean_env["TRANSFORMERS_OFFLINE"] = "1"
            probe_payload = json.dumps({
                "module": mod_name,
                "package": pip_hint or mod_name,
                "loader_kind": loader_kind,
            })
            with contextlib.suppress(OSError):
                proc, timed_out, cancelled = _run_subprocess_bounded(
                    [str(py_exe), "-I", "-B", "-c", _COMPANION_IMPORT_PROBE_SCRIPT, probe_payload],
                    timeout=max(2.0, float(timeout)),
                    cancel=cancel,
                    env=clean_env,
                )
                if not cancelled and not timed_out and proc is not None:
                    raw_out = (proc.stdout or "").strip()
                    if raw_out:
                        with contextlib.suppress(ValueError):
                            obj = json.loads(raw_out.splitlines()[-1])
                            if isinstance(obj, dict):
                                parsed = obj

    evaluated = _policy_contract.evaluate_weight_capability(
        contract,
        parsed,
        has_weight_files=bool(disk_info["has_weight_files"]),
    )
    return {
        **evaluated,
        **disk_info,
    }


def _find_canonical_cached_snapshot(
    dest_root: Path,
    reg: AcquiredResourceRegistry,
    *,
    clean_repo: str,
    clean_rev: str | None,
    remote_sha: str | None,
    resolved_rev: str | None,
    clean_allow: list[str] | None,
    clean_ignore: list[str] | None,
    preferred_dir: Path,
) -> tuple[Path, dict[str, Any]] | None:
    """Find any verified local snapshot matching ``(repo_id, resolved_revision)`` and glob patterns."""

    resolved_root = dest_root.resolve()
    clean_repo_low = clean_repo.lower()
    slug_low = clean_repo.replace("/", "__").lower()

    # Collect candidate (dir_path, reg_entry_hint) pairs in deterministic priority order:
    # 1) exact target_dir, 2) registry entries for clean_repo, 3) on-disk <owner>__<repo>* directories.
    cand_pairs: list[tuple[Path, dict[str, Any] | None]] = []
    seen_dirs: set[Path] = set()

    def _add_candidate(dpath: Path, reg_hint: dict[str, Any] | None = None) -> None:
        if not dpath.is_dir() or dpath.is_symlink():
            return
        try:
            dres = dpath.resolve()
            if not dres.is_relative_to(resolved_root) or dres == resolved_root:
                return
        except (OSError, RuntimeError):
            return
        if dres in seen_dirs:
            return
        seen_dirs.add(dres)
        cand_pairs.append((dres, reg_hint))

    reg_entries = [
        e for e in reg.list_models() if str(e.get("repo_id") or "").lower() == clean_repo_low
    ]
    reg_by_dir: dict[Path, dict[str, Any]] = {}
    for ent in reg_entries:
        vdir = _resolve_verified_model_dir(dest_root, ent)
        if vdir is not None:
            reg_by_dir.setdefault(vdir, ent)

    if preferred_dir.is_dir() and not preferred_dir.is_symlink():
        with contextlib.suppress(OSError, RuntimeError):
            _add_candidate(preferred_dir, reg_by_dir.get(preferred_dir.resolve()))
    for ent in reg_entries:
        vdir = _resolve_verified_model_dir(dest_root, ent)
        if vdir is not None:
            _add_candidate(vdir, ent)
    with contextlib.suppress(OSError):
        for child in sorted(dest_root.iterdir(), key=lambda p: p.name):
            cname_low = child.name.lower()
            if cname_low == slug_low or cname_low.startswith(slug_low + "@"):
                reg_h = reg_by_dir.get(child.resolve()) if child.is_dir() and not child.is_symlink() else None
                _add_candidate(child, reg_h)

    for cand_dir, reg_hint in cand_pairs:
        meta = _read_download_meta(cand_dir)
        cached_meta = dict(reg_hint or {})
        if isinstance(meta, dict):
            cached_meta.update(meta)
        if not cached_meta:
            continue
        meta_repo = str(cached_meta.get("repo_id") or "").strip()
        if meta_repo.lower() != clean_repo_low:
            continue
        cached_allow = cached_meta.get("allow_patterns") or None
        cached_ignore = cached_meta.get("ignore_patterns") or None
        if (cached_allow != clean_allow) or (cached_ignore != clean_ignore):
            continue

        cached_resolved = str(cached_meta.get("resolved_revision") or "").strip() or None
        cached_rev = cached_resolved or (str(cached_meta.get("revision") or "").strip() or None)
        cached_aliases = set(_entry_revision_aliases(cached_meta))

        if remote_sha is not None:
            rev_match = (cached_resolved == remote_sha) or (
                cached_resolved is None and cached_rev == remote_sha
            )
        elif clean_rev is None:
            # Offline / metadata unavailable and caller did not pin a revision -> reuse verified local snapshot.
            rev_match = True
        else:
            rev_match = (
                (cached_resolved == clean_rev)
                or (cached_rev == clean_rev)
                or (resolved_rev is not None and cached_rev == resolved_rev)
                or (clean_rev in cached_aliases)
            )
        if not rev_match:
            continue
        try:
            _verify_no_escaping_symlinks(cand_dir)
        except ValueError:
            continue
        _sb, fcnt = _tree_stats(cand_dir, exclude_names=frozenset({_DOWNLOAD_META_FILENAME}))
        if fcnt > 0:
            return cand_dir, cached_meta
    return None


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
    check_companion_abi: bool = True,
) -> dict[str, Any]:
    """Download Agent-chosen HuggingFace model weights on the HOST into a read-only offline directory.

    Serialized process-wide via ``_DOWNLOAD_LOCK`` for race-free quota enforcement and atomic swaps.
    Enforces strict ``repo_id`` / ``revision`` / glob validation, canonical ``(repo_id, resolved_revision)``
    cache reuse with alias reconciliation, per-repo and fresh post-download total disk quotas,
    symlink-escape rejection on the downloaded tree, ``a+rX`` permissions, and a fast post-acquire
    execution/capability contract probe.
    """

    clean_repo = validate_repo_id(repo_id)
    clean_rev = validate_revision(revision)
    clean_allow = validate_glob_patterns(allow_patterns, label="allow_patterns")
    clean_ignore = validate_glob_patterns(ignore_patterns, label="ignore_patterns")
    clean_reason = str(reason or "").strip()
    weight_contract = classify_weight_execution_contract(clean_repo)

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
            "canonical_key": canonical_model_key(clean_repo, clean_rev),
            "revision": clean_rev or "main",
            "resolved_revision": clean_rev or "",
            "local_path": "",
            "size_bytes": 0,
            "size_mb": 0.0,
            "files_count": 0,
            "cached": False,
            "execution_contract": weight_contract,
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
                "canonical_key": canonical_model_key(clean_repo, clean_rev),
                "revision": clean_rev or "main",
                "resolved_revision": clean_rev or "",
                "local_path": "",
                "size_bytes": 0,
                "size_mb": 0.0,
                "files_count": 0,
                "cached": False,
                "execution_contract": weight_contract,
                "reason": clean_reason,
                "error": "huggingface_hub download cancelled",
            }
        remote_sha = validate_revision(info.get("sha")) if (info and info.get("sha")) else None
        resolved_rev = remote_sha or clean_rev

        # Canonical cache lookup: reuse ANY verified local snapshot matching (repo_id, resolved_revision)
        # and glob patterns across both unpinned and pinned directories, reconciling aliases cleanly.
        cached_hit = _find_canonical_cached_snapshot(
            dest_root,
            reg,
            clean_repo=clean_repo,
            clean_rev=clean_rev,
            remote_sha=remote_sha,
            resolved_rev=resolved_rev,
            clean_allow=clean_allow,
            clean_ignore=clean_ignore,
            preferred_dir=target_dir,
        )
        if cached_hit is not None:
            matched_dir, cached_meta = cached_hit
            size_bytes, files_count = _tree_stats(
                matched_dir, exclude_names=frozenset({_DOWNLOAD_META_FILENAME})
            )
            _chmod_readable_tree(matched_dir)
            cached_resolved = str(cached_meta.get("resolved_revision") or "").strip() or None
            eff_resolved_rev = remote_sha or cached_resolved or resolved_rev or ""
            cap_probe = probe_acquired_weights_contract(
                clean_repo,
                matched_dir,
                model_python=model_python,
                timeout=min(15.0, max(2.0, deadline - time.monotonic())),
                cancel=cancel,
            )
            recorded = reg.record_model(
                clean_repo,
                local_path=matched_dir,
                revision=clean_rev,
                resolved_revision=eff_resolved_rev,
                size_bytes=size_bytes,
                files_count=files_count,
                reason=clean_reason or str(cached_meta.get("reason") or ""),
                allow_patterns=clean_allow,
                ignore_patterns=clean_ignore,
                execution_contract=weight_contract,
                capability_probe=cap_probe,
            )
            probe_warn = cap_probe.get("warning")
            is_unbridged = weight_contract.get("bridge_kind") == "unbridged_model_python"
            return {
                "ok": True,
                "repo_id": clean_repo,
                "canonical_key": recorded["canonical_key"],
                "revision": recorded["revision"],
                "resolved_revision": recorded["resolved_revision"],
                "local_path": recorded["local_path"],
                "rel_path": recorded["rel_path"],
                "sandbox_accessible": recorded["sandbox_accessible"],
                "storage_scope": recorded["storage_scope"],
                "size_bytes": size_bytes,
                "size_mb": recorded["size_mb"],
                "files_count": files_count,
                "cached": True,
                "execution_contract": weight_contract,
                "capability_probe": cap_probe,
                "reason": clean_reason,
                **({"warning": probe_warn} if (probe_warn and not is_unbridged) else {}),
                **({"bridge_warning": probe_warn} if (probe_warn and is_unbridged) else {}),
            }

        # Pre-download companion package ABI check (persisted failed_packages cache + protected-torch dry-run)
        # so incompatible companions (e.g. granite-tsfm>=0.3 vs torch==2.16.0) fail fast BEFORE downloading weights.
        if check_companion_abi:
            comp_specs = resolve_repo_companion_packages(clean_repo)
            if comp_specs:
                eff_py_abi: Path | None = None
                if model_python is not None:
                    cand_py_abi = Path(model_python).expanduser()
                    if cand_py_abi.is_file() and os.access(cand_py_abi, os.X_OK):
                        eff_py_abi = cand_py_abi
                else:
                    with contextlib.suppress(Exception):
                        from .catalog import resolve_model_python

                        resolved_py_abi = resolve_model_python()
                        if (
                            resolved_py_abi is not None
                            and resolved_py_abi.is_file()
                            and os.access(resolved_py_abi, os.X_OK)
                        ):
                            eff_py_abi = resolved_py_abi
                probed_torch_abi: str | None = None
                if eff_py_abi is not None:
                    with contextlib.suppress(Exception):
                        probed_t_map = _probe_dist_versions(eff_py_abi, ("torch",))
                        if isinstance(probed_t_map, Mapping) and probed_t_map.get("torch"):
                            probed_torch_abi = str(probed_t_map["torch"]).strip() or None
                has_persisted_conflict = any(
                    (
                        (rec_f := reg.get_failed_package(
                            _normalize_pkg_name(_extract_pkg_name(cs)),
                            protected_torch=probed_torch_abi,
                        ))
                        is not None
                        and bool(rec_f.get("abi_conflict", True))
                    )
                    for cs in comp_specs
                )
                if has_persisted_conflict or probed_torch_abi is not None:
                    abi_check = check_package_abi_compatibility(
                        comp_specs,
                        model_python=eff_py_abi,
                        repo_id=clean_repo,
                        registry=reg,
                        root=dest_root,
                        timeout=min(20.0, max(2.0, deadline - time.monotonic())),
                    )
                    if abi_check.get("compatible") is False:
                        conf_pkgs = list(abi_check.get("conflicting_packages") or [])
                        prot_t = abi_check.get("protected_torch") or probed_torch_abi
                        abi_err = str(abi_check.get("error") or "companion package ABI conflict")
                        return {
                            "ok": False,
                            "abi_conflict": True,
                            "conflicting_packages": conf_pkgs,
                            "protected_torch": prot_t,
                            "abi_check_source": str(abi_check.get("source") or "abi_precheck"),
                            "repo_id": clean_repo,
                            "canonical_key": canonical_model_key(clean_repo, resolved_rev),
                            "revision": clean_rev or resolved_rev or "main",
                            "resolved_revision": resolved_rev or "",
                            "local_path": "",
                            "size_bytes": 0,
                            "size_mb": 0.0,
                            "files_count": 0,
                            "cached": False,
                            "execution_contract": weight_contract,
                            "reason": clean_reason,
                            "error": (
                                f"pre-download companion ABI check blocked {clean_repo!r}: "
                                f"companion package(s) {', '.join(conf_pkgs or comp_specs)} conflict with "
                                f"protected torch ({prot_t or 'installed'}): {abi_err[:320]}"
                            ),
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
                "canonical_key": canonical_model_key(clean_repo, resolved_rev),
                "revision": clean_rev or resolved_rev or "main",
                "resolved_revision": resolved_rev or "",
                "local_path": "",
                "size_bytes": 0,
                "size_mb": 0.0,
                "files_count": 0,
                "cached": False,
                "execution_contract": weight_contract,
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
                    "canonical_key": canonical_model_key(clean_repo, resolved_rev),
                    "revision": clean_rev or resolved_rev or "main",
                    "resolved_revision": resolved_rev or "",
                    "local_path": "",
                    "size_bytes": int(estimated_bytes),
                    "size_mb": round(int(estimated_bytes) / (1024 * 1024), 2),
                    "files_count": 0,
                    "cached": False,
                    "execution_contract": weight_contract,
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
                    "canonical_key": canonical_model_key(clean_repo, resolved_rev),
                    "revision": clean_rev or resolved_rev or "main",
                    "resolved_revision": resolved_rev or "",
                    "local_path": "",
                    "size_bytes": int(estimated_bytes),
                    "size_mb": round(int(estimated_bytes) / (1024 * 1024), 2),
                    "files_count": 0,
                    "cached": False,
                    "execution_contract": weight_contract,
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
                    "canonical_key": canonical_model_key(clean_repo, resolved_rev),
                    "revision": clean_rev or resolved_rev or "main",
                    "resolved_revision": resolved_rev or "",
                    "local_path": "",
                    "size_bytes": 0,
                    "size_mb": 0.0,
                    "files_count": 0,
                    "cached": False,
                    "execution_contract": weight_contract,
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
                    "canonical_key": canonical_model_key(clean_repo, resolved_rev),
                    "revision": clean_rev or resolved_rev or "main",
                    "resolved_revision": resolved_rev or "",
                    "local_path": "",
                    "size_bytes": 0,
                    "size_mb": 0.0,
                    "files_count": 0,
                    "cached": False,
                    "execution_contract": weight_contract,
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
                    "canonical_key": canonical_model_key(clean_repo, resolved_rev),
                    "revision": clean_rev or resolved_rev or "main",
                    "resolved_revision": resolved_rev or "",
                    "local_path": "",
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024 * 1024), 2),
                    "files_count": files_count,
                    "cached": False,
                    "execution_contract": weight_contract,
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
                    "canonical_key": canonical_model_key(clean_repo, resolved_rev),
                    "revision": clean_rev or resolved_rev or "main",
                    "resolved_revision": resolved_rev or "",
                    "local_path": "",
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024 * 1024), 2),
                    "files_count": files_count,
                    "cached": False,
                    "execution_contract": weight_contract,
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
                "canonical_key": canonical_model_key(clean_repo, resolved_rev),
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

            cap_probe = probe_acquired_weights_contract(
                clean_repo,
                target_dir,
                model_python=model_python,
                timeout=min(15.0, max(2.0, deadline - time.monotonic())),
                cancel=cancel,
            )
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
                execution_contract=weight_contract,
                capability_probe=cap_probe,
            )
            with contextlib.suppress(Exception):
                from .catalog import invalidate_capability_cache

                invalidate_capability_cache()
            probe_warn = cap_probe.get("warning")
            is_unbridged = weight_contract.get("bridge_kind") == "unbridged_model_python"
            return {
                "ok": True,
                "repo_id": clean_repo,
                "canonical_key": recorded["canonical_key"],
                "revision": recorded["revision"],
                "resolved_revision": recorded["resolved_revision"],
                "local_path": recorded["local_path"],
                "rel_path": recorded["rel_path"],
                "sandbox_accessible": recorded["sandbox_accessible"],
                "storage_scope": recorded["storage_scope"],
                "size_bytes": size_bytes,
                "size_mb": recorded["size_mb"],
                "files_count": files_count,
                "cached": False,
                "execution_contract": weight_contract,
                "capability_probe": cap_probe,
                "reason": clean_reason,
                **({"warning": probe_warn} if (probe_warn and not is_unbridged) else {}),
                **({"bridge_warning": probe_warn} if (probe_warn and is_unbridged) else {}),
            }
        finally:
            if staging_dir is not None and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
    finally:
        _DOWNLOAD_LOCK.release()


_ABI_CONFLICT_HINTS: tuple[str, ...] = (
    "unsatisfiable",
    "incompatible",
    "depends on",
    "cannot install",
    "conflict",
    "no solution found",
    "resolutionimpossible",
    "could not find a version",
    "requires-python",
    "requires python",
    "version solving failed",
    "because ",
    "import smoke check failed",
)
_NETWORK_TRANSIENT_HINTS: tuple[str, ...] = (
    "temporary failure in name resolution",
    "nodename nor servname",
    "name or service not known",
    "network is unreachable",
    "connection refused",
    "connection reset",
    "failed to establish a new connection",
    "max retries exceeded",
    "read timed out",
    "connect timed out",
    "sslerror",
)


def _is_abi_or_solver_conflict_error(error_text: str) -> bool:
    low = str(error_text or "").lower()
    if not low:
        return False
    if any(tok in low for tok in _NETWORK_TRANSIENT_HINTS):
        return False
    return any(tok in low for tok in _ABI_CONFLICT_HINTS)


_SPEC_CONSTRAINT_RE = re.compile(r"(?:>=|<=|==|!=|~=|===|>|<)")


def _spec_has_version_constraint(spec: str) -> bool:
    return bool(_SPEC_CONSTRAINT_RE.search(str(spec or "")))


def _version_satisfies_spec(installed_version: str | None, spec: str) -> bool:
    """Return True if ``installed_version`` satisfies any PEP 440 version specifiers in ``spec``."""

    if not installed_version:
        return False
    raw = str(spec or "").strip()
    m_op = _SPEC_CONSTRAINT_RE.search(raw)
    if not m_op:
        return True
    spec_part = raw[m_op.start():].split(";", 1)[0].strip()
    if not spec_part:
        return True
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        return Version(str(installed_version).strip()) in SpecifierSet(spec_part)
    except Exception:
        # Lightweight stdlib numeric tuple fallback for common >=, <=, >, <, == clauses
        def _ver_tuple(v: str) -> tuple[int, ...]:
            nums = [int(tok) for tok in re.findall(r"\d+", v.split("+", 1)[0])[:4]]
            return tuple(nums) if nums else (0,)

        inst_t = _ver_tuple(str(installed_version))
        for clause in spec_part.split(","):
            cm = re.match(r"^\s*(>=|<=|==|!=|>|<)\s*([0-9][0-9.]*)", clause)
            if not cm:
                continue
            op, rhs_s = cm.group(1), cm.group(2)
            rhs_t = _ver_tuple(rhs_s)
            n = max(len(inst_t), len(rhs_t))
            a = inst_t + (0,) * (n - len(inst_t))
            b = rhs_t + (0,) * (n - len(rhs_t))
            if op == ">=" and not (a >= b):
                return False
            if op == "<=" and not (a <= b):
                return False
            if op == ">" and not (a > b):
                return False
            if op == "<" and not (a < b):
                return False
            if op == "==" and a != b:
                return False
            if op == "!=" and a == b:
                return False
        return True


def resolve_repo_companion_packages(repo_id: str) -> list[str]:
    """Resolve companion PyPI package specs from catalog, repo mappings, and weight execution contracts.

    Prefers version-constrained specs (e.g. ``granite-tsfm>=0.3``) over bare unversioned specs for
    the same normalized package name so ABI prechecks validate the real compatible release range.
    """

    raw = str(repo_id or "").strip()
    if not raw:
        return []
    low = raw.lower()
    pkgs: list[str] = []
    idx_by_norm: dict[str, int] = {}

    def _add(spec: str | None) -> None:
        s = str(spec or "").strip()
        if not s:
            return
        norm = _normalize_pkg_name(_extract_pkg_name(s))
        if not norm:
            return
        if norm not in idx_by_norm:
            idx_by_norm[norm] = len(pkgs)
            pkgs.append(s)
        elif _spec_has_version_constraint(s) and not _spec_has_version_constraint(pkgs[idx_by_norm[norm]]):
            pkgs[idx_by_norm[norm]] = s

    with contextlib.suppress(Exception):
        from .catalog import MODEL_CATALOG, catalog_ids_for_repo

        for cid in catalog_ids_for_repo(raw):
            entry = MODEL_CATALOG.get(cid)
            if isinstance(entry, Mapping):
                for p in (entry.get("req_packages") or ()):
                    _add(str(p))

    for prefix, _mod_name, pip_hint in _REPO_COMPANION_FRAMEWORKS:
        if low == prefix or low.startswith(prefix):
            _add(pip_hint)

    for pattern, contract in _WEIGHT_EXECUTION_CONTRACTS:
        match_mode = str(contract.get("match") or "prefix").strip().lower()
        matched = (low == pattern.lower()) if match_mode == "exact" else low.startswith(pattern.lower())
        if matched:
            _add(contract.get("companion_package"))
            for p in (contract.get("req_packages") or ()):
                _add(str(p))

    return pkgs


def check_package_abi_compatibility(
    packages: Sequence[str] | None = None,
    *,
    model_python: Path | str | None = None,
    repo_id: str | None = None,
    registry: AcquiredResourceRegistry | None = None,
    root: Path | str | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Check whether required/companion packages are ABI-compatible with ``model_python``'s protected core stack.

    Consults:
    1. Explicit ``packages`` + companion packages resolved for ``repo_id`` via ``MODEL_CATALOG``,
       ``_REPO_COMPANION_FRAMEWORKS``, and ``WEIGHT_EXECUTION_CONTRACTS``;
    2. Already-installed distributions in ``model_python`` (installed packages immediately pass);
    3. Persisted ABI conflicts in ``AcquiredResourceRegistry`` (``failed_packages`` keyed by ``protected_torch``);
    4. Bounded solver dry-run (``uv pip install --dry-run`` / ``pip install --dry-run``) against protected
       core ABI pins (``torch==<ver>``, ``numpy==<ver>``, etc.), persisting verified conflicts atomically.
    """

    cand_specs: list[str] = []
    idx_by_norm: dict[str, int] = {}

    def _push(raw_spec: str) -> None:
        s = str(raw_spec or "").strip()
        if not s:
            return
        norm = _normalize_pkg_name(_extract_pkg_name(s))
        if not norm:
            return
        if norm not in idx_by_norm:
            idx_by_norm[norm] = len(cand_specs)
            cand_specs.append(s)
        elif _spec_has_version_constraint(s) and not _spec_has_version_constraint(cand_specs[idx_by_norm[norm]]):
            cand_specs[idx_by_norm[norm]] = s

    for item in (packages or ()):
        _push(str(item))
    if repo_id:
        for comp in resolve_repo_companion_packages(repo_id):
            _push(comp)

    if not cand_specs:
        return {
            "compatible": True,
            "conflicting_packages": [],
            "missing_packages": [],
            "protected_torch": None,
            "error": "",
            "source": "ok",
        }

    py_path: Path | None = None
    if model_python is not None:
        cand_py = Path(model_python).expanduser()
        if cand_py.is_file() and os.access(cand_py, os.X_OK):
            py_path = cand_py
    else:
        with contextlib.suppress(Exception):
            from .catalog import resolve_model_python

            resolved_py = resolve_model_python()
            if resolved_py is not None and resolved_py.is_file() and os.access(resolved_py, os.X_OK):
                py_path = resolved_py

    protected_packages: dict[str, str] = {}
    protected_constraints: dict[str, str] = {}
    installed_map: dict[str, str | None] = {}
    if py_path is not None:
        probed_core = _probe_dist_versions(py_path, _CORE_PROTECTED_PACKAGES)
        for pkg in _CORE_PROTECTED_PACKAGES:
            ver = probed_core.get(pkg)
            if ver:
                protected_packages[pkg] = ver
                protected_constraints[pkg] = _core_constraint_spec(pkg, ver)
        installed_map = _probe_dist_versions(py_path, [_extract_pkg_name(s) for s in cand_specs])

    protected_torch = protected_packages.get("torch")
    missing_specs: list[str] = []
    missing_names: list[str] = []
    for spec_s in cand_specs:
        pname = _extract_pkg_name(spec_s)
        inst_ver = installed_map.get(pname)
        if inst_ver is not None and _version_satisfies_spec(inst_ver, spec_s):
            continue
        missing_specs.append(spec_s)
        missing_names.append(_normalize_pkg_name(pname))

    if not missing_specs:
        return {
            "compatible": True,
            "conflicting_packages": [],
            "missing_packages": [],
            "protected_torch": protected_torch,
            "error": "",
            "source": "ok",
        }

    reg = registry if registry is not None else AcquiredResourceRegistry(root=root)
    persisted_conflicts: list[str] = []
    persisted_errors: list[str] = []
    for spec_s, norm_name in zip(missing_specs, missing_names, strict=True):
        rec = reg.get_failed_package(norm_name, protected_torch=protected_torch)
        if rec is not None and bool(rec.get("abi_conflict", True)):
            persisted_conflicts.append(norm_name)
            err_s = str(rec.get("error") or "prior ABI/dependency conflict").strip()[:320]
            persisted_errors.append(f"{spec_s}: {err_s}")

    if persisted_conflicts:
        return {
            "compatible": False,
            "conflicting_packages": persisted_conflicts,
            "missing_packages": missing_names,
            "protected_torch": protected_torch,
            "error": "; ".join(persisted_errors),
            "source": "persisted_failure",
        }

    if py_path is None:
        return {
            "compatible": True,
            "conflicting_packages": [],
            "missing_packages": missing_names,
            "protected_torch": protected_torch,
            "error": "",
            "source": "ok",
        }

    constraints_path: Path | None = None
    try:
        if protected_constraints:
            fd, tmp_name = tempfile.mkstemp(prefix="ecogym-abi-check-", suffix=".txt")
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
        cmd = (
            [uv_bin, "pip", "install", "--dry-run", "--python", str(py_path)]
            if uv_bin
            else [str(py_path), "-m", "pip", "install", "--dry-run", "--ignore-installed"]
        )
        if constraints_path is not None:
            cmd += ["-c", str(constraints_path)]
        cmd += ["--", *missing_specs]
        env = sanitize_subprocess_env(os.environ, allow_hf_token=False)
        try:
            proc, timed_out, _was_cancelled = _run_subprocess_bounded(
                cmd, timeout=max(2.0, float(timeout)), env=env
            )
        except OSError:
            return {
                "compatible": True,
                "conflicting_packages": [],
                "missing_packages": missing_names,
                "protected_torch": protected_torch,
                "error": "",
                "source": "offline_unverified",
            }
        if timed_out or proc is None:
            return {
                "compatible": True,
                "conflicting_packages": [],
                "missing_packages": missing_names,
                "protected_torch": protected_torch,
                "error": "",
                "source": "offline_unverified",
            }
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()[-900:]
            if _is_abi_or_solver_conflict_error(err_tail):
                blamed_pairs = list(zip(missing_specs, missing_names, strict=True))
                if len(blamed_pairs) > 1:
                    err_low = err_tail.lower()
                    matched_pairs = [
                        (s_item, n_item)
                        for s_item, n_item in blamed_pairs
                        if n_item in err_low
                        or n_item.replace("-", "_") in err_low
                        or _extract_pkg_name(s_item).lower() in err_low
                    ]
                    if matched_pairs:
                        blamed_pairs = matched_pairs
                blamed_names = [n_item for _, n_item in blamed_pairs]
                for spec_s, _norm_n in blamed_pairs:
                    with contextlib.suppress(Exception):
                        reg.record_failed_package(
                            spec_s,
                            spec=spec_s,
                            error=err_tail,
                            protected_torch=protected_torch,
                            protected_packages=protected_packages,
                            source="dry_run_solver",
                        )
                return {
                    "compatible": False,
                    "conflicting_packages": blamed_names,
                    "missing_packages": missing_names,
                    "protected_torch": protected_torch,
                    "error": err_tail,
                    "source": "dry_run_solver",
                }
            return {
                "compatible": True,
                "conflicting_packages": [],
                "missing_packages": missing_names,
                "protected_torch": protected_torch,
                "error": "",
                "source": "offline_unverified",
            }
    finally:
        if constraints_path is not None and constraints_path.exists():
            with contextlib.suppress(OSError):
                constraints_path.unlink()

    return {
        "compatible": True,
        "conflicting_packages": [],
        "missing_packages": missing_names,
        "protected_torch": protected_torch,
        "error": "",
        "source": "ok",
    }


__all__ = [
    "ACQUIRED_MODELS_DIR_ENV",
    "ACQUIRED_REGISTRY_SCHEMA",
    "DEFAULT_MAX_ACQUIRED_REPO_GB",
    "DEFAULT_MAX_ACQUIRED_TOTAL_GB",
    "EXECUTION_BRIDGE_KINDS",
    "IMPORT_SMOKE_TIMEOUT_SECONDS",
    "MAX_ACQUIRED_REPO_GB_ENV",
    "MAX_ACQUIRED_TOTAL_GB_ENV",
    "MAX_PACKAGES_PER_CALL",
    "PROTECTED_PACKAGES",
    "AcquiredResourceRegistry",
    "acquired_models_root",
    "acquired_repo_ids",
    "canonical_model_key",
    "check_package_abi_compatibility",
    "classify_package_execution_contract",
    "classify_weight_execution_contract",
    "download_model_weights",
    "install_model_package",
    "probe_acquired_weights_contract",
    "resolve_repo_companion_packages",
    "sanitize_subprocess_env",
    "smoke_check_installed_packages",
    "validate_glob_patterns",
    "validate_package_spec",
    "validate_repo_id",
    "validate_revision",
]
