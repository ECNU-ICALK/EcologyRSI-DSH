"""Open-source foundation model & trainer catalog, runtime discovery, and capability probing.

Main ecogym process remains strictly numpy-only: all heavy ML package/GPU inspection runs
inside the isolated ``model-python`` interpreter via subprocess.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..sandbox import ecogym_home
from .acquire import ACQUIRED_MODELS_DIR_ENV, acquired_models_root
from .config import VALID_MODEL_DEVICES

CAPABILITY_CACHE_TTL = 60.0
CHECK_CACHE_TTL = 600.0

_CAP_LOCK = threading.Lock()
_CAP_CACHE: dict[tuple[str, ...], tuple[float, dict[str, Any]]] = {}
_CHECK_LOCK = threading.Lock()
_CHECK_CACHE: dict[tuple[str, str, str], tuple[float, dict[str, Any]]] = {}

_MODEL_WEIGHT_EXTS: frozenset[str] = frozenset({
    ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx",
    ".msgpack", ".h5", ".gguf", ".ot", ".npz", ".joblib", ".pkl",
})


def _dir_has_model_files(path: Path) -> bool:
    """Return True when ``path`` is a non-symlink directory containing at least one regular non-empty weight file."""

    if not path.is_dir() or path.is_symlink():
        return False
    try:
        root_resolved = path.resolve()
        for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
            base = Path(dirpath)
            dirnames[:] = [
                d for d in dirnames if not d.startswith(".") and not (base / d).is_symlink()
            ]
            for fname in filenames:
                if fname.startswith("."):
                    continue
                if Path(fname.lower()).suffix not in _MODEL_WEIGHT_EXTS:
                    continue
                fpath = base / fname
                try:
                    st = fpath.lstat()
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                    return True
    except OSError:
        return False
    return False


def _has_acquired_model_weights(acq_root: Path, repo_id: str) -> bool:
    """Return True when ``acq_root`` contains a non-empty local snapshot for HuggingFace ``repo_id``."""

    if not repo_id or not acq_root.is_dir() or acq_root.is_symlink():
        return False
    slug = repo_id.replace("/", "__")
    if _dir_has_model_files(acq_root / slug):
        return True
    try:
        for child in sorted(acq_root.iterdir(), key=lambda p: p.name):
            if child.name.startswith(slug + "@") and _dir_has_model_files(child):
                return True
    except OSError:
        return False
    with contextlib.suppress(Exception):
        from .acquire import acquired_repo_ids

        target_low = repo_id.strip().lower()
        if any(rid.lower() == target_low for rid in acquired_repo_ids(acq_root)):
            return True
    return False


@dataclass(frozen=True, slots=True)
class ModelToolSpec:
    """Static metadata describing one pretrained model tool or built-in trainer."""

    id: str
    name: str
    category: str  # "pretrained" | "trainer"
    group: str  # "tsfm" | "tabfm" | "tabular_trainer" | "sequence_trainer"
    interface: str  # "tsfm" | "tabular" | "sequence"
    family: str  # canonical Pareto model family
    description: str
    requires_packages: tuple[str, ...] = ()
    optional_packages: tuple[str, ...] = ()
    repo_id: str | None = None
    gated: bool = False
    self_managed_weights: bool = False
    cuda_only: bool = False
    builtin: bool = False
    supported: bool = True
    unsupported_reason: str | None = None
    min_cuda_sm: tuple[int, int] | None = None
    speed_tier: str = ""
    default_params: tuple[tuple[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "group": self.group,
            "interface": self.interface,
            "family": self.family,
            "description": self.description,
            "requires_packages": list(self.requires_packages),
            "optional_packages": list(self.optional_packages),
            "repo_id": self.repo_id,
            "gated": self.gated,
            "cuda_only": self.cuda_only,
            "builtin": self.builtin,
            "supported": self.supported,
            "unsupported_reason": self.unsupported_reason,
            "min_cuda_sm": list(self.min_cuda_sm) if self.min_cuda_sm is not None else None,
            "speed_tier": self.speed_tier,
            "default_params": dict(self.default_params),
        }


GROUP_META: tuple[tuple[str, str, str], ...] = (
    ("tsfm", "开源时序基座 (TSFM)", "pretrained"),
    ("tabfm", "开源表格基座 (TabFM / ICL)", "pretrained"),
    ("tabular_trainer", "表格训练器 (GBDT & 深度表格)", "trainer"),
    ("sequence_trainer", "深度时序与科学计算训练器 (DeepTS & SciML)", "trainer"),
)


MODEL_CATALOG: dict[str, ModelToolSpec] = {
    "chronos3_cov": ModelToolSpec(
        id="chronos3_cov",
        name="Chronos-3 (协变量)",
        category="pretrained",
        group="tsfm",
        interface="tsfm",
        family="tsfm_foundation",
        description="Zero-shot time-series foundation model with strictly causal Top-K past/future covariates.",
        requires_packages=("torch", "chronos"),
        repo_id="amazon/chronos-3-small",
        default_params=(("context_length", 512), ("use_covariates", True), ("max_covariates", 32)),
    ),
    "chronos3_univar": ModelToolSpec(
        id="chronos3_univar",
        name="Chronos-3 (单变量)",
        category="pretrained",
        group="tsfm",
        interface="tsfm",
        family="tsfm_foundation",
        description="Zero-shot univariate Chronos-3 foundation forecaster.",
        requires_packages=("torch", "chronos"),
        repo_id="amazon/chronos-3-small",
        default_params=(("context_length", 512), ("use_covariates", False)),
    ),
    "chronos2_cov": ModelToolSpec(
        id="chronos2_cov",
        name="Chronos-2 (协变量)",
        category="pretrained",
        group="tsfm",
        interface="tsfm",
        family="tsfm_foundation",
        description="Zero-shot Chronos-2 foundation model supporting strictly causal Top-K covariates and native NaNs.",
        requires_packages=("torch", "chronos"),
        repo_id="amazon/chronos-2",
        default_params=(("context_length", 512), ("use_covariates", True), ("max_covariates", 32)),
    ),
    "chronos2_univar": ModelToolSpec(
        id="chronos2_univar",
        name="Chronos-2 (单变量)",
        category="pretrained",
        group="tsfm",
        interface="tsfm",
        family="tsfm_foundation",
        description="Zero-shot univariate Chronos-2 foundation forecaster.",
        requires_packages=("torch", "chronos"),
        repo_id="amazon/chronos-2",
        default_params=(("context_length", 512), ("use_covariates", False)),
    ),
    "chronos_bolt": ModelToolSpec(
        id="chronos_bolt",
        name="Chronos-Bolt (Small)",
        category="pretrained",
        group="tsfm",
        interface="tsfm",
        family="tsfm_foundation",
        description=(
            "Zero-shot patched T5 Chronos-Bolt Small foundation forecaster with direct quantile head "
            "(amazon/chronos-bolt-small, fast univariate inference)."
        ),
        requires_packages=("torch", "chronos"),
        repo_id="amazon/chronos-bolt-small",
        default_params=(("context_length", 512), ("use_covariates", False)),
    ),
    "chronos_bolt_base": ModelToolSpec(
        id="chronos_bolt_base",
        name="Chronos-Bolt (Base)",
        category="pretrained",
        group="tsfm",
        interface="tsfm",
        family="tsfm_foundation",
        description="Zero-shot patched T5 Chronos-Bolt Base foundation forecaster (amazon/chronos-bolt-base).",
        requires_packages=("torch", "chronos"),
        repo_id="amazon/chronos-bolt-base",
        default_params=(("context_length", 512), ("use_covariates", False)),
    ),
    "chronos_bolt_mini": ModelToolSpec(
        id="chronos_bolt_mini",
        name="Chronos-Bolt (Mini)",
        category="pretrained",
        group="tsfm",
        interface="tsfm",
        family="tsfm_foundation",
        description="Zero-shot patched T5 Chronos-Bolt Mini foundation forecaster (amazon/chronos-bolt-mini).",
        requires_packages=("torch", "chronos"),
        repo_id="amazon/chronos-bolt-mini",
        default_params=(("context_length", 512), ("use_covariates", False)),
    ),
    "chronos_bolt_tiny": ModelToolSpec(
        id="chronos_bolt_tiny",
        name="Chronos-Bolt (Tiny)",
        category="pretrained",
        group="tsfm",
        interface="tsfm",
        family="tsfm_foundation",
        description="Zero-shot patched T5 Chronos-Bolt Tiny foundation forecaster (amazon/chronos-bolt-tiny).",
        requires_packages=("torch", "chronos"),
        repo_id="amazon/chronos-bolt-tiny",
        default_params=(("context_length", 512), ("use_covariates", False)),
    ),
    "timesfm25": ModelToolSpec(
        id="timesfm25",
        name="TimesFM-2.5 (200M)",
        category="pretrained",
        group="tsfm",
        interface="tsfm",
        family="tsfm_foundation",
        description="Zero-shot TimesFM 2.5 200M PyTorch time-series foundation forecaster.",
        requires_packages=("torch", "timesfm"),
        repo_id="google/timesfm-2.5-200m-pytorch",
        default_params=(("context_length", 512),),
    ),
    "tirex2": ModelToolSpec(
        id="tirex2",
        name="TiRex-2 (xLSTM)",
        category="pretrained",
        group="tsfm",
        interface="tsfm",
        family="tsfm_foundation",
        description="Zero-shot xLSTM time-series foundation model with covariate conditioning.",
        requires_packages=("torch", "tirex2"),
        repo_id="NX-AI/TiRex-2",
        cuda_only=True,
        min_cuda_sm=(8, 0),
        default_params=(("context_length", 512), ("max_covariates", 32)),
    ),
    "tabicl_v2": ModelToolSpec(
        id="tabicl_v2",
        name="TabICLv2",
        category="pretrained",
        group="tabfm",
        interface="tabular",
        family="tabfm_foundation",
        description=(
            "Open-source tabular in-context learning foundation regressor with native NaN handling and KV-cache "
            "acceleration; best suited for low-frequency / small-origin tasks or batched inference rather than "
            "1,000+ unbatched streaming origins."
        ),
        requires_packages=("torch", "tabicl"),
        repo_id="jingang/TabICL",
    ),
    "tabpfn_v2": ModelToolSpec(
        id="tabpfn_v2",
        name="TabPFNv2",
        category="pretrained",
        group="tabfm",
        interface="tabular",
        family="tabfm_foundation",
        description=(
            "Open-source Apache-2.0 prior-data fitted tabular regressor (ModelVersion.V2, zero HF_TOKEN) "
            "with native NaN support; best suited for short-panel / low-origin tasks or batched inference."
        ),
        requires_packages=("torch", "tabpfn"),
        repo_id="Prior-Labs/TabPFN-v2-reg",
        gated=False,
        self_managed_weights=True,
    ),
    "tabpfn_25": ModelToolSpec(
        id="tabpfn_25",
        name="TabPFN-2.5",
        category="pretrained",
        group="tabfm",
        interface="tabular",
        family="tabfm_foundation",
        description="Pretrained prior-data fitted tabular regressor (requires HuggingFace gated access token).",
        requires_packages=("torch", "tabpfn"),
        repo_id="Prior-Labs/tabpfn_2_5",
        gated=True,
    ),
}


TRAINER_CATALOG: dict[str, ModelToolSpec] = {
    "lightgbm": ModelToolSpec(
        id="lightgbm",
        name="LightGBM",
        category="trainer",
        group="tabular_trainer",
        interface="tabular",
        family="gbdt",
        description="Gradient boosted decision trees for tabular causal or standalone regression.",
        requires_packages=("lightgbm",),
        speed_tier="fast (~20-90s)",
    ),
    "xgboost": ModelToolSpec(
        id="xgboost",
        name="XGBoost",
        category="trainer",
        group="tabular_trainer",
        interface="tabular",
        family="gbdt",
        description="Histogram-based gradient boosted trees with native UBJ serialization.",
        requires_packages=("xgboost",),
        speed_tier="fast (~20-90s)",
    ),
    "catboost": ModelToolSpec(
        id="catboost",
        name="CatBoost",
        category="trainer",
        group="tabular_trainer",
        interface="tabular",
        family="gbdt",
        description="Oblivious-tree gradient boosting with native CBM serialization.",
        requires_packages=("catboost",),
        speed_tier="fast (~20-90s)",
    ),
    "tabm": ModelToolSpec(
        id="tabm",
        name="TabM (BatchEnsemble)",
        category="trainer",
        group="tabular_trainer",
        interface="tabular",
        family="deep_tabular",
        description="Periodic-embedding BatchEnsemble MLP for tabular regression (pytabkit or native PyTorch).",
        requires_packages=("torch",),
        optional_packages=("pytabkit",),
        speed_tier="fast (~20-90s)",
    ),
    "realmlp": ModelToolSpec(
        id="realmlp",
        name="RealMLP",
        category="trainer",
        group="tabular_trainer",
        interface="tabular",
        family="deep_tabular",
        description="Tuned deep tabular MLP regressor via pytabkit (falls back cleanly to PyTorch MLP).",
        requires_packages=("torch",),
        optional_packages=("pytabkit",),
        speed_tier="fast (~20-90s)",
    ),
    "patchtst_revin": ModelToolSpec(
        id="patchtst_revin",
        name="PatchTST-RevIN",
        category="trainer",
        group="sequence_trainer",
        interface="sequence",
        family="deep_ts",
        description="Channel-independent patched transformer with Reversible Instance Normalization.",
        requires_packages=("torch",),
        speed_tier="medium (~120-300s)",
    ),
    "dlinear_revin": ModelToolSpec(
        id="dlinear_revin",
        name="DLinear-RevIN",
        category="trainer",
        group="sequence_trainer",
        interface="sequence",
        family="deep_ts",
        description="Trend/seasonal decomposition linear forecaster with RevIN.",
        requires_packages=("torch",),
        speed_tier="fast (~20-90s)",
    ),
    "itransformer_revin": ModelToolSpec(
        id="itransformer_revin",
        name="iTransformer-RevIN",
        category="trainer",
        group="sequence_trainer",
        interface="sequence",
        family="deep_ts",
        description="Inverted variate-token transformer over endogenous and exogenous histories with RevIN.",
        requires_packages=("torch",),
        speed_tier="medium (~120-300s)",
    ),
    "timexer_revin": ModelToolSpec(
        id="timexer_revin",
        name="TimeXer-RevIN",
        category="trainer",
        group="sequence_trainer",
        interface="sequence",
        family="deep_ts",
        description="Patched endogenous sequence transformer with global-to-exogenous cross-attention.",
        requires_packages=("torch",),
        speed_tier="medium (~120-300s)",
    ),
    "mirnn_masked": ModelToolSpec(
        id="mirnn_masked",
        name="MiRNN (Masked Recurrent)",
        category="trainer",
        group="sequence_trainer",
        interface="sequence",
        family="sciml_neural",
        description="Missingness-aware gated recurrent sequence model for irregular or masked trajectories.",
        requires_packages=("torch",),
        speed_tier="medium (~120-300s)",
    ),
    "nsm_ude_pulse": ModelToolSpec(
        id="nsm_ude_pulse",
        name="NSM-UDE (Continuous Neural ODE)",
        category="trainer",
        group="sequence_trainer",
        interface="sequence",
        family="sciml_neural",
        description="Continuous-time neural differential equation state-transition forecaster.",
        requires_packages=("torch",),
        speed_tier="medium (~120-300s)",
    ),
    "chronos_lora": ModelToolSpec(
        id="chronos_lora",
        name="Chronos-LoRA",
        category="trainer",
        group="sequence_trainer",
        interface="sequence",
        family="deep_ts",
        description="Low-rank adapter fine-tuning for Chronos sequence backbones (experimental, not yet supported).",
        requires_packages=("torch", "chronos", "peft"),
        supported=False,
        unsupported_reason=(
            "Experimental / not yet implemented: Chronos-LoRA fine-tuning is unavailable in this version"
        ),
        speed_tier="slow (~300-600s)",
    ),
    "builtin_ridge_mlp": ModelToolSpec(
        id="builtin_ridge_mlp",
        name="Built-in Ridge / MLP (NumPy)",
        category="trainer",
        group="tabular_trainer",
        interface="tabular",
        family="mlp_neural",
        description="Zero-dependency deterministic NumPy ridge & residual MLP trainer for CPU/smoke runs.",
        requires_packages=("numpy",),
        builtin=True,
        speed_tier="fast (~5-15s)",
    ),
}

ALL_MODEL_TOOLS: dict[str, ModelToolSpec] = {**MODEL_CATALOG, **TRAINER_CATALOG}

_BASE_MODEL_PACKAGES: tuple[str, ...] = (
    "numpy>=1.26",
    "pandas",
    "scipy",
    "scikit-learn",
    "safetensors",
    "onnx",
    "onnxruntime",
)
_GBDT_MODEL_PACKAGES: tuple[str, ...] = ("lightgbm", "xgboost", "catboost")
_TORCH_OPERATOR_PACKAGES: tuple[str, ...] = ("torch", "torchdiffeq")
# Generic modeling operators + huggingface_hub strictly as the on-demand download client library.
# Still ZERO pre-installed foundation model packages and ZERO default weight prefetching.
GENERIC_OPERATOR_PACKAGES: tuple[str, ...] = (
    *_BASE_MODEL_PACKAGES,
    *_GBDT_MODEL_PACKAGES,
    *_TORCH_OPERATOR_PACKAGES,
    "huggingface_hub",
)
OPTIONAL_PRETRAINED_PACKAGES: tuple[str, ...] = (
    "chronos-forecasting>=2.2",
    "tabicl",
    "tabpfn",
    "pytabkit",
    "timesfm[torch]",
    "tirex-2",
)
_TSFM_MODEL_PACKAGES: tuple[str, ...] = ("torch", "chronos-forecasting>=2.2", "huggingface_hub")
_TABFM_MODEL_PACKAGES: tuple[str, ...] = ("torch", "huggingface_hub", "tabicl", "tabpfn", "pytabkit")

MODEL_PROFILES: dict[str, tuple[str, ...]] = {
    "core": GENERIC_OPERATOR_PACKAGES,
    "gbdt": (*_BASE_MODEL_PACKAGES, *_GBDT_MODEL_PACKAGES),
    "tsfm": (*_BASE_MODEL_PACKAGES, *_TSFM_MODEL_PACKAGES),
    "tabfm": (*_BASE_MODEL_PACKAGES, *_TABFM_MODEL_PACKAGES),
    "all": (
        *GENERIC_OPERATOR_PACKAGES,
        "chronos-forecasting>=2.2",
        "tabicl",
        "tabpfn",
        "pytabkit",
    ),
}

# Best-effort optional packages installed individually after core profile packages so
# platform/wheel constraints (e.g. tirex-2 CUDA kernels or timesfm[torch] deps) never
# break the primary stack. Never install v1 `tirex-ts` (only `tirex-2`).
MODEL_PROFILE_OPTIONAL_PACKAGES: dict[str, tuple[str, ...]] = {
    "tsfm": ("timesfm[torch]", "tirex-2"),
    "all": ("timesfm[torch]", "tirex-2"),
}

_IMPORT_NAME_TO_PIP: dict[str, str] = {
    "chronos": "chronos-forecasting",
    "timesfm": "timesfm[torch]",
    "tirex2": "tirex-2",
    "tabicl": "tabicl",
    "tabpfn": "tabpfn",
    "pytabkit": "pytabkit",
    "lightgbm": "lightgbm",
    "xgboost": "xgboost",
    "catboost": "catboost",
    "torch": "torch",
    "torchdiffeq": "torchdiffeq",
    "onnx": "onnx",
    "onnxruntime": "onnxruntime",
    "peft": "peft",
    "numpy": "numpy",
    "safetensors": "safetensors",
    "huggingface_hub": "huggingface_hub",
    "neuralforecast": "neuralforecast",
    "tsfm_public": "granite-tsfm",
}

# Dynamically-acquired open-source framework adapters surfaced for discovery/builder visibility
# without altering TRAINER_CATALOG / ALL_MODEL_TOOLS or pre-installing extra packages.
ACQUIRED_FRAMEWORK_ADAPTERS: dict[str, dict[str, Any]] = {
    "neuralforecast": {
        "package": "neuralforecast",
        "import_module": "neuralforecast",
        "models": ["TiDE", "NBEATSx"],
        "stage_dense_contract": "sandbox_py_predict_batch",
        "description": (
            "Acquired NeuralForecast deep sequence models (TiDE, NBEATSx) executed via "
            "sandbox_py model_def.py with batched stage_dense / predict_batch warmup."
        ),
    },
    "granite_tsfm": {
        "package": "granite-tsfm",
        "import_module": "tsfm_public",
        "models": ["TinyTimeMixer"],
        "stage_dense_contract": "sandbox_py_predict_batch",
        "description": (
            "Acquired IBM Granite TTM (tsfm_public) executed via sandbox_py model_def.py "
            "with batched stage_dense / predict_batch warmup."
        ),
    },
}


def default_model_python_path() -> Path:
    configured = os.environ.get("ECOGYM_MODEL_RUNTIME_PYTHON", "").strip()
    if configured:
        return Path(configured).expanduser()
    return ecogym_home() / "runtime" / "model-python" / "bin" / "python"


def resolve_model_python() -> Path | None:
    """Locate the isolated ``model-python`` interpreter if installed and executable."""

    candidate = default_model_python_path()
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate
    return None


def model_runtime_packages(profile: str = "core") -> tuple[str, ...]:
    """Return pip requirement specs for the requested model runtime profile."""

    key = str(profile).strip().lower()
    if key not in MODEL_PROFILES:
        raise ValueError(f"unknown model runtime profile {profile!r}; expected one of {tuple(MODEL_PROFILES)}")
    return MODEL_PROFILES[key]


def model_runtime_optional_packages(profile: str = "core") -> tuple[str, ...]:
    """Return best-effort optional pip specs installed individually for ``profile``."""

    key = str(profile).strip().lower()
    if key not in MODEL_PROFILES:
        raise ValueError(f"unknown model runtime profile {profile!r}; expected one of {tuple(MODEL_PROFILES)}")
    return MODEL_PROFILE_OPTIONAL_PACKAGES.get(key, ())


_PREFETCH_PROBE_SNIPPET = r"""
import importlib.metadata, importlib.util, json
cver = None
try:
    cver = importlib.metadata.version("chronos-forecasting")
except Exception:
    pass
cuda_ok = False
cuda_sm_major = None
cuda_sm_minor = None
if importlib.util.find_spec("torch") is not None:
    try:
        import torch
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            try:
                sm_maj, sm_min = torch.cuda.get_device_capability(0)
            except Exception:
                props = torch.cuda.get_device_properties(0)
                sm_maj, sm_min = int(getattr(props, "major", 0)), int(getattr(props, "minor", 0))
            cuda_sm_major = int(sm_maj)
            cuda_sm_minor = int(sm_min)
    except Exception:
        pass
print(json.dumps({
    "chronos_version": cver,
    "timesfm": importlib.util.find_spec("timesfm") is not None,
    "tirex2": importlib.util.find_spec("tirex2") is not None,
    "cuda_available": cuda_ok,
    "cuda_sm_major": cuda_sm_major,
    "cuda_sm_minor": cuda_sm_minor,
}))
"""


def _cuda_sm_tuple(info: dict[str, Any] | Any) -> tuple[int, int] | None:
    if not isinstance(info, dict):
        return None
    maj = info.get("cuda_sm_major")
    mn = info.get("cuda_sm_minor")
    if isinstance(maj, bool) or isinstance(mn, bool):
        return None
    if isinstance(maj, int) and isinstance(mn, int) and maj >= 0 and mn >= 0:
        return (maj, mn)
    return None


def _probe_installed_tsfm_state(py_path: Path) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [str(py_path), "-c", _PREFETCH_PROBE_SNIPPET],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return dict(json.loads(proc.stdout.strip().splitlines()[-1]))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return {}


def invalidate_capability_cache() -> None:
    with _CAP_LOCK:
        _CAP_CACHE.clear()
    with _CHECK_LOCK:
        _CHECK_CACHE.clear()
    with contextlib.suppress(Exception):
        from ..sandbox import discover_runtime

        discover_runtime.cache_clear()


def setup_model_runtime(
    profile: str = "core",
    prefetch_weights: bool = False,
    python: str | Path | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Create or update ``~/.ecogym/runtime/model-python`` for Mode B model tools."""

    profile_key = str(profile).strip().lower()
    packages = model_runtime_packages(profile_key)
    optional_packages = model_runtime_optional_packages(profile_key)
    py_path = Path(python).expanduser() if python is not None else default_model_python_path()
    venv_dir = py_path.parent.parent
    created = False

    if not py_path.exists() or force:
        uv = shutil.which("uv")
        if uv:
            cmd = [uv, "venv", "-q", "--python", "3.12", str(venv_dir)]
            if force:
                cmd.append("--clear")
            subprocess.run(cmd, check=True)
        else:
            cmd = [sys.executable, "-m", "venv"]
            if force:
                cmd.append("--clear")
            cmd.append(str(venv_dir))
            subprocess.run(cmd, check=True)
        created = True

    uv = shutil.which("uv")
    if uv:
        install_base = [uv, "pip", "install", "-q", "--python", str(py_path)]
    else:
        install_base = [str(py_path), "-m", "pip", "install", "-q"]
    subprocess.run([*install_base, *packages], check=True)

    optional_installed: list[str] = []
    optional_errors: dict[str, str] = {}
    for opt_pkg in optional_packages:
        try:
            res = subprocess.run(
                [*install_base, opt_pkg],
                capture_output=True,
                text=True,
                timeout=600,
            )
            if res.returncode == 0:
                optional_installed.append(opt_pkg)
            else:
                optional_errors[opt_pkg] = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()[:400]
        except (OSError, subprocess.SubprocessError) as exc:
            optional_errors[opt_pkg] = f"{type(exc).__name__}: {exc}"[:400]

    prefetched: list[str] = []
    prefetch_errors: dict[str, str] = {}
    if prefetch_weights:
        repos: list[str] = []
        if profile_key in ("tsfm", "all"):
            repos.append("amazon/chronos-2")
            tsfm_state = _probe_installed_tsfm_state(py_path)
            chronos_ver = _parse_version_tuple(tsfm_state.get("chronos_version"))
            if chronos_ver is not None and chronos_ver >= (3, 0):
                repos.append("amazon/chronos-3-small")
            if tsfm_state.get("timesfm") or "timesfm[torch]" in optional_installed:
                repos.append("google/timesfm-2.5-200m-pytorch")
            tirex_spec = MODEL_CATALOG.get("tirex2")
            tirex_min_sm = tirex_spec.min_cuda_sm if tirex_spec is not None else None
            tsfm_cuda_sm = _cuda_sm_tuple(tsfm_state)
            tirex_sm_ok = tirex_min_sm is None or tsfm_cuda_sm is None or tsfm_cuda_sm >= tirex_min_sm
            if (
                (tsfm_state.get("tirex2") or "tirex-2" in optional_installed)
                and tsfm_state.get("cuda_available")
                and tirex_sm_ok
            ):
                repos.append("NX-AI/TiRex-2")
        if profile_key in ("tabfm", "all"):
            repos.append("jingang/TabICL")
        for repo in repos:
            script = f"from huggingface_hub import snapshot_download; snapshot_download({repo!r})"
            try:
                res = subprocess.run([str(py_path), "-c", script], capture_output=True, text=True, timeout=600)
                if res.returncode == 0:
                    prefetched.append(repo)
                else:
                    prefetch_errors[repo] = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()[:400]
            except (OSError, subprocess.SubprocessError) as exc:
                prefetch_errors[repo] = f"{type(exc).__name__}: {exc}"[:400]

    invalidate_capability_cache()
    return {
        "python": str(py_path),
        "venv": str(venv_dir),
        "profile": profile_key,
        "packages": list(packages),
        "optional_packages": list(optional_packages),
        "optional_installed": optional_installed,
        "optional_errors": optional_errors,
        "created": created,
        "prefetched": prefetched,
        "prefetch_errors": prefetch_errors,
    }


_PROBE_SNIPPET = r"""
import importlib.util, json, os, platform, stat, sys
from pathlib import Path

mods = [
    "numpy", "pandas", "scipy", "sklearn", "safetensors", "onnx", "onnxruntime",
    "torch", "torchdiffeq", "chronos", "timesfm", "tirex2", "tabicl", "tabpfn",
    "lightgbm", "xgboost", "catboost", "pytabkit", "peft", "huggingface_hub",
    "neuralforecast", "tsfm_public",
]
present = {m: importlib.util.find_spec(m) is not None for m in mods}

hw = {
    "cuda_available": False,
    "cuda_device_name": None,
    "cuda_sm_major": None,
    "cuda_sm_minor": None,
    "vram_gb": None,
    "mps_available": False,
    "cpu_count": os.cpu_count() or 1,
    "torch_version": None,
    "chronos_version": None,
    "platform": platform.platform(),
}
if present.get("torch"):
    try:
        import torch
        hw["torch_version"] = str(getattr(torch, "__version__", ""))
        if torch.cuda.is_available():
            hw["cuda_available"] = True
            props = torch.cuda.get_device_properties(0)
            hw["cuda_device_name"] = str(props.name)
            hw["vram_gb"] = round(float(props.total_memory) / (1024.0 ** 3), 2)
            try:
                sm_maj, sm_min = torch.cuda.get_device_capability(0)
            except Exception:
                sm_maj, sm_min = int(getattr(props, "major", 0)), int(getattr(props, "minor", 0))
            hw["cuda_sm_major"] = int(sm_maj)
            hw["cuda_sm_minor"] = int(sm_min)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            hw["mps_available"] = True
    except Exception as exc:
        hw["torch_error"] = f"{type(exc).__name__}: {exc}"

if present.get("chronos"):
    try:
        import importlib.metadata
        hw["chronos_version"] = importlib.metadata.version("chronos-forecasting")
    except Exception:
        pass

_hf_root = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
hf_home = Path(os.environ.get("HF_HUB_CACHE") or (_hf_root / "hub"))
_acq_arg = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else ""
if _acq_arg:
    _acq_root = Path(_acq_arg).expanduser()
elif os.environ.get("ECOGYM_ACQUIRED_MODELS_DIR", "").strip():
    _acq_root = Path(os.environ["ECOGYM_ACQUIRED_MODELS_DIR"].strip()).expanduser()
else:
    _eco_home = os.environ.get("ECOGYM_HOME", "").strip()
    _acq_root = (Path(_eco_home).expanduser() if _eco_home else (Path.home() / ".ecogym")) / "acquired_models"

_WEIGHT_EXTS = {
    ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx",
    ".msgpack", ".h5", ".gguf", ".ot", ".npz", ".joblib", ".pkl",
}

def _has_model_files(path: Path) -> bool:
    if not path.is_dir() or path.is_symlink():
        return False
    try:
        root_resolved = path.resolve()
        for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
            base = Path(dirpath)
            dirnames[:] = [
                d for d in dirnames if not d.startswith(".") and not (base / d).is_symlink()
            ]
            for fname in filenames:
                if fname.startswith("."):
                    continue
                if Path(fname.lower()).suffix not in _WEIGHT_EXTS:
                    continue
                try:
                    st = (base / fname).lstat()
                    if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                        return True
                except OSError:
                    continue
    except OSError:
        return False
    return False

repos = json.loads(sys.argv[1])
cached = {}
for repo in repos:
    folder = hf_home / ("models--" + repo.replace("/", "--"))
    snaps = folder / "snapshots"
    in_hf_hub = snaps.is_dir() and any(snaps.iterdir())
    in_acquired = False
    if not in_hf_hub and _acq_root.is_dir() and not _acq_root.is_symlink():
        slug = repo.replace("/", "__")
        if _has_model_files(_acq_root / slug):
            in_acquired = True
        else:
            try:
                for child in sorted(_acq_root.iterdir(), key=lambda p: p.name):
                    if child.name.startswith(slug + "@") and _has_model_files(child):
                        in_acquired = True
                        break
            except OSError:
                pass
    cached[repo] = bool(in_hf_hub or in_acquired)

_hf_token_path = Path(os.environ.get("HF_TOKEN_PATH") or (_hf_root / "token"))
_has_token_file = False
try:
    if _hf_token_path.is_file() and _hf_token_path.read_text(encoding="utf-8", errors="ignore").strip():
        _has_token_file = True
except Exception:
    pass

print(json.dumps({
    "present": present,
    "hardware": hw,
    "cached_repos": cached,
    "has_hf_token": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or _has_token_file),
}))
"""


def _host_fallback_hardware(requested_device: str) -> dict[str, Any]:
    cpu_count = os.cpu_count() or 1
    is_apple_silicon = sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")
    cuda_name: str | None = None
    vram_gb: float | None = None
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first.split(",")]
                if parts:
                    cuda_name = parts[0]
                if len(parts) > 1:
                    vram_gb = round(float(parts[1]) / 1024.0, 2)
        except Exception:
            pass
    host_hw = {
        "cuda_available": bool(cuda_name),
        "cuda_device_name": cuda_name,
        "cuda_sm_major": None,
        "cuda_sm_minor": None,
        "vram_gb": vram_gb,
        "mps_available": is_apple_silicon,
        "cpu_count": cpu_count,
    }
    effective = _resolve_effective_device(requested_device, host_hw)
    if effective == "cuda" and cuda_name:
        base = f"{cuda_name} ({vram_gb:.1f} GB VRAM)" if vram_gb is not None else cuda_name
        label = f"{base} (PyTorch not installed)"
    elif effective == "mps" and is_apple_silicon:
        label = f"Apple Silicon ({cpu_count} cores, MPS requires PyTorch)"
    else:
        label = f"CPU ({cpu_count} cores)"
    return {
        "requested_device": requested_device,
        "effective_device": effective,
        "label": label,
        "cuda_available": bool(cuda_name),
        "cuda_device_name": cuda_name,
        "cuda_sm_major": None,
        "cuda_sm_minor": None,
        "vram_gb": vram_gb,
        "mps_available": is_apple_silicon,
        "cpu_count": cpu_count,
        "torch_version": None,
    }


def _resolve_effective_device(requested: str, hw: dict[str, Any]) -> str:
    req = requested if requested in VALID_MODEL_DEVICES else "auto"
    if req == "cpu":
        return "cpu"
    if req == "cuda":
        if hw.get("cuda_available"):
            return "cuda"
        if hw.get("mps_available"):
            return "mps"
        return "cpu"
    if req == "mps":
        return "mps" if hw.get("mps_available") else "cpu"
    if hw.get("cuda_available"):
        return "cuda"
    if hw.get("mps_available"):
        return "mps"
    return "cpu"


def _hardware_label(hw: dict[str, Any], effective: str) -> str:
    if effective == "cpu":
        return f"CPU ({hw.get('cpu_count', os.cpu_count() or 1)} cores)"
    if effective == "cuda" and hw.get("cuda_available") and hw.get("cuda_device_name"):
        vram = hw.get("vram_gb")
        return f"{hw['cuda_device_name']} ({vram:.1f} GB VRAM)" if vram is not None else str(hw["cuda_device_name"])
    if effective == "mps" and hw.get("mps_available"):
        return f"Apple Silicon MPS ({hw.get('cpu_count', os.cpu_count() or 1)} cores)"
    return f"CPU ({hw.get('cpu_count', os.cpu_count() or 1)} cores)"


_VERSION_RE = re.compile(r"^\s*(\d+)(?:\.(\d+))?")


def _parse_version_tuple(ver: str | None) -> tuple[int, int] | None:
    if not ver:
        return None
    match = _VERSION_RE.match(str(ver))
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2)) if match.group(2) is not None else 0
    return (major, minor)


def _count_artifacts() -> int:
    try:
        from .artifacts import list_artifacts

        return len(list_artifacts())
    except Exception:
        return 0


def probe_capabilities(device: str = "auto", *, refresh: bool = False) -> dict[str, Any]:
    """Probe hardware, ``model-python`` readiness, per-tool status, and artifact count."""

    req_device = str(device).strip().lower() if device else "auto"
    if req_device not in VALID_MODEL_DEVICES:
        req_device = "auto"

    model_py = resolve_model_python()
    acq_root = acquired_models_root()
    cache_key = (
        req_device,
        str(model_py or ""),
        os.environ.get("ECOGYM_HOME", ""),
        os.environ.get("ECOGYM_MODEL_ARTIFACT_DIR", ""),
        os.environ.get(ACQUIRED_MODELS_DIR_ENV, ""),
        os.environ.get("HF_HUB_CACHE", ""),
        os.environ.get("HF_HOME", ""),
        "1" if (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")) else "0",
        os.environ.get("HF_TOKEN_PATH", ""),
    )
    now = time.monotonic()
    if not refresh:
        with _CAP_LOCK:
            hit = _CAP_CACHE.get(cache_key)
            if hit is not None and (now - hit[0]) < CAPABILITY_CACHE_TTL:
                copied = copy.deepcopy(hit[1])
                copied["artifact_count"] = _count_artifacts()
                return copied

    repos = sorted({spec.repo_id for spec in ALL_MODEL_TOOLS.values() if spec.repo_id})
    present: dict[str, bool] = {"numpy": True}
    cached_repos: dict[str, bool] = {}
    has_hf_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    chronos_ver: tuple[int, int] | None = None
    chronos_ver_str: str | None = None

    if model_py is not None:
        try:
            proc = subprocess.run(
                [str(model_py), "-c", _PROBE_SNIPPET, json.dumps(repos), str(acq_root)],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout.strip().splitlines()[-1])
                present = dict(parsed.get("present") or {})
                raw_hw = dict(parsed.get("hardware") or {})
                cached_repos = dict(parsed.get("cached_repos") or {})
                has_hf_token = bool(parsed.get("has_hf_token", has_hf_token))
                chronos_ver_str = raw_hw.get("chronos_version")
                chronos_ver = _parse_version_tuple(chronos_ver_str)
                effective = _resolve_effective_device(req_device, raw_hw)
                hardware = {
                    "requested_device": req_device,
                    "effective_device": effective,
                    "label": _hardware_label(raw_hw, effective),
                    "cuda_available": bool(raw_hw.get("cuda_available", False)),
                    "cuda_device_name": raw_hw.get("cuda_device_name"),
                    "cuda_sm_major": raw_hw.get("cuda_sm_major"),
                    "cuda_sm_minor": raw_hw.get("cuda_sm_minor"),
                    "vram_gb": raw_hw.get("vram_gb"),
                    "mps_available": bool(raw_hw.get("mps_available", False)),
                    "cpu_count": int(raw_hw.get("cpu_count") or os.cpu_count() or 1),
                    "torch_version": raw_hw.get("torch_version"),
                }
            else:
                hardware = _host_fallback_hardware(req_device)
        except Exception:
            hardware = _host_fallback_hardware(req_device)
    else:
        hardware = _host_fallback_hardware(req_device)

    for repo in repos:
        if not cached_repos.get(repo) and _has_acquired_model_weights(acq_root, repo):
            cached_repos[repo] = True

    model_runtime_ready = model_py is not None
    effective_device = str(hardware["effective_device"])
    cuda_available = bool(hardware["cuda_available"])
    cuda_sm = _cuda_sm_tuple(hardware)

    models_map: dict[str, dict[str, Any]] = {}
    ready_models: list[str] = []

    for model_id, spec in ALL_MODEL_TOOLS.items():
        missing = [pkg for pkg in spec.requires_packages if not present.get(pkg, False)]
        weights_cached: bool | None = cached_repos.get(spec.repo_id) if spec.repo_id else None
        sm_insufficient = (
            spec.min_cuda_sm is not None
            and effective_device == "cuda"
            and cuda_sm is not None
            and cuda_sm < spec.min_cuda_sm
        )

        if not spec.supported:
            status = "unsupported"
            reason = spec.unsupported_reason or f"{spec.name} is experimental and not yet supported"
            missing = []
        elif spec.builtin:
            status = "ready"
            reason = "Built-in NumPy trainer ready"
            missing = []
        elif spec.cuda_only and effective_device != "cuda":
            status = "cuda_only"
            reason = (
                f"Requires CUDA GPU (requested device is {effective_device})"
                if cuda_available
                else "Requires CUDA GPU (sLSTM kernel unavailable on non-CUDA backend)"
            )
            missing = []
        elif sm_insufficient:
            assert spec.min_cuda_sm is not None and cuda_sm is not None
            status = "unsupported"
            reason = (
                f"requires CUDA sm>={spec.min_cuda_sm[0]}.{spec.min_cuda_sm[1]}, "
                f"got sm_{cuda_sm[0]}{cuda_sm[1]}"
            )
            missing = []
        elif not model_runtime_ready:
            status = "missing_dep"
            reason = "model-python runtime not installed (run `ecogym setup --with-models`)"
            missing = [_IMPORT_NAME_TO_PIP.get(p, p) for p in spec.requires_packages]
        elif missing:
            status = "missing_dep"
            pip_names = [_IMPORT_NAME_TO_PIP.get(p, p) for p in missing]
            reason = f"Missing packages: {', '.join(pip_names)}"
            missing = pip_names
        elif model_id.startswith("chronos3_") and chronos_ver is not None and chronos_ver < (3, 0):
            status = "missing_dep"
            reason = f"Requires chronos-forecasting>=3.0 (installed {chronos_ver_str})"
            missing = ["chronos-forecasting>=3.0"]
        elif model_id.startswith("chronos2_") and chronos_ver is not None and chronos_ver < (2, 2):
            status = "missing_dep"
            reason = f"Requires chronos-forecasting>=2.2 (installed {chronos_ver_str})"
            missing = ["chronos-forecasting>=2.2"]
        elif model_id.startswith("chronos_bolt") and chronos_ver is not None and chronos_ver < (1, 4):
            status = "missing_dep"
            reason = f"Requires chronos-forecasting>=1.4 (installed {chronos_ver_str})"
            missing = ["chronos-forecasting>=1.4"]
        elif spec.gated and not weights_cached and not has_hf_token:
            status = "gated"
            reason = "HuggingFace gated checkpoint requires HF_TOKEN"
        elif spec.repo_id and not weights_cached and not spec.self_managed_weights:
            status = "uncached"
            reason = f"Packages installed; weights for {spec.repo_id} will download on first use"
        else:
            status = "ready"
            item_dev = "cpu" if (spec.builtin or "torch" not in spec.requires_packages) else effective_device
            reason = f"Ready on {item_dev}"

        if status == "ready":
            ready_models.append(model_id)

        if not spec.supported or sm_insufficient or (spec.cuda_only and effective_device != "cuda"):
            reported_device: str | None = None
        elif spec.builtin or "torch" not in spec.requires_packages:
            reported_device = "cpu"
        else:
            reported_device = effective_device

        models_map[model_id] = {
            **spec.to_dict(),
            "status": status,
            "reason": reason,
            "missing_packages": missing,
            "weights_cached": weights_cached,
            "device": reported_device,
        }

    groups = [
        {"id": gid, "label": glabel, "category": gcat, "models": [m for m in models_map.values() if m["group"] == gid]}
        for gid, glabel, gcat in GROUP_META
    ]

    operators_present = {
        mod: bool(present.get(mod, False))
        for mod in (
            "torch", "torchdiffeq", "lightgbm", "xgboost", "catboost",
            "sklearn", "scipy", "safetensors", "onnx", "onnxruntime",
            "huggingface_hub",
        )
    }
    acquired_frameworks = {
        fw_id: {
            **meta,
            "installed": bool(present.get(str(meta["import_module"]), False)),
        }
        for fw_id, meta in ACQUIRED_FRAMEWORK_ADAPTERS.items()
    }
    result = {
        "model_runtime_ready": model_runtime_ready,
        "model_python": str(model_py) if model_py is not None else None,
        "recommended_setup": "ecogym setup --with-models",
        "hardware": hardware,
        "profiles": list(MODEL_PROFILES.keys()),
        "operators_present": operators_present,
        "acquired_frameworks": acquired_frameworks,
        "artifact_count": _count_artifacts(),
        "groups": groups,
        "models": models_map,
        "ready_models": ready_models,
        "probed_at": datetime.now(UTC).isoformat(),
    }
    with _CAP_LOCK:
        _CAP_CACHE[cache_key] = (now, copy.deepcopy(result))
    return result


def check_model_tool(model_id: str, *, device: str = "auto", use_cache: bool = True) -> dict[str, Any]:
    """Run a real smoke check for one model tool in ``model-python`` (cached 10 minutes)."""

    req_device = str(device).strip().lower() if device else "auto"
    if req_device not in VALID_MODEL_DEVICES:
        req_device = "auto"

    spec = ALL_MODEL_TOOLS.get(model_id)
    now_iso = datetime.now(UTC).isoformat()
    if spec is None:
        return {
            "ok": False,
            "model_id": model_id,
            "name": model_id,
            "status": "unknown",
            "device": "cpu",
            "elapsed_ms": 0,
            "detail": "",
            "error": f"Unknown model tool {model_id!r}",
            "cached": False,
            "checked_at": now_iso,
        }
    if not spec.supported:
        return {
            "ok": False,
            "model_id": model_id,
            "name": spec.name,
            "status": "unsupported",
            "device": "cpu",
            "elapsed_ms": 0,
            "detail": "",
            "error": spec.unsupported_reason or f"Model tool {model_id!r} is experimental and not yet supported",
            "cached": False,
            "checked_at": now_iso,
        }
    if spec.cuda_only and req_device in ("cpu", "mps"):
        return {
            "ok": False,
            "model_id": model_id,
            "name": spec.name,
            "status": "cuda_only",
            "device": req_device,
            "elapsed_ms": 0,
            "detail": "",
            "error": f"Requires CUDA GPU (requested device is {req_device})",
            "cached": False,
            "checked_at": now_iso,
        }

    model_py = resolve_model_python()
    key = (model_id, req_device, str(model_py or ""))
    now_mono = time.monotonic()
    if use_cache:
        with _CHECK_LOCK:
            hit = _CHECK_CACHE.get(key)
            if hit is not None and (now_mono - hit[0]) < CHECK_CACHE_TTL:
                out = dict(hit[1])
                out["cached"] = True
                return out

    started = time.monotonic()
    if spec.builtin:
        result = _run_worker_smoke(Path(sys.executable), model_id, "cpu", spec)
    elif model_py is None:
        if spec.cuda_only and not _host_fallback_hardware(req_device).get("cuda_available"):
            result = {
                "ok": False,
                "model_id": model_id,
                "name": spec.name,
                "status": "cuda_only",
                "device": "cpu",
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "detail": "",
                "error": "Requires CUDA GPU (sLSTM kernel unavailable on non-CUDA backend)",
                "cached": False,
                "checked_at": now_iso,
            }
        else:
            result = {
                "ok": False,
                "model_id": model_id,
                "name": spec.name,
                "status": "missing_dep",
                "device": "cpu",
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "detail": "",
                "error": "model-python runtime not installed; run `ecogym setup --with-models`",
                "cached": False,
                "checked_at": now_iso,
            }
    else:
        result = _run_worker_smoke(model_py, model_id, req_device, spec)

    if result.get("ok"):
        with _CHECK_LOCK:
            _CHECK_CACHE[key] = (now_mono, dict(result))
    return result


def _run_worker_smoke(py_exe: Path, model_id: str, device: str, spec: ModelToolSpec) -> dict[str, Any]:
    started = time.monotonic()
    now_iso = datetime.now(UTC).isoformat()
    worker_path = Path(__file__).resolve().with_name("worker_main.py")
    try:
        proc = subprocess.run(
            [str(py_exe), str(worker_path), "--smoke", model_id, "--device", device],
            capture_output=True,
            text=True,
            timeout=90,
        )
        elapsed_ms = int((time.monotonic() - started) * 1000)
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if lines:
            try:
                parsed = json.loads(lines[-1])
                if isinstance(parsed, dict) and "ok" in parsed:
                    return {
                        "ok": bool(parsed.get("ok")),
                        "model_id": model_id,
                        "name": spec.name,
                        "status": str(parsed.get("status") or ("ready" if parsed.get("ok") else "error")),
                        "device": str(parsed.get("device") or device),
                        "elapsed_ms": elapsed_ms,
                        "detail": str(parsed.get("detail") or ""),
                        "error": parsed.get("error"),
                        "cached": False,
                        "checked_at": now_iso,
                    }
            except ValueError:
                pass
        err_msg = (proc.stderr or proc.stdout or f"worker exited with code {proc.returncode}").strip()[:500]
        return {
            "ok": False,
            "model_id": model_id,
            "name": spec.name,
            "status": "error",
            "device": device,
            "elapsed_ms": elapsed_ms,
            "detail": "",
            "error": err_msg,
            "cached": False,
            "checked_at": now_iso,
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "model_id": model_id,
            "name": spec.name,
            "status": "timeout",
            "device": device,
            "elapsed_ms": int((time.monotonic() - started) * 1000),
            "detail": "",
            "error": "Smoke probe timed out after 90s",
            "cached": False,
            "checked_at": now_iso,
        }
    except Exception as exc:
        return {
            "ok": False,
            "model_id": model_id,
            "name": spec.name,
            "status": "error",
            "device": device,
            "elapsed_ms": int((time.monotonic() - started) * 1000),
            "detail": "",
            "error": f"{type(exc).__name__}: {exc}",
            "cached": False,
            "checked_at": now_iso,
        }


def sandbox_worker_packages_from_catalog() -> dict[str, dict[str, str]]:
    """Derive sandbox-worker-callable package metadata dynamically from ``ACQUIRED_FRAMEWORK_ADAPTERS``.

    Single source of truth so ``acquire.py`` recognizes every catalog-advertised external framework
    adapter without duplicating package names outside ``catalog.py``.
    """

    out: dict[str, dict[str, str]] = {}
    for fw_id, meta in ACQUIRED_FRAMEWORK_ADAPTERS.items():
        if not isinstance(meta, dict):
            continue
        pkg = re.sub(r"[-_.]+", "-", str(meta.get("package") or "").strip().lower())
        imp = str(meta.get("import_module") or "").strip()
        if not pkg or not imp:
            continue
        family = "tsfm_foundation" if "tsfm" in str(fw_id).lower() else "deep_ts"
        out[pkg] = {"family": family, "import_module": imp}
    return out


try:
    from . import acquire as _acquire_sync_mod

    _acquire_sync_mod._SANDBOX_WORKER_PACKAGES.update(sandbox_worker_packages_from_catalog())
    _acquire_sync_mod._CATALOG_SANDBOX_SYNCED[0] = True
except Exception:
    pass


def catalog_ids_for_repo(repo_id: str) -> tuple[str, ...]:
    """Return supported catalog model IDs backed by HuggingFace ``repo_id`` (case-insensitive)."""

    target = str(repo_id or "").strip().lower()
    if not target:
        return ()
    return tuple(
        mid
        for mid, spec in ALL_MODEL_TOOLS.items()
        if spec.supported and spec.repo_id and spec.repo_id.strip().lower() == target
    )


__all__ = [
    "ACQUIRED_FRAMEWORK_ADAPTERS",
    "ALL_MODEL_TOOLS",
    "GENERIC_OPERATOR_PACKAGES",
    "GROUP_META",
    "MODEL_CATALOG",
    "MODEL_PROFILES",
    "MODEL_PROFILE_OPTIONAL_PACKAGES",
    "OPTIONAL_PRETRAINED_PACKAGES",
    "TRAINER_CATALOG",
    "ModelToolSpec",
    "catalog_ids_for_repo",
    "check_model_tool",
    "default_model_python_path",
    "invalidate_capability_cache",
    "model_runtime_optional_packages",
    "model_runtime_packages",
    "probe_capabilities",
    "resolve_model_python",
    "sandbox_worker_packages_from_catalog",
    "setup_model_runtime",
]
