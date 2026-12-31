"""Core Model-as-Tool engine package (episodes layer, numpy-only in host process).

Provides dual-mode configuration, open-source model/trainer catalog & capability probing,
content-addressed causal caching, pickle-free immutable model artifacts, resident model
worker brokerage, and the sandboxed ``ecogym_models`` client shim.
"""

from __future__ import annotations

from typing import Any

from .artifacts import (
    ALLOWED_WEIGHT_SUFFIXES,
    ARTIFACT_SCHEMA,
    BUNDLE_SCHEMA,
    FORBIDDEN_WEIGHT_SUFFIXES,
    MAX_STAGE_STANDALONE,
    MAX_TRAINER_SOURCE_BYTES,
    MODEL_TOOLS_MANIFEST_SCHEMA,
    MODEL_TOOLS_RELPATH,
    TRAINER_SOURCE_FILENAME,
    ArtifactError,
    ArtifactStore,
    _safe_rmtree_child,
    artifact_store_root,
    bundle_harness_with_artifacts,
    extract_model_tools_families,
    get_artifact,
    import_harness_bundle,
    list_artifacts,
    load_safetensors,
    load_weight_tensors,
    save_artifact,
    save_safetensors,
    scan_harness_model_tools,
    validate_model_tools_manifest,
    verify_artifact,
)
from .cache import CACHE_KINDS, ModelCache, canonical_hash, model_cache_root
from .catalog import (
    ALL_MODEL_TOOLS,
    GROUP_META,
    MODEL_CATALOG,
    MODEL_PROFILE_OPTIONAL_PACKAGES,
    MODEL_PROFILES,
    TRAINER_CATALOG,
    ModelToolSpec,
    check_model_tool,
    default_model_python_path,
    invalidate_capability_cache,
    model_runtime_optional_packages,
    model_runtime_packages,
    probe_capabilities,
    resolve_model_python,
    setup_model_runtime,
)
from .config import (
    VALID_MODEL_DEVICES,
    ModelToolsConfig,
    ModelToolsContext,
    canonical_model_tools_conditions,
    model_tools_digest,
    parse_id_tuple,
    preflight_model_tools,
    validate_model_tools_config,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BROKER_AUTH_FILE_ENV": ("broker", "BROKER_AUTH_FILE_ENV"),
    "BROKER_TOKEN_ENV": ("broker", "BROKER_TOKEN_ENV"),
    "BROKER_URL_ENV": ("broker", "BROKER_URL_ENV"),
    "INLINE_IPC_MAX_BYTES": ("broker", "INLINE_IPC_MAX_BYTES"),
    "IPC_DIRNAME": ("broker", "IPC_DIRNAME"),
    "ModelBroker": ("broker", "ModelBroker"),
    "get_model_broker": ("broker", "get_model_broker"),
    "has_active_model_broker_sessions": ("broker", "has_active_model_broker_sessions"),
    "recycle_global_broker_workers": ("broker", "recycle_global_broker_workers"),
    "shutdown_model_broker": ("broker", "shutdown_model_broker"),
    "verify_cross_batch_independence": ("broker", "verify_cross_batch_independence"),
    "write_broker_auth_file": ("broker", "write_broker_auth_file"),
    "JUDGE_IPC_DIR_ENV": ("client_shim", "JUDGE_IPC_DIR_ENV"),
    "JUDGE_RPC_ENV": ("client_shim", "JUDGE_RPC_ENV"),
    "JUDGE_SHIM_FILENAME": ("client_shim", "JUDGE_SHIM_FILENAME"),
    "generate_client_shim_source": ("client_shim", "generate_client_shim_source"),
    "install_judge_shim": ("client_shim", "install_judge_shim"),
    "install_pyshim": ("client_shim", "install_pyshim"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    from importlib import import_module

    module = import_module(f".{mod_name}", __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


__all__ = [
    "ALLOWED_WEIGHT_SUFFIXES",
    "ALL_MODEL_TOOLS",
    "ARTIFACT_SCHEMA",
    "BROKER_AUTH_FILE_ENV",
    "BROKER_TOKEN_ENV",
    "BROKER_URL_ENV",
    "BUNDLE_SCHEMA",
    "CACHE_KINDS",
    "FORBIDDEN_WEIGHT_SUFFIXES",
    "GROUP_META",
    "INLINE_IPC_MAX_BYTES",
    "IPC_DIRNAME",
    "JUDGE_IPC_DIR_ENV",
    "JUDGE_RPC_ENV",
    "JUDGE_SHIM_FILENAME",
    "MAX_STAGE_STANDALONE",
    "MAX_TRAINER_SOURCE_BYTES",
    "MODEL_CATALOG",
    "MODEL_PROFILES",
    "MODEL_PROFILE_OPTIONAL_PACKAGES",
    "MODEL_TOOLS_MANIFEST_SCHEMA",
    "MODEL_TOOLS_RELPATH",
    "TRAINER_CATALOG",
    "TRAINER_SOURCE_FILENAME",
    "VALID_MODEL_DEVICES",
    "ArtifactError",
    "ArtifactStore",
    "ModelBroker",
    "ModelCache",
    "ModelToolSpec",
    "ModelToolsConfig",
    "ModelToolsContext",
    "_safe_rmtree_child",
    "artifact_store_root",
    "bundle_harness_with_artifacts",
    "canonical_hash",
    "canonical_model_tools_conditions",
    "check_model_tool",
    "default_model_python_path",
    "extract_model_tools_families",
    "generate_client_shim_source",
    "get_artifact",
    "get_model_broker",
    "has_active_model_broker_sessions",
    "import_harness_bundle",
    "install_judge_shim",
    "install_pyshim",
    "invalidate_capability_cache",
    "list_artifacts",
    "load_safetensors",
    "load_weight_tensors",
    "model_cache_root",
    "model_runtime_optional_packages",
    "model_runtime_packages",
    "model_tools_digest",
    "parse_id_tuple",
    "preflight_model_tools",
    "probe_capabilities",
    "recycle_global_broker_workers",
    "resolve_model_python",
    "save_artifact",
    "save_safetensors",
    "scan_harness_model_tools",
    "setup_model_runtime",
    "shutdown_model_broker",
    "validate_model_tools_config",
    "validate_model_tools_manifest",
    "verify_artifact",
    "verify_cross_batch_independence",
    "write_broker_auth_file",
]
