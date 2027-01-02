#!/usr/bin/env python3
"""Resident model-tool worker executed inside ``model-python`` (or host Python for built-in CPU trainers).

Strictly self-contained (zero imports from ``ecogym.*``) so it runs cleanly inside any isolated
``model-python`` virtualenv. Speaks newline-delimited JSON on stdin/stdout (with OS fd 1 detached
to stderr so third-party native logs never corrupt the protocol) and exchanges tensors via
pickle-free ``.npz`` (``allow_pickle=False``) and SafeTensors files.

Domain-agnostic by construction: contains zero domain-specific identifiers or column assumptions.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import gc
import hashlib
import inspect
import json
import math
import os
import random
import re
import stat
import struct
import sys
import time
import traceback
import uuid
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

# worker_main.py runs standalone inside isolated model-python venvs without ecogym; keep fallback.
try:
    from ecogym.data.spec import canonical_role as _canonical_role  # type: ignore[import-not-found]
except ImportError:
    _FALLBACK_ROLE_SPLIT = re.compile(r"[^a-z0-9]+")
    _FALLBACK_ROLE_GROUPS: tuple[tuple[str, frozenset[str]], ...] = (
        ("audit", frozenset({
            "audit", "strata", "stratum", "outcome", "diagnostic", "diagnostics",
            "meta", "metadata", "eval", "evaluation",
        })),
        ("target", frozenset({"target", "targets", "response", "dependent"})),
        ("forecast", frozenset({
            "forecast", "forecasts", "forecasted", "prediction", "predictions", "predicted", "outlook", "nwp",
        })),
        ("action", frozenset({
            "action", "actions", "control", "controls", "controller", "actuator", "actuators",
            "setpoint", "setpoints", "intervention", "interventions", "treatment", "treatments",
            "command", "commands", "policy", "decision", "manipulation", "manipulated", "vip",
        })),
        ("calendar", frozenset({
            "calendar", "time", "temporal", "clock", "cyclical", "seasonal", "seasonality", "date",
        })),
        ("environment", frozenset({
            "environment", "environmental", "env", "weather", "forcing", "forcings", "driver", "drivers",
            "exogenous", "external", "ambient", "boundary", "climate", "meteo", "meteorological",
            "disturbance", "input", "inputs", "resource", "resources",
        })),
        ("state", frozenset({
            "state", "states", "status", "stock", "stocks", "inventory", "level", "levels",
            "sensor", "observation", "observations", "internal", "endogenous", "population",
            "composition", "static",
        })),
    )

    def _canonical_role(role: str | None) -> str:
        if role is None:
            return "other"
        raw = str(role).strip().lower()
        if not raw:
            return "other"
        tokens = frozenset(tok for tok in _FALLBACK_ROLE_SPLIT.split(raw) if tok)
        if not tokens:
            return "other"
        for canonical_name, group_tokens in _FALLBACK_ROLE_GROUPS:
            if tokens & group_tokens:
                return canonical_name
        return "other"

# Import shared pure-numpy/stdlib tabular, sequence & policy contract modules (works in ecogym & model venvs).
try:
    from ecogym.episodes.models import policy_contract as _policy_contract  # type: ignore[import-not-found]
    from ecogym.episodes.models import sequence_features as _sequence_features  # type: ignore[import-not-found]
    from ecogym.episodes.models import tabular_features as _tabular_features  # type: ignore[import-not-found]
except ImportError:
    _worker_dir = str(Path(__file__).resolve().parent)
    if _worker_dir not in sys.path:
        sys.path.insert(0, _worker_dir)
    import policy_contract as _policy_contract  # type: ignore[import-not-found]
    import sequence_features as _sequence_features  # type: ignore[import-not-found]
    import tabular_features as _tabular_features  # type: ignore[import-not-found]

# Headless worker: override notebook backends (e.g. Colab's matplotlib_inline) before third-party imports.
os.environ["MPLBACKEND"] = "Agg"

ALLOWED_WEIGHT_SUFFIXES = frozenset({".safetensors", ".cbm", ".ubj", ".lgb", ".onnx", ".npz"})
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

_MODEL_CACHE: dict[str, Any] = {}
_MODEL_DEVICE_USED: dict[str, str] = {}
_MODEL_DTYPE_USED: dict[str, str] = {}
_CHRONOS_FORCE_FP32_KEYS: set[str] = set()
_MODEL_HF_FALLBACK_INFO: dict[str, dict[str, Any]] = {}
_SESSIONS: dict[str, dict[str, Any]] = {}
_ARTIFACT_MODEL_LRU: collections.OrderedDict[tuple[Any, ...], dict[str, Any]] = collections.OrderedDict()
_ARTIFACT_LRU_MAX = 16


def _save_safetensors(path: Path, tensors: Mapping[str, np.ndarray], metadata: Mapping[str, str] | None = None) -> None:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = np.asarray(tensors[name])
        if arr.dtype == object:
            raise ValueError(f"object dtype tensor {name!r} is forbidden")
        dtype_name = arr.dtype.name
        if dtype_name not in _DTYPE_TO_ST:
            raise ValueError(f"unsupported SafeTensors dtype {dtype_name!r}")
        st_code, le_dt = _DTYPE_TO_ST[dtype_name]
        raw = np.ascontiguousarray(arr, dtype=le_dt).tobytes()
        end = offset + len(raw)
        header[str(name)] = {"dtype": st_code, "shape": list(arr.shape), "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as stream:
            stream.write(struct.pack("<Q", len(header_bytes)))
            stream.write(header_bytes)
            for chunk in chunks:
                stream.write(chunk)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def _load_safetensors(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"{path.name}: truncated SafeTensors file")
    header_len = struct.unpack("<Q", data[:8])[0]
    if header_len == 0 or 8 + header_len > len(data):
        raise ValueError(f"{path.name}: invalid SafeTensors header length")
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    meta = dict(header.get("__metadata__") or {})
    payload_start = 8 + header_len
    payload_len = len(data) - payload_start
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        np_dt = np.dtype(_ST_TO_DTYPE[info["dtype"]])
        lo, hi = info["data_offsets"]
        if lo < 0 or hi < lo or hi > payload_len:
            raise ValueError(f"{path.name}: invalid offsets for {name!r}")
        buf = memoryview(data)[payload_start + lo : payload_start + hi]
        tensors[name] = np.frombuffer(buf, dtype=np_dt).reshape(tuple(info["shape"])).copy()
    return tensors, meta


def _load_npz(path: str | Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with np.load(Path(path), allow_pickle=False) as loaded:
        for key in loaded.files:
            arr = loaded[key].copy()
            if arr.dtype == object:
                raise ValueError(f"object dtype array {key!r} is forbidden")
            out[key] = arr
    return out


def _save_npz(path: str | Path, arrays: Mapping[str, np.ndarray]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    clean = {}
    for k, v in arrays.items():
        arr = np.asarray(v)
        if arr.dtype == object:
            raise ValueError(f"object dtype array {k!r} is forbidden")
        clean[str(k)] = arr
    try:
        with tmp.open("wb") as stream:
            np.savez(stream, **clean)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def _resolve_device(requested: str = "auto") -> str:
    req = str(requested or "auto").strip().lower()
    if req == "cpu":
        return "cpu"
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return "cpu"
    if req in ("cuda", "gpu"):
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if req == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _clear_accelerator_cache() -> None:
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass


def _evict_torch_artifact_lru(*, clear_all: bool = False) -> bool:
    evicted = False
    for akey in list(_ARTIFACT_MODEL_LRU.keys()):
        entry = _ARTIFACT_MODEL_LRU.get(akey)
        if clear_all or (isinstance(entry, Mapping) and entry.get("uses_torch")):
            _ARTIFACT_MODEL_LRU.pop(akey, None)
            evicted = True
    return evicted


def _offload_gpu_sessions_to_cpu() -> bool:
    """Move any resident PyTorch session handles off GPU to CPU so VRAM is freed without losing handles."""

    offloaded = False

    def _offload_entry(ent: Any) -> bool:
        if not isinstance(ent, dict):
            return False
        changed = False
        dev = str(ent.get("device") or "cpu").strip().lower()
        net = ent.get("net")
        if net is not None and dev not in ("", "cpu") and hasattr(net, "to"):
            with contextlib.suppress(Exception):
                net.to("cpu")
                ent["device"] = "cpu"
                changed = True
        sub_models = ent.get("models")
        if isinstance(sub_models, list):
            sub_changed = False
            for sub in sub_models:
                if _offload_entry(sub):
                    sub_changed = True
            if sub_changed:
                ent["device"] = "cpu"
                changed = True
        return changed

    for sess in list(_SESSIONS.values()):
        if not isinstance(sess, Mapping):
            continue
        for entry in list(sess.values()):
            if _offload_entry(entry):
                offloaded = True
    return offloaded


def _release_model_cache(
    keep_prefix: str | None = None,
    *,
    keep_key: str | None = None,
    evict_torch_artifacts: bool = True,
    offload_gpu_sessions: bool = True,
) -> None:
    for key in list(_MODEL_CACHE.keys()):
        if keep_key is not None:
            if key != keep_key:
                _MODEL_CACHE.pop(key, None)
                _MODEL_DEVICE_USED.pop(key, None)
                _MODEL_DTYPE_USED.pop(key, None)
        elif keep_prefix is None or not key.startswith(keep_prefix):
            _MODEL_CACHE.pop(key, None)
            _MODEL_DEVICE_USED.pop(key, None)
            _MODEL_DTYPE_USED.pop(key, None)
    if keep_prefix is None and keep_key is None:
        _MODEL_DEVICE_USED.clear()
        _MODEL_DTYPE_USED.clear()
        _ARTIFACT_MODEL_LRU.clear()
    elif evict_torch_artifacts:
        _evict_torch_artifact_lru()
    if offload_gpu_sessions:
        _offload_gpu_sessions_to_cpu()
    _clear_accelerator_cache()


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if "out of memory" in msg or "cuda error: out of memory" in msg or "mps backend out of memory" in msg:
        return True
    try:
        import torch  # type: ignore[import-not-found]

        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    except Exception:
        pass
    return False


def _is_gated_hf_error(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    keywords = (
        "gated", "401", "403", "unauthorized", "forbidden", "hf_token",
        "authentication", "accept the license", "token is required", "cannot access gated repo",
    )
    return any(k in msg for k in keywords)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


_SCALAR_KWARG_TYPES: tuple[type[Any], ...] = (
    bool,
    int,
    float,
    str,
    np.bool_,
    np.integer,
    np.floating,
)

# Legitimate non-scalar kwargs accepted via **kwargs by third-party tabular estimators
# (e.g. GBDT monotone_constraints / interaction_constraints, PyTabKit RealMLP hidden_sizes,
# categorical feature lists, multi-metric eval_metric lists).
_ALLOWED_VAR_KW_NON_SCALAR_KEYS: frozenset[str] = frozenset({
    "monotone_constraints",
    "interaction_constraints",
    "hidden_sizes",
    "cat_features",
    "categorical_feature",
    "categorical_features_indices",
    "eval_metric",
    "feature_weights",
    "feature_types",
    "device_ids",
})

# Canonical EcoGym reserved/control/metadata config keys injected by evolver.py, broker.py,
# tabular_features.py, sequence_features.py, policy_contract.py, and worker_main.py.
# Kept intact on EcoGym's own `config` dict for policy compilation, split/embargo logic,
# budgeting, and artifact manifest provenance, but ALWAYS stripped before dispatching kwargs
# to ANY third-party estimator constructor (LGBMRegressor, XGBRegressor, CatBoostRegressor,
# TabICLRegressor, TabPFNRegressor, PyTabKit TabM/RealMLP).
_ECOGYM_TABULAR_META_KEYS: frozenset[str] = frozenset({
    # Causal / action policy & control masking keys
    "action_policy",
    "action_policy_enforced",
    "compiled_policy_proof",
    "action_monotonicity",
    "auto_action_monotonicity",
    "action_feature_indices",
    "action_future_indices",
    "control_blind",
    "control_blind_omitted_future",
    "control_mask",
    "control_head_active",
    "blinded_future_indices",
    "input_mask",
    "monotone_signs",
    "per_target_masked_indices",
    "per_target_input_masks",
    "per_target_monotone_signs",
    "sequence_action_monotonicity",
    "sequence_action_policy_compilable",
    "two_stage_orthogonal",
    "context_conditioned_control",
    "cf_loss_weight",
    "cf_margin",
    # Target / feature schema / one-hot / cadence / regime metadata keys
    "target_onehot_names",
    "target_onehot_indices",
    "oh_mean",
    "oh_std",
    "shared_targets",
    "shared_exog",
    "shared_future_columns",
    "trained_targets",
    "trained_horizons",
    "trained_max_horizon",
    "targets",
    "horizons",
    "slot_future_names",
    "future_channel_metadata",
    "future_columns",
    "future_covariates",
    "future_specs",
    "future_pairings",
    "future_tensor_mode",
    "known_future_columns",
    "exog_columns",
    "action_future_slots",
    "env_future_slots",
    "role_buckets",
    "role_future_slots",
    "role_semantic_exog",
    "role_semantic_future",
    "tabular_feature_version",
    "sequence_feature_version",
    "feature_dim",
    "feature_kind",
    "column_agnostic",
    "include_target_identity",
    "identity_preserved",
    "expected_input_cols",
    "horizons_first",
    "strip_action_from_exog",
    "has_seasonal_features",
    "per_task_season",
    "global_target_scale",
    "target_scales",
    "exog_med",
    "exog_std",
    "exog_col_stats",
    "exog_col_stats_by_task",
    "future_col_stats",
    "future_col_stats_by_task",
    "season_steps_by_task",
    "seasonal_horizons",
    "seasonal_horizons_by_season",
    "seasonal_horizons_by_task",
    "regime_step",
    "regime_key",
    "regime_keys",
    "regime_summary",
    "heterogeneous_regimes",
    "step_seconds",
    "season_steps",
    "use_seasonal",
    "spec",
    "feature_schema",
    "kept_cols",
    "arch_cfg",
    "col_arch_cfgs",
    "in_features",
    "out_dim",
    "n_outputs",
    "n_targets",
    "n_exog",
    "n_exog_ctx",
    "n_fut",
    "output_kind",
    "output_layout",
    "train_target_std",
    # Split / embargo / budgeting / orchestration / sequence-adapter metadata keys
    "series_slices",
    "series_partitions",
    "partitions",
    "partitioned",
    "split_indices",
    "early_stopping",
    "embargo",
    "max_seconds",
    "time_budget_seconds",
    "refit_full",
    "use_cosine_lr",
    "seed",
    "trainer",
    "output_dir",
    "lookback",
    "context_length",
    "future_hidden_dim",
    "future_linear_l2",
    "allow_short_panel_sequence",
    "allow_short_segmented_panel",
    "allow_cross_cadence_pooling",
    "reject_cross_cadence_pooling",
    "cross_cadence_policy",
    "enforce_panel_feasibility",
    "per_series_standardize",
    "per_series_standardized",
    "local_scale_floor",
    "predict_residuals",
    "use_known_future",
    "use_raw_history",
    "channel_independent",
    "univariate_only",
    "generic_probe",
    "input_mode",
    "onnx_use_cuda",
    "_train_dedup_key",
})

# Additional EcoGym/neural config keys valid for PyTabKit or builtin neural trainers
# (e.g. `val_fraction` is accepted natively by PyTabKit and EcoGym's `_embargo_val_split`),
# but NEVER valid kwargs for GBDT / TabICL / TabPFN constructors.
_ECOGYM_NON_PYTABKIT_STRIP_KEYS: frozenset[str] = _ECOGYM_TABULAR_META_KEYS | frozenset({
    "val_fraction",
    "epochs",
    "n_epochs",
    "k_ensemble",
    "hidden_dim",
    "n_blocks",
    "patience",
    "lr",
    "weight_decay",
    "l2",
    "steps",
})


def _is_safe_var_kw_value(
    key: str,
    val: Any,
    *,
    allow_non_scalar: frozenset[str] = _ALLOWED_VAR_KW_NON_SCALAR_KEYS,
) -> bool:
    """Return True iff ``val`` is safe to pass via ``**kwargs`` to a third-party estimator."""

    if val is None or isinstance(val, _SCALAR_KWARG_TYPES):
        return True
    if key not in allow_non_scalar:
        return False
    if key == "monotone_constraints":
        if isinstance(val, (list, tuple)):
            return all(
                isinstance(item, (int, np.integer)) and not isinstance(item, bool)
                for item in val
            )
        if isinstance(val, Mapping):
            return all(
                isinstance(k, str) and isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                for k, v in val.items()
            )
        return False
    if key == "hidden_sizes":
        return isinstance(val, (list, tuple)) and all(
            isinstance(item, (int, np.integer)) and not isinstance(item, bool)
            for item in val
        )
    if key == "interaction_constraints":
        return isinstance(val, (list, tuple)) and all(
            isinstance(grp, (list, tuple))
            and all(
                isinstance(item, (int, np.integer, str)) and not isinstance(item, bool)
                for item in grp
            )
            for grp in val
        )
    if isinstance(val, (list, tuple)):
        return all(
            isinstance(item, (int, float, str, np.integer, np.floating)) and not isinstance(item, bool)
            for item in val
        )
    return False


def _strip_ecogym_estimator_kwargs(
    config: Mapping[str, Any],
    *,
    strip_keys: frozenset[str] = _ECOGYM_NON_PYTABKIT_STRIP_KEYS,
) -> dict[str, Any]:
    """Return a shallow copy of ``config`` with EcoGym control/metadata keys removed for third-party dispatch."""

    return {k: v for k, v in config.items() if k not in strip_keys}


def _extract_explicit_named_params(fn: Any, *, drop_self: bool = False) -> tuple[set[str], bool]:
    """Inspect ``fn`` and return ``(explicit_keyword_param_names, has_var_keyword)``."""

    params = inspect.signature(fn).parameters
    explicit: set[str] = set()
    has_var_kw = False
    for idx, (pname, p) in enumerate(params.items()):
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
            continue
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            if drop_self and idx == 0 and pname in ("self", "cls"):
                continue
            explicit.add(pname)
    return explicit, has_var_kw


def _filter_callable_kwargs(
    fn: Any,
    desired: Mapping[str, Any],
    *,
    strip_keys: frozenset[str] = _ECOGYM_TABULAR_META_KEYS,
    allow_non_scalar: frozenset[str] = _ALLOWED_VAR_KW_NON_SCALAR_KEYS,
    drop_self: bool = False,
) -> dict[str, Any]:
    """Filter ``desired`` kwargs for ``fn``, blocking EcoGym meta keys and unexpected non-scalars.

    Even when ``fn`` accepts ``**kwargs`` (``VAR_KEYWORD``) — such as ``LGBMRegressor`` and
    ``XGBRegressor`` — keys in ``strip_keys`` are NEVER forwarded, and values not matching an
    explicit named parameter are forwarded ONLY when scalar or explicitly allowlisted.
    """

    try:
        explicit, has_var_kw = _extract_explicit_named_params(fn, drop_self=drop_self)
        if has_var_kw:
            return {
                k: v
                for k, v in desired.items()
                if k not in strip_keys
                and (
                    k in explicit
                    or _is_safe_var_kw_value(k, v, allow_non_scalar=allow_non_scalar)
                )
            }
        return {k: v for k, v in desired.items() if k not in strip_keys and k in explicit}
    except Exception:
        return {
            k: v
            for k, v in desired.items()
            if k not in strip_keys and _is_safe_var_kw_value(k, v, allow_non_scalar=allow_non_scalar)
        }


def _filter_init_kwargs(
    cls: Any,
    desired: Mapping[str, Any],
    *,
    strip_keys: frozenset[str] = _ECOGYM_TABULAR_META_KEYS,
    allow_non_scalar: frozenset[str] = _ALLOWED_VAR_KW_NON_SCALAR_KEYS,
) -> dict[str, Any]:
    if isinstance(cls, type):
        try:
            explicit, has_var_kw = _extract_explicit_named_params(cls, drop_self=False)
            if has_var_kw:
                # Collect explicit named params from parent __init__ methods (e.g. XGBRegressor -> XGBModel)
                # while subclasses forward **kwargs up the MRO.
                for base in cls.__mro__[1:]:
                    if base is object:
                        break
                    base_init = base.__dict__.get("__init__")
                    if base_init is None:
                        continue
                    try:
                        b_exp, b_var_kw = _extract_explicit_named_params(base_init, drop_self=True)
                    except Exception:
                        break
                    explicit |= b_exp
                    if not b_var_kw:
                        break
                return {
                    k: v
                    for k, v in desired.items()
                    if k not in strip_keys
                    and (
                        k in explicit
                        or _is_safe_var_kw_value(k, v, allow_non_scalar=allow_non_scalar)
                    )
                }
            return {k: v for k, v in desired.items() if k not in strip_keys and k in explicit}
        except Exception:
            pass
    return _filter_callable_kwargs(
        getattr(cls, "__init__", cls) if isinstance(cls, type) else cls,
        desired,
        strip_keys=strip_keys,
        allow_non_scalar=allow_non_scalar,
        drop_self=isinstance(cls, type),
    )


def _filter_factory_kwargs(
    factory: Any,
    cls: Any,
    desired: Mapping[str, Any],
    *,
    strip_keys: frozenset[str] = _ECOGYM_TABULAR_META_KEYS,
    allow_non_scalar: frozenset[str] = _ALLOWED_VAR_KW_NON_SCALAR_KEYS,
) -> dict[str, Any]:
    try:
        f_explicit, f_has_var_kw = _extract_explicit_named_params(factory, drop_self=False)
        if f_has_var_kw:
            init_fn = getattr(cls, "__init__", None)
            if init_fn is not None and init_fn is not object.__init__:
                return _filter_init_kwargs(
                    cls,
                    desired,
                    strip_keys=strip_keys,
                    allow_non_scalar=allow_non_scalar,
                )
            return {
                k: v
                for k, v in desired.items()
                if k not in strip_keys
                and (
                    k in f_explicit
                    or _is_safe_var_kw_value(k, v, allow_non_scalar=allow_non_scalar)
                )
            }
        return {k: v for k, v in desired.items() if k not in strip_keys and k in f_explicit}
    except Exception:
        return {
            k: v
            for k, v in desired.items()
            if k not in strip_keys and _is_safe_var_kw_value(k, v, allow_non_scalar=allow_non_scalar)
        }


def _disable_cross_learning_kwargs(pipe: Any, fn: Any) -> dict[str, Any]:
    candidates = ("cross_learning", "predict_batches_jointly", "joint_prediction", "use_cross_learning")
    found: set[str] = set()
    accepts_var_kw = False
    for target in (fn, getattr(pipe, "predict", None)):
        if target is None:
            continue
        try:
            params = inspect.signature(target).parameters
        except (TypeError, ValueError):
            continue
        for param in params.values():
            if target is fn and param.kind == inspect.Parameter.VAR_KEYWORD:
                accepts_var_kw = True
        for name in candidates:
            if name in params:
                found.add(name)
    if not found and accepts_var_kw:
        found.add("cross_learning")
    return {name: False for name in sorted(found)}


def _perturb_tsfm_item(item: Any, delta: float = 1000.0) -> Any:
    if isinstance(item, dict):
        out = {}
        for k, v in item.items():
            if k == "target":
                arr = np.asarray(v, dtype=np.float32).copy()
                out[k] = np.where(np.isfinite(arr), arr + delta, arr)
            elif isinstance(v, np.ndarray):
                arr = v.astype(np.float32, copy=True)
                out[k] = np.where(np.isfinite(arr), arr + delta, arr).astype(np.float32)
            elif isinstance(v, dict):
                out[k] = {
                    ck: np.where(np.isfinite(cv), np.asarray(cv, dtype=np.float32) + delta, cv).astype(np.float32)
                    for ck, cv in v.items()
                }
            else:
                out[k] = copy.deepcopy(v)
        return out
    if isinstance(item, np.ndarray):
        arr = item.copy()
        return np.where(np.isfinite(arr), arr + delta, arr)
    return copy.deepcopy(item)


def _enforce_cross_batch_independence(
    items: Sequence[Any],
    run_chunk: Callable[[Sequence[Any], int], np.ndarray],
    requested_batch_size: int,
    *,
    tol: float = 1e-5,
) -> tuple[int, float]:
    """Adversarial 2-sample batch-perturbation check guaranteeing zero cross-origin coupling."""

    bs = max(1, int(requested_batch_size))
    if bs <= 1 or len(items) < 2:
        return 1, 0.0
    try:
        out_a = np.asarray(run_chunk([items[0], items[1]], 2), dtype=np.float64)
        out_b = np.asarray(run_chunk([items[0], _perturb_tsfm_item(items[1])], 2), dtype=np.float64)
    except RuntimeError as exc:
        if _is_oom_error(exc):
            _clear_accelerator_cache()
            return 1, 0.0
        raise
    if (
        out_a.shape[0] < 1
        or out_b.shape[0] < 1
        or out_a[0].shape != out_b[0].shape
        or not np.array_equal(np.isnan(out_a[0]), np.isnan(out_b[0]))
        or not np.array_equal(np.isfinite(out_a[0]), np.isfinite(out_b[0]))
    ):
        return 1, float("inf")
    diff = np.abs(out_a[0] - out_b[0])
    max_diff = float(np.nanmax(diff)) if np.any(np.isfinite(diff)) else float("inf")
    scale = max(1.0, float(np.nanmax(np.abs(out_a[0])))) if np.any(np.isfinite(out_a[0])) else 1.0
    if not math.isfinite(max_diff) or max_diff > tol * scale:
        return 1, max_diff
    return bs, max_diff


def _run_batched_with_oom_backoff(
    items: Sequence[Any],
    run_chunk: Callable[[Sequence[Any], int], list[np.ndarray] | np.ndarray],
    initial_batch_size: int,
) -> list[np.ndarray]:
    n = len(items)
    bs = max(1, int(initial_batch_size))
    results: list[np.ndarray] = []
    pos = 0
    while pos < n:
        end = min(n, pos + bs)
        chunk = items[pos:end]
        try:
            out = run_chunk(chunk, bs)
            if isinstance(out, np.ndarray):
                results.extend([out[i] for i in range(out.shape[0])])
            else:
                results.extend(list(out))
            pos = end
        except RuntimeError as exc:
            if _is_oom_error(exc) and bs > 1:
                _clear_accelerator_cache()
                bs = max(1, bs // 2)
                continue
            raise
    return results


def _causal_impute_1d(seq: np.ndarray, fallback: float) -> np.ndarray:
    out = np.asarray(seq, dtype=np.float64).copy()
    if out.size == 0 or np.all(np.isfinite(out)):
        return out
    fb = float(fallback) if math.isfinite(float(fallback)) else 0.0
    fin = np.flatnonzero(np.isfinite(out))
    if fin.size == 0:
        out[:] = fb
        return out
    first_fin = int(fin[0])
    if first_fin > 0:
        out[:first_fin] = fb
    for i in range(first_fin + 1, out.size):
        if not np.isfinite(out[i]):
            out[i] = out[i - 1]
    return out


def _clock_harmonics(steps: np.ndarray, season_steps: int = 24) -> np.ndarray:
    period = max(2.0, float(season_steps))
    phase = np.asarray(steps, dtype=np.float64) % period
    ang1 = 2.0 * np.pi * phase / period
    ang2 = 4.0 * np.pi * phase / period
    return np.stack([np.sin(ang1), np.cos(ang1), np.sin(ang2), np.cos(ang2)], axis=-1)


def _fit_tabular_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(x, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp = np.where(np.isfinite(x), x, med[None, :])
    mean = np.mean(imp, axis=0)
    std = np.std(imp, axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    return med, mean, std


def _apply_tabular_scaler(x: np.ndarray, med: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    imp = np.where(np.isfinite(x), x, med[None, :])
    return np.clip((imp - mean[None, :]) / std[None, :], -20.0, 20.0)


class BuiltinRidgeMLPModel:
    """Pure-NumPy regularized Ridge + single-hidden-layer tanh residual MLP regressor."""

    def __init__(
        self,
        *,
        l2: float = 1.0,
        hidden_dim: int = 24,
        steps: int = 80,
        lr: float = 0.03,
        seed: int = 0,
    ) -> None:
        self.l2 = float(max(1e-6, l2))
        self.hidden_dim = int(max(4, min(128, hidden_dim)))
        self.steps = int(max(0, min(500, steps)))
        self.lr = float(max(1e-4, lr))
        self.seed = int(seed)
        self.tensors: dict[str, np.ndarray] = {}

    def fit(
        self,
        x_raw: np.ndarray,
        y_raw: np.ndarray,
        *,
        monotone_signs: np.ndarray | Sequence[Any] | None = None,
        allow_partial_y: bool = False,
        fallback_y: np.ndarray | Sequence[float] | None = None,
    ) -> dict[str, float]:
        x = np.asarray(x_raw, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        y = np.asarray(y_raw, dtype=np.float64)
        was_1d = y.ndim == 1
        if was_1d:
            y = y[:, None]

        valid_rows = np.any(np.isfinite(y), axis=1) if allow_partial_y else np.all(np.isfinite(y), axis=1)
        if not np.any(valid_rows):
            raise ValueError("y_train has no finite target rows")
        x = x[valid_rows]
        y = y[valid_rows]

        n, f = x.shape
        o = y.shape[1]
        med, mean, std = _fit_tabular_scaler(x)
        z = _apply_tabular_scaler(x, med, mean, std)

        has_partial_y = bool(allow_partial_y and not np.all(np.isfinite(y)))
        fb_vec = np.zeros(o, dtype=np.float64)
        if fallback_y is not None:
            raw_fb = np.asarray(fallback_y, dtype=np.float64).reshape(-1)
            for k in range(min(o, raw_fb.size)):
                if math.isfinite(float(raw_fb[k])):
                    fb_vec[k] = float(raw_fb[k])

        mono_mat: np.ndarray | None = None
        if monotone_signs is not None:
            raw_m = np.asarray(monotone_signs, dtype=np.int64)
            if raw_m.ndim == 1 and raw_m.shape[0] == f:
                mono_mat = np.broadcast_to(raw_m[:, None], (f, o)).copy()
            elif raw_m.ndim == 2 and raw_m.shape == (f, o):
                mono_mat = raw_m.copy()
            elif raw_m.ndim == 2 and raw_m.shape == (o, f):
                mono_mat = raw_m.T.copy()
            if mono_mat is not None and not np.any(mono_mat != 0):
                mono_mat = None

        z_aug = np.hstack([z, np.ones((n, 1), dtype=np.float64)])
        reg = np.eye(f + 1, dtype=np.float64) * self.l2
        reg[-1, -1] = 1e-8

        if not has_partial_y:
            y_mean = np.mean(y, axis=0)
            y_std = np.std(y, axis=0)
            y_std = np.where(y_std > 1e-8, y_std, 1.0)
            yn = (y - y_mean[None, :]) / y_std[None, :]
            y_mask = np.ones((n, o), dtype=np.float64)

            wb = np.linalg.solve(z_aug.T @ z_aug + reg, z_aug.T @ yn)
            ridge_w = wb[:f, :]
            ridge_b = wb[f, :]
            if mono_mat is not None:
                # Projected coordinate descent on the strictly convex Ridge objective so signed (+1/-1)
                # constraints hold globally with zero sign violations.
                ztz = z.T @ z + np.eye(f, dtype=np.float64) * self.l2
                diag = np.maximum(np.diag(ztz), 1e-8)
                for k in range(o):
                    wk = ridge_w[:, k].copy()
                    bk = float(ridge_b[k])
                    mk = mono_mat[:, k]
                    for j in range(f):
                        if mk[j] > 0:
                            wk[j] = max(0.0, float(wk[j]))
                        elif mk[j] < 0:
                            wk[j] = min(0.0, float(wk[j]))
                    for _it in range(40):
                        bk = float(np.mean(yn[:, k] - z @ wk))
                        zty = z.T @ (yn[:, k] - bk)
                        for j in range(f):
                            r_j = float(zty[j] - (ztz[j] @ wk - ztz[j, j] * wk[j])) / float(diag[j])
                            if mk[j] > 0:
                                r_j = max(0.0, r_j)
                            elif mk[j] < 0:
                                r_j = min(0.0, r_j)
                            wk[j] = r_j
                    ridge_w[:, k] = wk
                    ridge_b[k] = float(np.mean(yn[:, k] - z @ wk))
        else:
            y_mask = np.isfinite(y).astype(np.float64)
            y_mean = np.empty(o, dtype=np.float64)
            y_std = np.ones(o, dtype=np.float64)
            yn = np.zeros((n, o), dtype=np.float64)
            ridge_w = np.zeros((f, o), dtype=np.float64)
            ridge_b = np.zeros(o, dtype=np.float64)
            for k in range(o):
                ok_k = y_mask[:, k] > 0.5
                if not np.any(ok_k):
                    y_mean[k] = fb_vec[k]
                    y_std[k] = 1.0
                    continue
                yk_fin = y[ok_k, k]
                ym_k = float(np.mean(yk_fin))
                ys_k = float(np.std(yk_fin))
                y_mean[k] = ym_k if math.isfinite(ym_k) else fb_vec[k]
                y_std[k] = ys_k if (math.isfinite(ys_k) and ys_k > 1e-8) else 1.0
                yn_k = (yk_fin - y_mean[k]) / y_std[k]
                yn[ok_k, k] = yn_k
                zk_aug = z_aug[ok_k]
                wb_k = np.linalg.solve(zk_aug.T @ zk_aug + reg, zk_aug.T @ yn_k)
                wk = wb_k[:f].copy()
                bk = float(wb_k[f])
                if mono_mat is not None and np.any(mono_mat[:, k] != 0):
                    zk = z[ok_k]
                    ztz_k = zk.T @ zk + np.eye(f, dtype=np.float64) * self.l2
                    diag_k = np.maximum(np.diag(ztz_k), 1e-8)
                    mk = mono_mat[:, k]
                    for j in range(f):
                        if mk[j] > 0:
                            wk[j] = max(0.0, float(wk[j]))
                        elif mk[j] < 0:
                            wk[j] = min(0.0, float(wk[j]))
                    for _it in range(40):
                        bk = float(np.mean(yn_k - zk @ wk))
                        zty_k = zk.T @ (yn_k - bk)
                        for j in range(f):
                            r_j = float(zty_k[j] - (ztz_k[j] @ wk - ztz_k[j, j] * wk[j])) / float(diag_k[j])
                            if mk[j] > 0:
                                r_j = max(0.0, r_j)
                            elif mk[j] < 0:
                                r_j = min(0.0, r_j)
                            wk[j] = r_j
                    bk = float(np.mean(yn_k - zk @ wk))
                ridge_w[:, k] = wk
                ridge_b[k] = bk

        ridge_pred = z @ ridge_w + ridge_b[None, :]
        resid = np.where(y_mask > 0.5, yn - ridge_pred, 0.0)
        mask_denom = max(1.0, float(np.sum(y_mask)))

        rng = np.random.default_rng(self.seed)
        h = self.hidden_dim
        w1 = rng.normal(0.0, 1.0 / math.sqrt(max(f, 1)), size=(f, h)).astype(np.float64)
        mlp_row_mask = (
            np.where(np.any(mono_mat != 0, axis=1), 0.0, 1.0)[:, None] if mono_mat is not None else None
        )
        if mlp_row_mask is not None:
            w1 *= mlp_row_mask
        b1 = np.zeros(h, dtype=np.float64)
        w2 = np.zeros((h, o), dtype=np.float64)
        b2 = np.zeros(o, dtype=np.float64)
        alpha = np.array([0.0], dtype=np.float64)

        if self.steps > 0 and n >= 8 and (mlp_row_mask is None or float(np.sum(mlp_row_mask)) > 0.0):
            wd = 1e-2
            for _ in range(self.steps):
                act = np.tanh(z @ w1 + b1[None, :])
                out = act @ w2 + b2[None, :]
                err = (out - resid) * y_mask
                scale = 2.0 / mask_denom
                g_out = err * scale
                g_w2 = act.T @ g_out + wd * w2
                g_b2 = np.sum(g_out, axis=0)
                g_act = g_out @ w2.T
                g_pre = g_act * (1.0 - act * act)
                g_w1 = z.T @ g_pre + wd * w1
                if mlp_row_mask is not None:
                    g_w1 *= mlp_row_mask
                g_b1 = np.sum(g_pre, axis=0)
                w2 -= self.lr * np.clip(g_w2, -5.0, 5.0)
                b2 -= self.lr * np.clip(g_b2, -5.0, 5.0)
                w1 -= self.lr * np.clip(g_w1, -5.0, 5.0)
                if mlp_row_mask is not None:
                    w1 *= mlp_row_mask
                b1 -= self.lr * np.clip(g_b1, -5.0, 5.0)
            mlp_out = np.tanh(z @ w1 + b1[None, :]) @ w2 + b2[None, :]
            mse_ridge = float(np.sum(((yn - ridge_pred) ** 2) * y_mask) / mask_denom)
            mse_comb = float(np.sum(((yn - (ridge_pred + 0.5 * mlp_out)) ** 2) * y_mask) / mask_denom)
            alpha[0] = 0.5 if mse_comb < mse_ridge else 0.0

        self.tensors = {
            "feat_median": med.astype(np.float64),
            "feat_mean": mean.astype(np.float64),
            "feat_std": std.astype(np.float64),
            "y_mean": y_mean.astype(np.float64),
            "y_std": y_std.astype(np.float64),
            "ridge_w": ridge_w.astype(np.float64),
            "ridge_b": ridge_b.astype(np.float64),
            "mlp_w1": w1.astype(np.float64),
            "mlp_b1": b1.astype(np.float64),
            "mlp_w2": w2.astype(np.float64),
            "mlp_b2": b2.astype(np.float64),
            "mlp_alpha": alpha.astype(np.float64),
            "is_1d": np.array([1 if was_1d else 0], dtype=np.int64),
        }
        pred_train = self.predict(x)
        pred_2d = pred_train[:, None] if pred_train.ndim == 1 else pred_train
        diff_fin = np.where(y_mask > 0.5, pred_2d - np.where(y_mask > 0.5, y, 0.0), 0.0)
        rmse = float(np.sqrt(np.sum((diff_fin ** 2) * y_mask) / mask_denom))
        return {
            **({"train_rmse": rmse} if math.isfinite(rmse) else {}),
            "n_samples": float(n),
            "n_features": float(f),
        }

    @classmethod
    def from_tensors(cls, tensors: Mapping[str, np.ndarray]) -> BuiltinRidgeMLPModel:
        obj = cls()
        obj.tensors = {k: np.asarray(v) for k, v in tensors.items()}
        return obj

    def predict(self, x_raw: np.ndarray) -> np.ndarray:
        t = self.tensors
        x = np.asarray(x_raw, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        z = _apply_tabular_scaler(x, t["feat_median"], t["feat_mean"], t["feat_std"])
        pred_n = z @ t["ridge_w"] + t["ridge_b"][None, :]
        alpha = float(t["mlp_alpha"][0])
        if alpha != 0.0:
            mlp_out = np.tanh(z @ t["mlp_w1"] + t["mlp_b1"][None, :]) @ t["mlp_w2"] + t["mlp_b2"][None, :]
            pred_n = pred_n + alpha * mlp_out
        pred = pred_n * t["y_std"][None, :] + t["y_mean"][None, :]
        if int(t["is_1d"][0]) == 1:
            return pred[:, 0]
        return pred


def _extract_future_window(
    future_arr: np.ndarray,
    origin_idx: int,
    horizons: Sequence[int],
) -> np.ndarray:
    """Extract a ``(len(horizons), n_fut)`` known-future matrix at ``origin_idx``."""

    h_list = [int(h) for h in horizons]
    n_h = len(h_list)
    max_h = max(h_list)
    if future_arr.ndim == 3:
        row = future_arr[origin_idx]  # (H_fut, F)
        h_fut = row.shape[0]
        if h_fut >= max_h:
            return np.asarray(np.stack([row[h - 1] for h in h_list], axis=0), dtype=np.float64)
        if h_fut == n_h:
            return np.asarray(row, dtype=np.float64)
        return np.asarray(np.stack([row[min(h - 1, h_fut - 1)] for h in h_list], axis=0), dtype=np.float64)
    if future_arr.ndim == 2:
        return np.asarray(np.stack([future_arr[origin_idx + h] for h in h_list], axis=0), dtype=np.float64)
    raise ValueError(f"future array must be 2D (T, F) or 3D (T, H, F), got shape {future_arr.shape}")


def _align_future_columns(
    arr: np.ndarray,
    trained_cols: Sequence[str],
    req_cols: Sequence[str],
) -> np.ndarray:
    if not trained_cols or not req_cols:
        return arr
    t_cols = [str(c) for c in trained_cols]
    r_cols = [str(c) for c in req_cols]
    if r_cols == t_cols:
        return arr
    if len(r_cols) != arr.shape[-1]:
        return arr
    idx_map = {name: idx for idx, name in enumerate(r_cols)}
    if all(name in idx_map for name in t_cols):
        order = [idx_map[name] for name in t_cols]
        return np.take(arr, order, axis=-1)
    return arr


def _normalize_predict_future(
    future: np.ndarray | None,
    horizons: Sequence[int],
    n_fut: int,
    fut_med: np.ndarray,
    fut_mean: np.ndarray,
    fut_std: np.ndarray,
    *,
    trained_cols: Sequence[str] = (),
    req_cols: Sequence[str] = (),
) -> np.ndarray:
    h_list = [int(h) for h in horizons]
    n_h = len(h_list)
    if n_fut <= 0:
        return np.zeros((n_h, 0), dtype=np.float64)
    if future is None:
        return np.zeros((n_h, n_fut), dtype=np.float64)
    arr = np.asarray(future, dtype=np.float64)
    if arr.ndim == 3:
        if arr.shape[0] == 0:
            return np.zeros((n_h, n_fut), dtype=np.float64)
        arr = arr[-1]
    elif arr.ndim == 1:
        if arr.shape[0] == n_fut:
            arr = np.repeat(arr[None, :], n_h, axis=0)
        elif n_fut == 1:
            arr = arr[:, None]
        else:
            raise ValueError(f"1D future length {arr.shape[0]} incompatible with expected {n_fut} future columns")
    elif arr.ndim != 2:
        raise ValueError(f"predict future must be 1D, 2D, or 3D, got shape {arr.shape}")

    arr = _align_future_columns(arr, trained_cols, req_cols)
    if arr.shape[1] != n_fut:
        raise ValueError(f"future has {arr.shape[1]} columns, expected {n_fut}")
    h_fut = arr.shape[0]
    max_h = max(h_list)
    if h_fut >= max_h:
        mat = np.stack([arr[h - 1] for h in h_list], axis=0)
    elif h_fut == n_h:
        mat = arr
    elif h_fut > 0:
        mat = np.stack([arr[min(h - 1, h_fut - 1)] for h in h_list], axis=0)
    else:
        return np.zeros((n_h, n_fut), dtype=np.float64)
    imp = np.where(np.isfinite(mat), mat, fut_med[None, :])
    return np.clip((imp - fut_mean[None, :]) / fut_std[None, :], -20.0, 20.0)


def _fit_future_scaler(fut_windows: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat = np.vstack([w.reshape(-1, w.shape[-1]) for w in fut_windows])
    return _fit_tabular_scaler(flat)


def _validate_series_future_shape(
    hist: np.ndarray,
    raw: np.ndarray,
    *,
    series_idx: int = 0,
) -> np.ndarray:
    """Validate and coerce an explicitly supplied training ``future`` array against ``hist``."""

    hist_arr = np.asarray(hist)
    n_rows = int(hist_arr.shape[0]) if hist_arr.ndim >= 1 else 0
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"fit_sequence future[{series_idx}] must be 2D (N, C_fut) or 3D (N, H, C_fut) "
            f"aligned to history length N={n_rows}, got shape {arr.shape}"
        )
    if arr.shape[0] != n_rows:
        raise ValueError(
            f"fit_sequence future[{series_idx}] leading dimension ({arr.shape[0]}) does not match "
            f"history length ({n_rows}) (got future shape {arr.shape}). "
            "Pass full-history 2D (N, C_fut) aligned rows, 3D (N, max_h, C_fut), or "
            "Predictor.fit's dict[col, ndarray(N, max_h)] — not a single-origin (max_h, C_fut) window."
        )
    if arr.shape[-1] <= 0 or (arr.ndim == 3 and arr.shape[1] <= 0):
        raise ValueError(
            f"fit_sequence future[{series_idx}] has empty feature/horizon dimension: got shape {arr.shape}"
        )
    return arr


def _align_series_futures(
    histories: Sequence[np.ndarray],
    future: np.ndarray | None,
    extra_futures: Sequence[np.ndarray | None] | None,
) -> list[np.ndarray | None]:
    """Align per-series future arrays to ``histories`` with consistent trailing feature width."""

    n_hist = len(histories)
    if n_hist == 0:
        return []
    raw_list: list[np.ndarray | None] = [future]
    if extra_futures is not None:
        raw_list.extend(list(extra_futures)[: max(0, n_hist - 1)])
    while len(raw_list) < n_hist:
        raw_list.append(None)

    parsed: list[np.ndarray | None] = []
    widths: set[int] = set()
    for idx, (hist, raw) in enumerate(zip(histories, raw_list, strict=True)):
        if raw is None:
            parsed.append(None)
            continue
        arr = _validate_series_future_shape(hist, raw, series_idx=idx)
        parsed.append(arr)
        widths.add(int(arr.shape[-1]))

    if len(widths) != 1:
        return [None] * n_hist
    # Only activate multi-series future conditioning when every history has a compatible future array
    # (or when extra_futures was explicitly provided with intentional None gaps for future-less tasks).
    if n_hist > 1 and extra_futures is None:
        return [None] * n_hist
    return parsed


def _align_series_segment_ids(
    histories: Sequence[np.ndarray],
    segment_id: np.ndarray | None,
    extra_segment_ids: Sequence[np.ndarray | None] | None,
) -> list[np.ndarray | None]:
    """Normalize optional per-history 1D ``segment_id`` arrays aligned to ``histories``."""

    n_hist = len(histories)
    raw_list: list[np.ndarray | None] = [segment_id]
    if extra_segment_ids is not None:
        raw_list.extend(list(extra_segment_ids)[: max(0, n_hist - 1)])
    while len(raw_list) < n_hist:
        raw_list.append(None)

    parsed: list[np.ndarray | None] = []
    for hist, raw in zip(histories, raw_list, strict=True):
        if raw is None:
            parsed.append(None)
            continue
        seg = np.asarray(raw).reshape(-1)
        if seg.shape[0] != hist.shape[0]:
            raise ValueError(
                f"segment_id length ({seg.shape[0]}) must match history length ({hist.shape[0]})"
            )
        parsed.append(seg)
    return parsed


def _extract_segment_runs(
    arr: np.ndarray,
    n_targets: int,
    segment_id: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Return inclusive ``(start, end)`` spans from explicit ``segment_id`` or ``>=2`` all-target-NaN barriers."""

    n_rows = int(arr.shape[0])
    if n_rows == 0:
        return []
    if segment_id is not None:
        seg = np.asarray(segment_id).reshape(-1)
        if seg.shape[0] != n_rows:
            raise ValueError(f"segment_id length ({seg.shape[0]}) must match history length ({n_rows})")
        valid = (np.isfinite(seg) & (seg >= 0)) if np.issubdtype(seg.dtype, np.floating) else (seg >= 0)
        runs: list[tuple[int, int]] = []
        r_start: int | None = None
        cur_val: Any = None
        for idx_r in range(n_rows):
            if bool(valid[idx_r]):
                val = seg[idx_r]
                if r_start is None:
                    r_start = idx_r
                    cur_val = val
                elif val != cur_val:
                    runs.append((r_start, idx_r - 1))
                    r_start = idx_r
                    cur_val = val
            elif r_start is not None:
                runs.append((r_start, idx_r - 1))
                r_start = None
                cur_val = None
        if r_start is not None:
            runs.append((r_start, n_rows - 1))
        return runs

    # Absent explicit segment_id: split ONLY on consecutive >=2 all-target-NaN gap barriers so isolated
    # 1-step missing sensor readings do not shatter continuous histories or wipe long-horizon samples.
    fin_mask = np.any(np.isfinite(arr[:, :n_targets]), axis=1)
    runs_fin: list[tuple[int, int]] = []
    r_start = None
    last_fin: int | None = None
    nan_run = 0
    for idx_r, ok in enumerate(fin_mask):
        if bool(ok):
            if r_start is None:
                r_start = idx_r
            last_fin = idx_r
            nan_run = 0
        else:
            nan_run += 1
            if nan_run >= 2 and r_start is not None and last_fin is not None:
                runs_fin.append((r_start, last_fin))
                r_start = None
                last_fin = None
    if r_start is not None and last_fin is not None:
        runs_fin.append((r_start, last_fin))
    return runs_fin


def _slice_segment_history_tail(
    arr: np.ndarray,
    n_targets: int,
    *,
    segment_id: np.ndarray | None = None,
) -> np.ndarray:
    """Slice ``arr`` to the active trailing segment while keeping ``arr[-1]`` pinned at origin ``t``.

    Strictly enforces segment boundaries: trailing invalid ``segment_id < 0`` rows or trailing
    ``>= 2`` all-target-NaN barrier rows are NEVER allowed to pull prior segment values forward.
    """

    if arr.shape[0] == 0:
        return arr
    if segment_id is not None:
        seg = np.asarray(segment_id).reshape(-1)
        if seg.shape[0] != arr.shape[0]:
            raise ValueError(
                f"segment_id length ({seg.shape[0]}) must match history_tail length ({arr.shape[0]})"
            )
        valid = (np.isfinite(seg) & (seg >= 0)) if np.issubdtype(seg.dtype, np.floating) else (seg >= 0)
        valid_idx = np.flatnonzero(valid)
        if valid_idx.size == 0:
            return arr
        last_v = int(valid_idx[-1])
        trailing_invalid = (arr.shape[0] - 1) - last_v
        if trailing_invalid >= 2:
            # Multi-step trailing invalid barrier: strictly isolate from prior valid segment(s).
            return arr[last_v + 1 :]
        active_seg = seg[last_v]
        start = last_v
        while start > 0 and bool(valid[start - 1]) and seg[start - 1] == active_seg:
            start -= 1
        return arr[start:]

    fin_tgt = np.any(np.isfinite(arr[:, :n_targets]), axis=1)
    if np.all(fin_tgt) or not np.any(fin_tgt):
        return arr
    last_fin = int(np.flatnonzero(fin_tgt)[-1])
    trailing_nans = (arr.shape[0] - 1) - last_fin
    if trailing_nans >= 2:
        # Trailing >=2 all-target-NaN barrier: do not forward-fill prior segment values across it.
        return arr[last_fin + 1 :]
    start = 0
    nan_run = 0
    for pos in range(last_fin - 1, -1, -1):
        if not bool(fin_tgt[pos]):
            nan_run += 1
            if nan_run >= 2:
                start = pos + nan_run
                break
        else:
            nan_run = 0
    return arr[start:]


def _build_sequence_samples(
    history: np.ndarray,
    n_targets: int,
    horizons: Sequence[int],
    lookback: int,
    future: np.ndarray | None = None,
    segment_id: np.ndarray | None = None,
    lag_offsets: Sequence[int] | None = None,
    allow_partial_targets: bool = False,
    col_med_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    arr = np.asarray(history, dtype=np.float64)
    t_len, _n_cols = arr.shape
    max_h = max(int(h) for h in horizons)
    runs = _extract_segment_runs(arr, n_targets, segment_id)
    usable_lens = [r_end - r_start + 1 for r_start, r_end in runs if (r_end - r_start + 1) > max_h]
    max_usable = max(usable_lens) if usable_lens else t_len
    if lag_offsets is not None:
        eff_lb = max(2, int(lookback))
        eff_lags = [int(v) for v in lag_offsets]
    else:
        eff_lb = max(2, min(int(lookback), max(2, max_usable - max_h)))
        eff_lags = sorted({0, 1, 2, 3, min(6, eff_lb - 1), min(12, eff_lb - 1), min(24, eff_lb - 1), eff_lb - 1})
    if col_med_override is not None and np.asarray(col_med_override).shape == (_n_cols,):
        col_med = np.asarray(col_med_override, dtype=np.float64).copy()
        col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            col_med = np.nanmedian(arr, axis=0)
        col_med = np.where(np.isfinite(col_med), col_med, 0.0)

    fut_arr: np.ndarray | None = None
    if future is not None:
        raw_f = np.asarray(future, dtype=np.float64)
        if raw_f.ndim == 1:
            raw_f = raw_f[:, None]
        if raw_f.shape[0] == t_len and raw_f.shape[-1] > 0:
            fut_arr = raw_f

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    fws: list[np.ndarray] = []
    for r_start, r_end in runs:
        seg = arr[r_start : r_end + 1]
        seg_len = seg.shape[0]
        if seg_len <= max_h:
            continue
        use_unpadded_only = (len(runs) == 1) and (seg_len - max_h - (eff_lb - 1) >= 4)
        start_pos = (eff_lb - 1) if use_unpadded_only else 0
        for pos in range(start_pos, seg_len - max_h):
            y_fut = np.array([seg[pos + int(h), :n_targets] for h in horizons], dtype=np.float64)
            if allow_partial_targets:
                if not np.any(np.isfinite(y_fut)):
                    continue
            elif not np.all(np.isfinite(y_fut)):
                continue
            win = seg[max(0, pos - eff_lb + 1) : pos + 1]
            xs.append(_window_to_seq_features(win, col_med, eff_lags))
            ys.append(y_fut.reshape(-1))
            if fut_arr is not None:
                fws.append(_extract_future_window(fut_arr, r_start + pos, horizons))
    if not xs:
        return (
            np.zeros((0, 1), dtype=np.float64),
            np.zeros((0, len(horizons) * n_targets), dtype=np.float64),
            col_med,
            [],
        )
    return np.vstack(xs), np.vstack(ys), col_med, fws


def _window_to_seq_features(win: np.ndarray, col_med: np.ndarray, lag_offsets: Sequence[int]) -> np.ndarray:
    imputed = np.where(np.isfinite(win), win, col_med[None, :])
    l_len = imputed.shape[0]
    parts: list[np.ndarray] = [imputed[max(0, l_len - 1 - int(off))] for off in lag_offsets]
    parts.append(np.mean(imputed, axis=0))
    parts.append(np.std(imputed, axis=0))
    parts.append(imputed[-1] - imputed[0])
    return np.concatenate(parts, axis=0).astype(np.float64)


class _ConstantTabularPredictor:
    """Fallback predictor when all input features are structurally masked out for a target."""

    def __init__(self, value: float) -> None:
        self.value = float(value) if math.isfinite(float(value)) else 0.0

    def predict(self, x: np.ndarray) -> np.ndarray:
        n_rows = int(np.asarray(x).shape[0]) if np.asarray(x).ndim >= 1 else 1
        return np.full((n_rows,), self.value, dtype=np.float64)


def _parse_action_monotonicity(
    raw: Any,
    n_cols: int,
    n_targets: int,
    *,
    col_indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Validate domain-agnostic ``action_monotonicity`` into ``(sign_mat, constrained_mat)`` of shape
    ``(n_cols, n_targets)``.

    Values per entry:
    - ``+1``: constrained non-decreasing (``+softplus(W)`` / GBDT ``+1``)
    - ``-1``: constrained non-increasing (``-softplus(W)`` / GBDT ``-1``)
    - ``0``: structurally masked out (exact ``0`` sensitivity / cross-target neutrality)
    - ``None``: unconstrained (e.g. non-action environment/lag feature)
    """

    if raw is None:
        return None
    if n_cols <= 0 or n_targets <= 0:
        raise ValueError(f"action_monotonicity requires positive (n_cols, n_targets), got ({n_cols}, {n_targets})")

    def _parse_cell(val: Any) -> tuple[float, bool]:
        if val is None:
            return 0.0, False
        if isinstance(val, bool):
            raise ValueError(f"action_monotonicity entries must be -1, 0, +1, or None; got bool {val!r}")
        if isinstance(val, (int, np.integer)):
            iv = int(val)
        elif isinstance(val, (float, np.floating)) and math.isfinite(float(val)) and float(val).is_integer():
            iv = round(float(val))
        else:
            raise ValueError(f"action_monotonicity entries must be -1, 0, +1, or None; got {val!r}")
        if iv not in (-1, 0, 1):
            raise ValueError(f"action_monotonicity entries must be in (-1, 0, 1); got {iv}")
        return float(iv), True

    if isinstance(raw, np.ndarray):
        rows_raw: list[Any] = raw.tolist()
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        rows_raw = list(raw)
    else:
        raise ValueError("action_monotonicity must be a 2D sequence of shape (n_cols, n_targets)")

    # Convenience: accept 1D sequence of length M when n_targets == 1
    if rows_raw and not isinstance(rows_raw[0], (list, tuple, np.ndarray)):
        if n_targets != 1:
            raise ValueError(
                f"1D action_monotonicity is only valid when n_targets == 1 (got n_targets={n_targets})"
            )
        rows_raw = [[v] for v in rows_raw]

    sign_mat = np.zeros((n_cols, n_targets), dtype=np.float32)
    cons_mat = np.zeros((n_cols, n_targets), dtype=bool)

    if col_indices is not None:
        idx_list = [int(i) for i in col_indices]
        if len(rows_raw) != len(idx_list):
            raise ValueError(
                f"action_monotonicity row count ({len(rows_raw)}) must match "
                f"action_feature_indices length ({len(idx_list)})"
            )
        target_rows = idx_list
    else:
        if len(rows_raw) != n_cols:
            raise ValueError(
                f"action_monotonicity row count ({len(rows_raw)}) must match expected column count ({n_cols})"
            )
        target_rows = list(range(n_cols))

    for src_row, col_i in zip(rows_raw, target_rows, strict=True):
        if col_i < 0 or col_i >= n_cols:
            raise ValueError(f"action_monotonicity column index {col_i} out of range [0, {n_cols})")
        if not isinstance(src_row, Sequence) or isinstance(src_row, (str, bytes)):
            raise ValueError("each row of action_monotonicity must be a sequence of length n_targets")
        if len(src_row) != n_targets:
            raise ValueError(
                f"action_monotonicity row width ({len(src_row)}) must match n_targets ({n_targets})"
            )
        for k, val in enumerate(src_row):
            sgn, is_cons = _parse_cell(val)
            sign_mat[col_i, k] = sgn
            cons_mat[col_i, k] = is_cons
    return sign_mat, cons_mat


def _resolve_control_blind_indices(
    control_blind: bool,
    n_fut: int,
    action_fut_indices: Sequence[int],
    *,
    future_columns: Sequence[str] | None = None,
    future_specs: Sequence[Mapping[str, Any]] | None = None,
) -> list[int]:
    """Fail-closed selection of future column indices to structurally zero/blind when ``control_blind=True``.

    Evaluates every column ``0..n_fut-1`` individually: keeps ONLY columns explicitly declared (or
    canonically named when undeclared) in ``{"environment", "calendar", "forecast"}`` and not marked
    in ``action_fut_indices``. All declared action and unknown/undeclared columns are blinded.
    """

    if not control_blind or n_fut <= 0:
        return []
    safe_roles = frozenset({"environment", "calendar", "forecast"})
    act_set = {int(i) for i in action_fut_indices if 0 <= int(i) < n_fut}
    cols = [str(c) for c in (future_columns or ())]
    role_by_name: dict[str, str] = {}
    role_by_idx: dict[int, str] = {}
    unnamed_role_by_idx: dict[int, str] = {}
    if future_specs:
        for idx, item in enumerate(future_specs):
            if isinstance(item, Mapping):
                raw_r = str(item.get("role") or "").strip()
                if raw_r:
                    norm_r = _canonical_role(raw_r)
                    name = str(item.get("name") or "").strip()
                    if name:
                        role_by_name[name] = norm_r
                    elif idx < n_fut:
                        unnamed_role_by_idx[idx] = norm_r
                    if idx < n_fut:
                        role_by_idx[idx] = norm_r
    blind: list[int] = []
    for idx in range(n_fut):
        if idx in act_set:
            blind.append(idx)
            continue
        col_name = cols[idx] if idx < len(cols) else ""
        if col_name:
            declared_role = role_by_name.get(col_name, "") or unnamed_role_by_idx.get(idx, "")
        else:
            declared_role = role_by_idx.get(idx, "")
        if declared_role:
            if declared_role not in safe_roles:
                blind.append(idx)
        elif col_name and _canonical_role(col_name) in safe_roles:
            continue
        else:
            blind.append(idx)
    return blind


class BuiltinSequenceModel:
    """Pure-NumPy causal lag-window sequence forecaster serializable to SafeTensors."""

    def __init__(self, targets: Sequence[str], horizons: Sequence[int], lookback: int = 24, seed: int = 0) -> None:
        self.targets = list(targets)
        self.horizons = [int(h) for h in horizons]
        self.lookback = int(lookback)
        self.seed = int(seed)
        self.col_med: np.ndarray = np.zeros(0, dtype=np.float64)
        self.lag_offsets: list[int] = [0]
        self.n_fut: int = 0
        self.future_columns: list[str] = []
        self.blinded_future_indices: list[int] = []
        self.fut_med: np.ndarray = np.zeros(0, dtype=np.float64)
        self.fut_mean: np.ndarray = np.zeros(0, dtype=np.float64)
        self.fut_std: np.ndarray = np.ones(0, dtype=np.float64)
        self.inner = BuiltinRidgeMLPModel(seed=seed)
        self.per_target_inners: list[BuiltinRidgeMLPModel] = []
        self.per_target_kept_cols: list[list[int]] = []

    def fit(
        self,
        history: np.ndarray,
        *,
        extra_histories: Sequence[np.ndarray] | None = None,
        future: np.ndarray | None = None,
        extra_futures: Sequence[np.ndarray | None] | None = None,
        future_columns: Sequence[str] | None = None,
        future_specs: Sequence[Mapping[str, Any]] | None = None,
        control_blind: bool = False,
        action_monotonicity: Sequence[Any] | None = None,
        segment_id: np.ndarray | None = None,
        extra_segment_ids: Sequence[np.ndarray | None] | None = None,
    ) -> dict[str, float]:
        def _as_2d(raw: np.ndarray) -> np.ndarray:
            arr = np.asarray(raw, dtype=np.float64)
            return arr[:, None] if arr.ndim == 1 else arr

        histories = [_as_2d(history)]
        if extra_histories:
            histories.extend(_as_2d(h) for h in extra_histories)
        aligned_segs = _align_series_segment_ids(histories, segment_id, extra_segment_ids)
        n_targets = len(self.targets)
        max_h = max(self.horizons)
        usable_lens = [
            r_end - r_start + 1
            for hist, seg in zip(histories, aligned_segs, strict=True)
            for r_start, r_end in _extract_segment_runs(hist, n_targets, seg)
            if (r_end - r_start + 1) > max_h
        ]
        min_len = min(h.shape[0] for h in histories)
        max_usable = max(usable_lens) if usable_lens else min_len
        eff_lb = max(2, min(self.lookback, max(2, max_usable - max_h)))
        self.lookback = eff_lb
        self.lag_offsets = sorted({
            0, 1, 2, 3, min(6, eff_lb - 1), min(12, eff_lb - 1), min(24, eff_lb - 1), eff_lb - 1,
        })

        aligned_futures = _align_series_futures(histories, future, extra_futures)
        fut_width = next((int(f.shape[-1]) for f in aligned_futures if f is not None), 0)
        eff_fut_cols_in = [str(c) for c in (future_columns or ())]
        act_idx = _action_future_col_indices(eff_fut_cols_in, fut_width, future_specs=future_specs)
        blinded_idx = _resolve_control_blind_indices(
            bool(control_blind),
            fut_width,
            act_idx,
            future_columns=eff_fut_cols_in,
            future_specs=future_specs,
        )
        if bool(control_blind) and fut_width > 0 and len(blinded_idx) >= fut_width:
            aligned_futures = [None] * len(histories)
            fut_width = 0
            blinded_idx = []

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            pooled_col_med = np.nanmedian(np.vstack(histories), axis=0)
        pooled_col_med = np.where(np.isfinite(pooled_col_med), pooled_col_med, 0.0)

        all_x, all_y, all_fws = [], [], []
        for h_idx, hist in enumerate(histories):
            x, y, _med, fws = _build_sequence_samples(
                hist,
                n_targets,
                self.horizons,
                eff_lb,
                future=aligned_futures[h_idx],
                segment_id=aligned_segs[h_idx],
                lag_offsets=self.lag_offsets,
                allow_partial_targets=True,
                col_med_override=pooled_col_med,
            )
            if x.shape[0] > 0:
                all_x.append(x)
                all_y.append(y)
                if fws:
                    all_fws.extend(fws)
                elif fut_width > 0:
                    nan_fw = np.full((len(self.horizons), fut_width), np.nan, dtype=np.float64)
                    all_fws.extend(nan_fw.copy() for _ in range(x.shape[0]))
        self.col_med = pooled_col_med
        if not all_x:
            raise ValueError("insufficient causal sequence history to train sequence model")
        x_mat = np.vstack(all_x)
        y_mat = np.vstack(all_y)
        past_dim = int(x_mat.shape[1])
        if all_fws and len(all_fws) == x_mat.shape[0]:
            f_med, f_mean, f_std = _fit_future_scaler(all_fws)
            self.n_fut = int(all_fws[0].shape[-1])
            self.blinded_future_indices = list(blinded_idx)
            if blinded_idx:
                f_med = f_med.copy()
                f_mean = f_mean.copy()
                f_std = f_std.copy()
                f_med[blinded_idx] = 0.0
                f_mean[blinded_idx] = 0.0
                f_std[blinded_idx] = 1.0
            self.fut_med = f_med
            self.fut_mean = f_mean
            self.fut_std = f_std
            self.future_columns = eff_fut_cols_in
            norm_fws = []
            for fw in all_fws:
                nf = np.clip(
                    (np.where(np.isfinite(fw), fw, f_med[None, :]) - f_mean[None, :]) / f_std[None, :],
                    -20.0,
                    20.0,
                )
                if blinded_idx:
                    nf[:, blinded_idx] = 0.0
                norm_fws.append(nf.reshape(-1))
            fut_feats = np.vstack(norm_fws)
            x_mat = np.hstack([x_mat, fut_feats])
        else:
            self.n_fut = 0
            self.future_columns = []
            self.blinded_future_indices = []
            self.fut_med = np.zeros(0, dtype=np.float64)
            self.fut_mean = np.zeros(0, dtype=np.float64)
            self.fut_std = np.ones(0, dtype=np.float64)

        mono_parsed = (
            _parse_action_monotonicity(action_monotonicity, self.n_fut, n_targets)
            if (action_monotonicity is not None and self.n_fut > 0)
            else None
        )
        n_h = len(self.horizons)
        fallback_targets = [
            float(self.col_med[k]) if (k < self.col_med.size and math.isfinite(float(self.col_med[k]))) else 0.0
            for k in range(n_targets)
        ]
        self.per_target_inners = []
        self.per_target_kept_cols = []
        if mono_parsed is not None:
            sign_np, cons_np = mono_parsed
            if blinded_idx:
                sign_np = sign_np.copy()
                cons_np = cons_np.copy()
                sign_np[blinded_idx, :] = 0.0
                cons_np[blinded_idx, :] = True
            rmses: list[float] = []
            for k in range(n_targets):
                kept_k: list[int] = list(range(past_dim))
                mono_k: list[int] = [0] * past_dim
                for hi in range(n_h):
                    for j in range(self.n_fut):
                        if bool(cons_np[j, k]) and float(sign_np[j, k]) == 0.0:
                            continue
                        kept_k.append(past_dim + hi * self.n_fut + j)
                        mono_k.append(round(float(sign_np[j, k])) if bool(cons_np[j, k]) else 0)
                yk = y_mat[:, [hi * n_targets + k for hi in range(n_h)]]
                ok_k = np.any(np.isfinite(yk), axis=1)
                mdl_k = BuiltinRidgeMLPModel(seed=self.seed + k)
                fb_k = np.full(n_h, fallback_targets[k], dtype=np.float64)
                if np.any(ok_k):
                    m_k = mdl_k.fit(
                        x_mat[ok_k][:, kept_k],
                        yk[ok_k],
                        monotone_signs=mono_k if any(v != 0 for v in mono_k) else None,
                        allow_partial_y=True,
                        fallback_y=fb_k,
                    )
                    if "train_rmse" in m_k and math.isfinite(float(m_k["train_rmse"])):
                        rmses.append(float(m_k["train_rmse"]))
                else:
                    # Target k has zero finite labels across all windows; emit finite constant SafeTensors head.
                    f_k = len(kept_k)
                    h_k = mdl_k.hidden_dim
                    mdl_k.tensors = {
                        "feat_median": np.zeros(f_k, dtype=np.float64),
                        "feat_mean": np.zeros(f_k, dtype=np.float64),
                        "feat_std": np.ones(f_k, dtype=np.float64),
                        "y_mean": fb_k.copy(),
                        "y_std": np.ones(n_h, dtype=np.float64),
                        "ridge_w": np.zeros((f_k, n_h), dtype=np.float64),
                        "ridge_b": np.zeros(n_h, dtype=np.float64),
                        "mlp_w1": np.zeros((f_k, h_k), dtype=np.float64),
                        "mlp_b1": np.zeros(h_k, dtype=np.float64),
                        "mlp_w2": np.zeros((h_k, n_h), dtype=np.float64),
                        "mlp_b2": np.zeros(n_h, dtype=np.float64),
                        "mlp_alpha": np.array([0.0], dtype=np.float64),
                        "is_1d": np.array([0], dtype=np.int64),
                    }
                self.per_target_inners.append(mdl_k)
                self.per_target_kept_cols.append(kept_k)
            fit_metrics: dict[str, float] = {
                "n_windows": float(x_mat.shape[0]),
                "action_monotonicity_applied": 1.0,
            }
            if rmses:
                fit_metrics["train_rmse"] = float(sum(rmses) / len(rmses))
            return fit_metrics

        fallback_flat = np.array(
            [fallback_targets[k] for _hi in range(n_h) for k in range(n_targets)],
            dtype=np.float64,
        )
        fit_metrics = self.inner.fit(x_mat, y_mat, allow_partial_y=True, fallback_y=fallback_flat)
        return {**fit_metrics, "n_windows": float(x_mat.shape[0])}

    def predict(
        self,
        history_tail: np.ndarray,
        *,
        future: np.ndarray | None = None,
        future_columns: Sequence[str] | None = None,
        segment_id: np.ndarray | None = None,
    ) -> np.ndarray:
        arr = np.asarray(history_tail, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        arr = _slice_segment_history_tail(arr, len(self.targets), segment_id=segment_id)
        if arr.shape[0] > self.lookback:
            arr = arr[-self.lookback :]
        feats = _window_to_seq_features(arr, self.col_med, self.lag_offsets)
        if self.n_fut > 0:
            fut_norm = _normalize_predict_future(
                future,
                self.horizons,
                self.n_fut,
                self.fut_med,
                self.fut_mean,
                self.fut_std,
                trained_cols=self.future_columns,
                req_cols=future_columns or (),
            )
            if self.blinded_future_indices:
                fut_norm = fut_norm.copy()
                fut_norm[:, self.blinded_future_indices] = 0.0
            feats = np.concatenate([feats, fut_norm.reshape(-1)], axis=0)
        if self.per_target_inners:
            rows_t = [
                np.asarray(
                    mdl_k.predict(feats[kept_k][None, :]), dtype=np.float64
                ).reshape(-1)[: len(self.horizons)]
                for mdl_k, kept_k in zip(self.per_target_inners, self.per_target_kept_cols, strict=True)
            ]
            return np.vstack(rows_t)
        pred_flat = self.inner.predict(feats[None, :]).reshape(len(self.horizons), len(self.targets))
        return pred_flat.T

    def to_tensors(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        if self.per_target_inners:
            out["seq_per_target_mode"] = np.array([1], dtype=np.int64)
            for k, (mdl_k, kept_k) in enumerate(
                zip(self.per_target_inners, self.per_target_kept_cols, strict=True)
            ):
                out[f"seq_kept_cols_{k}"] = np.asarray(kept_k, dtype=np.int64)
                for tk, tv in mdl_k.tensors.items():
                    out[f"tgt.{k}.{tk}"] = tv
        else:
            out.update(self.inner.tensors)
        out["seq_col_med"] = self.col_med.astype(np.float64)
        out["seq_lag_offsets"] = np.asarray(self.lag_offsets, dtype=np.int64)
        out["seq_meta"] = np.asarray([self.lookback, len(self.targets), len(self.horizons)], dtype=np.int64)
        out["seq_horizons"] = np.asarray(self.horizons, dtype=np.int64)
        if self.n_fut > 0:
            out["seq_fut_med"] = self.fut_med.astype(np.float64)
            out["seq_fut_mean"] = self.fut_mean.astype(np.float64)
            out["seq_fut_std"] = self.fut_std.astype(np.float64)
            if self.blinded_future_indices:
                out["seq_blinded_fut_idx"] = np.asarray(self.blinded_future_indices, dtype=np.int64)
        return out

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, np.ndarray],
        targets: Sequence[str] | None = None,
        future_columns: Sequence[str] | None = None,
    ) -> BuiltinSequenceModel:
        meta = tensors["seq_meta"]
        lookback, n_targets, _n_h = int(meta[0]), int(meta[1]), int(meta[2])
        horizons = [int(h) for h in tensors["seq_horizons"].tolist()]
        tgt_names = list(targets) if targets is not None else [f"target_{i}" for i in range(n_targets)]
        obj = cls(tgt_names, horizons, lookback=lookback)
        obj.col_med = np.asarray(tensors["seq_col_med"], dtype=np.float64)
        obj.lag_offsets = [int(v) for v in tensors["seq_lag_offsets"].tolist()]
        if "seq_fut_med" in tensors:
            obj.fut_med = np.asarray(tensors["seq_fut_med"], dtype=np.float64)
            obj.fut_mean = np.asarray(tensors["seq_fut_mean"], dtype=np.float64)
            obj.fut_std = np.asarray(tensors["seq_fut_std"], dtype=np.float64)
            obj.n_fut = int(obj.fut_med.size)
            obj.future_columns = [str(c) for c in (future_columns or ())]
            if "seq_blinded_fut_idx" in tensors:
                obj.blinded_future_indices = [
                    int(v) for v in tensors["seq_blinded_fut_idx"].tolist() if 0 <= int(v) < obj.n_fut
                ]
        if "seq_per_target_mode" in tensors and int(tensors["seq_per_target_mode"][0]) == 1:
            obj.per_target_inners = []
            obj.per_target_kept_cols = []
            for k in range(n_targets):
                pfx = f"tgt.{k}."
                ktensors = {tk[len(pfx) :]: tv for tk, tv in tensors.items() if tk.startswith(pfx)}
                obj.per_target_inners.append(BuiltinRidgeMLPModel.from_tensors(ktensors))
                obj.per_target_kept_cols.append([int(v) for v in tensors[f"seq_kept_cols_{k}"].tolist()])
        else:
            inner_tensors = {k: v for k, v in tensors.items() if not k.startswith("seq_")}
            obj.inner = BuiltinRidgeMLPModel.from_tensors(inner_tensors)
        return obj


_MODEL_WEIGHT_EXTS: frozenset[str] = frozenset({
    ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx",
    ".msgpack", ".h5", ".gguf", ".ot", ".npz", ".joblib", ".pkl",
})


def _acquired_models_root() -> Path:
    """Resolve ``ECOGYM_ACQUIRED_MODELS_DIR`` or ``$ECOGYM_HOME/acquired_models`` (standalone, zero ecogym imports)."""

    configured = os.environ.get("ECOGYM_ACQUIRED_MODELS_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    eco_home = os.environ.get("ECOGYM_HOME", "").strip()
    base = Path(eco_home).expanduser() if eco_home else (Path.home() / ".ecogym")
    return base / "acquired_models"


def _dir_has_model_files(path: Path) -> bool:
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
                try:
                    st = (base / fname).lstat()
                    if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                        return True
                except OSError:
                    continue
    except OSError:
        return False
    return False


def _resolve_acquired_hf_source(repo_id: str) -> str:
    """Resolve an existing local snapshot under ``acquired_models_root()`` for ``repo_id`` before HF hub fallback."""

    raw = str(repo_id or "").strip()
    if not raw:
        return raw
    direct = Path(raw)
    if direct.is_dir() and not direct.is_symlink():
        return str(direct.resolve())
    acq_root = _acquired_models_root()
    if not acq_root.is_dir() or acq_root.is_symlink():
        return raw
    try:
        resolved_root = acq_root.resolve()
    except OSError:
        return raw

    def _valid_child(cand: Path) -> str | None:
        if not cand.is_dir() or cand.is_symlink():
            return None
        try:
            resolved = cand.resolve()
            if not resolved.is_relative_to(resolved_root) or resolved == resolved_root:
                return None
        except (OSError, ValueError):
            return None
        if _dir_has_model_files(resolved):
            return str(resolved)
        return None

    slug = raw.replace("/", "__")
    slug_low = slug.lower()
    raw_low = raw.lower()

    reg_path = acq_root / "registry.json"
    if reg_path.is_file() and not reg_path.is_symlink():
        try:
            data = json.loads(reg_path.read_text(encoding="utf-8"))
            models = data.get("models") if isinstance(data, dict) else None
            if isinstance(models, dict):
                default_entry = models.get(raw)
                entries = [default_entry] if isinstance(default_entry, dict) else []
                entries.extend(
                    models[k] for k in sorted(models)
                    if k != raw
                    and isinstance(models[k], dict)
                    and str(models[k].get("repo_id") or "").strip().lower() == raw_low
                )
                for entry in entries:
                    rel_p = str(entry.get("rel_path") or "").strip()
                    if (
                        rel_p
                        and not rel_p.startswith(("/", "\\"))
                        and "\\" not in rel_p
                        and ".." not in Path(rel_p).parts
                    ):
                        hit = _valid_child(acq_root / rel_p)
                        if hit is not None:
                            return hit
                    lp = str(entry.get("local_path") or "").strip()
                    if lp:
                        hit = _valid_child(Path(lp))
                        if hit is not None:
                            return hit
        except (OSError, ValueError):
            pass

    try:
        children = sorted(acq_root.iterdir(), key=lambda p: p.name)
        for child in children:
            if child.name == slug:
                hit = _valid_child(child)
                if hit is not None:
                    return hit
        for child in children:
            cname_low = child.name.lower()
            if cname_low == slug_low or cname_low.startswith(slug_low + "@"):
                hit = _valid_child(child)
                if hit is not None:
                    return hit
    except OSError:
        pass
    return raw


def _resolve_hf_cache_snapshot_info(repo_id: str) -> dict[str, Any]:
    """Read-only lookup of a cached HF Hub snapshot path & revision (strictly ``local_files_only=True``)."""

    info: dict[str, Any] = {"repo_id": str(repo_id or "").strip(), "source": "hf_hub_fallback"}
    clean_repo = info["repo_id"]
    if not clean_repo:
        return info
    with contextlib.suppress(Exception):
        import huggingface_hub as _hf_hub  # type: ignore[import-not-found]

        snap_fn = getattr(_hf_hub, "snapshot_download", None)
        if callable(snap_fn):
            local_dir = snap_fn(repo_id=clean_repo, local_files_only=True)
            if local_dir and Path(local_dir).is_dir():
                snap_p = Path(local_dir).resolve()
                info["local_path"] = str(snap_p)
                if snap_p.parent.name == "snapshots" and snap_p.name:
                    info["resolved_revision"] = snap_p.name
    return info


def _resolve_cuda_inference_dtype(
    torch_mod: Any,
    device: str,
    *,
    force_fp32: bool = False,
) -> tuple[Any, str]:
    """Select fast CUDA inference dtype: native bf16 on sm>=8.0, fp16 on sm>=7.0 (e.g. T4), else fp32."""

    if force_fp32:
        return torch_mod.float32, "float32"
    if _normalize_device_label(device) != "cuda":
        return torch_mod.float32, "float32"
    cuda_mod = getattr(torch_mod, "cuda", None)
    cap: tuple[int, int] | None = None
    cap_fn = getattr(cuda_mod, "get_device_capability", None)
    if callable(cap_fn):
        with contextlib.suppress(Exception):
            raw_cap = cap_fn(0)
            if isinstance(raw_cap, (tuple, list)) and len(raw_cap) >= 2:
                cap = (int(raw_cap[0]), int(raw_cap[1]))
    # Avoid PyTorch >= 2.3's is_bf16_supported(including_emulation=True) trap on Turing T4 (sm_75).
    bf16_fn = getattr(cuda_mod, "is_bf16_supported", None)
    if callable(bf16_fn):
        native_bf16 = False
        with contextlib.suppress(Exception):
            try:
                native_bf16 = bool(bf16_fn(including_emulation=False))
            except TypeError:
                native_bf16 = bool(bf16_fn()) and (cap is None or cap >= (8, 0))
        if native_bf16 and (cap is None or cap >= (8, 0)):
            return torch_mod.bfloat16, "bfloat16"
    # CUDA GPU without native bf16 (e.g. Volta V100 sm_70, Turing T4 sm_75): use fp16 Tensor Cores
    # (~8x throughput vs fp32 on T4). Only stay on fp32 for pre-Volta GPUs (sm < 7.0) lacking fp16 TC.
    if cap is not None and cap < (7, 0):
        return torch_mod.float32, "float32"
    fp16_dt = getattr(torch_mod, "float16", None)
    if fp16_dt is not None:
        return fp16_dt, "float16"
    return torch_mod.float32, "float32"


def _load_chronos(repo_id: str, device: str, *, force_fp32: bool = False) -> Any:
    key = f"chronos::{repo_id}::{device}"
    if force_fp32:
        _CHRONOS_FORCE_FP32_KEYS.add(key)
        if key in _MODEL_CACHE and _MODEL_DTYPE_USED.get(key) != "float32":
            _MODEL_CACHE.pop(key, None)
            _MODEL_DTYPE_USED.pop(key, None)
            _clear_accelerator_cache()
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    _release_model_cache(keep_key=key)
    import chronos as _chronos_mod  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    repo_low = str(repo_id or "").strip().lower()
    loader_classes: list[Any] = []
    if hasattr(_chronos_mod, "BaseChronosPipeline"):
        loader_classes.append(_chronos_mod.BaseChronosPipeline)
    if "chronos-bolt" in repo_low and hasattr(_chronos_mod, "ChronosBoltPipeline"):
        loader_classes.append(_chronos_mod.ChronosBoltPipeline)
    if "chronos-2" in repo_low and hasattr(_chronos_mod, "Chronos2Pipeline"):
        loader_classes.append(_chronos_mod.Chronos2Pipeline)
    if not loader_classes:
        raise RuntimeError(
            "chronos package does not expose BaseChronosPipeline, Chronos2Pipeline, or ChronosBoltPipeline"
        )

    source = _resolve_acquired_hf_source(repo_id)
    primary_dtype, primary_dtype_name = _resolve_cuda_inference_dtype(
        torch,
        device,
        force_fp32=bool(force_fp32 or key in _CHRONOS_FORCE_FP32_KEYS),
    )
    dtype_candidates: list[tuple[Any, str]] = [(primary_dtype, primary_dtype_name)]
    if primary_dtype_name == "float16":
        dtype_candidates.append((torch.float32, "float32"))

    sources = [source, repo_id] if source != repo_id else [repo_id]
    last_exc: Exception | None = None
    pipe = None
    loaded_from_hf_fallback = False
    loaded_dtype_name = primary_dtype_name
    for cand_dtype, cand_dtype_name in dtype_candidates:
        for src in sources:
            is_local_src = src != repo_id and Path(src).is_dir()
            for loader_cls in loader_classes:
                kw_attempts: list[dict[str, Any]] = []
                base_extra = {"local_files_only": True} if is_local_src else {}
                kw_attempts.append({"device_map": device, "dtype": cand_dtype, **base_extra})
                kw_attempts.append({"device_map": device, "torch_dtype": cand_dtype, **base_extra})
                if base_extra:
                    kw_attempts.append({"device_map": device, "dtype": cand_dtype})
                    kw_attempts.append({"device_map": device, "torch_dtype": cand_dtype})
                for kw in kw_attempts:
                    try:
                        pipe = loader_cls.from_pretrained(src, **kw)
                        loaded_from_hf_fallback = not is_local_src
                        loaded_dtype_name = cand_dtype_name
                        break
                    except TypeError as exc:
                        last_exc = exc
                        continue
                    except Exception as exc:
                        last_exc = exc
                        break
                if pipe is not None:
                    break
            if pipe is not None:
                break
        if pipe is not None:
            if primary_dtype_name == "float16" and loaded_dtype_name == "float32":
                _CHRONOS_FORCE_FP32_KEYS.add(key)
            break
    if pipe is None:
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"failed to load Chronos model {repo_id!r}")
    _MODEL_CACHE[key] = pipe
    _MODEL_DTYPE_USED[key] = loaded_dtype_name
    if loaded_from_hf_fallback:
        _MODEL_HF_FALLBACK_INFO[key] = {**_resolve_hf_cache_snapshot_info(repo_id), "device": device}
    else:
        _MODEL_HF_FALLBACK_INFO.pop(key, None)
    return pipe


_CHRONOS_QUANTILE_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _reduce_chronos_array(
    src: Any,
    n_items: int,
    pred_len: int,
    *,
    q_axis: int | None,
    reduce_mode: str,
) -> np.ndarray:
    def _agg(arr_in: np.ndarray, axis: int) -> np.ndarray:
        if reduce_mode == "mean":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return np.nanmean(arr_in, axis=axis)
        return np.take(arr_in, arr_in.shape[axis] // 2, axis=axis)

    out = np.full((n_items, pred_len), np.nan, dtype=np.float64)
    if isinstance(src, (list, tuple)):
        for i in range(min(n_items, len(src))):
            item = src[i]
            arr = item.detach().float().cpu().numpy() if hasattr(item, "detach") else np.asarray(item, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr[0]
            if arr.ndim == 2:
                a, b = arr.shape
                if a == pred_len and b != pred_len:
                    vec = _agg(arr, axis=1)
                elif b == pred_len and a != pred_len:
                    vec = _agg(arr, axis=0)
                elif q_axis == -1:
                    vec = _agg(arr, axis=1)
                else:
                    vec = _agg(arr, axis=0)
            else:
                vec = arr.reshape(-1)
            out[i, : min(pred_len, vec.size)] = vec.reshape(-1)[:pred_len]
        return out
    arr = src.detach().float().cpu().numpy() if hasattr(src, "detach") else np.asarray(src, dtype=np.float64)
    if arr.ndim == 4:
        arr = arr[:, 0]
    if arr.ndim == 3:
        a, c = arr.shape[1], arr.shape[2]
        if a == pred_len and c != pred_len:
            arr = _agg(arr, axis=2)
        elif c == pred_len and a != pred_len:
            arr = _agg(arr, axis=1)
        elif q_axis == -1:
            arr = _agg(arr, axis=2)
        else:
            arr = _agg(arr, axis=1)
    elif arr.ndim == 1:
        arr = arr[None, :]
    out[: min(n_items, arr.shape[0]), : min(pred_len, arr.shape[1])] = arr[:n_items, :pred_len]
    return out


class _ChronosMultivarUnsupportedError(Exception):
    """Internal signal when a Chronos pipeline returns univariate outputs for a multivariate target."""


def _reduce_chronos_multivar_array(
    src: Any,
    n_items: int,
    n_targets_g: int,
    pred_len: int,
    *,
    q_axis: int | None,
    reduce_mode: str,
) -> np.ndarray:
    """Strictly extract ``(n_items, n_targets_g, pred_len)`` from multivariate Chronos-2/3 outputs."""

    def _agg(arr_in: np.ndarray, axis: int) -> np.ndarray:
        if reduce_mode == "mean":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return np.nanmean(arr_in, axis=axis)
        return np.take(arr_in, arr_in.shape[axis] // 2, axis=axis)

    out = np.full((n_items, n_targets_g, pred_len), np.nan, dtype=np.float64)
    if isinstance(src, (list, tuple)):
        if len(src) < n_items:
            raise _ChronosMultivarUnsupportedError(f"multivariate list len {len(src)} < {n_items}")
        for i in range(n_items):
            item = src[i]
            arr = item.detach().float().cpu().numpy() if hasattr(item, "detach") else np.asarray(item, dtype=np.float64)
            if arr.ndim == 3:
                if arr.shape[0] != n_targets_g:
                    raise _ChronosMultivarUnsupportedError(
                        f"multivariate target axis {arr.shape[0]} != expected {n_targets_g}"
                    )
                a, b = arr.shape[1], arr.shape[2]
                if a == pred_len and b != pred_len:
                    mat = _agg(arr, axis=2)
                elif b == pred_len and a != pred_len:
                    mat = _agg(arr, axis=1)
                elif q_axis == -1:
                    mat = _agg(arr, axis=2)
                else:
                    mat = _agg(arr, axis=1)
            elif arr.ndim == 2:
                if arr.shape[0] != n_targets_g or arr.shape[1] < pred_len:
                    raise _ChronosMultivarUnsupportedError(
                        f"unexpected 2D multivariate shape {arr.shape}, expected ({n_targets_g}, >={pred_len})"
                    )
                mat = arr[:, :pred_len]
            else:
                raise _ChronosMultivarUnsupportedError(f"unexpected multivariate item ndim {arr.ndim}")
            out[i, :, : min(pred_len, mat.shape[1])] = mat[:, :pred_len]
        return out

    arr = src.detach().float().cpu().numpy() if hasattr(src, "detach") else np.asarray(src, dtype=np.float64)
    if arr.ndim == 4:
        if arr.shape[0] < n_items or arr.shape[1] != n_targets_g:
            raise _ChronosMultivarUnsupportedError(
                f"unexpected 4D multivariate shape {arr.shape}, expected ({n_items}, {n_targets_g}, ...)"
            )
        a, b = arr.shape[2], arr.shape[3]
        if a == pred_len and b != pred_len:
            mat = _agg(arr[:n_items], axis=3)
        elif b == pred_len and a != pred_len:
            mat = _agg(arr[:n_items], axis=2)
        elif q_axis == -1:
            mat = _agg(arr[:n_items], axis=3)
        else:
            mat = _agg(arr[:n_items], axis=2)
        out[:, :, : min(pred_len, mat.shape[2])] = mat[:, :, :pred_len]
        return out
    if arr.ndim == 3 and reduce_mode == "center":
        if arr.shape[0] < n_items or arr.shape[1] != n_targets_g or arr.shape[2] < pred_len:
            raise _ChronosMultivarUnsupportedError(
                f"unexpected 3D multivariate mean shape {arr.shape}, expected ({n_items}, {n_targets_g}, >={pred_len})"
            )
        out[:, :, :pred_len] = arr[:n_items, :, :pred_len]
        return out
    raise _ChronosMultivarUnsupportedError(f"unexpected multivariate output shape {arr.shape}")


def _extract_chronos_multivar_point(
    quantiles: Any,
    mean: Any,
    n_items: int,
    n_targets_g: int,
    pred_len: int,
    *,
    quantile_axis: int | None = None,
) -> np.ndarray:
    """Extract RMSE-optimal ``(n_items, n_targets_g, pred_len)`` forecast from multivariate Chronos-2/3."""

    if quantiles is not None:
        q_out = _reduce_chronos_multivar_array(
            quantiles, n_items, n_targets_g, pred_len, q_axis=quantile_axis, reduce_mode="mean"
        )
        if np.any(np.isfinite(q_out)) or mean is None:
            return q_out
    if mean is not None:
        return _reduce_chronos_multivar_array(
            mean, n_items, n_targets_g, pred_len, q_axis=None, reduce_mode="center"
        )
    raise _ChronosMultivarUnsupportedError("multivariate Chronos output contained neither quantiles nor mean")


def _canonicalize_chronos_univar_item(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Canonicalize covariate dict keys across univariate targets for cross-target batch packing.

    Preserves ``clk_*`` keys verbatim, maps paired known-future covariates to ``kf_0, kf_1, ...``,
    and maps past-only covariates to ``po_0, po_1, ...``. Masked future columns are already absent
    from ``future_covariates`` and stay strictly isolated in ``past_covariates`` only.
    """

    p_cov = entry.get("past_covariates")
    f_cov = entry.get("future_covariates")
    if not isinstance(p_cov, Mapping) or not p_cov:
        return dict(entry)
    f_map = f_cov if isinstance(f_cov, Mapping) else {}
    new_p: dict[str, np.ndarray] = {}
    new_f: dict[str, np.ndarray] = {}
    clk_keys = sorted(k for k in p_cov if str(k).startswith("clk_"))
    kf_keys = sorted(k for k in f_map if not str(k).startswith("clk_") and k in p_cov)
    po_keys = sorted(k for k in p_cov if not str(k).startswith("clk_") and k not in f_map)
    for k in clk_keys:
        new_p[k] = p_cov[k]
        if k in f_map:
            new_f[k] = f_map[k]
    for idx, k in enumerate(kf_keys):
        ck = f"kf_{idx}"
        new_p[ck] = p_cov[k]
        new_f[ck] = f_map[k]
    for idx, k in enumerate(po_keys):
        new_p[f"po_{idx}"] = p_cov[k]
    out: dict[str, Any] = {"target": entry["target"]}
    if new_p:
        out["past_covariates"] = new_p
    if new_f:
        out["future_covariates"] = new_f
    return out


def _group_targets_by_mask(
    target_masks: Sequence[tuple[set[int], set[int], set[int]]],
) -> list[list[int]]:
    """Partition target indices into ordered groups sharing the exact same causal channel masks."""

    groups_map: dict[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]], list[int]] = {}
    for ti, (mp, mf, mfp) in enumerate(target_masks):
        key = (tuple(sorted(mp)), tuple(sorted(mf)), tuple(sorted(mfp)))
        groups_map.setdefault(key, []).append(ti)
    return list(groups_map.values())


def _extract_chronos_point(
    quantiles: Any,
    mean: Any,
    n_items: int,
    pred_len: int,
    *,
    quantile_axis: int | None = None,
) -> np.ndarray:
    """Extract RMSE-optimal point forecast: prefer symmetric quantile-grid mean over q50 pipeline mean."""

    if quantiles is not None:
        q_out = _reduce_chronos_array(quantiles, n_items, pred_len, q_axis=quantile_axis, reduce_mode="mean")
        if np.any(np.isfinite(q_out)) or mean is None:
            return q_out
    if mean is not None:
        return _reduce_chronos_array(mean, n_items, pred_len, q_axis=None, reduce_mode="center")
    return np.full((n_items, pred_len), np.nan, dtype=np.float64)


def _load_timesfm(device: str, *, max_context: int = 512, max_horizon: int = 32) -> Any:
    ctx_cap = max(512, ((int(max_context) + 255) // 256) * 256)
    hor_cap = max(32, ((int(max_horizon) + 31) // 32) * 32)
    key = f"timesfm25::{device}::{ctx_cap}::{hor_cap}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    _release_model_cache(keep_key=key)
    import timesfm  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    if not hasattr(timesfm, "TimesFM_2p5_200M_torch"):
        raise RuntimeError("timesfm package does not expose TimesFM_2p5_200M_torch")
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    repo_id = "google/timesfm-2.5-200m-pytorch"
    source = _resolve_acquired_hf_source(repo_id)
    sources = [source, repo_id] if source != repo_id else [repo_id]
    last_exc: Exception | None = None
    model = None
    loaded_from_hf_fallback = False
    for src in sources:
        is_local_src = src != repo_id and Path(src).is_dir()
        try:
            try:
                model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(src, device=device)
            except TypeError:
                model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(src)
                if hasattr(model, "model") and hasattr(model.model, "to"):
                    model.model.to(device)
                elif hasattr(model, "to"):
                    model.to(device)
            loaded_from_hf_fallback = not is_local_src
            break
        except Exception as exc:
            last_exc = exc
            continue
    if model is None:
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"failed to load TimesFM model {repo_id!r}")
    cfg_kw = {
        "max_context": ctx_cap, "max_horizon": hor_cap, "normalize_inputs": True,
        "use_continuous_quantile_head": True, "force_flip_invariance": True,
        "infer_is_positive": False, "fix_quantile_crossing": True, "per_core_batch_size": 32,
    }
    try:
        valid_p = inspect.signature(timesfm.ForecastConfig).parameters
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in valid_p.values()):
            cfg_kw = {k: v for k, v in cfg_kw.items() if k in valid_p}
    except (TypeError, ValueError):
        pass
    model.compile(timesfm.ForecastConfig(**cfg_kw))
    _MODEL_CACHE[key] = model
    if loaded_from_hf_fallback:
        _MODEL_HF_FALLBACK_INFO[key] = {**_resolve_hf_cache_snapshot_info(repo_id), "device": device}
    else:
        _MODEL_HF_FALLBACK_INFO.pop(key, None)
    return model


def _load_tirex2(device: str) -> tuple[Any, Any]:
    req_key = f"tirex2::{device}"
    if req_key in _MODEL_CACHE:
        _MODEL_DEVICE_USED.setdefault(req_key, _normalize_device_label(device) or "cpu")
        return _MODEL_CACHE[req_key]
    if device == "cuda":
        sm_cap: tuple[int, int] | None = None
        with contextlib.suppress(Exception):
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                sm_maj, sm_min = torch.cuda.get_device_capability(0)
                sm_cap = (int(sm_maj), int(sm_min))
        if sm_cap is not None and sm_cap < (8, 0):
            raise RuntimeError(f"TiRex-2 requires CUDA sm>=8.0, got sm_{sm_cap[0]}{sm_cap[1]}")
    _release_model_cache(keep_key=req_key)
    from tirex2 import TimeseriesType, load_model  # type: ignore[import-not-found]

    repo_id = "NX-AI/TiRex-2"
    source = _resolve_acquired_hf_source(repo_id)
    sources = [source, repo_id] if source != repo_id else [repo_id]
    devs = [device, "cpu"] if device != "cpu" else ["cpu"]
    last_exc: Exception | None = None
    for dev in devs:
        for src in sources:
            is_local_src = src != repo_id and Path(src).is_dir()
            try:
                model = load_model(src, device=dev)
                res = (model, TimeseriesType)
                actual_dev = _normalize_device_label(dev) or "cpu"
                actual_key = f"tirex2::{actual_dev}"
                _MODEL_CACHE[actual_key] = res
                _MODEL_CACHE[req_key] = res
                _MODEL_DEVICE_USED[actual_key] = actual_dev
                _MODEL_DEVICE_USED[req_key] = actual_dev
                if not is_local_src:
                    fb_info = {**_resolve_hf_cache_snapshot_info(repo_id), "device": actual_dev}
                    _MODEL_HF_FALLBACK_INFO[actual_key] = fb_info
                    _MODEL_HF_FALLBACK_INFO[req_key] = fb_info
                else:
                    _MODEL_HF_FALLBACK_INFO.pop(actual_key, None)
                    _MODEL_HF_FALLBACK_INFO.pop(req_key, None)
                return res
            except Exception as exc:
                last_exc = exc
                continue
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("failed to load NX-AI/TiRex-2")


def _extract_tirex2_median(raw_item: Any, max_h: int) -> np.ndarray:
    arr = (
        raw_item.detach().float().cpu().numpy()
        if hasattr(raw_item, "detach")
        else np.asarray(raw_item, dtype=np.float64)
    )
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 2:
        if arr.shape[1] == max_h:
            out = arr[arr.shape[0] // 2, :]
        elif arr.shape[0] == max_h:
            out = arr[:, arr.shape[1] // 2]
        else:
            raise ValueError(
                f"unexpected TiRex-2 2D forecast shape {arr.shape}, expected an axis of length {max_h}"
            )
    elif arr.ndim == 1:
        out = arr
    else:
        raise ValueError(f"unexpected TiRex-2 forecast shape {arr.shape}")
    out_arr = np.asarray(out, dtype=np.float64).reshape(-1)
    if out_arr.size < max_h:
        raise ValueError(f"extracted TiRex-2 forecast length {out_arr.size} < expected max_h={max_h}")
    return out_arr[:max_h]


def _extract_tirex2_mean(raw_item: Any, n_targets: int, max_h: int) -> np.ndarray:
    """Extract RMSE-optimal quantile-mean forecast of shape ``(n_targets, max_h)`` from TiRex-2 output."""

    arr = (
        raw_item.detach().float().cpu().numpy()
        if hasattr(raw_item, "detach")
        else np.asarray(raw_item, dtype=np.float64)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if arr.ndim == 3:
            if arr.shape[0] != n_targets and arr.shape[1] == n_targets:
                arr = np.swapaxes(arr, 0, 1)
            if arr.shape[0] != n_targets:
                raise ValueError(
                    f"unexpected TiRex-2 3D forecast shape {arr.shape}, expected n_targets={n_targets}"
                )
            if arr.shape[2] == max_h:
                out = np.nanmean(arr, axis=1)
            elif arr.shape[1] == max_h:
                out = np.nanmean(arr, axis=2)
            else:
                raise ValueError(
                    f"unexpected TiRex-2 3D forecast shape {arr.shape}, expected horizon axis {max_h}"
                )
        elif arr.ndim == 2:
            if n_targets == 1:
                if arr.shape[1] == max_h:
                    out = np.nanmean(arr, axis=0, keepdims=True)
                elif arr.shape[0] == max_h:
                    out = np.nanmean(arr, axis=1, keepdims=True).T
                else:
                    raise ValueError(
                        f"unexpected TiRex-2 2D forecast shape {arr.shape}, expected an axis of length {max_h}"
                    )
            elif arr.shape == (n_targets, max_h):
                out = arr
            else:
                raise ValueError(
                    f"unexpected TiRex-2 2D forecast shape {arr.shape} for n_targets={n_targets}, max_h={max_h}"
                )
        elif arr.ndim == 1 and n_targets == 1 and arr.size >= max_h:
            out = arr[:max_h][None, :]
        else:
            raise ValueError(f"unexpected TiRex-2 forecast shape {arr.shape}")
    out_arr = np.asarray(out, dtype=np.float64)
    if out_arr.shape[0] != n_targets or out_arr.shape[1] < max_h:
        raise ValueError(f"extracted TiRex-2 shape {out_arr.shape} incompatible with ({n_targets}, {max_h})")
    return out_arr[:, :max_h]


def _per_window_causal_fallback(y_row: np.ndarray, fit_med: float | None = None) -> float:
    """Strictly per-item fallback value using only fit_med or finite values inside y_row itself."""

    if fit_med is not None and math.isfinite(float(fit_med)):
        return float(fit_med)
    fin = y_row[np.isfinite(y_row)]
    return float(np.median(fin)) if fin.size else 0.0


def _clean_exog_window_col(
    col_seq: np.ndarray,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> np.ndarray:
    arr = np.asarray(col_seq, dtype=np.float64)
    if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi) and hi > lo:
        arr = np.where(np.isfinite(arr), np.clip(arr, lo, hi), np.nan)
    return arr.astype(np.float32, copy=False)


def _safe_abs_corr_1d(a: np.ndarray, b: np.ndarray, min_overlap: int = 8) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(np.count_nonzero(mask)) < min_overlap:
        return 0.0
    xa = a[mask]
    xb = b[mask]
    sa = float(np.std(xa))
    sb = float(np.std(xb))
    if not math.isfinite(sa) or not math.isfinite(sb) or sa <= 1e-12 or sb <= 1e-12:
        return 0.0
    c = float(np.mean((xa - np.mean(xa)) * (xb - np.mean(xb))) / (sa * sb))
    return abs(c) if math.isfinite(c) else 0.0


def _resolve_target_cov_indices(
    ti: int,
    n_cols: int,
    windows: np.ndarray,
    *,
    live_exog_mask: np.ndarray | None,
    selected_cov_indices: np.ndarray | None,
    max_covariates: int,
    n_targets: int = 1,
) -> list[int]:
    """Resolve up to ``max_covariates`` causal covariate column indices for target ``ti``."""

    if selected_cov_indices is not None and selected_cov_indices.ndim == 2 and ti < selected_cov_indices.shape[0]:
        chosen = [
            int(c)
            for c in selected_cov_indices[ti].tolist()
            if 0 <= int(c) < n_cols and int(c) != ti
        ]
        return chosen
    cands = [
        ci
        for ci in range(n_cols)
        if ci != ti and (live_exog_mask is None or ci >= live_exog_mask.size or int(live_exog_mask[ci]) != 0)
    ]
    if max_covariates <= 0 or len(cands) <= max_covariates:
        return cands
    if windows.shape[0] == 0:
        return cands[:max_covariates]
    # Strictly causal single-window fallback selection using windows[0] (only past history).
    ref = windows[0]
    n_rows = ref.shape[0]
    min_ov = max(6, min(24, int(0.08 * n_rows)))
    eff_nt = max(1, int(n_targets))
    y_col = ref[:, ti]
    peer_scored: list[tuple[float, int]] = []
    exog_scored: list[tuple[float, int]] = []
    for ci in cands:
        x_col = ref[:, ci]
        fin_x = x_col[np.isfinite(x_col)]
        cov = float(fin_x.size) / float(max(1, n_rows))
        if cov < 0.05 or fin_x.size < min_ov:
            continue
        std_x = float(np.std(fin_x))
        if not math.isfinite(std_x) or std_x <= 1e-8:
            continue
        r0 = _safe_abs_corr_1d(x_col, y_col, min_overlap=min_ov)
        r1 = _safe_abs_corr_1d(x_col[:-1], y_col[1:], min_overlap=min_ov) if n_rows > min_ov + 1 else 0.0
        sc = max(r0, r1) * math.sqrt(max(0.0, cov))
        if ci < eff_nt:
            peer_scored.append((sc, ci))
        else:
            exog_scored.append((sc, ci))
    if not peer_scored and not exog_scored:
        return cands[:max_covariates]
    peer_scored.sort(key=lambda pair: (-pair[0], pair[1]))
    exog_scored.sort(key=lambda pair: (-pair[0], pair[1]))
    chosen_list: list[int] = []
    deferred: list[int] = []
    for _sc, ci in (*peer_scored, *exog_scored):
        if len(chosen_list) >= max_covariates:
            break
        col_c = ref[:, ci]
        if any(_safe_abs_corr_1d(col_c, ref[:, prev], min_overlap=min_ov) > 0.985 for prev in chosen_list):
            deferred.append(ci)
        else:
            chosen_list.append(ci)
    for ci in deferred:
        if len(chosen_list) >= max_covariates:
            break
        chosen_list.append(ci)
    return chosen_list


_CHRONOS_BOLT_REPOS: dict[str, str] = {
    "chronos_bolt": "amazon/chronos-bolt-small",
    "chronos_bolt_small": "amazon/chronos-bolt-small",
    "chronos_bolt_base": "amazon/chronos-bolt-base",
    "chronos_bolt_mini": "amazon/chronos-bolt-mini",
    "chronos_bolt_tiny": "amazon/chronos-bolt-tiny",
}
_SUPPORTED_TSFM_MODELS: frozenset[str] = frozenset({
    "chronos2_univar",
    "chronos2_cov",
    "chronos3_univar",
    "chronos3_cov",
    "timesfm25",
    "tirex2",
    *_CHRONOS_BOLT_REPOS.keys(),
})


_SAFE_TSFM_CONTROL_BLIND_BUCKETS: frozenset[str] = frozenset({"environment", "calendar", "forecast"})


def _parse_tsfm_mask_future_columns(
    raw: Any,
    global_out: set[str],
    by_target_out: dict[str, set[str]],
) -> None:
    """Parse global or per-target ``mask_future_columns`` into global & per-target sets."""

    if raw is None:
        return
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            tk = str(k or "").strip()
            if not tk:
                continue
            if v is None:
                cols_k: set[str] = set()
            elif isinstance(v, str):
                c = v.strip()
                cols_k = {c} if c else set()
            elif isinstance(v, (Sequence, set, frozenset)):
                cols_k = {str(c).strip() for c in v if str(c).strip()}
            else:
                cols_k = set()
            if tk == "*":
                global_out.update(cols_k)
            else:
                by_target_out.setdefault(tk, set()).update(cols_k)
    elif isinstance(raw, str):
        c = raw.strip()
        if c:
            global_out.add(c)
    elif isinstance(raw, (Sequence, set, frozenset)):
        global_out.update(str(c).strip() for c in raw if str(c).strip())


def _resolve_tsfm_action_policy(
    spec: Mapping[str, Any],
    params: Mapping[str, Any],
    *,
    n_cols: int,
    targets: Sequence[str],
) -> dict[str, Any]:
    """Resolve shared per-target causal action policy metadata for covariate TSFMs."""

    control_blind = bool(params.get("control_blind", False))
    raw_fcols = params.get("future_columns")
    if not raw_fcols and isinstance(spec, Mapping):
        raw_fcols = spec.get("known_future_columns")
        if not raw_fcols:
            raw_fcols = [
                str(e["name"])
                for e in (spec.get("known_future_specs") or ())
                if isinstance(e, Mapping) and e.get("name")
            ]
    fut_col_names = [str(c) for c in (raw_fcols or ())]
    col_roles = _tabular_features.task_column_roles(spec)
    fut_roles = _tabular_features.task_future_roles(spec)
    sp_pol, sp_mask = _tabular_features.infer_action_policy_from_specs([spec])
    eff_pol, eff_mask = _tabular_features._merge_action_policies(
        sp_pol,
        sp_mask,
        params.get("action_policy"),
        params.get("control_mask"),
    )
    mask_fcols_global: set[str] = set()
    mask_fcols_by_target: dict[str, set[str]] = {}
    _parse_tsfm_mask_future_columns(params.get("mask_future_columns"), mask_fcols_global, mask_fcols_by_target)
    _parse_tsfm_mask_future_columns(params.get("masked_future_columns"), mask_fcols_global, mask_fcols_by_target)
    raw_mask_roles = params.get("mask_future_roles")
    if raw_mask_roles is not None:
        if isinstance(raw_mask_roles, str):
            role_items = [raw_mask_roles]
        elif isinstance(raw_mask_roles, (Sequence, set, frozenset)):
            role_items = [str(r) for r in raw_mask_roles if str(r or "").strip()]
        else:
            role_items = []
        target_roles = {_canonical_role(r) for r in role_items if str(r or "").strip()}
        raw_role_names = {str(r).strip().lower() for r in role_items if str(r or "").strip()}
        pairings = (
            {str(k): str(v) for k, v in (spec.get("future_pairings") or {}).items()}
            if isinstance(spec, Mapping) and isinstance(spec.get("future_pairings"), Mapping)
            else {}
        )
        check_fcols = list(fut_col_names) if fut_col_names else list(fut_roles.keys()) or list(col_roles.keys())
        for cname in check_fcols:
            raw_r = fut_roles.get(cname, "") or col_roles.get(cname, "")
            if not raw_r and cname in pairings:
                raw_r = col_roles.get(pairings[cname], "")
            if not raw_r:
                continue
            if _canonical_role(raw_r) in target_roles or str(raw_r).strip().lower() in raw_role_names:
                mask_fcols_global.add(cname)

    raw_hcols = params.get("history_columns")
    if not raw_hcols and isinstance(spec, Mapping):
        raw_spec_cols = spec.get("columns") or ()
        raw_hcols = [
            str(c["name"]) if isinstance(c, Mapping) and c.get("name") else str(c)
            for c in raw_spec_cols
            if (isinstance(c, Mapping) and c.get("name")) or (isinstance(c, str) and c)
        ]
    past_col_names: list[str] = []
    if raw_hcols:
        hlist = [str(c) for c in raw_hcols if str(c) != "segment_id"]
        if len(hlist) == n_cols:
            t_list = [str(t) for t in targets]
            if t_list and all(t in hlist for t in t_list):
                rest = [c for c in hlist if c not in t_list]
                past_col_names = [*t_list, *rest]
            else:
                past_col_names = hlist
    if not past_col_names:
        t_list = [str(t) for t in targets]
        past_col_names = [
            t_list[ci] if ci < len(t_list) else f"col_{ci}"
            for ci in range(n_cols)
        ]
    return {
        "control_blind": control_blind,
        "fut_col_names": fut_col_names,
        "past_col_names": past_col_names,
        "col_roles": col_roles,
        "fut_roles": fut_roles,
        "action_policy": eff_pol,
        "control_mask": eff_mask,
        "mask_future_columns": mask_fcols_global,
        "mask_future_columns_by_target": mask_fcols_by_target,
    }


def _tsfm_channel_masks_for_target(
    t_name: str,
    *,
    n_cols: int,
    n_fut_ch: int,
    f2p_map: Sequence[int] | None,
    policy_ctx: Mapping[str, Any],
) -> tuple[set[int], set[int], set[int]]:
    """Return ``(masked_past_cols, masked_fut_cols, masked_fut_by_policy)`` for target ``t_name``."""

    control_blind = bool(policy_ctx["control_blind"])
    fut_col_names: Sequence[str] = policy_ctx["fut_col_names"]
    past_col_names: Sequence[str] = policy_ctx["past_col_names"]
    col_roles: Mapping[str, str] = policy_ctx["col_roles"]
    fut_roles: Mapping[str, str] = policy_ctx["fut_roles"]
    eff_pol = policy_ctx["action_policy"]
    eff_mask = policy_ctx["control_mask"]
    mask_fcols_global: set[str] = policy_ctx["mask_future_columns"]
    mask_fcols_by_target: Mapping[str, set[str]] = policy_ctx.get("mask_future_columns_by_target") or {}
    mask_fcols = mask_fcols_global | set(mask_fcols_by_target.get(t_name, ()))
    has_target_ctrl_mask = bool(eff_mask and (t_name in eff_mask or "*" in eff_mask))

    masked_past: set[int] = set()
    for ci in range(n_cols):
        pname = past_col_names[ci] if ci < len(past_col_names) else f"col_{ci}"
        raw_r = col_roles.get(pname, "") or fut_roles.get(pname, "")
        bucket = _tabular_features.canonical_role_bucket(raw_r)
        is_act = bucket == "action" or (not raw_r and _tabular_features.canonical_role_bucket(pname) == "action")
        mode_p = _tabular_features.resolve_action_mode(
            t_name,
            pname,
            action_policy=eff_pol,
            control_mask=eff_mask,
            mask_future_columns=None,
            control_blind=control_blind,
            is_action_col=is_act,
        )
        if mode_p == "masked":
            masked_past.add(ci)

    masked_fut: set[int] = set()
    masked_fut_policy: set[int] = set()
    for ci in range(n_fut_ch):
        p_idx = int(f2p_map[ci]) if (f2p_map is not None and ci < len(f2p_map)) else -1
        if ci < len(fut_col_names):
            fname = fut_col_names[ci]
            raw_r = fut_roles.get(fname, "") or col_roles.get(fname, "")
            bucket = _tabular_features.canonical_role_bucket(raw_r)
            is_act = bucket == "action" or (not raw_r and _tabular_features.canonical_role_bucket(fname) == "action")
            unknown_cb = (
                control_blind
                and not raw_r
                and _tabular_features.canonical_role_bucket(fname) not in _SAFE_TSFM_CONTROL_BLIND_BUCKETS
            )
            mode_pol = (
                "masked"
                if unknown_cb
                else _tabular_features.resolve_action_mode(
                    t_name,
                    fname,
                    action_policy=eff_pol,
                    control_mask=eff_mask,
                    mask_future_columns=None,
                    control_blind=control_blind,
                    is_action_col=is_act,
                )
            )
            mode_all = (
                "masked"
                if (mode_pol == "masked" or fname in mask_fcols)
                else "free"
            )
        else:
            mode_pol = "masked" if (control_blind or has_target_ctrl_mask) else "free"
            mode_all = mode_pol

        if 0 <= p_idx < n_cols and p_idx in masked_past:
            mode_pol = "masked"
            mode_all = "masked"
        if mode_pol == "masked":
            masked_fut_policy.add(ci)
            if 0 <= p_idx < n_cols:
                masked_past.add(p_idx)
        if mode_all == "masked":
            masked_fut.add(ci)

    return masked_past, masked_fut, masked_fut_policy


def _apply_tsfm_nonneg_zero_guard(
    out_preds: np.ndarray,
    windows: np.ndarray,
    spec: Mapping[str, Any],
    targets: Sequence[str],
    *,
    fit_lo: np.ndarray | None = None,
    fit_min: np.ndarray | None = None,
    future_covariates: np.ndarray | None = None,
    future_to_past_col_map: Sequence[int] | None = None,
    params: Mapping[str, Any] | None = None,
    xreg_used_mask: np.ndarray | None = None,
) -> None:
    """Pin identically-zero non-negative target segments to exact ``0.0`` to prevent TSFM drift."""

    n_items, seq_len, n_cols = windows.shape
    n_targets = min(out_preds.shape[1], n_cols)
    raw_s = spec.get("season_steps") if isinstance(spec, Mapping) else None
    s_val = int(raw_s) if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and int(raw_s) > 1 else 0
    raw_hs = [int(h) for h in (spec.get("horizons") or (1,))] if isinstance(spec, Mapping) else [1]
    lags = _tabular_features.dynamic_lag_offsets(s_val, max(raw_hs) if raw_hs else 1)
    tail_win = max(int(lags[-1]), 8)

    fcov_arr: np.ndarray | None = None
    policy_ctx: dict[str, Any] | None = None
    f2p_list: list[int] | None = (
        [int(v) for v in future_to_past_col_map] if future_to_past_col_map is not None else None
    )
    if future_covariates is not None:
        arr_f = np.asarray(future_covariates, dtype=np.float64)
        if arr_f.ndim == 2 and n_items == 1:
            arr_f = arr_f[None, :, :]
        elif arr_f.ndim == 2 and arr_f.shape[0] == n_items:
            arr_f = arr_f[:, :, None]
        if arr_f.ndim == 3 and arr_f.shape[0] == n_items and arr_f.shape[2] > 0:
            fcov_arr = arr_f
            policy_ctx = _resolve_tsfm_action_policy(spec, params or {}, n_cols=n_cols, targets=targets)

    nonneg_ref = fit_min if fit_min is not None else fit_lo
    for ti in range(n_targets):
        t_name = str(targets[ti]) if ti < len(targets) else f"target_{ti}"
        lo_b, _hi_b = _tabular_features.parse_target_bounds(spec, t_name)
        if lo_b is None and nonneg_ref is not None and ti < nonneg_ref.size:
            fl = float(nonneg_ref[ti])
            if math.isfinite(fl) and fl < -1e-12:
                continue

        active_ctrl_pairs: list[tuple[int, int]] = []
        if fcov_arr is not None and policy_ctx is not None:
            n_fch = int(fcov_arr.shape[2])
            fut_col_names = policy_ctx["fut_col_names"]
            past_col_names = policy_ctx["past_col_names"]
            past_name_to_idx = {str(c): idx for idx, c in enumerate(past_col_names)}
            fut_roles = policy_ctx["fut_roles"]
            col_roles = policy_ctx["col_roles"]
            _, masked_fut_ti, _ = _tsfm_channel_masks_for_target(
                t_name,
                n_cols=n_cols,
                n_fut_ch=n_fch,
                f2p_map=f2p_list,
                policy_ctx=policy_ctx,
            )
            for ci in range(n_fch):
                if ci in masked_fut_ti:
                    continue
                if ci < len(fut_col_names):
                    fname = fut_col_names[ci]
                    raw_r = fut_roles.get(fname, "") or col_roles.get(fname, "")
                    bucket = _tabular_features.canonical_role_bucket(raw_r)
                    is_act = bucket == "action" or (
                        not raw_r and _tabular_features.canonical_role_bucket(fname) == "action"
                    )
                    if is_act:
                        p_idx = (
                            f2p_list[ci]
                            if (f2p_list is not None and ci < len(f2p_list))
                            else past_name_to_idx.get(fname, -1)
                        )
                        active_ctrl_pairs.append((ci, p_idx))

        past_tail_start = max(0, seq_len - (tail_win + 1))
        for i in range(n_items):
            if (
                active_ctrl_pairs
                and fcov_arr is not None
                and (xreg_used_mask is None or bool(xreg_used_mask[i, ti]))
            ):
                has_newly_activated_ctrl = False
                for ci, p_idx in active_ctrl_pairs:
                    f_ch = fcov_arr[i, :, ci]
                    fin_f = f_ch[np.isfinite(f_ch)]
                    if fin_f.size == 0 or float(np.max(np.abs(fin_f))) <= 1e-12:
                        continue
                    # Skip clamping when an active future control turns ON from a zero/inactive past tail
                    # (or has no paired past column); keep clamping if past control was already non-zero
                    # throughout the zero-target segment.
                    if 0 <= p_idx < n_cols and p_idx != ti:
                        p_ch = windows[i, past_tail_start:, p_idx]
                        fin_p = p_ch[np.isfinite(p_ch)]
                        if fin_p.size > 0 and float(np.max(np.abs(fin_p))) > 1e-12:
                            continue
                    has_newly_activated_ctrl = True
                    break
                if has_newly_activated_ctrl:
                    continue
            y_row = windows[i, :, ti]
            fin_cnt = int(np.count_nonzero(np.isfinite(y_row)))
            if fin_cnt == 0:
                continue
            if lo_b is None and fin_cnt < 2:
                continue
            if _tabular_features.is_constant_zero_target_segment(
                y_row,
                lower_bound=lo_b,
                tail_window=tail_win,
            ):
                out_preds[i, ti, :] = 0.0


def _call_chronos_bolt_chunk(
    pipe: Any,
    chunk_arrs: Sequence[np.ndarray],
    max_h: int,
    bs: int,
) -> np.ndarray:
    """Invoke ``ChronosBoltPipeline`` safely across chronos-forecasting 1.x/2.x/3.x signatures."""

    np_list = [np.asarray(a, dtype=np.float32) for a in chunk_arrs]
    uniform_len = bool(np_list) and len({int(a.shape[0]) for a in np_list}) == 1
    mat = np.stack(np_list, axis=0) if uniform_len else None
    try:
        import torch  # type: ignore[import-not-found]

        ctx_tensor: Any = (
            torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float32)) if mat is not None else None
        )
        ctx_list: Any = [torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in np_list]
    except Exception:
        ctx_tensor = mat
        ctx_list = np_list
    ctx_candidates = (ctx_tensor, ctx_list) if ctx_tensor is not None else (ctx_list,)

    if hasattr(pipe, "predict_quantiles"):
        fn = pipe.predict_quantiles
        extra_kw = _disable_cross_learning_kwargs(pipe, fn)
        try:
            sig_params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            sig_params = {}
        arg_name = "context" if "context" in sig_params else ("inputs" if "inputs" in sig_params else None)
        has_bs = "batch_size" in sig_params
        q_levels = list(_CHRONOS_QUANTILE_GRID)
        attempts: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        for ctx_obj in ctx_candidates:
            base_kw: dict[str, Any] = {
                "prediction_length": max_h,
                "quantile_levels": q_levels,
                **extra_kw,
            }
            if has_bs:
                base_kw["batch_size"] = bs
            if arg_name is not None:
                attempts.append(((), {arg_name: ctx_obj, **base_kw}))
            attempts.append(((ctx_obj,), dict(base_kw)))
            if extra_kw or has_bs:
                minimal_kw = {"prediction_length": max_h, "quantile_levels": q_levels}
                if arg_name is not None:
                    attempts.append(((), {arg_name: ctx_obj, **minimal_kw}))
                attempts.append(((ctx_obj,), minimal_kw))
        last_exc: Exception | None = None
        for p_args, p_kw in attempts:
            try:
                q, m = fn(*p_args, **p_kw)
                return _extract_chronos_point(q, m, len(chunk_arrs), max_h, quantile_axis=-1)
            except TypeError as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc

    fn_pred = pipe.predict
    extra_kw_p = _disable_cross_learning_kwargs(pipe, fn_pred)
    for ctx_obj in ctx_candidates:
        try:
            fc = fn_pred(ctx_obj, prediction_length=max_h, **extra_kw_p)
            return _extract_chronos_point(fc, None, len(chunk_arrs), max_h, quantile_axis=-2)
        except TypeError:
            try:
                fc = fn_pred(ctx_obj, prediction_length=max_h)
                return _extract_chronos_point(fc, None, len(chunk_arrs), max_h, quantile_axis=-2)
            except TypeError:
                continue
    fallback_ctx = ctx_tensor if ctx_tensor is not None else ctx_list
    fc = fn_pred(fallback_ctx, prediction_length=max_h)
    return _extract_chronos_point(fc, None, len(chunk_arrs), max_h, quantile_axis=-2)


def _extract_timesfm_point(raw_out: Any, n_items: int, max_h: int) -> np.ndarray:
    pt = raw_out[0] if isinstance(raw_out, tuple) else raw_out
    if hasattr(pt, "detach"):
        arr = pt.detach().float().cpu().numpy()
    elif isinstance(pt, list):
        arr = np.vstack([np.asarray(row, dtype=np.float64).reshape(-1)[:max_h] for row in pt])
    else:
        arr = np.asarray(pt, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    out = np.full((n_items, max_h), np.nan, dtype=np.float64)
    out[: min(n_items, arr.shape[0]), : min(max_h, arr.shape[1])] = arr[:n_items, :max_h]
    return out


def _call_timesfm_xreg_chunk(
    model: Any,
    chunk_items: Sequence[tuple[np.ndarray, dict[str, np.ndarray]]],
    max_h: int,
    *,
    xreg_mode: str = "xreg + timesfm",
    ridge: float = 1.0,
) -> np.ndarray:
    """Call ``model.forecast_with_covariates(...)`` adapting cleanly to TimesFM 2.x/3.x signatures."""

    fn = model.forecast_with_covariates
    inputs_list = [np.asarray(arr, dtype=np.float32) for arr, _ in chunk_items]
    cov_names = sorted(chunk_items[0][1].keys()) if chunk_items else []
    dyn_num: dict[str, list[np.ndarray]] = {
        cname: [np.asarray(covs[cname], dtype=np.float32) for _, covs in chunk_items]
        for cname in cov_names
    }
    try:
        sig_params = inspect.signature(fn).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
    except (TypeError, ValueError):
        sig_params = {}
        has_var_kw = True

    kw: dict[str, Any] = {
        "inputs": inputs_list,
        "dynamic_numerical_covariates": dyn_num,
    }
    optional_kw: dict[str, Any] = {
        "horizon": max_h,
        "xreg_mode": str(xreg_mode or "xreg + timesfm"),
        "ridge": float(ridge),
        "normalize_xreg_target_per_input": True,
    }
    for k, v in optional_kw.items():
        if has_var_kw or k in sig_params:
            kw[k] = v
    raw_out = fn(**kw)
    return _extract_timesfm_point(raw_out, len(chunk_items), max_h)


def _run_tsfm_batch(
    model_id: str,
    windows: np.ndarray,
    spec: Mapping[str, Any],
    *,
    device: str,
    params: Mapping[str, Any],
    origin_steps: np.ndarray | None = None,
    covariates: np.ndarray | None = None,
    future_covariates: np.ndarray | None = None,
    future_to_past_col_map: np.ndarray | Sequence[int] | None = None,
    fit_medians: np.ndarray | None = None,
    fit_means: np.ndarray | None = None,
    fit_stds: np.ndarray | None = None,
    fit_min: np.ndarray | None = None,
    fit_lo: np.ndarray | None = None,
    fit_hi: np.ndarray | None = None,
    live_exog_mask: np.ndarray | None = None,
    selected_cov_indices: np.ndarray | None = None,
    valid_lengths: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    targets = list(spec.get("targets") or [])
    horizons = [int(h) for h in (spec.get("horizons") or [1])]
    n_targets = len(targets) if targets else windows.shape[2]
    max_h = max(horizons)
    n_items, seq_len, n_cols = windows.shape
    vlen_list: list[int] | None = None
    if valid_lengths is not None:
        raw_vl = np.asarray(valid_lengths, dtype=np.int64).reshape(-1)
        if raw_vl.size == n_items:
            vlen_list = [max(1, min(seq_len, int(v))) for v in raw_vl.tolist()]
    season_steps = int(spec.get("season_steps") or 24)
    batch_size = int(params.get("batch_size", 32))
    raw_max_cov = params.get("max_covariates")
    max_covariates = int(raw_max_cov) if raw_max_cov is not None else 0

    if covariates is not None:
        cov_arr = np.asarray(covariates, dtype=np.float64)
        if cov_arr.ndim == 1 and n_items == 1:
            cov_arr = cov_arr[None, :, None]
        elif cov_arr.ndim == 2:
            cov_arr = cov_arr[None, :, :] if n_items == 1 else cov_arr[:, :, None]
        if cov_arr.ndim != 3 or cov_arr.shape[0] != n_items:
            raise ValueError(
                f"covariates shape {cov_arr.shape} is incompatible with batch size {n_items}"
            )
        if cov_arr.shape[1] > seq_len:
            cov_arr = cov_arr[:, -seq_len:, :]
        elif cov_arr.shape[1] < seq_len:
            pad = np.full((n_items, seq_len - cov_arr.shape[1], cov_arr.shape[2]), np.nan, dtype=np.float64)
            cov_arr = np.concatenate([pad, cov_arr], axis=1)
        covariates = cov_arr

    if future_covariates is not None:
        fcov_arr = np.asarray(future_covariates, dtype=np.float64)
        if fcov_arr.ndim == 1 and n_items == 1:
            fcov_arr = fcov_arr[None, :, None]
        elif fcov_arr.ndim == 2:
            fcov_arr = fcov_arr[None, :, :] if n_items == 1 else fcov_arr[:, :, None]
        if fcov_arr.ndim != 3 or fcov_arr.shape[0] != n_items:
            raise ValueError(
                f"future_covariates shape {fcov_arr.shape} is incompatible with batch size {n_items}"
            )
        if fcov_arr.shape[1] < max_h:
            raise ValueError(
                f"future_covariates length {fcov_arr.shape[1]} is shorter than max horizon {max_h}"
            )
        future_covariates = fcov_arr[:, :max_h, :]

    f2p_map: list[int] | None = None
    if future_covariates is not None and future_to_past_col_map is not None:
        raw_f2p = np.asarray(future_to_past_col_map, dtype=np.int64).reshape(-1)
        if raw_f2p.size != future_covariates.shape[2]:
            raise ValueError(
                f"future_to_past_col_map length {raw_f2p.size} does not match "
                f"future_covariates channels {future_covariates.shape[2]}"
            )
        f2p_map = [int(v) for v in raw_f2p.tolist()]

    past_clock = None
    fut_clock = None
    if origin_steps is not None and origin_steps.size == n_items:
        p_off = np.arange(seq_len - 1, -1, -1, dtype=np.int64)
        f_off = np.arange(1, max_h + 1, dtype=np.int64)
        past_clock = _clock_harmonics(origin_steps[:, None] - p_off[None, :], season_steps)
        valid_past_rows = np.any(np.isfinite(windows), axis=2)
        if not bool(np.all(valid_past_rows)):
            past_clock = np.where(valid_past_rows[:, :, None], past_clock, np.nan)
        fut_clock = _clock_harmonics(origin_steps[:, None] + f_off[None, :], season_steps)

    out_preds = np.full((n_items, n_targets, len(horizons)), np.nan, dtype=np.float64)
    guard_info: dict[str, Any] = {
        "batch_size_used": batch_size,
        "cross_batch_max_diff": 0.0,
        "device_used": _normalize_device_label(device) or "cpu",
    }

    def _update_guard_info(safe_bs: int, max_diff: float, *, first: bool) -> None:
        guard_info["batch_size_used"] = int(safe_bs) if first else min(int(guard_info["batch_size_used"]), int(safe_bs))
        if not math.isfinite(float(max_diff)):
            guard_info["cross_batch_max_diff"] = None
            guard_info["cross_batch_nonfinite"] = True
        elif not guard_info.get("cross_batch_nonfinite"):
            prev_diff = guard_info.get("cross_batch_max_diff")
            guard_info["cross_batch_max_diff"] = max(
                float(prev_diff) if prev_diff is not None else 0.0,
                float(max_diff),
            )

    if model_id not in _SUPPORTED_TSFM_MODELS:
        raise ValueError(f"unsupported TSFM model_id {model_id!r}")
    if n_items == 0:
        return out_preds, guard_info

    def _run_chronos_items_with_fp16_guard(
        repo_id_arg: str,
        pipe_arg: Any,
        items_arg: Sequence[Any],
        req_bs_arg: int,
        make_runner: Callable[[Any], Callable[[Sequence[Any], int], np.ndarray]],
        *,
        allow_fp16_exception_fallback: bool = True,
    ) -> tuple[Any, np.ndarray, int, float]:
        """Run Chronos target batch; automatically reload in FP32 and retry if FP16 yields non-finite values."""

        cache_key = f"chronos::{repo_id_arg}::{device}"
        cur_pipe = pipe_arg
        cur_dtype = _MODEL_DTYPE_USED.get(cache_key)
        if cur_dtype:
            guard_info["dtype_used"] = cur_dtype
        runner = make_runner(cur_pipe)

        need_fp32_fallback = False
        safe_bs_out = 1
        max_diff_out = 0.0
        fc_mat_out: np.ndarray | None = None
        try:
            safe_bs_out, max_diff_out = _enforce_cross_batch_independence(items_arg, runner, req_bs_arg)
            if cur_dtype == "float16" and not math.isfinite(float(max_diff_out)):
                need_fp32_fallback = True
            else:
                fc_mat_out = np.stack(_run_batched_with_oom_backoff(items_arg, runner, safe_bs_out), axis=0)
                if cur_dtype == "float16" and fc_mat_out.size > 0 and not np.all(np.isfinite(fc_mat_out)):
                    need_fp32_fallback = True
        except (RuntimeError, ValueError) as exc:
            if allow_fp16_exception_fallback and cur_dtype == "float16" and not _is_oom_error(exc):
                need_fp32_fallback = True
            else:
                raise

        if need_fp32_fallback:
            _MODEL_CACHE.pop(cache_key, None)
            _MODEL_DTYPE_USED.pop(cache_key, None)
            _CHRONOS_FORCE_FP32_KEYS.add(cache_key)
            _clear_accelerator_cache()
            cur_pipe = _load_chronos(repo_id_arg, device)
            guard_info["fp16_fallback_fp32"] = True
            guard_info["dtype_used"] = _MODEL_DTYPE_USED.get(cache_key, "float32")
            runner_fp32 = make_runner(cur_pipe)
            safe_bs_out, max_diff_out = _enforce_cross_batch_independence(items_arg, runner_fp32, req_bs_arg)
            fc_mat_out = np.stack(_run_batched_with_oom_backoff(items_arg, runner_fp32, safe_bs_out), axis=0)

        assert fc_mat_out is not None
        return cur_pipe, fc_mat_out, safe_bs_out, max_diff_out

    if model_id in _CHRONOS_BOLT_REPOS:
        repo_id = _CHRONOS_BOLT_REPOS[model_id]
        pipe = _load_chronos(repo_id, device)
        fb_prov = _MODEL_HF_FALLBACK_INFO.get(f"chronos::{repo_id}::{device}")
        if fb_prov is not None:
            guard_info["hf_fallback_provenance"] = dict(fb_prov)
        guard_info["covariates_supported"] = False
        if future_covariates is not None or covariates is not None:
            guard_info["covariates_ignored"] = True
        items_bolt_all: list[np.ndarray] = []
        bolt_coords: list[tuple[int, int]] = []
        bolt_fallbacks = np.empty((n_targets, n_items), dtype=np.float64)
        for ti in range(n_targets):
            y_win = windows[:, :, ti]
            fit_m = float(fit_medians[ti]) if (fit_medians is not None and ti < fit_medians.size) else None
            for i in range(n_items):
                y_i = y_win[i, seq_len - vlen_list[i] :] if vlen_list is not None else y_win[i]
                med_i = _per_window_causal_fallback(y_i, fit_m)
                imp_i = _causal_impute_1d(y_i, med_i)
                items_bolt_all.append(imp_i.astype(np.float32))
                bolt_coords.append((ti, i))
                bolt_fallbacks[ti, i] = float(imp_i[-1]) if imp_i.size else med_i

        def _make_bolt_runner(p_obj: Any) -> Callable[[Sequence[Any], int], np.ndarray]:
            def _run_chunk_bolt(chunk_arrs: Sequence[Any], bs: int) -> np.ndarray:
                return _call_chronos_bolt_chunk(p_obj, chunk_arrs, max_h, bs)

            return _run_chunk_bolt

        pipe, fc_mat_all, safe_bs, max_diff = _run_chronos_items_with_fp16_guard(
            repo_id, pipe, items_bolt_all, batch_size, _make_bolt_runner
        )
        _update_guard_info(safe_bs, max_diff, first=True)
        for row_idx, (ti, i) in enumerate(bolt_coords):
            fb_val = float(bolt_fallbacks[ti, i])
            for hi, h in enumerate(horizons):
                v = float(fc_mat_all[row_idx, h - 1])
                out_preds[i, ti, hi] = v if math.isfinite(v) else fb_val
        guard_info["point_extract_mode"] = f"quantile_grid_mean_{len(_CHRONOS_QUANTILE_GRID)}"
        _apply_tsfm_nonneg_zero_guard(out_preds, windows, spec, targets, fit_lo=fit_lo, fit_min=fit_min)
        return out_preds, guard_info

    if model_id in ("chronos2_univar", "chronos2_cov", "chronos3_univar", "chronos3_cov"):
        repo_id = "amazon/chronos-3-small" if model_id.startswith("chronos3") else "amazon/chronos-2"
        use_cov = model_id.endswith("_cov")
        guard_info["covariates_supported"] = bool(use_cov)
        if not use_cov and (future_covariates is not None or covariates is not None):
            guard_info["covariates_ignored"] = True
        pipe = _load_chronos(repo_id, device)
        fb_prov = _MODEL_HF_FALLBACK_INFO.get(f"chronos::{repo_id}::{device}")
        if fb_prov is not None:
            guard_info["hf_fallback_provenance"] = dict(fb_prov)
        tsfm_pol_ctx = (
            _resolve_tsfm_action_policy(spec, params, n_cols=n_cols, targets=targets) if use_cov else None
        )
        n_fut_ch_c = (
            int(future_covariates.shape[2])
            if (future_covariates is not None and future_covariates.ndim == 3)
            else 0
        )
        n_past_ext_c = covariates.shape[2] if (covariates is not None and covariates.ndim == 3) else 0
        per_item_cov_sel = bool(use_cov and vlen_list is not None and selected_cov_indices is None)

        c_target_masks: list[tuple[set[int], set[int], set[int]]] = []
        c_target_cov_lists: list[list[int]] = []
        c_y_seqs: list[list[np.ndarray]] = []
        c_fallbacks: list[np.ndarray] = []
        for ti in range(n_targets):
            t_name = str(targets[ti]) if ti < len(targets) else f"target_{ti}"
            fit_m = float(fit_medians[ti]) if (fit_medians is not None and ti < fit_medians.size) else None
            y_seqs_t: list[np.ndarray] = []
            fb_t = np.empty(n_items, dtype=np.float64)
            for i in range(n_items):
                start_i = (seq_len - vlen_list[i]) if vlen_list is not None else 0
                y_i = windows[i, start_i:, ti]
                med_i = _per_window_causal_fallback(y_i, fit_m)
                imp_i = _causal_impute_1d(y_i, med_i)
                fb_t[i] = float(imp_i[-1]) if imp_i.size else med_i
                y_seq = y_i.astype(np.float32, copy=True)
                if not np.any(np.isfinite(y_seq)):
                    y_seq[:] = float(med_i)
                y_seqs_t.append(y_seq)
            c_y_seqs.append(y_seqs_t)
            c_fallbacks.append(fb_t)
            if use_cov and tsfm_pol_ctx is not None:
                masks_c = _tsfm_channel_masks_for_target(
                    t_name,
                    n_cols=n_cols,
                    n_fut_ch=n_fut_ch_c,
                    f2p_map=f2p_map,
                    policy_ctx=tsfm_pol_ctx,
                )
            else:
                masks_c = (set(), set(), set())
            c_target_masks.append(masks_c)
            if use_cov and not per_item_cov_sel:
                cov_c = [
                    ci
                    for ci in _resolve_target_cov_indices(
                        ti,
                        n_cols,
                        windows,
                        live_exog_mask=live_exog_mask,
                        selected_cov_indices=selected_cov_indices,
                        max_covariates=max_covariates,
                        n_targets=n_targets,
                    )
                    if ci not in masks_c[0]
                ]
                c_target_cov_lists.append(cov_c)
                guard_info["covariates_selected"] = max(
                    int(guard_info.get("covariates_selected", 0)), len(cov_c)
                )
            else:
                c_target_cov_lists.append([])

        def _make_chronos_runner(
            p_obj: Any, *, n_targets_g: int = 1
        ) -> Callable[[Sequence[Any], int], np.ndarray]:
            q_levels = list(_CHRONOS_QUANTILE_GRID)

            def _run_chunk(chunk: Sequence[Any], bs: int) -> np.ndarray:
                if hasattr(p_obj, "predict_quantiles"):
                    extra_kw = _disable_cross_learning_kwargs(p_obj, p_obj.predict_quantiles)
                    try:
                        q, m = p_obj.predict_quantiles(
                            inputs=list(chunk), prediction_length=max_h, quantile_levels=q_levels,
                            batch_size=bs, **extra_kw,
                        )
                    except TypeError:
                        try:
                            q, m = p_obj.predict_quantiles(
                                list(chunk), prediction_length=max_h, quantile_levels=q_levels, **extra_kw,
                            )
                        except TypeError:
                            q, m = p_obj.predict_quantiles(
                                list(chunk), prediction_length=max_h, quantile_levels=q_levels
                            )
                    if n_targets_g > 1:
                        return _extract_chronos_multivar_point(
                            q, m, len(chunk), n_targets_g, max_h, quantile_axis=-1
                        )
                    return _extract_chronos_point(q, m, len(chunk), max_h, quantile_axis=-1)
                extra_kw = _disable_cross_learning_kwargs(p_obj, p_obj.predict)
                try:
                    fc = p_obj.predict(list(chunk), prediction_length=max_h, **extra_kw)
                except TypeError:
                    fc = p_obj.predict(list(chunk), prediction_length=max_h)
                if n_targets_g > 1:
                    return _extract_chronos_multivar_point(
                        fc, None, len(chunk), n_targets_g, max_h, quantile_axis=-2
                    )
                return _extract_chronos_point(fc, None, len(chunk), max_h, quantile_axis=-2)

            return _run_chunk

        def _chronos_item_sig(entry: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
            p_cov = entry.get("past_covariates")
            f_cov = entry.get("future_covariates")
            p_keys = tuple(sorted(p_cov.keys())) if isinstance(p_cov, Mapping) and p_cov else ()
            f_keys = tuple(sorted(f_cov.keys())) if isinstance(f_cov, Mapping) and f_cov else ()
            return (p_keys, f_keys)

        def _build_chronos_cov_dicts(
            i: int,
            *,
            target_set: set[int],
            target_cov_cols: Sequence[int],
            paired_past_set: set[int],
            masked_past_c: set[int],
            masked_fut_c: set[int],
            masked_fut_pol_c: set[int],
        ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
            start_i = (seq_len - vlen_list[i]) if vlen_list is not None else 0
            win_i = windows[i, start_i:, :]
            len_i = int(win_i.shape[0])
            past_cov: dict[str, np.ndarray] = {}
            for ci in target_cov_cols:
                if ci in target_set:
                    continue
                col_vals = win_i[:, ci]
                is_paired = ci in paired_past_set
                if not is_paired and live_exog_mask is None and selected_cov_indices is None:
                    fin_c = col_vals[np.isfinite(col_vals)]
                    if fin_c.size < max(2, int(0.05 * len_i)) or float(np.std(fin_c)) <= 1e-8:
                        continue
                c_lo = (
                    None
                    if is_paired
                    else (float(fit_lo[ci]) if (fit_lo is not None and ci < fit_lo.size) else None)
                )
                c_hi = (
                    None
                    if is_paired
                    else (float(fit_hi[ci]) if (fit_hi is not None and ci < fit_hi.size) else None)
                )
                past_cov[f"col_{ci}"] = _clean_exog_window_col(col_vals, lo=c_lo, hi=c_hi)
            if covariates is not None and covariates.ndim == 3:
                for ci in range(n_past_ext_c):
                    if ci in masked_fut_pol_c:
                        continue
                    past_cov[f"ext_{ci}"] = covariates[i, start_i:, ci].astype(np.float32, copy=False)
            fut_cov: dict[str, np.ndarray] = {}
            if past_clock is not None and fut_clock is not None:
                for ki in range(past_clock.shape[2]):
                    past_cov[f"clk_{ki}"] = past_clock[i, start_i:, ki].astype(np.float32, copy=False)
                    fut_cov[f"clk_{ki}"] = fut_clock[i, :, ki].astype(np.float32, copy=False)
            if future_covariates is not None and future_covariates.ndim == 3:
                for ci in range(future_covariates.shape[2]):
                    if ci in masked_fut_c:
                        continue
                    f_raw = future_covariates[i, :, ci]
                    has_fut = bool(np.any(np.isfinite(f_raw)))
                    p_idx = f2p_map[ci] if f2p_map is not None else -1
                    if 0 <= p_idx < n_cols and p_idx not in target_set and p_idx not in masked_past_c:
                        key_p = f"col_{p_idx}"
                        p_raw = win_i[:, p_idx]
                        has_fit = bool(
                            fit_min is not None
                            and p_idx < fit_min.size
                            and math.isfinite(float(fit_min[p_idx]))
                        )
                        has_past = bool(np.any(np.isfinite(p_raw)))
                        if not has_fit and not has_past and not has_fut:
                            past_cov.pop(key_p, None)
                            continue
                        if (
                            has_fit
                            and fit_medians is not None
                            and p_idx < fit_medians.size
                            and math.isfinite(float(fit_medians[p_idx]))
                        ):
                            c_med = float(fit_medians[p_idx])
                        elif has_past:
                            c_med = _per_window_causal_fallback(p_raw, None)
                        else:
                            fin_f = f_raw[np.isfinite(f_raw)]
                            c_med = float(fin_f[0]) if fin_f.size else 0.0
                        p_imp = _causal_impute_1d(p_raw, c_med)
                        last_past = float(p_imp[-1]) if p_imp.size else c_med
                        f_imp = _causal_impute_1d(f_raw, last_past)
                        past_cov[key_p] = p_imp.astype(np.float32, copy=False)
                        if key_p not in fut_cov:
                            fut_cov[key_p] = f_imp.astype(np.float32, copy=False)
                        else:
                            key_dup = f"fcol_{p_idx}_{ci}"
                            past_cov[key_dup] = past_cov[key_p]
                            fut_cov[key_dup] = f_imp.astype(np.float32, copy=False)
                    elif ci < n_past_ext_c and ci not in masked_fut_pol_c:
                        p_ext = covariates[i, start_i:, ci]
                        has_p_ext = bool(np.any(np.isfinite(p_ext)))
                        if not has_p_ext and not has_fut:
                            past_cov.pop(f"ext_{ci}", None)
                            continue
                        ext_fb = (
                            _per_window_causal_fallback(p_ext, None)
                            if has_p_ext
                            else float(f_raw[np.isfinite(f_raw)][0])
                        )
                        p_ext_imp = _causal_impute_1d(p_ext, ext_fb)
                        f_ext_imp = _causal_impute_1d(
                            f_raw, float(p_ext_imp[-1]) if p_ext_imp.size else ext_fb
                        )
                        past_cov[f"ext_{ci}"] = p_ext_imp.astype(np.float32, copy=False)
                        fut_cov[f"ext_{ci}"] = f_ext_imp.astype(np.float32, copy=False)
                    else:
                        if not has_fut:
                            continue
                        key_f = f"fext_{ci}"
                        fin_f = f_raw[np.isfinite(f_raw)]
                        f_imp = _causal_impute_1d(f_raw, float(fin_f[0]) if fin_f.size else 0.0)
                        past_cov[key_f] = np.full(len_i, np.nan, dtype=np.float32)
                        fut_cov[key_f] = f_imp.astype(np.float32, copy=False)
            return past_cov, fut_cov

        req_bs = max(4, batch_size // 2) if use_cov else batch_size
        c_mask_groups = _group_targets_by_mask(c_target_masks)
        guard_info["chronos_target_mask_groups"] = len(c_mask_groups)
        want_joint_c = bool(params.get("joint_multivar", True)) and not per_item_cov_sel
        joint_groups_succeeded_c = 0
        univar_targets_c: list[int] = []
        guard_updated_c = False

        for grp_targets in c_mask_groups:
            if len(grp_targets) >= 2 and want_joint_c:
                grp_set = set(grp_targets)
                n_tg = len(grp_targets)
                masked_past_g, masked_fut_g, masked_fut_pol_g = c_target_masks[grp_targets[0]]
                paired_past_g = (
                    {
                        p_idx
                        for ci, p_idx in enumerate(f2p_map)
                        if (
                            ci not in masked_fut_g
                            and 0 <= p_idx < n_cols
                            and p_idx not in grp_set
                            and p_idx not in masked_past_g
                        )
                    }
                    if (use_cov and f2p_map is not None)
                    else set()
                )
                joint_cov_cols: list[int] = []
                if use_cov:
                    seen_jc: set[int] = set()
                    for ti_g in grp_targets:
                        for ci in c_target_cov_lists[ti_g]:
                            if ci in grp_set or ci in masked_past_g or ci in seen_jc:
                                continue
                            seen_jc.add(ci)
                            joint_cov_cols.append(ci)
                    if max_covariates > 0 and len(joint_cov_cols) > max_covariates:
                        joint_cov_cols = joint_cov_cols[:max_covariates]

                joint_items_c: list[dict[str, Any]] = []
                for i in range(n_items):
                    tgt_stack = np.ascontiguousarray(
                        np.vstack([c_y_seqs[ti_g][i] for ti_g in grp_targets]), dtype=np.float32
                    )
                    if not use_cov:
                        joint_items_c.append({"target": tgt_stack})
                    else:
                        p_cov_j, f_cov_j = _build_chronos_cov_dicts(
                            i,
                            target_set=grp_set,
                            target_cov_cols=joint_cov_cols,
                            paired_past_set=paired_past_g,
                            masked_past_c=masked_past_g,
                            masked_fut_c=masked_fut_g,
                            masked_fut_pol_c=masked_fut_pol_g,
                        )
                        it_j: dict[str, Any] = {"target": tgt_stack}
                        if p_cov_j:
                            it_j["past_covariates"] = p_cov_j
                        if f_cov_j:
                            it_j["future_covariates"] = f_cov_j
                        joint_items_c.append(it_j)

                prev_guard_bs = guard_info.get("batch_size_used")
                prev_guard_diff = guard_info.get("cross_batch_max_diff")
                prev_guard_nf = guard_info.get("cross_batch_nonfinite")
                prev_guard_updated_c = guard_updated_c
                try:
                    sig_groups_jc: dict[tuple[tuple[str, ...], tuple[str, ...]], list[int]] = {}
                    for i_idx, it_jc in enumerate(joint_items_c):
                        sig_groups_jc.setdefault(_chronos_item_sig(it_jc), []).append(i_idx)
                    fc_joint_c = np.full((n_items, n_tg, max_h), np.nan, dtype=np.float64)
                    any_multi_jc = any(len(g) >= 2 for g in sig_groups_jc.values())
                    for grp_idxs in sig_groups_jc.values():
                        grp_items_jc = [joint_items_c[idx_g] for idx_g in grp_idxs]
                        pipe, fc_grp_jc, safe_bs_jc, max_diff_jc = _run_chronos_items_with_fp16_guard(
                            repo_id,
                            pipe,
                            grp_items_jc,
                            req_bs,
                            lambda p_obj, _ntg=n_tg: _make_chronos_runner(p_obj, n_targets_g=_ntg),
                            allow_fp16_exception_fallback=False,
                        )
                        if len(grp_items_jc) >= 2 or not any_multi_jc:
                            _update_guard_info(safe_bs_jc, max_diff_jc, first=(not guard_updated_c))
                            guard_updated_c = True
                        fc_joint_c[grp_idxs] = fc_grp_jc
                    if len(sig_groups_jc) > 1:
                        guard_info["covariate_key_groups"] = max(
                            int(guard_info.get("covariate_key_groups", 1)), len(sig_groups_jc)
                        )
                    for local_ti, ti_g in enumerate(grp_targets):
                        fb_g = c_fallbacks[ti_g]
                        for hi, h in enumerate(horizons):
                            col = fc_joint_c[:, local_ti, h - 1]
                            out_preds[:, ti_g, hi] = np.where(np.isfinite(col), col, fb_g)
                    joint_groups_succeeded_c += 1
                except Exception as exc:
                    guard_info["chronos_joint_fallback_reason"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                    guard_info["batch_size_used"] = prev_guard_bs
                    guard_info["cross_batch_max_diff"] = prev_guard_diff
                    if prev_guard_nf is None:
                        guard_info.pop("cross_batch_nonfinite", None)
                    else:
                        guard_info["cross_batch_nonfinite"] = prev_guard_nf
                    guard_updated_c = prev_guard_updated_c
                    univar_targets_c.extend(grp_targets)
            else:
                univar_targets_c.extend(grp_targets)

        if univar_targets_c:
            pack_across_targets = len(univar_targets_c) >= 2
            packed_entries_c: list[dict[str, Any]] = []
            packed_coords_c: list[tuple[int, int]] = []
            for ti in univar_targets_c:
                masked_past_c, masked_fut_c, masked_fut_pol_c = c_target_masks[ti]
                shared_target_cov_cols = c_target_cov_lists[ti]
                paired_past_set = (
                    {
                        p_idx
                        for ci, p_idx in enumerate(f2p_map)
                        if ci not in masked_fut_c and 0 <= p_idx < n_cols and p_idx != ti and p_idx not in masked_past_c
                    }
                    if (use_cov and f2p_map is not None)
                    else set()
                )
                for i in range(n_items):
                    y_seq = c_y_seqs[ti][i]
                    if not use_cov:
                        item_dict: dict[str, Any] = {"target": y_seq}
                    else:
                        if per_item_cov_sel:
                            start_i = (seq_len - vlen_list[i]) if vlen_list is not None else 0
                            win_i = windows[i, start_i:, :]
                            target_cov_cols = [
                                ci
                                for ci in _resolve_target_cov_indices(
                                    ti,
                                    n_cols,
                                    win_i[None, :, :],
                                    live_exog_mask=live_exog_mask,
                                    selected_cov_indices=None,
                                    max_covariates=max_covariates,
                                    n_targets=n_targets,
                                )
                                if ci not in masked_past_c
                            ]
                            guard_info["covariates_selected"] = max(
                                int(guard_info.get("covariates_selected", 0)), len(target_cov_cols)
                            )
                        else:
                            target_cov_cols = shared_target_cov_cols
                        p_cov_u, f_cov_u = _build_chronos_cov_dicts(
                            i,
                            target_set={ti},
                            target_cov_cols=target_cov_cols,
                            paired_past_set=paired_past_set,
                            masked_past_c=masked_past_c,
                            masked_fut_c=masked_fut_c,
                            masked_fut_pol_c=masked_fut_pol_c,
                        )
                        item_dict = {"target": y_seq}
                        if p_cov_u:
                            item_dict["past_covariates"] = p_cov_u
                        if f_cov_u:
                            item_dict["future_covariates"] = f_cov_u
                        if pack_across_targets:
                            item_dict = _canonicalize_chronos_univar_item(item_dict)
                    packed_entries_c.append(item_dict)
                    packed_coords_c.append((ti, i))

            sig_groups_c: dict[tuple[tuple[str, ...], tuple[str, ...]], list[int]] = {}
            for flat_idx, it_c in enumerate(packed_entries_c):
                sig_groups_c.setdefault(_chronos_item_sig(it_c), []).append(flat_idx)
            any_multi_c = any(len(g) >= 2 for g in sig_groups_c.values())
            for grp_flat_idxs in sig_groups_c.values():
                grp_items = [packed_entries_c[idx_g] for idx_g in grp_flat_idxs]
                pipe, fc_grp, safe_bs, max_diff = _run_chronos_items_with_fp16_guard(
                    repo_id, pipe, grp_items, req_bs, _make_chronos_runner
                )
                if len(grp_items) >= 2 or not any_multi_c:
                    _update_guard_info(safe_bs, max_diff, first=(not guard_updated_c))
                    guard_updated_c = True
                for local_k, flat_idx in enumerate(grp_flat_idxs):
                    ti_u, i_u = packed_coords_c[flat_idx]
                    fb_u = float(c_fallbacks[ti_u][i_u])
                    for hi, h in enumerate(horizons):
                        v = float(fc_grp[local_k, h - 1])
                        out_preds[i_u, ti_u, hi] = v if math.isfinite(v) else fb_u
            if len(sig_groups_c) > 1:
                guard_info["covariate_key_groups"] = max(
                    int(guard_info.get("covariate_key_groups", 1)), len(sig_groups_c)
                )

        if joint_groups_succeeded_c > 0 and not univar_targets_c and len(c_mask_groups) == 1:
            guard_info["chronos_mode"] = "joint_multivar"
        elif joint_groups_succeeded_c > 0:
            guard_info["chronos_mode"] = "grouped_multivar"
        elif n_targets > 1:
            guard_info["chronos_mode"] = "batched_univar"
        else:
            guard_info["chronos_mode"] = "single_target"
        guard_info["point_extract_mode"] = f"quantile_grid_mean_{len(_CHRONOS_QUANTILE_GRID)}"
        _apply_tsfm_nonneg_zero_guard(
            out_preds,
            windows,
            spec,
            targets,
            fit_lo=fit_lo,
            fit_min=fit_min,
            future_covariates=(future_covariates if use_cov else None),
            future_to_past_col_map=(f2p_map if use_cov else None),
            params=(params if use_cov else None),
        )
        return out_preds, guard_info

    def _impute_target_windows(ti: int) -> tuple[list[np.ndarray], np.ndarray]:
        y_win = windows[:, :, ti]
        fit_m = float(fit_medians[ti]) if (fit_medians is not None and ti < fit_medians.size) else None
        win_imp: list[np.ndarray] = []
        fallback = np.empty(n_items, dtype=np.float64)
        for i in range(n_items):
            y_i = y_win[i, seq_len - vlen_list[i] :] if vlen_list is not None else y_win[i]
            med_i = _per_window_causal_fallback(y_i, fit_m)
            imp_i = _causal_impute_1d(y_i, med_i)
            win_imp.append(imp_i.astype(np.float32))
            fallback[i] = float(imp_i[-1]) if imp_i.size else med_i
        return win_imp, fallback

    if model_id == "timesfm25":
        model = _load_timesfm(device, max_context=seq_len, max_horizon=max_h)
        ctx_cap_fb = max(512, ((int(seq_len) + 255) // 256) * 256)
        hor_cap_fb = max(32, ((int(max_h) + 31) // 32) * 32)
        fb_prov = _MODEL_HF_FALLBACK_INFO.get(f"timesfm25::{device}::{ctx_cap_fb}::{hor_cap_fb}")
        if fb_prov is not None:
            guard_info["hf_fallback_provenance"] = dict(fb_prov)
        # Route strictly through shared _resolve_tsfm_action_policy (matching Chronos/TiRex-2):
        # preserves safe weather/calendar covariates under control_blind while fail-closing actions
        # and unnamed futures, and handles string mask_future_columns safely.
        tfm_pol_ctx = _resolve_tsfm_action_policy(spec, params, n_cols=n_cols, targets=targets)
        fut_col_names_tsfm: Sequence[str] = tfm_pol_ctx["fut_col_names"]
        want_xreg = (
            bool(params.get("use_covariates", True))
            and future_covariates is not None
            and future_covariates.ndim == 3
            and future_covariates.shape[2] > 0
        )
        xreg_mode = str(params.get("xreg_mode") or "xreg + timesfm")
        xreg_ridge = float(params.get("xreg_ridge", 1.0))
        has_xreg_method = callable(getattr(model, "forecast_with_covariates", None))
        guard_info["covariates_supported"] = bool(has_xreg_method)
        if want_xreg and not has_xreg_method:
            guard_info["xreg_fallback_reason"] = "forecast_with_covariates_unavailable"

        xreg_used_mask = np.zeros((n_items, n_targets), dtype=bool)
        for ti in range(n_targets):
            win_imp, fallback = _impute_target_windows(ti)
            t_name = str(targets[ti]) if ti < len(targets) else f"target_{ti}"
            fc_mat = np.full((n_items, max_h), np.nan, dtype=np.float64)
            univar_indices: list[int] = list(range(n_items))

            if want_xreg and has_xreg_method and future_covariates is not None:
                n_fut_ch = int(future_covariates.shape[2])
                n_past_ext = covariates.shape[2] if (covariates is not None and covariates.ndim == 3) else 0
                masked_past_tfm, masked_fut_tfm, masked_fut_pol_tfm = _tsfm_channel_masks_for_target(
                    t_name,
                    n_cols=n_cols,
                    n_fut_ch=n_fut_ch,
                    f2p_map=f2p_map,
                    policy_ctx=tfm_pol_ctx,
                )
                active_channels: list[tuple[int, str]] = []
                for ci in range(n_fut_ch):
                    if ci in masked_fut_tfm:
                        continue
                    fname = fut_col_names_tsfm[ci] if ci < len(fut_col_names_tsfm) else f"fut_{ci}"
                    active_channels.append((ci, fname))

                if active_channels:
                    # Strictly per-origin covariate variance check (zero cross-origin batch leakage):
                    # origin i includes cov_key iff origin i's OWN finite sequence has std > 1e-8.
                    per_item_covs: list[dict[str, np.ndarray]] = [{} for _ in range(n_items)]
                    for ci, fname in active_channels:
                        cov_key = f"cov_{ci}_{fname}"
                        p_idx = f2p_map[ci] if (f2p_map is not None and ci < len(f2p_map)) else -1
                        for i in range(n_items):
                            start_i = (seq_len - vlen_list[i]) if vlen_list is not None else 0
                            len_i = seq_len - start_i
                            if 0 <= p_idx < n_cols and p_idx != ti and p_idx not in masked_past_tfm:
                                p_slice = windows[i, start_i:, p_idx]
                                c_med = (
                                    float(fit_medians[p_idx])
                                    if (fit_medians is not None and p_idx < fit_medians.size)
                                    else _per_window_causal_fallback(p_slice, None)
                                )
                                cleaned_p = _clean_exog_window_col(p_slice, lo=None, hi=None)
                                p_ch = _causal_impute_1d(cleaned_p, c_med)
                            elif covariates is not None and ci < n_past_ext and ci not in masked_fut_pol_tfm:
                                p_ch = _causal_impute_1d(covariates[i, start_i:, ci], 0.0)
                            else:
                                f_raw_i = future_covariates[i, :max_h, ci]
                                fin_f = f_raw_i[np.isfinite(f_raw_i)]
                                f0 = float(fin_f[0]) if fin_f.size else 0.0
                                p_ch = np.full(len_i, f0, dtype=np.float64)
                            fill_f = float(p_ch[-1]) if p_ch.size else 0.0
                            f_ch = _causal_impute_1d(future_covariates[i, :max_h, ci], fill_f)
                            full_cov = np.concatenate([p_ch, f_ch]).astype(np.float32)
                            if (
                                full_cov.shape[0] == len_i + max_h
                                and np.all(np.isfinite(full_cov))
                                and float(np.std(full_cov)) > 1e-8
                            ):
                                per_item_covs[i][cov_key] = full_cov

                    sig_groups: dict[tuple[str, ...], list[int]] = {}
                    for i in range(n_items):
                        sig_i = tuple(sorted(per_item_covs[i].keys()))
                        sig_groups.setdefault(sig_i, []).append(i)

                    univar_indices = list(sig_groups.pop((), []))
                    for group_sig, group_idxs in sig_groups.items():
                        items_xreg = [(win_imp[i], per_item_covs[i]) for i in group_idxs]

                        def _run_chunk_tfm_xreg(
                            chunk_pairs: Sequence[tuple[np.ndarray, dict[str, np.ndarray]]], _bs: int
                        ) -> np.ndarray:
                            return _call_timesfm_xreg_chunk(
                                model,
                                chunk_pairs,
                                max_h,
                                xreg_mode=xreg_mode,
                                ridge=xreg_ridge,
                            )

                        try:
                            safe_bs_x, max_diff_x = _enforce_cross_batch_independence(
                                items_xreg, _run_chunk_tfm_xreg, batch_size
                            )
                            _update_guard_info(
                                safe_bs_x,
                                max_diff_x,
                                first=(ti == 0 and not guard_info.get("xreg_used")),
                            )
                            fc_grp = np.vstack(
                                _run_batched_with_oom_backoff(items_xreg, _run_chunk_tfm_xreg, safe_bs_x)
                            )
                            fc_mat[group_idxs] = fc_grp
                            xreg_used_mask[group_idxs, ti] = True
                            guard_info["xreg_used"] = True
                            guard_info["xreg_covariates"] = max(
                                int(guard_info.get("xreg_covariates", 0)), len(group_sig)
                            )
                        except Exception as exc:
                            guard_info["xreg_fallback_reason"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                            univar_indices.extend(group_idxs)

            if univar_indices:
                univar_sorted = sorted(univar_indices)
                univar_arrs = [win_imp[i] for i in univar_sorted]

                def _run_chunk_tfm(chunk_arrs: Sequence[np.ndarray], _bs: int) -> np.ndarray:
                    raw_res = model.forecast(
                        horizon=max_h, inputs=[np.asarray(a, dtype=np.float32) for a in chunk_arrs]
                    )
                    return _extract_timesfm_point(raw_res, len(chunk_arrs), max_h)

                safe_bs, max_diff = _enforce_cross_batch_independence(univar_arrs, _run_chunk_tfm, batch_size)
                _update_guard_info(safe_bs, max_diff, first=(ti == 0 and not guard_info.get("xreg_used")))
                fc_uni = np.vstack(_run_batched_with_oom_backoff(univar_arrs, _run_chunk_tfm, safe_bs))
                fc_mat[univar_sorted] = fc_uni
            for hi, h in enumerate(horizons):
                col = fc_mat[:, h - 1]
                out_preds[:, ti, hi] = np.where(np.isfinite(col), col, fallback)
        xreg_actually_used = bool(guard_info.get("xreg_used", False))
        _apply_tsfm_nonneg_zero_guard(
            out_preds,
            windows,
            spec,
            targets,
            fit_lo=fit_lo,
            fit_min=fit_min,
            future_covariates=(future_covariates if xreg_actually_used else None),
            future_to_past_col_map=(f2p_map if xreg_actually_used else None),
            params=(params if xreg_actually_used else None),
            xreg_used_mask=(xreg_used_mask if xreg_actually_used else None),
        )
        return out_preds, guard_info

    if model_id == "tirex2":
        import torch  # type: ignore[import-not-found]

        guard_info["covariates_supported"] = True
        guard_info["point_extract_mode"] = "quantile_mean"
        model, ts_cls = _load_tirex2(device)
        fb_prov = _MODEL_HF_FALLBACK_INFO.get(f"tirex2::{device}")
        if fb_prov is not None:
            guard_info["hf_fallback_provenance"] = dict(fb_prov)
        tx_dev = _MODEL_DEVICE_USED.get(f"tirex2::{device}")
        if tx_dev:
            guard_info["device_used"] = _normalize_device_label(tx_dev) or "cpu"
        tx_pol_ctx = _resolve_tsfm_action_policy(spec, params, n_cols=n_cols, targets=targets)
        n_past_ext = covariates.shape[2] if (covariates is not None and covariates.ndim == 3) else 0
        n_fut_ext = (
            future_covariates.shape[2]
            if (future_covariates is not None and future_covariates.ndim == 3)
            else 0
        )
        has_fit_std = bool(fit_means is not None and fit_stds is not None)

        def _tx_std_col(vec: np.ndarray, col_idx: int) -> np.ndarray:
            """Fit-only standardization for TiRex-2 covariates when fit stats are supplied."""
            if (
                has_fit_std
                and fit_means is not None
                and fit_stds is not None
                and 0 <= col_idx < fit_means.size
                and col_idx < fit_stds.size
            ):
                mu = float(fit_means[col_idx])
                sd = float(fit_stds[col_idx])
                if math.isfinite(mu) and math.isfinite(sd) and sd > 1e-8:
                    return ((vec - mu) / sd).astype(np.float32, copy=False)
            return vec.astype(np.float32, copy=False)

        def _tx_item_sig(entry: Mapping[str, np.ndarray]) -> tuple[int, int]:
            p_arr = entry.get("past_covariates")
            f_arr = entry.get("future_covariates")
            return (
                int(p_arr.shape[0]) if p_arr is not None else 0,
                int(f_arr.shape[0]) if f_arr is not None else 0,
            )

        def _tx_make_ts_items(chunk_items: Sequence[dict[str, np.ndarray]]) -> list[Any]:
            ts_items = []
            for it in chunk_items:
                kw: dict[str, Any] = {
                    "target": torch.from_numpy(it["target"]),
                    "past_covariates": (
                        torch.from_numpy(it["past_covariates"]) if "past_covariates" in it else None
                    ),
                    "future_covariates": (
                        torch.from_numpy(it["future_covariates"]) if "future_covariates" in it else None
                    ),
                }
                ts_items.append(ts_cls(**kw))
            return ts_items

        per_item_tx_cov = bool(vlen_list is not None and selected_cov_indices is None)
        target_masks: list[tuple[set[int], set[int], set[int]]] = []
        target_cov_lists: list[list[int]] = []
        target_win_imps: list[list[np.ndarray]] = []
        target_fallbacks: list[np.ndarray] = []
        for ti in range(n_targets):
            t_name = str(targets[ti]) if ti < len(targets) else f"target_{ti}"
            win_imp_t, fb_t = _impute_target_windows(ti)
            target_win_imps.append(win_imp_t)
            target_fallbacks.append(fb_t)
            masks_t = _tsfm_channel_masks_for_target(
                t_name,
                n_cols=n_cols,
                n_fut_ch=n_fut_ext,
                f2p_map=f2p_map,
                policy_ctx=tx_pol_ctx,
            )
            target_masks.append(masks_t)
            if not per_item_tx_cov:
                cov_t = [
                    ci
                    for ci in _resolve_target_cov_indices(
                        ti,
                        n_cols,
                        windows,
                        live_exog_mask=live_exog_mask,
                        selected_cov_indices=selected_cov_indices,
                        max_covariates=max_covariates,
                        n_targets=n_targets,
                    )
                    if ci not in masks_t[0]
                ]
                target_cov_lists.append(cov_t)
                guard_info["covariates_selected"] = max(
                    int(guard_info.get("covariates_selected", 0)), len(cov_t)
                )
            else:
                target_cov_lists.append([])

        tx_mask_groups = _group_targets_by_mask(target_masks)
        guard_info["tirex2_mask_groups"] = len(tx_mask_groups)
        want_joint_tx = bool(params.get("joint_multivar", True)) and not per_item_tx_cov
        joint_groups_succeeded_tx = 0
        univar_targets_tx: list[int] = []
        guard_updated_tx = False

        for grp_targets in tx_mask_groups:
            if len(grp_targets) >= 2 and want_joint_tx:
                grp_set = set(grp_targets)
                n_tg = len(grp_targets)
                masked_past_j, masked_fut_j, masked_fut_pol_j = target_masks[grp_targets[0]]
                paired_past_j = (
                    {
                        p_idx
                        for ci, p_idx in enumerate(f2p_map)
                        if (
                            ci not in masked_fut_j
                            and 0 <= p_idx < n_cols
                            and p_idx not in grp_set
                            and p_idx not in masked_past_j
                        )
                    }
                    if f2p_map is not None
                    else set()
                )
                paired_ext_j = {
                    ci
                    for ci in range(min(n_fut_ext, n_past_ext))
                    if ci not in masked_fut_j
                    and ci not in masked_fut_pol_j
                    and not (f2p_map is not None and 0 <= f2p_map[ci] < n_cols and f2p_map[ci] not in grp_set)
                }
                seen_j: set[int] = set()
                joint_exog_cols: list[int] = []
                for ti_g in grp_targets:
                    for ci in target_cov_lists[ti_g]:
                        if ci in grp_set or ci in paired_past_j or ci in masked_past_j or ci in seen_j:
                            continue
                        seen_j.add(ci)
                        joint_exog_cols.append(ci)
                if max_covariates > 0 and len(joint_exog_cols) > max_covariates:
                    joint_exog_cols = joint_exog_cols[:max_covariates]

                joint_items: list[dict[str, np.ndarray]] = []
                for i in range(n_items):
                    start_i = (seq_len - vlen_list[i]) if vlen_list is not None else 0
                    win_i = windows[i, start_i:, :]
                    len_i = int(win_i.shape[0])
                    tgt_stack = np.vstack([target_win_imps[ti_g][i] for ti_g in grp_targets])
                    entry_j: dict[str, np.ndarray] = {"target": np.ascontiguousarray(tgt_stack, dtype=np.float32)}
                    other_cols_j: list[np.ndarray] = []
                    for ci in joint_exog_cols:
                        c_lo = float(fit_lo[ci]) if (fit_lo is not None and ci < fit_lo.size) else None
                        c_hi = float(fit_hi[ci]) if (fit_hi is not None and ci < fit_hi.size) else None
                        c_med = float(fit_medians[ci]) if (fit_medians is not None and ci < fit_medians.size) else 0.0
                        cleaned = _clean_exog_window_col(win_i[:, ci], lo=c_lo, hi=c_hi)
                        other_cols_j.append(_tx_std_col(_causal_impute_1d(cleaned, c_med), ci))
                    if covariates is not None and covariates.ndim == 3:
                        for ci in range(n_past_ext):
                            if ci in paired_ext_j or ci in masked_fut_pol_j:
                                continue
                            other_cols_j.append(_causal_impute_1d(covariates[i, start_i:, ci], 0.0).astype(np.float32))
                    if other_cols_j:
                        entry_j["past_covariates"] = np.ascontiguousarray(np.vstack(other_cols_j), dtype=np.float32)
                    fut_cols_j: list[np.ndarray] = []
                    if past_clock is not None and fut_clock is not None:
                        for ki in range(past_clock.shape[2]):
                            p_clk_i = past_clock[i, start_i:, ki]
                            p_clk_safe = np.where(np.isfinite(p_clk_i), p_clk_i, 0.0)
                            fut_cols_j.append(
                                np.concatenate([p_clk_safe, fut_clock[i, :, ki]]).astype(np.float32)
                            )
                    if future_covariates is not None and future_covariates.ndim == 3:
                        for ci in range(n_fut_ext):
                            if ci in masked_fut_j:
                                continue
                            f_raw = future_covariates[i, :, ci]
                            has_fut = bool(np.any(np.isfinite(f_raw)))
                            p_idx = f2p_map[ci] if f2p_map is not None else -1
                            if 0 <= p_idx < n_cols and p_idx not in grp_set and p_idx not in masked_past_j:
                                p_raw = win_i[:, p_idx]
                                has_fit = bool(
                                    fit_min is not None
                                    and p_idx < fit_min.size
                                    and math.isfinite(float(fit_min[p_idx]))
                                )
                                has_past = bool(np.any(np.isfinite(p_raw)))
                                if not has_fit and not has_past and not has_fut:
                                    continue
                                if (
                                    has_fit
                                    and fit_medians is not None
                                    and p_idx < fit_medians.size
                                    and math.isfinite(float(fit_medians[p_idx]))
                                ):
                                    c_med = float(fit_medians[p_idx])
                                elif has_past:
                                    c_med = _per_window_causal_fallback(p_raw, None)
                                else:
                                    fin_f = f_raw[np.isfinite(f_raw)]
                                    c_med = float(fin_f[0]) if fin_f.size else 0.0
                                cleaned = _clean_exog_window_col(p_raw, lo=None, hi=None)
                                p_ch = _causal_impute_1d(cleaned, c_med)
                                fill_f = float(p_ch[-1]) if p_ch.size else c_med
                                f_ch = _causal_impute_1d(f_raw, fill_f)
                                fut_cols_j.append(_tx_std_col(np.concatenate([p_ch, f_ch]), p_idx))
                            elif covariates is not None and ci < n_past_ext and ci not in masked_fut_pol_j:
                                p_ext = covariates[i, start_i:, ci]
                                has_p_ext = bool(np.any(np.isfinite(p_ext)))
                                if not has_p_ext and not has_fut:
                                    continue
                                ext_fb = (
                                    _per_window_causal_fallback(p_ext, None)
                                    if has_p_ext
                                    else float(f_raw[np.isfinite(f_raw)][0])
                                )
                                p_ch = _causal_impute_1d(p_ext, ext_fb)
                                f_ch = _causal_impute_1d(f_raw, float(p_ch[-1]) if p_ch.size else ext_fb)
                                fut_cols_j.append(np.concatenate([p_ch, f_ch]).astype(np.float32))
                            else:
                                if not has_fut:
                                    continue
                                p_ch = np.zeros(len_i, dtype=np.float64)
                                fin_f = f_raw[np.isfinite(f_raw)]
                                f_ch = _causal_impute_1d(f_raw, float(fin_f[0]) if fin_f.size else 0.0)
                                fut_cols_j.append(np.concatenate([p_ch, f_ch]).astype(np.float32))
                    if fut_cols_j:
                        entry_j["future_covariates"] = np.ascontiguousarray(np.vstack(fut_cols_j), dtype=np.float32)
                    joint_items.append(entry_j)

                def _run_joint_tx(
                    chunk_items: Sequence[dict[str, np.ndarray]], _bs: int, _ntg: int = n_tg
                ) -> np.ndarray:
                    ts_items = _tx_make_ts_items(chunk_items)
                    fc = model.forecast(ts_items, prediction_length=max_h, output_type="numpy")
                    return np.stack([_extract_tirex2_mean(item, _ntg, max_h) for item in fc], axis=0)

                prev_tx_bs = guard_info.get("batch_size_used")
                prev_tx_diff = guard_info.get("cross_batch_max_diff")
                prev_tx_nf = guard_info.get("cross_batch_nonfinite")
                prev_guard_updated_tx = guard_updated_tx
                try:
                    sig_groups_j: dict[tuple[int, int], list[int]] = {}
                    for i_idx, it_j in enumerate(joint_items):
                        sig_groups_j.setdefault(_tx_item_sig(it_j), []).append(i_idx)
                    fc_joint = np.full((n_items, n_tg, max_h), np.nan, dtype=np.float64)
                    for grp_idxs in sig_groups_j.values():
                        grp_items = [joint_items[idx_g] for idx_g in grp_idxs]
                        safe_bs_j, max_diff_j = _enforce_cross_batch_independence(
                            grp_items, _run_joint_tx, batch_size
                        )
                        _update_guard_info(safe_bs_j, max_diff_j, first=(not guard_updated_tx))
                        guard_updated_tx = True
                        fc_grp = np.stack(
                            _run_batched_with_oom_backoff(grp_items, _run_joint_tx, safe_bs_j),
                            axis=0,
                        )
                        fc_joint[grp_idxs] = fc_grp
                    for local_ti, ti_g in enumerate(grp_targets):
                        fb_t = target_fallbacks[ti_g]
                        for hi, h in enumerate(horizons):
                            col = fc_joint[:, local_ti, h - 1]
                            out_preds[:, ti_g, hi] = np.where(np.isfinite(col), col, fb_t)
                    joint_groups_succeeded_tx += 1
                except Exception as exc:
                    guard_info["tirex2_joint_fallback_reason"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                    guard_info["batch_size_used"] = prev_tx_bs
                    guard_info["cross_batch_max_diff"] = prev_tx_diff
                    if prev_tx_nf is None:
                        guard_info.pop("cross_batch_nonfinite", None)
                    else:
                        guard_info["cross_batch_nonfinite"] = prev_tx_nf
                    guard_updated_tx = prev_guard_updated_tx
                    univar_targets_tx.extend(grp_targets)
            else:
                univar_targets_tx.extend(grp_targets)

        if univar_targets_tx:
            packed_tx_items: list[dict[str, np.ndarray]] = []
            packed_tx_coords: list[tuple[int, int]] = []
            for ti in univar_targets_tx:
                win_imp = target_win_imps[ti]
                masked_past_tx, masked_fut_tx, masked_fut_pol_tx = target_masks[ti]
                shared_tx_cov_cols = target_cov_lists[ti]
                paired_past_set = (
                    {
                        p_idx
                        for ci, p_idx in enumerate(f2p_map)
                        if (
                            ci not in masked_fut_tx
                            and 0 <= p_idx < n_cols
                            and p_idx != ti
                            and p_idx not in masked_past_tx
                        )
                    }
                    if f2p_map is not None
                    else set()
                )
                paired_ext_set = {
                    ci
                    for ci in range(min(n_fut_ext, n_past_ext))
                    if ci not in masked_fut_tx
                    and ci not in masked_fut_pol_tx
                    and not (f2p_map is not None and 0 <= f2p_map[ci] < n_cols and f2p_map[ci] != ti)
                }
                for i in range(n_items):
                    start_i = (seq_len - vlen_list[i]) if vlen_list is not None else 0
                    win_i = windows[i, start_i:, :]
                    len_i = int(win_i.shape[0])
                    if per_item_tx_cov:
                        target_cov_cols = [
                            ci
                            for ci in _resolve_target_cov_indices(
                                ti,
                                n_cols,
                                win_i[None, :, :],
                                live_exog_mask=live_exog_mask,
                                selected_cov_indices=None,
                                max_covariates=max_covariates,
                                n_targets=n_targets,
                            )
                            if ci not in masked_past_tx
                        ]
                        guard_info["covariates_selected"] = max(
                            int(guard_info.get("covariates_selected", 0)), len(target_cov_cols)
                        )
                    else:
                        target_cov_cols = shared_tx_cov_cols
                    entry: dict[str, np.ndarray] = {"target": win_imp[i][None, :]}
                    other_cols: list[np.ndarray] = []
                    for ci in target_cov_cols:
                        if ci in paired_past_set:
                            continue
                        c_lo = float(fit_lo[ci]) if (fit_lo is not None and ci < fit_lo.size) else None
                        c_hi = float(fit_hi[ci]) if (fit_hi is not None and ci < fit_hi.size) else None
                        c_med = float(fit_medians[ci]) if (fit_medians is not None and ci < fit_medians.size) else 0.0
                        cleaned = _clean_exog_window_col(win_i[:, ci], lo=c_lo, hi=c_hi)
                        other_cols.append(_tx_std_col(_causal_impute_1d(cleaned, c_med), ci))
                    if covariates is not None and covariates.ndim == 3:
                        for ci in range(n_past_ext):
                            if ci in paired_ext_set or ci in masked_fut_pol_tx:
                                continue
                            other_cols.append(_causal_impute_1d(covariates[i, start_i:, ci], 0.0).astype(np.float32))
                    if other_cols:
                        entry["past_covariates"] = np.ascontiguousarray(np.vstack(other_cols), dtype=np.float32)
                    fut_cols: list[np.ndarray] = []
                    if past_clock is not None and fut_clock is not None:
                        for ki in range(past_clock.shape[2]):
                            p_clk_i = past_clock[i, start_i:, ki]
                            p_clk_safe = np.where(np.isfinite(p_clk_i), p_clk_i, 0.0)
                            fut_cols.append(
                                np.concatenate([p_clk_safe, fut_clock[i, :, ki]]).astype(np.float32)
                            )
                    if future_covariates is not None and future_covariates.ndim == 3:
                        for ci in range(n_fut_ext):
                            if ci in masked_fut_tx:
                                continue
                            f_raw = future_covariates[i, :, ci]
                            has_fut = bool(np.any(np.isfinite(f_raw)))
                            p_idx = f2p_map[ci] if f2p_map is not None else -1
                            if 0 <= p_idx < n_cols and p_idx != ti and p_idx not in masked_past_tx:
                                p_raw = win_i[:, p_idx]
                                has_fit = bool(
                                    fit_min is not None
                                    and p_idx < fit_min.size
                                    and math.isfinite(float(fit_min[p_idx]))
                                )
                                has_past = bool(np.any(np.isfinite(p_raw)))
                                if not has_fit and not has_past and not has_fut:
                                    continue
                                if (
                                    has_fit
                                    and fit_medians is not None
                                    and p_idx < fit_medians.size
                                    and math.isfinite(float(fit_medians[p_idx]))
                                ):
                                    c_med = float(fit_medians[p_idx])
                                elif has_past:
                                    c_med = _per_window_causal_fallback(p_raw, None)
                                else:
                                    fin_f = f_raw[np.isfinite(f_raw)]
                                    c_med = float(fin_f[0]) if fin_f.size else 0.0
                                # Keep paired past channel unclipped to match fut_cov physical scale.
                                cleaned = _clean_exog_window_col(p_raw, lo=None, hi=None)
                                p_ch = _causal_impute_1d(cleaned, c_med)
                                fill_f = float(p_ch[-1]) if p_ch.size else c_med
                                f_ch = _causal_impute_1d(f_raw, fill_f)
                                fut_cols.append(_tx_std_col(np.concatenate([p_ch, f_ch]), p_idx))
                            elif covariates is not None and ci < n_past_ext and ci not in masked_fut_pol_tx:
                                p_ext = covariates[i, start_i:, ci]
                                has_p_ext = bool(np.any(np.isfinite(p_ext)))
                                if not has_p_ext and not has_fut:
                                    continue
                                ext_fb = (
                                    _per_window_causal_fallback(p_ext, None)
                                    if has_p_ext
                                    else float(f_raw[np.isfinite(f_raw)][0])
                                )
                                p_ch = _causal_impute_1d(p_ext, ext_fb)
                                f_ch = _causal_impute_1d(f_raw, float(p_ch[-1]) if p_ch.size else ext_fb)
                                fut_cols.append(np.concatenate([p_ch, f_ch]).astype(np.float32))
                            else:
                                if not has_fut:
                                    continue
                                p_ch = np.zeros(len_i, dtype=np.float64)
                                fin_f = f_raw[np.isfinite(f_raw)]
                                f_ch = _causal_impute_1d(f_raw, float(fin_f[0]) if fin_f.size else 0.0)
                                fut_cols.append(np.concatenate([p_ch, f_ch]).astype(np.float32))
                    if fut_cols:
                        entry["future_covariates"] = np.ascontiguousarray(np.vstack(fut_cols), dtype=np.float32)
                    packed_tx_items.append(entry)
                    packed_tx_coords.append((ti, i))

            def _run_chunk_tx(chunk_items: Sequence[dict[str, np.ndarray]], _bs: int) -> np.ndarray:
                ts_items = _tx_make_ts_items(chunk_items)
                fc = model.forecast(ts_items, prediction_length=max_h, output_type="numpy")
                return np.vstack([_extract_tirex2_mean(item, 1, max_h)[0] for item in fc])

            sig_groups_tx: dict[tuple[int, int], list[int]] = {}
            for flat_idx, it_tx in enumerate(packed_tx_items):
                sig_groups_tx.setdefault(_tx_item_sig(it_tx), []).append(flat_idx)
            for grp_flat_idxs in sig_groups_tx.values():
                grp_items = [packed_tx_items[idx_g] for idx_g in grp_flat_idxs]
                safe_bs, max_diff = _enforce_cross_batch_independence(
                    grp_items, _run_chunk_tx, batch_size
                )
                _update_guard_info(safe_bs, max_diff, first=(not guard_updated_tx))
                guard_updated_tx = True
                fc_grp_tx = np.stack(_run_batched_with_oom_backoff(grp_items, _run_chunk_tx, safe_bs), axis=0)
                for local_k, flat_idx in enumerate(grp_flat_idxs):
                    ti_u, i_u = packed_tx_coords[flat_idx]
                    fb_u = float(target_fallbacks[ti_u][i_u])
                    for hi, h in enumerate(horizons):
                        v = float(fc_grp_tx[local_k, h - 1])
                        out_preds[i_u, ti_u, hi] = v if math.isfinite(v) else fb_u

        if joint_groups_succeeded_tx > 0 and not univar_targets_tx and len(tx_mask_groups) == 1:
            guard_info["tirex2_mode"] = "joint_multivar"
        elif joint_groups_succeeded_tx > 0:
            guard_info["tirex2_mode"] = "grouped_multivar"
        else:
            guard_info["tirex2_mode"] = "per_target_cov"
        _apply_tsfm_nonneg_zero_guard(
            out_preds,
            windows,
            spec,
            targets,
            fit_lo=fit_lo,
            fit_min=fit_min,
            future_covariates=future_covariates,
            future_to_past_col_map=f2p_map,
            params=params,
        )
        return out_preds, guard_info

    raise ValueError(f"unsupported TSFM model_id {model_id!r}")


def _resolve_tabm_policy_spec(
    in_features: int,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Parse optional static/per-target causal action masks & monotone signs for TabM."""

    out: dict[str, Any] = {
        "input_mask": None,
        "target_onehot_indices": None,
        "per_target_input_masks": None,
        "per_target_monotone_signs": None,
    }
    raw_imask = config.get("input_mask")
    if raw_imask is not None:
        arr_im = np.asarray(raw_imask, dtype=np.float32).reshape(-1)
        if arr_im.shape[0] == in_features:
            arr_im = np.where(arr_im > 0.5, 1.0, 0.0).astype(np.float32)
            if np.any(arr_im == 0.0):
                out["input_mask"] = arr_im

    if bool(config.get("control_blind", False)):
        raw_cb_idx = config.get("action_feature_indices")
        if isinstance(raw_cb_idx, Sequence) and not isinstance(raw_cb_idx, (str, bytes)):
            cb_idx = [int(i) for i in raw_cb_idx if 0 <= int(i) < in_features]
            if cb_idx:
                base_im = (
                    out["input_mask"].copy()
                    if out["input_mask"] is not None
                    else np.ones(in_features, dtype=np.float32)
                )
                base_im[cb_idx] = 0.0
                out["input_mask"] = base_im

    raw_oh_idx = config.get("target_onehot_indices")
    oh_indices: list[int] | None = None
    if isinstance(raw_oh_idx, (list, tuple)) and len(raw_oh_idx) >= 2:
        parsed_oh = [int(i) for i in raw_oh_idx if 0 <= int(i) < in_features]
        if len(parsed_oh) == len(raw_oh_idx):
            oh_indices = parsed_oh

    raw_pt_masks = config.get("per_target_input_masks")
    raw_pt_signs = config.get("per_target_monotone_signs")
    raw_pt_masked_idx = config.get("per_target_masked_indices")
    raw_oh_names = config.get("target_onehot_names") or config.get("shared_targets")
    oh_names = [str(t) for t in raw_oh_names] if isinstance(raw_oh_names, (list, tuple)) else []

    if oh_indices is not None:
        n_t = len(oh_indices)
        pt_masks: np.ndarray | None = None
        pt_signs: np.ndarray | None = None
        if raw_pt_masks is not None:
            cand_pm = np.asarray(raw_pt_masks, dtype=np.float32)
            if cand_pm.ndim == 2 and cand_pm.shape == (n_t, in_features):
                pt_masks = np.where(cand_pm > 0.5, 1.0, 0.0).astype(np.float32)
        elif isinstance(raw_pt_masked_idx, Mapping) and len(oh_names) == n_t:
            pm = np.ones((n_t, in_features), dtype=np.float32)
            any_zero = False
            for ti, t_name in enumerate(oh_names):
                for col_j in raw_pt_masked_idx.get(t_name) or ():
                    cj = int(col_j)
                    if 0 <= cj < in_features:
                        pm[ti, cj] = 0.0
                        any_zero = True
            if any_zero:
                pt_masks = pm

        if isinstance(raw_pt_signs, Mapping) and len(oh_names) == n_t:
            ps = np.zeros((n_t, in_features), dtype=np.float32)
            any_s = False
            for ti, t_name in enumerate(oh_names):
                s_map = raw_pt_signs.get(t_name)
                if isinstance(s_map, Mapping):
                    for k_col, v_sgn in s_map.items():
                        cj = int(k_col)
                        sv = float(v_sgn)
                        if 0 <= cj < in_features and sv != 0.0:
                            ps[ti, cj] = 1.0 if sv > 0.0 else -1.0
                            any_s = True
            if any_s:
                pt_signs = ps
        elif raw_pt_signs is not None and not isinstance(raw_pt_signs, Mapping):
            cand_ps = np.asarray(raw_pt_signs, dtype=np.float32)
            if cand_ps.ndim == 2 and cand_ps.shape == (n_t, in_features) and np.any(cand_ps != 0.0):
                pt_signs = np.sign(cand_ps).astype(np.float32)

        if pt_masks is not None or pt_signs is not None:
            out["target_onehot_indices"] = oh_indices
            out["per_target_input_masks"] = (
                pt_masks if pt_masks is not None else np.ones((n_t, in_features), dtype=np.float32)
            )
            out["per_target_monotone_signs"] = pt_signs
    else:
        # Single-target fallback: merge single target's masked indices into any existing static input_mask.
        if isinstance(raw_pt_masked_idx, Mapping) and len(raw_pt_masked_idx) == 1:
            only_cols = next(iter(raw_pt_masked_idx.values())) or ()
            im = (
                out["input_mask"].copy()
                if out["input_mask"] is not None
                else np.ones(in_features, dtype=np.float32)
            )
            any_z = False
            for col_j in only_cols:
                cj = int(col_j)
                if 0 <= cj < in_features:
                    im[cj] = 0.0
                    any_z = True
            if any_z:
                out["input_mask"] = im
        if isinstance(raw_pt_signs, Mapping) and len(raw_pt_signs) == 1:
            only_s = next(iter(raw_pt_signs.values()))
            if isinstance(only_s, Mapping):
                sv_arr = np.zeros(in_features, dtype=np.int64)
                any_s = False
                for k_col, v_sgn in only_s.items():
                    cj = int(k_col)
                    if 0 <= cj < in_features and float(v_sgn) != 0.0:
                        sv_arr[cj] = 1 if float(v_sgn) > 0.0 else -1
                        any_s = True
                if any_s:
                    out["single_monotone_signs"] = sv_arr
    return out


def _remap_tabm_policy_config_for_kept_cols(
    cfg: Mapping[str, Any],
    kept_cols: Sequence[int],
    orig_n_features: int,
) -> dict[str, Any]:
    """Remap feature-indexed TabM policy fields after slicing ``X[:, kept_cols]`` so indices stay aligned."""

    out = dict(cfg)
    kcols = [int(j) for j in kept_cols]
    orig_to_new = {old_j: new_i for new_i, old_j in enumerate(kcols)}
    new_n = len(kcols)

    raw_im = out.get("input_mask")
    if raw_im is not None:
        arr_im = np.asarray(raw_im, dtype=np.float32).reshape(-1)
        if arr_im.shape[0] == orig_n_features:
            out["input_mask"] = arr_im[kcols].tolist()

    raw_act = out.get("action_feature_indices")
    if isinstance(raw_act, Sequence) and not isinstance(raw_act, (str, bytes)):
        out["action_feature_indices"] = [
            orig_to_new[int(i)] for i in raw_act if int(i) in orig_to_new
        ]

    raw_oh = out.get("target_onehot_indices")
    if isinstance(raw_oh, (list, tuple)):
        remapped_oh = [orig_to_new[int(i)] for i in raw_oh if int(i) in orig_to_new]
        if len(remapped_oh) == len(raw_oh):
            out["target_onehot_indices"] = remapped_oh
        else:
            out.pop("target_onehot_indices", None)

    raw_pm = out.get("per_target_input_masks")
    if raw_pm is not None:
        arr_pm = np.asarray(raw_pm, dtype=np.float32)
        if arr_pm.ndim == 2 and arr_pm.shape[1] == orig_n_features:
            out["per_target_input_masks"] = arr_pm[:, kcols].tolist()
        elif arr_pm.ndim == 2 and arr_pm.shape[1] != new_n:
            out.pop("per_target_input_masks", None)

    raw_pt_masked = out.get("per_target_masked_indices")
    if isinstance(raw_pt_masked, Mapping):
        remapped_pt_masked: dict[str, list[int]] = {}
        for t_name, cols in raw_pt_masked.items():
            if isinstance(cols, Sequence) and not isinstance(cols, (str, bytes)):
                remapped_pt_masked[str(t_name)] = [
                    orig_to_new[int(c)] for c in cols if int(c) in orig_to_new
                ]
        out["per_target_masked_indices"] = remapped_pt_masked

    raw_pt_signs = out.get("per_target_monotone_signs")
    if isinstance(raw_pt_signs, Mapping):
        remapped_pt_signs: dict[str, dict[str, float]] = {}
        for t_name, s_map in raw_pt_signs.items():
            if isinstance(s_map, Mapping):
                remapped_pt_signs[str(t_name)] = {
                    str(orig_to_new[int(k_col)]): float(v_sgn)
                    for k_col, v_sgn in s_map.items()
                    if int(k_col) in orig_to_new
                }
        out["per_target_monotone_signs"] = remapped_pt_signs
    elif raw_pt_signs is not None:
        arr_ps = np.asarray(raw_pt_signs, dtype=np.float32)
        if arr_ps.ndim == 2 and arr_ps.shape[1] == orig_n_features:
            out["per_target_monotone_signs"] = arr_ps[:, kcols].tolist()
        elif arr_ps.ndim == 2 and arr_ps.shape[1] != new_n:
            out.pop("per_target_monotone_signs", None)

    raw_ms = out.get("monotone_signs")
    if raw_ms is not None:
        arr_ms = np.asarray(raw_ms, dtype=np.int64)
        if arr_ms.ndim == 1 and arr_ms.shape[0] == orig_n_features:
            out["monotone_signs"] = arr_ms[kcols].tolist()
        elif arr_ms.ndim == 2 and arr_ms.shape[0] == orig_n_features:
            out["monotone_signs"] = arr_ms[kcols, :].tolist()
        elif arr_ms.ndim == 2 and arr_ms.shape[1] == orig_n_features:
            out["monotone_signs"] = arr_ms[:, kcols].tolist()

    return out


def _build_pytorch_tabm_net(
    in_features: int,
    out_dim: int,
    k_ensemble: int = 8,
    hidden_dim: int = 96,
    n_blocks: int = 2,
    monotone_signs: Sequence[Any] | np.ndarray | None = None,
    *,
    input_mask: Sequence[Any] | np.ndarray | None = None,
    target_onehot_indices: Sequence[int] | None = None,
    per_target_input_masks: Sequence[Sequence[float]] | np.ndarray | None = None,
    per_target_monotone_signs: Sequence[Sequence[float]] | np.ndarray | None = None,
    oh_mean: Sequence[float] | np.ndarray | None = None,
    oh_std: Sequence[float] | np.ndarray | None = None,
) -> Any:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    mono_mat: np.ndarray | None = None
    if monotone_signs is not None:
        raw_m = np.asarray(monotone_signs, dtype=np.float32)
        if raw_m.ndim == 1 and raw_m.shape[0] == in_features:
            mono_mat = np.broadcast_to(raw_m[None, :], (out_dim, in_features)).copy()
        elif raw_m.ndim == 2 and raw_m.shape == (in_features, out_dim):
            mono_mat = raw_m.T.copy()
        elif raw_m.ndim == 2 and raw_m.shape == (out_dim, in_features):
            mono_mat = raw_m.copy()
        if mono_mat is not None and not np.any(mono_mat != 0.0):
            mono_mat = None

    static_mask: np.ndarray | None = None
    if input_mask is not None:
        raw_sm = np.asarray(input_mask, dtype=np.float32).reshape(-1)
        if raw_sm.shape[0] == in_features:
            raw_sm = np.where(raw_sm > 0.5, 1.0, 0.0).astype(np.float32)
            if np.any(raw_sm == 0.0):
                static_mask = raw_sm

    pt_oh_idx: list[int] | None = None
    pt_mlp_mask: np.ndarray | None = None
    pt_mono_sign: np.ndarray | None = None
    pt_oh_mean_arr: np.ndarray | None = None
    pt_oh_std_arr: np.ndarray | None = None
    if target_onehot_indices is not None and len(target_onehot_indices) >= 2:
        parsed_idx = [int(i) for i in target_onehot_indices if 0 <= int(i) < in_features]
        if len(parsed_idx) == len(target_onehot_indices):
            n_t = len(parsed_idx)
            cand_pm = (
                np.where(np.asarray(per_target_input_masks, dtype=np.float32) > 0.5, 1.0, 0.0).astype(np.float32)
                if per_target_input_masks is not None
                else np.ones((n_t, in_features), dtype=np.float32)
            )
            cand_ps = (
                np.sign(np.asarray(per_target_monotone_signs, dtype=np.float32)).astype(np.float32)
                if per_target_monotone_signs is not None
                else np.zeros((n_t, in_features), dtype=np.float32)
            )
            if cand_pm.shape == (n_t, in_features) and cand_ps.shape == (n_t, in_features):
                if static_mask is not None:
                    cand_pm = cand_pm * static_mask[None, :]
                    cand_ps = np.where(static_mask[None, :] > 0.5, cand_ps, 0.0).astype(np.float32)
                has_pt_mask = bool(np.any(cand_pm == 0.0))
                has_pt_mono = bool(np.any(cand_ps != 0.0))
                if has_pt_mask or has_pt_mono:
                    pt_oh_idx = parsed_idx
                    # Block BOTH masked AND monotone-constrained features from the unconstrained MLP embedding!
                    pt_mlp_mask = np.where(cand_ps != 0.0, 0.0, cand_pm).astype(np.float32)
                    pt_mono_sign = cand_ps if has_pt_mono else None
                    pt_oh_mean_arr = (
                        np.asarray(oh_mean, dtype=np.float32).reshape(-1)
                        if oh_mean is not None
                        else np.zeros(n_t, dtype=np.float32)
                    )
                    pt_oh_std_arr = (
                        np.asarray(oh_std, dtype=np.float32).reshape(-1)
                        if oh_std is not None
                        else np.ones(n_t, dtype=np.float32)
                    )
                    if pt_oh_mean_arr.shape[0] != n_t:
                        pt_oh_mean_arr = np.zeros(n_t, dtype=np.float32)
                    if pt_oh_std_arr.shape[0] != n_t:
                        pt_oh_std_arr = np.ones(n_t, dtype=np.float32)

    class PeriodicEmbedding(nn.Module):
        def __init__(self, d_in: int, n_freq: int = 6) -> None:
            super().__init__()
            self.freq = nn.Parameter(torch.randn(d_in, n_freq) * 0.5)
            self.proj = nn.Linear(d_in * (1 + 2 * n_freq), hidden_dim)

        def forward(self, x: Any) -> Any:
            angles = 2.0 * math.pi * x.unsqueeze(-1) * self.freq.unsqueeze(0)
            emb = torch.cat([x.unsqueeze(-1), torch.sin(angles), torch.cos(angles)], dim=-1)
            return self.proj(emb.flatten(1))

    class BatchEnsembleLinear(nn.Module):
        def __init__(self, d_in: int, d_out: int, k: int) -> None:
            super().__init__()
            self.linear = nn.Linear(d_in, d_out)
            self.r = nn.Parameter(torch.ones(k, d_in) + 0.05 * torch.randn(k, d_in))
            self.s = nn.Parameter(torch.ones(k, d_out) + 0.05 * torch.randn(k, d_out))

        def forward(self, x: Any) -> Any:
            return self.linear(x * self.r.unsqueeze(0)) * self.s.unsqueeze(0)

    class TabMNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.k = k_ensemble
            self.out_dim = out_dim
            self.in_embed = PeriodicEmbedding(in_features, n_freq=6)
            self.blocks = nn.ModuleList(
                [
                    nn.ModuleDict({
                        "fc": BatchEnsembleLinear(hidden_dim, hidden_dim, k_ensemble),
                        "norm": nn.LayerNorm(hidden_dim),
                        "act": nn.SiLU(),
                        "drop": nn.Dropout(0.1),
                    })
                    for _ in range(n_blocks)
                ]
            )
            self.head = nn.Linear(hidden_dim, out_dim)
            self._has_static_mask = static_mask is not None
            if static_mask is not None:
                self.register_buffer(
                    "_static_input_mask",
                    torch.tensor(static_mask.reshape(1, in_features), dtype=torch.float32),
                    persistent=False,
                )
            self._has_pt_policy = pt_oh_idx is not None and pt_mlp_mask is not None
            eff_pt_mono = pt_mono_sign.copy() if pt_mono_sign is not None else None
            self._has_monotone = mono_mat is not None
            eff_mono_final: np.ndarray | None = None
            if mono_mat is not None:
                eff_mono = mono_mat
                if static_mask is not None:
                    eff_mono = np.where(static_mask[None, :] > 0.5, eff_mono, 0.0).astype(np.float32)
                eff_mono_final = eff_mono
                # Prevent double-firing mono_linear + pt_mono_weight on the same feature column(s).
                if eff_pt_mono is not None:
                    overlap_cols = np.any(eff_mono != 0.0, axis=0)
                    if np.any(overlap_cols):
                        eff_pt_mono[:, overlap_cols] = 0.0
                        if not np.any(eff_pt_mono != 0.0):
                            eff_pt_mono = None
            self._has_pt_monotone = self._has_pt_policy and eff_pt_mono is not None
            if self._has_pt_policy:
                assert pt_oh_idx is not None and pt_mlp_mask is not None
                assert pt_oh_mean_arr is not None and pt_oh_std_arr is not None
                self.register_buffer("_oh_indices", torch.tensor(pt_oh_idx, dtype=torch.long), persistent=False)
                self.register_buffer("_oh_mean", torch.tensor(pt_oh_mean_arr, dtype=torch.float32), persistent=False)
                self.register_buffer("_oh_std", torch.tensor(pt_oh_std_arr, dtype=torch.float32), persistent=False)
                self.register_buffer("_pt_mlp_mask", torch.tensor(pt_mlp_mask, dtype=torch.float32), persistent=False)
                fallback_mask = np.prod(pt_mlp_mask, axis=0, keepdims=True).astype(np.float32)
                self.register_buffer(
                    "_pt_fallback_mask", torch.tensor(fallback_mask, dtype=torch.float32), persistent=False
                )
                if eff_pt_mono is not None:
                    self.register_buffer(
                        "_pt_mono_sign", torch.tensor(eff_pt_mono, dtype=torch.float32), persistent=False
                    )
                    self.register_buffer(
                        "_pt_mono_mask", torch.tensor(eff_pt_mono != 0.0, dtype=torch.bool), persistent=False
                    )
                    init_pt_w = np.where(eff_pt_mono != 0.0, -2.0, 0.0).astype(np.float32)
                    self.pt_mono_weight = nn.Parameter(torch.tensor(init_pt_w, dtype=torch.float32))
            if eff_mono_final is not None:
                eff_mono = eff_mono_final
                cons_col = np.any(eff_mono != 0.0, axis=0)
                mlp_mask = np.where(cons_col, 0.0, 1.0).astype(np.float32).reshape(1, in_features)
                self.register_buffer("_mono_sign", torch.tensor(eff_mono, dtype=torch.float32), persistent=False)
                self.register_buffer("_mono_mask", torch.tensor(eff_mono != 0.0, dtype=torch.bool), persistent=False)
                self.register_buffer("_mlp_col_mask", torch.tensor(mlp_mask, dtype=torch.float32), persistent=False)
                self.mono_linear = nn.Linear(in_features, out_dim, bias=False)
                with torch.no_grad():
                    init_w = np.where(eff_mono != 0.0, -2.0, 0.0).astype(np.float32)
                    self.mono_linear.weight.copy_(torch.tensor(init_w, dtype=torch.float32))

        def effective_monotone_weights(self) -> list[Any]:
            """Return constrained effective ``sign * softplus(w)`` tensors for L2 regularization."""

            eff_list: list[Any] = []
            if self._has_monotone:
                m_mask = self._mono_mask.to(device=self.mono_linear.weight.device)
                eff_w = torch.where(
                    m_mask,
                    self._mono_sign.to(
                        device=self.mono_linear.weight.device, dtype=self.mono_linear.weight.dtype
                    )
                    * torch.nn.functional.softplus(self.mono_linear.weight),
                    torch.zeros_like(self.mono_linear.weight),
                )
                eff_list.append(eff_w)
            if self._has_pt_monotone:
                pt_mask = self._pt_mono_mask.to(device=self.pt_mono_weight.device)
                eff_pt = torch.where(
                    pt_mask,
                    self._pt_mono_sign.to(device=self.pt_mono_weight.device, dtype=self.pt_mono_weight.dtype)
                    * torch.nn.functional.softplus(self.pt_mono_weight),
                    torch.zeros_like(self.pt_mono_weight),
                )
                eff_list.append(eff_pt)
            return eff_list

        def _resolve_target_selector(self, x: Any) -> tuple[Any, Any]:
            idx_t = self._oh_indices.to(device=x.device)
            oh_vals = x.index_select(1, idx_t)
            oh_raw = oh_vals * self._oh_std.to(device=x.device, dtype=x.dtype) + self._oh_mean.to(
                device=x.device, dtype=x.dtype
            )
            oh_bin = (oh_raw > 0.5).to(dtype=x.dtype)
            has_known = oh_bin.sum(dim=1, keepdim=True) > 0.5
            return oh_bin, has_known

        def forward(self, x: Any) -> Any:
            x_eff = x * self._static_input_mask.to(device=x.device, dtype=x.dtype) if self._has_static_mask else x
            x_mlp = x_eff
            oh_bin = None
            has_known = None
            if self._has_pt_policy:
                oh_bin, has_known = self._resolve_target_selector(x_eff)
                pt_mask = torch.matmul(oh_bin, self._pt_mlp_mask.to(device=x.device, dtype=x.dtype))
                fb_mask = self._pt_fallback_mask.to(device=x.device, dtype=x.dtype).expand_as(pt_mask)
                row_mask = torch.where(has_known, pt_mask, fb_mask)
                x_mlp = x_mlp * row_mask
            if self._has_monotone:
                x_mlp = x_mlp * self._mlp_col_mask.to(device=x.device, dtype=x.dtype)
            h = self.in_embed(x_mlp).unsqueeze(1).expand(-1, self.k, -1)
            for blk in self.blocks:
                res = h
                h = blk["drop"](blk["act"](blk["norm"](blk["fc"](h)))) + 0.5 * res
            out = self.head(h)
            if self._has_monotone:
                eff_w = torch.where(
                    self._mono_mask.to(device=x.device),
                    self._mono_sign.to(device=x.device, dtype=x.dtype)
                    * torch.nn.functional.softplus(self.mono_linear.weight),
                    torch.zeros_like(self.mono_linear.weight),
                )
                mono_out = torch.nn.functional.linear(x_eff, eff_w).unsqueeze(1)
                out = out + mono_out
            if self._has_pt_monotone and oh_bin is not None and has_known is not None:
                eff_pt_w = torch.where(
                    self._pt_mono_mask.to(device=x.device),
                    self._pt_mono_sign.to(device=x.device, dtype=x.dtype)
                    * torch.nn.functional.softplus(self.pt_mono_weight),
                    torch.zeros_like(self.pt_mono_weight),
                )
                row_w = torch.matmul(oh_bin, eff_pt_w)
                row_w = torch.where(has_known, row_w, torch.zeros_like(row_w))
                pt_mono_out = (x_eff * row_w).sum(dim=1, keepdim=True).unsqueeze(1)
                out = out + pt_mono_out
            return out

    return TabMNet()


def _prepare_tabular_xy(
    x_train: np.ndarray, y_train: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, bool]:
    _seed_everything(seed)
    x = np.asarray(x_train, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    y = np.asarray(y_train, dtype=np.float64)
    was_1d = y.ndim == 1
    if was_1d:
        y = y[:, None]
    valid = np.all(np.isfinite(y), axis=1)
    x = x[valid]
    y = y[valid]
    if x.shape[0] < 2:
        raise ValueError("fit_tabular requires at least 2 finite training rows")
    return x, y, was_1d


def _normalize_device_label(raw: Any) -> str:
    txt = str(raw or "").strip().lower()
    if txt.startswith("cuda") or txt == "gpu":
        return "cuda"
    if txt.startswith("mps"):
        return "mps"
    if txt == "cpu":
        return "cpu"
    return ""


def _entry_device_used(entry: Mapping[str, Any] | None, default: str = "") -> str:
    if isinstance(entry, Mapping):
        for cand in (entry.get("device_used"), entry.get("device")):
            norm = _normalize_device_label(cand)
            if norm:
                return norm
        backend_str = str(entry.get("backend") or "")
        if ":" in backend_str:
            norm = _normalize_device_label(backend_str.split(":")[-1])
            if norm:
                return norm
        kind = str(entry.get("kind") or "")
        if kind in ("builtin_ridge_mlp", "builtin_seq", "lightgbm", "xgboost", "catboost", "constant_tabular"):
            return "cpu"
        if kind == "pytorch_tabm_multi":
            for sub in entry.get("models") or ():
                if isinstance(sub, Mapping):
                    sub_dev = _entry_device_used(sub)
                    if sub_dev:
                        return sub_dev
    return _normalize_device_label(default)


def _normalize_series_slices(
    series_slices: Sequence[Any] | None,
    n_rows: int,
) -> list[tuple[int, int, int]]:
    """Validate and normalize ``series_slices`` into contiguous ``(start, end, horizon)`` over ``[0, n_rows)``."""

    if not series_slices or n_rows <= 0:
        return []
    parsed: list[tuple[int, int, int]] = []
    for item in series_slices:
        if isinstance(item, Mapping):
            raw_s = item.get("start")
            raw_e = item.get("end")
            raw_h = item.get("horizon", 0)
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            raw_s = item[0]
            raw_e = item[1]
            raw_h = item[2] if len(item) >= 3 else 0
        else:
            return []
        try:
            s = int(raw_s)
            e = int(raw_e)
            h = max(0, int(raw_h or 0))
        except (TypeError, ValueError):
            return []
        if s < 0 or e > n_rows or e <= s:
            return []
        parsed.append((s, e, h))
    parsed.sort(key=lambda t: (t[0], t[1]))
    cursor = 0
    for s, e, _h in parsed:
        if s != cursor:
            return []
        cursor = e
    if cursor != n_rows:
        return []
    return parsed


def _align_series_slices_to_y(
    series_slices: Sequence[Any] | None,
    y_train: np.ndarray,
) -> list[tuple[int, int, int]] | None:
    """Remap ``series_slices`` indices cleanly if ``_prepare_tabular_xy`` dropped non-finite ``y`` rows."""

    if not series_slices:
        return None
    y_arr = np.asarray(y_train, dtype=np.float64)
    if y_arr.ndim == 1:
        y_arr = y_arr[:, None]
    n_orig = int(y_arr.shape[0])
    norm = _normalize_series_slices(series_slices, n_orig)
    if not norm:
        return None
    valid = np.all(np.isfinite(y_arr), axis=1)
    if bool(np.all(valid)):
        return norm
    prefix = np.concatenate(([0], np.cumsum(valid.astype(np.int64))))
    remapped: list[tuple[int, int, int]] = []
    for s, e, h in norm:
        ns = int(prefix[s])
        ne = int(prefix[e])
        if ne > ns:
            remapped.append((ns, ne, h))
    return remapped or None


def _per_series_embargo_split(
    n_rows: int,
    *,
    series_slices: Sequence[Any] | None = None,
    val_frac: float = 0.15,
    embargo: int | None = None,
    min_rows: int = 40,
    min_train: int = 24,
    min_val: int = 4,
    default_flat_embargo: int = 0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Strictly causal ``(train_idx, val_idx)`` splitter with per-series tail holdout and per-series ``h``-step embargo.

    When ``series_slices`` partitions ``[0, n_rows)`` into per-``(task, target, horizon)`` blocks, takes the
    causal last ``~val_frac`` of EACH series as validation and enforces an embargo gap of at least ``h`` rows
    between training and validation inside every series (zero horizon overlap across train/val, balanced across
    every task/target/horizon). Falls back gracefully to a flat causal tail split when ``series_slices`` is absent.
    """

    n_total = int(n_rows)
    if n_total < int(min_rows):
        return None
    vf = float(val_frac)
    if not math.isfinite(vf) or vf <= 0.0 or vf >= 0.5:
        vf = 0.15

    norm_slices = _normalize_series_slices(series_slices, n_total)
    if norm_slices:
        tr_idx: list[int] = []
        va_idx: list[int] = []
        exp_emb = None if embargo is None else max(0, int(embargo))
        for s_idx, e_idx, h_slice in norm_slices:
            hn = e_idx - s_idx
            eff_emb = max(h_slice, exp_emb) if exp_emb is not None else h_slice
            if hn >= 8 and (hn - eff_emb) >= 5:
                v_n = min(max(1, round(hn * vf)), hn - eff_emb - 4)
                tr_n = hn - v_n - eff_emb
                if tr_n >= 4 and v_n >= 1:
                    tr_idx.extend(range(s_idx, s_idx + tr_n))
                    va_idx.extend(range(e_idx - v_n, e_idx))
                    continue
            tr_idx.extend(range(s_idx, e_idx))
        if len(tr_idx) >= int(min_train) and len(va_idx) >= int(min_val):
            return np.asarray(tr_idx, dtype=np.int64), np.asarray(va_idx, dtype=np.int64)
        return None

    val_n = max(int(min_val), round(n_total * vf))
    flat_emb = max(0, int(embargo)) if embargo is not None else max(0, int(default_flat_embargo))
    tr_end = n_total - val_n - flat_emb
    if tr_end < int(min_train) or val_n < int(min_val):
        return None
    return (
        np.arange(0, tr_end, dtype=np.int64),
        np.arange(n_total - val_n, n_total, dtype=np.int64),
    )


def _resolve_tabm_batch_size(n_train: int, device_type: str, config: Mapping[str, Any]) -> int:
    raw_bs = config.get("batch_size")
    if raw_bs is not None and not isinstance(raw_bs, bool):
        try:
            bs_cfg = int(raw_bs)
            if bs_cfg > 0:
                return max(1, min(n_train, bs_cfg))
        except (TypeError, ValueError):
            pass
    cap = 512 if str(device_type).lower() == "cuda" else 256
    return max(1, min(n_train, min(cap, max(64, n_train // 16))))


def _resolve_torch_seq_batch_size(n_train: int, device_type: str, config: Mapping[str, Any]) -> int:
    raw_bs = config.get("batch_size")
    if raw_bs is not None and not isinstance(raw_bs, bool):
        try:
            bs_cfg = int(raw_bs)
            if bs_cfg > 0:
                return max(1, min(n_train, bs_cfg))
        except (TypeError, ValueError):
            pass
    if str(device_type).lower() == "cuda":
        return max(1, min(n_train, min(256, max(64, n_train // 16))))
    return max(1, min(n_train, min(128, max(32, n_train // 16))))


def _resolve_val_fraction(config: Mapping[str, Any], *, default: float = 0.15) -> float:
    """Resolve finite validation split fraction in ``[0.05, 0.4]``, falling back cleanly on bad/None values."""

    raw = config.get("val_fraction", default)
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return min(0.4, max(0.05, val))


def _resolve_max_seconds(config: Mapping[str, Any]) -> float | None:
    """Resolve optional positive finite training wall-time cap from ``max_seconds`` or ``time_budget_seconds``."""

    for key in ("max_seconds", "time_budget_seconds"):
        raw = config.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val) and val > 0.0:
            return val
    return None


def _config_with_shared_budget(
    base_cfg: Mapping[str, Any],
    total_budget: float | None,
    loop_start: float,
    remaining_units: int,
) -> dict[str, Any]:
    """Allocate remaining wall-time budget across remaining partitions or target outputs."""

    cfg_out = dict(base_cfg)
    if total_budget is None:
        return cfg_out
    rem_sec = total_budget - (time.monotonic() - loop_start)
    share = (rem_sec / float(max(1, remaining_units))) if rem_sec > 0.0 else 1e-3
    cfg_out["max_seconds"] = max(1e-3, share)
    cfg_out.pop("time_budget_seconds", None)
    return cfg_out


_REALMLP_STANDALONE_DEFAULTS: dict[str, Any] = {
    "k_ensemble": 4,
    "hidden_dim": 192,
    "n_blocks": 3,
    "epochs": 120,
    "lr": 1.5e-3,
    "weight_decay": 3e-3,
    "patience": 12,
    "use_cosine_lr": True,
}
_TABM_STANDALONE_DEFAULTS: dict[str, Any] = {
    "k_ensemble": 8,
    "hidden_dim": 128,
    "n_blocks": 3,
    "epochs": 120,
    "lr": 2.0e-3,
    "weight_decay": 2e-3,
    "patience": 12,
    "use_cosine_lr": True,
}
_PYTABKIT_STRIP_KEYS: frozenset[str] = _ECOGYM_TABULAR_META_KEYS | frozenset({
    "epochs",
    "k_ensemble",
    "hidden_dim",
    "l2",
    "steps",
})


def _set_optimizer_lr(opt: Any, cur_lr: float) -> None:
    pgs = getattr(opt, "param_groups", None)
    if isinstance(pgs, list):
        for pg in pgs:
            if isinstance(pg, dict) and "lr" in pg:
                pg["lr"] = cur_lr


def _cosine_lr(base_lr: float, ep: int, total_epochs: int) -> float:
    if total_epochs <= 1:
        return base_lr
    progress = min(1.0, max(0.0, float(ep) / float(total_epochs)))
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _prepare_pytabkit_kwargs(
    model_id: str,
    reg_cls: Any,
    clean_cfg: Mapping[str, Any],
    *,
    device: str,
    seed: int,
) -> dict[str, Any]:
    """Translate EcoGym tabular config keys to native ``pytabkit`` kwargs without unknown-key crashes."""

    mapped: dict[str, Any] = {k: v for k, v in clean_cfg.items() if k not in _PYTABKIT_STRIP_KEYS}
    mapped["device"] = device
    mapped.setdefault("verbosity", 0)
    mapped.setdefault("random_state", seed)
    mapped.setdefault("n_threads", 1)

    if "epochs" in clean_cfg and "n_epochs" not in mapped:
        with contextlib.suppress(TypeError, ValueError):
            mapped["n_epochs"] = max(1, int(clean_cfg["epochs"]))
    if "max_time" not in mapped:
        max_sec = _resolve_max_seconds(clean_cfg)
        if max_sec is not None:
            mapped["max_time"] = max_sec

    if model_id == "tabm":
        if "k_ensemble" in clean_cfg and "tabm_k" not in mapped:
            with contextlib.suppress(TypeError, ValueError):
                mapped["tabm_k"] = max(1, int(clean_cfg["k_ensemble"]))
        if "hidden_dim" in clean_cfg and "d_block" not in mapped:
            with contextlib.suppress(TypeError, ValueError):
                mapped["d_block"] = max(8, int(clean_cfg["hidden_dim"]))
    else:
        mapped.pop("n_blocks", None)
        if "hidden_dim" in clean_cfg and "hidden_sizes" not in mapped:
            with contextlib.suppress(TypeError, ValueError):
                hdim = max(8, int(clean_cfg["hidden_dim"]))
                nblk = max(1, min(6, int(clean_cfg.get("n_blocks", 3))))
                mapped["hidden_sizes"] = [hdim] * nblk

    try:
        explicit_params, has_var_kw = _extract_explicit_named_params(reg_cls, drop_self=False)
        # Even when __init__ accepts **kwargs, drop keys known to be invalid on RealMLP unless explicitly declared.
        if has_var_kw and model_id == "realmlp" and "patience" not in explicit_params:
            mapped.pop("patience", None)
    except Exception:
        if model_id == "realmlp":
            mapped.pop("patience", None)
    return _filter_init_kwargs(reg_cls, mapped, strip_keys=_PYTABKIT_STRIP_KEYS)


def _impute_finite_matrix(x: np.ndarray, col_med: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_cols = arr.shape[1]
    if col_med is None:
        med = np.zeros(n_cols, dtype=np.float64)
        for j in range(n_cols):
            fin = arr[:, j][np.isfinite(arr[:, j])]
            if fin.size > 0:
                med[j] = float(np.median(fin))
    else:
        med = np.asarray(col_med, dtype=np.float64).reshape(-1)
        if med.size != n_cols:
            med = np.zeros(n_cols, dtype=np.float64)
    clean = np.where(np.isfinite(arr), arr, med[None, :])
    clean = np.clip(clean, -1e18, 1e18)
    return clean, med


def _fit_pytorch_tabm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    device: str,
    seed: int,
    config: Mapping[str, Any],
    series_slices: Sequence[Any] | None = None,
) -> dict[str, Any]:
    raw_slices = series_slices if series_slices is not None else config.get("series_slices")
    aligned_slices = _align_series_slices_to_y(raw_slices, y_train)
    x, y, was_1d = _prepare_tabular_xy(x_train, y_train, seed)

    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    k_ens = int(config.get("k_ensemble", 8))
    hidden_dim = int(config.get("hidden_dim", 96))
    n_blocks = int(config.get("n_blocks", 2))
    epochs = max(0, int(config.get("epochs", config.get("n_epochs", 80))))
    lr = float(config.get("lr", 2.5e-3))
    weight_decay = float(config.get("weight_decay", 2e-3))
    patience = max(1, int(config.get("patience", 8)))
    use_cosine_lr = bool(config.get("use_cosine_lr", False))
    refit_full = bool(config.get("refit_full", True))
    max_seconds = _resolve_max_seconds(config)

    # Phase 1: Strictly causal per-series tail validation holdout with per-series h-step embargo
    # (falls back to flat causal tail split when series_slices is absent; zero future leakage into scaler/weights).
    n_rows = int(x.shape[0])
    val_frac = _resolve_val_fraction(config)
    raw_emb = config.get("embargo")
    exp_emb = None if raw_emb is None else max(0, int(raw_emb))
    split = (
        _per_series_embargo_split(
            n_rows,
            series_slices=aligned_slices,
            val_frac=val_frac,
            embargo=exp_emb,
            min_rows=40,
            min_train=24,
            min_val=4,
            default_flat_embargo=0,
        )
        if bool(config.get("early_stopping", True)) and epochs >= 2
        else None
    )
    use_es = split is not None
    if split is not None:
        tr_idx, va_idx = split
        n_tr = int(tr_idx.size)
        n_val = int(va_idx.size)
        x_tr = x[tr_idx]
        y_tr = y[tr_idx]
        x_va = x[va_idx]
        y_va = y[va_idx]
    else:
        n_tr = n_rows
        n_val = 0
        x_tr = x
        y_tr = y
        x_va = None
        y_va = None

    med, mean, std = _fit_tabular_scaler(x_tr)
    z_tr = _apply_tabular_scaler(x_tr, med, mean, std).astype(np.float32)
    y_mean = np.mean(y_tr, axis=0)
    y_std_raw = np.std(y_tr, axis=0)
    y_std = np.where(y_std_raw > 1e-8, y_std_raw, 1.0)
    yn_tr = ((y_tr - y_mean[None, :]) / y_std[None, :]).astype(np.float32)

    if use_es and x_va is not None and y_va is not None:
        z_va: np.ndarray | None = _apply_tabular_scaler(x_va, med, mean, std).astype(np.float32)
        yn_va: np.ndarray | None = ((y_va - y_mean[None, :]) / y_std[None, :]).astype(np.float32)
    else:
        z_va = None
        yn_va = None

    policy_spec = _resolve_tabm_policy_spec(x.shape[1], config)
    mono_signs_cfg = config.get("monotone_signs")
    mono_signs_arr: np.ndarray | None = None
    if mono_signs_cfg is not None:
        cand_m = np.asarray(mono_signs_cfg, dtype=np.int64)
        if np.any(cand_m != 0):
            mono_signs_arr = cand_m
    elif config.get("action_monotonicity") is not None:
        parsed_m = _parse_action_monotonicity(
            config.get("action_monotonicity"),
            x.shape[1],
            y.shape[1],
            col_indices=config.get("action_feature_indices"),
        )
        if parsed_m is not None:
            _sm, _cm = parsed_m
            cand_m = np.where(_cm, np.sign(_sm), 0).astype(np.int64)
            if np.any(cand_m != 0):
                mono_signs_arr = cand_m
    elif policy_spec.get("single_monotone_signs") is not None:
        mono_signs_arr = policy_spec["single_monotone_signs"]

    def _tabm_net_kwargs(scaler_mean: np.ndarray, scaler_std: np.ndarray) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if mono_signs_arr is not None:
            kw["monotone_signs"] = mono_signs_arr
        if policy_spec["input_mask"] is not None:
            kw["input_mask"] = policy_spec["input_mask"]
        if policy_spec["target_onehot_indices"] is not None:
            oh_idx = policy_spec["target_onehot_indices"]
            kw["target_onehot_indices"] = oh_idx
            kw["per_target_input_masks"] = policy_spec["per_target_input_masks"]
            if policy_spec["per_target_monotone_signs"] is not None:
                kw["per_target_monotone_signs"] = policy_spec["per_target_monotone_signs"]
            kw["oh_mean"] = scaler_mean[oh_idx].astype(np.float32)
            kw["oh_std"] = scaler_std[oh_idx].astype(np.float32)
        return kw

    def _make_tabm_optimizer(net_obj: Any) -> Any:
        # Exclude softplus-parameterized monotone heads from AdamW weight_decay so w=-2.0 is never
        # pulled toward 0.0 (softplus(0)=ln(2)~=0.693, 5.5x inflation); apply L2 to softplus(w) instead.
        if hasattr(net_obj, "named_parameters"):
            mono_p = [
                p
                for nm, p in net_obj.named_parameters()
                if nm in ("mono_linear.weight", "pt_mono_weight")
            ]
            other_p = [
                p
                for nm, p in net_obj.named_parameters()
                if nm not in ("mono_linear.weight", "pt_mono_weight")
            ]
        else:
            mono_p = []
            other_p = list(net_obj.parameters())
        pgs: list[dict[str, Any]] = []
        if other_p:
            pgs.append({"params": other_p, "weight_decay": weight_decay})
        if mono_p:
            pgs.append({"params": mono_p, "weight_decay": 0.0})
        return torch.optim.AdamW(pgs, lr=lr)

    def _tabm_mono_l2(net_obj: Any) -> Any | None:
        if weight_decay <= 0.0 or not hasattr(net_obj, "effective_monotone_weights"):
            return None
        eff_ws = net_obj.effective_monotone_weights()
        if not eff_ws:
            return None
        reg = None
        for ew in eff_ws:
            term = 0.5 * weight_decay * torch.mean(ew * ew)
            reg = term if reg is None else (reg + term)
        return reg

    def _run_tabm_on_device(eff_device: str, initial_bs: int | None = None) -> dict[str, Any]:
        dev = torch.device(eff_device)
        net = _build_pytorch_tabm_net(
            x.shape[1],
            y.shape[1],
            k_ens,
            hidden_dim,
            n_blocks,
            **_tabm_net_kwargs(mean, std),
        ).to(dev)
        opt = _make_tabm_optimizer(net)
        loss_fn = nn.SmoothL1Loss(beta=0.5)

        xt = torch.tensor(z_tr, dtype=torch.float32, device=dev)
        yt = torch.tensor(yn_tr, dtype=torch.float32, device=dev)
        xv = torch.tensor(z_va, dtype=torch.float32, device=dev) if z_va is not None else None
        yv = torch.tensor(yn_va, dtype=torch.float32, device=dev) if yn_va is not None else None

        bs = initial_bs if initial_bs is not None else _resolve_tabm_batch_size(int(xt.shape[0]), dev.type, config)
        last_loss = float("nan")
        best_val = float("inf")
        best_epoch = 0
        best_state: dict[str, Any] | None = None
        bad_epochs = 0
        epochs_ran = 0
        phase1_timed_out = False
        t_start = time.monotonic()

        for ep in range(epochs):
            if use_cosine_lr:
                _set_optimizer_lr(opt, _cosine_lr(lr, ep, epochs))
            net.train()
            perm = torch.randperm(xt.shape[0], device=dev)
            epoch_loss: Any = None
            n_batches = 0
            for s in range(0, xt.shape[0], bs):
                idx = perm[s : s + bs]
                pred_k = net(xt[idx])
                tgt_k = yt[idx].unsqueeze(1).expand_as(pred_k)
                loss = loss_fn(pred_k, tgt_k)
                mono_reg = _tabm_mono_l2(net)
                if mono_reg is not None:
                    loss = loss + mono_reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                loss_d = loss.detach()
                epoch_loss = loss_d if epoch_loss is None else (epoch_loss + loss_d)
                n_batches += 1
            epochs_ran = ep + 1
            ep_loss = (
                float((epoch_loss / float(n_batches)).item())
                if (epoch_loss is not None and n_batches > 0)
                else float("nan")
            )
            if not math.isfinite(ep_loss):
                break
            last_loss = ep_loss

            if xv is not None and yv is not None:
                net.eval()
                with torch.no_grad():
                    val_bs = max(bs, 2048)
                    if xv.shape[0] <= val_bs:
                        val_loss = float(loss_fn(net(xv).mean(dim=1), yv).item())
                    else:
                        val_sum: Any = None
                        val_cnt = 0
                        for vs in range(0, xv.shape[0], val_bs):
                            vb_x = xv[vs : vs + val_bs]
                            vb_y = yv[vs : vs + val_bs]
                            vb_n = int(vb_x.shape[0])
                            vb_term = loss_fn(net(vb_x).mean(dim=1), vb_y).detach() * float(vb_n)
                            val_sum = vb_term if val_sum is None else (val_sum + vb_term)
                            val_cnt += vb_n
                        val_loss = (
                            float((val_sum / float(val_cnt)).item())
                            if (val_sum is not None and val_cnt > 0)
                            else float("nan")
                        )
                if math.isfinite(val_loss) and val_loss + 1e-6 < best_val:
                    best_val = val_loss
                    best_epoch = epochs_ran
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= patience:
                        break

            if max_seconds is not None and (time.monotonic() - t_start) >= max_seconds:
                phase1_timed_out = True
                break

        if best_state is not None:
            net.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

        eff_med, eff_mean, eff_std = med, mean, std
        eff_y_mean, eff_y_std = y_mean, y_std

        # Phase 2: Full-data causal prefix refit for ``best_epoch`` epochs so the most recent 15% of rows
        # are never discarded. Strictly bounded by remaining ``max_seconds`` with safe fallback to ``best_state``.
        refit_done = False
        refit_epochs_ran = 0
        if use_es and refit_full and best_epoch > 0 and not phase1_timed_out:
            budget_left = (max_seconds - (time.monotonic() - t_start)) if max_seconds is not None else None
            if budget_left is None or budget_left > 0.0:
                _seed_everything(seed)
                med_full, mean_full, std_full = _fit_tabular_scaler(x)
                z_full = _apply_tabular_scaler(x, med_full, mean_full, std_full).astype(np.float32)
                y_mean_full = np.mean(y, axis=0)
                y_std_raw_full = np.std(y, axis=0)
                y_std_full = np.where(y_std_raw_full > 1e-8, y_std_raw_full, 1.0)
                yn_full = ((y - y_mean_full[None, :]) / y_std_full[None, :]).astype(np.float32)

                net_full = _build_pytorch_tabm_net(
                    x.shape[1],
                    y.shape[1],
                    k_ens,
                    hidden_dim,
                    n_blocks,
                    **_tabm_net_kwargs(mean_full, std_full),
                ).to(dev)
                opt_full = _make_tabm_optimizer(net_full)
                xt_full = torch.tensor(z_full, dtype=torch.float32, device=dev)
                yt_full = torch.tensor(yn_full, dtype=torch.float32, device=dev)
                bs_full = min(bs, _resolve_tabm_batch_size(n_rows, dev.type, config))

                refit_ok = True
                refit_last_loss = float("nan")
                for ep_r in range(best_epoch):
                    if max_seconds is not None and (time.monotonic() - t_start) >= max_seconds:
                        refit_ok = False
                        break
                    if use_cosine_lr:
                        _set_optimizer_lr(opt_full, _cosine_lr(lr, ep_r, best_epoch))
                    net_full.train()
                    perm_f = torch.randperm(xt_full.shape[0], device=dev)
                    epoch_loss_f: Any = None
                    n_batches_f = 0
                    for s in range(0, xt_full.shape[0], bs_full):
                        idx_f = perm_f[s : s + bs_full]
                        pred_kf = net_full(xt_full[idx_f])
                        tgt_kf = yt_full[idx_f].unsqueeze(1).expand_as(pred_kf)
                        loss_f = loss_fn(pred_kf, tgt_kf)
                        mono_reg_f = _tabm_mono_l2(net_full)
                        if mono_reg_f is not None:
                            loss_f = loss_f + mono_reg_f
                        opt_full.zero_grad(set_to_none=True)
                        loss_f.backward()
                        torch.nn.utils.clip_grad_norm_(net_full.parameters(), 2.0)
                        opt_full.step()
                        loss_df = loss_f.detach()
                        epoch_loss_f = loss_df if epoch_loss_f is None else (epoch_loss_f + loss_df)
                        n_batches_f += 1
                    ep_loss_f = (
                        float((epoch_loss_f / float(n_batches_f)).item())
                        if (epoch_loss_f is not None and n_batches_f > 0)
                        else float("nan")
                    )
                    if not math.isfinite(ep_loss_f):
                        refit_ok = False
                        break
                    refit_epochs_ran = ep_r + 1
                    refit_last_loss = ep_loss_f

                if refit_ok and refit_epochs_ran == best_epoch:
                    for state_val in net_full.state_dict().values():
                        arr_val = (
                            state_val.detach().cpu().numpy()
                            if hasattr(state_val, "detach")
                            else np.asarray(state_val)
                        )
                        if not np.all(np.isfinite(arr_val)):
                            refit_ok = False
                            break

                if refit_ok and refit_epochs_ran == best_epoch:
                    net = net_full
                    eff_med, eff_mean, eff_std = med_full, mean_full, std_full
                    eff_y_mean, eff_y_std = y_mean_full, y_std_full
                    if math.isfinite(refit_last_loss):
                        last_loss = refit_last_loss
                    refit_done = True

        net.eval()
        arch_out: dict[str, Any] = {
            "in_features": x.shape[1], "out_dim": y.shape[1],
            "k_ensemble": k_ens, "hidden_dim": hidden_dim, "n_blocks": n_blocks,
        }
        if mono_signs_arr is not None:
            arch_out["monotone_signs"] = mono_signs_arr.tolist()
        if policy_spec["input_mask"] is not None:
            arch_out["input_mask"] = policy_spec["input_mask"].tolist()
        if policy_spec["target_onehot_indices"] is not None:
            oh_idx_final = policy_spec["target_onehot_indices"]
            arch_out["target_onehot_indices"] = list(oh_idx_final)
            arch_out["per_target_input_masks"] = policy_spec["per_target_input_masks"].tolist()
            if policy_spec["per_target_monotone_signs"] is not None:
                arch_out["per_target_monotone_signs"] = policy_spec["per_target_monotone_signs"].tolist()
            arch_out["oh_mean"] = eff_mean[oh_idx_final].astype(np.float64).tolist()
            arch_out["oh_std"] = eff_std[oh_idx_final].astype(np.float64).tolist()
        has_pt_mask_applied = bool(
            policy_spec["input_mask"] is not None or policy_spec["target_onehot_indices"] is not None
        )
        has_pt_mono_applied = bool(
            mono_signs_arr is not None or policy_spec["per_target_monotone_signs"] is not None
        )
        return {
            "kind": "pytorch_tabm", "net": net, "device": eff_device,
            "med": eff_med, "mean": eff_mean, "std": eff_std,
            "y_mean": eff_y_mean, "y_std": eff_y_std, "was_1d": was_1d,
            "arch_cfg": arch_out,
            "metrics": {
                **({"train_loss": last_loss} if math.isfinite(last_loss) else {}),
                **({"val_loss": best_val} if math.isfinite(best_val) else {}),
                "epochs_ran": float(epochs_ran),
                **({"best_epoch": float(best_epoch)} if use_es and best_epoch > 0 else {}),
                "refit_full": 1.0 if refit_done else 0.0,
                "refit_epochs_ran": float(refit_epochs_ran),
                "batch_size": float(bs),
                "n_train": float(n_tr),
                "n_train_final": float(n_rows if refit_done else n_tr),
                "n_val": float(n_val),
                **({"action_monotonicity_applied": 1.0} if has_pt_mono_applied else {}),
                **({"per_target_action_mask_applied": 1.0} if has_pt_mask_applied else {}),
            },
        }

    eff_dev = str(device)
    cur_bs: int | None = None
    oom_fallback_cpu = False
    while True:
        try:
            _seed_everything(seed)
            out_entry = _run_tabm_on_device(eff_dev, initial_bs=cur_bs)
            if oom_fallback_cpu:
                out_entry.setdefault("metrics", {})["oom_fallback_cpu"] = 1.0
            return out_entry
        except RuntimeError as exc:
            if not _is_oom_error(exc):
                raise
            _clear_accelerator_cache()
            base_bs = (
                cur_bs
                if cur_bs is not None
                else _resolve_tabm_batch_size(n_tr, torch.device(eff_dev).type, config)
            )
            if base_bs > 4:
                cur_bs = max(4, base_bs // 2)
                continue
            if eff_dev != "cpu":
                eff_dev = "cpu"
                cur_bs = None
                oom_fallback_cpu = True
                continue
            raise


def _fit_tabular_estimator(
    model_id: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    device: str,
    config: Mapping[str, Any],
    seed: int,
    action_monotonicity: Sequence[Any] | None = None,
    series_slices: Sequence[Any] | None = None,
) -> dict[str, Any]:
    raw_slices = series_slices if series_slices is not None else config.get("series_slices")
    eff_series_slices = _align_series_slices_to_y(raw_slices, y_train)
    x, y, was_1d = _prepare_tabular_xy(x_train, y_train, seed)
    raw_mono = action_monotonicity if action_monotonicity is not None else config.get("action_monotonicity")
    raw_act_idx = config.get("action_feature_indices")
    mono_parsed = (
        _parse_action_monotonicity(raw_mono, x.shape[1], y.shape[1], col_indices=raw_act_idx)
        if raw_mono is not None
        else None
    )
    if (
        bool(config.get("control_blind", False))
        and isinstance(raw_act_idx, Sequence)
        and not isinstance(raw_act_idx, (str, bytes))
    ):
        cb_cols = [int(i) for i in raw_act_idx if 0 <= int(i) < x.shape[1]]
        if cb_cols:
            if mono_parsed is None:
                sign_cb = np.zeros((x.shape[1], y.shape[1]), dtype=np.float32)
                cons_cb = np.zeros((x.shape[1], y.shape[1]), dtype=bool)
            else:
                sign_cb = mono_parsed[0].copy()
                cons_cb = mono_parsed[1].copy()
            sign_cb[cb_cols, :] = 0.0
            cons_cb[cb_cols, :] = True
            mono_parsed = (sign_cb, cons_cb)
    if mono_parsed is None and y.shape[1] == 1:
        pol_tab_s = _resolve_tabm_policy_spec(x.shape[1], config)
        s_imask = pol_tab_s.get("input_mask")
        s_msigns = pol_tab_s.get("single_monotone_signs")
        s_pt_masks = pol_tab_s.get("per_target_input_masks")
        s_pt_signs = pol_tab_s.get("per_target_monotone_signs")
        universal_zero: np.ndarray | None = None
        if s_pt_masks is not None:
            pt_arr = np.asarray(s_pt_masks, dtype=np.float32)
            if pt_arr.ndim == 2 and pt_arr.shape[0] >= 1 and pt_arr.shape[1] == x.shape[1]:
                uz = np.all(pt_arr <= 0.0, axis=0)
                if bool(np.any(uz)):
                    universal_zero = uz
        # Compile universal monotone signs across pooled multi-target GBDTs / builtin_ridge_mlp
        # whenever every target agrees on the same non-zero sign (or all unmasked targets agree
        # while remaining targets mask that column). Conflicting (+1 vs -1) or partially
        # unconstrained columns remain strictly 0 (fail-closed). Native TabM/RealMLP retain full
        # per-target monotone heads and bypass universal collapsing.
        universal_sign: np.ndarray | None = None
        if s_pt_signs is not None and model_id in ("lightgbm", "xgboost", "catboost", "builtin_ridge_mlp"):
            ps_arr = np.asarray(s_pt_signs, dtype=np.float32)
            if ps_arr.ndim == 2 and ps_arr.shape[0] >= 1 and ps_arr.shape[1] == x.shape[1]:
                if s_pt_masks is not None:
                    pm_arr = np.asarray(s_pt_masks, dtype=np.float32)
                    unmasked_2d = (
                        (pm_arr > 0.5)
                        if (pm_arr.ndim == 2 and pm_arr.shape == ps_arr.shape)
                        else np.ones(ps_arr.shape, dtype=bool)
                    )
                else:
                    unmasked_2d = np.ones(ps_arr.shape, dtype=bool)
                us = np.zeros(x.shape[1], dtype=np.int64)
                for j in range(x.shape[1]):
                    u_rows = unmasked_2d[:, j]
                    if not bool(np.any(u_rows)):
                        continue
                    u_signs = ps_arr[u_rows, j]
                    if bool(np.all(u_signs > 0.0)):
                        us[j] = 1
                    elif bool(np.all(u_signs < 0.0)):
                        us[j] = -1
                if bool(np.any(us != 0)):
                    universal_sign = us
        if (
            s_imask is not None
            or s_msigns is not None
            or universal_zero is not None
            or universal_sign is not None
        ):
            sign_single = np.zeros((x.shape[1], 1), dtype=np.float32)
            cons_single = np.zeros((x.shape[1], 1), dtype=bool)
            if s_imask is not None:
                z_mask = np.asarray(s_imask, dtype=np.float32).reshape(-1) <= 0.0
                if z_mask.shape[0] == x.shape[1]:
                    cons_single[z_mask, 0] = True
                    sign_single[z_mask, 0] = 0.0
            if universal_zero is not None:
                cons_single[universal_zero, 0] = True
                sign_single[universal_zero, 0] = 0.0
            if s_msigns is not None:
                ms_arr = np.asarray(s_msigns, dtype=np.int64).reshape(-1)
                if ms_arr.shape[0] == x.shape[1]:
                    nz_mask = (ms_arr != 0) & (~cons_single[:, 0])
                    cons_single[nz_mask, 0] = True
                    sign_single[nz_mask, 0] = np.sign(ms_arr[nz_mask]).astype(np.float32)
            if universal_sign is not None:
                nz_u = (universal_sign != 0) & (~cons_single[:, 0])
                cons_single[nz_u, 0] = True
                sign_single[nz_u, 0] = universal_sign[nz_u].astype(np.float32)
            if bool(np.any(cons_single)):
                mono_parsed = (sign_single, cons_single)
    clean_cfg = {
        k: v for k, v in config.items() if k not in ("action_monotonicity", "action_feature_indices", "series_slices")
    }
    estimator_cfg = _strip_ecogym_estimator_kwargs(clean_cfg, strip_keys=_ECOGYM_NON_PYTABKIT_STRIP_KEYS)

    kept_cols_per_target: list[list[int]] | None = None
    mono_vecs_per_target: list[list[int]] | None = None
    if mono_parsed is not None:
        sign_np, cons_np = mono_parsed
        kept_cols_per_target = []
        mono_vecs_per_target = []
        for col in range(y.shape[1]):
            kept = [
                j for j in range(x.shape[1]) if not (bool(cons_np[j, col]) and float(sign_np[j, col]) == 0.0)
            ]
            mvec = [round(float(sign_np[j, col])) if bool(cons_np[j, col]) else 0 for j in kept]
            kept_cols_per_target.append(kept)
            mono_vecs_per_target.append(mvec)

    has_signed_mono = bool(
        mono_vecs_per_target is not None
        and any(v != 0 for mvec in mono_vecs_per_target for v in mvec)
    )

    if model_id == "builtin_ridge_mlp":
        if kept_cols_per_target is not None and any(len(kc) != x.shape[1] for kc in kept_cols_per_target):
            models_rm: list[Any] = []
            for col in range(y.shape[1]):
                kcols = kept_cols_per_target[col]
                if not kcols:
                    models_rm.append(_ConstantTabularPredictor(float(np.mean(y[:, col]))))
                    continue
                mdl = BuiltinRidgeMLPModel(
                    l2=float(clean_cfg.get("l2", 1.0)),
                    hidden_dim=int(clean_cfg.get("hidden_dim", 24)),
                    steps=int(clean_cfg.get("steps", 80)),
                    lr=float(clean_cfg.get("lr", 0.03)),
                    seed=seed + col,
                )
                m_col = mono_vecs_per_target[col] if mono_vecs_per_target is not None else None
                mdl.fit(x[:, kcols], y[:, col], monotone_signs=m_col)
                models_rm.append(mdl)
            return {
                "kind": "sk_multi",
                "models": models_rm,
                "was_1d": was_1d,
                "kept_cols": kept_cols_per_target,
                **({"monotone_constraints": mono_vecs_per_target} if mono_vecs_per_target is not None else {}),
                "metrics": {"action_monotonicity_applied": 1.0} if has_signed_mono else {},
                "backend": "numpy_ridge_mlp",
            }
        model = BuiltinRidgeMLPModel(
            l2=float(clean_cfg.get("l2", 1.0)),
            hidden_dim=int(clean_cfg.get("hidden_dim", 24)),
            steps=int(clean_cfg.get("steps", 80)),
            lr=float(clean_cfg.get("lr", 0.03)),
            seed=seed,
        )
        m_full = (
            np.asarray(mono_vecs_per_target, dtype=np.int64).T
            if (mono_vecs_per_target is not None and has_signed_mono)
            else None
        )
        metrics = model.fit(x, y[:, 0] if was_1d else y, monotone_signs=m_full)
        if has_signed_mono:
            metrics["action_monotonicity_applied"] = 1.0
        return {
            "kind": "builtin_ridge_mlp",
            "model": model,
            **({"monotone_constraints": mono_vecs_per_target} if mono_vecs_per_target is not None else {}),
            "metrics": metrics,
            "backend": "numpy_ridge_mlp",
        }

    if model_id == "tabicl_v2":
        from tabicl import TabICLRegressor  # type: ignore[import-not-found]

        models = []
        used_kv = False
        used_dev = str(estimator_cfg.get("device") or device)
        want_kv = estimator_cfg.get("kv_cache", True)
        for col in range(y.shape[1]):
            kcols = kept_cols_per_target[col] if kept_cols_per_target is not None else None
            if kcols is not None and not kcols:
                models.append(_ConstantTabularPredictor(float(np.mean(y[:, col]))))
                continue
            x_col = x[:, kcols] if kcols is not None else x
            base_kw = {
                "device": used_dev,
                "random_state": seed + col,
                "verbose": False,
                "kv_cache": want_kv,
                **estimator_cfg,
            }
            if used_dev == "cpu" and str(estimator_cfg.get("device") or "") != "cpu":
                base_kw["device"] = "cpu"
            eff_dev = str(base_kw.get("device") or used_dev)
            raw_attempts: list[dict[str, Any]] = [
                dict(base_kw),
                {**base_kw, "kv_cache": False},
            ]
            if eff_dev != "cpu":
                raw_attempts.append({**base_kw, "device": "cpu", "kv_cache": False})
            reg = None
            fitted = False
            last_exc: Exception | None = None
            seen_filtered: set[tuple[tuple[str, Any], ...]] = set()
            for raw_att in raw_attempts:
                attempt_kw = _filter_init_kwargs(
                    TabICLRegressor, raw_att, strip_keys=_ECOGYM_NON_PYTABKIT_STRIP_KEYS
                )
                sig = tuple(sorted((k, repr(v)) for k, v in attempt_kw.items()))
                if sig in seen_filtered:
                    continue
                seen_filtered.add(sig)
                try:
                    reg = TabICLRegressor(**attempt_kw)
                    reg.fit(x_col.astype(np.float32), y[:, col].astype(np.float32))
                    if bool(attempt_kw.get("kv_cache")):
                        used_kv = True
                    if str(raw_att.get("device") or "") == "cpu" and eff_dev != "cpu":
                        used_dev = "cpu"
                    elif "device" in attempt_kw and attempt_kw.get("device") is not None:
                        used_dev = str(attempt_kw["device"])
                    fitted = True
                    break
                except Exception as exc:
                    last_exc = exc
                    _clear_accelerator_cache()
                    continue
            if not fitted or reg is None:
                if last_exc is not None:
                    raise last_exc
                raise RuntimeError("TabICLRegressor failed to fit on both accelerator and CPU")
            models.append(reg)
        if has_signed_mono:
            warnings.warn(
                "tabicl_v2 does not support signed (+1/-1) action_monotonicity constraints natively; "
                "only 0-neutrality column masking was enforced.",
                RuntimeWarning,
                stacklevel=2,
            )
        return {
            "kind": "sk_multi", "models": models, "was_1d": was_1d,
            **({"kept_cols": kept_cols_per_target} if kept_cols_per_target is not None else {}),
            **({"metrics": {"action_monotonicity_unsupported_signs": True}} if has_signed_mono else {}),
            "dtype": "float32", "backend": f"tabicl:{used_dev}{':kv' if used_kv else ''}",
        }

    if model_id in ("tabpfn_v2", "tabpfn_25"):
        from tabpfn import TabPFNRegressor  # type: ignore[import-not-found]

        factory: Any = None
        v2_sentinel: Any = None
        if model_id == "tabpfn_v2":
            try:
                from tabpfn.constants import ModelVersion  # type: ignore[import-not-found]
            except Exception:
                from tabpfn import ModelVersion  # type: ignore[import-not-found]
            factory = getattr(TabPFNRegressor, "create_default_for_version", None)
            if factory is None:
                raise RuntimeError("Installed 'tabpfn' does not expose TabPFNRegressor.create_default_for_version.")
            v2_sentinel = ModelVersion.V2

        def _filter_kw(raw_kw: Mapping[str, Any]) -> dict[str, Any]:
            if factory is not None:
                return _filter_factory_kwargs(
                    factory, TabPFNRegressor, raw_kw, strip_keys=_ECOGYM_NON_PYTABKIT_STRIP_KEYS
                )
            return _filter_init_kwargs(TabPFNRegressor, raw_kw, strip_keys=_ECOGYM_NON_PYTABKIT_STRIP_KEYS)

        def _resolve_acquired_tabpfn_ckpt() -> str | None:
            candidate_repos = (
                ("Prior-Labs/TabPFN-v2-reg", "Prior-Labs/TabPFN-v2", "Prior-Labs/tabpfn-v2-regressor")
                if model_id == "tabpfn_v2"
                else ("Prior-Labs/tabpfn_2_5", "Prior-Labs/TabPFN-2.5")
            )
            allowed_roots: list[Path] = []
            acq_root_p = _acquired_models_root()
            if acq_root_p.is_dir() and not acq_root_p.is_symlink():
                with contextlib.suppress(OSError):
                    allowed_roots.append(acq_root_p.resolve())
            hf_home_raw = os.environ.get("HF_HOME", "").strip()
            hf_hub_raw = os.environ.get("HF_HUB_CACHE", "").strip()
            hf_hub_p = (
                Path(hf_hub_raw).expanduser()
                if hf_hub_raw
                else (
                    (Path(hf_home_raw).expanduser() if hf_home_raw else (Path.home() / ".cache" / "huggingface"))
                    / "hub"
                )
            )
            if hf_hub_p.is_dir():
                with contextlib.suppress(OSError):
                    allowed_roots.append(hf_hub_p.resolve())
            tabpfn_cache_raw = os.environ.get("TABPFN_MODEL_CACHE_DIR", "").strip()
            tabpfn_cache_p: Path | None = None
            if tabpfn_cache_raw:
                cand_tc = Path(tabpfn_cache_raw).expanduser()
                if cand_tc.is_dir() and not cand_tc.is_symlink():
                    tabpfn_cache_p = cand_tc
                    with contextlib.suppress(OSError):
                        allowed_roots.append(cand_tc.resolve())

            def _is_safe_ckpt(p: Path, extra_roots: Sequence[Path] = ()) -> str | None:
                if p.suffix.lower() != ".ckpt":
                    return None
                roots = (*allowed_roots, *extra_roots)
                try:
                    if p.is_symlink():
                        resolved = p.resolve(strict=True)
                        if not roots or not any(resolved.is_relative_to(r) for r in roots):
                            return None
                        st = resolved.stat()
                        if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                            # Preserve .ckpt filename on valid HF snapshot symlinks (blobs lack extension).
                            return str(p.parent.resolve() / p.name)
                        return None
                    st = p.lstat()
                    if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                        resolved = p.resolve()
                        if not roots or any(resolved.is_relative_to(r) for r in roots):
                            return str(resolved)
                except (OSError, ValueError):
                    return None
                return None

            def _ckpt_matches_version(name: str) -> bool:
                low = name.lower()
                is_25_name = any(tok in low for tok in ("2.5", "2_5", "v25"))
                return is_25_name if model_id == "tabpfn_25" else (not is_25_name)

            def _pick_ckpt_in_dir(base_dir: Path, *, require_version_match: bool = False) -> str | None:
                if not base_dir.is_dir() or base_dir.is_symlink():
                    return None
                extra: list[Path] = []
                try:
                    base_res = base_dir.resolve()
                    extra.append(base_res)
                    if base_res.parent.name == "snapshots" and base_res.parent.parent.name.startswith("models--"):
                        extra.append(base_res.parent.parent.resolve())
                except OSError:
                    return None
                found: list[tuple[str, str]] = []
                for dirpath, dirnames, filenames in os.walk(base_res, followlinks=False):
                    bd = Path(dirpath)
                    dirnames[:] = [d for d in sorted(dirnames) if not d.startswith(".") and not (bd / d).is_symlink()]
                    for fname in sorted(filenames):
                        if fname.startswith(".") or not fname.lower().endswith(".ckpt"):
                            continue
                        if require_version_match and not _ckpt_matches_version(fname):
                            continue
                        safe_p = _is_safe_ckpt(bd / fname, extra_roots=extra)
                        if safe_p is not None:
                            found.append((fname.lower(), safe_p))
                if not found:
                    return None
                reg_ckpts = [sp for nm, sp in found if "regressor" in nm or "reg" in nm]
                return reg_ckpts[0] if reg_ckpts else found[0][1]

            env_ckpt = os.environ.get("ECOGYM_TABPFN_CKPT_PATH", "").strip()
            if env_ckpt:
                env_p = Path(env_ckpt).expanduser()
                if _ckpt_matches_version(env_p.name):
                    safe_env = _is_safe_ckpt(env_p)
                    if safe_env is not None:
                        return safe_env

            for cand_repo in candidate_repos:
                src = _resolve_acquired_hf_source(cand_repo)
                if src != cand_repo:
                    hit = _pick_ckpt_in_dir(Path(src))
                    if hit is not None:
                        return hit
                if acq_root_p.is_dir() and not acq_root_p.is_symlink():
                    slug_low = cand_repo.replace("/", "__").lower()
                    with contextlib.suppress(OSError):
                        for child in sorted(acq_root_p.iterdir(), key=lambda p: p.name):
                            cname_low = child.name.lower()
                            if cname_low == slug_low or cname_low.startswith(slug_low + "@"):
                                hit = _pick_ckpt_in_dir(child)
                                if hit is not None:
                                    return hit
                hf_info = _resolve_hf_cache_snapshot_info(cand_repo)
                hf_lp = str(hf_info.get("local_path") or "").strip()
                if hf_lp:
                    hit = _pick_ckpt_in_dir(Path(hf_lp))
                    if hit is not None:
                        return hit
                snaps_dir = hf_hub_p / ("models--" + cand_repo.replace("/", "--")) / "snapshots"
                if snaps_dir.is_dir() and not snaps_dir.is_symlink():
                    with contextlib.suppress(OSError):
                        for snap_child in sorted(snaps_dir.iterdir(), key=lambda p: p.name, reverse=True):
                            hit = _pick_ckpt_in_dir(snap_child)
                            if hit is not None:
                                return hit

            if tabpfn_cache_p is not None:
                hit = _pick_ckpt_in_dir(tabpfn_cache_p, require_version_match=True)
                if hit is not None:
                    return hit
            return None

        local_tabpfn_ckpt = None if "model_path" in estimator_cfg else _resolve_acquired_tabpfn_ckpt()

        def _instantiate(filt: Mapping[str, Any]) -> Any:
            if factory is not None and "model_path" not in filt:
                return factory(v2_sentinel, **filt)
            return TabPFNRegressor(**filt)

        if device == "mps":
            os.environ.setdefault("TABPFN_MPS_MEMORY_FRACTION", "0.7")
        models = []
        used_dev = str(estimator_cfg.get("device") or device)
        explicit_fit_mode = "fit_mode" in estimator_cfg
        # Precompute & cache training-set KV states during fit() for 5-10x faster streaming predict()
        # (falls back cleanly to fit_preprocessors -> CPU if OOM or unsupported by installed tabpfn).
        allow_kv_cache = (not explicit_fit_mode) and x.shape[0] <= 3000
        kv_cols = 0
        x32 = x.astype(np.float32)
        for col in range(y.shape[1]):
            kcols = kept_cols_per_target[col] if kept_cols_per_target is not None else None
            if kcols is not None and not kcols:
                models.append(_ConstantTabularPredictor(float(np.mean(y[:, col]))))
                continue
            x32_col = x32[:, kcols] if kcols is not None else x32
            y32 = y[:, col].astype(np.float32)
            base_kw: dict[str, Any] = {
                "device": used_dev,
                "random_state": seed + col,
                "ignore_pretraining_limits": True,
                **estimator_cfg,
            }
            if used_dev == "cpu" and str(estimator_cfg.get("device") or "") != "cpu":
                base_kw["device"] = "cpu"
            eff_dev = str(base_kw.get("device") or used_dev)
            attempts: list[dict[str, Any]] = []
            # Prioritize acquired local .ckpt FIRST (especially under HF_HUB_OFFLINE=1) so tabpfn>=10.5
            # never triggers TabPFNLicenseError by attempting bare online model_version downloads first.
            if local_tabpfn_ckpt:
                if allow_kv_cache:
                    attempts.append({**base_kw, "model_path": local_tabpfn_ckpt, "fit_mode": "fit_with_cache"})
                attempts.append({**base_kw, "model_path": local_tabpfn_ckpt})
            if allow_kv_cache:
                attempts.append({**base_kw, "fit_mode": "fit_with_cache"})
            attempts.append(dict(base_kw))
            if eff_dev != "cpu":
                cpu_kw = {**base_kw, "device": "cpu"}
                if not explicit_fit_mode:
                    cpu_kw.pop("fit_mode", None)
                if local_tabpfn_ckpt:
                    attempts.append({**cpu_kw, "model_path": local_tabpfn_ckpt})
                attempts.append(cpu_kw)

            reg = None
            last_exc: Exception | None = None
            seen_filtered: set[tuple[tuple[str, Any], ...]] = set()
            for att_kw in attempts:
                filt = (
                    _filter_init_kwargs(TabPFNRegressor, att_kw, strip_keys=_ECOGYM_NON_PYTABKIT_STRIP_KEYS)
                    if "model_path" in att_kw
                    else _filter_kw(att_kw)
                )
                sig = tuple(sorted((k, repr(v)) for k, v in filt.items()))
                if sig in seen_filtered:
                    continue
                seen_filtered.add(sig)
                try:
                    cand_reg = _instantiate(filt)
                    cand_reg.fit(x32_col, y32)
                    reg = cand_reg
                    if filt.get("fit_mode") == "fit_with_cache":
                        kv_cols += 1
                    elif allow_kv_cache and att_kw.get("fit_mode") != "fit_with_cache":
                        allow_kv_cache = False
                    if str(att_kw.get("device") or "") == "cpu" and eff_dev != "cpu":
                        used_dev = "cpu"
                        allow_kv_cache = False
                    break
                except Exception as exc:
                    last_exc = exc
                    _clear_accelerator_cache()
                    if filt.get("fit_mode") == "fit_with_cache":
                        allow_kv_cache = False
            if reg is None:
                if last_exc is not None:
                    raise last_exc
                raise RuntimeError(f"{model_id} failed to fit")
            models.append(reg)
        backend_prefix = "tabpfn_v2" if model_id == "tabpfn_v2" else "tabpfn"
        if has_signed_mono:
            warnings.warn(
                f"{model_id} does not support signed (+1/-1) action_monotonicity constraints natively; "
                "only 0-neutrality column masking was enforced.",
                RuntimeWarning,
                stacklevel=2,
            )
        return {
            "kind": "sk_multi", "models": models, "was_1d": was_1d,
            **({"kept_cols": kept_cols_per_target} if kept_cols_per_target is not None else {}),
            **({"metrics": {"action_monotonicity_unsupported_signs": True}} if has_signed_mono else {}),
            "dtype": "float32", "backend": f"{backend_prefix}:{used_dev}",
            "kv_cache": bool(models) and kv_cols == len(models),
        }

    def _embargo_val_split(n_rows: int) -> tuple[np.ndarray, np.ndarray] | None:
        if not bool(clean_cfg.get("early_stopping", True)):
            return None
        raw_emb = clean_cfg.get("embargo")
        exp_emb = None if raw_emb is None else max(0, int(raw_emb))
        return _per_series_embargo_split(
            n_rows,
            series_slices=eff_series_slices,
            val_frac=_resolve_val_fraction(clean_cfg),
            embargo=exp_emb,
            min_rows=60,
            min_train=24,
            min_val=12,
            default_flat_embargo=min(24, max(3, n_rows // 20)),
        )

    def _fit_gbdt_columns(
        reg_cls: Any,
        defaults: Mapping[str, Any],
        *,
        seed_key: str,
        iter_key: str,
        probe_fit: Callable[[Any, np.ndarray, slice | np.ndarray, slice | np.ndarray, int, dict[str, Any]], int],
        mono_as_tuple: bool = False,
    ) -> list[Any]:
        base_kw = {**defaults, **estimator_cfg}
        split = _embargo_val_split(x.shape[0])
        models: list[Any] = []
        for col in range(y.shape[1]):
            kcols = kept_cols_per_target[col] if kept_cols_per_target is not None else None
            if kcols is not None and not kcols:
                models.append(_ConstantTabularPredictor(float(np.mean(y[:, col]))))
                continue
            x_col = x[:, kcols] if kcols is not None else x
            col_kw = {**base_kw, seed_key: seed + col}
            if mono_vecs_per_target is not None:
                mvec = mono_vecs_per_target[col]
                if any(v != 0 for v in mvec):
                    col_kw["monotone_constraints"] = tuple(mvec) if mono_as_tuple else list(mvec)
            if split is not None and int(col_kw.get(iter_key, 0)) >= 30:
                tr_sl, va_sl = split
                try:
                    best_it = probe_fit(reg_cls, x_col, tr_sl, va_sl, col, col_kw)
                    if best_it > 0:
                        col_kw[iter_key] = min(int(col_kw[iter_key]), max(10, round(best_it * 1.1)))
                except Exception:
                    pass
            reg = reg_cls(
                **_filter_init_kwargs(reg_cls, col_kw, strip_keys=_ECOGYM_NON_PYTABKIT_STRIP_KEYS)
            )
            reg.fit(x_col, y[:, col])
            models.append(reg)
        return models

    if model_id == "lightgbm":
        import lightgbm as lgb  # type: ignore[import-not-found]

        def _lgb_probe(
            cls: Any, x_col: np.ndarray, tr: slice | np.ndarray, va: slice | np.ndarray, col: int, kw: dict[str, Any]
        ) -> int:
            probe = cls(**_filter_init_kwargs(cls, kw, strip_keys=_ECOGYM_NON_PYTABKIT_STRIP_KEYS))
            probe.fit(
                x_col[tr],
                y[tr, col],
                eval_set=[(x_col[va], y[va, col])],
                callbacks=[lgb.early_stopping(25, verbose=False)],
            )
            return int(getattr(probe, "best_iteration_", 0) or 0)

        models = _fit_gbdt_columns(
            lgb.LGBMRegressor,
            {
                "n_estimators": 300, "learning_rate": 0.04, "num_leaves": 15,
                "min_child_samples": max(5, min(15, x.shape[0] // 20)),
                "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
                "reg_lambda": 2.0, "random_state": seed, "verbosity": -1, "n_jobs": 1,
            },
            seed_key="random_state",
            iter_key="n_estimators",
            probe_fit=_lgb_probe,
        )
        return {
            "kind": "lightgbm",
            "models": models,
            "was_1d": was_1d,
            **({"kept_cols": kept_cols_per_target} if kept_cols_per_target is not None else {}),
            **({"monotone_constraints": mono_vecs_per_target} if mono_vecs_per_target is not None else {}),
            **({"metrics": {"action_monotonicity_applied": 1.0}} if has_signed_mono else {}),
            "backend": "lightgbm",
        }

    if model_id == "xgboost":
        import xgboost as xgb  # type: ignore[import-not-found]

        def _xgb_probe(
            cls: Any, x_col: np.ndarray, tr: slice | np.ndarray, va: slice | np.ndarray, col: int, kw: dict[str, Any]
        ) -> int:
            probe = cls(
                **_filter_init_kwargs(
                    cls, {**kw, "early_stopping_rounds": 25}, strip_keys=_ECOGYM_NON_PYTABKIT_STRIP_KEYS
                )
            )
            probe.fit(x_col[tr], y[tr, col], eval_set=[(x_col[va], y[va, col])], verbose=False)
            raw_best = getattr(probe, "best_iteration", None)
            return (int(raw_best) + 1) if (raw_best is not None and int(raw_best) >= 0) else 0

        models = _fit_gbdt_columns(
            xgb.XGBRegressor,
            {
                "n_estimators": 300, "learning_rate": 0.04, "max_depth": 4,
                "min_child_weight": 5.0, "subsample": 0.8, "colsample_bytree": 0.8,
                "reg_lambda": 3.0, "random_state": seed, "n_jobs": 1, "verbosity": 0,
            },
            seed_key="random_state",
            iter_key="n_estimators",
            probe_fit=_xgb_probe,
            mono_as_tuple=True,
        )
        return {
            "kind": "xgboost",
            "models": models,
            "was_1d": was_1d,
            **({"kept_cols": kept_cols_per_target} if kept_cols_per_target is not None else {}),
            **({"monotone_constraints": mono_vecs_per_target} if mono_vecs_per_target is not None else {}),
            **({"metrics": {"action_monotonicity_applied": 1.0}} if has_signed_mono else {}),
            "backend": "xgboost",
        }

    if model_id == "catboost":
        from catboost import CatBoostRegressor  # type: ignore[import-not-found]

        def _cb_probe(
            cls: Any, x_col: np.ndarray, tr: slice | np.ndarray, va: slice | np.ndarray, col: int, kw: dict[str, Any]
        ) -> int:
            probe = cls(**_filter_init_kwargs(cls, kw, strip_keys=_ECOGYM_NON_PYTABKIT_STRIP_KEYS))
            probe.fit(x_col[tr], y[tr, col], eval_set=(x_col[va], y[va, col]), early_stopping_rounds=25, verbose=False)
            raw_best = probe.get_best_iteration()
            return (int(raw_best) + 1) if raw_best is not None else 0

        models = _fit_gbdt_columns(
            CatBoostRegressor,
            {
                "iterations": 400, "learning_rate": 0.04, "depth": 5,
                "l2_leaf_reg": 5.0, "random_seed": seed, "verbose": 0, "thread_count": 1,
            },
            seed_key="random_seed",
            iter_key="iterations",
            probe_fit=_cb_probe,
        )
        return {
            "kind": "catboost",
            "models": models,
            "was_1d": was_1d,
            **({"kept_cols": kept_cols_per_target} if kept_cols_per_target is not None else {}),
            **({"monotone_constraints": mono_vecs_per_target} if mono_vecs_per_target is not None else {}),
            **({"metrics": {"action_monotonicity_applied": 1.0}} if has_signed_mono else {}),
            "backend": "catboost",
        }

    if model_id in ("tabm", "realmlp"):
        pytabkit_err: str | None = None
        try:
            policy_chk = _resolve_tabm_policy_spec(x.shape[1], clean_cfg)
            has_structural_policy = bool(
                policy_chk["input_mask"] is not None
                or policy_chk["target_onehot_indices"] is not None
                or policy_chk.get("single_monotone_signs") is not None
            )
            if has_signed_mono or has_structural_policy:
                raise RuntimeError(
                    "signed action_monotonicity or per-target action policy requires native PyTorch backend"
                )
            import pytabkit  # type: ignore[import-not-found]

            cls_name = "TabM_D_Regressor" if model_id == "tabm" else "RealMLP_TD_Regressor"
            reg_cls = getattr(pytabkit, cls_name)
            x_clean, impute_med = _impute_finite_matrix(x)
            x32 = x_clean.astype(np.float32)
            req_dev = str(clean_cfg.get("device") or device).strip().lower()
            dev_candidates = ["cpu"] if req_dev == "mps" else ([req_dev, "cpu"] if req_dev != "cpu" else ["cpu"])
            models = []
            used_dev = dev_candidates[0]
            active_ptk_cols = [
                col
                for col in range(y.shape[1])
                if kept_cols_per_target is None or bool(kept_cols_per_target[col])
            ]
            ptk_total_budget = _resolve_max_seconds(clean_cfg) if len(active_ptk_cols) > 1 else None
            ptk_loop_start = time.monotonic()
            ptk_done = 0
            for col in range(y.shape[1]):
                kcols = kept_cols_per_target[col] if kept_cols_per_target is not None else None
                if kcols is not None and not kcols:
                    models.append(_ConstantTabularPredictor(float(np.mean(y[:, col]))))
                    continue
                col_cfg = (
                    _config_with_shared_budget(
                        clean_cfg, ptk_total_budget, ptk_loop_start, len(active_ptk_cols) - ptk_done
                    )
                    if ptk_total_budget is not None
                    else clean_cfg
                )
                ptk_done += 1
                x32_col = x32[:, kcols] if kcols is not None else x32
                y32_col = y[:, col].astype(np.float32)
                reg = None
                last_exc: Exception | None = None
                for cand_dev in dev_candidates:
                    kw = _prepare_pytabkit_kwargs(
                        model_id, reg_cls, col_cfg, device=cand_dev, seed=seed + col
                    )
                    try:
                        cand_reg = reg_cls(**kw)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            cand_reg.fit(x32_col, y32_col)
                        reg = cand_reg
                        used_dev = cand_dev
                        break
                    except Exception as exc:
                        last_exc = exc
                        _clear_accelerator_cache()
                        continue
                if reg is None:
                    if last_exc is not None:
                        raise last_exc
                    raise RuntimeError(f"pytabkit {cls_name} failed on {dev_candidates}")
                models.append(reg)
            return {
                "kind": "sk_multi", "models": models, "was_1d": was_1d,
                "impute_med": impute_med,
                **({"kept_cols": kept_cols_per_target} if kept_cols_per_target is not None else {}),
                "dtype": "float32", "backend": f"pytabkit_{model_id}:{used_dev}",
            }
        except Exception as exc:
            pytabkit_err = f"{type(exc).__name__}: {exc}"[:300]
            fb_defaults = _TABM_STANDALONE_DEFAULTS if model_id == "tabm" else _REALMLP_STANDALONE_DEFAULTS
            fb_cfg = {**fb_defaults, **clean_cfg}
            if kept_cols_per_target is not None and any(len(kc) != x.shape[1] for kc in kept_cols_per_target):
                models_pt: list[Any] = []
                active_fb_cols = [col for col in range(y.shape[1]) if kept_cols_per_target[col]]
                fb_total_budget = _resolve_max_seconds(fb_cfg) if len(active_fb_cols) > 1 else None
                fb_loop_start = time.monotonic()
                fb_done = 0
                for col in range(y.shape[1]):
                    kcols = kept_cols_per_target[col]
                    if not kcols:
                        models_pt.append(_ConstantTabularPredictor(float(np.mean(y[:, col]))))
                        continue
                    sub_cfg = (
                        _config_with_shared_budget(
                            fb_cfg, fb_total_budget, fb_loop_start, len(active_fb_cols) - fb_done
                        )
                        if fb_total_budget is not None
                        else dict(fb_cfg)
                    )
                    sub_cfg = _remap_tabm_policy_config_for_kept_cols(sub_cfg, kcols, x.shape[1])
                    if mono_vecs_per_target is not None and any(v != 0 for v in mono_vecs_per_target[col]):
                        sub_cfg = {**sub_cfg, "monotone_signs": list(mono_vecs_per_target[col])}
                        sub_cfg.pop("per_target_monotone_signs", None)
                    fb_done += 1
                    sub_entry = _fit_pytorch_tabm(
                        x[:, kcols],
                        y[:, col],
                        device=device,
                        seed=seed + col,
                        config=sub_cfg,
                        **({"series_slices": eff_series_slices} if eff_series_slices else {}),
                    )
                    models_pt.append(sub_entry)
                eff_pt_dev = next(
                    (str(m["device"]) for m in models_pt if isinstance(m, Mapping) and m.get("device")),
                    device,
                )
                return {
                    "kind": "pytorch_tabm_multi",
                    "models": models_pt,
                    "was_1d": was_1d,
                    "kept_cols": kept_cols_per_target,
                    "device": eff_pt_dev,
                    "backend": f"pytorch_{model_id}:{eff_pt_dev}",
                    "metrics": {
                        "pytabkit_fallback_reason": pytabkit_err,
                        **({"action_monotonicity_applied": 1.0} if has_signed_mono else {}),
                    },
                }
            if has_signed_mono and mono_vecs_per_target is not None:
                fb_cfg = {**fb_cfg, "monotone_signs": np.asarray(mono_vecs_per_target, dtype=np.int64).T.tolist()}
            entry = _fit_pytorch_tabm(
                x,
                y[:, 0] if was_1d else y,
                device=device,
                seed=seed,
                config=fb_cfg,
                **({"series_slices": eff_series_slices} if eff_series_slices else {}),
            )
            eff_pt_dev = str(entry.get("device") or device)
            entry["backend"] = f"pytorch_{model_id}:{eff_pt_dev}"
            entry.setdefault("metrics", {})["pytabkit_fallback_reason"] = pytabkit_err
            return entry

    raise ValueError(f"unsupported tabular model_id {model_id!r}")


def _predict_tabular_entry(entry: Mapping[str, Any], x_test: np.ndarray) -> np.ndarray:
    x = np.asarray(x_test, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    kind = entry["kind"]
    if kind == "builtin_ridge_mlp":
        return entry["model"].predict(x)
    if kind in ("sk_multi", "lightgbm", "xgboost", "catboost"):
        x_base = _impute_finite_matrix(x, entry["impute_med"])[0] if entry.get("impute_med") is not None else x
        x_in = x_base.astype(np.float32) if entry.get("dtype") == "float32" else x_base
        kept_cols = entry.get("kept_cols")
        preds: list[np.ndarray] = []
        for idx, m in enumerate(entry["models"]):
            if kept_cols is not None and idx < len(kept_cols):
                kcols = kept_cols[idx]
                x_slice = x_in[:, kcols] if kcols else x_in[:, :0]
            else:
                x_slice = x_in
            preds.append(np.asarray(m.predict(x_slice), dtype=np.float64).reshape(-1))
        mat = np.column_stack(preds)
        return mat[:, 0] if entry.get("was_1d") else mat
    if kind == "pytorch_tabm_multi":
        kept_cols = entry.get("kept_cols")
        preds_pt: list[np.ndarray] = []
        for idx, sub in enumerate(entry["models"]):
            kcols = kept_cols[idx] if (kept_cols is not None and idx < len(kept_cols)) else None
            x_slice = x[:, kcols] if (kcols is not None and kcols) else (x[:, :0] if kcols is not None else x)
            if isinstance(sub, _ConstantTabularPredictor):
                preds_pt.append(sub.predict(x_slice).reshape(-1))
            else:
                preds_pt.append(np.asarray(_predict_tabular_entry(sub, x_slice), dtype=np.float64).reshape(-1))
        mat = np.column_stack(preds_pt)
        return mat[:, 0] if entry.get("was_1d") else mat
    if kind == "pytorch_tabm":
        import torch  # type: ignore[import-not-found]

        n_rows = int(x.shape[0])
        if n_rows == 0:
            n_out = int(np.asarray(entry["y_mean"]).size)
            return np.zeros((0,), dtype=np.float64) if entry.get("was_1d") else np.zeros((0, n_out), dtype=np.float64)
        z = _apply_tabular_scaler(x, entry["med"], entry["mean"], entry["std"]).astype(np.float32)
        dev = torch.device(entry["device"])
        net = entry["net"]
        net.eval()
        chunk_bs = 2048
        with torch.no_grad():
            if n_rows <= chunk_bs:
                out = net(torch.tensor(z, dtype=torch.float32, device=dev)).mean(dim=1).cpu().numpy()
            else:
                chunks = [
                    net(torch.tensor(z[s : s + chunk_bs], dtype=torch.float32, device=dev)).mean(dim=1).cpu().numpy()
                    for s in range(0, n_rows, chunk_bs)
                ]
                out = np.concatenate(chunks, axis=0)
        pred = out.astype(np.float64) * entry["y_std"][None, :] + entry["y_mean"][None, :]
        return pred[:, 0] if entry.get("was_1d") else pred
    raise ValueError(f"unknown tabular handle kind {kind!r}")


def _build_torch_sequence_net(
    arch: str,
    seq_len: int,
    n_targets: int,
    n_exog: int,
    n_horizons: int,
    cfg: Mapping[str, Any],
    *,
    horizons: Sequence[int] | None = None,
    train_target_std: Sequence[float] | np.ndarray | None = None,
) -> Any:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    d_model = int(cfg.get("d_model", 48))
    nhead = int(cfg.get("nhead", 4))
    num_layers = int(cfg.get("num_layers", 2))
    dropout = float(cfg.get("dropout", 0.1))
    if d_model <= 0 or nhead <= 0:
        raise ValueError(f"d_model ({d_model}) and nhead ({nhead}) must be positive integers")
    if arch in ("patchtst_revin", "itransformer_revin", "timexer_revin") and d_model % nhead != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}) for {arch!r}")

    residual_mode = bool(cfg.get("predict_residuals", False))
    raw_tstd = train_target_std if train_target_std is not None else cfg.get("train_target_std")
    use_local_scale_floor = bool(
        cfg.get("local_scale_floor", False) or cfg.get("per_series_standardized", False)
    )

    def _safe_abs(t: Any) -> Any:
        if hasattr(t, "abs"):
            return t.abs()
        return torch.sqrt(t * t + 1e-12)

    def _safe_clamp_min(t: Any, lo: float) -> Any:
        if hasattr(t, "clamp_min"):
            return t.clamp_min(lo)
        return torch.clamp(t, min=lo)

    class RevIN(nn.Module):
        def __init__(self, c: int, eps: float = 1e-5, target_std: Any = None) -> None:
            super().__init__()
            self.eps = eps
            self.residual_mode = residual_mode
            self.local_scale_floor = use_local_scale_floor
            self.weight = nn.Parameter(torch.ones(1, 1, c))
            self.bias = nn.Parameter(torch.zeros(1, 1, c))
            if target_std is not None:
                arr_std = np.asarray(target_std, dtype=np.float32).reshape(-1)
                if arr_std.size == c and np.all(np.isfinite(arr_std)):
                    buf = torch.tensor(arr_std, dtype=torch.float32).reshape(1, 1, c).clamp_min(1e-8)
                else:
                    buf = torch.ones(1, 1, c, dtype=torch.float32)
            else:
                buf = torch.ones(1, 1, c, dtype=torch.float32)
            self.register_buffer("train_target_std", buf)

        def normalize(self, x: Any) -> tuple[Any, Any, Any]:
            x0 = x[:, :1, :]
            xd = x - x0
            d_mean = xd.mean(dim=1, keepdim=True)
            mean = x0 + d_mean
            xc = xd - d_mean
            if self.local_scale_floor:
                # Zero-history safe & purely window-local epsilon: never poisoned by another series's units.
                eps_s = self.eps * _safe_clamp_min(_safe_abs(mean), 1e-6)
            else:
                eps_s = self.eps * self.train_target_std.clamp_min(1e-8)
            std = torch.sqrt((xc * xc).mean(dim=1, keepdim=True) + eps_s * eps_s)
            return (xc / std) * self.weight + self.bias, mean, std

        def denormalize(self, y: Any, mean: Any, std: Any) -> Any:
            if hasattr(torch, "where") and hasattr(self.weight, "clamp_max"):
                safe_w = torch.where(
                    self.weight >= 0,
                    self.weight.clamp_min(self.eps),
                    self.weight.clamp_max(-self.eps),
                )
            else:
                w_np = np.asarray(self.weight.detach().cpu().numpy(), dtype=np.float32)
                safe_np = np.where(w_np >= 0.0, np.maximum(w_np, self.eps), np.minimum(w_np, -self.eps))
                safe_w = torch.tensor(safe_np, dtype=torch.float32)
            if self.residual_mode:
                if self.local_scale_floor:
                    # Window-local floor: proportional to window mean when non-zero, 1e-6 on identically zero windows.
                    res_scale = torch.maximum(std, _safe_clamp_min(1e-3 * _safe_abs(mean), 1e-6))
                else:
                    res_scale = torch.maximum(std, 0.1 * self.train_target_std.clamp_min(1e-8))
                return (y / safe_w) * res_scale
            return ((y - self.bias) / safe_w) * std + mean

    if arch == "dlinear_revin":
        max_odd = max(1, (seq_len // 2) * 2 + 1)
        kernel = min(int(cfg.get("kernel_size", 15)), max_odd)
        if kernel % 2 == 0:
            kernel = max(1, kernel - 1)

        class DLinearNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.revin = RevIN(n_targets, target_std=raw_tstd)
                self.kernel = kernel
                self.n_exog = n_exog
                self.avg = nn.AvgPool1d(kernel_size=kernel, stride=1, padding=0)
                self.trend = nn.ModuleList([nn.Linear(seq_len, n_horizons) for _ in range(n_targets)])
                self.seas = nn.ModuleList([nn.Linear(seq_len, n_horizons) for _ in range(n_targets)])
                if n_exog > 0:
                    self.exog_proj = nn.Linear(n_exog * 2, n_horizons * n_targets)
                    self.exog_scale = nn.Parameter(torch.full((1, 1, n_targets), 0.1))

            def forward(self, y_h: Any, ex_h: Any = None) -> Any:
                yn, mean, std = self.revin.normalize(y_h)
                pad = (self.kernel - 1) // 2
                padded = torch.cat([yn[:, :1, :].repeat(1, pad, 1), yn, yn[:, -1:, :].repeat(1, pad, 1)], dim=1)
                tr = self.avg(padded.transpose(1, 2)).transpose(1, 2)
                se = yn - tr
                out = torch.stack(
                    [self.trend[c](tr[:, :, c]) + self.seas[c](se[:, :, c]) for c in range(n_targets)], dim=-1
                )
                if self.n_exog > 0 and ex_h is not None and ex_h.shape[2] > 0:
                    ex_feat = torch.cat([ex_h[:, -1, :], ex_h.mean(dim=1)], dim=-1)
                    ex_delta = self.exog_proj(ex_feat).reshape(y_h.shape[0], n_horizons, n_targets)
                    out = out + ex_delta * self.exog_scale
                return self.revin.denormalize(out, mean, std)

        return DLinearNet()

    if arch == "patchtst_revin":
        patch_len = max(2, min(int(cfg.get("patch_len", 8)), seq_len))
        stride = max(1, min(int(cfg.get("stride", max(1, patch_len // 2))), patch_len))
        n_patches = (seq_len - patch_len) // stride + 1

        class PatchTSTNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.revin = RevIN(n_targets, target_std=raw_tstd)
                self.n_exog = n_exog
                self.patch_len = patch_len
                self.stride = stride
                self.proj = nn.Linear(patch_len, d_model)
                self.pos = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
                layer = nn.TransformerEncoderLayer(
                    d_model, nhead, d_model * 2, dropout, activation="gelu", batch_first=True, norm_first=True
                )
                self.enc = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
                self.norm = nn.LayerNorm(d_model)
                self.head = nn.Linear(n_patches * d_model, n_horizons)
                if n_exog > 0:
                    self.exog_proj = nn.Sequential(
                        nn.Linear(n_exog * 2, d_model),
                        nn.GELU(),
                        nn.Linear(d_model, n_horizons * n_targets),
                    )
                    self.exog_scale = nn.Parameter(torch.full((1, 1, n_targets), 0.1))

            def forward(self, y_h: Any, ex_h: Any = None) -> Any:
                b, _l, c = y_h.shape
                yn, mean, std = self.revin.normalize(y_h)
                patches = yn.transpose(1, 2).reshape(b * c, -1).unfold(1, self.patch_len, self.stride)
                h = self.norm(self.enc(self.proj(patches) + self.pos))
                pred = self.head(h.reshape(b * c, -1)).reshape(b, c, -1).transpose(1, 2)
                if self.n_exog > 0 and ex_h is not None and ex_h.shape[2] > 0:
                    ex_feat = torch.cat([ex_h[:, -1, :], ex_h.mean(dim=1)], dim=-1)
                    ex_delta = self.exog_proj(ex_feat).reshape(b, n_horizons, n_targets)
                    pred = pred + ex_delta * self.exog_scale
                return self.revin.denormalize(pred, mean, std)

        return PatchTSTNet()

    if arch == "itransformer_revin":
        class InvertedVarNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.revin = RevIN(n_targets, target_std=raw_tstd)
                self.n_targets = n_targets
                self.n_exog = n_exog
                self.embed = nn.Linear(seq_len, d_model)
                self.var_pos = nn.Parameter(torch.randn(1, n_targets + n_exog, d_model) * 0.02)
                if n_exog > 0:
                    # Learnable exogenous token scaling gate (initialized small, matching DLinearNet.exog_scale)
                    # so 2-layer variate self-attention starts endogenous-anchored and preserves control direction.
                    self.exog_scale = nn.Parameter(torch.full((1, 1, 1), 0.1))
                layer = nn.TransformerEncoderLayer(
                    d_model, nhead, d_model * 2, dropout, activation="gelu", batch_first=True, norm_first=True
                )
                self.enc = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
                self.norm = nn.LayerNorm(d_model)
                self.head = nn.Linear(d_model, n_horizons)

            def forward(self, y_h: Any, ex_h: Any = None) -> Any:
                yn, mean, std = self.revin.normalize(y_h)
                if self.n_exog > 0 and ex_h is not None and ex_h.shape[2] > 0:
                    endo_tok = self.embed(yn.transpose(1, 2)) + self.var_pos[:, : self.n_targets, :]
                    ex_tok = (
                        self.embed(ex_h.transpose(1, 2)) * self.exog_scale
                        + self.var_pos[:, self.n_targets : self.n_targets + ex_h.shape[2], :]
                    )
                    tok = torch.cat([endo_tok, ex_tok], dim=1)
                else:
                    tok = self.embed(yn.transpose(1, 2)) + self.var_pos[:, : self.n_targets, :]
                h = self.norm(self.enc(tok))
                pred = self.head(h[:, : self.n_targets, :]).transpose(1, 2)
                return self.revin.denormalize(pred, mean, std)

        return InvertedVarNet()

    if arch == "timexer_revin":
        patch_len = max(2, min(int(cfg.get("patch_len", 8)), seq_len))
        stride = max(1, min(int(cfg.get("stride", max(1, patch_len // 2))), patch_len))
        n_patches = (seq_len - patch_len) // stride + 1

        class TimeXerNet(nn.Module):
            """TimeXer: endogenous patch tokens + [CLS] token cross-attending to exogenous variate tokens."""

            def __init__(self) -> None:
                super().__init__()
                self.revin = RevIN(n_targets, target_std=raw_tstd)
                self.n_targets = n_targets
                self.n_exog = n_exog
                self.patch_len = patch_len
                self.stride = stride
                self.n_patches = n_patches
                self.patch_proj = nn.Linear(patch_len, d_model)
                self.cls_tok = nn.Parameter(torch.randn(1, n_targets, 1, d_model) * 0.02)
                self.patch_pos = nn.Parameter(torch.randn(1, n_patches + 1, d_model) * 0.02)
                enc_layer = nn.TransformerEncoderLayer(
                    d_model, nhead, d_model * 2, dropout, activation="gelu", batch_first=True, norm_first=True
                )
                self.endo_enc = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
                if n_exog > 0:
                    self.exog_embed = nn.Linear(seq_len, d_model)
                    self.exog_pos = nn.Parameter(torch.randn(1, n_exog, d_model) * 0.02)
                    self.cross_norm_q = nn.LayerNorm(d_model)
                    self.cross_norm_kv = nn.LayerNorm(d_model)
                    self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
                    self.cross_ffn = nn.Sequential(
                        nn.LayerNorm(d_model),
                        nn.Linear(d_model, d_model * 2),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(d_model * 2, d_model),
                    )
                self.out_norm = nn.LayerNorm(d_model)
                self.head = nn.Linear((n_patches + 1) * d_model, n_horizons)

            def forward(self, y_h: Any, ex_h: Any = None) -> Any:
                b, _l, c = y_h.shape
                yn, mean, std = self.revin.normalize(y_h)
                patches = yn.transpose(1, 2).reshape(b * c, -1).unfold(1, self.patch_len, self.stride)
                p_tok = self.patch_proj(patches)
                cls = self.cls_tok.expand(b, -1, -1, -1).reshape(b * c, 1, d_model)
                seq_tok = torch.cat([p_tok, cls], dim=1) + self.patch_pos
                h_endo = self.endo_enc(seq_tok)  # (b*c, n_patches + 1, d_model)
                if self.n_exog > 0 and ex_h is not None and ex_h.shape[2] > 0:
                    ex_tok = self.exog_embed(ex_h.transpose(1, 2)) + self.exog_pos  # (b, n_exog, d_model)
                    cls_q = h_endo[:, -1, :].reshape(b, c, d_model)
                    attn_out, _ = self.cross_attn(
                        self.cross_norm_q(cls_q), self.cross_norm_kv(ex_tok), self.cross_norm_kv(ex_tok),
                        need_weights=False,
                    )
                    cls_fused = cls_q + attn_out
                    cls_fused = cls_fused + self.cross_ffn(cls_fused)
                    h_endo = torch.cat(
                        [h_endo[:, :-1, :], cls_fused.reshape(b * c, 1, d_model)], dim=1
                    )
                h_endo = self.out_norm(h_endo)
                pred = self.head(h_endo.reshape(b * c, -1)).reshape(b, c, -1).transpose(1, 2)
                return self.revin.denormalize(pred, mean, std)

        return TimeXerNet()

    if arch == "mirnn_masked":
        hid = int(cfg.get("hidden_dim", 32))

        class MaskedRNNNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.revin = RevIN(n_targets, target_std=raw_tstd)
                self.gru = nn.GRU(n_targets + n_exog, hid, num_layers=1, batch_first=True)
                self.head = nn.Sequential(nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, n_horizons * n_targets))

            def forward(self, y_h: Any, ex_h: Any = None) -> Any:
                yn, mean, std = self.revin.normalize(y_h)
                cat = torch.cat([yn, ex_h], dim=2) if (ex_h is not None and ex_h.shape[2] > 0) else yn
                out, _ = self.gru(cat)
                pred = self.head(out[:, -1, :]).reshape(y_h.shape[0], n_horizons, n_targets)
                return self.revin.denormalize(pred, mean, std)

        return MaskedRNNNet()

    if arch == "nsm_ude_pulse":
        hid = int(cfg.get("hidden_dim", 32))
        h_vals = [int(h) for h in (horizons or list(range(1, n_horizons + 1)))]
        if len(h_vals) != n_horizons:
            h_vals = list(range(1, n_horizons + 1))
        unique_sorted_h = sorted(set(h_vals))
        max_h_f = float(max(1, max(unique_sorted_h)))
        h_to_sorted_idx = {hv: idx for idx, hv in enumerate(unique_sorted_h)}
        gather_indices = [h_to_sorted_idx[hv] for hv in h_vals]
        # Compute normalized cumulative time deltas between consecutive sorted unique horizons.
        h_deltas: list[float] = []
        prev_t = 0.0
        for hv in unique_sorted_h:
            cur_t = float(hv) / max_h_f
            h_deltas.append(max(1e-3, cur_t - prev_t))
            prev_t = cur_t

        class ContinuousUDENet(nn.Module):
            """Sequence-encoded neural UDE integrating along actual normalized horizon intervals via sub-stepped RK2."""

            def __init__(self) -> None:
                super().__init__()
                self.revin = RevIN(n_targets, target_std=raw_tstd)
                self.seq_enc = nn.GRU(n_targets + n_exog, hid, num_layers=1, batch_first=True)
                self.drift = nn.Sequential(nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, hid))
                self.dec = nn.Linear(hid, n_targets)
                self.h_deltas = tuple(h_deltas)
                self.gather_indices = tuple(gather_indices)

            def forward(self, y_h: Any, ex_h: Any = None) -> Any:
                yn, mean, std = self.revin.normalize(y_h)
                cat = torch.cat([yn, ex_h], dim=2) if (ex_h is not None and ex_h.shape[2] > 0) else yn
                enc_out, _ = self.seq_enc(cat)
                z = torch.tanh(enc_out[:, -1, :])
                steps_out = []
                for delta_t in self.h_deltas:
                    n_sub = max(1, min(4, math.ceil(delta_t / 0.25)))
                    dt = delta_t / float(n_sub)
                    for _ in range(n_sub):
                        k1 = self.drift(z)
                        k2 = self.drift(z + 0.5 * dt * k1)
                        z = z + dt * k2
                    steps_out.append(self.dec(z))
                pred = torch.stack([steps_out[idx] for idx in self.gather_indices], dim=1)
                return self.revin.denormalize(pred, mean, std)

        return ContinuousUDENet()

    raise ValueError(f"unsupported sequence architecture {arch!r}")


def _wrap_torch_future_net(
    base_net: Any,
    n_targets: int,
    n_fut: int,
    cfg: Mapping[str, Any],
    *,
    train_target_std: Sequence[float] | np.ndarray | None = None,
) -> Any:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    hid = max(16, int(cfg.get("future_hidden_dim", 32)))
    raw_tstd = train_target_std if train_target_std is not None else cfg.get("train_target_std")
    use_local_scale_floor = bool(
        cfg.get("local_scale_floor", False) or cfg.get("per_series_standardized", False)
    )
    n_exog_ctx = int(cfg.get("n_exog_ctx", 0) or 0)
    use_ctx_mod = bool(cfg.get("context_conditioned_control", False)) and n_exog_ctx > 0
    mono_parsed = _parse_action_monotonicity(cfg.get("action_monotonicity"), n_fut, n_targets)
    blinded_indices = sorted(
        {int(i) for i in (cfg.get("blinded_future_indices") or ()) if 0 <= int(i) < n_fut}
    )

    class _FutureConditionedSeqNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = base_net
            self.local_scale_floor = use_local_scale_floor
            self.use_ctx_mod = use_ctx_mod
            self.fut_head = nn.Sequential(
                nn.Linear(n_fut * 2, hid),
                nn.SiLU(),
                nn.Linear(hid, n_targets),
            )
            self.fut_scale = nn.Parameter(torch.full((1, 1, n_targets), 0.1))
            # Direct linear future-control skip path (trained with dedicated L2 decay) for crisp
            # step-response counterfactual sensitivity across known-future covariates.
            self.fut_linear = nn.Linear(n_fut * 2, n_targets, bias=False)
            if use_ctx_mod:
                # Positive context-conditioned gain modulation so shared control weights adapt cleanly
                # across heterogeneous target contexts without ever flipping monotonicity signs.
                self.ctrl_ctx_gate = nn.Sequential(
                    nn.Linear(n_exog_ctx * 2, max(8, hid // 2)),
                    nn.SiLU(),
                    nn.Linear(max(8, hid // 2), n_targets),
                )
                nn.init.zeros_(self.ctrl_ctx_gate[-1].weight)
                nn.init.zeros_(self.ctrl_ctx_gate[-1].bias)
            self.control_head_active: bool = bool(cfg.get("control_head_active", True))

            self._has_blinded_fut = bool(blinded_indices)
            blind_mask = np.ones((1, 1, n_fut), dtype=np.float32)
            for bidx in blinded_indices:
                blind_mask[0, 0, bidx] = 0.0
            self.register_buffer("_fut_blind_mask", torch.tensor(blind_mask, dtype=torch.float32), persistent=False)

            if mono_parsed is not None:
                sign_np, cons_np = mono_parsed
                sign_np = sign_np.copy()
                cons_np = cons_np.copy()
                for bidx in blinded_indices:
                    sign_np[bidx, :] = 0.0
                    cons_np[bidx, :] = True
                # Tile (n_fut, n_targets)^T -> (n_targets, 2 * n_fut) matching [fut_w, fut_mean]
                sign_2 = np.concatenate([sign_np.T, sign_np.T], axis=1).astype(np.float32)
                cons_2 = np.concatenate([cons_np.T, cons_np.T], axis=1)
                col_any_cons = np.any(cons_np, axis=1)
                head_col_mask = np.where(col_any_cons, 0.0, 1.0).astype(np.float32)
                head_mask_2 = np.concatenate([head_col_mask, head_col_mask], axis=0).reshape(1, 1, 2 * n_fut)
                self._has_monotonicity = True
                self._all_fut_constrained = bool(np.all(col_any_cons))
                self.register_buffer("_mono_sign", torch.tensor(sign_2, dtype=torch.float32), persistent=False)
                self.register_buffer("_mono_constrained", torch.tensor(cons_2, dtype=torch.bool), persistent=False)
                self.register_buffer(
                    "_mono_zero", torch.tensor(cons_2 & (sign_2 == 0.0), dtype=torch.bool), persistent=False
                )
                self.register_buffer(
                    "_fut_head_col_mask", torch.tensor(head_mask_2, dtype=torch.float32), persistent=False
                )
                with torch.no_grad():
                    # Initialize signed (+/-1) entries to -2.0 (softplus(-2.0) ~= 0.127) and 0 elsewhere.
                    init_w = np.where(sign_2 != 0.0, -2.0, 0.0).astype(np.float32)
                    self.fut_linear.weight.copy_(torch.tensor(init_w, dtype=self.fut_linear.weight.dtype))
            else:
                self._has_monotonicity = False
                self._all_fut_constrained = False
                nn.init.zeros_(self.fut_linear.weight)

            if raw_tstd is not None:
                arr_std = np.asarray(raw_tstd, dtype=np.float32).reshape(-1)
                if arr_std.size == n_targets and np.all(np.isfinite(arr_std)):
                    buf = torch.tensor(arr_std, dtype=torch.float32).reshape(1, 1, n_targets).clamp_min(1e-8)
                else:
                    buf = torch.ones(1, 1, n_targets, dtype=torch.float32)
            else:
                buf = torch.ones(1, 1, n_targets, dtype=torch.float32)
            self.register_buffer("_fallback_train_target_std", buf, persistent=False)

        def _target_std(self, ref: Any) -> Any:
            revin = getattr(self.base, "revin", None)
            tstd = getattr(revin, "train_target_std", None) if revin is not None else None
            if tstd is not None:
                return tstd.to(device=ref.device, dtype=ref.dtype).clamp_min(1e-8)
            return self._fallback_train_target_std.to(device=ref.device, dtype=ref.dtype).clamp_min(1e-8)

        def effective_fut_linear_weight(self) -> Any:
            raw_w = self.fut_linear.weight
            if not self._has_monotonicity:
                return raw_w
            pos_w = torch.nn.functional.softplus(raw_w)
            signed_w = torch.where(
                self._mono_constrained.to(device=raw_w.device),
                self._mono_sign.to(device=raw_w.device, dtype=raw_w.dtype) * pos_w,
                raw_w,
            )
            return torch.where(
                self._mono_zero.to(device=raw_w.device),
                torch.zeros_like(raw_w),
                signed_w,
            )

        def future_delta(self, y_h: Any, fut_w: Any, ex_h: Any = None) -> Any:
            if fut_w is None or fut_w.shape[-1] == 0 or not self.control_head_active:
                return None
            eff_fut = (
                fut_w * self._fut_blind_mask.to(device=fut_w.device, dtype=fut_w.dtype)
                if self._has_blinded_fut
                else fut_w
            )
            fut_mean = eff_fut.mean(dim=1, keepdim=True).expand_as(eff_fut)
            fut_in = torch.cat([eff_fut, fut_mean], dim=-1)
            y0 = y_h[:, :1, :]
            yd = y_h - y0
            d_mean = yd.mean(dim=1, keepdim=True)
            y_mean = y0 + d_mean
            yc = yd - d_mean
            if self.local_scale_floor:
                abs_m = y_mean.abs() if hasattr(y_mean, "abs") else torch.sqrt(y_mean * y_mean + 1e-12)
                abs_m_eps = abs_m.clamp_min(1e-6) if hasattr(abs_m, "clamp_min") else torch.clamp(abs_m, min=1e-6)
                eps_s = 1e-5 * abs_m_eps
                y_std = torch.sqrt((yc * yc).mean(dim=1, keepdim=True) + eps_s * eps_s)
                local_floor = (
                    (1e-3 * abs_m).clamp_min(1e-6)
                    if hasattr(abs_m, "clamp_min")
                    else torch.clamp(1e-3 * abs_m, min=1e-6)
                )
                y_scale = torch.maximum(y_std, local_floor)
            else:
                train_std = self._target_std(y_h)
                eps_s = 1e-5 * train_std
                y_std = torch.sqrt((yc * yc).mean(dim=1, keepdim=True) + eps_s * eps_s)
                y_scale = torch.maximum(y_std, 0.1 * train_std)
            ctx_gain: Any = 1.0
            if self.use_ctx_mod and ex_h is not None and ex_h.shape[2] == n_exog_ctx:
                ctx_feat = torch.cat([ex_h[:, -1, :], ex_h.mean(dim=1)], dim=-1)
                raw_gate = self.ctrl_ctx_gate(ctx_feat).unsqueeze(1)
                # Strictly positive gain (starts at 1.0 when gate weights are 0): preserves signs.
                ctx_gain = (torch.nn.functional.softplus(raw_gate + 0.54132485) / 1.0).clamp(0.1, 4.0)
            if self._has_monotonicity:
                eff_w = self.effective_fut_linear_weight()
                lin_out = torch.nn.functional.linear(fut_in, eff_w) * y_scale * ctx_gain
                if self._all_fut_constrained:
                    return lin_out
                head_in = fut_in * self._fut_head_col_mask.to(device=fut_in.device, dtype=fut_in.dtype)
                return self.fut_head(head_in) * self.fut_scale * y_std * ctx_gain + lin_out
            return (
                self.fut_head(fut_in) * self.fut_scale * y_std
                + self.fut_linear(fut_in) * y_scale
            ) * ctx_gain

        def forward(self, y_h: Any, ex_h: Any = None, fut_w: Any = None) -> Any:
            base_out = self.base(y_h, ex_h)
            delta = self.future_delta(y_h, fut_w, ex_h=ex_h)
            return base_out if delta is None else (base_out + delta)

    return _FutureConditionedSeqNet()


def _action_future_col_indices(
    future_columns: Sequence[str] | None,
    n_fut: int,
    *,
    future_specs: Sequence[Mapping[str, Any]] | None = None,
    explicit_indices: Sequence[int] | None = None,
) -> list[int]:
    if n_fut <= 0:
        return []
    if explicit_indices:
        valid = sorted({int(i) for i in explicit_indices if 0 <= int(i) < n_fut})
        if valid:
            return valid
    cols = [str(c) for c in (future_columns or ())][:n_fut]
    if future_specs:
        action_names = {
            str(item.get("name") or "")
            for item in future_specs
            if isinstance(item, Mapping) and _canonical_role(item.get("role")) == "action"
        }
        if action_names:
            if cols:
                by_spec = [idx for idx, col in enumerate(cols) if col in action_names]
                if by_spec:
                    return by_spec
            else:
                by_pos = [
                    idx
                    for idx, item in enumerate(list(future_specs)[:n_fut])
                    if isinstance(item, Mapping) and str(item.get("name") or "") in action_names
                ]
                if by_pos:
                    return by_pos
        return []
    if not cols:
        return []
    return [idx for idx, col in enumerate(cols) if _canonical_role(col) == "action"]


def _select_use_seasonal_mask(
    histories: Sequence[np.ndarray],
    n_targets: int,
    horizons: Sequence[int],
    season_steps: int,
    *,
    targets: Sequence[str] | None = None,
    explicit_baselines: Mapping[str, str] | None = None,
    hist_runs: Sequence[Sequence[tuple[int, int]]] | None = None,
) -> np.ndarray:
    """Determine per-(horizon, target) whether judge baseline is causal seasonal y(t+h-S) vs persistence y(t)."""

    use_seas = np.zeros((len(horizons), n_targets), dtype=bool)
    if season_steps <= 1:
        return use_seas
    if explicit_baselines and targets and len(targets) == n_targets:
        matched_any = False
        for hi, h in enumerate(horizons):
            for ci, tname in enumerate(targets):
                kind = explicit_baselines.get(f"{tname}@{int(h)}")
                if kind is not None:
                    matched_any = True
                    use_seas[hi, ci] = (str(kind).strip().lower() == "seasonal" and int(h) < season_steps)
        if matched_any:
            return use_seas
    # Data-driven selection mirroring ecogym.protocol.baselines.select_baselines on visible segments
    for hi, h in enumerate(horizons):
        lag = season_steps - int(h)
        if lag <= 0:
            continue
        for ci in range(n_targets):
            p_sq: list[float] = []
            s_sq: list[float] = []
            for h_idx, hist in enumerate(histories):
                runs = (
                    hist_runs[h_idx]
                    if (hist_runs is not None and h_idx < len(hist_runs))
                    else [(0, hist.shape[0] - 1)]
                )
                for r_start, r_end in runs:
                    seg = hist[r_start : r_end + 1]
                    if seg.shape[0] <= lag + int(h):
                        continue
                    y = seg[:, ci]
                    obs = y[lag + int(h) :]
                    pers = y[lag : seg.shape[0] - int(h)]
                    seas = y[: seg.shape[0] - lag - int(h)]
                    ok = np.isfinite(obs) & np.isfinite(pers) & np.isfinite(seas)
                    if np.any(ok):
                        p_sq.append(float(np.sum((pers[ok] - obs[ok]) ** 2)))
                        s_sq.append(float(np.sum((seas[ok] - obs[ok]) ** 2)))
            if p_sq and sum(s_sq) + 1e-12 < sum(p_sq):
                use_seas[hi, ci] = True
    return use_seas


def _compute_origin_baseline(
    seg_y: np.ndarray,
    pos: int,
    horizons: Sequence[int],
    season_steps: int,
    use_seasonal: np.ndarray,
) -> np.ndarray:
    """Compute causal judge baseline (len(horizons), n_targets) at origin index ``pos`` in ``seg_y``."""

    n_targets = seg_y.shape[1]
    cur = np.asarray(seg_y[pos, :n_targets], dtype=np.float64)
    out = np.repeat(cur[None, :], len(horizons), axis=0)
    if season_steps <= 1 or not np.any(use_seasonal):
        return out
    for hi, h in enumerate(horizons):
        lag = season_steps - int(h)
        if lag <= 0 or pos - lag < 0:
            continue
        seas_row = seg_y[pos - lag, :n_targets]
        for ci in range(n_targets):
            if use_seasonal[hi, ci] and math.isfinite(float(seas_row[ci])):
                out[hi, ci] = float(seas_row[ci])
    return out


parse_step_seconds = _sequence_features.parse_step_seconds
canonical_regime_key = _sequence_features.canonical_regime_key


def detect_heterogeneous_regimes(
    series_partitions: Sequence[Mapping[str, Any]] | None,
    *,
    default_horizons: Sequence[int] = (1,),
) -> dict[str, Any]:
    """Inspect ``series_partitions`` and report canonical ``(step_seconds, tuple(horizons))`` regimes."""

    regimes: dict[str, dict[str, Any]] = {}
    if not isinstance(series_partitions, Sequence) or isinstance(series_partitions, (str, bytes)):
        return {"heterogeneous": False, "regime_keys": [], "regimes": []}
    for idx, pinfo in enumerate(series_partitions):
        if not isinstance(pinfo, Mapping):
            continue
        p_step = str(pinfo.get("step") or "").strip()
        raw_sec = pinfo.get("step_seconds")
        p_sec = parse_step_seconds(raw_sec) if raw_sec is not None else parse_step_seconds(p_step)
        p_h = sorted({int(h) for h in (pinfo.get("horizons") or default_horizons)})
        rkey = canonical_regime_key(p_step, p_h, step_seconds=p_sec)
        grp = regimes.setdefault(
            rkey,
            {
                "regime_key": rkey,
                "step": p_step,
                "step_seconds": p_sec,
                "horizons": p_h,
                "indices": [],
            },
        )
        grp["indices"].append(idx)
    ordered = [regimes[k] for k in sorted(regimes)]
    keys = [r["regime_key"] for r in ordered]
    return {
        "heterogeneous": len(keys) > 1,
        "regime_keys": keys,
        "regimes": ordered,
    }


def _partition_key_for(
    step: str,
    horizons: Sequence[int],
    *,
    step_seconds: float | None = None,
    is_seasonal: bool | None = None,
    has_segments: bool | None = None,
) -> str:
    return canonical_regime_key(
        step,
        horizons,
        step_seconds=step_seconds,
        is_seasonal=is_seasonal,
        has_segments=has_segments,
    )


def _part_step_seconds(part: Mapping[str, Any]) -> float | None:
    if part.get("step_seconds") is not None:
        sec = parse_step_seconds(part.get("step_seconds"))
        if sec is not None:
            return sec
    return parse_step_seconds(part.get("step"))


def _steps_match(
    req_step: str,
    req_step_sec: float | None,
    part: Mapping[str, Any],
) -> bool:
    part_sec = _part_step_seconds(part)
    if req_step_sec is not None and part_sec is not None:
        return math.isclose(req_step_sec, part_sec, rel_tol=1e-6, abs_tol=1e-6)
    part_step = str(part.get("step") or "").strip().lower()
    return bool(req_step and part_step and req_step.lower() == part_step)


def _select_partition_entry(
    partitions: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any] | None,
    *,
    n_cols: int | None = None,
    has_segments: bool | None = None,
) -> Mapping[str, Any]:
    """Match ``(step_seconds/step, horizons, is_seasonal, has_segments, n_cols)`` to its structural regime partition."""

    if len(partitions) == 1:
        return partitions[0]
    pool: Sequence[Mapping[str, Any]] = partitions
    if n_cols is not None and n_cols > 0:
        col_matched = [
            part for part in partitions
            if isinstance(part.get("entry"), Mapping)
            and part["entry"].get("col_med") is not None
            and int(np.asarray(part["entry"]["col_med"]).shape[0]) == int(n_cols)
        ]
        if col_matched:
            pool = col_matched
    if len(pool) == 1 or not isinstance(spec, Mapping):
        return pool[0]
    req_step = str(spec.get("step") or "").strip()
    req_step_sec = (
        parse_step_seconds(spec.get("step_seconds"))
        if spec.get("step_seconds") is not None
        else parse_step_seconds(req_step)
    )
    has_req_step = bool(req_step or req_step_sec is not None)
    req_h_raw = spec.get("horizons")
    req_h = sorted({int(h) for h in req_h_raw}) if req_h_raw else []
    req_h_set = set(req_h)
    req_seas_raw = spec.get("season_steps")
    req_is_seas: bool | None = (int(req_seas_raw) > 1) if req_seas_raw is not None else None

    def _regime_score(part: Mapping[str, Any]) -> tuple[int, int]:
        seas_match = 0
        if req_is_seas is not None and part.get("is_seasonal") is not None:
            seas_match = 0 if bool(part["is_seasonal"]) == req_is_seas else 1
        elif req_is_seas is not None and part.get("season_steps") is not None:
            seas_match = 0 if (int(part["season_steps"]) > 1) == req_is_seas else 1
        seg_match = 0
        if has_segments is not None and part.get("has_segments") is not None:
            seg_match = 0 if bool(part["has_segments"]) == bool(has_segments) else 1
        return (seas_match + seg_match, len(part.get("trained_horizons") or ()))

    # 1) Exact (step_seconds/step, horizons) match, preferring exact structural regime (is_seasonal, has_segments)
    if has_req_step and req_h:
        exact_sh = [
            part for part in pool
            if _steps_match(req_step, req_step_sec, part) and sorted(part["trained_horizons"]) == req_h
        ]
        if exact_sh:
            return min(exact_sh, key=_regime_score)
    # 2) Same step with superset horizons (preferring regime match, then smallest superset)
    if has_req_step:
        same_step = [
            part for part in pool
            if _steps_match(req_step, req_step_sec, part)
            and (not req_h_set or req_h_set.issubset(set(part["trained_horizons"])))
        ]
        if same_step:
            return min(same_step, key=_regime_score)
    # 3) Exact horizons grid match
    if req_h:
        exact_h = [part for part in pool if sorted(part["trained_horizons"]) == req_h]
        if exact_h:
            return min(exact_h, key=_regime_score)
        supers = [part for part in pool if req_h_set.issubset(set(part["trained_horizons"]))]
        if supers:
            return min(supers, key=_regime_score)
    return min(pool, key=_regime_score)


def estimate_causal_action_monotonicity(
    histories: Sequence[np.ndarray],
    futures: Sequence[np.ndarray | None],
    n_targets: int,
    horizons: Sequence[int],
    *,
    action_indices: Sequence[int] | None = None,
    segment_ids: Sequence[np.ndarray | None] | None = None,
    min_samples: int = 16,
    min_abs_tstat: float = 2.0,
) -> list[list[int | None]] | None:
    """Strictly causal sign estimation for future action columns from training prefix pairs only.

    Regresses per-horizon target changes ``y_{t+h} - y_t`` against future action levels/changes
    strictly inside training segments and emits ``+1`` or ``-1`` only when the sign is statistically
    consistent (``|t_stat| >= min_abs_tstat`` and ``n >= min_samples``); otherwise leaves ``None``.
    """

    fut_width = next((int(np.asarray(f).shape[-1]) for f in futures if f is not None and np.asarray(f).ndim >= 2), 0)
    if fut_width <= 0 or n_targets <= 0:
        return None
    h_list = [int(h) for h in horizons]
    if not h_list:
        return None
    max_h = max(h_list)
    cand_cols = (
        sorted({int(i) for i in action_indices if 0 <= int(i) < fut_width})
        if action_indices is not None
        else list(range(fut_width))
    )
    if not cand_cols:
        return None

    x_by_jk: dict[tuple[int, int], list[float]] = {}
    y_by_jk: dict[tuple[int, int], list[float]] = {}
    for h_idx, raw_h in enumerate(histories):
        hist = np.asarray(raw_h, dtype=np.float64)
        if hist.ndim == 1:
            hist = hist[:, None]
        fut_arr = futures[h_idx] if h_idx < len(futures) else None
        if fut_arr is None:
            continue
        f_np = np.asarray(fut_arr, dtype=np.float64)
        seg = segment_ids[h_idx] if (segment_ids is not None and h_idx < len(segment_ids)) else None
        runs = _extract_segment_runs(hist, n_targets, seg)
        for r_start, r_end in runs:
            seg_len = r_end - r_start + 1
            if seg_len <= max_h:
                continue
            for pos in range(0, seg_len - max_h):
                y0 = hist[r_start + pos, :n_targets]
                if not np.any(np.isfinite(y0)):
                    continue
                try:
                    fw = _extract_future_window(f_np, r_start + pos, h_list)
                except Exception:
                    continue
                for hi, h in enumerate(h_list):
                    yh = hist[r_start + pos + h, :n_targets]
                    if not np.any(np.isfinite(yh)):
                        continue
                    dy = yh - y0
                    for j in cand_cols:
                        u_val = float(fw[hi, j])
                        if not math.isfinite(u_val):
                            continue
                        for k in range(n_targets):
                            if math.isfinite(float(dy[k])):
                                x_by_jk.setdefault((j, k), []).append(u_val)
                                y_by_jk.setdefault((j, k), []).append(float(dy[k]))

    signs: list[list[int | None]] = [[None for _ in range(n_targets)] for _ in range(fut_width)]
    any_found = False
    for j in cand_cols:
        for k in range(n_targets):
            xs = x_by_jk.get((j, k))
            ys = y_by_jk.get((j, k))
            if not xs or not ys or len(xs) < min_samples:
                continue
            xa = np.asarray(xs, dtype=np.float64)
            ya = np.asarray(ys, dtype=np.float64)
            sx = float(np.std(xa))
            sy = float(np.std(ya))
            if not (math.isfinite(sx) and math.isfinite(sy) and sx > 1e-12 and sy > 1e-12):
                continue
            r = float(np.mean((xa - np.mean(xa)) * (ya - np.mean(ya))) / (sx * sy))
            if not math.isfinite(r):
                continue
            denom = max(1e-12, 1.0 - r * r)
            t_stat = r * math.sqrt(float(len(xs) - 2) / denom)
            if abs(t_stat) >= float(min_abs_tstat):
                signs[j][k] = 1 if r > 0.0 else -1
                any_found = True
    return signs if any_found else None


def _compute_series_train_row_limit(
    runs: Sequence[tuple[int, int]],
    n_rows: int,
    max_h: int,
    *,
    val_frac: float = 0.15,
) -> int:
    """Return an exclusive row limit excluding the tail validation + embargo slice for strict train-only scaling."""

    usable_origins = sum(max(0, (r_end - r_start + 1) - max_h) for r_start, r_end in runs)
    if usable_origins < 8:
        return n_rows
    v_n = max(1, round(usable_origins * val_frac))
    emb = max_h if (usable_origins - v_n - max_h) >= 4 else min(max_h, max(1, usable_origins // 10))
    tr_n = usable_origins - v_n - emb
    if tr_n < 4:
        return n_rows
    seen = 0
    for r_start, r_end in runs:
        seg_n = max(0, (r_end - r_start + 1) - max_h)
        if seen + seg_n >= tr_n:
            local_last_origin = r_start + (tr_n - seen) - 1
            return min(n_rows, local_last_origin + max_h + 1)
        seen += seg_n
    return n_rows


def _prepare_torch_sequence_dataset(
    history: np.ndarray,
    n_targets: int,
    horizons: Sequence[int],
    config: Mapping[str, Any],
    *,
    extra_histories: Sequence[np.ndarray] | None = None,
    future: np.ndarray | None = None,
    extra_futures: Sequence[np.ndarray | None] | None = None,
    future_columns: Sequence[str] | None = None,
    future_specs: Sequence[Mapping[str, Any]] | None = None,
    season_steps: int = 1,
    targets: Sequence[str] | None = None,
    explicit_baselines: Mapping[str, str] | None = None,
    segment_id: np.ndarray | None = None,
    extra_segment_ids: Sequence[np.ndarray | None] | None = None,
    val_split_for_norm: bool = False,
) -> dict[str, Any]:
    """Pure-NumPy causal window builder segmented by explicit ``segment_id`` or ``>=2`` all-target-NaN barriers.

    When multiple series are pooled (``len(histories) > 1``, e.g. channel-independent multi-target /
    multi-task training), standardizes EACH series strictly by its own scale so large-scale targets
    never poison small-scale targets through shared RevIN / future-delta scale floors. When
    ``val_split_for_norm=True``, all normalizers and baseline selectors are fit strictly on training
    rows prior to the early-stopping embargo/validation tail.
    """

    def _as_2d_hist(raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float64)
        return arr[:, None] if arr.ndim == 1 else arr

    histories = [_as_2d_hist(history)]
    if extra_histories:
        histories.extend(_as_2d_hist(h) for h in extra_histories)

    aligned_segs = _align_series_segment_ids(histories, segment_id, extra_segment_ids)

    lookback = int(config.get("lookback", 24))
    max_h = max(horizons)
    min_len = min(h.shape[0] for h in histories)

    hist_runs: list[list[tuple[int, int]]] = [
        _extract_segment_runs(h_arr, n_targets, seg)
        for h_arr, seg in zip(histories, aligned_segs, strict=True)
    ]
    usable_run_lens = [
        r_end - r_start + 1
        for runs_here in hist_runs
        for r_start, r_end in runs_here
        if (r_end - r_start + 1) > max_h
    ]
    max_usable_run = max(usable_run_lens) if usable_run_lens else min_len
    eff_lb = max(2, min(lookback, max(2, max_usable_run - max_h)))
    n_cols = histories[0].shape[1]
    n_exog = max(0, n_cols - n_targets)

    # Enable per-series target standardization whenever pooling >1 series (unless explicitly disabled)
    # to eliminate cross-series unit/scale poisoning while preserving single-series affine equivariance.
    raw_per_series_cfg = config.get("per_series_standardize")
    per_series_std = bool(len(histories) > 1) if raw_per_series_cfg is None else bool(raw_per_series_cfg)

    train_row_limits: list[int] = [
        _compute_series_train_row_limit(runs_here, h_arr.shape[0], max_h)
        if val_split_for_norm
        else h_arr.shape[0]
        for h_arr, runs_here in zip(histories, hist_runs, strict=True)
    ]
    train_norm_histories = [
        h_arr[: max(1, lim)] for h_arr, lim in zip(histories, train_row_limits, strict=True)
    ]
    train_norm_runs = [
        [(rs, min(re, lim - 1)) for rs, re in runs_here if rs < lim and (min(re, lim - 1) - rs + 1) > max_h]
        for runs_here, lim in zip(hist_runs, train_row_limits, strict=True)
    ]

    # Fit exogenous/fallback column scalers strictly on training rows.
    cat_train = np.vstack(train_norm_histories)
    col_med, col_mean, col_std = _fit_tabular_scaler(cat_train)

    per_series_med: list[np.ndarray] = []
    per_series_scale: list[np.ndarray] = []
    if per_series_std:
        for h_tr in train_norm_histories:
            s_med = np.empty(n_targets, dtype=np.float64)
            s_sc = np.empty(n_targets, dtype=np.float64)
            for ci in range(n_targets):
                vals = h_tr[:, ci]
                fin = vals[np.isfinite(vals)]
                if fin.size >= 1:
                    mv = float(np.median(fin))
                    sv = float(np.std(fin)) if fin.size >= 2 else 0.0
                    s_med[ci] = mv if math.isfinite(mv) else 0.0
                    s_sc[ci] = sv if (math.isfinite(sv) and sv > 1e-8) else max(1e-3 * abs(s_med[ci]), 1.0)
                else:
                    s_med[ci] = float(col_med[ci])
                    s_sc[ci] = 1.0
            per_series_med.append(s_med)
            per_series_scale.append(s_sc)
        train_target_std = np.ones(n_targets, dtype=np.float64)
    else:
        train_target_std = np.empty(n_targets, dtype=np.float64)
        for ci in range(n_targets):
            vals = cat_train[:, ci]
            fin = vals[np.isfinite(vals)]
            if fin.size >= 2:
                s = float(np.std(fin))
                train_target_std[ci] = s if (math.isfinite(s) and s > 1e-8) else 1e-8
            else:
                train_target_std[ci] = 1.0

    eff_season = max(1, int(season_steps or config.get("season_steps", 1) or 1))
    use_seasonal = _select_use_seasonal_mask(
        train_norm_histories,
        n_targets,
        horizons,
        eff_season,
        targets=targets,
        explicit_baselines=explicit_baselines,
        hist_runs=train_norm_runs if val_split_for_norm else hist_runs,
    )

    y_wins: list[np.ndarray] = []
    ex_wins: list[np.ndarray] = []
    fut_wins: list[np.ndarray] = []
    y_futs: list[np.ndarray] = []
    y_bases: list[np.ndarray] = []
    win_scales: list[np.ndarray] = []
    hist_slices: list[tuple[int, int]] = []
    tr_win_mask: list[bool] = []

    aligned_futures = _align_series_futures(histories, future, extra_futures)
    fut_width = next((int(f.shape[-1]) for f in aligned_futures if f is not None), 0)

    for h_idx, hist in enumerate(histories):
        slice_start = len(y_wins)
        h_yw_local: list[np.ndarray] = []
        h_ew_local: list[np.ndarray] = []
        h_fw_local: list[np.ndarray] = []
        h_yf_local: list[np.ndarray] = []
        h_yb_local: list[np.ndarray] = []
        h_is_tr_local: list[bool] = []
        h_fut_arr = aligned_futures[h_idx]
        nan_fut_win = np.full((len(horizons), fut_width), np.nan, dtype=np.float64) if fut_width > 0 else None
        runs_here = hist_runs[h_idx]
        lim_h = train_row_limits[h_idx]
        s_med_h = per_series_med[h_idx] if per_series_std else None
        s_sc_h = per_series_scale[h_idx] if per_series_std else None

        # Build causal windows strictly inside each segment run (zero cross-segment leakage).
        for r_start, r_end in runs_here:
            seg = hist[r_start : r_end + 1]
            seg_len = seg.shape[0]
            if seg_len <= max_h:
                continue
            seg_y_imp = np.column_stack([
                _causal_impute_1d(
                    seg[:, ci],
                    float(s_med_h[ci]) if s_med_h is not None else float(col_med[ci]),
                )
                for ci in range(n_targets)
            ])
            if s_med_h is not None and s_sc_h is not None:
                seg_y_work = (seg_y_imp - s_med_h[None, :]) / s_sc_h[None, :]
            else:
                seg_y_work = seg_y_imp
            seg_ex_imp = (
                np.column_stack(
                    [_causal_impute_1d(seg[:, ci], float(col_med[ci])) for ci in range(n_targets, n_cols)]
                )
                if n_exog > 0
                else None
            )
            use_unpadded_only = (len(runs_here) == 1) and (seg_len - max_h - (eff_lb - 1) >= 4)
            start_pos = (eff_lb - 1) if use_unpadded_only else 0
            for pos in range(start_pos, seg_len - max_h):
                fut = np.array([seg[pos + h, :n_targets] for h in horizons], dtype=np.float64)
                if s_med_h is not None and s_sc_h is not None:
                    fut = (fut - s_med_h[None, :]) / s_sc_h[None, :]
                base_w = _compute_origin_baseline(seg_y_work, pos, horizons, eff_season, use_seasonal)
                if not np.any(np.isfinite(fut) & np.isfinite(base_w)):
                    continue
                tail_start = max(0, pos - eff_lb + 1)
                raw_y = seg_y_work[tail_start : pos + 1]
                if raw_y.shape[0] < eff_lb:
                    pad_y = np.repeat(raw_y[:1], eff_lb - raw_y.shape[0], axis=0)
                    raw_y = np.vstack([pad_y, raw_y])
                h_yw_local.append(raw_y)
                if n_exog > 0 and seg_ex_imp is not None:
                    raw_ex = seg_ex_imp[tail_start : pos + 1]
                    if raw_ex.shape[0] < eff_lb:
                        pad_ex = np.repeat(raw_ex[:1], eff_lb - raw_ex.shape[0], axis=0)
                        raw_ex = np.vstack([pad_ex, raw_ex])
                    h_ew_local.append((raw_ex - col_mean[n_targets:]) / col_std[n_targets:])
                if h_fut_arr is not None:
                    raw_fw = _extract_future_window(h_fut_arr, r_start + pos, horizons)
                    h_fw_local.append(raw_fw)
                elif nan_fut_win is not None:
                    h_fw_local.append(nan_fut_win)
                h_yb_local.append(base_w)
                h_yf_local.append(fut)
                h_is_tr_local.append((r_start + pos + max_h) < lim_h)

        if h_yw_local:
            arr_yf = np.asarray(h_yf_local, dtype=np.float32)
            arr_yb = np.asarray(h_yb_local, dtype=np.float32)
            arr_ym = (np.isfinite(arr_yf) & np.isfinite(arr_yb)).astype(np.float32)
            # Fit loss-normalization scale strictly on training windows when val_split_for_norm=True.
            if val_split_for_norm and any(h_is_tr_local):
                tr_sel_h = np.asarray(h_is_tr_local, dtype=bool)
                ref_yf = arr_yf[tr_sel_h]
                ref_yb = arr_yb[tr_sel_h]
                ref_ym = arr_ym[tr_sel_h]
            else:
                ref_yf = arr_yf
                ref_yb = arr_yb
                ref_ym = arr_ym
            ref_ok = ref_ym > 0.5
            h_base_rmse = np.ones((len(horizons), n_targets), dtype=np.float64)
            h_tstd = np.ones((len(horizons), n_targets), dtype=np.float64)
            for hi in range(len(horizons)):
                for ci in range(n_targets):
                    ok_hc = ref_ok[:, hi, ci]
                    if np.any(ok_hc):
                        v_f = ref_yf[ok_hc, hi, ci].astype(np.float64)
                        v_b = ref_yb[ok_hc, hi, ci].astype(np.float64)
                        rmse_hc = float(np.sqrt(np.mean((v_f - v_b) ** 2)))
                        std_hc = float(np.std(v_f))
                        h_base_rmse[hi, ci] = rmse_hc if math.isfinite(rmse_hc) else 1.0
                        h_tstd[hi, ci] = std_hc if math.isfinite(std_hc) else 1.0
            h_scale = np.maximum(h_base_rmse, np.maximum(0.1 * h_tstd, 1e-8)).astype(np.float32)
            h_scale = np.where(np.isfinite(h_scale) & (h_scale > 1e-8), h_scale, 1.0).astype(np.float32)
            y_wins.extend(h_yw_local)
            if n_exog > 0:
                ex_wins.extend(h_ew_local)
            if h_fw_local:
                fut_wins.extend(h_fw_local)
            y_futs.extend(h_yf_local)
            y_bases.extend(h_yb_local)
            tr_win_mask.extend(h_is_tr_local)
            win_scales.append(np.broadcast_to(h_scale[None, :, :], arr_yf.shape).copy())
            hist_slices.append((slice_start, len(y_wins)))

    if len(y_wins) < 4:
        raise ValueError("insufficient causal windows for sequence training")

    yw = np.asarray(y_wins, dtype=np.float32)
    ew = np.asarray(ex_wins, dtype=np.float32) if n_exog > 0 else np.zeros((len(y_wins), eff_lb, 0), dtype=np.float32)
    yf = np.asarray(y_futs, dtype=np.float32)
    yb = np.asarray(y_bases, dtype=np.float32)
    ym = (np.isfinite(yf) & np.isfinite(yb)).astype(np.float32)
    sw = np.concatenate(win_scales, axis=0).astype(np.float32)

    has_future = len(fut_wins) == len(y_wins) and len(fut_wins) > 0
    if has_future:
        if val_split_for_norm and any(tr_win_mask):
            fut_wins_fit = [w for w, is_tr in zip(fut_wins, tr_win_mask, strict=True) if is_tr]
        else:
            fut_wins_fit = fut_wins
        fut_med, fut_mean, fut_std = _fit_future_scaler(fut_wins_fit)
        n_fut = int(fut_wins[0].shape[-1])
        fw = np.asarray(
            [
                np.clip(
                    (np.where(np.isfinite(w), w, fut_med[None, :]) - fut_mean[None, :]) / fut_std[None, :],
                    -20.0,
                    20.0,
                )
                for w in fut_wins
            ],
            dtype=np.float32,
        )
        eff_fut_cols = [str(c) for c in (future_columns or ())]
    else:
        n_fut = 0
        fut_med = np.zeros(0, dtype=np.float64)
        fut_mean = np.zeros(0, dtype=np.float64)
        fut_std = np.ones(0, dtype=np.float64)
        fw = np.zeros((len(y_wins), len(horizons), 0), dtype=np.float32)
        eff_fut_cols = []

    return {
        "eff_lb": eff_lb,
        "n_exog": n_exog,
        "n_fut": n_fut,
        "per_series_standardized": per_series_std,
        "hist_slices": hist_slices,
        "col_med": col_med,
        "col_mean": col_mean,
        "col_std": col_std,
        "train_target_std": train_target_std,
        "fut_med": fut_med,
        "fut_mean": fut_mean,
        "fut_std": fut_std,
        "future_columns": eff_fut_cols,
        "action_future_indices": _action_future_col_indices(
            eff_fut_cols, n_fut, future_specs=future_specs
        ),
        "season_steps": eff_season,
        "use_seasonal": use_seasonal,
        "yw": yw,
        "ew": ew,
        "fw": fw,
        "yf": yf,
        "yb": yb,
        "ym": ym,
        "sw": sw,
    }


def _fit_sequence_estimator(
    trainer_id: str,
    history: np.ndarray,
    spec: Mapping[str, Any],
    *,
    device: str,
    config: Mapping[str, Any],
    seed: int,
    extra_histories: Sequence[np.ndarray] | None = None,
    future: np.ndarray | None = None,
    extra_futures: Sequence[np.ndarray | None] | None = None,
    future_columns: Sequence[str] | None = None,
    segment_id: np.ndarray | None = None,
    extra_segment_ids: Sequence[np.ndarray | None] | None = None,
    action_monotonicity: Sequence[Any] | None = None,
    two_stage_orthogonal: bool | None = None,
    control_blind: bool | None = None,
) -> dict[str, Any]:
    _seed_everything(seed)
    targets = list(spec.get("targets") or [])
    horizons = [int(h) for h in (spec.get("horizons") or [1])]
    n_targets = len(targets) if targets else 1
    lookback = int(config.get("lookback", 24))
    eff_control_blind = bool(control_blind) if control_blind is not None else bool(config.get("control_blind", False))
    eff_two_stage = (
        bool(two_stage_orthogonal)
        if two_stage_orthogonal is not None
        else bool(config.get("two_stage_orthogonal", False))
    )
    raw_mono = action_monotonicity if action_monotonicity is not None else config.get("action_monotonicity")

    raw_fut_specs = spec.get("known_future_specs")
    if not (isinstance(raw_fut_specs, Sequence) and raw_fut_specs):
        raw_cols = spec.get("columns")
        if isinstance(raw_cols, Sequence) and future_columns:
            fut_set = {str(c) for c in future_columns}
            raw_fut_specs = [
                item for item in raw_cols if isinstance(item, Mapping) and str(item.get("name") or "") in fut_set
            ] or None
    fut_specs_in = raw_fut_specs if isinstance(raw_fut_specs, Sequence) else None

    # Reject heterogeneous cross-cadence/horizon pooling in single-head sequence training unless explicitly opted in.
    raw_seq_parts = (
        spec.get("series_partitions")
        if isinstance(spec, Mapping) and spec.get("series_partitions") is not None
        else config.get("series_partitions")
    )
    if raw_seq_parts is not None and not bool(config.get("allow_cross_cadence_pooling", False)):
        reg_diag = detect_heterogeneous_regimes(raw_seq_parts, default_horizons=horizons)
        if reg_diag["heterogeneous"]:
            reg_desc = ", ".join(
                f"{r['regime_key']} (step={r['step'] or '?'}, step_seconds={r['step_seconds']}, "
                f"horizons={r['horizons']}, n={len(r['indices'])})"
                for r in reg_diag["regimes"]
            )
            raise ValueError(
                f"Refusing to pool heterogeneous multi-scale cadence/horizon regimes into a single sequence head: "
                f"[{reg_desc}]. Partition per regime via train_standalone/_save_standalone_artifact "
                "(or pass allow_cross_cadence_pooling=True to explicitly override)."
            )

    # Resolve & compile explicit agent-authored per-target action_policy / control_mask (never evaluation probes).
    sp_pol_seq, sp_mask_seq = _sequence_features.infer_sequence_sign_policy_from_specs([spec])
    eff_seq_policy, eff_seq_cmask = _tabular_features._merge_action_policies(
        sp_pol_seq,
        sp_mask_seq,
        config.get("action_policy"),
        config.get("control_mask"),
    )
    has_seq_policy = bool(eff_seq_policy or eff_seq_cmask)
    raw_slot_names = config.get("slot_future_names")
    slot_names_seq = (
        [[str(c) for c in grp] for grp in raw_slot_names if isinstance(grp, Sequence)]
        if isinstance(raw_slot_names, Sequence) and not isinstance(raw_slot_names, (str, bytes))
        else None
    )
    raw_ch_meta = (
        config.get("future_channel_metadata")
        if config.get("future_channel_metadata") is not None
        else (spec.get("future_channel_metadata") if isinstance(spec, Mapping) else None)
    )
    ch_meta_seq = (
        [dict(m) for m in raw_ch_meta if isinstance(m, Mapping)]
        if isinstance(raw_ch_meta, Sequence) and not isinstance(raw_ch_meta, (str, bytes))
        else None
    )
    trained_targets_hint = (
        [str(t) for t in config.get("trained_targets")]
        if isinstance(config.get("trained_targets"), Sequence)
        and not isinstance(config.get("trained_targets"), (str, bytes))
        else None
    )

    if trainer_id == "chronos_lora":
        raise NotImplementedError("chronos_lora is experimental and not yet implemented in this version")

    if future is not None:
        _validate_series_future_shape(history, future, series_idx=0)
    if extra_histories and extra_futures is not None:
        for e_idx, (e_hist, e_fut) in enumerate(zip(extra_histories, extra_futures, strict=False), start=1):
            if e_fut is not None:
                _validate_series_future_shape(e_hist, e_fut, series_idx=e_idx)

    # Short-panel segment-length feasibility guard: automatically clamp lookback to
    # <= floor(0.65 * p90_segment_len) when segments are short yet usable_windows >= 64,
    # or fail fast with structured diagnostic 'short_segmented_panel' before wasting GPU epochs.
    raw_hists_panel = [np.asarray(history, dtype=np.float64)]
    if extra_histories:
        raw_hists_panel.extend(np.asarray(eh, dtype=np.float64) for eh in extra_histories)
    panel_segs = _align_series_segment_ids(raw_hists_panel, segment_id, extra_segment_ids)
    panel_items = [
        {"values": h_p, "n_targets": n_targets, "segment_id": s_p}
        for h_p, s_p in zip(raw_hists_panel, panel_segs, strict=True)
    ]
    panel_feas = _sequence_features.check_sequence_panel_feasibility(
        panel_items, lookback=lookback, horizons=horizons
    )
    is_neural_seq = trainer_id != "builtin_ridge_mlp"
    enforce_panel = is_neural_seq or bool(config.get("enforce_panel_feasibility", False))
    if (
        enforce_panel
        and not panel_feas["feasible"]
        and not bool(config.get("allow_short_segmented_panel", False))
    ):
        raise ValueError(
            f"short_segmented_panel: trainer={trainer_id!r} cannot train meaningful temporal windows "
            f"(median_segment_len={panel_feas['median_segment_len']:.1f}, "
            f"p90_segment_len={panel_feas['p90_segment_len']:.1f}, "
            f"effective_lookback={panel_feas['effective_lookback']}, "
            f"usable_windows={panel_feas['usable_windows']}, "
            f"requested_lookback={lookback}, max_horizon={max(horizons)}). "
            "Use a tabular trainer or pass allow_short_segmented_panel=True to override."
        )
    eff_lookback = lookback
    cand_lb = int(panel_feas["effective_lookback"])
    if (panel_feas["feasible"] and 0 < cand_lb < lookback) or (not is_neural_seq and 2 <= cand_lb < lookback):
        eff_lookback = cand_lb
    lookback_clamped = eff_lookback < lookback
    eff_seq_cfg = {**dict(config), "lookback": eff_lookback} if lookback_clamped else config
    panel_diag_metrics: dict[str, float] = {
        "median_segment_len": float(panel_feas["median_segment_len"]),
        "p90_segment_len": float(panel_feas["p90_segment_len"]),
        "usable_windows": float(panel_feas["usable_windows"]),
        **({"lookback_clamped": 1.0} if lookback_clamped else {}),
        **({"short_segmented_panel": 1.0} if not panel_feas["feasible"] else {}),
    }

    if trainer_id == "builtin_ridge_mlp":
        tgt_list = targets or [f"t{i}" for i in range(n_targets)]
        b_fut_cols = [str(c) for c in (future_columns or ())]
        if not b_fut_cols and isinstance(spec.get("known_future_columns"), Sequence):
            b_fut_cols = [str(c) for c in spec["known_future_columns"]]
        b_policy_enforced = False
        b_mono = raw_mono
        if has_seq_policy and b_fut_cols:
            comp_b_mono, comp_b_ok = _sequence_features.compile_sequence_action_policy(
                tgt_list,
                b_fut_cols,
                future_specs=fut_specs_in,
                action_policy=eff_seq_policy,
                control_mask=eff_seq_cmask,
                control_blind=eff_control_blind,
                slot_column_names=slot_names_seq,
                future_channel_metadata=ch_meta_seq,
                trained_targets=trained_targets_hint,
            )
            if b_mono is None and comp_b_mono is not None:
                b_mono = comp_b_mono
            b_policy_enforced = bool(comp_b_ok and b_mono is not None)
        model = BuiltinSequenceModel(tgt_list, horizons, lookback=eff_lookback, seed=seed)
        metrics = model.fit(
            history,
            extra_histories=extra_histories,
            future=future,
            extra_futures=extra_futures,
            future_columns=b_fut_cols or future_columns,
            future_specs=fut_specs_in,
            control_blind=eff_control_blind,
            action_monotonicity=b_mono,
            segment_id=segment_id,
            extra_segment_ids=extra_segment_ids,
        )
        b_action_cols = [
            fc for fc in b_fut_cols
            if _tabular_features.canonical_role_bucket(_tabular_features.task_future_roles(spec).get(fc)) == "action"
        ]
        b_proof = _policy_contract.build_sequence_policy_proof(
            {"action_policy": eff_seq_policy, "control_mask": eff_seq_cmask},
            trainer=trainer_id,
            policy_requested=has_seq_policy,
            compiled_ok=bool(b_policy_enforced),
            n_fut=int(model.n_fut),
            has_compiled_monotonicity=bool(b_mono is not None),
            control_head_active=True,
            targets=tgt_list,
            control_blind=eff_control_blind,
            action_columns=b_action_cols,
        )
        return {
            "kind": "builtin_seq",
            "model": model,
            "device": "cpu",
            "control_blind": eff_control_blind,
            "action_policy_enforced": bool(b_proof.enforced),
            "compiled_policy_proof": b_proof.to_dict(),
            "metrics": {**metrics, **panel_diag_metrics, "action_policy_enforced": bool(b_proof.enforced)},
            "backend": "numpy_seq_ridge_mlp",
        }

    import torch  # type: ignore[import-not-found]

    predict_residuals = bool(config.get("predict_residuals", True))
    season_steps = max(1, int(spec.get("season_steps") or config.get("season_steps", 1) or 1))
    explicit_baselines = spec.get("baselines") if isinstance(spec.get("baselines"), Mapping) else None
    epochs = int(config.get("epochs", 60))
    want_es = bool(config.get("early_stopping", True)) and epochs >= 8
    refit_full = bool(config.get("refit_full", False))

    def _build_ds(*, val_norm: bool) -> dict[str, Any]:
        return _prepare_torch_sequence_dataset(
            history,
            n_targets,
            horizons,
            eff_seq_cfg,
            extra_histories=extra_histories,
            future=future,
            extra_futures=extra_futures,
            future_columns=future_columns,
            future_specs=fut_specs_in,
            season_steps=season_steps,
            targets=targets or None,
            explicit_baselines=explicit_baselines,
            segment_id=segment_id,
            extra_segment_ids=extra_segment_ids,
            val_split_for_norm=val_norm,
        )

    ds = _build_ds(val_norm=want_es)
    max_h = max(horizons)

    # Determine early-stopping split BEFORE compiling constraints/blinding so any small-series fallback
    # to use_es=False rebuilds ds first and never leaves stale mono_parsed/arch_cfg/cf_constrained_cols.
    tr_idx_list: list[int] = []
    va_idx_list: list[int] = []
    if want_es and len(ds["yw"]) >= 24:
        for s_idx, e_idx in ds["hist_slices"]:
            hn = e_idx - s_idx
            if hn >= 8:
                v_n = max(1, round(hn * 0.15))
                emb = max_h if (hn - v_n - max_h) >= 4 else min(max_h, max(1, hn // 10))
                tr_n = hn - v_n - emb
                if tr_n >= 4:
                    tr_idx_list.extend(range(s_idx, s_idx + tr_n))
                    va_idx_list.extend(range(e_idx - v_n, e_idx))
                    continue
            tr_idx_list.extend(range(s_idx, e_idx))
    use_es = len(tr_idx_list) >= 12 and len(va_idx_list) >= 4
    if not use_es and want_es:
        # Series too small for early stopping: rebuild scalers on full prefix before policy compilation.
        ds = _build_ds(val_norm=False)

    eff_lb = int(ds["eff_lb"])
    n_exog = int(ds["n_exog"])
    n_fut = int(ds["n_fut"])
    per_series_standardized = bool(ds.get("per_series_standardized", False))
    col_med = ds["col_med"]
    col_mean = ds["col_mean"]
    col_std = ds["col_std"]
    train_target_std = ds["train_target_std"]
    fut_med = ds["fut_med"]
    fut_mean = ds["fut_mean"]
    fut_std = ds["fut_std"]
    eff_fut_cols = ds["future_columns"]
    action_fut_indices = list(ds.get("action_future_indices") or ())
    eff_season = int(ds["season_steps"])
    use_seasonal = ds["use_seasonal"]
    yw = ds["yw"]
    ew = ds["ew"]
    fw = ds["fw"]
    yf = ds["yf"]
    yb = ds["yb"]
    ym = ds["ym"]
    sw = ds["sw"]
    raw_y_target = (yf - yb) if predict_residuals else yf
    y_target = np.where(ym > 0.5, raw_y_target, 0.0).astype(np.float32)

    # Compile per-target action_policy / control_mask directly into _FutureConditionedSeqNet monotonicity/masking.
    seq_policy_compiled_ok = False
    if has_seq_policy and n_fut > 0:
        eff_t_names = targets or [f"t{i}" for i in range(n_targets)]
        eff_f_names = list(eff_fut_cols) if eff_fut_cols else [f"fut_{i}" for i in range(n_fut)]
        comp_mono, comp_ok = _sequence_features.compile_sequence_action_policy(
            eff_t_names,
            eff_f_names,
            future_specs=fut_specs_in,
            action_policy=eff_seq_policy,
            control_mask=eff_seq_cmask,
            control_blind=eff_control_blind,
            slot_column_names=slot_names_seq,
            future_channel_metadata=ch_meta_seq,
            trained_targets=trained_targets_hint,
        )
        seq_policy_compiled_ok = bool(comp_ok)
        if raw_mono is None and comp_mono is not None:
            raw_mono = comp_mono
        elif raw_mono is None and config.get("sequence_action_monotonicity") is not None:
            cand_m = config.get("sequence_action_monotonicity")
            with contextlib.suppress(ValueError):
                _parse_action_monotonicity(cand_m, n_fut, n_targets)
                raw_mono = cand_m

    if raw_mono is None and bool(config.get("auto_action_monotonicity", False)) and n_fut > 0 and not eff_control_blind:
        all_h_est = [np.asarray(history, dtype=np.float64)]
        if extra_histories:
            all_h_est.extend(np.asarray(eh, dtype=np.float64) for eh in extra_histories)
        aligned_f_est = _align_series_futures(all_h_est, future, extra_futures)
        aligned_s_est = _align_series_segment_ids(all_h_est, segment_id, extra_segment_ids)
        raw_mono = estimate_causal_action_monotonicity(
            all_h_est,
            aligned_f_est,
            n_targets,
            horizons,
            action_indices=action_fut_indices or None,
            segment_ids=aligned_s_est,
        )

    def _apply_control_blind_to_ds(
        fw_in: np.ndarray,
        fmed_in: np.ndarray,
        fmean_in: np.ndarray,
        fstd_in: np.ndarray,
        fcols_in: list[str],
        nfut_in: int,
        act_idx_in: list[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], int, list[int]]:
        b_idx = _resolve_control_blind_indices(
            eff_control_blind,
            nfut_in,
            act_idx_in,
            future_columns=fcols_in,
            future_specs=fut_specs_in,
        )
        if eff_control_blind and nfut_in > 0:
            if len(b_idx) >= nfut_in:
                return (
                    np.zeros((len(fw_in), len(horizons), 0), dtype=np.float32),
                    np.zeros(0, dtype=np.float64),
                    np.zeros(0, dtype=np.float64),
                    np.ones(0, dtype=np.float64),
                    [],
                    0,
                    [],
                )
            if b_idx:
                fw_c = fw_in.copy()
                fw_c[:, :, b_idx] = 0.0
                fm_c = fmed_in.copy()
                fmn_c = fmean_in.copy()
                fs_c = fstd_in.copy()
                fm_c[b_idx] = 0.0
                fmn_c[b_idx] = 0.0
                fs_c[b_idx] = 1.0
                return fw_c, fm_c, fmn_c, fs_c, fcols_in, nfut_in, b_idx
        return fw_in, fmed_in, fmean_in, fstd_in, fcols_in, nfut_in, b_idx

    orig_action_cols = [
        eff_fut_cols[i] for i in action_fut_indices if 0 <= i < len(eff_fut_cols)
    ]
    fw, fut_med, fut_mean, fut_std, eff_fut_cols, n_fut, blinded_future_indices = _apply_control_blind_to_ds(
        fw, fut_med, fut_mean, fut_std, eff_fut_cols, n_fut, action_fut_indices
    )

    mono_parsed = (
        _parse_action_monotonicity(raw_mono, n_fut, n_targets)
        if (raw_mono is not None and n_fut > 0)
        else None
    )

    use_local_scale_floor = bool(config.get("local_scale_floor", per_series_standardized))
    use_ctx_mod = bool(
        config.get("context_conditioned_control", n_exog > 0 and per_series_standardized)
    ) and n_exog > 0
    arch_cfg: dict[str, Any] = {
        **dict(config),
        "predict_residuals": predict_residuals,
        "control_blind": eff_control_blind,
        "per_series_standardized": per_series_standardized,
        "local_scale_floor": use_local_scale_floor,
        "context_conditioned_control": use_ctx_mod,
        **({"n_exog_ctx": n_exog} if use_ctx_mod else {}),
    }
    if blinded_future_indices:
        arch_cfg["blinded_future_indices"] = list(blinded_future_indices)
    if mono_parsed is not None and raw_mono is not None:
        arch_cfg["action_monotonicity"] = (
            raw_mono.tolist() if isinstance(raw_mono, np.ndarray) else raw_mono
        )
    else:
        arch_cfg.pop("action_monotonicity", None)

    lr = float(config.get("lr", 1e-3))
    fut_lin_l2 = float(config.get("future_linear_l2", 1e-2))
    cf_weight = float(config.get("cf_loss_weight", 0.25))
    cf_margin = float(config.get("cf_margin", 0.01))
    cf_constrained_cols: list[int] = []
    mono_sign_np = np.zeros((0, 0), dtype=np.float32)
    mono_cons_np = np.zeros((0, 0), dtype=bool)
    if mono_parsed is not None:
        mono_sign_np, mono_cons_np = mono_parsed
        cf_constrained_cols = [
            j for j in range(n_fut) if j not in blinded_future_indices and bool(np.any(mono_cons_np[j, :]))
        ]

    def _build_net_and_opt(dev_obj: Any, tstd_vec: np.ndarray) -> tuple[Any, Any, list[Any]]:
        b_net = _build_torch_sequence_net(
            trainer_id,
            eff_lb,
            n_targets,
            n_exog,
            len(horizons),
            arch_cfg,
            horizons=horizons,
            train_target_std=tstd_vec,
        )
        full_net = (
            _wrap_torch_future_net(b_net, n_targets, n_fut, arch_cfg, train_target_std=tstd_vec)
            if n_fut > 0
            else b_net
        ).to(dev_obj)
        lin_p = [p for nm, p in full_net.named_parameters() if nm.startswith("fut_linear.")]
        oth_p = [p for nm, p in full_net.named_parameters() if not nm.startswith("fut_linear.")]
        pgs: list[dict[str, Any]] = []
        if oth_p:
            pgs.append({"params": oth_p, "weight_decay": 1e-3})
        if lin_p:
            pgs.append({"params": lin_p, "weight_decay": 0.0 if mono_parsed is not None else fut_lin_l2})
        opt_obj = torch.optim.AdamW(pgs, lr=lr)
        c_params = [
            p for nm, p in full_net.named_parameters()
            if nm.startswith(("fut_linear.", "fut_head.", "ctrl_ctx_gate.")) or nm == "fut_scale"
        ]
        return full_net, opt_obj, c_params

    def _norm_mse(pred_t: Any, target_t: Any, scale_t: Any, mask_t: Any | None = None) -> Any:
        diff = (pred_t - target_t) / scale_t
        sq = diff * diff
        if mask_t is None:
            return torch.mean(sq)
        return (sq * mask_t).sum() / torch.clamp(mask_t.sum(), min=1.0)

    def _counterfactual_penalty(net_obj: Any, y_b: Any, e_b: Any, f_b: Any, s_b: Any) -> Any:
        if not cf_constrained_cols or not hasattr(net_obj, "future_delta"):
            return y_b.new_tensor(0.0)
        base_delta = net_obj.future_delta(y_b, f_b, ex_h=e_b)
        if base_delta is None:
            return y_b.new_tensor(0.0)
        terms: list[Any] = []
        for j in cf_constrained_cols:
            f_pert = f_b.clone()
            f_pert[:, :, j] = f_pert[:, :, j] + 0.5
            pert_delta = net_obj.future_delta(y_b, f_pert, ex_h=e_b)
            norm_diff = (pert_delta - base_delta) / s_b
            for k in range(n_targets):
                if not bool(mono_cons_np[j, k]):
                    continue
                sgn = float(mono_sign_np[j, k])
                if sgn == 0.0:
                    continue
                diff_jk = norm_diff[:, :, k]
                viol = torch.relu(cf_margin - sgn * diff_jk)
                terms.append(torch.mean(viol * viol))
        if not terms:
            return y_b.new_tensor(0.0)
        return torch.stack(terms).mean()

    def _run_seq_on_device(eff_device: str, initial_bs: int | None = None) -> dict[str, Any]:
        dev = torch.device(eff_device)
        net, opt, ctrl_params = _build_net_and_opt(dev, train_target_std)
        eff_col_med, eff_col_mean, eff_col_std = col_med, col_mean, col_std
        eff_tstd = train_target_std
        eff_fmed, eff_fmean, eff_fstd = fut_med, fut_mean, fut_std
        eff_use_seas = use_seasonal

        has_sparse_mask = not bool(np.all(ym > 0.5))
        if use_es:
            tr_sel = np.asarray(tr_idx_list, dtype=np.int64)
            va_sel = np.asarray(va_idx_list, dtype=np.int64)
            yt_w = torch.tensor(yw[tr_sel], dtype=torch.float32, device=dev)
            et_w = torch.tensor(ew[tr_sel], dtype=torch.float32, device=dev)
            ft_w = torch.tensor(fw[tr_sel], dtype=torch.float32, device=dev) if n_fut > 0 else None
            yt_f = torch.tensor(y_target[tr_sel], dtype=torch.float32, device=dev)
            yt_m = torch.tensor(ym[tr_sel], dtype=torch.float32, device=dev) if has_sparse_mask else None
            yt_s = torch.tensor(sw[tr_sel], dtype=torch.float32, device=dev)
            yv_w = torch.tensor(yw[va_sel], dtype=torch.float32, device=dev)
            ev_w = torch.tensor(ew[va_sel], dtype=torch.float32, device=dev)
            fv_w = torch.tensor(fw[va_sel], dtype=torch.float32, device=dev) if n_fut > 0 else None
            yv_f = torch.tensor(y_target[va_sel], dtype=torch.float32, device=dev)
            yv_m = torch.tensor(ym[va_sel], dtype=torch.float32, device=dev) if has_sparse_mask else None
            yv_s = torch.tensor(sw[va_sel], dtype=torch.float32, device=dev)
        else:
            yt_w = torch.tensor(yw, dtype=torch.float32, device=dev)
            et_w = torch.tensor(ew, dtype=torch.float32, device=dev)
            ft_w = torch.tensor(fw, dtype=torch.float32, device=dev) if n_fut > 0 else None
            yt_f = torch.tensor(y_target, dtype=torch.float32, device=dev)
            yt_m = torch.tensor(ym, dtype=torch.float32, device=dev) if has_sparse_mask else None
            yt_s = torch.tensor(sw, dtype=torch.float32, device=dev)
            yv_w = ev_w = fv_w = yv_f = yv_m = yv_s = None

        use_two_stage = bool(eff_two_stage and n_fut > 0 and epochs >= 2)
        stage1_epochs = max(1, round(0.30 * epochs)) if use_two_stage else 0
        if use_two_stage:
            net.control_head_active = False
            for p in ctrl_params:
                p.requires_grad_(False)

        bs = (
            initial_bs
            if initial_bs is not None
            else _resolve_torch_seq_batch_size(int(yt_w.shape[0]), dev.type, config)
        )
        last_loss = float("nan")
        best_val = float("inf")
        best_epoch = 0
        best_state: dict[str, Any] | None = None
        patience = max(4, int(config.get("patience", 8)))
        bad_epochs = 0
        epochs_ran = 0
        stage2_entered = not use_two_stage
        phase1_timed_out = False
        max_seconds = _resolve_max_seconds(config)
        t_start = time.monotonic()

        for ep in range(epochs):
            if use_two_stage and ep == stage1_epochs:
                net.control_head_active = True
                stage2_entered = True
                for p in ctrl_params:
                    p.requires_grad_(True)
                best_val = float("inf")
                best_epoch = 0
                best_state = None
                bad_epochs = 0
            net.train()
            perm = torch.randperm(yt_w.shape[0], device=dev)
            epoch_loss: Any = None
            n_batches = 0
            for s in range(0, yt_w.shape[0], bs):
                idx = perm[s : s + bs]
                pred = net(yt_w[idx], et_w[idx], ft_w[idx]) if ft_w is not None else net(yt_w[idx], et_w[idx])
                loss = _norm_mse(pred, yt_f[idx], yt_s[idx], yt_m[idx] if yt_m is not None else None)
                if mono_parsed is not None and ft_w is not None and getattr(net, "control_head_active", True):
                    if cf_weight > 0.0 and cf_constrained_cols:
                        loss = loss + cf_weight * _counterfactual_penalty(
                            net, yt_w[idx], et_w[idx], ft_w[idx], yt_s[idx]
                        )
                    if fut_lin_l2 > 0.0 and hasattr(net, "effective_fut_linear_weight"):
                        eff_w = net.effective_fut_linear_weight()
                        loss = loss + 0.5 * fut_lin_l2 * torch.mean(eff_w * eff_w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                loss_d = loss.detach()
                epoch_loss = loss_d if epoch_loss is None else (epoch_loss + loss_d)
                n_batches += 1
            epochs_ran = ep + 1
            ep_loss = (
                float((epoch_loss / float(n_batches)).item())
                if (epoch_loss is not None and n_batches > 0)
                else float("nan")
            )
            if not math.isfinite(ep_loss):
                break
            last_loss = ep_loss
            if (
                yv_w is not None
                and ev_w is not None
                and yv_f is not None
                and yv_s is not None
                and (not use_two_stage or ep >= stage1_epochs)
            ):
                net.eval()
                with torch.no_grad():
                    val_num_t: Any = None
                    val_den_t: Any = None
                    val_cnt = 0
                    n_val = int(yv_w.shape[0])
                    val_bs = max(1, int(bs))
                    for vs in range(0, n_val, val_bs):
                        ve = min(n_val, vs + val_bs)
                        vp = (
                            net(yv_w[vs:ve], ev_w[vs:ve], fv_w[vs:ve])
                            if fv_w is not None
                            else net(yv_w[vs:ve], ev_w[vs:ve])
                        )
                        vdiff = (vp - yv_f[vs:ve]) / yv_s[vs:ve]
                        vsq = vdiff * vdiff
                        if yv_m is None:
                            vb_n = int(ve - vs)
                            vb_term = torch.mean(vsq) * float(vb_n)
                            val_num_t = vb_term if val_num_t is None else (val_num_t + vb_term)
                            val_cnt += vb_n
                        else:
                            vm_sl = yv_m[vs:ve]
                            vb_num = (vsq * vm_sl).sum()
                            vb_den = vm_sl.sum()
                            val_num_t = vb_num if val_num_t is None else (val_num_t + vb_num)
                            val_den_t = vb_den if val_den_t is None else (val_den_t + vb_den)
                    if yv_m is None:
                        val_loss = (
                            float((val_num_t / float(val_cnt)).item())
                            if (val_num_t is not None and val_cnt > 0)
                            else float("nan")
                        )
                    else:
                        val_loss = (
                            float((val_num_t / torch.clamp(val_den_t, min=1.0)).item())
                            if (val_num_t is not None and val_den_t is not None)
                            else float("nan")
                        )
                if math.isfinite(val_loss) and val_loss + 1e-6 < best_val:
                    best_val = val_loss
                    best_epoch = epochs_ran
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= patience:
                        break
            if max_seconds is not None and (time.monotonic() - t_start) >= max_seconds:
                phase1_timed_out = True
                break

        for p in ctrl_params:
            p.requires_grad_(True)
        if best_state is not None:
            net.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

        # Phase 2: Full causal prefix refit for ``best_epoch`` epochs so the tail 15% of recent
        # observations are included in the final weights and normalizers (bounded by max_seconds).
        refit_done = False
        refit_epochs_ran = 0
        if use_es and refit_full and best_epoch > 0 and not phase1_timed_out and stage2_entered:
            budget_left = (max_seconds - (time.monotonic() - t_start)) if max_seconds is not None else None
            if budget_left is None or budget_left > 0.0:
                _seed_everything(seed)
                ds_full = _build_ds(val_norm=False)
                if int(ds_full["eff_lb"]) == eff_lb:
                    fw_full, fm_full, fmn_full, fs_full, _fc_f, nf_full, _bi_f = _apply_control_blind_to_ds(
                        ds_full["fw"],
                        ds_full["fut_med"],
                        ds_full["fut_mean"],
                        ds_full["fut_std"],
                        ds_full["future_columns"],
                        int(ds_full["n_fut"]),
                        list(ds_full.get("action_future_indices") or ()),
                    )
                    if nf_full == n_fut:
                        ym_full = ds_full["ym"]
                        has_sparse_full = not bool(np.all(ym_full > 0.5))
                        raw_ytgt_full = (ds_full["yf"] - ds_full["yb"]) if predict_residuals else ds_full["yf"]
                        ytgt_full = np.where(ym_full > 0.5, raw_ytgt_full, 0.0).astype(np.float32)
                        net_full, opt_full, ctrl_full = _build_net_and_opt(dev, ds_full["train_target_std"])
                        yw_ft = torch.tensor(ds_full["yw"], dtype=torch.float32, device=dev)
                        ew_ft = torch.tensor(ds_full["ew"], dtype=torch.float32, device=dev)
                        fw_ft = torch.tensor(fw_full, dtype=torch.float32, device=dev) if n_fut > 0 else None
                        yf_ft = torch.tensor(ytgt_full, dtype=torch.float32, device=dev)
                        ym_ft = torch.tensor(ym_full, dtype=torch.float32, device=dev) if has_sparse_full else None
                        sw_ft = torch.tensor(ds_full["sw"], dtype=torch.float32, device=dev)
                        bs_full = min(bs, _resolve_torch_seq_batch_size(int(yw_ft.shape[0]), dev.type, config))
                        if use_two_stage:
                            net_full.control_head_active = False
                            for p in ctrl_full:
                                p.requires_grad_(False)
                        refit_ok = True
                        refit_last_loss = float("nan")
                        for ep_r in range(best_epoch):
                            if max_seconds is not None and (time.monotonic() - t_start) >= max_seconds:
                                refit_ok = False
                                break
                            if use_two_stage and ep_r == stage1_epochs:
                                net_full.control_head_active = True
                                for p in ctrl_full:
                                    p.requires_grad_(True)
                            net_full.train()
                            perm_f = torch.randperm(yw_ft.shape[0], device=dev)
                            ep_l_f: Any = None
                            nb_f = 0
                            for s in range(0, yw_ft.shape[0], bs_full):
                                idx_f = perm_f[s : s + bs_full]
                                p_f = (
                                    net_full(yw_ft[idx_f], ew_ft[idx_f], fw_ft[idx_f])
                                    if fw_ft is not None
                                    else net_full(yw_ft[idx_f], ew_ft[idx_f])
                                )
                                l_f = _norm_mse(
                                    p_f,
                                    yf_ft[idx_f],
                                    sw_ft[idx_f],
                                    ym_ft[idx_f] if ym_ft is not None else None,
                                )
                                if mono_parsed is not None and fw_ft is not None and getattr(
                                    net_full, "control_head_active", True
                                ):
                                    if cf_weight > 0.0 and cf_constrained_cols:
                                        l_f = l_f + cf_weight * _counterfactual_penalty(
                                            net_full, yw_ft[idx_f], ew_ft[idx_f], fw_ft[idx_f], sw_ft[idx_f]
                                        )
                                    if fut_lin_l2 > 0.0 and hasattr(net_full, "effective_fut_linear_weight"):
                                        ew_lin = net_full.effective_fut_linear_weight()
                                        l_f = l_f + 0.5 * fut_lin_l2 * torch.mean(ew_lin * ew_lin)
                                opt_full.zero_grad(set_to_none=True)
                                l_f.backward()
                                torch.nn.utils.clip_grad_norm_(net_full.parameters(), 2.0)
                                opt_full.step()
                                ld_f = l_f.detach()
                                ep_l_f = ld_f if ep_l_f is None else (ep_l_f + ld_f)
                                nb_f += 1
                            ep_val_f = (
                                float((ep_l_f / float(nb_f)).item())
                                if (ep_l_f is not None and nb_f > 0)
                                else float("nan")
                            )
                            if not math.isfinite(ep_val_f):
                                refit_ok = False
                                break
                            refit_epochs_ran = ep_r + 1
                            refit_last_loss = ep_val_f
                        for p in ctrl_full:
                            p.requires_grad_(True)
                        if refit_ok and refit_epochs_ran == best_epoch:
                            for st_v in net_full.state_dict().values():
                                arr_v = st_v.detach().cpu().numpy() if hasattr(st_v, "detach") else np.asarray(st_v)
                                if not np.all(np.isfinite(arr_v)):
                                    refit_ok = False
                                    break
                        if refit_ok and refit_epochs_ran == best_epoch:
                            net = net_full
                            eff_col_med, eff_col_mean, eff_col_std = (
                                ds_full["col_med"], ds_full["col_mean"], ds_full["col_std"]
                            )
                            eff_tstd = ds_full["train_target_std"]
                            eff_fmed, eff_fmean, eff_fstd = fm_full, fmn_full, fs_full
                            eff_use_seas = ds_full["use_seasonal"]
                            if math.isfinite(refit_last_loss):
                                last_loss = refit_last_loss
                            refit_done = True

        if use_two_stage and not stage2_entered:
            if hasattr(net, "control_head_active"):
                net.control_head_active = False
            with torch.no_grad():
                fut_scale = getattr(net, "fut_scale", None)
                if fut_scale is not None and hasattr(fut_scale, "zero_"):
                    fut_scale.zero_()
                fut_lin = getattr(net, "fut_linear", None)
                if fut_lin is not None and hasattr(fut_lin, "weight"):
                    if getattr(net, "_has_monotonicity", False) and hasattr(net, "_mono_constrained"):
                        cons = net._mono_constrained.to(device=fut_lin.weight.device)
                        zero_val = torch.where(
                            cons,
                            torch.full_like(fut_lin.weight, -50.0),
                            torch.zeros_like(fut_lin.weight),
                        )
                        fut_lin.weight.copy_(zero_val)
                    elif hasattr(fut_lin.weight, "zero_"):
                        fut_lin.weight.zero_()
        elif hasattr(net, "control_head_active"):
            net.control_head_active = True
        net.eval()
        ctrl_head_active = bool(getattr(net, "control_head_active", True))
        seq_proof = _policy_contract.build_sequence_policy_proof(
            {"action_policy": eff_seq_policy, "control_mask": eff_seq_cmask},
            trainer=trainer_id,
            policy_requested=has_seq_policy,
            compiled_ok=bool(seq_policy_compiled_ok),
            n_fut=int(n_fut),
            has_compiled_monotonicity=bool(mono_parsed is not None),
            control_head_active=ctrl_head_active,
            targets=targets or [f"t{i}" for i in range(n_targets)],
            blinded_future_indices=blinded_future_indices,
            control_blind=eff_control_blind,
            action_columns=orig_action_cols,
        )
        return {
            "kind": "torch_seq", "arch": trainer_id, "net": net, "device": eff_device,
            "targets": targets or [f"t{i}" for i in range(n_targets)], "horizons": horizons,
            "lookback": eff_lb, "n_targets": n_targets, "n_exog": n_exog, "n_fut": n_fut,
            "per_series_standardized": per_series_standardized,
            "future_columns": eff_fut_cols,
            "action_future_indices": action_fut_indices,
            "control_blind": eff_control_blind,
            "control_head_active": ctrl_head_active,
            "action_policy_enforced": bool(seq_proof.enforced),
            "compiled_policy_proof": seq_proof.to_dict(),
            "blinded_future_indices": list(blinded_future_indices),
            "fut_med": eff_fmed, "fut_mean": eff_fmean, "fut_std": eff_fstd,
            "train_target_std": eff_tstd,
            "predict_residuals": predict_residuals,
            "season_steps": eff_season,
            "use_seasonal": eff_use_seas.astype(bool).tolist(),
            "col_med": eff_col_med, "col_mean": eff_col_mean, "col_std": eff_col_std, "arch_cfg": arch_cfg,
            "metrics": {
                **({"train_mse": last_loss} if math.isfinite(last_loss) else {}),
                "n_windows": float(len(yw)),
                "batch_size": float(bs),
                "epochs_ran": float(epochs_ran),
                **({"best_epoch": float(best_epoch)} if use_es and best_epoch > 0 else {}),
                "refit_full": 1.0 if refit_done else 0.0,
                "refit_epochs_ran": float(refit_epochs_ran),
                **({"val_norm_mse": best_val} if math.isfinite(best_val) else {}),
                **(
                    {"stage1_epochs": float(stage1_epochs), "stage2_ran": 1.0 if stage2_entered else 0.0}
                    if use_two_stage
                    else {}
                ),
                **({"action_monotonicity_applied": 1.0} if mono_parsed is not None else {}),
                **panel_diag_metrics,
                "action_policy_enforced": bool(seq_proof.enforced),
                **({"control_blind": 1.0} if eff_control_blind else {}),
            },
            "backend": f"{trainer_id}:{eff_device}",
        }

    eff_dev = str(device)
    cur_bs: int | None = None
    oom_fallback_cpu = False
    while True:
        try:
            _seed_everything(seed)
            out_entry = _run_seq_on_device(eff_dev, initial_bs=cur_bs)
            if oom_fallback_cpu:
                out_entry.setdefault("metrics", {})["oom_fallback_cpu"] = 1.0
            return out_entry
        except RuntimeError as exc:
            if not _is_oom_error(exc):
                raise
            _clear_accelerator_cache()
            n_tr_ref = len(tr_idx_list) if use_es else len(yw)
            base_bs = (
                cur_bs
                if cur_bs is not None
                else _resolve_torch_seq_batch_size(n_tr_ref, torch.device(eff_dev).type, config)
            )
            if base_bs > 4:
                cur_bs = max(4, base_bs // 2)
                continue
            if eff_dev != "cpu":
                eff_dev = "cpu"
                cur_bs = None
                oom_fallback_cpu = True
                continue
            raise


def _prepare_torch_sequence_inputs(
    entry: Mapping[str, Any],
    history_tail: np.ndarray,
    *,
    future: np.ndarray | None = None,
    future_columns: Sequence[str] | None = None,
    segment_id: np.ndarray | None = None,
    scale_sink: list[tuple[np.ndarray, np.ndarray] | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    arr = np.asarray(history_tail, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"history_tail must be a non-empty 2D array, got shape {arr.shape}")
    lb = int(entry["lookback"])
    n_targets = int(entry["n_targets"])
    n_exog = int(entry["n_exog"])
    n_fut = int(entry.get("n_fut", 0))
    col_med = entry["col_med"]
    if arr.shape[1] != col_med.shape[0]:
        raise ValueError(
            f"history_tail has {arr.shape[1]} columns, expected {col_med.shape[0]}"
        )
    arr = _slice_segment_history_tail(arr, n_targets, segment_id=segment_id)
    predict_residuals = bool(entry.get("predict_residuals", False))
    per_series_std = bool(entry.get("per_series_standardized", False))
    series_scale_pair: tuple[np.ndarray, np.ndarray] | None = None
    if per_series_std:
        s_med = np.empty(n_targets, dtype=np.float64)
        s_sc = np.empty(n_targets, dtype=np.float64)
        y_cols_imp: list[np.ndarray] = []
        for ci in range(n_targets):
            col_v = arr[:, ci]
            fin = col_v[np.isfinite(col_v)]
            if fin.size >= 1:
                mv = float(np.median(fin))
                sv = float(np.std(fin)) if fin.size >= 2 else 0.0
                s_med[ci] = mv if math.isfinite(mv) else 0.0
                if math.isfinite(sv) and sv > 1e-8:
                    s_sc[ci] = sv
                elif abs(s_med[ci]) <= 1e-12:
                    # Identically-zero constant target window: preserve zero-history invariance.
                    s_sc[ci] = 1e-6
                else:
                    s_sc[ci] = max(1e-3 * abs(s_med[ci]), 1e-6)
            else:
                s_med[ci] = float(col_med[ci])
                s_sc[ci] = 1.0
            y_imp_ci = _causal_impute_1d(col_v, float(s_med[ci]))
            y_cols_imp.append((y_imp_ci - s_med[ci]) / s_sc[ci])
        ex_cols_imp = [
            _causal_impute_1d(arr[:, ci], float(col_med[ci])) for ci in range(n_targets, arr.shape[1])
        ]
        full_imp = np.column_stack(y_cols_imp + ex_cols_imp)
        series_scale_pair = (s_med, s_sc)
    else:
        full_imp = np.column_stack(
            [_causal_impute_1d(arr[:, ci], float(col_med[ci])) for ci in range(arr.shape[1])]
        )
    if scale_sink is not None:
        scale_sink.append(series_scale_pair)
    if full_imp.shape[0] < lb:
        pad = np.repeat(full_imp[:1], lb - full_imp.shape[0], axis=0)
        imp = np.vstack([pad, full_imp])
    else:
        imp = full_imp[-lb:]
    yw = imp[:, :n_targets].astype(np.float32)
    if n_exog > 0:
        ex_norm = (imp[:, n_targets:] - entry["col_mean"][n_targets:]) / entry["col_std"][n_targets:]
        ex = ex_norm.astype(np.float32)
    else:
        ex = np.zeros((lb, 0), dtype=np.float32)

    fut_norm: np.ndarray | None = None
    if n_fut > 0:
        fut_norm = _normalize_predict_future(
            future,
            entry["horizons"],
            n_fut,
            entry["fut_med"],
            entry["fut_mean"],
            entry["fut_std"],
            trained_cols=entry.get("future_columns") or (),
            req_cols=future_columns or (),
        ).astype(np.float32)
        blinded = entry.get("blinded_future_indices") or ()
        if blinded:
            fut_norm = fut_norm.copy()
            for bidx in blinded:
                if 0 <= int(bidx) < n_fut:
                    fut_norm[:, int(bidx)] = 0.0

    base_mat: np.ndarray | None = None
    if predict_residuals:
        full_y_imp = full_imp[:, :n_targets]
        eff_season = max(1, int(entry.get("season_steps", 1) or 1))
        raw_use_seas = entry.get("use_seasonal")
        if raw_use_seas is not None:
            use_seas_arr = np.asarray(raw_use_seas, dtype=bool)
            if use_seas_arr.shape != (len(entry["horizons"]), n_targets):
                use_seas_arr = np.zeros((len(entry["horizons"]), n_targets), dtype=bool)
        else:
            use_seas_arr = np.zeros((len(entry["horizons"]), n_targets), dtype=bool)
        base_mat = _compute_origin_baseline(
            full_y_imp, full_y_imp.shape[0] - 1, entry["horizons"], eff_season, use_seas_arr
        )
    return yw, ex, fut_norm, base_mat


def _predict_torch_sequence_batch(
    entry: Mapping[str, Any],
    history_tails: Sequence[np.ndarray],
    *,
    futures: Sequence[np.ndarray | None] | None = None,
    future_columns: Sequence[str] | None = None,
    segment_ids: Sequence[np.ndarray | None] | None = None,
) -> np.ndarray:
    """Run batched inference for a list of sequence windows in a single PyTorch forward pass.

    Returns shape ``(B, n_targets, n_horizons)``.
    """

    import torch  # type: ignore[import-not-found]

    n_batch = len(history_tails)
    n_targets = int(entry["n_targets"])
    n_h = len(entry["horizons"])
    if n_batch == 0:
        return np.zeros((0, n_targets, n_h), dtype=np.float64)

    yw_list: list[np.ndarray] = []
    ex_list: list[np.ndarray] = []
    fut_list: list[np.ndarray] = []
    base_list: list[np.ndarray | None] = []
    scale_list: list[tuple[np.ndarray, np.ndarray] | None] = []
    n_fut = int(entry.get("n_fut", 0))

    for bi, h_tail in enumerate(history_tails):
        fut_b = futures[bi] if (futures is not None and bi < len(futures)) else None
        seg_b = segment_ids[bi] if (segment_ids is not None and bi < len(segment_ids)) else None
        yw_b, ex_b, fn_b, base_b = _prepare_torch_sequence_inputs(
            entry,
            h_tail,
            future=fut_b,
            future_columns=future_columns,
            segment_id=seg_b,
            scale_sink=scale_list,
        )
        yw_list.append(yw_b)
        ex_list.append(ex_b)
        if n_fut > 0:
            assert fn_b is not None
            fut_list.append(fn_b)
        base_list.append(base_b)

    yw_batch = np.stack(yw_list, axis=0)
    ex_batch = np.stack(ex_list, axis=0)
    fut_batch = np.stack(fut_list, axis=0) if n_fut > 0 else None
    dev = torch.device(entry["device"])
    net = entry["net"]
    net.eval()

    def _forward_chunked(net_run: Any, dev_run: Any, cur_chunk_bs: int) -> np.ndarray:
        with torch.no_grad():
            if n_batch <= cur_chunk_bs:
                if fut_batch is not None:
                    return net_run(
                        torch.tensor(yw_batch, device=dev_run),
                        torch.tensor(ex_batch, device=dev_run),
                        torch.tensor(fut_batch, device=dev_run),
                    ).cpu().numpy()
                return net_run(
                    torch.tensor(yw_batch, device=dev_run),
                    torch.tensor(ex_batch, device=dev_run),
                ).cpu().numpy()
            pred_chunks: list[np.ndarray] = []
            for s in range(0, n_batch, cur_chunk_bs):
                e = s + cur_chunk_bs
                if fut_batch is not None:
                    p_chunk = net_run(
                        torch.tensor(yw_batch[s:e], device=dev_run),
                        torch.tensor(ex_batch[s:e], device=dev_run),
                        torch.tensor(fut_batch[s:e], device=dev_run),
                    ).cpu().numpy()
                else:
                    p_chunk = net_run(
                        torch.tensor(yw_batch[s:e], device=dev_run),
                        torch.tensor(ex_batch[s:e], device=dev_run),
                    ).cpu().numpy()
                p_arr = np.asarray(p_chunk, dtype=np.float64)
                if p_arr.ndim == 2:
                    p_arr = p_arr[None, :, :]
                pred_chunks.append(p_arr)
            return np.concatenate(pred_chunks, axis=0)

    chunk_bs = 256
    run_dev = dev
    while True:
        try:
            pred = _forward_chunked(net, run_dev, chunk_bs)
            break
        except RuntimeError as exc:
            if not _is_oom_error(exc):
                raise
            _clear_accelerator_cache()
            if chunk_bs > 1:
                chunk_bs = max(1, chunk_bs // 2)
                continue
            if run_dev.type != "cpu":
                run_dev = torch.device("cpu")
                net = net.to(run_dev)
                chunk_bs = 256
                continue
            raise

    pred_f64 = np.asarray(pred, dtype=np.float64)
    if pred_f64.ndim == 2:
        pred_f64 = pred_f64[None, :, :]
    out = np.empty((n_batch, n_targets, n_h), dtype=np.float64)
    for bi in range(n_batch):
        p_i = pred_f64[bi]
        if base_list[bi] is not None:
            p_i = base_list[bi] + p_i
        sc_pair = scale_list[bi] if bi < len(scale_list) else None
        if sc_pair is not None:
            s_med_i, s_sc_i = sc_pair
            p_i = p_i * s_sc_i[None, :] + s_med_i[None, :]
        out[bi] = p_i.T
    return out


def _predict_sequence_entry(
    entry: Mapping[str, Any],
    history_tail: np.ndarray,
    *,
    future: np.ndarray | None = None,
    future_columns: Sequence[str] | None = None,
    future_specs: Sequence[Mapping[str, Any]] | None = None,
    segment_id: np.ndarray | None = None,
) -> np.ndarray:
    kind = entry["kind"]
    if kind == "builtin_seq":
        return entry["model"].predict(
            history_tail, future=future, future_columns=future_columns, segment_id=segment_id
        )
    if kind == "torch_seq":
        return _predict_torch_sequence_batch(
            entry,
            [history_tail],
            futures=[future],
            future_columns=future_columns,
            segment_ids=[segment_id],
        )[0]
    raise ValueError(f"unknown sequence handle kind {kind!r}")


def _compute_tabular_policy_enforced(
    config: Mapping[str, Any],
    saved_cfg_in: Mapping[str, Any],
    saved_metrics_in: Mapping[str, Any],
    *,
    entry_obj: Mapping[str, Any] | None = None,
    is_constant: bool = False,
    n_input_features: int | None = None,
    compiled_policy_proof: _policy_contract.CompiledPolicyProof | Mapping[str, Any] | None = None,
) -> bool:
    """Honest all-target verification that requested tabular ``action_policy``/``control_mask`` compiled.

    Authoritative path (``compiled_policy_proof`` or fitted ``entry_obj``): inspects ONLY the
    estimator-produced ``CompiledPolicyProof`` (strictly disjoint from request ``config``), so
    echoed ``TrainRequest`` keys (e.g. ``per_target_masked_indices`` copied from ``feature_schema``
    into ``broker.py:eff_config``) can NEVER falsely certify an unmasked pooled GBDT.

    Legacy direct-call fallback (when neither ``compiled_policy_proof`` nor a fitted ``entry_obj``
    is provided): explicitly rejects any masking keys echoed verbatim from request ``config``.
    """

    if compiled_policy_proof is not None:
        if isinstance(compiled_policy_proof, _policy_contract.CompiledPolicyProof):
            return bool(compiled_policy_proof.enforced)
        if isinstance(compiled_policy_proof, Mapping) and "enforced" in compiled_policy_proof:
            return bool(compiled_policy_proof["enforced"])

    if isinstance(entry_obj, Mapping):
        ent_proof = entry_obj.get("compiled_policy_proof")
        if isinstance(ent_proof, _policy_contract.CompiledPolicyProof):
            return bool(ent_proof.enforced)
        if isinstance(ent_proof, Mapping) and "enforced" in ent_proof:
            return bool(ent_proof["enforced"])
        # Real fitted estimator dict (has "kind" / "models" / "net" / "model"): build proof strictly from it!
        if any(k in entry_obj for k in ("kind", "models", "net", "model", "arch_cfg")):
            proof = _policy_contract.build_tabular_policy_proof(
                config,
                trainer=str(entry_obj.get("kind") or entry_obj.get("backend") or ""),
                entry_obj=entry_obj,
                is_constant=is_constant,
                n_input_features=n_input_features,
            )
            return bool(proof.enforced)

    # Legacy synthetic direct-call path (no compiled_policy_proof and no fitted estimator object):
    # strip any top-level mask keys echoed verbatim from request `config` and delegate structured
    # compiled evidence (`kept_cols`, `arch_cfg`, `col_arch_cfgs`, `monotone_constraints`) to the
    # single-source-of-truth `build_tabular_policy_proof`.
    def _non_echoed(key: str) -> Any:
        val = saved_cfg_in.get(key)
        if val is None:
            return None
        if key in config and config.get(key) == val:
            return None
        return val

    norm_pol_t, norm_cm_t = _tabular_features.normalize_action_policy(
        config.get("action_policy"), config.get("control_mask")
    )
    if not norm_pol_t and not norm_cm_t:
        return False

    merged_req_cfg: dict[str, Any] = dict(config)
    for k_meta in ("target_onehot_names", "shared_targets", "trained_targets", "target_onehot_indices"):
        if k_meta not in merged_req_cfg and saved_cfg_in.get(k_meta) is not None:
            merged_req_cfg[k_meta] = saved_cfg_in[k_meta]

    arch_c_raw = saved_cfg_in.get("arch_cfg")
    synth_arch: dict[str, Any] = dict(arch_c_raw) if isinstance(arch_c_raw, Mapping) else {}
    for mask_k in ("input_mask", "per_target_input_masks"):
        ne_val = _non_echoed(mask_k)
        if ne_val is not None and mask_k not in synth_arch:
            synth_arch[mask_k] = ne_val

    legacy_entry: dict[str, Any] = {}
    kept_cols_val = saved_cfg_in.get("kept_cols")
    if kept_cols_val is None and isinstance(entry_obj, Mapping):
        kept_cols_val = entry_obj.get("kept_cols")
    if kept_cols_val is not None:
        legacy_entry["kept_cols"] = kept_cols_val
    if synth_arch:
        legacy_entry["arch_cfg"] = synth_arch
    if isinstance(saved_cfg_in.get("col_arch_cfgs"), Sequence) and not isinstance(
        saved_cfg_in.get("col_arch_cfgs"), (str, bytes)
    ):
        legacy_entry["col_arch_cfgs"] = saved_cfg_in["col_arch_cfgs"]
    mcons_val = saved_cfg_in.get("monotone_constraints")
    if mcons_val is None and isinstance(entry_obj, Mapping):
        mcons_val = entry_obj.get("monotone_constraints")
    if mcons_val is not None:
        legacy_entry["monotone_constraints"] = mcons_val

    proof = _policy_contract.build_tabular_policy_proof(
        merged_req_cfg,
        trainer=str(saved_cfg_in.get("trainer") or config.get("trainer") or ""),
        entry_obj=legacy_entry,
        is_constant=is_constant,
        n_input_features=n_input_features,
    )
    if not proof.policy_requested:
        return False
    if proof.enforced:
        return True

    masked_ok = (not proof.masked_policy_requested) or proof.masked_policy_compiled
    if not masked_ok and "kept_cols" not in legacy_entry:
        # Backward-compat synthetic unit test path: non-echoed per_target_masked_indices in saved_cfg_in
        # (never when echoed from config, and never overriding a failing kept_cols check).
        pt_masked_raw = _non_echoed("per_target_masked_indices")
        if isinstance(pt_masked_raw, Mapping):
            explicit_pol_masked_targets = list(
                dict.fromkeys(
                    [
                        *(str(t) for t in norm_cm_t if str(t) != "*"),
                        *(
                            str(t)
                            for t, t_map in norm_pol_t.items()
                            if str(t) != "*" and any(mode == "masked" for mode in t_map.values())
                        ),
                    ]
                )
            )
            if explicit_pol_masked_targets:
                masked_ok = all(
                    isinstance(pt_masked_raw.get(t), Sequence)
                    and not isinstance(pt_masked_raw.get(t), (str, bytes))
                    and len(pt_masked_raw[t]) > 0
                    for t in explicit_pol_masked_targets
                )
            else:
                masked_ok = any(
                    isinstance(v, Sequence) and not isinstance(v, (str, bytes)) and len(v) > 0
                    for v in pt_masked_raw.values()
                )
    if not masked_ok:
        return False

    signed_ok = (not proof.signed_policy_requested) or proof.signed_policy_compiled
    if signed_ok:
        return True

    # Scalar metric fallback ONLY when no structured per-target monotonicity payload exists.
    has_structured_mono = bool(
        (
            synth_arch
            and (
                synth_arch.get("per_target_monotone_signs") is not None
                or synth_arch.get("monotone_signs") is not None
            )
        )
        or legacy_entry.get("col_arch_cfgs")
        or legacy_entry.get("monotone_constraints") is not None
    )
    if has_structured_mono:
        return False
    if not bool(saved_metrics_in.get("action_monotonicity_applied")):
        return False
    explicit_signed_targets = [
        str(t)
        for t, t_map in norm_pol_t.items()
        if str(t) != "*" and any(mode in ("positive", "negative") for mode in t_map.values())
    ]
    if len(explicit_signed_targets) <= 1:
        return True
    raw_pt_cfg = config.get("per_target_monotone_signs")
    if isinstance(raw_pt_cfg, Mapping):
        return all(
            isinstance(raw_pt_cfg.get(t), Mapping)
            and any(float(v) != 0.0 for v in raw_pt_cfg[t].values())
            for t in explicit_signed_targets
        )
    return False


def _save_standalone_artifact(
    trainer: str,
    kind: str,
    arrays: Mapping[str, np.ndarray],
    output_dir: Path,
    *,
    device: str,
    config: Mapping[str, Any],
    seed: int,
    spec: Mapping[str, Any] | None = None,
    series_slices: Sequence[Any] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if trainer == "chronos_lora":
        raise NotImplementedError("chronos_lora is experimental and not yet implemented in this version")
    is_sequence = kind.startswith("sequence") or trainer in (
        "patchtst_revin", "dlinear_revin", "itransformer_revin",
        "timexer_revin", "mirnn_masked", "nsm_ude_pulse",
    )

    if is_sequence:
        def _hist_sort_key(k: str) -> tuple[int, int, str]:
            if k == "history":
                return (0, 0, k)
            suffix = k.removeprefix("history_")
            return (1, int(suffix), k) if suffix.isdigit() else (2, 0, k)

        hist_keys = sorted(
            (k for k in arrays if k == "history" or k.startswith("history_")),
            key=_hist_sort_key,
        )
        if not hist_keys:
            raise ValueError("sequence standalone training requires 'history' (or 'history_0', ...) arrays")
        primary = arrays[hist_keys[0]]
        extras = [arrays[k] for k in hist_keys[1:]]
        aligned_futs: list[np.ndarray | None] = []
        aligned_segs: list[np.ndarray | None] = []
        for hk in hist_keys:
            if hk == "history":
                f_arr = arrays.get("future")
                if f_arr is None:
                    f_arr = arrays.get("future_0")
                s_arr = arrays.get("segment_id")
                if s_arr is None:
                    s_arr = arrays.get("segment_id_0")
            else:
                suffix = hk.removeprefix("history_")
                f_arr = arrays.get(f"future_{suffix}")
                if f_arr is None and len(hist_keys) == 1:
                    f_arr = arrays.get("future")
                s_arr = arrays.get(f"segment_id_{suffix}")
                if s_arr is None and len(hist_keys) == 1:
                    s_arr = arrays.get("segment_id")
            aligned_futs.append(f_arr)
            aligned_segs.append(s_arr)
        has_any_fut = any(f is not None for f in aligned_futs)
        fut_in = aligned_futs[0] if has_any_fut else None
        extra_futs_in = aligned_futs[1:] if (has_any_fut and extras) else None
        fut_cols_in = list((spec or {}).get("known_future_columns") or ()) if has_any_fut else None
        has_any_seg = any(s is not None for s in aligned_segs)
        seg_in = aligned_segs[0] if has_any_seg else None
        extra_segs_in = aligned_segs[1:] if (has_any_seg and extras) else None
        raw_parts = (
            (spec or {}).get("series_partitions")
            if isinstance(spec, Mapping) and (spec or {}).get("series_partitions") is not None
            else config.get("series_partitions")
        )
        part_groups: dict[str, dict[str, Any]] = {}
        if isinstance(raw_parts, Sequence) and not isinstance(raw_parts, (str, bytes)):
            if len(raw_parts) != len(hist_keys):
                misaligned_diag = detect_heterogeneous_regimes(
                    raw_parts, default_horizons=(spec or {}).get("horizons") or (1,)
                )
                if misaligned_diag["heterogeneous"] and not bool(config.get("allow_cross_cadence_pooling", False)):
                    raise ValueError(
                        f"series_partitions length ({len(raw_parts)}) does not match sequence history count "
                        f"({len(hist_keys)}) while declaring heterogeneous regimes {misaligned_diag['regime_keys']}; "
                        "refusing to pool cross-cadence histories silently"
                    )
            else:
                for s_idx, pinfo in enumerate(raw_parts):
                    if not isinstance(pinfo, Mapping):
                        part_groups = {}
                        break
                    p_step = str(pinfo.get("step") or "").strip()
                    raw_sec_p = pinfo.get("step_seconds")
                    p_sec = parse_step_seconds(raw_sec_p) if raw_sec_p is not None else parse_step_seconds(p_step)
                    p_h = sorted({int(h) for h in (pinfo.get("horizons") or (spec or {}).get("horizons") or (1,))})
                    p_seas = max(1, int(pinfo.get("season_steps") or (spec or {}).get("season_steps") or 1))
                    p_is_seas = p_seas > 1
                    s_arr_i = aligned_segs[s_idx]
                    inferred_has_seg = bool(
                        s_arr_i is not None
                        and (bool(np.any(s_arr_i < 0)) or int(np.unique(s_arr_i).size) > 1)
                    )
                    p_has_seg = bool(pinfo.get("has_segments")) if "has_segments" in pinfo else inferred_has_seg
                    pkey = _partition_key_for(
                        p_step, p_h, step_seconds=p_sec, is_seasonal=p_is_seas, has_segments=p_has_seg
                    )
                    rkey = canonical_regime_key(p_step, p_h, step_seconds=p_sec)
                    grp = part_groups.setdefault(
                        pkey,
                        {
                            "step": p_step,
                            "step_seconds": p_sec,
                            "regime_key": rkey,
                            "horizons": p_h,
                            "season_steps": p_seas,
                            "is_seasonal": p_is_seas,
                            "has_segments": p_has_seg,
                            "indices": [],
                        },
                    )
                    if p_is_seas:
                        grp["season_steps"] = max(int(grp["season_steps"]), p_seas)
                    grp["indices"].append(s_idx)

        wpath = output_dir / "weights.safetensors"
        if len(part_groups) > 1:
            cross_policy = str(config.get("cross_cadence_policy") or "").strip().lower()
            distinct_regimes = sorted({str(g["regime_key"]) for g in part_groups.values()})
            if (bool(config.get("reject_cross_cadence_pooling", False)) or cross_policy == "reject") and len(
                distinct_regimes
            ) > 1:
                raise ValueError(
                    f"Rejected cross-cadence/horizon sequence training across heterogeneous regimes "
                    f"{distinct_regimes} (cross_cadence_policy='reject')"
                )
            all_tensors: dict[str, np.ndarray] = {}
            parts_meta: list[dict[str, Any]] = []
            part_proofs: list[_policy_contract.CompiledPolicyProof] = []
            val_losses: list[float] = []
            train_losses: list[float] = []
            total_windows = 0.0
            actual_dev = device
            part_kinds: set[str] = set()
            part_items = sorted(part_groups.items())
            n_parts = len(part_items)
            part_total_budget = _resolve_max_seconds(config)
            part_loop_start = time.monotonic()
            for p_idx, (_pkey, grp) in enumerate(part_items):
                idxs = grp["indices"]
                p_hists = [arrays[hist_keys[i]] for i in idxs]
                p_futs = [aligned_futs[i] for i in idxs]
                p_segs = [aligned_segs[i] for i in idxs]
                p_has_fut = any(f is not None for f in p_futs)
                p_has_seg = any(s is not None for s in p_segs)
                p_spec = {
                    **dict(spec or {}),
                    "step": grp["step"],
                    **({"step_seconds": grp["step_seconds"]} if grp.get("step_seconds") is not None else {}),
                    "horizons": grp["horizons"],
                    "season_steps": grp["season_steps"],
                }
                p_spec.pop("series_partitions", None)
                p_cfg_in = _config_with_shared_budget(
                    config, part_total_budget, part_loop_start, n_parts - p_idx
                )
                p_cfg_in.pop("series_partitions", None)
                p_entry = _fit_sequence_estimator(
                    trainer,
                    p_hists[0],
                    p_spec,
                    device=device,
                    config=p_cfg_in,
                    seed=seed + p_idx,
                    extra_histories=p_hists[1:] or None,
                    future=p_futs[0] if p_has_fut else None,
                    extra_futures=p_futs[1:] if (p_has_fut and len(p_futs) > 1) else None,
                    future_columns=fut_cols_in if p_has_fut else None,
                    segment_id=p_segs[0] if p_has_seg else None,
                    extra_segment_ids=p_segs[1:] if (p_has_seg and len(p_segs) > 1) else None,
                )
                p_proof_obj = _policy_contract.CompiledPolicyProof.from_dict(p_entry.get("compiled_policy_proof"))
                if p_proof_obj is None:
                    p_proof_obj = _policy_contract.CompiledPolicyProof(
                        enforced=bool(p_entry.get("action_policy_enforced", False)),
                        policy_requested=bool(config.get("action_policy") or config.get("control_mask")),
                        trainer=str(trainer),
                    )
                part_proofs.append(p_proof_obj)
                pfx = f"part.{p_idx}."
                part_kinds.add(str(p_entry["kind"]))
                if p_entry["kind"] == "builtin_seq":
                    bmodel = p_entry["model"]
                    for k, v in bmodel.to_tensors().items():
                        all_tensors[f"{pfx}{k}"] = v
                    parts_meta.append({
                        "index": p_idx,
                        "key": _pkey,
                        "regime_key": grp["regime_key"],
                        "kind": "builtin_seq",
                        "step": grp["step"],
                        "step_seconds": grp.get("step_seconds"),
                        "horizons": list(bmodel.horizons),
                        "season_steps": int(grp["season_steps"]),
                        "is_seasonal": bool(grp.get("is_seasonal", int(grp["season_steps"]) > 1)),
                        "has_segments": bool(grp.get("has_segments", False)),
                        "lookback": int(bmodel.lookback),
                        "targets": list(bmodel.targets),
                        "future_columns": list(bmodel.future_columns),
                        "action_policy_enforced": bool(p_entry.get("action_policy_enforced", False)),
                    })
                    actual_dev = "cpu"
                else:
                    for k, v in p_entry["net"].state_dict().items():
                        all_tensors[f"{pfx}state.{k}"] = v.detach().cpu().numpy()
                    all_tensors[f"{pfx}col_med"] = p_entry["col_med"].astype(np.float64)
                    all_tensors[f"{pfx}col_mean"] = p_entry["col_mean"].astype(np.float64)
                    all_tensors[f"{pfx}col_std"] = p_entry["col_std"].astype(np.float64)
                    all_tensors[f"{pfx}train_target_std"] = p_entry["train_target_std"].astype(np.float64)
                    if int(p_entry.get("n_fut", 0)) > 0:
                        all_tensors[f"{pfx}fut_med"] = p_entry["fut_med"].astype(np.float64)
                        all_tensors[f"{pfx}fut_mean"] = p_entry["fut_mean"].astype(np.float64)
                        all_tensors[f"{pfx}fut_std"] = p_entry["fut_std"].astype(np.float64)
                    p_arch = p_entry.get("arch_cfg") or {}
                    p_mono = p_arch.get("action_monotonicity")
                    parts_meta.append({
                        "index": p_idx,
                        "key": _pkey,
                        "regime_key": grp["regime_key"],
                        "kind": "torch_seq",
                        "step": grp["step"],
                        "step_seconds": grp.get("step_seconds"),
                        "horizons": p_entry["horizons"],
                        "season_steps": int(p_entry.get("season_steps", 1)),
                        "is_seasonal": bool(grp.get("is_seasonal", int(p_entry.get("season_steps", 1)) > 1)),
                        "has_segments": bool(grp.get("has_segments", False)),
                        "use_seasonal": p_entry.get("use_seasonal"),
                        "predict_residuals": bool(p_entry.get("predict_residuals", True)),
                        "per_series_standardized": bool(p_entry.get("per_series_standardized", False)),
                        "local_scale_floor": bool(p_arch.get("local_scale_floor", False)),
                        "context_conditioned_control": bool(p_arch.get("context_conditioned_control", False)),
                        **({"n_exog_ctx": int(p_arch["n_exog_ctx"])} if p_arch.get("n_exog_ctx") else {}),
                        "action_monotonicity": p_mono,
                        "lookback": int(p_entry["lookback"]),
                        "n_targets": int(p_entry["n_targets"]),
                        "n_exog": int(p_entry["n_exog"]),
                        "n_fut": int(p_entry.get("n_fut", 0)),
                        "future_columns": list(p_entry.get("future_columns") or ()),
                        "action_future_indices": list(p_entry.get("action_future_indices") or ()),
                        "control_blind": bool(p_entry.get("control_blind", False)),
                        "control_head_active": bool(p_entry.get("control_head_active", True)),
                        "action_policy_enforced": bool(p_entry.get("action_policy_enforced", False)),
                        "blinded_future_indices": list(p_entry.get("blinded_future_indices") or ()),
                        "targets": list(p_entry["targets"]),
                    })
                    actual_dev = str(p_entry.get("device") or device)
                pm = p_entry.get("metrics") or {}
                if "train_mse" in pm and pm["train_mse"] is not None:
                    tm = float(pm["train_mse"])
                    if math.isfinite(tm):
                        train_losses.append(tm)
                if "val_norm_mse" in pm and pm["val_norm_mse"] is not None:
                    vm = float(pm["val_norm_mse"])
                    if math.isfinite(vm):
                        val_losses.append(vm)
                total_windows += float(pm.get("n_windows", 0.0))
            meta_kind = "builtin_seq_partitioned" if part_kinds == {"builtin_seq"} else "torch_seq_partitioned"
            _save_safetensors(
                wpath,
                all_tensors,
                metadata={"trainer": trainer, "kind": meta_kind},
            )
            union_horizons = sorted({int(h) for pm in parts_meta for h in pm["horizons"]})
            top_fut_cols = next((pm["future_columns"] for pm in parts_meta if pm.get("future_columns")), [])
            parts_proof = _policy_contract.build_sequence_policy_proof(
                config,
                trainer=trainer,
                policy_requested=bool(config.get("action_policy") or config.get("control_mask")),
                compiled_ok=True,
                n_fut=0,
                has_compiled_monotonicity=True,
                partition_proofs=part_proofs,
            )
            parts_policy_enforced = bool(parts_proof.enforced)
            parts_proof_dict = parts_proof.to_dict()
            regime_summary = [
                {
                    "regime_key": pm["regime_key"],
                    "partition_key": pm["key"],
                    "step": pm["step"],
                    "step_seconds": pm.get("step_seconds"),
                    "horizons": list(pm["horizons"]),
                }
                for pm in parts_meta
            ]
            saved_cfg = {
                **config,
                "partitioned": True,
                "partitions": parts_meta,
                "regime_keys": distinct_regimes,
                "regime_summary": regime_summary,
                "heterogeneous_regimes": len(distinct_regimes) > 1,
                "targets": parts_meta[0]["targets"],
                "horizons": union_horizons,
                "predict_residuals": bool(config.get("predict_residuals", True)),
                "action_policy_enforced": parts_policy_enforced,
                **({"future_columns": list(top_fut_cols)} if top_fut_cols else {}),
            }
            avg_train_mse = (sum(train_losses) / len(train_losses)) if train_losses else None
            avg_val_mse = (sum(val_losses) / len(val_losses)) if val_losses else None
            saved_metrics: dict[str, Any] = {
                **(
                    {"train_mse": avg_train_mse}
                    if (avg_train_mse is not None and math.isfinite(avg_train_mse))
                    else {}
                ),
                "n_windows": total_windows,
                "n_partitions": float(len(parts_meta)),
                "n_regimes": float(len(distinct_regimes)),
                "heterogeneous_regimes": len(distinct_regimes) > 1,
                "device_used": actual_dev,
                "action_policy_enforced": parts_policy_enforced,
                "compiled_policy_proof": parts_proof_dict,
                **(
                    {"val_norm_mse": avg_val_mse}
                    if (avg_val_mse is not None and math.isfinite(avg_val_mse))
                    else {}
                ),
            }
            return {
                "weights_path": str(wpath), "weights_filename": wpath.name,
                "config": saved_cfg, "metrics": saved_metrics,
                "action_policy_enforced": parts_policy_enforced,
                "compiled_policy_proof": parts_proof_dict,
                "backend": f"{trainer}:{actual_dev}", "device_used": actual_dev,
            }

        eff_single_spec = dict(spec or {})
        single_step_sec: float | None = None
        single_regime_key: str = ""
        if len(part_groups) == 1:
            only_grp = next(iter(part_groups.values()))
            eff_single_spec["step"] = only_grp["step"]
            if only_grp.get("step_seconds") is not None:
                eff_single_spec["step_seconds"] = only_grp["step_seconds"]
            eff_single_spec["horizons"] = only_grp["horizons"]
            eff_single_spec["season_steps"] = only_grp["season_steps"]
            single_step_sec = only_grp.get("step_seconds")
            single_regime_key = str(only_grp.get("regime_key") or "")
        else:
            single_step_sec = (
                parse_step_seconds(eff_single_spec.get("step_seconds"))
                if eff_single_spec.get("step_seconds") is not None
                else parse_step_seconds(eff_single_spec.get("step"))
            )
            single_regime_key = canonical_regime_key(
                eff_single_spec.get("step") or "",
                eff_single_spec.get("horizons") or (1,),
                step_seconds=single_step_sec,
            )
        eff_single_spec.pop("series_partitions", None)
        single_cfg_in = {k: v for k, v in config.items() if k != "series_partitions"}
        entry = _fit_sequence_estimator(
            trainer,
            primary,
            eff_single_spec,
            device=device,
            config=single_cfg_in,
            seed=seed,
            extra_histories=extras,
            future=fut_in,
            extra_futures=extra_futs_in,
            future_columns=fut_cols_in,
            segment_id=seg_in,
            extra_segment_ids=extra_segs_in,
        )
        seq_proof_dict = (
            dict(entry["compiled_policy_proof"])
            if isinstance(entry.get("compiled_policy_proof"), Mapping)
            else _policy_contract.CompiledPolicyProof(
                enforced=bool(entry.get("action_policy_enforced", False)),
                policy_requested=bool(config.get("action_policy") or config.get("control_mask")),
                trainer=str(trainer),
            ).to_dict()
        )
        seq_policy_enforced = bool(seq_proof_dict["enforced"])
        if entry["kind"] == "builtin_seq":
            _save_safetensors(wpath, entry["model"].to_tensors(), metadata={"trainer": trainer, "kind": "builtin_seq"})
            saved_cfg = {
                **config,
                "lookback": entry["model"].lookback,
                "targets": entry["model"].targets,
                "horizons": entry["model"].horizons,
                "regime_key": single_regime_key,
                **({"step_seconds": single_step_sec} if single_step_sec is not None else {}),
                "action_policy_enforced": seq_policy_enforced,
                **({"future_columns": entry["model"].future_columns} if entry["model"].future_columns else {}),
            }
        else:
            tensors = {f"state.{k}": v.detach().cpu().numpy() for k, v in entry["net"].state_dict().items()}
            tensors["col_med"] = entry["col_med"].astype(np.float64)
            tensors["col_mean"] = entry["col_mean"].astype(np.float64)
            tensors["col_std"] = entry["col_std"].astype(np.float64)
            tensors["train_target_std"] = entry["train_target_std"].astype(np.float64)
            if int(entry.get("n_fut", 0)) > 0:
                tensors["fut_med"] = entry["fut_med"].astype(np.float64)
                tensors["fut_mean"] = entry["fut_mean"].astype(np.float64)
                tensors["fut_std"] = entry["fut_std"].astype(np.float64)
            _save_safetensors(wpath, tensors, metadata={"trainer": trainer, "kind": "torch_seq"})
            s_arch = entry.get("arch_cfg") or {}
            s_mono = s_arch.get("action_monotonicity")
            saved_cfg = {
                **config, "lookback": entry["lookback"], "n_targets": entry["n_targets"], "n_exog": entry["n_exog"],
                "n_fut": int(entry.get("n_fut", 0)),
                "per_series_standardized": bool(entry.get("per_series_standardized", False)),
                "local_scale_floor": bool(s_arch.get("local_scale_floor", False)),
                "context_conditioned_control": bool(s_arch.get("context_conditioned_control", False)),
                **({"n_exog_ctx": int(s_arch["n_exog_ctx"])} if s_arch.get("n_exog_ctx") else {}),
                "future_columns": list(entry.get("future_columns") or ()),
                "action_future_indices": list(entry.get("action_future_indices") or ()),
                "control_blind": bool(entry.get("control_blind", False)),
                "control_head_active": bool(entry.get("control_head_active", True)),
                "action_policy_enforced": seq_policy_enforced,
                "blinded_future_indices": list(entry.get("blinded_future_indices") or ()),
                "targets": entry["targets"], "horizons": entry["horizons"],
                "regime_key": single_regime_key,
                **({"step_seconds": single_step_sec} if single_step_sec is not None else {}),
                "predict_residuals": bool(entry.get("predict_residuals", True)),
                "season_steps": int(entry.get("season_steps", 1)),
                "use_seasonal": entry.get("use_seasonal"),
            }
            if s_mono is not None:
                saved_cfg["action_monotonicity"] = s_mono
            else:
                saved_cfg.pop("action_monotonicity", None)
        actual_dev = str(entry.get("device") or ("cpu" if entry["kind"] == "builtin_seq" else device))
        saved_metrics = {
            k: v
            for k, v in (entry.get("metrics") or {}).items()
            if not (isinstance(v, (float, np.floating)) and not math.isfinite(float(v)))
        }
        saved_metrics.setdefault("device_used", actual_dev)
        saved_metrics["action_policy_enforced"] = seq_policy_enforced
        saved_metrics["compiled_policy_proof"] = seq_proof_dict
        return {
            "weights_path": str(wpath), "weights_filename": wpath.name,
            "config": saved_cfg, "metrics": saved_metrics,
            "action_policy_enforced": seq_policy_enforced,
            "compiled_policy_proof": seq_proof_dict,
            "backend": entry.get("backend", trainer), "device_used": actual_dev,
        }

    if "X_train" not in arrays or "y_train" not in arrays:
        raise ValueError("tabular standalone training requires 'X_train' and 'y_train' arrays")

    x_train_raw = np.asarray(arrays["X_train"])
    n_tab_input_features = int(x_train_raw.shape[1]) if x_train_raw.ndim >= 2 else 1

    def _stamp_tabular_result(
        res_obj: dict[str, Any],
        *,
        entry_obj: Mapping[str, Any] | None = None,
        is_constant: bool = False,
    ) -> dict[str, Any]:
        cfg_m = dict(res_obj.get("config") or {})
        met_m = dict(res_obj.get("metrics") or {})
        # Build CompiledPolicyProof strictly from fitted estimator output (`entry_obj`/`is_constant`),
        # NEVER from echoed request `config` keys.
        proof = _policy_contract.build_tabular_policy_proof(
            config,
            trainer=str(trainer),
            entry_obj=entry_obj,
            is_constant=is_constant,
            n_input_features=n_tab_input_features,
        )
        proof_dict = proof.to_dict()
        enf = _compute_tabular_policy_enforced(
            config,
            cfg_m,
            met_m,
            entry_obj=entry_obj,
            is_constant=is_constant,
            n_input_features=n_tab_input_features,
            compiled_policy_proof=proof,
        )
        cfg_m["action_policy_enforced"] = enf
        met_m["action_policy_enforced"] = enf
        met_m["compiled_policy_proof"] = proof_dict
        res_obj["config"] = cfg_m
        res_obj["metrics"] = met_m
        res_obj["action_policy_enforced"] = enf
        res_obj["compiled_policy_proof"] = proof_dict
        return res_obj

    def _save_constant_tabular(
        values: Sequence[float],
        *,
        was_1d_flag: bool,
        kept_cols_val: list[list[int]] | None,
        backend_name: str,
    ) -> dict[str, Any]:
        wpath_c = output_dir / "weights.safetensors"
        tensors_c = {
            "constant_values": np.asarray([float(v) for v in values], dtype=np.float64),
            "was_1d": np.array([1 if was_1d_flag else 0], dtype=np.int64),
        }
        _save_safetensors(wpath_c, tensors_c, metadata={"trainer": trainer, "kind": "constant_tabular"})
        return _stamp_tabular_result(
            {
                "weights_path": str(wpath_c),
                "weights_filename": wpath_c.name,
                "config": {
                    **dict(config),
                    **({"kept_cols": kept_cols_val} if kept_cols_val is not None else {}),
                },
                "metrics": {"device_used": "cpu"},
                "backend": backend_name,
                "device_used": "cpu",
            },
            is_constant=True,
        )

    raw_tab_slices = series_slices if series_slices is not None else config.get("series_slices")
    if trainer in ("tabm", "realmlp"):
        # Always use the pickle-free PyTorch SafeTensors backend for standalone artifacts even when pytabkit is present.
        aligned_tab_slices = _align_series_slices_to_y(raw_tab_slices, arrays["y_train"])
        x_prep, y_prep, was_1d_tab = _prepare_tabular_xy(arrays["X_train"], arrays["y_train"], seed)
        raw_mono = config.get("action_monotonicity")
        raw_act_idx = config.get("action_feature_indices")
        mono_parsed = (
            _parse_action_monotonicity(raw_mono, x_prep.shape[1], y_prep.shape[1], col_indices=raw_act_idx)
            if raw_mono is not None
            else None
        )
        if (
            bool(config.get("control_blind", False))
            and isinstance(raw_act_idx, Sequence)
            and not isinstance(raw_act_idx, (str, bytes))
        ):
            cb_cols_tab = [int(i) for i in raw_act_idx if 0 <= int(i) < x_prep.shape[1]]
            if cb_cols_tab:
                if mono_parsed is None:
                    sign_cbt = np.zeros((x_prep.shape[1], y_prep.shape[1]), dtype=np.float32)
                    cons_cbt = np.zeros((x_prep.shape[1], y_prep.shape[1]), dtype=bool)
                else:
                    sign_cbt = mono_parsed[0].copy()
                    cons_cbt = mono_parsed[1].copy()
                sign_cbt[cb_cols_tab, :] = 0.0
                cons_cbt[cb_cols_tab, :] = True
                mono_parsed = (sign_cbt, cons_cbt)
        kept_cols_tab: list[list[int]] | None = None
        mono_vecs_tab: list[list[int]] | None = None
        if mono_parsed is not None:
            sign_np, cons_np = mono_parsed
            kept_cols_tab = [
                [j for j in range(x_prep.shape[1]) if not (bool(cons_np[j, col]) and float(sign_np[j, col]) == 0.0)]
                for col in range(y_prep.shape[1])
            ]
            mono_vecs_tab = [
                [round(float(sign_np[j, col])) if bool(cons_np[j, col]) else 0 for j in kept_cols_tab[col]]
                for col in range(y_prep.shape[1])
            ]
        clean_pt_cfg = {
            k: v
            for k, v in config.items()
            if k not in ("action_monotonicity", "action_feature_indices", "series_slices")
        }
        pt_defaults = _REALMLP_STANDALONE_DEFAULTS if trainer == "realmlp" else _TABM_STANDALONE_DEFAULTS
        pt_cfg = {**pt_defaults, **clean_pt_cfg}
        slices_kw: dict[str, Any] = {"series_slices": aligned_tab_slices} if aligned_tab_slices else {}

        if kept_cols_tab is not None and any(len(kc) != x_prep.shape[1] for kc in kept_cols_tab):
            if all(not kc for kc in kept_cols_tab):
                const_vals = [float(np.mean(y_prep[:, col])) for col in range(y_prep.shape[1])]
                return _save_constant_tabular(
                    const_vals,
                    was_1d_flag=was_1d_tab,
                    kept_cols_val=kept_cols_tab,
                    backend_name=f"pytorch_{trainer}:cpu",
                )
            if kept_cols_tab[0] and all(kc == kept_cols_tab[0] for kc in kept_cols_tab):
                one_pt_cfg = _remap_tabm_policy_config_for_kept_cols(
                    pt_cfg, kept_cols_tab[0], x_prep.shape[1]
                )
                if mono_vecs_tab is not None and any(v != 0 for mv in mono_vecs_tab for v in mv):
                    one_pt_cfg["monotone_signs"] = np.asarray(mono_vecs_tab, dtype=np.int64).T.tolist()
                    # Avoid double-firing mono_linear + pt_mono_weight when explicit monotone_signs is compiled.
                    one_pt_cfg.pop("per_target_monotone_signs", None)
                entry = _fit_pytorch_tabm(
                    x_prep[:, kept_cols_tab[0]],
                    y_prep[:, 0] if was_1d_tab else y_prep,
                    device=device,
                    seed=seed,
                    config=one_pt_cfg,
                    **slices_kw,
                )
                entry["kept_cols"] = kept_cols_tab
                entry["backend"] = f"pytorch_{trainer}:{entry.get('device') or device}"
            else:
                models_pt: list[Any] = []
                active_pt_cols = [col for col in range(y_prep.shape[1]) if kept_cols_tab[col]]
                pt_total_budget = _resolve_max_seconds(pt_cfg) if len(active_pt_cols) > 1 else None
                pt_loop_start = time.monotonic()
                pt_done = 0
                for col in range(y_prep.shape[1]):
                    kcols = kept_cols_tab[col]
                    if not kcols:
                        models_pt.append(_ConstantTabularPredictor(float(np.mean(y_prep[:, col]))))
                        continue
                    sub_cfg = (
                        _config_with_shared_budget(
                            pt_cfg, pt_total_budget, pt_loop_start, len(active_pt_cols) - pt_done
                        )
                        if pt_total_budget is not None
                        else dict(pt_cfg)
                    )
                    sub_cfg = _remap_tabm_policy_config_for_kept_cols(sub_cfg, kcols, x_prep.shape[1])
                    if mono_vecs_tab is not None and any(v != 0 for v in mono_vecs_tab[col]):
                        sub_cfg = {**sub_cfg, "monotone_signs": list(mono_vecs_tab[col])}
                        sub_cfg.pop("per_target_monotone_signs", None)
                    pt_done += 1
                    sub_entry = _fit_pytorch_tabm(
                        x_prep[:, kcols],
                        y_prep[:, col],
                        device=device,
                        seed=seed + col,
                        config=sub_cfg,
                        **slices_kw,
                    )
                    models_pt.append(sub_entry)
                eff_pt_dev = next(
                    (str(m["device"]) for m in models_pt if isinstance(m, Mapping) and m.get("device")),
                    device,
                )
                entry = {
                    "kind": "pytorch_tabm_multi",
                    "models": models_pt,
                    "was_1d": was_1d_tab,
                    "kept_cols": kept_cols_tab,
                    "device": eff_pt_dev,
                    "backend": f"pytorch_{trainer}:{eff_pt_dev}",
                }
        else:
            all_pt_cfg = dict(pt_cfg)
            if mono_vecs_tab is not None and any(v != 0 for mv in mono_vecs_tab for v in mv):
                all_pt_cfg["monotone_signs"] = np.asarray(mono_vecs_tab, dtype=np.int64).T.tolist()
                all_pt_cfg.pop("per_target_monotone_signs", None)
            entry = _fit_pytorch_tabm(
                x_prep,
                y_prep[:, 0] if was_1d_tab else y_prep,
                device=device,
                seed=seed,
                config=all_pt_cfg,
                **slices_kw,
            )
            if kept_cols_tab is not None:
                entry["kept_cols"] = kept_cols_tab
            entry["backend"] = f"pytorch_{trainer}:{entry.get('device') or device}"
    else:
        if trainer in ("lightgbm", "xgboost", "catboost"):
            y_check = np.asarray(arrays["y_train"], dtype=np.float64)
            if y_check.ndim == 2 and y_check.shape[1] > 1:
                raw_mono_g = config.get("action_monotonicity")
                all_zero_masked = False
                if raw_mono_g is not None:
                    with contextlib.suppress(Exception):
                        x_chk = np.asarray(arrays["X_train"], dtype=np.float64)
                        n_c_chk = 1 if x_chk.ndim == 1 else int(x_chk.shape[1])
                        sm_g, cm_g = _parse_action_monotonicity(
                            raw_mono_g, n_c_chk, int(y_check.shape[1]), col_indices=config.get("action_feature_indices")
                        )
                        all_zero_masked = bool(np.all(cm_g & (sm_g == 0.0)))
                if not all_zero_masked:
                    raise ValueError(
                        f"trainer {trainer!r} ({trainer}) cannot be saved to a pickle-free standalone format for "
                        f"{int(y_check.shape[1])} outputs; use single-target GBDT, tabm, builtin_ridge_mlp, "
                        "or a sequence trainer"
                    )
        entry = _fit_tabular_estimator(
            trainer,
            arrays["X_train"],
            arrays["y_train"],
            device=device,
            config=config,
            seed=seed,
            **({"series_slices": raw_tab_slices} if raw_tab_slices else {}),
        )
    ekind = entry["kind"]
    if ekind == "builtin_ridge_mlp":
        wpath = output_dir / "weights.safetensors"
        _save_safetensors(wpath, entry["model"].tensors, metadata={"trainer": trainer, "kind": "builtin_ridge_mlp"})
        saved_metrics = {**dict(entry.get("metrics") or {}), "device_used": "cpu"}
        return _stamp_tabular_result(
            {
                "weights_path": str(wpath), "weights_filename": wpath.name,
                "config": {
                    **dict(config),
                    **({"kept_cols": entry["kept_cols"]} if entry.get("kept_cols") is not None else {}),
                },
                "metrics": saved_metrics, "backend": entry["backend"], "device_used": "cpu",
            },
            entry_obj=entry,
        )
    if trainer == "builtin_ridge_mlp" and ekind == "sk_multi":
        models_rm = list(entry.get("models") or ())
        was_1d_rm = bool(entry.get("was_1d", len(models_rm) == 1))
        kept_cols_rm = entry.get("kept_cols")
        if models_rm and all(isinstance(m, _ConstantTabularPredictor) for m in models_rm):
            return _save_constant_tabular(
                [m.value for m in models_rm],
                was_1d_flag=was_1d_rm,
                kept_cols_val=kept_cols_rm,
                backend_name=str(entry.get("backend") or "numpy_ridge_mlp"),
            )
        if len(models_rm) == 1 and isinstance(models_rm[0], BuiltinRidgeMLPModel):
            wpath = output_dir / "weights.safetensors"
            tensors_rm = dict(models_rm[0].tensors)
            tensors_rm["is_1d"] = np.array([1 if was_1d_rm else 0], dtype=np.int64)
            _save_safetensors(wpath, tensors_rm, metadata={"trainer": trainer, "kind": "builtin_ridge_mlp"})
            return _stamp_tabular_result(
                {
                    "weights_path": str(wpath), "weights_filename": wpath.name,
                    "config": {
                        **dict(config),
                        **({"kept_cols": kept_cols_rm} if kept_cols_rm is not None else {}),
                    },
                    "metrics": {**dict(entry.get("metrics") or {}), "device_used": "cpu"},
                    "backend": str(entry.get("backend") or "numpy_ridge_mlp"),
                    "device_used": "cpu",
                },
                entry_obj=entry,
            )
        if models_rm and all(isinstance(m, (BuiltinRidgeMLPModel, _ConstantTabularPredictor)) for m in models_rm):
            wpath = output_dir / "weights.safetensors"
            all_tensors_rm: dict[str, np.ndarray] = {
                "was_1d": np.array([1 if was_1d_rm else 0], dtype=np.int64),
            }
            for col_i, mdl_i in enumerate(models_rm):
                if isinstance(mdl_i, _ConstantTabularPredictor):
                    all_tensors_rm[f"col.{col_i}.constant_value"] = np.array([mdl_i.value], dtype=np.float64)
                else:
                    for tk, tv in mdl_i.tensors.items():
                        all_tensors_rm[f"col.{col_i}.{tk}"] = tv
            _save_safetensors(
                wpath, all_tensors_rm, metadata={"trainer": trainer, "kind": "builtin_ridge_mlp_multi"}
            )
            return _stamp_tabular_result(
                {
                    "weights_path": str(wpath), "weights_filename": wpath.name,
                    "config": {
                        **dict(config),
                        "n_outputs": len(models_rm),
                        **({"kept_cols": kept_cols_rm} if kept_cols_rm is not None else {}),
                    },
                    "metrics": {**dict(entry.get("metrics") or {}), "device_used": "cpu"},
                    "backend": str(entry.get("backend") or "numpy_ridge_mlp"),
                    "device_used": "cpu",
                },
                entry_obj=entry,
            )
    if ekind == "pytorch_tabm":
        wpath = output_dir / "weights.safetensors"
        tensors = {f"state.{k}": v.detach().cpu().numpy() for k, v in entry["net"].state_dict().items()}
        tensors["med"] = entry["med"].astype(np.float64)
        tensors["mean"] = entry["mean"].astype(np.float64)
        tensors["std"] = entry["std"].astype(np.float64)
        tensors["y_mean"] = entry["y_mean"].astype(np.float64)
        tensors["y_std"] = entry["y_std"].astype(np.float64)
        tensors["was_1d"] = np.array([1 if entry["was_1d"] else 0], dtype=np.int64)
        _save_safetensors(wpath, tensors, metadata={"trainer": trainer, "kind": "pytorch_tabm"})
        actual_dev = str(entry.get("device") or device)
        saved_metrics = {**dict(entry.get("metrics") or {}), "device_used": actual_dev}
        return _stamp_tabular_result(
            {
                "weights_path": str(wpath), "weights_filename": wpath.name,
                "config": {
                    **dict(config),
                    "arch_cfg": entry["arch_cfg"],
                    **({"kept_cols": entry["kept_cols"]} if entry.get("kept_cols") is not None else {}),
                },
                "metrics": saved_metrics,
                "backend": entry["backend"], "device_used": actual_dev,
            },
            entry_obj=entry,
        )
    if ekind == "pytorch_tabm_multi":
        wpath = output_dir / "weights.safetensors"
        models_pt = list(entry.get("models") or ())
        all_tensors_pt: dict[str, np.ndarray] = {
            "was_1d": np.array([1 if entry.get("was_1d") else 0], dtype=np.int64),
        }
        col_arch_cfgs: list[dict[str, Any] | None] = []
        actual_dev = str(entry.get("device") or device)
        for col_i, sub in enumerate(models_pt):
            if isinstance(sub, _ConstantTabularPredictor):
                all_tensors_pt[f"col.{col_i}.constant_value"] = np.array([sub.value], dtype=np.float64)
                col_arch_cfgs.append(None)
            else:
                pfx = f"col.{col_i}."
                for k, v in sub["net"].state_dict().items():
                    all_tensors_pt[f"{pfx}state.{k}"] = v.detach().cpu().numpy()
                all_tensors_pt[f"{pfx}med"] = sub["med"].astype(np.float64)
                all_tensors_pt[f"{pfx}mean"] = sub["mean"].astype(np.float64)
                all_tensors_pt[f"{pfx}std"] = sub["std"].astype(np.float64)
                all_tensors_pt[f"{pfx}y_mean"] = sub["y_mean"].astype(np.float64)
                all_tensors_pt[f"{pfx}y_std"] = sub["y_std"].astype(np.float64)
                all_tensors_pt[f"{pfx}was_1d"] = np.array([1 if sub["was_1d"] else 0], dtype=np.int64)
                col_arch_cfgs.append(dict(sub["arch_cfg"]))
                actual_dev = str(sub.get("device") or actual_dev)
        _save_safetensors(wpath, all_tensors_pt, metadata={"trainer": trainer, "kind": "pytorch_tabm_multi"})
        return _stamp_tabular_result(
            {
                "weights_path": str(wpath), "weights_filename": wpath.name,
                "config": {
                    **dict(config),
                    "n_outputs": len(models_pt),
                    "col_arch_cfgs": col_arch_cfgs,
                    **({"kept_cols": entry["kept_cols"]} if entry.get("kept_cols") is not None else {}),
                },
                "metrics": {**dict(entry.get("metrics") or {}), "device_used": actual_dev},
                "backend": entry["backend"], "device_used": actual_dev,
            },
            entry_obj=entry,
        )
    if ekind in ("lightgbm", "xgboost", "catboost"):
        gbdt_models = list(entry.get("models") or ())
        if gbdt_models and all(isinstance(m, _ConstantTabularPredictor) for m in gbdt_models):
            return _save_constant_tabular(
                [m.value for m in gbdt_models],
                was_1d_flag=bool(entry.get("was_1d", len(gbdt_models) == 1)),
                kept_cols_val=entry.get("kept_cols"),
                backend_name=ekind,
            )
    if len(entry.get("models") or ()) == 1 and ekind in ("lightgbm", "xgboost", "catboost"):
        ext = {"lightgbm": "model.lgb", "xgboost": "model.ubj", "catboost": "model.cbm"}[ekind]
        wpath = output_dir / ext
        mdl = entry["models"][0]
        if ekind == "lightgbm":
            mdl.booster_.save_model(str(wpath))
        elif ekind == "catboost":
            mdl.save_model(str(wpath), format="cbm")
        else:
            mdl.save_model(str(wpath))
        return _stamp_tabular_result(
            {
                "weights_path": str(wpath), "weights_filename": wpath.name,
                "config": {
                    **dict(config),
                    **({"kept_cols": entry["kept_cols"]} if entry.get("kept_cols") is not None else {}),
                },
                "metrics": {**dict(entry.get("metrics") or {}), "device_used": "cpu"},
                "backend": ekind, "device_used": "cpu",
            },
            entry_obj=entry,
        )

    raise ValueError(
        f"trainer {trainer!r} ({ekind}) cannot be saved to a pickle-free standalone format for "
        f"{len(entry.get('models', []))} outputs; use single-target GBDT, tabm, builtin_ridge_mlp, or sequence trainer"
    )


def _select_artifact_forecasts(
    fc: np.ndarray,
    trained_targets: Sequence[str],
    trained_horizons: Sequence[int],
    spec: Mapping[str, Any] | None,
) -> tuple[np.ndarray, list[str], list[int]]:
    arr = np.asarray(fc, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    t_trained = [str(t) for t in trained_targets]
    h_trained = [int(h) for h in trained_horizons]

    req_h_raw = (spec or {}).get("horizons")
    if req_h_raw:
        req_h = [int(h) for h in req_h_raw]
        h_index = {h: idx for idx, h in enumerate(h_trained)}
        missing_h = [h for h in req_h if h not in h_index]
        if missing_h:
            raise ValueError(
                f"requested horizon(s) {missing_h} are not present in trained artifact horizons {h_trained}"
            )
        arr = arr[:, [h_index[h] for h in req_h]]
        out_horizons = req_h
    else:
        out_horizons = list(h_trained)

    req_t_raw = (spec or {}).get("targets")
    if req_t_raw:
        req_t = [str(t) for t in req_t_raw]
        t_index = {t: idx for idx, t in enumerate(t_trained)}
        if t_trained and all(t in t_index for t in req_t):
            arr = arr[[t_index[t] for t in req_t], :]
            out_targets = req_t
        elif len(req_t) <= arr.shape[0]:
            arr = arr[: len(req_t), :]
            out_targets = req_t
        elif arr.shape[0] == 1 and t_trained == ["y"] and len(req_t) > 1:
            raise ValueError(
                f"channel-independent sequence artifact produced 1 target ('y') but spec requested "
                f"{len(req_t)} targets {req_t}; supply raw history with columns/spec for multi-target inference"
            )
        else:
            out_targets = t_trained or [f"target_{i}" for i in range(arr.shape[0])]
    else:
        out_targets = t_trained or [f"target_{i}" for i in range(arr.shape[0])]
    return arr, out_targets, out_horizons


def _as_2d_predict_x(raw: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    return arr[None, :] if arr.ndim == 1 else arr


def _load_torch_state_dict(net: Any, tensors: Mapping[str, np.ndarray]) -> Any:
    import torch  # type: ignore[import-not-found]

    state = {
        k[len("state.") :]: torch.from_numpy(v.copy())
        for k, v in tensors.items()
        if k.startswith("state.")
    }
    expected_keys = set(net.state_dict().keys())
    missing = expected_keys - set(state.keys())
    unexpected = set(state.keys()) - expected_keys
    # Backward-compatible loading for legacy checkpoints saved before exog_proj, fut_linear,
    # or RevIN train_target_std existed.
    legacy_zero_keys = {
        k
        for k in missing
        if k.startswith(("exog_proj.", "base.exog_proj."))
        or k in ("exog_scale", "base.exog_scale", "fut_linear.weight")
    }
    legacy_keep_buffers = {
        k for k in missing if k in ("revin.train_target_std", "base.revin.train_target_std")
    }
    if missing and not unexpected and missing == (legacy_zero_keys | legacy_keep_buffers):
        net.load_state_dict(state, strict=False)
        with torch.no_grad():
            for name, param in net.named_parameters():
                if name in legacy_zero_keys:
                    param.zero_()
    else:
        net.load_state_dict(state)
    net.eval()
    return net


_ONNX_TYPE_TO_NP: dict[str, Any] = {
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
    "tensor(float16)": np.float16,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(int16)": np.int16,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(bool)": np.bool_,
}


def _resolve_onnx_feed(
    input_specs: Sequence[tuple[str, str, list[Any]]],
    arrays: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], bool]:
    if not input_specs:
        return {}, False
    if not arrays:
        raise ValueError("ONNX inference requires at least one input array")
    past_aliases = ("X_test", "history_tail", "history", "x", "x_past", "past", "input", "inputs", "payload")
    future_aliases = ("future", "future_known", "future_covariates", "x_future", "known_future")
    used_keys: set[str] = set()
    feed: dict[str, np.ndarray] = {}
    added_batch = False

    def _pick_key(inp_name: str, is_single: bool) -> str | None:
        if inp_name in arrays and inp_name not in used_keys:
            return inp_name
        if is_single:
            for cand in past_aliases:
                if cand in arrays:
                    return cand
            return next(iter(arrays))
        lowered = inp_name.lower()
        if "fut" in lowered:
            for cand in future_aliases:
                if cand in arrays and cand not in used_keys:
                    return cand
        else:
            for cand in past_aliases:
                if cand in arrays and cand not in used_keys:
                    return cand
        for k in arrays:
            if k not in used_keys:
                return k
        return None

    is_single = len(input_specs) == 1
    for inp_name, inp_type, inp_shape in input_specs:
        chosen = _pick_key(inp_name, is_single)
        if chosen is None:
            raise ValueError(
                f"ONNX model requires input {inp_name!r}; provided array keys: {sorted(arrays)}"
            )
        used_keys.add(chosen)
        np_dt = _ONNX_TYPE_TO_NP.get(inp_type, np.float32)
        arr = np.asarray(arrays[chosen], dtype=np_dt)
        expected_rank = len(inp_shape)
        if expected_rank > 0 and arr.ndim == expected_rank - 1:
            arr = arr[None, ...]
            added_batch = True
        feed[inp_name] = np.ascontiguousarray(arr)
    return feed, added_batch


def _load_artifact_model_cached(
    weights_path: Path,
    manifest: Mapping[str, Any],
    device: str,
) -> dict[str, Any]:
    """Load an immutable artifact model once and keep it in an in-memory LRU cache inside the worker."""

    if manifest.get("model_def_file") or str(manifest.get("inference_track") or "").strip().lower() == "sandbox_py":
        raise PermissionError(
            "sandbox_py artifacts with model_def.py must execute in sandbox.confine_model_inference, "
            "never inside resident worker_main.py"
        )

    st = weights_path.stat()
    manifest_digest = str(manifest.get("digest") or "")
    cfg_sig = hashlib.sha256(
        json.dumps(
            _sanitize_json_value(manifest.get("config") or {}),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    cache_key = (
        str(weights_path),
        int(st.st_mtime_ns),
        int(st.st_size),
        int(st.st_ino),
        str(device),
        manifest_digest,
        cfg_sig,
    )
    cached = _ARTIFACT_MODEL_LRU.get(cache_key)
    if cached is not None:
        _ARTIFACT_MODEL_LRU.move_to_end(cache_key)
        return cached

    suffix = weights_path.suffix.lower()
    if suffix not in ALLOWED_WEIGHT_SUFFIXES:
        raise ValueError(f"forbidden artifact weight suffix {suffix!r}")
    trainer = str(manifest.get("trainer", ""))
    cfg = dict(manifest.get("config") or {})

    loaded: dict[str, Any]
    if suffix == ".safetensors":
        tensors, meta = _load_safetensors(weights_path)
        mkind = meta.get("kind", "")
        if mkind == "constant_tabular":
            loaded = {
                "kind": "constant_tabular",
                "device_used": "cpu",
                "constant_values": np.asarray(tensors["constant_values"], dtype=np.float64).reshape(-1),
                "was_1d": bool(int(tensors["was_1d"][0])) if "was_1d" in tensors else True,
            }
        elif mkind == "builtin_ridge_mlp_multi":
            n_out = int(cfg.get("n_outputs") or len(cfg.get("kept_cols") or ()))
            models_rm_loaded: list[Any] = []
            for col_i in range(n_out):
                pfx = f"col.{col_i}."
                if f"{pfx}constant_value" in tensors:
                    models_rm_loaded.append(_ConstantTabularPredictor(float(tensors[f"{pfx}constant_value"][0])))
                else:
                    ctensors = {k[len(pfx) :]: v for k, v in tensors.items() if k.startswith(pfx)}
                    models_rm_loaded.append(BuiltinRidgeMLPModel.from_tensors(ctensors))
            loaded = {
                "kind": "builtin_ridge_mlp_multi",
                "device_used": "cpu",
                "entry": {
                    "kind": "sk_multi",
                    "models": models_rm_loaded,
                    "was_1d": bool(int(tensors["was_1d"][0])) if "was_1d" in tensors else False,
                    **({"kept_cols": cfg["kept_cols"]} if cfg.get("kept_cols") is not None else {}),
                },
            }
        elif mkind == "builtin_ridge_mlp" or ("ridge_w" in tensors and "seq_meta" not in tensors):
            loaded = {
                "kind": "builtin_ridge_mlp",
                "device_used": "cpu",
                "model": BuiltinRidgeMLPModel.from_tensors(tensors),
                **({"kept_cols": cfg["kept_cols"]} if cfg.get("kept_cols") is not None else {}),
            }
        elif mkind == "builtin_seq_partitioned":
            loaded_bparts: list[dict[str, Any]] = []
            for pmeta in cfg.get("partitions") or ():
                p_idx = int(pmeta["index"])
                pfx = f"part.{p_idx}."
                ptensors = {k[len(pfx) :]: v for k, v in tensors.items() if k.startswith(pfx)}
                p_targets = list(pmeta.get("targets") or [])
                bmodel = BuiltinSequenceModel.from_tensors(
                    ptensors,
                    targets=p_targets or None,
                    future_columns=pmeta.get("future_columns") or None,
                )
                loaded_bparts.append({
                    "step": str(pmeta.get("step") or "").strip(),
                    "step_seconds": pmeta.get("step_seconds"),
                    "regime_key": str(pmeta.get("regime_key") or ""),
                    "season_steps": int(pmeta.get("season_steps", 1) or 1),
                    "is_seasonal": pmeta.get("is_seasonal"),
                    "has_segments": pmeta.get("has_segments"),
                    "trained_targets": list(bmodel.targets),
                    "trained_horizons": list(bmodel.horizons),
                    "model": bmodel,
                    "entry": {"col_med": bmodel.col_med},
                })
            if not loaded_bparts:
                raise ValueError("builtin_seq_partitioned artifact contains no partitions")
            loaded = {
                "kind": "builtin_seq_partitioned",
                "device_used": "cpu",
                "partitions": loaded_bparts,
            }
        elif mkind == "builtin_seq" or "seq_meta" in tensors:
            trained_targets = list(cfg.get("targets") or [])
            seq_model = BuiltinSequenceModel.from_tensors(
                tensors,
                targets=trained_targets or None,
                future_columns=cfg.get("future_columns") or None,
            )
            loaded = {"kind": "builtin_seq", "device_used": "cpu", "model": seq_model}
        elif mkind == "pytorch_tabm":
            import torch  # type: ignore[import-not-found]

            acfg = cfg["arch_cfg"]
            dev = torch.device(device)
            net = _load_torch_state_dict(
                _build_pytorch_tabm_net(
                    int(acfg["in_features"]), int(acfg["out_dim"]),
                    int(acfg["k_ensemble"]), int(acfg["hidden_dim"]), int(acfg["n_blocks"]),
                    monotone_signs=acfg.get("monotone_signs"),
                    input_mask=acfg.get("input_mask"),
                    target_onehot_indices=acfg.get("target_onehot_indices"),
                    per_target_input_masks=acfg.get("per_target_input_masks"),
                    per_target_monotone_signs=acfg.get("per_target_monotone_signs"),
                    oh_mean=acfg.get("oh_mean"),
                    oh_std=acfg.get("oh_std"),
                ).to(dev),
                tensors,
            )
            loaded = {
                "kind": "pytorch_tabm",
                "uses_torch": True,
                "device_used": _normalize_device_label(device) or "cpu",
                **({"kept_cols": cfg["kept_cols"]} if cfg.get("kept_cols") is not None else {}),
                "entry": {
                    "kind": "pytorch_tabm", "net": net, "device": device,
                    "med": tensors["med"], "mean": tensors["mean"], "std": tensors["std"],
                    "y_mean": tensors["y_mean"], "y_std": tensors["y_std"],
                    "was_1d": bool(int(tensors["was_1d"][0])),
                },
            }
        elif mkind == "pytorch_tabm_multi":
            import torch  # type: ignore[import-not-found]

            dev = torch.device(device)
            col_arch_cfgs = list(cfg.get("col_arch_cfgs") or ())
            n_out = int(cfg.get("n_outputs") or len(col_arch_cfgs))
            models_pt_loaded: list[Any] = []
            for col_i in range(n_out):
                pfx = f"col.{col_i}."
                if f"{pfx}constant_value" in tensors:
                    models_pt_loaded.append(_ConstantTabularPredictor(float(tensors[f"{pfx}constant_value"][0])))
                else:
                    acfg_i = col_arch_cfgs[col_i]
                    ctensors = {k[len(pfx) :]: v for k, v in tensors.items() if k.startswith(pfx)}
                    net_i = _load_torch_state_dict(
                        _build_pytorch_tabm_net(
                            int(acfg_i["in_features"]), int(acfg_i["out_dim"]),
                            int(acfg_i["k_ensemble"]), int(acfg_i["hidden_dim"]), int(acfg_i["n_blocks"]),
                            monotone_signs=acfg_i.get("monotone_signs"),
                            input_mask=acfg_i.get("input_mask"),
                            target_onehot_indices=acfg_i.get("target_onehot_indices"),
                            per_target_input_masks=acfg_i.get("per_target_input_masks"),
                            per_target_monotone_signs=acfg_i.get("per_target_monotone_signs"),
                            oh_mean=acfg_i.get("oh_mean"),
                            oh_std=acfg_i.get("oh_std"),
                        ).to(dev),
                        ctensors,
                    )
                    models_pt_loaded.append({
                        "kind": "pytorch_tabm",
                        "net": net_i,
                        "device": device,
                        "med": ctensors["med"],
                        "mean": ctensors["mean"],
                        "std": ctensors["std"],
                        "y_mean": ctensors["y_mean"],
                        "y_std": ctensors["y_std"],
                        "was_1d": bool(int(ctensors["was_1d"][0])),
                    })
            has_torch_sub = any(isinstance(m, Mapping) for m in models_pt_loaded)
            loaded = {
                "kind": "pytorch_tabm_multi",
                "uses_torch": has_torch_sub,
                "device_used": (_normalize_device_label(device) or "cpu") if has_torch_sub else "cpu",
                "entry": {
                    "kind": "pytorch_tabm_multi",
                    "models": models_pt_loaded,
                    "was_1d": bool(int(tensors["was_1d"][0])) if "was_1d" in tensors else False,
                    **({"kept_cols": cfg["kept_cols"]} if cfg.get("kept_cols") is not None else {}),
                },
            }
        elif mkind == "torch_seq":
            import torch  # type: ignore[import-not-found]

            dev = torch.device(device)
            trained_targets = list(cfg.get("targets") or [])
            trained_horizons = [int(h) for h in (cfg.get("horizons") or [1])]
            n_targets_i = int(cfg["n_targets"])
            n_fut = int(cfg.get("n_fut", 0))
            pred_res = bool(cfg.get("predict_residuals", False))
            load_cfg = {**cfg, "predict_residuals": pred_res}
            raw_tstd = tensors.get("train_target_std")
            if raw_tstd is None and "col_std" in tensors:
                raw_tstd = np.asarray(tensors["col_std"], dtype=np.float64)[:n_targets_i]
            base_net = _build_torch_sequence_net(
                trainer, int(cfg["lookback"]), n_targets_i, int(cfg["n_exog"]),
                len(trained_horizons), load_cfg, horizons=trained_horizons, train_target_std=raw_tstd,
            )
            seq_net = (
                _wrap_torch_future_net(base_net, n_targets_i, n_fut, load_cfg, train_target_std=raw_tstd)
                if n_fut > 0
                else base_net
            )
            net = _load_torch_state_dict(seq_net.to(dev), tensors)
            loaded = {
                "kind": "torch_seq",
                "uses_torch": True,
                "device_used": _normalize_device_label(device) or "cpu",
                "trained_targets": trained_targets,
                "trained_horizons": trained_horizons,
                "entry": {
                    "kind": "torch_seq", "net": net, "device": device,
                    "targets": trained_targets, "horizons": trained_horizons,
                    "lookback": int(cfg["lookback"]), "n_targets": n_targets_i, "n_exog": int(cfg["n_exog"]),
                    "n_fut": n_fut,
                    "per_series_standardized": bool(cfg.get("per_series_standardized", False)),
                    "future_columns": list(cfg.get("future_columns") or ()),
                    "action_future_indices": list(cfg.get("action_future_indices") or ()),
                    "control_blind": bool(cfg.get("control_blind", False)),
                    "control_head_active": bool(cfg.get("control_head_active", True)),
                    "blinded_future_indices": list(cfg.get("blinded_future_indices") or ()),
                    "fut_med": tensors.get("fut_med", np.zeros(0, dtype=np.float64)),
                    "fut_mean": tensors.get("fut_mean", np.zeros(0, dtype=np.float64)),
                    "fut_std": tensors.get("fut_std", np.ones(0, dtype=np.float64)),
                    "train_target_std": (
                        np.asarray(raw_tstd, dtype=np.float64)
                        if raw_tstd is not None
                        else np.ones(n_targets_i, dtype=np.float64)
                    ),
                    "predict_residuals": pred_res,
                    "season_steps": int(cfg.get("season_steps", 1) or 1),
                    "use_seasonal": cfg.get("use_seasonal"),
                    "col_med": tensors["col_med"], "col_mean": tensors["col_mean"], "col_std": tensors["col_std"],
                },
            }
        elif mkind == "torch_seq_partitioned":
            import torch  # type: ignore[import-not-found]

            dev = torch.device(device)
            loaded_parts: list[dict[str, Any]] = []
            for pmeta in cfg.get("partitions") or ():
                p_idx = int(pmeta["index"])
                pfx = f"part.{p_idx}."
                ptensors = {k[len(pfx) :]: v for k, v in tensors.items() if k.startswith(pfx)}
                p_targets = list(pmeta.get("targets") or [])
                if str(pmeta.get("kind") or "") == "builtin_seq" or (
                    "seq_meta" in ptensors and "n_targets" not in pmeta
                ):
                    bmodel = BuiltinSequenceModel.from_tensors(
                        ptensors,
                        targets=p_targets or None,
                        future_columns=pmeta.get("future_columns") or None,
                    )
                    loaded_parts.append({
                        "kind": "builtin_seq",
                        "step": str(pmeta.get("step") or "").strip(),
                        "step_seconds": pmeta.get("step_seconds"),
                        "regime_key": str(pmeta.get("regime_key") or ""),
                        "season_steps": int(pmeta.get("season_steps", 1) or 1),
                        "is_seasonal": pmeta.get("is_seasonal"),
                        "has_segments": pmeta.get("has_segments"),
                        "trained_targets": list(bmodel.targets),
                        "trained_horizons": list(bmodel.horizons),
                        "model": bmodel,
                        "entry": {"col_med": bmodel.col_med},
                    })
                    continue
                p_horizons = [int(h) for h in (pmeta.get("horizons") or [1])]
                p_ntargets = int(pmeta["n_targets"])
                p_nfut = int(pmeta.get("n_fut", 0))
                p_pred_res = bool(pmeta.get("predict_residuals", True))
                p_cfg = {**cfg, **pmeta, "predict_residuals": p_pred_res}
                p_tstd = ptensors.get("train_target_std")
                if p_tstd is None and "col_std" in ptensors:
                    p_tstd = np.asarray(ptensors["col_std"], dtype=np.float64)[:p_ntargets]
                base_net = _build_torch_sequence_net(
                    trainer, int(pmeta["lookback"]), p_ntargets, int(pmeta["n_exog"]),
                    len(p_horizons), p_cfg, horizons=p_horizons, train_target_std=p_tstd,
                )
                seq_net = (
                    _wrap_torch_future_net(base_net, p_ntargets, p_nfut, p_cfg, train_target_std=p_tstd)
                    if p_nfut > 0
                    else base_net
                )
                net = _load_torch_state_dict(seq_net.to(dev), ptensors)
                loaded_parts.append({
                    "step": str(pmeta.get("step") or "").strip(),
                    "step_seconds": pmeta.get("step_seconds"),
                    "regime_key": str(pmeta.get("regime_key") or ""),
                    "season_steps": int(pmeta.get("season_steps", 1) or 1),
                    "is_seasonal": pmeta.get("is_seasonal"),
                    "has_segments": pmeta.get("has_segments"),
                    "trained_targets": p_targets,
                    "trained_horizons": p_horizons,
                    "entry": {
                        "kind": "torch_seq", "net": net, "device": device,
                        "targets": p_targets, "horizons": p_horizons,
                        "lookback": int(pmeta["lookback"]),
                        "n_targets": p_ntargets,
                        "n_exog": int(pmeta["n_exog"]),
                        "n_fut": p_nfut,
                        "per_series_standardized": bool(
                            pmeta.get("per_series_standardized", cfg.get("per_series_standardized", False))
                        ),
                        "future_columns": list(pmeta.get("future_columns") or ()),
                        "action_future_indices": list(pmeta.get("action_future_indices") or ()),
                        "control_blind": bool(pmeta.get("control_blind", cfg.get("control_blind", False))),
                        "control_head_active": bool(
                            pmeta.get("control_head_active", cfg.get("control_head_active", True))
                        ),
                        "blinded_future_indices": list(pmeta.get("blinded_future_indices") or ()),
                        "fut_med": ptensors.get("fut_med", np.zeros(0, dtype=np.float64)),
                        "fut_mean": ptensors.get("fut_mean", np.zeros(0, dtype=np.float64)),
                        "fut_std": ptensors.get("fut_std", np.ones(0, dtype=np.float64)),
                        "train_target_std": (
                            np.asarray(p_tstd, dtype=np.float64)
                            if p_tstd is not None
                            else np.ones(p_ntargets, dtype=np.float64)
                        ),
                        "predict_residuals": p_pred_res,
                        "season_steps": int(pmeta.get("season_steps", 1) or 1),
                        "use_seasonal": pmeta.get("use_seasonal"),
                        "col_med": ptensors["col_med"],
                        "col_mean": ptensors["col_mean"],
                        "col_std": ptensors["col_std"],
                    },
                })
            if not loaded_parts:
                raise ValueError("torch_seq_partitioned artifact contains no partitions")
            loaded = {
                "kind": "torch_seq_partitioned",
                "uses_torch": True,
                "device_used": _normalize_device_label(device) or "cpu",
                "partitions": loaded_parts,
            }
        else:
            raise ValueError(f"unrecognized SafeTensors artifact metadata kind={mkind!r}")
    elif suffix == ".onnx":
        import onnxruntime as ort  # type: ignore[import-not-found]

        sess_opts = ort.SessionOptions()
        raw_threads = os.environ.get("OMP_NUM_THREADS", "1").strip()
        n_threads = int(raw_threads) if raw_threads.isdigit() and int(raw_threads) > 0 else 1
        with contextlib.suppress(Exception):
            sess_opts.intra_op_num_threads = n_threads
            sess_opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        if (
            device == "cuda"
            and bool(cfg.get("onnx_use_cuda", False))
            and "CUDAExecutionProvider" in (ort.get_available_providers() or [])
        ):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        try:
            sess = ort.InferenceSession(str(weights_path), sess_options=sess_opts, providers=providers)
        except Exception:
            if providers != ["CPUExecutionProvider"]:
                sess = ort.InferenceSession(
                    str(weights_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
                )
            else:
                raise
        input_specs = [
            (str(inp.name), str(getattr(inp, "type", "tensor(float)")), list(getattr(inp, "shape", ()) or ()))
            for inp in sess.get_inputs()
        ]
        output_names = [str(out.name) for out in sess.get_outputs()]
        fschema = dict(manifest.get("feature_schema") or {})
        trained_targets = list(cfg.get("targets") or fschema.get("targets") or [])
        trained_horizons = [int(h) for h in (cfg.get("horizons") or fschema.get("horizons") or [])]
        active_provs = list(sess.get_providers()) if hasattr(sess, "get_providers") else list(providers)
        onnx_dev = "cuda" if any("CUDA" in str(p).upper() for p in active_provs) else "cpu"
        loaded = {
            "kind": "onnx",
            "device_used": onnx_dev,
            "session": sess,
            "inputs": input_specs,
            "outputs": output_names,
            "trained_targets": trained_targets,
            "trained_horizons": trained_horizons,
            "output_kind": str(cfg.get("output_kind") or ""),
            "output_layout": str(cfg.get("output_layout") or ""),
            "manifest_kind": str(manifest.get("kind") or ""),
        }
    elif suffix == ".lgb":
        import lightgbm as lgb  # type: ignore[import-not-found]

        loaded = {
            "kind": "lgb",
            "device_used": "cpu",
            "model": lgb.Booster(model_file=str(weights_path)),
            **({"kept_cols": cfg["kept_cols"]} if cfg.get("kept_cols") is not None else {}),
        }
    elif suffix == ".ubj":
        import xgboost as xgb  # type: ignore[import-not-found]

        reg = xgb.XGBRegressor()
        reg.load_model(str(weights_path))
        loaded = {
            "kind": "ubj",
            "device_used": "cpu",
            "model": reg,
            **({"kept_cols": cfg["kept_cols"]} if cfg.get("kept_cols") is not None else {}),
        }
    elif suffix == ".cbm":
        from catboost import CatBoostRegressor  # type: ignore[import-not-found]

        reg = CatBoostRegressor()
        reg.load_model(str(weights_path), format="cbm")
        loaded = {
            "kind": "cbm",
            "device_used": "cpu",
            "model": reg,
            **({"kept_cols": cfg["kept_cols"]} if cfg.get("kept_cols") is not None else {}),
        }
    elif suffix == ".npz":
        tensors = _load_npz(weights_path)
        if "ridge_w" in tensors:
            loaded = {
                "kind": "builtin_ridge_mlp",
                "device_used": "cpu",
                "model": BuiltinRidgeMLPModel.from_tensors(tensors),
                **({"kept_cols": cfg["kept_cols"]} if cfg.get("kept_cols") is not None else {}),
            }
        else:
            raise ValueError("npz artifact missing recognized model tensors")
    else:
        raise ValueError(f"unsupported artifact inference format {suffix!r}")

    _ARTIFACT_MODEL_LRU[cache_key] = loaded
    _ARTIFACT_MODEL_LRU.move_to_end(cache_key)
    evicted_torch = False
    while len(_ARTIFACT_MODEL_LRU) > _ARTIFACT_LRU_MAX:
        _, old_val = _ARTIFACT_MODEL_LRU.popitem(last=False)
        if old_val.get("uses_torch"):
            evicted_torch = True
    if evicted_torch:
        _clear_accelerator_cache()
    return loaded


_BUILTIN_TABULAR_ARTIFACT_KINDS = frozenset({
    "constant_tabular",
    "builtin_ridge_mlp",
    "builtin_ridge_mlp_multi",
    "pytorch_tabm",
    "pytorch_tabm_multi",
    "lgb",
    "ubj",
    "cbm",
})


def _should_featurize_tabular_artifact(
    arrays: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    spec: Mapping[str, Any] | None,
    history_columns: Sequence[str] | None,
) -> tuple[bool, np.ndarray | None]:
    """Decide whether a built-in tabular artifact call supplies raw history rather than pre-featurized ``X_test``."""

    if "X_test" in arrays:
        return False, None
    fschema = manifest.get("feature_schema")
    if not isinstance(fschema, Mapping) or not _tabular_features.has_tabular_feature_schema(fschema):
        return False, None
    for key in ("history_tail", "history", "values"):
        if key in arrays:
            return True, arrays[key]
    if "payload" in arrays:
        arr = np.asarray(arrays["payload"])
        if arr.ndim == 3 or bool(history_columns):
            return True, arr
        if isinstance(spec, Mapping) and bool(spec.get("targets")):
            exp_dim = fschema.get("feature_dim")
            spec_cols = [
                (c["name"] if isinstance(c, Mapping) and c.get("name") else str(c))
                for c in (spec.get("columns") or ())
            ]
            spec_targets = list(spec.get("targets") or ())
            looks_prefeaturized = (
                arr.ndim == 2
                and isinstance(exp_dim, int)
                and exp_dim > 0
                and arr.shape[1] == exp_dim
                and len(spec_cols) != exp_dim
                and len(spec_targets) != exp_dim
            )
            if not looks_prefeaturized:
                return True, arr
    return False, None


def _run_builtin_tabular_prediction(loaded: Mapping[str, Any], x_in: np.ndarray) -> np.ndarray:
    kind = loaded["kind"]
    if kind == "constant_tabular":
        x_2d = _as_2d_predict_x(x_in)
        n_rows = x_2d.shape[0]
        vals = loaded["constant_values"]
        return (
            np.full((n_rows,), float(vals[0]), dtype=np.float64)
            if loaded.get("was_1d", True)
            else np.broadcast_to(vals[None, :], (n_rows, vals.size)).copy()
        )
    if kind in ("builtin_ridge_mlp_multi", "pytorch_tabm_multi"):
        return _predict_tabular_entry(loaded["entry"], x_in)
    if kind == "builtin_ridge_mlp":
        x_use = x_in
        kept_cols = loaded.get("kept_cols")
        if kept_cols and isinstance(kept_cols, list) and kept_cols[0]:
            x_use = _as_2d_predict_x(x_use)[:, kept_cols[0]]
        return np.asarray(loaded["model"].predict(x_use), dtype=np.float64)
    if kind == "pytorch_tabm":
        x_use = x_in
        kept_cols = loaded.get("kept_cols")
        if kept_cols and isinstance(kept_cols, list) and kept_cols[0]:
            x_use = _as_2d_predict_x(x_use)[:, kept_cols[0]]
        return np.asarray(_predict_tabular_entry(loaded["entry"], x_use), dtype=np.float64)
    if kind in ("lgb", "ubj", "cbm"):
        x_2d = _as_2d_predict_x(x_in)
        kept_cols = loaded.get("kept_cols")
        if kept_cols and isinstance(kept_cols, list) and kept_cols[0]:
            x_2d = x_2d[:, kept_cols[0]]
        return np.asarray(loaded["model"].predict(x_2d), dtype=np.float64)
    raise ValueError(f"unsupported tabular artifact kind {kind!r}")


_BUILTIN_SEQUENCE_ARTIFACT_KINDS = frozenset({
    "builtin_seq",
    "builtin_seq_partitioned",
    "torch_seq",
    "torch_seq_partitioned",
})


def _resolve_builtin_sequence_target_unit(
    loaded: Mapping[str, Any],
    spec: Mapping[str, Any] | None,
    *,
    hist_cols: int | None = None,
    has_segments: bool | None = None,
) -> dict[str, Any]:
    """Return active sequence runner metadata for partitioned or single sequence artifacts."""

    kind = str(loaded["kind"])
    if kind in ("builtin_seq_partitioned", "torch_seq_partitioned"):
        part = _select_partition_entry(
            loaded["partitions"], spec, n_cols=hist_cols, has_segments=has_segments
        )
        if part.get("kind") == "builtin_seq" or "model" in part:
            bmodel = part["model"]
            return {
                "runner": "builtin_seq",
                "model": bmodel,
                "trained_targets": list(part["trained_targets"]),
                "trained_horizons": list(part["trained_horizons"]),
                "expected_cols": int(bmodel.col_med.shape[0]),
                "expected_n_fut": int(bmodel.n_fut),
                "trained_future_columns": list(bmodel.future_columns),
                "lookback": int(bmodel.lookback),
                "season_steps": 1,
            }
        ent = part["entry"]
        return {
            "runner": "torch_seq",
            "entry": ent,
            "trained_targets": list(part["trained_targets"]),
            "trained_horizons": list(part["trained_horizons"]),
            "expected_cols": int(np.asarray(ent["col_med"]).shape[0]),
            "expected_n_fut": int(ent.get("n_fut", 0)),
            "trained_future_columns": list(ent.get("future_columns") or ()),
            "lookback": int(ent["lookback"]),
            "season_steps": int(ent.get("season_steps", 1) or 1),
        }
    if kind == "builtin_seq":
        bmodel = loaded["model"]
        return {
            "runner": "builtin_seq",
            "model": bmodel,
            "trained_targets": list(bmodel.targets),
            "trained_horizons": list(bmodel.horizons),
            "expected_cols": int(bmodel.col_med.shape[0]),
            "expected_n_fut": int(bmodel.n_fut),
            "trained_future_columns": list(bmodel.future_columns),
            "lookback": int(bmodel.lookback),
            "season_steps": 1,
        }
    ent = loaded["entry"]
    return {
        "runner": "torch_seq",
        "entry": ent,
        "trained_targets": list(loaded["trained_targets"]),
        "trained_horizons": list(loaded["trained_horizons"]),
        "expected_cols": int(np.asarray(ent["col_med"]).shape[0]),
        "expected_n_fut": int(ent.get("n_fut", 0)),
        "trained_future_columns": list(ent.get("future_columns") or ()),
        "lookback": int(ent["lookback"]),
        "season_steps": int(ent.get("season_steps", 1) or 1),
    }


def _run_builtin_sequence_artifact(
    loaded: Mapping[str, Any],
    manifest: Mapping[str, Any],
    raw_hist: np.ndarray,
    *,
    fut_arr: np.ndarray | None,
    seg_arr: np.ndarray | None,
    spec: Mapping[str, Any] | None,
    history_columns: Sequence[str] | None,
    future_columns: Sequence[str] | None,
    has_segments_override: bool | None = None,
    origin_valid_lengths: Sequence[int] | np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run built-in sequence inference with shared featurization, multi-target batching, and post-processing."""

    fschema = manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
    hist_np = np.asarray(raw_hist, dtype=np.float64)
    has_schema = _sequence_features.has_sequence_feature_schema(fschema)
    hist_n_cols = int(hist_np.shape[1]) if hist_np.ndim == 2 else None

    # For partitioned artifacts, match by (step, horizons) first when featurizing raw histories so
    # raw column width never biases partition selection.
    req_has_seg: bool | None = has_segments_override
    if req_has_seg is None and seg_arr is not None:
        seg_np = np.asarray(seg_arr)
        if origin_valid_lengths is not None and seg_np.ndim == 2:
            v_lens = np.asarray(origin_valid_lengths, dtype=np.int64).reshape(-1)
            unpadded = [
                seg_np[oi, -max(1, int(v_lens[oi])) :]
                for oi in range(min(int(seg_np.shape[0]), int(v_lens.size)))
            ]
            seg_flat = np.concatenate(unpadded) if unpadded else np.zeros(0, dtype=np.int64)
        else:
            seg_flat = seg_np.reshape(-1)
        if seg_flat.size > 0:
            req_has_seg = bool(np.any(seg_flat < 0)) or int(np.unique(seg_flat).size) > 1
    unit = _resolve_builtin_sequence_target_unit(
        loaded, spec, hist_cols=(None if has_schema else hist_n_cols), has_segments=req_has_seg
    )
    prebuilt = _sequence_features.is_prebuilt_sequence_payload(
        hist_np,
        feature_schema=fschema,
        expected_cols=unit["expected_cols"],
        trained_targets=unit["trained_targets"],
        trained_future_columns=unit["trained_future_columns"],
        fut_arr=fut_arr,
        spec=spec,
        history_columns=history_columns,
        future_columns=future_columns,
    )
    if prebuilt and has_schema and loaded["kind"] in ("builtin_seq_partitioned", "torch_seq_partitioned"):
        unit = _resolve_builtin_sequence_target_unit(
            loaded, spec, hist_cols=hist_n_cols, has_segments=req_has_seg
        )

    if prebuilt:
        seq_dev = (
            "cpu"
            if unit["runner"] == "builtin_seq"
            else (
                _normalize_device_label(unit["entry"].get("device"))
                or _normalize_device_label(loaded.get("device_used"))
                or "cpu"
            )
        )
        if unit["runner"] == "builtin_seq":
            fc_raw = unit["model"].predict(
                hist_np,
                future=fut_arr,
                future_columns=future_columns,
                segment_id=seg_arr,
            )
        else:
            fc_raw = _predict_sequence_entry(
                unit["entry"],
                hist_np,
                future=fut_arr,
                future_columns=future_columns,
                future_specs=(spec or {}).get("known_future_specs") if isinstance(spec, Mapping) else None,
                segment_id=seg_arr,
            )
        fc, out_targets, out_horizons = _select_artifact_forecasts(
            fc_raw, unit["trained_targets"], unit["trained_horizons"], spec
        )
        has_bounds = isinstance(spec, Mapping) and isinstance(spec.get("bounds"), Mapping) and bool(spec["bounds"])
        if has_schema or has_bounds:
            n_raw_c = hist_np.shape[1] if hist_np.ndim == 2 else 1
            n_lead = len(out_targets) if len(out_targets) <= n_raw_c else 0
            post_cols = (
                list(history_columns)
                if (history_columns and hist_np.ndim == 2 and len(history_columns) == n_raw_c)
                else [
                    *(out_targets if n_lead else []),
                    *[f"col_{i}" for i in range(n_lead, n_raw_c)],
                ]
            )
            fc = np.asarray(
                _tabular_features.apply_physical_postprocess(
                    fc,
                    hist_np,
                    spec=spec,
                    history_columns=post_cols or None,
                    segment_id=seg_arr,
                    target_layout="targets_first",
                    targets=out_targets,
                ),
                dtype=np.float64,
            )
        return {"forecasts": fc}, {
            "output_kind": "forecasts",
            "targets": out_targets,
            "horizons": out_horizons,
            "device": seq_dev,
            "device_used": seq_dev,
        }

    prep = _sequence_features.featurize_sequence_inference(
        hist_np,
        future=fut_arr,
        spec=spec,
        feature_schema=fschema,
        history_columns=history_columns,
        future_columns=future_columns,
        segment_id=seg_arr,
        origin_valid_lengths=origin_valid_lengths,
        trained_targets=unit["trained_targets"],
        trained_horizons=unit["trained_horizons"],
        trained_future_columns=unit["trained_future_columns"],
        expected_input_cols=unit["expected_cols"],
        expected_n_fut=unit["expected_n_fut"],
        lookback=unit["lookback"],
        season_steps=unit["season_steps"],
    )
    n_origins = int(prep["n_origins"])
    req_targets = list(prep["targets"])
    model_fcols = list(prep["model_future_columns"])
    n_req_t = len(req_targets)
    n_tr_h = len(unit["trained_horizons"])

    per_origin_fc: list[np.ndarray] = []
    out_targets: list[str] = list(req_targets)
    out_horizons: list[int] = list(prep["horizons"])

    if prep["channel_independent"]:
        flat_hists: list[np.ndarray] = []
        flat_futs: list[np.ndarray | None] = []
        flat_segs: list[np.ndarray | None] = []
        for oi in range(n_origins):
            for ti in range(n_req_t):
                flat_hists.append(prep["model_histories"][oi][ti])
                flat_futs.append(prep["model_futures"][oi])
                flat_segs.append(prep["model_segments"][oi])
        if unit["runner"] == "torch_seq":
            batched = _predict_torch_sequence_batch(
                unit["entry"],
                flat_hists,
                futures=flat_futs,
                future_columns=model_fcols,
                segment_ids=flat_segs,
            )
            # batched shape: (n_origins * n_req_t, 1, n_tr_h) -> (n_origins, n_req_t, n_tr_h)
            fc_all = batched[:, 0, :].reshape(n_origins, n_req_t, n_tr_h)
        else:
            rows_b = [
                np.asarray(
                    unit["model"].predict(
                        flat_hists[bi],
                        future=flat_futs[bi],
                        future_columns=model_fcols,
                        segment_id=flat_segs[bi],
                    ),
                    dtype=np.float64,
                ).reshape(-1)[:n_tr_h]
                for bi in range(len(flat_hists))
            ]
            fc_all = (
                np.asarray(rows_b, dtype=np.float64).reshape(n_origins, n_req_t, n_tr_h)
                if rows_b
                else np.zeros((n_origins, n_req_t, n_tr_h), dtype=np.float64)
            )
        for oi in range(n_origins):
            fc_sel, out_targets, out_horizons = _select_artifact_forecasts(
                fc_all[oi], req_targets, unit["trained_horizons"], spec
            )
            fc_post = np.asarray(
                _tabular_features.apply_physical_postprocess(
                    fc_sel,
                    prep["raw_histories"][oi],
                    spec=spec,
                    history_columns=prep["raw_history_columns"],
                    segment_id=prep["raw_segments"][oi],
                    target_layout="targets_first",
                    targets=out_targets,
                ),
                dtype=np.float64,
            )
            per_origin_fc.append(fc_post)
    else:
        if unit["runner"] == "torch_seq":
            fc_batch = _predict_torch_sequence_batch(
                unit["entry"],
                prep["model_histories"],
                futures=prep["model_futures"],
                future_columns=model_fcols,
                segment_ids=prep["model_segments"],
            )
            raw_list = [fc_batch[oi] for oi in range(n_origins)]
        else:
            raw_list = [
                np.asarray(
                    unit["model"].predict(
                        prep["model_histories"][oi],
                        future=prep["model_futures"][oi],
                        future_columns=model_fcols,
                        segment_id=prep["model_segments"][oi],
                    ),
                    dtype=np.float64,
                )
                for oi in range(n_origins)
            ]
        for oi in range(n_origins):
            fc_sel, out_targets, out_horizons = _select_artifact_forecasts(
                raw_list[oi], unit["trained_targets"], unit["trained_horizons"], spec
            )
            fc_post = np.asarray(
                _tabular_features.apply_physical_postprocess(
                    fc_sel,
                    prep["raw_histories"][oi],
                    spec=spec,
                    history_columns=prep["raw_history_columns"],
                    segment_id=prep["raw_segments"][oi],
                    target_layout="targets_first",
                    targets=out_targets,
                ),
                dtype=np.float64,
            )
            per_origin_fc.append(fc_post)

    seq_dev = (
        "cpu"
        if unit["runner"] == "builtin_seq"
        else (
            _normalize_device_label(unit["entry"].get("device"))
            or _normalize_device_label(loaded.get("device_used"))
            or "cpu"
        )
    )
    if n_origins == 1:
        return {"forecasts": per_origin_fc[0]}, {
            "output_kind": "forecasts",
            "targets": out_targets,
            "horizons": out_horizons,
            "device": seq_dev,
            "device_used": seq_dev,
        }
    pred_3d = np.transpose(np.stack(per_origin_fc, axis=0), (0, 2, 1)).copy()
    return {"predictions": pred_3d}, {
        "output_kind": "array",
        "targets": out_targets,
        "horizons": out_horizons,
        "layout": "batch_horizons_targets",
        "device": seq_dev,
        "device_used": seq_dev,
    }


def _mask_future_array_columns(
    fut_arr: np.ndarray | None,
    future_columns: Sequence[str] | None,
    mask_future_columns: Sequence[str] | None,
) -> np.ndarray | None:
    if fut_arr is None or not mask_future_columns:
        return fut_arr
    mask_set = {str(c).strip() for c in mask_future_columns if str(c).strip()}
    if not mask_set or not future_columns:
        return fut_arr
    col_list = [str(c) for c in future_columns]
    arr = np.asarray(fut_arr)
    if arr.ndim < 1 or arr.shape[-1] <= 0:
        return fut_arr
    idx_to_zero = [i for i, cname in enumerate(col_list) if cname in mask_set and i < arr.shape[-1]]
    if not idx_to_zero:
        return fut_arr
    masked = np.array(arr, dtype=np.float64, copy=True)
    for ci in idx_to_zero:
        masked[..., ci] = np.where(np.isfinite(masked[..., ci]), 0.0, masked[..., ci])
    return masked


def _predict_from_artifact(
    weights_path: Path,
    manifest: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    *,
    device: str,
    spec: Mapping[str, Any] | None = None,
    history_columns: Sequence[str] | None = None,
    future_columns: Sequence[str] | None = None,
    has_segments_override: bool | None = None,
    origin_valid_lengths: Sequence[int] | np.ndarray | None = None,
    mask_future_columns: Sequence[str] | None = None,
    control_mask: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    loaded = _load_artifact_model_cached(weights_path, manifest, device)
    kind = loaded["kind"]
    eff_fut_cols = (
        [str(c) for c in future_columns]
        if future_columns
        else ((spec or {}).get("known_future_columns") if isinstance(spec, Mapping) else None)
    )
    fut_arr = arrays.get("future") if "future" in arrays else arrays.get("future_covariates")

    def _pick_seq_history() -> np.ndarray:
        for key in ("history_tail", "history", "values"):
            if key in arrays:
                return arrays[key]
        return arrays.get("payload", next(iter(arrays.values())))

    if kind in _BUILTIN_TABULAR_ARTIFACT_KINDS:
        tab_dev = _normalize_device_label(loaded.get("device_used")) or (
            _normalize_device_label(device) if loaded.get("uses_torch") else "cpu"
        ) or "cpu"
        do_featurize, raw_hist = _should_featurize_tabular_artifact(arrays, manifest, spec, history_columns)
        if do_featurize and raw_hist is not None:
            fschema = manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
            x_feat, row_meta, meta_info = _tabular_features.featurize_tabular_inference(
                raw_hist,
                future=fut_arr,
                spec=spec,
                feature_schema=fschema,
                history_columns=history_columns,
                future_columns=eff_fut_cols,
                segment_id=arrays.get("segment_id"),
                origin_valid_lengths=origin_valid_lengths,
                control_mask=control_mask,
                mask_future_columns=mask_future_columns,
            )
            raw_pred = (
                _run_builtin_tabular_prediction(loaded, x_feat)
                if x_feat.shape[0] > 0
                else np.zeros(0, dtype=np.float64)
            )
            n_origins = int(meta_info["n_origins"])
            out_targets = list(meta_info["targets"])
            out_horizons = list(meta_info["horizons"])
            if n_origins == 1:
                fc_mat = _tabular_features.reconstruct_tabular_forecast_array(
                    raw_pred,
                    row_meta,
                    out_targets,
                    out_horizons,
                    n_origins=1,
                    spec=spec,
                    apply_postprocess=True,
                    layout="targets_first",
                )
                return {"forecasts": fc_mat}, {
                    "output_kind": "forecasts",
                    "targets": out_targets,
                    "horizons": out_horizons,
                    "device": tab_dev,
                    "device_used": tab_dev,
                }
            pred_3d = _tabular_features.reconstruct_tabular_forecast_array(
                raw_pred,
                row_meta,
                out_targets,
                out_horizons,
                n_origins=n_origins,
                spec=spec,
                apply_postprocess=True,
                layout="batch_horizons_targets",
            )
            return {"predictions": pred_3d}, {
                "output_kind": "array",
                "targets": out_targets,
                "horizons": out_horizons,
                "layout": "batch_horizons_targets",
                "device": tab_dev,
                "device_used": tab_dev,
            }
        x_in = arrays.get("X_test") if "X_test" in arrays else arrays.get("payload", next(iter(arrays.values())))
        return {"predictions": _run_builtin_tabular_prediction(loaded, x_in)}, {
            "output_kind": "array",
            "device": tab_dev,
            "device_used": tab_dev,
        }

    def _plan_control_mask_fanout(
        cm_raw: Mapping[str, Sequence[str]] | None,
        *,
        future_cols_in: Sequence[str],
        trained_targets_in: Sequence[str],
        require_forecast_for_fanout: bool,
        kind_label: str,
    ) -> list[tuple[tuple[str, ...], bool, list[str] | None]]:
        """Shared fail-closed per-target control_mask planner for built-in sequence and ONNX artifacts."""

        if not cm_raw:
            return [((), False, None)]
        _, norm_cm = _tabular_features.normalize_action_policy(None, cm_raw)
        if not norm_cm:
            return [((), False, None)]
        req_targets = [str(t) for t in ((spec or {}).get("targets") or trained_targets_in or ())]
        fcols_clean = [str(c) for c in future_cols_in if str(c).strip()]
        if not fcols_clean:
            all_empty_cm = all(len(v) == 0 for v in norm_cm.values())
            covers_all_cm = ("*" in norm_cm) or (bool(req_targets) and all(t in norm_cm for t in req_targets))
            if all_empty_cm and covers_all_cm:
                return [((), True, None)]
            raise ValueError(
                f"control_mask requires known future_columns (or spec['known_future_columns']) "
                f"for {kind_label} artifact inference"
            )
        froles = _tabular_features.task_future_roles(spec)
        action_cols: list[str] = []
        for fc_name in fcols_clean:
            raw_r = froles.get(fc_name, "")
            bucket = _tabular_features.canonical_role_bucket(raw_r)
            if bucket == "action" or (
                not raw_r
                and _tabular_features.canonical_role_bucket(fc_name) not in _SAFE_TSFM_CONTROL_BLIND_BUCKETS
            ):
                action_cols.append(fc_name)
        if not req_targets:
            if "*" in norm_cm:
                allowed_star = set(norm_cm["*"])
                dis_star = tuple(sorted(c for c in action_cols if c not in allowed_star))
                return [(dis_star, False, None)]
            raise ValueError(
                f"per-target control_mask requires spec['targets'] for {kind_label} artifact inference"
            )
        mg: dict[tuple[str, ...], list[str]] = {}
        for t_name in req_targets:
            if t_name in norm_cm:
                allowed = set(norm_cm[t_name])
                dis = tuple(sorted(c for c in action_cols if c not in allowed))
            elif "*" in norm_cm:
                allowed = set(norm_cm["*"])
                dis = tuple(sorted(c for c in action_cols if c not in allowed))
            else:
                dis = ()
            mg.setdefault(dis, []).append(t_name)
        if len(mg) == 1:
            only_dis = next(iter(mg))
            return [(only_dis, False, None)]
        if require_forecast_for_fanout:
            raise ValueError(
                f"per-target control_mask fan-out requires forecast output for {kind_label} artifact inference"
            )
        return [(dis, False, t_names) for dis, t_names in mg.items()]

    def _mask_all_future_array(arr_in: np.ndarray) -> np.ndarray:
        arr_out = np.asarray(arr_in).copy()
        if np.issubdtype(arr_out.dtype, np.floating):
            return np.where(np.isfinite(arr_out), 0.0, arr_out)
        arr_out[...] = 0
        return arr_out

    if kind in _BUILTIN_SEQUENCE_ARTIFACT_KINDS:
        masked_seq_fut = _mask_future_array_columns(fut_arr, eff_fut_cols, mask_future_columns)
        raw_hist_seq = _pick_seq_history()
        eff_fut_cols_seq = [str(c) for c in (eff_fut_cols or ())]
        if not eff_fut_cols_seq and isinstance(spec, Mapping):
            eff_fut_cols_seq = [
                str(e["name"])
                for e in (spec.get("known_future_specs") or ())
                if isinstance(e, Mapping) and e.get("name")
            ]
        seq_tr_targets = list(loaded.get("trained_targets") or ())
        if not seq_tr_targets and isinstance(manifest.get("config"), Mapping):
            seq_tr_targets = [str(t) for t in (manifest["config"].get("targets") or ())]
        seq_cm_groups = (
            _plan_control_mask_fanout(
                control_mask,
                future_cols_in=eff_fut_cols_seq,
                trained_targets_in=seq_tr_targets,
                require_forecast_for_fanout=False,
                kind_label="sequence",
            )
            if (control_mask and masked_seq_fut is not None)
            else [((), False, None)]
        )
        if len(seq_cm_groups) == 1:
            dis_0, mall_0, _ = seq_cm_groups[0]
            if masked_seq_fut is not None:
                if mall_0:
                    masked_seq_fut = _mask_all_future_array(masked_seq_fut)
                elif dis_0:
                    masked_seq_fut = _mask_future_array_columns(masked_seq_fut, eff_fut_cols_seq, dis_0)
            return _run_builtin_sequence_artifact(
                loaded,
                manifest,
                raw_hist_seq,
                fut_arr=masked_seq_fut,
                seg_arr=arrays.get("segment_id"),
                spec=spec,
                history_columns=history_columns,
                future_columns=eff_fut_cols_seq or eff_fut_cols,
                has_segments_override=has_segments_override,
                origin_valid_lengths=origin_valid_lengths,
            )
        comb_arr: np.ndarray | None = None
        comb_meta: dict[str, Any] = {}
        is_single_fc = False
        for dis_cols, mall_g, t_names_g in seq_cm_groups:
            if masked_seq_fut is None:
                sub_f = None
            elif mall_g:
                sub_f = _mask_all_future_array(masked_seq_fut)
            else:
                sub_f = _mask_future_array_columns(masked_seq_fut, eff_fut_cols_seq, dis_cols)
            sub_a, sub_m = _run_builtin_sequence_artifact(
                loaded,
                manifest,
                raw_hist_seq,
                fut_arr=sub_f,
                seg_arr=arrays.get("segment_id"),
                spec=spec,
                history_columns=history_columns,
                future_columns=eff_fut_cols_seq or eff_fut_cols,
                has_segments_override=has_segments_override,
                origin_valid_lengths=origin_valid_lengths,
            )
            comb_meta = sub_m
            sub_targets = [str(t) for t in (sub_m.get("targets") or ())]
            t_idx_map = {t_nm: i for i, t_nm in enumerate(sub_targets)}
            if "forecasts" in sub_a:
                is_single_fc = True
                arr_g = np.asarray(sub_a["forecasts"], dtype=np.float64)
                if comb_arr is None:
                    comb_arr = arr_g.copy()
                for tn_g in (t_names_g or ()):
                    ti_s = t_idx_map.get(tn_g)
                    if ti_s is not None and ti_s < comb_arr.shape[0] and ti_s < arr_g.shape[0]:
                        comb_arr[ti_s] = arr_g[ti_s]
            else:
                arr_g = np.asarray(sub_a["predictions"], dtype=np.float64)
                if comb_arr is None:
                    comb_arr = arr_g.copy()
                for tn_g in (t_names_g or ()):
                    ti_s = t_idx_map.get(tn_g)
                    if ti_s is not None and ti_s < comb_arr.shape[2] and ti_s < arr_g.shape[2]:
                        comb_arr[:, :, ti_s] = arr_g[:, :, ti_s]
        assert comb_arr is not None
        return ({"forecasts": comb_arr} if is_single_fc else {"predictions": comb_arr}), comb_meta

    if kind == "onnx":
        onnx_dev = _normalize_device_label(loaded.get("device_used")) or "cpu"
        onnx_cfg = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
        onnx_fschema = manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
        onnx_control_blind = bool(onnx_cfg.get("control_blind", False)) or bool(
            onnx_fschema.get("control_blind", False)
        )
        explicit_kind = loaded["output_kind"].lower()
        tr_targets = list(loaded["trained_targets"])
        tr_horizons = list(loaded["trained_horizons"])
        is_seq_forecast = explicit_kind == "forecasts" or (
            explicit_kind != "array"
            and (
                loaded["manifest_kind"].startswith("sequence")
                or (
                    bool(tr_targets)
                    and bool(tr_horizons)
                    and spec is not None
                    and bool(spec.get("targets"))
                )
            )
        )
        raw_fspecs = (spec or {}).get("known_future_specs") if isinstance(spec, Mapping) else None
        fspecs_seq = raw_fspecs if isinstance(raw_fspecs, Sequence) else None

        # Generalize ONNX future input detection beyond 5 hardcoded names: detect standard aliases,
        # explicit manifest future_input_names, any array key or ONNX graph input name containing 'fut'.
        _past_only_keys = frozenset({
            "X_test", "history_tail", "history", "values", "x", "x_past", "past", "segment_id", "payload"
        })
        explicit_fut_names: set[str] = set()
        for src_m in (onnx_cfg, onnx_fschema):
            raw_fn = src_m.get("future_input_names")
            if isinstance(raw_fn, str) and raw_fn.strip():
                explicit_fut_names.add(raw_fn.strip())
            elif isinstance(raw_fn, Sequence) and not isinstance(raw_fn, (str, bytes)):
                explicit_fut_names.update(str(x).strip() for x in raw_fn if str(x).strip())
        fut_keys_set: set[str] = set()
        for k in arrays:
            ks = str(k)
            if ks in _past_only_keys:
                continue
            kl = ks.lower()
            if ks in explicit_fut_names or "fut" in kl:
                fut_keys_set.add(ks)
        for inp_name, _inp_type, _inp_shape in loaded["inputs"]:
            in_s = str(inp_name)
            if in_s in arrays and in_s not in _past_only_keys and (in_s in explicit_fut_names or "fut" in in_s.lower()):
                fut_keys_set.add(in_s)
        fut_keys_onnx = tuple(sorted(fut_keys_set))
        has_fut_arrays_onnx = bool(fut_keys_onnx)
        eff_fut_cols_onnx = [str(c) for c in (eff_fut_cols or ())]
        if not eff_fut_cols_onnx and isinstance(spec, Mapping):
            eff_fut_cols_onnx = [
                str(e["name"])
                for e in (spec.get("known_future_specs") or ())
                if isinstance(e, Mapping) and e.get("name")
            ]

        onnx_cm_groups = (
            _plan_control_mask_fanout(
                control_mask,
                future_cols_in=eff_fut_cols_onnx,
                trained_targets_in=tr_targets,
                require_forecast_for_fanout=not is_seq_forecast,
                kind_label="onnx",
            )
            if (control_mask and has_fut_arrays_onnx)
            else [((), False, None)]
        )

        def _run_onnx_once(
            extra_mask_cols: Sequence[str],
            *,
            mask_all_future: bool = False,
        ) -> tuple[np.ndarray, bool]:
            eff_mcols = sorted(
                {*(str(c) for c in (mask_future_columns or ())), *(str(c) for c in extra_mask_cols)}
            )
            onnx_arrays: Mapping[str, np.ndarray] = arrays
            if onnx_control_blind or eff_mcols or mask_all_future:
                masked_arrs = dict(arrays)
                for fkey in fut_keys_onnx:
                    if fkey not in masked_arrs:
                        continue
                    farr = np.asarray(masked_arrs[fkey]).copy()
                    if mask_all_future:
                        if np.issubdtype(farr.dtype, np.floating):
                            farr = np.where(np.isfinite(farr), 0.0, farr)
                        else:
                            farr[...] = 0
                    else:
                        if onnx_control_blind and farr.ndim >= 1 and farr.shape[-1] > 0:
                            nf = int(farr.shape[-1])
                            act_idx = _action_future_col_indices(eff_fut_cols_onnx, nf, future_specs=fspecs_seq)
                            blind_idx = _resolve_control_blind_indices(
                                True, nf, act_idx, future_columns=eff_fut_cols_onnx, future_specs=fspecs_seq
                            )
                            if blind_idx:
                                farr[..., blind_idx] = 0
                        if eff_mcols:
                            masked_f = _mask_future_array_columns(farr, eff_fut_cols_onnx, eff_mcols)
                            if masked_f is not None:
                                farr = masked_f
                    masked_arrs[fkey] = farr
                onnx_arrays = masked_arrs
            feed_i, added_b_i = _resolve_onnx_feed(loaded["inputs"], onnx_arrays)
            raw_outs_i = loaded["session"].run(None, feed_i)
            return np.asarray(raw_outs_i[0], dtype=np.float64), added_b_i

        if is_seq_forecast:
            eff_targets = tr_targets or list((spec or {}).get("targets") or [])
            eff_horizons = tr_horizons or [int(h) for h in ((spec or {}).get("horizons") or [])]

            def _to_seq_fc(pred_raw: np.ndarray) -> tuple[np.ndarray, list[str], list[int]]:
                fc_mat = pred_raw[0] if (pred_raw.ndim == 3 and pred_raw.shape[0] == 1) else pred_raw
                if fc_mat.ndim == 2 and (
                    loaded["output_layout"] == "horizons_first"
                    or (
                        len(eff_horizons) > 0
                        and len(eff_targets) > 0
                        and len(eff_horizons) != len(eff_targets)
                        and fc_mat.shape == (len(eff_horizons), len(eff_targets))
                    )
                ):
                    fc_mat = fc_mat.T
                return _select_artifact_forecasts(fc_mat, eff_targets, eff_horizons, spec)

            if len(onnx_cm_groups) == 1:
                dis_0, mall_0, _ = onnx_cm_groups[0]
                pred, _added_batch = _run_onnx_once(dis_0, mask_all_future=mall_0)
                fc, out_targets, out_horizons = _to_seq_fc(pred)
            else:
                comb_fc: np.ndarray | None = None
                out_targets = []
                out_horizons = []
                for dis_g, mall_g, t_names_g in onnx_cm_groups:
                    pred_g, _ = _run_onnx_once(dis_g, mask_all_future=mall_g)
                    fc_g, out_targets, out_horizons = _to_seq_fc(pred_g)
                    if comb_fc is None:
                        comb_fc = fc_g.copy()
                    t_idx_map = {str(t): i for i, t in enumerate(out_targets)}
                    for tn_g in (t_names_g or ()):
                        ti_g = t_idx_map.get(tn_g)
                        if ti_g is not None and ti_g < comb_fc.shape[0] and ti_g < fc_g.shape[0]:
                            comb_fc[ti_g] = fc_g[ti_g]
                assert comb_fc is not None
                fc = comb_fc
            hist_for_post = None
            for hkey in ("history_tail", "history", "values", "payload"):
                if hkey in arrays:
                    hist_for_post = np.asarray(arrays[hkey], dtype=np.float64)
                    break
            if isinstance(spec, Mapping) and (hist_for_post is not None or bool(spec.get("bounds"))):
                fc = np.asarray(
                    _tabular_features.apply_physical_postprocess(
                        fc,
                        hist_for_post if hist_for_post is not None else np.zeros((0, 0), dtype=np.float64),
                        spec=spec,
                        history_columns=history_columns,
                        segment_id=arrays.get("segment_id"),
                        target_layout="targets_first",
                        targets=out_targets,
                    ),
                    dtype=np.float64,
                )
            return {"forecasts": fc}, {
                "output_kind": "forecasts",
                "targets": out_targets,
                "horizons": out_horizons,
                "device": onnx_dev,
                "device_used": onnx_dev,
            }
        dis_arr, mall_arr, _ = onnx_cm_groups[0]
        pred, added_batch = _run_onnx_once(dis_arr, mask_all_future=mall_arr)
        if added_batch and pred.ndim >= 2 and pred.shape[0] == 1:
            pred = pred.reshape(1) if (pred.ndim == 2 and pred.shape[1] == 1) else pred[0]
        if isinstance(spec, Mapping) and (spec.get("bounds") or spec.get("targets")):
            hist_for_post = None
            for hkey in ("history_tail", "history", "values", "payload"):
                if hkey in arrays:
                    hist_for_post = np.asarray(arrays[hkey], dtype=np.float64)
                    break
            if hist_for_post is not None or bool(spec.get("bounds")):
                pred = np.asarray(
                    _tabular_features.apply_physical_postprocess(
                        pred,
                        hist_for_post if hist_for_post is not None else np.zeros((0, 0), dtype=np.float64),
                        spec=spec,
                        history_columns=history_columns,
                        segment_id=arrays.get("segment_id"),
                        target_layout=(
                            "horizons_first" if loaded["output_layout"] == "horizons_first" else "targets_first"
                        ),
                        targets=tr_targets or list(spec.get("targets") or []),
                    ),
                    dtype=np.float64,
                )
        return {"predictions": pred}, {"output_kind": "array", "device": onnx_dev, "device_used": onnx_dev}

    raise ValueError(f"unsupported cached artifact kind {kind!r}")


def _run_smoke_probe(model_id: str, requested_device: str) -> dict[str, Any]:
    dev = _resolve_device(requested_device)
    rng = np.random.default_rng(0)
    try:
        if model_id == "builtin_ridge_mlp":
            x = rng.normal(size=(24, 4))
            y = x[:, 0] * 1.5 - 0.3 * x[:, 1]
            m = BuiltinRidgeMLPModel(steps=20, seed=0)
            m.fit(x, y)
            out = m.predict(x[:4])
            assert out.shape == (4,) and np.all(np.isfinite(out))
            return {
                "ok": True, "status": "ready", "device": "cpu",
                "detail": "NumPy Ridge+MLP smoke passed", "error": None,
            }

        if model_id == "tirex2":
            if dev != "cuda":
                return {
                    "ok": False,
                    "status": "cuda_only",
                    "device": dev,
                    "detail": "",
                    "error": "Requires CUDA GPU (sLSTM kernel unavailable on non-CUDA backend)",
                }
            with contextlib.suppress(Exception):
                import torch  # type: ignore[import-not-found]

                if torch.cuda.is_available():
                    sm_maj, sm_min = torch.cuda.get_device_capability(0)
                    if (int(sm_maj), int(sm_min)) < (8, 0):
                        return {
                            "ok": False,
                            "status": "unsupported",
                            "device": dev,
                            "detail": "",
                            "error": f"requires CUDA sm>=8.0, got sm_{int(sm_maj)}{int(sm_min)}",
                        }

        if model_id in _SUPPORTED_TSFM_MODELS:
            win = rng.normal(size=(2, 32, 2)).astype(np.float64)
            spec = {"targets": ["t0"], "horizons": [1, 2], "season_steps": 24}
            fc, ginfo = _run_tsfm_batch(model_id, win, spec, device=dev, params={"batch_size": 2})
            assert fc.shape == (2, 1, 2) and np.all(np.isfinite(fc))
            rep_dev = _normalize_device_label(ginfo.get("device_used") or dev) or "cpu"
            cov_supported = bool(ginfo.get("covariates_supported", model_id.endswith("_cov") or model_id == "tirex2"))
            return {
                "ok": True,
                "status": "ready",
                "device": rep_dev,
                "bridge_kind": "builtin_pretrained",
                "supports_known_future_covariates": cov_supported,
                "detail": f"TSFM smoke passed (batch_size={ginfo['batch_size_used']})",
                "error": None,
            }

        if model_id in ("tabicl_v2", "tabpfn_v2", "tabpfn_25", "lightgbm", "xgboost", "catboost", "tabm", "realmlp"):
            x = rng.normal(size=(20, 4))
            y = x[:, 0] + 0.2 * rng.normal(size=20)
            smoke_cfg_map: dict[str, dict[str, Any]] = {
                "lightgbm": {"n_estimators": 10},
                "xgboost": {"n_estimators": 10},
                "catboost": {"iterations": 10},
                "tabm": {"n_epochs": 5},
                "realmlp": {"n_epochs": 5},
                "tabicl_v2": {},
                "tabpfn_v2": {},
                "tabpfn_25": {},
            }
            entry = _fit_tabular_estimator(model_id, x, y, device=dev, config=smoke_cfg_map[model_id], seed=0)
            pred = _predict_tabular_entry(entry, x[:4])
            assert pred.shape == (4,) and np.all(np.isfinite(pred))
            reported_dev = "cpu" if model_id in ("lightgbm", "xgboost", "catboost") else dev
            return {
                "ok": True, "status": "ready", "device": reported_dev,
                "detail": f"Tabular smoke passed ({entry['backend']})", "error": None,
            }

        seq_ids = (
            "patchtst_revin", "dlinear_revin", "itransformer_revin",
            "timexer_revin", "mirnn_masked", "nsm_ude_pulse",
        )
        if model_id in seq_ids:
            hist = rng.normal(size=(40, 3))
            spec = {"targets": ["t0"], "horizons": [1, 2]}
            entry = _fit_sequence_estimator(
                model_id, hist, spec, device=dev, config={"lookback": 12, "epochs": 3}, seed=0
            )
            pred = _predict_sequence_entry(entry, hist[-12:])
            assert pred.shape == (1, 2) and np.all(np.isfinite(pred))
            return {
                "ok": True, "status": "ready", "device": dev,
                "detail": f"Sequence smoke passed ({entry['backend']})", "error": None,
            }

        if model_id == "chronos_lora":
            return {
                "ok": False,
                "status": "unsupported",
                "device": dev,
                "detail": "",
                "error": "chronos_lora is experimental and not yet implemented in this version",
            }

        return {
            "ok": False, "status": "unknown", "device": dev,
            "detail": "", "error": f"unknown model_id {model_id!r}",
        }
    except ImportError as exc:
        return {
            "ok": False, "status": "missing_dep", "device": dev,
            "detail": "", "error": f"{type(exc).__name__}: {exc}",
        }
    except Exception as exc:
        err_text = f"{type(exc).__name__}: {str(exc)[:300]}"
        if _is_gated_hf_error(exc):
            return {"ok": False, "status": "gated", "device": dev, "detail": "", "error": err_text}
        return {"ok": False, "status": "error", "device": dev, "detail": "", "error": err_text}


def _classify_weight_contract_worker(repo_id: str) -> dict[str, Any]:
    """Classify HF weight repo on the worker side, reconciling TabPFN v2/2.5 regressor repos."""

    clean = str(repo_id or "").strip()
    contract = _policy_contract.classify_weight_contract(clean)
    if contract.get("bridge_kind") != "unbridged_model_python":
        return contract
    low = clean.lower()
    if low.startswith("prior-labs/tabpfn") and not any(tok in low for tok in ("-clf", "_clf", "classifier")):
        is_25 = any(tok in low for tok in ("2_5", "2.5", "2-5"))
        mid = "tabpfn_25" if is_25 else "tabpfn_v2"
        return {
            **contract,
            "repo_id": clean,
            "bridge_kind": "builtin_pretrained",
            "family": "tabfm_foundation",
            "model_ids": [mid],
            "primary_model_id": mid,
            "ecogym_models_api": f"ecogym_models.fit_tabular({mid!r}, ...)",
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
    return contract


def _handle_request(msg: Mapping[str, Any], default_device: str) -> dict[str, Any]:
    op = msg.get("op")
    req_dev = _resolve_device(str(msg.get("device") or default_device))

    if op == "ping":
        return {"device": req_dev, "pid": os.getpid()}

    if op == "probe_acquired_weights":
        repo_id = str(msg.get("repo_id") or "").strip()
        if not repo_id:
            raise ValueError("probe_acquired_weights requires non-empty 'repo_id'")
        resolved_src = _resolve_acquired_hf_source(repo_id)
        local_hit = resolved_src != repo_id and Path(resolved_src).is_dir()
        contract = _classify_weight_contract_worker(repo_id)
        mod_name = contract.get("companion_module")
        probe_res = (
            _policy_contract.probe_companion_in_process(
                mod_name,
                package=contract.get("companion_package") or mod_name,
                loader_kind=str(contract.get("loader_kind") or ""),
            )
            if mod_name
            else _policy_contract.probe_hardware_in_process()
        )
        evaluated = _policy_contract.evaluate_weight_capability(
            contract,
            probe_res,
            has_weight_files=local_hit,
        )
        err_text = evaluated.get("companion_error") or (
            "; ".join(evaluated["blocking_reasons"])
            if (not evaluated["invocable_now"] and evaluated["blocking_reasons"])
            else None
        )
        return {
            "ok": bool(local_hit and evaluated["invocable_now"]),
            "repo_id": repo_id,
            "local_found": local_hit,
            "resolved_source": resolved_src,
            "bridge_kind": evaluated["bridge_kind"],
            "model_ids": list(evaluated["model_ids"]),
            "loader_matched": bool(evaluated["loader_matched"]),
            "loader_symbol": evaluated["loader_symbol"],
            "companion_version": evaluated["companion_version"],
            "version_compatible": bool(evaluated["version_compatible"]),
            "device_compatible": bool(evaluated["device_compatible"]),
            "cuda_available": bool(evaluated["cuda_available"]),
            "cuda_sm": evaluated["cuda_sm"],
            "blocking_reasons": list(evaluated["blocking_reasons"]),
            "supports_known_future_covariates": evaluated["supports_known_future_covariates"],
            "device": str(evaluated.get("device") or req_dev),
            **({"error": err_text} if err_text else {}),
        }

    if op == "close_session":
        raw_sids = msg.get("session_ids")
        if isinstance(raw_sids, list):
            sids = [str(s) for s in raw_sids if str(s)]
        else:
            sid = str(msg.get("session_id") or "")
            sids = [sid] if sid else []
        removed = sum(len(_SESSIONS.pop(s, {})) for s in sids)
        if removed:
            _clear_accelerator_cache()
        return {"closed": removed}

    if op == "forecast_tsfm":
        arrays = _load_npz(msg["req_ipc"])
        if "batch_windows" in arrays:
            windows = np.asarray(arrays["batch_windows"], dtype=np.float64)
            if windows.ndim == 2:
                windows = windows[None, :, :]
            single = False
        else:
            hist_arr = np.asarray(arrays["history"], dtype=np.float64)
            if hist_arr.ndim == 1:
                hist_arr = hist_arr[:, None]
            windows = hist_arr[None, :, :]
            single = True
        fc, ginfo = _run_tsfm_batch(
            str(msg["model_id"]),
            windows,
            msg.get("spec") or {},
            device=req_dev,
            params=msg.get("params") or {},
            origin_steps=arrays.get("origin_steps"),
            covariates=arrays.get("covariates"),
            future_covariates=arrays.get("future_covariates"),
            future_to_past_col_map=arrays.get("future_to_past_col_map"),
            fit_medians=arrays.get("fit_medians"),
            fit_means=arrays.get("fit_means"),
            fit_stds=arrays.get("fit_stds"),
            fit_min=arrays.get("fit_min"),
            fit_lo=arrays.get("fit_lo"),
            fit_hi=arrays.get("fit_hi"),
            live_exog_mask=arrays.get("live_exog_mask"),
            selected_cov_indices=arrays.get("selected_cov_indices"),
            valid_lengths=arrays.get("valid_lengths"),
        )
        out_arr = fc[0] if single else fc
        _save_npz(msg["resp_ipc"], {"forecasts": out_arr})
        tsfm_dev = _normalize_device_label(ginfo.get("device_used") or req_dev) or "cpu"
        return {"shape": list(out_arr.shape), "guard": ginfo, "device": tsfm_dev, "device_used": tsfm_dev}

    if op == "fit_tabular":
        arrays = _load_npz(msg["req_ipc"])
        sid = str(msg.get("session_id") or "default")
        tab_model_id = str(msg["model_id"])
        uses_gpu_tab = req_dev != "cpu" and tab_model_id not in (
            "builtin_ridge_mlp", "lightgbm", "xgboost", "catboost"
        )
        if uses_gpu_tab and (
            _MODEL_CACHE
            or _SESSIONS
            or any(isinstance(v, Mapping) and v.get("uses_torch") for v in _ARTIFACT_MODEL_LRU.values())
        ):
            _release_model_cache()
        entry = _fit_tabular_estimator(
            tab_model_id, arrays["X_train"], arrays["y_train"],
            device=req_dev, config=msg.get("config") or {}, seed=int(msg.get("seed", 0)),
        )
        handle = f"tab_{uuid.uuid4().hex[:16]}"
        _SESSIONS.setdefault(sid, {})[handle] = entry
        tab_dev = _entry_device_used(entry, default=req_dev) or "cpu"
        return {
            "handle": handle,
            "backend": entry.get("backend", tab_model_id),
            "device": tab_dev,
            "device_used": tab_dev,
        }

    if op == "predict_tabular":
        sid = str(msg.get("session_id") or "default")
        handle = str(msg["handle"])
        entry = _SESSIONS.get(sid, {}).get(handle)
        if entry is None:
            raise KeyError(f"unknown or expired tabular handle {handle!r}")
        arrays = _load_npz(msg["req_ipc"])
        pred = _predict_tabular_entry(entry, arrays["X_test"])
        _save_npz(msg["resp_ipc"], {"predictions": pred})
        tab_dev = _entry_device_used(entry, default=req_dev) or "cpu"
        return {"shape": list(pred.shape), "device": tab_dev, "device_used": tab_dev}

    if op == "predict_tabular_batch":
        sid = str(msg.get("session_id") or "default")
        handles = [str(h) for h in (msg.get("handles") or [])]
        sess = _SESSIONS.get(sid, {})
        arrays = _load_npz(msg["req_ipc"]) if msg.get("req_ipc") else {}
        out_arrays: dict[str, np.ndarray] = {}
        shapes: list[list[int]] = []
        batch_devs: set[str] = set()
        for idx, handle in enumerate(handles):
            entry = sess.get(handle)
            if entry is None:
                raise KeyError(f"unknown or expired tabular handle {handle!r}")
            pred = _predict_tabular_entry(entry, arrays[f"X_{idx}"])
            out_arrays[f"pred_{idx}"] = pred
            shapes.append(list(pred.shape))
            b_dev = _entry_device_used(entry, default=req_dev)
            if b_dev:
                batch_devs.add(b_dev)
        _save_npz(msg["resp_ipc"], out_arrays)
        pri_dev = (
            "cuda"
            if "cuda" in batch_devs
            else ("mps" if "mps" in batch_devs else (sorted(batch_devs)[0] if batch_devs else "cpu"))
        )
        return {"count": len(handles), "shapes": shapes, "device": pri_dev, "device_used": pri_dev}

    if op == "fit_sequence":
        arrays = _load_npz(msg["req_ipc"])
        sid = str(msg.get("session_id") or "default")
        seq_trainer_id = str(msg["trainer_id"])
        uses_gpu_seq = req_dev != "cpu" and seq_trainer_id != "builtin_ridge_mlp"
        if uses_gpu_seq and (
            _MODEL_CACHE
            or _SESSIONS
            or any(isinstance(v, Mapping) and v.get("uses_torch") for v in _ARTIFACT_MODEL_LRU.values())
        ):
            _release_model_cache()
        entry = _fit_sequence_estimator(
            seq_trainer_id,
            arrays["history"],
            msg.get("spec") or {},
            device=req_dev,
            config=msg.get("config") or {},
            seed=int(msg.get("seed", 0)),
            future=arrays.get("future"),
            future_columns=msg.get("future_columns"),
            segment_id=arrays.get("segment_id"),
        )
        handle = f"seq_{uuid.uuid4().hex[:16]}"
        _SESSIONS.setdefault(sid, {})[handle] = entry
        seq_dev = _entry_device_used(entry, default=("cpu" if entry.get("kind") == "builtin_seq" else req_dev)) or "cpu"
        return {
            "handle": handle,
            "backend": entry.get("backend", seq_trainer_id),
            "device": seq_dev,
            "device_used": seq_dev,
        }

    if op == "predict_sequence":
        sid = str(msg.get("session_id") or "default")
        handle = str(msg["handle"])
        entry = _SESSIONS.get(sid, {}).get(handle)
        if entry is None:
            raise KeyError(f"unknown or expired sequence handle {handle!r}")
        arrays = _load_npz(msg["req_ipc"])
        fc = _predict_sequence_entry(
            entry,
            arrays["history_tail"],
            future=arrays.get("future"),
            future_columns=msg.get("future_columns"),
            segment_id=arrays.get("segment_id"),
        )
        _save_npz(msg["resp_ipc"], {"forecasts": fc})
        targets = entry["model"].targets if entry["kind"] == "builtin_seq" else list(entry.get("targets") or [])
        horizons = entry["model"].horizons if entry["kind"] == "builtin_seq" else list(entry.get("horizons") or [])
        seq_dev = _entry_device_used(entry, default=("cpu" if entry.get("kind") == "builtin_seq" else req_dev)) or "cpu"
        return {
            "shape": list(fc.shape),
            "targets": targets,
            "horizons": horizons,
            "device": seq_dev,
            "device_used": seq_dev,
        }

    if op == "train_standalone":
        arrays = _load_npz(msg["req_ipc"])
        trainer_name = str(msg["trainer"])
        uses_gpu_train = req_dev != "cpu" and trainer_name not in (
            "builtin_ridge_mlp", "lightgbm", "xgboost", "catboost"
        )
        if uses_gpu_train and (
            _MODEL_CACHE
            or _SESSIONS
            or any(isinstance(v, Mapping) and v.get("uses_torch") for v in _ARTIFACT_MODEL_LRU.values())
        ):
            _release_model_cache()
        try:
            return _save_standalone_artifact(
                trainer_name, str(msg.get("kind") or "tabular_regressor"), arrays,
                Path(msg["output_dir"]), device=req_dev, config=msg.get("config") or {},
                seed=int(msg.get("seed", 0)), spec=msg.get("spec"),
                **({"series_slices": msg["series_slices"]} if msg.get("series_slices") is not None else {}),
            )
        finally:
            if uses_gpu_train:
                _clear_accelerator_cache()

    if op == "predict_artifact":
        arrays = _load_npz(msg["req_ipc"])
        out_arrays, meta = _predict_from_artifact(
            Path(msg["weights_path"]), msg.get("manifest") or {}, arrays,
            device=req_dev, spec=msg.get("spec"),
            history_columns=msg.get("history_columns"),
            future_columns=msg.get("future_columns"),
            mask_future_columns=msg.get("mask_future_columns"),
            control_mask=msg.get("control_mask"),
        )
        _save_npz(msg["resp_ipc"], out_arrays)
        return meta

    if op == "predict_artifact_batch":
        arrays = _load_npz(msg["req_ipc"])
        wpath = Path(msg["weights_path"])
        manifest = msg.get("manifest") or {}
        mode = str(msg.get("mode") or "items")
        top_mask_fcols = msg.get("mask_future_columns")
        top_ctrl_mask = msg.get("control_mask")
        if mode == "stage_dense":
            full_hist = np.asarray(arrays["history"], dtype=np.float64)
            origin_idx = np.asarray(arrays["origin_indices"], dtype=np.int64).reshape(-1)
            full_seg = arrays.get("segment_id")
            fut_3d = arrays.get("future")
            spec_b = msg.get("spec")
            h_cols = msg.get("history_columns")
            f_cols = msg.get("future_columns")
            max_tail = int(msg.get("max_tail", 0) or 0)
            loaded = _load_artifact_model_cached(wpath, manifest, req_dev)
            lkind = loaded["kind"]
            n_orig = int(origin_idx.size)
            if n_orig == 0:
                _save_npz(msg["resp_ipc"], {"forecasts": np.zeros((0, 0, 0), dtype=np.float64)})
                return {
                    "output_kind": "forecasts_batch",
                    "targets": [],
                    "horizons": [],
                    "count": 0,
                    "device": req_dev,
                    "device_used": req_dev,
                }
            if max_tail <= 0:
                s_steps = int((spec_b or {}).get("season_steps") or 1)
                h_list = [int(h) for h in ((spec_b or {}).get("horizons") or (1,))]
                lb_hint = int((manifest.get("config") or {}).get("lookback") or 24)
                max_tail = max(lb_hint + 16, s_steps * 2 + max(h_list) + 8, 64)
            tail_len = min(int(full_hist.shape[0]), max_tail)
            manifest_fschema_b = (
                manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
            )
            has_tab_schema_b = _tabular_features.has_tabular_feature_schema(manifest_fschema_b)
            has_seq_schema_b = _sequence_features.has_sequence_feature_schema(manifest_fschema_b)
            can_batch_tab_3d = lkind in _BUILTIN_TABULAR_ARTIFACT_KINDS and has_tab_schema_b
            can_batch_seq_3d = lkind in _BUILTIN_SEQUENCE_ARTIFACT_KINDS and has_seq_schema_b
            if can_batch_tab_3d or can_batch_seq_3d:
                # Build uniform 3D causal tail tensor (N, tail_len, C) with NaN left-padding where origin < tail_len.
                n_cols_h = int(full_hist.shape[1])
                hist_3d = np.full((n_orig, tail_len, n_cols_h), np.nan, dtype=np.float64)
                seg_2d = (
                    np.full((n_orig, tail_len), -1, dtype=np.int64)
                    if full_seg is not None
                    else None
                )
                valid_lens = np.empty(n_orig, dtype=np.int64)
                for oi, o_pos in enumerate(origin_idx.tolist()):
                    end = int(o_pos) + 1
                    start = max(0, end - tail_len)
                    seg_slice = full_hist[start:end]
                    k_len = seg_slice.shape[0]
                    valid_lens[oi] = k_len
                    hist_3d[oi, tail_len - k_len :] = seg_slice
                    if seg_2d is not None and full_seg is not None:
                        seg_2d[oi, tail_len - k_len :] = np.asarray(full_seg[start:end], dtype=np.int64)
                unpadded_has_seg: bool | None = None
                if full_seg is not None:
                    fseg_flat = np.asarray(full_seg, dtype=np.int64).reshape(-1)
                    if fseg_flat.size > 0:
                        unpadded_has_seg = bool(np.any(fseg_flat < 0)) or int(np.unique(fseg_flat).size) > 1
                sub_arrs: dict[str, np.ndarray] = {"history_tail": hist_3d}
                if fut_3d is not None:
                    sub_arrs["future"] = np.asarray(fut_3d, dtype=np.float64)
                if seg_2d is not None:
                    sub_arrs["segment_id"] = seg_2d
                out_a, out_m = _predict_from_artifact(
                    wpath,
                    manifest,
                    sub_arrs,
                    device=req_dev,
                    spec=spec_b,
                    history_columns=h_cols,
                    future_columns=f_cols,
                    has_segments_override=unpadded_has_seg,
                    origin_valid_lengths=valid_lens,
                    mask_future_columns=top_mask_fcols,
                    control_mask=top_ctrl_mask,
                )
                if "predictions" in out_a:
                    # (N, H, T) -> (N, T, H)
                    fc_batch = np.transpose(np.asarray(out_a["predictions"], dtype=np.float64), (0, 2, 1)).copy()
                else:
                    fc_one = np.asarray(out_a["forecasts"], dtype=np.float64)
                    fc_batch = fc_one[None, :, :]
                _save_npz(msg["resp_ipc"], {"forecasts": fc_batch})
                return {
                    "output_kind": "forecasts_batch",
                    "targets": list(out_m.get("targets") or ()),
                    "horizons": list(out_m.get("horizons") or ()),
                    "count": n_orig,
                    "device": out_m.get("device", req_dev),
                    "device_used": out_m.get("device_used", req_dev),
                }
            # Single-worker in-process causal stage loop fallback for non-featurized tabular/sequence
            # artifacts and Track-1 ONNX. Preserves strict per-origin causal slicing (<= origin_idx[oi]).
            is_unfeaturized_tab = lkind in _BUILTIN_TABULAR_ARTIFACT_KINDS and not has_tab_schema_b
            rows_fallback: list[np.ndarray] = []
            fb_targets: list[str] = [str(t) for t in ((spec_b or {}).get("targets") or ())]
            fb_horizons: list[int] = [int(h) for h in ((spec_b or {}).get("horizons") or (1,))]
            dev_used_fb = req_dev
            for oi, o_pos in enumerate(origin_idx.tolist()):
                end_i = int(o_pos) + 1
                start_i = max(0, end_i - tail_len)
                if is_unfeaturized_tab:
                    sub_arrs_i: dict[str, np.ndarray] = {
                        "X_test": np.ascontiguousarray(full_hist[int(o_pos) : end_i], dtype=np.float64),
                    }
                else:
                    sub_arrs_i = {
                        "history_tail": np.ascontiguousarray(full_hist[start_i:end_i], dtype=np.float64),
                    }
                    if fut_3d is not None:
                        sub_arrs_i["future"] = np.ascontiguousarray(fut_3d[oi], dtype=np.float64)
                    if full_seg is not None:
                        sub_arrs_i["segment_id"] = np.ascontiguousarray(full_seg[start_i:end_i], dtype=np.int64)
                oa_i, om_i = _predict_from_artifact(
                    wpath,
                    manifest,
                    sub_arrs_i,
                    device=req_dev,
                    spec=spec_b,
                    history_columns=h_cols,
                    future_columns=f_cols,
                    mask_future_columns=top_mask_fcols,
                    control_mask=top_ctrl_mask,
                )
                dev_used_fb = str(om_i.get("device_used") or dev_used_fb)
                if om_i.get("targets"):
                    fb_targets = [str(t) for t in om_i["targets"]]
                if om_i.get("horizons"):
                    fb_horizons = [int(h) for h in om_i["horizons"]]
                if "forecasts" in oa_i:
                    r_arr = np.asarray(oa_i["forecasts"], dtype=np.float64)
                else:
                    raw_p = np.asarray(oa_i.get("predictions", next(iter(oa_i.values()))), dtype=np.float64)
                    n_t = max(1, len(fb_targets))
                    n_h = max(1, len(fb_horizons))
                    if raw_p.ndim == 2 and raw_p.shape == (n_t, n_h):
                        r_arr = raw_p
                    elif raw_p.ndim == 2 and raw_p.shape == (n_h, n_t):
                        r_arr = raw_p.T
                    elif raw_p.ndim == 2 and raw_p.shape[0] == 1 and raw_p.shape[1] == n_t * n_h:
                        r_arr = raw_p[0].reshape(n_t, n_h)
                    elif raw_p.ndim == 1 and n_t == 1 and raw_p.size >= n_h:
                        r_arr = raw_p[:n_h][None, :]
                    elif raw_p.ndim == 1 and raw_p.size == n_t * n_h:
                        r_arr = raw_p.reshape(n_t, n_h)
                    else:
                        raise ValueError(
                            f"stage_dense fallback unsupported output shape {raw_p.shape} for {lkind!r}"
                        )
                rows_fallback.append(r_arr)
            fc_fb = np.ascontiguousarray(np.stack(rows_fallback, axis=0), dtype=np.float64)
            _save_npz(msg["resp_ipc"], {"forecasts": fc_fb})
            return {
                "output_kind": "forecasts_batch",
                "targets": fb_targets,
                "horizons": fb_horizons,
                "count": n_orig,
                "device": dev_used_fb,
                "device_used": dev_used_fb,
            }

        if mode == "items_dense":
            # Single batched GPU/worker forward pass over N packed variable-length raw histories.
            hist_3d_d = np.asarray(arrays["history_tail"], dtype=np.float64)
            valid_lens_d = np.asarray(arrays["origin_valid_lengths"], dtype=np.int64).reshape(-1)
            n_items_d = int(hist_3d_d.shape[0])
            spec_d = msg.get("spec")
            h_cols_d = msg.get("history_columns")
            f_cols_d = msg.get("future_columns")
            if n_items_d == 0:
                _save_npz(msg["resp_ipc"], {})
                return {
                    "output_kind": "forecasts",
                    "count": 0,
                    "targets": list((spec_d or {}).get("targets") or ()),
                    "horizons": [int(h) for h in ((spec_d or {}).get("horizons") or ())],
                    "device": req_dev,
                    "device_used": req_dev,
                }
            loaded_d = _load_artifact_model_cached(wpath, manifest, req_dev)
            lkind_d = str(loaded_d.get("kind") or "")
            manifest_fschema_d = (
                manifest.get("feature_schema") if isinstance(manifest.get("feature_schema"), Mapping) else {}
            )
            can_batch_3d_d = (
                (
                    lkind_d in _BUILTIN_TABULAR_ARTIFACT_KINDS
                    and _tabular_features.has_tabular_feature_schema(manifest_fschema_d)
                )
                or (
                    lkind_d in _BUILTIN_SEQUENCE_ARTIFACT_KINDS
                    and _sequence_features.has_sequence_feature_schema(manifest_fschema_d)
                )
            )
            if can_batch_3d_d:
                sub_arrs_d: dict[str, np.ndarray] = {"history_tail": hist_3d_d}
                if "future" in arrays:
                    sub_arrs_d["future"] = np.asarray(arrays["future"], dtype=np.float64)
                unpadded_has_seg_d: bool | None = None
                if "segment_id" in arrays:
                    seg_2d_d = np.asarray(arrays["segment_id"], dtype=np.int64)
                    sub_arrs_d["segment_id"] = seg_2d_d
                    unpadded_segs_d = [
                        seg_2d_d[oi, -max(1, int(valid_lens_d[oi])) :]
                        for oi in range(min(n_items_d, int(valid_lens_d.size)))
                    ]
                    if unpadded_segs_d:
                        sflat_d = np.concatenate(unpadded_segs_d)
                        if sflat_d.size > 0:
                            unpadded_has_seg_d = bool(np.any(sflat_d < 0)) or int(np.unique(sflat_d).size) > 1
                out_a_d, out_m_d = _predict_from_artifact(
                    wpath,
                    manifest,
                    sub_arrs_d,
                    device=req_dev,
                    spec=spec_d,
                    history_columns=h_cols_d,
                    future_columns=f_cols_d,
                    has_segments_override=unpadded_has_seg_d,
                    origin_valid_lengths=valid_lens_d,
                    mask_future_columns=top_mask_fcols,
                    control_mask=top_ctrl_mask,
                )
                if "predictions" in out_a_d:
                    fc_batch_d = np.transpose(np.asarray(out_a_d["predictions"], dtype=np.float64), (0, 2, 1)).copy()
                else:
                    fc_one_d = np.asarray(out_a_d["forecasts"], dtype=np.float64)
                    fc_batch_d = fc_one_d[None, :, :]
                out_arrays_d = {
                    f"pred_{i}": np.ascontiguousarray(fc_batch_d[i], dtype=np.float64) for i in range(n_items_d)
                }
                _save_npz(msg["resp_ipc"], out_arrays_d)
                dev_used_d = str(out_m_d.get("device_used") or req_dev)
                return {
                    "output_kind": "forecasts",
                    "count": n_items_d,
                    "targets": list(out_m_d.get("targets") or ()),
                    "horizons": [int(h) for h in (out_m_d.get("horizons") or ())],
                    "device": dev_used_d,
                    "device_used": dev_used_d,
                }
            # Non-builtin artifacts (e.g. Track-1 ONNX) do not understand left-NaN padding or
            # origin_valid_lengths; slice each item to its exact unpadded causal history tail.
            fut_3d_fb = np.asarray(arrays["future"], dtype=np.float64) if "future" in arrays else None
            seg_2d_fb = np.asarray(arrays["segment_id"], dtype=np.int64) if "segment_id" in arrays else None
            out_arrays_fb: dict[str, np.ndarray] = {}
            out_kind_fb = "forecasts"
            targets_fb: list[str] = list((spec_d or {}).get("targets") or ())
            horizons_fb: list[int] = [int(h) for h in ((spec_d or {}).get("horizons") or ())]
            dev_used_fb_d = req_dev
            for i in range(n_items_d):
                vlen_i = max(1, int(valid_lens_d[i])) if i < int(valid_lens_d.size) else int(hist_3d_d.shape[1])
                sub_fb_i: dict[str, np.ndarray] = {
                    "history_tail": np.ascontiguousarray(hist_3d_d[i, -vlen_i:], dtype=np.float64),
                }
                if fut_3d_fb is not None and i < int(fut_3d_fb.shape[0]):
                    sub_fb_i["future"] = np.ascontiguousarray(fut_3d_fb[i], dtype=np.float64)
                if seg_2d_fb is not None and i < int(seg_2d_fb.shape[0]):
                    sub_fb_i["segment_id"] = np.ascontiguousarray(seg_2d_fb[i, -vlen_i:], dtype=np.int64)
                oa_fb_i, om_fb_i = _predict_from_artifact(
                    wpath,
                    manifest,
                    sub_fb_i,
                    device=req_dev,
                    spec=spec_d,
                    history_columns=h_cols_d,
                    future_columns=f_cols_d,
                    mask_future_columns=top_mask_fcols,
                    control_mask=top_ctrl_mask,
                )
                dev_used_fb_d = str(om_fb_i.get("device_used") or dev_used_fb_d)
                if i == 0:
                    out_kind_fb = str(om_fb_i.get("output_kind") or out_kind_fb)
                if om_fb_i.get("targets"):
                    targets_fb = list(om_fb_i["targets"])
                if om_fb_i.get("horizons"):
                    horizons_fb = [int(h) for h in om_fb_i["horizons"]]
                arr_fb_i = oa_fb_i["forecasts"] if "forecasts" in oa_fb_i else next(iter(oa_fb_i.values()))
                out_arrays_fb[f"pred_{i}"] = np.ascontiguousarray(np.asarray(arr_fb_i, dtype=np.float64))
            _save_npz(msg["resp_ipc"], out_arrays_fb)
            return {
                "output_kind": out_kind_fb,
                "count": n_items_d,
                "targets": targets_fb,
                "horizons": horizons_fb,
                "device": dev_used_fb_d,
                "device_used": dev_used_fb_d,
            }

        items_meta = list(msg.get("items") or ())
        top_spec = msg.get("spec")
        out_arrays_b: dict[str, np.ndarray] = {}
        out_kinds: list[str] = []
        targets_b: list[str] = []
        horizons_b: list[int] = []
        dev_used_b = req_dev
        for idx, imeta in enumerate(items_meta):
            pfx = f"b{idx}__"
            sub_arrs_i: dict[str, np.ndarray] = {}
            for sk in (imeta.get("keys") or ()):
                kfull = f"{pfx}{sk}"
                if kfull in arrays:
                    sub_arrs_i[str(sk)] = arrays[kfull]
            oa, om = _predict_from_artifact(
                wpath,
                manifest,
                sub_arrs_i,
                device=req_dev,
                spec=imeta.get("spec") if imeta.get("spec") is not None else top_spec,
                history_columns=imeta.get("history_columns"),
                future_columns=imeta.get("future_columns"),
                mask_future_columns=imeta.get("mask_future_columns", top_mask_fcols),
                control_mask=imeta.get("control_mask", top_ctrl_mask),
            )
            okind = str(om.get("output_kind") or "array")
            out_kinds.append(okind)
            if okind == "forecasts" and "forecasts" in oa:
                out_arrays_b[f"pred_{idx}"] = oa["forecasts"]
                if not targets_b:
                    targets_b = list(om.get("targets") or ())
                if not horizons_b:
                    horizons_b = [int(h) for h in (om.get("horizons") or ())]
            else:
                out_arrays_b[f"pred_{idx}"] = oa.get("predictions", next(iter(oa.values())))
            dev_used_b = str(om.get("device_used") or dev_used_b)
        _save_npz(msg["resp_ipc"], out_arrays_b)
        all_fc = bool(out_kinds) and all(k == "forecasts" for k in out_kinds)
        return {
            "output_kind": "forecasts" if all_fc else "array",
            "count": len(items_meta),
            "targets": targets_b,
            "horizons": horizons_b,
            "device": dev_used_b,
            "device_used": dev_used_b,
        }

    raise ValueError(f"unknown worker op {op!r}")


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively sanitize non-finite floats to ``None`` for strict RFC-8259 JSON serialization."""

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
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resident model-tool worker")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", default=None, help="Run a one-shot smoke check for model_id and exit")
    args = parser.parse_args(argv)

    if args.smoke:
        result = _run_smoke_probe(str(args.smoke), str(args.device))
        sys.stdout.write(json.dumps(_sanitize_json_value(result), allow_nan=False) + "\n")
        sys.stdout.flush()
        return 0 if result.get("ok") else 1

    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr

    def send(obj: Mapping[str, Any]) -> None:
        proto.write(json.dumps(_sanitize_json_value(obj), allow_nan=False) + "\n")
        proto.flush()

    send({"op": "ready", "pid": os.getpid(), "device": _resolve_device(args.device)})

    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        req_id = None
        try:
            msg = json.loads(text)
            req_id = msg.get("id")
            if msg.get("op") == "shutdown":
                _SESSIONS.clear()
                _release_model_cache()
                send({"id": req_id, "ok": True, "result": {"shutdown": True}})
                return 0
            res = _handle_request(msg, str(args.device))
            send({"id": req_id, "ok": True, "result": res})
        except Exception as exc:
            send({
                "id": req_id, "ok": False,
                "error": f"{type(exc).__name__}: {exc}"[:2000],
                "trace": traceback.format_exc()[-3000:],
            })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
