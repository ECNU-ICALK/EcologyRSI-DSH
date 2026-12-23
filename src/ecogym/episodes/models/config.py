"""Configuration, canonical condition serialization, and runtime context for model tools.

Mode A (``model_tools_enabled=False``, the default) preserves 100% backward compatibility:
``canonical_model_tools_conditions`` returns ``None`` and ``model_tools_digest`` returns ``""``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_MODEL_DEVICES: tuple[str, ...] = ("auto", "cuda", "mps", "cpu")
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


def parse_id_tuple(value: Any) -> tuple[str, ...]:
    """Parse model/trainer identifier lists from CSV strings, iterables, or ``None``.

    Unlike LLM model-ring parsers, this performs generic identifier normalization and
    deduplication while preserving order.
    """

    if value is None:
        return ()
    raw_items: list[str]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ()
        raw_items = [part.strip() for part in re.split(r"[\s,;]+", text) if part.strip()]
    elif isinstance(value, (list, tuple, set, frozenset)):
        raw_items = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError(f"model tool id must be a string, got {type(item).__name__}")
            cleaned = item.strip()
            if cleaned:
                raw_items.append(cleaned)
    else:
        raise ValueError(f"expected string or sequence of model tool ids, got {type(value).__name__}")

    ordered: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if not _MODEL_ID_RE.match(item):
            raise ValueError(f"invalid model tool id {item!r}")
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return tuple(ordered)


@dataclass(frozen=True, slots=True)
class ModelToolsConfig:
    """Dual-mode configuration for pretrained model tools, dynamic acquisition, and standalone/causal training."""

    model_tools_enabled: bool = False
    model_pretrained_enabled: bool = False
    model_training_enabled: bool = True
    model_acquire_enabled: bool = True
    enabled_models: tuple[str, ...] = ()
    model_device: str = "auto"
    model_train_seconds: float = 300.0
    model_max_trains_per_gen: int = 4

    def __post_init__(self) -> None:
        if not isinstance(self.model_tools_enabled, bool):
            object.__setattr__(self, "model_tools_enabled", bool(self.model_tools_enabled))
        if not isinstance(self.model_pretrained_enabled, bool):
            object.__setattr__(self, "model_pretrained_enabled", bool(self.model_pretrained_enabled))
        if not isinstance(self.model_training_enabled, bool):
            object.__setattr__(self, "model_training_enabled", bool(self.model_training_enabled))
        if not isinstance(self.model_acquire_enabled, bool):
            object.__setattr__(self, "model_acquire_enabled", bool(self.model_acquire_enabled))
        parsed = parse_id_tuple(self.enabled_models)
        object.__setattr__(self, "enabled_models", parsed)
        device = str(self.model_device).strip().lower() if self.model_device is not None else ""
        object.__setattr__(self, "model_device", device)

    def to_dict(self) -> dict[str, Any]:
        """Serialize model-tool settings into a JSON-compatible dictionary."""

        return {
            "model_tools_enabled": bool(self.model_tools_enabled),
            "model_pretrained_enabled": bool(self.model_pretrained_enabled),
            "model_training_enabled": bool(self.model_training_enabled),
            "model_acquire_enabled": bool(self.model_acquire_enabled),
            "enabled_models": list(self.enabled_models),
            "model_device": self.model_device,
            "model_train_seconds": float(self.model_train_seconds),
            "model_max_trains_per_gen": int(self.model_max_trains_per_gen),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ModelToolsConfig:
        """Deserialize a ``ModelToolsConfig`` from a dictionary or canonical condition mapping."""

        return cls.from_obj(data)

    @classmethod
    def from_obj(cls, obj: Any) -> ModelToolsConfig:
        """Extract the model-tool fields from a config dataclass, mapping, or canonical dict."""

        if isinstance(obj, cls):
            return obj
        if obj is None:
            return cls()
        if isinstance(obj, Mapping):
            if "model_tools_enabled" in obj:
                enabled = obj.get("model_tools_enabled", False)
                pretrained = obj.get("model_pretrained_enabled", False)
                training = obj.get("model_training_enabled", True)
                acquire = obj.get("model_acquire_enabled", True)
                models = obj.get("enabled_models", ())
                device = obj.get("model_device", "auto")
                train_s = obj.get("model_train_seconds", 300.0)
                max_trains = obj.get("model_max_trains_per_gen", 4)
            elif "enabled" in obj:
                enabled = obj.get("enabled", False)
                pretrained = obj.get("pretrained_enabled", False)
                training = obj.get("training_enabled", True)
                acquire = obj.get("acquire_enabled", True)
                models = obj.get("enabled_models", ())
                device = obj.get("device", "auto")
                train_s = obj.get("train_seconds", 300.0)
                max_trains = obj.get("max_trains_per_gen", 4)
            elif isinstance(obj.get("model_tools"), Mapping):
                return cls.from_obj(obj["model_tools"])
            else:
                return cls()
            return cls(
                model_tools_enabled=bool(enabled),
                model_pretrained_enabled=bool(pretrained),
                model_training_enabled=bool(training),
                model_acquire_enabled=bool(acquire),
                enabled_models=parse_id_tuple(models),
                model_device=str(device),
                model_train_seconds=train_s,  # type: ignore[arg-type]
                model_max_trains_per_gen=max_trains,  # type: ignore[arg-type]
            )
        return cls(
            model_tools_enabled=bool(getattr(obj, "model_tools_enabled", False)),
            model_pretrained_enabled=bool(getattr(obj, "model_pretrained_enabled", False)),
            model_training_enabled=bool(getattr(obj, "model_training_enabled", True)),
            model_acquire_enabled=bool(getattr(obj, "model_acquire_enabled", True)),
            enabled_models=parse_id_tuple(getattr(obj, "enabled_models", ())),
            model_device=str(getattr(obj, "model_device", "auto")),
            model_train_seconds=getattr(obj, "model_train_seconds", 300.0),
            model_max_trains_per_gen=getattr(obj, "model_max_trains_per_gen", 4),
        )


def validate_model_tools_config(config: Any) -> None:
    """Validate all 8 model-tool settings; raises ``ValueError`` on invalid combinations."""

    if config is None:
        return
    if isinstance(config, Mapping):
        raw_enabled = config.get("model_tools_enabled", config.get("enabled", False))
        raw_pretrained = config.get("model_pretrained_enabled", config.get("pretrained_enabled", False))
        raw_training = config.get("model_training_enabled", config.get("training_enabled", True))
        raw_models = config.get("enabled_models", ())
        raw_device = config.get("model_device", config.get("device", "auto"))
        raw_train_s = config.get("model_train_seconds", config.get("train_seconds", 300.0))
        raw_max_trains = config.get("model_max_trains_per_gen", config.get("max_trains_per_gen", 4))
    else:
        raw_enabled = getattr(config, "model_tools_enabled", False)
        raw_pretrained = getattr(config, "model_pretrained_enabled", False)
        raw_training = getattr(config, "model_training_enabled", True)
        raw_models = getattr(config, "enabled_models", ())
        raw_device = getattr(config, "model_device", "auto")
        raw_train_s = getattr(config, "model_train_seconds", 300.0)
        raw_max_trains = getattr(config, "model_max_trains_per_gen", 4)

    parsed_models = parse_id_tuple(raw_models)

    device = str(raw_device).strip().lower() if isinstance(raw_device, str) else ""
    if device not in VALID_MODEL_DEVICES:
        raise ValueError(f"model_device must be one of {VALID_MODEL_DEVICES}, got {raw_device!r}")

    if (
        isinstance(raw_train_s, bool)
        or not isinstance(raw_train_s, (int, float))
        or not math.isfinite(float(raw_train_s))
        or float(raw_train_s) <= 0.0
    ):
        raise ValueError(f"model_train_seconds must be a positive finite number, got {raw_train_s!r}")

    if isinstance(raw_max_trains, bool) or not isinstance(raw_max_trains, int) or raw_max_trains < 0:
        raise ValueError(f"model_max_trains_per_gen must be a non-negative integer, got {raw_max_trains!r}")

    if bool(raw_enabled) and not bool(raw_pretrained) and not bool(raw_training):
        raise ValueError(
            "when model_tools_enabled is True, at least one of model_pretrained_enabled "
            "or model_training_enabled must be True"
        )

    if bool(raw_enabled) and parsed_models:
        from .catalog import ALL_MODEL_TOOLS

        unsupported = [
            mid for mid in parsed_models if mid in ALL_MODEL_TOOLS and not ALL_MODEL_TOOLS[mid].supported
        ]
        if unsupported:
            raise ValueError(
                f"unsupported/experimental model_id(s) in enabled_models: {', '.join(unsupported)}"
            )
        active = [
            mid
            for mid in parsed_models
            if (mid not in ALL_MODEL_TOOLS and bool(raw_training))
            or (
                mid in ALL_MODEL_TOOLS
                and ALL_MODEL_TOOLS[mid].supported
                and (
                    (ALL_MODEL_TOOLS[mid].category == "pretrained" and bool(raw_pretrained))
                    or (ALL_MODEL_TOOLS[mid].category == "trainer" and bool(raw_training))
                )
            )
        ]
        if not active:
            raise ValueError(
                "enabled_models contains no active models under the current "
                "model_pretrained_enabled / model_training_enabled settings"
            )


def preflight_model_tools(
    config: Any,
    *,
    resolve_python: Callable[[], Path | None] | None = None,
) -> None:
    """Verify isolated ``model-python`` readiness when Mode B is enabled.

    Passes without ``model-python`` only when every active enabled model is built-in
    (e.g. ``enabled_models=('builtin_ridge_mlp',)`` with ``model_training_enabled=True``)
    or when ``ECOGYM_ALLOW_BUILTIN_MODEL_RUNTIME=1`` is explicitly set.
    """

    cfg = ModelToolsConfig.from_obj(config)
    if not cfg.model_tools_enabled:
        return
    validate_model_tools_config(cfg)

    from .catalog import ALL_MODEL_TOOLS, resolve_model_python

    active_models = [
        mid
        for mid in cfg.enabled_models
        if (spec := ALL_MODEL_TOOLS.get(mid)) is not None
        and spec.supported
        and (
            (spec.category == "pretrained" and cfg.model_pretrained_enabled)
            or (spec.category == "trainer" and cfg.model_training_enabled)
        )
    ]
    has_custom = any(mid not in ALL_MODEL_TOOLS for mid in cfg.enabled_models)
    only_builtin = bool(active_models) and not has_custom and all(ALL_MODEL_TOOLS[mid].builtin for mid in active_models)
    if only_builtin or os.environ.get("ECOGYM_ALLOW_BUILTIN_MODEL_RUNTIME", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return
    resolver = resolve_python if resolve_python is not None else resolve_model_python
    if resolver() is None:
        raise ValueError(
            "model_tools_enabled=True requires the isolated model-python runtime, which was not found; "
            "run `ecogym setup --with-models` (or set ECOGYM_MODEL_RUNTIME_PYTHON) to install it, "
            "or restrict enabled_models to builtin_ridge_mlp with model_training_enabled=True for a "
            "zero-dependency CPU run"
        )


def canonical_model_tools_conditions(config_or_dict: Any) -> dict[str, Any] | None:
    """Canonical JSON-serializable condition dict for Mode B, or ``None`` in Mode A."""

    if config_or_dict is None:
        return None
    cfg = ModelToolsConfig.from_obj(config_or_dict)
    if not cfg.model_tools_enabled:
        return None
    validate_model_tools_config(cfg)
    return {
        "enabled": True,
        "pretrained_enabled": bool(cfg.model_pretrained_enabled),
        "training_enabled": bool(cfg.model_training_enabled),
        "acquire_enabled": bool(cfg.model_acquire_enabled),
        "enabled_models": sorted(set(cfg.enabled_models)),
        "device": cfg.model_device,
        "train_seconds": float(cfg.model_train_seconds),
        "max_trains_per_gen": int(cfg.model_max_trains_per_gen),
    }


def model_tools_digest(config_or_dict: Any) -> str:
    """Stable SHA-256 digest of Mode B model-tool settings, or ``""`` when disabled."""

    cond = canonical_model_tools_conditions(config_or_dict)
    if cond is None:
        return ""
    encoded = json.dumps(cond, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(b"ecogym.model-tools-cond/1\n" + encoded).hexdigest()


def _parse_task_tuple(value: Any) -> tuple[str, ...]:
    """Normalize an iterable of task IDs (which may contain ``@``, ``:``, ``.``, ``-``) into a unique tuple."""

    if value is None:
        return ()
    if isinstance(value, str):
        cleaned = value.strip()
        return (cleaned,) if cleaned else ()
    if isinstance(value, (list, tuple, set, frozenset)):
        out: list[str] = []
        seen: set[str] = set()
        for item in value:
            text = str(item).strip()
            if text and text not in seen:
                seen.add(text)
                out.append(text)
        return tuple(out)
    raise ValueError(f"expected sequence of task ids, got {type(value).__name__}")


def _default_allowed_for_config(cfg: ModelToolsConfig) -> tuple[str, ...]:
    from .catalog import ALL_MODEL_TOOLS

    return tuple(
        mid
        for mid, spec in ALL_MODEL_TOOLS.items()
        if spec.supported
        and (
            (spec.category == "pretrained" and cfg.model_pretrained_enabled)
            or (spec.category == "trainer" and cfg.model_training_enabled)
        )
    )


@dataclass
class ModelToolsContext:
    """Runtime execution context shared across judge, episode tools, evolver, and verifier."""

    config: ModelToolsConfig
    allowed_models: tuple[str, ...] = ()
    broker: Any = None
    cache: Any = None
    artifacts: Any = None
    run_id: str = ""
    generation: int = 0
    train_budget_remaining: int | None = None
    tool_call_seconds: float = 300.0
    warmup_call_seconds: float | None = None
    allowed_train_tasks: tuple[str, ...] = ()
    forbidden_tasks: tuple[str, ...] = ()
    http_url: str | None = None
    http_port: int | None = None
    http_token: str | None = None
    _train_budget_cap: int | None = field(default=None, repr=False, compare=False)
    _explicit_allowed: bool | None = field(default=None, repr=False, compare=False)
    _base_allowed_models: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, ModelToolsConfig):
            self.config = ModelToolsConfig.from_obj(self.config)
        parsed_allowed = parse_id_tuple(self._base_allowed_models)
        self._base_allowed_models = parsed_allowed
        if self._explicit_allowed is None:
            if self.config.enabled_models:
                self._explicit_allowed = True
            elif not parsed_allowed:
                self._explicit_allowed = False
            else:
                default_set = set(_default_allowed_for_config(self.config))
                # If caller cloned an auto-derived context (e.g. runner.py copying base_context.allowed_models),
                # recognize default-plus-acquired sets as non-restrictive so mid-episode downloads unlock dynamically.
                self._explicit_allowed = not default_set.issubset(set(parsed_allowed))
        self.allowed_train_tasks = _parse_task_tuple(self.allowed_train_tasks)
        self.forbidden_tasks = _parse_task_tuple(self.forbidden_tasks)
        if self.train_budget_remaining is None:
            self.train_budget_remaining = (
                int(self.config.model_max_trains_per_gen) if self.config.model_training_enabled else 0
            )
        else:
            self.train_budget_remaining = max(0, int(self.train_budget_remaining))

    def _dynamic_acquired_catalog_ids(self) -> tuple[str, ...]:
        if not self.acquire_enabled:
            return ()
        from .acquire import acquired_repo_ids
        from .catalog import ALL_MODEL_TOOLS, catalog_ids_for_repo

        acquired = acquired_repo_ids()
        if not acquired:
            return ()
        out: list[str] = []
        seen: set[str] = set()
        for repo_id in sorted(acquired):
            for mid in catalog_ids_for_repo(repo_id):
                spec = ALL_MODEL_TOOLS.get(mid)
                if spec is not None and spec.supported and spec.category == "pretrained" and mid not in seen:
                    seen.add(mid)
                    out.append(mid)
        return tuple(out)

    @property
    def allowed_models(self) -> tuple[str, ...]:  # noqa: F811
        base = self._base_allowed_models
        if (
            self.enabled
            and not self._explicit_allowed
            and not self.config.enabled_models
            and self.acquire_enabled
        ):
            dyn = self._dynamic_acquired_catalog_ids()
            if dyn:
                base_set = set(base)
                extra = tuple(mid for mid in dyn if mid not in base_set)
                if extra:
                    return base + extra
        return base

    @allowed_models.setter
    def allowed_models(self, value: Any) -> None:
        if isinstance(value, property):
            self._base_allowed_models = ()
        else:
            self._base_allowed_models = parse_id_tuple(value)

    @property
    def enabled(self) -> bool:
        return bool(self.config.model_tools_enabled)

    @property
    def acquire_enabled(self) -> bool:
        return bool(self.enabled and self.config.model_acquire_enabled)

    @property
    def digest(self) -> str:
        return model_tools_digest(self.config)

    @property
    def conditions(self) -> dict[str, Any] | None:
        return canonical_model_tools_conditions(self.config)

    @property
    def broker_url(self) -> str | None:
        if self.http_url:
            return self.http_url
        return getattr(self.broker, "http_url", None)

    @property
    def broker_port(self) -> int | None:
        if self.http_port is not None:
            return self.http_port
        return getattr(self.broker, "http_port", None)

    @property
    def broker_token(self) -> str | None:
        if self.http_token:
            return self.http_token
        return getattr(self.broker, "http_token", None)

    def is_acquired_model(self, model_id: str) -> bool:
        """Return True when ``model_id`` is a supported pretrained catalog model backed by verified acquired weights."""

        if not self.acquire_enabled:
            return False
        from .acquire import acquired_repo_ids
        from .catalog import ALL_MODEL_TOOLS, catalog_ids_for_repo

        spec = ALL_MODEL_TOOLS.get(model_id)
        if spec is None or not spec.supported or spec.category != "pretrained" or not spec.repo_id:
            return False
        acquired = acquired_repo_ids()
        if not acquired:
            return False
        return any(model_id in catalog_ids_for_repo(repo_id) for repo_id in acquired)

    def is_model_allowed(self, model_id: str, *, category: str | None = None) -> bool:
        """Check whether ``model_id`` is enabled under this context's sub-toggles, acquisitions, and allowlist."""

        if not self.enabled:
            return False
        from .catalog import ALL_MODEL_TOOLS

        spec = ALL_MODEL_TOOLS.get(model_id)
        if spec is not None and not spec.supported:
            return False
        effective_category = category or (spec.category if spec is not None else "trainer")
        acquired_pretrained = False
        if effective_category == "pretrained":
            acquired_pretrained = self.is_acquired_model(model_id)
            if not (self.config.model_pretrained_enabled or acquired_pretrained):
                return False
        if effective_category == "trainer" and not self.config.model_training_enabled:
            return False
        if spec is None:
            if not _MODEL_ID_RE.match(str(model_id)):
                return False
            if self.config.enabled_models:
                return model_id in self.config.enabled_models
            return bool(self.config.model_training_enabled)
        if self.config.enabled_models:
            return model_id in self.config.enabled_models
        if self.allowed_models:
            if model_id in self.allowed_models:
                return True
            return bool(acquired_pretrained and not self._explicit_allowed)
        return True

    def consume_train_budget(self, count: int = 1) -> int:
        """Atomically consume standalone-training budget for the current generation."""

        if not self.enabled or not self.config.model_training_enabled:
            raise ValueError("model training is disabled in this configuration")
        step = max(1, int(count))
        with self._lock:
            remaining = int(self.train_budget_remaining or 0)
            if remaining < step:
                raise ValueError(
                    f"standalone model training budget exhausted for generation {self.generation} "
                    f"(limit={self.config.model_max_trains_per_gen})"
                )
            self.train_budget_remaining = remaining - step
            return self.train_budget_remaining

    def refund_train_budget(self, count: int = 1) -> int:
        """Atomically refund standalone-training budget (e.g., after a failed training attempt)."""

        if not self.enabled or not self.config.model_training_enabled:
            return 0
        step = int(count)
        cap = (
            max(0, int(self._train_budget_cap))
            if self._train_budget_cap is not None
            else max(0, int(self.config.model_max_trains_per_gen))
        )
        with self._lock:
            remaining = int(self.train_budget_remaining or 0)
            if step <= 0:
                return remaining
            self.train_budget_remaining = min(cap, remaining + step)
            return self.train_budget_remaining

    def fork_branch_context(self, branch_budget: int) -> ModelToolsContext:
        """Create a sibling context sharing broker/cache/artifacts with an isolated per-branch train quota."""

        cap = max(0, int(branch_budget))
        return ModelToolsContext(
            config=self.config,
            allowed_models=self._base_allowed_models,
            broker=self.broker,
            cache=self.cache,
            artifacts=self.artifacts,
            run_id=self.run_id,
            generation=self.generation,
            train_budget_remaining=cap,
            tool_call_seconds=self.tool_call_seconds,
            warmup_call_seconds=self.warmup_call_seconds,
            allowed_train_tasks=self.allowed_train_tasks,
            forbidden_tasks=self.forbidden_tasks,
            _train_budget_cap=cap,
            _explicit_allowed=self._explicit_allowed,
        )

    def reset_generation(self, generation: int) -> None:
        """Advance generation index and replenish the per-generation training budget."""

        with self._lock:
            self.generation = int(generation)
            self._train_budget_cap = None
            self.train_budget_remaining = (
                int(self.config.model_max_trains_per_gen) if self.config.model_training_enabled else 0
            )

    def ensure_broker(
        self,
        *,
        start_http: bool = False,
        cancel: threading.Event | None = None,
        python_executable: Path | str | None = None,
    ) -> Any:
        """Attach the shared ``ModelBroker`` and optionally register a loopback HTTP session."""

        from .broker import get_model_broker

        old_token: str | None = None
        old_broker: Any = None
        with self._lock:
            if self.broker is None:
                self.broker = get_model_broker(
                    device=self.config.model_device,
                    cache=self.cache,
                    artifacts=self.artifacts,
                    python_executable=python_executable,
                )
            broker = self.broker
            if start_http:
                if self.http_token:
                    old_token = self.http_token
                    old_broker = broker
                info = broker.register_http_session(context=self, cancel=cancel)
                self.http_url = info["url"]
                self.http_port = info["port"]
                self.http_token = info["token"]
        if old_broker is not None and old_token:
            old_broker.unregister_http_session(old_token)
        return broker

    def release_http_session(self) -> None:
        """Revoke this context's loopback HTTP bearer token without killing other runs."""

        with self._lock:
            broker = self.broker
            token = self.http_token
            self.http_token = None
            self.http_url = None
            self.http_port = None
        if broker is not None and token:
            broker.unregister_http_session(token)

    @classmethod
    def from_config(
        cls,
        config_or_obj: Any,
        *,
        run_id: str = "",
        generation: int = 0,
        start_broker: bool = False,
        start_http: bool = False,
        cache: Any = None,
        artifacts: Any = None,
        broker: Any = None,
        allowed_models: Iterable[str] | None = None,
        python_executable: Path | str | None = None,
        cancel: threading.Event | None = None,
        tool_call_seconds: float | None = None,
        allowed_train_tasks: Iterable[str] = (),
        forbidden_tasks: Iterable[str] = (),
    ) -> ModelToolsContext | None:
        """Build an active ``ModelToolsContext`` when Mode B is enabled, or ``None`` in Mode A."""

        cfg = ModelToolsConfig.from_obj(config_or_obj)
        if not cfg.model_tools_enabled:
            return None
        validate_model_tools_config(cfg)

        from .artifacts import ArtifactStore
        from .cache import ModelCache
        from .catalog import ALL_MODEL_TOOLS

        resolved_cache = cache if cache is not None else ModelCache()
        resolved_artifacts = artifacts if artifacts is not None else ArtifactStore()

        if allowed_models is not None:
            explicit_allowed = True
            resolved_allowed = tuple(
                mid
                for mid in parse_id_tuple(list(allowed_models))
                if mid not in ALL_MODEL_TOOLS or ALL_MODEL_TOOLS[mid].supported
            )
        elif cfg.enabled_models:
            explicit_allowed = True
            resolved_allowed = tuple(
                mid
                for mid in cfg.enabled_models
                if (mid not in ALL_MODEL_TOOLS and cfg.model_training_enabled)
                or (
                    mid in ALL_MODEL_TOOLS
                    and ALL_MODEL_TOOLS[mid].supported
                    and (
                        (ALL_MODEL_TOOLS[mid].category == "pretrained" and cfg.model_pretrained_enabled)
                        or (ALL_MODEL_TOOLS[mid].category == "trainer" and cfg.model_training_enabled)
                    )
                )
            )
        else:
            explicit_allowed = False
            resolved_allowed = tuple(
                mid
                for mid, spec in ALL_MODEL_TOOLS.items()
                if spec.supported
                and (
                    (spec.category == "pretrained" and cfg.model_pretrained_enabled)
                    or (spec.category == "trainer" and cfg.model_training_enabled)
                )
            )

        ctx = cls(
            config=cfg,
            allowed_models=resolved_allowed,
            broker=broker,
            cache=resolved_cache,
            artifacts=resolved_artifacts,
            run_id=str(run_id),
            generation=int(generation),
            train_budget_remaining=int(cfg.model_max_trains_per_gen) if cfg.model_training_enabled else 0,
            tool_call_seconds=float(
                tool_call_seconds if tool_call_seconds is not None else max(300.0, cfg.model_train_seconds)
            ),
            allowed_train_tasks=_parse_task_tuple(list(allowed_train_tasks)),
            forbidden_tasks=_parse_task_tuple(list(forbidden_tasks)),
            _explicit_allowed=explicit_allowed,
        )
        if start_broker or start_http:
            ctx.ensure_broker(start_http=start_http, cancel=cancel, python_executable=python_executable)
        return ctx


__all__ = [
    "VALID_MODEL_DEVICES",
    "ModelToolsConfig",
    "ModelToolsContext",
    "canonical_model_tools_conditions",
    "model_tools_digest",
    "parse_id_tuple",
    "preflight_model_tools",
    "validate_model_tools_config",
]
