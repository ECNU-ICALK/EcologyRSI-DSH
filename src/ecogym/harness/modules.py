"""Mode A capability modules: deterministic, domain-agnostic rules and functional primitives.

A harness may optionally define reusable pure-CPU capability modules under ``modules/<module_id>/``:

    modules/<module_id>/
        module.toml       strict manifest ([contract], [attribution], scope, entrypoint, timeout)
        impl.py           deterministic Mode A implementation (stdlib + Mode A scientific stack only)
        contract_test.py  deterministic, domain-agnostic self-test executed inside the offline sandbox

Modules belong natively to Mode A (pure CPU ``runtime.python``, zero GPU, zero external weights,
zero ``ecogym_models`` / ``ModelBroker``) and are automatically inherited by Mode B. Depending on
``scope``, modules are exposed as:

- ``predictor`` / ``shared``: materialized into a read-only self-contained ``harness_modules/``
  package importable by ``predictor.py`` during episodes, local checks, hidden judging, and sealed
  verification (surviving inner-agent clean rewrites of ``predictor.py``).
- ``agent_tool`` / ``shared``: callable on demand by the inner agent through host-sandboxed MCP
  tools (``list_modules`` / ``run_module``).
- ``audit_rule``: deterministic post-evaluation submission audit rules invoked alongside
  ``hooks/audit_submission.py``.
"""

from __future__ import annotations

import ast
import contextlib
import json
import os
import re
import shutil
import stat
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..kernel.canonical import jsonable
from ..kernel.config import ConfigError, Fields, load_toml

MODULE_SCHEMA = "ecogym.module/1"
MODULE_KINDS: tuple[str, ...] = (
    "rule_engine",
    "transform",
    "calibrator",
    "constraint",
    "diagnostic",
    "audit_rule",
)
MODULE_SCOPES: tuple[str, ...] = (
    "predictor",
    "agent_tool",
    "shared",
    "audit_rule",
)
ROOT_CAUSE_CLASSES: tuple[str, ...] = (
    "causality_alignment",
    "control_monotonicity",
    "nonstationarity_drift",
    "missingness_sparsity",
    "regime_shift",
    "scale_heterogeneity",
    "variance_overfit",
    "diagnostic_blindspot",
    "structural_representation",
)
MODE_A_ALLOWED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "statsmodels",
    "lightgbm",
    "xgboost",
)

RUNTIME_MODULES_PACKAGE = "harness_modules"
MODULE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
ENTRYPOINT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*:[A-Za-z_][A-Za-z0-9_]*$")
TIMEOUT_MS_MIN = 100
TIMEOUT_MS_MAX = 10_000
TIMEOUT_MS_DEFAULT = 2000

_FORBIDDEN_STDLIB_MODULES: frozenset[str] = frozenset({
    "asyncio",
    "concurrent",
    "ctypes",
    "ensurepip",
    "ftplib",
    "http",
    "imaplib",
    "importlib",
    "marshal",
    "multiprocessing",
    "nt",
    "pickle",
    "_pickle",
    "poplib",
    "posix",
    "pty",
    "resource",
    "runpy",
    "selectors",
    "shelve",
    "shutil",
    "signal",
    "smtplib",
    "socket",
    "socketserver",
    "ssl",
    "subprocess",
    "telnetlib",
    "urllib",
    "venv",
    "webbrowser",
    "xmlrpc",
})

_FORBIDDEN_MODE_B_PACKAGES: frozenset[str] = frozenset({
    "catboost",
    "cloudpickle",
    "dill",
    "ecogym",
    "ecogym_models",
    "huggingface_hub",
    "httpx",
    "jax",
    "joblib",
    "onnx",
    "onnxruntime",
    "requests",
    "safetensors",
    "tensorflow",
    "torch",
    "torchdiffeq",
    "transformers",
    "urllib3",
})

_FORBIDDEN_DYNAMIC_CALLS: frozenset[str] = frozenset({
    "__import__",
    "breakpoint",
    "compile",
    "eval",
    "exec",
})

_FORBIDDEN_OS_ATTRS: frozenset[str] = frozenset({
    "chmod",
    "chown",
    "environ",
    "environb",
    "execl",
    "execle",
    "execlp",
    "execlpe",
    "execv",
    "execve",
    "execvp",
    "execvpe",
    "fork",
    "forkpty",
    "kill",
    "killpg",
    "lchown",
    "link",
    "makedirs",
    "mkdir",
    "popen",
    "putenv",
    "remove",
    "removedirs",
    "rename",
    "renames",
    "replace",
    "rmdir",
    "spawnl",
    "spawnle",
    "spawnlp",
    "spawnlpe",
    "spawnv",
    "spawnve",
    "spawnvp",
    "spawnvpe",
    "symlink",
    "system",
    "unlink",
    "unsetenv",
})

_ABS_HOST_PATH_RE = re.compile(
    r"^/(?:Users|home|root|etc|var|proc|sys|Volumes|private|tmp|opt)(?:/|$)"
)
_TEXT_SUFFIXES: frozenset[str] = frozenset({
    ".csv",
    ".json",
    ".md",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
})
_SAFE_STDLIB_MODULES: frozenset[str] = frozenset(sys.stdlib_module_names) - _FORBIDDEN_STDLIB_MODULES


@dataclass(frozen=True, slots=True)
class ModuleAttribution:
    """Structured root-cause attribution linking a capability module to a structural failure class."""

    root_cause_class: str
    mechanism: str
    generalization_scope: str
    why_not_patch: str
    evidence_refs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_cause_class": self.root_cause_class,
            "mechanism": self.mechanism,
            "generalization_scope": self.generalization_scope,
            "why_not_patch": self.why_not_patch,
            "evidence_refs": list(self.evidence_refs),
        }


@dataclass(frozen=True, slots=True)
class ModuleContract:
    """Typed contract metadata for a Mode A capability module."""

    inputs: str
    outputs: str
    deterministic: bool = True
    causal: bool = True
    domain_agnostic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": self.inputs,
            "outputs": self.outputs,
            "deterministic": self.deterministic,
            "causal": self.causal,
            "domain_agnostic": self.domain_agnostic,
        }


@dataclass(frozen=True, slots=True)
class ModuleSpec:
    """Parsed and validated specification of one Mode A harness capability module."""

    id: str
    version: int
    kind: str
    scope: str
    summary: str
    entrypoint: str
    timeout_ms: int
    requires: tuple[str, ...]
    contract: ModuleContract
    attribution: ModuleAttribution
    root: Path

    @property
    def entrypoint_module(self) -> str:
        return self.entrypoint.split(":", 1)[0]

    @property
    def entrypoint_callable(self) -> str:
        return self.entrypoint.split(":", 1)[1]

    @property
    def is_predictor_callable(self) -> bool:
        return self.scope in ("predictor", "shared")

    @property
    def is_agent_callable(self) -> bool:
        return self.scope in ("agent_tool", "shared")

    @property
    def is_audit_rule(self) -> bool:
        return self.scope == "audit_rule"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": MODULE_SCHEMA,
            "id": self.id,
            "version": self.version,
            "kind": self.kind,
            "scope": self.scope,
            "summary": self.summary,
            "entrypoint": self.entrypoint,
            "timeout_ms": self.timeout_ms,
            "requires": list(self.requires),
            "contract": self.contract.to_dict(),
            "attribution": self.attribution.to_dict(),
        }


def modules_dir(harness_root: Path) -> Path:
    """Return the canonical ``modules/`` directory under ``harness_root``."""

    return Path(harness_root) / "modules"


def load_module_spec(module_dir: Path) -> ModuleSpec:
    """Load and strictly parse ``<module_dir>/module.toml``."""

    mod_dir = Path(module_dir)
    if mod_dir.is_symlink() or not mod_dir.is_dir():
        raise ConfigError(f"{mod_dir}: module entry must be a regular directory")
    toml_path = mod_dir / "module.toml"
    if toml_path.is_symlink() or not toml_path.is_file():
        raise ConfigError(f"modules/{mod_dir.name}: missing module.toml")

    where = f"modules/{mod_dir.name}/module.toml"
    meta = Fields(load_toml(toml_path), where)
    schema = meta.str("schema")
    if schema != MODULE_SCHEMA:
        raise ConfigError(f"{where}.schema must be {MODULE_SCHEMA!r}, got {schema!r}")
    mod_id = meta.str("id")
    if not MODULE_ID_RE.fullmatch(mod_id):
        raise ConfigError(f"{where}.id {mod_id!r} must match {MODULE_ID_RE.pattern}")
    if mod_id != mod_dir.name:
        raise ConfigError(f"{where}.id {mod_id!r} must match directory name {mod_dir.name!r}")
    version = meta.int("version", lo=1)
    kind = meta.str("kind", choices=MODULE_KINDS)
    scope = meta.str("scope", choices=MODULE_SCOPES)
    summary = meta.str("summary")
    entrypoint = meta.str("entrypoint", "impl:run")
    if not ENTRYPOINT_RE.fullmatch(entrypoint):
        raise ConfigError(f"{where}.entrypoint {entrypoint!r} must have format '<file_stem>:<callable>'")
    timeout_ms = meta.int("timeout_ms", TIMEOUT_MS_DEFAULT, lo=TIMEOUT_MS_MIN, hi=TIMEOUT_MS_MAX)
    requires = meta.strs("requires", ())
    bad_reqs = [pkg for pkg in requires if pkg not in MODE_A_ALLOWED_PACKAGES]
    if bad_reqs:
        raise ConfigError(
            f"{where}.requires contains disallowed Mode A packages: {', '.join(bad_reqs)}; "
            f"allowed: {', '.join(MODE_A_ALLOWED_PACKAGES)}"
        )

    ct_fields = meta.table("contract", required=True)
    contract = ModuleContract(
        inputs=ct_fields.str("inputs"),
        outputs=ct_fields.str("outputs"),
        deterministic=ct_fields.bool("deterministic", True),
        causal=ct_fields.bool("causal", True),
        domain_agnostic=ct_fields.bool("domain_agnostic", True),
    )
    ct_fields.done()

    att_fields = meta.table("attribution", required=True)
    attribution = ModuleAttribution(
        root_cause_class=att_fields.str("root_cause_class", choices=ROOT_CAUSE_CLASSES),
        mechanism=att_fields.str("mechanism"),
        generalization_scope=att_fields.str("generalization_scope"),
        why_not_patch=att_fields.str("why_not_patch"),
        evidence_refs=att_fields.strs("evidence_refs", ()),
    )
    att_fields.done()
    meta.done()

    return ModuleSpec(
        id=mod_id,
        version=version,
        kind=kind,
        scope=scope,
        summary=summary,
        entrypoint=entrypoint,
        timeout_ms=timeout_ms,
        requires=tuple(dict.fromkeys(requires)),
        contract=contract,
        attribution=attribution,
        root=mod_dir,
    )


def load_modules_from_dir(mod_root: Path) -> tuple[ModuleSpec, ...]:
    """Load all module specifications directly from a ``modules/`` directory."""

    root = Path(mod_root)
    if not root.exists():
        return ()
    if root.is_symlink() or not root.is_dir():
        raise ConfigError(f"{root}: modules path must be a regular directory")
    specs: list[ModuleSpec] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(".") or entry.name == "__pycache__":
            continue
        if entry.is_symlink():
            raise ConfigError(f"modules/{entry.name}: symlinks are not allowed")
        if not entry.is_dir():
            raise ConfigError(f"modules/{entry.name}: unexpected loose file inside modules/")
        specs.append(load_module_spec(entry))
    return tuple(specs)


def load_modules(harness_root: Path) -> tuple[ModuleSpec, ...]:
    """Load all capability modules declared under ``<harness_root>/modules/`` (empty if absent)."""

    return load_modules_from_dir(modules_dir(harness_root))


def _docstring_nodes(tree: ast.AST) -> set[ast.AST]:
    """Collect AST Constant nodes serving as module/class/function docstrings."""

    nodes: set[ast.AST] = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(body, list)
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            nodes.add(body[0].value)
    return nodes


def _top_level_defined_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
    return names


def _check_python_purity(
    py_path: Path,
    rel: str,
    *,
    local_stems: frozenset[str],
    is_test_file: bool,
    target_stems: Sequence[str],
) -> tuple[ast.Module | None, list[str]]:
    """Run AST Mode A import, safety, host-path, and strict zero-stem leak checks on one Python file."""

    problems: list[str] = []
    try:
        source = py_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return None, [f"{rel}: unreadable Python file ({exc})"]

    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        return None, [f"{rel}: syntax error at line {exc.lineno}: {exc.msg}"]

    allowed_tops = (
        _SAFE_STDLIB_MODULES
        | set(MODE_A_ALLOWED_PACKAGES)
        | {RUNTIME_MODULES_PACKAGE, "ecotk"}
        | set(local_stems)
    )
    os_aliases: set[str] = set()

    def _check_import_root(mod_name: str, lineno: int) -> None:
        top = mod_name.split(".", 1)[0]
        if top in ("ecogym_models", "ecogym"):
            problems.append(f"{rel}:{lineno}: Mode A module must not import {top!r}")
        elif top in _FORBIDDEN_MODE_B_PACKAGES:
            problems.append(
                f"{rel}:{lineno}: Mode B / external package {top!r} is forbidden in Mode A module"
            )
        elif top in _FORBIDDEN_STDLIB_MODULES:
            problems.append(f"{rel}:{lineno}: forbidden stdlib module {top!r} in Mode A module")
        elif top not in allowed_tops:
            problems.append(
                f"{rel}:{lineno}: disallowed import {top!r} in Mode A module "
                f"(allowed third-party packages: {', '.join(MODE_A_ALLOWED_PACKAGES)})"
            )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_import_root(alias.name, node.lineno)
                if alias.name == "os":
                    os_aliases.add(alias.asname or "os")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                _check_import_root(node.module, node.lineno)
                if node.module == "os":
                    for alias in node.names:
                        if alias.name in _FORBIDDEN_OS_ATTRS:
                            problems.append(
                                f"{rel}:{node.lineno}: forbidden os.{alias.name} import in Mode A module"
                            )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_DYNAMIC_CALLS:
                problems.append(
                    f"{rel}:{node.lineno}: dynamic call {node.func.id}() is forbidden in Mode A module"
                )
            elif isinstance(node.func, ast.Name) and node.func.id == "open" and not is_test_file:
                mode_arg: ast.AST | None = None
                if len(node.args) >= 2:
                    mode_arg = node.args[1]
                else:
                    for kw in node.keywords:
                        if kw.arg == "mode":
                            mode_arg = kw.value
                            break
                if (
                    isinstance(mode_arg, ast.Constant)
                    and isinstance(mode_arg.value, str)
                    and any(ch in mode_arg.value for ch in ("w", "a", "x", "+"))
                ):
                    problems.append(f"{rel}:{node.lineno}: file write mode open(..., {mode_arg.value!r}) is forbidden")
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in os_aliases
                and node.func.attr in _FORBIDDEN_OS_ATTRS
            ):
                problems.append(
                    f"{rel}:{node.lineno}: forbidden os.{node.func.attr}() call in Mode A module"
                )
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in os_aliases
            and node.attr in _FORBIDDEN_OS_ATTRS
        ):
            problems.append(f"{rel}:{node.lineno}: forbidden os.{node.attr} access in Mode A module")

    doc_nodes = _docstring_nodes(tree)
    norm_stems = sorted({str(s).strip().lower() for s in target_stems if str(s).strip() and len(str(s).strip()) >= 3})
    stem_patterns = [
        (stem, re.compile(rf"(?<![a-z0-9]){re.escape(stem)}(?![a-z0-9])", re.IGNORECASE))
        for stem in norm_stems
    ]
    leaked_stems: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in doc_nodes:
            val = node.value
            stripped = val.strip()
            if _ABS_HOST_PATH_RE.match(stripped):
                problems.append(
                    f"{rel}:{node.lineno}: absolute host path literal {stripped[:60]!r} is forbidden"
                )
            if stem_patterns:
                for line in val.splitlines()[:200]:
                    low = line.strip().lower()
                    if not low:
                        continue
                    for stem, pat in stem_patterns:
                        if pat.search(low):
                            leaked_stems.add(stem)

    if leaked_stems:
        shown = ", ".join(f"{s!r}" for s in sorted(leaked_stems)[:5])
        problems.append(
            f"{rel}: leaks task/target column stem(s) {shown} "
            "(modules must be strictly schema-driven & domain-agnostic)"
        )
    return tree, problems


def validate_modules(
    harness_root: Path,
    *,
    forbidden_terms: Sequence[str] = (),
    target_stems: Sequence[str] = (),
) -> list[str]:
    """Validate all capability modules under ``<harness_root>/modules/``; returns problem descriptions."""

    mroot = modules_dir(harness_root)
    if not mroot.exists():
        return []
    if mroot.is_symlink() or not mroot.is_dir():
        return ["modules must be a regular directory (symlinks are not allowed)"]

    problems: list[str] = []
    words = sorted(
        {str(t).strip() for t in forbidden_terms if str(t).strip() and len(str(t).strip()) >= 3},
        key=str.lower,
    )
    term_pat = (
        re.compile(
            "|".join(rf"(?<![A-Za-z0-9_]){re.escape(w)}(?![A-Za-z0-9_])" for w in words),
            re.IGNORECASE,
        )
        if words
        else None
    )

    for entry in sorted(mroot.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(".") or entry.name == "__pycache__":
            continue
        if entry.is_symlink():
            problems.append(f"modules/{entry.name}: symlinks are not allowed")
            continue
        if not entry.is_dir():
            problems.append(f"modules/{entry.name}: unexpected file in modules/ (expected modules/<module_id>/)")
            continue

        mod_rel = f"modules/{entry.name}"
        if not MODULE_ID_RE.fullmatch(entry.name):
            problems.append(f"{mod_rel}: directory name must match {MODULE_ID_RE.pattern}")

        # Walk module directory without following links; reject symlinks and collect files.
        py_files: list[Path] = []
        text_files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(entry, followlinks=False):
            kept = sorted(d for d in dirnames if not d.startswith(".") and d != "__pycache__")
            for d in kept:
                if os.path.islink(os.path.join(dirpath, d)):
                    problems.append(f"{mod_rel}/{d}: symlinks are not allowed")
            dirnames[:] = [d for d in kept if not os.path.islink(os.path.join(dirpath, d))]
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                fpath = Path(dirpath) / fname
                rel_p = f"{mod_rel}/{fpath.relative_to(entry).as_posix()}"
                if fpath.is_symlink():
                    problems.append(f"{rel_p}: symlinks are not allowed")
                    continue
                if not fpath.is_file():
                    problems.append(f"{rel_p}: only regular files are allowed")
                    continue
                if fpath.suffix == ".py":
                    py_files.append(fpath)
                if fpath.suffix in _TEXT_SUFFIXES:
                    text_files.append(fpath)

        spec: ModuleSpec | None = None
        try:
            spec = load_module_spec(entry)
        except (ConfigError, ValueError, OSError) as exc:
            problems.append(str(exc))

        if spec is not None:
            if not spec.contract.deterministic:
                problems.append(f"{mod_rel}/module.toml: contract.deterministic must be true")
            if not spec.contract.causal:
                problems.append(f"{mod_rel}/module.toml: contract.causal must be true")
            if not spec.contract.domain_agnostic:
                problems.append(f"{mod_rel}/module.toml: contract.domain_agnostic must be true")

        impl_path = entry / "impl.py"
        if not impl_path.is_file() or impl_path.is_symlink():
            problems.append(f"{mod_rel}: missing required impl.py")
        test_path = entry / "contract_test.py"
        if not test_path.is_file() or test_path.is_symlink():
            problems.append(f"{mod_rel}: missing required contract_test.py")

        entry_stem = spec.entrypoint_module if spec is not None else "impl"
        entry_file = entry / f"{entry_stem}.py"
        if spec is not None and entry_stem != "impl" and (not entry_file.is_file() or entry_file.is_symlink()):
            problems.append(f"{mod_rel}: entrypoint file {entry_stem}.py is missing")

        local_stems = frozenset(p.stem for p in py_files)
        parsed_trees: dict[Path, ast.Module] = {}
        for py_path in py_files:
            rel_p = f"{mod_rel}/{py_path.relative_to(entry).as_posix()}"
            tree, py_probs = _check_python_purity(
                py_path,
                rel_p,
                local_stems=local_stems,
                is_test_file=(py_path.name == "contract_test.py"),
                target_stems=target_stems,
            )
            problems.extend(py_probs)
            if tree is not None:
                parsed_trees[py_path] = tree

        if spec is not None and entry_file in parsed_trees:
            defined = _top_level_defined_names(parsed_trees[entry_file])
            if spec.entrypoint_callable not in defined:
                problems.append(
                    f"{mod_rel}/{entry_file.name}: missing declared entrypoint callable "
                    f"{spec.entrypoint_callable!r}"
                )

        if test_path.is_file() and not test_path.is_symlink():
            try:
                if not test_path.read_text(encoding="utf-8").strip():
                    problems.append(f"{mod_rel}/contract_test.py: contract test file must not be empty")
            except (OSError, UnicodeDecodeError):
                pass

        if term_pat is not None:
            for txt_path in text_files:
                rel_p = f"{mod_rel}/{txt_path.relative_to(entry).as_posix()}"
                try:
                    content = txt_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                hits = sorted({m.group(0) for m in term_pat.finditer(content)}, key=str.lower)
                if hits:
                    problems.append(f"{rel_p} names forbidden task-specific terms: {', '.join(hits[:5])}")

    return problems


def _make_writable_tree(path: Path) -> None:
    if path.is_symlink() or not path.exists():
        return
    if path.is_file():
        with contextlib.suppress(OSError):
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        return
    for dirpath, dirnames, filenames in os.walk(path, topdown=True, followlinks=False):
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
        with contextlib.suppress(OSError):
            os.chmod(dirpath, 0o755)
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if not fpath.is_symlink():
                with contextlib.suppress(OSError):
                    os.chmod(fpath, 0o644)


def _render_package_init(specs: Sequence[ModuleSpec]) -> str:
    """Generate the self-contained pure-stdlib ``harness_modules/__init__.py`` registry."""

    id_tuple = ", ".join(repr(s.id) for s in specs)
    if len(specs) == 1:
        id_tuple += ","
    return f'''"""Auto-generated read-only Mode A harness capability modules package."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

MODULE_IDS: tuple[str, ...] = ({id_tuple})
_MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"
_MANIFEST_CACHE: list[dict[str, Any]] | None = None
_CALLABLE_CACHE: dict[str, Any] = {{}}


def _load_manifest() -> list[dict[str, Any]]:
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is None:
        raw = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
        _MANIFEST_CACHE = list(raw.get("modules") or [])
    return _MANIFEST_CACHE


def list_modules() -> list[dict[str, Any]]:
    """Return metadata dicts for every runtime-callable capability module."""

    return [dict(item) for item in _load_manifest()]


def get_module(module_id: str) -> Any:
    """Resolve and cache the entrypoint callable for ``module_id``."""

    key = str(module_id).strip()
    if key in _CALLABLE_CACHE:
        return _CALLABLE_CACHE[key]
    entry = next((item for item in _load_manifest() if item.get("id") == key), None)
    if entry is None:
        raise KeyError(f"unknown harness module {{module_id!r}}; available: {{list(MODULE_IDS)}}")
    ep = str(entry.get("entrypoint") or "impl:run")
    mod_stem, fn_name = ep.split(":", 1)
    loaded = importlib.import_module(f"{{__name__}}.{{key}}.{{mod_stem}}")
    fn = getattr(loaded, fn_name, None)
    if not callable(fn):
        raise AttributeError(f"harness module {{key!r}} entrypoint {{ep!r}} is not callable")
    _CALLABLE_CACHE[key] = fn
    return fn


def invoke(module_id: str, *args: Any, **kwargs: Any) -> Any:
    """Invoke ``module_id``'s declared entrypoint callable with ``*args, **kwargs``."""

    return get_module(module_id)(*args, **kwargs)


__all__ = ["MODULE_IDS", "get_module", "invoke", "list_modules"]
'''


def materialize_modules_from_dir(mod_root: Path, dest_dir: Path) -> Path | None:
    """Materialize predictor/shared modules from a ``modules/`` directory into ``dest_dir`` (``harness_modules/``).

    Returns ``None`` without creating ``dest_dir`` when no ``predictor`` or ``shared`` modules exist.
    """

    root = Path(mod_root)
    if not root.exists() or root.is_symlink() or not root.is_dir():
        return None
    specs = [spec for spec in load_modules_from_dir(root) if spec.is_predictor_callable]
    if not specs:
        return None

    dest = Path(dest_dir)
    if dest.is_symlink():
        dest.unlink()
    elif dest.exists():
        _make_writable_tree(dest)
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    manifest = {
        "schema": MODULE_SCHEMA,
        "modules": [spec.to_dict() for spec in specs],
    }
    (dest / "manifest.json").write_text(
        json.dumps(jsonable(manifest), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (dest / "__init__.py").write_text(_render_package_init(specs), encoding="utf-8")

    for spec in specs:
        sub = dest / spec.id
        sub.mkdir(parents=True, exist_ok=True)
        for item in sorted(spec.root.iterdir(), key=lambda p: p.name):
            if item.name.startswith(".") or item.name == "__pycache__" or item.name == "contract_test.py":
                continue
            if item.is_symlink() or not item.is_file() or item.suffix != ".py":
                continue
            shutil.copyfile(item, sub / item.name)
        sub_init = sub / "__init__.py"
        if not sub_init.is_file():
            ep_mod = spec.entrypoint_module
            ep_fn = spec.entrypoint_callable
            lines = [f"from .{ep_mod} import {ep_fn}"]
            if ep_fn != "run":
                lines.append(f"run = {ep_fn}")
            lines.append(f'__all__ = [{ep_fn!r}]')
            sub_init.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return dest


def materialize_modules_package(harness_root: Path, dest_dir: Path) -> Path | None:
    """Materialize predictor/shared modules from ``<harness_root>/modules/`` into ``dest_dir``."""

    return materialize_modules_from_dir(modules_dir(harness_root), dest_dir)


def _collect_str_bindings(tree: ast.AST) -> dict[str, set[str]]:
    bindings: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            val = node.value.value.strip()
            if val:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        bindings.setdefault(tgt.id, set()).add(val)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            val = node.value.value.strip()
            if val:
                bindings.setdefault(node.target.id, set()).add(val)
    return bindings


def _resolve_str_arg(node: ast.AST, bindings: Mapping[str, set[str]]) -> set[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        val = node.value.strip()
        return {val} if val else set()
    if isinstance(node, ast.Name):
        return set(bindings.get(node.id, ()))
    return set()


def scan_predictor_module_usage(program_dir: Path, module_ids: Sequence[str]) -> dict[str, int]:
    """AST-scan ``program_dir`` Python files (excluding ``harness_modules/``) for runtime module usage counts.

    Returns ``{module_id: count}`` for modules with ``count > 0``.
    """

    root = Path(program_dir)
    known = {str(mid).strip() for mid in module_ids if str(mid).strip()}
    if not known or not root.is_dir() or root.is_symlink():
        return {}

    counts: dict[str, int] = {mid: 0 for mid in known}
    for py_path in sorted(root.rglob("*.py")):
        if py_path.is_symlink() or not py_path.is_file():
            continue
        rel_parts = py_path.relative_to(root).parts
        if any(part.startswith(".") or part == "__pycache__" for part in rel_parts):
            continue
        if rel_parts and rel_parts[0] == RUNTIME_MODULES_PACKAGE:
            continue
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8", errors="replace"), filename=py_path.name)
        except (OSError, SyntaxError):
            continue

        pkg_aliases: set[str] = set()
        direct_dispatch: dict[str, str] = {}
        bindings = _collect_str_bindings(tree)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == RUNTIME_MODULES_PACKAGE:
                        pkg_aliases.add(alias.asname or RUNTIME_MODULES_PACKAGE)
                    elif alias.name.startswith(f"{RUNTIME_MODULES_PACKAGE}."):
                        parts = alias.name.split(".")
                        if len(parts) >= 2 and parts[1] in known:
                            counts[parts[1]] += 1
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == RUNTIME_MODULES_PACKAGE:
                    for alias in node.names:
                        if alias.name in ("invoke", "get_module"):
                            direct_dispatch[alias.asname or alias.name] = alias.name
                        elif alias.name in known:
                            counts[alias.name] += 1
                elif node.module.startswith(f"{RUNTIME_MODULES_PACKAGE}."):
                    parts = node.module.split(".")
                    if len(parts) >= 2 and parts[1] in known:
                        counts[parts[1]] += 1

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn_name: str | None = None
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and (node.func.value.id in pkg_aliases or node.func.value.id == RUNTIME_MODULES_PACKAGE)
                and node.func.attr in ("invoke", "get_module")
            ):
                fn_name = node.func.attr
            elif isinstance(node.func, ast.Name) and node.func.id in direct_dispatch:
                fn_name = direct_dispatch[node.func.id]
            if fn_name is None:
                continue
            arg_nodes = [*node.args[:1], *(kw.value for kw in node.keywords if kw.arg == "module_id")]
            for arg_node in arg_nodes:
                for candidate_id in _resolve_str_arg(arg_node, bindings):
                    if candidate_id in known:
                        counts[candidate_id] += 1

    return {mid: cnt for mid, cnt in sorted(counts.items()) if cnt > 0}


def module_summary_markdown(modules: Sequence[ModuleSpec]) -> str:
    """Render a compact Markdown reference section for ``TASK.md``; returns ``""`` when empty."""

    if not modules:
        return ""
    lines = [
        "## Harness 能力模块（`modules/`）",
        "",
        "当前 Harness 预置了以下纯 CPU、领域无关的 Mode A 代码规则与功能模块（已通过离线契约验证）：",
        "",
        "| 模块 ID | 类型 | 作用域 | 对应根因 | 入口 | 说明 |",
        "|---|---|---|---|---|---|",
    ]
    has_predictor = False
    has_agent = False
    has_audit = False
    for spec in modules:
        if spec.is_predictor_callable:
            has_predictor = True
        if spec.is_agent_callable:
            has_agent = True
        if spec.is_audit_rule:
            has_audit = True
        summary_clean = " ".join(spec.summary.split()).replace("|", "/")[:120]
        lines.append(
            f"| `{spec.id}` | `{spec.kind}` | `{spec.scope}` | `{spec.attribution.root_cause_class}` "
            f"| `{spec.entrypoint}` | {summary_clean} |"
        )
    lines.append("")
    if has_predictor:
        lines.append(
            "- **在 `submission/predictor.py` 中调用（`predictor`/`shared`）**："
            "`from harness_modules import invoke, get_module, list_modules`；"
            "`harness_modules/` 由宿主自动同步挂载并在快照与裁判期保持自包含"
            "（即使洁净重写 `predictor.py` 也可直接导入）。"
        )
    if has_agent:
        lines.append(
            "- **在回合探索期通过 MCP 调用（`agent_tool`/`shared`）**："
            "可用 `list_modules` 查看模块输入/输出契约与归因说明，"
            "用 `run_module(module_id, args)` 在离线沙箱中运行模块。"
        )
    if has_audit:
        lines.append(
            "- **提交前自动审计规则（`audit_rule`）**："
            "`evaluate_local` 与 `submit` 会自动运行全部 `audit_rule` 模块并返回诊断告警。"
        )
    return "\n".join(lines) + "\n"


def modules_metadata_dicts(harness_root: Path) -> list[dict[str, object]]:
    """Return JSON-serializable metadata dicts for all valid modules under ``harness_root``."""

    try:
        specs = load_modules(harness_root)
    except (ConfigError, ValueError, OSError):
        return []
    return [spec.to_dict() for spec in specs]


__all__ = [
    "ENTRYPOINT_RE",
    "MODE_A_ALLOWED_PACKAGES",
    "MODULE_ID_RE",
    "MODULE_KINDS",
    "MODULE_SCHEMA",
    "MODULE_SCOPES",
    "ROOT_CAUSE_CLASSES",
    "RUNTIME_MODULES_PACKAGE",
    "TIMEOUT_MS_DEFAULT",
    "TIMEOUT_MS_MAX",
    "TIMEOUT_MS_MIN",
    "ModuleAttribution",
    "ModuleContract",
    "ModuleSpec",
    "load_module_spec",
    "load_modules",
    "load_modules_from_dir",
    "materialize_modules_from_dir",
    "materialize_modules_package",
    "module_summary_markdown",
    "modules_dir",
    "modules_metadata_dicts",
    "scan_predictor_module_usage",
    "validate_modules",
]
