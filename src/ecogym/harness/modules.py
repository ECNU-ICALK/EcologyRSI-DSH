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
import hashlib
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
MODE_A_PACKAGE_ALIASES: Mapping[str, str] = {
    "scikit-learn": "sklearn",
    "scikit_learn": "sklearn",
}

RUNTIME_MODULES_PACKAGE = "harness_modules"
MODULE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
ENTRYPOINT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*:[A-Za-z_][A-Za-z0-9_]*$")
TIMEOUT_MS_MIN = 100
TIMEOUT_MS_MAX = 10_000
TIMEOUT_MS_DEFAULT = 2000

_FORBIDDEN_STDLIB_MODULES: frozenset[str] = frozenset({
    "asyncio",
    "bdb",
    "builtins",
    "code",
    "codeop",
    "compileall",
    "concurrent",
    "ctypes",
    "dbm",
    "ensurepip",
    "fcntl",
    "ftplib",
    "gc",
    "genericpath",
    "http",
    "imaplib",
    "importlib",
    "inspect",
    "io",
    "marshal",
    "mmap",
    "multiprocessing",
    "nt",
    "ntpath",
    "os",
    "pdb",
    "pickle",
    "_pickle",
    "pkgutil",
    "poplib",
    "posix",
    "posixpath",
    "pty",
    "pydoc",
    "resource",
    "runpy",
    "selectors",
    "shelve",
    "shutil",
    "signal",
    "site",
    "smtplib",
    "socket",
    "socketserver",
    "sqlite3",
    "ssl",
    "subprocess",
    "sys",
    "sysconfig",
    "telnetlib",
    "tempfile",
    "termios",
    "threading",
    "tty",
    "urllib",
    "venv",
    "webbrowser",
    "xmlrpc",
    "zipimport",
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

_FORBIDDEN_DUNDER_ATTRS: frozenset[str] = frozenset({
    "__builtins__",
    "__globals__",
    "__import__",
    "__loader__",
    "__spec__",
    "__subclasses__",
})

_FORBIDDEN_REFLECTION_CALLS: frozenset[str] = frozenset({
    "globals",
    "locals",
    "vars",
})

_FORBIDDEN_PATH_WRITE_METHODS: frozenset[str] = frozenset({
    "chmod",
    "hardlink_to",
    "lchmod",
    "mkdir",
    "rmdir",
    "symlink_to",
    "touch",
    "unlink",
    "write_bytes",
    "write_text",
})

_PATH_MUTATE_METHODS: frozenset[str] = frozenset({
    "rename",
    "replace",
})

_ALLOWED_HARNESS_MODULES_EXPORTS: frozenset[str] = frozenset({
    "get_module",
    "invoke",
    "list_modules",
})

_ALLOWED_READ_MODES: frozenset[str] = frozenset({
    "r",
    "rb",
    "rt",
})

_ALLOWED_FUTURE_FEATURES: frozenset[str] = frozenset({
    "annotations",
    "division",
    "absolute_import",
    "print_function",
    "unicode_literals",
    "generators",
    "with_statement",
    "generator_stop",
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
_SAFE_STDLIB_MODULES: frozenset[str] = frozenset(
    name
    for name in sys.stdlib_module_names
    if not name.startswith("_") and name not in _FORBIDDEN_STDLIB_MODULES
)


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


def modules_tree_digest(harness_root: Path | None) -> str | None:
    """Deterministic SHA-256 digest of regular files under ``harness_root / 'modules'``, or ``None`` if absent/empty."""

    if not isinstance(harness_root, Path):
        return None
    mod_dir = harness_root / "modules"
    if mod_dir.is_symlink() or not mod_dir.is_dir():
        return None
    entries: list[tuple[str, Path]] = []
    try:
        for dirpath, dirnames, filenames in os.walk(mod_dir, topdown=True, followlinks=False):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if not d.startswith(".") and d != "__pycache__" and not (Path(dirpath) / d).is_symlink()
            )
            for fname in sorted(filenames):
                if fname.startswith(".") or fname.endswith(".pyc"):
                    continue
                fpath = Path(dirpath) / fname
                if fpath.is_symlink() or not fpath.is_file():
                    continue
                entries.append((fpath.relative_to(harness_root).as_posix(), fpath))
        if not entries:
            return None
        sha = hashlib.sha256(b"ecogym.harness-modules/1\n")
        for rel, fpath in sorted(entries, key=lambda item: item[0]):
            data = fpath.read_bytes()
            sha.update(f"{rel}\n{len(data)}\n".encode())
            sha.update(data)
        return sha.hexdigest()
    except OSError:
        return None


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
    raw_requires = meta.strs("requires", ())
    requires = tuple(
        MODE_A_PACKAGE_ALIASES.get(str(pkg).strip().lower(), str(pkg).strip())
        for pkg in raw_requires
    )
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


def load_modules_isolated_from_dir(mod_root: Path) -> tuple[tuple[ModuleSpec, ...], list[str]]:
    """Fault-isolated loader for ``modules/``: returns ``(valid_specs, errors)``.

    Unlike ``load_modules_from_dir`` (strict fail-fast), a malformed/empty/symlinked sibling
    entry records a structured error message while all valid sibling modules still load.
    """

    root = Path(mod_root)
    if not root.exists():
        return (), []
    if root.is_symlink() or not root.is_dir():
        return (), [f"{root}: modules path must be a regular directory"]
    specs: list[ModuleSpec] = []
    errors: list[str] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(".") or entry.name == "__pycache__":
            continue
        if entry.is_symlink():
            errors.append(f"modules/{entry.name}: symlinks are not allowed")
            continue
        if not entry.is_dir():
            errors.append(f"modules/{entry.name}: unexpected loose file inside modules/")
            continue
        try:
            specs.append(load_module_spec(entry))
        except (ConfigError, ValueError, OSError) as exc:
            errors.append(str(exc))
    return tuple(specs), errors


def load_modules_isolated(harness_root: Path) -> tuple[tuple[ModuleSpec, ...], list[str]]:
    """Fault-isolated loader for ``<harness_root>/modules/``: returns ``(valid_specs, errors)``."""

    return load_modules_isolated_from_dir(modules_dir(harness_root))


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


def _collect_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _collect_target_names(target.value, out)


def _top_level_bound_names_from_stmts(stmts: Sequence[ast.stmt], out: set[str]) -> None:
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                _collect_target_names(target, out)
        elif isinstance(node, ast.AnnAssign):
            _collect_target_names(node.target, out)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                out.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    out.add(alias.asname or alias.name)
        elif isinstance(node, ast.If):
            _top_level_bound_names_from_stmts(node.body, out)
            _top_level_bound_names_from_stmts(node.orelse, out)
        elif isinstance(node, ast.Try):
            _top_level_bound_names_from_stmts(node.body, out)
            for handler in node.handlers:
                _top_level_bound_names_from_stmts(handler.body, out)
            _top_level_bound_names_from_stmts(node.orelse, out)
            _top_level_bound_names_from_stmts(node.finalbody, out)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            _top_level_bound_names_from_stmts(node.body, out)


def _top_level_defined_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    _top_level_bound_names_from_stmts(tree.body, names)
    return names


def module_exported_symbols(spec: ModuleSpec, submodule: str | None = None) -> set[str] | None:
    """Return AST-verified exported symbol names for ``harness_modules.<spec.id>`` (or a submodule).

    Mirrors ``materialize_modules_from_dir`` exactly:
    - When ``submodule is None``:
      * If ``<spec.root>/__init__.py`` exists, returns its top-level bound/imported names plus
        direct submodule/subpackage names under ``spec.root``.
      * Otherwise returns the auto-generated package exports (declared entrypoint callable,
        ``"run"`` alias, all public top-level ``def``/``async def``/``class`` in ``<entrypoint_module>.py``)
        plus direct submodule/subpackage names under ``spec.root`` (e.g., ``"impl"``).
    - When ``submodule`` is specified (e.g., ``"impl"`` or ``"helpers.math"``):
      * Returns ``None`` if the submodule file/package does not exist.
      * Otherwise returns all top-level bound/imported names in that submodule (plus child submodule
        names if it is a subpackage directory).
    """

    root = Path(spec.root)
    if root.is_symlink() or not root.is_dir():
        return None

    def _direct_children(parent: Path) -> set[str]:
        children: set[str] = set()
        if parent.is_symlink() or not parent.is_dir():
            return children
        for item in parent.iterdir():
            if item.name.startswith(".") or item.name == "__pycache__" or item.is_symlink():
                continue
            if item.is_file() and item.suffix == ".py":
                if item.name in ("__init__.py", "contract_test.py") and parent == root:
                    continue
                if item.name != "__init__.py":
                    children.add(item.stem)
            elif item.is_dir():
                children.add(item.name)
        return children

    if submodule is None:
        exports: set[str] = _direct_children(root)
        init_path = root / "__init__.py"
        if init_path.is_file() and not init_path.is_symlink():
            try:
                tree = ast.parse(init_path.read_text(encoding="utf-8", errors="replace"), filename=init_path.name)
                exports.update(_top_level_defined_names(tree))
            except (OSError, SyntaxError):
                pass
            return exports
        ep_fn = spec.entrypoint_callable
        exports.add(ep_fn)
        if ep_fn != "run":
            exports.add("run")
        ep_path = root / f"{spec.entrypoint_module}.py"
        if ep_path.is_file() and not ep_path.is_symlink():
            try:
                ep_tree = ast.parse(ep_path.read_text(encoding="utf-8", errors="replace"), filename=ep_path.name)
                for stmt in ep_tree.body:
                    if (
                        isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                        and not stmt.name.startswith("_")
                    ):
                        exports.add(stmt.name)
            except (OSError, SyntaxError):
                pass
        return exports

    parts = [p for p in str(submodule).split(".") if p]
    if not parts or any(p in (".", "..") or p.startswith(".") or p == "__pycache__" for p in parts):
        return None
    if parts == ["contract_test"]:
        return None
    sub_base = root.joinpath(*parts)
    sub_py = sub_base.with_suffix(".py")
    if sub_py.is_file() and not sub_py.is_symlink():
        try:
            tree = ast.parse(sub_py.read_text(encoding="utf-8", errors="replace"), filename=sub_py.name)
            return _top_level_defined_names(tree)
        except (OSError, SyntaxError):
            return set()
    if sub_base.is_dir() and not sub_base.is_symlink():
        exports = _direct_children(sub_base)
        sub_init = sub_base / "__init__.py"
        if sub_init.is_file() and not sub_init.is_symlink():
            try:
                tree = ast.parse(sub_init.read_text(encoding="utf-8", errors="replace"), filename=sub_init.name)
                exports.update(_top_level_defined_names(tree))
            except (OSError, SyntaxError):
                pass
        return exports
    return None


def _is_path_expr(
    expr: ast.AST,
    *,
    path_cls_aliases: frozenset[str],
    pathlib_aliases: frozenset[str],
    path_vars: frozenset[str],
) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id in path_vars
    if isinstance(expr, ast.Call):
        fn = expr.func
        if isinstance(fn, ast.Name) and fn.id in path_cls_aliases:
            return True
        if (
            isinstance(fn, ast.Attribute)
            and isinstance(fn.value, ast.Name)
            and fn.value.id in pathlib_aliases
            and fn.attr in ("Path", "PurePath", "PosixPath", "WindowsPath")
        ):
            return True
        if (
            isinstance(fn, ast.Attribute)
            and fn.attr in (
                "absolute",
                "expanduser",
                "joinpath",
                "resolve",
                "with_name",
                "with_stem",
                "with_suffix",
            )
            and _is_path_expr(
                fn.value,
                path_cls_aliases=path_cls_aliases,
                pathlib_aliases=pathlib_aliases,
                path_vars=path_vars,
            )
        ):
            return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        return _is_path_expr(
            expr.left,
            path_cls_aliases=path_cls_aliases,
            pathlib_aliases=pathlib_aliases,
            path_vars=path_vars,
        )
    if isinstance(expr, ast.Attribute) and expr.attr in ("parent", "root"):
        return _is_path_expr(
            expr.value,
            path_cls_aliases=path_cls_aliases,
            pathlib_aliases=pathlib_aliases,
            path_vars=path_vars,
        )
    return False


def _collect_local_bound_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
            for arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ):
                names.add(arg.arg)
            if node.args.vararg is not None:
                names.add(node.args.vararg.arg)
            if node.args.kwarg is not None:
                names.add(node.args.kwarg.arg)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
    return names


def _check_python_purity(
    py_path: Path,
    rel: str,
    *,
    local_stems: frozenset[str],
    sibling_stems: frozenset[str] = frozenset(),
    valid_module_ids: frozenset[str] = frozenset(),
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
    allowed_hm_names = _ALLOWED_HARNESS_MODULES_EXPORTS | set(valid_module_ids)
    os_aliases: set[str] = set()
    hm_aliases: set[str] = set()
    pathlib_aliases: set[str] = set()
    path_cls_aliases: set[str] = set()
    local_bound = _collect_local_bound_names(tree)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top == "os":
                    os_aliases.add(alias.asname or top)
                elif alias.name == RUNTIME_MODULES_PACKAGE:
                    hm_aliases.add(alias.asname or RUNTIME_MODULES_PACKAGE)
                elif alias.name == "pathlib":
                    pathlib_aliases.add(alias.asname or "pathlib")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "pathlib":
            for alias in node.names:
                if alias.name in ("Path", "PurePath", "PosixPath", "WindowsPath"):
                    path_cls_aliases.add(alias.asname or alias.name)

    path_vars: set[str] = set()
    for _ in range(3):
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and _is_path_expr(
                node.value,
                path_cls_aliases=frozenset(path_cls_aliases),
                pathlib_aliases=frozenset(pathlib_aliases),
                path_vars=frozenset(path_vars),
            ):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id not in path_vars:
                        path_vars.add(tgt.id)
                        changed = True
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.value is not None
                and _is_path_expr(
                    node.value,
                    path_cls_aliases=frozenset(path_cls_aliases),
                    pathlib_aliases=frozenset(pathlib_aliases),
                    path_vars=frozenset(path_vars),
                )
                and node.target.id not in path_vars
            ):
                path_vars.add(node.target.id)
                changed = True
        if not changed:
            break

    def _check_import_root(mod_name: str, lineno: int) -> None:
        parts = mod_name.split(".")
        top = parts[0]
        if top in ("ecogym_models", "ecogym"):
            problems.append(f"{rel}:{lineno}: Mode A module must not import {top!r}")
        elif top in _FORBIDDEN_MODE_B_PACKAGES:
            problems.append(
                f"{rel}:{lineno}: Mode B / external package {top!r} is forbidden in Mode A module"
            )
        elif top in _FORBIDDEN_STDLIB_MODULES or (top.startswith("_") and top in sys.stdlib_module_names):
            problems.append(f"{rel}:{lineno}: forbidden stdlib module {top!r} in Mode A module")
        elif top == RUNTIME_MODULES_PACKAGE and len(parts) >= 2:
            if parts[1] not in valid_module_ids:
                problems.append(
                    f"{rel}:{lineno}: disallowed submodule {mod_name!r} under {RUNTIME_MODULES_PACKAGE!r}"
                )
        elif top not in allowed_tops:
            problems.append(
                f"{rel}:{lineno}: disallowed import {top!r} in Mode A module "
                f"(allowed third-party packages: {', '.join(MODE_A_ALLOWED_PACKAGES)})"
            )

    def _check_open_mode(call_node: ast.Call, *, arg_index: int, label: str) -> None:
        mode_arg: ast.AST | None = None
        if len(call_node.args) > arg_index:
            mode_arg = call_node.args[arg_index]
        else:
            for kw in call_node.keywords:
                if kw.arg == "mode":
                    mode_arg = kw.value
                    break
        if mode_arg is None:
            return
        if not (isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str)):
            problems.append(
                f"{rel}:{call_node.lineno}: dynamic file mode in {label}() is forbidden in Mode A module"
            )
            return
        if mode_arg.value not in _ALLOWED_READ_MODES:
            problems.append(
                f"{rel}:{call_node.lineno}: file write mode {label}(..., {mode_arg.value!r}) is forbidden"
            )

    forbidden_attr_names = (
        _FORBIDDEN_OS_ATTRS
        | _FORBIDDEN_DYNAMIC_CALLS
        | _FORBIDDEN_PATH_WRITE_METHODS
        | _FORBIDDEN_DUNDER_ATTRS
        | {"builtins", "importlib", "os", "sys"}
    )
    eff_siblings = sibling_stems or local_stems
    frozen_path_cls = frozenset(path_cls_aliases)
    frozen_pathlib = frozenset(pathlib_aliases)
    frozen_path_vars = frozenset(path_vars)
    direct_dyn_call_name_ids = {
        id(n.func)
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id in _FORBIDDEN_DYNAMIC_CALLS
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_import_root(alias.name, node.lineno)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    problems.append(
                        f"{rel}:{node.lineno}: wildcard import 'from ... import *' is forbidden in Mode A module"
                    )
            if node.level > 1:
                problems.append(
                    f"{rel}:{node.lineno}: parent relative import (level={node.level}) is forbidden in Mode A module"
                )
            elif node.level == 1:
                if node.module:
                    rel_head = node.module.split(".", 1)[0]
                    if rel_head not in eff_siblings:
                        problems.append(
                            f"{rel}:{node.lineno}: relative import '.{node.module}' outside module siblings "
                            "is forbidden in Mode A module"
                        )
                else:
                    for alias in node.names:
                        if alias.name != "*" and alias.name not in eff_siblings:
                            problems.append(
                                f"{rel}:{node.lineno}: relative import 'from . import {alias.name}' outside "
                                "module siblings is forbidden in Mode A module"
                            )
            elif node.module == "__future__":
                for alias in node.names:
                    if alias.name != "*" and alias.name not in _ALLOWED_FUTURE_FEATURES:
                        problems.append(
                            f"{rel}:{node.lineno}: disallowed __future__ import {alias.name!r} in Mode A module"
                        )
            elif node.module:
                _check_import_root(node.module, node.lineno)
                if node.module == "os":
                    for alias in node.names:
                        if alias.name in _FORBIDDEN_OS_ATTRS:
                            problems.append(
                                f"{rel}:{node.lineno}: forbidden os.{alias.name} import in Mode A module"
                            )
                elif node.module == RUNTIME_MODULES_PACKAGE:
                    for alias in node.names:
                        if alias.name != "*" and alias.name not in allowed_hm_names:
                            problems.append(
                                f"{rel}:{node.lineno}: disallowed import {alias.name!r} from "
                                f"{RUNTIME_MODULES_PACKAGE!r} (only module IDs or invoke/get_module/list_modules)"
                            )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fn_id = node.func.id
                if fn_id in _FORBIDDEN_DYNAMIC_CALLS:
                    problems.append(
                        f"{rel}:{node.lineno}: dynamic call {fn_id}() is forbidden in Mode A module"
                    )
                elif fn_id in _FORBIDDEN_REFLECTION_CALLS:
                    problems.append(
                        f"{rel}:{node.lineno}: reflection call {fn_id}() is forbidden in Mode A module"
                    )
                elif fn_id == "open" and not is_test_file:
                    _check_open_mode(node, arg_index=1, label="open")
                elif fn_id in ("getattr", "setattr", "delattr"):
                    target_arg = node.args[0] if node.args else None
                    attr_arg = node.args[1] if len(node.args) >= 2 else None
                    if (
                        isinstance(target_arg, ast.Name)
                        and (target_arg.id in os_aliases or target_arg.id in hm_aliases)
                    ):
                        problems.append(
                            f"{rel}:{node.lineno}: {fn_id}() on {target_arg.id!r} is forbidden in Mode A module"
                        )
                    elif not (isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str)):
                        problems.append(
                            f"{rel}:{node.lineno}: dynamic attribute name in {fn_id}() is forbidden in Mode A module"
                        )
                    elif attr_arg.value.startswith("_") or attr_arg.value in forbidden_attr_names:
                        problems.append(
                            f"{rel}:{node.lineno}: forbidden {fn_id}(..., {attr_arg.value!r}) in Mode A module"
                        )
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in os_aliases
                    and attr in _FORBIDDEN_OS_ATTRS
                ):
                    problems.append(
                        f"{rel}:{node.lineno}: forbidden os.{attr}() call in Mode A module"
                    )
                if not is_test_file:
                    if attr in _FORBIDDEN_PATH_WRITE_METHODS:
                        problems.append(
                            f"{rel}:{node.lineno}: filesystem write method .{attr}() is forbidden in Mode A module"
                        )
                    elif attr in _PATH_MUTATE_METHODS and _is_path_expr(
                        node.func.value,
                        path_cls_aliases=frozen_path_cls,
                        pathlib_aliases=frozen_pathlib,
                        path_vars=frozen_path_vars,
                    ):
                        problems.append(
                            f"{rel}:{node.lineno}: Path write method .{attr}() is forbidden in Mode A module"
                        )
                    elif attr == "open" and _is_path_expr(
                        node.func.value,
                        path_cls_aliases=frozen_path_cls,
                        pathlib_aliases=frozen_pathlib,
                        path_vars=frozen_path_vars,
                    ):
                        _check_open_mode(node, arg_index=0, label="Path.open")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_DUNDER_ATTRS:
                problems.append(
                    f"{rel}:{node.lineno}: forbidden dunder attribute .{node.attr} access in Mode A module"
                )
            elif (
                isinstance(node.value, ast.Name)
                and node.value.id in os_aliases
                and node.attr in _FORBIDDEN_OS_ATTRS
            ):
                problems.append(f"{rel}:{node.lineno}: forbidden os.{node.attr} access in Mode A module")
            elif (
                isinstance(node.value, ast.Name)
                and node.value.id in hm_aliases
                and node.attr not in allowed_hm_names
            ):
                problems.append(
                    f"{rel}:{node.lineno}: disallowed attribute {RUNTIME_MODULES_PACKAGE}.{node.attr} "
                    "in Mode A module"
                )
        elif (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in _FORBIDDEN_DYNAMIC_CALLS
            and node.id not in local_bound
            and id(node) not in direct_dyn_call_name_ids
        ):
            # Catch indirect aliasing like `e = eval; e(...)` (direct Call is already reported above).
            problems.append(
                f"{rel}:{node.lineno}: reference to forbidden builtin {node.id!r} in Mode A module"
            )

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

    valid_module_ids = frozenset(
        item.name
        for item in mroot.iterdir()
        if not item.name.startswith(".")
        and item.name != "__pycache__"
        and not item.is_symlink()
        and item.is_dir()
        and MODULE_ID_RE.fullmatch(item.name)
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
            sibling_stems = frozenset(
                item.stem if item.is_file() else item.name
                for item in py_path.parent.iterdir()
                if not item.name.startswith(".")
                and item.name != "__pycache__"
                and not item.is_symlink()
                and (item.is_dir() or (item.is_file() and item.suffix == ".py"))
            )
            tree, py_probs = _check_python_purity(
                py_path,
                rel_p,
                local_stems=local_stems,
                sibling_stems=sibling_stems,
                valid_module_ids=valid_module_ids,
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

    tpl_dir = Path(harness_root) / "template"
    if tpl_dir.is_dir() and not tpl_dir.is_symlink():
        imp_check = check_predictor_module_imports(tpl_dir, mroot)
        problems.extend(imp_check["problems"])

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

from typing import Any

MODULE_IDS: tuple[str, ...] = ({id_tuple})
_MANIFEST_CACHE: list[dict[str, Any]] | None = None
_CALLABLE_CACHE: dict[str, Any] = {{}}


def _load_manifest() -> list[dict[str, Any]]:
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is None:
        import json as _json
        from pathlib import Path as _Path

        manifest_path = _Path(__file__).resolve().parent / "manifest.json"
        raw = _json.loads(manifest_path.read_text(encoding="utf-8"))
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
    import importlib as _importlib

    loaded = _importlib.import_module(f"{{__name__}}.{{key}}.{{mod_stem}}")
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


def copy_module_python_tree(src_dir: Path, dst_dir: Path, *, include_tests: bool = False) -> None:
    """Recursively copy regular ``.py`` files from a module directory, preserving relative subpackages."""

    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(src, topdown=True, followlinks=False):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not d.startswith(".") and d != "__pycache__" and not (Path(dirpath) / d).is_symlink()
        )
        rel_dir = Path(dirpath).relative_to(src)
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            if not include_tests and rel_dir == Path(".") and fname == "contract_test.py":
                continue
            fpath = Path(dirpath) / fname
            if fpath.is_symlink() or not fpath.is_file() or fpath.suffix != ".py":
                continue
            out_path = dst / rel_dir / fname
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fpath, out_path)
            if rel_dir != Path("."):
                cur = out_path.parent
                while cur != dst and cur.is_relative_to(dst):
                    init_p = cur / "__init__.py"
                    if not init_p.exists():
                        init_p.write_text("", encoding="utf-8")
                    cur = cur.parent


def _materialize_module_specs(specs: Sequence[ModuleSpec], dest_dir: Path) -> Path | None:
    """Materialize pre-loaded predictor/shared ``ModuleSpec`` objects into ``dest_dir``."""

    pred_specs = [spec for spec in specs if spec.is_predictor_callable]
    if not pred_specs:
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
        "modules": [spec.to_dict() for spec in pred_specs],
    }
    (dest / "manifest.json").write_text(
        json.dumps(jsonable(manifest), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (dest / "__init__.py").write_text(_render_package_init(pred_specs), encoding="utf-8")

    for spec in pred_specs:
        sub = dest / spec.id
        copy_module_python_tree(spec.root, sub, include_tests=False)
        sub_init = sub / "__init__.py"
        if not sub_init.is_file():
            ep_mod = spec.entrypoint_module
            ep_fn = spec.entrypoint_callable
            exported: list[str] = [ep_fn]
            ep_path = sub / f"{ep_mod}.py"
            if ep_path.is_file():
                with contextlib.suppress(OSError, SyntaxError):
                    ep_tree = ast.parse(ep_path.read_text(encoding="utf-8", errors="replace"))
                    for stmt in ep_tree.body:
                        if (
                            isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                            and not stmt.name.startswith("_")
                            and stmt.name not in exported
                        ):
                            exported.append(stmt.name)
            lines = [f"from .{ep_mod} import {', '.join(exported)}"]
            if ep_fn != "run" and "run" not in exported:
                lines.append(f"run = {ep_fn}")
                exported.append("run")
            lines.append(f"__all__ = {exported!r}")
            sub_init.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return dest


def materialize_modules_from_dir(mod_root: Path, dest_dir: Path) -> Path | None:
    """Materialize predictor/shared modules from a ``modules/`` directory into ``dest_dir`` (``harness_modules/``).

    Returns ``None`` without creating ``dest_dir`` when no ``predictor`` or ``shared`` modules exist.
    """

    root = Path(mod_root)
    if not root.exists() or root.is_symlink() or not root.is_dir():
        return None
    specs = load_modules_from_dir(root)
    return _materialize_module_specs(specs, dest_dir)


def materialize_modules_from_dir_isolated(
    mod_root: Path, dest_dir: Path
) -> tuple[Path | None, list[str]]:
    """Fault-isolated materialization of ``modules/`` into ``dest_dir``: returns ``(dest_or_none, errors)``.

    Malformed/invalid sibling subdirectories record errors in ``errors`` while all valid predictor/shared
    sibling modules are still materialized cleanly into ``dest_dir``.
    """

    root = Path(mod_root)
    if not root.exists():
        return None, []
    if root.is_symlink() or not root.is_dir():
        return None, [f"{root}: modules path must be a regular directory"]
    specs, errors = load_modules_isolated_from_dir(root)
    dest = _materialize_module_specs(specs, dest_dir)
    return dest, errors


def materialize_modules_package(harness_root: Path, dest_dir: Path) -> Path | None:
    """Materialize predictor/shared modules from ``<harness_root>/modules/`` into ``dest_dir``."""

    return materialize_modules_from_dir(modules_dir(harness_root), dest_dir)


def materialize_modules_package_isolated(
    harness_root: Path, dest_dir: Path
) -> tuple[Path | None, list[str]]:
    """Fault-isolated materialization of ``<harness_root>/modules/`` into ``dest_dir``."""

    return materialize_modules_from_dir_isolated(modules_dir(harness_root), dest_dir)


_PACKAGE_TOP_LEVEL_EXPORTS: frozenset[str] = frozenset({
    "MODULE_IDS",
    "get_module",
    "invoke",
    "list_modules",
})
_IGNORED_MODULE_ATTRS: frozenset[str] = frozenset({
    "__all__",
    "__doc__",
    "__file__",
    "__loader__",
    "__name__",
    "__package__",
    "__path__",
    "__spec__",
})
_BROAD_EXCEPT_NAMES: frozenset[str] = frozenset({
    "Exception",
    "BaseException",
})


def _extract_handler_exception_names(handler_type: ast.expr | None) -> list[str]:
    if handler_type is None:
        return ["bare except"]
    if isinstance(handler_type, ast.Name):
        return [handler_type.id]
    if isinstance(handler_type, ast.Attribute):
        return [handler_type.attr]
    if isinstance(handler_type, ast.Tuple):
        out: list[str] = []
        for elt in handler_type.elts:
            out.extend(_extract_handler_exception_names(elt))
        return out
    return []


def _is_broad_except_handler(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    return any(nm in _BROAD_EXCEPT_NAMES for nm in _extract_handler_exception_names(handler.type))


def check_predictor_module_imports(
    program_dir: Path,
    modules_root: Path | None = None,
    *,
    specs: Sequence[ModuleSpec] | None = None,
    non_predictor_scopes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """AST-verify ``harness_modules`` imports/attribute accesses in ``program_dir`` and detect broad ``except`` traps.

    Catches stale/removed symbol names (``from harness_modules.<id> import <missing>`` or
    ``harness_modules.<id>.<missing>``) even when wrapped inside ``try ... except Exception:`` blocks,
    returning actionable ``missing_module_symbol`` diagnostics with exact missing symbol names and
    available exports, plus explicit warnings for broad ``try ... except Exception:`` blocks swallowing
    ``harness_modules`` imports.
    """

    root = Path(program_dir)
    if root.is_symlink() or not root.is_dir():
        return {
            "problems": [],
            "missing_symbols": [],
            "broad_except_warnings": [],
            "broad_except_hits": [],
            "module_load_errors": [],
        }

    load_errors: list[str] = []
    if specs is not None:
        loaded_specs = tuple(specs)
    elif modules_root is not None:
        loaded_specs, load_errors = load_modules_isolated_from_dir(Path(modules_root))
    else:
        loaded_specs = ()

    specs_by_id: dict[str, ModuleSpec] = {
        s.id: s for s in loaded_specs if s.is_predictor_callable
    }
    non_pred: dict[str, str] = {
        s.id: s.scope for s in loaded_specs if not s.is_predictor_callable
    }
    if non_predictor_scopes:
        for k, v in non_predictor_scopes.items():
            if k not in specs_by_id:
                non_pred[str(k)] = str(v)

    exports_cache: dict[tuple[str, str | None], set[str] | None] = {}

    def _get_exports(mod_id: str, submod: str | None = None) -> set[str] | None:
        key = (mod_id, submod)
        if key not in exports_cache:
            spec = specs_by_id.get(mod_id)
            exports_cache[key] = module_exported_symbols(spec, submod) if spec is not None else None
        return exports_cache[key]

    problems: list[str] = []
    missing_symbols: list[dict[str, Any]] = []
    broad_except_warnings: list[str] = []
    broad_except_hits: list[dict[str, Any]] = []
    seen_problems: set[str] = set()
    pkg = RUNTIME_MODULES_PACKAGE
    avail_mod_ids = sorted(specs_by_id.keys())

    for py_path in sorted(root.rglob("*.py")):
        if py_path.is_symlink() or not py_path.is_file():
            continue
        rel_parts = py_path.relative_to(root).parts
        if any(part.startswith(".") or part == "__pycache__" for part in rel_parts):
            continue
        if rel_parts and rel_parts[0] == pkg:
            continue
        rel_str = py_path.relative_to(root).as_posix()
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8", errors="replace"), filename=py_path.name)
        except (OSError, SyntaxError):
            continue

        # Identify which AST nodes sit inside a broad `try: ... except Exception:` block that imports harness_modules
        broad_try_nodes: dict[int, dict[str, Any]] = {}
        node_to_broad_try: dict[int, int] = {}

        for node in ast.walk(tree):
            if not isinstance(node, ast.Try):
                continue
            broad_handlers = [h for h in node.handlers if _is_broad_except_handler(h)]
            if not broad_handlers:
                continue
            hm_imports: list[str] = []
            body_nodes: list[ast.AST] = []
            for stmt in node.body:
                for sub in ast.walk(stmt):
                    body_nodes.append(sub)
                    if isinstance(sub, ast.Import):
                        for alias in sub.names:
                            if alias.name == pkg or alias.name.startswith(f"{pkg}."):
                                hm_imports.append(f"import {alias.name}")
                    elif isinstance(sub, ast.ImportFrom) and sub.module and (
                        sub.module == pkg or sub.module.startswith(f"{pkg}.")
                    ):
                        syms_txt = ", ".join(a.name for a in sub.names[:6])
                        hm_imports.append(f"from {sub.module} import {syms_txt}")
            if hm_imports:
                handler_names = sorted({
                    nm for h in broad_handlers for nm in _extract_handler_exception_names(h.type)
                })
                tid = id(node)
                broad_try_nodes[tid] = {
                    "file": rel_str,
                    "lineno": int(getattr(node, "lineno", 0) or 0),
                    "handlers": handler_names,
                    "imports": list(dict.fromkeys(hm_imports))[:6],
                    "masked_missing_symbols": [],
                }
                for sub in body_nodes:
                    node_to_broad_try.setdefault(id(sub), tid)

        # Bind aliases for attribute-access validation:
        # pkg_aliases: `import harness_modules as hm`
        # mod_aliases: `import harness_modules.foo as foo` / `from harness_modules import foo as f` -> (mod_id, submod)
        pkg_aliases: set[str] = set()
        mod_aliases: dict[str, tuple[str, str | None]] = {}

        def _record_missing(
            *,
            code: str,
            lineno: int,
            module_id: str,
            submodule: str | None,
            symbol: str,
            available: Sequence[str],
            node_id: int,
            detail: str,
            _rel_str: str = rel_str,
            _node_to_bt: Mapping[int, int] = node_to_broad_try,
            _bt_nodes: Mapping[int, dict[str, Any]] = broad_try_nodes,
        ) -> None:
            bt_id = _node_to_bt.get(node_id)
            masked = bt_id is not None
            mask_note = (
                " [MASKED BY BROAD `try...except Exception:` — this ImportError/AttributeError would silently "
                "nullify module callables to None instead of being a sandbox mount failure!]"
                if masked
                else ""
            )
            msg = f"{_rel_str}:{lineno}: {code}: {detail}{mask_note}"
            rec = {
                "code": code,
                "file": _rel_str,
                "lineno": lineno,
                "module_id": module_id,
                "submodule": submodule,
                "symbol": symbol,
                "available_exports": list(available)[:20],
                "masked_by_broad_except": masked,
                "message": msg,
            }
            missing_symbols.append(rec)
            if masked and bt_id in _bt_nodes:
                _bt_nodes[bt_id]["masked_missing_symbols"].append(
                    f"{module_id}.{symbol}" if symbol else module_id
                )
            if msg not in seen_problems:
                seen_problems.add(msg)
                problems.append(msg)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == pkg:
                        pkg_aliases.add(alias.asname or pkg)
                    elif alias.name.startswith(f"{pkg}."):
                        parts = alias.name.split(".")
                        mod_id = parts[1] if len(parts) >= 2 else ""
                        submod = ".".join(parts[2:]) if len(parts) >= 3 else None
                        if mod_id in non_pred:
                            _record_missing(
                                code="missing_module_symbol",
                                lineno=int(getattr(node, "lineno", 0) or 0),
                                module_id=mod_id,
                                submodule=submod,
                                symbol="",
                                available=avail_mod_ids,
                                node_id=id(node),
                                detail=(
                                    f"module {mod_id!r} has scope={non_pred[mod_id]!r} and is not "
                                    f"predictor-callable; available predictor modules: {avail_mod_ids}"
                                ),
                            )
                        elif mod_id not in specs_by_id:
                            _record_missing(
                                code="missing_module_symbol",
                                lineno=int(getattr(node, "lineno", 0) or 0),
                                module_id=mod_id,
                                submodule=submod,
                                symbol="",
                                available=avail_mod_ids,
                                node_id=id(node),
                                detail=(
                                    f"unknown module {mod_id!r} in 'import {alias.name}'; "
                                    f"available predictor modules: {avail_mod_ids}"
                                ),
                            )
                        elif submod is not None and _get_exports(mod_id, submod) is None:
                            top_exp = sorted(_get_exports(mod_id, None) or ())
                            _record_missing(
                                code="missing_module_symbol",
                                lineno=int(getattr(node, "lineno", 0) or 0),
                                module_id=mod_id,
                                submodule=submod,
                                symbol=submod,
                                available=top_exp,
                                node_id=id(node),
                                detail=(
                                    f"submodule {submod!r} does not exist under modules/{mod_id}/ "
                                    f"(imported via 'import {alias.name}'); available exports: {top_exp}"
                                ),
                            )
                        else:
                            if alias.asname:
                                mod_aliases[alias.asname] = (mod_id, submod)
                            else:
                                pkg_aliases.add(pkg)

            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == pkg:
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        if alias.name in _PACKAGE_TOP_LEVEL_EXPORTS:
                            continue
                        if alias.name in specs_by_id:
                            mod_aliases[alias.asname or alias.name] = (alias.name, None)
                            continue
                        if alias.name in non_pred:
                            _record_missing(
                                code="missing_module_symbol",
                                lineno=int(getattr(node, "lineno", 0) or 0),
                                module_id=alias.name,
                                submodule=None,
                                symbol=alias.name,
                                available=[*sorted(_PACKAGE_TOP_LEVEL_EXPORTS), *avail_mod_ids],
                                node_id=id(node),
                                detail=(
                                    f"module {alias.name!r} has scope={non_pred[alias.name]!r} and is not "
                                    f"exported in {pkg}; available predictor modules: {avail_mod_ids}"
                                ),
                            )
                        else:
                            _record_missing(
                                code="missing_module_symbol",
                                lineno=int(getattr(node, "lineno", 0) or 0),
                                module_id=alias.name,
                                submodule=None,
                                symbol=alias.name,
                                available=[*sorted(_PACKAGE_TOP_LEVEL_EXPORTS), *avail_mod_ids],
                                node_id=id(node),
                                detail=(
                                    f"symbol/module {alias.name!r} does not exist in {pkg} "
                                    f"(imported via 'from {pkg} import {alias.name}'); "
                                    f"available predictor modules: {avail_mod_ids}"
                                ),
                            )
                elif node.module.startswith(f"{pkg}."):
                    parts = node.module.split(".")
                    mod_id = parts[1] if len(parts) >= 2 else ""
                    submod = ".".join(parts[2:]) if len(parts) >= 3 else None
                    if mod_id in non_pred:
                        _record_missing(
                            code="missing_module_symbol",
                            lineno=int(getattr(node, "lineno", 0) or 0),
                            module_id=mod_id,
                            submodule=submod,
                            symbol=",".join(a.name for a in node.names[:4]),
                            available=avail_mod_ids,
                            node_id=id(node),
                            detail=(
                                f"module {mod_id!r} has scope={non_pred[mod_id]!r} and is not "
                                f"predictor-callable; available predictor modules: {avail_mod_ids}"
                            ),
                        )
                        continue
                    if mod_id not in specs_by_id:
                        _record_missing(
                            code="missing_module_symbol",
                            lineno=int(getattr(node, "lineno", 0) or 0),
                            module_id=mod_id,
                            submodule=submod,
                            symbol=",".join(a.name for a in node.names[:4]),
                            available=avail_mod_ids,
                            node_id=id(node),
                            detail=(
                                f"unknown module {mod_id!r} in 'from {node.module} import ...'; "
                                f"available predictor modules: {avail_mod_ids}"
                            ),
                        )
                        continue
                    avail_set = _get_exports(mod_id, submod)
                    if avail_set is None:
                        top_exp = sorted(_get_exports(mod_id, None) or ())
                        _record_missing(
                            code="missing_module_symbol",
                            lineno=int(getattr(node, "lineno", 0) or 0),
                            module_id=mod_id,
                            submodule=submod,
                            symbol=str(submod or ""),
                            available=top_exp,
                            node_id=id(node),
                            detail=(
                                f"submodule {submod!r} does not exist under modules/{mod_id}/ "
                                f"(imported via 'from {node.module} import ...'); "
                                f"available exports: {top_exp}"
                            ),
                        )
                        continue
                    avail_sorted = sorted(avail_set)
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        if alias.name not in avail_set:
                            spec_m = specs_by_id[mod_id]
                            src_hint = (
                                f"modules/{mod_id}/{submod.replace('.', '/')}.py"
                                if submod
                                else f"modules/{mod_id}/{spec_m.entrypoint_module}.py"
                            )
                            _record_missing(
                                code="missing_module_symbol",
                                lineno=int(getattr(node, "lineno", 0) or 0),
                                module_id=mod_id,
                                submodule=submod,
                                symbol=alias.name,
                                available=avail_sorted,
                                node_id=id(node),
                                detail=(
                                    f"symbol {alias.name!r} is not exported by {src_hint} "
                                    f"(imported via 'from {node.module} import {alias.name}'); "
                                    f"available exports: {avail_sorted}"
                                ),
                            )
                        else:
                            # If importing a submodule (e.g. `from harness_modules.foo import impl as fi`),
                            # track alias so `fi.missing_attr` is also verified!
                            cand_sub = f"{submod}.{alias.name}" if submod else alias.name
                            if _get_exports(mod_id, cand_sub) is not None:
                                mod_aliases[alias.asname or alias.name] = (mod_id, cand_sub)

        # Second pass: verify attribute accesses `harness_modules.<mod_id>.<attr>` and `<alias>.<attr>`
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            attr = node.attr
            if attr in _IGNORED_MODULE_ATTRS:
                continue
            # Pattern 1: `<mod_alias>.<attr>`
            if isinstance(node.value, ast.Name) and node.value.id in mod_aliases:
                mod_id, submod = mod_aliases[node.value.id]
                avail_set = _get_exports(mod_id, submod)
                if avail_set is not None and attr not in avail_set:
                    avail_sorted = sorted(avail_set)
                    target_disp = f"{pkg}.{mod_id}.{submod}" if submod else f"{pkg}.{mod_id}"
                    _record_missing(
                        code="missing_module_symbol",
                        lineno=int(getattr(node, "lineno", 0) or 0),
                        module_id=mod_id,
                        submodule=submod,
                        symbol=attr,
                        available=avail_sorted,
                        node_id=id(node),
                        detail=(
                            f"attribute {attr!r} does not exist on {target_disp} "
                            f"(accessed via '{node.value.id}.{attr}'); "
                            f"available exports: {avail_sorted}"
                        ),
                    )
            # Pattern 2: `<pkg_alias>.<mod_id>.<attr>`
            elif (
                isinstance(node.value, ast.Attribute)
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id in pkg_aliases
            ):
                mod_id = node.value.attr
                if mod_id in _PACKAGE_TOP_LEVEL_EXPORTS or mod_id in _IGNORED_MODULE_ATTRS:
                    continue
                if mod_id in specs_by_id:
                    avail_set = _get_exports(mod_id, None)
                    if avail_set is not None and attr not in avail_set:
                        avail_sorted = sorted(avail_set)
                        _record_missing(
                            code="missing_module_symbol",
                            lineno=int(getattr(node, "lineno", 0) or 0),
                            module_id=mod_id,
                            submodule=None,
                            symbol=attr,
                            available=avail_sorted,
                            node_id=id(node),
                            detail=(
                                f"attribute {attr!r} does not exist on {pkg}.{mod_id} "
                                f"(accessed via '{node.value.value.id}.{mod_id}.{attr}'); "
                                f"available exports: {avail_sorted}"
                            ),
                        )
                elif mod_id in non_pred:
                    _record_missing(
                        code="missing_module_symbol",
                        lineno=int(getattr(node, "lineno", 0) or 0),
                        module_id=mod_id,
                        submodule=None,
                        symbol=attr,
                        available=avail_mod_ids,
                        node_id=id(node),
                        detail=(
                            f"module {mod_id!r} has scope={non_pred[mod_id]!r} and is not "
                            f"predictor-callable; available predictor modules: {avail_mod_ids}"
                        ),
                    )
                else:
                    _record_missing(
                        code="missing_module_symbol",
                        lineno=int(getattr(node, "lineno", 0) or 0),
                        module_id=mod_id,
                        submodule=None,
                        symbol=attr,
                        available=avail_mod_ids,
                        node_id=id(node),
                        detail=(
                            f"unknown module {mod_id!r} accessed via "
                            f"'{node.value.value.id}.{mod_id}.{attr}'; "
                            f"available predictor modules: {avail_mod_ids}"
                        ),
                    )

        for hit in broad_try_nodes.values():
            broad_except_hits.append(hit)
            h_txt = ", ".join(hit["handlers"])
            imp_txt = "; ".join(hit["imports"][:3])
            masked_txt = (
                f"（已捕获被其掩盖的缺失符号：{', '.join(hit['masked_missing_symbols'][:4])}）"
                if hit["masked_missing_symbols"]
                else ""
            )
            broad_except_warnings.append(
                f"⚠ {hit['file']}:{hit['lineno']}: 检测到宽泛 `try ... except {h_txt}:` 块包裹了 "
                f"`{pkg}` 导入（{imp_txt}）{masked_txt}；宿主会自动为 predictor/shared 模块挂载 `{pkg}/`，"
                "宽泛 except 会把缺失/改名符号引起的 ImportError/AttributeError 静默吞成 NoneType 报错"
                "并诱发“沙箱未挂载 harness_modules”误诊。请移除宽泛 except 直接顶层导入。"
            )

    return {
        "problems": problems,
        "missing_symbols": missing_symbols,
        "broad_except_warnings": broad_except_warnings,
        "broad_except_hits": broad_except_hits,
        "module_load_errors": load_errors,
    }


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
            "支持 `from harness_modules.<id> import ...` 直接导入或 "
            "`from harness_modules import invoke, get_module, list_modules`；"
            "`harness_modules/` 由宿主自动同步挂载并在快照与裁判期保持自包含"
            "（即使洁净重写 `predictor.py` 也可直接导入，跨任务持续复用）。"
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

    specs, _errors = load_modules_isolated(harness_root)
    return [spec.to_dict() for spec in specs]


_SCAFFOLD_AUDIT_RULE_IMPL = (
    '"""Deterministic Mode A submission audit rule module."""\n\n\n'
    "def run(summary, selection, files):\n"
    '    """Return non-empty warning strings when a structural contract issue is detected."""\n\n'
    "    del selection, files\n"
    "    warnings = []\n"
    "    if isinstance(summary, dict):\n"
    "        cov = summary.get('coverage')\n"
    "        if isinstance(cov, (int, float)) and not isinstance(cov, bool) and float(cov) < 1.0:\n"
    "            warnings.append(f'incomplete local coverage: {float(cov):.2%}')\n"
    "    return warnings\n"
)

_SCAFFOLD_AGENT_TOOL_IMPL = (
    '"""Deterministic Mode A capability module."""\n\n'
    "import numpy as np\n\n\n"
    "def run(values, *, shrink=0.25):\n"
    '    """Compute a deterministic, schema-agnostic finite summary and damped anchor."""\n\n'
    "    arr = np.asarray(values, dtype=float).ravel()\n"
    "    finite = arr[np.isfinite(arr)]\n"
    "    if finite.size == 0:\n"
    "        return {'n': 0, 'last': 0.0, 'mean': 0.0, 'anchored': 0.0}\n"
    "    w = max(0.0, min(1.0, float(shrink)))\n"
    "    last = float(finite[-1])\n"
    "    mean = float(np.mean(finite))\n"
    "    anchored = (1.0 - w) * last + w * mean\n"
    "    return {'n': int(finite.size), 'last': last, 'mean': mean, 'anchored': float(anchored)}\n"
)

_SCAFFOLD_PREDICTOR_IMPL = (
    '"""Deterministic Mode A predictor capability module (fast-track compatible)."""\n\n'
    "import numpy as np\n\n\n"
    "def run(values, *, shrink=0.25):\n"
    '    """Return a deterministic, schema-agnostic mean-reversion anchor over finite observations."""\n\n'
    "    arr = np.asarray(values, dtype=float).ravel()\n"
    "    finite = arr[np.isfinite(arr)]\n"
    "    if finite.size == 0:\n"
    "        return 0.0\n"
    "    w = max(0.0, min(1.0, float(shrink)))\n"
    "    return float((1.0 - w) * float(finite[-1]) + w * float(np.mean(finite)))\n"
)

_SCAFFOLD_PREDICTOR_IMPL_SPLIT_VARIANT = (
    "import numpy as np\n\n\n"
    "def run(values, *, shrink=0.25):\n"
    "    arr = np.asarray(values, dtype=float).ravel()\n"
    "    finite = arr[np.isfinite(arr)]\n"
    "    if finite.size == 0:\n"
    "        return 0.0\n"
    "    w = max(0.0, min(1.0, float(shrink)))\n"
    "    last = float(finite[-1])\n"
    "    mean = float(np.mean(finite))\n"
    "    return float((1.0 - w) * last + w * mean)\n"
)


def scaffold_starter_impl(scope: str) -> str:
    """Return the canonical starter ``impl.py`` source emitted by ``scaffold_module`` for ``scope``."""

    clean = str(scope or "").strip()
    if clean == "audit_rule":
        return _SCAFFOLD_AUDIT_RULE_IMPL
    if clean in ("agent_tool", "shared"):
        return _SCAFFOLD_AGENT_TOOL_IMPL
    return _SCAFFOLD_PREDICTOR_IMPL


def _strip_leading_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def _canonical_impl_ast_signature(source_text: str) -> str | None:
    """Produce an alpha-normalized, docstring/comment/alias-invariant AST signature for ``impl.py``."""

    if not isinstance(source_text, str) or not source_text.strip():
        return None
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return None

    mod_alias_map: dict[str, str] = {}
    cleaned_top: list[ast.stmt] = []
    for stmt in _strip_leading_docstring(list(tree.body)):
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            continue
        if isinstance(stmt, ast.Import):
            new_aliases: list[ast.alias] = []
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                canon = f"__mod_{alias.name.replace('.', '_')}"
                mod_alias_map[bound] = canon
                new_aliases.append(ast.alias(name=alias.name, asname=canon))
            cleaned_top.append(ast.Import(names=new_aliases))
            continue
        cleaned_top.append(stmt)

    fn_counter = 0

    class _AlphaNormalizer(ast.NodeTransformer):
        def __init__(self, scope_map: dict[str, str], mod_map: dict[str, str]) -> None:
            self.scope_map = scope_map
            self.mod_map = mod_map
            self.var_counter = 0

        def _bind(self, name: str) -> str:
            if name not in self.scope_map:
                self.scope_map[name] = f"__v{self.var_counter}"
                self.var_counter += 1
            return self.scope_map[name]

        def visit_Name(self, node: ast.Name) -> ast.AST:
            if isinstance(node.ctx, ast.Store):
                return ast.Name(id=self._bind(node.id), ctx=node.ctx)
            if node.id in self.scope_map:
                return ast.Name(id=self.scope_map[node.id], ctx=node.ctx)
            if node.id in self.mod_map:
                return ast.Name(id=self.mod_map[node.id], ctx=node.ctx)
            return node

        def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.AST:
            norm_vals: list[ast.expr] = []
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    norm_vals.append(ast.Constant(value="__FSTR__"))
                elif isinstance(part, ast.FormattedValue):
                    norm_vals.append(
                        ast.FormattedValue(
                            value=self.visit(part.value),
                            conversion=-1,
                            format_spec=None,
                        )
                    )
                else:
                    norm_vals.append(self.visit(part))
            return ast.JoinedStr(values=norm_vals)

        def visit_keyword(self, node: ast.keyword) -> ast.AST:
            return ast.keyword(arg=node.arg, value=self.visit(node.value))

    norm_top: list[ast.stmt] = []
    for stmt in cleaned_top:
        if isinstance(stmt, ast.FunctionDef):
            fn_name = f"__fn{fn_counter}"
            fn_counter += 1
            scope_map: dict[str, str] = {}
            normalizer = _AlphaNormalizer(scope_map, mod_alias_map)
            all_args = [
                *stmt.args.posonlyargs,
                *stmt.args.args,
                *stmt.args.kwonlyargs,
            ]
            norm_args: list[ast.arg] = []
            for a in all_args:
                norm_args.append(ast.arg(arg=normalizer._bind(a.arg), annotation=None))
            # Collect positional and kwonly default values; normalize numeric defaults.
            raw_defaults: list[ast.expr | None] = [
                *([None] * (len(stmt.args.posonlyargs) + len(stmt.args.args) - len(stmt.args.defaults))),
                *stmt.args.defaults,
                *stmt.args.kw_defaults,
            ]
            norm_defaults: list[ast.expr] = []
            for d in raw_defaults:
                if d is None:
                    continue
                if isinstance(d, ast.Constant) and isinstance(d.value, (int, float)) and not isinstance(d.value, bool):
                    norm_defaults.append(ast.Constant(value="__NUM_DEFAULT__"))
                else:
                    norm_defaults.append(normalizer.visit(d))
            raw_body = _strip_leading_docstring(list(stmt.body))
            norm_body: list[ast.stmt] = []
            for b_stmt in raw_body:
                # Ignore no-op `del param1, param2` statements used only to silence unused-arg warnings
                if isinstance(b_stmt, ast.Delete) and all(
                    isinstance(t, ast.Name) and t.id in scope_map for t in b_stmt.targets
                ):
                    continue
                visited = normalizer.visit(b_stmt)
                if isinstance(visited, ast.stmt):
                    norm_body.append(visited)
            norm_top.append(
                ast.FunctionDef(
                    name=fn_name,
                    args=ast.arguments(
                        posonlyargs=[],
                        args=norm_args,
                        vararg=stmt.args.vararg,
                        kwonlyargs=[],
                        kw_defaults=[],
                        kwarg=stmt.args.kwarg,
                        defaults=norm_defaults,
                    ),
                    body=norm_body,
                    decorator_list=[],
                    returns=None,
                )
            )
        else:
            norm_top.append(stmt)

    norm_mod = ast.Module(body=norm_top, type_ignores=[])
    return ast.dump(norm_mod, include_attributes=False)


_BOILERPLATE_AST_SIGNATURES: frozenset[str] = frozenset(
    sig
    for src in (
        _SCAFFOLD_AUDIT_RULE_IMPL,
        _SCAFFOLD_AGENT_TOOL_IMPL,
        _SCAFFOLD_PREDICTOR_IMPL,
        _SCAFFOLD_PREDICTOR_IMPL_SPLIT_VARIANT,
    )
    if (sig := _canonical_impl_ast_signature(src)) is not None
)


def is_scaffold_boilerplate_impl(source_text: str) -> bool:
    """Return ``True`` when ``source_text`` structurally matches an unedited ``scaffold_module`` starter.

    Uses AST-normalized structural matching against the canonical starter templates emitted by
    ``scaffold_module`` (``audit_rule``, ``agent_tool``/``shared``, and ``predictor``
    ``(1-w)*last + w*mean`` stub), ignoring docstrings, comments, whitespace, import aliases,
    identifier renaming, and trivial default-parameter numeric tweaks.
    """

    sig = _canonical_impl_ast_signature(source_text)
    return bool(sig is not None and sig in _BOILERPLATE_AST_SIGNATURES)


__all__ = [
    "ENTRYPOINT_RE",
    "MODE_A_ALLOWED_PACKAGES",
    "MODE_A_PACKAGE_ALIASES",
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
    "check_predictor_module_imports",
    "copy_module_python_tree",
    "is_scaffold_boilerplate_impl",
    "load_module_spec",
    "load_modules",
    "load_modules_from_dir",
    "load_modules_isolated",
    "load_modules_isolated_from_dir",
    "materialize_modules_from_dir",
    "materialize_modules_from_dir_isolated",
    "materialize_modules_package",
    "materialize_modules_package_isolated",
    "module_exported_symbols",
    "module_summary_markdown",
    "modules_dir",
    "modules_metadata_dicts",
    "modules_tree_digest",
    "scaffold_starter_impl",
    "scan_predictor_module_usage",
    "validate_modules",
]
