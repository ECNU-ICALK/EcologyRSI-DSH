"""V37 Anti-Patching Static Advisories, Gain-Concentration Telemetry & Attribution Validation.

Pure standard-library Layer 9 (``evolution``) module providing non-blocking, anti-Goodhart
advisories that surface symptom-patching anti-patterns without rejecting legitimate solutions:

- ``analyze_patch_smells``: AST-scoped detector for schema-fingerprint branches, hardcoded
  literal horizon ladders, silent exception swallowing, and single-stem branches (restricted to
  ``added_lines`` when supplied so untouched legacy code never creates noise).
- ``compute_gain_concentration``: cross-task & cross-group gain concentration telemetry flagging
  candidates whose local lift comes predominantly from a single task or a single group.
- ``validate_attribution_fields``: checks V37 root-cause attribution completeness on structured
  proposal frontmatter (``HypothesisSpec`` v2 or dict) and emits constructive advisories.

Core-purity invariant: strictly domain-agnostic, zero domain/dataset/external-library identifiers.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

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

CAPABILITY_FORMS: tuple[str, ...] = (
    "code_module",
    "skill",
    "hook",
    "template_model",
    "prompt_memory",
    "mode_b_model",
)

_ROOT_CAUSE_SET: frozenset[str] = frozenset(ROOT_CAUSE_CLASSES)
_CAPABILITY_FORM_SET: frozenset[str] = frozenset(CAPABILITY_FORMS)

_SCHEMA_LEN_NAMES: frozenset[str] = frozenset({
    "targets",
    "target_cols",
    "target_names",
    "columns",
    "cols",
    "col_names",
    "feature_cols",
    "exog_cols",
    "known_future_columns",
    "future_cols",
    "horizons",
})
_SCHEMA_SPEC_KEYS: frozenset[str] = frozenset({
    "targets",
    "columns",
    "horizons",
    "known_future_columns",
    "future_pairings",
    "target_covariate_pairings",
})
_HORIZON_VAR_NAMES: frozenset[str] = frozenset({
    "h",
    "hor",
    "horizon",
    "horizons",
    "h_step",
    "h_val",
    "step_h",
    "lead",
    "lead_step",
})
_LOGGING_CALL_NAMES: frozenset[str] = frozenset({
    "warn",
    "warning",
    "error",
    "exception",
    "info",
    "debug",
    "log",
    "print",
    "write",
    "append",
    "add",
    "record",
    "record_error",
    "log_error",
})
_FALLBACK_RETURN_NAMES: frozenset[str] = frozenset({
    "base",
    "baseline",
    "pred",
    "preds",
    "fallback",
    "default",
    "out",
    "result",
    "y_base",
    "base_pred",
    "naive",
    "persistence",
})

_SYMPTOM_BOILERPLATE_RE = re.compile(
    r"^(?:"
    r"tbd|none|n/a|todo|fix(?:ed)?|bug\s*fix|quick\s*fix|hotfix|patch|workaround|"
    r"修复(?:报错|错误|漏洞|负分|塌陷|问题|异常)?|打补丁|临时(?:修复|兜底|处理)|"
    r"加(?:裁剪|兜底|特判|判断|阈值)|微调(?:参数|阈值|权重)"
    r")[。.\s!！]*$",
    re.IGNORECASE,
)
_SYMPTOM_ONLY_HINT_RE = re.compile(
    r"(?:仅|只)(?:针对|修补|修复).{0,12}(?:单(?:个)?任务|单(?:个)?回合|该任务|这(?:个|几)个任务|报错|负分)"
    r"|(?:单任务|单回合).{0,8}(?:打补丁|特判|硬裁剪)"
    r"|\b(?:patch(?:ing)?|hotfix|band[- ]?aid)\s+(?:for|on)\s+"
    r"(?:(?:a|the)\s+)?(?:one|single|this)\s+(?:task|episode)\b",
    re.IGNORECASE,
)
_CLAUSE_BREAK_RE = re.compile(r"[。；;!?！？\n]")
_ADVERSATIVE_PIVOT_RE = re.compile(
    r"(?:但是|然而|不过|但|\b(?:but|however|yet)\b)",
    re.IGNORECASE,
)
_NEGATION_PREFIX_RE = re.compile(
    r"(?:不依赖|不针对|不做|不用|不再|并非|不是|而非|而不是|避免|拒绝|杜绝|禁止|消除|移除|去除|无(?:需|须)?|"
    r"\b(?:not|never|avoid(?:ing)?|without|no|non[- ]?|rather\s+than|instead\s+of|eliminat(?:e|es|ed|ing))\b)"
    r"[^。；;!?！？\n]{0,28}$",
    re.IGNORECASE,
)
_REGEX_CALL_ATTRS: frozenset[str] = frozenset({"search", "match", "compile", "fullmatch", "findall", "sub"})
_REGEX_META_HINT_RE = re.compile(r"(?:\||\.\*|\.\+|\(\?|\\b|\\d|\\w|\\s|\[[^\]]+\])")
_REGEX_ESCAPE_RE = re.compile(r"\\.")
_REGEX_CHARCLASS_RE = re.compile(r"\[[^\]]*\]")
_REGEX_FLAG_GROUP_RE = re.compile(r"\(\?[a-zA-Z-]+\)")
_GENERIC_SCHEMA_TOKENS: frozenset[str] = frozenset({
    "time", "timestamp", "datetime", "date", "step", "steps", "index", "idx",
    "mean", "median", "mode", "std", "var", "min", "max", "sum", "count", "rank",
    "value", "values", "val", "vals", "data", "item", "items", "name", "names",
    "target", "targets", "column", "columns", "col", "cols", "role", "roles",
    "feature", "features", "feat", "exog", "exogenous", "action", "actions",
    "control", "controls", "ctrl", "state", "states", "environment", "forecast",
    "future", "past", "history", "horizon", "horizons", "bounds", "baseline",
    "baselines", "unit", "units", "label", "labels", "task", "tasks", "title",
    "spec", "specs", "series", "panel", "segment", "segment_id", "episode",
    "group", "groups", "strata", "weight", "weights", "scale", "scales",
    "delta", "diff", "rate", "ratio", "level", "trend", "drift", "shift",
    "lag", "lags", "lead", "leads", "roll", "rolling", "window", "season",
    "season_steps", "history_steps", "known_future_columns", "known_future_specs",
    "future_pairings", "target_covariate_pairings", "vintage", "true", "false", "none", "null", "nan",
    "float", "int", "str", "list", "dict", "bool", "type", "kind", "scope",
    "status", "error", "errors", "score", "scores", "pred", "preds", "model",
    "resid", "residual", "base", "anchor", "norm", "linear", "ridge", "tree",
    "next", "prev", "curr", "current", "last", "first", "init", "start", "end",
    "total", "all", "any", "high", "low", "upper", "lower", "left", "right",
    "input", "output", "signal", "sensor", "raw", "clean", "valid", "test", "train",
    "stat", "stats", "log", "day", "days", "row", "rows", "key", "keys", "len",
    "set", "get", "fit", "pre", "out", "avg", "run", "new", "old", "top", "not",
    "and", "for", "pos", "neg", "err", "res", "gap", "obs", "sim", "est", "ref",
    "aux", "dim", "eps", "tol", "cap", "bin", "map", "tag", "sec", "hrs", "use",
    "mid", "net", "box", "cut", "add", "sub", "div", "mul", "abs", "pow", "sin",
    "cos", "exp", "pct", "num", "cnt", "now", "cur", "act", "env", "tgt", "src",
    "dst", "tmp", "dir", "cfg", "arg", "opt", "vec", "mat", "arr", "mod", "rec",
    "seg", "cal", "rel", "req", "buf", "msg", "fmt", "pat", "txt", "inc", "dec",
    "oof", "snr", "voi", "ood", "age", "one", "two", "per", "via", "has", "was",
    "are", "can", "may", "off", "yes", "non", "inf",
})


def format_attribution_enum_reference() -> str:
    """Return canonical, auto-generated Markdown reference for attribution enums (SSoT)."""

    rc_list = ", ".join(f"`{v}`" for v in ROOT_CAUSE_CLASSES)
    cf_list = ", ".join(f"`{v}`" for v in CAPABILITY_FORMS)
    return (
        f"- `root_cause_class` 合法枚举：{rc_list}\n"
        f"- `capability_form` 合法枚举：{cf_list}"
    )


def _has_unnegated_symptom_hint(text: str) -> bool:
    """True when ``text`` asserts a single-task/episode patch without an immediately preceding negation."""

    if not text:
        return False
    for match in _SYMPTOM_ONLY_HINT_RE.finditer(text):
        prefix = text[max(0, match.start() - 40) : match.start()]
        # Trim to the active clause after any sentence break or adversative pivot ("但"/"but").
        parts = _CLAUSE_BREAK_RE.split(prefix)
        clause = parts[-1] if parts else prefix
        pivots = list(_ADVERSATIVE_PIVOT_RE.finditer(clause))
        if pivots:
            clause = clause[pivots[-1].end() :]
        if _NEGATION_PREFIX_RE.search(clause):
            continue
        return True
    return False


@dataclass(frozen=True, slots=True)
class PatchSmell:
    """One non-blocking static advisory describing a potential symptom-patching anti-pattern."""

    kind: str
    path: str
    lineno: int
    message: str
    suggestion: str


def _lines_intersect(start: int, end: int | None, added_lines: set[int] | None) -> bool:
    if added_lines is None:
        return True
    stop = end if (end is not None and end >= start) else start
    return any(ln in added_lines for ln in range(start, stop + 1))


def _is_int_literal(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    return None


def _is_schema_collection_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id.lower() in _SCHEMA_LEN_NAMES
    if isinstance(node, ast.Attribute):
        return node.attr.lower() in _SCHEMA_LEN_NAMES
    if isinstance(node, ast.Subscript):
        sl = node.slice
        if isinstance(sl, ast.Constant) and isinstance(sl.value, str) and sl.value.lower() in _SCHEMA_SPEC_KEYS:
            return True
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
            arg0 = node.args[0]
            if (
                isinstance(arg0, ast.Constant)
                and isinstance(arg0.value, str)
                and arg0.value.lower() in _SCHEMA_SPEC_KEYS
            ):
                return True
        if isinstance(node.func, ast.Name) and node.func.id in ("list", "tuple", "set", "sorted") and node.args:
            return _is_schema_collection_expr(node.args[0])
    return False


def _is_len_of_schema(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "len"
        and len(node.args) == 1
        and _is_schema_collection_expr(node.args[0])
    )


def _is_const_seq_of_ge2(node: ast.AST) -> bool:
    if not isinstance(node, (ast.List, ast.Tuple, ast.Set)) or len(node.elts) < 2:
        return False
    return all(isinstance(elt, ast.Constant) and isinstance(elt.value, (int, float, str)) for elt in node.elts)


def _has_schema_fingerprint_compare(test: ast.AST) -> tuple[bool, int]:
    for sub in ast.walk(test):
        if not isinstance(sub, ast.Compare) or len(sub.ops) != len(sub.comparators):
            continue
        operands = [sub.left, *sub.comparators]
        for idx, op in enumerate(sub.ops):
            lhs, rhs = operands[idx], operands[idx + 1]
            # Pattern 1: len(targets) == 4 / len(cols) in (12, 17)
            if isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)):
                if _is_len_of_schema(lhs):
                    lit = _is_int_literal(rhs)
                    if (lit is not None and lit >= 2) or (
                        isinstance(rhs, (ast.List, ast.Tuple, ast.Set))
                        and any((v := _is_int_literal(e)) is not None and v >= 2 for e in rhs.elts)
                    ):
                        return True, getattr(sub, "lineno", getattr(test, "lineno", 1))
                if _is_len_of_schema(rhs):
                    lit = _is_int_literal(lhs)
                    if lit is not None and lit >= 2:
                        return True, getattr(sub, "lineno", getattr(test, "lineno", 1))
                # Pattern 2: horizons == [1, 6, 24] / tuple(horizons) == (1, 6, 24)
                if (_is_schema_collection_expr(lhs) and _is_const_seq_of_ge2(rhs)) or (
                    _is_schema_collection_expr(rhs) and _is_const_seq_of_ge2(lhs)
                ):
                    return True, getattr(sub, "lineno", getattr(test, "lineno", 1))
    return False, 0


def _extract_horizon_switch_literals(test: ast.AST) -> tuple[str | None, set[int]]:
    """If ``test`` switches on a horizon variable against literal integers, return ``(var_name, ints)``."""

    for sub in ast.walk(test):
        if not isinstance(sub, ast.Compare) or len(sub.ops) != 1:
            continue
        op = sub.ops[0]
        lhs, rhs = sub.left, sub.comparators[0]
        if not isinstance(op, (ast.Eq, ast.In, ast.LtE, ast.Lt, ast.GtE, ast.Gt)):
            continue
        var_name: str | None = None
        other: ast.AST | None = None
        if isinstance(lhs, ast.Name) and lhs.id.lower() in _HORIZON_VAR_NAMES:
            var_name, other = lhs.id, rhs
        elif isinstance(rhs, ast.Name) and rhs.id.lower() in _HORIZON_VAR_NAMES:
            var_name, other = rhs.id, lhs
        if var_name is None or other is None:
            continue
        if isinstance(op, ast.Eq):
            lit = _is_int_literal(other)
            if lit is not None:
                return var_name, {lit}
        elif isinstance(op, ast.In) and isinstance(other, (ast.List, ast.Tuple, ast.Set)):
            vals = {v for e in other.elts if (v := _is_int_literal(e)) is not None}
            if vals:
                return var_name, vals
    return None, set()


def _is_broad_exception(exc_type: ast.AST | None) -> bool:
    if exc_type is None:
        return True
    if isinstance(exc_type, ast.Name):
        return exc_type.id in ("Exception", "BaseException")
    if isinstance(exc_type, ast.Tuple):
        return any(isinstance(elt, ast.Name) and elt.id in ("Exception", "BaseException") for elt in exc_type.elts)
    return False


def _is_trivial_fallback_value(val: ast.AST | None) -> bool:
    if val is None:
        return True
    if isinstance(val, ast.Constant):
        return True
    if isinstance(val, ast.Name):
        low = val.id.lower()
        return low in _FALLBACK_RETURN_NAMES or any(tok in low for tok in ("base", "fallback", "default", "naive"))
    if isinstance(val, (ast.List, ast.Tuple, ast.Dict)):
        return len(getattr(val, "elts", getattr(val, "keys", ()))) <= 2
    if isinstance(val, ast.Call):
        fn = val.func
        if isinstance(fn, ast.Attribute) and fn.attr in ("copy", "zeros", "zeros_like", "full", "full_like"):
            return True
    if isinstance(val, ast.Subscript):
        return _is_trivial_fallback_value(val.value)
    return False


def _handler_logs_or_reraises(handler: ast.ExceptHandler) -> bool:
    for node in ast.walk(handler):
        if isinstance(node, ast.Raise):
            return True
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id.lower() in _LOGGING_CALL_NAMES:
                return True
            if isinstance(fn, ast.Attribute) and fn.attr.lower() in _LOGGING_CALL_NAMES:
                return True
    return False


def _is_simple_import_attr_expr(val: ast.AST | None) -> bool:
    if val is None or isinstance(val, (ast.Constant, ast.Name)):
        return True
    if isinstance(val, ast.Attribute):
        return _is_simple_import_attr_expr(val.value)
    if isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id in ("getattr", "hasattr", "bool"):
        return all(_is_simple_import_attr_expr(a) for a in val.args)
    return False


def _is_optional_import_try(try_node: ast.AST) -> bool:
    """True when a ``try:`` body only performs optional imports and trivial availability/version bindings."""

    raw_body = getattr(try_node, "body", None)
    if not isinstance(raw_body, list):
        return False
    stmts = [
        stmt
        for stmt in raw_body
        if not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
    ]
    if not stmts:
        return False
    has_import = False
    for stmt in stmts:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            has_import = True
            continue
        if isinstance(stmt, ast.Assign) and _is_simple_import_attr_expr(stmt.value):
            continue
        if isinstance(stmt, ast.AnnAssign) and _is_simple_import_attr_expr(stmt.value):
            continue
        return False
    return has_import


def _is_silent_fallback_handler(handler: ast.ExceptHandler, *, try_node: ast.AST | None = None) -> bool:
    if try_node is not None and _is_optional_import_try(try_node):
        return False
    if not _is_broad_exception(handler.type):
        return False
    if _handler_logs_or_reraises(handler):
        return False
    body = [
        stmt
        for stmt in handler.body
        if not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
    ]
    if not body:
        return True
    for stmt in body:
        if isinstance(stmt, (ast.Pass, ast.Continue, ast.Break)):
            continue
        if isinstance(stmt, ast.Return) and _is_trivial_fallback_value(stmt.value):
            continue
        if isinstance(stmt, ast.Assign) and _is_trivial_fallback_value(stmt.value):
            continue
        return False
    return True


def _is_distinctive_schema_token(tok: str) -> bool:
    if len(tok) < 3 or tok in _GENERIC_SCHEMA_TOKENS or tok.isdigit():
        return False
    return any(ch.isalpha() for ch in tok)


def _normalize_schema_tokens(tokens: Sequence[str]) -> set[str]:
    """Normalize suite column names/stems into non-generic lowercase tokens (len >= 3)."""

    out: set[str] = set()
    for raw in tokens or ():
        full = str(raw).strip().lower()
        if _is_distinctive_schema_token(full):
            out.add(full)
        for chunk in re.split(r"[^a-z0-9_]+", full):
            if _is_distinctive_schema_token(chunk):
                out.add(chunk)
            for sub in re.split(r"[^a-z0-9]+", chunk):
                if _is_distinctive_schema_token(sub):
                    out.add(sub)
    return out


def _stem_match_in_literal(literal: str, stems: set[str]) -> str | None:
    low = literal.strip().lower()
    if len(low) < 3:
        return None
    if low in stems:
        return low
    for tok in re.split(r"[^a-z0-9_]+", low):
        if len(tok) >= 3 and tok in stems:
            return tok
        for sub_tok in re.split(r"[^a-z0-9]+", tok):
            if len(sub_tok) >= 3 and sub_tok in stems:
                return sub_tok
    return None


def _schema_token_match_in_literal(
    literal: str,
    tokens: set[str],
    *,
    allow_regex_prefix: bool = False,
    allow_prefix_stem: bool = False,
) -> str | None:
    """Match a literal or regex pattern against normalized non-generic suite ``schema_tokens``."""

    if not tokens or not literal:
        return None
    raw = literal.strip()
    if len(raw) < 3:
        return None
    low = raw.lower()
    if low in tokens and low not in _GENERIC_SCHEMA_TOKENS:
        return low
    cleaned = low
    if allow_regex_prefix:
        cleaned = _REGEX_FLAG_GROUP_RE.sub(" ", cleaned)
        cleaned = _REGEX_CHARCLASS_RE.sub(" ", cleaned)
        cleaned = _REGEX_ESCAPE_RE.sub(" ", cleaned)
    prefix_ok = bool(allow_regex_prefix or allow_prefix_stem)
    min_prefix_len = 4 if allow_prefix_stem else 5
    for chunk in re.split(r"[^a-z0-9_]+", cleaned):
        if _is_distinctive_schema_token(chunk):
            if chunk in tokens:
                return chunk
            if prefix_ok and len(chunk) >= min_prefix_len and chunk.isalpha():
                for tok in tokens:
                    if len(tok) > len(chunk) and (tok.startswith(chunk) or f"_{chunk}" in tok):
                        return chunk
        for sub_tok in re.split(r"[^a-z0-9]+", chunk):
            if _is_distinctive_schema_token(sub_tok):
                if sub_tok in tokens:
                    return sub_tok
                if prefix_ok and len(sub_tok) >= min_prefix_len and sub_tok.isalpha():
                    for tok in tokens:
                        if len(tok) > len(sub_tok) and (tok.startswith(sub_tok) or f"_{sub_tok}" in tok):
                            return sub_tok
    return None


def _is_regex_call(node: ast.Call) -> bool:
    fn = node.func
    return (
        isinstance(fn, ast.Attribute)
        and fn.attr in _REGEX_CALL_ATTRS
        and isinstance(fn.value, ast.Name)
        and fn.value.id in ("re", "regex")
    )


def _extract_regex_pattern_constants(node: ast.Call) -> list[ast.Constant]:
    out: list[ast.Constant] = []
    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        out.append(node.args[0])
    for kw in node.keywords:
        if kw.arg == "pattern" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            out.append(kw.value)
    return out


_INTERNAL_LABEL_NAME_RE = re.compile(
    r"(?:^|_)(?:feat(?:ure)?_?names?|label(?:s)?|names?|diag(?:nostic)?_?names?|"
    r"metric_?names?|stat_?names?|headers?|descs?|summary_?keys?|field_?names?)(?:$|_)",
    re.IGNORECASE,
)
_SCHEMA_LOOKUP_NAME_RE = re.compile(
    r"(?:^|_)(?:cols?|columns?|targets?|actions?|exog|schema|roles?|patterns?|"
    r"regex(?:es)?|special|sensors?|vars?|pairings?|masks?|stems?|tokens?)(?:$|_)",
    re.IGNORECASE,
)
_FOR_SCHEMA_TARGET_RE = re.compile(
    r"(?:^|_)(?:cols?|columns?|targets?|actions?|exog|schema|roles?|patterns?|"
    r"regex(?:es)?|sensors?|stems?|tokens?)(?:$|_)",
    re.IGNORECASE,
)
_SCHEMA_RECEIVER_NAME_RE = re.compile(
    r"(?:^|_)(?:df|frame|hist(?:ory)?|fut(?:ure)?|row|rows|spec|cols?|columns?|"
    r"panel|series|table|obs|data|bounds|baselines|pairings|roles?)(?:$|_)",
    re.IGNORECASE,
)
_UNIT_NAME_RE = re.compile(
    r"(?:^|_)units?(?:$|_)|unit_?class|unit_?type|unit_?kind|unit_?map|unit_?sign",
    re.IGNORECASE,
)
_PROSE_OR_LOG_CALL_NAMES: frozenset[str] = frozenset({
    "print", "warn", "warning", "error", "exception", "info", "debug", "log",
    "format", "write", "writelines",
})


def _is_unit_lookup_expr(expr: ast.AST, unit_vars: frozenset[str] = frozenset()) -> bool:
    """True when ``expr`` inspects physical column unit metadata (e.g. ``col_meta['unit']`` or ``_unit(col)``)."""

    if isinstance(expr, ast.Name):
        return bool(expr.id in unit_vars or _UNIT_NAME_RE.search(expr.id))
    if isinstance(expr, ast.Attribute):
        return bool(_UNIT_NAME_RE.search(expr.attr) or _is_unit_lookup_expr(expr.value, unit_vars))
    if isinstance(expr, ast.Subscript):
        sl = expr.slice
        if isinstance(sl, ast.Constant) and isinstance(sl.value, str) and sl.value.strip().lower() in ("unit", "units"):
            return True
    if isinstance(expr, ast.Call):
        fn = expr.func
        fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
        if _UNIT_NAME_RE.search(fn_name):
            return True
        if fn_name == "get" and expr.args:
            arg0 = expr.args[0]
            if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str) and arg0.value.strip().lower() in (
                "unit",
                "units",
            ):
                return True
        if fn_name in ("str", "lower", "upper", "strip") and isinstance(fn, ast.Attribute):
            return _is_unit_lookup_expr(fn.value, unit_vars)
        if fn_name == "str" and expr.args:
            return _is_unit_lookup_expr(expr.args[0], unit_vars)
    return False


def _collect_unit_context(tree: ast.AST) -> tuple[set[int], frozenset[str]]:
    """Collect AST ids of unit-helper functions and variable names holding physical unit classifications."""

    unit_func_ids: set[int] = set()
    unit_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_name = str(node.name or "")
            param_names = [
                a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            ]
            is_unit_fn = bool(
                _UNIT_NAME_RE.search(fn_name)
                or any(p.lower() in ("unit", "units", "unit_str", "unit_class") for p in param_names)
            )
            if not is_unit_fn and len(node.body) <= 30:
                # Check if function directly inspects ['unit'] or .get('unit') as its primary discriminator
                for sub in ast.walk(node):
                    if _is_unit_lookup_expr(sub) and (
                        (
                            isinstance(sub, ast.Subscript)
                            and isinstance(sub.slice, ast.Constant)
                            and str(sub.slice.value).strip().lower() in ("unit", "units")
                        )
                        or (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr == "get"
                            and sub.args
                            and isinstance(sub.args[0], ast.Constant)
                            and str(sub.args[0].value).strip().lower() in ("unit", "units")
                        )
                    ):
                        is_unit_fn = True
                        break
            if is_unit_fn:
                unit_func_ids.add(id(node))
    # Propagate local variables assigned from unit helpers (2 passes handles `u = str(unit).lower()`)
    for _ in range(2):
        frozen = frozenset(unit_vars)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and _is_unit_lookup_expr(node.value, frozen):
                for tgt in node.targets:
                    for nm in _assigned_target_names(tgt):
                        unit_vars.add(nm)
            elif (
                isinstance(node, ast.AnnAssign)
                and node.value is not None
                and _is_unit_lookup_expr(node.value, frozen)
            ):
                for nm in _assigned_target_names(node.target):
                    unit_vars.add(nm)
    return unit_func_ids, frozenset(unit_vars)


def _is_inside_unit_function(node: ast.AST, parent_map: Mapping[int, ast.AST], unit_func_ids: set[int]) -> bool:
    if not unit_func_ids:
        return False
    cur = parent_map.get(id(node))
    while cur is not None:
        if id(cur) in unit_func_ids:
            return True
        cur = parent_map.get(id(cur))
    return False


def _is_schema_receiver_expr(expr: ast.AST) -> bool:
    """True when a subscript/get receiver looks like a DataFrame, row, or schema container (not internal dict)."""

    if isinstance(expr, ast.Name):
        return bool(_SCHEMA_RECEIVER_NAME_RE.search(expr.id))
    if isinstance(expr, ast.Attribute):
        return bool(_SCHEMA_RECEIVER_NAME_RE.search(expr.attr))
    if isinstance(expr, ast.Subscript):
        return _is_schema_receiver_expr(expr.value)
    return False


def _is_schema_lookup_dict(node: ast.Dict, parent_map: Mapping[int, ast.AST]) -> bool:
    """True when an ``ast.Dict`` is bound to a schema/column/role/pattern lookup table."""

    parent = parent_map.get(id(node))
    candidate_names: list[str] = []
    if isinstance(parent, ast.Assign):
        for tgt in parent.targets:
            candidate_names.extend(_assigned_target_names(tgt))
    elif isinstance(parent, ast.AnnAssign):
        candidate_names.extend(_assigned_target_names(parent.target))
    elif isinstance(parent, ast.keyword) and parent.arg:
        candidate_names.append(str(parent.arg))
    if any(_SCHEMA_LOOKUP_NAME_RE.search(nm) for nm in candidate_names):
        return True
    # Also treat a dict literal whose string values include regex patterns as a schema lookup dict
    for val in node.values:
        if isinstance(val, ast.Constant) and isinstance(val.value, str) and _REGEX_META_HINT_RE.search(val.value):
            return True
    return False


def _is_dict_key_or_value_tuple(node: ast.AST, parent_map: Mapping[int, ast.AST]) -> ast.Dict | None:
    parent = parent_map.get(id(node))
    if isinstance(parent, ast.Dict):
        return parent
    return None


def _is_str_const(expr: ast.AST) -> bool:
    return isinstance(expr, ast.Constant) and isinstance(expr.value, str)


def _enclosing_schema_binding(node: ast.AST, parent_map: Mapping[int, ast.AST]) -> bool:
    """True when ``node`` is bound to a variable/keyword whose name indicates a schema/column lookup."""

    cur: ast.AST | None = parent_map.get(id(node))
    depth = 0
    while cur is not None and depth < 3:
        if isinstance(cur, ast.Assign):
            names = [nm for tgt in cur.targets for nm in _assigned_target_names(tgt)]
            return any(_SCHEMA_LOOKUP_NAME_RE.search(nm) for nm in names)
        if isinstance(cur, ast.AnnAssign):
            return any(_SCHEMA_LOOKUP_NAME_RE.search(nm) for nm in _assigned_target_names(cur.target))
        if isinstance(cur, ast.keyword) and cur.arg:
            return bool(_SCHEMA_LOOKUP_NAME_RE.search(str(cur.arg)))
        if isinstance(cur, (ast.Tuple, ast.List, ast.Set)):
            cur = parent_map.get(id(cur))
            depth += 1
            continue
        break
    return False


def _for_target_names_for_container(
    for_node: ast.For,
    elem_container: ast.Tuple | ast.List | ast.Set | None = None,
) -> list[str]:
    """Return loop target variable names bound to string elements of ``for_node.iter``."""

    if (
        elem_container is not None
        and isinstance(elem_container, (ast.Tuple, ast.List))
        and isinstance(for_node.target, (ast.Tuple, ast.List))
        and len(for_node.target.elts) == len(elem_container.elts)
    ):
        str_slot_names: list[str] = []
        for t_elt, v_elt in zip(for_node.target.elts, elem_container.elts, strict=True):
            if _is_str_const(v_elt):
                str_slot_names.extend(_assigned_target_names(t_elt))
        if str_slot_names:
            return str_slot_names
    return _assigned_target_names(for_node.target)


def _is_label_expr_pair_or_for_iter_tuple(
    node: ast.Tuple | ast.List | ast.Set,
    parent_map: Mapping[int, ast.AST],
) -> bool:
    """True when ``node`` is an internal ``(str_literal, non_str_expr, ...)`` pair tuple or
    a non-schema ``ast.For.iter`` label tuple (e.g. ``for reg, m in (("event", event & fin), ...)``).

    Such containers use internal regime/diagnostic labels rather than schema-column lookups, so
    short 4-char prefix/stem matching must be suppressed while exact schema-column matches still fire.
    """

    if _is_inside_comparison_or_condition(node, parent_map):
        return False
    parent = parent_map.get(id(node))
    # 1) Direct `ast.For.iter` label tuple/list/set (e.g. `for reg in ("event", "calm"):`)
    if isinstance(parent, ast.For) and parent.iter is node:
        t_names = _for_target_names_for_container(parent)
        return not any(_FOR_SCHEMA_TARGET_RE.search(nm) for nm in t_names)
    # 2) Nested tuple/list inside `ast.For.iter` (e.g. `for reg, m in (("event", event & fin), ("calm", ~event)):`)
    if isinstance(parent, (ast.Tuple, ast.List, ast.Set)):
        grandparent = parent_map.get(id(parent))
        if isinstance(grandparent, ast.For) and grandparent.iter is parent:
            t_names = _for_target_names_for_container(grandparent, node)
            return not any(_FOR_SCHEMA_TARGET_RE.search(nm) for nm in t_names)
    # 3) `(str_literal, non_str_expr, ...)` pair tuple/list (e.g. `("event", event & fin)`)
    return bool(
        isinstance(node, (ast.Tuple, ast.List))
        and len(node.elts) >= 2
        and _is_str_const(node.elts[0])
        and not _REGEX_META_HINT_RE.search(str(node.elts[0].value))  # type: ignore[attr-defined]
        and any(not _is_str_const(elt) for elt in node.elts[1:])
        and not _enclosing_schema_binding(node, parent_map)
    )


def _is_attr_reflection_arg(const_node: ast.Constant, parent_map: Mapping[int, ast.AST]) -> bool:
    """True when ``const_node`` is the attribute-name string passed to ``getattr``/``hasattr``/``setattr``."""

    parent = parent_map.get(id(const_node))
    if not isinstance(parent, ast.Call):
        return False
    if not (isinstance(parent.func, ast.Name) and parent.func.id in ("getattr", "hasattr", "setattr", "delattr")):
        return False
    return len(parent.args) >= 2 and parent.args[1] is const_node


def _is_internal_dict_get_arg(const_node: ast.Constant, parent_map: Mapping[int, ast.AST]) -> bool:
    """True when ``const_node`` is the key string passed to ``internal_dict.get('key', ...)``."""

    parent = parent_map.get(id(const_node))
    if not isinstance(parent, ast.Call):
        return False
    if not (isinstance(parent.func, ast.Attribute) and parent.func.attr == "get"):
        return False
    if not (parent.args and parent.args[0] is const_node):
        return False
    return not _is_schema_receiver_expr(parent.func.value)


def _is_unit_comparison_for_literal(
    const_node: ast.Constant,
    parent_map: Mapping[int, ast.AST],
    unit_vars: frozenset[str],
) -> bool:
    """True when ``const_node`` is compared against a physical-unit expression (e.g. ``self._unit(col) == 'conc'``)."""

    cur: ast.AST | None = parent_map.get(id(const_node))
    depth = 0
    while cur is not None and depth < 3:
        if isinstance(cur, ast.Compare):
            operands = [cur.left, *cur.comparators]
            return any(_is_unit_lookup_expr(op, unit_vars) for op in operands if op is not const_node)
        if isinstance(cur, (ast.Tuple, ast.List, ast.Set)):
            cur = parent_map.get(id(cur))
            depth += 1
            continue
        break
    return False


def _build_parent_map(tree: ast.AST) -> dict[int, ast.AST]:
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    return parents


def _assigned_target_names(node: ast.AST) -> list[str]:
    names: list[str] = []
    if isinstance(node, ast.Name):
        names.append(node.id)
    elif isinstance(node, ast.Attribute):
        names.append(node.attr)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            names.extend(_assigned_target_names(elt))
    return names


def _enclosing_func_name(node: ast.AST, parent_map: Mapping[int, ast.AST]) -> str:
    cur = parent_map.get(id(node))
    while cur is not None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return str(cur.name or "")
        cur = parent_map.get(id(cur))
    return ""


def _is_inside_comparison_or_condition(node: ast.AST, parent_map: Mapping[int, ast.AST]) -> bool:
    prev: ast.AST = node
    cur = parent_map.get(id(node))
    depth = 0
    while cur is not None and depth < 6:
        if isinstance(cur, (ast.Compare, ast.Subscript)):
            return True
        if isinstance(cur, (ast.If, ast.IfExp, ast.While)):
            return prev is cur.test
        if isinstance(
            cur,
            (
                ast.For,
                ast.AsyncFor,
                ast.With,
                ast.AsyncWith,
                ast.Try,
                ast.Assign,
                ast.AnnAssign,
                ast.Return,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        ):
            return False
        prev = cur
        cur = parent_map.get(id(cur))
        depth += 1
    return False


def _is_internal_feature_label_container(node: ast.AST, parent_map: Mapping[int, ast.AST]) -> bool:
    """True when a list/tuple/set literal holds internal feature/diagnostic labels rather than schema selectors."""

    if _is_inside_comparison_or_condition(node, parent_map):
        return False
    parent = parent_map.get(id(node))
    candidate_names: list[str] = []
    if isinstance(parent, ast.Assign):
        for tgt in parent.targets:
            candidate_names.extend(_assigned_target_names(tgt))
    elif isinstance(parent, ast.AnnAssign):
        candidate_names.extend(_assigned_target_names(parent.target))
    elif isinstance(parent, ast.keyword) and parent.arg:
        candidate_names.append(str(parent.arg))
    elif isinstance(parent, ast.Return):
        fn = _enclosing_func_name(node, parent_map)
        if fn:
            candidate_names.append(fn)
    elif isinstance(parent, ast.Call):
        fn_node = parent.func
        attr = fn_node.attr if isinstance(fn_node, ast.Attribute) else (
            fn_node.id if isinstance(fn_node, ast.Name) else ""
        )
        if attr in ("extend", "append") and isinstance(fn_node, ast.Attribute):
            candidate_names.extend(_assigned_target_names(fn_node.value))
    if not candidate_names:
        return False
    has_label_hint = any(_INTERNAL_LABEL_NAME_RE.search(nm) for nm in candidate_names)
    has_schema_hint = any(_SCHEMA_LOOKUP_NAME_RE.search(nm) for nm in candidate_names)
    return bool(has_label_hint and not has_schema_hint)


def _is_logging_or_error_joined_str(node: ast.JoinedStr, parent_map: Mapping[int, ast.AST]) -> bool:
    """True when an f-string is a human-readable error/log/prose message rather than a column-name template."""

    const_parts = [
        p.value
        for p in node.values
        if isinstance(p, ast.Constant) and isinstance(p.value, str)
    ]
    if not const_parts:
        return True
    if any(any(ch.isspace() for ch in s) for s in const_parts):
        return True
    cur = parent_map.get(id(node))
    depth = 0
    while cur is not None and depth < 4:
        if isinstance(cur, ast.Raise):
            return True
        if isinstance(cur, ast.Call):
            fn = cur.func
            fn_name = (
                fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            )
            if fn_name in _PROSE_OR_LOG_CALL_NAMES:
                return True
        if isinstance(cur, (ast.Assign, ast.AnnAssign, ast.Return, ast.Subscript, ast.Compare)):
            break
        cur = parent_map.get(id(cur))
        depth += 1
    return False


def analyze_patch_smells(
    source_text: str,
    *,
    path: str = "<source>",
    added_lines: set[int] | None = None,
    target_stems: Sequence[str] = (),
    schema_tokens: Sequence[str] = (),
) -> list[PatchSmell]:
    """Pure AST advisory analyzer detecting symptom-patching anti-patterns in Python source.

    Strictly non-blocking (advisory only). When ``added_lines`` is supplied (1-indexed line
    numbers from a unified diff), reports only smells touching ``added_lines`` so legacy
    untouched code does not spam warnings. ``schema_tokens`` extends scanning to regex role
    tables, ``df["..."]`` / ``row["..."]`` subscripts, and string-literal lookup dicts/tuples
    against all active-suite column stems (targets + exogenous + actions, excluding generic words).
    """

    if not source_text or not source_text.strip():
        return []
    try:
        tree = ast.parse(source_text, filename=path)
    except SyntaxError:
        return []

    norm_stems = {str(s).strip().lower() for s in target_stems if len(str(s).strip()) >= 3}
    exact_raw_schema = {
        str(s).strip().lower()
        for s in (*target_stems, *schema_tokens)
        if _is_distinctive_schema_token(str(s).strip().lower())
    }
    norm_schema = _normalize_schema_tokens((*target_stems, *schema_tokens))
    parent_map = _build_parent_map(tree)
    unit_func_ids, unit_vars = _collect_unit_context(tree)
    smells: list[PatchSmell] = []
    seen_keys: set[tuple[str, int, str]] = set()
    stem_lines: set[int] = set()
    schema_tokens_per_line: dict[int, set[str]] = {}

    def _emit(kind: str, lineno: int, message: str, suggestion: str, *, token: str = "") -> None:
        key = (kind, int(lineno), token)
        if key not in seen_keys:
            seen_keys.add(key)
            smells.append(PatchSmell(kind=kind, path=path, lineno=int(lineno), message=message, suggestion=suggestion))

    def _emit_schema_token(lineno: int, matched: str, context_label: str) -> None:
        line_i = int(lineno)
        if line_i in stem_lines:
            return
        seen_on_line = schema_tokens_per_line.setdefault(line_i, set())
        if matched in seen_on_line or len(seen_on_line) >= 3:
            return
        seen_on_line.add(matched)
        _emit(
            "schema_token_hardcoding",
            line_i,
            f"在{context_label}中直接硬编码了套件列名/词干字面量 `{matched}`",
            "请改用 `spec['targets']`、`spec['columns']` 的 role 元数据、"
            "`spec['future_pairings']`、`spec['target_covariate_pairings']` "
            "或无列名依赖的统计角色识别，避免换列名后失效。",
            token=matched,
        )

    # Track elif-child If nodes so each if/elif chain is analyzed once from its root.
    elif_children: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            elif_children.add(id(node.orelse[0]))

    try_types: tuple[type[ast.AST], ...] = (
        (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
    )

    for node in ast.walk(tree):
        # 1. Schema-fingerprint conditionals & single-stem branches in If / IfExp tests
        if isinstance(node, (ast.If, ast.IfExp)):
            test = node.test
            t_start = getattr(test, "lineno", getattr(node, "lineno", 1))
            t_end = getattr(test, "end_lineno", t_start)
            if _lines_intersect(t_start, t_end, added_lines):
                hit_fp, fp_line = _has_schema_fingerprint_compare(test)
                if hit_fp:
                    _emit(
                        "schema_fingerprint_branch",
                        fp_line or t_start,
                        "检测到按具体套件结构指纹（如固定目标数/列数/时距列表）做条件分流",
                        "请改为基于通用可观测数据统计量（如采样步长、角色元数据、滞后自相关或样本量）的连续参数化规则。",
                    )
                if norm_stems:
                    for sub in ast.walk(test):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            matched = _stem_match_in_literal(sub.value, norm_stems)
                            if matched is not None:
                                s_line = getattr(sub, "lineno", t_start)
                                stem_lines.add(int(s_line))
                                _emit(
                                    "single_stem_branch",
                                    s_line,
                                    f"条件分支直接引用了目标/协变量词干字面量 `{matched}`",
                                    "请改用 `spec['targets']`、`spec['columns']` 的 role 元数据或统计角色识别，"
                                    "避免针对具体列名打补丁。",
                                )
                                break
                if norm_schema:
                    in_unit_fn = _is_inside_unit_function(node, parent_map, unit_func_ids)
                    for sub in ast.walk(test):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            if _is_attr_reflection_arg(sub, parent_map):
                                continue
                            raw_low = sub.value.strip().lower()
                            if (
                                in_unit_fn or _is_unit_comparison_for_literal(sub, parent_map, unit_vars)
                            ) and raw_low not in exact_raw_schema:
                                continue
                            is_int_get = _is_internal_dict_get_arg(sub, parent_map)
                            if is_int_get:
                                if raw_low not in exact_raw_schema:
                                    continue
                                matched = raw_low
                            else:
                                # Skip internal non-schema subscripts (e.g. `if res["inoc"] > 0:`)
                                sub_parent = parent_map.get(id(sub))
                                if (
                                    isinstance(sub_parent, ast.Subscript)
                                    and sub_parent.slice is sub
                                    and not _is_schema_receiver_expr(sub_parent.value)
                                ):
                                    if raw_low not in exact_raw_schema:
                                        continue
                                    matched = raw_low
                                else:
                                    matched = _schema_token_match_in_literal(
                                        sub.value,
                                        norm_schema,
                                        allow_prefix_stem=not in_unit_fn,
                                    )
                            if matched is not None:
                                _emit_schema_token(getattr(sub, "lineno", t_start), matched, "条件分支")

        # 2. Hardcoded literal horizon ladder (if h == 1 ... elif h == 6 ... elif h == 24 ...)
        if isinstance(node, ast.If) and id(node) not in elif_children:
            chain_var: str | None = None
            horizon_lits: set[int] = set()
            chain_lines: list[tuple[int, int]] = []
            cur: ast.If | None = node
            while cur is not None:
                vname, lits = _extract_horizon_switch_literals(cur.test)
                if vname is not None and lits:
                    if chain_var is None:
                        chain_var = vname
                    if vname == chain_var:
                        horizon_lits.update(lits)
                        ts = getattr(cur.test, "lineno", cur.lineno)
                        te = getattr(cur.test, "end_lineno", ts)
                        chain_lines.append((ts, te))
                cur = cur.orelse[0] if (len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If)) else None
            if len(horizon_lits) >= 3 and any(_lines_intersect(s, e, added_lines) for s, e in chain_lines):
                ordered_h = ", ".join(str(v) for v in sorted(horizon_lits)[:5])
                _emit(
                    "literal_horizon_ladder",
                    node.lineno,
                    f"检测到针对硬编码时距字面量（{chain_var} ∈ {{{ordered_h}}}）的阶梯特判分支",
                    "请改为关于 `h` 或 `h / season_steps` 的连续光滑函数/自适应收缩规则，以泛化到未见时距配置。",
                )

        # 3. Silent broad exception swallowing returning fallback/pass without diagnostics
        #    (exempting optional-import guards such as `try: import pkg except Exception: pkg = None`).
        if isinstance(node, try_types):
            for handler in getattr(node, "handlers", ()):
                h_start = handler.lineno
                h_end = getattr(handler, "end_lineno", h_start)
                if _lines_intersect(h_start, h_end, added_lines) and _is_silent_fallback_handler(
                    handler, try_node=node
                ):
                    _emit(
                        "silent_fallback_swallow",
                        h_start,
                        "检测到宽泛异常捕获（except Exception / bare except）静默吞错并返回回退值/pass",
                        "请先做根因定位消除异常源，或在确需数值保护时仅捕获精确异常类型并记录诊断计数/告警。",
                    )

        # 4. Schema-token hardcoding via regex patterns, df/row subscripts, or literal role dicts/tuples
        if norm_schema:
            if isinstance(node, ast.Call) and _is_regex_call(node):
                for pat_node in _extract_regex_pattern_constants(node):
                    p_line = getattr(pat_node, "lineno", getattr(node, "lineno", 1))
                    p_end = getattr(pat_node, "end_lineno", p_line)
                    if _lines_intersect(p_line, p_end, added_lines):
                        matched = _schema_token_match_in_literal(
                            str(pat_node.value), norm_schema, allow_regex_prefix=True
                        )
                        if matched is not None:
                            _emit_schema_token(p_line, matched, "正则匹配模式")
            elif isinstance(node, ast.Subscript):
                sl = node.slice
                if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                    s_line = getattr(sl, "lineno", getattr(node, "lineno", 1))
                    s_end = getattr(sl, "end_lineno", s_line)
                    if _lines_intersect(s_line, s_end, added_lines):
                        raw_low = sl.value.strip().lower()
                        if _is_schema_receiver_expr(node.value):
                            matched = _schema_token_match_in_literal(sl.value, norm_schema)
                        else:
                            # Non-schema internal dict (e.g. `res["inoc"]`, `state["rich"]`):
                            # require exact column-token match rather than short sub-token/prefix match.
                            matched = raw_low if raw_low in exact_raw_schema else None
                        if matched is not None:
                            _emit_schema_token(s_line, matched, "列下标访问")
            elif isinstance(node, ast.Dict):
                is_schema_dict = _is_schema_lookup_dict(node, parent_map)
                in_unit_fn = _is_inside_unit_function(node, parent_map, unit_func_ids)
                for item in (*node.keys, *node.values):
                    if isinstance(item, ast.Constant) and isinstance(item.value, str):
                        d_line = getattr(item, "lineno", getattr(node, "lineno", 1))
                        d_end = getattr(item, "end_lineno", d_line)
                        if _lines_intersect(d_line, d_end, added_lines):
                            is_rx = bool(_REGEX_META_HINT_RE.search(item.value))
                            raw_low = item.value.strip().lower()
                            if is_rx:
                                matched = _schema_token_match_in_literal(
                                    item.value,
                                    norm_schema,
                                    allow_regex_prefix=True,
                                    allow_prefix_stem=True,
                                )
                            elif is_schema_dict and not in_unit_fn:
                                matched = _schema_token_match_in_literal(
                                    item.value,
                                    norm_schema,
                                    allow_prefix_stem=True,
                                )
                            else:
                                # Internal Python dict literal (`return {"inoc": inoc}`, `_CLAMP = {"conc": 600}`):
                                # require exact column-token match (no 4-char prefix stem or sub-token noise).
                                matched = raw_low if raw_low in exact_raw_schema else None
                            if matched is not None:
                                _emit_schema_token(d_line, matched, "字面量映射表")
            elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
                is_internal_labels = _is_internal_feature_label_container(node, parent_map)
                is_label_pair_or_for_iter = _is_label_expr_pair_or_for_iter_tuple(node, parent_map)
                parent_dict = _is_dict_key_or_value_tuple(node, parent_map)
                is_non_schema_dict_tuple = (
                    parent_dict is not None and not _is_schema_lookup_dict(parent_dict, parent_map)
                )
                in_unit_fn = _is_inside_unit_function(node, parent_map, unit_func_ids)
                for elt in node.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        e_line = getattr(elt, "lineno", getattr(node, "lineno", 1))
                        e_end = getattr(elt, "end_lineno", e_line)
                        if _lines_intersect(e_line, e_end, added_lines):
                            is_rx = bool(_REGEX_META_HINT_RE.search(elt.value))
                            raw_low = elt.value.strip().lower()
                            if (
                                is_internal_labels
                                or is_label_pair_or_for_iter
                                or is_non_schema_dict_tuple
                                or in_unit_fn
                            ) and not is_rx:
                                if raw_low not in exact_raw_schema:
                                    continue
                                matched = raw_low
                            else:
                                matched = _schema_token_match_in_literal(
                                    elt.value,
                                    norm_schema,
                                    allow_regex_prefix=is_rx,
                                    allow_prefix_stem=not is_internal_labels,
                                )
                            if matched is not None:
                                _emit_schema_token(e_line, matched, "字面量列/模式集合")
            elif isinstance(node, ast.JoinedStr):
                j_line = getattr(node, "lineno", 1)
                j_end = getattr(node, "end_lineno", j_line)
                if _lines_intersect(j_line, j_end, added_lines) and not _is_logging_or_error_joined_str(
                    node, parent_map
                ):
                    for part in node.values:
                        if isinstance(part, ast.Constant) and isinstance(part.value, str):
                            p_line = getattr(part, "lineno", j_line)
                            p_end = getattr(part, "end_lineno", p_line)
                            if _lines_intersect(p_line, p_end, added_lines):
                                matched = _schema_token_match_in_literal(
                                    part.value,
                                    norm_schema,
                                    allow_prefix_stem=True,
                                )
                                if matched is not None:
                                    _emit_schema_token(p_line, matched, "f-string 模板")

    smells.sort(key=lambda item: (item.lineno, item.kind))
    return smells


def format_patch_smells(smells: Sequence[PatchSmell], *, limit: int = 8) -> list[str]:
    """Render ``PatchSmell`` items into concise non-blocking advisory warning strings."""

    if not smells:
        return []
    cap = max(1, int(limit))
    out = [
        f"⚠ [patch_smell:{s.kind}] {s.path}:{s.lineno} — {s.message}（建议：{s.suggestion}）"
        for s in smells[:cap]
    ]
    if len(smells) > cap:
        out.append(f"⚠ [patch_smell:summary] 另有 {len(smells) - cap} 处潜在补丁代码异味未展开。")
    return out


def compute_gain_concentration(
    task_gains: Mapping[str, float],
    group_gains: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """Compute cross-task and cross-group gain concentration telemetry to flag single-task patch risk."""

    clean_tasks: dict[str, float] = {}
    for tid, raw in (task_gains or {}).items():
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
            clean_tasks[str(tid)] = float(raw)

    total_tasks = len(clean_tasks)
    pos_items = [(tid, val) for tid, val in clean_tasks.items() if val > 1e-12]
    positive_tasks = len(pos_items)
    negative_tasks = sum(1 for val in clean_tasks.values() if val < -1e-12)
    total_positive_gain = round(sum(val for _, val in pos_items), 6)

    if pos_items and total_positive_gain > 0.0:
        top1_task, top1_gain_raw = max(pos_items, key=lambda kv: (kv[1], kv[0]))
        top1_gain = round(top1_gain_raw, 6)
        top1_share = round(min(1.0, max(0.0, top1_gain_raw / sum(v for _, v in pos_items))), 4)
    else:
        top1_task = None
        top1_gain = 0.0
        top1_share = 0.0

    clean_groups: dict[str, float] = {}
    if isinstance(group_gains, Mapping):
        for gid, raw in group_gains.items():
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
                clean_groups[str(gid)] = float(raw)
    total_groups = len(clean_groups)
    positive_groups = sum(1 for val in clean_groups.values() if val > 1e-12)

    single_task_dom = top1_share >= 0.75 - 1e-9
    single_group_dom = total_groups >= 2 and positive_groups <= 1
    is_risk = bool(total_tasks >= 3 and total_positive_gain > 1e-12 and (single_task_dom or single_group_dom))

    warning: str | None = None
    if is_risk:
        parts: list[str] = []
        if single_task_dom and top1_task is not None:
            parts.append(f"单一任务 `{top1_task}` 贡献了 {top1_share:.0%} 的全部正向增益（{top1_gain:+.4f}）")
        if single_group_dom:
            parts.append(f"仅 {positive_groups}/{total_groups} 个数据组为正")
        warning = (
            "⚠ 单任务/单组增益过度集中提醒（疑似局部补丁风险："
            + "，".join(parts)
            + f"；共 {positive_tasks}/{total_tasks} 任务为正、{negative_tasks} 任务为负）："
            "请复核是否为共性根因提取出的可泛化能力，而非针对单一任务的局部修补。"
        )

    return {
        "total_tasks": total_tasks,
        "positive_tasks": positive_tasks,
        "negative_tasks": negative_tasks,
        "total_positive_gain": total_positive_gain,
        "top1_task": top1_task,
        "top1_gain": top1_gain,
        "top1_share": top1_share,
        "positive_groups": positive_groups,
        "total_groups": total_groups,
        "is_concentrated_patch_risk": is_risk,
        "warning": warning,
    }


def _field_str(spec: Any, name: str) -> str:
    if isinstance(spec, Mapping):
        return str(spec.get(name) or "").strip()
    return str(getattr(spec, name, "") or "").strip()


def validate_attribution_fields(spec: Any) -> list[str]:
    """Validate V37 root-cause attribution completeness on ``HypothesisSpec`` or dict (advisory only)."""

    if spec is None:
        return []
    warns: list[str] = []
    rc_class = _field_str(spec, "root_cause_class").lower()
    rc_text = _field_str(spec, "root_cause")
    cap_text = _field_str(spec, "generalizable_capability")
    cap_form = _field_str(spec, "capability_form").lower()
    why_not = _field_str(spec, "why_not_patch")
    transfer = _field_str(spec, "transfer_scope")

    if not rc_class:
        warns.append(
            "提案归因头缺少 `root_cause_class`（根因类别）：请从 "
            f"{', '.join(ROOT_CAUSE_CLASSES)} 中明确归类，避免停留在表面漏洞修补。"
        )
    elif rc_class not in _ROOT_CAUSE_SET:
        warns.append(
            f"提案归因头 `root_cause_class={rc_class!r}` 不在规范枚举内"
            f"（合法值：{', '.join(ROOT_CAUSE_CLASSES)}）。"
        )

    if not rc_text or len(rc_text) < 8 or _SYMPTOM_BOILERPLATE_RE.match(rc_text):
        warns.append(
            "提案归因头缺少实质性 `root_cause`（机制级根因诊断）："
            "请说明失效背后的统计/物理/结构机制，而非“修复报错/打补丁/微调阈值”等表层表述。"
        )
    elif _has_unnegated_symptom_hint(rc_text):
        warns.append(
            "提案 `root_cause` 表述疑似针对单任务/单回合打补丁："
            "请进一步追问跨任务共性根因，并抽象出可迁移到未见任务的通用能力。"
        )

    if not cap_text or len(cap_text) < 6 or _SYMPTOM_BOILERPLATE_RE.match(cap_text):
        warns.append(
            "提案归因头缺少 `generalizable_capability`（可泛化能力抽象）："
            "请说明本次抽取出的通用能力是什么、如何复用于未见任务。"
        )

    if not cap_form:
        warns.append(
            "提案归因头缺少 `capability_form`（载体形态选择）：请明确声明 "
            f"{', '.join(CAPABILITY_FORMS)} 之一。"
        )
    elif cap_form not in _CAPABILITY_FORM_SET:
        warns.append(
            f"提案归因头 `capability_form={cap_form!r}` 不在规范枚举内"
            f"（合法值：{', '.join(CAPABILITY_FORMS)}）。"
        )

    if not why_not or len(why_not) < 8 or _SYMPTOM_BOILERPLATE_RE.match(why_not):
        warns.append(
            "提案归因头缺少 `why_not_patch`（反补丁论证）："
            "请说明该改动为何能在未见任务/换列名/换尺度后依然成立，而非针对当前训练漏洞的补丁。"
        )
    elif _has_unnegated_symptom_hint(why_not):
        warns.append(
            "提案 `why_not_patch` 仍指向单一任务/局部修补：请改为说明跨工况泛化机理。"
        )

    if cap_form == "code_module" and (not transfer or len(transfer) < 6):
        warns.append(
            "载体为 `code_module`（Mode A 代码能力模块）时须填写 `transfer_scope`："
            "请注明触发该模块的可观测数据特征/工况范围（严禁填写任务名）。"
        )

    return warns


__all__ = [
    "CAPABILITY_FORMS",
    "ROOT_CAUSE_CLASSES",
    "PatchSmell",
    "analyze_patch_smells",
    "compute_gain_concentration",
    "format_attribution_enum_reference",
    "format_patch_smells",
    "validate_attribution_fields",
]
