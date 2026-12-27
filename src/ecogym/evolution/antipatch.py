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
    r"|\b(?:patch(?:ing)?|hotfix|band[- ]?aid)\s+(?:for|on)\s+(?:one|single|this)\s+(?:task|episode)\b",
    re.IGNORECASE,
)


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


def _is_silent_fallback_handler(handler: ast.ExceptHandler) -> bool:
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


def _stem_match_in_literal(literal: str, stems: set[str]) -> str | None:
    low = literal.strip().lower()
    if len(low) < 4:
        return None
    if low in stems:
        return low
    for tok in re.split(r"[^a-z0-9_]+", low):
        if len(tok) >= 4 and tok in stems:
            return tok
        for sub_tok in re.split(r"[^a-z0-9]+", tok):
            if len(sub_tok) >= 4 and sub_tok in stems:
                return sub_tok
    return None


def analyze_patch_smells(
    source_text: str,
    *,
    path: str = "<source>",
    added_lines: set[int] | None = None,
    target_stems: Sequence[str] = (),
) -> list[PatchSmell]:
    """Pure AST advisory analyzer detecting symptom-patching anti-patterns in Python source.

    Strictly non-blocking (advisory only). When ``added_lines`` is supplied (1-indexed line
    numbers from a unified diff), reports only smells touching ``added_lines`` so legacy
    untouched code does not spam warnings.
    """

    if not source_text or not source_text.strip():
        return []
    try:
        tree = ast.parse(source_text, filename=path)
    except SyntaxError:
        return []

    norm_stems = {str(s).strip().lower() for s in target_stems if len(str(s).strip()) >= 4}
    smells: list[PatchSmell] = []
    seen_keys: set[tuple[str, int]] = set()

    def _emit(kind: str, lineno: int, message: str, suggestion: str) -> None:
        key = (kind, int(lineno))
        if key not in seen_keys:
            seen_keys.add(key)
            smells.append(PatchSmell(kind=kind, path=path, lineno=int(lineno), message=message, suggestion=suggestion))

    # Track elif-child If nodes so each if/elif chain is analyzed once from its root.
    elif_children: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            elif_children.add(id(node.orelse[0]))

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
                                _emit(
                                    "single_stem_branch",
                                    s_line,
                                    f"条件分支直接引用了目标/协变量词干字面量 `{matched}`",
                                    "请改用 `spec['targets']`、`spec['columns']` 的 role 元数据或统计角色识别，"
                                    "避免针对具体列名打补丁。",
                                )
                                break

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
        if isinstance(node, ast.ExceptHandler):
            h_start = node.lineno
            h_end = getattr(node, "end_lineno", h_start)
            if _lines_intersect(h_start, h_end, added_lines) and _is_silent_fallback_handler(node):
                _emit(
                    "silent_fallback_swallow",
                    h_start,
                    "检测到宽泛异常捕获（except Exception / bare except）静默吞错并返回回退值/pass",
                    "请先做根因定位消除异常源，或在确需数值保护时仅捕获精确异常类型并记录诊断计数/告警。",
                )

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
    elif _SYMPTOM_ONLY_HINT_RE.search(rc_text):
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
    elif _SYMPTOM_ONLY_HINT_RE.search(why_not):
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
    "format_patch_smells",
    "validate_attribution_fields",
]
