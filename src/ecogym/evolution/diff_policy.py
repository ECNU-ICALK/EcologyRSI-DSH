"""Canonical diff classification, AST/prose equivalence, cold-start pivot, and stock ``ecotk`` policy.

Single source of truth for non-template diff classification, prose/AST equivalence, overlap math,
cold-start pivot eligibility, and version-safe stock ``ecotk`` restoration/recognition across
``evolver.py``. Layer 8 (``evolution``) module importing only ``kernel``, ``harness``, and ``fold``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

from ..harness import SUFFIXES, Harness, content_files
from ..harness.modules import MODULE_SCOPES
from ..kernel.canonical import finite_float
from .fold import EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE, round_eval_scale

BUILTIN_ECOTK_FILES: frozenset[str] = frozenset({
    "__init__.py",
    "backtest.py",
    "features.py",
    "models.py",
})

# Historical stock seed template/ecotk/*.py SHA-256 digests so resumed pre-V34/V35 runs carrying
# unmodified older stock ecotk files are never penalized as user-authored LOC.
HISTORICAL_STOCK_ECOTK_SHA256: dict[str, frozenset[str]] = {
    "__init__.py": frozenset({
        "c2d6bad5cdb3355930a97a1eff7080bb33118e60f6d3d2af4bd1a49d3feeae34",
        "932363a58b15f840c19e98bf0651070be4bd761767b2d4502e5b47bd7e59a736",
    }),
    "backtest.py": frozenset({
        "44c5265053249f62eb6c28f84b1c0b587c61343381036489a90234e4987d2801",
        "c64eb96a324e88bded302770e4af23d4d14cca209edd2d68060a130d48bd0820",
        "5e4f4daff7d92d7549984d6466fbd4110e1193390f54926546acfa9ce7892f96",
        "bc517b6f29c6e1e85decac491c21ae1917fc2eeb3a8f36065d65221f5f82ff96",
        "6a903a0247237ba19369c30e069784afa09c95e8c2d951ef442858f3cbd0c2af",
        "64955389090c295e90281bad77970e18b6feeb289e70fb1431b55aab10605688",
        "aa9092065e0c85f3291bab99046fc3d9c28db78062bc8a6234f33f8d61c3cf23",
        "ed20b968fcb1abb56c00383dc08b341e9d960ad6c13cb498da67555fe8327811",
        "ce4392082e814ff100c4dd4ee0f927bde2ea07a61b0406fdfd12ce7809fd73e0",
        "69dafca1225a0c5486919920434e29fda6f602076d56a03a09363e236fab4596",
        "5bac08e12860fd60f2d5c0607ee5b4912e3eb20f9063579bc82bce5c6b16a7ff",
    }),
    "features.py": frozenset({
        "bb7c9e29f78c4100b76ba5bcb410b418a8f78bd13771485508c5dfae807c62e0",
        "a74c177b914330a9815f2b32525bc4fdeab29334e89b9c1ff2f720261f095d29",
        "adbd209f7e27a03e9a0b256d60837aa72912fea2c53d5b6c978ce5df6145464a",
        "a14392ab795ad2c57479d9f3d1b505756ebf6859d42e9223e3ee60535b98bf49",
    }),
    "models.py": frozenset({
        "60a06f2b8d5065196e28748884a8cb16616fded9a7a197d218b2ecc7b4921c77",
        "b1469e55bc5e3b16a003b187494d91043a873979138a7233eff74d6259d2bd47",
        "786c57f1eb0abb581cf70a198aaf5534f85a74f08ade84e2e718d9b5776e1768",
        "dd4dac49a0e3581e3a2fa135e0c707f9db7961a4e948d98a105fa48f918fa410",
        "7aeb5d3cdbb582b1c9a00c5a8d8e549f444b8d0e7ac0bff1ff8058e7fae7fb32",
        "478673948f333168f7591f7b2ac0d2fdf15f05206ac7fc5ac00c98450b2ff8b1",
    }),
}

TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH: dict[str, int] = {
    "memory/lessons.md": 40,
    "instructions.md": 15,
}
SUBSTANTIVE_INSTRUCTIONS_MIN_CHARS = 60
SUBSTANTIVE_MEMORY_MIN_CHARS = 1200
SUBSTANTIVE_HOOK_MD_MIN_CHARS = 16
SUBSTANTIVE_SKILL_MIN_LINES = 2
SUBSTANTIVE_SKILL_MIN_CHARS = 60
COLD_START_NAIVE_LOCAL_SCORE = 0.05
COLD_START_PIVOT_MIN_LINES = 8
COLD_START_PIVOT_MIN_CHARS = 300
HARD_OVERLAP_EDITS = 0.65
LESSONS_ERASURE_MIN_INCUMBENT_LINES = 4
LESSONS_ERASURE_MAX_DELETE_RATIO = 0.50
LESSONS_ERASURE_MIN_REMAINING_LINES = 3

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_MD_HR_RE = re.compile(r"^\s*[-*_=]{3,}\s*$")
_MD_HEADING_ONLY_RE = re.compile(r"^\s*#{1,6}\s+\S")
_MD_LEAD_DECOR_RE = re.compile(r"^\s*(?:[#>*+-]+\s+|\d+[.)]\s+)+")
_MD_INLINE_DECOR_RE = re.compile(r"[`*_~]+")
_PROSE_COMMENT_LINE_RE = re.compile(
    r"^\s*(?://|<!--|#\s*(?:cosmetic|note|todo|fixme|changelog|comment)\b)",
    re.IGNORECASE,
)
_LESSONS_PLACEHOLDER_RE = re.compile(
    r"^\s*[（(]?\s*(?:"
    r"(?:目前|当前)?暂无(?:经验|记录|内容)?[。．.！!]?(?:\s*回合结束后.*)?"
    r"|none\s+yet\.?"
    r"|no\s+lessons\s+yet\.?"
    r"|empty|n/a|tbd|placeholder"
    r")\s*[）)]?\s*$",
    re.IGNORECASE,
)


def _read_text_nofollow(path: Path, limit: int = 400_000) -> str:
    if path.is_symlink() or not path.is_file():
        return ""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        return stream.read(limit).decode("utf-8", "replace")


@dataclass(frozen=True)
class DiffClassification:
    """Single canonical diff classification of a candidate harness relative to its incumbent."""

    template_changed: bool
    non_template_paths: tuple[str, ...]
    effective_agent_changed: bool
    non_template_changed: bool
    bounded_lessons_only_ok: bool
    trivial_doc_edit_ok: bool
    substantive_non_template_diff: bool
    effective_non_template_changed: bool
    incumbent_shell: dict[str, Any]
    candidate_shell: dict[str, Any]
    modules_changed: bool = False
    module_paths: tuple[str, ...] = ()
    module_scopes: tuple[str, ...] = ()
    lessons_erased: bool = False
    lessons_erasure_detail: dict[str, Any] | None = None

    @property
    def predictor_only_modules(self) -> bool:
        """True when ``modules/`` changed and every touched module has ``scope == 'predictor'``."""

        return self.modules_changed and is_predictor_only_modules(self.module_scopes)

    @property
    def has_non_predictor_module_change(self) -> bool:
        """True when ``modules/`` changed and any touched module affects agent tools, shared tools, or audit rules."""

        return self.modules_changed and not is_predictor_only_modules(self.module_scopes)


def _module_id_from_rel(rel: str) -> str | None:
    if not rel.startswith("modules/"):
        return None
    parts = rel.split("/")
    if len(parts) >= 3 and parts[1]:
        return parts[1]
    return None


def _scope_from_module_toml_text(text: str) -> str:
    if not text or not text.strip():
        return "unknown"
    try:
        parsed = tomllib.loads(text)
    except (ValueError, tomllib.TOMLDecodeError):
        return "unknown"
    if not isinstance(parsed, Mapping):
        return "unknown"
    scope = str(parsed.get("scope") or "").strip()
    return scope if scope in MODULE_SCOPES else "unknown"


def _read_module_scope_from_root(root: Path | None, mod_id: str) -> str | None:
    if root is None or not mod_id:
        return None
    toml_path = root / "modules" / mod_id / "module.toml"
    if toml_path.is_symlink() or not toml_path.is_file():
        return None
    return _scope_from_module_toml_text(_read_text_nofollow(toml_path, 100_000))


def changed_module_scopes(
    changes: Sequence[Mapping[str, Any]],
    incumbent_root: Path | None,
    candidate_root: Path | None,
) -> tuple[str, ...]:
    """Return sorted unique ``scope`` values across all added, modified, or deleted ``modules/`` entries."""

    scopes: set[str] = set()
    touched_ids: set[str] = set()
    for item in changes:
        rel = str(item.get("path") or "")
        if not rel.startswith("modules/"):
            continue
        mod_id = _module_id_from_rel(rel)
        if mod_id is None:
            scopes.add("unknown")
        else:
            touched_ids.add(mod_id)
    for mod_id in sorted(touched_ids):
        found_any = False
        for root in (candidate_root, incumbent_root):
            sc = _read_module_scope_from_root(root, mod_id)
            if sc is not None:
                scopes.add(sc)
                found_any = True
        if not found_any:
            scopes.add("unknown")
    return tuple(sorted(scopes))


def is_predictor_only_modules(module_scopes: Sequence[str]) -> bool:
    """True iff ``module_scopes`` is non-empty and every scope is strictly ``'predictor'``."""

    return bool(module_scopes) and all(str(scope).strip() == "predictor" for scope in module_scopes)


def is_fast_track_template_only_changes(
    changes: Sequence[Mapping[str, Any]],
    *,
    incumbent_root: Path | None,
    candidate_root: Path | None,
    agent_changed: bool = False,
) -> bool:
    """True when changes touch only ``template/`` and/or ``scope == 'predictor'`` ``modules/`` (plus ``harness.toml``).

    Adding, modifying, or deleting any ``agent_tool``, ``shared``, ``audit_rule``, or malformed module
    disables template-only fast-track so the candidate runs paired inner-agent episodes.
    """

    if agent_changed or not changes:
        return False
    paths = [str(item.get("path") or "") for item in changes]
    if not all(p == "harness.toml" or p.startswith("template/") or p.startswith("modules/") for p in paths):
        return False
    has_tpl = any(p.startswith("template/") for p in paths)
    has_mod = any(p.startswith("modules/") for p in paths)
    if not (has_tpl or has_mod):
        return False
    if has_mod:
        scopes = changed_module_scopes(changes, incumbent_root, candidate_root)
        if not is_predictor_only_modules(scopes):
            return False
    return True


def _canonical_structured_file_signature(rel: str, text: str) -> Any:
    if rel.endswith(".py"):
        return canonical_py_source_signature(text)
    if rel.endswith(".toml"):
        if not text.strip():
            return None
        try:
            return tomllib.loads(text)
        except (ValueError, tomllib.TOMLDecodeError):
            return tuple(
                line.strip()
                for line in text.splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
    if rel.endswith(".json"):
        if not text.strip():
            return None
        try:
            return json.loads(text)
        except ValueError:
            return tuple(line.strip() for line in text.splitlines() if line.strip())
    return tuple(normalize_strategy_prose_lines(text))


def extract_non_template_shell(root: Path, agent: Any, *, pinned: bool = False) -> dict[str, Any]:
    """Capture canonical non-``template/`` strategy files and effective ``[agent]`` options."""

    raw_agent = asdict(agent) if is_dataclass(agent) else (dict(agent) if isinstance(agent, Mapping) else {})
    eff_agent = {k: v for k, v in raw_agent.items() if not (pinned and k == "model")}
    files: dict[str, str] = {}
    if root.is_dir():
        for relative in content_files(root):
            rel = relative.as_posix()
            if rel == "harness.toml" or rel.startswith("template/"):
                continue
            fpath = root / relative
            try:
                files[rel] = fpath.read_bytes().decode("utf-8", "replace")
            except OSError:
                continue
    return {"agent": eff_agent, "files": files}


def strip_ast_docstrings(tree: ast.AST) -> ast.AST:
    """Remove module/class/function docstring Expr nodes so docstring-only churn compares equal."""

    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(body, list)
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body.pop(0)
    return tree


def canonical_py_source_signature(text: str) -> str:
    """Canonical structural signature of a Python file ignoring comments, docstrings, and whitespace."""

    try:
        tree = ast.parse(text)
        strip_ast_docstrings(tree)
        return ast.dump(tree, include_attributes=False)
    except SyntaxError:
        cleaned = [
            " ".join(line.split())
            for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        return "\n".join(cleaned)


def normalize_strategy_prose_lines(text: str) -> list[str]:
    """Normalize markdown/prose lines stripping comments, blank lines, and cosmetic formatting."""

    no_html = _HTML_COMMENT_RE.sub("\n", text)
    out: list[str] = []
    for raw in no_html.splitlines():
        stripped = raw.strip()
        if not stripped or _MD_HR_RE.match(stripped) or _PROSE_COMMENT_LINE_RE.match(stripped):
            continue
        cleaned = _MD_LEAD_DECOR_RE.sub("", stripped)
        cleaned = _MD_INLINE_DECOR_RE.sub("", cleaned)
        cleaned = " ".join(cleaned.split()).strip(" \t.,;:!?()[]{}\"'").lower()
        if cleaned:
            out.append(cleaned)
    return out


def substantive_lessons_lines(text: str) -> list[str]:
    """Return normalized substantive content lines from ``memory/lessons.md``.

    Excludes blank lines, pure markdown headings, horizontal rules, comments, and empty seed placeholders.
    """

    no_html = _HTML_COMMENT_RE.sub("\n", text or "")
    out: list[str] = []
    for raw in no_html.splitlines():
        stripped = raw.strip()
        if (
            not stripped
            or _MD_HR_RE.match(stripped)
            or _PROSE_COMMENT_LINE_RE.match(stripped)
            or _MD_HEADING_ONLY_RE.match(stripped)
        ):
            continue
        if _LESSONS_PLACEHOLDER_RE.match(stripped):
            continue
        cleaned = _MD_LEAD_DECOR_RE.sub("", stripped)
        cleaned = _MD_INLINE_DECOR_RE.sub("", cleaned)
        cleaned = " ".join(cleaned.split()).strip(" \t.,;:!?()[]{}\"'").lower()
        if cleaned and not _LESSONS_PLACEHOLDER_RE.match(cleaned):
            out.append(cleaned)
    return out


def detect_lessons_erasure(incumbent_text: str, candidate_text: str) -> dict[str, Any]:
    """Detect wholesale erasure of accumulated ``memory/lessons.md`` content.

    Triggers when incumbent has ``>= 4`` substantive lines AND candidate deletes ``> 50%`` of them
    down to ``< 3`` substantive lines (including overwriting back to the empty seed placeholder).
    """

    inc_lines = substantive_lessons_lines(incumbent_text)
    cand_lines = substantive_lessons_lines(candidate_text)
    inc_count = len(inc_lines)
    cand_count = len(cand_lines)
    cand_set = set(cand_lines)
    deleted_count = sum(1 for ln in inc_lines if ln not in cand_set)
    deleted_ratio = (float(deleted_count) / float(inc_count)) if inc_count > 0 else 0.0
    erased = bool(
        inc_count >= LESSONS_ERASURE_MIN_INCUMBENT_LINES
        and deleted_ratio > LESSONS_ERASURE_MAX_DELETE_RATIO + 1e-12
        and cand_count < LESSONS_ERASURE_MIN_REMAINING_LINES
    )
    return {
        "erased": erased,
        "incumbent_lines": inc_count,
        "candidate_lines": cand_count,
        "deleted_lines": deleted_count,
        "deleted_ratio": round(deleted_ratio, 4),
    }


def preserve_incumbent_lessons(incumbent_root: Path, target_root: Path) -> bool:
    """Preserve incumbent ``memory/lessons.md`` on a non-incumbent fork when incumbent has strictly more lessons.

    - If ``incumbent`` has strictly more substantive lesson lines than ``target``:
      - When ``target`` has 0 substantive lines (empty seed placeholder or missing), copy incumbent's
        ``memory/lessons.md`` verbatim.
      - When ``target`` also holds unique substantive lines, merge them onto incumbent's ``memory/lessons.md``
        without dropping any incumbent lessons.
    Returns ``True`` iff ``target_root / 'memory' / 'lessons.md'`` was updated.
    """

    inc_path = Path(incumbent_root) / "memory" / "lessons.md"
    if inc_path.is_symlink() or not inc_path.is_file():
        return False
    inc_text = _read_text_nofollow(inc_path, 200_000)
    inc_norm = substantive_lessons_lines(inc_text)
    if not inc_norm:
        return False
    tgt_path = Path(target_root) / "memory" / "lessons.md"
    if tgt_path.is_symlink():
        return False
    tgt_text = _read_text_nofollow(tgt_path, 200_000) if tgt_path.is_file() else ""
    tgt_norm = substantive_lessons_lines(tgt_text)
    if len(inc_norm) <= len(tgt_norm):
        return False
    tgt_path.parent.mkdir(parents=True, exist_ok=True)
    if not tgt_norm:
        tgt_path.write_text(inc_text, encoding="utf-8")
        return True
    inc_norm_set = set(inc_norm)
    extra_raw: list[str] = []
    seen_extra: set[str] = set()
    no_html = _HTML_COMMENT_RE.sub("\n", tgt_text)
    for raw in no_html.splitlines():
        norm_list = substantive_lessons_lines(raw)
        if not norm_list:
            continue
        key = norm_list[0]
        if key not in inc_norm_set and key not in seen_extra:
            seen_extra.add(key)
            extra_raw.append(raw.rstrip())
    merged = inc_text.rstrip("\n") + "\n"
    if extra_raw:
        merged += "\n" + "\n".join(extra_raw) + "\n"
    tgt_path.write_text(merged, encoding="utf-8")
    return True


def prose_line_diff_metrics(text_a: str, text_b: str) -> tuple[int, int]:
    """Return ``(distinct_changed_norm_lines, changed_nonws_chars)`` via global set symmetric difference.

    Moving, reordering, or duplicating existing lines across sections yields ``(0, 0)``.
    """

    lines_a = normalize_strategy_prose_lines(text_a)
    lines_b = normalize_strategy_prose_lines(text_b)
    if lines_a == lines_b:
        return 0, 0
    diff_lines = set(lines_a) ^ set(lines_b)
    if not diff_lines:
        return 0, 0
    changed_chars = sum(len(line.replace(" ", "")) for line in diff_lines)
    return len(diff_lines), changed_chars


def has_substantive_non_template_diff(
    shell_a: Mapping[str, Any] | None,
    shell_b: Mapping[str, Any] | None,
) -> bool:
    """True iff two candidates differ by a substantive non-template strategy change.

    Whitespace, blank lines, HTML/code comments, line reordering, markdown formatting churn, and
    bounded doc tweaks (within ``TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH``) return ``False`` so
    duplicate/clonal/noop guards cannot be bypassed by cosmetic doc edits on ANY round.
    """

    if not isinstance(shell_a, Mapping) or not isinstance(shell_b, Mapping):
        return False
    if (shell_a.get("agent") or {}) != (shell_b.get("agent") or {}):
        return True
    files_a = shell_a.get("files") if isinstance(shell_a.get("files"), Mapping) else {}
    files_b = shell_b.get("files") if isinstance(shell_b.get("files"), Mapping) else {}
    all_paths = sorted(set(files_a) | set(files_b))
    instr_max_lines = int(TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH.get("instructions.md", 15))
    mem_max_lines = int(TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH.get("memory/lessons.md", 40))
    mem_changed_lines = 0
    mem_changed_chars = 0
    for rel in all_paths:
        txt_a = str(files_a.get(rel) or "")
        txt_b = str(files_b.get(rel) or "")
        if txt_a == txt_b:
            continue
        if rel.startswith("modules/"):
            if _canonical_structured_file_signature(rel, txt_a) == _canonical_structured_file_signature(rel, txt_b):
                continue
            mod_id = _module_id_from_rel(rel)
            if mod_id is None:
                return True
            toml_key = f"modules/{mod_id}/module.toml"
            mod_scopes: set[str] = set()
            for fdict in (files_a, files_b):
                if toml_key in fdict:
                    mod_scopes.add(_scope_from_module_toml_text(str(fdict.get(toml_key) or "")))
            if not mod_scopes:
                mod_scopes.add("unknown")
            if not is_predictor_only_modules(tuple(sorted(mod_scopes))):
                return True
            continue
        if rel.endswith(".py"):
            if canonical_py_source_signature(txt_a) != canonical_py_source_signature(txt_b):
                return True
            continue
        n_lines, n_chars = prose_line_diff_metrics(txt_a, txt_b)
        if n_lines == 0 and n_chars == 0:
            continue
        if rel.startswith("hooks/"):
            if n_lines >= 1 and n_chars >= SUBSTANTIVE_HOOK_MD_MIN_CHARS:
                return True
            continue
        if rel.startswith("skills/"):
            if n_lines >= SUBSTANTIVE_SKILL_MIN_LINES or n_chars >= SUBSTANTIVE_SKILL_MIN_CHARS:
                return True
            continue
        if rel == "instructions.md":
            # Strictly mutually exclusive with trivial_doc_edit (<= instr_max_lines):
            # a 1-line 600-char edit can NEVER simultaneously pass trivial_doc_edit AND bypass clonal guards.
            if n_lines > instr_max_lines and n_chars >= SUBSTANTIVE_INSTRUCTIONS_MIN_CHARS:
                return True
            continue
        if rel.startswith("memory/"):
            mem_changed_lines += n_lines
            mem_changed_chars += n_chars
            continue
        if n_lines >= SUBSTANTIVE_SKILL_MIN_LINES or n_chars >= SUBSTANTIVE_SKILL_MIN_CHARS:
            return True
    return bool(mem_changed_lines > mem_max_lines and mem_changed_chars >= SUBSTANTIVE_MEMORY_MIN_CHARS)


def classify_candidate_diff(
    *,
    changes: Sequence[Mapping[str, Any]],
    incumbent_root: Path,
    incumbent_agent: Any,
    candidate_root: Path,
    candidate_agent: Any,
    pinned: bool = False,
    is_bounded_doc_fn: Callable[[Mapping[str, int]], bool] | None = None,
) -> DiffClassification:
    """Compute ONE canonical ``DiffClassification`` shared by all dedup, noop, scalar, and fast-track gates."""

    template_changed = any(str(item.get("path") or "").startswith("template/") for item in changes)
    module_paths = tuple(
        str(item["path"])
        for item in changes
        if str(item.get("path") or "").startswith("modules/")
    )
    modules_changed = bool(module_paths)
    module_scopes = (
        changed_module_scopes(changes, incumbent_root, candidate_root)
        if modules_changed
        else ()
    )
    non_template_paths = tuple(
        str(item["path"])
        for item in changes
        if not str(item.get("path") or "").startswith("template/") and str(item.get("path") or "") != "harness.toml"
    )
    cand_agent_dict = (
        asdict(candidate_agent)
        if is_dataclass(candidate_agent)
        else (dict(candidate_agent) if isinstance(candidate_agent, Mapping) else {})
    )
    inc_agent_dict = (
        asdict(incumbent_agent)
        if is_dataclass(incumbent_agent)
        else (dict(incumbent_agent) if isinstance(incumbent_agent, Mapping) else {})
    )
    effective_agent_changed = any(
        cand_agent_dict.get(k) != inc_agent_dict.get(k)
        for k in (set(cand_agent_dict) | set(inc_agent_dict))
        if not (pinned and k == "model")
    )
    non_template_changed = bool(non_template_paths) or effective_agent_changed
    inc_shell = extract_non_template_shell(incumbent_root, incumbent_agent, pinned=pinned)
    cand_shell = extract_non_template_shell(candidate_root, candidate_agent, pinned=pinned)
    substantive_diff = has_substantive_non_template_diff(inc_shell, cand_shell)

    inc_lessons_txt = str((inc_shell.get("files") or {}).get("memory/lessons.md") or "")
    cand_lessons_txt = str((cand_shell.get("files") or {}).get("memory/lessons.md") or "")
    erasure_info = detect_lessons_erasure(inc_lessons_txt, cand_lessons_txt)
    lessons_erased = bool(erasure_info["erased"])

    has_non_predictor_mods = modules_changed and not is_predictor_only_modules(module_scopes)
    bounded_lessons_only_ok = bool(
        non_template_changed
        and not has_non_predictor_mods
        and not lessons_erased
        and is_bounded_doc_fn is not None
        and is_bounded_doc_fn({"memory/lessons.md": TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH["memory/lessons.md"]})
    )
    trivial_doc_edit_ok = bool(
        non_template_changed
        and not has_non_predictor_mods
        and not lessons_erased
        and is_bounded_doc_fn is not None
        and is_bounded_doc_fn(TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH)
    )
    # Single invariant across ALL rounds (fast-track AND normal):
    # only a genuinely substantive non-template diff can exempt template noop/clone/rejected-twin/scalar guards.
    effective_non_template_changed = bool(substantive_diff)

    return DiffClassification(
        template_changed=template_changed,
        non_template_paths=non_template_paths,
        effective_agent_changed=effective_agent_changed,
        non_template_changed=non_template_changed,
        bounded_lessons_only_ok=bounded_lessons_only_ok,
        trivial_doc_edit_ok=trivial_doc_edit_ok,
        substantive_non_template_diff=substantive_diff,
        effective_non_template_changed=effective_non_template_changed,
        incumbent_shell=inc_shell,
        candidate_shell=cand_shell,
        modules_changed=modules_changed,
        module_paths=module_paths,
        module_scopes=module_scopes,
        lessons_erased=lessons_erased,
        lessons_erasure_detail=erasure_info if lessons_erased else None,
    )


def is_substantive_cold_start_pivot_edit(
    inc_shell: Mapping[str, Any] | None,
    cand_shell: Mapping[str, Any] | None,
    *,
    template_ecotk_changed: bool = False,
) -> bool:
    """True iff a cold-start non-template (or ecotk-helper) pivot contains genuine workflow/knowledge distillation."""

    if not isinstance(inc_shell, Mapping) or not isinstance(cand_shell, Mapping):
        return False
    files_a = inc_shell.get("files") if isinstance(inc_shell.get("files"), Mapping) else {}
    files_b = cand_shell.get("files") if isinstance(cand_shell.get("files"), Mapping) else {}
    all_paths = sorted(set(files_a) | set(files_b))
    total_prose_lines = 0
    total_prose_chars = 0
    for rel in all_paths:
        txt_a = str(files_a.get(rel) or "")
        txt_b = str(files_b.get(rel) or "")
        if txt_a == txt_b:
            continue
        if rel.startswith("modules/"):
            if _canonical_structured_file_signature(rel, txt_a) == _canonical_structured_file_signature(rel, txt_b):
                continue
            mod_id = _module_id_from_rel(rel)
            if mod_id is None:
                return True
            toml_key = f"modules/{mod_id}/module.toml"
            mod_scopes: set[str] = set()
            for fdict in (files_a, files_b):
                if toml_key in fdict:
                    mod_scopes.add(_scope_from_module_toml_text(str(fdict.get(toml_key) or "")))
            if not mod_scopes:
                mod_scopes.add("unknown")
            if not is_predictor_only_modules(tuple(sorted(mod_scopes))):
                return True
            continue
        if rel.endswith(".py"):
            if canonical_py_source_signature(txt_a) != canonical_py_source_signature(txt_b):
                return True
            continue
        n_lines, n_chars = prose_line_diff_metrics(txt_a, txt_b)
        if n_lines == 0 and n_chars == 0:
            continue
        if rel.startswith("hooks/") and n_lines >= 1 and n_chars >= SUBSTANTIVE_HOOK_MD_MIN_CHARS:
            return True
        if rel.startswith("skills/") and (
            n_lines >= SUBSTANTIVE_SKILL_MIN_LINES or n_chars >= SUBSTANTIVE_SKILL_MIN_CHARS
        ):
            return True
        total_prose_lines += n_lines
        total_prose_chars += n_chars
    if total_prose_lines >= COLD_START_PIVOT_MIN_LINES and total_prose_chars >= COLD_START_PIVOT_MIN_CHARS:
        return True
    return bool(template_ecotk_changed and total_prose_lines >= 4 and total_prose_chars >= 120)


def prior_cold_start_template_lost_to_seed(
    view: Mapping[str, Any] | None,
    incumbent: Harness | None,
    *,
    seed_digest: str = "",
) -> bool:
    """True when incumbent is cold-start/seed and a prior template candidate lost in outer ``agent_episode`` rounds."""

    if not isinstance(view, Mapping) or incumbent is None:
        return False
    eff_seed = str(seed_digest or ((view.get("seed") or {}).get("digest") or "")).strip()
    inc_is_seed = (
        (bool(eff_seed) and incumbent.digest == eff_seed)
        or str(getattr(incumbent, "name", "") or "").strip().lower() == "seed"
    )
    if not inc_is_seed:
        return False

    def _cand_changed_template(cand: Mapping[str, Any]) -> bool:
        if cand.get("template_only"):
            return True
        if any(
            isinstance(ch, Mapping) and str(ch.get("path") or "").startswith("template/")
            for ch in (cand.get("changes") or ())
        ):
            return True
        sm = cand.get("smoke")
        if isinstance(sm, Mapping):
            sc = finite_float(sm.get("suite_score"))
            if sc is None:
                sc = finite_float(sm.get("score"))
            if sc is not None and sc > COLD_START_NAIVE_LOCAL_SCORE:
                return True
        return False

    for rd in view.get("rounds") or ():
        if not isinstance(rd, Mapping):
            continue
        for st in rd.get("relay_stages") or ():
            if not isinstance(st, Mapping):
                continue
            st_scale = str(st.get("eval_scale") or "").strip().lower()
            if st_scale == EVAL_SCALE_TEMPLATE or st.get("fast_track") is True:
                continue
            cands_by_name = {
                str(c.get("name") or ""): c
                for c in (st.get("candidates") or ())
                if isinstance(c, Mapping) and c.get("name")
            }
            cands_by_dig = {
                str(c.get("digest") or ""): c
                for c in (st.get("candidates") or ())
                if isinstance(c, Mapping) and c.get("digest")
            }
            for rk in st.get("ranking") or ():
                if not isinstance(rk, Mapping):
                    continue
                md = finite_float(rk.get("mean_delta"))
                if md is None or md >= 0.0:
                    continue
                matched = cands_by_name.get(str(rk.get("name") or "")) or cands_by_dig.get(
                    str(rk.get("digest") or "")
                )
                if matched is not None and _cand_changed_template(matched):
                    return True
        if not rd.get("finished"):
            continue
        # Canonical eval_scale check: fast-track template_direct rounds NEVER count as outer agent_episode losses!
        r_scale = str(round_eval_scale(rd) or "").strip().lower()
        if r_scale == EVAL_SCALE_TEMPLATE:
            continue
        for cand in rd.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            dec = cand.get("decision")
            if not isinstance(dec, Mapping) or dec.get("adopted"):
                continue
            c_scale = str(cand.get("eval_scale") or dec.get("eval_scale") or "").strip().lower()
            is_ft_cand = cand.get("fast_track") is True or dec.get("fast_track") is True
            if c_scale == EVAL_SCALE_TEMPLATE or (not c_scale and is_ft_cand):
                continue
            delta = finite_float(dec.get("delta"))
            if delta is not None and delta < 0.0 and _cand_changed_template(cand):
                return True
    return False


def dead_end_satisfies_cold_start_pivot(item: Mapping[str, Any]) -> bool:
    """True iff a dead-end record is a same-run outer ``agent_episode`` template loss against seed."""

    if not isinstance(item, Mapping):
        return False
    if item.get("same_run") is not True:
        return False
    ev_scale = str(item.get("eval_scale") or "").strip().lower()
    if ev_scale != EVAL_SCALE_EPISODE:
        return False
    delta = finite_float(item.get("delta"))
    if delta is None or delta >= 0.0:
        return False
    loc_m = finite_float(item.get("local_mean"))
    return bool(
        (loc_m is not None and loc_m > COLD_START_NAIVE_LOCAL_SCORE)
        or item.get("template_digest")
        or any(str(ln).startswith("template/") for ln in (item.get("lines") or ()))
    )


def edit_overlap(first: set[str], second: set[str]) -> float:
    """Jaccard similarity of two candidates' added/changed lines; 0 when both sets are empty."""

    union = first | second
    return len(first & second) / len(union) if union else 0.0


def net_ecotk_scaffold_overlap(
    first: set[str],
    second: set[str],
    *,
    incumbent_is_naive: bool,
) -> float | None:
    """Overlap net of shared ``template/ecotk/`` helper scaffold while incumbent is naive ``seed``."""

    shared_ecotk = {ln for ln in (first & second) if ln.startswith("template/ecotk/")}
    if len(shared_ecotk) < 15:
        return None
    first_net = first - shared_ecotk
    second_net = second - shared_ecotk
    if min(len(first_net), len(second_net)) < 10:
        return None
    if not any(ln.startswith("template/") for ln in first_net) or not any(
        ln.startswith("template/") for ln in second_net
    ):
        return None
    if len(first_net) / max(1, len(first)) < 0.15 or len(second_net) / max(1, len(second)) < 0.15:
        return None
    if not incumbent_is_naive:
        return None
    return edit_overlap(first_net, second_net)


def compute_overlap_score(
    mine: tuple[set[str], set[str]],
    theirs: tuple[set[str], set[str]],
    *,
    base: str | None,
    other_base: str | None,
    incumbent_is_naive: bool,
) -> tuple[float, float | None]:
    """Return ``(effective_overlap, own_overlap_if_same_base)``; skips unedited sibling directories."""

    if not mine[1] or not theirs[1]:
        return 0.0, None
    if base and other_base == base:
        own = edit_overlap(mine[1], theirs[1])
        net = net_ecotk_scaffold_overlap(mine[1], theirs[1], incumbent_is_naive=incumbent_is_naive)
        eff = min(own, net) if net is not None else own
        return eff, eff
    raw = edit_overlap(mine[0], theirs[0])
    eff = raw
    if base != other_base:
        mine_tpl = any(line.startswith("template/") for line in mine[1])
        their_tpl = any(line.startswith("template/") for line in theirs[1])
        if mine_tpl and their_tpl:
            denom = min(len(mine[1]), len(theirs[1]))
            inc_containment = (len(mine[1] & theirs[1]) / denom) if denom > 0 else 0.0
            eff = min(eff, inc_containment)
    net = net_ecotk_scaffold_overlap(mine[0], theirs[0], incumbent_is_naive=incumbent_is_naive)
    if net is not None:
        eff = min(eff, net)
    return eff, None


def is_template_overlap_eligible(
    mine: tuple[set[str], set[str]] | None,
    theirs: tuple[set[str], set[str]] | None,
    *,
    same_base: bool,
) -> bool:
    """True only when both candidates modified ``template/`` and non-template cloning does not dominate."""

    if not mine or not theirs:
        return False
    mine_lines, their_lines = (mine[1], theirs[1]) if same_base else (mine[0], theirs[0])
    mine_tpl = {line for line in mine_lines if line.startswith("template/")}
    their_tpl = {line for line in their_lines if line.startswith("template/")}
    if not mine_tpl or not their_tpl:
        return False
    mine_non = {
        line for line in mine_lines if not line.startswith("template/") and not line.startswith("harness.toml:")
    }
    their_non = {
        line for line in their_lines if not line.startswith("template/") and not line.startswith("harness.toml:")
    }
    if mine_non and their_non:
        non_shared = len(mine_non & their_non)
        tpl_shared = len(mine_tpl & their_tpl)
        if edit_overlap(mine_non, their_non) >= HARD_OVERLAP_EDITS and non_shared >= tpl_shared:
            return False
    return True


def is_stock_builtin_ecotk_file(rel: Path, py_path: Path, *, stock_template_dir: Path) -> bool:
    """True iff ``rel`` is a builtin ``ecotk/<name>`` matching current stock bytes OR a historical stock SHA-256."""

    if not (len(rel.parts) == 2 and rel.parts[0] == "ecotk" and py_path.name in BUILTIN_ECOTK_FILES):
        return False
    if py_path.is_symlink() or not py_path.is_file():
        return False
    try:
        raw = py_path.read_bytes()
    except OSError:
        return False
    stock_path = stock_template_dir / "ecotk" / py_path.name
    if stock_path.is_file() and not stock_path.is_symlink():
        try:
            if raw == stock_path.read_bytes():
                return True
        except OSError:
            pass
    hist_shas = HISTORICAL_STOCK_ECOTK_SHA256.get(py_path.name)
    if hist_shas:
        digest = hashlib.sha256(raw).hexdigest()
        if digest in hist_shas:
            return True
    return False


def template_uses_ecotk(tpl_dir: Path) -> bool:
    """True when ``tpl_dir`` already contains ``ecotk/`` or any Python module under ``tpl_dir`` imports ``ecotk``."""

    if not tpl_dir.is_dir() or tpl_dir.is_symlink():
        return False
    if (tpl_dir / "ecotk").is_dir():
        return True
    for py_path in sorted(tpl_dir.rglob("*.py")):
        if py_path.is_symlink() or not py_path.is_file():
            continue
        text = _read_text_nofollow(py_path, 400_000)
        if not text:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            if re.search(r"\b(?:import|from)\s+ecotk\b", text):
                return True
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(str(alias.name or "").split(".", 1)[0] == "ecotk" for alias in node.names):
                    return True
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and str(node.module or "").split(".", 1)[0] == "ecotk"
            ):
                return True
    return False


def _top_level_defined_symbols(py_path: Path) -> set[str]:
    """Extract top-level defined names (functions, classes, assignments, ``__all__``) from a Python module."""

    text = _read_text_nofollow(py_path, 400_000)
    if not text:
        return set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    names.add(tgt.id)
                    if tgt.id == "__all__" and isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                        for elt in node.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                names.add(elt.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
    return names


def _init_imports_compatible(init_text: str, dst_ecotk: Path) -> bool:
    """True iff every relative ``from .<mod> import <sym>`` in ``init_text`` exists in ``dst_ecotk/<mod>.py``."""

    try:
        tree = ast.parse(init_text)
    except SyntaxError:
        return False
    defined_cache: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            mod_name = str(node.module).split(".", 1)[0]
            mod_path = dst_ecotk / f"{mod_name}.py"
            if not mod_path.is_file():
                return False
            if mod_name not in defined_cache:
                defined_cache[mod_name] = _top_level_defined_symbols(mod_path)
            available = defined_cache[mod_name]
            for alias in node.names:
                if alias.name == "*":
                    continue
                if alias.name not in available:
                    return False
    return True


def _synthesize_compatible_ecotk_init(stock_init_text: str, dst_ecotk: Path) -> str:
    """Build a version-skew-safe ``ecotk/__init__.py`` importing only symbols present in ``dst_ecotk``."""

    try:
        tree = ast.parse(stock_init_text)
    except SyntaxError:
        return '"""ecotk package."""\n'

    by_mod: dict[str, list[str]] = {}
    optional_bt_syms: list[str] = []
    defined_cache: dict[str, set[str]] = {}

    def _avail(mod_name: str) -> set[str]:
        if mod_name not in defined_cache:
            mod_path = dst_ecotk / f"{mod_name}.py"
            defined_cache[mod_name] = _top_level_defined_symbols(mod_path) if mod_path.is_file() else set()
        return defined_cache[mod_name]

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            mod_name = str(node.module).split(".", 1)[0]
            avail = _avail(mod_name)
            for alias in node.names:
                if alias.name != "*" and alias.name in avail:
                    if mod_name == "backtest":
                        if alias.name not in optional_bt_syms:
                            optional_bt_syms.append(alias.name)
                    else:
                        lst = by_mod.setdefault(mod_name, [])
                        if alias.name not in lst:
                            lst.append(alias.name)

    lines: list[str] = [
        '"""Small helpers for forecasting submissions. They ship with the submission; edit them freely."""',
        "",
    ]
    exported: list[str] = []
    for mod_name in sorted(by_mod):
        syms = sorted(by_mod[mod_name])
        if not syms:
            continue
        lines.append(f"from .{mod_name} import (")
        for sym in syms:
            lines.append(f"    {sym},")
            exported.append(sym)
        lines.append(")")
    if optional_bt_syms:
        syms = sorted(optional_bt_syms)
        lines.append("")
        lines.append("try:")
        lines.append(f"    from .backtest import {', '.join(syms)}")
        lines.append("except ImportError:  # pragma: no cover")
        for sym in syms:
            lines.append(f"    def {sym}(*_args, **_kwargs):")
            lines.append(f'        raise ImportError("ecotk.{sym} requires pandas")')
            exported.append(sym)
    lines.append("")
    lines.append("__all__ = [")
    for sym in sorted(set(exported)):
        lines.append(f'    "{sym}",')
    lines.append("]")
    return "\n".join(lines) + "\n"


def restore_missing_stock_ecotk(
    dst_tpl: Path,
    incumbent_root: Path | None = None,
    *,
    stock_template_dir: Path,
    preserve_incumbent_backtest: bool = False,
) -> tuple[bool, list[str]]:
    """Restore missing builtin ``template/ecotk/`` files strictly from ``BUILTIN_ECOTK_FILES``.

    - NEVER copies non-stock custom incumbent ``ecotk/*.py`` helpers (prevents LOC inflation and
      cross-draft hardcoding/Mode-B contamination).
    - Restores module files (``features.py``, ``models.py``, ``backtest.py``) before ``__init__.py``
      and guards ``__init__.py`` against version skew (synthesizing a compatible ``__init__.py`` if
      ``dst_tpl/ecotk`` holds older module versions lacking newer stock symbols).
    - Upgrades ``ecotk/backtest.py`` when ``preserve_incumbent_backtest`` is True or when target
      ``backtest.py`` lacks causal ``local_fit_end`` support.
    """

    dst_ecotk = dst_tpl / "ecotk"
    inc_ecotk = (incumbent_root / "template" / "ecotk") if incumbent_root is not None else None
    stock_ecotk = stock_template_dir / "ecotk"
    sources: list[Path] = []
    if inc_ecotk is not None and inc_ecotk.is_dir() and not inc_ecotk.is_symlink():
        sources.append(inc_ecotk)
    if (
        stock_ecotk.is_dir()
        and not stock_ecotk.is_symlink()
        and (not sources or stock_ecotk.resolve() != sources[0].resolve())
    ):
        sources.append(stock_ecotk)

    restored: list[str] = []
    upgraded_backtest = False

    # Prefer the first source backtest.py that supports ``local_fit_end`` (falling back to stock),
    # so a stale incumbent backtest.py never prevents upgrading a stale/missing draft backtest.py.
    best_bt: Path | None = None
    for src_dir in sources:
        cand_bt = src_dir / "backtest.py"
        if (
            cand_bt.is_file()
            and not cand_bt.is_symlink()
            and "local_fit_end" in _read_text_nofollow(cand_bt, 400_000)
        ):
            best_bt = cand_bt
            break
    if best_bt is None:
        for src_dir in sources:
            cand_bt = src_dir / "backtest.py"
            if cand_bt.is_file() and not cand_bt.is_symlink():
                best_bt = cand_bt
                break

    # Restore non-__init__ builtin modules first so __init__.py compatibility check sees final modules.
    ordered_builtins = ("backtest.py", "features.py", "models.py", "__init__.py")
    for fname in ordered_builtins:
        dst_file = dst_ecotk / fname
        rel_posix = f"ecotk/{fname}"
        if dst_file.is_file():
            continue
        chosen_src: Path | None = best_bt if fname == "backtest.py" else None
        if chosen_src is None:
            for src_dir in sources:
                cand = src_dir / fname
                if cand.is_file() and not cand.is_symlink():
                    chosen_src = cand
                    break
        if chosen_src is None:
            continue
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        if fname == "__init__.py":
            init_text = _read_text_nofollow(chosen_src, 400_000)
            if _init_imports_compatible(init_text, dst_ecotk):
                shutil.copyfile(chosen_src, dst_file)
            else:
                compat_init = _synthesize_compatible_ecotk_init(init_text, dst_ecotk)
                dst_file.write_text(compat_init, encoding="utf-8")
        else:
            shutil.copyfile(chosen_src, dst_file)
        if rel_posix not in restored:
            restored.append(rel_posix)
        if fname == "backtest.py":
            upgraded_backtest = True

    # Upgrade stale backtest.py lacking local_fit_end (or when preserve_incumbent_backtest is requested)
    dst_bt = dst_ecotk / "backtest.py"
    if best_bt is not None and dst_bt.is_file():
        best_bt_text = _read_text_nofollow(best_bt, 400_000)
        dst_bt_text = _read_text_nofollow(dst_bt, 400_000)
        if (preserve_incumbent_backtest and best_bt_text != dst_bt_text) or (
            "local_fit_end" in best_bt_text and "local_fit_end" not in dst_bt_text
        ):
            shutil.copyfile(best_bt, dst_bt)
            upgraded_backtest = True
            if "ecotk/backtest.py" not in restored:
                restored.append("ecotk/backtest.py")

    return upgraded_backtest, sorted(restored)


def template_term_problems(
    tpl_dir: Path,
    terms: Iterable[str],
    *,
    rel_prefix: str = "template",
) -> list[str]:
    """Check a standalone template directory (without ``harness.toml``) for forbidden task terms."""

    if not tpl_dir.is_dir() or tpl_dir.is_symlink():
        return []
    words = sorted({term for term in terms if term and len(term) >= 3}, key=str.lower)
    if not words:
        return []
    pattern = re.compile(
        "|".join(rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])" for word in words),
        re.IGNORECASE,
    )
    prefix = rel_prefix.rstrip("/")
    problems: list[str] = []
    for directory, names, filenames in os.walk(tpl_dir, followlinks=False):
        names[:] = sorted(name for name in names if not name.startswith(".") and name != "__pycache__")
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file() or path.suffix not in SUFFIXES:
                continue
            rel = path.relative_to(tpl_dir).as_posix()
            rel_parts = Path(rel).parts
            if len(rel_parts) >= 3 and rel_parts[0] == "modules" and rel_parts[-1] == "contract_test.py":
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            found = sorted({match.group(0) for match in pattern.finditer(text)}, key=str.lower)
            if found:
                shown = f"{prefix}/{rel}" if prefix else rel
                problems.append(f"{shown} names task-specific terms: {', '.join(found[:5])}")
    return problems


__all__ = [
    "BUILTIN_ECOTK_FILES",
    "COLD_START_NAIVE_LOCAL_SCORE",
    "COLD_START_PIVOT_MIN_CHARS",
    "COLD_START_PIVOT_MIN_LINES",
    "HARD_OVERLAP_EDITS",
    "HISTORICAL_STOCK_ECOTK_SHA256",
    "LESSONS_ERASURE_MAX_DELETE_RATIO",
    "LESSONS_ERASURE_MIN_INCUMBENT_LINES",
    "LESSONS_ERASURE_MIN_REMAINING_LINES",
    "SUBSTANTIVE_HOOK_MD_MIN_CHARS",
    "SUBSTANTIVE_INSTRUCTIONS_MIN_CHARS",
    "SUBSTANTIVE_MEMORY_MIN_CHARS",
    "SUBSTANTIVE_SKILL_MIN_CHARS",
    "SUBSTANTIVE_SKILL_MIN_LINES",
    "TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH",
    "DiffClassification",
    "canonical_py_source_signature",
    "changed_module_scopes",
    "classify_candidate_diff",
    "compute_overlap_score",
    "dead_end_satisfies_cold_start_pivot",
    "detect_lessons_erasure",
    "edit_overlap",
    "extract_non_template_shell",
    "has_substantive_non_template_diff",
    "is_fast_track_template_only_changes",
    "is_predictor_only_modules",
    "is_stock_builtin_ecotk_file",
    "is_substantive_cold_start_pivot_edit",
    "is_template_overlap_eligible",
    "net_ecotk_scaffold_overlap",
    "normalize_strategy_prose_lines",
    "preserve_incumbent_lessons",
    "prior_cold_start_template_lost_to_seed",
    "prose_line_diff_metrics",
    "restore_missing_stock_ecotk",
    "strip_ast_docstrings",
    "substantive_lessons_lines",
    "template_term_problems",
    "template_uses_ecotk",
]
