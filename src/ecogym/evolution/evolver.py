"""One evolver session: a DSH agent reviews the evidence and writes candidate harnesses.

Workspace, inside the agent sandbox:

    work/AGENTS.md            the evolver's fixed instructions (``evolver.md``, host-owned)
    work/EVOLVE.md            this round's brief: tasks, comparison rules, options, limits, budget
    work/incumbent/           the incumbent harness, for reference
    work/archive/<label>/     versions compared before (this run's, other runs' on training tasks all among
                              this run's, the seed)
    work/candidates/<name>/   one editable copy of the incumbent per candidate
    work/proposals/<name>.md  each candidate's rationale
    work/variants/<name>/     template variants to screen (not part of any harness)
    work/evidence/            overview, archive, lessons, contrasts, prior runs, expert notes, one folder per episode

Tools: ``task_info``, ``check_candidate``, ``screen_templates``,
``reset_candidate``, ``note`` and ``ask_expert``. ``screen_templates`` runs
many template variants on every training task's local check before any of them
becomes a candidate. When the session ends the host checks every candidate again on
its own: it copies the directory without following links, writes ``name``,
``parent`` and ``author``, loads and digests it, refuses names of training
tasks and versions compared before, diffs it against the incumbent, and runs
its template program on the training tasks' local checks if the template
changed. Only candidates that pass are stored and run. Setting ``cancel`` also
stops these checks.

A candidate may start from any archived version (``reset_candidate``), not
only from the incumbent; it is still compared with the incumbent. Search that
keeps non-adopted versions as stepping stones beats always building on the
current best (the Darwin Gödel Machine's open-ended-exploration ablation,
Zhang et al., 2025; Huxley-Gödel Machine; GEPA's Pareto candidate pool;
AIRA-2's population): a candidate that was better on most tasks but missed the
gate is often a better parent than the incumbent. The archive also holds the
candidates of other runs whose training tasks are all among this run's (no
other run can carry hidden-period knowledge of this run's holdout tasks).
None of the versions compared on exactly this run's training tasks runs again
unchanged: that would only retest it until it passed by chance; a version
compared on part of them may run once more, on all of them. Two candidates of one round
whose edits mostly coincide get a warning: they split one round's power
(Bonferroni) without testing two directions (ShinkaEvolve's novelty
rejection; on 2026-10-29 and 11-01 three of nine rounds had two candidates
sharing 52 to 96 % of their added lines).
"""

from __future__ import annotations

import ast
import contextlib
import copy
import difflib
import hashlib
import os
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..episodes import providers
from ..episodes.agent import AgentCrashed, AgentSpec, Cancelled, make_gateway, run_agent
from ..episodes.classical import classical_reference_tool
from ..episodes.judge import PRE_LOCAL_STAGE, Limits, calibration_pre_stage, judge_program, reference_scores
from ..episodes.mcp import Tool, ToolError
from ..episodes.runner import Events
from ..episodes.sandbox import Runtime, check_workers, discover_runtime, ecogym_home, scratch_root
from ..episodes.tools import DEFAULT_LOCAL_SELECTION, SINGLE_WINDOW_SELECTION, run_audit_hook, selection_rule_text
from ..episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ..evaluation.harness import Bench
from ..evaluation.suite import adjusted_confidence, report_horizon_scores, signed_rank_critical
from ..harness import (
    MAX_BYTES,
    MAX_FILES,
    Harness,
    HarnessError,
    behavior_digest,
    content_files,
    diff,
    fork,
    normalize,
    resolve,
    store,
    term_problems,
)
from ..kernel import clock
from ..kernel.fs import CopyError, copy_regular_tree
from ..kernel.ledger import Ledger
from ..task.spec import TaskSpec, base_id
from ..task.suite import SuiteSpec
from .discovery import discover_methods, include_discovery, method_guidance, should_discover_methods
from .ensemble import ensemble_scores
from .evidence import related_runs, same_tasks, version_label, write_evidence
from .methods import MethodError, canonical_source
from .pareto import crossover_pairs, extract_points, operator_schedule_section, render_pareto_section

if TYPE_CHECKING:
    from .methods import MethodRegistry

NAMES = "abcdefghij"
SCREEN_LIMIT = 12  # template variants screen_templates judges in one call
SCREEN_TOTAL = 48  # ... and in one evolver session
SCREEN_TIE = 0.0005  # a task's local change this small counts as neither better nor worse
SCREEN_RESERVE = 180.0  # session seconds a screen leaves for writing and checking candidates after it returns
VARIANT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,40}$")
ARCHIVE_LIMIT = 24  # earlier candidates copied into the evolver's archive/
SIMILAR_EDITS = 0.5  # two candidates sharing this share of their added lines get a warning
HARD_OVERLAP_EDITS = 0.65  # share at or above which twin candidates are rejected to protect Bonferroni power
LAYOUT = frozenset({"harness.toml", "instructions.md", "skills", "template", "memory", "hooks"})  # harness dirs/files
PROMPT_BLOAT_CHARS = 14_000  # combined instructions.md + memory/lessons.md chars triggering anti-bloat warning
MAX_RECOMMENDED_SKILLS = 4  # skill directory count above which selection accuracy tends to degrade
NOTE_KINDS = ("lesson", "finding", "dead_end")
PROPOSAL_LIMIT = 20_000
PROPOSAL_MIN = 80  # characters a written proposal has at least (the template's headings alone have fewer)
REMIND_SHARE = 0.3  # task_info lists what is left to do once this share of the session's time remains
METHOD_RESEARCH_MODES = ("internal", "supplied", "autonomous")
METHOD_RESEARCH_MARKER = "\n<!-- ecogym-method-research -->\n"
METHOD_RECORD_LIMIT = 12
METHOD_DECISIONS = ("direct", "adapt", "skip")
PROMPT = ("请先阅读当前目录下的 EVOLVE.md 和 AGENTS.md，然后评审 evidence/ 中的证据，"
          "在 candidates/ 下完成各个候选 Harness，写好 proposals/，并用 check_candidate 逐个检查通过。")


@dataclass(frozen=True, slots=True)
class EvolverSettings:
    minutes: float = 30.0
    tokens: int = 4_000_000
    model: str = "deepseek-v4-pro"
    reasoning_effort: str = "high"
    candidates: int = 2


def template_digest(template: Path) -> str:
    """Every file of a template directory (path and bytes, in order): what the judge copies and runs."""

    sha = hashlib.sha256(b"ecogym.template/1\n")
    for path in sorted(item for item in template.rglob("*") if item.is_file() and not item.is_symlink()):
        data = path.read_bytes()
        sha.update(f"{path.relative_to(template).as_posix()}\n{len(data)}\n".encode())
        sha.update(data)
    return sha.hexdigest()


def copy_tree(source: Path, target: Path) -> None:
    """Copy a directory the agent wrote, without following links; regular files only."""

    try:
        copy_regular_tree(
            source,
            target,
            max_files=MAX_FILES,
            max_bytes=MAX_BYTES,
            skip_dirs=("__pycache__",),
            skip_file=lambda name: name.startswith(".") or name.endswith(".pyc"),
        )
    except CopyError as error:
        raise HarnessError(str(error)) from None


def _read_text(path: Path, limit: int) -> str:
    if path.is_symlink() or not path.is_file():
        return ""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        return stream.read(limit).decode("utf-8", "replace")


def _method_source(value: str) -> str:
    try:
        return canonical_source(value)
    except MethodError as error:
        raise ToolError(str(error)) from None


def _publish_adapter(root: Path, adapter: Path, variant: str) -> None:
    """Publish the verified source in a new variant, without following workspace links."""

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with contextlib.ExitStack() as stack:
        directory = os.open(root, flags)
        stack.callback(os.close, directory)
        for part in ("work", "variants"):
            directory = os.open(part, flags, dir_fd=directory)
            stack.callback(os.close, directory)
        os.mkdir(variant, dir_fd=directory)
        try:
            os.rename(adapter, variant, dst_dir_fd=directory)
        except OSError:
            with contextlib.suppress(OSError):
                os.rmdir(variant, dir_fd=directory)
            raise


def forbidden_terms(tasks: Sequence[TaskSpec]) -> list[str]:
    """Names of the training tasks: dataset, card, task and episode ids, and their identifier-like parts.

    A part that mixes letters and digits (``site2018`` in ``domain.site2018.crop.target@1``) names a
    dataset as surely as the full id; plain words and bare numbers stay allowed, they are domain vocabulary.
    """

    terms = set()
    for task in tasks:
        names = {task.dataset, base_id(task.id), task.id, *task.episodes}
        terms |= names
        terms |= {part for name in names for part in re.split(r"[._@:/-]", name)
                  if re.search(r"[A-Za-z]", part) and re.search(r"\d", part)}
    return sorted(terms)


def _compared(view: dict[str, Any], *, finished_only: bool = False) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(round, candidate) for every candidate of a folded run that was compared on all training tasks."""

    return [(round_, candidate) for round_ in view["rounds"] if round_["finished"] or not finished_only
            for candidate in round_["candidates"] if candidate.get("decision")
            and not str(candidate["decision"].get("reason", "")).startswith("missing_tasks")]


def archive_versions(view: dict[str, Any], incumbent: Harness,
                     prior: Sequence[dict[str, Any]] = ()) -> dict[str, Harness]:
    """Earlier versions a candidate may start from, keyed by label: every stored candidate this run compared
    (``g2b``, newest first), then those of ``prior`` runs on the same training tasks (``35ad33-g1b``: first the
    ones compared with this run's incumbent, by their gain), then the seed. The incumbent is left out
    (``work/incumbent`` holds it), and so is any version already listed under another label."""

    found: dict[str, Harness] = {}

    def add(label: str, digest: str | None) -> None:
        # a round interrupted and run again repeats its labels: the newer one, seen first, keeps the label
        if (len(found) < ARCHIVE_LIMIT and digest and digest != incumbent.digest and label not in found
                and all(harness.digest != digest for harness in found.values())):
            with contextlib.suppress(HarnessError):  # not in this machine's store: listed, not copied
                found[label] = resolve(digest)

    for round_, candidate in reversed(_compared(view)):
        add(version_label(view["run_id"], round_["generation"], candidate["name"], current=view["run_id"]),
            candidate.get("digest"))
    earlier = [(other, round_, candidate) for other in prior for round_, candidate in _compared(other)]
    earlier.sort(key=lambda item: (item[2].get("parent") != incumbent.digest, -(item[2]["decision"].get("delta") or 0)))
    for other, round_, candidate in earlier:
        add(version_label(other["run_id"], round_["generation"], candidate["name"], current=view["run_id"]),
            candidate.get("digest"))
    if view["seed"]["digest"] != incumbent.digest and len(found) < ARCHIVE_LIMIT:
        with contextlib.suppress(HarnessError):
            found["seed"] = resolve(view["seed"]["digest"])
    return found


def comparison_conditions(config: dict[str, Any]) -> tuple[Any, ...]:
    """What a run's comparisons measured besides the versions and tasks: the episodes' model (None: each harness
    its own), their time and token budget, and the submission selection policy."""

    model = config.get("model")
    if model:
        with contextlib.suppress(ValueError):
            model = providers.canonical(model)
    return (model or None, float(config.get("minutes") or 0.0), int(config.get("tokens") or 0),
            config.get("local_selection") or SINGLE_WINDOW_SELECTION)


def known_versions(view: dict[str, Any], incumbent: Harness, prior: Sequence[dict[str, Any]] = ()) -> dict[str, str]:
    """Behavior digest -> label of every version that will not run again: the seed, the incumbent, every candidate
    compared in a finished round of this run (the loop's ``State.tried``) and of the ``prior`` runs on exactly
    the same training tasks under the same conditions (``comparison_conditions``: model, budget and selection
    policy). A version compared on fewer tasks, or under other conditions, may run once here: the test on more
    tasks is a stronger one, as in staged evaluation (the Darwin Gödel Machine evaluates a promising agent on more
    tasks), a version measured with another model or budget has not been measured with this one (2026-11-18
    review: a candidate compared with 2-minute episodes of one model blocked a 20-minute test with another), and
    once compared here it is known like any other."""

    known = {view["seed"].get("behavior") or "": "起点版本"}
    conditions = comparison_conditions(view.get("config") or {})
    for other in prior:
        if not same_tasks(view, other) or comparison_conditions(other.get("config") or {}) != conditions:
            continue
        for round_, candidate in _compared(other, finished_only=True):
            if candidate.get("behavior"):
                label = version_label(other["run_id"], round_["generation"], candidate["name"], current=view["run_id"])
                known[candidate["behavior"]] = (f"以往运行 {other['run_id']} 第 {round_['generation']} 代的候选 "
                                                f"{candidate['name']}（{label}）")
    for round_, candidate in _compared(view, finished_only=True):
        if candidate.get("behavior"):
            label = version_label(view["run_id"], round_["generation"], candidate["name"], current=view["run_id"])
            known[candidate["behavior"]] = f"第 {round_['generation']} 代的候选 {candidate['name']}（{label}）"
    known.pop("", None)
    known[behavior_digest(incumbent)] = "在任版本"
    return known


def edit_lines(root: Path, base: Path) -> set[str]:
    """Lines a harness adds or changes relative to ``base``, each prefixed with its file; ``harness.toml``
    (names and summary) is left out. Empty when either tree cannot be read as a harness."""

    try:
        before = {path.as_posix() for path in content_files(base)}
        files = [path for path in content_files(root) if path.as_posix() != "harness.toml"]
    except HarnessError:
        return set()
    found = set()
    for relative in files:
        key = relative.as_posix()
        new = (root / relative).read_text(encoding="utf-8", errors="replace").splitlines()
        old = (base / relative).read_text(encoding="utf-8", errors="replace").splitlines() if key in before else []
        if new == old:
            continue
        for line in difflib.unified_diff(old, new, lineterm="", n=0):
            if line.startswith("+") and not line.startswith("+++") and line[1:].strip():
                found.add(f"{key}:{line[1:].strip()}")
    return found


def edit_overlap(first: set[str], second: set[str]) -> float:
    """Share of added or changed lines two candidates have in common (Jaccard); 0 when either has none."""

    return len(first & second) / len(first | second) if first and second else 0.0


def placeholder_proposal(name: str, summary: str, changes: Sequence[Mapping[str, Any]], base: str | None) -> str:
    """The proposal the host records for a candidate whose evolver wrote none: what it can tell without one."""

    files = "\n".join(f"- `{item['path']}`（{item.get('status', '')}，"
                      f"+{item.get('added', 0)}/-{item.get('removed', 0)}）"
                      for item in changes[:20])
    return (f"# 候选 {name}（宿主生成的占位提案：评审没有写提案）\n\n## 起点\n\n{base or '在任版本'}\n\n"
            f"## 改了什么\n\n摘要：{summary or '（没有摘要）'}\n\n{files}\n\n## 依据、预期和风险\n\n评审没有写。\n")


def patch_lines(changes: Sequence[Mapping[str, Any]]) -> set[str]:
    """``edit_lines`` of a recorded candidate, from the patches the ledger keeps of its changes."""

    found = set()
    for change in changes:
        path = str(change.get("path") or "")
        if not path or path == "harness.toml":
            continue
        for line in str(change.get("patch") or "").splitlines():
            if line.startswith("+") and not line.startswith("+++") and line[1:].strip():
                found.add(f"{path}:{line[1:].strip()}")
    return found


def dead_ends(views: Sequence[dict[str, Any]], min_delta: float, *, current: str) -> list[dict[str, Any]]:
    """Candidates of these runs compared on all their training tasks that did not pass and gained less than
    ``min_delta``, with their added lines (``patch_lines``). A new candidate repeating most of one is warned
    (``EvolverTools.dead_end_warnings``): in the 2026-11-30 review of 200 examples, evolvers proposed the same
    directions again across runs (exogenous-column ranking, global profile weights, online bias correction) and
    they failed again."""

    found = []
    for view in views:
        for round_, candidate in _compared(view, finished_only=True):
            decision = candidate["decision"]
            delta = decision.get("delta")
            if decision.get("adopted") or not isinstance(delta, (int, float)) or delta >= min_delta:
                continue
            if lines := patch_lines(candidate.get("changes") or ()):
                found.append({"label": version_label(view["run_id"], round_["generation"], candidate["name"],
                                                     current=current),
                              "delta": float(delta), "reason": str(decision.get("reason") or ""), "lines": lines})
    return found


def _children_counts(view: dict[str, Any], prior: Sequence[dict[str, Any]] = ()) -> dict[str, int]:
    """How many compared candidates branched from each harness digest (base or parent) across runs."""

    counts: dict[str, int] = {}
    for other in (*prior, view):
        for round_ in other.get("rounds") or ():
            for candidate in round_.get("candidates") or ():
                origin = (candidate.get("base") or {}).get("digest") or candidate.get("parent")
                if origin:
                    counts[str(origin)] = counts.get(str(origin), 0) + 1
            for stage in round_.get("relay_stages") or ():
                for candidate in stage.get("candidates") or ():
                    if candidate.get("carried_leader"):
                        continue
                    origin = (candidate.get("base") or {}).get("digest") or candidate.get("parent")
                    if origin:
                        counts[str(origin)] = counts.get(str(origin), 0) + 1
    return counts


def bloat_warnings(staging: Path) -> list[str]:
    """Non-blocking complexity warnings against prompt bloat and excessive skill proliferation."""

    found: list[str] = []
    prompt_chars = len(_read_text(staging / "instructions.md", 200_000)) + len(
        _read_text(staging / "memory" / "lessons.md", 200_000)
    )
    if prompt_chars > PROMPT_BLOAT_CHARS:
        found.append(
            f"上下文可能过度膨胀：instructions.md 与 memory/lessons.md 合计 {prompt_chars:,} 字"
            f"（建议不超过 {PROMPT_BLOAT_CHARS:,} 字）。建议删除过时教训或合并冗余段落，避免淹没关键指令。"
        )
    skills_dir = staging / "skills"
    if skills_dir.is_dir():
        skill_dirs = [p for p in skills_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
        if len(skill_dirs) > MAX_RECOMMENDED_SKILLS:
            found.append(
                f"技能目录过多（{len(skill_dirs)} 个，建议 ≤ {MAX_RECOMMENDED_SKILLS} 个）："
                "过多技能会显著降低智能体选对技能的概率，建议参考 evidence/triage.md 合并或删除零激活技能。"
            )
    return found


def _normalize_ast_constants(source: str) -> str | None:
    """Parse Python source and replace numeric/boolean literal values so scalar-only tweaks compare identical."""

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    class _MaskScalars(ast.NodeTransformer):
        def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
            if (isinstance(node.op, (ast.UAdd, ast.USub)) and isinstance(node.operand, ast.Constant)
                    and isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool)):
                return ast.Constant(value=0)
            return self.generic_visit(node)

        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            if isinstance(node.value, (int, float, bool)):
                return ast.Constant(value=0)
            return node

    masked = _MaskScalars().visit(tree)
    return ast.dump(masked, include_attributes=False)


def is_scalar_only_template_diff(baseline_template: Path, candidate_template: Path) -> bool:
    """Return True when template Python files changed textually ONLY in numeric/boolean literal constants."""

    if not baseline_template.is_dir() or not candidate_template.is_dir():
        return False
    base_py = {p.relative_to(baseline_template).as_posix(): p for p in baseline_template.rglob("*.py")
               if p.is_file() and not p.is_symlink()}
    cand_py = {p.relative_to(candidate_template).as_posix(): p for p in candidate_template.rglob("*.py")
               if p.is_file() and not p.is_symlink()}
    if set(base_py) != set(cand_py):
        return False
    changed_any = False
    for rel, cand_path in cand_py.items():
        old_src = _read_text(base_py[rel], 400_000)
        new_src = _read_text(cand_path, 400_000)
        if old_src == new_src:
            continue
        changed_any = True
        old_ast = _normalize_ast_constants(old_src)
        new_ast = _normalize_ast_constants(new_src)
        if old_ast is None or new_ast is None or old_ast != new_ast:
            return False
    return changed_any


def _trailing_stagnant_rounds(view: Mapping[str, Any]) -> int:
    """Count consecutive trailing finished rounds without an adoption."""

    stagnant = 0
    for round_ in reversed(view.get("rounds") or ()):
        if not round_.get("finished"):
            continue
        if round_.get("generation", 0) == 0:
            break
        if round_.get("outcome") == "adopted" or round_.get("adopted"):
            break
        stagnant += 1
    return stagnant


_FALSE_ZERO_RULE = re.compile(
    r"(没有提交|未提交|不提交).{0,12}(记为\s*0|计为\s*0|得\s*0\s*分|成绩为\s*0)"
    r"|(no submission|unsubmitted).{0,24}(score[sd]?\s*(as\s*)?0|zero)",
    re.IGNORECASE,
)
_SUBMIT_NUDGE = re.compile(
    r"(submit\s*(it\s*)?now|call\s+submit|立刻提交|立即提交|马上提交|尽快提交)",
    re.IGNORECASE,
)


def hook_problems(staging: Path, runtime: Runtime | None) -> list[str]:
    """Static syntax check and counterfactual fixture contract tests for ``hooks/audit_submission.py`` and
    ``hooks/rescue.md``."""

    problems: list[str] = []
    rescue_path = staging / "hooks" / "rescue.md"
    if rescue_path.exists():
        if rescue_path.is_symlink() or not rescue_path.is_file():
            problems.append("hooks/rescue.md 必须是普通文件")
        else:
            rescue_text = _read_text(rescue_path, 32_000)
            if _FALSE_ZERO_RULE.search(rescue_text) and not any(
                cond in rescue_text for cond in ("无起始模板", "没有起始程序", "没有有效起始", "without a starting")
            ):
                problems.append(
                    "hooks/rescue.md 包含与宿主规则矛盾的表述（误称未提交成绩记为 0）："
                    "当存在有效起始模板时，未通过替换条件默认沿用起始模板计分，请修正该条规则。"
                )

    hook_path = staging / "hooks" / "audit_submission.py"
    if not hook_path.exists():
        return problems
    if hook_path.is_symlink() or not hook_path.is_file():
        return [*problems, "hooks/audit_submission.py 必须是普通文件"]
    source = _read_text(hook_path, 64_000)
    try:
        tree = ast.parse(source, filename="hooks/audit_submission.py")
    except SyntaxError as error:
        return [*problems, f"hooks/audit_submission.py 语法错误（第 {error.lineno} 行）：{error.msg}"]
    has_audit = any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "audit"
        for node in tree.body
    ) or any(
        isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "audit" for t in node.targets)
        for node in tree.body
    )
    if not has_audit:
        return [*problems, "hooks/audit_submission.py 必须定义可调用函数 audit(summary, selection, files) -> list[str]"]

    # Counterfactual fixture A: healthy but below replace margin with a valid starting template.
    below_warns, err_a = run_audit_hook(
        hook_path,
        runtime,
        summary={"status": "ok", "score": 0.214, "coverage": 1.0, "cells": {"y@1": {"skill": 0.214}}},
        selection={
            "passed": False, "delta": 0.004, "effective_margin": 0.02,
            "reason": "overall_gain_below_margin", "has_valid_start": True,
            "scored_now": "start", "uq_horizons": {"1": 0.004},
        },
    )
    if err_a and not err_a.startswith("audit hook skipped:") and "sandbox" not in err_a.lower():
        return [*problems, f"hooks/audit_submission.py 沙箱冒烟测试失败：{err_a}"]
    if any(_SUBMIT_NUDGE.search(w) for w in below_warns):
        problems.append(
            "hooks/audit_submission.py 反事实契约校验失败：在未达替换门槛（passed=False, overall_gain_below_margin）"
            "且已有有效起始模板时误发催促提交告警，请先检查 selection.get('passed') 再决定是否提示提交。"
        )
    # Counterfactual fixture B: passing submission with strong positive gain.
    _, err_b = run_audit_hook(
        hook_path,
        runtime,
        summary={"status": "ok", "score": 0.25, "coverage": 1.0, "cells": {"y@1": {"skill": 0.25}}},
        selection={
            "passed": True, "delta": 0.03, "effective_margin": 0.02,
            "reason": "passed", "has_valid_start": True,
            "scored_now": "start", "uq_horizons": {"1": 0.03},
        },
    )
    if err_b and not err_b.startswith("audit hook skipped:") and "sandbox" not in err_b.lower():
        problems.append(f"hooks/audit_submission.py 沙箱冒烟测试失败：{err_b}")
    return problems


def archive_readme(view: dict[str, Any], archived: dict[str, Harness], prior: Sequence[dict[str, Any]] = (),
                   incumbent: str = "") -> str:
    """``work/archive/README.md``: what each archived version is and how it did."""

    ours = len((view.get("suite") or {}).get("train") or [])
    fewer = "、".join(f"`{other['run_id']}`" for other in prior if not same_tasks(view, other))
    lines = ["# 存档：以往比较过的版本", "",
             "每个目录是一个以往版本的完整副本（只读参考）：`g2b` 这样的是本次运行的候选，`35ad33-g1b` 这样带前缀的来自"
             "其他运行（前缀是运行编号的开头），它们的训练任务都在本次之内。新候选可以从其中任何一个出发：调用 "
             "`reset_candidate(name, base)` 把 `candidates/<name>/` 重置为它的副本再修改，也可以把两个版本在不同任务上"
             "有效的部分合到一个候选里。比较对象始终是在任版本。与本次或训练任务相同的运行里比较过的版本内容相同的候选"
             "不会运行。"
             + (f"来自训练任务比本次少的运行（{fewer}）的版本只在那几个任务上比较过，"
                f"可以原样在本次的 {ours} 个训练任务上再比较一次：任务多了，以前分不清的小增益可能分得清。"
                if fewer else "")
             + "下表的增益是相对它当时的在任版本、在当时的训练任务上算的，"
             "“当时的在任”一列标出它是否就是本次的在任版本；"
             "本次运行的细节见 `evidence/archive.md`，其他运行见 `evidence/prior_runs.md`。"
             "标 ★ 的版本在当时的全部训练任务上都好于在任版本，只是平均增益不够大或区间跨 0，没被采纳："
             "这样的改动多半是真的但很小，在它上面再加一处有效的改动，或把两个 ★ 版本的改动合在一起，"
             "最可能通过门槛（先用 `screen_templates` 在本地检验期上看叠加后是否还有效）。"
             "标 ◇ 的版本虽然总分未通过，但在最远预报时距上明显优于当时在任版本且总分未明显退化，"
             "适合抽取其长时距结构与当前版本组合。", "",
             "| 目录 | 摘要 | 当时的结果 | 好于当时在任的任务 | 当时的在任 |", "|---|---|---|---|---|"]
    by_label = {version_label(other["run_id"], round_["generation"], candidate["name"], current=view["run_id"]):
                candidate for other in (*prior, view) for round_, candidate in _compared(other)}
    for label, harness in archived.items():
        candidate = by_label.get(label) or {}
        decision = candidate.get("decision") or {}
        tasks = decision.get("tasks") or []
        everywhere = bool(tasks) and not candidate.get("missing") and all((item.get("delta") or 0) > 0
                                                                          for item in tasks)
        stack = everywhere and candidate.get("status") not in ("adopted", "passed")
        horizons = decision.get("horizons") or {}
        parsed_h = sorted((int(k), float(v)) for k, v in horizons.items() if str(k).isdigit()
                          and isinstance(v, (int, float)))
        long_stone = (not stack and candidate.get("status") not in ("adopted", "passed")
                      and bool(parsed_h) and parsed_h[-1][1] >= 0.005
                      and isinstance(decision.get("delta"), (int, float)) and decision["delta"] > -0.01)
        badge = "★ " if stack else "◇ " if long_stone else ""
        h_note = f"（h={parsed_h[-1][0]} {parsed_h[-1][1]:+.4f}）" if long_stone else ""
        result = ((badge + f"Δ {decision['delta']:+.4f}，{decision.get('reason')}{h_note}"
                  + ("（采纳）" if candidate.get("status") == "adopted" else ""))
                  if isinstance(decision.get("delta"), (int, float)) else "起点版本" if label == "seed" else "–")
        better = f"{sum(1 for item in tasks if (item.get('delta') or 0) > 0)}/{len(tasks)}" if tasks else "–"
        parent = str(candidate.get("parent") or "")
        against = "–" if not parent else "本次的在任版本" if parent == incumbent else f"`{parent[:12]}`"
        summary = " ".join((harness.summary or "").split())[:200].replace("|", "/")
        lines.append(f"| `{label}/`（`{harness.digest[:12]}`） | {summary} | {result} | {better} | {against} |")
    pareto_md = render_pareto_section(
        by_label,
        {label: h.digest for label, h in archived.items()},
        children_counts=_children_counts(view, prior),
    )
    return "\n".join(lines) + "\n" + pareto_md


class EvolverTools:
    def __init__(self, *, root: Path, incumbent: Harness, names: Sequence[str], tag: str, smoke: Bench,
                 runtime: Runtime, limits: Limits, forbidden: Sequence[str], deadline: float,
                 usage: Callable[[], dict[str, Any]], event: Callable[[str, dict[str, Any]], None],
                 generation: int, cancel: threading.Event | None = None, pinned: bool = False,
                 others: Sequence[Bench] = (), archived: dict[str, Harness] | None = None,
                 known: dict[str, str] | None = None, workers: int = 4, method_research: str = "internal",
                 method_registry: MethodRegistry | None = None, stagnant_rounds: int = 0,
                 dead_ends: Sequence[dict[str, Any]] = ()) -> None:
        """``pinned``: the run fixes the episodes' model, so a candidate's ``[agent].model`` is never used.

        A changed template runs on ``smoke``'s local check (it must finish there) and on each of ``others``
        (the other training tasks; problems there are warnings), ``workers`` tasks at a time (``check_workers``).
        ``archived`` are the versions a candidate may be reset to (label -> harness); ``known`` the behavior
        digests the loop would not run again (-> label); ``dead_ends`` the failed candidates a new one is warned
        against repeating (``dead_ends``)."""

        self.root = root
        self.opened = clock.now()
        self.dead_ends = tuple(dead_ends)
        self.workers = check_workers(workers)
        self.cancel = cancel
        self.pinned = pinned
        self._models: dict[str, str] = {}  # model reference -> why it cannot run ("" when it can)
        self.work = root / "work"
        self.incumbent = incumbent
        self.archived = dict(archived or {})
        self.known = dict(known or {})
        self.bases: dict[str, str] = {}  # candidate -> archive label it was last reset to
        # candidate -> its added lines (against the incumbent, against its base) at its latest check
        self._edits: dict[str, tuple[set[str], set[str]]] = {}
        self._scalar_only: dict[str, bool] = {}
        self.stagnant_rounds = max(0, int(stagnant_rounds))
        self.names = tuple(names)
        self.tag = tag
        self.smoke = smoke
        self.others = tuple(others)
        self.runtime = runtime
        self.limits = limits
        self.forbidden = tuple(forbidden)
        self.deadline = deadline
        self.usage = usage
        self.event = event
        self.generation = generation
        self.checks: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._counter = 0
        self._incumbent_smoke: dict[str, dict[str, Any]] | None = None  # the incumbent template's checks, once
        self._incumbent_pre_smoke: dict[str, dict[str, Any]] | None = None  # incumbent on calibration_pre (lazy)
        self._incumbent_lock = threading.Lock()  # held while it is judged
        self._screen_lock = threading.Lock()  # one screen_templates call at a time: each already judges several tasks
        self._screened = 0  # variants screened in this session
        self._judged: dict[str, dict[str, dict[str, Any]]] = {}  # template content digest -> its reports by task
        self._judged_pre: dict[str, dict[str, dict[str, Any]]] = {}  # template digest -> calibration_pre reports
        self._variant_seconds: list[float] = []  # how long each screened variant took (awake time)
        self.method_research = method_research
        self.method_registry = method_registry
        self.method_records: list[dict[str, Any]] = []
        self.method_probes: list[dict[str, Any]] = []
        # set when the session ends: the tools refuse, and template checks still running stop
        self.closing = threading.Event()
        self._judge_cancel: threading.Event | None = self.closing  # the run's cancel once the session is over

    def close(self) -> None:
        """The session has ended: every tool refuses from now on and running template checks stop. The host's own
        final checks (``collect``) run afterwards, stopped only by the run's cancel."""

        self.closing.set()

    def _open(self) -> None:
        if self.closing.is_set():
            raise ToolError("the session has ended")

    def catalog(self) -> list[Tool]:
        tools = [
            Tool("task_info", "剩余时间与 token，以及每个候选最近一次检查的结果。",
                 {"type": "object", "properties": {}}, self.task_info),
            Tool("check_candidate",
                 "按宿主的规则检查一个候选：能否加载、是否超出限制、是否含有训练任务的专有名称、相对在任版本改了哪些文件；"
                 "模板代码有改动时，在每个训练任务的本地检验期上按裁判协议实际运行模板程序（第一个任务上要正常完成，"
                 "其他任务上的问题作为提醒）。模板和这次会话里检查或试过的某个模板完全相同时，直接用那次的结果。"
                 "最终运行哪些候选以宿主在会话结束后的同样检查为准。",
                 {"type": "object", "required": ["name"],
                  "properties": {"name": {"type": "string", "enum": list(self.names)}}},
                 self.check_candidate),
            Tool("screen_templates",
                 "批量试模板：variants/ 下每个目录是一个完整的 template/ 副本（含 predictor.py），"
                 "在每个训练任务的本地检验期上按裁判协议运行，和在任版本的模板比较，"
                 "返回每个变体的平均分、平均增益、更好和更差的任务数与各任务分数，按平均增益排序。"
                 f"每次最多 {SCREEN_LIMIT} 个、每个会话最多 {SCREEN_TOTAL} 个。每个变体在每个训练任务上各运行一次，"
                 f"同时运行 {self.workers} 个：模板每次运行要几秒到二十几秒，一次试 6 个变体可能要几分钟，"
                 "结果里的 seconds 是这次用的时间，按它安排剩下的时间；"
                 "内容和这次会话里试过的模板完全相同的变体不再运行。"
                 "只用本地检验期，不涉及隐藏期。用它在做成候选之前多试几个方向或参数，"
                 "再把选中的变体复制进候选的 template/。",
                 {"type": "object", "required": ["variants"],
                  "properties": {"variants": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                                              "maxItems": SCREEN_LIMIT}}},
                 self.screen_templates),
            Tool("reset_candidate",
                 "把一个候选目录重置为在任版本（base 为 incumbent）或 archive/ 里某个以往版本的完整副本，"
                 "原有改动全部丢弃，然后在它上面修改。比较对象始终是在任版本；"
                 "与以往比较过的版本内容完全相同的候选不会运行。",
                 {"type": "object", "required": ["name", "base"],
                  "properties": {"name": {"type": "string", "enum": list(self.names)},
                                 "base": {"type": "string", "enum": ["incumbent", *self.archived]}}},
                 self.reset_candidate),
            Tool("note", "记下关于怎样改进 Harness 的经验、发现或无效方向，供以后各代参考。",
                 {"type": "object", "required": ["kind", "text"],
                  "properties": {"kind": {"type": "string", "enum": list(NOTE_KINDS)}, "text": {"type": "string"}}},
                 self.note),
            Tool("ask_expert", "给领域专家留言。不会立即回答，请继续工作；回答会出现在以后的证据里。",
                 {"type": "object", "required": ["question"],
                  "properties": {"question": {"type": "string"}, "context": {"type": "string"}}},
                 self.ask_expert),
        ]
        if self.method_research != "internal":
            tools.append(classical_reference_tool((self.smoke, *self.others), check_open=self._open))
            tools.append(Tool("record_method", "记录你考察的公开方法、可核验来源、取舍和本地试验依据。"
                              "direct=原方法，adapt=移植思路，skip=不采用；要归因到候选时填 candidate。",
                              {"type": "object", "required": ["source", "name", "decision", "rationale"],
                               "properties": {
                                   "source": {"type": "string",
                                              "description": "纯 HTTP(S) 链接（不要附加括号或作者说明，如 https://arxiv.org/abs/2205.13504）"},
                                   "name": {"type": "string", "description": "公开方法名称"},
                                   "decision": {"type": "string", "enum": list(METHOD_DECISIONS)},
                                   "rationale": {"type": "string", "description": "取舍依据与本地检验结论"},
                                   "candidate": {"type": "string", "enum": list(self.names)},
                                   "digest": {"type": "string",
                                              "description": "仅当调用了 probe_method 时填其返回的 64 位十六进制哈希；"
                                                             "否则留空不填"},
                               }}, self.record_method))
            if self.method_registry is not None:
                tools.append(Tool("probe_method", "用你找到的公开来源 URL 精确匹配宿主预先审核的方法。"
                                  "匹配多个版本时补填 digest。只在训练任务本地检验期比较；如填 variant，把"
                                  "固定版本的适配器放进 variants/ 的新目录，供你检查或修改。不下载或安装软件。",
                                  {"type": "object", "required": ["source"], "properties": {
                                      "source": {"type": "string"}, "digest": {"type": "string"},
                                      "variant": {"type": "string"}}}, self.probe_method))
        return tools

    def task_info(self) -> dict[str, Any]:
        left = max(0.0, self.deadline - clock.now())
        info = {"minutes_left": round(left / 60, 1), **self.usage(),
                "candidates": {name: {"ok": item["ok"], "problems": item["problems"]} if (item := self.checks.get(name))
                               else "not checked yet" for name in self.names}}
        if left <= REMIND_SHARE * max(0.0, self.deadline - self.opened):
            info["reminders"] = self.reminders()
        return info

    def reminders(self) -> list[str]:
        """What is still to do on each candidate, for ``task_info`` once ``REMIND_SHARE`` of the time is left: a
        candidate the session never checked may fail the host's final check, and one without a proposal leaves
        the next generations only a placeholder (until 0.6.0 it was not run at all)."""

        found = []
        for name in self.names:
            item = self.checks.get(name)
            if item is None:
                found.append(f"候选 {name} 还没有用 check_candidate 检查")
            elif not item["ok"]:
                found.append(f"候选 {name} 的检查没有通过：{(item['problems'] or [''])[0][:200]}")
            if len(_read_text(self.work / "proposals" / f"{name}.md", PROPOSAL_LIMIT).strip()) < PROPOSAL_MIN:
                found.append(f"proposals/{name}.md 还没有写：没写时宿主只能用摘要和改动文件生成占位提案")
        return found or ["每个候选都已检查通过、写了提案；剩下的时间可以复查提案或记笔记（note）"]

    def dead_end_warnings(self, name: str) -> list[str]:
        """Warnings for the failed candidates (``dead_ends``) whose added lines mostly coincide with ``name``'s
        (relative to the version it started from)."""

        mine = self._edits.get(name, (set(), set()))[1]
        found = []
        for item in self.dead_ends:
            share = edit_overlap(mine, item["lines"])
            if share >= SIMILAR_EDITS:
                found.append(f"候选 {name} 新增或改动的行有 {share:.0%} 和 {item['label']} 相同。"
                             f"{item['label']} 比较过、"
                             f"没有采纳（Δ {item['delta']:+.4f}，{item['reason']}），同一个方向多半还是通不过："
                             "换一个方向，或者在提案里写清这次有什么不同。")
        return found[:3]

    def _next(self) -> int:
        with self._lock:
            self._counter += 1
            return self._counter

    def reset_candidate(self, name: str, base: str) -> dict[str, Any]:
        self._open()
        if name not in self.names:
            raise ToolError(f"name must be one of {list(self.names)}")
        if base != "incumbent" and base not in self.archived:
            raise ToolError(f"base must be incumbent or one of {list(self.archived)}")
        source = self.incumbent if base == "incumbent" else self.archived[base]
        target = self.work / "candidates" / name
        with self._lock:  # never two resets of one directory at once
            if target.is_symlink() or target.is_file():
                target.unlink()
            elif target.exists():
                shutil.rmtree(target)
            fork(source, target)
            if base == "incumbent":
                self.bases.pop(name, None)
            else:
                self.bases[name] = base
            self.checks.pop(name, None)
        return {"reset": True, "name": name, "base": base, "digest": source.digest,
                "summary": source.summary,
                "message": f"candidates/{name}/ 现在是 {base} 的副本。在它上面修改；改动和比较都相对在任版本计算，"
                           f"proposals/{name}.md 里写明从哪个版本出发、为什么。"}

    def _edit_sets(self, name: str, root: Path) -> tuple[set[str], set[str]]:
        """A candidate's added lines relative to the incumbent, and relative to the archived version it was reset
        to (the same set when it starts from the incumbent)."""

        against_incumbent = edit_lines(root, self.incumbent.root)
        base = self.bases.get(name)
        return against_incumbent, edit_lines(root, self.archived[base].root) if base else against_incumbent

    def _current_edits(self, name: str) -> tuple[set[str], set[str]]:
        """Another candidate's edit sets as its directory stands now (copied without following links)."""

        folder = self.root / "checks" / f"{name}-peek-{self._next():03d}"
        try:
            copy_tree(self.work / "candidates" / name, folder)
            return self._edit_sets(name, folder)
        except (HarnessError, OSError):
            return set(), set()
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def _overlap_score(self, name: str, other: str,
                       edits: dict[str, tuple[set[str], set[str]]]) -> tuple[float, float | None]:
        """Return (effective_overlap, own_overlap_if_same_base); skips unedited sibling directories."""

        mine = edits.get(name, (set(), set()))
        theirs = edits.get(other, (set(), set()))
        if not mine[1] or not theirs[1]:  # sibling has not been modified from its starting base yet
            return 0.0, None
        base = self.bases.get(name)
        if base and self.bases.get(other) == base:
            own = edit_overlap(mine[1], theirs[1])
            return own, own
        return edit_overlap(mine[0], theirs[0]), None

    def similar(self, name: str, edits: dict[str, tuple[set[str], set[str]]]) -> list[str]:
        """Warnings for the candidates of this round whose edits mostly coincide with ``name``'s."""

        found = []
        for other in self.names:
            if other == name:
                continue
            share, own = self._overlap_score(name, other, edits)
            if share < SIMILAR_EDITS:
                continue
            base = self.bases.get(name)
            if own is not None and base:
                found.append(f"候选 {name} 和 {other} 都从 {base} 出发，在 {base} 之上各自的改动有 {own:.0%} 相同："
                             "两次比较测到的大部分是同一个方向，会分走同一代的检验力"
                             "（区间按候选数做 Bonferroni 调整）。请让其中一个换一个正交方向。")
            else:
                found.append(f"候选 {name} 和 {other} 新增或改动的行有 {share:.0%} 相同：两个候选的方向几乎一样，"
                             "会分走同一代的检验力（区间按候选数做 Bonferroni 调整），比较也说明不了哪个方向有效。"
                             "请让其中一个换一个正交方向，或者只保留一个。")
        return found

    def overlap_problems(self, name: str, edits: dict[str, tuple[set[str], set[str]]]) -> list[str]:
        """Hard rejection problems when twin candidates exceed ``HARD_OVERLAP_EDITS`` (ShinkaEvolve novelty gate)."""

        problems = []
        for other in self.names:
            if other == name:
                continue
            share, own = self._overlap_score(name, other, edits)
            if share >= HARD_OVERLAP_EDITS:
                scope = (f"在共同起点 {self.bases[name]} 之上" if own is not None and name in self.bases
                         else "相对在任版本")
                problems.append(
                    f"候选 {name} 与 {other} {scope}的改动重叠度高达 {share:.0%}（≥ 硬上限 {HARD_OVERLAP_EDITS:.0%}）："
                    "两候选过于同构，白白拆分同一代 Bonferroni 检验力。请将一个候选改为正交方向"
                    "（如参考 evidence/innovations.md 引入新特征、新模型族或改进 Harness 流程）。"
                )
        return problems

    def inspect(self, name: str) -> tuple[dict[str, Any], Path | None]:
        """Check one candidate; the result and the normalized copy (None when it cannot be loaded)."""

        if name not in self.names:
            raise ToolError(f"name must be one of {list(self.names)}")
        folder = self.root / "checks" / f"{name}-{self._next():03d}"
        staging, baseline = folder / "harness", folder / "baseline"
        meta = {"name": f"{self.tag}-g{self.generation}{name}", "parent": self.incumbent.digest, "author": "evolver"}
        try:
            copy_tree(self.work / "candidates" / name, staging)
            ignored = sorted(item.name for item in staging.iterdir() if item.name not in LAYOUT)
            for item in ignored:  # nothing outside the harness layout reaches the inner agent; drop it
                path = staging / item
                shutil.rmtree(path) if path.is_dir() else path.unlink()
            harness = normalize(staging, **meta)
            normalize(fork(self.incumbent, baseline), **meta)  # same meta, so only real edits show in the diff
        except HarnessError as error:
            self._edits.pop(name, None)
            self._scalar_only.pop(name, None)
            return {"name": name, "ok": False, "status": "invalid", "problems": [str(error)]}, None
        problems = term_problems(staging, self.forbidden)
        problems.extend(hook_problems(staging, self.runtime))
        if (not self.pinned and harness.agent.model != self.incumbent.agent.model
                and (problem := self.model_problem(harness.agent.model))):
            problems.append(problem)
        changes = diff(baseline, staging)
        same = self.known.get(behavior_digest(harness)) if changes else None
        if not changes:
            problems.append("与在任版本完全相同")
        elif same is not None:
            problems.append(f"与{same}内容相同（harness.toml 的名称和摘要不算）：比较过的版本不会再运行，"
                            "在它上面做出新的改动")
        self._edits[name] = self._edit_sets(name, staging)
        smoke, warnings = None, bloat_warnings(staging)
        if changes:
            warnings.extend(self.dead_end_warnings(name))
        template_changed = any(item["path"].startswith("template/") for item in changes)
        non_template_changed = any(
            not item["path"].startswith("template/") and item["path"] != "harness.toml" for item in changes
        ) or (not self.pinned and harness.agent.model != self.incumbent.agent.model)
        base_label = self.bases.get(name)
        ref_template = (self.archived[base_label].root / "template") if base_label else (baseline / "template")
        scalar_only = (
            template_changed
            and not non_template_changed
            and is_scalar_only_template_diff(ref_template, staging / "template")
        )
        self._scalar_only[name] = scalar_only
        if scalar_only:
            warnings.append(
                "检测到纯标量常数微调（template/*.py 的 AST 结构未变，仅改动数值字面量）："
                "强基线平台期单靠调权极难跨过终审门槛，建议优先结合 evidence/innovations.md 引入新特征或异构模型。"
            )
            if self.stagnant_rounds >= 1 and len(self.names) >= 2:
                other_scalar = any(
                    other != name and self._scalar_only.get(other)
                    for other in self.names
                )
                if other_scalar:
                    problems.append(
                        f"已连续 {self.stagnant_rounds} 代未采纳，禁止多个候选均仅微调数值常数："
                        "请将本候选改为结构性改动（新增物理/统计特征、引入异构模型族，或优化技能/钩子/流程）。"
                    )
        if template_changed:
            reports = self._judge_template(staging / "template", folder)
            report = reports[self.smoke.task.id]
            smoke = {key: report[key] for key in ("status", "score", "coverage", "fit_seconds", "seconds")}
            smoke["errors"] = report["errors"][:3]
            smoke["stderr_tail"] = report["stderr"][-1200:]
            smoke["cells"] = {cell["cell"]: round(cell["skill"], 4) for cell in report["cells"]}
            if report["status"] != "ok" or report["coverage"] < 0.999:
                problems.append(f"模板程序没有在本地检验期上正常完成：状态 {report['status']}，"
                                f"覆盖率 {report['coverage']:.0%}，错误 {report['errors'][:1]}")
            else:
                reference = self.incumbent_smoke()
                smoke["incumbent_score"] = reference[self.smoke.task.id].get("score")
                smoke["tasks"] = {task: {"status": item["status"], "score": item["score"],
                                         "coverage": item["coverage"], "incumbent_score": reference[task].get("score")}
                                  for task, item in reports.items()}
                warnings.extend(template_warnings(
                    reports, reference, main=self.smoke.task.id,
                    predictor_changed=any(item["path"] == "template/predictor.py" for item in changes),
                    template_dir=staging / "template",
                ))
        base = self.bases.get(name)
        proposal = _read_text(self.work / "proposals" / f"{name}.md", PROPOSAL_LIMIT).strip()
        if len(proposal) < PROPOSAL_MIN and changes:
            # a candidate is judged by its episodes, not its write-up: until 0.6.0 a missing proposal kept a checked
            # candidate from running, and a generation whose evolver wrote none had nothing to compare
            warnings.append(f"proposals/{name}.md 还没有写（写清改动、依据、预期和风险）。会话结束时仍没有，"
                            "宿主用摘要和"
                            "改动文件生成占位提案，以后各代只能读到这些")
            proposal = placeholder_proposal(name, harness.summary, changes, base)
        status = ("unchanged" if not changes else "duplicate" if same is not None else "invalid" if problems
                  else "proposed")
        result = {"name": name, "ok": status == "proposed", "status": status, "digest": harness.digest,
                  "summary": harness.summary, "agent": asdict(harness.agent), "problems": problems,
                  "warnings": warnings, "changes": changes, "smoke": smoke, "proposal": proposal,
                  "scalar_only": scalar_only,
                  "base": {"label": base, "digest": self.archived[base].digest} if base else None,
                  "ignored": [f"{item}（不属于 Harness 的目录结构，已忽略）" for item in ignored]}
        with self._lock:
            self.checks[name] = {key: value for key, value in result.items() if key != "changes"}
        return result, staging

    def _judge_template_stage(
        self,
        template: Path,
        folder: Path,
        *,
        stage: str,
        benches: Sequence[Bench],
        cache: dict[str, dict[str, dict[str, Any]]],
        prefix: str,
    ) -> dict[str, dict[str, Any]]:
        """Judge ``template`` on ``stage`` across ``benches`` in parallel with content-digest caching."""

        if not benches:
            return {}
        key = template_digest(template)
        with self._lock:
            known = cache.get(key)
        if known is not None:
            return copy.deepcopy(known)
        cancel = self._judge_cancel

        def one(index: int) -> dict[str, Any]:
            program = folder / f"{prefix}-{index}"
            shutil.rmtree(program, ignore_errors=True)
            shutil.copytree(template, program)
            report, _ = judge_program(benches[index], program, stage, self.runtime, limits=self.limits, cancel=cancel)
            return report

        workers = min(len(benches), self.workers)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="template-check") as pool:
            reports = list(pool.map(one, range(len(benches))))
        result = {bench.task.id: report for bench, report in zip(benches, reports, strict=True)}
        if all(report["status"] == "ok" for report in reports):
            with self._lock:
                cache[key] = copy.deepcopy(result)
        return result

    def _judge_template(self, template: Path, folder: Path) -> dict[str, dict[str, Any]]:
        """Judge reports of a template on every check task's local check."""

        return self._judge_template_stage(
            template, folder, stage=LOCAL_STAGE, benches=[self.smoke, *self.others],
            cache=self._judged, prefix="program",
        )

    def _judge_template_pre(self, template: Path, folder: Path) -> dict[str, dict[str, Any]]:
        """Judge a template on ``calibration_pre`` for training tasks that support the earlier walk-forward fold."""

        benches = [bench for bench in (self.smoke, *self.others) if calibration_pre_stage(bench) is not None]
        return self._judge_template_stage(
            template, folder, stage=PRE_LOCAL_STAGE, benches=benches,
            cache=self._judged_pre, prefix="pre-program",
        )

    def incumbent_pre_smoke(self) -> dict[str, dict[str, Any]]:
        with self._incumbent_lock:
            if self._incumbent_pre_smoke is None:
                template = self.incumbent.root / "template"
                if not (template / "predictor.py").is_file():
                    self._incumbent_pre_smoke = {}
                else:
                    reports = self._judge_template_pre(template, self.root / "checks" / "incumbent-pre")
                    self._incumbent_pre_smoke = {
                        task: {
                            "status": report["status"],
                            "score": report["score"] if report["status"] == "ok" else None,
                            "horizons": report_horizon_scores(report) if report["status"] == "ok" else {},
                        }
                        for task, report in reports.items()
                    }
            return self._incumbent_pre_smoke

    def incumbent_smoke(self) -> dict[str, dict[str, Any]]:
        """The incumbent's own template on the same local checks, by task (judged once per session; concurrent
        checks wait for it): the reference for a candidate's template scores."""

        with self._incumbent_lock:
            if self._incumbent_smoke is None:
                template = self.incumbent.root / "template"
                if not (template / "predictor.py").is_file():
                    self._incumbent_smoke = {bench.task.id: {"status": "no_template", "score": None}
                                             for bench in (self.smoke, *self.others)}
                else:
                    reports = self._judge_template(template, self.root / "checks" / "incumbent")
                    self._incumbent_smoke = {
                        task: {
                            "status": report["status"],
                            "score": report["score"] if report["status"] == "ok" else None,
                            "horizons": report_horizon_scores(report) if report["status"] == "ok" else {},
                        }
                        for task, report in reports.items()
                    }
            return self._incumbent_smoke

    def model_problem(self, ref: str) -> str:
        """Why a candidate's own model cannot run (route, key, one tiny request; cached per run), or ""."""

        with self._lock:
            known = self._models.get(ref)
        if known is None:
            try:
                providers.check(ref)
                providers.probe(ref)
                known = ""
            except providers.ModelError as error:
                known = f"harness.toml 的 [agent].model = {ref} 不能用：{error}"
            with self._lock:
                self._models[ref] = known
        return known

    def check_candidate(self, name: str) -> dict[str, Any]:
        self._open()
        result, _ = self.inspect(name)
        shown = {key: value for key, value in result.items() if key not in ("changes", "proposal")}
        shown["changes"] = [{key: item[key] for key in ("path", "status", "added", "removed")}
                            for item in result.get("changes", [])]
        if name in self._edits:  # the other candidates as their directories stand now, not at their last check
            edits = {other: self._current_edits(other) for other in self.names if other != name}
            all_edits = {**edits, name: self._edits[name]}
            hard_overlap = self.overlap_problems(name, all_edits)
            if hard_overlap:
                shown["problems"] = [*shown.get("problems", []), *hard_overlap]
                shown["ok"] = False
                if shown.get("status") == "proposed":
                    shown["status"] = "invalid"
            else:
                shown["warnings"] = [*shown.get("warnings", []), *self.similar(name, all_edits)]
        return shown

    def screen_templates(self, variants: Sequence[str]) -> dict[str, Any]:
        """Judge template variants (directories under ``work/variants/``) on every training task's local check and
        compare each with the incumbent's template, best mean gain first.

        A check_candidate costs a candidate slot and an hour of episodes to learn what one template does; the local
        check of a whole template takes seconds, and its mean over the training tasks predicts the hidden-period
        gain well (2026-11-04: correlation +0.86 over nine candidates), its per-task changes poorly (+0.21). So the
        evolver can try many directions or settings here and spend its candidates on the best. Only the local check
        period is used: nothing here tells the hidden period's values. Calls run one at a time.

        A variant is not started when the session would have less than ``SCREEN_RESERVE`` seconds left after it
        (its time taken as the slowest variant so far): on 2026-11-05 a screen started eight minutes before the
        deadline ran past it twice, and both candidates stayed copies of the incumbent."""

        self._open()
        names = [str(item).strip().removeprefix("variants/").strip("/") for item in (variants or [])]
        if not names:
            raise ToolError("variants must name at least one directory under variants/")
        if len(names) > SCREEN_LIMIT:
            raise ToolError(f"at most {SCREEN_LIMIT} variants per call")
        if len(set(names)) != len(names):
            raise ToolError("name each variant once")
        bad = [name for name in names if not VARIANT_NAME.fullmatch(name)]
        if bad:
            raise ToolError(f"{bad[0]}: a variant is the name of a directory under variants/ (letters, digits, . _ -)")
        started = time.monotonic()
        with self._screen_lock:
            if self._screened + len(names) > SCREEN_TOTAL:
                left = SCREEN_TOTAL - self._screened
                raise ToolError(f"this session may screen {SCREEN_TOTAL} variants; {left} left")
            reference = self.incumbent_smoke()
            scores = [item["score"] for item in reference.values() if isinstance(item.get("score"), float)]
            base = float(sum(scores) / len(scores)) if scores else None
            results = []
            for index, name in enumerate(names):
                if self.cancel is not None and self.cancel.is_set():
                    raise Cancelled("the run was cancelled")
                self._open()
                left = self.deadline - clock.now()
                need = max(self._variant_seconds, default=0.0)  # the slowest variant judged so far this session
                if left - need < SCREEN_RESERVE:  # results that come after the session ends help nobody
                    problem = f"会话只剩 {left / 60:.1f} 分钟，来不及试它：先把已有的结果做成候选、检查候选"
                    results += [{"name": skipped, "status": "skipped", "problem": problem} for skipped in names[index:]]
                    break
                began = clock.now()
                results.append(self._screen_one(name, reference))
                if results[-1]["status"] in ("ok", "failed"):  # judged: a missing or broken directory costs nothing
                    self._screened += 1
                    self._variant_seconds.append(clock.now() - began)
            # Lazily verify the top promising variants on calibration_pre (walk-forward check) to flag uq-only overfit.
            promising = sorted(
                (item for item in results if item.get("status") == "ok" and (item.get("gain") or 0.0) > 0.0),
                key=lambda item: -(item.get("gain") or 0.0),
            )[:3]
            if promising and any(calibration_pre_stage(b) is not None for b in (self.smoke, *self.others)):
                need = max(self._variant_seconds, default=0.0)
                if self.deadline - clock.now() - need * 1.5 >= SCREEN_RESERVE:
                    pre_ref = self.incumbent_pre_smoke()
                    for item in promising:
                        if self.cancel is not None and self.cancel.is_set():
                            raise Cancelled("the run was cancelled")
                        if self.deadline - clock.now() - need < SCREEN_RESERVE:
                            break
                        self._attach_pre_screen(item, pre_ref)
        results.sort(
            key=lambda item: (
                item.get("walk_forward_gain") is None and item.get("gain") is None,
                -(item["walk_forward_gain"] if isinstance(item.get("walk_forward_gain"), (int, float))
                  else (item.get("gain") or -1e9)),
            )
        )
        skipped = [item["name"] for item in results if item["status"] == "skipped"]
        without = sorted(task for task, item in reference.items() if not isinstance(item.get("score"), float))
        return {"incumbent_mean": base, "tasks": [bench.task.id for bench in (self.smoke, *self.others)],
                "variants": results, "left": SCREEN_TOTAL - self._screened,
                "seconds": round(time.monotonic() - started, 1),
                **({"incumbent_failed": without} if without else {}),
                "note": "本地检验期比隐藏期短得多：以多个任务的平均增益、双折前滚增益（walk_forward_gain）"
                        "和更好的任务数为准，"
                        "单个任务上的本地差别常常在隐藏期上不成立。选中的变体复制进 candidates/<名字>/template/，"
                        "再用 check_candidate 检查；最终由隐藏期上的比较决定。"
                        + ("在任版本的模板在 incumbent_failed 列出的任务上没有正常完成，增益只在其他任务上算。"
                           if without else "")
                        + (f"会话剩下的时间不够，{'、'.join(skipped)} 没有试（status 为 skipped，不计入次数）："
                           "现在就把最好的结果做成候选，写好提案，用 check_candidate 检查。" if skipped else "")}

    def _attach_pre_screen(self, item: dict[str, Any], pre_ref: dict[str, dict[str, Any]]) -> None:
        if not pre_ref:
            return
        source = self.work / "variants" / item["name"]
        if source.is_symlink() or not source.is_dir():
            return
        folder = self.root / "checks" / f"screen-pre-{self._next():03d}-{item['name']}"
        template = folder / "template"
        try:
            copy_tree(source, template)
            reports = self._judge_template_pre(template, folder)
        except (HarnessError, OSError):
            return
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        pre_deltas: list[float] = []
        for task, report in reports.items():
            ref_score = (pre_ref.get(task) or {}).get("score")
            if report.get("status") == "ok" and report.get("coverage", 0) >= 0.999 and isinstance(ref_score, float):
                pre_deltas.append(float(report["score"]) - ref_score)
        if pre_deltas:
            pre_gain = float(sum(pre_deltas) / len(pre_deltas))
            item["pre_gain"] = round(pre_gain, 4)
            item["pre_worse"] = sum(1 for d in pre_deltas if d < -SCREEN_TIE)
            if isinstance(item.get("gain"), (int, float)):
                item["walk_forward_gain"] = round(0.5 * (float(item["gain"]) + pre_gain), 4)

    def _screen_one(self, name: str, reference: dict[str, dict[str, Any]]) -> dict[str, Any]:
        source = self.work / "variants" / name
        if source.is_symlink() or not source.is_dir():
            return {"name": name, "status": "missing", "problem": f"variants/{name}/ 不存在或不是目录"}
        folder = self.root / "checks" / f"screen-{self._next():03d}-{name}"
        template = folder / "template"
        try:
            try:
                copy_tree(source, template)
            except (HarnessError, OSError) as error:
                return {"name": name, "status": "invalid", "problem": str(error)}
            if not (template / "predictor.py").is_file():
                return {"name": name, "status": "invalid",
                        "problem": "没有 predictor.py：变体应是一个完整的 template/ 目录副本，例如 "
                                   f"cp -r candidates/a/template variants/{name}"}
            reports = self._judge_template(template, folder)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        return self._screen_result(name, reports, reference)

    @staticmethod
    def _screen_result(name: str, reports: dict[str, dict[str, Any]],
                       reference: dict[str, dict[str, Any]]) -> dict[str, Any]:
        tasks, failed = {}, []
        horizon_deltas: dict[int, list[float]] = {}
        for task, report in reports.items():
            ref_task = reference.get(task) or {}
            incumbent = ref_task.get("score")
            ok = report["status"] == "ok" and report["coverage"] >= 0.999
            score = report["score"] if ok else None
            cand_h = report_horizon_scores(report) if ok else {}
            ref_h = ref_task.get("horizons") or (report_horizon_scores(ref_task) if ref_task.get("cells") else {})
            task_h_delta = {}
            for h, c_val in sorted(cand_h.items()):
                if h in ref_h and isinstance(ref_h[h], float):
                    d_val = c_val - ref_h[h]
                    task_h_delta[str(h)] = round(d_val, 4)
                    horizon_deltas.setdefault(h, []).append(d_val)
            entry: dict[str, Any] = {
                "score": score,
                "incumbent": incumbent,
                "delta": score - incumbent if isinstance(score, float) and isinstance(incumbent, float) else None,
            }
            if task_h_delta:
                entry["horizons"] = task_h_delta
            tasks[task] = entry
            if not ok:
                failed.append(f"{task}：状态 {report['status']}，覆盖率 {report['coverage']:.0%}，"
                              f"错误 {report['errors'][:1]}")
        if failed:
            return {"name": name, "status": "failed", "problem": "；".join(failed[:3]), "tasks": tasks}
        values = [item["score"] for item in tasks.values()]
        deltas = [item["delta"] for item in tasks.values() if item["delta"] is not None]
        mean_horizons = {str(h): round(float(sum(vals) / len(vals)), 4) for h, vals in sorted(horizon_deltas.items())}
        out: dict[str, Any] = {
            "name": name,
            "status": "ok",
            "mean": float(sum(values) / len(values)),
            "gain": float(sum(deltas) / len(deltas)) if deltas else None,  # over the tasks the incumbent scored
            "better": sum(1 for delta in deltas if delta > SCREEN_TIE),
            "worse": sum(1 for delta in deltas if delta < -SCREEN_TIE),
            "worst": min(deltas) if deltas else None,
            "tasks": tasks,
        }
        if mean_horizons:
            out["horizons"] = mean_horizons
            out["worst_horizon"] = min(mean_horizons.values())
        return out

    def probe_method(self, source: str, digest: str = "", variant: str = "") -> dict[str, Any]:
        self._open()
        source = _method_source(source)
        if self.method_registry is None or self.method_research == "internal":
            raise ToolError("this session has no registered methods")
        if not isinstance(variant, str) or (variant and not VARIANT_NAME.fullmatch(variant)):
            raise ToolError("variant must be a new directory name under variants/")
        with self._screen_lock:
            self._open()
            if len(self.method_probes) >= METHOD_RECORD_LIMIT:
                raise ToolError(f"at most {METHOD_RECORD_LIMIT} method probes per review")
            found = self.method_registry.find_source(source)
            matched = [item for item in found if not digest or digest == item.digest]
            if len(matched) != 1:
                result = {"source": source, "status": "select_digest" if found else "unregistered",
                          **({"matches": [item.describe() for item in found[:METHOD_RECORD_LIMIT]]} if found else {})}
                self.method_probes.append({"source": source, "status": result["status"]})
                return result
            if self.cancel is not None and self.cancel.is_set():
                raise Cancelled("the run was cancelled")
            if (self._screened >= SCREEN_TOTAL
                    or self.deadline - clock.now() - max(self._variant_seconds, default=0.0) < SCREEN_RESERVE):
                result = {"source": source, "status": "budget_reserved", "method": matched[0].describe()}
                self.method_probes.append(result)
                return result
            with tempfile.TemporaryDirectory(prefix="ecogym-method-", dir=scratch_root()) as scratch:
                folder = Path(scratch)
                template = folder / "template"
                method = self.method_registry.materialize(matched[0].digest, template)
                template_id = template_digest(template)
                started = clock.now()
                reference = self.incumbent_smoke()
                reports = self._judge_template(template, folder)
                self._screened += 1
                self._variant_seconds.append(clock.now() - started)
                result = {"source": source, "status": "evaluated", "method": method.describe(),
                          "template_digest": template_id,
                          "result": self._screen_result(method.id, reports, reference)}
                self.method_probes.append(result)
                if variant:
                    self._open()
                    try:
                        _publish_adapter(self.root, template, variant)
                    except OSError as error:
                        raise ToolError(f"could not stage a fresh variant: {error.strerror}") from None
                    result["variant"] = variant
            return result

    def record_method(self, source: str, name: str, decision: str, rationale: str, candidate: str = "",
                      digest: str = "") -> dict[str, Any]:
        self._open()
        if self.method_research == "internal":
            raise ToolError("this session is not configured for method research")
        if decision not in METHOD_DECISIONS or (candidate and candidate not in self.names):
            raise ToolError("unknown method decision or candidate")
        if not isinstance(name, str) or not name.strip() or not isinstance(rationale, str) or not rationale.strip():
            raise ToolError("name and rationale must be nonempty text")
        ignored_digest = False
        if digest and (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            if self.method_registry is None:
                # Models occasionally confuse "digest" with a Chinese summary string when no probe_method exists.
                digest = ""
                ignored_digest = True
            else:
                raise ToolError("digest 仅用于填写 probe_method 返回的 64 位十六进制哈希；未调用 probe_method 时请留空")
        raw_source = str(source).strip() if isinstance(source, str) else source
        if isinstance(raw_source, str) and re.match(r"^https?://\S+\s+[\(（\[].+[\)）\]]$", raw_source):
            raw_source = raw_source.split(None, 1)[0]
        source = _method_source(raw_source)
        if self.method_research == "supplied" and not (
                self.method_registry and self.method_registry.find_source(source)):
            raise ToolError("supplied mode records sources listed in the method cards")
        item = {"source": source, "name": name.strip()[:160], "decision": decision,
                "rationale": rationale.strip()[:1200], "candidate": candidate, "digest": digest}
        with self._lock:
            self._open()
            if len(self.method_records) >= METHOD_RECORD_LIMIT:
                raise ToolError(f"at most {METHOD_RECORD_LIMIT} method records per review")
            self.method_records.append(item)
        ignored = {"note": "未配置 probe_method，已自动忽略非哈希 digest 参数"} if ignored_digest else {}
        return {"recorded": True, **ignored}

    def note(self, kind: str, text: str) -> dict[str, Any]:
        self._open()
        if kind not in NOTE_KINDS:
            raise ToolError(f"kind must be one of {NOTE_KINDS}")
        self.event("evolver_note", {"generation": self.generation, "kind": kind, "text": str(text)[:4000],
                                    "at_unix": time.time()})
        return {"recorded": True}

    def ask_expert(self, question: str, context: str = "") -> dict[str, Any]:
        self._open()
        self.event("expert_question", {"generation": self.generation, "question": str(question)[:4000],
                                       "context": str(context)[:4000], "at_unix": time.time()})
        return {"recorded": True, "message": "已转给专家；不会立即回答，请继续工作。"}

    def collect(self) -> list[dict[str, Any]]:
        """The host's own final check of every candidate (after the session); valid ones are stored."""

        self.closing.set()  # no tool of the session runs alongside
        self._judge_cancel = self.cancel
        found = []
        for name in self.names:
            if self.cancel is not None and self.cancel.is_set():
                raise Cancelled("the run was cancelled")
            result, staging = self.inspect(name)
            if self.method_records:
                records = [item for item in self.method_records if item["candidate"] == name]
                if records:
                    result["method_research"] = records
            if result["ok"] and staging is not None:
                if records := result.get("method_research"):
                    template_id = template_digest(staging / "template")
                    for item in records:
                        item["exact_probed_template"] = any(
                            probe.get("template_digest") == template_id and probe["source"] == item["source"]
                            and (not item["digest"] or probe["method"]["digest"] == item["digest"])
                            for probe in self.method_probes)
                stored = store(Harness.load(staging))
                result["digest"] = stored.digest
                result["harness"] = stored
            found.append(result)
        edits = {result["name"]: self._edits[result["name"]] for result in found
                 if result["ok"] and result["name"] in self._edits}  # every directory final: the overlap is exact
        accepted_names: list[str] = []
        for result in found:
            name = result["name"]
            if not result["ok"] or name not in edits:
                continue
            prior_edits = {prev: edits[prev] for prev in accepted_names}
            hard_overlap = self.overlap_problems(name, {**prior_edits, name: edits[name]}) if prior_edits else []
            if hard_overlap:
                result["ok"] = False
                result["status"] = "duplicate"
                result["problems"] = [*result.get("problems", []), *hard_overlap]
                result.pop("harness", None)
                continue
            accepted_names.append(name)
        final_edits = {name: edits[name] for name in accepted_names}
        for result in found:
            if result["name"] in final_edits:
                result["warnings"] = [*result.get("warnings", []), *self.similar(result["name"], final_edits)]
        return found


FOLLOW_UP_SHARE = 0.5  # an evolver that ends with more than this share of its time left gets one follow-up session


def evolver_follow_up(*, deadline: float, minutes: float, widest: Sequence[str] | None
                      ) -> Callable[[int, str], str | None]:
    """The prompt of the one follow-up an evolver gets when it ends early: read the two sessions of the widest
    contrast, then keep or revise the candidates.

    Evolvers end early, like the inner agents (2026-11-01: 271 s and 278 s of 15 minutes), and neither of those
    sessions opened a single transcript although both read ``contrasts.md`` and the instructions asked for it.
    The raw sessions are what Meta-Harness found a proposer needs most, so the spare time goes to them."""

    def ask(n: int, reply: str) -> str | None:
        left = deadline - clock.now()
        if n > 1 or not widest or left < FOLLOW_UP_SHARE * minutes * 60:
            return None
        best, worst = widest
        return "\n".join([
            f"这是同一个评审会话的第 2 段。上一段已经结束，但还剩约 {left / 60:.0f} 分钟（共 {minutes:g} 分钟）；"
            "候选目录、提案和检查结果都还在，用 task_info 查看。",
            f"请先对照 `evidence/{best}`（好回合）和 `evidence/{worst}`（差回合）：它们是 `evidence/contrasts.md` 里"
            "差距最大的一组，同一版 Harness、同一个任务。看两个智能体在哪一步做了不同的选择、各自把时间花在哪里、"
            "差回合为什么没有做对。",
            "然后判断候选要不要据此修改：要改就改，并重新用 check_candidate 检查；不需要改就不要改。"
            "最终回复里先写一段你从这两份会话记录里看到的差别，再写各候选的方向、依据和预期。",
            "", "上一段会话的最终回复（节选）：", "", reply.strip()[-1500:] or "（没有）",
        ])

    return ask


TEMPLATE_DROP = 0.02  # a changed template this far below the incumbent's on a task's check gets a warning
TEMPLATE_FLOOR = -0.2  # ... and one this far below the naive baseline gets one whatever the incumbent scored


def template_warnings(reports: dict[str, dict[str, Any]], reference: dict[str, dict[str, Any]], *, main: str,
                      predictor_changed: bool = True, template_dir: Path | None = None) -> list[str]:
    """What a changed template's check runs (judge reports by task, ``main`` first) suggest is wrong, without
    blocking the candidate; ``reference`` holds the incumbent template's status and score by task."""

    found = []
    cells = reports[main].get("cells") or []
    if predictor_changed and cells and all(abs(cell["skill"]) < 1e-9 for cell in cells):
        found.append("模板在每一格的预报都和朴素基线完全相同（本地技能恰好为 0）：在基线上加的修正一格也没有生效。"
                     "如果模板本该建模，检查残差的方向（目标应为 真值 − 基线，预报 = 基线 + 修正）、"
                     "启用门槛和回退条件。")
    if predictor_changed and template_dir is not None and (template_dir / "predictor.py").is_file():
        pred_src = _read_text(template_dir / "predictor.py", 200_000)
        lines = pred_src.splitlines()
        helper_py = [p for p in template_dir.glob("*.py") if p.name != "predictor.py"]
        if len(lines) > 260 and not helper_py:
            found.append(
                f"可编辑性提醒：template/predictor.py 单文件已达 {len(lines)} 行且未拆分辅助模块，"
                "建议按特征/模型/融合拆分文件或标记 `# EVOLVE-BLOCK` 槽位，"
                "降低内循环局部修改时触发 NameError/作用域错误的概率。"
            )
    for task, report in reports.items():
        if report["status"] != "ok" or report["coverage"] < 0.999:
            if task != main:  # on the main task this is a problem, not a warning
                found.append(f"模板在 {task} 的本地检验期上没有正常完成：状态 {report['status']}，"
                             f"覆盖率 {report['coverage']:.0%}，错误 {report['errors'][:1]}。")
            continue
        score, incumbent = report.get("score"), (reference.get(task) or {}).get("score")
        versus = f"（在任版本的模板 {incumbent:+.3f}）" if isinstance(incumbent, float) else ""
        if isinstance(score, float) and isinstance(incumbent, float) and score < incumbent - TEMPLATE_DROP:
            found.append(f"模板在 {task} 上本地 {score:+.3f}，低于在任版本模板的 {incumbent:+.3f}："
                         "这个任务的回合从更差的起点开始。")
        elif isinstance(score, float) and score < TEMPLATE_FLOOR:
            found.append(f"模板在 {task} 上本地 {score:+.3f}{versus}，比朴素基线差很多：这个任务的回合从比朴素基线"
                         "还差的起点开始。常见原因是数值问题，例如近乎常数的列标准化后被放大、外推失控或缺失值处理。")
    return found


def _task_rows(tasks: Sequence[TaskSpec], benches: dict[str, Bench]) -> list[str]:
    rows = []
    for task in tasks:
        bench = benches[task.id]
        references = reference_scores(bench, SCORED_STAGE)
        shown = "、".join(f"{name} {value:+.3f}" for name, value in references.items() if name != "naive")
        start = bench.partitions.intervals[SCORED_STAGE][task.episodes[0]][0]
        rows.append(f"| `{task.id}` | {', '.join(task.target_names)} | {list(task.horizons)} | {bench.frame.step} | "
                    f"{bench.stage(SCORED_STAGE).size}（起于第 {start} 步） | {shown or '–'} |")
    return rows


def _archive_rows(archived: dict[str, Harness]) -> list[str]:
    if not archived:
        return ["还没有比较过的候选，`archive/` 是空的；候选从在任版本出发。", ""]
    return ["`archive/` 里是以往比较过的版本的完整副本（`archive/README.md` 列出每个版本当时的结果）："
            + "、".join(f"`{label}`" for label in archived) + "。"
            "`g2b` 这样的是本次运行的候选，带前缀的来自训练任务都在本次之内的其他运行。"
            "候选不必从在任版本出发：没被采纳、但在多数任务上好于当时在任版本的候选，常常是更好的起点。"
            "`reset_candidate(name, base)` 把 `candidates/<name>/` 重置为在任版本或某个存档版本，再在上面修改；"
            "也可以把两个版本在不同任务上有效的部分合进一个候选。比较对象始终是在任版本。"
            "与在同样的训练任务上比较过的版本内容完全相同的候选不会运行；只在更少的任务上比较过的版本"
            "（`archive/README.md` 写明是哪些）可以原样提交，在本次的全部训练任务上再比较一次。",
            ""]


def _discover_methods(*, root: Path, trajectory: Path, runtime: Runtime, settings: EvolverSettings,
                      tasks: Sequence[TaskSpec], benches: dict[str, Bench], limits: Limits, started: float,
                      cancel: threading.Event | None, observe_search: Callable[[dict[str, Any]], None]):
    """``discovery.discover_methods`` with this module's gateway and agent, which tests replace."""

    return discover_methods(
        root=root, trajectory=trajectory, runtime=runtime, settings=settings, tasks=tasks, benches=benches,
        limits=limits, started=started, cancel=cancel, observe_search=observe_search,
        make_gateway_fn=make_gateway, run_agent_fn=run_agent,
    )


def brief(*, generation: int, suite: SuiteSpec, tasks: Sequence[TaskSpec], benches: dict[str, Bench],
          names: Sequence[str], repeats: int, episode_minutes: float, episode_tokens: int, model: str | None,
          incumbent: Harness, limits: Limits, forbidden: Sequence[str], minutes: float, tokens: int,
          deadline: float, archived: dict[str, Harness] | None = None,
          local_selection: str = DEFAULT_LOCAL_SELECTION, relay_note: str = "",
          starting_label: str | None = None, operator_guide: str = "", fast_track_note: str = "") -> str:
    gates = suite.gates
    confidence = adjusted_confidence(gates.confidence, len(names))
    critical = signed_rank_critical(len(tasks), (1 - confidence) / 2) if gates.test == "signed_rank" else -1
    if len(tasks) < 3:
        interval_text = "任务少于 3 个时区间由分层自助法给出（依次重抽任务、回合和天），只反映任务内的随机差异。"
        rank_rule = ""
    elif critical >= 0:
        interval_text = ("区间是各任务增益的符号秩区间（Wilcoxon 符号秩检验对应的 Hodges–Lehmann 区间）：只看每个任务"
                         "是变好还是变差、变化的大小在各任务里排第几，不看具体差多少。所以一个任务上特别大的增益不会把区间"
                         "拉宽，但几乎每个任务都要变好；平均增益（条件 1）仍按各任务增益的平均算。")
        worse = "在所有任务里最小" if critical == 1 else f"是最小的 {critical} 个之一"
        rank_rule = (f"这时要 {len(tasks)} 个训练任务全部更好" if critical == 0 else
                     f"这时要 {len(tasks)} 个训练任务全部更好，或者变差的任务按变化大小（绝对值从小到大）排的名次加起来"
                     f"不超过 {critical}，例如只有一个任务变差、且它的变化{worse}")
    else:
        interval_text = "区间是各任务增益的 t 区间，回合间和任务间的差异都会让它变宽。"
        rank_rule = ""
    ends = time.strftime("%Y-%m-%d %H:%M", time.localtime(clock.wall(deadline)))
    pinned = (f"本次运行把内循环的模型固定为 `{model}`，修改 `model` 不起作用。" if model
              else f"在任版本用 `{incumbent.agent.model}`；可以改，但更强的模型也更贵、更慢。")
    candidate_list = "、".join(f"`candidates/{name}/`" for name in names)
    start_desc = (
        f"上一阶段胜出版本 `{starting_label}`（在任版本为 `{incumbent.digest[:12]}`）"
        if starting_label
        else f"在任版本 `{incumbent.digest[:12]}`"
    )
    return "\n".join([
        f"# 第 {generation} 代：改进 Harness",
        "",
        *([relay_note.strip(), ""] if relay_note.strip() else []),
        "## 内循环",
        "",
        "每个回合，DSH 智能体按一版 Harness 独立解一个训练任务：读可见数据（隐藏期之前的部分），"
        "可以用 `web_search` 查资料，"
        f"自己写代码、做实验，用 ecogym 工具做本地检验和提交；每个回合限时 {episode_minutes:g} 分钟、"
        f"{episode_tokens:,} 计费 token。宿主在隐藏期（`model_selection`）上逐时刻运行被评分的程序并打分："
        "每格技能 = (RMSE基线 − RMSE) / max(RMSE, RMSE基线)，缺失的预报按 −1 计，总分是逐格加权平均。",
        "",
        selection_rule_text(local_selection) +
        "本地检验期比隐藏期短得多，智能体在本地的小幅提升常常不能在隐藏期上成立。"
        "所以模板的好坏直接决定回合成绩的下限，智能体只在本地明显好过模板时才会改变它。"
        "回合摘要里写明了每个回合评的是哪个程序。",
        "",
        "## 训练任务",
        "",
        "| 任务 | 目标 | 时距（步） | 步长 | 隐藏期计分起点 | 参考成绩（隐藏期，宿主内置方法） |",
        "|---|---|---|---|---|---|",
        *_task_rows(tasks, benches),
        "",
        "## 比较与采纳",
        "",
        f"本代每个通过检查的候选和在任版本在每个训练任务上各跑 {repeats} 个回合，按任务交替排队、预算相同，"
        "看到的专家意见也相同（本代开始时账本里的内容）。候选 − 在任的增益按任务配对，"
        + interval_text + "采纳需要同时满足：",
        "",
        f"1. 各任务平均增益大于 {gates.min_delta}；",
        f"2. 区间下限大于 0（置信度按实际比较的候选数 K 做 Bonferroni 调整，为 1 − {1 - gates.confidence:.2g}/K："
        f"{len(names)} 个候选都通过检查时是 {confidence:.1%}，即单侧 {(1 - confidence) / 2:.2%}"
        + (f"；{rank_rule}" if rank_rule else "") + "）；",
        f"3. 没有任务的损失超过 {gates.task_cap} 且它自己的 {gates.confidence:.0%} 区间整体低于 0"
        "（两个版本在这个任务上都至少有 2 个回合时才判断：只有一个回合时区间不含回合间的随机差异）。",
        *(
            [
                "4. 关键时距平均损失不超过上限："
                + "、".join(f"h={h} ≤ {cap:g}" for h, cap in gates.max_horizon_loss)
                + "。"
            ]
            if gates.max_horizon_loss
            else []
        ),
        "",
        *([fast_track_note.strip(), ""] if fast_track_note.strip() else []),
        "通过的候选中增益最大的一个成为新的在任版本。在任版本在以后的每一代都会重新运行，它的成绩估计会越来越准。"
        "与在任版本或以往比较过的候选内容相同的候选不会运行。"
        "被采纳的版本最后还要在你看不到的留出任务和更晚的封存时期上各验证一次。",
        "",
        "## 你的产出",
        "",
        f"- 候选：{candidate_list}，每个都已是{start_desc}的完整副本，直接修改，"
        "或先用 `reset_candidate` 换成在任版本或某个存档版本；",
        "- 理由：写在工作区根目录的 `proposals/<名字>.md`（已有模板），不要放进候选目录——候选目录里的每个文件都会成为"
        "这个 Harness 的一部分，交给内循环智能体；",
        "- 用 `check_candidate` 检查每个候选。没有通过检查、与在任版本或以往比较过的版本相同的候选不会运行；"
        "两个候选的改动大部分相同时会有提醒。可选 `hooks/audit_submission.py` 会做语法与沙箱冒烟测试。",
        *([operator_guide.strip(), ""] if operator_guide.strip() else [""]),
        "## 批量试模板（`variants/`）",
        "",
        f"每个候选要 {repeats} × {len(tasks)} 个回合、约一小时才知道结果，每代只有 {len(names)} 个；"
        "模板在本地检验期上跑一遍只要几秒。所以先在 `variants/` 里多试：把模板复制成几个目录"
        "（`cp -r candidates/a/template variants/<名字>`），各改一处，调用 `screen_templates`，一次在全部训练任务的"
        f"本地检验期上比较最多 {SCREEN_LIMIT} 个（每个会话最多 {SCREEN_TOTAL} 个），再把最好的复制进候选。"
        "可以用它扫一个参数的几个取值、比较几种结构，或检查两个改动叠在一起是否还有效。"
        "以多个任务的平均增益和更好的任务数为准：单个任务上的本地差别常常在隐藏期上不成立。"
        "`variants/` 不属于任何 Harness，不会交给内循环智能体。",
        "",
        "## 存档（`archive/`）",
        "",
        *_archive_rows(archived or {}),
        "## harness.toml 的 [agent]（DSH 设置）",
        "",
        f"- `model`：`<提供方>/<模型>` 或 DeepSeek 模型 id。{pinned}",
        "- `reasoning_effort`：off、low、high、max",
        "- `web_search`：true 或 false",
        "- `subagent_depth`：0–2，0 表示不用子智能体",
        "- `parallel_tool_calls`：1–16，一步内并行的工具调用数",
        "",
        "## 限制",
        "",
        "- 文件类型 .md .py .toml .txt .json .yaml .yml .csv；最多 300 个文件、4 MB；不能有符号链接。",
        "- 预测程序在裁判的沙箱里运行：只有 Python 标准库和 numpy、pandas、scipy、scikit-learn、statsmodels，不能联网；"
        f"fit ≤ {limits.fit_seconds:.0f} 秒，单次 forecast ≤ {limits.forecast_seconds:.0f} 秒，"
        f"拟合加全部预报 ≤ {limits.total_seconds:.0f} 秒。",
        f"- 不能出现训练任务的专有名称：{'、'.join(f'`{term}`' for term in forbidden)}。",
        "",
        "## 证据（`evidence/`）",
        "",
        "- `triage.md`：零 LLM 自动分诊报告（提交损耗/高分未交、本地→隐藏期过拟合反转、分时距瓶颈、"
        "技能与钩子激活归因 ACT、以及 HDA 成本效率指标 ΔScore/MToken）；建议最先阅读；",
        "- `innovations.md`："
        "内循环踏脚石代码 Diff 池（自动提取未跨过单回合替换门槛但多窗口一致为正的物理特征与模型改动，"
        "含完整代码路径与 diff；平台期请优先浏览并移植到 `variants/` 做跨任务 `screen_templates` 验证）；",
        "- `overview.md`：各版本在各训练任务上的隐藏期成绩、在任版本的逐格技能、各版本几个回合的预报平均后的成绩、"
        "上一代的比较结果，以及在任版本一路被采纳时的增益（采纳记录）；",
        "- `archive.md`：以往所有候选的改动、提案、结果和原因，以及评审员的笔记；",
        "- `lessons.md`：内循环智能体在各回合记下的发现、经验和无效方向；",
        "- `contrasts.md`：同一版本在同一任务上成绩最好和最差的回合、两者评分程序的差别；",
        "- `prior_runs.md`（如果有）：训练任务都在本次之内的以往运行里各候选的结果和评审员的笔记；",
        "- `expert.md`：领域专家的意见（如果有）；",
        "- `episodes/<回合>/summary.md` 和 `submission/`：每个回合的成绩、时间线、笔记、工具使用、错误、"
        "最终回复和被评分的代码；",
        "- `episodes/<回合>/transcript.md`：这个回合智能体的会话记录（推理、工具调用和结果，过长处保留首尾）。"
        "摘要只告诉你结果，会话记录告诉你智能体是怎么做的：时间花在哪里、在哪一步走偏、为什么本地分和隐藏期不一致。"
        "文件较大，先看摘要和 `contrasts.md`，再针对具体问题读或用 grep 查。",
        "",
        "## 预算",
        "",
        f"{minutes:g} 分钟，截止约 {ends}（机器休眠的时间不计，剩余时间以 `task_info` 为准）；"
        f"最多 {tokens:,} 个计费 token。"
        "到截止时间时会话会被终止，以当时的候选目录为准。",
        "",
    ])


def run_evolver(*, run_id: str, generation: int, incumbent: Harness, suite: SuiteSpec, tasks: Sequence[TaskSpec],
                benches: dict[str, Bench], view: dict[str, Any], ledger_path: Path, settings: EvolverSettings,
                repeats: int, episode_minutes: float, episode_tokens: int, model: str | None, limits: Limits,
                expert_text: str = "", cancel: threading.Event | None = None, workers: int = 4,
                method_research: str = "internal", method_registry: MethodRegistry | None = None,
                local_selection: str = DEFAULT_LOCAL_SELECTION, starting: Harness | None = None,
                starting_label: str | None = None, extra_archived: Mapping[str, Harness] | None = None,
                extra_known: Mapping[str, str] | None = None, relay_note: str = "",
                allow_discovery: bool = True, stage_tag: str = "",
                inherited_discovery: Mapping[str, Any] | None = None, fast_track_note: str = "") -> dict[str, Any]:
    """One evolver session. ``inherited_discovery``: the research an earlier relay stage of this generation
    handed over (``fold.round_discovery``); a session that runs no discovery of its own reads it as its handoff,
    with its own web search off as after any discovery, and records it as ``inherited_discovery``.
    ``fast_track_note``: how this generation's template-only candidates would be compared (``EVOLVE.md``)."""

    if method_research not in METHOD_RESEARCH_MODES:
        raise ValueError(f"method_research must be one of {', '.join(METHOD_RESEARCH_MODES)}")
    if method_research == "internal":
        method_registry = None
    elif method_research == "supplied" and (method_registry is None or not method_registry.available()):
        raise ValueError("supplied method research needs at least one host-supplied method")
    runtime = discover_runtime()
    tag = run_id.partition(":")[2] or run_id
    stamp = time.strftime("%Y%m%d%H%M%S")
    name = f"evo-{tag}-g{generation}{stage_tag}-{stamp}"
    root = scratch_root() / name
    work = root / "work"
    trajectory = ecogym_home() / "trajectories" / name
    names = NAMES[: settings.candidates]
    started = clock.now()
    deadline = started + settings.minutes * 60  # awake time: a sleeping machine spends none of it
    gateway = make_gateway(trajectory, tokens=settings.tokens, deadline=deadline,
                           model=settings.model)  # an unusable model fails before anything is created
    search_available = method_research != "supplied" and gateway.has_deepseek
    search_responses = {"attempted": 0, "http_200": 0}
    search_lock = threading.Lock()

    def observe_search(call: dict[str, Any]) -> None:
        if str(call.get("path") or "").startswith("/anthropic/v1/"):
            with search_lock:
                search_responses["attempted"] += 1
                search_responses["http_200"] += call.get("status") == 200

    if method_registry is not None:
        method_registry.check_agent_isolation(root, runtime)
    discovery = discovery_session = None
    inherited = False
    if allow_discovery and should_discover_methods(method_research, generation, view):
        if search_available:
            discovery_root = root.with_name(name + "-discovery")
            if method_registry is not None:
                method_registry.check_agent_isolation(discovery_root, runtime)
            discovery, discovery_session = _discover_methods(
                root=discovery_root, trajectory=trajectory.with_name(discovery_root.name), runtime=runtime,
                settings=settings, tasks=tasks, benches=benches, limits=limits, started=started, cancel=cancel,
                observe_search=observe_search)
            discovery["search_responses"] = dict(search_responses)
            # the research had its own time and tokens: the builder's budget starts now and whole, as in any other
            # generation (its gateway, made before the research only so that an unusable model fails first, has
            # spent nothing yet)
            deadline = gateway.deadline = clock.now() + settings.minutes * 60
        else:
            discovery = {"status": "search_unavailable", "records": []}
    elif inherited_discovery and method_research == "autonomous":
        # the session that found it is on the earlier stage's record (its time, tokens and stalls)
        discovery = {key: value for key, value in inherited_discovery.items()
                     if key not in ("session", "builder_started_at", "handoff_sha256")}
        inherited = True

    for path in (work / "candidates", work / "proposals", work / "variants", root / "harness" / "skills", trajectory):
        path.mkdir(parents=True, exist_ok=True)
    instructions = resources.files("ecogym.evolution").joinpath("evolver.md").read_text("utf-8")
    base, _, research = instructions.partition(METHOD_RESEARCH_MARKER)
    prompt = PROMPT
    if method_research != "internal":
        gateway.on_call = observe_search
        base += "\n" + research
        if discovery is None:
            prompt += " 本代先查看 METHOD_RESEARCH.md，按所列模式调研和记录公开方法，再决定是否采用。"
        else:
            prompt = ("先读 METHOD_RESEARCH.md 中的独立调研交接，判断哪些原理值得借鉴，并保留相应依据。"
                      "公开方法可借鉴、跳过或与内部想法组合，无需复现。 " + prompt)
        guidance = method_guidance(method_research, generation=generation, registry=method_registry,
                                   search=search_available, view=view, discovery=discovery)
        (work / "METHOD_RESEARCH.md").write_text(guidance, encoding="utf-8")
        if discovery is not None:
            discovery["handoff_sha256"] = hashlib.sha256(guidance.encode("utf-8")).hexdigest()
    (work / "AGENTS.md").write_text(base, encoding="utf-8")
    fork(incumbent, work / "incumbent")
    with Ledger(ledger_path) as ledger:
        prior = related_runs(ledger, view)
    archived = archive_versions(view, incumbent, prior)
    if extra_archived:
        for label, version in extra_archived.items():
            if version.digest != incumbent.digest and label not in archived:
                archived[label] = version
    for label, version in archived.items():
        fork(version, work / "archive" / label)
    if archived:
        (work / "archive" / "README.md").write_text(archive_readme(view, archived, prior, incumbent.digest),
                                                    encoding="utf-8")
    seed_harness = starting or incumbent
    seed_base_label = (
        starting_label
        if starting is not None and starting.digest != incumbent.digest and starting_label in archived
        else None
    )
    for candidate in names:
        fork(seed_harness, work / "candidates" / candidate)
        (work / "proposals" / f"{candidate}.md").write_text(
            f"# 候选 {candidate}\n\n## 起点\n\n## 改了什么\n\n## 依据\n\n## 预期\n\n## 风险\n", encoding="utf-8")
    forbidden = forbidden_terms(tasks)
    with Ledger(ledger_path) as ledger:
        evidence = write_evidence(work / "evidence", ledger=ledger, view=view, tasks=[task.id for task in tasks],
                                  names=_names(view, incumbent), expert_text=expert_text,
                                  ensembles=ensemble_scores(view, benches.__getitem__), archived=archived, prior=prior,
                                  incumbent=incumbent)
    if relay_note.strip():
        (work / "evidence" / "relay.md").write_text(relay_note, encoding="utf-8")
    by_label = {version_label(other["run_id"], round_["generation"], cand["name"], current=view["run_id"]): cand
                for other in (*prior, view) for round_, cand in _compared(other)}
    children = _children_counts(view, prior)
    points = extract_points(by_label, {label: h.digest for label, h in archived.items()})
    op_guide = operator_schedule_section(
        names, points=points, children_counts=children, pairs=crossover_pairs(points)
    )
    (work / "EVOLVE.md").write_text(brief(
        generation=generation, suite=suite, tasks=tasks, benches=benches, names=names, repeats=repeats,
        episode_minutes=episode_minutes, episode_tokens=episode_tokens, model=model, incumbent=incumbent,
        limits=limits, forbidden=forbidden, minutes=settings.minutes, tokens=gateway.token_budget, deadline=deadline,
        archived=archived, local_selection=local_selection, relay_note=relay_note, starting_label=seed_base_label,
        operator_guide=op_guide, fast_track_note=fast_track_note,
    ), encoding="utf-8")
    events = Events(ledger_path, run_id, frozenset({"evolver_note", "expert_question"}))
    failed = dead_ends((*prior, view), suite.gates.min_delta if suite is not None else 0.0, current=run_id)
    known = known_versions(view, incumbent, prior)
    if extra_known:
        known.update(extra_known)
    tools = EvolverTools(root=root, incumbent=incumbent, names=names, tag=tag, smoke=benches[tasks[0].id],
                         others=[benches[task.id] for task in tasks[1:]], runtime=runtime, limits=limits,
                         forbidden=forbidden, deadline=deadline, usage=gateway.usage, event=events,
                         generation=generation, cancel=cancel, pinned=model is not None, archived=archived,
                         known=known, workers=workers,
                         method_research=method_research, method_registry=method_registry,
                         stagnant_rounds=_trailing_stagnant_rounds(view), dead_ends=failed)
    if seed_base_label:
        for candidate in names:
            tools.bases[candidate] = seed_base_label
    agent = AgentSpec(model=settings.model, reasoning_effort=settings.reasoning_effort,
                      web_search=method_research != "supplied" and discovery is None,
                      subagent_depth=1, parallel_tool_calls=10)
    follow_up = evolver_follow_up(deadline=deadline, minutes=settings.minutes, widest=evidence.get("widest"))
    session = None
    try:
        if discovery is not None:
            discovery["builder_started_at"] = time.time()
        session = run_agent(root=root, prompt=prompt, agent=agent, tools=tools.catalog(), gateway=gateway,
                            deadline=deadline, trajectory=trajectory, runtime=runtime, cancel=cancel,
                            follow_up=follow_up, on_close=tools.close)
        candidates = tools.collect()
    except Cancelled as error:
        if discovery_session is not None:
            if error.session is not None:
                include_discovery(error.session, discovery_session)
            elif session is not None:
                session.status = "interrupted"
                include_discovery(session, discovery_session)
                error.session = session
        raise
    except AgentCrashed as error:  # the loop reviews once more, then stops the run (``_run_evolver_session``)
        if discovery_session is not None:
            include_discovery(error.session, discovery_session)
        raise
    finally:
        shutil.rmtree(root, ignore_errors=True)
    # the builder's own searches, counted before the discovery session's activity is merged into the round's record
    # (the merged count read as the builder searching while its search was off)
    builder_searches = (session.activity.get("tool_calls") or {}).get("web_search", 0)
    if discovery_session is not None:
        include_discovery(session, discovery_session)
    outcome = {"session": session.to_dict(), "candidates": candidates}
    if method_research != "internal":
        activity = session.activity
        queries = (activity.get("web_queries") or [])[:METHOD_RECORD_LIMIT]
        outcome["method_research"] = {
            "mode": method_research, "search_available": search_available,
            "web_search_calls": builder_searches,
            "discovery_web_search_calls": (discovery_session.activity.get("tool_calls") or {}).get("web_search", 0)
            if discovery_session is not None else 0,
            "web_queries": [query[:300] for query in queries if isinstance(query, str)],
            "search_responses": search_responses, "probes": tools.method_probes, "records": tools.method_records,
        }
        if discovery is not None:
            discovered_sources = {item["source"] for item in discovery["records"]}
            lead_sources = {item["source"] for lead in discovery.get("search_leads", []) for item in lead["sources"]}
            for item in tools.method_records:
                item["discovered_before_build"] = item["source"] in discovered_sources
                item["lead_found_before_build"] = item["source"] in lead_sources
            outcome["method_research"]["inherited_discovery" if inherited else "discovery"] = discovery
    return outcome


def _names(view: dict[str, Any], incumbent: Harness) -> dict[str, str]:
    names = {view["seed"]["digest"]: view["seed"].get("name", "seed"), incumbent.digest: incumbent.name}
    for round_ in view["rounds"]:
        for stage in round_.get("relay_stages") or ():
            for candidate in stage.get("candidates") or ():
                if candidate.get("digest"):
                    names[candidate["digest"]] = str(
                        candidate.get("label") or f"g{round_['generation']}{candidate['name']}"
                    )
        for candidate in round_["candidates"]:
            if candidate.get("digest"):
                names[candidate["digest"]] = f"g{round_['generation']}{candidate['name']}"
    return names


__all__ = ["HARD_OVERLAP_EDITS", "METHOD_RESEARCH_MODES", "NAMES", "EvolverSettings", "EvolverTools",
           "archive_readme", "archive_versions", "bloat_warnings", "brief", "copy_tree", "dead_ends",
           "edit_lines", "edit_overlap", "evolver_follow_up", "forbidden_terms", "hook_problems",
           "is_scalar_only_template_diff", "known_versions", "patch_lines", "placeholder_proposal", "run_evolver"]
