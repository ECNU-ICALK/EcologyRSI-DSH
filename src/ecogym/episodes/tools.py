"""The ecogym tools an agent calls during an episode (served over MCP).

``evaluate_local`` and ``submit`` snapshot ``work/submission`` and run it with
the judge's protocol on the local check (calibration_uq). Snapshots are taken
outside the sandbox, so they refuse symlinks, hard links and special files:
a submission can only contain bytes the agent wrote inside its workspace.

The starting program and each submission receive the same causal local check.
The default policy keeps the highest-scoring complete submission that clears
the replacement margin. Three chronological windows give additional diagnostics
from the same causal predictions. Runs may opt into a window consistency gate
or retain the legacy single-window policy.

``close`` (called when the session ends, before its record is sealed) cancels
local checks still running and makes every tool refuse: a submission judged
after the agent was stopped is never recorded, so the program scored is always
the latest accepted submission the session itself saw.
"""

from __future__ import annotations

import ast
import copy
import functools
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from ..evaluation.harness import Bench, Evaluation
from ..kernel import clock
from ..kernel.canonical import digest as canonical_digest
from ..kernel.fs import CopyError, copy_regular_tree, hash_regular_tree
from .classical import classical_reference_tool
from .judge import JUDGE_PROTOCOL, PRE_LOCAL_STAGE, Limits, calibration_pre_stage, judge_program, judge_steady
from .mcp import Tool, ToolError
from .sandbox import Runtime, SandboxUnavailable, confine_program, scratch_root, thread_limits
from .workspace import LOCAL_STAGE

MAX_FILES = 300
MAX_BYTES = 20_000_000
SKIP = {"__pycache__", ".git", "tmp", ".ipynb_checkpoints"}
NOTE_KINDS = ("finding", "lesson", "dead_end")
REPLACE_MARGIN = 0.02  # baseline local-score gain a submission needs over the starting program to replace it
MIN_REPLACE_MARGIN = 0.008  # floor for adaptive headroom-scaled margin on already-strong templates
STRONG_START_FLOOR = 0.05  # start_score threshold below which full REPLACE_MARGIN applies
HEADROOM_MARGIN_SCALE = 0.048  # margin = clip(0.020 - 0.048 * max(0, start_score - 0.05), 0.008, 0.020)
LADDER_FREE_EVALS = 3  # first N distinct healthy local evaluations incur zero adaptive-query penalty
LADDER_STEP_PENALTY = 0.0025  # extra margin per distinct healthy query beyond LADDER_FREE_EVALS (The Ladder)
LADDER_MAX_PENALTY = 0.015
SINGLE_WINDOW_SELECTION = "single_window/1"
BEST_LOCAL_SELECTION = "best_local/1"
ROLLING_SELECTION = "rolling_blocks/1"
WALK_FORWARD_SELECTION = "walk_forward/1"
DEFAULT_LOCAL_SELECTION = WALK_FORWARD_SELECTION
LOCAL_SELECTION_POLICIES = (
    SINGLE_WINDOW_SELECTION,
    BEST_LOCAL_SELECTION,
    ROLLING_SELECTION,
    WALK_FORWARD_SELECTION,
)
WINDOW_COUNT = 3
MIN_BLOCKS = 2 * WINDOW_COUNT
WINDOW_LOSS_CAP = 0.02
WALK_FORWARD_MEAN_MARGIN = 0.015
WALK_FORWARD_PRE_FLOOR = 0.0
WALK_FORWARD_PRE_NOISE_FLOOR = -0.015  # bounded pre-fold noise tolerance when two-fold gain clears full margin
WALK_FORWARD_HORIZON_CAP = 0.05
WALK_FORWARD_WINDOW_LOSS_CAP = 0.025
SMALL_WINDOW_ORIGINS_REF = 35  # sub-windows below this origin count have elevated sampling SE
WALK_FORWARD_SMALL_WINDOW_LOSS_CAP = 0.045  # cap for 1/sqrt(n) small-window loss scaling
SCORE_TOLERANCE = 1e-12


def effective_replace_margin(start_score: float | None, unique_evals: int = 0) -> float:
    """Headroom-adaptive + Ladder-penalized local replacement margin.

    Relaxes smoothly from ``REPLACE_MARGIN`` (0.020) at naive/weak starts (``start_score <= 0.05``) down to
    ``MIN_REPLACE_MARGIN`` (0.008) across realistic strong-template skill levels (``0.05 -> 0.30``), while keeping
    walk-forward pre-fold/window/horizon guards and Ladder query penalties intact to deter test-on-gate p-hacking.
    """

    if start_score is None or not math.isfinite(start_score):
        base = REPLACE_MARGIN
    else:
        excess = max(0.0, float(start_score) - STRONG_START_FLOOR)
        base = max(MIN_REPLACE_MARGIN, min(REPLACE_MARGIN, REPLACE_MARGIN - HEADROOM_MARGIN_SCALE * excess))
    penalty = min(LADDER_MAX_PENALTY, LADDER_STEP_PENALTY * max(0, int(unique_evals) - LADDER_FREE_EVALS))
    return round(base + penalty, 6)


def selection_rule_text(policy: str) -> str:
    if policy == SINGLE_WINDOW_SELECTION:
        return f"评分用最后一次被接受、且本地总分比起始程序高至少 {REPLACE_MARGIN:g} 的提交，否则用起始程序。"
    if policy == WALK_FORWARD_SELECTION:
        return (
            f"候选须完成本地检验并覆盖所有计分格；相对有效起始程序，近期本地窗口总分须提高至少有效替换门槛"
            f"（常规 {REPLACE_MARGIN:g}，强模板按剩余空间适度放宽至最低 {MIN_REPLACE_MARGIN:g}，"
            f"前 {LADDER_FREE_EVALS} 次不同代码检验免费，超出后每次 +{LADDER_STEP_PENALTY:g} 防刷分惩罚）、"
            f"3 个子窗口均无严重退化（常规 ≥ -{WALK_FORWARD_WINDOW_LOSS_CAP:g}，"
            f"极小样本子窗按 1/√n 自适应放宽至最多 -{WALK_FORWARD_SMALL_WINDOW_LOSS_CAP:g}）、"
            f"在拟合期内部留出的更早因果前滚折上不退化（≥ {WALK_FORWARD_PRE_FLOOR:+.2g}；"
            f"若近期增益 ≥ 2×有效门槛且双折均增 ≥ 有效门槛，容忍前折微噪 ≥ {WALK_FORWARD_PRE_NOISE_FLOOR:+.3g}）、"
            f"两折平均增益达到有效门槛的 75%（常规 {WALK_FORWARD_MEAN_MARGIN:g}）、"
            f"近期折及双折平均任一时距退化均不超过 {WALK_FORWARD_HORIZON_CAP:g}。"
            "满足条件的提交中双折均分最高者用于评分，没有通过则继续用起始程序；"
            "拟合期过短不足以切分前滚折时退回近期窗口最高分规则；起始程序无效时可用通过完整性检验的提交恢复。"
        )
    if policy not in (BEST_LOCAL_SELECTION, ROLLING_SELECTION):
        raise ValueError(f"unknown local selection policy {policy!r}")
    windows = (f"将至少 {MIN_BLOCKS} 个时间块顺序分成 {WINDOW_COUNT} 个窗口，至少两个窗口进步，"
               f"每个窗口的退化不得超过 {WINDOW_LOSS_CAP:g}。" if policy == ROLLING_SELECTION
               else f"本地结果附带 {WINDOW_COUNT} 个窗口的稳定性诊断。")
    return (f"候选须完成本地检验并覆盖所有计分格；相对有效起始程序，本地总分须提高至少 {REPLACE_MARGIN:g}"
            f"（前 {LADDER_FREE_EVALS} 次不同代码检验免费，超出后每次 +{LADDER_STEP_PENALTY:g}）。"
            f"{windows}满足条件的提交中本地总分最高者用于评分，"
            "没有通过的提交则继续用起始程序。起始程序无效时，可用通过完整性检验的提交恢复。")


def _healthy(report: dict[str, Any]) -> bool:
    return (report["status"] == "ok" and report["origins"] > 0 and report["coverage"] == 1
            and math.isfinite(report["score"]))


def _same_local_stage(first: Any, second: Any) -> bool:
    if first is second:
        return first.name == LOCAL_STAGE
    return (
        first.name == LOCAL_STAGE
        and second.name == LOCAL_STAGE
        and np.array_equal(first.time, second.time)
        and np.array_equal(first.blocks, second.blocks)
        and [c.key for c in first.cells] == [c.key for c in second.cells]
    )


def rolling_selection(candidate: Evaluation, start: Evaluation, *, margin: float = REPLACE_MARGIN) -> dict[str, Any]:
    """Paired local-stage selection, with whole calendar blocks shared by the two programs."""

    stage = candidate.stage
    if not _same_local_stage(stage, start.stage):
        raise ValueError("rolling selection requires the same local stage for both programs")
    blocks = np.unique(stage.blocks)
    delta = candidate.score() - start.score()
    result = {"policy": ROLLING_SELECTION, "passed": False, "eligible_blocks": int(blocks.size),
              "delta": delta, "effective_margin": margin, "windows": []}
    if blocks.size < MIN_BLOCKS:
        return {**result, "reason": "insufficient_blocks"}
    windows = result["windows"]
    for window in np.array_split(blocks, WINDOW_COUNT):
        mask = (stage.blocks >= window[0]) & (stage.blocks <= window[-1])
        first, last = stage.time[mask][[0, -1]]
        score, baseline = candidate.score(mask), start.score(mask)
        windows.append({"first_origin": int(first), "last_origin": int(last), "blocks": len(window),
                        "origins": int(mask.sum()), "candidate": score, "start": baseline,
                        "delta": score - baseline})
    gains = [window["delta"] for window in windows]
    if not math.isfinite(delta) or not all(math.isfinite(gain) for gain in gains):
        return {**result, "reason": "nonfinite_score"}
    if delta + SCORE_TOLERANCE < margin:
        return {**result, "reason": "overall_gain_below_margin"}
    if min(gains) < -WINDOW_LOSS_CAP - SCORE_TOLERANCE:
        return {**result, "reason": "window_loss_above_cap"}
    if sum(gain > SCORE_TOLERANCE for gain in gains) <= WINDOW_COUNT // 2:
        return {**result, "reason": "insufficient_window_wins"}
    return {**result, "passed": True, "reason": "passed"}


def horizon_objectives(evaluation: Evaluation) -> dict[int, float]:
    """Weighted mean cell objective per forecast horizon on ``evaluation``."""

    return evaluation.horizon_scores()


def _effective_window_loss_cap(windows: Sequence[Mapping[str, Any]]) -> float:
    """Scale sub-window loss cap by 1/sqrt(n) when sub-windows have very few scored origins."""

    origin_counts = [
        int(w["origins"])
        for w in windows
        if isinstance(w.get("origins"), (int, float)) and not isinstance(w.get("origins"), bool)
    ]
    if not origin_counts:
        return WALK_FORWARD_WINDOW_LOSS_CAP
    min_origins = min(origin_counts)
    if min_origins <= 0 or min_origins >= SMALL_WINDOW_ORIGINS_REF:
        return WALK_FORWARD_WINDOW_LOSS_CAP
    scaled = WALK_FORWARD_WINDOW_LOSS_CAP * math.sqrt(SMALL_WINDOW_ORIGINS_REF / min_origins)
    return round(min(WALK_FORWARD_SMALL_WINDOW_LOSS_CAP, max(WALK_FORWARD_WINDOW_LOSS_CAP, scaled)), 4)


def walk_forward_selection(
    candidate: Evaluation,
    start: Evaluation,
    *,
    candidate_pre: Evaluation | None = None,
    start_pre: Evaluation | None = None,
    pre_available: bool = True,
    pre_invalid: bool = False,
    margin: float | None = None,
) -> dict[str, Any]:
    """Two-fold causal walk-forward selection across ``calibration_pre`` and ``calibration_uq``."""

    eff_margin = REPLACE_MARGIN if margin is None else float(margin)
    eff_mean_margin = round(0.75 * eff_margin, 6)
    diagnostic = rolling_selection(candidate, start, margin=eff_margin)
    uq_delta = diagnostic["delta"]
    cand_h = horizon_objectives(candidate)
    start_h = horizon_objectives(start)
    uq_h_raw = [cand_h[h] - start_h[h] for h in start_h if h in cand_h]
    uq_h_deltas = {str(h): round(cand_h[h] - start_h[h], 4) for h in start_h if h in cand_h}
    min_uq_h = min(uq_h_raw, default=0.0) if all(math.isfinite(v) for v in uq_h_raw) else math.nan
    win_gains = [w["delta"] for w in diagnostic["windows"] if isinstance(w.get("delta"), (int, float))]
    min_win = (
        (min(win_gains) if all(math.isfinite(v) for v in win_gains) else math.nan)
        if len(win_gains) >= WINDOW_COUNT else 0.0
    )
    eff_window_cap = _effective_window_loss_cap(diagnostic["windows"])
    base = {
        **diagnostic,
        "policy": WALK_FORWARD_SELECTION,
        "passed": False,
        "window_passed": diagnostic["passed"],
        "window_reason": diagnostic["reason"],
        "uq_horizons": uq_h_deltas,
        "pre_available": pre_available,
        "effective_margin": eff_margin,
        "effective_mean_margin": eff_mean_margin,
        "effective_window_loss_cap": eff_window_cap,
    }
    if not math.isfinite(uq_delta) or not math.isfinite(min_uq_h) or not math.isfinite(min_win):
        return {**base, "reason": "nonfinite_score"}
    if uq_delta + SCORE_TOLERANCE < eff_margin:
        return {**base, "reason": "overall_gain_below_margin"}
    if len(win_gains) >= WINDOW_COUNT and min_win < -eff_window_cap - SCORE_TOLERANCE:
        return {**base, "reason": "window_loss_above_cap"}
    if min_uq_h < -WALK_FORWARD_HORIZON_CAP - SCORE_TOLERANCE:
        return {**base, "reason": "horizon_loss_above_cap"}
    if not pre_available:
        return {**base, "passed": True, "reason": "passed_single_fold", "walk_forward_score": candidate.score()}
    if pre_invalid or candidate_pre is None or start_pre is None:
        return {**base, "reason": "pre_fold_invalid"}
    pre_score = candidate_pre.score()
    pre_base = start_pre.score()
    pre_delta = pre_score - pre_base
    cand_pre_h = horizon_objectives(candidate_pre)
    start_pre_h = horizon_objectives(start_pre)
    pre_h_raw = [cand_pre_h[h] - start_pre_h[h] for h in start_pre_h if h in cand_pre_h]
    pre_h_deltas = {str(h): round(cand_pre_h[h] - start_pre_h[h], 4) for h in start_pre_h if h in cand_pre_h}
    min_pre_h = min(pre_h_raw, default=0.0) if all(math.isfinite(v) for v in pre_h_raw) else math.nan
    shared_h = [h for h in start_h if h in cand_h and h in start_pre_h and h in cand_pre_h]
    wf_h_raw = {h: 0.5 * ((cand_h[h] - start_h[h]) + (cand_pre_h[h] - start_pre_h[h])) for h in shared_h}
    wf_h_deltas = {str(h): round(val, 4) for h, val in wf_h_raw.items()}
    min_wf_h = (
        min(wf_h_raw.values(), default=0.0) if all(math.isfinite(v) for v in wf_h_raw.values()) else math.nan
    )
    wf_delta = 0.5 * (uq_delta + pre_delta)
    wf_score = 0.5 * (candidate.score() + pre_score)
    enriched = {
        **base,
        "pre_score": round(pre_score, 4),
        "pre_start": round(pre_base, 4),
        "pre_delta": pre_delta,
        "pre_horizons": pre_h_deltas,
        "walk_forward_horizons": wf_h_deltas,
        "walk_forward_delta": wf_delta,
        "walk_forward_score": wf_score,
    }
    if not math.isfinite(pre_delta) or not math.isfinite(min_pre_h) or not math.isfinite(min_wf_h):
        return {**enriched, "reason": "nonfinite_score"}
    pre_noise_tolerated = (
        pre_delta + SCORE_TOLERANCE < WALK_FORWARD_PRE_FLOOR
        and pre_delta + SCORE_TOLERANCE >= WALK_FORWARD_PRE_NOISE_FLOOR
        and wf_delta + SCORE_TOLERANCE >= eff_margin
        and uq_delta + SCORE_TOLERANCE >= 2.0 * eff_margin
    )
    if pre_delta + SCORE_TOLERANCE < WALK_FORWARD_PRE_FLOOR and not pre_noise_tolerated:
        return {**enriched, "reason": "pre_fold_regression"}
    if min_wf_h < -WALK_FORWARD_HORIZON_CAP - SCORE_TOLERANCE:
        return {**enriched, "reason": "horizon_loss_above_cap"}
    if wf_delta + SCORE_TOLERANCE < eff_mean_margin:
        return {**enriched, "reason": "walk_forward_gain_below_margin"}
    return {
        **enriched,
        "passed": True,
        "reason": "passed",
        **({"pre_noise_tolerated": True} if pre_noise_tolerated else {}),
    }


def _skip_submission_file(name: str) -> bool:
    return name.startswith((".", "_ecogym")) or name.endswith(".pyc") or name == "stderr.log"


def snapshot(source: Path, target: Path) -> str:
    """Copy a submission directory without following links; return its content digest."""

    if source.is_symlink() or not source.is_dir():
        raise ToolError(f"{source.name} must be a directory")
    if not (source / "predictor.py").is_file():
        raise ToolError("submission/predictor.py is missing")
    try:
        return copy_regular_tree(
            source,
            target,
            max_files=MAX_FILES,
            max_bytes=MAX_BYTES,
            skip_dirs=SKIP,
            skip_file=_skip_submission_file,
            hash_header=b"ecogym.submission/1\n",
        )
    except CopyError as error:
        raise ToolError(str(error)) from None


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": report["status"],
        "score": round(report["score"], 4),
        "interval": [round(value, 4) for value in report["interval"]],
        "coverage": round(report["coverage"], 3),
        "cells": {cell["cell"]: {"skill": round(cell["skill"], 4), "rmse": round(cell["rmse"], 4),
                                 "baseline_rmse": round(cell["baseline_rmse"], 4), "n": cell["n"]}
                  for cell in report["cells"]},
        "fit_seconds": report["fit_seconds"],
        "seconds": report["seconds"],
        "errors": report["errors"][:3],
        "stderr_tail": report["stderr"][-1500:],
    }


def submission_digest_of(source: Path) -> str | None:
    """Compute the exact ``ecogym.submission/1`` content digest of ``source`` in memory without copying files."""

    if source.is_symlink() or not source.is_dir() or not (source / "predictor.py").is_file():
        return None
    try:
        return hash_regular_tree(
            source,
            max_files=MAX_FILES,
            max_bytes=MAX_BYTES,
            skip_dirs=SKIP,
            skip_file=_skip_submission_file,
            hash_header=b"ecogym.submission/1\n",
        )
    except (CopyError, OSError):
        return None


class StartCache:
    """Thread-safe deterministic cache for starting-template local checks shared across replicates and rounds.

    Keyed by ``(bench.digest, program_digest, limits_digest, JUDGE_PROTOCOL)``. Only healthy ``LOCAL_STAGE``
    judgements (and their optional ``PRE_LOCAL_STAGE`` walk-forward evaluations) are cached; unhealthy runs
    are never cached so retries can recover.
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._key_locks: dict[tuple[str, str, str, str], threading.Lock] = {}
        self._entries: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(bench: Bench, program_digest: str, limits: Limits) -> tuple[str, str, str, str]:
        return (bench.digest, program_digest, canonical_digest(asdict(limits)), JUDGE_PROTOCOL)

    def _lock_for(self, key: tuple[str, str, str, str]) -> threading.Lock:
        with self._guard:
            lock = self._key_locks.get(key)
            if lock is None:
                lock = self._key_locks[key] = threading.Lock()
            return lock

    def get_or_judge(
        self,
        bench: Bench,
        program_digest: str,
        limits: Limits,
        compute: Callable[[], tuple[dict[str, Any], Evaluation]],
    ) -> tuple[dict[str, Any], Evaluation, dict[str, Any]]:
        key = self.key(bench, program_digest, limits)
        with self._lock_for(key):
            cached = self._entries.get(key)
            if cached is not None:
                with self._guard:
                    self.hits += 1
                return cached["report"], cached["evaluation"], cached
            report, evaluation = compute()
            entry: dict[str, Any] = {"report": report, "evaluation": evaluation, "local": _summary(report)}
            with self._guard:
                self.misses += 1
                if _healthy(report):
                    self._entries[key] = entry
            return report, evaluation, entry

    def peek_local(self, bench: Bench, program_digest: str, limits: Limits) -> dict[str, Any] | None:
        key = self.key(bench, program_digest, limits)
        with self._guard:
            cached = self._entries.get(key)
            return dict(cached) if cached is not None else None

    def get_pre(self, bench: Bench, program_digest: str, limits: Limits) -> tuple[bool, Evaluation | None]:
        key = self.key(bench, program_digest, limits)
        with self._guard:
            cached = self._entries.get(key)
            if cached is not None and "pre_evaluation" in cached:
                return True, cached["pre_evaluation"]
        return False, None

    def set_pre(self, bench: Bench, program_digest: str, limits: Limits, evaluation: Evaluation | None) -> None:
        if evaluation is None:
            return
        key = self.key(bench, program_digest, limits)
        with self._guard:
            cached = self._entries.get(key)
            if cached is not None and "pre_evaluation" not in cached:
                cached["pre_evaluation"] = evaluation


def starting_program(bench: Bench, root: Path, runtime: Runtime, limits: Limits, *,
                     programs: Path | None = None, cache: StartCache | None = None) -> dict[str, Any] | None:
    """Snapshot and judge ``submission/`` as the episode begins (``submissions/start``); None without a program."""

    program = (programs or root) / "submissions" / "start" / "program"
    program.mkdir(parents=True)
    try:
        digest = snapshot(root / "work" / "submission", program)
    except ToolError:
        return None
    if cache is not None:
        report, evaluation, entry = cache.get_or_judge(
            bench, digest, limits, lambda: judge_program(bench, program, LOCAL_STAGE, runtime, limits=limits)
        )
        local = copy.deepcopy(entry["local"])
        extra = {"pre_evaluation": entry["pre_evaluation"]} if "pre_evaluation" in entry else {}
    else:
        report, evaluation = judge_program(bench, program, LOCAL_STAGE, runtime, limits=limits)
        local = _summary(report)
        extra = {}
    return {"n": None, "digest": digest, "program": str(program), "start": True, "local": local,
            "report": report, "evaluation": evaluation, "healthy": _healthy(report), **extra}


HOOK_TIMEOUT = 5.0
HOOK_MAX_WARNINGS = 8
HOOK_WARNING_CHARS = 300
RESCUE_MAX_SECONDS = 360.0
RESCUE_SHARE = 0.25
WRAP_UP_MAX_SECONDS = 180.0
WRAP_UP_SHARE = 0.15
_HOOK_RUNNER = (
    "import importlib.util, json, sys\n"
    "payload = json.load(sys.stdin)\n"
    "spec = importlib.util.spec_from_file_location('audit_submission', sys.argv[1])\n"
    "mod = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(mod)\n"
    "fn = getattr(mod, 'audit', None)\n"
    "if not callable(fn):\n"
    "    raise RuntimeError('hooks/audit_submission.py must define audit(summary, selection, files)')\n"
    "out = fn(payload['summary'], payload['selection'], payload['files'])\n"
    "if out is None:\n"
    "    out = []\n"
    "if not isinstance(out, (list, tuple)):\n"
    "    raise TypeError('audit() must return a list of warning strings')\n"
    "print(json.dumps([str(x)[:300] for x in out[:8] if str(x).strip()], ensure_ascii=False))\n"
)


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
        try:
            old_src = base_py[rel].read_text(encoding="utf-8", errors="replace")[:400_000]
            new_src = cand_path.read_text(encoding="utf-8", errors="replace")[:400_000]
        except OSError:
            return False
        if old_src == new_src:
            continue
        changed_any = True
        old_ast = _normalize_ast_constants(old_src)
        new_ast = _normalize_ast_constants(new_src)
        if old_ast is None or new_ast is None or old_ast != new_ast:
            return False
    return changed_any


_FALSE_ZERO_RULE = re.compile(
    r"(没有提交|未提交|不提交).{0,12}(记为\s*0|计为\s*0|得\s*0\s*分|成绩为\s*0)"
    r"|(no submission|unsubmitted).{0,24}(score[sd]?\s*(as\s*)?0|zero)",
    re.IGNORECASE,
)
_LAST_SUBMIT_RULE = re.compile(
    r"(只有.{0,12})?(最后一次|最终一次)(已接受|被接受|有效)?的?提交.{0,14}(才会被|会被|用于|作为)?(评分|计分|为准)"
    r"|only\s+the\s+last\s+accepted\s+submission.{0,24}(score[sd]?|count[sd]?)",
    re.IGNORECASE,
)
_BASELINE_EVAL_SUBMIT = re.compile(
    r"(任何建模之前|开始建模前|先让朴素基线|先调用\s*`?evaluate_local`?).{0,40}"
    r"(?:evaluate_local.{0,30})?(?:并|再|然后)\s*`?submit`?\s*(?:一次)?",
    re.IGNORECASE,
)
_CELL_ZERO_RULE = re.compile(
    r"(?:逐格置零|按格置零|把该格(?:修正|残差)?置零|单格(?:修正|残差)?置零"
    r"|将负格(?:修正|残差)?置零|改为纯基线[（(]最稳[）)]"
    r"|对该格(?:修正|残差)?乘\s*0\.[0-9]+.{0,12}(?:或)?置零"
    r"|任一窗口(?:明显)?转负.{0,24}(?:置零|乘\s*0\.[0-9]+))",
    re.IGNORECASE,
)
_LEGACY_FIXED_MARGIN_RULE = re.compile(
    r"只有本地(?:总分)?比(?:起始)?(?:模板|程序)高\s*(?:≥|>=|至少)?\s*0\.02\s*(?:才会被|才|方能)?(?:评分|计分|替换)",
    re.IGNORECASE,
)
_WALK_FORWARD_HINTS = ("前滚", "双折", "walk_forward", "有效替换门槛", "自适应门槛", "剩余空间")
_NEGATED_HINT = (
    "不再", "不是", "并非", "切勿", "不要", "禁止", "避免", "慎用", "切忌", "反模式", "误称", "旧规则", "过时",
)
_NO_START_GUARD = (
    "无起始模板", "没有起始程序", "没有有效起始", "起始程序缺失", "起始程序无效", "无有效起始", "without a starting",
)


_TAIL_MODE_KWARGS = frozenset({
    "last_only", "tail_only", "single", "only_last", "last_row", "tail", "tail_len", "max_rows", "window",
})


def _ast_calls(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            if isinstance(child.func, ast.Attribute):
                names.add(child.func.attr)
            elif isinstance(child.func, ast.Name):
                names.add(child.func.id)
    return names


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return ""


def _is_tail_bound_expr(expr: ast.AST | None) -> bool:
    """True for slice lower-bound expressions that bound a tail window (e.g. ``-w``, ``n - w``, ``max(0, n - w)``),
    excluding single-element ``-1`` indexing and forward offsets like ``0``, ``1``, or ``k + 1``."""

    if expr is None:
        return False
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Sub):
        return True
    if (
        isinstance(expr, ast.UnaryOp)
        and isinstance(expr.op, ast.USub)
        and not (isinstance(expr.operand, ast.Constant) and expr.operand.value == 1)
    ):
        return True
    if isinstance(expr, ast.Call) and _call_name(expr) == "max":
        return any(_is_tail_bound_expr(arg) for arg in expr.args)
    return False


def _fn_has_tail_slice(fn: ast.FunctionDef) -> bool:
    """True when ``fn`` slices history/arrays down to a bounded tail window (e.g. ``slice(n - w, n)``, ``.tail(...)``,
    or negative/subtraction slice lower bound rather than just indexing ``[-1:]`` or ``[i + 1:]``)."""

    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            cname = _call_name(node)
            if cname == "tail":
                return True
            if cname == "slice" and node.args and _is_tail_bound_expr(node.args[0]):
                return True
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Slice)
            and _is_tail_bound_expr(node.slice.lower)
        ):
            return True
    return False


def _entry_slices_history_tail(entry_fn: ast.FunctionDef) -> bool:
    """True when ``entry_fn`` itself slices its history input to a bounded tail window (e.g. ``hist.iloc[-200:]``
    or ``hist.tail(200)``), ignoring single-row lookups such as ``hist['y'].iloc[-1]``."""

    for node in ast.walk(entry_fn):
        if isinstance(node, ast.Call) and _call_name(node) == "tail":
            return True
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Slice)
            and _is_tail_bound_expr(node.slice.lower)
        ):
            return True
    return False


def _call_is_tail_bounded(
    call: ast.Call, entry_fn: ast.FunctionDef, builder_fns: Sequence[ast.FunctionDef]
) -> bool:
    if _entry_slices_history_tail(entry_fn):
        return True
    for arg in call.args:
        if isinstance(arg, ast.Call) and _call_name(arg) == "tail":
            return True
        if isinstance(arg, ast.Subscript) and isinstance(arg.slice, ast.Slice) and _is_tail_bound_expr(arg.slice.lower):
            return True
    for kw in call.keywords:
        if kw.arg not in _TAIL_MODE_KWARGS:
            continue
        if isinstance(kw.value, ast.Constant) and not kw.value.value:
            continue
        if any(_fn_has_tail_slice(fn) for fn in builder_fns):
            return True
    # Also support positional tail-mode args (e.g. ``self._build(hist, True)`` for ``_build(self, hist, last_only)``).
    for fn in builder_fns:
        if not _fn_has_tail_slice(fn):
            continue
        params = [a.arg for a in fn.args.args]
        if params and params[0] in ("self", "cls"):
            params = params[1:]
        for pos_idx, arg in enumerate(call.args):
            if pos_idx >= len(params) or params[pos_idx] not in _TAIL_MODE_KWARGS:
                continue
            if isinstance(arg, ast.Constant) and not arg.value:
                continue
            return True
    return False


def _is_targets_iter(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "targets"
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    )


def _if_excludes_var(node: ast.If, target_var: str) -> bool:
    """Whether an ``if`` statement skips or filters against ``target_var`` (``u != t`` or ``if u == t: continue``)."""

    if not isinstance(node.test, ast.Compare) or len(node.test.ops) != 1 or len(node.test.comparators) != 1:
        return False
    left, op, right = node.test.left, node.test.ops[0], node.test.comparators[0]
    if isinstance(left, ast.Name) and left.id == target_var:
        other = right
    elif isinstance(right, ast.Name) and right.id == target_var:
        other = left
    else:
        return False
    if isinstance(other, ast.Constant) or (isinstance(other, ast.Name) and other.id == target_var):
        return False
    if isinstance(op, ast.NotEq):
        return True
    return isinstance(op, ast.Eq) and any(isinstance(stmt, ast.Continue) for stmt in node.body)


def _tree_uses_cross_target(tree: ast.AST, *, skip_funcs: Sequence[str] = ()) -> bool:
    """Detect AST patterns pairing distinct targets from ``self.targets``."""

    skipped = set(skip_funcs)
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.name in skipped:
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.For) and _is_targets_iter(node.iter):
                loop_var = node.target.id if isinstance(node.target, ast.Name) else None
                for inner in ast.walk(node):
                    if inner is node:
                        continue
                    if isinstance(inner, ast.For) and _is_targets_iter(inner.iter):
                        return True
                    if isinstance(inner, ast.comprehension) and _is_targets_iter(inner.iter):
                        return True
                    if loop_var is not None and isinstance(inner, ast.If) and _if_excludes_var(inner, loop_var):
                        return True
            elif isinstance(node, ast.comprehension) and _is_targets_iter(node.iter):
                # e.g. [c for c in self.targets if c != target]
                comp_var = node.target.id if isinstance(node.target, ast.Name) else None
                for cond in node.ifs:
                    if (
                        isinstance(cond, ast.Compare)
                        and len(cond.ops) == 1
                        and len(cond.comparators) == 1
                        and isinstance(cond.ops[0], ast.NotEq)
                        and not isinstance(cond.left, ast.Constant)
                        and not isinstance(cond.comparators[0], ast.Constant)
                    ) and (
                        comp_var is None
                        or (isinstance(cond.left, ast.Name) and cond.left.id == comp_var)
                        or (isinstance(cond.comparators[0], ast.Name) and cond.comparators[0].id == comp_var)
                    ):
                        return True
    return False


@functools.lru_cache(maxsize=1)
def _stock_ecotk_digests() -> dict[str, str]:
    """SHA-256 digests of built-in seed ``template/ecotk/**/*.py`` files (relative to ``template/``)."""

    digests: dict[str, str] = {}
    try:
        with resources.as_file(resources.files("ecogym.harness").joinpath("seed/template/ecotk")) as ecotk_dir:
            if not ecotk_dir.is_dir():
                return digests
            for path in sorted(ecotk_dir.rglob("*.py")):
                if path.is_file() and not path.is_symlink():
                    rel = Path("ecotk", path.relative_to(ecotk_dir)).as_posix()
                    digests[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    except (OSError, ModuleNotFoundError):
        pass
    return digests


def template_structure_warnings(template_dir: Path, *, target_count: int = 0) -> list[str]:
    """Static structural diagnostics for template bottlenecks: O(T^2) per-origin rebuilds, over-shrunk residuals,
    and missing cross-target couplings on multi-target tasks."""

    if not template_dir.is_dir():
        return []
    stock_ecotk = _stock_ecotk_digests()
    py_files: list[Path] = []
    for path in sorted(template_dir.rglob("*.py")):
        if not path.is_file() or path.is_symlink():
            continue
        rel_path = path.relative_to(template_dir)
        if any(part in SKIP for part in rel_path.parts):
            continue
        stock_digest = stock_ecotk.get(rel_path.as_posix())
        if stock_digest is not None:
            try:
                if hashlib.sha256(path.read_bytes()).hexdigest() == stock_digest:
                    continue
            except OSError:
                continue
        py_files.append(path)
    if not py_files:
        return []

    warnings: list[str] = []
    shrink_low = False
    has_multilayer_blend = False
    skips_all_targets = 0
    uses_other_targets = False

    for path in py_files:
        rel = path.relative_to(template_dir).as_posix()
        try:
            src = path.read_text(encoding="utf-8", errors="replace")[:300_000]
            tree = ast.parse(src, filename=rel)
        except (OSError, SyntaxError):
            continue

        # 1) Detect O(T^2) per-origin full-history matrix rebuild inside forecast / _one
        funcs_by_name: dict[str, list[ast.FunctionDef]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                funcs_by_name.setdefault(node.name, []).append(node)
        matrix_builders = {
            fname for fname, fnodes in funcs_by_name.items()
            if fname in ("_build", "build_features")
            or any("column_stack" in _ast_calls(fn) and "iloc" not in _ast_calls(fn) for fn in fnodes)
        }
        flagged_o_t2 = False
        for entry_name in ("forecast", "_one"):
            if flagged_o_t2 or not matrix_builders:
                break
            for entry_fn in funcs_by_name.get(entry_name, ()):
                src_seg = ast.get_source_segment(src, entry_fn) or ""
                # Check top-level statements of forecast/_one (outside conditional refit blocks) calling _build(hist)
                unbounded_hits: set[str] = set()
                for stmt in entry_fn.body:
                    if isinstance(stmt, ast.If):
                        continue
                    for child in ast.walk(stmt):
                        if isinstance(child, ast.Call):
                            cname = _call_name(child)
                            if cname in matrix_builders and not _call_is_tail_bounded(
                                child, entry_fn, funcs_by_name.get(cname, ())
                            ):
                                unbounded_hits.add(cname)
                if unbounded_hits and ("[-1:]" in src_seg or "[-1]" in src_seg):
                    warnings.append(
                        f"性能瓶颈告警：`template/{rel}` 的 `{entry_name}()` 在每个预测起点无条件调用 "
                        f"`{sorted(unbounded_hits)[0]}()` 对全量历史重算完整特征矩阵后再取 `[-1:]`（整体复杂度 O(T²)，"
                        "使隐藏期慢 15–30 倍并严重挤压 `screen_templates` 试错次数）；"
                        "建议单步推理仅截取最大滞后所需的尾部窗口（如 `hist.iloc[-(max_lag + 8):]`）"
                        "或编写 O(1) 单行特征提取。"
                    )
                    flagged_o_t2 = True
                    break

        # 1b) Detect unconditional full-history .sort_index() inside forecast/_one (O(T^2 log T) copy per origin)
        flagged_sort = False
        for entry_name in ("forecast", "_one"):
            if flagged_sort:
                break
            for entry_fn in funcs_by_name.get(entry_name, ()):
                src_seg = ast.get_source_segment(src, entry_fn) or ""
                if "is_monotonic_increasing" in src_seg:
                    continue
                for stmt in entry_fn.body:
                    if isinstance(stmt, ast.If):
                        continue
                    has_sort = any(
                        isinstance(child, ast.Call) and _call_name(child) == "sort_index"
                        for child in ast.walk(stmt)
                    )
                    if has_sort:
                        warnings.append(
                            f"性能瓶颈告警：`template/{rel}` 的 `{entry_name}()` "
                            "在每个预测起点无条件调用 `.sort_index()` 对全量历史 DataFrame 排序并复制"
                            "（整体复杂度 O(T² log T)，在长隐藏期高并发下易拖慢 2–5 倍甚至超时）；"
                            "裁判传入的 `history` 已按时间递增，若需防御请改为 "
                            "`if not history.index.is_monotonic_increasing:` 条件判断，"
                            "且单步取值优先直接访问 `history.iloc[-1]` / `history.tail(...)`。"
                        )
                        flagged_sort = True
                        break
                if flagged_sort:
                    break

        # 2) Detect extreme nested residual shrinkage (e.g. PROFILE_SHRINK <= 0.25 + DIRECT_W / W_DIRECT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets = node.targets
                value = node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets = [node.target]
                value = node.value
            else:
                continue
            for tgt in targets:
                tname = tgt.id if isinstance(tgt, ast.Name) else ""
                if tname == "PROFILE_SHRINK" and isinstance(value, ast.Constant):
                    val = value.value
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and 0.0 < float(val) <= 0.25:
                        shrink_low = True
                if tname in ("DIRECT_W", "W_DIRECT"):
                    has_multilayer_blend = True

        # 3) Check whether multi-target predictors systematically exclude cross-target history
        if ("in self.targets" in src or "not in self.targets" in src) and "_pick_exog" in src:
            skips_all_targets += 1
        low = src.lower()
        if (
            any(
                tok in low
                for tok in ("cross_target", "other_target", "multi_target", "coupled_target",
                            "vpd", "vapor_pressure", "dewpoint")
            )
            or _tree_uses_cross_target(tree)
        ):
            uses_other_targets = True

    if shrink_low and has_multilayer_blend:
        warnings.append(
            "结构衰减提醒：模板同时存在多层混合（`W_DIRECT`/`DIRECT_W`）与极低的 `PROFILE_SHRINK`（≤ 0.25），"
            "导致 h>1 残差模型的输出实际有效权重不足 6%～10%，新增特征信号会被压制 90% 以上；"
            "建议对新增特征使用独立成员或基于拟合期因果验证折自适应估计融合权重。"
        )
    if target_count >= 2 and skips_all_targets > 0 and not uses_other_targets:
        warnings.append(
            f"跨目标耦合盲区提醒：当前任务含 {target_count} 个目标变量，但模板外生特征筛选排除了其余目标列"
            "（`self.targets`）且未构造跨目标因果特征，"
            "建议在中长时距引入其他目标变量的因果滞后、近期变化率或目标间耦合关系特征。"
        )
    return warnings


def instruction_warnings(staging: Path, *, local_selection: str = DEFAULT_LOCAL_SELECTION) -> list[str]:
    """Non-blocking warnings when harness prose/skills/lessons contradict active host rules or push harmful idioms."""

    targets: list[tuple[str, Path]] = [
        ("instructions.md", staging / "instructions.md"),
        ("memory/lessons.md", staging / "memory" / "lessons.md"),
    ]
    skills_dir = staging / "skills"
    if skills_dir.is_dir():
        for skill_md in sorted(skills_dir.glob("*/SKILL.md")):
            if skill_md.is_file() and not skill_md.is_symlink():
                targets.append((skill_md.relative_to(staging).as_posix(), skill_md))

    warnings: list[str] = []
    for rel, path in targets:
        if not path.is_file() or path.is_symlink():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")[:200_000]
        except OSError:
            continue
        lines = text.splitlines()
        if local_selection != SINGLE_WINDOW_SELECTION and any(
            _LAST_SUBMIT_RULE.search(line) and not any(g in line for g in _NEGATED_HINT)
            for line in lines
        ):
            warnings.append(
                f"{rel} 含过时评分规则（误称“最后一次已接受提交才评分”）：当前运行使用 `{local_selection}`，"
                "过门槛后自动取最优候选、未过门槛则沿用起始模板，请删除或更新该条说明以免误导智能体。"
            )
        if (
            local_selection == WALK_FORWARD_SELECTION
            and not any(h in text for h in _WALK_FORWARD_HINTS)
            and any(_LEGACY_FIXED_MARGIN_RULE.search(line) and not any(g in line for g in _NEGATED_HINT)
                    for line in lines)
        ):
            warnings.append(
                f"{rel} 仍写有旧版固定单窗 +0.02 门槛说明而未说明 `{local_selection}` 双折前滚与自适应门槛规则："
                "建议同步当前规则（若从早期跨运行存档迁移模板，"
                "请用 reset_candidate(..., scope=\"template\") 保留当前指令层）。"
            )
        if any(
            _BASELINE_EVAL_SUBMIT.search(line)
            and not any(g in line for g in (*_NEGATED_HINT, *_NO_START_GUARD, "scored_now"))
            for line in lines
        ):
            warnings.append(
                f"{rel} 要求建模前先对基线调用 evaluate_local 并 submit：宿主已预置起始模板基准"
                "（data/start_eval.json 与 data/profile.md），无条件空跑会与 TASK.md 冲突并浪费步骤。"
            )
        if any(
            _CELL_ZERO_RULE.search(line)
            and not any(g in line for g in (*_NEGATED_HINT, "风险", "负收益", "过拟合", "退化", "陷阱", "有害"))
            for line in lines
        ):
            warnings.append(
                f"{rel} 建议“逐格置零/单格残差置零”：单窗本地负格在更长隐藏期往往有显著正技能，"
                "历史回合中逐格置零曾导致严重隐藏期负收益，请删除该条经验或改为跨窗稳健收缩。"
            )
        if any(
            _FALSE_ZERO_RULE.search(line)
            and not any(g in line for g in (*_NEGATED_HINT, *_NO_START_GUARD))
            for line in lines
        ):
            warnings.append(
                f"{rel} 误称“未提交记为 0 分”：存在有效起始模板时未替换会沿用起始模板计分，请补充前提条件。"
            )
    backtest_py = staging / "template" / "ecotk" / "backtest.py"
    if backtest_py.is_file() and not backtest_py.is_symlink():
        try:
            bt_src = backtest_py.read_text(encoding="utf-8", errors="replace")[:120_000]
        except OSError:
            bt_src = ""
        if _backtest_windows_missing_causal_truncation(bt_src):
            warnings.append(
                "template/ecotk/backtest.py 的 windows() 未按 local_fit_end 做因果截断，"
                "离线多窗回测会混入本地检验期目标值；"
                "建议升级 backtest.py 或在迁移旧存档时使用 reset_candidate(..., scope=\"template\")。"
            )
    return warnings


_CAUSAL_TRUNCATION_NAMES = ("local_fit_end", "fit_end", "cutoff", "end_at")


def _ast_has_truncation_marker(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """True when ``fn`` accepts or references a causal truncation parameter/name (ignoring its docstring)."""

    args = fn.args
    all_args = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    if args.vararg is not None:
        all_args.append(args.vararg)
    if args.kwarg is not None:
        all_args.append(args.kwarg)
    for arg in all_args:
        low = arg.arg.lower()
        if any(tok in low for tok in _CAUSAL_TRUNCATION_NAMES):
            return True

    body_nodes = list(fn.body)
    if (
        body_nodes
        and isinstance(body_nodes[0], ast.Expr)
        and isinstance(body_nodes[0].value, ast.Constant)
        and isinstance(body_nodes[0].value.value, str)
    ):
        body_nodes = body_nodes[1:]

    for stmt in body_nodes:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name):
                low = node.id.lower()
            elif isinstance(node, ast.Attribute):
                low = node.attr.lower()
            elif isinstance(node, ast.keyword) and node.arg:
                low = node.arg.lower()
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                low = node.value.lower()
            else:
                continue
            if any(tok in low for tok in _CAUSAL_TRUNCATION_NAMES):
                return True
    return False


def _backtest_windows_missing_causal_truncation(src: str) -> bool:
    """AST check: True when ``backtest.py`` defines ``windows(...)`` without causal fit-end truncation."""

    if not src.strip():
        return False
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return "def windows(" in src and not any(tok in src for tok in _CAUSAL_TRUNCATION_NAMES)
    top_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    windows_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_funcs[node.name] = node
            if node.name == "windows":
                windows_fn = node
    if windows_fn is None:
        return False
    visited: set[str] = set()
    queue: list[ast.FunctionDef | ast.AsyncFunctionDef] = [windows_fn]
    while queue:
        cur = queue.pop()
        if cur.name in visited:
            continue
        visited.add(cur.name)
        if _ast_has_truncation_marker(cur):
            return False
        for node in ast.walk(cur):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                callee = top_funcs.get(node.func.id)
                if callee is not None and callee.name not in visited:
                    queue.append(callee)
    return True


def builtin_submission_audit(
    summary: dict[str, Any],
    selection: dict[str, Any],
    *,
    start_digest: str | None = None,
    digest: str | None = None,
    start_cells: Mapping[str, Any] | None = None,
    start_score: float | None = None,
    scalar_only: bool = False,
) -> list[str]:
    """Deterministic local-check warnings surfaced directly to the inner agent on evaluate_local/submit."""

    warnings: list[str] = []
    if start_digest and digest and digest == start_digest:
        warnings.append(
            "当前 submission/ 与起始模板内容完全相同，未产生有效代码改动"
            "（起始模板完整逐格基准已预置在 data/start_eval.json 与 data/profile.md 中，无需空跑 evaluate_local）。"
        )
    if summary.get("status") == "ok":
        cells = summary.get("cells") or {}
        if cells and all(abs(float(item.get("skill") or 0.0)) < 1e-4 for item in cells.values()):
            warnings.append("全部计分格技能接近 0（与朴素基线无差），请检查残差方向或模型预测是否生效。")
        elif cells and isinstance(start_cells, Mapping):
            zeroed = []
            for cell_key, item in cells.items():
                cand_skill = item.get("skill") if isinstance(item, Mapping) else None
                base_item = start_cells.get(cell_key)
                base_skill = base_item.get("skill") if isinstance(base_item, Mapping) else None
                if (isinstance(cand_skill, (int, float)) and isinstance(base_skill, (int, float))
                        and abs(float(cand_skill)) < 1e-4 and abs(float(base_skill)) >= 0.03):
                    zeroed.append(f"{cell_key}（模板 {float(base_skill):+.3f}→0）")
            if zeroed:
                warnings.append(
                    f"检测到计分格退化为接近 0（朴素基线）：{'、'.join(zeroed[:4])}。"
                    "在单窗本地检验上将残差置零或大幅收缩，在更长隐藏期常导致显著负收益，切勿仅凭单窗置零。"
                )
    else:
        errs = [str(e) for e in (summary.get("errors") or ())]
        err_blob = " ".join(errs) + " " + str(summary.get("stderr_tail") or "")
        if "NameError:" in err_blob:
            warnings.append("检测到 NameError：修改 predictor.py 前请先读清循环与推导式作用域变量，"
                            "并用 python -m py_compile 或冒烟脚本验证后再调 evaluate_local。")
        if "KeyError:" in err_blob:
            warnings.append("检测到 KeyError：请勿硬编码特定任务的列名，"
                            "应通过 spec['targets'] 或 data/columns.csv 的 role 动态发现输入列。")
    if scalar_only and isinstance(start_score, (int, float)) and float(start_score) >= 0.10:
        warnings.append(
            "检测到当前改动仅微调数值常数（AST 结构未变）：在强模板上反复在本地单窗扫描标量系数极易过拟合近期窗口，"
            "建议优先引入新特征、跨目标因果项或异构模型结构。"
        )
    uq_h = selection.get("uq_horizons") or {}
    bad_h = [(k, float(v)) for k, v in uq_h.items() if isinstance(v, (int, float)) and float(v) < -0.03]
    if bad_h:
        desc = "、".join(f"h={k} ({v:+.4f})" for k, v in sorted(bad_h, key=lambda kv: kv[1]))
        warnings.append(f"存在显著退化时距：{desc}，建议按短/长时距分开建模或增强长时距收缩正则。")
    delta = selection.get("delta")
    pre_delta = selection.get("pre_delta")
    eff_margin = selection.get("effective_margin", REPLACE_MARGIN)
    if (isinstance(delta, (int, float)) and isinstance(pre_delta, (int, float))
            and float(delta) > float(eff_margin) and float(pre_delta) < 0.0):
        warnings.append(
            f"近期检验窗增益 {delta:+.4f}，但更早拟合折前滚变化 {pre_delta:+.4f}，疑似过拟合近期窗口。"
        )
    return warnings


def _read_program_texts(program: Path, *, max_files: int = 12, max_chars: int = 16_000) -> dict[str, str]:
    files: dict[str, str] = {}
    if not program.is_dir():
        return files
    for path in sorted(program.rglob("*.py"))[:max_files]:
        if path.is_symlink() or not path.is_file():
            continue
        try:
            files[path.relative_to(program).as_posix()] = path.read_text(encoding="utf-8", errors="replace")[:max_chars]
        except OSError:
            continue
    return files


def run_audit_hook(
    hook_path: Path,
    runtime: Runtime | None,
    *,
    summary: dict[str, Any],
    selection: dict[str, Any],
    program: Path | None = None,
    timeout: float = HOOK_TIMEOUT,
) -> tuple[list[str], str | None]:
    """Run an optional Harness-provided ``hooks/audit_submission.py`` inside a networkless sandbox."""

    if hook_path.is_symlink() or not hook_path.is_file():
        return [], None
    if runtime is None or not getattr(runtime, "python", None):
        return [], "audit hook skipped: no sandbox runtime"
    try:
        descriptor = os.open(hook_path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as handle:
            source = handle.read(64_000)
    except OSError as error:
        return [], f"cannot read audit hook: {error}"
    payload = {
        "summary": summary,
        "selection": selection,
        "files": _read_program_texts(program) if program is not None else {},
    }
    with tempfile.TemporaryDirectory(prefix="ecogym-hook-", dir=scratch_root()) as tmp:
        stage_dir = Path(tmp)
        target = stage_dir / "audit_submission.py"
        target.write_bytes(source)
        argv = [str(runtime.python), "-I", "-c", _HOOK_RUNNER, str(target)]
        try:
            cmd = confine_program(stage_dir, runtime, stage_dir / "hook.sb", argv)
        except SandboxUnavailable as error:
            return [], str(error)
        env = {**os.environ, **thread_limits(1), "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            done = subprocess.run(
                cmd,
                input=json.dumps(payload, ensure_ascii=False),
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=stage_dir,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return [], f"hooks/audit_submission.py timed out after {timeout:g}s"
        except OSError as error:
            return [], f"hooks/audit_submission.py failed to launch: {error}"
    if done.returncode != 0:
        err = (done.stderr or done.stdout or f"exit {done.returncode}").strip()[-400:]
        return [], err
    try:
        parsed = json.loads(done.stdout.strip() or "[]")
    except ValueError as error:
        return [], f"hooks/audit_submission.py returned invalid JSON: {error}"
    if not isinstance(parsed, list):
        return [], "hooks/audit_submission.py output must be a JSON list"
    cleaned = [str(item).strip()[:HOOK_WARNING_CHARS] for item in parsed[:HOOK_MAX_WARNINGS] if str(item).strip()]
    return cleaned, None


class EpisodeTools:
    def __init__(self, *, bench: Bench, root: Path, runtime: Runtime, limits: Limits, deadline: float,
                 usage: Callable[[], dict[str, Any]], event: Callable[[str, dict[str, Any]], None],
                 start: dict[str, Any] | None = None, programs: Path | None = None,
                 selection_policy: str = DEFAULT_LOCAL_SELECTION,
                 reuse_local: bool | None = None, start_cache: StartCache | None = None,
                 budget_minutes: float | None = None,
                 deadline_fn: Callable[[], float | None] | None = None,
                 grace_seconds: float = 0.0) -> None:
        """``start`` is the judged starting program (``starting_program``), if any."""

        if selection_policy not in LOCAL_SELECTION_POLICIES:
            raise ValueError(f"unknown local selection policy {selection_policy!r}")

        self.bench = bench
        self.root = root
        self.programs = programs or root
        self.runtime = runtime
        self.limits = limits
        self.deadline = deadline
        self._deadline_fn = deadline_fn
        self.grace_seconds = max(0.0, float(grace_seconds))
        self.budget_minutes = budget_minutes
        self.usage = usage
        self.event = event
        self.start = start
        self.start_cache = start_cache
        self.selection_policy = selection_policy
        self._reuse_local = (runtime is not None) if reuse_local is None else reuse_local
        self._local_cache: dict[tuple[str, str], tuple[dict[str, Any], Evaluation]] = {}
        if (self._reuse_local and start and start.get("healthy")
                and "digest" in start and "report" in start and "evaluation" in start):
            self._local_cache[(start["digest"], LOCAL_STAGE)] = (start["report"], start["evaluation"])
        self.submissions: list[dict[str, Any]] = []
        self.evaluations = 0
        self.fresh_evaluations = 0  # non-cached evaluate_local calls (so cached re-checks do not trigger follow-ups)
        # digest -> 1-based query index at first healthy evaluation (so later retries do not retroactively raise
        # the Ladder margin for an already-evaluated passing snapshot)
        self._unique_eval_digests: dict[str, int] = {}
        self._best_passing_eval: dict[str, Any] | None = None
        self.notes: list[dict[str, Any]] = []
        self.questions: list[dict[str, Any]] = []
        self.rescue_triggered = False
        self.hook_fired = False
        self._lock = threading.Lock()
        self._pre_lock = threading.Lock()
        self._slots = threading.Semaphore(2)
        self._counter = 0
        self.closing = threading.Event()  # set when the session ends: local checks stop, nothing more is recorded

    def close(self) -> None:
        """The session has ended: cancel running local checks; every tool refuses from now on."""

        with self._lock:
            self.closing.set()

    def _open(self) -> None:
        if self.closing.is_set():
            raise ToolError("the session has ended")

    def _record(self, items: list[dict[str, Any]], record: dict[str, Any]) -> None:
        """Append a record unless the session ended meanwhile (checked under the lock ``close`` races with)."""

        with self._lock:
            self._open()
            items.append(record)

    def catalog(self) -> list[Tool]:
        return [
            Tool("task_info", "剩余时间与 token、已提交的版本、最好的本地成绩。",
                 {"type": "object", "properties": {}}, self.task_info),
            classical_reference_tool((self.bench,), check_open=self._open,
                                     extra=lambda: {"minutes_left": self._minutes_left()}),
            Tool("evaluate_local",
                 "按裁判协议在本地检验期上运行当前的 submission/ 目录（快照），返回总分、95% 区间、逐格技能、覆盖率、"
                 "替换条件、用时和错误信息。不会提交。",
                 {"type": "object", "properties": {}}, self.evaluate_local),
            Tool("submit",
                 "提交当前 submission/ 目录的快照：先在本地检验期上运行，成功则被接受。"
                 + selection_rule_text(self.selection_policy),
                 {"type": "object", "properties": {"note": {"type": "string", "description": "这一版的方法与改动"}}},
                 self.submit),
            Tool("note", "记录发现、经验或无效方向，供后续回合使用。",
                 {"type": "object", "required": ["kind", "text"],
                  "properties": {"kind": {"type": "string", "enum": list(NOTE_KINDS)},
                                 "text": {"type": "string"},
                                 "sources": {"type": "array", "items": {"type": "string"},
                                             "description": "引用的来源（链接或文献）"}}},
                 self.note),
            Tool("ask_expert", "给领域专家留言。不会立即回答，请继续工作；回答会出现在以后回合的 data/expert.md 里。",
                 {"type": "object", "required": ["question"],
                  "properties": {"question": {"type": "string"}, "context": {"type": "string"}}},
                 self.ask_expert),
        ]

    def _next(self) -> int:
        with self._lock:
            self._counter += 1
            return self._counter

    def _judge_stage(self, program: Path, digest: str | None, stage: str, *,
                     cancel: threading.Event | None = None,
                     check_open: bool = True) -> tuple[dict[str, Any], Evaluation, bool]:
        if self._reuse_local and digest:
            with self._lock:
                cached = self._local_cache.get((digest, stage))
            if cached is not None:
                return cached[0], cached[1], True
        with self._slots:
            if check_open:
                self._open()
            if self._reuse_local and digest:
                with self._lock:
                    cached = self._local_cache.get((digest, stage))
                if cached is not None:
                    return cached[0], cached[1], True
            stop_event = (self.closing if check_open else None) if cancel is None else cancel
            report, evaluation = judge_program(self.bench, program, stage, self.runtime, limits=self.limits,
                                               cancel=stop_event)
            if self._reuse_local and digest and _healthy(report):
                with self._lock:
                    self._local_cache[(digest, stage)] = (report, evaluation)
        return report, evaluation, False

    def _start_pre_evaluation(self, *, cancel: threading.Event | None = None,
                              check_open: bool = True) -> Evaluation | None:
        if self.start is None:
            return None
        with self._pre_lock:
            cached = self.start.get("pre_evaluation")
            if cached is not None:
                return cached
            start_digest = self.start.get("digest")
            if self.start_cache is not None and start_digest:
                found, cached_pre = self.start_cache.get_pre(self.bench, start_digest, self.limits)
                if found and cached_pre is not None:
                    self.start["pre_evaluation"] = cached_pre
                    return cached_pre
            start_program = self.start.get("program")
            if not start_program:
                return None
            stop_event = (self.closing if check_open else None) if cancel is None else cancel
            with self._slots:
                if check_open:
                    self._open()
                report, evaluation = judge_steady(
                    self.bench, Path(start_program), PRE_LOCAL_STAGE, self.runtime,
                    limits=self.limits, cancel=stop_event, judge=judge_program,
                )
            if not _healthy(report):
                return None
            self.start["pre_evaluation"] = evaluation
            if self.start_cache is not None and start_digest:
                self.start_cache.set_pre(self.bench, start_digest, self.limits, evaluation)
            return evaluation

    def _unique_eval_count(self, digest: str | None, *, healthy: bool) -> int:
        start_digest = self.start.get("digest") if self.start else None
        with self._lock:
            if healthy and digest and digest != start_digest:
                if digest not in self._unique_eval_digests:
                    self._unique_eval_digests[digest] = len(self._unique_eval_digests) + 1
                return self._unique_eval_digests[digest]
            return len(self._unique_eval_digests)

    def _effective_margin(self, unique_evals: int) -> float:
        start_score: float | None = None
        if self.start is not None:
            raw = (self.start.get("local") or {}).get("score")
            if isinstance(raw, (int, float)) and math.isfinite(raw):
                start_score = float(raw)
            elif "evaluation" in self.start:
                val = self.start["evaluation"].score()
                if math.isfinite(val):
                    start_score = float(val)
        return effective_replace_margin(start_score, unique_evals)

    def _run_local(self, kind: str) -> tuple[int, str, Path, dict[str, Any], bool, dict[str, Any]]:
        self._open()
        cutoff = self._current_deadline() + (self.grace_seconds if kind == "submissions" else 0.0)
        if clock.now() > cutoff:
            raise ToolError("the episode deadline has passed")
        number = self._next()
        program = self.programs / kind / f"{number:03d}" / "program"
        program.mkdir(parents=True)
        digest = snapshot(self.root / "work" / "submission", program)
        report, evaluation, reused = self._judge_stage(program, digest, LOCAL_STAGE)
        summary = _summary(report)
        unique_evals = self._unique_eval_count(digest, healthy=_healthy(report))
        accepted, selection = self._selection(
            report, evaluation, summary, program=program, digest=digest, unique_evals=unique_evals
        )
        selection["candidate_score"] = report["score"]
        selection["unique_evaluations"] = unique_evals
        if reused:
            selection["reused_local"] = True
        return number, digest, program, summary, accepted, selection

    def has_evaluated_digest(self, digest: str) -> bool:
        if self.start is not None and digest == self.start.get("digest"):
            return True
        with self._lock:
            return (digest, LOCAL_STAGE) in self._local_cache or digest in self._unique_eval_digests

    def evaluate_ratchet_snapshot(self, program: Path, digest: str, *,
                                  cancel: threading.Event | None = None) -> dict[str, Any] | None:
        """Evaluate an unsubmitted modified workspace snapshot on timeout under the exact local selection gate.

        Uses only visible ``LOCAL_STAGE`` (and ``PRE_LOCAL_STAGE`` under ``walk_forward/1``) with the same
        replacement margin; returns a passing auto-ratchet candidate only when healthy and passing, else None."""

        if self.has_evaluated_digest(digest):
            return None
        number = self._next()
        report, evaluation, reused = self._judge_stage(program, digest, LOCAL_STAGE, cancel=cancel, check_open=False)
        summary = _summary(report)
        unique_evals = self._unique_eval_count(digest, healthy=_healthy(report))
        accepted, selection = self._selection(
            report, evaluation, summary, program=program, digest=digest, unique_evals=unique_evals,
            cancel=cancel, check_open=False,
        )
        selection["candidate_score"] = report["score"]
        selection["unique_evaluations"] = unique_evals
        if reused:
            selection["reused_local"] = True
        self.event("episode_evaluated", {
            "n": number, "digest": digest, "local": summary, "local_selection": selection,
            "auto_workspace_check": True,
        })
        if accepted and selection.get("passed"):
            return {
                "n": number,
                "digest": digest,
                "program": str(program),
                "auto_ratchet": True,
                "auto_workspace_ratchet": True,
                "local": summary,
                "local_selection": selection,
            }
        return None

    def _selection(self, report: dict[str, Any], evaluation: Evaluation, summary: dict[str, Any], *,
                   program: Path | None = None, digest: str | None = None,
                   unique_evals: int = 0, cancel: threading.Event | None = None,
                   check_open: bool = True) -> tuple[bool, dict[str, Any]]:
        policy = self.selection_policy
        margin = self._effective_margin(unique_evals)
        if policy == SINGLE_WINDOW_SELECTION:
            accepted = summary["status"] == "ok" and summary["coverage"] > 0
            gain = None if self.start is None else summary["score"] - self.start["local"]["score"]
            passed = accepted and (self.start is None or
                                   summary["score"] >= self.start["local"]["score"] + REPLACE_MARGIN)
            return accepted, {"policy": policy, "passed": passed, "delta": gain,
                              "effective_margin": REPLACE_MARGIN,
                              "reason": "passed" if passed else "below_margin" if accepted else "invalid_submission"}
        accepted = _healthy(report)
        if not accepted:
            return False, {"policy": policy, "passed": False, "reason": "invalid_submission"}
        if self.start is None or self.start.get("healthy") is False:
            reason = "no_start" if self.start is None else "recover_invalid_start"
            return True, {"policy": policy, "passed": True, "reason": reason}
        if "evaluation" not in self.start:
            return True, {"policy": policy, "passed": False, "reason": "missing_start_predictions"}
        if policy == WALK_FORWARD_SELECTION:
            pre_stage = calibration_pre_stage(self.bench)
            if pre_stage is None:
                return True, walk_forward_selection(
                    evaluation, self.start["evaluation"], pre_available=False, margin=margin
                )
            prelim = walk_forward_selection(
                evaluation, self.start["evaluation"], pre_available=False, margin=margin
            )
            if not prelim["passed"]:
                return True, {**prelim, "passed": False, "pre_available": True}
            start_pre = self._start_pre_evaluation(cancel=cancel, check_open=check_open)
            if start_pre is None or program is None:
                unverified = walk_forward_selection(
                    evaluation,
                    self.start["evaluation"],
                    candidate_pre=None,
                    start_pre=None,
                    pre_available=True,
                    pre_invalid=True,
                    margin=margin,
                )
                return True, {
                    **unverified,
                    "passed": False,
                    "reason": "pre_fold_unavailable",
                    "pre_retryable": True,
                }
            pre_report, cand_pre, _ = self._judge_stage(
                program, digest, PRE_LOCAL_STAGE, cancel=cancel, check_open=check_open
            )
            return True, walk_forward_selection(
                evaluation,
                self.start["evaluation"],
                candidate_pre=cand_pre if _healthy(pre_report) else None,
                start_pre=start_pre,
                pre_available=True,
                pre_invalid=not _healthy(pre_report),
                margin=margin,
            )
        diagnostic = rolling_selection(evaluation, self.start["evaluation"], margin=margin)
        if policy == ROLLING_SELECTION:
            return True, diagnostic
        gain = diagnostic["delta"]
        passed = gain >= margin
        return True, {**diagnostic, "policy": policy, "passed": passed,
                      "effective_margin": margin,
                      "reason": "passed" if passed else "overall_gain_below_margin",
                      "window_passed": diagnostic["passed"], "window_reason": diagnostic["reason"]}

    def best_local(self) -> dict[str, Any] | None:
        accepted = [item for item in self.submissions if item.get("accepted")]
        return max(accepted, key=lambda item: item["local"]["score"], default=None)

    def best_passing_eval(self) -> dict[str, Any] | None:
        """Best passing ``evaluate_local`` snapshot saved as an auto-ratchet safety net on timeout."""

        with self._lock:
            return dict(self._best_passing_eval) if self._best_passing_eval is not None else None

    def _rank_key(self, item: dict[str, Any]) -> tuple[float, float, int]:
        sel = item["local_selection"]
        if self.selection_policy == WALK_FORWARD_SELECTION:
            return (
                float(sel.get("walk_forward_score", sel["candidate_score"])),
                float(sel["candidate_score"]),
                -int(item["n"]),
            )
        return (float(sel["candidate_score"]), float(sel["candidate_score"]), -int(item["n"]))

    def replaces_start(self, item: dict[str, Any]) -> bool:
        """Whether the submission passed the replacement policy at the time of its local check."""

        return bool(item["local_selection"]["passed"])

    def scored_text(self) -> str:
        """Which program would be scored now, in words for the agent."""

        final = self.final()
        if final is not None:
            score = final["local"]["score"]
            gain = "" if self.start is None else f"，相对起始程序 {score - self.start['local']['score']:+.4f}"
            wf = final.get("local_selection", {}).get("walk_forward_delta")
            wf_text = f"，双折均增 {wf:+.4f}" if isinstance(wf, (int, float)) and math.isfinite(wf) else ""
            return f"第 {final['n']} 次提交（本地 {score:+.4f}{gain}{wf_text}）"
        if self.start is not None:
            return f"起始程序（本地 {self.start['local']['score']:+.4f}）"
        return "还没有被接受的提交"

    def _current_deadline(self) -> float:
        if self._deadline_fn is not None:
            resolved = self._deadline_fn()
            if resolved is not None:
                return float(resolved)
        return self.deadline

    def _minutes_left(self) -> float:
        return round(max(0.0, self._current_deadline() - clock.now()) / 60, 1)

    def _wrap_up_notice(self) -> str | None:
        """Gentle wrap-up reminder near the deadline when a qualifying submission is already locked."""

        if self.final() is None:
            return None
        left = self._current_deadline() - clock.now()
        window = min(WRAP_UP_MAX_SECONDS, WRAP_UP_SHARE * self.budget_minutes * 60.0) if self.budget_minutes else 120.0
        if left <= 0 or left > window:
            return None
        return (
            f"[临近截止 · 剩 {left / 60:.1f} 分钟] 已锁定合格提交：{self.scored_text()}。"
            "请勿再开启长耗时新实验；若尚未记录关键发现与无效方向，请尽快调用 note 并写出中文最终回复。"
        )

    def _pacing_notice(self) -> str | None:
        """Budget-rescue nudge (Self-HPO pattern) when time is running low with no qualifying submission."""

        if self.final() is not None:
            return None
        left = self._current_deadline() - clock.now()
        window = min(RESCUE_MAX_SECONDS, RESCUE_SHARE * self.budget_minutes * 60.0) if self.budget_minutes else 180.0
        if left <= 0 or left > window:
            return None
        self.rescue_triggered = True
        has_valid_start = bool(self.start is not None and self.start.get("healthy"))
        custom = self.root / "harness" / "hooks" / "rescue.md"
        if custom.is_file() and not custom.is_symlink():
            try:
                text = custom.read_text(encoding="utf-8", errors="replace").strip()[:1500]
                if text:
                    anchor = ("（注：当前存在有效起始模板保底，未替换时默认按起始模板评分，不会记 0 分。）\n"
                              if has_valid_start else "")
                    return f"[预算告急救援 · 剩 {left / 60:.1f} 分钟]\n{anchor}{text}"
            except OSError:
                pass
        if has_valid_start:
            return (
                f"[预算告急救援 · 剩 {left / 60:.1f} 分钟] 尚无通过替换条件的合格提交（当前自动保底使用起始模板，"
                "不会记 0 分）。请立即停止开放式探索：若工作区有尚未检验的潜力改动，先调一次 evaluate_local 确认，"
                "仅当 local_selection.passed 为 true 时立即 submit 锁定（复用缓存、零额外耗时）；"
                "未过替换门槛切勿额外调用 submit，直接用 note 记录关键多窗结果与死路"
                "（evaluate_local 快照已自动归档供提取），"
                "并立即写出中文最终回复。"
            )
        return (
            f"[预算告急救援 · 剩 {left / 60:.1f} 分钟] 尚无合格提交且无有效起始模板保底！"
            "请立即停止开放式探索，保留当前本地表现最稳的改动，调用 evaluate_local 确认覆盖率与增益后立刻 submit 锁定，"
            "再用 note 记录要点并写出中文最终回复。"
        )

    def _audit_submission(self, program: Path, digest: str, summary: dict[str, Any],
                          selection: dict[str, Any]) -> tuple[list[str], str | None]:
        start_digest = self.start.get("digest") if self.start else None
        start_local = (self.start.get("local") or {}) if self.start else {}
        start_program = self.start.get("program") if self.start else None
        scalar_only = bool(
            start_program and digest and digest != start_digest
            and is_scalar_only_template_diff(Path(start_program), program)
        )
        warnings = builtin_submission_audit(
            summary, selection, start_digest=start_digest, digest=digest,
            start_cells=start_local.get("cells"), start_score=start_local.get("score"),
            scalar_only=scalar_only,
        )
        hook = self.root / "harness" / "hooks" / "audit_submission.py"
        hook_error: str | None = None
        if hook.is_file() and not hook.is_symlink():
            final = self.final()
            enriched_sel = {
                **selection,
                "has_valid_start": bool(self.start is not None and self.start.get("healthy")),
                "scored_now": final["n"] if final is not None else ("start" if self.start is not None else None),
                "evaluations_count": self.evaluations,
                "unique_evaluations": len(self._unique_eval_digests),
            }
            extra, error = run_audit_hook(hook, self.runtime, summary=summary, selection=enriched_sel, program=program)
            if extra:
                self.hook_fired = True
                warnings.extend(extra)
            elif error and not error.startswith("audit hook skipped:"):
                hook_error = error
        return warnings[:HOOK_MAX_WARNINGS], hook_error

    def task_info(self) -> dict[str, Any]:
        best, final = self.best_local(), self.final()
        rescue = self._pacing_notice()
        wrap_up = self._wrap_up_notice()
        unique_evals = len(self._unique_eval_digests)
        return {
            "minutes_left": self._minutes_left(),
            **self.usage(),
            "local_evaluations": self.evaluations,
            "unique_evaluations": unique_evals,
            "current_replace_margin": self._effective_margin(unique_evals),
            "start_local_score": None if self.start is None else self.start["local"]["score"],
            "submissions": [{"n": item["n"], "digest": item["digest"][:12], "local_score": item["local"]["score"],
                             "accepted": item["accepted"], "replaces_start": self.replaces_start(item),
                             "local_selection": item["local_selection"]}
                            for item in self.submissions],
            "latest_accepted": next((item["n"] for item in reversed(self.submissions) if item["accepted"]), None),
            "scored_now": final["n"] if final is not None else "start" if self.start is not None else None,
            "best_local": None if best is None else {"n": best["n"], "score": best["local"]["score"]},
            **({"budget_rescue": rescue} if rescue else {}),
            **({"wrap_up_notice": wrap_up} if wrap_up else {}),
        }

    def evaluate_local(self) -> dict[str, Any]:
        number, digest, program, summary, accepted, selection = self._run_local("evals")
        with self._lock:
            self._open()
            self.evaluations += 1
            if not selection.get("reused_local"):
                self.fresh_evaluations += 1
            if accepted and selection.get("passed"):
                cand = {
                    "n": number,
                    "digest": digest,
                    "program": str(program),
                    "auto_ratchet": True,
                    "local": summary,
                    "local_selection": selection,
                }
                if (self._best_passing_eval is None
                        or self._rank_key(cand) > self._rank_key(self._best_passing_eval)):
                    self._best_passing_eval = cand
            unique_evals = len(self._unique_eval_digests)
        audit_warnings, hook_error = self._audit_submission(program, digest, summary, selection)
        if unique_evals >= LADDER_FREE_EVALS and self.selection_policy != SINGLE_WINDOW_SELECTION:
            next_margin = self._effective_margin(unique_evals + 1)
            audit_warnings = [
                *audit_warnings,
                f"已用 {unique_evals} 次不同代码本地检验（前 {LADDER_FREE_EVALS} 次免费）；"
                f"继续新增检验将使替换门槛按 Ladder 规则抬升至 {next_margin:+.4f}，"
                "建议先在拟合期内部切分滚动窗离线筛优后再调 evaluate_local。",
            ][:HOOK_MAX_WARNINGS]
        rescue = self._pacing_notice()
        wrap_up = self._wrap_up_notice()
        self.event("episode_evaluated", {"n": number, "digest": digest, "local": summary,
                                         "local_selection": selection,
                                         **({"audit_warnings": audit_warnings} if audit_warnings else {}),
                                         **({"hook_error": hook_error} if hook_error else {})})
        return {"digest": digest[:12], "minutes_left": self._minutes_left(), "local_selection": selection, **summary,
                **({"audit_warnings": audit_warnings} if audit_warnings else {}),
                **({"budget_rescue": rescue} if rescue else {}),
                **({"wrap_up_notice": wrap_up} if wrap_up else {})}

    def submit(self, note: str = "") -> dict[str, Any]:
        number, digest, program, summary, accepted, selection = self._run_local("submissions")
        record = {"n": number, "digest": digest, "program": str(program), "accepted": accepted,
                  "note": str(note)[:4000], "at": time.time(), "local": summary, "local_selection": selection}
        self._record(self.submissions, record)
        replaces = self.replaces_start(record)
        audit_warnings, hook_error = self._audit_submission(program, digest, summary, selection)
        rescue = self._pacing_notice()
        wrap_up = self._wrap_up_notice()
        self.event("episode_submitted", {**{key: record[key] for key in ("n", "digest", "accepted", "note", "local",
                                                                        "local_selection")},
                                         "replaces_start": replaces,
                                         **({"audit_warnings": audit_warnings} if audit_warnings else {}),
                                         **({"hook_error": hook_error} if hook_error else {})})
        eff_margin = selection.get("effective_margin", REPLACE_MARGIN)
        eff_mean_margin = selection.get("effective_mean_margin", WALK_FORWARD_MEAN_MARGIN)
        if not accepted:
            verdict = f"未接受。请检查本地检验状态、成绩和预报覆盖率。现在评分用{self.scored_text()}。"
        elif replaces and self.final() is record:
            verdict = f"已接受，现在评分用这次提交：{self.scored_text()}"
        elif replaces:
            verdict = f"已接受，满足替换条件，但已有本地成绩更好的提交。现在评分用{self.scored_text()}"
        else:
            gain = selection.get("delta")
            reason = selection.get("reason")
            small = (reason in ("below_margin", "overall_gain_below_margin")
                     and isinstance(gain, (int, float)) and math.isfinite(gain))
            caution = "本地检验期比隐藏期短得多，这么小的提升常常不能在隐藏期上成立。" if small and gain > 0 else ""
            detail = ""
            if small:
                detail = f"：本地比起始程序 {gain:+.4f}，替换至少要高 {eff_margin:g}"
            elif reason == "window_loss_above_cap":
                eff_win_cap = selection.get("effective_window_loss_cap", WALK_FORWARD_WINDOW_LOSS_CAP)
                detail = f"：存在本地子窗口显著退化（超过单窗上限 {eff_win_cap:g}）"
            elif reason == "pre_fold_invalid":
                detail = "：候选程序在更早拟合折前滚检验未通过完整性检查（可能超时或异常）"
            elif reason == "pre_fold_unavailable":
                detail = "：起始程序在更早拟合折前滚检验暂时失败（可重试），无法完成双折校验"
            elif reason == "pre_fold_regression" and isinstance(selection.get("pre_delta"), (int, float)):
                detail = (f"：近期窗口 {gain:+.4f}，但更早拟合折前滚检验 {selection['pre_delta']:+.4f}"
                          "（发生跨时间段退化，疑似过拟合近期窗口）")
            elif reason == "horizon_loss_above_cap":
                detail = f"：单时距退化超过上限 {WALK_FORWARD_HORIZON_CAP:g}"
            elif reason == "walk_forward_gain_below_margin" and isinstance(
                selection.get("walk_forward_delta"), (int, float)
            ):
                detail = (f"：双折平均增益 {selection['walk_forward_delta']:+.4f}，"
                          f"至少需要 {eff_mean_margin:g}")
            verdict = f"已接受，未达到本地替换条件{detail}。现在评分用{self.scored_text()}。{caution}"
        return {"n": number, "digest": digest[:12], "minutes_left": self._minutes_left(), "accepted": accepted,
                "replaces_start": replaces, "verdict": verdict, "local_selection": selection, **summary,
                **({"audit_warnings": audit_warnings} if audit_warnings else {}),
                **({"budget_rescue": rescue} if rescue else {}),
                **({"wrap_up_notice": wrap_up} if wrap_up else {})}

    def final(self) -> dict[str, Any] | None:
        """Pick a qualifying submission under the recorded policy."""

        passing = [item for item in self.submissions if self.replaces_start(item)]
        if self.selection_policy == SINGLE_WINDOW_SELECTION:
            return passing[-1] if passing else None
        if self.selection_policy == WALK_FORWARD_SELECTION:
            return max(
                passing,
                key=lambda item: (
                    item["local_selection"].get("walk_forward_score", item["local_selection"]["candidate_score"]),
                    item["local_selection"]["candidate_score"],
                    -item["n"],
                ),
                default=None,
            )
        return max(passing, key=lambda item: (item["local_selection"]["candidate_score"], -item["n"]), default=None)

    def note(self, kind: str, text: str, sources: list[str] | None = None) -> dict[str, Any]:
        if kind not in NOTE_KINDS:
            raise ToolError(f"kind must be one of {NOTE_KINDS}")
        record = {"kind": kind, "text": str(text)[:4000], "sources": [str(item)[:500] for item in (sources or [])][:20],
                  "at": time.time()}
        self._record(self.notes, record)
        self.event("episode_note", record)
        rescue = self._pacing_notice()
        return {"recorded": len(self.notes), "minutes_left": self._minutes_left(),
                **({"budget_rescue": rescue} if rescue else {})}

    def ask_expert(self, question: str, context: str = "") -> dict[str, Any]:
        record = {"question": str(question)[:4000], "context": str(context)[:4000], "at": time.time()}
        self._record(self.questions, record)
        self.event("expert_question", record)
        return {"recorded": True, "minutes_left": self._minutes_left(),
                "message": "已转给专家；不会立即回答，请继续工作。"}


__all__ = ["BEST_LOCAL_SELECTION", "DEFAULT_LOCAL_SELECTION", "HEADROOM_MARGIN_SCALE", "LADDER_FREE_EVALS",
           "LADDER_MAX_PENALTY", "LADDER_STEP_PENALTY", "LOCAL_SELECTION_POLICIES", "MIN_REPLACE_MARGIN",
           "REPLACE_MARGIN", "ROLLING_SELECTION", "SINGLE_WINDOW_SELECTION", "SMALL_WINDOW_ORIGINS_REF",
           "WALK_FORWARD_HORIZON_CAP", "WALK_FORWARD_MEAN_MARGIN", "WALK_FORWARD_PRE_FLOOR",
           "WALK_FORWARD_PRE_NOISE_FLOOR", "WALK_FORWARD_SELECTION", "WALK_FORWARD_SMALL_WINDOW_LOSS_CAP",
           "WALK_FORWARD_WINDOW_LOSS_CAP", "EpisodeTools", "StartCache", "builtin_submission_audit",
           "effective_replace_margin", "horizon_objectives", "instruction_warnings",
           "is_scalar_only_template_diff", "rolling_selection",
           "run_audit_hook", "selection_rule_text", "snapshot", "starting_program",
           "submission_digest_of", "template_structure_warnings", "walk_forward_selection"]
