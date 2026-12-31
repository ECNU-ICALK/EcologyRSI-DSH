"""The evidence an evolver reviews, written as files into its workspace.

Everything comes from the ledger and the stored trajectories of this run's
episodes on the training tasks: hidden-stage scores (model_selection of the
training tasks, which the inner agents never saw), per-cell skill, each
episode's timeline of local checks and submissions, its notes, expert
questions, tool use, errors, final report and the code it was scored with;
the record of every earlier candidate (changes, proposal, outcome) and the
evolver's own lessons. Holdout tasks and sealed stages never appear (the
loop passes only the training tasks' expert guidance). The hidden stage also
decides adoption, so the evidence leaves out what would point straight at
its values: the signed per-cell bias and the text of the predictor's errors
on the hidden stage. Those messages are written by the program while it reads
hidden rows, so no filter can prove they carry none (a masked number survives
as "line 23.5" or in base64): the evidence names only the error types from a
fixed list and how often they occurred; the messages stay in the ledger for
people.

Three files follow published findings on what a harness proposer needs:

- ``episodes/<episode>/transcript.md``: the agent's own sessions (reasoning,
  tool calls and results, cut where long). Meta-Harness (Lee et al., 2026)
  found raw execution traces to be the ingredient that makes harness search
  work, with score-only or summarized feedback far behind. The inner agents
  never see the hidden stage, so their sessions hold nothing of it.
- ``contrasts.md``: the best and the worst episode of one version on one task
  and the diff between their scored programs. Episodes of one version differ
  as much as candidates do; contrasting rollouts of the same prompt is the
  learning signal of Training-Free GRPO and ReasoningBank (2025).
- ``prior_runs.md``: earlier runs whose training tasks are all among this
  run's (the same set, or part of it), their candidates' outcomes and their
  evolvers' notes, so failed directions are not rediscovered run after run
  (MetaShare, Group-Evolving Agents, 2026). A run with any other training
  task is left out: its evidence may cover this run's holdout tasks.
"""

from __future__ import annotations

import builtins
import collections
import difflib
import gzip
import json
import re
import tarfile
import tomllib
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..episodes.history import fold_episode
from ..episodes.judge import score_usable
from ..episodes.models.artifacts import ArtifactError, ArtifactStore, scan_harness_model_tools
from ..episodes.runner import WEAK_START_THRESHOLD
from ..episodes.tools import (
    DEFAULT_LOCAL_SELECTION,
    REPLACE_MARGIN,
    instruction_warnings,
    selection_rule_text,
)
from ..episodes.trajectory import attempt_files, best_attempt_program, submission_files
from ..episodes.transcripts import session_threads
from ..episodes.workspace import LOCAL_STAGE
from ..harness.modules import MODULE_KINDS
from ..kernel.canonical import finite_float, is_finite
from ..kernel.ledger import Ledger
from .ancestry import provenance_runs
from .antipatch import format_attribution_enum_reference
from .atlas import is_diurnal_cycle
from .ensemble import EVERY
from .experience import build_experience_artifacts, episode_note_veracity_badge
from .fold import (
    EVAL_SCALE_EPISODE,
    EVAL_SCALE_TEMPLATE,
    SCORED_STATUSES,
    finished_rounds,
    fold,
    round_episodes,
    round_eval_scale,
)
from .pareto import (
    TEMPLATE_TASK_CRASH_THRESHOLD,
    HorizonKey,
    _horizon_sort_key,
    _parse_horizon_key,
    detect_template_task_crashes,
    extract_template_direct_scores,
)
from .records import is_same_run_reuse

FINAL_REPORT_LIMIT = 6000
NOTE_LIMIT = 1200
# the error types the evidence may name: Python's own exceptions and numpy's linear-algebra error; any other name
# (a program may define a class called anything) reads as "其他错误"
KNOWN_ERRORS = frozenset(name for name, value in vars(builtins).items()
                         if isinstance(value, type) and issubclass(value, BaseException)) | {"LinAlgError"}
ERROR_TYPE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?::|$)")
TRANSCRIPT_LIMIT = 200_000  # characters of one episode's transcript
TURN_LIMITS = {"prompt": 4000, "reasoning": 1500, "reply": 3000, "call": 2500, "result": 1800}
FENCE = "~~~~~"
CONTRAST_GAP = 0.02  # hidden-score gap below which two episodes of one version are not contrasted
CONTRAST_PAIRS = 24
CONTRAST_DIFF = 8000  # characters of program diff per pair
PRIOR_LIMIT = 40_000  # characters of prior_runs.md
OVERFIT_GAP = 0.04  # local minus hidden score above which a replacing submission is flagged as overfit
UNSUBMITTED_GAIN = 0.02  # local eval gain over start that was never submitted
HDA_COST_RATIO_WARN = 1.25  # candidate token ratio above which small gains are flagged as inefficient
HDA_MIN_GAIN = 0.015
PER_TASK_CELL_DIAG_THRESHOLD = 0.01  # task regression or record deficit triggering per-task per-cell diagnostics
TASK_REGRESSION_NOTE_THRESHOLD = 0.02  # per-task loss vs incumbent or prior record flagging authored notes
ARCHIVE_MATRIX_MAX_ROWS = 12  # max non-incumbent candidate rows shown in Version x Task hidden score matrix
PER_TASK_WORST_CELLS = 4  # worst (task, cell) deltas reported per regressing or trailing task
RUN_STATUS = {"running": "运行中或已中断", "finished": "已完成", "failed": "失败", "stopped": "已停止"}
MAX_MATERIALIZED_ROUNDS = 2  # recent finished generations whose raw tarballs & transcripts are extracted to disk
MAX_MATERIALIZED_EPISODES = 64  # hard O(1) cap on per-evolver-session tarball/transcript disk materialization
MAX_ARCHIVE_ROUNDS = 8
MAX_ARCHIVE_BYTES = 50_000
MAX_LESSONS_PER_KIND = 40
MAX_LESSONS_BYTES = 80_000
MAX_OVERVIEW_VERSIONS = 32
MAX_OVERVIEW_BYTES = 80_000
MAX_TRIAGE_ROWS = 24
MAX_TRIAGE_BYTES = 80_000
MAX_MODEL_ARTIFACTS_ROWS = 40
MAX_MODEL_ARTIFACTS_BYTES = 80_000


def _completed_rounds(view: Mapping[str, Any], *, include_gen0: bool = True) -> list[dict[str, Any]]:
    """Canonical finalized rounds via ``fold.finished_rounds`` (tolerating legacy fixtures omitting ``finished``)."""

    raw = [r for r in (view.get("rounds") or ()) if isinstance(r, Mapping)]
    if not raw:
        return []
    normalized = [{**r, "finished": bool(r.get("finished", True))} for r in raw]
    return finished_rounds({"rounds": normalized}, include_gen0=include_gen0)


def _bound_utf8_markdown(text: str, max_bytes: int, *, notice: str = "\n\n…（超出体积上限，较早明细已截断）\n") -> str:
    """Enforce a hard UTF-8 byte ceiling on rendered markdown artifacts without splitting multibyte chars."""

    raw = text.encode("utf-8")
    if max_bytes <= 0 or len(raw) <= max_bytes:
        return text
    notice_b = notice.encode("utf-8")
    keep_bytes = max(0, max_bytes - len(notice_b))
    clipped = raw[:keep_bytes].decode("utf-8", errors="ignore")
    last_nl = clipped.rfind("\n")
    if last_nl > len(clipped) // 2:
        clipped = clipped[:last_nl]
    return clipped.rstrip() + notice


def _signed(value: Any, digits: int = 3) -> str:
    return f"{value:+.{digits}f}" if is_finite(value) else "–"


def _number(value: Any, spec: str) -> str:
    """``value`` formatted with ``spec``, "–" when it is missing (``is_finite``)."""

    return format(value, spec) if is_finite(value) else "–"


def _minutes(at: str, start: str) -> str:
    try:
        delta = datetime.fromisoformat(at) - datetime.fromisoformat(start)
    except ValueError:
        return "–"
    return f"{delta.total_seconds() / 60:.1f}"


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + " …（截断）"


def error_kinds(errors: Sequence[Any]) -> str:
    """Hidden-stage errors as types from ``KNOWN_ERRORS`` and counts: never their messages, which the program wrote
    while it read hidden rows."""

    counts: collections.Counter[str] = collections.Counter()
    for error in errors:
        found = ERROR_TYPE.match(str(error).strip())
        name = found.group(1) if found else ""
        counts[name if name in KNOWN_ERRORS else "其他错误"] += 1
    return "、".join(f"{name} ×{count}" for name, count in counts.most_common())


def _entry_scored_usable(item: Mapping[str, Any], scored: Mapping[str, Any] | None) -> bool:
    """Whether a round entry and its scored record measure the harness (not an unconfirmed judge timeout/crash)."""

    if item.get("status") not in SCORED_STATUSES or not scored:
        return False
    status = scored.get("status") if "status" in scored else item.get("score_status")
    rejudged = scored.get("rejudged") if "rejudged" in scored else item.get("score_rejudged")
    return score_usable(status, rejudged)


def _is_degenerate_contrast_episode(item: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
    """Whether an episode is a degenerate zero-progress timeout/crash that would fabricate artificial contrast gaps."""

    finished = record.get("finished") if isinstance(record.get("finished"), Mapping) else {}
    scored = record.get("scored") if isinstance(record.get("scored"), Mapping) else {}
    is_timeout = (
        str(item.get("status") or "").strip() == "timeout"
        or str(record.get("status") or "").strip() == "timeout"
        or str(finished.get("status") or "").strip() == "timeout"
    )
    if not is_timeout:
        return False
    score_val = finite_float(scored.get("score"))
    subs = record.get("submissions")
    sub_count = (
        len(subs)
        if isinstance(subs, Sequence) and not isinstance(subs, (str, bytes))
        else int(finished.get("submissions") or item.get("submissions") or 0)
    )
    has_ratchet = bool(scored.get("auto_ratchet") or scored.get("auto_workspace_ratchet"))
    no_submissions = sub_count == 0 and not has_ratchet
    zero_or_neg_score = score_val is None or score_val <= 1e-9
    score_status = str(scored.get("status") if "status" in scored else (item.get("score_status") or "")).strip()
    crashed = (
        (bool(score_status) and score_status != "ok")
        or bool(finished.get("error") or finished.get("crashed"))
        or bool(finished.get("provider_starved") or item.get("provider_starved"))
        or bool(finished.get("stalled") or item.get("stalled"))
    )
    return bool(no_submissions or zero_or_neg_score or crashed)


def episode_summary(record: dict[str, Any], *, role: str, materialized: bool = True) -> str:
    scored, finished = record.get("scored") or {}, record.get("finished") or {}
    harness = record.get("harness") or {}
    lines = [f"# 回合 {record['episode']}", "",
             f"- 任务：`{record['task_id']}`",
             f"- Harness：{harness.get('name', '')} `{str(harness.get('digest', ''))[:12]}`（{role}）",
             f"- 模型：{record.get('model')}；预算 {record.get('minutes')} 分钟、"
             f"{record.get('tokens') or 0:,} 计费 token",
             f"- 状态：{record['status']}；用时 {finished.get('seconds', '–')} 秒"
             + (f"（其中机器休眠 {asleep:.0f} 秒，不计入时限）" if (asleep := finished.get("asleep_seconds") or 0) >= 60
                else "") + f"；token {finished.get('tokens', '–')}"
             f"（计费 {finished.get('metered_tokens', '–')}）；模型调用 {finished.get('llm_calls', '–')}"
             f"（失败 {finished.get('failed_calls', 0)}"
             + (f"，复读熔断 ×{aborts}" if (aborts := finished.get("degenerate_aborts") or 0) else "") + "）",
             f"- 提交 {len(record['submissions'])} 次，本地检验 {len(record['evaluations'])} 次"
             + (f"；起始程序（模板）本地 {_signed(start_local, 4)}"
                if isinstance(start_local := ((record.get("start") or {}).get("local") or {}).get("score"), float)
                else "")
             + ("；触发预算救援" if finished.get("rescue_triggered") else "")
             + ("；触发审计钩子" if finished.get("hook_fired") else "")]
    if not materialized:
        lines.append(
            f"- 物化状态：`unmaterialized`（超出单次会话物化上限 {MAX_MATERIALIZED_EPISODES}，"
            "仅保留结构化摘要，未解压提交代码与会话记录）"
        )
    lines.append("")
    if scored:
        low, high = scored.get("interval") or [None, None]
        references = "、".join(f"{name} {_signed(value)}" for name, value in (scored.get("references") or {}).items())
        source = ("自动快照（没有被接受的提交）" if scored.get("auto") else
                  f"第 {scored.get('n')} 次本地检验（自动保底提升）" if scored.get("auto_ratchet") else
                  f"起始程序（没有被接受的提交在本地比它高 {record.get('replace_margin')} 以上）" if scored.get("start")
                  else f"第 {scored.get('n')} 次提交")
        rejudged_note = (f"（首次裁判 {scored['rejudged'].get('status')}，复判确认）"
                         if isinstance(scored.get("rejudged"), dict) else "")
        local = (((record.get("start") or {}).get("local") or {}) if scored.get("start") else
                 next((item.get("local") or {} for item in record.get("evaluations") or ()
                       if item.get("n") == scored.get("n")), {}) if scored.get("auto_ratchet") else
                 next((item.get("local") or {} for item in record["submissions"]
                       if item.get("n") == scored.get("n")), {}))
        raw_local_cells = local.get("cells")
        if isinstance(raw_local_cells, dict):
            local_cells = raw_local_cells
        elif isinstance(raw_local_cells, list):
            local_cells = {str(c.get("cell")): c for c in raw_local_cells if isinstance(c, dict) and c.get("cell")}
        else:
            local_cells = {}
        lines += [f"## 隐藏期成绩（model_selection，{scored.get('origins')} 个起点）", "",
                  f"总分 **{_signed(scored.get('score'), 4)}**，95% 区间 [{_signed(low)}, {_signed(high)}]，"
                  f"覆盖率 {_number(scored.get('coverage'), '.0%')}，程序状态 {scored.get('status')}{rejudged_note}，"
                  f"评分程序：{source}。",
                  f"同一批起点上的参考（宿主内置方法，只用拟合期拟合）：{references}。", ""]
        if not score_usable(scored.get("status"), scored.get("rejudged")):
            lines += [f"注意：本回合裁判状态为 `{scored.get('status')}` 且未经复判确认（可能由本机高负载导致），"
                      "该分数不计入版本比较与证据总览均值。", ""]
        lines += ["| 格 | 隐藏期技能 | 本地技能 | RMSE | 基线 RMSE |", "|---|---|---|---|---|"]
        for cell in scored.get("cells") or []:
            # a cell without a single forecast (a program cut off early) has no RMSE: null in the ledger
            cell_key = cell.get("cell")
            loc_cell = local_cells.get(cell_key) if isinstance(local_cells, dict) else None
            loc_skill = loc_cell.get("skill") if isinstance(loc_cell, dict) else None
            lines.append(f"| {cell_key} | {_signed(cell.get('skill'))} | {_signed(loc_skill)} | "
                         f"{_number(cell.get('rmse'), '.4g')} | {_number(cell.get('baseline_rmse'), '.4g')} |")
        if (scored.get("cells") and all(is_finite(cell.get("skill")) and abs(cell["skill"]) < 1e-9
                                        for cell in scored["cells"])
                and abs(local.get("score") or 0.0) > 1e-9):
            # 2026-11-01: a program at +0.105 on the local check forecast the baseline exactly in the hidden period
            lines += ["", f"注意：隐藏期每一格的预报都和朴素基线完全相同（技能恰好为 0），而同一程序在本地检验期上是 "
                          f"{_signed(local['score'], 4)}。它在隐藏期之前的全部数据上拟合时关掉了所有修正，"
                          "多半是启用门槛或回退条件在更长、更新的拟合数据上不再通过。"]
        if scored.get("errors"):
            first = "（只记了前 20 条）" if len(scored["errors"]) >= 20 else ""
            lines += ["", f"程序在隐藏期上报错{first}：{error_kinds(scored['errors'])}。这里只给错误类型和次数："
                          "错误信息是程序读着隐藏期的数据写的，可能带有隐藏期的数值，所以不给出。"
                          "要看具体信息，在本地检验期上运行同一个程序（check_candidate、screen_templates）。"]
        lines.append("")
    timeline = sorted([("检验", item) for item in record["evaluations"]] + [("提交", item) for item in
                                                                             record["submissions"]],
                      key=lambda pair: pair[1]["at"])
    if timeline:
        lines += ["## 时间线（本地检验期 calibration_uq）", "", "| 分钟 | 动作 | 本地总分 | 状态 | 说明 |",
                  "|---|---|---|---|---|"]
        for action, item in timeline:
            local = item.get("local") or {}
            sel = item.get("local_selection") or {}
            accepted = "" if action == "检验" else (
                "，未接受" if not item.get("accepted") else
                "，已接受，不替换起始程序" if item.get("replaces_start") is False else "，已接受")
            pre_d = sel.get("pre_delta")
            pre_tag = f"（早折 {_signed(pre_d, 4)}）" if isinstance(pre_d, (int, float)) else ""
            reused = " [复用缓存]" if sel.get("reused_local") else ""
            note = _clip(item.get("note", ""), 200).replace("|", "/").replace("\n", " ")
            lines.append(f"| {_minutes(item['at'], record['started_at'])} | {action}{accepted}{reused} | "
                         f"{_signed(local.get('score'), 4)}{pre_tag} | {local.get('status', '')} | {note} |")
        lines.append("")
    if record["notes"]:
        lines += ["## 智能体的笔记", ""]
        for note in record["notes"]:
            sources = f"（来源：{'；'.join(note.get('sources') or [])}）" if note.get("sources") else ""
            lines.append(f"- [{note.get('kind')}] {_clip(note.get('text', ''), NOTE_LIMIT)}{sources}")
        lines.append("")
    if record["questions"]:
        lines += ["## 给专家的问题", "", *[f"- {_clip(item.get('question', ''), 600)}" for item in record["questions"]],
                  ""]
    activity = finished.get("activity") or {}
    if activity:
        tools = "、".join(f"{name} {count}" for name, count in (activity.get("tool_calls") or {}).items())
        lines += ["## 工具使用", "", f"- 调用：{tools or '无'}", f"- 子智能体：{activity.get('subagents', 0)} 个"]
        queries = activity.get("web_queries") or []
        if queries:
            lines.append(f"- 网页搜索：{'；'.join(_clip(str(query), 120) for query in queries[:20])}")
        lines.append("")
    if finished.get("final_text"):
        lines += ["## 最终回复（智能体）", "", _clip(finished["final_text"], FINAL_REPORT_LIMIT), ""]
    return "\n".join(lines)


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _cell_order(key: str) -> tuple[str, int]:
    target, _, horizon = key.rpartition("@")
    return (target, int(horizon)) if horizon.isdigit() else (key, 0)


REPLACEMENT_LINES = 12  # episodes whose submission replaced the template, listed worst first
SCISSORS_MIN_TEMPLATE_GAIN = 0.005  # positive fixed-template gain threshold for template-vs-agent scissors warning
SCISSORS_MAX_OVER_TEMPLATE_DROP = -0.015  # sharp episode_over_template_gain drop threshold for scissors warning
SCISSORS_CAND_UNDER_TEMPLATE_TOL = 0.005  # candidate episodes must lag candidate template by > tol for eot-drop alarm


def _sorted_horizon_items(horizons: Mapping[Any, Any] | None) -> list[tuple[str, float]]:
    items: list[tuple[tuple[int, str, int], str, float]] = []
    for k, v in (horizons or {}).items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not is_finite(v):
            continue
        s = str(k).strip()
        if s.isdigit() and int(s) > 0:
            items.append(((0, "", int(s)), s, float(v)))
        else:
            unit, sep, h_str = s.partition(":")
            if sep and unit and h_str.isdigit() and int(h_str) > 0:
                items.append(((1, unit, int(h_str)), s, float(v)))
    items.sort(key=lambda item: item[0])
    return [(label, val) for _, label, val in items]


def _template_crash_masks(
    comparison: Mapping[str, Any],
    *,
    crash_threshold: float = TEMPLATE_TASK_CRASH_THRESHOLD,
    mask_gap: float = 0.03,
) -> list[tuple[str, float, float, float]]:
    """Detect reverse scissors where episode rewrites masked a severe per-task template crash.

    Returns ``[(task_id, template_gain, episode_gain, ep_minus_tpl_gain), ...]`` sorted worst-first.
    """

    masked: list[tuple[str, float, float, float]] = []
    for task_id, trow in sorted((comparison.get("tasks") or {}).items()):
        if not isinstance(trow, Mapping):
            continue
        t_gain = finite_float(trow.get("template_gain"))
        e_gain = finite_float(trow.get("episode_gain"))
        if t_gain is None or e_gain is None:
            continue
        gap = e_gain - t_gain
        if t_gain < crash_threshold and (gap >= mask_gap or e_gain >= -0.005):
            masked.append((str(task_id), t_gain, e_gain, gap))
    masked.sort(key=lambda row: (row[1], -row[3], row[0]))
    return masked


def _arm_task_abs_scores(
    arms: Mapping[str, Any] | None,
    candidate_name: str | None,
    task_id: str,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Extract ``(tpl_i, tpl_c, ep_i, ep_c)`` for one task from ``template_attribution['arms']``."""

    if not isinstance(arms, Mapping) or not candidate_name:
        return None, None, None, None
    inc_arm = arms.get("incumbent")
    cand_arm = arms.get(candidate_name)
    if not isinstance(inc_arm, Mapping) or not isinstance(cand_arm, Mapping):
        return None, None, None, None
    inc_row = (inc_arm.get("tasks") or {}).get(task_id)
    cand_row = (cand_arm.get("tasks") or {}).get(task_id)
    if not isinstance(inc_row, Mapping) or not isinstance(cand_row, Mapping):
        return None, None, None, None

    def _row_tpl_ep(row: Mapping[str, Any]) -> tuple[float | None, float | None]:
        tpl_obj = row.get("template")
        tpl: float | None = None
        if isinstance(tpl_obj, Mapping) and tpl_obj.get("status") in (None, "ok"):
            tpl = finite_float(tpl_obj.get("score"))
        ep = finite_float(row.get("episode_mean"))
        if ep is None and tpl is not None:
            eot = finite_float(row.get("episode_over_template"))
            if eot is not None:
                ep = tpl + eot
        return tpl, ep

    tpl_i, ep_i = _row_tpl_ep(inc_row)
    tpl_c, ep_c = _row_tpl_ep(cand_row)
    return tpl_i, tpl_c, ep_i, ep_c


def _comparison_mean_abs_scores(
    comparison: Mapping[str, Any],
    arms: Mapping[str, Any] | None,
    candidate_name: str | None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute matched-task means ``(tpl_i, tpl_c, ep_i, ep_c)`` from ``arms``."""

    if not isinstance(arms, Mapping) or not candidate_name:
        return None, None, None, None
    tids = list((comparison.get("tasks") or {}).keys())
    if not tids:
        return None, None, None, None
    ti_vals: list[float] = []
    tc_vals: list[float] = []
    ei_vals: list[float] = []
    ec_vals: list[float] = []
    for tid in tids:
        ti, tc, ei, ec = _arm_task_abs_scores(arms, candidate_name, str(tid))
        if ti is not None and tc is not None:
            ti_vals.append(ti)
            tc_vals.append(tc)
        if ei is not None and ec is not None:
            ei_vals.append(ei)
            ec_vals.append(ec)
    return (
        _mean(ti_vals),
        _mean(tc_vals),
        _mean(ei_vals),
        _mean(ec_vals),
    )


def _scissors_divergences(
    comparison: Mapping[str, Any],
    *,
    arms: Mapping[str, Any] | None = None,
    candidate_name: str | None = None,
) -> tuple[list[tuple[str, float, float | None, float | None]], bool]:
    """Detect genuine template-vs-agent scissors divergence on per-task rows (and matched-task mean).

    Requires actual candidate degradation (``ep_c < ep_i`` or ``ep_c < tpl_c - tol``) and suppresses
    ``Δ(ep - tpl)`` alarms when the incumbent starts from a naive/weak template (``tpl_i <= WEAK_START_THRESHOLD``),
    eliminating false positives when a strong candidate beats both the incumbent and its own template.
    """

    def _is_true_scissors(
        t_gain: float | None,
        e_gain: float | None,
        eot_gain: float | None,
        tpl_i: float | None,
        tpl_c: float | None,
        ep_i: float | None,
        ep_c: float | None,
    ) -> bool:
        if t_gain is None or t_gain <= SCISSORS_MIN_TEMPLATE_GAIN:
            return False
        cand_below_inc = (
            (ep_c is not None and ep_i is not None and ep_c < ep_i - 1e-9)
            or (ep_c is None and e_gain is not None and e_gain < 0.0)
        )
        if cand_below_inc:
            return True
        if eot_gain is None or eot_gain > SCISSORS_MAX_OVER_TEMPLATE_DROP:
            return False
        # Suppress Δ(ep - tpl) alarms when incumbent is a weak/naive start (e.g. seed tpl=0.0).
        if tpl_i is not None and tpl_i <= WEAK_START_THRESHOLD + 1e-9:
            return False
        # When absolute candidate scores are known, require actual candidate episode degradation below
        # its own fixed template rather than firing solely because the incumbent had a larger ep-tpl gap.
        if ep_c is not None and tpl_c is not None:
            return bool(ep_c < tpl_c - SCISSORS_CAND_UNDER_TEMPLATE_TOL)
        return True

    affected: list[tuple[str, float, float | None, float | None]] = []
    for task_id, trow in sorted((comparison.get("tasks") or {}).items()):
        if not isinstance(trow, Mapping):
            continue
        t_gain = finite_float(trow.get("template_gain"))
        e_gain = finite_float(trow.get("episode_gain"))
        eot_gain = finite_float(trow.get("episode_over_template_gain"))
        tpl_i, tpl_c, ep_i, ep_c = _arm_task_abs_scores(arms, candidate_name, str(task_id))
        if _is_true_scissors(t_gain, e_gain, eot_gain, tpl_i, tpl_c, ep_i, ep_c):
            assert t_gain is not None
            affected.append((str(task_id), t_gain, e_gain, eot_gain))
    affected.sort(
        key=lambda row: (row[3] if row[3] is not None else 0.0, row[2] if row[2] is not None else 0.0, row[0])
    )
    mean = comparison.get("mean_on_matched_tasks") or {}
    m_tpl = finite_float(mean.get("template_gain"))
    m_ep = finite_float(mean.get("episode_gain"))
    m_eot = finite_float(mean.get("episode_over_template_gain"))
    m_ti, m_tc, m_ei, m_ec = _comparison_mean_abs_scores(comparison, arms, candidate_name)
    mean_triggered = _is_true_scissors(m_tpl, m_ep, m_eot, m_ti, m_tc, m_ei, m_ec)
    return affected, mean_triggered


def _attribution_rows(attribution: dict[str, Any], round_: dict[str, Any], records: dict[str, dict[str, Any]],
                      names: dict[str, str]) -> list[str]:
    """Per version and task: the fixed template's score, how far the episodes ended above it, how many replicates
    scored and how many kept the template; then every episode whose submission replaced the template, its local
    gain against the template next to its hidden-stage one. The baseline round has no comparison, so without these
    rows its diagnostic read only "matched 5/8" (2026-11-18 review), and the evolver never saw that the three
    submissions that replaced the template were each worse on the hidden stage."""

    arms = attribution.get("arms") or {}
    if not arms:
        return []
    rows = [row for arm in arms.values() for row in arm["tasks"].values()]
    expected = attribution.get("expected_episodes")
    planned = f"/{len(rows) * expected}" if isinstance(expected, int) else ""
    lines = ["", f"有成绩的重复回合 {sum(row.get('episode_count', 0) for row in rows)}{planned}"
                 "（服务故障或中断的回合不算）。",
             "", "| 版本 | 任务 | 固定模板 | 回合均分 − 模板 | 有成绩的重复 | 其中按模板评分 |",
             "|---|---|---|---|---|---|"]
    templates: dict[tuple[str, str], float] = {}
    for label, arm in arms.items():
        version = f"{label} `{str(arm.get('harness') or '')[:12]}`" if label != "incumbent" else "在任"
        for task, row in arm["tasks"].items():
            reference = row.get("template") or {}
            if reference.get("status") == "ok" and isinstance(reference.get("score"), (int, float)):
                templates[(label, task)] = reference["score"]
            template = _signed(reference.get("score"), 4) if reference.get("status") == "ok" else \
                f"–（{reference.get('status', '无')}）"
            gain = _signed(row.get("episode_over_template"), 4) if row.get("episode_over_template") is not None \
                else "–"
            lines.append(f"| {version} | `{task}` | {template} | {gain} | {row.get('episode_count', 0)}/"
                         f"{expected if isinstance(expected, int) else '?'} | {row.get('scored_start_count', 0)} |")
    replaced = []
    for entry in round_.get("episodes") or []:
        record = records.get(entry.get("episode") or "") or {}
        scored = record.get("scored") or {}
        label = "incumbent" if entry.get("role") == "incumbent" else entry.get("candidate")
        template = templates.get((label, entry.get("task")))
        if (not _entry_scored_usable(entry, scored) or scored.get("start")
                or (scored.get("auto") and not scored.get("auto_ratchet"))
                or type(scored.get("n")) is not int or template is None
                or not isinstance(scored.get("score"), (int, float))):
            continue
        ratchet = bool(scored.get("auto_ratchet"))
        source_pool = (record.get("evaluations") or []) if ratchet else (record.get("submissions") or [])
        submission = next((item for item in source_pool if item.get("n") == scored["n"]), {})
        local = (submission.get("local_selection") or {}).get("delta")
        if not isinstance(local, (int, float)):
            start = ((record.get("start") or {}).get("local") or {}).get("score")
            score = (submission.get("local") or {}).get("score")
            local = score - start if isinstance(score, (int, float)) and isinstance(start, (int, float)) else None
        replaced.append((scored["score"] - template, entry, scored["n"], local, ratchet))
    if replaced:
        replaced.sort(key=lambda item: item[0])
        worse = sum(1 for hidden, *_ in replaced if hidden < 0)
        lines += ["", f"提交替换了模板的回合 {len(replaced)} 个：隐藏期上比模板好 {len(replaced) - worse} 个、"
                      f"差 {worse} 个，平均 {_signed(_mean([hidden for hidden, *_ in replaced]), 4)}。从最差的开始列出"
                      "（本地增益是这次提交在本地检验期上相对模板的增益）："]
        for hidden, entry, number, local, ratchet in replaced[:REPLACEMENT_LINES]:
            version = "在任" if entry.get("role") == "incumbent" else f"候选 {entry.get('candidate')}"
            what = f"第 {number} 次本地检验（自动保底）" if ratchet else f"第 {number} 次提交"
            lines.append(f"- {version} `{entry.get('task')}` 重复 {entry.get('replicate', 0)}"
                         f"（`{entry.get('episode')}`）：{what}，本地 {_signed(local, 4)} → "
                         f"隐藏期 {_signed(hidden, 4)}")
        if len(replaced) > REPLACEMENT_LINES:
            lines.append(f"- 另有 {len(replaced) - REPLACEMENT_LINES} 个，见各回合的 summary.md。")
    return lines


def _note_dedup_key(note: Mapping[str, Any]) -> tuple[str, str, str]:
    """Stable deduplication key for evolver notes across bootstrap steps and rounds."""

    return (
        str(note.get("at") or "").strip(),
        str(note.get("kind") or "").strip(),
        str(note.get("text") or "").strip(),
    )


def _collect_unmerged_bootstrap_notes(view: Mapping[str, Any]) -> list[tuple[int, Mapping[str, Any]]]:
    """Collect deduplicated bootstrap-step evolver notes not already copied into any Gen >= 1 round."""

    seen_exact: set[tuple[str, str, str]] = set()
    seen_content: set[tuple[str, str]] = set()
    for round_ in view.get("rounds") or ():
        if not isinstance(round_, Mapping) or int(round_.get("generation") or 0) <= 0:
            continue
        for note in round_.get("notes") or ():
            if not isinstance(note, Mapping):
                continue
            exact_k = _note_dedup_key(note)
            if exact_k[2]:
                seen_exact.add(exact_k)
                seen_content.add((exact_k[1], exact_k[2]))
    collected: list[tuple[int, Mapping[str, Any]]] = []
    for idx, step in enumerate(view.get("bootstrap_steps") or (), start=1):
        if not isinstance(step, Mapping):
            continue
        raw_step = step.get("step")
        step_num = int(raw_step) if isinstance(raw_step, (int, float)) and not isinstance(raw_step, bool) else idx
        for note in step.get("notes") or ():
            if not isinstance(note, Mapping):
                continue
            exact_k = _note_dedup_key(note)
            if not exact_k[2]:
                continue
            content_k = (exact_k[1], exact_k[2])
            if exact_k in seen_exact or content_k in seen_content:
                continue
            seen_exact.add(exact_k)
            seen_content.add(content_k)
            collected.append((step_num, note))
    return collected


def _render_bootstrap_notes_lines(view: Mapping[str, Any]) -> list[str]:
    """Render non-graduated bootstrap evolver notes once with explicit ``冷启动 Step k`` labels."""

    boot_notes = _collect_unmerged_bootstrap_notes(view)
    if not boot_notes:
        return []
    lines = [
        "## 冷启动阶段评审笔记（Bootstrap，未晋级保留）",
        "",
        "以下笔记来自冷启动（Bootstrap）探索会话，虽未直接晋级为第 1 代起点，"
        "但记录了已实证的领域陷阱与负结果，后续代数请直接参考以免重复试错：",
        "",
    ]
    for step_num, note in boot_notes:
        raw_text = str(note.get("text") or "")
        kind = str(note.get("kind") or "note")
        lines.append(f"- [冷启动 Step {step_num}] [{kind}] {_clip(raw_text, NOTE_LIMIT)}")
    return lines


def overview(view: dict[str, Any], records: dict[str, dict[str, Any]], tasks: Sequence[str],
             names: dict[str, str], ensembles: dict[str, dict[str, dict[str, Any]]] | None = None) -> str:
    """Scores of every version on every training task, its episodes' averaged forecasts (``ensembles``, see
    ``evolution.ensemble``) and the last round's comparisons."""

    scores: dict[str, dict[str, list[float]]] = {}
    cells: dict[str, dict[str, dict[str, list[float]]]] = {}
    fast_cells: dict[str, dict[str, dict[str, list[float]]]] = {}
    kept: dict[str, list[int]] = {}  # harness -> [scored on the starting program, episodes that had one]
    templates: dict[str, dict[str, float]] = {}  # harness -> task -> its template judged on the fast track
    unconfirmed_judge = 0
    seen_eps: set[str] = set()
    done_rounds = _completed_rounds(view)
    for round_ in done_rounds:
        for item in round_episodes(round_):
            if is_same_run_reuse(item):
                continue
            if item.get("fast_track"):
                if (item.get("status") == "finished" and isinstance(item.get("score"), (int, float))
                        and score_usable(item.get("score_status"), item.get("score_rejudged"))):
                    templates.setdefault(item["harness"], {})[item["task"]] = float(item["score"])
                    for cell in item.get("cells") or ():
                        if isinstance(cell, Mapping) and cell.get("cell") and is_finite(cell.get("skill")):
                            fast_cells.setdefault(item["harness"], {}).setdefault(item["task"], {}).setdefault(
                                str(cell["cell"]), []
                            ).append(float(cell["skill"]))
                continue
            ep_id = item.get("episode") or ""
            if ep_id and ep_id in seen_eps:
                continue
            if ep_id:
                seen_eps.add(ep_id)
            record = records.get(ep_id)
            scored = (record or {}).get("scored")
            if not scored or item.get("status") not in SCORED_STATUSES or not is_finite(scored.get("score")):
                continue
            if not _entry_scored_usable(item, scored):
                unconfirmed_judge += 1
                continue
            scores.setdefault(item["harness"], {}).setdefault(item["task"], []).append(scored["score"])
            if (record or {}).get("start"):
                counts = kept.setdefault(item["harness"], [0, 0])
                counts[0] += bool(scored.get("start"))
                counts[1] += 1
            for cell in scored.get("cells") or ():
                if is_finite(cell.get("skill")):  # null: the cell had no forecast
                    cells.setdefault(item["harness"], {}).setdefault(item["task"], {}).setdefault(
                        cell["cell"], []).append(cell["skill"])
    incumbent = view["incumbent"]
    frontier_items = [item for item in (view.get("frontier") or ()) if isinstance(item, Mapping) and item.get("digest")]
    frontier_note = ""
    if len(frontier_items) > 1:
        f_bits = []
        for idx_f, item in enumerate(frontier_items):
            lbl = str(item.get("label") or str(item["digest"])[:12])
            sc = finite_float(item.get("score"))
            dl = finite_float(item.get("delta"))
            sc_s = f" {_signed(sc, 3)}" if sc is not None else ""
            dl_s = f" (Δ{_signed(dl, 3)})" if idx_f > 0 and dl is not None else ""
            f_bits.append(f"`{lbl}` `{str(item['digest'])[:8]}`{sc_s}{dl_s}")
        frontier_note = f"\n当前活跃 Top-{len(frontier_items)} 精英束：{'、'.join(f_bits)}。"
    lines = ["# 证据总览", "",
             f"在任版本：{names.get(incumbent, '')} `{incumbent[:12]}`。"
             "表中是训练任务上隐藏期（model_selection）的总分，括号里是回合数；多个回合时给出均值和最小–最大。"
             + frontier_note, "",
             "| 版本 | " + " | ".join(f"`{task}`" for task in tasks) + " | 平均 |",
             "|---|" + "---|" * (len(tasks) + 1)]
    def _bound_version_keys(keys: list[str]) -> tuple[list[str], int]:
        if len(keys) <= MAX_OVERVIEW_VERSIONS:
            return keys, 0
        kept_keys = [k for k in keys if k == incumbent]
        others = [k for k in keys if k != incumbent]
        tail_n = max(0, MAX_OVERVIEW_VERSIONS - len(kept_keys))
        selected_set = set(kept_keys) | set(others[-tail_n:] if tail_n > 0 else ())
        ordered = [k for k in keys if k in selected_set]
        return ordered, len(keys) - len(ordered)

    score_keys, omitted_scores = _bound_version_keys(list(scores.keys()))
    for harness in score_keys:
        by_task = scores[harness]
        row, means = [], []
        for task in tasks:
            values = by_task.get(task, [])
            if not values:
                row.append("–")
                continue
            means.append(float(np.mean(values)))
            spread = f" [{_signed(min(values))}, {_signed(max(values))}]" if len(values) > 1 else ""
            row.append(f"{_signed(np.mean(values))} ({len(values)}){spread}")
        mark = "（在任）" if harness == incumbent else ""
        lines.append(f"| {names.get(harness, '')} `{harness[:12]}`{mark} | " + " | ".join(row)
                     + f" | {_signed(_mean(means))} |")
    if omitted_scores > 0:
        lines += ["", f"注：已保留在任与近期 {len(score_keys)} 个版本（另有 {omitted_scores} 个较早版本略去）。"]
    if unconfirmed_judge:
        lines += [
            "",
            f"注：另有 {unconfirmed_judge} 个回合因裁判超时或崩溃且未经复判确认，已排除出上表均值与逐格统计。",
        ]
    if templates:
        lines += ["", "## 模板直评（快速通道）", "",
                  "这些版本的模板在隐藏期上各评了一次，没有跑智能体回合（候选只改模板、智能体多数保留模板时，"
                  "这一代或这一接力阶段走快速通道）。分数是模板本身的成绩，不算进上表的回合。", "",
                  "| 版本 | " + " | ".join(f"`{task}`" for task in tasks) + " | 平均 |",
                  "|---|" + "---|" * (len(tasks) + 1)]
        tpl_keys, omitted_tpls = _bound_version_keys(list(templates.keys()))
        for harness in tpl_keys:
            by_task = templates[harness]
            row = [_signed(by_task[task]) if task in by_task else "–" for task in tasks]
            mark = "（在任）" if harness == incumbent else ""
            lines.append(f"| {names.get(harness, '')} `{harness[:12]}`{mark} | " + " | ".join(row)
                         + f" | {_signed(_mean([by_task[task] for task in tasks if task in by_task]))} |")
        if omitted_tpls > 0:
            lines += [
                "",
                f"注：模板直评表已保留在任与近期 {len(tpl_keys)} 个版本（另有 {omitted_tpls} 个较早版本略去）。",
            ]
    if kept:
        policy = (view.get("config") or {}).get("local_selection") or DEFAULT_LOCAL_SELECTION
        kept_keys, _ = _bound_version_keys(list(kept.keys()))
        kept_txt = "；".join(
            f"{names.get(harness, '')} `{harness[:12]}` {kept[harness][0]}/{kept[harness][1]}"
            for harness in kept_keys
        )
        lines += [
            "",
            f"回合评分用哪个程序（`{policy}`）：{selection_rule_text(policy)}按模板评分的回合：{kept_txt}。",
        ]
    measured = [round_ for round_ in done_rounds if round_.get("template_attribution")]
    usable_measured = [
        round_ for round_ in measured
        if (round_.get("template_attribution") or {}).get("status") in ("complete", "partial")
    ]
    if measured:
        round_ = usable_measured[-1] if usable_measured else measured[-1]
        attribution = round_["template_attribution"]
        lines += ["", f"## 第 {round_['generation']} 代的起始模板与提交表现", "",
                  "固定模板和各回合提交在相同的开发期预测起点评分。回合超出模板的分差含候选选择与运行波动，"
                  "仅作诊断。"]
        if attribution.get("status") == "error":
            lines.append("本代诊断未能完成。")
        else:
            lines.append(f"匹配 {attribution['matched_arm_tasks']}/{attribution['expected_arm_tasks']} "
                         "个版本与任务组合（版本在任务上的全部重复回合都有成绩、模板有稳定参考时才算匹配）。")
            attr_arms = attribution.get("arms")
            for name, comparison in attribution.get("comparisons", {}).items():
                mean = comparison["mean_on_matched_tasks"]
                m_ti, m_tc, m_ei, m_ec = _comparison_mean_abs_scores(comparison, attr_arms, name)
                ep_abs = (
                    f"（绝对值 {_signed(m_ei, 4)} → {_signed(m_ec, 4)}）"
                    if (m_ei is not None and m_ec is not None)
                    else ""
                )
                tpl_abs = (
                    f"（绝对值 {_signed(m_ti, 4)} → {_signed(m_tc, 4)}）"
                    if (m_ti is not None and m_tc is not None)
                    else ""
                )
                lines.append(f"- 候选 {name} 的回合分差 {_signed(mean['episode_gain'], 4)}{ep_abs}，其中模板分差 "
                             f"{_signed(mean['template_gain'], 4)}{tpl_abs}，相对各自模板的回合增益差 "
                             f"{_signed(mean['episode_over_template_gain'], 4)}。"
                             f"匹配任务 {comparison['matched_tasks']}/{comparison['expected_tasks']}。")
                scissors_tasks, scissors_mean = _scissors_divergences(
                    comparison, arms=attr_arms, candidate_name=name
                )
                if scissors_tasks:
                    task_parts: list[str] = []
                    for tid, tg, eg, eot in scissors_tasks:
                        tti, ttc, tei, tec = _arm_task_abs_scores(attr_arms, name, tid)
                        t_abs = (
                            f" [{_signed(tti, 4)}→{_signed(ttc, 4)}]"
                            if (tti is not None and ttc is not None)
                            else ""
                        )
                        e_abs = (
                            f" [{_signed(tei, 4)}→{_signed(tec, 4)}]"
                            if (tei is not None and tec is not None)
                            else ""
                        )
                        task_parts.append(
                            f"`{tid}`（模板 {_signed(tg, 4)}{t_abs} / 回合 {_signed(eg, 4)}{e_abs}"
                            f" / 回合−模板差 {_signed(eot, 4)}）"
                        )
                    task_bits = "；".join(task_parts)
                    lines.append(
                        f"- **⚠ 剪刀差告警**（候选 {name}）：固定模板正向提升但智能体回合反向回撤或低于自身模板，"
                        f"受影响任务：{task_bits}。"
                    )
                elif scissors_mean:
                    lines.append(
                        f"- **⚠ 剪刀差告警**（候选 {name}）：固定模板均值 "
                        f"{_signed(mean['template_gain'], 4)}{tpl_abs} 为正，"
                        f"但回合分差 {_signed(mean['episode_gain'], 4)}{ep_abs} / 相对模板增益差 "
                        f"{_signed(mean['episode_over_template_gain'], 4)} 出现反向拖累。"
                    )
                masked_tasks = _template_crash_masks(comparison)
                if masked_tasks:
                    mask_bits = "；".join(
                        f"`{tid}`（模板 Δ {_signed(tg, 4)} vs 回合 Δ {_signed(eg, 4)}，回合掩盖差 {_signed(gap, 4)}）"
                        for tid, tg, eg, gap in masked_tasks
                    )
                    lines.append(
                        f"- **⚠ 模板崩塌被回合改写掩盖**（候选 {name}）：固定模板单任务严重退化（< -0.03），"
                        f"但智能体回合重写掩盖了该崩塌：{mask_bits}。"
                    )
            for name, arm in attribution.get("arms", {}).items():
                drift = [task for task, row in arm["tasks"].items() if row["template"]["status"] == "drift"]
                if drift:
                    lines.append(f"- {name} 的固定模板在 {', '.join(drift)} 产生不同预测，该处缺少稳定参考。")
            lines += _attribution_rows(attribution, round_, records, names)
        if len(usable_measured) > 1:
            recent_measured = usable_measured[-3:]
            lines += [
                "",
                f"### 近 {len(recent_measured)} 代模板与回合归因摘要",
                "",
                "| 代 | 候选 | 模板分差 | 回合分差 | 相对模板增益差 | 匹配任务 | 剪刀差告警 |",
                "|---:|---|---:|---:|---:|---:|---|",
            ]
            for m_round in recent_measured:
                m_attr = m_round.get("template_attribution") or {}
                m_gen = m_round.get("generation")
                m_comps = m_attr.get("comparisons") or {}
                if m_comps:
                    m_arms = m_attr.get("arms")
                    for cname, comp in m_comps.items():
                        cmean = comp.get("mean_on_matched_tasks") or {}
                        mti, mtc, mei, mec = _comparison_mean_abs_scores(comp, m_arms, cname)
                        sc_tasks, sc_mean = _scissors_divergences(comp, arms=m_arms, candidate_name=cname)
                        m_masks = _template_crash_masks(comp)
                        flag_bits: list[str] = []
                        if sc_tasks:
                            flag_bits.append(f"⚠ 正向模板被抵消({len(sc_tasks)}任务)")
                        elif sc_mean:
                            flag_bits.append("⚠ 正向模板被抵消(均值)")
                        if m_masks:
                            flag_bits.append(f"⚠ 模板崩塌被回合掩盖({len(m_masks)}任务)")
                        sc_flag = "；".join(flag_bits) if flag_bits else "否"
                        tpl_cell = _signed(cmean.get("template_gain"), 4) + (
                            f" ({_signed(mti, 3)}→{_signed(mtc, 3)})"
                            if (mti is not None and mtc is not None)
                            else ""
                        )
                        ep_cell = _signed(cmean.get("episode_gain"), 4) + (
                            f" ({_signed(mei, 3)}→{_signed(mec, 3)})"
                            if (mei is not None and mec is not None)
                            else ""
                        )
                        lines.append(
                            f"| g{m_gen} | `{cname}` | {tpl_cell} | "
                            f"{ep_cell} | "
                            f"{_signed(cmean.get('episode_over_template_gain'), 4)} | "
                            f"{comp.get('matched_tasks', 0)}/{comp.get('expected_tasks', 0)} | {sc_flag} |"
                        )
                else:
                    inc_tasks = ((m_attr.get("arms") or {}).get("incumbent") or {}).get("tasks") or {}
                    tpl_vals = [
                        float((row.get("template") or {}).get("score"))
                        for row in inc_tasks.values()
                        if isinstance(row, Mapping)
                        and (row.get("template") or {}).get("status") == "ok"
                        and finite_float((row.get("template") or {}).get("score")) is not None
                    ]
                    eot_vals = [
                        float(row["episode_over_template"])
                        for row in inc_tasks.values()
                        if isinstance(row, Mapping) and finite_float(row.get("episode_over_template")) is not None
                    ]
                    lines.append(
                        f"| g{m_gen} | 在任基线 | 模板均分 {_signed(_mean(tpl_vals), 4)} | – | "
                        f"回合−模板 {_signed(_mean(eot_vals), 4)} | "
                        f"{m_attr.get('matched_arm_tasks', 0)}/{m_attr.get('expected_arm_tasks', 0)} | 否 |"
                    )
    inc_cell_map = cells.get(incumbent) or fast_cells.get(incumbent)
    if inc_cell_map:
        cell_title = (
            "## 在任版本的逐格技能（各回合均值）"
            if incumbent in cells
            else "## 在任版本的逐格技能（模板直评）"
        )
        keys = sorted({key for by_cell in inc_cell_map.values() for key in by_cell}, key=_cell_order)
        header = "| 格 | " + " | ".join(f"`{task}`" for task in tasks) + " |"
        lines += ["", cell_title, "", header, "|---|" + "---|" * len(tasks)]
        for key in keys:
            values = [_mean(inc_cell_map.get(task, {}).get(key, [])) for task in tasks]
            lines.append(f"| {key} | " + " | ".join(_signed(value) for value in values) + " |")
    averaged = [harness for harness in scores if (ensembles or {}).get(harness)]
    if (ensembles or {}).get(EVERY):
        averaged.append(EVERY)
    if averaged:
        lines += ["", "## 平均各回合的预报", "",
                  "同一版本在同一任务上的几个回合各自写程序。把它们在隐藏期上的预报逐时刻平均后的总分，括号里是回合数和"
                  "这些回合各自的平均分；只用每个起点都有预报的回合，所以平均后高出的部分来自各回合误差中互相独立的部分。"
                  "采纳仍按单个回合比较。", "",
                  "| 版本 | " + " | ".join(f"`{task}`" for task in tasks) + " |", "|---|" + "---|" * len(tasks)]
        for harness in averaged:
            row = [f"{_signed(item['score'])}（{item['n']} 个，单个 {_signed(item['mean'])}"
                   + (f"，另有 {item['left_out']} 个缺预报未计入" if item.get("left_out") else "") + "）"
                   if (item := ensembles[harness].get(task)) else "–" for task in tasks]
            label_cell = "全部版本" if harness == EVERY else f"{names.get(harness, '')} `{harness[:12]}`"
            lines.append(f"| {label_cell} | " + " | ".join(row) + " |")
    finished = [round_ for round_ in done_rounds if int(round_.get("generation") or 0) > 0]
    if finished:
        last = finished[-1]
        reused_src = next(
            (e.get("reused_from_generation") for e in (last.get("episodes") or ())
             if e.get("reused") and e.get("reused_from_generation") is not None),
            None,
        )
        reused_note = f"（在任对照复用自第 {reused_src} 代）" if reused_src is not None else ""
        lines += ["", f"## 第 {last['generation']} 代的比较（候选 − 在任，训练任务）{reused_note}", ""]
        for candidate in last["candidates"]:
            decision = candidate.get("decision")
            if not decision:
                problems = "；".join(candidate.get("problems", []))
                lines.append(f"- 候选 {candidate['name']}：{candidate['status']}；{problems}")
                continue
            per_task = "；".join(f"`{item.get('task')}` {_signed(item.get('delta'))}"
                                for item in decision.get("tasks") or ())
            low, high = decision.get("interval") or (None, None)
            horizons = decision.get("horizons") or {}
            ordered_h = _sorted_horizon_items(horizons)
            per_horizon = "；各时距：" + "，".join(f"h={h} {_signed(val)}" for h, val in ordered_h) if ordered_h else ""
            groups = decision.get("groups") or {}
            per_group = ""
            if isinstance(groups, Mapping) and len(groups) >= 2:
                g_bits = [
                    f"`{g}` {_signed(info.get('delta'))}"
                    for g, info in sorted(groups.items())
                    if isinstance(info, Mapping) and is_finite(info.get("delta"))
                ]
                if g_bits:
                    per_group = "；各数据组：" + "，".join(g_bits)
            parent_tag = candidate.get("beam_parent_label") or str(candidate.get("beam_parent") or "")[:8]
            branch_tag = (
                f" [束分支 {candidate['beam_branch']}←{parent_tag}]"
                if candidate.get("beam_branch") is not None and candidate.get("beam_parent")
                else ""
            )
            lines.append(f"- 候选 {candidate['name']} `{str(candidate.get('digest') or '')[:12]}`{branch_tag}："
                         f"{candidate['status']}，Δ {_signed(decision.get('delta'), 4)}，"
                         f"区间 [{_signed(low)}, {_signed(high)}]，{decision.get('reason')}。"
                         f"各任务：{per_task}{per_horizon}{per_group}")
    boot_note_lines = _render_bootstrap_notes_lines(view)
    if boot_note_lines:
        lines += ["", *boot_note_lines]
    return _bound_utf8_markdown("\n".join(lines) + "\n", MAX_OVERVIEW_BYTES)


def lineage(view: dict[str, Any], prior: Sequence[dict[str, Any]] = ()) -> str:
    """How the incumbent came about, oldest adoption first: each adoption on its line in this run and in the
    ``prior`` runs (``related_runs``: training tasks all among this run's), with the gain that adopted it.

    Successive gains say whether the current family of changes is running out (on 2026-11-04 they had fallen from
    +0.075 to +0.014, +0.007 and +0.006 along one line). Runs with another training task are never read, and the
    independent verifications of a run are not shown: they cover holdout tasks and sealed periods."""

    adopted: dict[str, dict[str, Any]] = {}  # digest -> how it was adopted
    for other in (*prior, view):
        last = {}
        for round_ in _completed_rounds(other):
            last[round_["generation"]] = round_  # the attempt that counted
        for adoption in other.get("adoptions") or []:
            round_ = last.get(adoption["generation"]) or {}
            candidate = next((item for item in round_.get("candidates") or [] if item["name"] == adoption["name"]), {})
            tasks = (candidate.get("decision") or {}).get("tasks") or []
            adopted[adoption["digest"]] = {
                "run": other["run_id"], "current": other is view, "generation": adoption["generation"],
                "name": adoption["name"], "parent": round_.get("incumbent"), "delta": adoption.get("delta"),
                "better": sum(1 for item in tasks if (item.get("delta") or 0) > 0), "tasks": len(tasks),
                "summary": candidate.get("summary", "")}
    chain, digest = [], view["incumbent"]
    while digest in adopted and len(chain) < 12:
        chain.append((digest, adopted[digest]))
        digest = adopted[digest]["parent"]
    if not chain:
        return ""
    lines = ["## 在任版本的来历（采纳记录）", "",
             "在任版本一路被采纳的过程，最早的在前。增益是相对当时的在任版本、在那次运行的训练任务上算的。"
             "最近几次的增益越来越小、候选又多是调一两个参数时，见 `AGENTS.md`「增益越来越小时」。", "",
             "| 运行 | 代 | 采纳的版本 | 增益 | 更好的任务 | 摘要 |", "|---|---|---|---|---|---|"]
    for digest, item in reversed(chain):
        where = "本次" if item["current"] else f"`{item['run']}`"
        summary = " ".join(item["summary"].split())[:160].replace("|", "/")
        lines.append(f"| {where} | {item['generation']} | {item['name']} `{digest[:12]}` | "
                     f"{_signed(item['delta'], 4)} | {item['better']}/{item['tasks']} | {summary} |")
    return "\n".join(lines) + "\n"


def _archived(archived: Mapping[str, Any] | None) -> dict[str, str]:
    """Label -> digest of the versions copied into the evolver's ``archive/`` (values: harnesses or digests)."""

    return {label: getattr(item, "digest", item) for label, item in (archived or {}).items()}


def _extract_cell_skill_map(raw_cells: Any) -> dict[str, float]:
    """Parse per-cell hidden scores/deltas from either a list of cell dicts or a cell mapping."""

    out: dict[str, float] = {}
    if isinstance(raw_cells, Mapping):
        for raw_k, raw_v in raw_cells.items():
            ck = str(raw_k or "").strip()
            if not ck:
                continue
            if isinstance(raw_v, Mapping):
                val = finite_float(raw_v.get("objective", raw_v.get("skill", raw_v.get("delta"))))
            else:
                val = finite_float(raw_v)
            if val is not None:
                out[ck] = val
    elif isinstance(raw_cells, Sequence) and not isinstance(raw_cells, (str, bytes)):
        for item in raw_cells:
            if not isinstance(item, Mapping):
                continue
            ck = str(item.get("cell") or "").strip()
            if not ck:
                continue
            val = finite_float(item.get("objective", item.get("skill", item.get("delta"))))
            if val is not None:
                out[ck] = val
    return out


def _collect_archive_task_cell_intel(
    view: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate per-version hidden task scores, per-task per-cell hidden skills, record-holders, and regressions.

    Uses strictly training-task aggregate hidden-stage scores and per-cell skills already present in the run
    view and episode records (zero raw data or holdout/sealed access).
    """

    rec_map = records or {}
    incumbent = str(view.get("incumbent") or "")
    seed_info = view.get("seed") if isinstance(view.get("seed"), Mapping) else {}
    seed_digest = str(seed_info.get("digest") or "")
    if not incumbent and seed_digest:
        incumbent = seed_digest

    names_by_digest: dict[str, str] = {}
    if seed_digest:
        names_by_digest[seed_digest] = str(seed_info.get("name") or "seed")

    # Use canonical finished rounds so unfinished/aborted rounds never pollute task records or regressions.
    active_rounds: list[dict[str, Any]] = _completed_rounds(view)

    # 1) Collect per-harness per-task agent episode scores/cells strictly separate from fast-track replays
    agent_task_scores: dict[str, dict[str, list[float]]] = {}
    agent_cell_scores: dict[str, dict[str, dict[str, list[float]]]] = {}
    fast_task_scores: dict[str, dict[str, float]] = {}
    fast_cell_means: dict[str, dict[str, dict[str, float]]] = {}
    seen_eps: set[str] = set()
    for round_ in active_rounds:
        gen = int(round_.get("generation") or 0)
        for cand in round_.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            c_dig = str(cand.get("digest") or "")
            c_name = str(cand.get("name") or "")
            if c_dig and c_name and c_dig not in names_by_digest:
                names_by_digest[c_dig] = f"g{gen}{c_name}"
        for st in round_.get("relay_stages") or ():
            if not isinstance(st, Mapping):
                continue
            for cand in st.get("candidates") or ():
                if not isinstance(cand, Mapping):
                    continue
                c_dig = str(cand.get("digest") or "")
                c_lbl = str(cand.get("label") or f"g{gen}r{st.get('stage', '')}{cand.get('name', '')}")
                if c_dig and c_lbl and c_dig not in names_by_digest:
                    names_by_digest[c_dig] = c_lbl
        for item in round_episodes(round_):
            if not isinstance(item, Mapping) or is_same_run_reuse(item):
                continue
            if item.get("fast_track"):
                if item.get("status") not in SCORED_STATUSES:
                    continue
                if not score_usable(item.get("score_status"), item.get("score_rejudged")):
                    continue
                h_dig = str(item.get("harness") or "")
                tid = str(item.get("task") or "")
                sc = finite_float(item.get("score"))
                if h_dig and tid and sc is not None:
                    fast_task_scores.setdefault(h_dig, {})[tid] = sc
                if h_dig and tid:
                    c_map = _extract_cell_skill_map(item.get("cells"))
                    if c_map:
                        fast_cell_means.setdefault(h_dig, {})[tid] = dict(c_map)
                continue
            ep_id = str(item.get("episode") or "")
            if ep_id and ep_id in seen_eps:
                continue
            if ep_id:
                seen_eps.add(ep_id)
            rec = rec_map.get(ep_id) if ep_id else None
            if rec is not None:
                scored = rec.get("scored") if isinstance(rec.get("scored"), Mapping) else None
                if not _entry_scored_usable(item, scored):
                    continue
                assert scored is not None
                h_dig = str(item.get("harness") or (rec.get("harness") or {}).get("digest") or "")
                tid = str(item.get("task") or rec.get("task_id") or "")
                sc = finite_float(scored.get("score"))
                if h_dig and tid and sc is not None:
                    agent_task_scores.setdefault(h_dig, {}).setdefault(tid, []).append(sc)
                if h_dig and tid:
                    for ck, cval in _extract_cell_skill_map(scored.get("cells")).items():
                        agent_cell_scores.setdefault(h_dig, {}).setdefault(tid, {}).setdefault(ck, []).append(cval)
                continue
            # Synthetic non-fast-track fixture with inline score/cells directly on episode item
            if item.get("status") not in SCORED_STATUSES:
                continue
            if not score_usable(item.get("score_status"), item.get("score_rejudged")):
                continue
            h_dig = str(item.get("harness") or "")
            tid = str(item.get("task") or "")
            sc = finite_float(item.get("score"))
            if h_dig and tid and sc is not None:
                agent_task_scores.setdefault(h_dig, {}).setdefault(tid, []).append(sc)
            if h_dig and tid:
                for ck, cval in _extract_cell_skill_map(item.get("cells")).items():
                    agent_cell_scores.setdefault(h_dig, {}).setdefault(tid, {}).setdefault(ck, []).append(cval)

    agent_task_means: dict[str, dict[str, float]] = {
        h_dig: {tid: float(np.mean(vals)) for tid, vals in by_task.items() if vals}
        for h_dig, by_task in agent_task_scores.items()
    }
    agent_cell_means: dict[str, dict[str, dict[str, float]]] = {
        h_dig: {
            tid: {ck: float(np.mean(vals)) for ck, vals in by_cell.items() if vals}
            for tid, by_cell in by_task.items()
        }
        for h_dig, by_task in agent_cell_scores.items()
    }
    # Strictly scale-pure per-version task score maps (ZERO cross-scale merging or arithmetic!)
    task_scores_by_scale: dict[str, dict[str, dict[str, float]]] = {
        EVAL_SCALE_EPISODE: {h_dig: dict(by_task) for h_dig, by_task in agent_task_means.items()},
        EVAL_SCALE_TEMPLATE: {h_dig: dict(by_task) for h_dig, by_task in fast_task_scores.items()},
    }

    # 2) Fold candidate decision task absolutes, version rows and chronological prior records strictly per scale
    version_rows_by_scale: dict[str, dict[str, dict[str, Any]]] = {
        EVAL_SCALE_EPISODE: {},
        EVAL_SCALE_TEMPLATE: {},
    }
    decision_inc_tasks_by_scale: dict[str, dict[str, dict[str, float]]] = {
        EVAL_SCALE_EPISODE: {},
        EVAL_SCALE_TEMPLATE: {},
    }
    prior_best_by_gen_scale: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    running_best_by_scale: dict[str, dict[str, dict[str, Any]]] = {
        EVAL_SCALE_EPISODE: {},
        EVAL_SCALE_TEMPLATE: {},
    }

    for sc_key in (EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE):
        if seed_digest and seed_digest in task_scores_by_scale[sc_key] and task_scores_by_scale[sc_key][seed_digest]:
            seed_lbl = names_by_digest.get(seed_digest) or seed_digest[:12]
            for tid, sc in task_scores_by_scale[sc_key][seed_digest].items():
                running_best_by_scale[sc_key][tid] = {
                    "label": seed_lbl,
                    "digest": seed_digest,
                    "score": sc,
                    "generation": 0,
                }

    ordered_rounds = sorted(
        active_rounds,
        key=lambda r: int(r.get("generation") or 0),
    )
    for round_ in ordered_rounds:
        gen = int(round_.get("generation") or 0)
        r_inc = str(round_.get("incumbent") or seed_digest or incumbent or "")
        r_scale = round_eval_scale(round_)
        if gen == 0:
            for sc_key in (EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE):
                if r_inc and r_inc in task_scores_by_scale[sc_key]:
                    inc_lbl = names_by_digest.get(r_inc) or r_inc[:12]
                    rb = running_best_by_scale[sc_key]
                    for tid, sc in task_scores_by_scale[sc_key][r_inc].items():
                        prev = rb.get(tid)
                        if prev is None or sc > prev["score"]:
                            rb[tid] = {"label": inc_lbl, "digest": r_inc, "score": sc, "generation": 0}
            continue

        # Snapshot strictly-earlier best task scores per scale before evaluating generation `gen`
        prior_snaps: dict[str, dict[str, dict[str, Any]]] = {}
        for sc_key in (EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE):
            snap = {tid: dict(info) for tid, info in running_best_by_scale[sc_key].items()}
            if r_inc and r_inc in task_scores_by_scale[sc_key]:
                r_inc_lbl = names_by_digest.get(r_inc) or r_inc[:12]
                rb = running_best_by_scale[sc_key]
                for tid, sc in task_scores_by_scale[sc_key][r_inc].items():
                    prev = snap.get(tid)
                    if prev is None or sc > prev["score"]:
                        snap[tid] = {"label": r_inc_lbl, "digest": r_inc, "score": sc, "generation": 0}
                    prev_rb = rb.get(tid)
                    if prev_rb is None or sc > prev_rb["score"]:
                        rb[tid] = {"label": r_inc_lbl, "digest": r_inc, "score": sc, "generation": 0}
            prior_snaps[sc_key] = snap

        for cand in round_.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            dec = cand.get("decision") if isinstance(cand.get("decision"), Mapping) else None
            if not dec:
                continue
            cand_scale = (
                EVAL_SCALE_TEMPLATE
                if (bool(cand.get("fast_track")) or r_scale == EVAL_SCALE_TEMPLATE)
                else EVAL_SCALE_EPISODE
            )
            snap = prior_snaps[cand_scale]
            rb = running_best_by_scale[cand_scale]
            r_inc_lbl = names_by_digest.get(r_inc) or (r_inc[:12] if r_inc else "在任")
            for t_item in dec.get("tasks") or ():
                if not isinstance(t_item, Mapping) or not t_item.get("task"):
                    continue
                tid = str(t_item["task"])
                inc_sc = finite_float(t_item.get("incumbent"))
                if inc_sc is not None:
                    if r_inc:
                        decision_inc_tasks_by_scale[cand_scale].setdefault(r_inc, {})[tid] = inc_sc
                    prev = snap.get(tid)
                    if prev is None or inc_sc > prev["score"]:
                        snap[tid] = {"label": r_inc_lbl, "digest": r_inc, "score": inc_sc, "generation": 0}
                    prev_rb = rb.get(tid)
                    if prev_rb is None or inc_sc > prev_rb["score"]:
                        rb[tid] = {"label": r_inc_lbl, "digest": r_inc, "score": inc_sc, "generation": 0}
        for sc_key in (EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE):
            prior_best_by_gen_scale[(gen, sc_key)] = prior_snaps[sc_key]

        promoted_in_round: set[str] = set()
        for cand in round_.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            cname = str(cand.get("name") or "")
            c_dig = str(cand.get("digest") or "")
            if c_dig:
                promoted_in_round.add(c_dig)
            label = f"g{gen}{cname}" if cname else f"g{gen}"
            dec = cand.get("decision") if isinstance(cand.get("decision"), Mapping) else None
            cand_scale = (
                EVAL_SCALE_TEMPLATE
                if (bool(cand.get("fast_track")) or r_scale == EVAL_SCALE_TEMPLATE)
                else EVAL_SCALE_EPISODE
            )
            scale_scores = task_scores_by_scale[cand_scale]
            scale_rows = version_rows_by_scale[cand_scale]
            rb = running_best_by_scale[cand_scale]
            c_tasks: dict[str, float] = dict(scale_scores.get(c_dig, {})) if c_dig else {}
            if dec:
                for t_item in dec.get("tasks") or ():
                    if not isinstance(t_item, Mapping) or not t_item.get("task"):
                        continue
                    tid = str(t_item["task"])
                    cand_sc = finite_float(t_item.get("candidate"))
                    if cand_sc is not None:
                        c_tasks[tid] = cand_sc
                        if c_dig and cand_scale == EVAL_SCALE_EPISODE:
                            agent_task_means.setdefault(c_dig, {}).setdefault(tid, cand_sc)
            if c_dig and c_tasks:
                scale_scores.setdefault(c_dig, {}).update(c_tasks)
            row_key = c_dig or f"label:{label}"
            if c_tasks:
                prev_row = scale_rows.get(row_key)
                if prev_row is None or (gen, label) < (prev_row["generation"], prev_row["label"]):
                    scale_rows[row_key] = {
                        "label": label,
                        "digest": c_dig,
                        "generation": gen,
                        "is_incumbent": bool(c_dig and c_dig == incumbent),
                        "is_relay": False,
                        "eval_scale": cand_scale,
                        "tasks": dict(c_tasks),
                    }
                else:
                    prev_row["tasks"].update(c_tasks)
                for tid, sc in c_tasks.items():
                    prev = rb.get(tid)
                    if prev is None or sc > prev["score"]:
                        rb[tid] = {"label": label, "digest": c_dig, "score": sc, "generation": gen}

        # Also include non-promoted relay_stages candidates strictly under their own eval_scale
        for st in round_.get("relay_stages") or ():
            if not isinstance(st, Mapping):
                continue
            st_num = st.get("stage", "")
            st_eps = [e for e in (st.get("episodes") or ()) if isinstance(e, Mapping)]
            st_is_ft = bool(st.get("fast_track")) or (
                bool(st_eps) and all(bool(e.get("fast_track")) for e in st_eps)
            ) or r_scale == EVAL_SCALE_TEMPLATE
            st_scale = EVAL_SCALE_TEMPLATE if st_is_ft else EVAL_SCALE_EPISODE
            scale_scores = task_scores_by_scale[st_scale]
            scale_rows = version_rows_by_scale[st_scale]
            rb = running_best_by_scale[st_scale]
            rankings = {
                str(r.get("name") or ""): r
                for r in (st.get("ranking") or ())
                if isinstance(r, Mapping)
            }
            for cand in st.get("candidates") or ():
                if not isinstance(cand, Mapping) or cand.get("carried_leader"):
                    continue
                c_dig = str(cand.get("digest") or "")
                if c_dig and c_dig in promoted_in_round:
                    continue
                cname = str(cand.get("name") or "")
                label = str(cand.get("label") or f"g{gen}r{st_num}{cname}")
                c_tasks = dict(scale_scores.get(c_dig, {})) if c_dig else {}
                dec = cand.get("decision") if isinstance(cand.get("decision"), Mapping) else None
                if dec:
                    for t_item in dec.get("tasks") or ():
                        if isinstance(t_item, Mapping) and t_item.get("task"):
                            tid = str(t_item["task"])
                            if (cand_sc := finite_float(t_item.get("candidate"))) is not None:
                                c_tasks[tid] = cand_sc
                rk = rankings.get(cname) or {}
                for rk_field in ("task_deltas", "tasks"):
                    rk_val = rk.get(rk_field)
                    if isinstance(rk_val, Mapping):
                        for tid, raw_sc in rk_val.items():
                            if (sc_v := finite_float(raw_sc)) is not None:
                                c_tasks.setdefault(str(tid), sc_v)
                    elif isinstance(rk_val, Sequence) and not isinstance(rk_val, (str, bytes)):
                        for t_item in rk_val:
                            if isinstance(t_item, Mapping) and t_item.get("task"):
                                tid = str(t_item["task"])
                                sc_v = finite_float(t_item.get("candidate", t_item.get("score")))
                                if sc_v is not None:
                                    c_tasks.setdefault(tid, sc_v)
                if c_dig and c_tasks:
                    scale_scores.setdefault(c_dig, {}).update(c_tasks)
                    if st_scale == EVAL_SCALE_EPISODE:
                        for tid, sc_v in c_tasks.items():
                            agent_task_means.setdefault(c_dig, {}).setdefault(tid, sc_v)
                row_key = c_dig or f"label:{label}"
                if c_tasks:
                    prev_row = scale_rows.get(row_key)
                    if prev_row is None:
                        scale_rows[row_key] = {
                            "label": label,
                            "digest": c_dig,
                            "generation": gen,
                            "is_incumbent": bool(c_dig and c_dig == incumbent),
                            "is_relay": True,
                            "eval_scale": st_scale,
                            "tasks": dict(c_tasks),
                        }
                    else:
                        prev_row["tasks"].update(c_tasks)
                    for tid, sc in c_tasks.items():
                        prev = rb.get(tid)
                        if prev is None or sc > prev["score"]:
                            rb[tid] = {"label": label, "digest": c_dig, "score": sc, "generation": gen}

    # 2b) Collect all-generation Template-Direct hidden scores & severe per-task template crashes (< -0.03)
    tpl_task_scores = extract_template_direct_scores(view, records=rec_map)
    tpl_crashes_by_digest = detect_template_task_crashes(
        view, tpl_scores=tpl_task_scores, records=rec_map
    )
    tpl_version_rows: dict[str, dict[str, Any]] = {}
    for round_ in ordered_rounds:
        gen = int(round_.get("generation") or 0)
        if gen == 0:
            continue
        promoted_t: set[str] = set()
        for cand in round_.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            cname = str(cand.get("name") or "")
            c_dig = str(cand.get("digest") or "")
            if c_dig:
                promoted_t.add(c_dig)
            if not c_dig or c_dig not in tpl_task_scores or not tpl_task_scores[c_dig]:
                continue
            label = f"g{gen}{cname}" if cname else f"g{gen}"
            prev_t = tpl_version_rows.get(c_dig)
            if prev_t is None or (gen, label) < (prev_t["generation"], prev_t["label"]):
                tpl_version_rows[c_dig] = {
                    "label": label,
                    "digest": c_dig,
                    "generation": gen,
                    "is_incumbent": bool(c_dig == incumbent),
                    "is_relay": False,
                    "tasks": dict(tpl_task_scores[c_dig]),
                    "ep_tasks": dict(agent_task_means.get(c_dig, {})),
                    "tpl_crashes": dict(tpl_crashes_by_digest.get(c_dig, {})),
                }
        for st in round_.get("relay_stages") or ():
            if not isinstance(st, Mapping):
                continue
            st_num = st.get("stage", "")
            for cand in st.get("candidates") or ():
                if not isinstance(cand, Mapping) or cand.get("carried_leader"):
                    continue
                c_dig = str(cand.get("digest") or "")
                if not c_dig or c_dig in promoted_t or c_dig not in tpl_task_scores or not tpl_task_scores[c_dig]:
                    continue
                cname = str(cand.get("name") or "")
                label = str(cand.get("label") or f"g{gen}r{st_num}{cname}")
                if c_dig not in tpl_version_rows:
                    tpl_version_rows[c_dig] = {
                        "label": label,
                        "digest": c_dig,
                        "generation": gen,
                        "is_incumbent": bool(c_dig == incumbent),
                        "is_relay": True,
                        "tasks": dict(tpl_task_scores[c_dig]),
                        "ep_tasks": dict(agent_task_means.get(c_dig, {})),
                        "tpl_crashes": dict(tpl_crashes_by_digest.get(c_dig, {})),
                    }

    # Build strictly scale-pure incumbent rows and per-scale task records
    inc_tasks_by_scale: dict[str, dict[str, float]] = {}
    inc_row_by_scale: dict[str, dict[str, Any] | None] = {}
    for sc_key in (EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE):
        inc_sc_tasks: dict[str, float] = (
            dict(task_scores_by_scale[sc_key].get(incumbent, {})) if incumbent else {}
        )
        if incumbent and incumbent in decision_inc_tasks_by_scale[sc_key]:
            for tid, sc in decision_inc_tasks_by_scale[sc_key][incumbent].items():
                inc_sc_tasks.setdefault(tid, sc)
        if incumbent and inc_sc_tasks:
            task_scores_by_scale[sc_key].setdefault(incumbent, {}).update(inc_sc_tasks)
            inc_lbl = names_by_digest.get(incumbent) or incumbent[:12]
            inc_row_by_scale[sc_key] = {
                "label": inc_lbl,
                "digest": incumbent,
                "generation": 0,
                "is_incumbent": True,
                "eval_scale": sc_key,
                "tasks": dict(inc_sc_tasks),
                "tpl_crashes": {},
            }
        else:
            inc_row_by_scale[sc_key] = None
        inc_tasks_by_scale[sc_key] = inc_sc_tasks

    inc_agent_tasks: dict[str, float] = dict(inc_tasks_by_scale[EVAL_SCALE_EPISODE])
    inc_tpl_tasks: dict[str, float] = dict(tpl_task_scores.get(incumbent, {})) if incumbent else {}
    tpl_inc_row: dict[str, Any] | None = (
        {
            "label": names_by_digest.get(incumbent) or incumbent[:12],
            "digest": incumbent,
            "generation": 0,
            "is_incumbent": True,
            "tasks": dict(inc_tpl_tasks),
            "ep_tasks": dict(inc_agent_tasks),
            "tpl_crashes": {},
        }
        if (incumbent and inc_tpl_tasks)
        else None
    )

    # Attach template crashes to version_rows on each scale so crashed candidates are disqualified from ★
    for sc_key in (EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE):
        for row in version_rows_by_scale[sc_key].values():
            rdig = str(row.get("digest") or "")
            row["tpl_crashes"] = dict(tpl_crashes_by_digest.get(rdig, {})) if (rdig and not row["is_incumbent"]) else {}

    # 3) Compute global per-task record-holders strictly per eval_scale (zero cross-scale contamination)
    task_records_by_scale: dict[str, dict[str, dict[str, Any]]] = {
        EVAL_SCALE_EPISODE: {},
        EVAL_SCALE_TEMPLATE: {},
    }
    all_tasks_by_scale: dict[str, list[str]] = {EVAL_SCALE_EPISODE: [], EVAL_SCALE_TEMPLATE: []}
    for sc_key in (EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE):
        rows_for_rec: list[dict[str, Any]] = []
        if inc_row_by_scale[sc_key] is not None:
            rows_for_rec.append(inc_row_by_scale[sc_key])  # type: ignore[arg-type]
        for row in version_rows_by_scale[sc_key].values():
            if incumbent and row["digest"] == incumbent:
                continue
            rows_for_rec.append(row)
        sc_tasks = sorted({tid for row in rows_for_rec for tid in row["tasks"]})
        all_tasks_by_scale[sc_key] = sc_tasks
        for tid in sc_tasks:
            contenders = [row for row in rows_for_rec if tid in row["tasks"]]
            if not contenders:
                continue
            healthy = [r for r in contenders if r["is_incumbent"] or not r.get("tpl_crashes")]
            pool_c = healthy or contenders
            best = max(
                pool_c,
                key=lambda r: (
                    round(r["tasks"][tid], 6),
                    not r["is_incumbent"],
                    float(np.mean(list(r["tasks"].values()))) if r["tasks"] else -1e9,
                    -r["generation"],
                ),
            )
            task_records_by_scale[sc_key][tid] = {
                "label": best["label"],
                "digest": best["digest"],
                "score": best["tasks"][tid],
                "generation": best["generation"],
                "is_incumbent": best["is_incumbent"],
            }

    # Resolve active_scale identically to pareto.extract_absolute_scores:
    # incumbent's latest completed round scale -> latest completed round scale -> non-empty scale.
    preferred_scale: str | None = None
    if incumbent:
        for rnd in reversed(ordered_rounds):
            rnd_scale = round_eval_scale(rnd)
            if (
                str(rnd.get("incumbent") or "") == incumbent
                or str(rnd.get("incumbent_after") or "") == incumbent
            ):
                preferred_scale = rnd_scale
                break
            if any(
                isinstance(ep, Mapping) and str(ep.get("harness") or "") == incumbent
                for ep in round_episodes(rnd)
            ):
                preferred_scale = rnd_scale
                break
    if preferred_scale is None and ordered_rounds:
        preferred_scale = round_eval_scale(ordered_rounds[-1])
    if preferred_scale is None:
        preferred_scale = EVAL_SCALE_EPISODE
    other_scale = EVAL_SCALE_TEMPLATE if preferred_scale == EVAL_SCALE_EPISODE else EVAL_SCALE_EPISODE
    pref_has_rows = bool(version_rows_by_scale[preferred_scale] or inc_row_by_scale[preferred_scale])
    other_has_rows = bool(version_rows_by_scale[other_scale] or inc_row_by_scale[other_scale])
    active_scale = preferred_scale if (pref_has_rows or not other_has_rows) else other_scale
    version_rows = version_rows_by_scale[active_scale]
    inc_row = inc_row_by_scale[active_scale]
    all_tasks = all_tasks_by_scale[active_scale]
    task_records = task_records_by_scale[active_scale]

    all_tpl_rows_for_records: list[dict[str, Any]] = []
    if tpl_inc_row is not None:
        all_tpl_rows_for_records.append(tpl_inc_row)
    for row in tpl_version_rows.values():
        if incumbent and row["digest"] == incumbent:
            continue
        all_tpl_rows_for_records.append(row)
    all_tpl_tasks = sorted({tid for row in all_tpl_rows_for_records for tid in row["tasks"]})
    tpl_task_records: dict[str, dict[str, Any]] = {}
    for tid in all_tpl_tasks:
        contenders = [row for row in all_tpl_rows_for_records if tid in row["tasks"]]
        if not contenders:
            continue
        healthy = [r for r in contenders if r["is_incumbent"] or not r.get("tpl_crashes")]
        pool_c = healthy or contenders
        best = max(
            pool_c,
            key=lambda r: (
                round(r["tasks"][tid], 6),
                not r["is_incumbent"],
                float(np.mean(list(r["tasks"].values()))) if r["tasks"] else -1e9,
                -r["generation"],
            ),
        )
        tpl_task_records[tid] = {
            "label": best["label"],
            "digest": best["digest"],
            "score": best["tasks"][tid],
            "generation": best["generation"],
            "is_incumbent": best["is_incumbent"],
        }

    # Collect masked template-crash scissors (episode Clean Rewrite masking a template crash < -0.03)
    masked_crash_scissors: list[dict[str, Any]] = []
    for row in sorted(tpl_version_rows.values(), key=lambda r: (r["generation"], r["label"])):
        if row["is_incumbent"]:
            continue
        row_crashes: Mapping[str, float] = row.get("tpl_crashes") or {}
        ep_map: Mapping[str, float] = row.get("ep_tasks") or {}
        for tid, crash_d in sorted(row_crashes.items()):
            t_sc = row["tasks"].get(tid)
            e_sc = ep_map.get(tid)
            if t_sc is not None and e_sc is not None and (e_sc - t_sc) >= 0.03:
                masked_crash_scissors.append({
                    "label": row["label"],
                    "digest": row["digest"],
                    "generation": row["generation"],
                    "task": tid,
                    "tpl_score": t_sc,
                    "ep_score": e_sc,
                    "ep_minus_tpl": e_sc - t_sc,
                    "tpl_crash_delta": crash_d,
                })

    # 4) Compute per-candidate task regressions and per-task cell diagnostics strictly within candidate's eval_scale
    cand_regressions_by_key: dict[tuple[int, str], list[dict[str, Any]]] = {}
    cand_regressions_by_digest: dict[str, list[dict[str, Any]]] = {}
    cand_cell_diags_by_key: dict[tuple[int, str], list[dict[str, Any]]] = {}

    for round_ in ordered_rounds:
        gen = int(round_.get("generation") or 0)
        if gen == 0:
            continue
        r_inc = str(round_.get("incumbent") or incumbent or "")
        r_scale = round_eval_scale(round_)
        for cand in round_.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            cname = str(cand.get("name") or "")
            c_dig = str(cand.get("digest") or "")
            dec = cand.get("decision") if isinstance(cand.get("decision"), Mapping) else None
            if not dec:
                continue
            cand_scale = (
                EVAL_SCALE_TEMPLATE
                if (bool(cand.get("fast_track")) or r_scale == EVAL_SCALE_TEMPLATE)
                else EVAL_SCALE_EPISODE
            )
            scale_scores = task_scores_by_scale[cand_scale]
            prior_snap = prior_best_by_gen_scale.get((gen, cand_scale)) or {}
            scale_task_records = task_records_by_scale[cand_scale]
            inline_task_cells_top = dec.get("task_cells") if isinstance(dec.get("task_cells"), Mapping) else {}
            reg_items: list[dict[str, Any]] = []
            diag_items: list[dict[str, Any]] = []

            for t_item in dec.get("tasks") or ():
                if not isinstance(t_item, Mapping) or not t_item.get("task"):
                    continue
                tid = str(t_item["task"])
                d_inc = finite_float(t_item.get("delta"))
                cand_sc = finite_float(t_item.get("candidate"))
                if cand_sc is None and c_dig:
                    cand_sc = scale_scores.get(c_dig, {}).get(tid)
                inc_sc = finite_float(t_item.get("incumbent"))
                if inc_sc is None and r_inc:
                    inc_sc = scale_scores.get(r_inc, {}).get(tid)
                if d_inc is None and cand_sc is not None and inc_sc is not None:
                    d_inc = cand_sc - inc_sc

                prior_rec = prior_snap.get(tid)
                d_prior = (
                    (cand_sc - prior_rec["score"])
                    if (
                        cand_sc is not None
                        and prior_rec is not None
                        and (not c_dig or prior_rec.get("digest") != c_dig)
                    )
                    else None
                )
                glob_rec = scale_task_records.get(tid)
                d_glob = (
                    (cand_sc - glob_rec["score"])
                    if (
                        cand_sc is not None
                        and glob_rec is not None
                        and (not c_dig or glob_rec.get("digest") != c_dig)
                    )
                    else None
                )

                # Flagging condition (< -0.02 vs incumbent OR strictly-earlier same-scale prior record)
                if (d_inc is not None and d_inc < -TASK_REGRESSION_NOTE_THRESHOLD) or (
                    d_prior is not None and d_prior < -TASK_REGRESSION_NOTE_THRESHOLD
                ):
                    reg_items.append({
                        "task": tid,
                        "delta_inc": d_inc,
                        "delta_prior": d_prior,
                        "prior_label": (
                            prior_rec["label"]
                            if prior_rec is not None and prior_rec.get("digest") != r_inc
                            else None
                        ),
                    })

                # Per-task per-cell diagnostic trigger (> 0.01 loss vs incumbent OR vs same-scale task record)
                if (d_inc is not None and d_inc < -PER_TASK_CELL_DIAG_THRESHOLD) or (
                    d_glob is not None and d_glob < -PER_TASK_CELL_DIAG_THRESHOLD
                ):
                    def _pick_cells(
                        dig: str, *, _scale: str = cand_scale, _tid: str = tid
                    ) -> dict[str, float]:
                        if not dig:
                            return {}
                        if _scale == EVAL_SCALE_TEMPLATE:
                            return fast_cell_means.get(dig, {}).get(_tid, {})
                        return agent_cell_means.get(dig, {}).get(_tid, {})

                    cand_cells = _pick_cells(c_dig)
                    inc_cells = _pick_cells(r_inc)
                    rec_dig = str(glob_rec["digest"]) if glob_rec else ""
                    rec_lbl = str(glob_rec["label"]) if glob_rec else ""
                    rec_differs_from_inc = bool(glob_rec and rec_dig != r_inc and (not c_dig or rec_dig != c_dig))
                    rec_cells = _pick_cells(rec_dig) if (rec_differs_from_inc and rec_dig) else {}

                    inline_cells = _extract_cell_skill_map(
                        t_item.get("cells") if t_item.get("cells") is not None else inline_task_cells_top.get(tid)
                    )
                    cell_rows: list[tuple[float, str, float | None, float | None]] = []
                    if cand_cells and (inc_cells or rec_cells):
                        for ck, cval in cand_cells.items():
                            d_ic = (cval - inc_cells[ck]) if ck in inc_cells else None
                            d_rc = (cval - rec_cells[ck]) if ck in rec_cells else None
                            vals = [v for v in (d_ic, d_rc) if v is not None]
                            if vals:
                                cell_rows.append((min(vals), ck, d_ic, d_rc))
                    elif inline_cells:
                        # Support synthetic fixtures supplying per-task cell deltas directly on decision
                        for ck, d_ic in inline_cells.items():
                            cell_rows.append((d_ic, ck, d_ic, None))

                    cell_rows.sort(key=lambda item: (item[0], _cell_order(item[1])))
                    neg_cells = [row for row in cell_rows if row[0] < -0.005]
                    worst_cells = (neg_cells or cell_rows)[:PER_TASK_WORST_CELLS]
                    diag_items.append({
                        "task": tid,
                        "delta_inc": d_inc,
                        "delta_record": d_glob,
                        "record_label": rec_lbl if rec_differs_from_inc else None,
                        "inc_is_record": bool(glob_rec and rec_dig == r_inc),
                        "cells": [
                            {"cell": ck, "delta_inc": d_ic, "delta_record": d_rc}
                            for _, ck, d_ic, d_rc in worst_cells
                        ],
                    })

            if reg_items:
                reg_items.sort(
                    key=lambda r: (
                        min(v for v in (r["delta_inc"], r["delta_prior"]) if v is not None),
                        r["task"],
                    )
                )
                cand_regressions_by_key[(gen, cname)] = reg_items
                if c_dig:
                    cand_regressions_by_digest[c_dig] = reg_items
            else:
                cand_regressions_by_key.pop((gen, cname), None)
                if c_dig:
                    cand_regressions_by_digest.pop(c_dig, None)
            if diag_items:
                diag_items.sort(
                    key=lambda r: (
                        min(v for v in (r["delta_inc"], r["delta_record"]) if v is not None),
                        r["task"],
                    )
                )
                cand_cell_diags_by_key[(gen, cname)] = diag_items
            else:
                cand_cell_diags_by_key.pop((gen, cname), None)

    return {
        "incumbent": incumbent,
        "eval_scale": active_scale,
        "inc_row": inc_row,
        "version_rows": list(version_rows.values()),
        "version_rows_by_scale": {k: list(v.values()) for k, v in version_rows_by_scale.items()},
        "all_tasks": all_tasks,
        "task_records": task_records,
        "task_records_by_scale": task_records_by_scale,
        "tpl_inc_row": tpl_inc_row,
        "tpl_version_rows": list(tpl_version_rows.values()),
        "all_tpl_tasks": all_tpl_tasks,
        "tpl_task_records": tpl_task_records,
        "tpl_crashes_by_digest": tpl_crashes_by_digest,
        "masked_crash_scissors": masked_crash_scissors,
        "names_by_digest": names_by_digest,
        "cand_regressions_by_key": cand_regressions_by_key,
        "cand_regressions_by_digest": cand_regressions_by_digest,
        "cand_cell_diags_by_key": cand_cell_diags_by_key,
    }


def _render_archive_version_task_matrix(
    intel: Mapping[str, Any],
    *,
    max_rows: int = ARCHIVE_MATRIX_MAX_ROWS,
) -> list[str]:
    """Render compact, bounded, deterministic Episode AND Template-Direct ``Version x Task`` hidden score
    leaderboards (including ``relay_stages`` candidates), disqualifying template-crashed candidates from ``★``
    and surfacing scissors divergences where episode rewrites masked a template crash."""

    incumbent = str(intel.get("incumbent") or "")

    def _select_bounded(
        rows: list[Mapping[str, Any]],
        tasks_list: list[str],
        recs: Mapping[str, Mapping[str, Any]],
    ) -> tuple[list[Mapping[str, Any]], int]:
        def _row_mean(row: Mapping[str, Any]) -> float:
            vals = [row["tasks"][t] for t in tasks_list if t in row["tasks"]]
            return float(np.mean(vals)) if vals else -1e9

        rec_digests = {str(info.get("digest") or "") for info in recs.values() if info.get("digest")}
        rec_labels = {str(info.get("label") or "") for info in recs.values() if info.get("label")}
        selected = list(rows)
        omitted = 0
        if len(rows) > max_rows:
            must_keep = [
                row for row in rows
                if (row.get("digest") and row["digest"] in rec_digests) or row.get("label") in rec_labels
            ]
            keep_ids = {id(row) for row in must_keep}
            remaining = [row for row in rows if id(row) not in keep_ids]
            by_mean = sorted(remaining, key=lambda r: (-_row_mean(r), -r["generation"], r["label"]))
            for row in by_mean[:3]:
                if len(must_keep) >= max_rows:
                    break
                must_keep.append(row)
                keep_ids.add(id(row))
            by_recent = sorted(
                (row for row in remaining if id(row) not in keep_ids),
                key=lambda r: (-r["generation"], r["label"]),
            )
            for row in by_recent:
                if len(must_keep) >= max_rows:
                    break
                must_keep.append(row)
                keep_ids.add(id(row))
            selected = must_keep
            omitted = len(rows) - len(selected)
        selected.sort(key=lambda r: (r["generation"], r["label"]))
        return selected, omitted

    lines: list[str] = []

    # 1) Episode Version x Task Leaderboard (including relay_stages; disqualifying template-crashed ★)
    all_tasks: list[str] = list(intel.get("all_tasks") or ())
    inc_row = intel.get("inc_row")
    cand_rows = [
        row for row in (intel.get("version_rows") or ())
        if not (incumbent and row.get("digest") == incumbent) and row.get("tasks")
    ]
    if all_tasks and cand_rows and (inc_row is not None or len(cand_rows) >= 2):
        task_records: Mapping[str, Mapping[str, Any]] = intel.get("task_records") or {}
        selected, omitted = _select_bounded(cand_rows, all_tasks, task_records)
        display_rows = ([inc_row] if inc_row is not None else []) + selected

        lines += [
            "## 版本 × 任务隐藏期绝对成绩榜（★ = 该任务历史最高纪录）",
            "",
            "| 版本 | " + " | ".join(f"`{tid}`" for tid in all_tasks) + " | 平均 |",
            "|---|" + "---:|" * (len(all_tasks) + 1),
        ]
        any_disq = False
        for row in display_rows:
            is_inc = bool(row.get("is_incumbent"))
            is_crashed = bool(row.get("tpl_crashes")) and not is_inc
            if is_crashed:
                any_disq = True
            lbl_txt = (
                f"在任 (`{row['label']}`)"
                if is_inc
                else (f"`{row['label']}` ⚠" if is_crashed else f"`{row['label']}`")
            )
            cells_txt: list[str] = []
            present_vals: list[float] = []
            for tid in all_tasks:
                val = row["tasks"].get(tid)
                if val is None:
                    cells_txt.append("–")
                    continue
                present_vals.append(val)
                rec_info = task_records.get(tid) or {}
                best_sc = rec_info.get("score")
                is_best = (
                    not is_crashed
                    and best_sc is not None
                    and abs(val - best_sc) <= 1e-6
                    and (not rec_info.get("label") or rec_info["label"] == row["label"])
                )
                cells_txt.append(f"**{_signed(val, 4)} ★**" if is_best else _signed(val, 4))
            mean_v = float(np.mean(present_vals)) if present_vals else None
            lines.append(f"| {lbl_txt} | " + " | ".join(cells_txt) + f" | {_signed(mean_v, 4)} |")

        rec_bits = [
            f"`{tid}` → `{task_records[tid]['label']}` ({_signed(task_records[tid]['score'], 4)})"
            for tid in all_tasks
            if tid in task_records
        ]
        if rec_bits:
            lines.append("")
            lines.append("- **各任务历史纪录（Record-Holders）**：" + "；".join(rec_bits))
        if any_disq:
            lines.append(
                "- 注：标 `⚠` 版本存在单任务模板直评崩塌（`tpl_task_delta < -0.03`），"
                "已取消 `★` 纪录资格与交叉父本资格。"
            )
        if omitted > 0:
            lines.append(
                "- 注：已保留在任、全部任务纪录保持者、总分前列与近期版本"
                f"（展示 {len(selected)}/{len(cand_rows)} 个候选）。"
            )
        lines.append("")

    # 2) All-Generation Template-Direct Version x Task Hidden Leaderboard
    all_tpl_tasks: list[str] = list(intel.get("all_tpl_tasks") or ())
    tpl_inc_row = intel.get("tpl_inc_row")
    tpl_cand_rows = [
        row for row in (intel.get("tpl_version_rows") or ())
        if not (incumbent and row.get("digest") == incumbent) and row.get("tasks")
    ]
    if all_tpl_tasks and tpl_cand_rows and (tpl_inc_row is not None or len(tpl_cand_rows) >= 2):
        tpl_records: Mapping[str, Mapping[str, Any]] = intel.get("tpl_task_records") or {}
        sel_tpl, omitted_tpl = _select_bounded(tpl_cand_rows, all_tpl_tasks, tpl_records)
        disp_tpl = ([tpl_inc_row] if tpl_inc_row is not None else []) + sel_tpl

        lines += [
            "## 版本 × 任务模板直评隐藏期绝对成绩榜（Template-Direct，★ = 无崩塌历史最高纪录）",
            "",
            "| 版本 | " + " | ".join(f"`{tid}`" for tid in all_tpl_tasks) + " | 模板均分 | EP−TPL |",
            "|---|" + "---:|" * (len(all_tpl_tasks) + 2),
        ]
        for row in disp_tpl:
            is_inc = bool(row.get("is_incumbent"))
            row_crashes: Mapping[str, float] = row.get("tpl_crashes") or {}
            is_crashed = bool(row_crashes) and not is_inc
            lbl_txt = (
                f"在任 (`{row['label']}`)"
                if is_inc
                else (f"`{row['label']}` ⚠" if is_crashed else f"`{row['label']}`")
            )
            cells_txt = []
            tpl_vals: list[float] = []
            ep_diffs: list[float] = []
            ep_map: Mapping[str, float] = row.get("ep_tasks") or {}
            for tid in all_tpl_tasks:
                val = row["tasks"].get(tid)
                if val is None:
                    cells_txt.append("–")
                    continue
                tpl_vals.append(val)
                ep_v = ep_map.get(tid)
                if ep_v is not None:
                    ep_diffs.append(ep_v - val)
                rec_info = tpl_records.get(tid) or {}
                best_sc = rec_info.get("score")
                if tid in row_crashes and not is_inc:
                    cells_txt.append(f"{_signed(val, 4)} ⚠")
                elif (
                    not is_crashed
                    and best_sc is not None
                    and abs(val - best_sc) <= 1e-6
                    and (not rec_info.get("label") or rec_info["label"] == row["label"])
                ):
                    cells_txt.append(f"**{_signed(val, 4)} ★**")
                else:
                    cells_txt.append(_signed(val, 4))
            t_mean = float(np.mean(tpl_vals)) if tpl_vals else None
            eot_mean = float(np.mean(ep_diffs)) if ep_diffs else None
            lines.append(
                f"| {lbl_txt} | " + " | ".join(cells_txt) + f" | {_signed(t_mean, 4)} | {_signed(eot_mean, 4)} |"
            )

        t_rec_bits = [
            f"`{tid}` → `{tpl_records[tid]['label']}` ({_signed(tpl_records[tid]['score'], 4)})"
            for tid in all_tpl_tasks
            if tid in tpl_records
        ]
        if t_rec_bits:
            lines.append("")
            lines.append(
                "- **模板直评各任务历史纪录（Template Record-Holders，已剔除含单任务崩塌 <-0.03 版本）**："
                + "；".join(t_rec_bits)
            )
        masked_items = list(intel.get("masked_crash_scissors") or ())
        if masked_items:
            mask_bits = [
                f"`{m['label']}` @ `{m['task']}`：TPL {_signed(m['tpl_score'], 4)}"
                f"（Δ {_signed(m['tpl_crash_delta'], 4)}）vs EP {_signed(m['ep_score'], 4)}"
                f"（EP−TPL {_signed(m['ep_minus_tpl'], 4)}，回合重写掩盖模板崩塌）"
                for m in masked_items[:6]
            ]
            lines.append("- **⚠ 剪刀差警告（回合重写掩盖模板崩塌）**：" + "；".join(mask_bits))
        if omitted_tpl > 0:
            lines.append(
                "- 注：模板直评榜已保留在任、全部无崩塌纪录保持者、总分前列与近期版本"
                f"（展示 {len(sel_tpl)}/{len(tpl_cand_rows)} 个候选）。"
            )
        lines.append("")

    return lines


def _format_per_task_cell_diag_lines(diag_items: Sequence[Mapping[str, Any]]) -> list[str]:
    """Render concise per-task worst ``(task, cell)`` deltas vs both incumbent and task record-holder."""

    if not diag_items:
        return []
    out: list[str] = []
    for item in diag_items:
        tid = str(item["task"])
        d_inc = item.get("delta_inc")
        d_rec = item.get("delta_record")
        rec_lbl = item.get("record_label")
        inc_is_rec = bool(item.get("inc_is_record"))

        header_bits: list[str] = []
        if d_inc is not None:
            header_bits.append(f"Δ vs 在任 {_signed(d_inc)}")
        if rec_lbl and d_rec is not None and d_rec < -PER_TASK_CELL_DIAG_THRESHOLD:
            header_bits.append(f"落后纪录 `{rec_lbl}` {_signed(d_rec)}")
        elif inc_is_rec and d_inc is not None and d_inc < -PER_TASK_CELL_DIAG_THRESHOLD:
            header_bits.append("在任即纪录保持者")
        head = "，".join(header_bits)

        cell_bits: list[str] = []
        for c_row in item.get("cells") or ():
            ck = str(c_row["cell"])
            d_ic = c_row.get("delta_inc")
            d_rc = c_row.get("delta_record")
            if d_ic is not None and d_rc is not None and rec_lbl:
                cell_bits.append(f"`{ck}` {_signed(d_ic)} vs 在任 / {_signed(d_rc)} vs `{rec_lbl}`")
            elif d_ic is not None:
                cell_bits.append(f"`{ck}` {_signed(d_ic)} vs 在任")
            elif d_rc is not None and rec_lbl:
                cell_bits.append(f"`{ck}` {_signed(d_rc)} vs `{rec_lbl}`")
        if cell_bits:
            out.append(f"  - `{tid}`（{head}）：{'，'.join(cell_bits)}")
        else:
            out.append(f"  - `{tid}`（{head}）")
    return out


def _format_regression_summary(reg_items: Sequence[Mapping[str, Any]], *, limit: int = 2) -> str:
    bits: list[str] = []
    for item in list(reg_items)[:limit]:
        tid = str(item["task"])
        parts: list[str] = []
        if item.get("delta_inc") is not None and item["delta_inc"] < -TASK_REGRESSION_NOTE_THRESHOLD:
            parts.append(f"{_signed(item['delta_inc'])} vs 在任")
        if (
            item.get("delta_prior") is not None
            and item["delta_prior"] < -TASK_REGRESSION_NOTE_THRESHOLD
            and item.get("prior_label")
        ):
            parts.append(f"{_signed(item['delta_prior'])} vs 先前纪录 `{item['prior_label']}`")
        if parts:
            bits.append(f"`{tid}` {' / '.join(parts)}")
    return "；".join(bits)


def _round_note_regression_warning(
    note_text: str,
    gen: int,
    round_candidates: Sequence[Mapping[str, Any]],
    cand_regressions_by_key: Mapping[tuple[int, str], Sequence[Mapping[str, Any]]],
) -> str:
    """Return a warning prefix if a round's evolver note was authored alongside task-regressing candidate(s)."""

    round_cands = [str(c.get("name") or "") for c in round_candidates if isinstance(c, Mapping) and c.get("name")]
    reg_cands = [cname for cname in round_cands if (gen, cname) in cand_regressions_by_key]
    if not reg_cands:
        return ""
    low_text = (note_text or "").lower()
    mentioned: list[str] = []
    for cname in round_cands:
        lbl = f"g{gen}{cname}".lower()
        c_low = cname.lower()
        if (
            re.search(rf"(?<![a-z0-9_]){re.escape(lbl)}(?![a-z0-9_])", low_text)
            or re.search(rf"候选\s*`?{re.escape(c_low)}`?(?![a-z0-9_])", low_text)
        ):
            mentioned.append(cname)
    if mentioned:
        target_reg = [cname for cname in mentioned if cname in reg_cands]
        if not target_reg:
            return ""
    else:
        target_reg = reg_cands
    bits = [
        f"`g{gen}{cname}`（{_format_regression_summary(cand_regressions_by_key[(gen, cname)])}）"
        for cname in target_reg[:3]
    ]
    return f"[⚠ 未核实/含任务退化: {'；'.join(bits)}] "


def archive(
    view: dict[str, Any],
    archived: Mapping[str, Any] | None = None,
    *,
    records: Mapping[str, Mapping[str, Any]] | None = None,
    intel: Mapping[str, Any] | None = None,
) -> str:
    """Every earlier candidate of the run; ``archived`` maps the labels (``g1b``) whose full copy is in the
    evolver's ``archive/`` to their harnesses or digests."""

    archived = _archived(archived)
    resolved_intel = intel if intel is not None else _collect_archive_task_cell_intel(view, records)
    cand_cell_diags = resolved_intel["cand_cell_diags_by_key"]
    cand_regressions = resolved_intel["cand_regressions_by_key"]
    lines = ["# 以往候选与教训", "",
             "每一代的候选、改动、结果和原因。没有被采纳的候选同样是证据：不要重复已证明无效的方向，"
             "但可以吸收其中在部分任务或格上有效的部分。", ""]
    lines += _render_archive_version_task_matrix(resolved_intel)
    boot_note_lines = _render_bootstrap_notes_lines(view)
    if boot_note_lines:
        lines += [*boot_note_lines, ""]
    done_pos_rounds = _completed_rounds(view, include_gen0=False)
    omitted_rounds = max(0, len(done_pos_rounds) - MAX_ARCHIVE_ROUNDS)
    if omitted_rounds > 0:
        lines += [
            f"> 注：以下仅展开最近 {MAX_ARCHIVE_ROUNDS} 个已完成代数明细"
            f"（较早 {omitted_rounds} 代已汇总于上方成绩榜与经验账本）。",
            "",
        ]
    for round_ in done_pos_rounds[-MAX_ARCHIVE_ROUNDS:]:
        gen = int(round_["generation"])
        evolver = round_.get("evolver") or {}
        lines += [f"## 第 {gen} 代（在任 `{round_['incumbent'][:12]}`）", ""]
        if evolver.get("status") and evolver["status"] not in ("finished", "timeout", "tool_loop_aborted"):
            lines += [f"评审会话状态：{evolver['status']} {evolver.get('error', '')}", ""]
        for candidate in round_["candidates"]:
            cname = str(candidate.get("name") or "")
            version = (candidate.get("digest") or "无有效版本")[:12]
            branch_info = (
                f"（束分支 {candidate['beam_branch']}，起点 "
                f"`{candidate.get('beam_parent_label') or str(candidate.get('beam_parent') or '')[:12]}`）"
                if candidate.get("beam_branch") is not None and candidate.get("beam_parent")
                else ""
            )
            lines.append(f"### 候选 {cname} `{version}` —— {candidate['status']}{branch_info}")
            hyp = candidate.get("hypothesis") if isinstance(candidate.get("hypothesis"), Mapping) else None
            ev_refs = (hyp.get("evidence_refs") or ()) if hyp else ()
            if ev_refs:
                lines.append("- 修改依据：" + "、".join(f"`{ref}`" for ref in ev_refs[:6]))
            if candidate.get("summary"):
                lines.append(f"- 摘要：{_clip(candidate['summary'], 600)}")
            changes = candidate.get("changes") or []
            if changes:
                listed = (f"{item['path']}（{item['status']}，+{item['added']} −{item['removed']}）"
                          for item in changes[:20])
                lines.append("- 改动：" + "，".join(listed))
            if candidate.get("problems"):
                lines.append(f"- 问题：{'；'.join(candidate['problems'][:5])}")
            if candidate.get("warnings"):
                lines.append(f"- 宿主检查的提醒：{'；'.join(candidate['warnings'][:5])}")
            smoke = candidate.get("smoke") or {}
            if smoke.get("tasks"):
                listed = (f"{task} {_signed(item['score']) if item.get('status') == 'ok' else item.get('status')}"
                          + (f"（在任版本的模板 {_signed(item['incumbent_score'])}）"
                             if isinstance(item.get("incumbent_score"), (int, float)) else "")
                          for task, item in smoke["tasks"].items())
                lines.append(f"- 模板试运行（本地检验期）：{'；'.join(listed)}")
            elif isinstance(smoke.get("score"), (int, float)):
                reference = smoke.get("incumbent_score")
                versus = f"，在任版本的模板 {_signed(reference)}" if isinstance(reference, (int, float)) else ""
                lines.append(f"- 模板试运行（本地检验期）：{_signed(smoke['score'])}{versus}")
            decision = candidate.get("decision")
            if decision:
                low, high = decision["interval"]
                per_task = "；".join(f"{item['task']} {_signed(item['delta'])}" for item in decision["tasks"])
                better = sum(1 for item in decision["tasks"] if (item.get("delta") or 0) > 0)
                lines.append(f"- 结果：Δ {_signed(decision['delta'], 4)} [{_signed(low)}, {_signed(high)}]，"
                             f"{decision['reason']}；各任务 {per_task}"
                             f"（{better}/{len(decision['tasks'])} 个任务好于当时的在任版本）")
                horizons = decision.get("horizons") or {}
                ordered_h = _sorted_horizon_items(horizons)
                if ordered_h:
                    h_text = "，".join(f"h={h} {_signed(val)}" for h, val in ordered_h)
                    lines.append(f"- 分时距平均变化：{h_text}")
                groups = decision.get("groups") or {}
                if isinstance(groups, Mapping) and len(groups) >= 2:
                    g_text = "，".join(
                        f"`{g}` {_signed(info.get('delta'))}（{info.get('tasks', '?')} 任务）"
                        for g, info in sorted(groups.items())
                        if isinstance(info, Mapping) and is_finite(info.get("delta"))
                    )
                    if g_text:
                        lines.append(f"- 分数据组平均变化：{g_text}")
                label = f"g{gen}{cname}"
                if candidate.get("digest") and archived.get(label) == candidate["digest"]:
                    lines.append(f"- 完整内容在工作区的 `archive/{label}/`，"
                                 "可以作为新候选的起点（`reset_candidate`）。")
                gains = decision.get("cells") or {}
                if gains:
                    ranked = sorted(gains.items(), key=lambda item: item[1])
                    worst = "，".join(f"{key} {_signed(value)}" for key, value in ranked[:3])
                    best = "，".join(f"{key} {_signed(value)}" for key, value in ranked[-3:])
                    lines.append(f"- 逐格平均变化：最差 {worst}；最好 {best}")
                diag_items = cand_cell_diags.get((gen, cname)) or ()
                if diag_items:
                    lines.append(
                        "- **⚠ 分任务弱格退化诊断"
                        f"（单任务落后在任或纪录 > {PER_TASK_CELL_DIAG_THRESHOLD:.2f}，防套件均值掩盖）**："
                    )
                    lines.extend(_format_per_task_cell_diag_lines(diag_items))
                reg_items = cand_regressions.get((gen, cname)) or ()
                if reg_items:
                    touched_docs = [
                        str(ch.get("path") or "")
                        for ch in changes
                        if isinstance(ch, Mapping)
                        and str(ch.get("path") or "") in ("memory/lessons.md", "instructions.md")
                    ]
                    if touched_docs:
                        doc_txt = "、".join(f"`{p}`" for p in touched_docs)
                        reg_txt = _format_regression_summary(reg_items)
                        lines.append(
                            f"- **⚠ 未核实/含任务退化经验提醒**：本候选引入单任务退化（{reg_txt}）"
                            f"并修改了 {doc_txt}，其中新增规则未经跨任务核实，请勿盲目沿用。"
                        )
            if candidate.get("proposal"):
                lines += ["", "提案（节选）：", "", "> " + _clip(candidate["proposal"], 1500).replace("\n", "\n> ")]
            lines.append("")
        promoted_digests = {c.get("digest") for c in round_["candidates"] if c.get("digest")}
        relay_stages = round_.get("relay_stages") or ()
        if relay_stages:
            screened_lines: list[str] = []
            for st in relay_stages:
                rankings = {r.get("name"): r for r in (st.get("ranking") or ()) if isinstance(r, dict)}
                for cand in st.get("candidates") or ():
                    if cand.get("carried_leader") or (cand.get("digest") and cand["digest"] in promoted_digests):
                        continue
                    rank = rankings.get(cand.get("name")) or {}
                    raw_delta = rank.get("mean_delta") if is_finite(rank.get("mean_delta")) else rank.get("delta")
                    raw_mean = rank.get("mean_score") if is_finite(rank.get("mean_score")) else rank.get("mean")
                    delta_s = _signed(raw_delta, 4)
                    mean_s = _signed(raw_mean, 4)
                    ver = str(cand.get("digest") or "无有效版本")[:12]
                    summ = _clip(cand.get("summary", ""), 240)
                    screened_lines.append(
                        f"- 接力阶段 {st.get('stage')} 候选 `{cand.get('label') or cand.get('name')}` `{ver}`："
                        f"初筛 Δ {delta_s}（均分 {mean_s}，未晋级终审）。{summ}"
                    )
            if screened_lines:
                lines += ["### 接力初筛未晋级候选（避免重复试错）", "", *screened_lines, ""]
        if round_.get("notes"):
            note_lines: list[str] = []
            for note in round_["notes"]:
                raw_text = str(note.get("text") or "")
                warn_prefix = _round_note_regression_warning(
                    raw_text, gen, round_.get("candidates") or (), cand_regressions
                )
                note_lines.append(f"- {warn_prefix}[{note.get('kind')}] {_clip(raw_text, NOTE_LIMIT)}")
            lines += ["评审员的笔记：", *note_lines, ""]
    return _bound_utf8_markdown("\n".join(lines) + "\n", MAX_ARCHIVE_BYTES)


def _template_score_map(
    view: Mapping[str, Any], records: Mapping[str, Mapping[str, Any]]
) -> dict[tuple[str, str], float]:
    """Collect known hidden-stage template scores keyed by ``(harness_digest, task_id)`` with zero extra judging."""

    found: dict[tuple[str, str], float] = {}
    for round_ in _completed_rounds(view):
        attr_pools = [round_.get("template_attribution")] + [
            st.get("template_attribution")
            for st in (round_.get("relay_stages") or ())
            if isinstance(st, Mapping)
        ]
        for attr in attr_pools:
            if not isinstance(attr, Mapping):
                continue
            for arm in (attr.get("arms") or {}).values():
                if not isinstance(arm, Mapping):
                    continue
                h_dig = str(arm.get("harness") or "")
                for tid, row in (arm.get("tasks") or {}).items():
                    tpl = (row.get("template") or {}) if isinstance(row, Mapping) else {}
                    sc = tpl.get("score")
                    if h_dig and tpl.get("status") == "ok" and isinstance(sc, (int, float)) and is_finite(sc):
                        found[(h_dig, str(tid))] = float(sc)
        for item in round_episodes(round_):
            if (
                item.get("fast_track")
                and item.get("status") == "finished"
                and score_usable(item.get("score_status"), item.get("score_rejudged"))
                and isinstance(item.get("score"), (int, float))
                and is_finite(item["score"])
            ):
                h_dig = str(item.get("harness") or "")
                tid = str(item.get("task") or "")
                if h_dig and tid:
                    found.setdefault((h_dig, tid), float(item["score"]))
    for rec in records.values():
        scored = rec.get("scored") or {}
        h_dig = str((rec.get("harness") or {}).get("digest") or "")
        tid = str(rec.get("task_id") or "")
        sc = scored.get("score")
        if (
            h_dig and tid and scored.get("start")
            and score_usable(scored.get("status"), scored.get("rejudged"))
            and isinstance(sc, (int, float)) and is_finite(sc)
        ):
            found.setdefault((h_dig, tid), float(sc))
    return found


def lessons(
    records: Iterable[dict[str, Any]],
    names: dict[str, str],
    *,
    transcripts_by_ep: Mapping[str, str] | None = None,
    template_scores: Mapping[tuple[str, str], float] | None = None,
    view: Mapping[str, Any] | None = None,
    candidate_regressions: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    materialized: Iterable[str] | None = None,
) -> str:
    rec_list = list(records)
    reg_by_digest: Mapping[str, Sequence[Mapping[str, Any]]]
    if candidate_regressions is not None:
        reg_by_digest = candidate_regressions
    elif view is not None:
        rec_by_ep = {str(r.get("episode") or ""): r for r in rec_list if r.get("episode")}
        reg_by_digest = _collect_archive_task_cell_intel(view, rec_by_ep)["cand_regressions_by_digest"]
    else:
        reg_by_digest = {}

    groups: dict[str, list[str]] = {"lesson": [], "dead_end": [], "finding": []}
    seen: set[str] = set()
    tx_map = transcripts_by_ep or {}
    tpl_map = template_scores or {}
    mat_set = set(materialized) if materialized is not None else None
    for record in rec_list:
        harness = (record.get("harness") or {}).get("digest", "")
        tid = str(record.get("task_id") or "")
        ep_id = str(record.get("episode") or "")
        tpl_score = tpl_map.get((harness, tid))
        tx_text = tx_map.get(ep_id, "")
        is_materialized = (mat_set is None) or (ep_id in mat_set)
        reg_items = reg_by_digest.get(harness) or ()
        reg_badge = (
            f"[⚠ 所属版本含任务退化（未核实）: {_format_regression_summary(reg_items)}]"
            if reg_items
            else ""
        )
        for note in record["notes"]:
            text = _clip(note.get("text", ""), NOTE_LIMIT)
            if not text or text in seen:
                continue
            seen.add(text)
            badge = episode_note_veracity_badge(
                record,
                text,
                template_score=tpl_score,
                transcript_text=tx_text,
                transcript_materialized=is_materialized,
            )
            prefix_bits = [b for b in (badge, reg_badge) if b]
            prefix = f"{' '.join(prefix_bits)} " if prefix_bits else ""
            tag = f"（`{tid}`，{names.get(harness, '')} `{harness[:12]}`，{ep_id}）"
            groups.setdefault(note.get("kind", "finding"), []).append(f"- {prefix}{text} {tag}")
    titles = {"lesson": "经验（lesson）", "dead_end": "无效方向（dead_end）", "finding": "发现（finding）"}
    lines = ["# 内循环智能体的笔记（含宿主客观可信度徽章）", "",
             "智能体在回合中用 note 记下的内容，按类型汇总、去重，并由宿主按隐藏期实测与轨迹核验自动标注客观徽章。"
             "注意：智能体只能看到较短的可见期与本地检验期，本地单窗的弱格或调参结论在更长隐藏期上常常反转"
             "（标 `❌ 反转`、`⚠ 所属版本含任务退化（未核实）` 或 `⚠ 声称多窗/前滚验证但未检出对应记录` 的条目"
             "切勿直接写入 `memory/lessons.md`），吸收前请先对照 `overview.md` 与 `archive.md` 核实。", ""]
    for kind, items in groups.items():
        if items:
            if len(items) > MAX_LESSONS_PER_KIND:
                omitted = len(items) - MAX_LESSONS_PER_KIND
                shown = items[-MAX_LESSONS_PER_KIND:]
                lines += [
                    f"## {titles.get(kind, kind)}",
                    "",
                    f"> 注：保留最近 {MAX_LESSONS_PER_KIND} 条（另有较早 {omitted} 条已省略）。",
                    "",
                    *shown,
                    "",
                ]
            else:
                lines += [f"## {titles.get(kind, kind)}", "", *items, ""]
    return _bound_utf8_markdown("\n".join(lines), MAX_LESSONS_BYTES)


def _block(text: str) -> list[str]:
    return [FENCE, text.replace(FENCE, "~~~~"), FENCE, ""]


def transcript(record: dict[str, Any], *, role: str) -> str:
    """The agent's sessions in one episode, from its recorded model calls ("" when none are stored)."""

    directory = Path(((record.get("finished") or {}).get("trajectory") or {}).get("dir", ""))
    if not directory.name:
        return ""
    found = session_threads(directory / "llm_calls.jsonl.gz", [record.get("root") or ""], TURN_LIMITS)
    if not found:
        return ""
    lines = [f"# 回合 {record['episode']} 的会话记录", "",
             f"- 任务 `{record['task_id']}`；{role}；模型 {record.get('model')}；{len(found)} 个线程。",
             "- 节选：系统提示和 DSH 注入的上下文只留一行说明；推理、回复、工具参数和结果过长时保留首尾。"
             "会话目录写成 `/workspace`。",
             "- 智能体在会话中看不到隐藏期；隐藏期成绩见同目录的 `summary.md`。", ""]
    for index, thread in enumerate(found):
        lines += [f"## 线程 {index + 1}/{len(found)}：{thread['label']}（{thread['calls']} 次模型调用）", ""]
        step = None
        for item in thread["steps"]:
            kind = item["kind"]
            if item.get("step") is not None and item["step"] != step:
                step = item["step"]
                lines += [f"### 第 {step} 步", ""]
            if kind == "system":
                lines += [f"（系统提示 {item['chars']} 字，略去）", ""]
            elif kind == "context":
                lines += [f"（DSH 注入的上下文，{item['chars']} 字，略去：{item['text']}）", ""]
            elif kind == "prompt":
                lines += ["### 宿主或上级智能体的消息", "", *_block(item["text"])]
            elif kind == "reasoning":
                lines += ["推理：", "", *_block(item["text"])]
            elif kind == "reply":
                lines += ["回复：", "", *_block(item["text"])]
            elif kind == "call":
                lines += [f"调用 `{item['name']}`：", "", *_block(item["text"])]
            elif kind == "result":
                lines += [f"结果（`{item['name'] or '工具'}`）：", "", *_block(item["text"])]
    text = "\n".join(lines)
    if len(text) > TRANSCRIPT_LIMIT:
        text = text[:TRANSCRIPT_LIMIT] + "\n\n…（记录过长，其余部分略去）\n"
    return text


def _scored_local(record: dict[str, Any]) -> float | None:
    """The local-check score of the program an episode was scored with."""

    scored = record.get("scored") or {}
    if scored.get("start"):
        return ((record.get("start") or {}).get("local") or {}).get("score")
    if scored.get("auto_ratchet"):
        found = next((item for item in record.get("evaluations") or () if item.get("n") == scored.get("n")), None)
        return ((found or {}).get("local") or {}).get("score")
    found = next((item for item in record["submissions"] if item.get("n") == scored.get("n")), None)
    return ((found or {}).get("local") or {}).get("score")


def _scored_source(record: dict[str, Any]) -> str:
    scored = record.get("scored") or {}
    return ("自动快照" if scored.get("auto") else
            f"第 {scored.get('n')} 次本地检验（自动保底）" if scored.get("auto_ratchet") else
            "起始程序（模板）" if scored.get("start")
            else f"第 {scored.get('n')} 次提交")


def program_diff(before: dict[str, bytes], after: dict[str, bytes], limit: int = CONTRAST_DIFF,
                 *, from_label: str = "差", to_label: str = "好") -> str:
    """A unified diff from one scored program to another (file name -> bytes, as ``submission_files`` reads)."""

    chunks = []
    for relative in sorted(before.keys() | after.keys()):
        old, new = before.get(relative), after.get(relative)
        if old == new:
            continue
        if b"\x00" in (old or b"") or b"\x00" in (new or b""):
            where = f"只在 {to_label} 中有" if old is None else f"只在 {from_label} 中有" if new is None else "不同"
            chunks.append(f"（{relative}：二进制文件，{where}）")
            continue
        chunks.append("\n".join(difflib.unified_diff(
            (old or b"").decode("utf-8", "replace").splitlines(), (new or b"").decode("utf-8", "replace").splitlines(),
            f"{from_label}/{relative}", f"{to_label}/{relative}", n=2, lineterm="")))
    return _clip("\n".join(chunks), limit)


def contrast_pairs(view: dict[str, Any], records: dict[str, dict[str, Any]]) -> list[tuple[float, str, str,
                                                                                         list[dict[str, Any]]]]:
    """(gap, harness, task, episodes from worst to best) for every version and task whose best and worst scored
    episodes differ by at least ``CONTRAST_GAP``.

    Excludes degenerate zero-progress timeout episodes so stalled/unsubmitted timeouts never fabricate artificial
    gaps. Once the incumbent advances beyond ``seed``, tier-sorts current-incumbent and post-seed pairs (Tier 0)
    ahead of obsolete ``seed``-only fallback pairs (Tier 1), ordering each tier by widest gap first.
    """

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen_eps: set[str] = set()
    for round_ in _completed_rounds(view):
        for item in round_episodes(round_):
            ep_id = item.get("episode") or ""
            if is_same_run_reuse(item) or item.get("fast_track") or (ep_id and ep_id in seen_eps):
                continue
            if ep_id:
                seen_eps.add(ep_id)
            record = records.get(ep_id)
            if (
                record is not None
                and _entry_scored_usable(item, record.get("scored"))
                and not _is_degenerate_contrast_episode(item, record)
                and isinstance((record.get("scored") or {}).get("score"), float)
            ):
                groups.setdefault((item["harness"], item["task"]), []).append(record)
    pairs = []
    for (harness, task), members in groups.items():
        ordered = sorted(members, key=lambda record: record["scored"]["score"])
        gap = ordered[-1]["scored"]["score"] - ordered[0]["scored"]["score"] if len(ordered) > 1 else 0.0
        if gap >= CONTRAST_GAP:
            pairs.append((gap, harness, task, ordered))
    inc_digest = str(view.get("incumbent") or "")
    seed_digest = str((view.get("seed") or {}).get("digest") or "")
    if not seed_digest:
        for rnd in view.get("rounds") or ():
            if isinstance(rnd, Mapping) and int(rnd.get("generation") or 0) == 0 and rnd.get("incumbent"):
                seed_digest = str(rnd["incumbent"])
                break
    inc_active = bool(inc_digest and seed_digest and inc_digest != seed_digest)
    if inc_active:
        pairs.sort(key=lambda item: (1 if item[1] == seed_digest else 0, -item[0], item[1], item[2]))
    else:
        pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    return pairs


def contrasts(
    view: dict[str, Any],
    records: dict[str, dict[str, Any]],
    names: dict[str, str],
    programs: dict[str, dict[str, bytes]],
    *,
    materialized: Iterable[str] | None = None,
    pairs: Sequence[tuple[float, str, str, list[dict[str, Any]]]] | None = None,
) -> str:
    """The best and the worst episode of one version on one task, for every such pair far enough apart."""

    resolved_pairs = list(pairs) if pairs is not None else contrast_pairs(view, records)
    mat_set = set(materialized) if materialized is not None else None
    lines = ["# 同一版本、同一任务的回合对照", "",
             "同一版 Harness 在同一个任务上的几个回合，提示完全相同，成绩却常常相差很大："
             "这个差别就是比较里回合间的噪声，也说明同一份说明下智能体有时做对、有时做错。"
             "下面每一组列出成绩最好和最差的回合、它们评分程序的差别"
             f"（差 → 好）和会话记录的位置；只列相差至少 {CONTRAST_GAP} 的组，按差距从大到小。"
             "可以对照两份会话记录，找出好回合做对了什么、差回合在哪一步走偏，"
             "再判断能否用说明、技能或模板让好的做法成为常态。",
             ""]
    if not resolved_pairs:
        lines.append(f"（目前没有相差 {CONTRAST_GAP} 以上的回合。）")
    for gap, harness, task, ordered in resolved_pairs[:CONTRAST_PAIRS]:
        best, worst = ordered[-1], ordered[0]
        lines += [f"## `{task}` · {names.get(harness, '')} `{harness[:12]}`：相差 {_signed(gap)}", "",
                  f"这个版本在这个任务上共 {len(ordered)} 个回合，隐藏期 "
                  + "、".join(_signed(record["scored"]["score"]) for record in reversed(ordered)) + "。", "",
                  "| | 回合 | 隐藏期 | 评分程序 | 评分程序的本地分 | 本地检验 / 提交 | 用时（秒） | token |",
                  "|---|---|---|---|---|---|---|---|"]
        for label, record in (("好", best), ("差", worst)):
            finished = record.get("finished") or {}
            lines.append(f"| {label} | `{record['episode']}` | {_signed(record['scored']['score'], 4)} | "
                         f"{_scored_source(record)} | {_signed(_scored_local(record), 4)} | "
                         f"{len(record['evaluations'])} / {len(record['submissions'])} | "
                         f"{finished.get('seconds', '–')} | {finished.get('tokens') or 0:,} |")
        worst_prog = programs.get(worst["episode"])
        best_prog = programs.get(best["episode"])
        patch = program_diff(worst_prog, best_prog) if (worst_prog and best_prog) else ""
        lines += ["", "评分程序的差别（差 → 好）：", ""]
        lines += [FENCE + "diff", patch.replace(FENCE, "~~~~"), FENCE, ""] if patch else [
            "（两个回合评分的程序相同，或其中一个没有存下程序。）", ""]
        tx_links = [
            f"`episodes/{record['episode'].replace(':', '-')}/transcript.md`"
            for record in (best, worst)
            if mat_set is None or record["episode"] in mat_set
        ]
        if tx_links:
            lines += ["会话记录：" + "、".join(tx_links), ""]
        else:
            lines += ["会话记录：（该对照回合未物化完整会话记录。）", ""]
    return "\n".join(lines) + "\n"


def _run_header_allowed(
    body: Mapping[str, Any],
    *,
    train: set[str],
    model_tools_enabled: bool,
    mode: str,
    method_registry_digest: Any,
) -> bool:
    """Return True iff one evolution run's header satisfies task-subset, Mode A/B, and research-mode isolation."""

    cfg = body.get("config") if isinstance(body.get("config"), Mapping) else {}
    other_model_tools = bool(cfg.get("model_tools_enabled", False))
    if not model_tools_enabled and other_model_tools:
        return False  # one-way isolation: Mode A never reads or inherits from Mode B runs
    other_mode = cfg.get("method_research", "internal")
    if other_mode != "internal" and (
        mode != other_mode or method_registry_digest != body.get("method_registry_digest")
    ):
        return False  # a supplied source must not leak into a run set up for blind discovery
    theirs = set((body.get("suite") or {}).get("train") or [])
    return bool(theirs and theirs <= train)


def _collect_run_provenance_digests(other: Mapping[str, Any]) -> list[str]:
    """Collect unique harness digests inside ``other`` whose upstream provenance could carry cross-run leakage."""

    digests: list[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        s = str(raw or "").strip()
        if s and s not in seen:
            seen.add(s)
            digests.append(s)

    seed = other.get("seed") if isinstance(other.get("seed"), Mapping) else {}
    _add(seed.get("digest"))
    _add(other.get("incumbent"))
    for step in other.get("bootstrap_steps") or ():
        if not isinstance(step, Mapping):
            continue
        for key in ("candidates", "frontier"):
            for cand in step.get(key) or ():
                if isinstance(cand, Mapping):
                    _add(cand.get("digest"))
                    raw_base = cand.get("base")
                    if isinstance(raw_base, Mapping):
                        _add(raw_base.get("digest"))
                    _add(cand.get("base_digest"))
                    _add(cand.get("beam_parent"))
                    _add(cand.get("parent"))
    for rnd in other.get("rounds") or ():
        if not isinstance(rnd, Mapping):
            continue
        _add(rnd.get("incumbent"))
        cand_pools: list[Any] = list(rnd.get("candidates") or ())
        for st in rnd.get("relay_stages") or ():
            if isinstance(st, Mapping):
                cand_pools.extend(st.get("candidates") or ())
        for cand in cand_pools:
            if not isinstance(cand, Mapping):
                continue
            _add(cand.get("digest"))
            raw_base = cand.get("base")
            if isinstance(raw_base, Mapping):
                _add(raw_base.get("digest"))
            _add(cand.get("base_digest"))
            _add(cand.get("beam_parent"))
            _add(cand.get("parent"))
    return digests


class _CachedProvenanceLedger:
    """Single-pass read-through cache adapter over ``Ledger`` for ``ancestry.provenance_runs()``.

    Ensures ``related_runs()`` delegates 100% of provenance DAG construction to ``ancestry.provenance_runs``
    (single source of truth for holdout/Mode-A isolation) while scanning the SQLite ledger at most once.
    """

    def __init__(self, ledger: Ledger) -> None:
        self._ledger = ledger
        self._runs_cache: dict[str | None, list[str]] = {}
        self._events_cache: dict[tuple[tuple[str, ...], tuple[str, ...] | None], dict[str, list[Any]]] = {}

    def runs(self, first: str | None = None) -> list[str]:
        if first not in self._runs_cache:
            self._runs_cache[first] = list(self._ledger.runs(first=first))
        return self._runs_cache[first]

    def events_by_runs(
        self,
        run_ids: Iterable[str],
        *,
        kinds: Iterable[str] | None = None,
    ) -> dict[str, list[Any]]:
        r_key = tuple(run_ids)
        k_key = tuple(kinds) if kinds is not None else None
        cache_key = (r_key, k_key)
        if cache_key not in self._events_cache:
            self._events_cache[cache_key] = self._ledger.events_by_runs(r_key, kinds=kinds)
        return self._events_cache[cache_key]


def related_runs(ledger: Ledger, view: dict[str, Any]) -> list[dict[str, Any]]:
    """Every other evolution run whose training tasks and full transitive provenance DAG are all among this run's
    allowed training tasks and isolation boundaries, folded, newest first.

    Blocks both direct and multi-hop transitive holdout, Mode B -> Mode A, and external ``method_research``
    leakage by verifying every ancestor run discovered via ``ancestry.provenance_runs()`` and
    ``seed.from_run``.
    """

    train = set((view.get("suite") or {}).get("train") or [])
    if not train:
        return []
    mode = (view.get("config") or {}).get("method_research", "internal")
    model_tools_enabled = bool((view.get("config") or {}).get("model_tools_enabled", False))
    registry_digest = view.get("method_registry_digest")
    current_run_id = str(view.get("run_id") or "")

    header_cache: dict[str, Mapping[str, Any] | None] = {}
    allowed_cache: dict[str, bool] = {}
    cached_prov_ledger = _CachedProvenanceLedger(ledger)
    prov_cache: dict[str, set[str]] = {}

    def _provenance_for_digest(dig: str, exclude_run: str) -> set[str]:
        if dig not in prov_cache:
            prov_cache[dig] = provenance_runs(cached_prov_ledger, dig)  # type: ignore[arg-type]
        found_runs = prov_cache[dig]
        return found_runs - {exclude_run} if exclude_run in found_runs else found_runs

    def _run_start_body(rid: str) -> Mapping[str, Any] | None:
        if rid not in header_cache:
            ev = ledger.first(rid)
            header_cache[rid] = ev.body if (ev is not None and ev.kind == "evolve_started") else None
        return header_cache[rid]

    def _is_run_allowed(rid: str) -> bool:
        if rid == current_run_id:
            return True
        if rid not in allowed_cache:
            body = _run_start_body(rid)
            if body is None:
                allowed_cache[rid] = False  # fail-closed: unverifiable external provenance run
            else:
                allowed_cache[rid] = _run_header_allowed(
                    body,
                    train=train,
                    model_tools_enabled=model_tools_enabled,
                    mode=mode,
                    method_registry_digest=registry_digest,
                )
        return allowed_cache[rid]

    def _provenance_clean(other: Mapping[str, Any], run_id: str) -> bool:
        checked_runs: set[str] = {run_id, current_run_id}
        pending_runs: list[str] = []
        digests_to_check = _collect_run_provenance_digests(other)
        checked_digests: set[str] = set()

        seed_from = str((other.get("seed") or {}).get("from_run") or "").strip()
        if seed_from and seed_from not in checked_runs:
            pending_runs.append(seed_from)

        while pending_runs or digests_to_check:
            while pending_runs:
                anc_run = pending_runs.pop()
                if anc_run in checked_runs:
                    continue
                checked_runs.add(anc_run)
                if not _is_run_allowed(anc_run):
                    return False
                anc_body = _run_start_body(anc_run)
                if anc_body is not None:
                    anc_seed = anc_body.get("seed") if isinstance(anc_body.get("seed"), Mapping) else {}
                    next_from = str(anc_seed.get("from_run") or "").strip()
                    if next_from and next_from not in checked_runs:
                        pending_runs.append(next_from)
                    next_dig = str(anc_seed.get("digest") or "").strip()
                    if next_dig and next_dig not in checked_digests:
                        digests_to_check.append(next_dig)
            while digests_to_check:
                dig = digests_to_check.pop()
                if dig in checked_digests:
                    continue
                checked_digests.add(dig)
                for anc_run in _provenance_for_digest(dig, run_id):
                    if anc_run not in checked_runs:
                        pending_runs.append(anc_run)
        return True

    found = []
    for run_id in reversed(ledger.runs(first="evolve_started")):
        if run_id == current_run_id:
            continue
        if not _is_run_allowed(run_id):
            continue
        try:
            other = fold(ledger.events(run_id))
        except (ValueError, KeyError):
            continue
        if not _run_header_allowed(
            other,
            train=train,
            model_tools_enabled=model_tools_enabled,
            mode=mode,
            method_registry_digest=registry_digest,
        ):
            continue
        if not _provenance_clean(other, run_id):
            continue
        found.append(other)
    return found


def same_tasks(view: dict[str, Any], other: dict[str, Any]) -> bool:
    """Whether two runs compared their versions on exactly the same training tasks."""

    return (sorted((view.get("suite") or {}).get("train") or [])
            == sorted((other.get("suite") or {}).get("train") or []))


def version_label(run_id: str, generation: int, name: str, *, current: str) -> str:
    """How the evolver's workspace names a candidate: ``g2b`` in this run, ``35ad33-g1b`` in an earlier one."""

    own = f"g{generation}{name}"
    return own if run_id == current else f"{run_id.partition(':')[2][:6]}-{own}"


def prior_runs(ledger: Ledger, view: dict[str, Any], runs: Sequence[dict[str, Any]] | None = None,
               archived: Mapping[str, Any] | None = None) -> str:
    """Earlier runs whose training tasks are all among this run's (``related_runs``): their candidates' outcomes
    and their evolvers' notes; ``archived`` says which candidates the evolver's ``archive/`` holds (see
    ``archive``)."""

    archived = _archived(archived)
    ours = len((view.get("suite") or {}).get("train") or [])
    blocks = []
    for other in related_runs(ledger, view) if runs is None else runs:
        run_id = other["run_id"]
        rounds = [round_ for round_ in other["rounds"] if round_["generation"] > 0]
        if not rounds and not other["notes"]:
            continue
        seed = other.get("seed") or {}
        status = RUN_STATUS.get(other["status"], other["status"])
        theirs = len((other.get("suite") or {}).get("train") or [])
        tasks = ("训练任务与本次相同" if same_tasks(view, other) else
                 f"训练任务 {theirs} 个，都是本次 {ours} 个训练任务中的；它比较过的版本可以在本次原样再比较一次")
        lines = [f"## `{run_id}`（{str(other.get('started_at', ''))[:10]}，起点 {seed.get('name', '')} "
                 f"`{str(seed.get('digest', ''))[:12]}`，{status}，采纳 {len(other['adoptions'])} 次；{tasks}）", ""]
        for round_ in rounds:
            promoted_digests = {c.get("digest") for c in round_["candidates"] if c.get("digest")}
            for candidate in round_["candidates"]:
                decision = candidate.get("decision") or {}
                result = (f"Δ {_signed(decision['delta'], 4)}，{decision.get('reason')}"
                          if isinstance(decision.get("delta"), (int, float)) else candidate.get("status", ""))
                adopted = "（采纳）" if candidate.get("status") == "adopted" else ""
                label = version_label(run_id, round_["generation"], candidate["name"], current=view["run_id"])
                stored = candidate.get("digest") and archived.get(label) == candidate["digest"]
                copy = f"完整内容在 `archive/{label}/`。" if stored else ""
                lines.append(f"- 第 {round_['generation']} 代候选 {candidate['name']} "
                             f"`{str(candidate.get('digest') or '')[:12]}`：{result}{adopted}。"
                             f"{_clip(candidate.get('summary', ''), 300)}{copy}")
            for st in round_.get("relay_stages") or ():
                rankings = {r.get("name"): r for r in (st.get("ranking") or ()) if isinstance(r, dict)}
                for cand in st.get("candidates") or ():
                    if cand.get("carried_leader") or (cand.get("digest") and cand["digest"] in promoted_digests):
                        continue
                    rank = rankings.get(cand.get("name")) or {}
                    raw_delta = rank.get("mean_delta") if is_finite(rank.get("mean_delta")) else rank.get("delta")
                    delta_s = _signed(raw_delta, 4)
                    lines.append(
                        f"- 第 {round_['generation']} 代接力阶段 {st.get('stage')} 候选 "
                        f"`{cand.get('label') or cand.get('name')}` `{str(cand.get('digest') or '')[:12]}`："
                        f"初筛 Δ {delta_s}（未晋级终审）。{_clip(cand.get('summary', ''), 240)}"
                    )
        if other.get("notes"):
            other_intel = _collect_archive_task_cell_intel(other)
            other_reg = other_intel["cand_regressions_by_key"]
            by_gen_cands = {
                int(r.get("generation") or 0): (r.get("candidates") or ())
                for r in rounds
                if isinstance(r, Mapping)
            }
            prior_note_lines: list[str] = []
            for note in other["notes"]:
                raw_text = str(note.get("text") or "")
                n_gen = note.get("generation")
                warn_prefix = (
                    _round_note_regression_warning(
                        raw_text, int(n_gen), by_gen_cands.get(int(n_gen), ()), other_reg
                    )
                    if isinstance(n_gen, int) and n_gen > 0
                    else ""
                )
                prior_note_lines.append(f"- {warn_prefix}[{note.get('kind')}] {_clip(raw_text, 600)}")
            lines += ["", "评审员的笔记：", *prior_note_lines]
        blocks.append("\n".join(lines))
    if not blocks:
        return ""
    head = ["# 以往运行的候选与评审笔记", "",
            "训练任务都在本次之内（与本次相同，或是本次训练任务的一部分）的其他进化运行，新的在前：每个候选的结果和一句话摘要，"
            "以及那些运行的评审员记下的经验和无效方向。它们的在任版本可能和本次不同，增益是相对当时的在任版本、"
            "在那次的训练任务上算的。用来避免重复已经失败的方向，也可以从其中的候选出发（在 `archive/` 里的那些）。"
            "训练任务与本次相同的运行里比较过的版本，原样提交不会再运行；训练任务比本次少的运行里比较过的版本，"
            "可以原样在本次的全部训练任务上再比较一次：任务更多，检验更有力。"
            "有本次训练任务之外的任务的运行不在这里（它们的证据可能涉及本次的留出任务）。", ""]
    return _clip("\n".join(head) + "\n" + "\n\n".join(blocks), PRIOR_LIMIT) + "\n"


def _skill_names(harness: Any) -> list[str]:
    root = getattr(harness, "root", None)
    if root is None:
        return []
    skills_dir = Path(root) / "skills"
    if not skills_dir.is_dir():
        return []
    return sorted(p.name for p in skills_dir.iterdir() if p.is_dir() and not p.name.startswith("."))


def _harness_skill_map(harnesses: Mapping[str, Any] | None) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for key, item in (harnesses or {}).items():
        digest = getattr(item, "digest", None) or str(key)
        skills = _skill_names(item)
        if skills and digest not in found:
            found[digest] = skills
    return found


def _invoked_skills_from_calls(record: dict[str, Any]) -> set[str] | None:
    """Parse exact ``skill`` tool invocations from ``llm_calls.jsonl.gz`` when ``activity.skills`` is absent."""

    tdir = Path(((record.get("finished") or {}).get("trajectory") or {}).get("dir", ""))
    calls_path = tdir / "llm_calls.jsonl.gz"
    if not tdir.name or not calls_path.is_file():
        return None
    found: set[str] = set()
    try:
        with gzip.open(calls_path, "rt", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if '"skill"' not in line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                msg = (row.get("reply") or {}).get("message") or {}
                for tc in msg.get("tool_calls") or ():
                    fn = tc.get("function") or {}
                    if (fn.get("name") or tc.get("name")) != "skill":
                        continue
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except ValueError:
                        continue
                    if isinstance(args, dict) and args.get("name"):
                        found.add(str(args["name"]).lower())
    except (OSError, EOFError, zipfile.BadZipFile):
        return None
    return found


def _episode_skill_set(record: dict[str, Any], known_skills: Sequence[str], transcript_text: str = "") -> set[str]:
    finished = record.get("finished") or {}
    activity = finished.get("activity") or {}
    if isinstance(activity.get("skills"), dict) and (activity.get("sessions") or activity["skills"]):
        return {str(k).lower() for k, v in activity["skills"].items() if v}
    parsed = _invoked_skills_from_calls(record)
    if parsed is not None:
        return parsed
    # Fallback when no trajectory files exist (e.g. unit tests): inspect transcript/final_text/notes
    haystack = " ".join([
        transcript_text,
        str(finished.get("final_text") or ""),
        *(str(note.get("text") or "") for note in record.get("notes") or ()),
    ]).lower()
    return {s.lower() for s in known_skills if s.lower() in haystack}


def _best_eval_detail(record: dict[str, Any]) -> tuple[float | None, bool, str]:
    best_score: float | None = None
    any_passed = False
    best_reason = ""
    for ev in record.get("evaluations") or ():
        sc = (ev.get("local") or {}).get("score")
        sel = ev.get("local_selection") or {}
        if sel.get("passed"):
            any_passed = True
        if isinstance(sc, (int, float)) and np.isfinite(sc):
            val = float(sc)
            if best_score is None or val > best_score:
                best_score = val
                best_reason = str(sel.get("reason") or "")
    for sub in record.get("submissions") or ():
        sel = sub.get("local_selection") or {}
        sc = (sub.get("local") or {}).get("score")
        if isinstance(sc, (int, float)) and np.isfinite(sc):
            val = float(sc)
            if best_score is None or val >= best_score:
                best_score = val
                if sel.get("reason"):
                    best_reason = str(sel["reason"])
    return best_score, any_passed, best_reason


def _subset_skill(err: np.ndarray, base_err: np.ndarray, mask: np.ndarray) -> float | None:
    ok = mask & np.isfinite(err) & np.isfinite(base_err)
    if int(ok.sum()) < 4:
        return None
    rmse = float(np.sqrt(np.mean(err[ok] ** 2)))
    b_rmse = float(np.sqrt(np.mean(base_err[ok] ** 2)))
    denom = max(rmse, b_rmse)
    if denom <= 1e-12:
        return 0.0
    return (b_rmse - rmse) / denom


def _causal_radiation_column(origins: Any) -> str | None:
    cols = getattr(origins, "columns", None)
    if not cols:
        return None
    for preferred in ("outside_radiation", "solar_radiation", "global_radiation", "radiation"):
        if preferred in cols:
            return preferred
    for col in cols:
        low = str(col).lower()
        if ("radiation" in low or "solar" in low) and "cum" not in low:
            return str(col)
    return None


def _causal_event_column(origins: Any, horizon: int) -> tuple[str, np.ndarray] | None:
    """Find a causal binary scheduled-action/event column (e.g. ``action_next_1``) usable for regime splits."""

    cols = getattr(origins, "columns", None)
    if not cols or not hasattr(origins, "past"):
        return None
    spec_fn = getattr(origins, "spec", None)
    preferred_tokens = (f"_{horizon}d", f"next_{horizon}", f"within_{horizon}", "next_1", "within_")
    candidates: list[tuple[int, str]] = []
    for col in cols:
        name = str(col)
        role = ""
        if callable(spec_fn):
            try:
                role = str(getattr(spec_fn(name), "role", "") or "")
            except (KeyError, ValueError, TypeError):
                role = ""
        if role not in ("action", "control", "schedule", "event"):
            continue
        low = name.lower()
        prio = 10
        for idx, tok in enumerate(preferred_tokens):
            if tok in low:
                prio = idx
                break
        candidates.append((prio, name))
    for _, name in sorted(candidates):
        try:
            arr = np.asarray(origins.past(name, 0), dtype=float)
        except (KeyError, ValueError, TypeError):
            continue
        fin = np.isfinite(arr)
        if int(fin.sum()) < 10:
            continue
        uniq = np.unique(arr[fin])
        if (
            uniq.size == 2
            and np.all((uniq == 0.0) | (uniq == 1.0))
            and int((fin & (arr > 0.5)).sum()) >= 4
            and int((fin & (arr <= 0.5)).sum()) >= 4
        ):
            return name, arr
    return None


def render_local_residual_profile(
    local_evals: Mapping[str, Any] | None,
    season_by_task: Mapping[str, int] | None = None,
    task_steps: Mapping[str, str] | None = None,
) -> list[str]:
    """Zero-leakage physical regime & causal transition breakdown strictly from ``LOCAL_STAGE`` (calibration_uq).

    Flags the dominant error-energy diurnal phase by **normalized MSE share** (not lowest relative skill, which
    previously misflagged low-variance nighttime Q1), and splits transition/radiation/action-event regimes strictly on
    origin-known causal observables (eliminating denominator selection bias from future ``|base_err|``).
    """

    if not local_evals:
        return []
    diurnal_phase_labels = (
        (0, "Q1 夜间/黎明前 [0, S/4)"),
        (1, "Q2 日出/上午爬坡 [S/4, S/2)"),
        (2, "Q3 正午/午后峰值 [S/2, 3S/4)"),
        (3, "Q4 傍晚/入夜过渡 [3S/4, S)"),
    )
    generic_phase_labels = (
        (0, "Q1 周期第1象限 [0, S/4)"),
        (1, "Q2 周期第2象限 [S/4, S/2)"),
        (2, "Q3 周期第3象限 [S/2, 3S/4)"),
        (3, "Q4 周期第4象限 [3S/4, S)"),
    )
    step_by_task: dict[str, str] = {}
    for tid, ev in local_evals.items():
        st_obj = getattr(ev, "stage", None)
        if st_obj is None or getattr(st_obj, "name", None) != LOCAL_STAGE:
            continue
        origins_obj = getattr(st_obj, "origins", None)
        step_s = str(getattr(getattr(origins_obj, "_frame", None), "step", "") or "").strip()
        if step_s:
            step_by_task[str(tid)] = step_s
    if task_steps:
        for tid, raw_step in task_steps.items():
            step_s = str(raw_step or "").strip()
            if step_s:
                step_by_task[str(tid)] = step_s
    distinct_steps = {st for st in step_by_task.values() if st}
    multi_unit = len(distinct_steps) > 1

    seen_phase_specs: list[tuple[str, int]] = []
    phase_vals: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
    phase_mse_shares: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
    phase_base_shares: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
    jump_by_h: dict[HorizonKey, list[float]] = {}
    steady_by_h: dict[HorizonKey, list[float]] = {}
    jump_mse_by_h: dict[HorizonKey, list[float]] = {}
    high_rad_by_h: dict[HorizonKey, list[float]] = {}
    low_rad_by_h: dict[HorizonKey, list[float]] = {}
    high_rad_mse_by_h: dict[HorizonKey, list[float]] = {}
    event_on_by_h: dict[HorizonKey, list[float]] = {}
    event_off_by_h: dict[HorizonKey, list[float]] = {}
    event_mse_by_h: dict[HorizonKey, list[float]] = {}
    event_cols_by_h: dict[HorizonKey, set[str]] = {}

    for task_id, ev in local_evals.items():
        stage = getattr(ev, "stage", None)
        if stage is None or getattr(stage, "name", None) != LOCAL_STAGE:
            continue  # strictly enforce zero hidden-stage / sealed-stage access
        pred = getattr(ev, "predicted", None)
        obs = getattr(stage, "observed", None)
        base = getattr(stage, "baseline", None)
        times = getattr(stage, "time", None)
        cells = getattr(stage, "cells", None)
        origins = getattr(stage, "origins", None)
        if pred is None or obs is None or base is None or times is None or not cells:
            continue
        season = int((season_by_task or {}).get(task_id) or 24)
        seen_phase_specs.append((step_by_task.get(str(task_id), ""), season))
        pred_arr = np.asarray(pred, dtype=float)
        obs_arr = np.asarray(obs, dtype=float)
        base_arr = np.asarray(base, dtype=float)
        if pred_arr.ndim != 2 or pred_arr.shape != obs_arr.shape or base_arr.shape != obs_arr.shape:
            continue
        err_mat = pred_arr - obs_arr
        base_err_mat = base_arr - obs_arr
        t_arr = np.asarray(times, dtype=np.int64)

        rad_arr: np.ndarray | None = None
        rad_col = _causal_radiation_column(origins) if origins is not None else None
        if rad_col is not None and hasattr(origins, "past"):
            try:
                cand_rad = np.asarray(origins.past(rad_col, 0), dtype=float)
                if cand_rad.size == err_mat.shape[1]:
                    rad_arr = cand_rad
            except (KeyError, ValueError, TypeError):
                rad_arr = None

        task_step = step_by_task.get(str(task_id), "")
        event_cache: dict[int, tuple[str, np.ndarray] | None] = {}
        for c_idx, cell in enumerate(cells):
            if c_idx >= err_mat.shape[0]:
                break
            h = int(getattr(cell, "horizon", 1))
            hk: HorizonKey = f"{task_step}:{h}" if (multi_unit and task_step) else (f"step:{h}" if multi_unit else h)
            if origins is not None and h not in event_cache:
                ev_hit = _causal_event_column(origins, h)
                event_cache[h] = ev_hit if (ev_hit is not None and ev_hit[1].size == err_mat.shape[1]) else None
            target_name = str(getattr(cell, "target", "") or "")
            err = err_mat[c_idx]
            b_err = base_err_mat[c_idx]
            fin = np.isfinite(err) & np.isfinite(b_err)
            tot_sq = float(np.sum(err[fin] ** 2)) if fin.any() else 0.0
            tot_bsq = float(np.sum(b_err[fin] ** 2)) if fin.any() else 0.0
            if season >= 4 and t_arr.size == err.size:
                target_phase = (t_arr + h) % season
                q_idx = np.clip((target_phase * 4) // season, 0, 3)
                for q in range(4):
                    q_mask = q_idx == q
                    sk = _subset_skill(err, b_err, q_mask)
                    if sk is not None:
                        phase_vals[q].append(sk)
                    q_fin = fin & q_mask
                    if int(q_fin.sum()) >= 4:
                        if tot_sq > 1e-12:
                            phase_mse_shares[q].append(float(np.sum(err[q_fin] ** 2)) / tot_sq)
                        if tot_bsq > 1e-12:
                            phase_base_shares[q].append(float(np.sum(b_err[q_fin] ** 2)) / tot_bsq)

            # Causal origin-known step rate |y(t) - y(t-1)| (zero future-target denominator selection bias).
            causal_jump: np.ndarray | None = None
            if origins is not None and target_name and hasattr(origins, "past"):
                try:
                    y0 = np.asarray(origins.past(target_name, 0), dtype=float)
                    y1 = np.asarray(origins.past(target_name, 1), dtype=float)
                    if y0.size == err.size and y1.size == err.size:
                        causal_jump = np.abs(y0 - y1)
                except (KeyError, ValueError, TypeError):
                    causal_jump = None
            if causal_jump is not None:
                c_fin = fin & np.isfinite(causal_jump)
                if int(c_fin.sum()) >= 12:
                    thresh = float(np.quantile(causal_jump[c_fin], 0.75))
                    j_mask = c_fin & (causal_jump >= thresh)
                    s_mask = c_fin & (causal_jump < thresh)
                    if thresh <= 0.0 or not s_mask.any():
                        j_mask = c_fin & (causal_jump > thresh)
                        s_mask = c_fin & (causal_jump <= thresh)
                    j_sk = _subset_skill(err, b_err, j_mask)
                    s_sk = _subset_skill(err, b_err, s_mask)
                    if j_sk is not None and s_sk is not None:
                        jump_by_h.setdefault(hk, []).append(j_sk)
                        steady_by_h.setdefault(hk, []).append(s_sk)
                        c_tot_sq = float(np.sum(err[c_fin] ** 2))
                        if c_tot_sq > 1e-12:
                            jump_mse_by_h.setdefault(hk, []).append(float(np.sum(err[j_mask] ** 2)) / c_tot_sq)

            if rad_arr is not None:
                r_fin = fin & np.isfinite(rad_arr)
                pos_rad = rad_arr[r_fin & (rad_arr > 1e-6)]
                if int(r_fin.sum()) >= 16 and pos_rad.size >= 8:
                    r_thr = float(np.median(pos_rad))
                    hi_mask = r_fin & (rad_arr >= r_thr)
                    lo_mask = r_fin & (rad_arr < r_thr)
                    hi_sk = _subset_skill(err, b_err, hi_mask)
                    lo_sk = _subset_skill(err, b_err, lo_mask)
                    if hi_sk is not None and lo_sk is not None:
                        high_rad_by_h.setdefault(hk, []).append(hi_sk)
                        low_rad_by_h.setdefault(hk, []).append(lo_sk)
                        r_tot_sq = float(np.sum(err[r_fin] ** 2))
                        if r_tot_sq > 1e-12:
                            high_rad_mse_by_h.setdefault(hk, []).append(float(np.sum(err[hi_mask] ** 2)) / r_tot_sq)

            ev_hit = event_cache.get(h)
            if ev_hit is not None:
                ev_col, ev_arr = ev_hit
                e_fin = fin & np.isfinite(ev_arr)
                on_mask = e_fin & (ev_arr > 0.5)
                off_mask = e_fin & (ev_arr <= 0.5)
                on_sk = _subset_skill(err, b_err, on_mask)
                off_sk = _subset_skill(err, b_err, off_mask)
                if on_sk is not None and off_sk is not None:
                    event_on_by_h.setdefault(hk, []).append(on_sk)
                    event_off_by_h.setdefault(hk, []).append(off_sk)
                    event_cols_by_h.setdefault(hk, set()).add(ev_col)
                    e_tot_sq = float(np.sum(err[e_fin] ** 2))
                    if e_tot_sq > 1e-12:
                        event_mse_by_h.setdefault(hk, []).append(float(np.sum(err[on_mask] ** 2)) / e_tot_sq)

    has_phase = any(phase_vals.values())
    if not has_phase and not jump_by_h and not high_rad_by_h and not event_on_by_h:
        return []

    all_diurnal = bool(seen_phase_specs) and all(
        is_diurnal_cycle(st, seas) if st else (seas == 24)
        for st, seas in seen_phase_specs
    )
    if has_phase:
        phase_desc = "日内相位" if all_diurnal else "周期相位"
        intro = f"按目标时刻{phase_desc}的**归一化 MSE 占比**（定位主误差能量来源）及**因果可观测物理工况**拆解："
    else:
        intro = "按**因果可观测物理工况**（剧烈跃迁段与计划干预/事件段）拆解本地残差与误差能量占比："

    out = [
        "",
        "### 在任模板本地检验期残差物理工况画像（`calibration_uq`，零隐藏期泄漏）",
        "",
        intro,
        "",
    ]
    phase_labels = diurnal_phase_labels if all_diurnal else generic_phase_labels
    if any(phase_vals.values()):
        out += [
            "| 目标时刻相位段 | 归一化 MSE 占比 | 基线方差占比 | 本地相对技能 | 诊断提示 |",
            "|---|---:|---:|---:|---|",
        ]
        means_q = {q: m for q, vals in phase_vals.items() if vals and (m := _mean(vals)) is not None}
        mse_q = {q: m for q, vals in phase_mse_shares.items() if vals and (m := _mean(vals)) is not None}
        base_q = {q: m for q, vals in phase_base_shares.items() if vals and (m := _mean(vals)) is not None}
        dominant_q = max(mse_q, key=mse_q.__getitem__) if mse_q else -1
        weakest_skill_q = min(means_q, key=means_q.__getitem__) if means_q else -1
        for q, title in phase_labels:
            if not phase_vals[q]:
                continue
            val = means_q.get(q)
            m_share = mse_q.get(q)
            b_share = base_q.get(q)
            m_txt = f"{m_share:.1%}" if m_share is not None else "–"
            b_txt = f"{b_share:.1%}" if b_share is not None else "–"
            if q == dominant_q:
                hint = "⚠ 主误差来源（贡献最高 MSE 占比，优先攻坚该相位特征与动力学）"
            elif q == weakest_skill_q and m_share is not None and m_share < 0.20:
                hint = "低方差时段（MSE 占比低，相对技能受分母偏小影响，勿过度调参）"
            else:
                hint = "常规"
            out.append(f"| {title} | {m_txt} | {b_txt} | {_signed(val, 4)} | {hint} |")
        out.append("")
    if jump_by_h:
        out += [
            "| 预报时距 | 剧烈跃迁段技能 (因果 Top 25% \\|Δy_t\\|) "
            "| 平稳段技能 (其余 75%) | 跃迁 − 平稳差值 | 跃迁段 MSE 占比 |",
            "|---|---:|---:|---:|---:|",
        ]
        for h in sorted(jump_by_h, key=_horizon_sort_key):
            jv = _mean(jump_by_h.get(h, []))
            sv = _mean(steady_by_h.get(h, []))
            diff_v = (jv - sv) if (jv is not None and sv is not None) else None
            jm = _mean(jump_mse_by_h.get(h, []))
            jm_txt = f"{jm:.1%}" if jm is not None else "–"
            out.append(f"| `h={h}` | {_signed(jv, 4)} | {_signed(sv, 4)} | {_signed(diff_v, 4)} | {jm_txt} |")
        out.append("")
    if high_rad_by_h:
        out += [
            "| 预报时距 | 起点高辐射/强日照技能 (`rad_t`) | 起点弱辐射/夜间技能 "
            "| 强 − 弱差值 | 起点强辐射段 MSE 占比 |",
            "|---|---:|---:|---:|---:|",
        ]
        for h in sorted(high_rad_by_h, key=_horizon_sort_key):
            hv = _mean(high_rad_by_h.get(h, []))
            lv = _mean(low_rad_by_h.get(h, []))
            diff_v = (hv - lv) if (hv is not None and lv is not None) else None
            hm = _mean(high_rad_mse_by_h.get(h, []))
            hm_txt = f"{hm:.1%}" if hm is not None else "–"
            out.append(f"| `h={h}` | {_signed(hv, 4)} | {_signed(lv, 4)} | {_signed(diff_v, 4)} | {hm_txt} |")
        out.append("")
    if event_on_by_h:
        out += [
            "| 预报时距 | 计划动作/事件触发段技能 (因果指示=1) | 常规段技能 (指示=0) "
            "| 触发 − 常规差值 | 触发段 MSE 占比 | 指示列 |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for h in sorted(event_on_by_h, key=_horizon_sort_key):
            on_v = _mean(event_on_by_h.get(h, []))
            off_v = _mean(event_off_by_h.get(h, []))
            diff_v = (on_v - off_v) if (on_v is not None and off_v is not None) else None
            em = _mean(event_mse_by_h.get(h, []))
            em_txt = f"{em:.1%}" if em is not None else "–"
            cols_txt = ", ".join(f"`{c}`" for c in sorted(event_cols_by_h.get(h, ()))[:2]) or "–"
            out.append(
                f"| `h={h}` | {_signed(on_v, 4)} | {_signed(off_v, 4)} | {_signed(diff_v, 4)} | {em_txt} | {cols_txt} |"
            )
        out.append("")
    return out


_STATIC_WARN_MECHANISMS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "跨目标",
        "跨目标耦合",
        re.compile(
            r"cross_target|other_target|multi_target|coupled_target|跨目标|目标耦合",
            re.I,
        ),
    ),
    (
        "结构衰减提醒",
        "去衰减/混合权重重配",
        re.compile(r"去衰减|衰减|残差收缩|凸堆叠|stacking|residual_shrink|blend_weight", re.I),
    ),
    (
        "O(T²)",
        "O(1) 尾部切片提速",
        re.compile(
            r"last_only|tail_rows|tail_window|max_lag|O\(1\)|O\(T|尾部切片|截断历史|单步特征|hist(?:ory)?\.iloc\[-",
            re.I,
        ),
    ),
)


def _added_diff_lines(patch: str, limit: int = 3000) -> str:
    """Return only added unified-diff lines (excluding removed incumbent lines, context lines, and headers)."""

    out: list[str] = []
    used = 0
    for line in patch.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            text = line[1:].strip()
            if not text:
                continue
            out.append(text)
            used += len(text) + 1
            if used >= limit:
                break
    return "\n".join(out)


def _split_demoted_static_warnings(
    view: Mapping[str, Any], warnings: Sequence[str]
) -> tuple[list[str], list[str]]:
    """Demote static diagnostic warnings whose corresponding mechanism failed in the previous 2 rounds."""

    if not warnings:
        return [], []
    recent_rounds = _completed_rounds(view, include_gen0=False)[-2:]
    if len(recent_rounds) < 2:
        return list(warnings), []

    round_blobs: list[str] = []
    for round_ in recent_rounds:
        parts: list[str] = []
        for cand in round_.get("candidates") or ():
            dec = cand.get("decision")
            if not isinstance(dec, Mapping) or not dec:
                continue
            passed_gate = bool(cand.get("passed_gate") or dec.get("adopted") or cand.get("status") == "passed")
            adopted = cand.get("status") == "adopted" or (
                bool(round_.get("finished")) and bool(cand.get("name")) and round_.get("adopted") == cand.get("name")
            )
            if adopted or passed_gate:
                continue
            summary = str(cand.get("summary") or "").strip()
            if summary:
                parts.append(summary)
            changed_lines: list[str] = []
            for ch in cand.get("changes") or ():
                if isinstance(ch, Mapping) and ch.get("path") != "harness.toml" and ch.get("patch"):
                    extracted = _added_diff_lines(str(ch["patch"]))
                    if extracted:
                        changed_lines.append(extracted)
            if changed_lines:
                parts.extend(changed_lines)
            elif not summary and cand.get("proposal"):
                # Minimal fallback only when neither summary nor changes are present
                parts.append(str(cand["proposal"])[:400])
        round_blobs.append("\n".join(parts))

    active: list[str] = []
    demoted: list[str] = []
    for warn in warnings:
        matched_label: str | None = None
        for marker, label, pattern in _STATIC_WARN_MECHANISMS:
            if marker in warn:
                if all(pattern.search(blob) for blob in round_blobs):
                    matched_label = label
                break
        if matched_label is not None:
            demoted.append(matched_label)
        else:
            active.append(warn)
    return active, demoted


def _episode_has_skill_telemetry(record: Mapping[str, Any], transcript_text: str = "") -> bool:
    """True when an episode has genuine skill-invocation telemetry (activity, llm_calls, or transcript)."""

    finished = record.get("finished") or {}
    activity = finished.get("activity") or {}
    if isinstance(activity.get("skills"), dict) and (activity.get("sessions") or activity["skills"]):
        return True
    if _invoked_skills_from_calls(dict(record)) is not None:
        return True
    return bool(transcript_text)


def _extract_incumbent_seed_tpl_context(
    view: Mapping[str, Any],
    template_scores: Mapping[tuple[str, str], float],
) -> tuple[str, str, dict[str, float]]:
    """Resolve current incumbent digest, seed digest, and incumbent per-task template scores from ``view``."""

    inc_digest = str(view.get("incumbent") or "")
    seed_digest = str((view.get("seed") or {}).get("digest") or "")
    if not seed_digest:
        for rnd in view.get("rounds") or ():
            if isinstance(rnd, Mapping) and int(rnd.get("generation") or 0) == 0 and rnd.get("incumbent"):
                seed_digest = str(rnd["incumbent"])
                break
    inc_tpl_scores: dict[str, float] = {}
    if inc_digest:
        for (h_dig, tid), sc in template_scores.items():
            if h_dig == inc_digest and isinstance(sc, (int, float)) and np.isfinite(sc):
                inc_tpl_scores[str(tid)] = float(sc)
    return inc_digest, seed_digest, inc_tpl_scores


def _extract_verified_inner_discoveries(
    scored_items: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    template_scores: Mapping[tuple[str, str], float],
    names: Mapping[str, str],
    *,
    min_hidden_lift: float = 0.02,
    min_incumbent_lift: float = 0.005,
    max_rows: int = 8,
    incumbent_digest: str | None = None,
    seed_digest: str | None = None,
    incumbent_template_scores: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Collect top inner-loop submissions with verified hidden lift over the starting template.

    Admits verified submissions achieving ``>= min_hidden_lift`` (default ``+0.02``) over their own
    starting template. Once the incumbent advances beyond ``seed`` (``incumbent_digest`` present and
    ``!= seed_digest``), also admits post-seed submissions beating BOTH their own template
    (``>= min_incumbent_lift``, default ``+0.005``) AND the current incumbent's template
    (``>= min_incumbent_lift``) so late-generation incumbent-beating breakthroughs are never dropped by
    the ``+0.02`` own-template pre-filter, while keeping the ``+0.02`` bar for non-incumbent-beating and
    ``seed`` episodes. Prioritizes incumbent-beating discoveries (Tier 0) and post-seed positive-lift
    discoveries (Tier 1) ahead of superseded Gen-0 ``seed`` episodes (Tier 2 fallback).
    """

    inc_dig = str(incumbent_digest or "")
    seed_dig = str(seed_digest or "")
    inc_active = bool(inc_dig and inc_dig != seed_dig)
    inc_tpl_map: dict[str, float] = {}
    if inc_active:
        for (h_d, t_id), sc in template_scores.items():
            if h_d == inc_dig and isinstance(sc, (int, float)) and np.isfinite(sc):
                inc_tpl_map[str(t_id)] = float(sc)
        if incumbent_template_scores:
            for t_id, sc in incumbent_template_scores.items():
                if isinstance(sc, (int, float)) and np.isfinite(sc):
                    inc_tpl_map[str(t_id)] = float(sc)

    rows: list[dict[str, Any]] = []
    seen_key: set[tuple[str, str]] = set()
    for item, rec in scored_items:
        scored = rec.get("scored") or {}
        if scored.get("start"):
            continue
        hid_raw = scored.get("score")
        if not isinstance(hid_raw, (int, float)) or not np.isfinite(hid_raw):
            continue
        hid_score = float(hid_raw)
        h_id = str(item.get("harness") or "")
        tid = str(rec.get("task_id") or "")
        tpl_score = template_scores.get((h_id, tid))
        if tpl_score is None:
            start_local = ((rec.get("start") or {}).get("local") or {}).get("score")
            if isinstance(start_local, (int, float)) and np.isfinite(start_local) and abs(float(start_local)) <= 1e-4:
                tpl_score = 0.0
        if tpl_score is None:
            continue
        lift = hid_score - float(tpl_score)
        inc_tpl = inc_tpl_map.get(tid) if inc_active else None
        lift_vs_inc = (hid_score - inc_tpl) if inc_tpl is not None else None
        is_seed = bool(inc_active and seed_dig and h_id == seed_dig)
        beats_inc_breakthrough = bool(
            inc_active
            and not is_seed
            and lift_vs_inc is not None
            and lift >= min_incumbent_lift - 1e-12
            and lift_vs_inc >= min_incumbent_lift - 1e-12
        )
        if lift < min_hidden_lift - 1e-12 and not beats_inc_breakthrough:
            continue
        ep_id = str(rec.get("episode") or "")
        dedup_k = (tid, str(scored.get("digest") or ep_id))
        if dedup_k in seen_key:
            continue
        seen_key.add(dedup_k)
        source_pool = (
            (rec.get("evaluations") or ())
            if scored.get("auto_ratchet")
            else (rec.get("submissions") or ())
        )
        sub_rec = next((s for s in source_pool if s.get("n") == scored.get("n")), None)
        note = str((sub_rec or {}).get("note") or "").strip()
        if not note:
            note = next(
                (
                    str(n.get("text") or "").strip()
                    for n in (rec.get("notes") or ())
                    if n.get("kind") in ("finding", "lesson") and str(n.get("text") or "").strip()
                ),
                "",
            )
        beats_inc = bool(inc_active and lift_vs_inc is not None and lift_vs_inc > 1e-9)
        if not inc_active or beats_inc:
            tier = 0
        elif not is_seed:
            tier = 1
        else:
            tier = 2
        ep_slug = ep_id.replace(":", "-")
        rows.append({
            "episode": ep_id,
            "ep_slug": ep_slug,
            "version": f"{names.get(h_id, '')} `{h_id[:8]}`".strip(),
            "task_id": tid,
            "template_score": float(tpl_score),
            "hidden_score": hid_score,
            "hidden_lift": lift,
            "incumbent_template_score": inc_tpl,
            "lift_vs_incumbent": lift_vs_inc,
            "tier": tier,
            "_is_seed": is_seed,
            "code_dir": f"episodes/{ep_slug}/submission/",
            "best_attempt_dir": f"episodes/{ep_slug}/best_attempt/",
            "note": note,
        })

    if not inc_active:
        rows.sort(key=lambda r: (-r["hidden_lift"], r["task_id"], r["episode"]))
        # Cap at 2 discoveries per task so one high-headroom task never crowds out other domains.
        per_task: dict[str, int] = {}
        selected: list[dict[str, Any]] = []
        for r in rows:
            cnt = per_task.get(r["task_id"], 0)
            if cnt >= 2:
                continue
            per_task[r["task_id"]] = cnt + 1
            selected.append(r)
            if len(selected) >= max_rows:
                break
    else:
        def _active_sort_key(r: Mapping[str, Any]) -> tuple[int, float, int, float, str, str]:
            tier_val = int(r["tier"])
            l_inc = r.get("lift_vs_incumbent")
            if tier_val == 0:
                primary = -float(l_inc) if l_inc is not None else -float(r["hidden_lift"])
                seed_pen = 1 if r.get("_is_seed") else 0
                return (0, primary, seed_pen, -float(r["hidden_lift"]), str(r["task_id"]), str(r["episode"]))
            if tier_val == 1:
                primary = -float(l_inc) if l_inc is not None else 0.0
                return (1, primary, 0, -float(r["hidden_lift"]), str(r["task_id"]), str(r["episode"]))
            return (2, -float(r["hidden_lift"]), 1, -float(r["hidden_lift"]), str(r["task_id"]), str(r["episode"]))

        rows.sort(key=_active_sort_key)
        active_rows = [r for r in rows if int(r["tier"]) < 2]
        fallback_rows = [r for r in rows if int(r["tier"]) >= 2]
        per_task = {}
        selected = []
        picked_ids: set[str] = set()
        # Pass 1: fair per-task cap (<= 2 per task) across Tier 0 (beats incumbent) and Tier 1 (post-seed).
        for r in active_rows:
            cnt = per_task.get(r["task_id"], 0)
            if cnt >= 2:
                continue
            per_task[r["task_id"]] = cnt + 1
            selected.append(r)
            picked_ids.add(r["episode"])
            if len(selected) >= max_rows:
                break
        # Pass 2: before falling back to superseded Gen-0 seed episodes, surface remaining Tier 0/1 discoveries.
        if len(selected) < max_rows:
            for r in active_rows:
                if r["episode"] in picked_ids:
                    continue
                per_task[r["task_id"]] = per_task.get(r["task_id"], 0) + 1
                selected.append(r)
                picked_ids.add(r["episode"])
                if len(selected) >= max_rows:
                    break
        # Pass 3: Tier 2 fallback (superseded Gen-0 seed) only when fewer than max_rows active discoveries exist.
        if len(selected) < max_rows:
            for r in fallback_rows:
                cnt = per_task.get(r["task_id"], 0)
                if cnt >= 2:
                    continue
                per_task[r["task_id"]] = cnt + 1
                selected.append(r)
                if len(selected) >= max_rows:
                    break

    for r in selected:
        r.pop("_is_seed", None)
    return selected


RECURRING_FAILED_PROBE_MIN_SHARE = 0.50
RECURRING_FAILED_PROBE_MIN_TASKS = 2


def _extract_failed_probe_names_from_obj(raw: Any) -> tuple[bool, list[str]]:
    """Extract ``(observed, failed_probe_names)`` from an episode/candidate/decision probe summary."""

    if not isinstance(raw, Mapping):
        return False, []
    src: Mapping[str, Any] = raw.get("summary") if isinstance(raw.get("summary"), Mapping) else raw
    st = str(src.get("probe_status") or src.get("status") or "").strip().lower()
    if st in ("skipped_inactive", "not_declared", "missing", "error"):
        return False, []
    observed = bool(
        st in ("passed", "failed", "ok")
        or src.get("probe_pass_rate") is not None
        or src.get("pass_rate") is not None
        or src.get("evaluated") is not None
        or src.get("probe_passed") is not None
        or "failed_probes" in src
        or isinstance(src.get("probes"), Sequence)
    )
    if not observed:
        return False, []
    names_out: list[str] = []
    seen_local: set[str] = set()

    def _add_name(raw_name: Any) -> None:
        if isinstance(raw_name, Mapping):
            raw_name = raw_name.get("name")
        s = str(raw_name or "").strip()
        if not s or "<" in s or "=" in s:
            return
        if s not in seen_local:
            seen_local.add(s)
            names_out.append(s)

    raw_failed = src.get("failed_probes")
    if isinstance(raw_failed, Sequence) and not isinstance(raw_failed, (str, bytes)):
        for item in raw_failed:
            _add_name(item)
    raw_probes = src.get("probes")
    if isinstance(raw_probes, Sequence) and not isinstance(raw_probes, (str, bytes)):
        for p_item in raw_probes:
            if not isinstance(p_item, Mapping):
                continue
            p_st = str(p_item.get("status") or "").strip().lower()
            if p_st.startswith("skipped"):
                continue
            if p_item.get("passed") is False:
                _add_name(p_item.get("name"))
    return True, names_out


def collect_recurring_failed_probes(
    view: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    min_share: float = RECURRING_FAILED_PROBE_MIN_SHARE,
    min_tasks: int = RECURRING_FAILED_PROBE_MIN_TASKS,
) -> dict[str, Any]:
    """Identify probes failing on >= ``min_share`` (default 50%) of observed tasks across the suite.

    Prioritizes the latest measurements of the active ``incumbent`` (across both fast-track and
    agent rounds, decisions, and episode records), falling back to the latest finished round's
    observed tasks when incumbent probe telemetry is not yet populated.
    """

    done_rounds = _completed_rounds(view)
    incumbent = str(view.get("incumbent") or "")
    rec_map = records if isinstance(records, Mapping) else {}
    inc_task_failed: dict[str, list[str]] = {}
    fallback_task_failed: dict[str, list[str]] = {}

    def _record_probe(target: dict[str, list[str]], tid: str, probe_obj: Any) -> None:
        if not tid:
            return
        obs, fnames = _extract_failed_probe_names_from_obj(probe_obj)
        if obs:
            target[tid] = fnames

    for round_ in done_rounds:
        # 1) Inspect round episodes (agent + fast_track) chronologically so latest overwrites stale.
        for item in round_episodes(round_):
            if not isinstance(item, Mapping):
                continue
            tid = str(item.get("task") or "")
            if not tid:
                continue
            h_dig = str(item.get("harness") or "")
            ep_id = str(item.get("episode") or "")
            rec = rec_map.get(ep_id) if ep_id else None
            probe_obj = item.get("probes")
            if probe_obj is None and isinstance(rec, Mapping):
                scored_r = rec.get("scored")
                if isinstance(scored_r, Mapping):
                    probe_obj = scored_r.get("probes")
            if probe_obj is None:
                continue
            _record_probe(fallback_task_failed, tid, probe_obj)
            if incumbent and h_dig == incumbent:
                _record_probe(inc_task_failed, tid, probe_obj)

        # 2) Inspect candidate decisions (decision.tasks[*].failed_probes & decision.probe_failures)
        #    and candidate smoke task probes (especially relevant for fast-track adoptions).
        for cand in round_.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            c_dig = str(cand.get("digest") or "")
            is_inc_cand = bool(incumbent and c_dig == incumbent)
            dec = cand.get("decision")
            if isinstance(dec, Mapping):
                p_failures_map = dec.get("probe_failures")
                t_rows = dec.get("tasks") or ()
                for t_row in t_rows:
                    if not isinstance(t_row, Mapping):
                        continue
                    tid = str(t_row.get("task") or "")
                    if not tid:
                        continue
                    has_probe_signal = (
                        t_row.get("probe_pass_rate") is not None
                        or t_row.get("probe_passed") is not None
                        or "failed_probes" in t_row
                        or (isinstance(p_failures_map, Mapping) and tid in p_failures_map)
                    )
                    if not has_probe_signal:
                        continue
                    t_failed_raw: list[Any] = list(t_row.get("failed_probes") or ())
                    if isinstance(p_failures_map, Mapping) and isinstance(p_failures_map.get(tid), Sequence):
                        t_failed_raw.extend(p_failures_map[tid])
                    probe_synth = {
                        "probe_status": t_row.get("probe_status") or ("failed" if t_failed_raw else "passed"),
                        "probe_pass_rate": t_row.get("probe_pass_rate"),
                        "failed_probes": t_failed_raw,
                    }
                    _record_probe(fallback_task_failed, tid, probe_synth)
                    if is_inc_cand:
                        _record_probe(inc_task_failed, tid, probe_synth)
                if isinstance(p_failures_map, Mapping):
                    for tid_raw, f_list in p_failures_map.items():
                        tid = str(tid_raw or "")
                        if not tid or not isinstance(f_list, Sequence) or isinstance(f_list, (str, bytes)):
                            continue
                        probe_synth = {"probe_status": "failed", "failed_probes": list(f_list)}
                        if tid not in fallback_task_failed:
                            _record_probe(fallback_task_failed, tid, probe_synth)
                        if is_inc_cand and tid not in inc_task_failed:
                            _record_probe(inc_task_failed, tid, probe_synth)
            smoke = cand.get("smoke")
            if isinstance(smoke, Mapping) and isinstance(smoke.get("tasks"), Mapping):
                for tid_raw, t_body in smoke["tasks"].items():
                    tid = str(tid_raw or "")
                    if not tid or not isinstance(t_body, Mapping):
                        continue
                    p_src = t_body.get("probes") if isinstance(t_body.get("probes"), Mapping) else t_body
                    if tid not in fallback_task_failed:
                        _record_probe(fallback_task_failed, tid, p_src)
                    if is_inc_cand and tid not in inc_task_failed:
                        _record_probe(inc_task_failed, tid, p_src)

    task_map = inc_task_failed if len(inc_task_failed) >= max(1, int(min_tasks)) else fallback_task_failed
    if (
        inc_task_failed
        and len(inc_task_failed) < max(1, int(min_tasks))
        and len(fallback_task_failed) > len(inc_task_failed)
    ):
        task_map = {**fallback_task_failed, **inc_task_failed}
    total_tasks = len(task_map)
    if total_tasks < max(1, int(min_tasks)):
        return {"total_tasks": total_tasks, "recurring": []}

    probe_to_tasks: dict[str, list[str]] = {}
    for tid in sorted(task_map):
        for pname in task_map[tid]:
            probe_to_tasks.setdefault(pname, []).append(tid)

    eff_share = max(0.0, min(1.0, float(min_share)))
    recurring: list[dict[str, Any]] = []
    for pname, tids in probe_to_tasks.items():
        share = len(tids) / float(total_tasks)
        if share + 1e-9 >= eff_share:
            recurring.append({
                "probe": pname,
                "failed_tasks": len(tids),
                "total_tasks": total_tasks,
                "failure_rate": round(share, 4),
                "tasks": list(tids),
            })
    recurring.sort(key=lambda item: (-int(item["failed_tasks"]), str(item["probe"])))
    return {
        "total_tasks": total_tasks,
        "recurring": recurring,
    }


def _classify_error_kind(raw_error: Any) -> str:
    """Map a raw runtime error string to a whitelisted ``KNOWN_ERRORS`` type (zero hidden-stage message leakage)."""

    found = ERROR_TYPE.match(str(raw_error or "").strip())
    name = found.group(1) if found else ""
    return name if name in KNOWN_ERRORS else "其他错误"


def collect_incumbent_runtime_errors(
    view: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate runtime prediction exceptions observed on incumbent / ``start`` episodes.

    Strictly maps raw error strings through ``KNOWN_ERRORS`` so zero hidden-stage error message
    text can ever leak into ``triage.md``.
    """

    done_rounds = _completed_rounds(view)
    incumbent = str(view.get("incumbent") or "").strip()
    rec_map = records if isinstance(records, Mapping) else {}

    # Track per-error-kind statistics across incumbent/start episodes (and fallback to all start episodes
    # only if incumbent digest is absent from synthetic fixtures).
    by_kind: dict[str, dict[str, Any]] = {}
    seen_ep_stage: set[tuple[str, str]] = set()
    total_episodes_with_errors: set[str] = set()
    total_errors = 0

    def _ingest(ep_key: str, task_id: str, stage: str, raw_errors: Sequence[Any]) -> None:
        nonlocal total_errors
        if not raw_errors:
            return
        dedup_k = (ep_key, stage)
        if dedup_k in seen_ep_stage:
            return
        seen_ep_stage.add(dedup_k)
        total_episodes_with_errors.add(ep_key)
        for err in raw_errors:
            kind = _classify_error_kind(err)
            bucket = by_kind.setdefault(
                kind,
                {
                    "kind": kind,
                    "count": 0,
                    "episodes": [],
                    "_ep_set": set(),
                    "tasks": [],
                    "_task_set": set(),
                    "stages": set(),
                },
            )
            bucket["count"] += 1
            total_errors += 1
            bucket["stages"].add(stage)
            if ep_key and ep_key not in bucket["_ep_set"]:
                bucket["_ep_set"].add(ep_key)
                bucket["episodes"].append(ep_key)
            if task_id and task_id not in bucket["_task_set"]:
                bucket["_task_set"].add(task_id)
                bucket["tasks"].append(task_id)

    for round_ in done_rounds:
        r_gen = int(round_.get("generation") or 0)
        for item in round_episodes(round_):
            if not isinstance(item, Mapping):
                continue
            h_dig = str(item.get("harness") or "").strip()
            if incumbent and h_dig and h_dig != incumbent:
                continue
            tid = str(item.get("task") or "").strip()
            if item.get("fast_track"):
                ft_errs = item.get("errors")
                if isinstance(ft_errs, Sequence) and not isinstance(ft_errs, (str, bytes)) and ft_errs:
                    ft_key = f"ft:g{r_gen}:{tid}"
                    _ingest(ft_key, tid, "hidden", ft_errs)
                continue
            ep_id = str(item.get("episode") or "").strip()
            if not ep_id:
                continue
            rec = rec_map.get(ep_id)
            if not isinstance(rec, Mapping):
                continue
            ep_task = tid or str(rec.get("task_id") or "").strip()
            scored = rec.get("scored") if isinstance(rec.get("scored"), Mapping) else {}
            start_rec = rec.get("start") if isinstance(rec.get("start"), Mapping) else {}
            start_local = start_rec.get("local") if isinstance(start_rec.get("local"), Mapping) else {}

            # 1) Hidden-stage errors when the scored program WAS the incumbent start template
            if scored.get("start"):
                sc_errs = scored.get("errors")
                if isinstance(sc_errs, Sequence) and not isinstance(sc_errs, (str, bytes)) and sc_errs:
                    _ingest(ep_id, ep_task, "hidden", sc_errs)

            # 2) Local-stage errors recorded directly on the start template evaluation
            loc_errs = start_local.get("errors")
            if isinstance(loc_errs, Sequence) and not isinstance(loc_errs, (str, bytes)) and loc_errs:
                _ingest(ep_id, ep_task, "local", loc_errs)

    rows: list[dict[str, Any]] = []
    for bucket in by_kind.values():
        rows.append({
            "kind": bucket["kind"],
            "count": int(bucket["count"]),
            "episode_count": len(bucket["episodes"]),
            "episodes": list(bucket["episodes"]),
            "tasks": sorted(bucket["tasks"]),
            "stages": sorted(bucket["stages"]),
        })
    rows.sort(key=lambda r: (-int(r["count"]), -int(r["episode_count"]), str(r["kind"])))
    return {
        "incumbent": incumbent,
        "total_errors": total_errors,
        "affected_episodes": len(total_episodes_with_errors),
        "errors": rows,
    }


def _render_incumbent_runtime_errors_section(
    view: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[str]:
    summary = collect_incumbent_runtime_errors(view, records)
    rows = summary.get("errors") or ()
    if not rows:
        return []
    out = [
        "### 在任模板运行时异常（Incumbent Runtime Errors · 须在终审/留出前消除）",
        "",
        f"在任模板（`start` / 模板直评）在 **{summary['affected_episodes']} 个回合**中累计触发 "
        f"**{summary['total_errors']} 次**运行时预测异常（仅展示白名单异常类型与频次，不含隐藏期原文；"
        "常见根因为边界行/全 NaN/条件列拼接导致的特征维度失配或除零）："
        "请优先在本地通过 `check_candidate` / `screen_templates` 复现并从根因修复，"
        "**严禁用宽泛 `try/except` 静默吞错**。",
        "",
        "| 异常类型 | 累计报错次数 | 涉及回合数 | 受影响任务 | 出现阶段 | 代表回合 |",
        "|---|---:|---:|---|---|---|",
    ]
    for row in rows[:8]:
        tasks_txt = "、".join(f"`{t}`" for t in row["tasks"][:4]) or "–"
        if len(row["tasks"]) > 4:
            tasks_txt += f" 等 {len(row['tasks'])} 项"
        stages_txt = "/".join(row["stages"]) or "–"
        eps_txt = "、".join(f"`{ep}`" for ep in row["episodes"][:4]) or "–"
        if len(row["episodes"]) > 4:
            eps_txt += f" 等 {len(row['episodes'])} 个"
        out.append(
            f"| `{row['kind']}` | {row['count']} | {row['episode_count']} | "
            f"{tasks_txt} | `{stages_txt}` | {eps_txt} |"
        )
    out.append("")
    return out


def _safe_episode_note_summary(
    record: Mapping[str, Any] | None,
    *,
    fallback_note: str = "",
    limit: int = 160,
) -> tuple[str, float | None]:
    """Extract safe visible/local-stage episode note & local delta (zero hidden-stage leakage)."""

    if not isinstance(record, Mapping):
        return _clip(fallback_note, limit), None
    scored = record.get("scored") if isinstance(record.get("scored"), Mapping) else {}
    source_pool = (
        (record.get("evaluations") or ())
        if scored.get("auto_ratchet")
        else (record.get("submissions") or ())
    )
    sub_rec = next(
        (s for s in source_pool if isinstance(s, Mapping) and s.get("n") == scored.get("n")),
        None,
    )
    if sub_rec is None and source_pool:
        last_item = source_pool[-1]
        if isinstance(last_item, Mapping):
            sub_rec = last_item
    sub_note = str((sub_rec or {}).get("note") or "").strip()
    agent_note = next(
        (
            str(n.get("text") or "").strip()
            for n in (record.get("notes") or ())
            if isinstance(n, Mapping)
            and n.get("kind") in ("finding", "lesson")
            and str(n.get("text") or "").strip()
        ),
        "",
    )
    if not agent_note:
        agent_note = next(
            (
                str(n.get("text") or "").strip()
                for n in (record.get("notes") or ())
                if isinstance(n, Mapping) and str(n.get("text") or "").strip()
            ),
            "",
        )
    if sub_note and agent_note and sub_note != agent_note and agent_note not in sub_note and len(sub_note) < 80:
        note_raw = f"{sub_note}；{agent_note}"
    else:
        note_raw = sub_note or agent_note or str(fallback_note or "").strip()

    local_delta: float | None = None
    sel = (sub_rec or {}).get("local_selection") if isinstance(sub_rec, Mapping) else None
    if isinstance(sel, Mapping):
        ld_v = finite_float(sel.get("delta"))
        if ld_v is not None:
            local_delta = ld_v
    if local_delta is None:
        start_l = finite_float(((record.get("start") or {}).get("local") or {}).get("score"))
        scored_l = finite_float(_scored_local(dict(record)))
        if start_l is not None and scored_l is not None:
            local_delta = scored_l - start_l
    return _clip(note_raw, limit), local_delta


def collect_positive_voi_reprobe_episodes(
    view: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]] | None = None,
    names: Mapping[str, str] | None = None,
    *,
    template_scores: Mapping[tuple[str, str], float] | None = None,
    min_delta: float = 1e-6,
    max_rows: int = 6,
) -> list[dict[str, Any]]:
    """Collect active-incumbent VOI reprobe episodes that beat ``template_direct`` (``delta_over_template > 0``).

    Strictly reuses safe visible/local-stage episode note metadata (zero hidden-stage raw data leakage)
    so the outer evolver can harvest latent incumbent template bugs before holdout verification.
    """

    raw_reprobes = view.get("voi_reprobes")
    if not isinstance(raw_reprobes, Sequence) or isinstance(raw_reprobes, (str, bytes)):
        return []
    incumbent = str(view.get("incumbent") or "").strip()
    rec_map = records if isinstance(records, Mapping) else {}
    name_map = names if isinstance(names, Mapping) else {}
    tpl_map = template_scores if isinstance(template_scores, Mapping) else {}

    dedup: dict[str, dict[str, Any]] = {}
    for rp in raw_reprobes:
        if not isinstance(rp, Mapping):
            continue
        rp_inc = str(rp.get("incumbent") or "").strip()
        if incumbent and rp_inc and rp_inc != incumbent:
            continue
        rp_gen = int(rp.get("generation") or 0)
        rp_decision = str(rp.get("decision") or "").strip()
        h_dig = rp_inc or incumbent
        ep_entries_by_id: dict[str, Mapping[str, Any]] = {}
        ep_entries_by_task: dict[str, Mapping[str, Any]] = {}
        raw_eps = rp.get("episodes")
        if isinstance(raw_eps, Sequence) and not isinstance(raw_eps, (str, bytes)):
            for ep_item in raw_eps:
                if not isinstance(ep_item, Mapping):
                    continue
                eid = str(ep_item.get("episode") or "").strip()
                etid = str(ep_item.get("task") or "").strip()
                if eid:
                    ep_entries_by_id[eid] = ep_item
                if etid:
                    ep_entries_by_task[etid] = ep_item

        candidates: list[tuple[str, str, float | None, float | None, float | None, bool, str]] = []
        task_details = rp.get("task_details")
        if isinstance(task_details, Mapping) and task_details:
            for tid_raw, detail in sorted(task_details.items()):
                if not isinstance(detail, Mapping):
                    continue
                tid = str(tid_raw or "").strip()
                ep_id = str(detail.get("episode") or "").strip()
                if not ep_id and tid in ep_entries_by_task:
                    ep_id = str(ep_entries_by_task[tid].get("episode") or "").strip()
                scored_start = bool(detail.get("scored_start"))
                ep_sc = finite_float(detail.get("episode_score"))
                tpl_sc = finite_float(detail.get("template_score"))
                if tpl_sc is None and h_dig and tid:
                    tpl_sc = finite_float(tpl_map.get((h_dig, tid)))
                d_over = finite_float(detail.get("delta_over_template"))
                if d_over is None:
                    d_over = finite_float(detail.get("episode_over_template"))
                if d_over is None and ep_sc is not None and tpl_sc is not None:
                    d_over = ep_sc - tpl_sc
                fb_note = str(detail.get("note") or detail.get("diagnosis") or "").strip()
                candidates.append((tid, ep_id, ep_sc, tpl_sc, d_over, scored_start, fb_note))
        elif isinstance(raw_eps, Sequence) and not isinstance(raw_eps, (str, bytes)):
            for ep_item in raw_eps:
                if not isinstance(ep_item, Mapping):
                    continue
                tid = str(ep_item.get("task") or "").strip()
                ep_id = str(ep_item.get("episode") or "").strip()
                scored_start = bool(ep_item.get("scored_start"))
                ep_sc = finite_float(ep_item.get("score"))
                ep_h = str(ep_item.get("harness") or h_dig).strip()
                tpl_sc = finite_float(ep_item.get("template_score"))
                if tpl_sc is None and ep_h and tid:
                    tpl_sc = finite_float(tpl_map.get((ep_h, tid)))
                d_over = finite_float(ep_item.get("delta_over_template"))
                if d_over is None:
                    d_over = finite_float(ep_item.get("episode_over_template"))
                if d_over is None and ep_sc is not None and tpl_sc is not None:
                    d_over = ep_sc - tpl_sc
                fb_note = str(ep_item.get("note") or ep_item.get("diagnosis") or "").strip()
                candidates.append((tid, ep_id, ep_sc, tpl_sc, d_over, scored_start, fb_note))

        for tid, ep_id, ep_sc, tpl_sc, d_over, scored_start, fb_note in candidates:
            if not tid or scored_start or d_over is None or d_over <= float(min_delta):
                continue
            rec = rec_map.get(ep_id) if ep_id else None
            if isinstance(rec, Mapping):
                sc_obj = rec.get("scored") if isinstance(rec.get("scored"), Mapping) else {}
                if sc_obj.get("start"):
                    continue
                if sc_obj.get("status") is not None and not score_usable(
                    sc_obj.get("status"), sc_obj.get("rejudged")
                ):
                    continue
                if ep_sc is None:
                    ep_sc = finite_float(sc_obj.get("score"))
            ep_meta = ep_entries_by_id.get(ep_id) or ep_entries_by_task.get(tid) or {}
            if ep_meta.get("score_status") is not None and not score_usable(
                ep_meta.get("score_status"), ep_meta.get("score_rejudged")
            ):
                continue
            note_summary, local_delta = _safe_episode_note_summary(rec, fallback_note=fb_note)
            ep_slug = ep_id.replace(":", "-") if ep_id else ""
            key = ep_id or f"g{rp_gen}:{tid}"
            row = {
                "generation": rp_gen,
                "decision": rp_decision,
                "episode": ep_id,
                "ep_slug": ep_slug,
                "task_id": tid,
                "incumbent": h_dig,
                "version": f"{name_map.get(h_dig, '')} `{h_dig[:8]}`".strip() if h_dig else "在任",
                "template_score": tpl_sc,
                "episode_score": ep_sc,
                "delta_over_template": round(float(d_over), 6),
                "local_delta": round(float(local_delta), 6) if local_delta is not None else None,
                "code_dir": f"episodes/{ep_slug}/submission/" if ep_slug else "",
                "note": note_summary,
            }
            prev = dedup.get(key)
            if prev is None or (rp_gen, float(d_over)) > (
                int(prev.get("generation") or 0),
                float(prev.get("delta_over_template") or 0.0),
            ):
                dedup[key] = row

    ranked = sorted(
        dedup.values(),
        key=lambda r: (
            -int(r.get("generation") or 0),
            -float(r.get("delta_over_template") or 0.0),
            str(r.get("task_id") or ""),
            str(r.get("episode") or ""),
        ),
    )
    return ranked[: max(1, int(max_rows))]


def _render_voi_reprobe_highlights_section(
    view: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]] | None = None,
    names: Mapping[str, str] | None = None,
    *,
    template_scores: Mapping[tuple[str, str], float] | None = None,
) -> list[str]:
    rows = collect_positive_voi_reprobe_episodes(
        view,
        records,
        names,
        template_scores=template_scores,
    )
    if not rows:
        return []
    out = [
        "### 在任版本 VOI 复测正向发现（Incumbent VOI Reprobe Highlights · 潜在模板缺陷/可收割修复）",
        "",
        "以下在任版本 VOI 复测回合超越了同任务模板直评（`Δ vs 模板 > 0`），"
        "即使套组整体仍维持 `fast_track`，单任务正向复测也常直接定位在任模板中的潜藏缺陷（如边界处理或状态判断偏差）。"
        "下表仅引用内循环在可见/本地期写下的安全笔记（零隐藏期数据泄露），建议在留出验证前核查对应代码并收割通用修复：",
        "",
        "| 世代 | 回合 | 任务 | 模板直评 | 复测隐藏分 | Δ vs 模板 | 本地 Δ | 代码目录 | 复测诊断/笔记摘要 |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        ep_txt = f"`{row['episode']}`" if row.get("episode") else "–"
        code_txt = f"`evidence/{row['code_dir']}`" if row.get("code_dir") else "–"
        note_txt = _clip(str(row.get("note") or ""), 140).replace("|", "/").replace("\n", " ") or "–"
        out.append(
            f"| G{int(row['generation'])} | {ep_txt} | `{row['task_id']}` | "
            f"{_signed(row.get('template_score'), 4)} | {_signed(row.get('episode_score'), 4)} | "
            f"{_signed(row.get('delta_over_template'), 4)} | {_signed(row.get('local_delta'), 4)} | "
            f"{code_txt} | {note_txt} |"
        )
    out.append("")
    return out


def _render_recurring_failed_probes_section(
    view: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[str]:
    summary = collect_recurring_failed_probes(view, records)
    recurring = summary.get("recurring") or ()
    if not recurring:
        return []
    out = [
        "### 跨任务高频失效探针根因靶点（Recurring Failed Probes · ≥50% 任务共现）",
        "",
        "以下反事实/结构探针在 **≥ 50% 的观测任务**上重复失效，属于跨任务系统性结构缺陷"
        "（非单任务随机噪声），请将其列为本代**首要结构根因修复目标**"
        "（基于 `spec['columns']` 角色与 `spec['future_pairings']` 修复通用因果/耦合通路，严禁按任务打补丁）：",
        "",
        "| 失效探针名称 | 失效任务 / 观测任务 | 跨任务失效率 | 受影响任务样本 |",
        "|---|---:|---:|---|",
    ]
    for row in recurring[:8]:
        sample_tasks = "、".join(f"`{t}`" for t in row["tasks"][:4])
        extra = f" 等 {len(row['tasks'])} 项" if len(row["tasks"]) > 4 else ""
        out.append(
            f"| `{row['probe']}` | {row['failed_tasks']} / {row['total_tasks']} | "
            f"{row['failure_rate']:.0%} | {sample_tasks}{extra} |"
        )
    out.append("")
    return out


def triage(
    view: dict[str, Any],
    records: dict[str, dict[str, Any]],
    names: dict[str, str],
    *,
    harnesses: Mapping[str, Any] | None = None,
    transcripts_by_ep: Mapping[str, str] | None = None,
    target_count: int = 0,
    local_evals: Mapping[str, Any] | None = None,
    season_by_task: Mapping[str, int] | None = None,
    task_steps: Mapping[str, str] | None = None,
    template_scores: Mapping[tuple[str, str], float] | None = None,
    innovation_entries: Sequence[Mapping[str, Any]] | None = None,
    generation: int | None = None,
    intel: Mapping[str, Any] | None = None,
) -> str:
    """Zero-LLM failure triage, ACT skill/hook activation attribution, and HDA cost-efficiency metrics."""

    done_rounds = _completed_rounds(view)
    seen_eps: set[str] = set()
    scored_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    fast_horizon_skills: dict[HorizonKey, list[float]] = {}
    fast_inc_horizon_skills: dict[HorizonKey, list[float]] = {}
    fast_inc_judge_secs: list[float] = []
    incumbent = str(view.get("incumbent") or "")
    unconfirmed_judge = 0

    step_by_task: dict[str, str] = {}
    suite_meta = view.get("suite")
    if isinstance(suite_meta, Mapping) and isinstance(suite_meta.get("task_steps"), Mapping):
        for tid, raw_st in suite_meta["task_steps"].items():
            st = str(raw_st or "").strip()
            if tid and st:
                step_by_task[str(tid)] = st
    if local_evals:
        for tid, ev in local_evals.items():
            origins_obj = getattr(getattr(ev, "stage", None), "origins", None)
            st = str(getattr(getattr(origins_obj, "_frame", None), "step", "") or "").strip()
            if tid and st:
                step_by_task[str(tid)] = st
    has_prefixed_keys = False
    for round_ in done_rounds:
        for cand in round_.get("candidates") or ():
            dec = cand.get("decision") or {}
            if isinstance(dec, Mapping):
                h_map_scan = dec.get("horizons") or {}
                if isinstance(h_map_scan, Mapping) and any(":" in str(k) for k in h_map_scan):
                    has_prefixed_keys = True
        for item in round_episodes(round_):
            tid_s = str(item.get("task") or "")
            st = str(item.get("step") or "").strip()
            if tid_s and st and tid_s not in step_by_task:
                step_by_task[tid_s] = st
            ih = item.get("horizons") or {}
            if isinstance(ih, Mapping) and any(":" in str(k) for k in ih):
                has_prefixed_keys = True
    for rec in records.values():
        if not isinstance(rec, Mapping):
            continue
        tid_s = str(rec.get("task_id") or "")
        st = str(rec.get("step") or (rec.get("bench") or {}).get("step") or "").strip()
        if tid_s and st and tid_s not in step_by_task:
            step_by_task[tid_s] = st
    if task_steps:
        for tid, raw_st in task_steps.items():
            st = str(raw_st or "").strip()
            if tid and st:
                step_by_task[str(tid)] = st

    distinct_steps = {st for st in step_by_task.values() if st}
    multi_unit = len(distinct_steps) > 1 or has_prefixed_keys

    def _qualify_h(raw_h: Any, task_id: str, step_hint: str = "") -> HorizonKey | None:
        pk = _parse_horizon_key(raw_h)
        if pk is None:
            return None
        if isinstance(pk, int) and multi_unit:
            unit = step_hint.strip() or step_by_task.get(task_id, "")
            if unit:
                return f"{unit}:{pk}"
            if len(distinct_steps) > 1:
                return f"step:{pk}"
        return pk

    fast_latest: dict[tuple[str, str], Mapping[str, Any]] = {}
    for round_ in done_rounds:
        for item in round_episodes(round_):
            if item.get("fast_track"):
                if (
                    item.get("status") == "finished"
                    and score_usable(item.get("score_status"), item.get("score_rejudged"))
                ):
                    h_dig = str(item.get("harness") or "")
                    tid_s = str(item.get("task") or "")
                    if h_dig and tid_s:
                        fast_latest[(h_dig, tid_s)] = item
                continue
            ep = item.get("episode")
            if not ep or ep in seen_eps:
                continue
            record = records.get(ep)
            if not record:
                continue
            seen_eps.add(ep)
            scored = record.get("scored") or {}
            if item.get("status") in SCORED_STATUSES and isinstance(scored.get("score"), (int, float)):
                if not _entry_scored_usable(item, scored):
                    unconfirmed_judge += 1
                    continue
                scored_items.append((item, record))

    for (h_dig, tid_s), item in fast_latest.items():
        if (
            h_dig == incumbent
            and isinstance(item.get("seconds"), (int, float))
            and np.isfinite(item["seconds"])
        ):
            fast_inc_judge_secs.append(float(item["seconds"]))
        ep_step = str(item.get("step") or "").strip()
        raw_cells = item.get("cells") or ()
        raw_horizons = item.get("horizons") or {}
        if raw_cells:
            for cell in raw_cells:
                _, sep, h_str = str(cell.get("cell") or "").rpartition("@")
                skill = cell.get("skill")
                hk = _qualify_h(h_str, tid_s, ep_step) if sep else None
                if (
                    hk is not None
                    and isinstance(skill, (int, float))
                    and not isinstance(skill, bool)
                    and np.isfinite(skill)
                ):
                    fast_horizon_skills.setdefault(hk, []).append(float(skill))
                    if h_dig == incumbent:
                        fast_inc_horizon_skills.setdefault(hk, []).append(float(skill))
        elif isinstance(raw_horizons, Mapping):
            for h_key, val in raw_horizons.items():
                hk = _qualify_h(h_key, tid_s, ep_step)
                if (
                    hk is not None
                    and isinstance(val, (int, float))
                    and not isinstance(val, bool)
                    and np.isfinite(val)
                ):
                    fast_horizon_skills.setdefault(hk, []).append(float(val))
                    if h_dig == incumbent:
                        fast_inc_horizon_skills.setdefault(hk, []).append(float(val))

    lines = [
        "# 病灶分诊、激活归因与效率分析（零 LLM 自动生成）",
        "",
        "基于规则自动汇总高价值内循环实证发现、失败模式（提交损耗、门控拦截与局部过拟合）、分时距瓶颈、"
        "技能/钩子激活归因（ACT）与成本效率（HDA），用于优先锁定最确定、最高杠杆的 Harness 改进点。",
        "",
    ]
    tpl_score_map = (
        dict(template_scores)
        if template_scores is not None
        else _template_score_map(view, records)
    )
    inc_dig_ctx, seed_dig_ctx, inc_tpl_ctx = _extract_incumbent_seed_tpl_context(view, tpl_score_map)
    top_discoveries = _extract_verified_inner_discoveries(
        scored_items,
        tpl_score_map,
        names,
        incumbent_digest=inc_dig_ctx or None,
        seed_digest=seed_dig_ctx or None,
        incumbent_template_scores=inc_tpl_ctx or None,
    )
    high_local_attempts = [
        entry
        for entry in (innovation_entries or ())
        if isinstance(entry, Mapping)
        and str(entry.get("code_dir") or "").endswith("best_attempt/")
        and isinstance(entry.get("delta"), (int, float))
        and float(entry["delta"]) >= 0.02
        and (int(entry.get("window_count") or 0) < 3 or int(entry.get("window_wins") or 0) >= 2)
    ]
    high_local_attempts.sort(key=lambda e: (-float(e.get("delta") or 0.0), str(e.get("episode") or "")))
    if top_discoveries or high_local_attempts:
        lines += [
            "## 0. Top Verified Inner-Loop Discoveries"
            "（相对模板增益 ≥ +0.02 或双超模板/在任 ≥ +0.005，优先蒸馏进模板）",
            "",
            "以下内循环程序已在本运行中取得显著隐藏期（或高置信多窗本地）实证提升；"
            "请优先直接阅读对应代码目录并蒸馏其核心特征/损失/建模机制至候选 `template/`，"
            "切勿忽视已有突破重复从零摸索：",
            "",
        ]
        if top_discoveries:
            lines += [
                "| 回合 | 版本 | 任务 | 模板分 | 隐藏得分 | 隐藏增益 Δ | 代码路径 | 提交/发现说明 |",
                "|---|---|---|---:|---:|---:|---|---|",
            ]
            for disc in top_discoveries:
                note_txt = _clip(disc["note"], 120).replace("|", "/").replace("\n", " ") or "–"
                l_inc = disc.get("lift_vs_incumbent")
                lift_txt = (
                    f"{disc['hidden_lift']:+.4f}（vs在任 {float(l_inc):+.4f}）"
                    if isinstance(l_inc, (int, float)) and np.isfinite(l_inc)
                    else f"{disc['hidden_lift']:+.4f}"
                )
                lines.append(
                    f"| `{disc['episode']}` | {disc['version']} | `{disc['task_id']}` | "
                    f"{_signed(disc['template_score'], 4)} | {_signed(disc['hidden_score'], 4)} | "
                    f"{lift_txt} | `evidence/{disc['code_dir']}` | {note_txt} |"
                )
            lines.append("")
        if high_local_attempts:
            lines += [
                "### 高增益未替换内循环 `best_attempt/`"
                "（本地 Δ ≥ +0.02 且多窗一致，含 `episodes/<ep>/best_attempt/` 指针）",
                "",
                "| 回合 | 任务 | 本地 Δ | 窗口一致 | 代码目录 | 改动说明 |",
                "|---|---|---:|---|---|---|",
            ]
            for att in high_local_attempts[:4]:
                wc = int(att.get("window_count") or 0)
                ww = int(att.get("window_wins") or 0)
                w_txt = f"{ww}/{wc}" if wc else "–"
                n_txt = _clip(
                    str(att.get("note") or att.get("fallback_note") or ""), 120
                ).replace("|", "/").replace("\n", " ") or "–"
                lines.append(
                    f"| `{att.get('episode', '')}` | `{att.get('task_id', '')}` | "
                    f"{_signed(att.get('delta'), 4)} | {w_txt} | `evidence/{att['code_dir']}` | {n_txt} |"
                )
            lines.append("")

    lines += [
        "## 1. 失败模式与提交损耗分诊",
        "",
    ]
    _ = target_count  # preserved in signature; runtime telemetry replaces brittle static template AST checks
    policy = str((view.get("config") or {}).get("local_selection") or DEFAULT_LOCAL_SELECTION)
    inc_harness = (harnesses or {}).get(incumbent)
    inc_root = getattr(inc_harness, "root", None)
    if inc_root is not None:
        inc_warnings = instruction_warnings(Path(inc_root), local_selection=policy)
        if inc_warnings:
            lines.append("- ⚠ **在任版本说明/经验存在规则矛盾或高风险指令（建议在本代清理）**：")
            for warn in inc_warnings:
                lines.append(f"  - {warn}")
    inc_judge_secs = [
        float(rec["scored"]["seconds"])
        for item, rec in scored_items
        if item.get("harness") == incumbent
        and bool((rec.get("scored") or {}).get("start"))
        and isinstance((rec.get("scored") or {}).get("seconds"), (int, float))
    ] + fast_inc_judge_secs
    if inc_judge_secs and max(inc_judge_secs) >= 150.0:
        lines.append(
            f"- ⚠ **在任模板评测耗时告警**：隐藏期单任务最高裁判耗时达 {max(inc_judge_secs):.0f}s"
            f"（均值 {_mean(inc_judge_secs) or 0.0:.0f}s），接近超时红线且严重挤压每代 `screen_templates` 试错轮数；"
            "优先将单步预测改为尾部切片 `O(1)` 特征提取或降低在线重拟合频率。"
        )
    def _latest_weak_cell_diag_lines() -> list[str]:
        triage_intel = intel if intel is not None else _collect_archive_task_cell_intel(view, records)
        finished_pos_rounds = [r for r in done_rounds if int(r.get("generation") or 0) > 0]
        if not finished_pos_rounds:
            return []
        latest_r = finished_pos_rounds[-1]
        latest_gen = int(latest_r.get("generation") or 0)
        latest_diag_blocks: list[str] = []
        for cand in latest_r.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            cname = str(cand.get("name") or "")
            d_items = triage_intel["cand_cell_diags_by_key"].get((latest_gen, cname)) or ()
            if d_items:
                latest_diag_blocks.append(f"- 候选 `g{latest_gen}{cname}`：")
                latest_diag_blocks.extend(_format_per_task_cell_diag_lines(d_items))
        if not latest_diag_blocks:
            return []
        return [
            f"### 最新代（第 {latest_gen} 代）分任务弱格退化诊断（防套件均值掩盖）",
            "",
            *latest_diag_blocks,
            "",
        ]

    recurring_probe_lines = _render_recurring_failed_probes_section(view, records)
    if recurring_probe_lines:
        lines += recurring_probe_lines
    incumbent_error_lines = _render_incumbent_runtime_errors_section(view, records)
    if incumbent_error_lines:
        lines += incumbent_error_lines
    voi_highlight_lines = _render_voi_reprobe_highlights_section(
        view, records, names, template_scores=tpl_score_map
    )
    if voi_highlight_lines:
        lines += voi_highlight_lines

    if not scored_items:
        lines.append("（暂无已评分回合可供分诊。）")
        if fast_horizon_skills:
            lines += ["", "### 分时距隐藏期瓶颈（模板直评，由弱到强）", "",
                      "| 预报时距 | 在任版本均分 | 全部模板直评均分 | 样本数 |", "|---|---|---|---|"]
            ordered_h = sorted(
                fast_horizon_skills,
                key=lambda h: (
                    float(np.mean(fast_inc_horizon_skills.get(h) or fast_horizon_skills[h])),
                    _horizon_sort_key(h),
                ),
            )
            for h in ordered_h:
                inc_v = _mean(fast_inc_horizon_skills.get(h, []))
                all_v = _mean(fast_horizon_skills[h])
                lines.append(
                    f"| `h={h}` | {_signed(inc_v, 4)} | {_signed(all_v, 4)} | {len(fast_horizon_skills[h])} |"
                )
            lines.append("")
        lines += _latest_weak_cell_diag_lines()
        lines += render_local_residual_profile(local_evals, season_by_task, task_steps=step_by_task)
        return _bound_utf8_markdown("\n".join(lines) + "\n", MAX_TRIAGE_BYTES)

    # (missed_gain, kind_tag, item, record, start_local, max_eval)
    sub_loss: list[tuple[float, str, dict[str, Any], dict[str, Any], float | None, float | None]] = []
    overfits: list[tuple[float, dict[str, Any], dict[str, Any], float, float]] = []
    # Keep agent-episode horizon skills strictly separated from template-direct fast-track skills (zero scale mixing)
    horizon_skills: dict[HorizonKey, list[float]] = {}
    inc_horizon_skills: dict[HorizonKey, list[float]] = {}
    rescued = 0
    hooked = 0
    aborts = 0
    timeouts = 0
    zero_subs_weak = 0
    kept_strong_template = 0

    for item, record in scored_items:
        scored = record["scored"]
        finished = record.get("finished") or {}
        if finished.get("rescue_triggered"):
            rescued += 1
        if finished.get("hook_fired"):
            hooked += 1
        if (finished.get("degenerate_aborts") or 0) > 0:
            aborts += 1
        hit_timeout = item.get("status") == "timeout" or (finished.get("refused_calls") or 0) > 0
        if hit_timeout:
            timeouts += 1

        tid_ep = str(item.get("task") or record.get("task_id") or "")
        ep_step = str(item.get("step") or record.get("step") or "").strip()
        for cell in scored.get("cells") or ():
            _, sep, h_str = str(cell.get("cell") or "").rpartition("@")
            skill = cell.get("skill")
            hk = _qualify_h(h_str, tid_ep, ep_step) if sep else None
            if (
                hk is not None
                and isinstance(skill, (int, float))
                and not isinstance(skill, bool)
                and np.isfinite(skill)
            ):
                horizon_skills.setdefault(hk, []).append(float(skill))
                if item.get("harness") == incumbent:
                    inc_horizon_skills.setdefault(hk, []).append(float(skill))

        start_raw = ((record.get("start") or {}).get("local") or {}).get("score")
        start_local = float(start_raw) if isinstance(start_raw, (int, float)) and np.isfinite(start_raw) else None
        strong_template = start_local is not None and start_local > REPLACE_MARGIN
        max_eval, any_passed, best_reason = _best_eval_detail(record)
        subs = record.get("submissions") or ()
        if not subs and not strong_template:
            zero_subs_weak += 1

        if (scored.get("start") or scored.get("auto") or not subs) and not scored.get("auto_ratchet"):
            missed_gain = (max_eval - start_local) if (max_eval is not None and start_local is not None) else 0.0
            has_high_eval = any_passed or missed_gain >= max(REPLACE_MARGIN, UNSUBMITTED_GAIN)
            if any_passed:
                sub_loss.append((missed_gain, "过门槛未交", item, record, start_local, max_eval))
            elif has_high_eval:
                tag = f"门控拦截:{best_reason}" if best_reason and best_reason != "passed" else "高分未交"
                sub_loss.append((missed_gain, tag, item, record, start_local, max_eval))
            elif not strong_template and not subs:
                sub_loss.append((missed_gain, "弱模板零提交", item, record, start_local, max_eval))
            elif strong_template and scored.get("start"):
                kept_strong_template += 1
        else:
            local_val = _scored_local(record)
            hidden_val = float(scored["score"])
            if isinstance(local_val, (int, float)) and np.isfinite(local_val):
                gap = float(local_val) - hidden_val
                if gap > OVERFIT_GAP:
                    overfits.append((gap, item, record, float(local_val), hidden_val))

    total_scored = len(scored_items)
    excluded_txt = f"，排除未复判裁判异常 {unconfirmed_judge}" if unconfirmed_judge else ""
    lines.append(
        f"- 统计范围：{total_scored} 个已评分回合（触顶超时 {timeouts}，弱模板零提交 {zero_subs_weak}，"
        f"强模板合规沿用 {kept_strong_template}，触发预算救援 {rescued}，触发审计钩子 {hooked}，"
        f"复读熔断 {aborts}{excluded_txt}）。"
    )
    if sub_loss:
        sub_loss.sort(key=lambda row: (-row[0], row[2].get("episode", "")))
        missed_unsub = sum(1 for _, tag, *_ in sub_loss if tag in ("过门槛未交", "高分未交"))
        gate_blocked = sum(1 for _, tag, *_ in sub_loss if tag.startswith("门控拦截:"))
        detail_bits = []
        if missed_unsub:
            detail_bits.append(f"高分/过门槛漏交 {missed_unsub} 个")
        if gate_blocked:
            detail_bits.append(f"被本地替换门控拦截 {gate_blocked} 个")
        weak_zero = sum(1 for _, tag, *_ in sub_loss if tag == "弱模板零提交")
        if weak_zero:
            detail_bits.append(f"弱模板零提交 {weak_zero} 个")
        detail = f"（{'，'.join(detail_bits)}；优先通过 `hooks/rescue.md` 或门控针对性优化修复）" if detail_bits else ""
        lines += [
            f"- **提交损耗与门控拦截**：发现 {len(sub_loss)} 个异常回合{detail}：",
            "",
            "| 回合 | 版本 | 任务 | 模板本地分 | 最高本地分 | 提交数 | 诊断类型 | 预算救援 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for _, tag, item, record, start_l, max_e in sub_loss[:10]:
            h_id = str(item.get("harness") or "")
            fin = record.get("finished") or {}
            lines.append(
                f"| `{record['episode']}` | {names.get(h_id, '')} `{h_id[:8]}` | `{record['task_id']}` | "
                f"{_signed(start_l, 4)} | {_signed(max_e, 4)} | {len(record.get('submissions') or ())} | "
                f"{tag} | {'是' if fin.get('rescue_triggered') else '否'} |"
            )
        lines.append("")
    else:
        lines.append("- **提交损耗与门控拦截**：未发现弱模板零提交、漏提交或高分门控拦截。")

    if overfits:
        overfits.sort(key=lambda row: (-row[0], row[1].get("episode", "")))
        lines += [
            f"- **本地→隐藏期过拟合反转（Local − Hidden > {OVERFIT_GAP:.2f}）**：共 {len(overfits)} 个替换模板的回合"
            "出现显著回撤（建议检查特征过拟合、正则强度，或在 `hooks/audit_submission.py` 中实现 "
            "`audit(summary, selection, files) -> list[str]` 返回告警字符串列表、切勿打印至 stdout）：",
            "",
            "| 回合 | 版本 | 任务 | 评分程序本地分 | 隐藏期得分 | 回撤 (本地−隐藏) |",
            "|---|---|---|---|---|---|",
        ]
        for gap, item, record, local_v, hidden_v in overfits[:10]:
            h_id = str(item.get("harness") or "")
            lines.append(
                f"| `{record['episode']}` | {names.get(h_id, '')} `{h_id[:8]}` | `{record['task_id']}` | "
                f"{_signed(local_v, 4)} | {_signed(hidden_v, 4)} | {gap:+.4f} |"
            )
        lines.append("")
    else:
        lines.append(f"- **本地→隐藏期过拟合反转**：无回撤超过 {OVERFIT_GAP:.2f} 的提交。")

    if horizon_skills:
        lines += ["", "### 分时距隐藏期瓶颈（由弱到强）", "",
                  "| 预报时距 | 在任版本均分 | 全部回合均分 | 样本数 |", "|---|---|---|---|"]
        ordered_h = sorted(
            horizon_skills,
            key=lambda h: (
                float(np.mean(inc_horizon_skills.get(h) or horizon_skills[h])),
                _horizon_sort_key(h),
            ),
        )
        for h in ordered_h:
            inc_v = _mean(inc_horizon_skills.get(h, []))
            all_v = _mean(horizon_skills[h])
            lines.append(f"| `h={h}` | {_signed(inc_v, 4)} | {_signed(all_v, 4)} | {len(horizon_skills[h])} |")
        lines.append("")
    if fast_horizon_skills:
        lines += ["", "### 分时距隐藏期瓶颈（模板直评，由弱到强）", "",
                  "| 预报时距 | 在任版本模板均分 | 全部模板直评均分 | 样本数 |", "|---|---|---|---|"]
        ordered_fh = sorted(
            fast_horizon_skills,
            key=lambda h: (
                float(np.mean(fast_inc_horizon_skills.get(h) or fast_horizon_skills[h])),
                _horizon_sort_key(h),
            ),
        )
        for h in ordered_fh:
            inc_v = _mean(fast_inc_horizon_skills.get(h, []))
            all_v = _mean(fast_horizon_skills[h])
            lines.append(f"| `h={h}` | {_signed(inc_v, 4)} | {_signed(all_v, 4)} | {len(fast_horizon_skills[h])} |")
        lines.append("")
    lines += _latest_weak_cell_diag_lines()
    lines += render_local_residual_profile(local_evals, season_by_task, task_steps=step_by_task)

    # Section 2: ACT Skill & Hook Activation Attribution
    lines += ["## 2. 技能与钩子激活归因（ACT Attribution）", ""]
    hook_acted = [
        float(rec["scored"]["score"]) for _, rec in scored_items if (rec.get("finished") or {}).get("hook_fired")
    ]
    hook_idle = [float(rec["scored"]["score"]) for _, rec in scored_items
                 if not (rec.get("finished") or {}).get("hook_fired")]
    if hook_acted:
        mean_a, mean_i = _mean(hook_acted), _mean(hook_idle)
        diff_txt = f"，差值 {_signed((mean_a or 0.0) - (mean_i or 0.0), 4)}" if mean_i is not None else ""
        lines.append(
            f"- **提交审计钩子（`hook_fired`）**：触发告警 {len(hook_acted)}/{total_scored} 回合"
            f"（{len(hook_acted) / total_scored:.0%}），"
            f"触发均分 {_signed(mean_a, 4)} vs 未触发 {_signed(mean_i, 4)}{diff_txt}。"
        )
    else:
        lines.append(
            "- **提交审计钩子（`hooks/audit_submission.py`）**："
            "尚未在任何回合触发告警（当前 Harness 未配置或未命中告警；"
            "若需配置，须实现 3 参契约 `audit(summary, selection, files) -> list[str]`，"
            "仅返回告警字符串列表，切勿打印到 `stdout`）。"
        )

    rescue_acted = [float(rec["scored"]["score"]) for _, rec in scored_items
                    if (rec.get("finished") or {}).get("rescue_triggered")]
    rescue_idle = [float(rec["scored"]["score"]) for _, rec in scored_items
                   if not (rec.get("finished") or {}).get("rescue_triggered")]
    if rescue_acted:
        lines.append(
            f"- **预算救援（`rescue_triggered`）**：触发 {len(rescue_acted)}/{total_scored} 回合，"
            f"触发均分 {_signed(_mean(rescue_acted), 4)} vs 未触发 {_signed(_mean(rescue_idle), 4)}。"
        )

    skill_map = _harness_skill_map(harnesses)
    if skill_map:
        tx_map = transcripts_by_ep or {}
        ep_skills: dict[str, set[str]] = {}
        skill_totals: dict[str, list[int]] = {}  # skill -> [acted_eps, total_eps_with_skill]
        skill_rows: list[str] = []
        for h_digest, skill_list in skill_map.items():
            h_eps = [(item, rec) for item, rec in scored_items if item.get("harness") == h_digest]
            if not h_eps:
                continue
            label = f"{names.get(h_digest, '')} `{h_digest[:8]}`"
            for _, rec in h_eps:
                if rec["episode"] not in ep_skills:
                    ep_skills[rec["episode"]] = _episode_skill_set(
                        rec, skill_list, tx_map.get(rec["episode"], "")
                    )
            for skill in skill_list:
                key = skill.lower()
                acted = [float(rec["scored"]["score"]) for _, rec in h_eps if key in ep_skills[rec["episode"]]]
                not_acted = [float(rec["scored"]["score"]) for _, rec in h_eps if key not in ep_skills[rec["episode"]]]
                counts = skill_totals.setdefault(skill, [0, 0])
                counts[0] += len(acted)
                counts[1] += len(h_eps)
                rate = len(acted) / len(h_eps)
                skill_rows.append(
                    f"| {label} | `{skill}` | {len(acted)}/{len(h_eps)} ({rate:.0%}) | "
                    f"{_signed(_mean(acted), 4)} | {_signed(_mean(not_acted), 4)} |"
                )
        if skill_rows:
            shown_skill_rows = skill_rows[-MAX_TRIAGE_ROWS:]
            lines += [
                "",
                "| 版本 | 技能目录 | 激活率 | 激活回合均分 | 未激活回合均分 |",
                "|---|---|---|---|---|",
                *shown_skill_rows,
            ]
        dead_skills = [f"`{name}`（0/{tot} 回合）" for name, (hit, tot) in sorted(skill_totals.items())
                       if hit == 0 and tot > 0]
        if dead_skills:
            rounds_list = [r for r in (view.get("rounds") or ()) if isinstance(r, Mapping)]
            if generation is not None:
                eff_gen = int(generation)
            else:
                unfinished_gens = [int(r.get("generation") or 0) for r in rounds_list if not r.get("finished")]
                finished_gens = [int(r.get("generation") or 0) for r in rounds_list if r.get("finished")]
                if unfinished_gens:
                    eff_gen = max(unfinished_gens)
                elif finished_gens:
                    eff_gen = max(finished_gens) + 1
                else:
                    eff_gen = 0
            skill_eps_list = [rec for item, rec in scored_items if item.get("harness") in skill_map]
            telem_eps = sum(
                1 for rec in skill_eps_list if _episode_has_skill_telemetry(rec, tx_map.get(rec["episode"], ""))
            )
            telemetry_complete = bool(skill_eps_list) and telem_eps == len(skill_eps_list)
            any_skill_hits = any(hit > 0 for hit, _ in skill_totals.values())
            if eff_gen > 1 and telemetry_complete:
                lines += ["", f"- ⚠ **零激活技能（建议合并或剪枝，避免上下文膨胀）**：{'、'.join(dead_skills)}。"]
            elif eff_gen > 1 and any_skill_hits:
                lines += [
                    "",
                    f"- ℹ **零激活技能观测（遥测不完整 {telem_eps}/{len(skill_eps_list)} 回合，暂勿剪枝）**："
                    f"{'、'.join(dead_skills)}。",
                ]
    lines.append("")

    # Section 3: HDA Cost-Efficiency Attribution
    lines += [
        "## 3. 成本与效率归因（HDA: Harness Delta Attribution）",
        "",
        "对比各版本的隐藏期得分、相对在任版本增益、平均 Token 消耗与单位 Token 收益（`ΔScore / MToken`）。"
        f"若成本倍率 > {HDA_COST_RATIO_WARN:.2f}× 且增益 < {HDA_MIN_GAIN:+.3f}，标记为高成本低增益。",
        "",
    ]
    by_harness: dict[str, dict[str, Any]] = {}
    for item, rec in scored_items:
        h_id = str(item.get("harness") or "")
        fin = rec.get("finished") or {}
        bucket = by_harness.setdefault(h_id, {"scores": [], "tokens": [], "seconds": [], "by_task": {}})
        score_val = float(rec["scored"]["score"])
        bucket["scores"].append(score_val)
        tid = str(item.get("task") or rec.get("task_id") or "")
        if tid:
            bucket["by_task"].setdefault(tid, []).append(score_val)
        tok = fin.get("tokens")
        if isinstance(tok, (int, float)) and tok > 0:
            bucket["tokens"].append(float(tok))
        sec = fin.get("seconds")
        if isinstance(sec, (int, float)) and sec >= 0:
            bucket["seconds"].append(float(sec))

    decision_delta: dict[str, float] = {}
    for round_ in done_rounds:
        if round_eval_scale(round_) != EVAL_SCALE_EPISODE:
            continue
        for cand in round_.get("candidates") or ():
            if cand.get("missing") or cand.get("fast_track"):
                continue
            cand_parent = str(cand.get("parent") or round_.get("incumbent") or "")
            if not incumbent or cand_parent != incumbent:
                continue
            dec = cand.get("decision") or {}
            raw_delta = dec.get("delta")
            if cand.get("digest") and is_finite(raw_delta):
                decision_delta[str(cand["digest"])] = float(raw_delta)

    inc_bucket = by_harness.get(incumbent) or {}
    inc_score = _mean(inc_bucket.get("scores", []))
    inc_tokens = _mean(inc_bucket.get("tokens", []))
    inc_task_scores: dict[str, float] = {
        tid: m
        for tid, vals in (inc_bucket.get("by_task") or {}).items()
        if (m := _mean(vals)) is not None
    }

    lines += [
        "| 版本 | 回合数 | 隐藏均分 | 相对在任 Δ | 均值 Token (K) | 均耗 (秒) | 成本倍率 | Δ / MToken | 效率诊断 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    h_keys = list(by_harness.keys())
    omitted_hda = 0
    if len(h_keys) > MAX_TRIAGE_ROWS:
        kept_h = [k for k in h_keys if k == incumbent]
        other_h = [k for k in h_keys if k != incumbent]
        tail_h = max(0, MAX_TRIAGE_ROWS - len(kept_h))
        sel_h = set(kept_h) | set(other_h[-tail_h:] if tail_h > 0 else ())
        h_keys = [k for k in h_keys if k in sel_h]
        omitted_hda = len(by_harness) - len(h_keys)
    for h_id in h_keys:
        bucket = by_harness[h_id]
        m_score = _mean(bucket["scores"])
        m_tok = _mean(bucket["tokens"])
        m_sec = _mean(bucket["seconds"])
        if h_id == incumbent:
            delta: float | None = 0.0
        elif h_id in decision_delta:
            delta = decision_delta[h_id]
        else:
            h_task_scores = {
                tid: m
                for tid, vals in (bucket.get("by_task") or {}).items()
                if (m := _mean(vals)) is not None
            }
            shared_tasks = sorted(set(h_task_scores) & set(inc_task_scores))
            if shared_tasks:
                delta = _mean([h_task_scores[tid] - inc_task_scores[tid] for tid in shared_tasks])
            elif m_score is not None and inc_score is not None:
                delta = m_score - inc_score
            else:
                delta = None
        ratio = (m_tok / inc_tokens) if (m_tok and inc_tokens and inc_tokens > 0) else None
        mtok_gain = (delta / max(m_tok / 1_000_000.0, 0.01)) if (delta is not None and m_tok) else None
        mark = "（在任）" if h_id == incumbent else ""
        if h_id == incumbent:
            diag = "基线"
        elif ratio is not None and delta is not None and ratio > HDA_COST_RATIO_WARN and delta < HDA_MIN_GAIN:
            diag = "⚠ 高成本低增益"
        elif ratio is not None and delta is not None and ratio <= 1.05 and delta > 0.005:
            diag = "★ 提效且增分"
        elif delta is not None and delta > 0.0:
            diag = "正增益"
        else:
            diag = "无净增益"
        tok_str = f"{m_tok / 1000:.1f}K" if m_tok is not None else "–"
        sec_str = f"{m_sec:.0f}s" if m_sec is not None else "–"
        ratio_str = f"{ratio:.2f}×" if ratio is not None else "–"
        lines.append(
            f"| {names.get(h_id, '')} `{h_id[:8]}`{mark} | {len(bucket['scores'])} | {_signed(m_score, 4)} | "
            f"{_signed(delta, 4)} | {tok_str} | {sec_str} | {ratio_str} | {_signed(mtok_gain, 3)} | {diag} |"
        )
    if omitted_hda > 0:
        lines += ["", f"注：HDA 效率表已保留在任与近期 {len(h_keys)} 个版本（另有 {omitted_hda} 个较早版本略去）。"]
    return _bound_utf8_markdown("\n".join(lines) + "\n", MAX_TRIAGE_BYTES)


INNOVATION_DIFF_LIMIT = 4000
INNOVATION_MAX_ITEMS = 10


def innovations(
    items: Sequence[dict[str, Any]],
    *,
    max_items: int = INNOVATION_MAX_ITEMS,
    diff_limit: int = INNOVATION_DIFF_LIMIT,
) -> str:
    """Zero-LLM digest of inner-loop stepping-stone innovations (including sub-threshold multi-window wins).

    Even when a strong template prevents a single-task +0.002~+0.015 improvement from replacing start on one
    short local window, harvesting its code diff for cross-task ``screen_templates`` verification turns noisy
    local micro-gains into statistically verified template upgrades.
    """

    lines = [
        "# 内循环踏脚石改进与代码 Diff 池（自动提取）",
        "",
        "自动汇总各回合相对起始模板**本地多窗口一致为正**的代码改动（包括未跨过单回合替换门槛、"
        "因此回合最终仍沿用起始模板计分的高价值物理特征与建模思路）。",
        "",
        "> **建议用法**：不要只在旧模板上微调标量权重！优先挑选下方三窗全正或跨目标/物理特征清晰的改动，"
        "直接读取对应 `best_attempt/`（或 `submission/`）代码并移植到 `variants/`，用 `screen_templates` "
        "在**全部训练任务**上联合检验其泛化增益。",
        "",
    ]
    if not items:
        lines.append("（暂无满足多窗口一致正向条件的内循环代码改动。）")
        return "\n".join(lines) + "\n"

    # Deduplicate by attempt content digest; prioritize latest generation, full 3/3 window wins, then delta.
    dedup: dict[str, dict[str, Any]] = {}
    for entry in items:
        dig = str(entry.get("digest") or "")
        key = dig or f"{entry.get('episode')}:{entry.get('n')}"
        prev = dedup.get(key)
        rank = (
            int(entry.get("generation") or 0),
            bool(entry.get("window_count", 0) >= 3 and entry.get("window_wins", 0) == entry.get("window_count", 0)),
            float(entry.get("delta") or 0.0),
        )
        if prev is None or rank > prev["_rank"]:
            dedup[key] = {**entry, "_rank": rank}
    ranked = sorted(dedup.values(), key=lambda item: item["_rank"], reverse=True)[:max_items]

    lines += [
        "| 回合 | 世代/角色 | 任务 | 本地 Δ | 窗口一致 | 隐藏期得分(若替换) | 代码目录 | 改动说明 |",
        "|---|---|---|---:|---|---:|---|---|",
    ]
    for entry in ranked:
        wc = int(entry.get("window_count") or 0)
        ww = int(entry.get("window_wins") or 0)
        win_txt = f"{ww}/{wc}" + (" ★" if wc >= 3 and ww == wc else "") if wc else "–"
        hid_d = entry.get("hidden_delta")
        hid_txt = _signed(hid_d, 4) if isinstance(hid_d, (int, float)) else "未替换(保底模板)"
        note = _clip(entry.get("note") or entry.get("fallback_note") or "", 110).replace("|", "/").replace("\n", " ")
        lines.append(
            f"| `{entry['episode']}` | {entry.get('role', '')} | `{entry['task_id']}` | "
            f"{_signed(entry.get('delta'), 4)} | {win_txt} | {hid_txt} | `{entry['code_dir']}` | {note or '–'} |"
        )
    lines.append("")

    for idx, entry in enumerate(ranked[:8], 1):
        wc = int(entry.get("window_count") or 0)
        ww = int(entry.get("window_wins") or 0)
        win_txt = f"{ww}/{wc} 窗为正" if wc else "单窗"
        pre_d = entry.get("pre_delta")
        pre_txt = f"，早折 {_signed(pre_d, 4)}" if isinstance(pre_d, (int, float)) else ""
        lines += [
            f"## {idx}. `{entry['episode']}` · `{entry['task_id']}`（本地 Δ {_signed(entry.get('delta'), 4)}，"
            f"{win_txt}{pre_txt}）",
            "",
            f"- 角色：{entry.get('role', '')}；代码位置："
            f"`evidence/{entry['code_dir']}`（完整 diff 见 `evidence/{entry['diff_path']}`）",
        ]
        if entry.get("note"):
            lines.append(f"- 智能体说明：{_clip(entry['note'], 500)}")
        elif entry.get("fallback_note"):
            lines.append(f"- 笔记摘要：{_clip(entry['fallback_note'], 400)}")
        diff_text = (entry.get("diff") or "").strip()
        if diff_text:
            clipped = (diff_text if len(diff_text) <= diff_limit
                       else diff_text[:diff_limit] + "\n…（diff 截断，完整版见文件）")
            lines += ["", f"{FENCE}diff", clipped, FENCE, ""]
        else:
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _harvest_prior_innovations(
    target: Path,
    *,
    ledger: Ledger,
    prior: Sequence[dict[str, Any]],
    tasks: Sequence[str],
    existing_digests: set[str],
    limit: int,
) -> list[dict[str, Any]]:
    """Harvest multi-window-positive inner-loop stepping-stone diffs from related prior runs when this run
    (e.g. under ``auto_fast_track``) has few inner-loop episodes of its own."""

    if limit <= 0 or not prior:
        return []
    task_set = set(tasks)
    cand_eps: list[tuple[str, str, int]] = []  # (ep_id, run_id, generation)
    seen_ep_ids: set[str] = set()
    for other in prior[:6]:
        rid = str(other.get("run_id") or "")
        for round_ in reversed(other.get("rounds") or ()):
            gen = int(round_.get("generation") or 0)
            for item in round_episodes(round_):
                ep = item.get("episode")
                if (not ep or ep in seen_ep_ids or item.get("fast_track")
                        or item.get("task") not in task_set or item.get("status") not in SCORED_STATUSES):
                    continue
                seen_ep_ids.add(ep)
                cand_eps.append((ep, rid, gen))
                if len(cand_eps) >= 48:
                    break
            if len(cand_eps) >= 48:
                break
        if len(cand_eps) >= 48:
            break
    if not cand_eps:
        return []

    recorded = ledger.events_by_runs([ep for ep, _, _ in cand_eps])
    harvested: list[dict[str, Any]] = []
    prior_dir = target / "prior_innovations"
    for ep, rid, gen in cand_eps:
        evts = recorded.get(ep)
        if not evts or evts[0].kind != "episode_started":
            continue
        rec = fold_episode(evts)
        trajectory = Path(((rec.get("finished") or {}).get("trajectory") or {}).get("dir", ""))
        scored = rec.get("scored") or {}
        if not trajectory.name or not scored.get("start"):
            continue
        try:
            meta, attempt_data = best_attempt_program(trajectory, rec, min_delta=0.003)
        except (OSError, EOFError, tarfile.TarError, zipfile.BadZipFile):
            continue
        if not meta or not attempt_data:
            continue
        dig = str(meta.get("digest") or "")
        if dig and dig in existing_digests:
            continue
        wc = int(meta.get("window_count") or 0)
        ww = int(meta.get("window_wins") or 0)
        if wc >= 3 and ww < 2:
            continue
        try:
            start_data = submission_files(trajectory, scored)
        except (OSError, EOFError, tarfile.TarError, zipfile.BadZipFile):
            continue
        if not start_data or attempt_data == start_data:
            continue
        ep_slug = ep.replace(":", "-")
        folder = prior_dir / ep_slug
        for relative, data in attempt_data.items():
            path = folder / "best_attempt" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        diff_text = program_diff(start_data, attempt_data, limit=12_000, from_label="start", to_label="best_attempt")
        (folder / "best_attempt.diff").write_text(diff_text, encoding="utf-8")
        fallback_note = next(
            (str(n.get("text") or "").strip() for n in (rec.get("notes") or ())
             if n.get("kind") in ("finding", "lesson") and str(n.get("text") or "").strip()),
            "",
        )
        if dig:
            existing_digests.add(dig)
        short_run = rid.partition(":")[2][:6] or rid[:6]
        harvested.append({
            "episode": ep,
            "generation": -1,
            "role": f"历史运行 `{short_run}` 第 {gen} 代",
            "task_id": rec["task_id"],
            "code_dir": f"prior_innovations/{ep_slug}/best_attempt/",
            "diff_path": f"prior_innovations/{ep_slug}/best_attempt.diff",
            "diff": diff_text,
            "fallback_note": fallback_note,
            "hidden_delta": None,
            **meta,
        })
        if len(harvested) >= limit:
            break
    return harvested


_CONFIG_PRIORITY_KEYS: tuple[str, ...] = (
    "lr",
    "learning_rate",
    "epochs",
    "max_epochs",
    "batch_size",
    "hidden_dim",
    "d_model",
    "n_layers",
    "depth",
    "dropout",
    "weight_decay",
    "l2",
    "alpha",
    "reg_lambda",
    "lookback",
    "context_length",
    "patience",
    "early_stop_patience",
    "n_estimators",
    "max_depth",
    "num_leaves",
    "loss",
    "optimizer",
    "seed",
)
_DIAG_PRIORITY_KEYS: tuple[str, ...] = (
    "probe_pass_rate",
    "masked_blend_diagnostic_violation_rate",
    "eval_error",
    "control_blind",
    "inference_track",
    "device_used",
    "action_policy_enforced",
    "blend_uq_score",
    "train_loss",
    "val_loss",
    "best_val_loss",
    "train_rmse",
    "val_rmse",
    "best_val_rmse",
    "custom_loss",
    "best_epoch",
    "epochs_run",
    "epochs",
    "early_stopped",
    "stopped_early",
    "early_stop_epoch",
    "n_train_samples",
    "n_val_samples",
    "n_tasks",
    "tasks",
)
_DIAG_SKIP_KEYS: frozenset[str] = frozenset({
    "status",
    "probe_status",
    "calibration_pre_mean",
    "calibration_uq_mean",
    "pre_mean",
    "mean",
    "gain",
    "pre_gain",
    "walk_forward_gain",
    "err_corr",
    "blend_w",
    "blend_pre_gain",
    "blend_uq_gain",
    "blend_wf_gain",
    "blend_ref_digest",
    "standalone_probe_note",
})
_HEX_TOKEN_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{8,64}(?![0-9a-fA-F])")
MAX_MATERIALIZED_TRAINERS = 24


def _compact_scalar_str(val: Any) -> str | None:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.4g}" if is_finite(val) else None
    if isinstance(val, str):
        clean = " ".join(val.split()).replace("|", "/")
        return clean[:48] if clean else None
    if isinstance(val, (list, tuple)) and 0 < len(val) <= 4:
        parts = [_compact_scalar_str(x) for x in val]
        if all(p is not None for p in parts):
            return "[" + ",".join(str(p) for p in parts) + "]"
    return None


def _format_config_summary(config: Mapping[str, Any] | None, *, limit: int = 10) -> str:
    if not isinstance(config, Mapping) or not config:
        return ""
    ordered_keys = [k for k in _CONFIG_PRIORITY_KEYS if k in config]
    ordered_keys.extend(sorted(str(k) for k in config if k not in ordered_keys))
    items: list[str] = []
    valid_total = 0
    for k in ordered_keys:
        s = _compact_scalar_str(config.get(k))
        if s is None:
            continue
        valid_total += 1
        if len(items) < limit:
            items.append(f"`{k}={s}`")
    if not items:
        return ""
    extra = valid_total - len(items)
    tail = f" (+{extra} more)" if extra > 0 else ""
    return ", ".join(items) + tail


def _format_training_diagnostics(metrics: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(metrics, Mapping) or not metrics:
        return []
    out: list[str] = []

    oos_bits: list[str] = []
    if is_finite(metrics.get("walk_forward_gain")):
        oos_bits.append(f"wf={_signed(metrics.get('walk_forward_gain'), 4)}")
    if is_finite(metrics.get("err_corr")):
        oos_bits.append(f"err_corr={float(metrics['err_corr']):.3f}")
    if is_finite(metrics.get("blend_uq_gain")):
        oos_bits.append(f"blend_uq={_signed(metrics.get('blend_uq_gain'), 4)}")
    if is_finite(metrics.get("blend_wf_gain")):
        oos_bits.append(f"blend_wf={_signed(metrics.get('blend_wf_gain'), 4)}")
    if oos_bits:
        out.append("样本外融合参考 = " + ", ".join(oos_bits))

    ordered_keys = [k for k in _DIAG_PRIORITY_KEYS if k in metrics and k not in _DIAG_SKIP_KEYS]
    ordered_keys.extend(
        sorted(
            str(k)
            for k in metrics
            if k not in ordered_keys and k not in _DIAG_SKIP_KEYS and not str(k).startswith("_")
        )
    )
    scalar_bits: list[str] = []
    nested_bits: list[str] = []
    for k in ordered_keys:
        val = metrics.get(k)
        if isinstance(val, Mapping) and val:
            if len(nested_bits) >= 3:
                continue
            sub_items: list[str] = []
            valid_sub = 0
            for sk in sorted(str(x) for x in val):
                sv = _compact_scalar_str(val.get(sk))
                if sv is None:
                    continue
                valid_sub += 1
                if len(sub_items) < 8:
                    sub_items.append(f"{sk}:{sv}")
            if sub_items:
                more = f",+{valid_sub - len(sub_items)}" if valid_sub > len(sub_items) else ""
                nested_bits.append(f"`{k}`={{{', '.join(sub_items)}{more}}}")
        elif len(scalar_bits) < 12:
            sv = _compact_scalar_str(val)
            if sv is not None:
                scalar_bits.append(f"`{k}={sv}`")

    if scalar_bits:
        out.append("训练诊断 = " + ", ".join(scalar_bits))
    if nested_bits:
        out.append("分目标/分项误差 = " + "; ".join(nested_bits))
    return out


def _materialize_trainer_scripts(
    target: Path,
    view: Mapping[str, Any],
    *,
    tasks: Sequence[str],
    artifact_store: ArtifactStore | None = None,
    priority_digests: Iterable[str] = (),
) -> dict[str, str]:
    """Materialize verified custom ``trainer_source.py`` files into ``evidence/trainers/``.

    Always preserves active incumbent trainer scripts in ``priority_digests`` even if a long
    run accumulates more than ``MAX_MATERIALIZED_TRAINERS`` custom scripts.
    """

    artifacts = [item for item in (view.get("model_artifacts") or ()) if isinstance(item, Mapping)]
    if not artifacts:
        return {}
    store = artifact_store if isinstance(artifact_store, ArtifactStore) else ArtifactStore()
    allowed = list(tasks)
    suite_info = view.get("suite") if isinstance(view.get("suite"), Mapping) else {}
    raw_holdout = suite_info.get("holdout") if isinstance(suite_info, Mapping) else None
    forbidden = [str(t) for t in raw_holdout] if isinstance(raw_holdout, (list, tuple)) and raw_holdout else None
    prio_set = {str(d).strip().lower() for d in priority_digests if str(d).strip()}

    def _collect(
        items: Sequence[Mapping[str, Any]],
        *,
        only_priority: bool,
        seen: set[str],
        out: list[tuple[str, Mapping[str, Any], str]],
    ) -> None:
        for art in items:
            if len(out) >= MAX_MATERIALIZED_TRAINERS:
                break
            dig = str(art.get("artifact_digest") or art.get("digest") or "").strip().lower()
            if not dig or dig in seen:
                continue
            if only_priority and not any(dig == p or dig.startswith(p) for p in prio_set):
                continue
            seen.add(dig)
            try:
                source = store.read_trainer_source(
                    dig,
                    allowed_tasks=allowed,
                    forbidden_tasks=forbidden,
                    require_prefix_stage=True,
                )
            except (ArtifactError, OSError, UnicodeDecodeError):
                continue
            if not source:
                continue
            out.append((dig, art, source))

    selected: list[tuple[str, Mapping[str, Any], str]] = []
    seen: set[str] = set()
    rev_artifacts = list(reversed(artifacts))
    if prio_set:
        _collect(rev_artifacts, only_priority=True, seen=seen, out=selected)
    _collect(rev_artifacts, only_priority=False, seen=seen, out=selected)
    selected.reverse()

    trainer_paths: dict[str, str] = {}
    trainers_dir = target / "trainers"
    for dig, art, source in selected:
        gen = int(art.get("generation") or 0)
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(art.get("name") or "trainer")).strip("_")[:48] or "trainer"
        filename = f"g{gen}_{safe_name}_{dig[:8]}.py"
        trainers_dir.mkdir(parents=True, exist_ok=True)
        (trainers_dir / filename).write_text(source, encoding="utf-8")
        trainer_paths[dig] = f"evidence/trainers/{filename}"
    return trainer_paths


def _artifact_downstream_usage(
    view: Mapping[str, Any],
    artifacts: Sequence[Mapping[str, Any]],
    *,
    harnesses: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Cross-reference each trained artifact against downstream candidate templates and hidden comparisons."""

    known_digests = list(
        dict.fromkeys(
            d
            for item in artifacts
            if (d := str(item.get("artifact_digest") or item.get("digest") or "").strip().lower())
        )
    )
    if not known_digests:
        return {}

    def _match_refs(raw_refs: Iterable[str]) -> set[str]:
        matched: set[str] = set()
        for raw in raw_refs:
            ref = str(raw or "").strip().lower()
            if len(ref) < 8:
                continue
            for full in known_digests:
                if full == ref or full.startswith(ref):
                    matched.add(full)
        return matched

    scan_cache: dict[str, set[str]] = {}

    def _scan_harness_digest(h_digest: str) -> set[str] | None:
        if not h_digest or not harnesses or h_digest not in harnesses:
            return None
        if h_digest not in scan_cache:
            h_obj = harnesses[h_digest]
            h_root = getattr(h_obj, "root", None)
            if isinstance(h_root, Path) and h_root.is_dir():
                scan = scan_harness_model_tools(h_root)
                scan_cache[h_digest] = _match_refs(scan.get("artifact_digests") or ())
            else:
                scan_cache[h_digest] = set()
        return scan_cache[h_digest]

    def _candidate_refs(cand: Mapping[str, Any]) -> set[str]:
        explicit = cand.get("artifact_digests")
        if isinstance(explicit, (list, tuple)):
            return _match_refs(str(x) for x in explicit)
        c_dig = str(cand.get("digest") or "")
        scanned = _scan_harness_digest(c_dig)
        if scanned is not None:
            return scanned
        # Fallback when harness files aren't on disk: inspect ONLY added (+) lines in template/ diffs
        added_tokens: list[str] = []
        for ch in cand.get("changes") or ():
            if not isinstance(ch, Mapping):
                continue
            if not str(ch.get("path") or "").startswith("template/"):
                continue
            patch = str(ch.get("patch") or "")
            for line in patch.splitlines():
                if line.startswith("+") and not line.startswith("+++"):
                    added_tokens.extend(_HEX_TOKEN_RE.findall(line[1:]))
        return _match_refs(added_tokens)

    adopted_harness_digests = {
        str(a.get("digest") or "")
        for a in (view.get("adoptions") or ())
        if isinstance(a, Mapping) and a.get("digest")
    }
    inc_digest = str(view.get("incumbent") or "")
    inc_active = _scan_harness_digest(inc_digest)
    if inc_active is None and inc_digest:
        for round_ in reversed(view.get("rounds") or ()):
            if not isinstance(round_, Mapping):
                continue
            for cand in round_.get("candidates") or ():
                if isinstance(cand, Mapping) and str(cand.get("digest") or "") == inc_digest:
                    explicit_inc = cand.get("artifact_digests")
                    if isinstance(explicit_inc, (list, tuple)):
                        inc_active = _match_refs(str(x) for x in explicit_inc)
                        break
            if inc_active is not None:
                break

    per_art: dict[str, list[dict[str, Any]]] = {d: [] for d in known_digests}
    for round_ in _completed_rounds(view):
        gen = int(round_.get("generation") or 0)
        seen_cands: set[str] = set()
        for cand in round_.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            cname = str(cand.get("name") or "")
            c_dig = str(cand.get("digest") or "")
            label = f"g{gen}{cname}" if cname else f"g{gen}"
            dec = cand.get("decision") if isinstance(cand.get("decision"), Mapping) else None
            delta = finite_float(dec.get("delta")) if dec else None
            c_status = str(cand.get("status") or "")
            is_adopted = (
                c_status == "adopted"
                or (bool(c_dig) and c_dig in adopted_harness_digests)
            )
            is_evaluated = is_adopted or (dec is not None) or (c_status in ("passed", "not_adopted"))
            if not is_evaluated:
                continue
            refs = _candidate_refs(cand)
            if c_dig:
                seen_cands.add(c_dig)
            for d in refs:
                per_art[d].append({
                    "label": label,
                    "generation": gen,
                    "status": "adopted" if is_adopted else (c_status or "not_adopted"),
                    "adopted": is_adopted,
                    "delta": delta,
                })
        for stage in round_.get("relay_stages") or ():
            if not isinstance(stage, Mapping) or not stage.get("finished"):
                continue
            rankings = {
                str(r.get("name") or ""): r
                for r in (stage.get("ranking") or ())
                if isinstance(r, Mapping)
            }
            for cand in stage.get("candidates") or ():
                if not isinstance(cand, Mapping) or cand.get("carried_leader"):
                    continue
                cname = str(cand.get("name") or "")
                if cname not in rankings:
                    continue
                c_dig = str(cand.get("digest") or "")
                if c_dig and c_dig in seen_cands:
                    continue
                refs = _candidate_refs(cand)
                if not refs:
                    continue
                if c_dig:
                    seen_cands.add(c_dig)
                rk = rankings[cname]
                r_delta = finite_float(rk.get("mean_delta"))
                if r_delta is None:
                    r_delta = finite_float(rk.get("delta"))
                label = str(cand.get("label") or f"g{gen}r{stage.get('stage', '')}{cname}")
                for d in refs:
                    per_art[d].append({
                        "label": label,
                        "generation": gen,
                        "status": "relay_screened",
                        "adopted": False,
                        "delta": r_delta,
                    })

    summary: dict[str, dict[str, Any]] = {}
    for d in known_digests:
        entries = per_art[d]
        in_incumbent = (d in inc_active) if inc_active is not None else None
        deltas = [float(e["delta"]) for e in entries if e["delta"] is not None]
        best_delta = max(deltas) if deltas else None
        if any(e["adopted"] for e in entries) or bool(in_incumbent):
            status = "adopted"
        elif entries:
            status = "tested_rejected"
        else:
            status = "unused"
        summary[d] = {
            "status": status,
            "best_delta": best_delta,
            "candidates": entries,
            "in_incumbent": in_incumbent,
        }
    return summary


def model_artifacts_summary(
    view: Mapping[str, Any],
    *,
    harnesses: Mapping[str, Any] | None = None,
    trainer_paths: Mapping[str, str] | None = None,
    usage_map: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """Summarize Mode B standalone model artifacts, lineage, diagnostics, failures, and downstream adoption."""

    artifacts = [item for item in (view.get("model_artifacts") or ()) if isinstance(item, Mapping)]
    failures = [item for item in (view.get("model_train_failures") or ()) if isinstance(item, Mapping)]
    t_paths = {str(k).strip().lower(): str(v) for k, v in (trainer_paths or {}).items()}
    resolved_usage = (
        dict(usage_map)
        if usage_map is not None
        else _artifact_downstream_usage(view, artifacts, harnesses=harnesses)
    )
    name_by_digest: dict[str, str] = {}
    for art in artifacts:
        dig = str(art.get("artifact_digest") or art.get("digest") or "").strip().lower()
        if dig and art.get("name"):
            name_by_digest[dig] = str(art["name"])

    lines = [
        "# 独立训练模型制品汇总（Mode B）",
        "",
        "以下制品均严格仅在训练任务的 `calibration_fit_prefix` 上训练（绝不接触 `calibration_pre`、`calibration_uq`、"
        "封存期或留出任务），以无 pickle 安全格式存储；可在 `template/model_tools.json` 中通过 `artifacts` 声明，"
        "并在 `predictor.py` 中调用 `ecogym_models.predict_artifact(digest, ...)` 或 "
        "`ecogym_models.load_artifact_tensors(digest)` 复用。",
        "",
        "> **跨代自优化与消融指引**：迭代已有自定义制品时，先读取下方落盘的 `evidence/trainers/...` "
        "脚本与诊断/失败记录，调用 `train_standalone_model` 时传入 `parent_artifact_digest` 与 "
        "`optimization_note` 记录谱系；任何集成进模板的制品都须通过 `screen_templates` 与无制品基线消融，"
        "未产生净增益则从 `template/model_tools.json` 移除。",
        "",
    ]
    if not artifacts:
        lines.append(
            "（本运行尚未产出成功的独立训练模型制品；仅在经典/预训练/按任务现训工具仍存在跨任务结构性缺口时，"
            "再自主调用 `train_standalone_model`。）"
        )
    else:
        lines += [
            "| 代 | 名称 | 类型 | 训练器 | 制品摘要 | 权重文件 | 训练任务数 | 样本外 pre | 样本外 uq | "
            "状态 | 下游状态 | 最佳配对 Δ | 耗时(s) |",
            "|---:|---|---|---|---|---|---:|---:|---:|---|---|---:|---:|",
        ]
        omitted_arts = 0
        if len(artifacts) > MAX_MODEL_ARTIFACTS_ROWS:
            inc_indices = {
                idx
                for idx, art_item in enumerate(artifacts)
                if (
                    (d_key := str(art_item.get("artifact_digest") or art_item.get("digest") or "").strip().lower())
                    and (resolved_usage.get(d_key) or {}).get("in_incumbent") is True
                )
            }
            tail_budget = max(0, MAX_MODEL_ARTIFACTS_ROWS - len(inc_indices))
            non_inc = [idx for idx in range(len(artifacts)) if idx not in inc_indices]
            keep_indices = sorted(inc_indices | set(non_inc[-tail_budget:] if tail_budget > 0 else ()))
            shown_artifacts = [artifacts[idx] for idx in keep_indices]
            omitted_arts = len(artifacts) - len(shown_artifacts)
        else:
            shown_artifacts = artifacts
        for art in shown_artifacts:
            dig = str(art.get("artifact_digest") or art.get("digest") or "")
            dig_l = dig.strip().lower()
            metrics = art.get("metrics") if isinstance(art.get("metrics"), Mapping) else {}
            pre_s = _signed(metrics.get("calibration_pre_mean", art.get("pre_mean")), 4)
            uq_s = _signed(metrics.get("calibration_uq_mean", art.get("uq_mean")), 4)
            sec_v = finite_float(art.get("seconds"))
            sec_s = f"{sec_v:.1f}" if sec_v is not None else "–"
            train_tasks = art.get("train_tasks") or ()
            wf = str(art.get("weights_file") or "–")
            status_s = str(metrics.get("status") or art.get("status") or "ready")
            usage = resolved_usage.get(dig_l) or {"status": "unused", "best_delta": None}
            downstream_s = str(usage["status"])
            best_d_s = _signed(usage.get("best_delta"), 4)
            lines.append(
                f"| g{int(art.get('generation') or 0)} | `{art.get('name', '')}` | `{art.get('kind', '')}` | "
                f"`{art.get('trainer', '')}` | `{dig[:16]}` | `{wf}` | "
                f"{len(train_tasks)} | {pre_s} | {uq_s} | `{status_s}` | `{downstream_s}` | {best_d_s} | {sec_s} |"
            )
        if omitted_arts > 0:
            lines += [
                "",
                f"注：已保留在任使用中与最近 {len(shown_artifacts)} 个制品（另有较早 {omitted_arts} 个制品略去）。",
            ]
        lines.append("")
        recent_start = max(0, len(artifacts) - 12)
        detail_indices = sorted(
            set(range(recent_start, len(artifacts)))
            | {
                idx
                for idx, art_item in enumerate(artifacts)
                if (
                    (d_key := str(art_item.get("artifact_digest") or art_item.get("digest") or "").strip().lower())
                    and (resolved_usage.get(d_key) or {}).get("in_incumbent") is True
                )
            }
        )
        for idx in detail_indices:
            art = artifacts[idx]
            dig = str(art.get("artifact_digest") or art.get("digest") or "")
            dig_l = dig.strip().lower()
            if not dig:
                continue
            detail_bits = [f"完整 digest = `{dig}`"]
            if art.get("weights_file"):
                detail_bits.append(f"主权重 = `{art['weights_file']}`")
            extra_files = art.get("extra_files")
            if isinstance(extra_files, Mapping) and extra_files:
                detail_bits.append("附加文件 = " + ", ".join(f"`{k}`" for k in sorted(extra_files)[:8]))
            elif isinstance(extra_files, (list, tuple)) and extra_files:
                detail_bits.append("附加文件 = " + ", ".join(f"`{k}`" for k in extra_files[:8]))
            parent_dig = str(art.get("parent_artifact_digest") or "").strip().lower()
            if parent_dig:
                parent_name = name_by_digest.get(parent_dig) or next(
                    (nm for d_full, nm in name_by_digest.items() if d_full.startswith(parent_dig)),
                    "",
                )
                p_label = f"`{parent_dig[:16]}`" + (f" (`{parent_name}`)" if parent_name else "")
                detail_bits.append(f"父制品 = {p_label}")
            opt_note = " ".join(str(art.get("optimization_note") or "").split())
            if opt_note:
                detail_bits.append(f"优化说明 = {_clip(opt_note, 200)}")
            if dig_l in t_paths:
                detail_bits.append(f"训练脚本 = `{t_paths[dig_l]}`")
            detail_usage = resolved_usage.get(dig_l)
            if detail_usage is not None:
                u_status = str(detail_usage["status"])
                cands = detail_usage.get("candidates") or ()
                in_inc = detail_usage.get("in_incumbent")
                if cands:
                    cand_bits = []
                    for c in cands[:6]:
                        d_txt = f", Δ{_signed(c['delta'], 4)}" if c.get("delta") is not None else ""
                        cand_bits.append(f"`{c['label']}`({c['status']}{d_txt})")
                    more = f" 等 {len(cands)} 个候选" if len(cands) > 6 else ""
                    inc_tag = (
                        " [当前在任使用中]"
                        if in_inc is True
                        else (" [当前在任已移除]" if (u_status == "adopted" and in_inc is False) else "")
                    )
                    detail_bits.append(
                        f"下游状态 = `{u_status}`{inc_tag}（引用候选：" + "、".join(cand_bits) + f"{more}）"
                    )
                elif in_inc is True:
                    detail_bits.append(
                        f"下游状态 = `{u_status}` [当前在任使用中]（继承自在任版本，本轮尚无新增候选引用）"
                    )
                else:
                    detail_bits.append(f"下游状态 = `{u_status}`（尚无候选模板引用）")
            cfg_txt = _format_config_summary(art.get("config"))
            if cfg_txt:
                detail_bits.append(f"关键超参 = {cfg_txt}")
            diag_bits = _format_training_diagnostics(art.get("metrics"))
            detail_bits.extend(diag_bits)
            f_schema = art.get("feature_schema")
            if isinstance(f_schema, Mapping) and f_schema:
                fs_bits: list[str] = []
                if "channel_independent" in f_schema:
                    fs_bits.append(f"channel_independent={bool(f_schema['channel_independent'])}")
                s_tgts = f_schema.get("shared_targets")
                if isinstance(s_tgts, (list, tuple)) and s_tgts:
                    fs_bits.append("shared_targets=" + ",".join(f"`{c}`" for c in s_tgts[:8]))
                s_ex = f_schema.get("shared_exog")
                if isinstance(s_ex, (list, tuple)) and s_ex:
                    ex_tail = f"(+{len(s_ex) - 10})" if len(s_ex) > 10 else ""
                    fs_bits.append("shared_exog=" + ",".join(f"`{c}`" for c in s_ex[:10]) + ex_tail)
                if fs_bits:
                    detail_bits.append("特征契约 = " + "; ".join(fs_bits))
            tensor_schema = art.get("tensor_schema")
            if isinstance(tensor_schema, Mapping) and tensor_schema:
                t_desc = []
                for tk in sorted(tensor_schema)[:16]:
                    meta = tensor_schema[tk]
                    if isinstance(meta, Mapping):
                        sh = meta.get("shape")
                        dt = meta.get("dtype") or ""
                        t_desc.append(f"`{tk}`{sh}{(':' + str(dt)) if dt else ''}")
                    else:
                        t_desc.append(f"`{tk}`")
                suffix = f" (+{len(tensor_schema) - 16} more)" if len(tensor_schema) > 16 else ""
                detail_bits.append("张量键/shape = " + ", ".join(t_desc) + suffix)
            lines.append(
                f"- `{art.get('name', 'artifact')}` (`{art.get('trainer', '')}`, `{art.get('kind', '')}`): "
                + "；".join(detail_bits)
            )

    if failures:
        lines += [
            "",
            "## 近期失败/超时训练记录（避坑记忆）",
            "",
            "以下 `train_standalone_model` 尝试曾失败或超时（宿主已自动回滚训练配额）；"
            "切勿在未修复根因的情况下重复相同脚本或超参配置。",
            "",
            "| 代 | 名称 | 类型 | 训练器 | 父制品 | 优化说明 | 耗时(s) | 失败/超时原因 |",
            "|---:|---|---|---|---|---|---:|---|",
        ]
        for fail in failures[-12:]:
            gen = int(fail.get("generation") or 0)
            p_dig = str(fail.get("parent_artifact_digest") or "").strip().lower()
            p_cell = f"`{p_dig[:12]}`" if p_dig else "–"
            opt_raw = _clip(str(fail.get("optimization_note") or ""), 60).replace("|", "/").replace("\n", " ")
            cfg_raw = _format_config_summary(fail.get("config"), limit=5)
            if opt_raw and cfg_raw:
                opt_cell = f"{opt_raw} ({cfg_raw})"
            elif opt_raw:
                opt_cell = opt_raw
            elif cfg_raw:
                opt_cell = cfg_raw
            else:
                opt_cell = "–"
            sec_v = finite_float(fail.get("seconds"))
            sec_s = f"{sec_v:.1f}" if sec_v is not None else "–"
            err_txt = _clip(str(fail.get("error") or "unknown error"), 180).replace("|", "/").replace("\n", " ")
            if fail.get("timed_out"):
                err_txt = f"⏱ 超时：{err_txt}"
            lines.append(
                f"| g{gen} | `{fail.get('name', '')}` | `{fail.get('kind', '')}` | "
                f"`{fail.get('trainer', '')}` | {p_cell} | {opt_cell} | {sec_s} | {err_txt} |"
            )

    return _bound_utf8_markdown("\n".join(lines).rstrip() + "\n", MAX_MODEL_ARTIFACTS_BYTES)


def _load_harness_module_manifests(harness_root: Path | None) -> list[dict[str, Any]]:
    """Read ``<harness_root>/modules/<id>/module.toml`` manifests using stdlib ``tomllib`` (zero circular imports)."""

    if harness_root is None:
        return []
    root = Path(harness_root)
    mods_dir = root / "modules"
    if mods_dir.is_symlink() or not mods_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for entry in sorted(mods_dir.iterdir(), key=lambda p: p.name):
        if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
            continue
        toml_path = entry / "module.toml"
        if toml_path.is_symlink() or not toml_path.is_file():
            continue
        try:
            raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        attr = raw.get("attribution") if isinstance(raw.get("attribution"), Mapping) else {}
        contract = raw.get("contract") if isinstance(raw.get("contract"), Mapping) else {}
        mod_id = str(raw.get("id") or entry.name).strip() or entry.name
        items.append({
            "id": mod_id,
            "version": int(raw.get("version") or 1),
            "kind": str(raw.get("kind") or "rule_engine").strip(),
            "scope": str(raw.get("scope") or "shared").strip(),
            "summary": str(raw.get("summary") or "").strip(),
            "entrypoint": str(raw.get("entrypoint") or "impl:run").strip(),
            "root_cause_class": str(attr.get("root_cause_class") or "").strip(),
            "mechanism": str(attr.get("mechanism") or "").strip(),
            "generalization_scope": str(attr.get("generalization_scope") or "").strip(),
            "why_not_patch": str(attr.get("why_not_patch") or "").strip(),
            "evidence_refs": [str(x).strip() for x in (attr.get("evidence_refs") or ()) if str(x).strip()],
            "deterministic": bool(contract.get("deterministic", True)),
            "causal": bool(contract.get("causal", True)),
        })
    return items


def _collect_episode_module_telemetry(
    episode_telemetry: Sequence[Mapping[str, object]],
) -> tuple[int, int, dict[str, int], dict[str, int], dict[str, int]]:
    """Aggregate runtime call, error, and predictor usage counts across episode telemetry payloads.

    Separately counts inner-agent episodes (where ``agent_tool`` / ``audit_rule`` modules can fire)
    and fast-track template evaluations (where only ``predictor`` / ``shared`` usage is observable).
    """

    agent_observed = 0
    fast_track_observed = 0
    calls: dict[str, int] = {}
    errors: dict[str, int] = {}
    pred_uses: dict[str, int] = {}

    for item in episode_telemetry or ():
        if not isinstance(item, Mapping):
            continue
        payload: Mapping[str, Any] | None = None
        if isinstance(item.get("module_telemetry"), Mapping):
            payload = item["module_telemetry"]
        elif isinstance(item.get("finished"), Mapping) and isinstance(
            item["finished"].get("module_telemetry"), Mapping
        ):
            payload = item["finished"]["module_telemetry"]
        elif any(k in item for k in ("calls", "errors", "predictor_modules_used", "available")):
            payload = item
        if payload is None:
            continue
        is_fast_track = bool(item.get("fast_track") or payload.get("fast_track"))
        if is_fast_track:
            fast_track_observed += 1
        else:
            agent_observed += 1
        raw_calls = payload.get("calls")
        if isinstance(raw_calls, Mapping):
            for mid, cnt in raw_calls.items():
                if isinstance(cnt, (int, float)) and not isinstance(cnt, bool) and int(cnt) > 0:
                    calls[str(mid)] = calls.get(str(mid), 0) + int(cnt)
        raw_errs = payload.get("errors")
        if isinstance(raw_errs, Mapping):
            for mid, cnt in raw_errs.items():
                if isinstance(cnt, (int, float)) and not isinstance(cnt, bool) and int(cnt) > 0:
                    errors[str(mid)] = errors.get(str(mid), 0) + int(cnt)
        raw_pred = payload.get("predictor_modules_used")
        if isinstance(raw_pred, Mapping):
            for mid, val in raw_pred.items():
                inc = 1 if isinstance(val, bool) and val else (
                    int(val) if isinstance(val, (int, float)) and not isinstance(val, bool) and int(val) > 0 else 0
                )
                if inc > 0:
                    pred_uses[str(mid)] = pred_uses.get(str(mid), 0) + inc
        elif isinstance(raw_pred, (list, tuple, set, frozenset)):
            for mid in raw_pred:
                s_mid = str(mid).strip()
                if s_mid:
                    pred_uses[s_mid] = pred_uses.get(s_mid, 0) + 1
    return agent_observed, fast_track_observed, calls, errors, pred_uses


def render_modules_starter_guide() -> str:
    """Render a compact starter guide for ``evidence/modules.md`` when incumbent has 0 modules yet."""

    enum_ref = format_attribution_enum_reference()
    kinds_ref = " | ".join(MODULE_KINDS)
    return "\n".join([
        "# Mode A 能力模块起步指南（当前在任 0 个模块）",
        "",
        "当 `predictor.py` 趋于复杂（≥500 行）或出现可跨任务复用的确定性规则/清洗/漂移门控/校准原语时，"
        "可调用 `scaffold_module` 生成 `modules/<id>/{module.toml, impl.py, contract_test.py}`。"
        '**使用 `scope = "predictor"` 可保留快速通道（fast-track）速度**，'
        "并通过 `harness_modules` 自动挂载给预测器。",
        "",
        "## `pareto_modularize` 非劣化模块化采纳通道（≥500 行自动解锁）",
        "",
        "- 当在任 `template/predictor.py` 达到 **≥ 500 行** 时，若候选通过新增已校验且被导入调用的 "
        '`scope = "predictor"` 模块将 `template/predictor.py` 精简 **≥ 15% 行数（或抽离 ≥ 100 行）**，'
        "且通过全部硬门控（探针/诊断/单任务回归）并满足非劣化要求"
        "（`mean_delta >= -0.001`、`ci_lo >= -0.002`），**即使主指标 `Δ ≈ 0` 也可走 `pareto_modularize` 通道采纳**"
        "（rank 1，严格低于 `improved`，同时保留自动快速通道）；"
        "且当多个 `improved` 候选打平（`|Δ差| <= 0.001`）时优先采纳含已验活跃 `modules/` 的候选。",
        "",
        "## 最小 `ecogym.module/1` 清单示例（`module.toml`）",
        "",
        "```toml",
        'schema = "ecogym.module/1"',
        'id = "my_rule"',
        "version = 1",
        f'kind = "rule_engine"  # {kinds_ref}',
        'scope = "predictor"   # predictor（保快通道）| agent_tool | shared | audit_rule',
        'summary = "通用跨任务确定性规则"',
        'entrypoint = "impl:run"',
        "timeout_ms = 2000",
        "[contract]",
        'inputs = "x"',
        'outputs = "y"',
        "deterministic = true",
        "causal = true",
        "domain_agnostic = true",
        "[attribution]",
        'root_cause_class = "nonstationarity_drift"',
        'mechanism = "跨任务共性机理"',
        'generalization_scope = "任意满足可观测统计条件的任务"',
        'why_not_patch = "仅依赖角色元数据与无量纲统计量，换列名不变"',
        "```",
        "",
        "## 提案与模块归因合法枚举（SSoT）",
        "",
        enum_ref,
        "",
    ])


def render_modules_evidence(
    harness_root: Path | None,
    *,
    episode_telemetry: Sequence[Mapping[str, object]] = (),
) -> str:
    """Render ``evidence/modules.md`` summarizing Mode A capability modules and runtime usage telemetry.

    When ``harness_root`` has no ``modules/`` manifests yet (or is ``None``), returns the compact
    starter guide (``render_modules_starter_guide()``) so evolvers always have exact ``ecogym.module/1``
    schema and canonical attribution enum docs on hand.
    """

    manifests = _load_harness_module_manifests(harness_root) if harness_root is not None else []
    if not manifests:
        return render_modules_starter_guide()
    agent_eps, ft_eps, calls_by_id, errors_by_id, pred_uses_by_id = _collect_episode_module_telemetry(
        episode_telemetry
    )
    observed_eps = agent_eps + ft_eps

    active_ids: list[str] = []
    unused_ids: list[str] = []
    errored_ids: list[str] = []
    rows: list[str] = []
    for mod in manifests:
        mid = mod["id"]
        scope = str(mod.get("scope") or "")
        c_cnt = calls_by_id.get(mid, 0)
        p_cnt = pred_uses_by_id.get(mid, 0)
        e_cnt = errors_by_id.get(mid, 0)
        if e_cnt > 0:
            status = "⚠ 有报错（需排查修复）"
            errored_ids.append(mid)
        elif (c_cnt + p_cnt) > 0:
            status = "活跃使用"
            active_ids.append(mid)
        elif scope in ("agent_tool", "audit_rule"):
            if agent_eps > 0:
                status = "⚠ 零调用（候选精简/退役）"
                unused_ids.append(mid)
            elif ft_eps > 0:
                status = "待内层 episode 观测"
            else:
                status = "待观测"
        elif observed_eps > 0:
            status = "⚠ 零调用（候选精简/退役）"
            unused_ids.append(mid)
        else:
            status = "待观测"
        rc_cell = f"`{mod['root_cause_class']}`" if mod["root_cause_class"] else "–"
        rows.append(
            f"| `{mid}` | `{mod['kind']}` | `{mod['scope']}` | v{mod['version']} | "
            f"{rc_cell} | {c_cnt} / {p_cnt} / {e_cnt} | {status} |"
        )

    if agent_eps > 0 and ft_eps > 0:
        obs_summary = (
            f"（已观测 {agent_eps} 个内层回合 + {ft_eps} 个快通道评测："
            f"活跃 {len(active_ids)}、零调用 {len(unused_ids)}、报错 {len(errored_ids)}）。"
        )
    elif agent_eps > 0:
        obs_summary = (
            f"（已观测 {agent_eps} 个回合：活跃 {len(active_ids)}、"
            f"零调用 {len(unused_ids)}、报错 {len(errored_ids)}）。"
        )
    elif ft_eps > 0:
        obs_summary = (
            f"（已观测 {ft_eps} 个快通道模板评测，尚无内层 episode 遥测："
            f"活跃 {len(active_ids)}、零调用 {len(unused_ids)}、报错 {len(errored_ids)}）。"
        )
    else:
        obs_summary = "（尚无回合运行遥测）。"

    lines = [
        "# Mode A 能力模块清单与使用遥测（`modules/`）",
        "",
        f"当前在任 Harness 挂载 **{len(manifests)}** 个代码规则/功能模块{obs_summary}",
        "",
        "| 模块 ID | 类型 (`kind`) | 作用域 (`scope`) | 版本 | 根因类别 | 工具调用 / 预测使用 / 报错 | 状态 |",
        "|---|---|---|---|---|---:|---|",
        *rows,
        "",
        "## 模块根因归因与泛化契约",
        "",
    ]
    for mod in manifests:
        mod_hdr = f"- **`{mod['id']}`**（`{mod['kind']}` / `{mod['scope']}` / v{mod['version']}）"
        lines.append(f"{mod_hdr}：{mod['summary'] or '–'}")
        if mod["mechanism"]:
            lines.append(f"  - 根因机制：{mod['mechanism']}")
        if mod["generalization_scope"]:
            lines.append(f"  - 泛化工况：{mod['generalization_scope']}")
        if mod["why_not_patch"]:
            lines.append(f"  - 反补丁依据：{mod['why_not_patch']}")
    lines.append("")
    lines.append(
        "> 提示：当在任 `template/predictor.py` ≥ 500 行时，继续将可复用确定性逻辑抽离至已校验且被导入的 "
        "`scope = \"predictor\"` 模块并精简 `predictor.py >= 15%` 行数（或抽离 `>= 100` 行），即使 `Δ ≈ 0` 也可触发 "
        "`pareto_modularize` 非劣化采纳通道（rank 1，严格低于 `improved`，保留快速通道）；"
        "多个 `improved` 候选接近打平（`|Δ差| <= 0.001`）时优先采纳含已验活跃 `modules/` 的候选。"
    )
    lines.append("")
    if errored_ids or unused_ids:
        lines.append("## 维护建议")
        lines.append("")
        if errored_ids:
            lines.append(
                f"- **优先修复报错模块**：{'、'.join(f'`{m}`' for m in errored_ids)} 在内循环运行期间报错，"
                "请先定位根因修复其契约测试与边界处理。"
            )
        if unused_ids:
            lines.append(
                f"- **清理死重模块**：{'、'.join(f'`{m}`' for m in unused_ids)} 在最近 {observed_eps} 个回合内"
                "工具调用与预测使用均为 0；如确认无效请从 `modules/` 退役或完善挂载说明。"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_evidence(target: Path, *, ledger: Ledger, view: dict[str, Any], tasks: Sequence[str],
                   names: dict[str, str], expert_text: str = "",
                   ensembles: dict[str, dict[str, dict[str, Any]]] | None = None,
                   archived: Mapping[str, Any] | None = None,
                   prior: Sequence[dict[str, Any]] | None = None,
                   incumbent: Any = None,
                   target_count: int = 0,
                   local_evals: Mapping[str, Any] | None = None,
                   season_by_task: Mapping[str, int] | None = None,
                   task_steps: Mapping[str, str] | None = None,
                   data_atlas_md: str = "",
                   diversity: Mapping[str, Any] | None = None,
                   task_groups: Mapping[str, str] | None = None,
                   experience_artifacts: Mapping[str, Any] | None = None,
                   artifact_store: ArtifactStore | None = None) -> dict[str, Any]:
    """Write ``overview.md``, ``triage.md``, ``innovations.md``, ``archive.md``, ``lessons.md``, ``contrasts.md``,
    ``attribution_ledger.md``, ``lineage_chain.md``, ``trial_journal.md``, ``experience_bank.md``, ``expert.md``,
    ``prior_runs.md`` and one folder per episode."""

    harness_map: dict[str, Any] = {}
    if incumbent is not None and getattr(incumbent, "digest", None):
        harness_map[str(incumbent.digest)] = incumbent
    for item in (archived or {}).values():
        if getattr(item, "digest", None):
            harness_map[str(item.digest)] = item
    archived = _archived(archived)

    target.mkdir(parents=True, exist_ok=True)
    roles: dict[str, str] = {}
    ep_generations: dict[str, int] = {}
    ep_harnesses: dict[str, str] = {}
    done_rounds = _completed_rounds(view)
    for round_ in done_rounds:
        gen = int(round_.get("generation") or 0)
        for stage in round_.get("relay_stages") or ():
            for item in stage.get("episodes") or ():
                if not item.get("episode") or item.get("fast_track"):
                    continue
                role = "在任" if item["role"] == "incumbent" else f"接力候选 {item.get('candidate')}"
                roles[item["episode"]] = f"第 {gen} 代接力阶段 {stage.get('stage')}，{role}"
                ep_generations[item["episode"]] = gen
                if item.get("harness"):
                    ep_harnesses[item["episode"]] = str(item["harness"])
        for item in round_["episodes"]:
            # no episode: it raised before it could start. A fast-track entry (``fast:``) judged a template
            # without an agent and has no events. A same-run reused entry belongs to its original generation,
            # whereas prior-run Gen-0 imports (reused_from_run) must be materialized cleanly for Gen 1 evidence.
            if not item.get("episode") or item.get("fast_track") or is_same_run_reuse(item):
                continue
            role = "在任" if item["role"] == "incumbent" else f"候选 {item.get('candidate')}"
            roles.setdefault(item["episode"], f"第 {gen} 代，{role}")
            ep_generations.setdefault(item["episode"], gen)
            if item.get("harness"):
                ep_harnesses.setdefault(item["episode"], str(item["harness"]))
    for rp in view.get("voi_reprobes") or ():
        if not isinstance(rp, Mapping):
            continue
        rp_gen = int(rp.get("generation") or 0)
        rp_inc = str(rp.get("incumbent") or "").strip()
        for ep_item in rp.get("episodes") or ():
            if not isinstance(ep_item, Mapping):
                continue
            ep_id = str(ep_item.get("episode") or "").strip()
            if not ep_id or ep_item.get("fast_track"):
                continue
            roles.setdefault(ep_id, f"第 {rp_gen} 代在任 VOI 复测")
            ep_generations.setdefault(ep_id, rp_gen)
            ep_h = str(ep_item.get("harness") or rp_inc).strip()
            if ep_h:
                ep_harnesses.setdefault(ep_id, ep_h)
        td_map = rp.get("task_details")
        if isinstance(td_map, Mapping):
            for detail in td_map.values():
                if not isinstance(detail, Mapping):
                    continue
                ep_id = str(detail.get("episode") or "").strip()
                if not ep_id:
                    continue
                roles.setdefault(ep_id, f"第 {rp_gen} 代在任 VOI 复测")
                ep_generations.setdefault(ep_id, rp_gen)
                if rp_inc:
                    ep_harnesses.setdefault(ep_id, rp_inc)
    # a round names every attempt it made, and a ledger can lose an episode's events (on 2026-11-30 the live one
    # had been rewritten without them): an episode with no events of its own has nothing to show
    recorded = ledger.events_by_runs(list(roles))
    records = {episode: fold_episode(events) for episode, events in recorded.items()
               if events and events[0].kind == "episode_started"}
    # Single-pass shared computations reused across materialization, archive, triage, lessons, and contrasts.
    shared_contrast_pairs = contrast_pairs(view, records)
    shared_intel = _collect_archive_task_cell_intel(view, records)
    # Bound expensive tarball/gzip materialization to O(1) across long multi-generation runs:
    # always materialize all episodes when <= MAX_MATERIALIZED_EPISODES, otherwise prioritize the
    # active + latest MAX_MATERIALIZED_ROUNDS generations and current incumbent/frontier harnesses.
    finished_gens = sorted({int(r.get("generation") or 0) for r in done_rounds})
    recent_gens = set(finished_gens[-MAX_MATERIALIZED_ROUNDS:]) | {
        int(r.get("generation") or 0) for r in view["rounds"] if not r.get("finished")
    }
    priority_harnesses = {
        str(h) for h in (
            view.get("incumbent"),
            *(f.get("digest") for f in (view.get("frontier") or ()) if isinstance(f, Mapping)),
        ) if h
    }
    tpl_scores = _template_score_map(view, records)
    if len(records) <= MAX_MATERIALIZED_EPISODES:
        materialize_set = set(records)
    else:
        ordered_eps = sorted(
            records.keys(),
            key=lambda ep: (
                ep_generations.get(ep, 0) in recent_gens,
                str((records[ep].get("harness") or {}).get("digest") or "") in priority_harnesses,
                ep_generations.get(ep, 0),
                ep,
            ),
            reverse=True,
        )
        materialize_set = set(ordered_eps[:MAX_MATERIALIZED_EPISODES])
        pre_scored_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
        pre_seen: set[str] = set()
        for round_ in done_rounds:
            round_eps = list(round_.get("episodes") or ())
            for st in round_.get("relay_stages") or ():
                round_eps.extend(st.get("episodes") or ())
            for item in round_eps:
                ep_id = item.get("episode")
                if not ep_id or ep_id in pre_seen or item.get("fast_track") or is_same_run_reuse(item):
                    continue
                rec = records.get(ep_id)
                if rec is None:
                    continue
                pre_seen.add(ep_id)
                sc = rec.get("scored") or {}
                if (
                    item.get("status") in SCORED_STATUSES
                    and isinstance(sc.get("score"), (int, float))
                    and _entry_scored_usable(item, sc)
                ):
                    pre_scored_items.append((item, rec))
        inc_dig_mat, seed_dig_mat, inc_tpl_mat = _extract_incumbent_seed_tpl_context(view, tpl_scores)
        for disc in _extract_verified_inner_discoveries(
            pre_scored_items,
            tpl_scores,
            names,
            incumbent_digest=inc_dig_mat or None,
            seed_digest=seed_dig_mat or None,
            incumbent_template_scores=inc_tpl_mat or None,
        ):
            if disc["episode"] in records:
                materialize_set.add(disc["episode"])
        for voi_row in collect_positive_voi_reprobe_episodes(
            view, records, names, template_scores=tpl_scores
        ):
            ep_id = str(voi_row.get("episode") or "")
            if ep_id and ep_id in records:
                materialize_set.add(ep_id)
        for _gap, _h, _t, ordered in shared_contrast_pairs[:CONTRAST_PAIRS]:
            for ep_rec in (ordered[-1], ordered[0]):
                ep_id = ep_rec.get("episode")
                if ep_id in records:
                    materialize_set.add(ep_id)

    episodes_dir = target / "episodes"
    programs: dict[str, dict[str, bytes]] = {}
    transcripts_by_ep: dict[str, str] = {}
    innovation_entries: list[dict[str, Any]] = []
    transcripts = 0
    for episode, record in records.items():
        ep_slug = episode.replace(":", "-")
        folder = episodes_dir / ep_slug
        folder.mkdir(parents=True, exist_ok=True)
        is_mat = episode in materialize_set
        (folder / "summary.md").write_text(
            episode_summary(record, role=roles[episode], materialized=is_mat),
            encoding="utf-8",
        )
        if not is_mat:
            programs[episode] = {}
            continue
        trajectory = Path(((record.get("finished") or {}).get("trajectory") or {}).get("dir", ""))
        scored = record.get("scored") or {}
        ep_h_dig = str(
            ((record.get("harness") or {}) if isinstance(record.get("harness"), Mapping) else {}).get("digest")
            or ep_harnesses.get(episode)
            or ""
        ).strip()
        ep_h_obj = harness_map.get(ep_h_dig)
        ep_h_root = getattr(ep_h_obj, "root", None) if ep_h_obj is not None else None
        ep_mods_dir = (
            ep_h_root / "modules"
            if isinstance(ep_h_root, Path)
            and (ep_h_root / "modules").is_dir()
            and not (ep_h_root / "modules").is_symlink()
            else None
        )
        try:
            if ep_mods_dir is not None:
                programs[episode] = submission_files(trajectory, scored, harness_modules_dir=ep_mods_dir)
            else:
                programs[episode] = submission_files(trajectory, scored)
        except (OSError, EOFError, tarfile.TarError, zipfile.BadZipFile):
            programs[episode] = {}
        for relative, data in programs[episode].items():
            path = folder / "submission" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        # Harvest stepping-stone innovations: both sub-threshold attempts (when scored on start) and winning
        # replacements (diffed against the starting template) so the evolver never misses inner-loop code discoveries.
        fallback_note = next(
            (str(n.get("text") or "").strip() for n in (record.get("notes") or ())
             if n.get("kind") in ("finding", "lesson") and str(n.get("text") or "").strip()),
            "",
        )
        if trajectory.name and scored.get("start"):
            try:
                meta, attempt_data = best_attempt_program(trajectory, record)
            except (OSError, EOFError, tarfile.TarError, zipfile.BadZipFile):
                meta, attempt_data = None, {}
            if meta and attempt_data and attempt_data != programs[episode]:
                for relative, data in attempt_data.items():
                    path = folder / "best_attempt" / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                diff_text = program_diff(programs[episode], attempt_data, limit=12_000,
                                         from_label="start", to_label="best_attempt")
                (folder / "best_attempt.diff").write_text(diff_text, encoding="utf-8")
                innovation_entries.append({
                    "episode": episode,
                    "generation": ep_generations.get(episode, 0),
                    "role": roles[episode],
                    "task_id": record["task_id"],
                    "code_dir": f"episodes/{ep_slug}/best_attempt/",
                    "diff_path": f"episodes/{ep_slug}/best_attempt.diff",
                    "diff": diff_text,
                    "fallback_note": fallback_note,
                    "hidden_delta": None,
                    **meta,
                })
        elif (trajectory.name and (not scored.get("auto") or scored.get("auto_ratchet"))
              and scored.get("n") is not None and programs[episode]):
            try:
                start_data = attempt_files(trajectory, "submissions", "start")
            except (OSError, EOFError, tarfile.TarError, zipfile.BadZipFile):
                start_data = {}
            if start_data and start_data != programs[episode]:
                source_pool = (
                    (record.get("evaluations") or ())
                    if scored.get("auto_ratchet")
                    else (record.get("submissions") or ())
                )
                sub_rec = next(
                    (s for s in source_pool if s.get("n") == scored.get("n")),
                    None,
                )
                sel = (sub_rec or {}).get("local_selection") or {}
                local_d = sel.get("delta")
                if not isinstance(local_d, (int, float)):
                    s_loc = ((record.get("start") or {}).get("local") or {}).get("score")
                    c_loc = _scored_local(record)
                    local_d = (float(c_loc) - float(s_loc)) if (
                        isinstance(c_loc, (int, float)) and isinstance(s_loc, (int, float))
                    ) else None
                windows = sel.get("windows") or ()
                win_deltas = [float(w["delta"]) for w in windows if isinstance(w.get("delta"), (int, float))]
                win_wins = sum(1 for d in win_deltas if d > 0.0)
                if isinstance(local_d, (int, float)) and local_d >= 0.001:
                    diff_text = program_diff(start_data, programs[episode], limit=12_000,
                                             from_label="start", to_label="submission")
                    (folder / "submission.diff").write_text(diff_text, encoding="utf-8")
                    hid_score = scored.get("score")
                    loc_score = _scored_local(record)
                    h_dig = str((record.get("harness") or {}).get("digest") or ep_harnesses.get(episode) or "")
                    tid = str(record.get("task_id") or "")
                    tpl_score = tpl_scores.get((h_dig, tid))
                    hid_usable = (
                        score_usable(scored.get("status"), scored.get("rejudged"))
                        and isinstance(hid_score, (int, float))
                        and not isinstance(hid_score, bool)
                        and is_finite(hid_score)
                    )
                    not_overfit = not (
                        hid_usable
                        and isinstance(loc_score, (int, float))
                        and not isinstance(loc_score, bool)
                        and is_finite(loc_score)
                        and (float(loc_score) - float(hid_score)) > OVERFIT_GAP
                    )
                    not_hidden_reg = tpl_score is None or (
                        hid_usable and float(hid_score) >= float(tpl_score) - 0.005
                    )
                    # Only promote replacing submissions that have usable finite hidden scores, did not
                    # severely collapse vs local, and did not regress against the hidden template baseline.
                    if hid_usable and not_overfit and not_hidden_reg:
                        innovation_entries.append({
                            "episode": episode,
                            "generation": ep_generations.get(episode, 0),
                            "role": roles[episode],
                            "task_id": record["task_id"],
                            "code_dir": f"episodes/{ep_slug}/submission/",
                            "diff_path": f"episodes/{ep_slug}/submission.diff",
                            "diff": diff_text,
                            "digest": scored.get("digest"),
                            "n": scored.get("n"),
                            "delta": float(local_d),
                            "window_wins": win_wins,
                            "window_count": len(win_deltas),
                            "pre_delta": sel.get("pre_delta"),
                            "note": str((sub_rec or {}).get("note") or "").strip(),
                            "fallback_note": fallback_note,
                            "hidden_delta": float(hid_score),
                        })
        try:
            text = transcript(record, role=roles[episode])
        except (OSError, EOFError, tarfile.TarError, zipfile.BadZipFile):
            text = ""
        if text:
            (folder / "transcript.md").write_text(text, encoding="utf-8")
            transcripts_by_ep[episode] = text
            transcripts += 1
    prior_list = related_runs(ledger, view) if prior is None else list(prior)
    if len(innovation_entries) < INNOVATION_MAX_ITEMS and prior_list:
        seen_digs = {str(item.get("digest") or "") for item in innovation_entries if item.get("digest")}
        innovation_entries.extend(
            _harvest_prior_innovations(
                target,
                ledger=ledger,
                prior=prior_list,
                tasks=tasks,
                existing_digests=seen_digs,
                limit=INNOVATION_MAX_ITEMS - len(innovation_entries),
            )
        )
    inc_root_path = getattr(incumbent, "root", None) if incumbent is not None else None
    inc_digest_str = str(getattr(incumbent, "digest", "") or view.get("incumbent") or "").strip()
    ep_mod_telemetry: list[Mapping[str, object]] = []
    seen_tel_eps: set[str] = set()
    for ep_id, rec in records.items():
        if not isinstance(rec, Mapping):
            continue
        rec_h = str(
            ((rec.get("harness") or {}) if isinstance(rec.get("harness"), Mapping) else {}).get("digest")
            or ep_harnesses.get(ep_id)
            or ""
        ).strip()
        if inc_digest_str and rec_h != inc_digest_str:
            continue
        if (
            isinstance(rec.get("module_telemetry"), Mapping)
            or (
                isinstance(rec.get("finished"), Mapping)
                and isinstance(rec["finished"].get("module_telemetry"), Mapping)
            )
        ):
            ep_mod_telemetry.append(rec)
            seen_tel_eps.add(ep_id)
    for round_ in done_rounds:
        for item in round_episodes(round_):
            ep_id = str(item.get("episode") or "")
            if ep_id and ep_id in seen_tel_eps:
                continue
            item_h = str(item.get("harness") or "").strip()
            if inc_digest_str and item_h != inc_digest_str:
                continue
            if isinstance(item.get("module_telemetry"), Mapping):
                if item.get("fast_track"):
                    mt_copy = dict(item["module_telemetry"])
                    mt_copy.setdefault("fast_track", True)
                    ep_mod_telemetry.append({**item, "module_telemetry": mt_copy})
                else:
                    ep_mod_telemetry.append(item)
                if ep_id:
                    seen_tel_eps.add(ep_id)
    modules_manifests = _load_harness_module_manifests(Path(inc_root_path)) if inc_root_path is not None else []
    modules_md = render_modules_evidence(
        Path(inc_root_path) if inc_root_path is not None else None,
        episode_telemetry=ep_mod_telemetry,
    )
    if modules_md:
        (target / "modules.md").write_text(modules_md, encoding="utf-8")

    record = lineage(view, prior_list)
    modules_overview_note = (
        f"\n> Mode A 能力模块：当前在任 Harness 挂载了 {len(modules_manifests)} 个可复用代码模块"
        "（详见 `evidence/modules.md`）。\n"
        if modules_manifests
        else ""
    )
    overview_md = _bound_utf8_markdown(
        overview(view, records, tasks, names, ensembles)
        + modules_overview_note
        + (f"\n{record}" if record else ""),
        MAX_OVERVIEW_BYTES,
    )
    (target / "overview.md").write_text(overview_md, encoding="utf-8")
    triage_md = triage(
        view, records, names, harnesses=harness_map, transcripts_by_ep=transcripts_by_ep,
        target_count=target_count, local_evals=local_evals, season_by_task=season_by_task,
        task_steps=task_steps, template_scores=tpl_scores, innovation_entries=innovation_entries,
        intel=shared_intel,
    )
    if innovation_entries:
        triage_md = _bound_utf8_markdown(
            triage_md
            + f"\n## 4. 内循环踏脚石代码池（{len(innovation_entries)} 处待跨任务验证改动）\n\n"
            "已自动提取未跨过单回合替换门槛但本地多窗口一致为正的内循环代码 Diff，汇总于 `evidence/innovations.md`。"
            "请务必在修改模板前先查看该文件，避免重复空调旧标量权重。\n",
            MAX_TRIAGE_BYTES,
        )
    (target / "triage.md").write_text(triage_md, encoding="utf-8")
    if data_atlas_md.strip():
        (target / "data_atlas.md").write_text(data_atlas_md, encoding="utf-8")
    (target / "innovations.md").write_text(innovations(innovation_entries), encoding="utf-8")
    (target / "archive.md").write_text(
        archive(view, archived, records=records, intel=shared_intel),
        encoding="utf-8",
    )
    (target / "lessons.md").write_text(
        lessons(
            records.values(),
            names,
            transcripts_by_ep=transcripts_by_ep,
            template_scores=tpl_scores,
            candidate_regressions=shared_intel["cand_regressions_by_digest"],
            materialized=materialize_set,
        ),
        encoding="utf-8",
    )
    (target / "contrasts.md").write_text(
        contrasts(
            view,
            records,
            names,
            programs,
            materialized=transcripts_by_ep,
            pairs=shared_contrast_pairs,
        ),
        encoding="utf-8",
    )
    harness_templates = {
        dig: Path(h.root) / "template"
        for dig, h in harness_map.items()
        if getattr(h, "root", None) is not None and (Path(h.root) / "template").is_dir()
    }
    exp = (
        dict(experience_artifacts)
        if experience_artifacts is not None
        else build_experience_artifacts(
            view,
            prior=prior_list,
            task_groups=task_groups,
            diversity=diversity,
            harness_templates=harness_templates or None,
        )
    )
    if exp.get("attribution_md"):
        (target / "attribution_ledger.md").write_text(str(exp["attribution_md"]), encoding="utf-8")
    if exp.get("lineage_md"):
        (target / "lineage_chain.md").write_text(str(exp["lineage_md"]), encoding="utf-8")
    if exp.get("trial_journal_md"):
        (target / "trial_journal.md").write_text(str(exp["trial_journal_md"]), encoding="utf-8")
    if exp.get("experience_bank_md"):
        (target / "experience_bank.md").write_text(str(exp["experience_bank_md"]), encoding="utf-8")
    if expert_text.strip():
        (target / "expert.md").write_text(expert_text, encoding="utf-8")
    if earlier := prior_runs(ledger, view, prior_list, archived):
        (target / "prior_runs.md").write_text(earlier, encoding="utf-8")
    has_model_artifacts_file = bool(
        (view.get("config") or {}).get("model_tools_enabled", False)
        or view.get("model_artifacts")
        or view.get("model_train_failures")
    )
    trainer_paths: dict[str, str] = {}
    if has_model_artifacts_file:
        raw_model_arts = [item for item in (view.get("model_artifacts") or ()) if isinstance(item, Mapping)]
        inc_usage = _artifact_downstream_usage(view, raw_model_arts, harnesses=harness_map)
        inc_priority = [d for d, info in inc_usage.items() if info.get("in_incumbent") is True]
        trainer_paths = _materialize_trainer_scripts(
            target,
            view,
            tasks=tasks,
            artifact_store=artifact_store,
            priority_digests=inc_priority,
        )
        (target / "model_artifacts.md").write_text(
            model_artifacts_summary(
                view,
                harnesses=harness_map,
                trainer_paths=trainer_paths,
                usage_map=inc_usage,
            ),
            encoding="utf-8",
        )
    widest = None  # the widest contrast whose two sessions are both on file (best first): a follow-up reads them
    inc_dig_w, seed_dig_w, _ = _extract_incumbent_seed_tpl_context(view, tpl_scores)
    inc_active_w = bool(inc_dig_w and seed_dig_w and inc_dig_w != seed_dig_w)
    for _, h_dig, _, ordered in shared_contrast_pairs:
        if inc_active_w and h_dig == seed_dig_w:
            continue
        files = [f"episodes/{record['episode'].replace(':', '-')}/transcript.md"
                 for record in (ordered[-1], ordered[0])]
        if all((target / name).is_file() for name in files):
            widest = files
            break
    return {
        "episodes": len(records), "transcripts": transcripts, "prior_runs": bool(earlier),
        "widest": widest, "innovations": len(innovation_entries), "data_atlas": bool(data_atlas_md.strip()),
        "attribution": bool(exp.get("attribution_md")),
        "lineage_chain": bool(exp.get("lineage_md")),
        "trial_journal": bool(exp.get("trial_journal_md")),
        "experience_bank": bool(exp.get("experience_bank_md")),
        "playbook_entries": len((exp.get("playbook") or {}).get("entries") or ()),
        **({"modules": True} if modules_md else {}),
        **({"model_artifacts": True} if has_model_artifacts_file else {}),
        **({"model_trainers": len(trainer_paths)} if trainer_paths else {}),
    }


__all__ = ["archive", "collect_positive_voi_reprobe_episodes", "collect_recurring_failed_probes",
           "contrast_pairs", "contrasts", "episode_summary", "innovations", "lessons",
           "model_artifacts_summary", "overview", "prior_runs", "program_diff", "related_runs",
           "render_modules_evidence", "render_modules_starter_guide", "same_tasks",
           "transcript", "triage", "version_label", "write_evidence"]
