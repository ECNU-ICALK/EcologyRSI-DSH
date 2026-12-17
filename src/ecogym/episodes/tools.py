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
import contextlib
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
from dataclasses import asdict, replace
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from ..evaluation.harness import Bench, Evaluation
from ..kernel import clock
from ..kernel.canonical import digest as canonical_digest
from ..kernel.fs import CopyError, copy_regular_tree, hash_regular_tree
from .agent import Cancelled
from .classical import classical_reference_tool
from .judge import (
    JUDGE_PROTOCOL,
    PRE_LOCAL_STAGE,
    Limits,
    ProbeScenario,
    calibration_pre_stage,
    judge_program,
    judge_protocol_for,
    judge_steady,
    predictor_spec,
    run_predictor_scenarios,
    stage_stream,
)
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
LADDER_STRONG_START_SCORE = 0.15  # strong-template threshold with gentler Ladder & pre-fold micro-noise tolerance
LADDER_STRONG_FREE_EVALS = 5  # extra free evaluations when iterating atop a strong (>= 0.15) template
LADDER_STRONG_STEP_PENALTY = 0.001  # softened Ladder query penalty on strong starts (>= 0.15)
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
WALK_FORWARD_PRE_MICRO_NOISE_FLOOR = -0.005  # micro pre-fold wobble tolerance when wf_delta >= eff_mean_margin
WALK_FORWARD_PRE_STRONG_NOISE_FLOOR = -0.008  # slightly wider micro pre-fold noise floor on strong starts (>= 0.15)
WALK_FORWARD_PRE_NOISE_FLOOR = -0.015  # bounded pre-fold noise tolerance when two-fold gain clears full margin
WALK_FORWARD_HORIZON_CAP = 0.05
WALK_FORWARD_WINDOW_LOSS_CAP = 0.025
SMALL_WINDOW_ORIGINS_REF = 35  # sub-windows below this origin count have elevated sampling SE
WALK_FORWARD_SMALL_WINDOW_LOSS_CAP = 0.045  # cap for 1/sqrt(n) small-window loss scaling
SCORE_TOLERANCE = 1e-12
LOCAL_PROBE_SAMPLE_SIZE = 8
LOCAL_PROBE_MAX_SECONDS = 60.0
LOCAL_PROBE_MAX_FIT_SECONDS = 150.0  # adaptive fit headroom cap for heavier models whose local fit > 30s
LOCAL_PROBE_MAX_TOTAL_SECONDS = 210.0  # adaptive total cap when fit_seconds exceeds default 30s probe fit cap
LOCAL_PROBE_MIN_BUDGET_LEFT_SECONDS = 15.0
WALK_FORWARD_PROBE_DROP_CAP = 0.15
WALK_FORWARD_PROBE_WARN_DROP = 0.05
_PROBE_SIGN_EPS = 1e-9
_TRANSIENT_LOCAL_PROBE_STATUSES = ("skipped_low_budget", "error")


def _observed_sign_from_probe(entry: Mapping[str, Any]) -> int | None:
    raw = entry.get("median_delta")
    if not (isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw))):
        raw = entry.get("mean_delta")
    if not (isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw))):
        return None
    val = float(raw)
    if abs(val) <= _PROBE_SIGN_EPS:
        return 0
    return 1 if val > 0.0 else -1


def summarize_local_probes(
    raw_report: Mapping[str, Any] | None,
    *,
    sample_size: int = LOCAL_PROBE_SAMPLE_SIZE,
) -> dict[str, Any] | None:
    """Distill a local counterfactual probe report into a compact inner-loop diagnostic summary."""

    if not isinstance(raw_report, Mapping):
        return None
    summary = raw_report.get("summary")
    if not isinstance(summary, Mapping):
        return None
    total = int(summary.get("total") or 0)
    if total <= 0:
        return None
    passed = int(summary.get("passed") or 0)
    failed = int(summary.get("failed") or 0)
    skipped = int(summary.get("skipped") or 0)
    evaluated = passed + failed
    failed_items: list[dict[str, Any]] = []
    for item in raw_report.get("probes") or ():
        if not isinstance(item, Mapping) or item.get("status") != "failed":
            continue
        col = str(item.get("column") or "")
        target = str(item.get("target") or "")
        med = item.get("median_delta")
        comp = item.get("compliance_rate")
        reason = str(item.get("reason") or "").strip()
        raw_horizons = item.get("horizons")
        failed_horizons: list[int] = []
        if isinstance(raw_horizons, Mapping):
            for hk, hrep in raw_horizons.items():
                if not isinstance(hrep, Mapping):
                    continue
                if int(hrep.get("n") or 0) > 0 and hrep.get("passed") is False:
                    with contextlib.suppress(TypeError, ValueError):
                        failed_horizons.append(int(hk))
            failed_horizons.sort()
        entry: dict[str, Any] = {
            "name": str(item.get("name") or f"{col}->{target}"),
            "relation": f"{col} -> {target}",
            "control": col,
            "target": target,
            "expected_sign": int(item.get("expected_sign", 0)),
            "observed_sign": _observed_sign_from_probe(item),
            "median_delta": (
                round(float(med), 5)
                if isinstance(med, (int, float)) and not isinstance(med, bool) and math.isfinite(float(med))
                else None
            ),
            "compliance_rate": (
                round(float(comp), 4)
                if isinstance(comp, (int, float)) and not isinstance(comp, bool) and math.isfinite(float(comp))
                else None
            ),
        }
        if reason and reason != "ok":
            entry["reason"] = reason
        if failed_horizons:
            entry["failed_horizons"] = failed_horizons
        failed_items.append(entry)
    return {
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "evaluated": evaluated,
        "total": total,
        "pass_rate": None if evaluated == 0 else round(float(passed) / float(evaluated), 4),
        "all_passed": None if evaluated == 0 else (failed == 0),
        "status": "skipped_inactive" if evaluated == 0 else ("passed" if failed == 0 else "failed"),
        "sample_size": int(sample_size),
        "failed_probes": failed_items[:12],
    }


def reuse_base_predictions(
    safe_origins: Any,
    base_evaluation: Evaluation | None,
    stage: str,
) -> dict[str, np.ndarray] | None:
    """Reuse unperturbed predictions from ``base_evaluation`` when origins align with ``stage``."""

    n_orig = safe_origins.size
    if (
        getattr(safe_origins, "_future_override", None) is not None
        or base_evaluation is None
        or base_evaluation.stage.name != stage
    ):
        return None
    pos = np.searchsorted(base_evaluation.stage.time, safe_origins.time)
    if (
        pos.size == n_orig
        and int(pos.max()) < base_evaluation.stage.size
        and np.array_equal(base_evaluation.stage.time[pos], safe_origins.time)
    ):
        src = (
            base_evaluation.raw_predicted
            if base_evaluation.raw_predicted is not None
            else base_evaluation.predicted
        )
        return {
            cell.key: np.asarray(src[ci, pos], dtype=np.float64).copy()
            for ci, cell in enumerate(base_evaluation.stage.cells)
        }
    return None


def build_probe_scenario(
    safe_origins: Any,
    base_stream: Any,
    *,
    stage: str,
    max_h: int,
) -> ProbeScenario:
    """Build a ``ProbeScenario`` with counterfactual ``stage_future`` overrides aligned to ``base_stream``."""

    n_orig = safe_origins.size
    ask = np.searchsorted(base_stream.time, safe_origins.time)
    if (
        ask.size != n_orig
        or int(ask.max()) >= base_stream.time.size
        or not np.array_equal(base_stream.time[ask], safe_origins.time)
    ):
        raise ValueError(f"{stage}: sampled probe origins do not align with stage stream")
    pert_future: np.ndarray | None = None
    if base_stream.stage_future is not None and base_stream.future_columns:
        pert_future = base_stream.stage_future.copy()
        for ci, fcol in enumerate(base_stream.future_columns):
            for h in range(1, max_h + 1):
                pert_future[ask, h - 1, ci] = safe_origins.future_known(fcol, h)
    return ProbeScenario(ask=ask, stage_future=pert_future)


def run_local_counterfactual_probes(
    bench: Bench,
    program_dir: Path,
    runtime: Runtime,
    *,
    base_evaluation: Evaluation | None = None,
    limits: Limits | None = None,
    sample_size: int = LOCAL_PROBE_SAMPLE_SIZE,
    cancel: threading.Event | None = None,
    model_context: Any | None = None,
) -> dict[str, Any] | None:
    """Run lightweight counterfactual probes on ``LOCAL_STAGE`` for inner-loop ``evaluate_local`` feedback."""

    if not getattr(bench.task, "probes", None):
        return None
    if not (program_dir / "predictor.py").is_file():
        return None
    eff_limits = limits or Limits()
    base_stream, _ = stage_stream(bench, LOCAL_STAGE)
    spec = predictor_spec(bench)
    max_h = bench.task.max_horizon
    targets = bench.task.target_names
    horizons = bench.task.horizons
    run_failures: list[str] = []

    base_predicted_by_pos: dict[int, np.ndarray] | None = None
    if (
        base_evaluation is not None
        and base_evaluation.stage.name == LOCAL_STAGE
        and base_evaluation.stage.size > 0
    ):
        bpos = np.searchsorted(base_stream.time, base_evaluation.stage.time)
        if (
            bpos.size == base_evaluation.stage.size
            and int(bpos.max()) < base_stream.time.size
            and np.array_equal(base_stream.time[bpos], base_evaluation.stage.time)
        ):
            src_arr = (
                base_evaluation.raw_predicted
                if base_evaluation.raw_predicted is not None
                else base_evaluation.predicted
            )
            cell_lookup = {cell.key: ci for ci, cell in enumerate(base_evaluation.stage.cells)}
            base_predicted_by_pos = {}
            for eval_i, stream_p in enumerate(bpos):
                mat = np.full((len(targets), len(horizons)), np.nan, dtype=np.float64)
                for ti, tgt in enumerate(targets):
                    for hi, h in enumerate(horizons):
                        ci = cell_lookup.get(f"{tgt}@{h}")
                        if ci is not None:
                            mat[ti, hi] = float(src_arr[ci, eval_i])
                base_predicted_by_pos[int(stream_p)] = mat

    class _LocalProbeRunner:
        def predict_many(self, origins_list: Sequence[Any], ctx: Any) -> list[dict[str, np.ndarray]]:
            results: list[dict[str, np.ndarray] | None] = [None] * len(origins_list)
            pending: list[tuple[int, ProbeScenario]] = []
            for idx, safe_origins in enumerate(origins_list):
                if safe_origins.size == 0:
                    results[idx] = {cell.key: np.empty(0, dtype=np.float64) for cell in ctx.task.cells}
                    continue
                reused = reuse_base_predictions(safe_origins, base_evaluation, LOCAL_STAGE)
                if reused is not None:
                    results[idx] = reused
                    continue
                pending.append(
                    (idx, build_probe_scenario(safe_origins, base_stream, stage=LOCAL_STAGE, max_h=max_h))
                )

            if pending:
                runs = run_predictor_scenarios(
                    program_dir,
                    base_stream,
                    [sc for _, sc in pending],
                    spec,
                    runtime,
                    limits=eff_limits,
                    step=bench.frame.step,
                    cancel=cancel,
                    model_context=model_context,
                    base_predicted=base_predicted_by_pos,
                )
                for (orig_idx, _sc), run in zip(pending, runs, strict=True):
                    if run.status != "ok":
                        run_failures.append(f"probe_run_{run.status}")
                    out: dict[str, np.ndarray] = {}
                    for ti, tgt in enumerate(targets):
                        for hi, h in enumerate(horizons):
                            out[f"{tgt}@{h}"] = np.asarray(run.predicted[ti, hi], dtype=np.float64).copy()
                    results[orig_idx] = out
            return [item for item in results if item is not None]

        def __call__(self, safe_origins: Any, ctx: Any) -> dict[str, np.ndarray]:
            return self.predict_many([safe_origins], ctx)[0]

    raw_report = bench.run_counterfactual_probe(
        _LocalProbeRunner(),
        LOCAL_STAGE,
        equal_history=True,
        sample_size=sample_size,
    )
    compact = summarize_local_probes(raw_report, sample_size=sample_size)
    if run_failures:
        err_tag = ",".join(sorted(set(run_failures)))
        if compact is None:
            total = len(bench.task.probes)
            return {
                "passed": 0,
                "failed": total,
                "skipped": 0,
                "evaluated": total,
                "total": total,
                "pass_rate": 0.0,
                "all_passed": False,
                "status": "error",
                "error": err_tag,
                "sample_size": int(sample_size),
                "failed_probes": [],
            }
        return {**compact, "status": "error", "error": err_tag, "all_passed": False}
    return compact


def effective_replace_margin(start_score: float | None, unique_evals: int = 0) -> float:
    """Headroom-adaptive + Ladder-penalized local replacement margin.

    Relaxes smoothly from ``REPLACE_MARGIN`` (0.020) at naive/weak starts (``start_score <= 0.05``) down to
    ``MIN_REPLACE_MARGIN`` (0.008) across realistic strong-template skill levels (``0.05 -> 0.30``), while keeping
    walk-forward pre-fold/window/horizon guards and Ladder query penalties intact to deter test-on-gate p-hacking.
    On strong starts (``start_score >= 0.15``), grants ``LADDER_STRONG_FREE_EVALS`` (5) free queries and softens
    the per-query step penalty to ``LADDER_STRONG_STEP_PENALTY`` (0.001) to avoid choking legitimate refinement.
    """

    if start_score is None or not math.isfinite(start_score):
        base = REPLACE_MARGIN
        free_evals = LADDER_FREE_EVALS
        step_penalty = LADDER_STEP_PENALTY
    else:
        s_val = float(start_score)
        excess = max(0.0, s_val - STRONG_START_FLOOR)
        base = max(MIN_REPLACE_MARGIN, min(REPLACE_MARGIN, REPLACE_MARGIN - HEADROOM_MARGIN_SCALE * excess))
        if s_val >= LADDER_STRONG_START_SCORE:
            free_evals = LADDER_STRONG_FREE_EVALS
            step_penalty = LADDER_STRONG_STEP_PENALTY
        else:
            free_evals = LADDER_FREE_EVALS
            step_penalty = LADDER_STEP_PENALTY
    penalty = min(LADDER_MAX_PENALTY, step_penalty * max(0, int(unique_evals) - free_evals))
    return round(base + penalty, 6)


def selection_rule_text(policy: str) -> str:
    if policy == SINGLE_WINDOW_SELECTION:
        return f"评分用最后一次被接受、且本地总分比起始程序高至少 {REPLACE_MARGIN:g} 的提交，否则用起始程序。"
    if policy == WALK_FORWARD_SELECTION:
        return (
            f"候选须完成本地检验并覆盖所有计分格；相对有效起始程序，近期本地窗口总分须提高至少有效替换门槛"
            f"（常规 {REPLACE_MARGIN:g}，强模板按剩余空间适度放宽至最低 {MIN_REPLACE_MARGIN:g}，"
            f"常规前 {LADDER_FREE_EVALS} 次免费/超出 +{LADDER_STEP_PENALTY:g}，"
            f"强模板 ≥ {LADDER_STRONG_START_SCORE:g} 前 {LADDER_STRONG_FREE_EVALS} 次免费/"
            f"超出 +{LADDER_STRONG_STEP_PENALTY:g} 防刷分惩罚）、"
            f"3 个子窗口均无严重退化（常规 ≥ -{WALK_FORWARD_WINDOW_LOSS_CAP:g}，"
            f"极小样本子窗按 1/√n 自适应放宽至最多 -{WALK_FORWARD_SMALL_WINDOW_LOSS_CAP:g}）、"
            f"在拟合期内部留出的更早因果前滚折上不退化（≥ {WALK_FORWARD_PRE_FLOOR:+.2g}；"
            f"若双折均增 ≥ 75%×有效门槛，容忍前折微噪 ≥ {WALK_FORWARD_PRE_MICRO_NOISE_FLOOR:+.3g}，"
            f"强模板 ≥ {WALK_FORWARD_PRE_STRONG_NOISE_FLOOR:+.3g}；"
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


def _is_transient_local_probe(summary: Any) -> bool:
    if not isinstance(summary, Mapping):
        return False
    return str(summary.get("status") or "").strip().lower() in _TRANSIENT_LOCAL_PROBE_STATUSES


def _probe_pass_rate(summary: Mapping[str, Any] | None) -> float | None:
    if not isinstance(summary, Mapping):
        return None
    if str(summary.get("status") or "").strip().lower() in ("skipped_low_budget", "skipped_inactive", "error"):
        return None
    evaluated = summary.get("evaluated")
    if isinstance(evaluated, int) and evaluated <= 0:
        return None
    raw = summary.get("pass_rate")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
        return float(raw)
    return None


def apply_probe_non_regression_guard(
    selection: dict[str, Any],
    candidate_probes: Mapping[str, Any] | None,
    start_probes: Mapping[str, Any] | None,
    *,
    require_probes: bool = False,
    drop_cap: float = WALK_FORWARD_PROBE_DROP_CAP,
) -> tuple[dict[str, Any], str | None]:
    """Attach probe non-regression diagnostics to ``walk_forward/1`` selection and guard sharp drops."""

    cand_pr = _probe_pass_rate(candidate_probes)
    start_pr = _probe_pass_rate(start_probes)
    cand_status = (
        str(candidate_probes.get("status") or "").strip().lower()
        if isinstance(candidate_probes, Mapping)
        else ""
    )
    start_status = (
        str(start_probes.get("status") or "").strip().lower()
        if isinstance(start_probes, Mapping)
        else ""
    )
    recovering_start = selection.get("reason") in ("no_start", "recover_invalid_start")
    if (
        require_probes
        and selection.get("passed")
        and not recovering_start
        and cand_status == "error"
    ):
        err_msg = str((candidate_probes or {}).get("error") or "probe_error")[:160]
        updated = {
            **selection,
            "passed": False,
            "reason": "probe_eval_error",
            "probe_status": "error",
            "probe_error": err_msg,
            **({"start_probe_pass_rate": round(start_pr, 4)} if start_pr is not None else {}),
        }
        warn = (
            f"本地反事实探针执行失败（{err_msg}）；"
            "为防止未通过探针校验的代码覆盖起始模板，require_probes 门控已按 fail-closed 拦截本次替换，"
            "请检查拟合耗时或程序异常后重试。"
        )
        return updated, warn
    if (
        cand_pr is None
        and require_probes
        and selection.get("passed")
        and not recovering_start
        and (start_pr is None or start_pr > 0.0)
        and cand_status == "skipped_low_budget"
    ):
        updated = {
            **selection,
            "passed": False,
            "reason": "probe_unverified_low_budget",
            "probe_status": "skipped_low_budget",
            **({"start_probe_pass_rate": round(start_pr, 4)} if start_pr is not None else {}),
        }
        start_desc = f"（起始模板探针 {start_pr:.1%}）" if start_pr is not None else "（起始模板探针未完成校验）"
        warn = (
            f"剩余预算不足未能完成本地反事实探针校验{start_desc}；"
            "为防止未校验探针的代码覆盖起始模板，require_probes 门控已拦截本次替换。"
        )
        return updated, warn
    if (
        start_pr is None
        and cand_pr is not None
        and require_probes
        and selection.get("passed")
        and not recovering_start
        and start_status in _TRANSIENT_LOCAL_PROBE_STATUSES
        and (1.0 - cand_pr) > float(drop_cap) + SCORE_TOLERANCE
    ):
        if start_status == "error":
            err_msg = str((start_probes or {}).get("error") or "start_probe_error")[:160]
            updated = {
                **selection,
                "passed": False,
                "reason": "probe_eval_error",
                "probe_status": "start_error",
                "probe_error": err_msg,
                "probe_pass_rate": round(cand_pr, 4),
            }
            warn = (
                f"起始模板本地反事实探针执行失败（{err_msg}），且候选探针通过率 {cand_pr:.1%} "
                f"无法排除超过 {drop_cap:.0%} 的退步；require_probes 门控已按 fail-closed 拦截本次替换。"
            )
            return updated, warn
        updated = {
            **selection,
            "passed": False,
            "reason": "probe_unverified_low_budget",
            "probe_status": "start_skipped_low_budget",
            "probe_pass_rate": round(cand_pr, 4),
        }
        warn = (
            f"剩余预算不足未能完成起始模板本地反事实探针基线校验，且候选探针通过率 {cand_pr:.1%} "
            f"无法排除超过 {drop_cap:.0%} 的退步；require_probes 门控已按 fail-closed 拦截本次替换。"
        )
        return updated, warn
    if cand_pr is None or start_pr is None or start_pr <= 0.0:
        return selection, None
    drop = start_pr - cand_pr
    updated = {
        **selection,
        "probe_pass_rate": round(cand_pr, 4),
        "start_probe_pass_rate": round(start_pr, 4),
        "probe_delta": round(cand_pr - start_pr, 4),
    }
    if require_probes and updated.get("passed") and drop > float(drop_cap) + SCORE_TOLERANCE:
        updated["passed"] = False
        updated["reason"] = "probe_regression_above_cap"
        warn = (
            f"本地反事实探针较起始模板大幅退步（{start_pr:.1%} -> {cand_pr:.1%}，下降 {drop:.1%} > "
            f"{drop_cap:.0%} 阈值），已按 require_probes 非退步门控拦截替换；"
            "请先修复已知未来控制变量符号响应与 1..h 累计路径特征后再提交。"
        )
        return updated, warn
    if drop > WALK_FORWARD_PROBE_WARN_DROP + SCORE_TOLERANCE:
        warn = (
            f"⚠ 本地反事实探针较起始模板下降（{start_pr:.1%} -> {cand_pr:.1%}，Δ={cand_pr - start_pr:+.1%}）；"
            "外循环采纳门控会校验探针不退步，请核查未来控制特征与符号方向。"
        )
        return updated, warn
    return updated, None


def walk_forward_selection(
    candidate: Evaluation,
    start: Evaluation,
    *,
    candidate_pre: Evaluation | None = None,
    start_pre: Evaluation | None = None,
    pre_available: bool = True,
    pre_invalid: bool = False,
    margin: float | None = None,
    candidate_probes: Mapping[str, Any] | None = None,
    start_probes: Mapping[str, Any] | None = None,
    require_probes: bool = False,
    probe_drop_cap: float = WALK_FORWARD_PROBE_DROP_CAP,
) -> dict[str, Any]:
    """Two-fold causal walk-forward selection across ``calibration_pre`` and ``calibration_uq``."""

    def _finalize(res: dict[str, Any]) -> dict[str, Any]:
        if candidate_probes is not None and (start_probes is not None or require_probes):
            guarded, warn = apply_probe_non_regression_guard(
                res,
                candidate_probes,
                start_probes,
                require_probes=require_probes,
                drop_cap=probe_drop_cap,
            )
            if warn:
                guarded = {**guarded, "probe_warning": warn}
            return guarded
        return res

    eff_margin = REPLACE_MARGIN if margin is None else float(margin)
    eff_mean_margin = round(0.75 * eff_margin, 6)
    diagnostic = rolling_selection(candidate, start, margin=eff_margin)
    uq_delta = diagnostic["delta"]
    cand_h = candidate.horizon_scores()
    start_h = start.horizon_scores()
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
        return _finalize(
            {**base, "passed": True, "reason": "passed_single_fold", "walk_forward_score": candidate.score()}
        )
    if pre_invalid or candidate_pre is None or start_pre is None:
        return {**base, "reason": "pre_fold_invalid"}
    pre_score = candidate_pre.score()
    pre_base = start_pre.score()
    pre_delta = pre_score - pre_base
    cand_pre_h = candidate_pre.horizon_scores()
    start_pre_h = start_pre.horizon_scores()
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
    start_uq_score = float(start.score())
    micro_pre_floor = (
        WALK_FORWARD_PRE_STRONG_NOISE_FLOOR
        if math.isfinite(start_uq_score) and start_uq_score >= LADDER_STRONG_START_SCORE
        else WALK_FORWARD_PRE_MICRO_NOISE_FLOOR
    )
    pre_noise_micro = (
        pre_delta + SCORE_TOLERANCE < WALK_FORWARD_PRE_FLOOR
        and pre_delta + SCORE_TOLERANCE >= micro_pre_floor
        and wf_delta + SCORE_TOLERANCE >= eff_mean_margin
    )
    pre_noise_strong_uq = (
        pre_delta + SCORE_TOLERANCE < WALK_FORWARD_PRE_FLOOR
        and pre_delta + SCORE_TOLERANCE >= WALK_FORWARD_PRE_NOISE_FLOOR
        and wf_delta + SCORE_TOLERANCE >= eff_margin
        and uq_delta + SCORE_TOLERANCE >= 2.0 * eff_margin
    )
    pre_noise_tolerated = pre_noise_micro or pre_noise_strong_uq
    if pre_delta + SCORE_TOLERANCE < WALK_FORWARD_PRE_FLOOR and not pre_noise_tolerated:
        return {**enriched, "reason": "pre_fold_regression"}
    if min_wf_h < -WALK_FORWARD_HORIZON_CAP - SCORE_TOLERANCE:
        return {**enriched, "reason": "horizon_loss_above_cap"}
    if wf_delta + SCORE_TOLERANCE < eff_mean_margin:
        return {**enriched, "reason": "walk_forward_gain_below_margin"}
    return _finalize({
        **enriched,
        "passed": True,
        "reason": "passed",
        **({"pre_noise_tolerated": True} if pre_noise_tolerated else {}),
    })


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
    out: dict[str, Any] = {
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
    for extra_key in ("python_seconds", "model_tool_seconds", "model_cache_hits", "model_cache_misses"):
        if extra_key in report:
            out[extra_key] = report[extra_key]
    return out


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


def _active_model_context(model_context: Any | None) -> Any | None:
    if model_context is not None and getattr(model_context, "enabled", False):
        return model_context
    return None


class StartCache:
    """Thread-safe deterministic cache for starting-template local checks shared across replicates and rounds.

    Keyed by ``(bench.digest, program_digest, limits_digest, protocol)`` in Mode A, and includes
    ``model_tools_digest`` when Mode B / non-default protocol is active. Only healthy ``LOCAL_STAGE``
    judgements (and their optional ``PRE_LOCAL_STAGE`` walk-forward evaluations) are cached; unhealthy runs
    are never cached so retries can recover.
    """

    def __init__(self, *, protocol: str = JUDGE_PROTOCOL, model_tools_digest: str = "") -> None:
        self._guard = threading.Lock()
        self._default_protocol = protocol
        self._default_model_tools_digest = model_tools_digest
        self._key_locks: dict[tuple[str, ...], threading.Lock] = {}
        self._entries: dict[tuple[str, ...], dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(
        bench: Bench,
        program_digest: str,
        limits: Limits,
        *,
        protocol: str = JUDGE_PROTOCOL,
        model_tools_digest: str = "",
    ) -> tuple[str, ...]:
        if protocol == JUDGE_PROTOCOL and not model_tools_digest:
            return (bench.digest, program_digest, canonical_digest(asdict(limits)), protocol)
        return (bench.digest, program_digest, canonical_digest(asdict(limits)), protocol, model_tools_digest)

    def _resolve_key(
        self,
        bench: Bench,
        program_digest: str,
        limits: Limits,
        *,
        protocol: str | None = None,
        model_tools_digest: str | None = None,
        model_context: Any | None = None,
    ) -> tuple[str, ...]:
        active = _active_model_context(model_context)
        if active is not None:
            resolved_protocol = protocol if protocol is not None else judge_protocol_for(True)
            resolved_digest = (
                model_tools_digest
                if model_tools_digest is not None
                else str(getattr(active, "digest", "") or "")
            )
        else:
            resolved_protocol = protocol if protocol is not None else self._default_protocol
            resolved_digest = (
                model_tools_digest if model_tools_digest is not None else self._default_model_tools_digest
            )
        return self.key(
            bench,
            program_digest,
            limits,
            protocol=resolved_protocol,
            model_tools_digest=resolved_digest,
        )

    def _lock_for(self, key: tuple[str, ...]) -> threading.Lock:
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
        **key_opts: Any,
    ) -> tuple[dict[str, Any], Evaluation, dict[str, Any]]:
        key = self._resolve_key(bench, program_digest, limits, **key_opts)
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

    def peek_local(
        self, bench: Bench, program_digest: str, limits: Limits, **key_opts: Any
    ) -> dict[str, Any] | None:
        key = self._resolve_key(bench, program_digest, limits, **key_opts)
        with self._guard:
            cached = self._entries.get(key)
            return dict(cached) if cached is not None else None

    def get_pre(
        self, bench: Bench, program_digest: str, limits: Limits, **key_opts: Any
    ) -> tuple[bool, Evaluation | None]:
        key = self._resolve_key(bench, program_digest, limits, **key_opts)
        with self._guard:
            cached = self._entries.get(key)
            if cached is not None and "pre_evaluation" in cached:
                return True, cached["pre_evaluation"]
        return False, None

    def set_pre(
        self, bench: Bench, program_digest: str, limits: Limits, evaluation: Evaluation | None, **key_opts: Any
    ) -> None:
        if evaluation is None:
            return
        key = self._resolve_key(bench, program_digest, limits, **key_opts)
        with self._guard:
            cached = self._entries.get(key)
            if cached is not None and "pre_evaluation" not in cached:
                cached["pre_evaluation"] = evaluation


def starting_program(bench: Bench, root: Path, runtime: Runtime, limits: Limits, *,
                     programs: Path | None = None, cache: StartCache | None = None,
                     model_context: Any | None = None) -> dict[str, Any] | None:
    """Snapshot and judge ``submission/`` as the episode begins (``submissions/start``); None without a program."""

    program = (programs or root) / "submissions" / "start" / "program"
    program.mkdir(parents=True)
    try:
        digest = snapshot(root / "work" / "submission", program)
    except ToolError:
        return None
    active_ctx = _active_model_context(model_context)
    judge_extra = {"model_context": active_ctx} if active_ctx is not None else {}
    if cache is not None:
        cache_extra = {"model_context": active_ctx} if active_ctx is not None else {}
        report, evaluation, entry = cache.get_or_judge(
            bench,
            digest,
            limits,
            lambda: judge_program(bench, program, LOCAL_STAGE, runtime, limits=limits, **judge_extra),
            **cache_extra,
        )
        local = copy.deepcopy(entry["local"])
        extra = {"pre_evaluation": entry["pre_evaluation"]} if "pre_evaluation" in entry else {}
    else:
        report, evaluation = judge_program(bench, program, LOCAL_STAGE, runtime, limits=limits, **judge_extra)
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
    base_mt = baseline_template / "model_tools.json"
    cand_mt = candidate_template / "model_tools.json"
    base_mt_ok = base_mt.is_file() and not base_mt.is_symlink()
    cand_mt_ok = cand_mt.is_file() and not cand_mt.is_symlink()
    if base_mt_ok != cand_mt_ok:
        return False
    if base_mt_ok and cand_mt_ok:
        try:
            if base_mt.read_bytes() != cand_mt.read_bytes():
                return False
        except OSError:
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


_TSFM_CLOCK_FUNCS = frozenset({
    "time", "monotonic", "perf_counter", "process_time",
    "time_ns", "monotonic_ns", "perf_counter_ns",
})
_TSFM_DISABLE_TRUE_TOKENS = (
    "disable", "skip", "kill", "off", "fail", "broken", "slow", "timeout",
    "dead", "abort", "stop", "fallback", "drop", "ban", "mute", "bypass",
)
_TSFM_WARM_DONE_TOKENS = ("warm", "primed", "first_done", "after_first", "inited", "initialized")
_TSFM_FIRST_STEP_TOKENS = ("is_first", "first_call", "first_step", "cold", "is_warmup")
_TSFM_COUNTER_TOKENS = ("call", "count", "step", "iter", "idx", "hit", "num", "n_call", "n_step")
_TSFM_SAFE_LATENCY_FLOOR = 600.0  # >= DEFAULT_TSFM_WARMUP_SECONDS: not a suicidal low-second kill-switch


def _tsfm_expr_key(node: ast.AST, aliases: Mapping[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _tsfm_expr_key(node.value, aliases)
        return f"{base}.{node.attr}" if base else None
    if isinstance(node, ast.Subscript):
        base = _tsfm_expr_key(node.value, aliases)
        if base and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, (str, int)):
            return f"{base}[{node.slice.value!r}]"
    return None


def _tsfm_num_const(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        val = float(node.operand.value)
        return -val if isinstance(node.op, ast.USub) else val
    return None


def _tsfm_is_clock_call(node: ast.AST, time_mods: set[str], clock_funcs: set[str]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Attribute):
        return (
            isinstance(node.func.value, ast.Name)
            and node.func.value.id in time_mods
            and node.func.attr in _TSFM_CLOCK_FUNCS
        )
    if isinstance(node.func, ast.Name):
        return node.func.id in clock_funcs
    return False


def _tsfm_expr_refs(node: ast.AST, aliases: Mapping[str, str]) -> set[str]:
    refs: set[str] = set()
    for child in ast.walk(node):
        key = _tsfm_expr_key(child, aliases)
        if key:
            refs.add(key)
    return refs


def _tsfm_is_elapsed_expr(
    node: ast.AST,
    *,
    time_mods: set[str],
    clock_funcs: set[str],
    clock_vars: set[str],
    elapsed_vars: set[str],
    aliases: Mapping[str, str],
) -> bool:
    key = _tsfm_expr_key(node, aliases)
    if key and key in elapsed_vars:
        return True
    for child in ast.walk(node):
        ckey = _tsfm_expr_key(child, aliases)
        if ckey and ckey in elapsed_vars:
            return True
        if isinstance(child, ast.BinOp) and isinstance(child.op, ast.Sub):
            left_clock = _tsfm_is_clock_call(child.left, time_mods, clock_funcs) or (
                (_tsfm_expr_key(child.left, aliases) or "") in clock_vars
            )
            right_clock = _tsfm_is_clock_call(child.right, time_mods, clock_funcs) or (
                (_tsfm_expr_key(child.right, aliases) or "") in clock_vars
            )
            if left_clock and right_clock:
                return True
    return False


def _tsfm_is_avg_expr(
    node: ast.AST,
    *,
    accum_vars: set[str],
    avg_vars: set[str],
    aliases: Mapping[str, str],
) -> bool:
    key = _tsfm_expr_key(node, aliases)
    if key and key in avg_vars:
        return True
    for child in ast.walk(node):
        ckey = _tsfm_expr_key(child, aliases)
        if ckey and ckey in avg_vars:
            return True
        if (
            isinstance(child, ast.BinOp)
            and isinstance(child.op, ast.Div)
            and (_tsfm_expr_refs(child.left, aliases) & accum_vars)
        ):
            return True
        if (
            isinstance(child, ast.Call)
            and _call_name(child) in ("mean", "nanmean", "fmean")
            and any(_tsfm_expr_refs(arg, aliases) & accum_vars for arg in child.args)
        ):
            return True
    return False


def _tsfm_unpack_counter_compare(
    test: ast.AST,
    aliases: Mapping[str, str],
) -> tuple[str, ast.cmpop, float] | None:
    """Extract ``(raw_key, normalized_op, num)`` when ``test`` compares a step-counter expression to a number."""

    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1):
        return None
    left, op, right = test.left, test.ops[0], test.comparators[0]
    rnum = _tsfm_num_const(right)
    lnum = _tsfm_num_const(left)
    if rnum is not None and lnum is None:
        expr, num = left, rnum
    elif lnum is not None and rnum is None:
        expr, num = right, lnum
        flip = {ast.Gt: ast.Lt(), ast.GtE: ast.LtE(), ast.Lt: ast.Gt(), ast.LtE: ast.GtE()}
        op = flip.get(type(op), op)
    else:
        return None
    raw_key = _tsfm_expr_key(expr, aliases) or ""
    ekey = raw_key.lower()
    if not ekey or not any(tok in ekey for tok in _TSFM_COUNTER_TOKENS):
        return None
    return raw_key, op, num


def _tsfm_is_step1_exclusion_test(
    test: ast.AST,
    *,
    incremented_counters: set[str],
    aliases: Mapping[str, str],
) -> bool:
    """True when ``test`` guarantees step 1 is excluded (e.g. ``calls >= 2``, ``calls > 1``, ``self._warmed``)."""

    if isinstance(test, ast.BoolOp):
        if isinstance(test.op, ast.And):
            return any(
                _tsfm_is_step1_exclusion_test(v, incremented_counters=incremented_counters, aliases=aliases)
                for v in test.values
            )
        if isinstance(test.op, ast.Or):
            return all(
                _tsfm_is_step1_exclusion_test(v, incremented_counters=incremented_counters, aliases=aliases)
                for v in test.values
            )
        return False
    unpacked = _tsfm_unpack_counter_compare(test, aliases)
    if unpacked is not None:
        raw_key, op, num = unpacked
        if isinstance(op, ast.GtE) and num >= 2.0:
            return True
        if isinstance(op, ast.Gt) and num >= 1.0:
            return True
        if isinstance(op, ast.NotEq) and num == 1.0:
            return True
        # 0-indexed counter checked BEFORE incrementing in the same function (e.g. `if calls > 0: ...; calls += 1`)
        if raw_key not in incremented_counters:
            if isinstance(op, ast.Gt) and num >= 0.0:
                return True
            if isinstance(op, ast.GtE) and num >= 1.0:
                return True
            if isinstance(op, ast.NotEq) and num == 0.0:
                return True
        return False
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        okey = (_tsfm_expr_key(test.operand, aliases) or "").lower()
        return any(tok in okey for tok in _TSFM_FIRST_STEP_TOKENS)
    tkey = (_tsfm_expr_key(test, aliases) or "").lower()
    return any(tok in tkey for tok in _TSFM_WARM_DONE_TOKENS)


def _tsfm_is_step1_only_test(
    test: ast.AST,
    *,
    incremented_counters: set[str],
    aliases: Mapping[str, str],
) -> bool:
    """True when ``test`` matches ONLY step 1 (so an early-return ``if`` excludes step 1 for following statements)."""

    unpacked = _tsfm_unpack_counter_compare(test, aliases)
    if unpacked is not None:
        raw_key, op, num = unpacked
        if isinstance(op, ast.Eq) and num == 1.0:
            return True
        if isinstance(op, ast.LtE) and num == 1.0:
            return True
        if isinstance(op, ast.Lt) and num == 2.0:
            return True
        return bool(
            raw_key not in incremented_counters
            and isinstance(op, (ast.Eq, ast.LtE))
            and num == 0.0
        )
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        okey = (_tsfm_expr_key(test.operand, aliases) or "").lower()
        return any(tok in okey for tok in _TSFM_WARM_DONE_TOKENS)
    tkey = (_tsfm_expr_key(test, aliases) or "").lower()
    return any(tok in tkey for tok in _TSFM_FIRST_STEP_TOKENS)


def _tsfm_body_exits(stmts: Sequence[ast.stmt]) -> bool:
    return bool(stmts) and isinstance(stmts[-1], (ast.Return, ast.Continue, ast.Break))


def _tsfm_body_disables(stmts: Sequence[ast.stmt], aliases: Mapping[str, str]) -> bool:
    """True when a branch mutates state to disable TSFM or aborts returning ``None``."""

    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Assign):
                val = node.value
                targets = node.targets
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                val = node.value
                targets = [node.target]
            elif isinstance(node, ast.Return) and (
                node.value is None or (isinstance(node.value, ast.Constant) and node.value.value is None)
            ):
                return True
            else:
                continue
            if isinstance(val, ast.Constant):
                if val.value is False or val.value is None or val.value == "" or (
                    isinstance(val.value, (int, float)) and not isinstance(val.value, bool) and float(val.value) == 0.0
                ):
                    return True
                if val.value is True:
                    for tgt in targets:
                        tkey = (_tsfm_expr_key(tgt, aliases) or "").lower()
                        if any(tok in tkey for tok in _TSFM_DISABLE_TRUE_TOKENS):
                            return True
    return False


def _tsfm_compare_kind(
    node: ast.AST,
    *,
    time_mods: set[str],
    clock_funcs: set[str],
    clock_vars: set[str],
    elapsed_vars: set[str],
    accum_vars: set[str],
    avg_vars: set[str],
    flag_vars: set[str],
    aliases: Mapping[str, str],
) -> str | None:
    """Return ``'avg'``, ``'total'``, ``'single'``, or ``None`` if ``node`` tests a latency threshold."""

    for child in ast.walk(node):
        ckey = _tsfm_expr_key(child, aliases)
        if ckey and ckey in flag_vars:
            return "single"
        if not isinstance(child, ast.Compare) or len(child.ops) != 1 or len(child.comparators) != 1:
            continue
        left, op, right = child.left, child.ops[0], child.comparators[0]
        if isinstance(op, (ast.Gt, ast.GtE)):
            metric_expr, thresh_expr = left, right
        elif isinstance(op, (ast.Lt, ast.LtE)):
            metric_expr, thresh_expr = right, left
        else:
            continue
        thresh_num = _tsfm_num_const(thresh_expr)
        if thresh_num is not None and thresh_num >= _TSFM_SAFE_LATENCY_FLOOR:
            continue
        if _tsfm_is_avg_expr(metric_expr, accum_vars=accum_vars, avg_vars=avg_vars, aliases=aliases):
            return "avg"
        if _tsfm_expr_refs(metric_expr, aliases) & accum_vars:
            return "total"
        if _tsfm_is_elapsed_expr(
            metric_expr,
            time_mods=time_mods,
            clock_funcs=clock_funcs,
            clock_vars=clock_vars,
            elapsed_vars=elapsed_vars,
            aliases=aliases,
        ):
            return "single"
    return None


def _fn_has_tsfm_latency_kill_switch(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    time_mods: set[str],
    clock_funcs: set[str],
) -> bool:
    if not any(_tsfm_is_clock_call(n, time_mods, clock_funcs) for n in ast.walk(fn)):
        return False
    aliases: dict[str, str] = {}
    clock_vars: set[str] = set()
    elapsed_vars: set[str] = set()
    step1_accum_vars: set[str] = set()
    step1_avg_vars: set[str] = set()
    step1_flag_vars: set[str] = set()
    incremented_counters: set[str] = set()
    detected_kind: list[str] = []

    def _walk_stmts(stmts: Sequence[ast.stmt], *, excludes_step1: bool) -> None:
        local_excluded = excludes_step1
        for stmt in stmts:
            if detected_kind:
                return
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                val = stmt.value
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                if val is None:
                    continue
                for tgt in targets:
                    if isinstance(tgt, ast.Name):
                        rhs_key = _tsfm_expr_key(val, aliases)
                        if rhs_key and rhs_key != tgt.id:
                            aliases[tgt.id] = rhs_key
                    tkey = _tsfm_expr_key(tgt, aliases)
                    if not tkey:
                        continue
                    if _tsfm_is_clock_call(val, time_mods, clock_funcs):
                        clock_vars.add(tkey)
                    elif _tsfm_is_elapsed_expr(
                        val,
                        time_mods=time_mods,
                        clock_funcs=clock_funcs,
                        clock_vars=clock_vars,
                        elapsed_vars=elapsed_vars,
                        aliases=aliases,
                    ):
                        is_self_accum = isinstance(val, ast.BinOp) and isinstance(val.op, ast.Add) and (
                            tkey in _tsfm_expr_refs(val, aliases)
                            or (
                                isinstance(tgt, ast.Subscript)
                                and isinstance(tgt.slice, ast.Constant)
                                and any(
                                    isinstance(c, ast.Call)
                                    and isinstance(c.func, ast.Attribute)
                                    and c.func.attr == "get"
                                    and c.args
                                    and isinstance(c.args[0], ast.Constant)
                                    and c.args[0].value == tgt.slice.value
                                    for c in ast.walk(val)
                                )
                            )
                        )
                        if is_self_accum:
                            if not local_excluded:
                                step1_accum_vars.add(tkey)
                        else:
                            elapsed_vars.add(tkey)
                    elif _tsfm_is_avg_expr(
                        val,
                        accum_vars=step1_accum_vars,
                        avg_vars=step1_avg_vars,
                        aliases=aliases,
                    ):
                        step1_avg_vars.add(tkey)
                    else:
                        kind = _tsfm_compare_kind(
                            val,
                            time_mods=time_mods,
                            clock_funcs=clock_funcs,
                            clock_vars=clock_vars,
                            elapsed_vars=elapsed_vars,
                            accum_vars=step1_accum_vars,
                            avg_vars=step1_avg_vars,
                            flag_vars=step1_flag_vars,
                            aliases=aliases,
                        )
                        if kind in ("avg", "total") or (kind == "single" and not local_excluded):
                            step1_flag_vars.add(tkey)
                    if (
                        isinstance(val, ast.BinOp)
                        and isinstance(val.op, ast.Add)
                        and tkey in _tsfm_expr_refs(val, aliases)
                        and (_tsfm_num_const(val.right) == 1.0 or _tsfm_num_const(val.left) == 1.0)
                    ):
                        incremented_counters.add(tkey)
            elif isinstance(stmt, ast.AugAssign):
                tkey = _tsfm_expr_key(stmt.target, aliases)
                if tkey and isinstance(stmt.op, ast.Add):
                    if _tsfm_is_elapsed_expr(
                        stmt.value,
                        time_mods=time_mods,
                        clock_funcs=clock_funcs,
                        clock_vars=clock_vars,
                        elapsed_vars=elapsed_vars,
                        aliases=aliases,
                    ):
                        if not local_excluded:
                            step1_accum_vars.add(tkey)
                    elif _tsfm_num_const(stmt.value) == 1.0:
                        incremented_counters.add(tkey)
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                if (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr == "append"
                    and call.args
                    and _tsfm_is_elapsed_expr(
                        call.args[0],
                        time_mods=time_mods,
                        clock_funcs=clock_funcs,
                        clock_vars=clock_vars,
                        elapsed_vars=elapsed_vars,
                        aliases=aliases,
                    )
                ):
                    bkey = _tsfm_expr_key(call.func.value, aliases)
                    if bkey and not local_excluded:
                        step1_accum_vars.add(bkey)
            elif isinstance(stmt, ast.If):
                test_excludes = local_excluded or _tsfm_is_step1_exclusion_test(
                    stmt.test, incremented_counters=incremented_counters, aliases=aliases
                )
                step1_only = _tsfm_is_step1_only_test(
                    stmt.test, incremented_counters=incremented_counters, aliases=aliases
                )
                kind = _tsfm_compare_kind(
                    stmt.test,
                    time_mods=time_mods,
                    clock_funcs=clock_funcs,
                    clock_vars=clock_vars,
                    elapsed_vars=elapsed_vars,
                    accum_vars=step1_accum_vars,
                    avg_vars=step1_avg_vars,
                    flag_vars=step1_flag_vars,
                    aliases=aliases,
                )
                if (
                    kind is not None
                    and _tsfm_body_disables(stmt.body, aliases)
                    and (kind in ("avg", "total") or not test_excludes)
                ):
                    detected_kind.append(kind)
                    return
                _walk_stmts(stmt.body, excludes_step1=test_excludes)
                orelse_excludes = local_excluded or step1_only
                _walk_stmts(stmt.orelse, excludes_step1=orelse_excludes)
                if _tsfm_body_exits(stmt.body) and step1_only:
                    local_excluded = True
            elif isinstance(stmt, ast.Try):
                _walk_stmts(stmt.body, excludes_step1=local_excluded)
                for handler in stmt.handlers:
                    _walk_stmts(handler.body, excludes_step1=local_excluded)
                _walk_stmts(stmt.orelse, excludes_step1=local_excluded)
                _walk_stmts(stmt.finalbody, excludes_step1=local_excluded)
            elif isinstance(stmt, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
                _walk_stmts(stmt.body, excludes_step1=local_excluded)
                orelse = getattr(stmt, "orelse", ())
                if orelse:
                    _walk_stmts(orelse, excludes_step1=local_excluded)

    _walk_stmts(fn.body, excludes_step1=False)
    return bool(detected_kind)


_TSFM_GENERIC_HELPER_NAMES = frozenset({
    "__init__", "__call__", "fit", "forecast", "predict", "run", "main", "update", "step", "call", "apply",
})


def find_tsfm_latency_kill_switch_fn(
    source: str,
    rel: str = "predictor.py",
    *,
    extra_tsfm_names: Sequence[str] = (),
) -> str | None:
    """Return the offending function name if ``source`` has a step-1-inclusive TSFM latency kill-switch."""

    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError:
        return None
    target_calls = {"forecast_tsfm", *(str(n) for n in extra_tsfm_names if n)}
    if not (_ast_calls(tree) & target_calls):
        return None

    time_mods: set[str] = {"time"}
    clock_funcs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "time":
                    time_mods.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "time":
            for alias in node.names:
                if alias.name in _TSFM_CLOCK_FUNCS:
                    clock_funcs.add(alias.asname or alias.name)

    all_fns: list[ast.FunctionDef | ast.AsyncFunctionDef] = [
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    direct_fns = [fn for fn in all_fns if bool(_ast_calls(fn) & target_calls)]
    direct_names = {fn.name for fn in direct_fns}
    tsfm_fns = [
        fn for fn in all_fns
        if fn in direct_fns or bool(_ast_calls(fn) & direct_names)
    ]

    for fn in tsfm_fns:
        if _fn_has_tsfm_latency_kill_switch(fn, time_mods=time_mods, clock_funcs=clock_funcs):
            return fn.name
    return None


def find_tsfm_latency_kill_switch_in_files(sources: Mapping[str, str]) -> list[tuple[str, str]]:
    """Detect step-1-inclusive TSFM latency kill-switches across a multi-file Python submission/template.

    Propagates non-generic helper function names that directly invoke ``forecast_tsfm`` across modules
    (e.g. ``ecotk/tsfm.py:query_tsfm`` called from ``predictor.py``).
    """

    cross_helpers: set[str] = set()
    for rel, src in sources.items():
        if not isinstance(src, str) or not src:
            continue
        try:
            tree = ast.parse(src, filename=str(rel))
        except SyntaxError:
            continue
        if "forecast_tsfm" not in _ast_calls(tree):
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name not in _TSFM_GENERIC_HELPER_NAMES
                and "forecast_tsfm" in _ast_calls(node)
            ):
                cross_helpers.add(node.name)

    extra = tuple(sorted(cross_helpers))
    found: list[tuple[str, str]] = []
    for rel, src in sources.items():
        if not isinstance(src, str) or not src:
            continue
        fn_name = find_tsfm_latency_kill_switch_fn(src, rel=str(rel), extra_tsfm_names=extra)
        if fn_name is not None:
            found.append((str(rel), fn_name))
    return found


def _tsfm_kill_switch_warning(rel: str) -> str:
    return (
        f"高危告警（TSFM 自杀式延迟熔断）：`{rel}` 在调用 `forecast_tsfm` 时用 "
        "`time.time()`/`monotonic()`/`perf_counter()` "
        "将包含第 1 步预热的耗时纳入平均或单步延迟阈值以关闭 TSFM。"
        "`forecast_tsfm(..., use_raw_history=True)` 在未缓存的隐藏 `model_selection` 阶段"
        "第 1 步会在 GPU 上一次性批量预热整个阶段"
        "（耗时 10–200 秒，宿主已独立延长看门狗且不计入 `forecast_seconds`），"
        "第 2..N 步全部命中内存缓存（<1ms）；"
        "包含第 1 步的平均/单步延迟开关（如 `total / calls > 2.5`）"
        "会在未缓存的隐藏期预热后立即自我熔断，"
        "导致后续全部起点丢失 TSFM 预测！请删除该延迟熔断，仅使用 `try/except Exception` 回退，"
        "或严格仅统计第 2 步及以后（`calls >= 2`）的缓存读取耗时。"
    )


def detect_tsfm_latency_kill_switch(
    source: str,
    rel: str = "predictor.py",
    *,
    extra_tsfm_names: Sequence[str] = (),
) -> str | None:
    """Static AST check detecting step-1-inclusive TSFM latency kill-switches (like V13 ``5d47f624``).

    Returns a high-priority warning string when ``source`` calls ``forecast_tsfm`` and disables TSFM
    based on elapsed/average latency that includes the uncached step-1 stage warmup; returns ``None``
    for clean ``try/except`` fallbacks or checks that strictly exclude step 1 (``calls >= 2``).
    """

    if find_tsfm_latency_kill_switch_fn(source, rel=rel, extra_tsfm_names=extra_tsfm_names) is None:
        return None
    return _tsfm_kill_switch_warning(rel)


_NON_TABULAR_MODEL_NAME_RE = re.compile(
    r"(?:ridge|lasso|elastic|linear|ols|ar\d*|lgb|lightgbm|xgb|xgboost|catboost|gbdt|hgb|histgb|gbr|"
    r"extra_?trees?|random_?forest|svr|mlp|knn|tree|sklearn|glm|sarima|ets|naive)",
    re.IGNORECASE,
)


def _is_single_row_expr(node: ast.AST) -> bool:
    """True when an expression directly constructs a single-row 2D query (e.g. ``x.reshape(1, -1)``)."""

    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname == "reshape" and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and first.value == 1:
                return True
            if (
                isinstance(first, (ast.Tuple, ast.List))
                and first.elts
                and isinstance(first.elts[0], ast.Constant)
                and first.elts[0].value == 1
            ):
                return True
        if cname == "atleast_2d":
            return True
        if cname in ("array", "asarray") and node.args:
            arg0 = node.args[0]
            if isinstance(arg0, (ast.List, ast.Tuple)) and len(arg0.elts) == 1:
                return True
            if _is_single_row_expr(arg0):
                return True
        if isinstance(node.func, ast.Attribute) and _is_single_row_expr(node.func.value):
            return cname in ("astype", "copy")
        return False
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Tuple) and node.slice.elts:
        first_el = node.slice.elts[0]
        if isinstance(first_el, ast.Constant) and first_el.value is None:
            return True
        if isinstance(first_el, ast.Attribute) and first_el.attr == "newaxis":
            return True
    return isinstance(node, ast.List) and len(node.elts) == 1 and isinstance(node.elts[0], (ast.List, ast.Tuple))


def _expr_uses_single_row(node: ast.AST, single_row_vars: set[str]) -> bool:
    if _is_single_row_expr(node):
        return True
    if isinstance(node, ast.Name) and node.id in single_row_vars:
        return True
    if isinstance(node, ast.Call) and _call_name(node) in ("array", "asarray", "float32", "float64"):
        return any(_expr_uses_single_row(a, single_row_vars) for a in node.args)
    return False


def _self_attrs_in(node: ast.AST) -> set[str]:
    attrs: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "self":
            attrs.add(sub.attr)
    return attrs


def _assigned_self_attr(target: ast.AST) -> str | None:
    cur = target
    while isinstance(cur, ast.Subscript):
        cur = cur.value
    if isinstance(cur, ast.Attribute) and isinstance(cur.value, ast.Name) and cur.value.id == "self":
        return cur.attr
    return None


def find_unbatched_tabular_predict_in_files(sources: Mapping[str, str]) -> list[tuple[str, str]]:
    """Detect per-target/per-horizon unbatched ``ecogym_models.predict_tabular`` inside ``forecast()`` loops.

    Catches the V14 short-panel ``3a58b63f50`` anti-pattern where ``forecast()`` loops (including nested
    comprehensions) over targets and horizons calling ``predict_tabular(handle, x_1row)`` directly or via
    arbitrary N-hop wrappers (e.g. ``_outer -> _blend_predict -> _TabPFNWrap.predict -> predict_tabular``),
    while avoiding false positives when a batched ``predict_tabular`` wrapper coexists with unrelated classical
    ``.predict()`` calls (e.g. sklearn Ridge) or unrelated ``.reshape(1, -1)`` scaler calls.
    """

    parsed: dict[str, ast.Module] = {}
    uses_predict_tabular = False
    direct_callees: set[str] = {"predict_tabular"}
    wrapper_classes: set[str] = set()
    wrapper_generic_methods: set[str] = set()
    all_funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

    for rel, src in sources.items():
        if not isinstance(src, str) or not src:
            continue
        try:
            tree = ast.parse(src, filename=str(rel))
        except SyntaxError:
            continue
        parsed[str(rel)] = tree
        if "predict_tabular" in _ast_calls(tree):
            uses_predict_tabular = True
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        all_funcs.append(item)
                        if "predict_tabular" in _ast_calls(item):
                            wrapper_classes.add(node.name)
                            if item.name in _TSFM_GENERIC_HELPER_NAMES:
                                wrapper_generic_methods.add(item.name)
                            else:
                                direct_callees.add(item.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_funcs.append(node)
                if "predict_tabular" in _ast_calls(node) and node.name not in _TSFM_GENERIC_HELPER_NAMES:
                    direct_callees.add(node.name)

    if not uses_predict_tabular:
        return []

    # Identify functions producing wrapper instances and `self.<attr>` attributes holding them.
    producer_funcs: set[str] = set(wrapper_classes)
    changed = True
    while changed:
        changed = False
        for fn in all_funcs:
            if fn.name in producer_funcs or fn.name in ("forecast",):
                continue
            if _ast_calls(fn) & producer_funcs:
                producer_funcs.add(fn.name)
                changed = True

    wrapper_attrs: set[str] = set()
    for tree in parsed.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and (_ast_calls(node.value) & producer_funcs):
                for tgt in node.targets:
                    attr = _assigned_self_attr(tgt)
                    if attr:
                        wrapper_attrs.add(attr)
            elif (
                isinstance(node, ast.AnnAssign)
                and node.value is not None
                and (_ast_calls(node.value) & producer_funcs)
            ):
                attr = _assigned_self_attr(node.target)
                if attr:
                    wrapper_attrs.add(attr)

    # Fixed-point N-hop propagation: direct tabular helpers vs generic `.predict()` helpers.
    generic_callees: set[str] = set()
    helper_self_attrs: dict[str, set[str]] = {}
    for fn in all_funcs:
        if fn.name not in ("forecast", "fit"):
            helper_self_attrs.setdefault(fn.name, set()).update(_self_attrs_in(fn))

    changed = True
    while changed:
        changed = False
        for fn in all_funcs:
            if fn.name in ("forecast", "fit") or fn.name in _TSFM_GENERIC_HELPER_NAMES:
                continue
            calls = _ast_calls(fn)
            if fn.name not in direct_callees:
                direct_hit = bool(calls & direct_callees)
                if not direct_hit and wrapper_attrs and wrapper_generic_methods:
                    for sub in ast.walk(fn):
                        if (
                            isinstance(sub, ast.Call)
                            and _call_name(sub) in wrapper_generic_methods
                            and (_self_attrs_in(sub.func) & wrapper_attrs)
                        ):
                            direct_hit = True
                            break
                if direct_hit:
                    direct_callees.add(fn.name)
                    changed = True
            if (
                fn.name not in direct_callees
                and fn.name not in generic_callees
                and wrapper_generic_methods
                and (calls & (wrapper_generic_methods | generic_callees))
            ):
                generic_callees.add(fn.name)
                changed = True

    def _call_is_tabular(call: ast.Call, var_attrs: Mapping[str, set[str]]) -> bool:
        cname = _call_name(call)
        if cname in direct_callees:
            return True
        if cname in wrapper_generic_methods:
            # Direct `obj.predict(...)` call inside `forecast()`
            recv_attrs = _self_attrs_in(call.func)
            if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                recv_attrs |= set(var_attrs.get(call.func.value.id, ()))
            if wrapper_attrs:
                return bool(recv_attrs & wrapper_attrs)
            if any(_NON_TABULAR_MODEL_NAME_RE.search(a) for a in recv_attrs):
                return False
            return bool(recv_attrs)
        if cname in generic_callees:
            # Helper (or N-hop chain) invoking a generic wrapper method like `.predict(X)`
            arg_attrs: set[str] = set(helper_self_attrs.get(cname, ()))
            for arg in list(call.args) + [kw.value for kw in call.keywords]:
                arg_attrs |= _self_attrs_in(arg)
                for sub in ast.walk(arg):
                    if isinstance(sub, ast.Name) and sub.id in var_attrs:
                        arg_attrs |= set(var_attrs[sub.id])
            if wrapper_attrs:
                return bool(arg_attrs & wrapper_attrs)
            if _NON_TABULAR_MODEL_NAME_RE.search(cname):
                return False
            return not (arg_attrs and all(_NON_TABULAR_MODEL_NAME_RE.search(a) for a in arg_attrs))
        return False

    def _scan_expr(
        expr: ast.AST,
        depth: int,
        single_row_vars: set[str],
        var_attrs: Mapping[str, set[str]],
    ) -> bool:
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            comp_depth = depth + len(expr.generators)
            for gen in expr.generators:
                if _scan_expr(gen.iter, depth, single_row_vars, var_attrs):
                    return True
                for cond in gen.ifs:
                    if _scan_expr(cond, comp_depth, single_row_vars, var_attrs):
                        return True
            return _scan_expr(expr.elt, comp_depth, single_row_vars, var_attrs)
        if isinstance(expr, ast.DictComp):
            comp_depth = depth + len(expr.generators)
            for gen in expr.generators:
                if _scan_expr(gen.iter, depth, single_row_vars, var_attrs):
                    return True
                for cond in gen.ifs:
                    if _scan_expr(cond, comp_depth, single_row_vars, var_attrs):
                        return True
            return _scan_expr(expr.key, comp_depth, single_row_vars, var_attrs) or _scan_expr(
                expr.value, comp_depth, single_row_vars, var_attrs
            )
        if isinstance(expr, ast.Call) and _call_is_tabular(expr, var_attrs):
            if depth >= 2:
                return True
            if depth >= 1 and any(
                _expr_uses_single_row(a, single_row_vars)
                for a in list(expr.args) + [kw.value for kw in expr.keywords]
            ):
                return True
        return any(_scan_expr(child, depth, single_row_vars, var_attrs) for child in ast.iter_child_nodes(expr))

    found: list[tuple[str, str]] = []
    for rel, tree in parsed.items():
        flagged = False
        for node in ast.walk(tree):
            if not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "forecast"):
                continue

            def _scan_stmts(
                stmts: Sequence[ast.stmt],
                depth: int,
                single_row_vars: set[str],
                var_attrs: dict[str, set[str]],
            ) -> bool:
                sr_vars = set(single_row_vars)
                v_attrs = {k: set(v) for k, v in var_attrs.items()}
                for stmt in stmts:
                    if isinstance(stmt, ast.Assign):
                        if _scan_expr(stmt.value, depth, sr_vars, v_attrs):
                            return True
                        is_sr = _expr_uses_single_row(stmt.value, sr_vars)
                        rhs_attrs = _self_attrs_in(stmt.value)
                        for sub in ast.walk(stmt.value):
                            if isinstance(sub, ast.Name) and sub.id in v_attrs:
                                rhs_attrs |= v_attrs[sub.id]
                        for tgt in stmt.targets:
                            if isinstance(tgt, ast.Name):
                                if is_sr:
                                    sr_vars.add(tgt.id)
                                else:
                                    sr_vars.discard(tgt.id)
                                if rhs_attrs:
                                    v_attrs[tgt.id] = set(rhs_attrs)
                                else:
                                    v_attrs.pop(tgt.id, None)
                        continue
                    if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                        if _scan_expr(stmt.value, depth, sr_vars, v_attrs):
                            return True
                        if isinstance(stmt.target, ast.Name):
                            if _expr_uses_single_row(stmt.value, sr_vars):
                                sr_vars.add(stmt.target.id)
                            else:
                                sr_vars.discard(stmt.target.id)
                            rhs_attrs = _self_attrs_in(stmt.value)
                            if rhs_attrs:
                                v_attrs[stmt.target.id] = set(rhs_attrs)
                            else:
                                v_attrs.pop(stmt.target.id, None)
                        continue
                    if isinstance(stmt, (ast.For, ast.AsyncFor)):
                        if _scan_expr(stmt.iter, depth, sr_vars, v_attrs):
                            return True
                        if _scan_stmts(stmt.body, depth + 1, sr_vars, v_attrs):
                            return True
                        if stmt.orelse and _scan_stmts(stmt.orelse, depth, sr_vars, v_attrs):
                            return True
                        continue
                    if isinstance(stmt, ast.While):
                        if _scan_expr(stmt.test, depth, sr_vars, v_attrs):
                            return True
                        if _scan_stmts(stmt.body, depth + 1, sr_vars, v_attrs):
                            return True
                        if stmt.orelse and _scan_stmts(stmt.orelse, depth, sr_vars, v_attrs):
                            return True
                        continue
                    # Recurse into non-loop control flow blocks and expressions
                    nested_blocks: list[Sequence[ast.stmt]] = []
                    for attr in ("body", "orelse", "finalbody"):
                        blk = getattr(stmt, attr, None)
                        if isinstance(blk, list) and blk and isinstance(blk[0], ast.stmt):
                            nested_blocks.append(blk)
                    if isinstance(stmt, ast.Try):
                        for hdl in stmt.handlers:
                            nested_blocks.append(hdl.body)
                    if nested_blocks:
                        if isinstance(stmt, ast.If) and _scan_expr(stmt.test, depth, sr_vars, v_attrs):
                            return True
                        if isinstance(stmt, (ast.With, ast.AsyncWith)):
                            for item in stmt.items:
                                if _scan_expr(item.context_expr, depth, sr_vars, v_attrs):
                                    return True
                        for blk in nested_blocks:
                            if _scan_stmts(blk, depth, sr_vars, v_attrs):
                                return True
                        continue
                    if _scan_expr(stmt, depth, sr_vars, v_attrs):
                        return True
                return False

            if _scan_stmts(node.body, 0, set(), {}):
                found.append((rel, node.name))
                flagged = True
                break
        if flagged:
            continue
    return found


def _audit_tsfm_latency_guardrails(
    program: Path | None = None,
    files: Mapping[str, str] | None = None,
) -> list[str]:
    warnings: list[str] = []
    sources: dict[str, str] = {}
    if isinstance(files, Mapping):
        for rel, src in files.items():
            if isinstance(src, str) and src:
                sources[str(rel)] = src[:300_000]
    elif program is not None:
        p = Path(program)
        if p.is_file() and not p.is_symlink() and p.suffix == ".py":
            with contextlib.suppress(OSError):
                sources[p.name] = p.read_text(encoding="utf-8", errors="replace")[:300_000]
        elif p.is_dir():
            for path in sorted(p.rglob("*.py")):
                if path.is_symlink() or not path.is_file():
                    continue
                rel_path = path.relative_to(p)
                if any(part in SKIP for part in rel_path.parts):
                    continue
                try:
                    sources[rel_path.as_posix()] = path.read_text(encoding="utf-8", errors="replace")[:300_000]
                except OSError:
                    continue
    for rel, _fn_name in find_tsfm_latency_kill_switch_in_files(sources):
        warnings.append(_tsfm_kill_switch_warning(rel))
    for rel, _fn_name in find_unbatched_tabular_predict_in_files(sources):
        warnings.append(
            f"性能告警（表格基座未批量单行循环推理）：`{rel}` 的 `forecast()` 在逐目标/逐时距循环内逐行调用 "
            "`ecogym_models.predict_tabular`（如每次仅传 `(1, F)` 单行矩阵）。"
            "对 `tabpfn_v2` / `tabicl_v2` 等表格基座，单行反复推理会将评测耗时放大 10–30 倍（实测单任务达 30 分钟）；"
            "请先在循环外收集同一句柄的全部目标特征拼成 `(n_targets, F)` 批量矩阵，"
            "跨多个句柄时优先调用一次 `ecogym_models.predict_tabular_batch([(h1, X1), (h2, X2), ...])`。"
        )
    return warnings


def builtin_submission_audit(
    summary: dict[str, Any],
    selection: dict[str, Any],
    *,
    start_digest: str | None = None,
    digest: str | None = None,
    start_cells: Mapping[str, Any] | None = None,
    start_score: float | None = None,
    scalar_only: bool = False,
    program: Path | None = None,
    files: Mapping[str, str] | None = None,
) -> list[str]:
    """Deterministic local-check warnings surfaced directly to the inner agent on evaluate_local/submit."""

    warnings: list[str] = []
    if program is not None or files is not None:
        warnings.extend(_audit_tsfm_latency_guardrails(program=program, files=files))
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
                 grace_seconds: float = 0.0,
                 require_probes: bool = False,
                 model_context: Any | None = None) -> None:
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
        self.require_probes = bool(require_probes)
        self.model_context = _active_model_context(model_context)
        self.selection_policy = selection_policy
        self._reuse_local = (runtime is not None) if reuse_local is None else reuse_local
        self._local_cache: dict[tuple[str, str], tuple[dict[str, Any], Evaluation]] = {}
        self._local_probe_cache: dict[str, dict[str, Any]] = {}
        if (self._reuse_local and start and start.get("healthy")
                and "digest" in start and "report" in start and "evaluation" in start):
            self._local_cache[(start["digest"], LOCAL_STAGE)] = (start["report"], start["evaluation"])
            if (
                isinstance(start.get("probes"), Mapping)
                and not _is_transient_local_probe(start.get("probes"))
            ):
                self._local_probe_cache[str(start["digest"])] = copy.deepcopy(dict(start["probes"]))
        self.submissions: list[dict[str, Any]] = []
        self.evaluations = 0
        self.fresh_evaluations = 0  # non-cached evaluate_local calls (so cached re-checks do not trigger follow-ups)
        # digest -> 1-based query index at first healthy evaluation (so later retries do not retroactively raise
        # the Ladder margin for an already-evaluated passing snapshot)
        self._unique_eval_digests: dict[str, int] = {}
        self._unique_eval_scores: list[tuple[str, float]] = []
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
                 + ("反事实物理探针摘要（probes）、" if getattr(self.bench.task, "probes", None) else "")
                 + "替换条件、用时和错误信息。不会提交。",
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
            judge_extra = {"model_context": self.model_context} if self.model_context is not None else {}
            report, evaluation = judge_program(self.bench, program, stage, self.runtime, limits=self.limits,
                                               cancel=stop_event, **judge_extra)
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
            ctx_extra = {"model_context": self.model_context} if self.model_context is not None else {}
            if self.start_cache is not None and start_digest:
                found, cached_pre = self.start_cache.get_pre(self.bench, start_digest, self.limits, **ctx_extra)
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
                    limits=self.limits, cancel=stop_event, judge=judge_program, **ctx_extra,
                )
            if not _healthy(report):
                return None
            self.start["pre_evaluation"] = evaluation
            if self.start_cache is not None and start_digest:
                self.start_cache.set_pre(self.bench, start_digest, self.limits, evaluation, **ctx_extra)
            return evaluation

    def _unique_eval_count(self, digest: str | None, *, healthy: bool) -> int:
        start_digest = self.start.get("digest") if self.start else None
        with self._lock:
            if healthy and digest and digest != start_digest:
                if digest not in self._unique_eval_digests:
                    self._unique_eval_digests[digest] = len(self._unique_eval_digests) + 1
                return self._unique_eval_digests[digest]
            return len(self._unique_eval_digests)

    def _start_local_score(self) -> float | None:
        if self.start is None:
            return None
        raw = (self.start.get("local") or {}).get("score")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
            return float(raw)
        if "evaluation" in self.start:
            val = self.start["evaluation"].score()
            if math.isfinite(val):
                return float(val)
        return None

    def _ladder_free_evals(self) -> int:
        start_score = self._start_local_score()
        if start_score is not None and start_score >= LADDER_STRONG_START_SCORE:
            return LADDER_STRONG_FREE_EVALS
        return LADDER_FREE_EVALS

    def _effective_margin(self, unique_evals: int) -> float:
        return effective_replace_margin(self._start_local_score(), unique_evals)

    def _run_local(self, kind: str) -> tuple[int, str, Path, dict[str, Any], bool, dict[str, Any]]:
        number, digest, program, summary, accepted, selection, _evaluation = self._run_local_with_eval(kind)
        return number, digest, program, summary, accepted, selection

    def _run_local_with_eval(
        self, kind: str
    ) -> tuple[int, str, Path, dict[str, Any], bool, dict[str, Any], Evaluation]:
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
        start_digest = self.start.get("digest") if self.start else None
        if accepted and digest and digest != start_digest:
            wf_s = selection.get("walk_forward_score")
            tracked_s = (
                float(wf_s)
                if isinstance(wf_s, (int, float)) and math.isfinite(float(wf_s))
                else float(report["score"])
            )
            if math.isfinite(tracked_s):
                with self._lock:
                    if not any(d == digest for d, _ in self._unique_eval_scores):
                        self._unique_eval_scores.append((digest, tracked_s))
        return number, digest, program, summary, accepted, selection, evaluation

    def _start_local_probes(
        self,
        *,
        cancel: threading.Event | None = None,
        check_open: bool = True,
        ignore_deadline: bool = False,
        grace_seconds: float = 0.0,
    ) -> dict[str, Any] | None:
        if not self.start or not self.start.get("healthy"):
            return None
        existing_start = self.start.get("probes")
        if (
            isinstance(existing_start, Mapping)
            and not _is_transient_local_probe(existing_start)
        ):
            return copy.deepcopy(dict(existing_start))
        start_dig = str(self.start.get("digest") or "")
        if not start_dig:
            return None
        with self._lock:
            cached = self._local_probe_cache.get(start_dig)
        if cached is not None and not _is_transient_local_probe(cached):
            return copy.deepcopy(cached)
        start_prog = self.start.get("program")
        if not start_prog:
            return None
        start_summary: dict[str, Any] = dict(self.start.get("local") or {"status": "ok"})
        if start_summary.get("fit_seconds") is None and isinstance(self.start.get("report"), Mapping):
            rep_fit = self.start["report"].get("fit_seconds")
            if rep_fit is not None:
                start_summary["fit_seconds"] = rep_fit
        extra_kw: dict[str, Any] = {}
        if cancel is not None or not check_open or ignore_deadline or grace_seconds > 0.0:
            extra_kw = {
                "cancel": cancel,
                "check_open": check_open,
                "ignore_deadline": ignore_deadline,
                "grace_seconds": grace_seconds,
            }
        res = self._run_local_probes(
            Path(start_prog),
            start_dig,
            self.start.get("evaluation"),
            start_summary,
            **extra_kw,
        )
        if (
            res is not None
            and str(res.get("status") or "").strip().lower() not in ("skipped_low_budget", "skipped_inactive", "error")
        ):
            with self._lock:
                self._local_probe_cache[start_dig] = copy.deepcopy(res)
                self.start["probes"] = copy.deepcopy(res)
        return res

    def _apply_local_probe_guard(
        self,
        selection: dict[str, Any],
        probes: Mapping[str, Any] | None,
        *,
        accepted: bool,
        cancel: threading.Event | None = None,
        check_open: bool = True,
        ignore_deadline: bool = False,
        grace_seconds: float = 0.0,
    ) -> tuple[dict[str, Any], str | None]:
        """Apply ``walk_forward/1`` probe non-regression check/warning against starting template probes."""

        if (
            self.selection_policy != WALK_FORWARD_SELECTION
            or probes is None
            or not (self.require_probes or (self.start is not None and isinstance(self.start.get("probes"), Mapping)))
        ):
            return selection, None
        cand_status = str(probes.get("status") or "").strip().lower()
        if self.require_probes and accepted and selection.get("passed") and cand_status != "error":
            start_probes = self._start_local_probes(
                cancel=cancel,
                check_open=check_open,
                ignore_deadline=ignore_deadline,
                grace_seconds=grace_seconds,
            )
        elif (
            self.start is not None
            and isinstance(self.start.get("probes"), Mapping)
            and not _is_transient_local_probe(self.start.get("probes"))
        ):
            start_probes = copy.deepcopy(dict(self.start["probes"]))
        else:
            start_probes = None
        return apply_probe_non_regression_guard(
            selection, probes, start_probes, require_probes=self.require_probes
        )

    def _run_local_probes(
        self,
        program: Path,
        digest: str,
        evaluation: Evaluation | None,
        summary: Mapping[str, Any],
        *,
        cancel: threading.Event | None = None,
        check_open: bool = True,
        ignore_deadline: bool = False,
        grace_seconds: float = 0.0,
    ) -> dict[str, Any] | None:
        if not getattr(self.bench.task, "probes", None):
            return None
        if summary.get("status") != "ok" or self.runtime is None:
            return None
        with self._lock:
            cached = self._local_probe_cache.get(digest)
        if cached is not None and not _is_transient_local_probe(cached):
            return copy.deepcopy(cached)
        left = self._current_deadline() + max(0.0, float(grace_seconds)) - clock.now()
        raw_obs_fit = summary.get("fit_seconds")
        obs_fit = (
            float(raw_obs_fit)
            if isinstance(raw_obs_fit, (int, float))
            and not isinstance(raw_obs_fit, bool)
            and math.isfinite(float(raw_obs_fit))
            and float(raw_obs_fit) > 0.0
            else 0.0
        )
        desired_fit = max(
            LOCAL_PROBE_MAX_SECONDS * 0.5,
            min(LOCAL_PROBE_MAX_FIT_SECONDS, obs_fit * 1.5 + 15.0),
        )
        desired_total = max(
            LOCAL_PROBE_MAX_SECONDS,
            min(LOCAL_PROBE_MAX_TOTAL_SECONDS, desired_fit + 30.0),
        )
        cap_s = desired_total if ignore_deadline else min(desired_total, max(10.0, left - 5.0))
        fit_cap = min(desired_fit, max(5.0, cap_s - 10.0 if cap_s > 20.0 else cap_s * 0.5))
        forecast_cap = max(5.0, min(LOCAL_PROBE_MAX_SECONDS * 0.5, cap_s * 0.5))
        eff_fit_cap = min(self.limits.fit_seconds, fit_cap)
        unclamped_fit = min(self.limits.fit_seconds, desired_fit)
        min_fit_needed = min(unclamped_fit, obs_fit * 1.1 + 2.0) if obs_fit > 0.0 else 0.0
        if not ignore_deadline and (
            left < LOCAL_PROBE_MIN_BUDGET_LEFT_SECONDS
            or (
                obs_fit > 0.0
                and fit_cap + SCORE_TOLERANCE < desired_fit
                and eff_fit_cap + SCORE_TOLERANCE < min_fit_needed
            )
        ):
            return {
                "passed": None,
                "failed": None,
                "skipped": None,
                "evaluated": 0,
                "total": len(self.bench.task.probes),
                "pass_rate": None,
                "all_passed": None,
                "status": "skipped_low_budget",
                "sample_size": LOCAL_PROBE_SAMPLE_SIZE,
                "failed_probes": [],
            }
        probe_limits = replace(
            self.limits,
            total_seconds=min(self.limits.total_seconds, cap_s),
            fit_seconds=eff_fit_cap,
            forecast_seconds=min(self.limits.forecast_seconds, forecast_cap),
        )
        eff_cancel = self.closing if (cancel is None and check_open) else cancel
        try:
            with self._slots:
                if check_open:
                    self._open()
                with self._lock:
                    cached = self._local_probe_cache.get(digest)
                if cached is not None and not _is_transient_local_probe(cached):
                    return copy.deepcopy(cached)
                probe_res = run_local_counterfactual_probes(
                    self.bench,
                    program,
                    self.runtime,
                    base_evaluation=evaluation,
                    limits=probe_limits,
                    sample_size=LOCAL_PROBE_SAMPLE_SIZE,
                    cancel=eff_cancel,
                    model_context=self.model_context,
                )
        except Cancelled:
            raise
        except (SandboxUnavailable, Exception) as exc:
            probe_res = {
                "passed": 0,
                "failed": len(self.bench.task.probes),
                "skipped": 0,
                "evaluated": len(self.bench.task.probes),
                "total": len(self.bench.task.probes),
                "pass_rate": 0.0,
                "all_passed": False,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}"[:200],
                "sample_size": LOCAL_PROBE_SAMPLE_SIZE,
                "failed_probes": [],
            }
        if probe_res is not None and not _is_transient_local_probe(probe_res):
            with self._lock:
                self._local_probe_cache[digest] = copy.deepcopy(probe_res)
        return probe_res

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
        local_probes: dict[str, Any] | None = None
        if self.require_probes and accepted and selection.get("passed"):
            local_probes = self._run_local_probes(
                program,
                digest,
                evaluation,
                summary,
                cancel=cancel,
                check_open=False,
                ignore_deadline=True,
            )
            selection, _ = self._apply_local_probe_guard(
                selection,
                local_probes,
                accepted=accepted,
                cancel=cancel,
                check_open=False,
                ignore_deadline=True,
            )
        self.event("episode_evaluated", {
            "n": number, "digest": digest, "local": summary, "local_selection": selection,
            "auto_workspace_check": True,
            **({"probes": local_probes} if local_probes is not None else {}),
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
            scalar_only=scalar_only, program=program,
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
        number, digest, program, summary, accepted, selection, evaluation = self._run_local_with_eval("evals")
        local_probes = self._run_local_probes(program, digest, evaluation, summary)
        selection, probe_guard_warn = self._apply_local_probe_guard(selection, local_probes, accepted=accepted)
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
        if probe_guard_warn:
            audit_warnings = [probe_guard_warn, *audit_warnings][:HOOK_MAX_WARNINGS]
        if isinstance(local_probes, Mapping) and local_probes.get("failed_probes"):
            pr = local_probes.get("pass_rate")
            pr_txt = f"{float(pr):.1%}" if isinstance(pr, (int, float)) else "?"

            def _fmt_failed_probe(fp: Mapping[str, Any]) -> str:
                exp_s = fp.get("expected_sign")
                obs_s = fp.get("observed_sign")
                exp_txt = f"{exp_s:+d}" if isinstance(exp_s, int) else "?"
                obs_txt = f"{obs_s:+d}" if isinstance(obs_s, int) else "NaN"
                extras: list[str] = []
                comp = fp.get("compliance_rate")
                if isinstance(comp, (int, float)) and not isinstance(comp, bool) and math.isfinite(float(comp)):
                    extras.append(f"合规率 {float(comp):.0%}")
                med = fp.get("median_delta")
                if isinstance(med, (int, float)) and not isinstance(med, bool) and math.isfinite(float(med)):
                    extras.append(f"中位Δ={float(med):+.4g}")
                fh = fp.get("failed_horizons")
                if isinstance(fh, list) and fh:
                    extras.append("失败步 h=" + ",".join(str(x) for x in fh[:4]))
                elif isinstance(fp.get("reason"), str) and fp["reason"] and fp["reason"] != "ok":
                    extras.append(str(fp["reason"]))
                extra_txt = ("，" + " / ".join(extras)) if extras else ""
                return f"{fp['relation']}（期望 {exp_txt}，实测 {obs_txt}{extra_txt}）"

            details = "；".join(
                _fmt_failed_probe(fp) for fp in (local_probes.get("failed_probes") or ())[:3]
            )
            audit_warnings = [
                *audit_warnings,
                f"本地反事实探针通过 {local_probes.get('passed')}/{local_probes.get('evaluated')} ({pr_txt})，"
                f"失败项：{details}。请检查已知未来控制特征与符号方向。",
            ][:HOOK_MAX_WARNINGS]
        free_evals = self._ladder_free_evals()
        if unique_evals >= free_evals and self.selection_policy != SINGLE_WINDOW_SELECTION:
            next_margin = self._effective_margin(unique_evals + 1)
            audit_warnings = [
                *audit_warnings,
                f"已用 {unique_evals} 次不同代码本地检验（前 {free_evals} 次免费）；"
                f"继续新增检验将使替换门槛按 Ladder 规则抬升至 {next_margin:+.4f}，"
                "建议先在拟合期内部切分滚动窗离线筛优后再调 evaluate_local。",
            ][:HOOK_MAX_WARNINGS]
        rescue = self._pacing_notice()
        wrap_up = self._wrap_up_notice()
        self.event("episode_evaluated", {"n": number, "digest": digest, "local": summary,
                                         "local_selection": selection,
                                         **({"probes": local_probes} if local_probes is not None else {}),
                                         **({"audit_warnings": audit_warnings} if audit_warnings else {}),
                                         **({"hook_error": hook_error} if hook_error else {})})
        return {"digest": digest[:12], "minutes_left": self._minutes_left(), "local_selection": selection, **summary,
                **({"probes": local_probes} if local_probes is not None else {}),
                **({"audit_warnings": audit_warnings} if audit_warnings else {}),
                **({"budget_rescue": rescue} if rescue else {}),
                **({"wrap_up_notice": wrap_up} if wrap_up else {})}

    def submit(self, note: str = "") -> dict[str, Any]:
        number, digest, program, summary, accepted, selection = self._run_local("submissions")
        with self._lock:
            cached_probes = copy.deepcopy(self._local_probe_cache.get(digest))
            cached_eval_entry = self._local_cache.get((digest, LOCAL_STAGE))
            evaluation = cached_eval_entry[1] if cached_eval_entry is not None else None
        if (
            cached_probes is None
            and self.require_probes
            and self.selection_policy == WALK_FORWARD_SELECTION
            and accepted
            and selection.get("passed")
        ):
            cached_probes = self._run_local_probes(
                program, digest, evaluation, summary, grace_seconds=self.grace_seconds
            )
        selection, probe_guard_warn = self._apply_local_probe_guard(
            selection, cached_probes, accepted=accepted, grace_seconds=self.grace_seconds
        )
        record = {"n": number, "digest": digest, "program": str(program), "accepted": accepted,
                  "note": str(note)[:4000], "at": time.time(), "local": summary, "local_selection": selection,
                  **({"probes": cached_probes} if cached_probes is not None else {})}
        self._record(self.submissions, record)
        replaces = self.replaces_start(record)
        audit_warnings, hook_error = self._audit_submission(program, digest, summary, selection)
        if probe_guard_warn:
            audit_warnings = [probe_guard_warn, *audit_warnings][:HOOK_MAX_WARNINGS]
        rescue = self._pacing_notice()
        wrap_up = self._wrap_up_notice()
        self.event("episode_submitted", {**{key: record[key] for key in ("n", "digest", "accepted", "note", "local",
                                                                        "local_selection")},
                                         "replaces_start": replaces,
                                         **({"probes": cached_probes} if cached_probes is not None else {}),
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
            elif reason == "probe_regression_above_cap":
                c_pr = selection.get("probe_pass_rate")
                s_pr = selection.get("start_probe_pass_rate")
                if isinstance(c_pr, (int, float)) and isinstance(s_pr, (int, float)):
                    detail = f"：本地反事实探针较起始模板大幅退步（{s_pr:.1%} -> {c_pr:.1%}）"
                else:
                    detail = "：本地反事实探针较起始模板大幅退步"
            elif reason == "probe_unverified_low_budget":
                detail = "：剩余预算不足未能完成本地反事实探针校验，require_probes 门控拦截替换"
            elif reason == "probe_eval_error":
                p_err = selection.get("probe_error")
                detail = (
                    f"：本地反事实探针执行失败（{p_err}），require_probes 门控按 fail-closed 拦截替换"
                    if p_err
                    else "：本地反事实探针执行失败，require_probes 门控按 fail-closed 拦截替换"
                )
            verdict = f"已接受，未达到本地替换条件{detail}。现在评分用{self.scored_text()}。{caution}"
        return {"n": number, "digest": digest[:12], "minutes_left": self._minutes_left(), "accepted": accepted,
                "replaces_start": replaces, "verdict": verdict, "local_selection": selection, **summary,
                **({"probes": cached_probes} if cached_probes is not None else {}),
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
           "WALK_FORWARD_PRE_NOISE_FLOOR", "WALK_FORWARD_PROBE_DROP_CAP", "WALK_FORWARD_PROBE_WARN_DROP",
           "WALK_FORWARD_SELECTION", "WALK_FORWARD_SMALL_WINDOW_LOSS_CAP",
           "WALK_FORWARD_WINDOW_LOSS_CAP", "EpisodeTools", "StartCache", "apply_probe_non_regression_guard",
           "build_probe_scenario", "builtin_submission_audit",
           "detect_tsfm_latency_kill_switch", "effective_replace_margin", "find_tsfm_latency_kill_switch_fn",
           "find_tsfm_latency_kill_switch_in_files",
           "instruction_warnings",
           "is_scalar_only_template_diff", "reuse_base_predictions", "rolling_selection",
           "run_audit_hook", "run_local_counterfactual_probes", "selection_rule_text", "snapshot",
           "starting_program", "submission_digest_of", "summarize_local_probes",
           "template_structure_warnings", "walk_forward_selection"]
