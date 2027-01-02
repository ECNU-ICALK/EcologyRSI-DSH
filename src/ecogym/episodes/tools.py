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
import inspect
import json
import math
import os
import re
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..evaluation.bootstrap import iid_counts, moving_counts
from ..evaluation.gates import CALIBRATED_PROBE_FLOOR, CALIBRATED_PROBE_RATCHET_CAP
from ..evaluation.harness import Bench, Evaluation
from ..evaluation.scoring import BlockSums, cell_objectives, objective
from ..evaluation.suite import evaluate_probe_gate, extract_diagnostic_violation_rate
from ..harness.modules import (
    RUNTIME_MODULES_PACKAGE,
    ModuleSpec,
    load_modules_isolated_from_dir,
    materialize_modules_from_dir_isolated,
)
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
    Run,
    Stream,
    calibration_pre_stage,
    judge_program,
    judge_protocol_for,
    predictor_spec,
    reference_scores,
    run_predictor,
    run_predictor_scenarios,
    stage_stream,
)
from .mcp import Tool, ToolError
from .module_runner import run_audit_rule_modules, run_sandboxed_module
from .sandbox import Runtime, SandboxUnavailable, confine_program, scratch_root, thread_limits
from .workspace import LOCAL_STAGE

MAX_FILES = 300
MAX_BYTES = 20_000_000
SKIP = {"__pycache__", ".git", "tmp", ".ipynb_checkpoints"}
NOTE_KINDS = ("finding", "lesson", "dead_end")
REPLACE_MARGIN = 0.02  # dimensionless scalar fallback margin when paired block SE is unavailable
MIN_REPLACE_MARGIN = 0.008  # dimensionless scalar fallback floor
STRONG_START_FLOOR = 0.05
HEADROOM_MARGIN_SCALE = 0.048
MIN_PRACTICAL_GAIN = 0.003  # minimum practical gain floor for paired-SE walk_forward/1 gating
SE_LADDER_C0 = 0.70  # base paired-SE multiplier (V31 SE-calibrated)
SE_LADDER_C1 = 0.30  # gentle logarithmic Ladder multiplier (calibrated in 0.25-0.35)
SE_PRE_Z = 0.90  # legacy/negative-wf pre-fold z-score (retained for backward compatibility)
STRONG_PRE_SE_Z = 1.65  # one-sided 95% z-score on pre-fold paired SE (replaces anti-conservative 0.75)
STRONG_PRE_MIN_TOL = 0.015  # minimum practical one-sided pre-fold tolerance when wf_delta >= 0
STRONG_PRE_MAX_CAP = 0.05  # hard drawdown cap on calibrated one-sided pre-fold tolerance
PRE_MAX_LOSS_CAP = 0.025  # transition baseline pre-fold noise floor (aligned with WALK_FORWARD_WINDOW_LOSS_CAP)
PRE_DEGENERATE_MIN_TARGET_UNITS = 6  # min active non-degenerate units per target for full pre_fold weight
PRE_DEGENERATE_MIN_CONTINUOUS_BLOCKS = 4  # min active non-degenerate blocks per target on continuous series
PRE_DEGENERATE_MIN_TARGET_ORIGINS = 12  # min active non-degenerate origins per target for full pre_fold weight
PRE_DEGENERATE_WEIGHT_CAP = 0.25  # legacy export retained for backward compatibility (weighting is now continuous)
PRE_DEGENERATE_MIN_WEIGHT = 0.05  # legacy export retained for backward compatibility (weighting is now continuous)
PRE_NEFF_FLOOR_CAP = 0.10  # hard upper cap on small-N_eff pre_fold sampling tolerance (aligned with horizon cap)
PRE_BLOCK_REF = 30  # well-powered block count reference (n >= 30 uses base SE_PRE_Z; small n scales by 1/sqrt(n))
PRE_SMALL_BLOCK_MAX_SCALE = 2.0  # upper bound on small-block 1/sqrt(n) scaling of pre-fold tolerance
NON_TRIVIAL_START_SCORE = 0.01  # minimum start local score to treat start as a non-naive (~0.0) fallback anchor
NAIVE_START_SCORE_THRESHOLD = 0.05  # start score <= 0.05 treated as naive baseline for baseline-aware pre-fold floor
NAIVE_START_PRE_SOFT_FLOOR = -PRE_MAX_LOSS_CAP  # bounded pre-fold dip tolerance on naive (~0.0) start when WF is strong
NAIVE_START_PRE_CATASTROPHIC_FLOOR = -0.50  # catastrophic pre-fold collapse floor when replacing a broken/naive start
NAIVE_START_COMPOSITE_UQ_WEIGHT = 0.75  # uq weight in baseline-aware composite floor for naive/probe-failing starts
NAIVE_START_COMPOSITE_PRE_WEIGHT = 0.25  # pre weight in baseline-aware composite floor for naive/probe-failing starts
NAIVE_START_COMPOSITE_PROBE_BONUS = 0.10  # probe-gain weight in baseline-aware composite floor on broken starts
NAIVE_START_STRONG_WF_SCORE = 0.03  # minimum positive walk-forward score for naive-start small pre-fold blip relaxation
UQ_CATASTROPHIC_HORIZON_MULT = 2.0  # single-fold catastrophic uq horizon guard multiplier when pre_fold is available
PRE_HORIZON_CATASTROPHIC_CAP = 0.10  # bounded single-horizon collapse cap on pre_fold when pre_start >= 0
PROBE_FIX_MIN_GAIN = 0.10  # minimum probe pass-rate gain (+10pp) to unblock strong-start probe-fix submissions
PROBE_REPAIR_MIN_GAIN = 0.15  # minimum probe jump (+15pp) when repairing a probe-failing strong start
PROBE_REPAIR_SKILL_TOL = 0.015  # bounded local skill tolerance (-0.015) when repairing a start below hard floor
CALIBRATED_PROBE_TARGET_BAR = 0.85  # calibrated target probe bar for inner-loop probe repair & Ladder guard
PROBE_BAR_REPAIR_UQ_TOL = 0.002  # non-regressing UQ skill tol (-0.002) when repairing up to target_probe_bar
PROBE_BAR_REPAIR_WF_TOL = 0.005  # non-regressing WF skill tol (-0.005) when repairing up to target_probe_bar
PROBE_COMPLIANCE_PREFERENCE_FLOOR = 0.70  # calibrated probe floor preferred in final() within PROBE_REPAIR_SKILL_TOL
KEEP_START_ZERO_EVAL_FLOOR = 0.10  # minimum start score (raised to max_ref_local) to permit 0-eval keep_start()


def keep_start_zero_eval_floor(max_ref_local: float | None = None) -> float:
    """Canonical minimum start local score permitting 0-eval ``keep_start()`` (shared with ``runner.py``)."""

    if (
        isinstance(max_ref_local, (int, float))
        and not isinstance(max_ref_local, bool)
        and math.isfinite(float(max_ref_local))
    ):
        return max(KEEP_START_ZERO_EVAL_FLOOR, float(max_ref_local))
    return KEEP_START_ZERO_EVAL_FLOOR
SUBMISSION_TIE_TOL = 1e-4  # score tie tolerance within which higher probe_pass_rate wins before earliest -n
SE_WINDOW_Z = 2.0  # sub-window drawdown multiplier on paired sub-window SE
SE_HORIZON_Z = 2.5  # per-horizon drawdown multiplier on paired horizon SE
PAIRED_SE_RESAMPLES = 250
LADDER_FREE_EVALS = 3  # first N distinct healthy local evaluations incur zero Ladder multiplier increase
LADDER_STRONG_FREE_EVALS = LADDER_FREE_EVALS  # legacy alias (no start>=0.15 cliff; unified Ladder free count)
LADDER_STEP_PENALTY = 0.0025  # legacy export retained for backward compatibility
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
RECOVERY_SCORE_FLOOR = -0.05
WALK_FORWARD_HORIZON_CAP = 0.05
WALK_FORWARD_HORIZON_MAX_CAP = 0.06  # upper cap on SE-widened walk-forward per-horizon loss tolerance
STRONG_TEMPLATE_SCORE_FLOOR = 0.15  # non-naive strong template threshold for tightened overwrite guards
STRONG_TEMPLATE_HORIZON_MIN_FLOOR = -0.02  # start template with any horizon below this is not genuinely strong
STRONG_TEMPLATE_STRICT_PRE_FLOOR = 0.20  # strong template threshold for uq_delta > 0 enforcement
STRONG_TEMPLATE_PROBE_FLOOR = 0.90  # legacy export retained for backward compatibility (no 0.05 cliff)
STRONG_TEMPLATE_HORIZON_CAP = 0.03  # minimum SE-calibrated per-horizon regression cap when overwriting strong templates
STRONG_TEMPLATE_PRE_SOFT_FLOOR = -0.005  # legacy export retained for backward compatibility
BLEND_SHRINKAGE_TOL = 0.001  # minimum margin by which 50/50 blend must beat candidate to emit blend_opportunity tip
LOCAL_ACTIVE_CONTROL_NONREG_TOL = 0.02  # tolerance on local active_control_pass_rate non-regression
WALK_FORWARD_WINDOW_LOSS_CAP = 0.025
SCORE_TOLERANCE = 1e-12
LOCAL_EVAL_PROBE_SAMPLE_SIZE = 10  # exploratory evaluate_local() inline/standalone probe sample size
LOCAL_SUBMIT_PROBE_SAMPLE_SIZE = 24  # formal submit() & ratchet snapshot probe sample size
LOCAL_PROBE_SAMPLE_SIZE = LOCAL_SUBMIT_PROBE_SAMPLE_SIZE  # preserved backwards-compatible alias
_DEFAULT_JUDGE_PROGRAM = judge_program
LOCAL_PROBE_MAX_SECONDS = 60.0
LOCAL_PROBE_MAX_FIT_SECONDS = 150.0  # fallback cap when standalone probe run is invoked without inline fit reuse
LOCAL_PROBE_MAX_TOTAL_SECONDS = 210.0
SUBMIT_PROBE_RUNTIME_WARN_SHARE = 0.75  # warn in evaluate_local when extrapolated 24-sample submit probe > 75% budget
MODE_B_RATCHET_UPGRADE_GRACE_SECONDS = 180.0
EPISODE_GPU_TOOL_EXTENSION_MAX_SECONDS = 900.0  # bounded Mode B GPU/warmup deadline allowance (not LLM stall cap)
EPISODE_GPU_TOOL_EXTENSION_BUDGET_SHARE = 0.40  # at most 40% of base episode budget extended for Mode B GPU/warmup time
LOCAL_PROBE_MIN_BUDGET_LEFT_SECONDS = 15.0
ERROR_ELIMINATION_SCORE_TOL = 1e-4  # non-inferiority tolerance for strict runtime error elimination tie-break
ERROR_ELIMINATION_MAX_VIOLATION_RATE = 0.05  # diagnostic violation gate ceiling for error-elimination tie-break
WALK_FORWARD_PROBE_DROP_CAP = 0.15
WALK_FORWARD_PROBE_WARN_DROP = 0.05
_PROBE_SIGN_EPS = 1e-9
_TRANSIENT_LOCAL_PROBE_STATUSES = ("skipped_low_budget", "error")


def _observed_sign_from_probe(entry: Mapping[str, Any]) -> int | None:
    raw = entry.get("active_median_delta")
    if not (isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw))):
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
    probe_hints: list[dict[str, Any]] = []
    seen_hint_keys: set[tuple[str, str]] = set()
    active_total = 0
    active_passed = 0
    inv_total = 0
    inv_passed = 0
    passed_invariance: list[str] = []
    failed_invariance: list[str] = []
    for item in raw_report.get("probes") or ():
        if not isinstance(item, Mapping):
            continue
        item_status = str(item.get("status") or "").strip().lower()
        if item_status.startswith("skipped") or (
            item_status not in ("passed", "failed") and item.get("passed") is None
        ):
            continue
        col = str(item.get("column") or "")
        target = str(item.get("target") or "")
        pname = str(item.get("name") or f"{col}->{target}")
        raw_sign = item.get("expected_sign", 0)
        exp_sign = int(raw_sign) if isinstance(raw_sign, (int, float)) and not isinstance(raw_sign, bool) else 0
        item_passed = item_status == "passed" if item_status in ("passed", "failed") else bool(item.get("passed"))
        if exp_sign == 0:
            inv_total += 1
            if item_passed:
                inv_passed += 1
                passed_invariance.append(pname)
            else:
                failed_invariance.append(pname)
        else:
            active_total += 1
            if item_passed:
                active_passed += 1
        raw_pms = item.get("past_missing_share")
        pms_val = (
            round(float(raw_pms), 4)
            if isinstance(raw_pms, (int, float)) and not isinstance(raw_pms, bool) and math.isfinite(float(raw_pms))
            else None
        )
        raw_hint = str(item.get("diagnostic_hint") or "").strip()
        if raw_hint:
            h_key = (pname, raw_hint)
            if h_key not in seen_hint_keys and len(probe_hints) < 6:
                seen_hint_keys.add(h_key)
                probe_hints.append({
                    "probe": pname,
                    **({"past_missing_share": pms_val} if pms_val is not None else {}),
                    "diagnostic_hint": raw_hint[:320],
                })
        if item_status != "failed":
            continue
        med = item.get("median_delta")
        act_med = item.get("active_median_delta")
        comp = item.get("compliance_rate")
        reason = str(item.get("reason") or "").strip()
        raw_horizons = item.get("horizons")
        failed_horizons: list[int] = []
        failed_horizon_reasons: dict[str, str] = {}
        raw_fhr = item.get("failed_horizon_reasons")
        if isinstance(raw_fhr, Mapping):
            for hk, hreason in raw_fhr.items():
                hk_str = str(hk).strip()
                hr = str(hreason or "").strip()
                if hk_str and hr and hr != "ok":
                    failed_horizon_reasons[hk_str] = hr
        if isinstance(raw_horizons, Mapping):
            for hk, hrep in raw_horizons.items():
                if not isinstance(hrep, Mapping):
                    continue
                if int(hrep.get("n") or 0) > 0 and hrep.get("passed") is False:
                    with contextlib.suppress(TypeError, ValueError):
                        failed_horizons.append(int(hk))
                    hk_str = str(hk).strip()
                    if hk_str and hk_str not in failed_horizon_reasons:
                        hr = str(hrep.get("reason") or "").strip()
                        if hr and hr != "ok":
                            failed_horizon_reasons[hk_str] = hr
            failed_horizons.sort()
        entry: dict[str, Any] = {
            "name": pname,
            "relation": f"{col} -> {target}",
            "control": col,
            "target": target,
            "expected_sign": exp_sign,
            "observed_sign": _observed_sign_from_probe(item),
            "median_delta": (
                round(float(med), 5)
                if isinstance(med, (int, float)) and not isinstance(med, bool) and math.isfinite(float(med))
                else None
            ),
            **(
                {"active_median_delta": round(float(act_med), 5)}
                if isinstance(act_med, (int, float)) and not isinstance(act_med, bool) and math.isfinite(float(act_med))
                else {}
            ),
            "compliance_rate": (
                round(float(comp), 4)
                if isinstance(comp, (int, float)) and not isinstance(comp, bool) and math.isfinite(float(comp))
                else None
            ),
        }
        if pms_val is not None:
            entry["past_missing_share"] = pms_val
        if raw_hint:
            entry["diagnostic_hint"] = raw_hint[:320]
        if reason and reason != "ok":
            entry["reason"] = reason
        if failed_horizons:
            entry["failed_horizons"] = failed_horizons
        if failed_horizon_reasons:
            entry["failed_horizon_reasons"] = failed_horizon_reasons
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
        **({"probe_diagnostic_hints": probe_hints} if probe_hints else {}),
        **(
            {
                "active_control_passed": active_passed,
                "active_control_total": active_total,
                "active_control_pass_rate": round(float(active_passed) / float(active_total), 4),
            }
            if active_total > 0
            else {}
        ),
        **(
            {
                "invariance_passed": inv_passed,
                "invariance_total": inv_total,
                "invariance_pass_rate": round(float(inv_passed) / float(inv_total), 4),
                "passed_invariance_probes": passed_invariance[:24],
                "failed_invariance_probes": failed_invariance[:24],
            }
            if inv_total > 0
            else {}
        ),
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
    """Build a ``ProbeScenario`` with counterfactual ``stage_future`` and ``stage_values`` overrides."""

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
    pert_values: np.ndarray | None = None
    frame = getattr(safe_origins, "_frame", None)
    base_cols = getattr(base_stream, "columns", None)
    base_vals_raw = getattr(base_stream, "values", None)
    if (
        frame is not None
        and hasattr(frame, "columns")
        and hasattr(frame, "episode")
        and hasattr(frame, "time")
        and base_cols
        and base_vals_raw is not None
        and n_orig > 0
        and all(col in frame.columns for col in base_cols)
    ):
        ep_arr = getattr(safe_origins, "episode", None)
        if ep_arr is not None and len(ep_arr) > 0:
            ep_code = int(ep_arr[0])
            ep_mask = frame.episode == ep_code
            ep_times = frame.time[ep_mask]
            stg_idx = np.searchsorted(ep_times, base_stream.time)
            if (
                stg_idx.size == base_stream.time.size
                and (stg_idx.size == 0 or int(stg_idx.max()) < ep_times.size)
                and np.array_equal(ep_times[stg_idx], base_stream.time)
            ):
                cand_vals = np.column_stack(
                    [np.asarray(frame.columns[col][ep_mask][stg_idx], dtype=np.float64) for col in base_cols]
                )
                base_vals = np.asarray(base_vals_raw, dtype=np.float64)
                if cand_vals.shape == base_vals.shape and not np.array_equal(
                    cand_vals, base_vals, equal_nan=True
                ):
                    pert_values = cand_vals
    return ProbeScenario(ask=ask, stage_future=pert_future, stage_values=pert_values)


class _CapturedProbePlan(Exception):
    def __init__(self, origins_list: list[Any]) -> None:
        self.origins_list = origins_list


def plan_local_probe_scenarios(
    bench: Bench,
    stage: str = LOCAL_STAGE,
    *,
    sample_size: int = LOCAL_PROBE_SAMPLE_SIZE,
) -> list[ProbeScenario]:
    """Deterministically plan the perturbed ``ProbeScenario``s for inline single-fit evaluation."""

    if not getattr(bench.task, "probes", None):
        return []
    base_stream, _ = stage_stream(bench, stage)
    max_h = bench.task.max_horizon

    class _Planner:
        def predict_many(self, origins_list: Sequence[Any], _ctx: Any) -> list[dict[str, np.ndarray]]:
            raise _CapturedProbePlan(list(origins_list))

    try:
        bench.run_counterfactual_probe(_Planner(), stage, equal_history=True, sample_size=sample_size)
    except _CapturedProbePlan as captured:
        scenarios: list[ProbeScenario] = []
        for safe_origins in captured.origins_list:
            if safe_origins.size == 0:
                continue
            if getattr(safe_origins, "_future_override", None) is None:
                continue
            scenarios.append(build_probe_scenario(safe_origins, base_stream, stage=stage, max_h=max_h))
        return scenarios
    return []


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
    precomputed_runs: Sequence[Run] | None = None,
    wall_deadline: float | None = None,
) -> dict[str, Any] | None:
    """Run lightweight counterfactual probes on ``LOCAL_STAGE`` for inner-loop ``evaluate_local`` feedback.

    When ``precomputed_runs`` (from an inline single-``fit()`` ``judge_program(..., probe_scenarios=...)`` call)
    matches the pending scenarios, scores them directly with zero additional sandbox launch or second ``fit()``.
    """

    if not getattr(bench.task, "probes", None):
        return None
    if precomputed_runs is None and not (program_dir / "predictor.py").is_file():
        return None
    eff_limits = limits or Limits()
    base_stream, _ = stage_stream(bench, LOCAL_STAGE)
    spec = predictor_spec(bench)
    max_h = bench.task.max_horizon
    targets = bench.task.target_names
    horizons = bench.task.horizons
    run_failures: list[str] = []
    probe_exc_count = 0
    probe_exc_asked = 0
    probe_exc_samples: list[str] = []
    probe_model_tool_seconds = 0.0
    probe_warmup_wait_seconds = 0.0
    probe_model_devices: set[str] = set()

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
                if precomputed_runs is not None and len(precomputed_runs) == len(pending) and all(
                    run.predicted.shape == (len(targets), len(horizons), int(sc.ask.size))
                    for (_, sc), run in zip(pending, precomputed_runs, strict=True)
                ):
                    runs = list(precomputed_runs)
                else:
                    scen_opt = (
                        _filter_optional_kwargs(run_predictor_scenarios, {"wall_deadline": wall_deadline})
                        if wall_deadline is not None
                        else {}
                    )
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
                        **scen_opt,
                    )
                nonlocal probe_model_tool_seconds, probe_warmup_wait_seconds
                batch_mtool = 0.0
                batch_ww = 0.0
                for _run_item in runs:
                    _raw_mt = getattr(_run_item, "model_tool_seconds", None)
                    if (
                        isinstance(_raw_mt, (int, float))
                        and not isinstance(_raw_mt, bool)
                        and math.isfinite(float(_raw_mt))
                        and float(_raw_mt) > 0.0
                    ):
                        batch_mtool = max(batch_mtool, float(_raw_mt))
                    _raw_ww = getattr(_run_item, "warmup_wait_seconds", None)
                    if (
                        isinstance(_raw_ww, (int, float))
                        and not isinstance(_raw_ww, bool)
                        and math.isfinite(float(_raw_ww))
                        and float(_raw_ww) > 0.0
                    ):
                        batch_ww = max(batch_ww, float(_raw_ww))
                    for _raw_d in (
                        *(getattr(_run_item, "model_tool_devices_used", ()) or ()),
                        getattr(_run_item, "model_tool_device_used", ""),
                    ):
                        _nd = EpisodeTools._normalize_device_name(_raw_d)
                        if _nd:
                            probe_model_devices.add(_nd)
                probe_model_tool_seconds += batch_mtool
                probe_warmup_wait_seconds += batch_ww
                for (orig_idx, _sc), run in zip(pending, runs, strict=True):
                    nonlocal probe_exc_count, probe_exc_asked
                    if run.status != "ok":
                        run_failures.append(f"probe_run_{run.status}")
                    r_err_cnt = int(getattr(run, "probe_error_count", 0) or 0)
                    r_ask_cnt = int(getattr(run, "probe_asked_count", 0) or int(_sc.ask.size))
                    if r_err_cnt > 0:
                        probe_exc_count += r_err_cnt
                        probe_exc_asked += max(1, r_ask_cnt)
                        for msg in (getattr(run, "errors", None) or ())[:3]:
                            if msg and msg not in probe_exc_samples and len(probe_exc_samples) < 5:
                                probe_exc_samples.append(str(msg)[:200])
                    elif r_ask_cnt > 0:
                        probe_exc_asked += r_ask_cnt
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
    exc_meta: dict[str, Any] = {}
    if probe_exc_count > 0:
        exc_meta = {
            "probe_exception_count": int(probe_exc_count),
            "probe_exception_rate": round(float(probe_exc_count) / float(max(1, probe_exc_asked)), 4),
            **({"probe_exception_samples": list(probe_exc_samples)} if probe_exc_samples else {}),
        }
    probe_devs_sorted = sorted(probe_model_devices)
    probe_primary_dev = (
        "cuda" if "cuda" in probe_devs_sorted
        else ("mps" if "mps" in probe_devs_sorted else ("cpu" if "cpu" in probe_devs_sorted else ""))
    )
    mtool_meta: dict[str, Any] = {
        **({"model_tool_seconds": round(probe_model_tool_seconds, 3)} if probe_model_tool_seconds > 0.0 else {}),
        **({"warmup_wait_seconds": round(probe_warmup_wait_seconds, 3)} if probe_warmup_wait_seconds > 0.0 else {}),
        **({"model_tool_device_used": probe_primary_dev} if probe_primary_dev else {}),
        **({"model_tool_devices_used": probe_devs_sorted} if probe_devs_sorted else {}),
    }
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
                **exc_meta,
                **mtool_meta,
            }
        return {**compact, **exc_meta, **mtool_meta, "status": "error", "error": err_tag, "all_passed": False}
    if compact is not None and (exc_meta or mtool_meta):
        return {**compact, **exc_meta, **mtool_meta}
    return compact


def _se_ladder_multiplier(unique_evals: int) -> float:
    q = max(1, int(unique_evals))
    q_free = max(1, int(LADDER_FREE_EVALS))
    return SE_LADDER_C0 + SE_LADDER_C1 * math.sqrt(max(0.0, math.log(max(1.0, float(q) / float(q_free)))))


def paired_block_se_stats(
    candidate: Evaluation,
    start: Evaluation,
    *,
    subset: np.ndarray | None = None,
    resamples: int = PAIRED_SE_RESAMPLES,
) -> dict[str, Any]:
    """Paired moving-block bootstrap SE for overall objective, per-horizon scores, and chronological sub-windows."""

    empty: dict[str, Any] = {"se": None, "horizons": {}, "windows": []}
    try:
        cand_sums = candidate.sums(subset)
        start_sums = start.sums(subset)
        stage = candidate.stage
        weights = np.asarray(stage.weights, dtype=np.float64)
        cells = stage.cells
    except (AttributeError, TypeError, ValueError):
        return empty
    if (
        cand_sums.blocks.size < 2
        or start_sums.blocks.size != cand_sums.blocks.size
        or not np.array_equal(cand_sums.blocks, start_sums.blocks)
        or weights.size != len(cells)
        or float(weights.sum()) <= 0.0
    ):
        return empty

    n_blocks = int(cand_sums.blocks.size)
    block_list = [int(b) for b in cand_sums.blocks.tolist()]
    block_len = max(1, min(3, n_blocks // 3))
    seed_mat = {
        "paired_se": str(getattr(stage, "name", "")),
        "blocks": block_list,
        "subset_n": int(np.count_nonzero(subset)) if subset is not None else int(getattr(stage, "size", 0)),
    }
    counts = moving_counts(block_list, block_len, int(resamples), seed_mat)
    if counts is None:
        counts = iid_counts(n_blocks, int(resamples), seed_mat)

    c_tot = cand_sums.total(counts)
    s_tot = start_sums.total(counts)
    raw_overall_draws = objective(c_tot, weights) - objective(s_tot, weights)
    valid_overall = (c_tot.eligible > 0).any(axis=0) & (s_tot.eligible > 0).any(axis=0)
    overall_draws = raw_overall_draws[valid_overall] if np.any(valid_overall) else raw_overall_draws
    fin_overall = overall_draws[np.isfinite(overall_draws)]
    se_overall = float(np.std(fin_overall, ddof=1)) if fin_overall.size >= 2 else None

    c_cells = cell_objectives(c_tot)
    s_cells = cell_objectives(s_tot)
    c_active = c_tot.eligible > 0
    s_active = s_tot.eligible > 0

    horizon_se: dict[int, float] = {}
    by_h: dict[int, list[int]] = {}
    for ci, cell in enumerate(cells):
        by_h.setdefault(int(cell.horizon), []).append(ci)
    for h, idxs in by_h.items():
        hw = weights[idxs]
        if float(hw.sum()) <= 0.0:
            continue
        c_eff_w = np.where(c_active[idxs], hw[:, None], 0.0)
        s_eff_w = np.where(s_active[idxs], hw[:, None], 0.0)
        c_w_sum = c_eff_w.sum(axis=0)
        s_w_sum = s_eff_w.sum(axis=0)
        valid_h = (c_w_sum > 0.0) & (s_w_sum > 0.0)
        if not np.any(valid_h):
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            c_h = (c_eff_w * c_cells[idxs]).sum(axis=0) / c_w_sum
            s_h = (s_eff_w * s_cells[idxs]).sum(axis=0) / s_w_sum
        h_draws = (c_h - s_h)[valid_h]
        fin_h = h_draws[np.isfinite(h_draws)]
        if fin_h.size >= 2:
            horizon_se[h] = float(np.std(fin_h, ddof=1))

    window_se: list[float | None] = []
    if subset is None and n_blocks >= MIN_BLOCKS:
        for w_idx, w_blocks in enumerate(np.array_split(cand_sums.blocks, WINDOW_COUNT)):
            w_n = int(w_blocks.size)
            if w_n < 2:
                window_se.append(None)
                continue
            w_pos = np.searchsorted(cand_sums.blocks, w_blocks)
            c_sub = BlockSums(
                cand_sums.blocks[w_pos],
                cand_sums.eligible[:, w_pos],
                cand_sums.n[:, w_pos],
                cand_sums.sse_method[:, w_pos],
                cand_sums.sse_base[:, w_pos],
            )
            s_sub = BlockSums(
                start_sums.blocks[w_pos],
                start_sums.eligible[:, w_pos],
                start_sums.n[:, w_pos],
                start_sums.sse_method[:, w_pos],
                start_sums.sse_base[:, w_pos],
            )
            w_list = [int(b) for b in w_blocks.tolist()]
            w_len = max(1, min(2, w_n // 2))
            w_seed = {**seed_mat, "window": w_idx, "w_blocks": w_list}
            w_counts = moving_counts(w_list, w_len, int(resamples), w_seed)
            if w_counts is None:
                w_counts = iid_counts(w_n, int(resamples), w_seed)
            w_draws = objective(c_sub.total(w_counts), weights) - objective(s_sub.total(w_counts), weights)
            fin_w = w_draws[np.isfinite(w_draws)]
            window_se.append(float(np.std(fin_w, ddof=1)) if fin_w.size >= 2 else None)

    return {"se": se_overall, "horizons": horizon_se, "windows": window_se}


def paired_block_se(
    candidate: Evaluation,
    start: Evaluation,
    *,
    subset: np.ndarray | None = None,
    resamples: int = PAIRED_SE_RESAMPLES,
) -> float | None:
    """Paired moving-block bootstrap standard error of ``candidate.score() - start.score()``."""

    val = paired_block_se_stats(candidate, start, subset=subset, resamples=resamples).get("se")
    return float(val) if isinstance(val, (int, float)) and math.isfinite(float(val)) else None


def effective_replace_margin(
    start_score: float | None,
    unique_evals: int = 0,
    *,
    paired_se: float | None = None,
    min_floor: float = MIN_PRACTICAL_GAIN,
) -> float:
    """Paired-SE + gentle logarithmic Ladder margin, with smooth dimensionless scalar fallback.

    When ``paired_se`` is supplied and positive, applies:
        ``max(min_floor, paired_se * (c_0 + c_1 * sqrt(max(0, log(max(1, q / q_free))))))``
    with ``c_0 = SE_LADDER_C0`` (0.70), ``c_1 = SE_LADDER_C1`` (0.30), ``q_free = LADDER_FREE_EVALS`` (3).
    When only scalar ``start_score`` is supplied (legacy unit tests or pre-eval display), uses a continuous
    dimensionless fallback with no score-threshold cliffs.
    """

    if (
        paired_se is not None
        and isinstance(paired_se, (int, float))
        and not isinstance(paired_se, bool)
        and math.isfinite(float(paired_se))
        and float(paired_se) > 1e-9
    ):
        return round(max(float(min_floor), float(paired_se) * _se_ladder_multiplier(unique_evals)), 6)

    if start_score is None or not math.isfinite(start_score):
        base = REPLACE_MARGIN
    else:
        excess = max(0.0, float(start_score) - STRONG_START_FLOOR)
        base = max(MIN_REPLACE_MARGIN, min(REPLACE_MARGIN, REPLACE_MARGIN - HEADROOM_MARGIN_SCALE * excess))
    ladder_scale = _se_ladder_multiplier(unique_evals) / SE_LADDER_C0
    return round(min(base + LADDER_MAX_PENALTY, base * ladder_scale), 6)


def selection_rule_text(policy: str) -> str:
    if policy == SINGLE_WINDOW_SELECTION:
        return f"评分用最后一次被接受、且本地总分比起始程序高至少 {REPLACE_MARGIN:g} 的提交，否则用起始程序。"
    if policy == WALK_FORWARD_SELECTION:
        return (
            f"候选须完成本地检验并覆盖所有计分格；相对有效起始程序，按成对移动块自助标准误 SE_paired 判定："
            f"两折平均增益须达到 max({MIN_PRACTICAL_GAIN:g}, SE_wf_paired × ({SE_LADDER_C0:g} + "
            f"{SE_LADDER_C1:g}√ln(max(1, q/{LADDER_FREE_EVALS}))))"
            f"（前 {LADDER_FREE_EVALS} 次不同代码检验无额外 Ladder 抬升）、"
            f"3 个子窗口与各时距均无超出配对 SE 尺度的显著退化、"
            f"在拟合期内部留出的更早因果前滚折上不显著退化"
            f"（双折非负时 pre_delta ≥ -min({STRONG_PRE_MAX_CAP:g}, max({STRONG_PRE_MIN_TOL:g}, "
            f"{STRONG_PRE_SE_Z:g}·SE_pre_paired))；前滚折有效独立单元不足时自动降权并附带诊断）。"
            "满足条件的提交中双折均分最高者用于评分，没有通过则继续用起始程序；"
            "拟合期过短不足以切分前滚折时退回近期窗口检验；起始程序无效时可用通过完整性检验的提交恢复。"
        )
    if policy not in (BEST_LOCAL_SELECTION, ROLLING_SELECTION):
        raise ValueError(f"unknown local selection policy {policy!r}")
    windows = (f"将至少 {MIN_BLOCKS} 个时间块顺序分成 {WINDOW_COUNT} 个窗口，至少两个窗口进步，"
               f"每个窗口的退化不得超过 {WINDOW_LOSS_CAP:g}。" if policy == ROLLING_SELECTION
               else f"本地结果附带 {WINDOW_COUNT} 个窗口的稳定性诊断。")
    return (f"候选须完成本地检验并覆盖所有计分格；相对有效起始程序，本地总分须提高至少有效替换门槛"
            f"（前 {LADDER_FREE_EVALS} 次不同代码检验无额外 Ladder 抬升）。"
            f"{windows}满足条件的提交中本地总分最高者用于评分，"
            "没有通过的提交则继续用起始程序。起始程序无效时，可用通过完整性检验的提交恢复。")


def _healthy(report: dict[str, Any]) -> bool:
    return (report["status"] == "ok" and report["origins"] > 0 and report["coverage"] == 1
            and math.isfinite(report["score"]))


def _is_empty_local_stage(report: Mapping[str, Any], evaluation: Evaluation | None = None) -> bool:
    """True when the local stage itself legitimately has zero eligible origins (``stage_origins == 0``)."""

    raw_origins = report.get("origins")
    if isinstance(raw_origins, (int, float)) and not isinstance(raw_origins, bool):
        return int(raw_origins) == 0
    stage = getattr(evaluation, "stage", None)
    return stage is not None and int(getattr(stage, "size", 0)) == 0


def _check_empty_local_program_syntax(program: Path | None) -> tuple[bool, str | None]:
    """Verify submission Python files parse cleanly and ``predictor.py`` exists."""

    if program is None or not program.is_dir():
        return True, None
    pred_path = program / "predictor.py"
    if not pred_path.is_file():
        return False, "missing predictor.py"
    for py_path in sorted(program.rglob("*.py")):
        if py_path.is_symlink() or not py_path.is_file():
            continue
        if any(part in SKIP for part in py_path.relative_to(program).parts[:-1]):
            continue
        if _skip_submission_file(py_path.name):
            continue
        try:
            src = py_path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(py_path.name))
        except (OSError, SyntaxError, ValueError) as exc:
            rel = py_path.relative_to(program).as_posix()
            return False, f"syntax error in {rel}: {type(exc).__name__}: {exc}"[:200]
    return True, None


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


def _is_transient_local_probe(summary: Any) -> bool:
    if not isinstance(summary, Mapping):
        return False
    return str(summary.get("status") or "").strip().lower() in _TRANSIENT_LOCAL_PROBE_STATUSES


def _probe_summary_sample_size(
    summary: Mapping[str, Any] | None,
    default: int = LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
) -> int:
    """Resolve the positive integer sample size recorded on a local probe summary."""

    if isinstance(summary, Mapping):
        raw_n = summary.get("sample_size")
        if isinstance(raw_n, (int, float)) and not isinstance(raw_n, bool) and math.isfinite(float(raw_n)):
            n = int(raw_n)
            if n > 0:
                return n
    return max(1, int(default))


def _probe_tier_for_sample_size(sample_size: int) -> str:
    return "fast_eval" if int(sample_size) <= LOCAL_EVAL_PROBE_SAMPLE_SIZE else "submit_full"


def _lookup_probe_cache(
    cache: dict[Any, dict[str, Any]],
    digest: str | None,
    required_n: int,
    *,
    pop: bool = False,
) -> dict[str, Any] | None:
    """Look up a probe cache keyed by ``(digest, sample_size)`` using superset-only matching.

    Returns the entry for ``digest`` with the smallest ``cached_n >= required_n`` (a cached
    24-sample submit result satisfies a 10-sample ``evaluate_local`` lookup, while a cached
    10-sample eval result NEVER satisfies a 24-sample ``submit`` or ratchet lookup).
    """

    if not digest or not cache:
        return None
    req = max(1, int(required_n))
    best_key: Any = None
    best_rank: tuple[int, int] | None = None
    for key, val in cache.items():
        if not isinstance(val, Mapping):
            continue
        if isinstance(key, tuple) and len(key) == 2:
            k_dig, k_n = key
            if k_dig != digest:
                continue
            try:
                cached_n = int(k_n)
            except (TypeError, ValueError):
                continue
            is_legacy = 0
        elif isinstance(key, str) and key == digest:
            cached_n = _probe_summary_sample_size(val, default=LOCAL_SUBMIT_PROBE_SAMPLE_SIZE)
            is_legacy = 1
        else:
            continue
        if cached_n < req:
            continue
        rank = (cached_n, is_legacy)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_key = key
    if best_key is None:
        return None
    return cache.pop(best_key) if pop else cache.get(best_key)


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


def _extract_local_active_control(
    summary: Mapping[str, Any] | None,
) -> tuple[int | None, int | None, float | None]:
    """Extract ``(active_control_passed, active_control_total, active_control_pass_rate)`` from a probe summary."""

    if not isinstance(summary, Mapping):
        return None, None, None
    if str(summary.get("status") or "").strip().lower() in ("skipped_low_budget", "skipped_inactive", "error"):
        return None, None, None
    raw_tot = summary.get("active_control_total")
    raw_pass = summary.get("active_control_passed")
    raw_rate = summary.get("active_control_pass_rate")
    ac_tot = (
        int(raw_tot)
        if isinstance(raw_tot, (int, float)) and not isinstance(raw_tot, bool) and math.isfinite(float(raw_tot))
        else None
    )
    ac_pass = (
        int(raw_pass)
        if isinstance(raw_pass, (int, float)) and not isinstance(raw_pass, bool) and math.isfinite(float(raw_pass))
        else None
    )
    ac_rate = (
        max(0.0, min(1.0, float(raw_rate)))
        if isinstance(raw_rate, (int, float)) and not isinstance(raw_rate, bool) and math.isfinite(float(raw_rate))
        else None
    )
    if ac_rate is None and ac_tot is not None and ac_tot > 0 and ac_pass is not None:
        ac_rate = round(max(0.0, min(1.0, float(ac_pass) / float(ac_tot))), 4)
    if ac_rate is not None or (ac_tot is not None and ac_tot <= 0):
        return ac_pass, ac_tot, ac_rate
    probes_seq = summary.get("probes")
    if isinstance(probes_seq, Sequence) and not isinstance(probes_seq, (str, bytes)):
        tot = 0
        ok = 0
        for item in probes_seq:
            if not isinstance(item, Mapping):
                continue
            st = str(item.get("status") or "").strip().lower()
            if st.startswith("skipped") or (st not in ("passed", "failed") and item.get("passed") is None):
                continue
            raw_s = item.get("expected_sign")
            if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and int(raw_s) != 0:
                tot += 1
                if st == "passed" or (st not in ("passed", "failed") and bool(item.get("passed"))):
                    ok += 1
        if tot > 0:
            return ok, tot, round(float(ok) / float(tot), 4)
    return None, None, None


def _extract_local_invariance(summary: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract neutrality/invariance probe compliance details (``expected_sign == 0``) from a local probe summary."""

    empty: dict[str, Any] = {
        "total": None,
        "passed": None,
        "pass_rate": None,
        "passed_names": set(),
        "failed_names": set(),
    }
    if not isinstance(summary, Mapping):
        return empty
    if str(summary.get("status") or "").strip().lower() in ("skipped_low_budget", "skipped_inactive", "error"):
        return empty
    raw_tot = summary.get("invariance_total")
    raw_pass = summary.get("invariance_passed")
    raw_rate = summary.get("invariance_pass_rate")
    inv_tot = (
        int(raw_tot)
        if isinstance(raw_tot, (int, float)) and not isinstance(raw_tot, bool) and math.isfinite(float(raw_tot))
        else None
    )
    inv_pass = (
        int(raw_pass)
        if isinstance(raw_pass, (int, float)) and not isinstance(raw_pass, bool) and math.isfinite(float(raw_pass))
        else None
    )
    inv_rate = (
        max(0.0, min(1.0, float(raw_rate)))
        if isinstance(raw_rate, (int, float)) and not isinstance(raw_rate, bool) and math.isfinite(float(raw_rate))
        else None
    )
    passed_names: set[str] = {
        str(n).strip() for n in (summary.get("passed_invariance_probes") or ()) if str(n).strip()
    }
    failed_names: set[str] = {
        str(n).strip() for n in (summary.get("failed_invariance_probes") or ()) if str(n).strip()
    }
    for fp in summary.get("failed_probes") or ():
        if not isinstance(fp, Mapping):
            continue
        raw_s = fp.get("expected_sign")
        if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and int(raw_s) == 0:
            name = str(fp.get("name") or fp.get("relation") or "").strip()
            if name:
                failed_names.add(name)
    probes_seq = summary.get("probes")
    if isinstance(probes_seq, Sequence) and not isinstance(probes_seq, (str, bytes)):
        p_tot = 0
        p_ok = 0
        for item in probes_seq:
            if not isinstance(item, Mapping):
                continue
            st = str(item.get("status") or "").strip().lower()
            if st.startswith("skipped") or (st not in ("passed", "failed") and item.get("passed") is None):
                continue
            raw_s = item.get("expected_sign")
            if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and int(raw_s) == 0:
                p_tot += 1
                col = str(item.get("column") or "")
                target = str(item.get("target") or "")
                pname = str(item.get("name") or f"{col}->{target}").strip()
                is_ok = st == "passed" if st in ("passed", "failed") else bool(item.get("passed"))
                if is_ok:
                    p_ok += 1
                    if pname:
                        passed_names.add(pname)
                else:
                    if pname:
                        failed_names.add(pname)
        if p_tot > 0:
            if inv_tot is None:
                inv_tot = p_tot
            if inv_pass is None:
                inv_pass = p_ok
            if inv_rate is None:
                inv_rate = round(float(p_ok) / float(p_tot), 4)
    if inv_rate is None and inv_tot is not None and inv_tot > 0 and inv_pass is not None:
        inv_rate = round(max(0.0, min(1.0, float(inv_pass) / float(inv_tot))), 4)
    return {
        "total": inv_tot,
        "passed": inv_pass,
        "pass_rate": inv_rate,
        "passed_names": passed_names,
        "failed_names": failed_names,
    }


def _to_suite_probe_entry(summary: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(summary, Mapping):
        return None
    raw_status = str(summary.get("status") or "").strip().lower()
    if raw_status == "skipped_low_budget":
        mapped_status = "missing"
    elif raw_status in ("error", "skipped_inactive", "not_declared", "passed", "failed"):
        mapped_status = raw_status
    else:
        mapped_status = "passed" if summary.get("all_passed") is True else (
            "failed" if summary.get("all_passed") is False else ""
        )
    pr = _probe_pass_rate(summary)
    ac_passed, ac_total, ac_rate = _extract_local_active_control(summary)
    return {
        "probe_status": mapped_status or None,
        "probe_pass_rate": pr,
        "probe_passed": summary.get("all_passed"),
        "evaluated": summary.get("evaluated"),
        "passed_count": summary.get("passed"),
        **({"active_control_passed": ac_passed} if ac_passed is not None else {}),
        **({"active_control_total": ac_total} if ac_total is not None else {}),
        **({"active_control_pass_rate": ac_rate} if ac_rate is not None else {}),
        "failed_probes": [
            str(fp.get("name") or fp.get("relation") or "")
            for fp in (summary.get("failed_probes") or ())
            if isinstance(fp, Mapping)
        ],
    }


def apply_probe_non_regression_guard(
    selection: dict[str, Any],
    candidate_probes: Mapping[str, Any] | None,
    start_probes: Mapping[str, Any] | None,
    *,
    require_probes: bool = False,
    drop_cap: float = WALK_FORWARD_PROBE_DROP_CAP,
    min_probe_pass_rate: float | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Attach probe non-regression diagnostics to ``walk_forward/1`` via ``evaluate_probe_gate``."""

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
    prior_passed = bool(selection.get("passed"))
    prior_reason = str(selection.get("reason") or "").strip()
    prior_failed_gates: list[str] = []
    raw_prior_gates = selection.get("failed_gates")
    if isinstance(raw_prior_gates, (list, tuple)):
        for g in raw_prior_gates:
            gs = str(g or "").strip()
            if gs and gs not in prior_failed_gates:
                prior_failed_gates.append(gs)
    if not prior_passed and prior_reason and prior_reason not in prior_failed_gates:
        prior_failed_gates.append(prior_reason)

    if require_probes and cand_status == "error":
        err_msg = str((candidate_probes or {}).get("error") or "probe_error")[:160]
        failed_gates = [*prior_failed_gates]
        if "probe_eval_error" not in failed_gates:
            failed_gates.append("probe_eval_error")
        updated = {
            **selection,
            "passed": False,
            "reason": "probe_eval_error" if prior_passed else prior_reason or "probe_eval_error",
            "failed_gates": failed_gates,
            "probe_failed_gates": ["probe_eval_error"],
            "probe_passed": False,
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
        and (
            recovering_start
            or start_pr is None
            or start_pr > 0.0
            or min_probe_pass_rate is None
            or float(min_probe_pass_rate) > 0.0
        )
        and cand_status == "skipped_low_budget"
    ):
        failed_gates = [*prior_failed_gates]
        if "probe_unverified_low_budget" not in failed_gates:
            failed_gates.append("probe_unverified_low_budget")
        updated = {
            **selection,
            "passed": False,
            "reason": "probe_unverified_low_budget" if prior_passed else prior_reason or "probe_unverified_low_budget",
            "failed_gates": failed_gates,
            "probe_failed_gates": ["probe_unverified_low_budget"],
            "probe_passed": False,
            "probe_status": "skipped_low_budget",
            **({"start_probe_pass_rate": round(start_pr, 4)} if start_pr is not None else {}),
        }
        start_desc = f"（起始模板探针 {start_pr:.1%}）" if start_pr is not None else "（起始模板探针未完成校验）"
        warn = (
            f"剩余预算不足未能完成本地反事实探针校验{start_desc}；"
            "为防止未校验探针的代码覆盖起始模板，require_probes 门控已拦截本次替换。"
        )
        return updated, warn

    # Delegate probe gating to evaluate_probe_gate (single source of truth).
    # NEVER coerce None -> 0.0: None preserves strict (1.0) mode in gates.py!
    eff_min_rate: float | None = float(min_probe_pass_rate) if min_probe_pass_rate is not None else None
    gate_cfg = SimpleNamespace(
        require_probes=bool(require_probes),
        min_probe_pass_rate=eff_min_rate,
        probe_regression_tol=float(drop_cap),
    )
    cand_entry = _to_suite_probe_entry(candidate_probes)
    _, _, start_ac_r = _extract_local_active_control(start_probes)
    _, cand_ac_tot, cand_ac_r = _extract_local_active_control(candidate_probes)
    cand_ac_zero_collapse = bool(
        cand_ac_tot is not None and cand_ac_tot > 0 and cand_ac_r is not None and cand_ac_r <= 1e-9
    )

    def _zero_collapse_block(
        base_sel: dict[str, Any], *, required_rate: float | None = None
    ) -> tuple[dict[str, Any], str]:
        failed_gates = [*prior_failed_gates]
        if "probe_zero_task_collapse" not in failed_gates:
            failed_gates.append("probe_zero_task_collapse")
        updated_zc = {
            **base_sel,
            "passed": False,
            "reason": "probe_zero_task_collapse" if prior_passed else (prior_reason or "probe_zero_task_collapse"),
            "failed_gates": failed_gates,
            "probe_failed_gates": ["probe_zero_task_collapse"],
            "probe_passed": False,
            **({"probe_pass_rate": round(cand_pr, 4)} if cand_pr is not None else {}),
            **({"start_probe_pass_rate": round(start_pr, 4)} if start_pr is not None else {}),
            **({"required_probe_pass_rate": required_rate} if required_rate is not None else {}),
            "active_control_pass_rate": 0.0,
            **({"start_active_control_pass_rate": round(start_ac_r, 4)} if start_ac_r is not None else {}),
        }
        warn_zc = (
            f"本地主动控制方向探针完全坍塌（active_control 0/{cand_ac_tot} = 0.0%），"
            "require_probes 门控已拦截本次替换；请先修复控制变量因果方向响应。"
        )
        return updated_zc, warn_zc

    if recovering_start:
        if cand_pr is None:
            if (
                require_probes
                and selection.get("passed")
                and cand_status not in ("skipped_inactive", "not_declared")
            ):
                updated = {
                    **selection,
                    "passed": False,
                    "reason": "probe_eval_error",
                    "probe_status": cand_status or "missing",
                    "probe_error": str((candidate_probes or {}).get("error") or (cand_status or "missing"))[:160],
                    **({"start_probe_pass_rate": round(start_pr, 4)} if start_pr is not None else {}),
                }
                warn = (
                    f"恢复无效起始模板时，候选本地反事实探针状态为 {cand_status or 'missing'}（无有效通过率）；"
                    "为防止未通过探针校验的代码覆盖起始模板，require_probes 门控已按 fail-closed 拦截本次替换。"
                )
                return updated, warn
            return selection, None
        recovery_floor = (
            1.0
            if eff_min_rate is None
            else round(
                min(eff_min_rate, CALIBRATED_PROBE_FLOOR) if eff_min_rate > 0.0 else CALIBRATED_PROBE_FLOOR,
                4,
            )
        )
        if require_probes and cand_ac_zero_collapse:
            return _zero_collapse_block(selection, required_rate=recovery_floor)
        updated = {
            **selection,
            "probe_pass_rate": round(cand_pr, 4),
            "required_probe_pass_rate": recovery_floor,
            **({"start_probe_pass_rate": round(start_pr, 4)} if start_pr is not None else {}),
            **({"active_control_pass_rate": round(cand_ac_r, 4)} if cand_ac_r is not None else {}),
        }
        if require_probes and updated.get("passed") and cand_pr + 1e-9 < recovery_floor:
            failed_gates = [*prior_failed_gates]
            if "probe_below_recovery_floor" not in failed_gates:
                failed_gates.append("probe_below_recovery_floor")
            updated["passed"] = False
            updated["reason"] = "probe_below_recovery_floor"
            updated["failed_gates"] = failed_gates
            updated["probe_failed_gates"] = ["probe_below_recovery_floor"]
            updated["probe_passed"] = False
            warn = (
                f"恢复无效起始模板时，候选本地反事实探针通过率 {cand_pr:.1%} "
                f"低于独立安全底线 {recovery_floor:.1%}；require_probes 门控已拦截本次替换。"
            )
            return updated, warn
        return updated, None

    if (
        start_pr is None
        and cand_pr is not None
        and require_probes
        and cand_ac_zero_collapse
    ):
        req_f = (
            1.0
            if eff_min_rate is None
            else (round(min(eff_min_rate, CALIBRATED_PROBE_FLOOR), 4) if eff_min_rate > 0.0 else None)
        )
        return _zero_collapse_block(selection, required_rate=req_f)

    if (
        start_pr is None
        and cand_pr is not None
        and require_probes
        and selection.get("passed")
        and start_status in _TRANSIENT_LOCAL_PROBE_STATUSES
    ):
        worst_case_verdict = evaluate_probe_gate(
            {"local": cand_entry}, gate_cfg, incumbent_pass_rate=1.0
        )
        if not worst_case_verdict.passed:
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

    if (
        start_pr is None
        and cand_pr is not None
        and require_probes
        and (eff_min_rate is None or eff_min_rate > 0.0)
    ):
        min_floor = 1.0 if eff_min_rate is None else round(min(eff_min_rate, CALIBRATED_PROBE_FLOOR), 4)
        updated = {
            **selection,
            "probe_pass_rate": round(cand_pr, 4),
            "required_probe_pass_rate": min_floor,
            **({"active_control_pass_rate": round(cand_ac_r, 4)} if cand_ac_r is not None else {}),
        }
        if cand_pr + 1e-9 < min_floor:
            failed_gates = [*prior_failed_gates]
            if "probe_below_recovery_floor" not in failed_gates:
                failed_gates.append("probe_below_recovery_floor")
            updated["passed"] = False
            if prior_passed:
                updated["reason"] = "probe_below_recovery_floor"
            updated["failed_gates"] = failed_gates
            updated["probe_failed_gates"] = ["probe_below_recovery_floor"]
            updated["probe_passed"] = False
            warn = (
                f"本地反事实探针通过率 {cand_pr:.1%} 低于最低要求 {min_floor:.1%}，"
                "已按 require_probes 门控拦截替换。"
            )
            return updated, warn
        return updated, None

    if cand_pr is None or start_pr is None:
        return selection, None
    drop = start_pr - cand_pr
    start_entry = _to_suite_probe_entry(start_probes)
    verdict = evaluate_probe_gate(
        {"local": cand_entry},
        gate_cfg,
        incumbent_probes={"local": start_entry} if start_entry is not None else None,
        incumbent_pass_rate=start_pr,
    )
    eff_required = verdict.required_pass_rate
    eff_passed = verdict.passed
    start_inv = _extract_local_invariance(start_probes)
    cand_inv = _extract_local_invariance(candidate_probes)
    # Never clamp the relative non-regression bar downward to ``min_probe_pass_rate - small_sample_tol``:
    # ``min_probe_pass_rate`` is a cold-start absolute survival floor, NOT an upper cap on non-regression
    # for high-compliance evolved templates.
    # Avoid floor inversion ONLY in calibrated mode (``eff_min_rate is not None``) when ``start_pr`` itself
    # is below ``eff_required`` and the candidate strictly improves probes with zero probe errors AND passes
    # all non-overall-floor checks (never downgrading strict mode ``None`` or wiping out 0% AC collapse).
    has_cand_error = bool(
        verdict.probe_errors
        or cand_status == "error"
        or (isinstance(candidate_probes, Mapping) and candidate_probes.get("error"))
    )
    if (
        eff_min_rate is not None
        and eff_required is not None
        and start_pr + 1e-9 < eff_required
        and cand_pr > start_pr + 1e-9
        and not has_cand_error
        and not cand_ac_zero_collapse
    ):
        relaxed_cfg = SimpleNamespace(
            require_probes=bool(require_probes),
            min_probe_pass_rate=round(start_pr, 4),
            probe_regression_tol=float(drop_cap),
        )
        relaxed_verdict = evaluate_probe_gate(
            {"local": cand_entry},
            relaxed_cfg,
            incumbent_probes={"local": start_entry} if start_entry is not None else None,
            incumbent_pass_rate=start_pr,
        )
        if relaxed_verdict.passed:
            eff_required = round(start_pr, 4)
            eff_passed = True

    updated = {
        **selection,
        "probe_pass_rate": round(cand_pr, 4),
        "start_probe_pass_rate": round(start_pr, 4),
        "probe_delta": round(cand_pr - start_pr, 4),
        **(
            {"required_probe_pass_rate": eff_required}
            if eff_required is not None
            else {}
        ),
        **({"active_control_pass_rate": round(cand_ac_r, 4)} if cand_ac_r is not None else {}),
        **({"start_active_control_pass_rate": round(start_ac_r, 4)} if start_ac_r is not None else {}),
        **({"invariance_pass_rate": round(cand_inv["pass_rate"], 4)} if cand_inv["pass_rate"] is not None else {}),
        **(
            {"start_invariance_pass_rate": round(start_inv["pass_rate"], 4)}
            if start_inv["pass_rate"] is not None
            else {}
        ),
    }
    probe_failed_gates: list[str] = []
    probe_warns: list[str] = []

    overall_failed = bool(
        (eff_required is not None and cand_pr + 1e-9 < eff_required)
        or (eff_required is None and drop > drop_cap + 1e-9)
    )
    if require_probes and not eff_passed and overall_failed:
        is_floor_shortfall = bool(
            eff_required is not None
            and cand_pr + 1e-9 < eff_required
            and drop <= drop_cap + 1e-9
        )
        if is_floor_shortfall and eff_required is not None:
            probe_failed_gates.append("probe_below_required_floor")
            probe_warns.append(
                f"本地反事实探针未达到最低要求（{cand_pr:.1%} < {eff_required:.1%}，起始模板 {start_pr:.1%}），"
                "已按 require_probes 门控拦截替换；"
                "请先修复已知未来控制变量符号响应与 1..h 累计路径特征后再提交。"
            )
        else:
            probe_failed_gates.append("probe_regression_above_cap")
            req_txt = (
                f"低于门控要求 {eff_required:.1%}"
                if eff_required is not None
                else f"下降 {drop:.1%} > {drop_cap:.0%} 容忍度"
            )
            probe_warns.append(
                f"本地反事实探针未通过门控（{start_pr:.1%} -> {cand_pr:.1%}，{req_txt}），"
                "已按 require_probes 非退步门控拦截替换；"
                "请先修复已知未来控制变量符号响应与 1..h 累计路径特征后再提交。"
            )

    # Enforce zero regression on invariance/neutrality probes (expected_sign == 0) passed by start.
    # Evaluated independently of prior fold/overall-probe failures so ALL failing gates surface together.
    if require_probes and not has_cand_error:
        regressed_inv_names = sorted(start_inv["passed_names"] & cand_inv["failed_names"])
        start_all_passed = bool(
            (isinstance(start_probes, Mapping) and start_probes.get("all_passed") is True)
            or start_pr >= 1.0 - 1e-9
        )
        if not regressed_inv_names and start_all_passed and not start_inv["failed_names"] and cand_inv["failed_names"]:
            regressed_inv_names = sorted(cand_inv["failed_names"])
        inv_rate_regressed = bool(
            start_inv["pass_rate"] is not None
            and cand_inv["pass_rate"] is not None
            and start_inv["pass_rate"] > 0.0
            and cand_inv["pass_rate"] + 1e-9 < start_inv["pass_rate"]
        )
        if regressed_inv_names or inv_rate_regressed:
            probe_failed_gates.append("probe_invariance_regression")
            if regressed_inv_names:
                updated["regressed_invariance_probes"] = regressed_inv_names[:12]
            names_txt = f"（{', '.join(regressed_inv_names[:4])}）" if regressed_inv_names else ""
            probe_warns.append(
                f"本地中性/不变性反事实探针发生零容忍退步{names_txt}；"
                "起始模板已通过的中性探针不得被破坏，require_probes 门控已拦截本次替换。"
            )

    # Enforce active directional control non-regression (strict LOCAL_ACTIVE_CONTROL_NONREG_TOL=2%)
    # and fail-closed 0% active-control collapse protection (even when start_ac_r == 0.0).
    if require_probes and not has_cand_error:
        if cand_ac_zero_collapse:
            probe_failed_gates.append("probe_zero_task_collapse")
            probe_warns.append(
                f"本地主动控制方向探针完全坍塌（active_control 0/{cand_ac_tot} = 0.0%），"
                "require_probes 门控已拦截本次替换；请先修复控制变量因果方向响应。"
            )
        elif start_ac_r is not None and start_ac_r > 0.0 and cand_ac_r is not None:
            ac_tol = min(float(drop_cap), LOCAL_ACTIVE_CONTROL_NONREG_TOL)
            if eff_min_rate is not None:
                eff_ac_cap = max(eff_min_rate, CALIBRATED_PROBE_RATCHET_CAP)
                ac_anchor = min(start_ac_r, eff_ac_cap)
            else:
                ac_anchor = start_ac_r
            req_ac = round(max(0.0, ac_anchor - ac_tol), 4)
            if cand_ac_r + 1e-9 < req_ac:
                probe_failed_gates.append("probe_active_control_regression")
                updated["required_active_control_pass_rate"] = req_ac
                probe_warns.append(
                    f"本地主动控制方向探针退步（active_control {start_ac_r:.1%} -> {cand_ac_r:.1%}，"
                    f"门槛 {req_ac:.1%}，允许容差 {ac_tol:.1%}），require_probes 非退步门控已拦截本次替换。"
                )

    # Fail-closed catch-all if evaluate_probe_gate failed for another reason (e.g. active_control floor when
    # start lacked AC metadata, or dropped AC metadata) so verdict.passed=False is never silently bypassed.
    if require_probes and not eff_passed and not probe_failed_gates:
        if has_cand_error:
            probe_failed_gates.append("probe_eval_error")
            probe_warns.append(
                "本地反事实探针校验异常，require_probes 门控已按 fail-closed 拦截本次替换。"
            )
        elif cand_ac_r is not None:
            probe_failed_gates.append("probe_active_control_regression")
            probe_warns.append(
                f"本地主动控制方向探针未通过门控（active_control={cand_ac_r:.1%}），"
                "require_probes 门控已拦截本次替换。"
            )
        else:
            probe_failed_gates.append("probe_regression_above_cap")
            probe_warns.append(
                f"本地反事实探针未通过门控（{start_pr:.1%} -> {cand_pr:.1%}），"
                "require_probes 门控已拦截本次替换。"
            )

    # Error-elimination tie-breaks (delta ~= 0 robustness fixes) require strictly non-degrading local probes
    # even when drop <= drop_cap or require_probes=False, so crash fixes never trade away probe compliance.
    if selection.get("error_elimination_tiebreak") and not probe_failed_gates:
        err_fix_probe_degraded = bool(
            has_cand_error
            or cand_ac_zero_collapse
            or cand_pr + 1e-9 < start_pr
            or (
                start_ac_r is not None
                and cand_ac_r is not None
                and cand_ac_r + 1e-9 < start_ac_r
            )
            or bool(start_inv["passed_names"] & cand_inv["failed_names"])
            or (
                start_inv["pass_rate"] is not None
                and cand_inv["pass_rate"] is not None
                and start_inv["pass_rate"] > 0.0
                and cand_inv["pass_rate"] + 1e-9 < start_inv["pass_rate"]
            )
        )
        if err_fix_probe_degraded:
            probe_failed_gates.append("probe_regression_error_tiebreak")
            probe_warns.append(
                f"运行时错误消除平局打破要求本地探针严格不退步（{start_pr:.1%} -> {cand_pr:.1%}），"
                "已拦截探针退步的修复候选。"
            )

    if probe_failed_gates:
        all_failed_gates = list(prior_failed_gates)
        for gate_name in probe_failed_gates:
            if gate_name not in all_failed_gates:
                all_failed_gates.append(gate_name)
        updated["passed"] = False
        if prior_passed:
            updated["reason"] = probe_failed_gates[0]
        updated["failed_gates"] = all_failed_gates
        updated["probe_failed_gates"] = list(probe_failed_gates)
        updated["probe_passed"] = False
        return updated, "；".join(probe_warns)

    if drop > WALK_FORWARD_PROBE_WARN_DROP + SCORE_TOLERANCE:
        warn = (
            f"⚠ 本地反事实探针较起始模板下降（{start_pr:.1%} -> {cand_pr:.1%}，Δ={cand_pr - start_pr:+.1%}）；"
            "外循环采纳门控会校验探针不退步，请核查未来控制特征与符号方向。"
        )
        return updated, warn
    return updated, None


def _blend50_uq_score(candidate: Evaluation, start: Evaluation) -> float | None:
    """Evaluate the 50/50 shrinkage blend ``0.5 * start + 0.5 * candidate`` on the shared local stage."""

    c_pred = getattr(candidate, "predicted", None)
    s_pred = getattr(start, "predicted", None)
    stage = getattr(candidate, "stage", None)
    if c_pred is None or s_pred is None or stage is None:
        return None
    try:
        c_arr = np.asarray(c_pred, dtype=np.float64)
        s_arr = np.asarray(s_pred, dtype=np.float64)
        if c_arr.shape != s_arr.shape or c_arr.size == 0:
            return None
        both_fin = np.isfinite(c_arr) & np.isfinite(s_arr)
        blend_pred = np.where(
            both_fin,
            0.5 * s_arr + 0.5 * c_arr,
            np.where(np.isfinite(c_arr), c_arr, s_arr),
        )
        blend_eval = Evaluation(
            candidate.genome,
            stage,
            blend_pred,
            np.zeros(len(stage.cells), dtype=np.int64),
        )
        val = float(blend_eval.score())
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _calibrated_target_probe_bar(
    min_probe_pass_rate: float | None,
    target_probe_bar: float | None = None,
) -> float:
    """Resolve the calibrated target probe bar (default ``0.85``, or ``target_probe_bar`` when explicitly
    calibrated, never below ``min_probe_pass_rate``)."""

    min_floor = 0.0
    if isinstance(min_probe_pass_rate, (int, float)) and not isinstance(min_probe_pass_rate, bool):
        val = float(min_probe_pass_rate)
        if math.isfinite(val) and val > 0.0:
            min_floor = min(1.0, val)
    if isinstance(target_probe_bar, (int, float)) and not isinstance(target_probe_bar, bool):
        val = float(target_probe_bar)
        if math.isfinite(val) and val > 0.0:
            return max(min(1.0, val), min_floor)
    return max(CALIBRATED_PROBE_TARGET_BAR, min_floor)


def _pre_invalid_diagnostics(pre_report: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract structured diagnostic telemetry from a failed or unhealthy pre-fold judge report."""

    if not isinstance(pre_report, Mapping):
        return {
            "pre_status": "unavailable",
            "pre_error": "",
            "pre_coverage": None,
            "pre_origins": None,
            "pre_score": None,
        }
    raw_status = str(pre_report.get("status") or "unknown").strip() or "unknown"
    err_parts: list[str] = []
    raw_errors = pre_report.get("errors")
    if isinstance(raw_errors, (list, tuple)):
        err_parts.extend(str(item).strip() for item in raw_errors if item)
    elif isinstance(raw_errors, str) and raw_errors.strip():
        err_parts.append(raw_errors.strip())
    raw_err = pre_report.get("error")
    if isinstance(raw_err, str) and raw_err.strip() and raw_err.strip() not in err_parts:
        err_parts.append(raw_err.strip())
    if not err_parts:
        raw_msg = pre_report.get("message") or pre_report.get("last_model_tool_error")
        if isinstance(raw_msg, str) and raw_msg.strip():
            err_parts.append(raw_msg.strip())
    pre_error = "; ".join(err_parts)[:400]
    raw_cov = pre_report.get("coverage")
    pre_cov = (
        round(float(raw_cov), 4)
        if isinstance(raw_cov, (int, float)) and not isinstance(raw_cov, bool) and math.isfinite(float(raw_cov))
        else None
    )
    raw_orig = pre_report.get("origins")
    pre_orig = (
        int(raw_orig)
        if isinstance(raw_orig, (int, float)) and not isinstance(raw_orig, bool) and math.isfinite(float(raw_orig))
        else None
    )
    raw_score = pre_report.get("score")
    pre_score = (
        round(float(raw_score), 4)
        if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool) and math.isfinite(float(raw_score))
        else None
    )
    return {
        "pre_status": raw_status,
        "pre_error": pre_error,
        "pre_coverage": pre_cov,
        "pre_origins": pre_orig,
        "pre_score": pre_score,
    }


def _assess_pre_fold_degeneracy(
    candidate_pre: Evaluation | None,
    start_pre: Evaluation | None = None,
) -> dict[str, Any]:
    """Assess effective non-degenerate sample size ``N_eff`` and continuous fold weight strictly inside ``pre_fold``.

    Operates strictly within the current fold's observed/baseline/unit arrays (no cross-stage scans and
    no ``abs(obs) > 1e-12`` assumption, so legitimate zero-valued targets remain active whenever a unit
    exhibits non-degenerate target variance or non-zero innovation vs baseline). Returns continuous
    ``pre_weight`` in ``[0.0, 0.5]`` and ``uq_weight = 1.0 - pre_weight``.
    """

    empty: dict[str, Any] = {
        "degenerate": False,
        "unit_kind": None,
        "unit_threshold": PRE_DEGENERATE_MIN_TARGET_UNITS,
        "min_target_units": None,
        "min_target_origins": None,
        "min_target_fit_prefix_units": None,
        "effective_units": None,
        "n_eff_ratio": 1.0,
        "pre_weight": 0.5,
        "uq_weight": 0.5,
        "target_units": {},
        "target_origins": {},
        "reason": "",
    }
    stage = getattr(candidate_pre, "stage", None)
    if stage is None:
        stage = getattr(start_pre, "stage", None)
    if stage is None:
        return empty
    cells = getattr(stage, "cells", None)
    observed = getattr(stage, "observed", None)
    baseline = getattr(stage, "baseline", None)
    stage_blocks = getattr(stage, "blocks", None)
    if not cells or observed is None or baseline is None or stage_blocks is None:
        return empty
    try:
        obs_arr = np.asarray(observed, dtype=np.float64)
        base_arr = np.asarray(baseline, dtype=np.float64)
        blk_arr = np.asarray(stage_blocks)
    except (TypeError, ValueError):
        return empty
    if obs_arr.ndim != 2 or base_arr.shape != obs_arr.shape or obs_arr.shape[0] != len(cells):
        return empty
    n_orig = int(obs_arr.shape[1])
    if n_orig == 0 or blk_arr.shape != (n_orig,):
        return empty

    raw_cell_elig = getattr(stage, "cell_eligible", None)
    cell_elig_arr: np.ndarray | None = None
    if raw_cell_elig is not None:
        with contextlib.suppress(TypeError, ValueError):
            cand_ce = np.asarray(raw_cell_elig, dtype=bool)
            if cand_ce.shape == obs_arr.shape:
                cell_elig_arr = cand_ce

    origins = getattr(stage, "origins", None)
    frame = getattr(origins, "_frame", None)
    rows = getattr(origins, "_rows", None)

    pre_seg_arr: np.ndarray | None = None
    raw_frame_seg = getattr(frame, "segment_id", None) if frame is not None else None
    if raw_frame_seg is not None and rows is not None:
        with contextlib.suppress(TypeError, ValueError, IndexError):
            fseg = np.asarray(raw_frame_seg, dtype=np.int64)
            r_idx = np.asarray(rows, dtype=np.int64)
            if (
                fseg.ndim == 1
                and r_idx.shape == (n_orig,)
                and r_idx.size > 0
                and int(r_idx.min()) >= 0
                and int(r_idx.max()) < fseg.shape[0]
            ):
                cand_seg = fseg[r_idx]
                if np.any(cand_seg >= 0):
                    pre_seg_arr = cand_seg
    if pre_seg_arr is None:
        direct_seg = getattr(stage, "segment_id", None)
        if direct_seg is None and origins is not None:
            direct_seg = getattr(origins, "segment_id", None)
        if direct_seg is not None:
            with contextlib.suppress(TypeError, ValueError):
                cand_seg = np.asarray(direct_seg, dtype=np.int64)
                if cand_seg.shape == (n_orig,) and np.any(cand_seg >= 0):
                    pre_seg_arr = cand_seg

    by_target: dict[str, list[int]] = {}
    for ci, cell in enumerate(cells):
        t_name = str(getattr(cell, "target", "") or "")
        if t_name:
            by_target.setdefault(t_name, []).append(ci)
    if not by_target:
        return empty

    unit_kind = "segments" if pre_seg_arr is not None else "blocks"
    unit_ids = pre_seg_arr if pre_seg_arr is not None else blk_arr
    unit_threshold = (
        PRE_DEGENERATE_MIN_TARGET_UNITS
        if unit_kind == "segments"
        else PRE_DEGENERATE_MIN_CONTINUOUS_BLOCKS
    )
    unique_units = np.unique(unit_ids[unit_ids >= 0] if pre_seg_arr is not None else unit_ids)
    target_units: dict[str, int] = {}
    target_origins: dict[str, int] = {}
    for t_name, idxs in by_target.items():
        obs_t = obs_arr[idxs]
        base_t = base_arr[idxs]
        fin_t = np.isfinite(obs_t) & np.isfinite(base_t)
        if cell_elig_arr is not None:
            fin_t = fin_t & cell_elig_arr[idxs]
        active_unit_count = 0
        active_origin_count = 0
        for uid in unique_units:
            u_mask = unit_ids == uid
            fin_u = fin_t[:, u_mask]
            if not np.any(fin_u):
                continue
            obs_u = obs_t[:, u_mask]
            base_u = base_t[:, u_mask]
            # Strictly finite non-degenerate target variance OR non-zero innovation vs baseline:
            # respects legitimate zero-valued targets while excluding flatlined constant-equal-to-baseline units.
            vals_u = obs_u[fin_u]
            diffs_u = (obs_u - base_u)[fin_u]
            has_innovation = bool(diffs_u.size > 0 and np.any(np.abs(diffs_u) > 1e-12))
            has_variance = bool(vals_u.size >= 2 and float(np.std(vals_u)) > 1e-12)
            if has_innovation or has_variance:
                active_unit_count += 1
                active_origin_count += int(np.count_nonzero(np.any(fin_u, axis=0)))
        target_units[t_name] = int(active_unit_count)
        target_origins[t_name] = int(active_origin_count)

    min_target_units = min(target_units.values())
    min_target_origins = min(target_origins.values())
    effective_units = int(min_target_units)
    unit_ratio = min(1.0, float(min_target_units) / float(max(1, unit_threshold)))
    orig_ratio = min(1.0, float(min_target_origins) / float(max(1, PRE_DEGENERATE_MIN_TARGET_ORIGINS)))
    n_eff_ratio = round(max(0.0, min(unit_ratio, orig_ratio)), 6)
    pre_weight = round(0.5 * n_eff_ratio, 4)
    uq_weight = round(1.0 - pre_weight, 4)

    reasons: list[str] = []
    if min_target_units < unit_threshold:
        reasons.append(f"min_target_pre_{unit_kind}={min_target_units}<{unit_threshold}")
    if min_target_origins < PRE_DEGENERATE_MIN_TARGET_ORIGINS:
        reasons.append(f"min_target_pre_origins={min_target_origins}<{PRE_DEGENERATE_MIN_TARGET_ORIGINS}")

    return {
        "degenerate": bool(reasons),
        "unit_kind": unit_kind,
        "unit_threshold": unit_threshold,
        "min_target_units": int(min_target_units),
        "min_target_origins": int(min_target_origins),
        "min_target_fit_prefix_units": None,
        "effective_units": effective_units,
        "n_eff_ratio": n_eff_ratio,
        "pre_weight": pre_weight,
        "uq_weight": uq_weight,
        "target_units": target_units,
        "target_origins": target_origins,
        "reason": ", ".join(reasons),
    }


def _count_report_errors(report: Mapping[str, Any] | None) -> int:
    """Count recorded runtime prediction errors on a local judge report or summary."""

    if not isinstance(report, Mapping):
        return 0
    raw = report.get("errors")
    if isinstance(raw, (list, tuple)):
        return sum(1 for item in raw if item is not None and str(item).strip())
    if isinstance(raw, str) and raw.strip():
        return 1
    raw_cnt = report.get("error_count")
    if isinstance(raw_cnt, (int, float)) and not isinstance(raw_cnt, bool) and math.isfinite(float(raw_cnt)):
        return max(0, int(raw_cnt))
    return 0


def _evaluation_coverage(evaluation: Evaluation) -> float:
    """Return finite prediction coverage on eligible cells of ``evaluation`` in ``[0.0, 1.0]``."""

    cell_elig = getattr(evaluation.stage, "cell_eligible", None)
    if cell_elig is not None:
        elig_count = int(np.count_nonzero(cell_elig))
        if elig_count <= 0:
            return 0.0
        return float(np.count_nonzero(np.isfinite(evaluation.predicted) & cell_elig)) / float(elig_count)
    if evaluation.predicted.size == 0:
        return 0.0
    return float(np.isfinite(evaluation.predicted).mean())


def _extract_observed_fit_forecast_seconds(summary: Mapping[str, Any] | None) -> tuple[float, float, float]:
    """Return ``(obs_fit_s, obs_forecast_s, obs_total_s)`` from a local evaluation summary dict."""

    if not isinstance(summary, Mapping):
        return 0.0, 0.0, 0.0

    def _pos_float(val: Any) -> float:
        if (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
            and float(val) > 0.0
        ):
            return float(val)
        return 0.0

    obs_fit = _pos_float(summary.get("fit_seconds"))
    obs_total = _pos_float(summary.get("seconds"))
    explicit_forecast = _pos_float(summary.get("forecast_seconds"))
    if explicit_forecast > 0.0:
        obs_forecast = explicit_forecast
        if obs_total <= 0.0:
            obs_total = obs_fit + obs_forecast
    elif obs_total > 0.0:
        obs_forecast = max(0.0, obs_total - obs_fit)
    else:
        obs_forecast = 0.0
    return obs_fit, obs_forecast, obs_total


def compute_local_probe_budget(
    summary: Mapping[str, Any] | None,
    limits: Limits,
    *,
    probe_sample_size: int = LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
    left_seconds: float | None = None,
    ignore_deadline: bool = False,
    max_total_seconds: float | None = None,
    model_context_active: bool = False,
) -> dict[str, Any]:
    """Scale local counterfactual probe timeout budgets fairly with ``probe_sample_size`` ratio and observed timings.

    Preserves lightweight defaults (30s fit / 60s total) for fast models with no slow forecast phase, while
    scaling ``total_seconds`` and ``forecast_seconds`` proportionally to ``req_n / LOCAL_EVAL_PROBE_SAMPLE_SIZE``
    (e.g., ``24 / 10 = 2.4x``) plus observed ``fit_seconds`` / ``forecast_seconds`` headroom so online-refit
    predictors do not hit an artificial flat 60s/30s cliff on ``submit()`` (24 probe samples).
    """

    req_n = max(1, int(probe_sample_size))
    sample_ratio = max(1.0, float(req_n) / float(max(1, LOCAL_EVAL_PROBE_SAMPLE_SIZE)))
    obs_fit, obs_forecast, obs_total = _extract_observed_fit_forecast_seconds(summary)

    desired_fit = max(
        LOCAL_PROBE_MAX_SECONDS * 0.5,
        min(LOCAL_PROBE_MAX_FIT_SECONDS, obs_fit * 1.5 + 15.0),
    )
    if obs_forecast > 0.0:
        desired_forecast = max(
            LOCAL_PROBE_MAX_SECONDS * 0.5,
            obs_forecast * sample_ratio * 1.5 + 15.0,
        )
        scaled_max_total = max(
            LOCAL_PROBE_MAX_TOTAL_SECONDS,
            min(float(limits.total_seconds), LOCAL_PROBE_MAX_TOTAL_SECONDS * min(sample_ratio, 2.5)),
        )
    else:
        desired_forecast = LOCAL_PROBE_MAX_SECONDS * 0.5
        scaled_max_total = LOCAL_PROBE_MAX_TOTAL_SECONDS

    desired_total = max(
        LOCAL_PROBE_MAX_SECONDS,
        min(scaled_max_total, desired_fit + desired_forecast),
    )
    if ignore_deadline and model_context_active and max_total_seconds is not None:
        desired_total = max(
            desired_total,
            min(scaled_max_total, max(LOCAL_PROBE_MAX_SECONDS, float(max_total_seconds))),
        )
    if ignore_deadline or left_seconds is None:
        cap_s = desired_total
    else:
        cap_s = min(desired_total, max(10.0, float(left_seconds) - 5.0))
    if max_total_seconds is not None:
        cap_s = min(cap_s, max(10.0, float(max_total_seconds)))
    fit_cap = min(desired_fit, max(5.0, cap_s - 10.0 if cap_s > 20.0 else cap_s * 0.5))
    if obs_forecast > 0.0:
        raw_forecast_cap = max(
            LOCAL_PROBE_MAX_SECONDS * 0.5,
            min(max(5.0, cap_s - fit_cap), obs_forecast * sample_ratio + 15.0),
        )
        forecast_cap = max(5.0, min(float(limits.forecast_seconds), raw_forecast_cap))
    else:
        forecast_cap = max(5.0, min(LOCAL_PROBE_MAX_SECONDS * 0.5, cap_s * 0.5))
    eff_total = min(float(limits.total_seconds), cap_s)
    eff_fit = min(float(limits.fit_seconds), fit_cap)
    eff_forecast = min(float(limits.forecast_seconds), forecast_cap)
    return {
        "sample_ratio": round(sample_ratio, 3),
        "obs_fit_seconds": obs_fit,
        "obs_forecast_seconds": obs_forecast,
        "obs_total_seconds": obs_total,
        "desired_fit": desired_fit,
        "desired_forecast": desired_forecast,
        "desired_total": desired_total,
        "cap_s": cap_s,
        "fit_cap": fit_cap,
        "forecast_cap": forecast_cap,
        "effective_total_seconds": eff_total,
        "effective_fit_seconds": eff_fit,
        "effective_forecast_seconds": eff_forecast,
    }


def estimate_submit_probe_runtime_warning(
    summary: Mapping[str, Any] | None,
    limits: Limits,
    *,
    has_task_probes: bool = True,
    probe_wall_seconds: float | None = None,
    eval_wall_seconds: float | None = None,
    left_seconds: float | None = None,
    warn_share: float = SUBMIT_PROBE_RUNTIME_WARN_SHARE,
) -> dict[str, Any] | None:
    """Return an early runtime-budget warning dict when ``evaluate_local`` nears the 24-sample ``submit()`` cliff."""

    if not has_task_probes:
        return None
    sample_ratio = float(LOCAL_SUBMIT_PROBE_SAMPLE_SIZE) / float(max(1, LOCAL_EVAL_PROBE_SAMPLE_SIZE))
    obs_fit, obs_forecast, obs_total = _extract_observed_fit_forecast_seconds(summary)

    probe_s = (
        float(probe_wall_seconds)
        if isinstance(probe_wall_seconds, (int, float))
        and not isinstance(probe_wall_seconds, bool)
        and math.isfinite(float(probe_wall_seconds))
        and float(probe_wall_seconds) > 0.0
        else 0.0
    )
    eval_s = (
        float(eval_wall_seconds)
        if isinstance(eval_wall_seconds, (int, float))
        and not isinstance(eval_wall_seconds, bool)
        and math.isfinite(float(eval_wall_seconds))
        and float(eval_wall_seconds) > 0.0
        else 0.0
    )
    if probe_s > 0.0:
        est_submit_s = (
            obs_fit + max(0.0, probe_s - obs_fit) * sample_ratio
            if probe_s > obs_fit
            else probe_s * sample_ratio
        )
    elif obs_forecast > 0.0:
        est_submit_s = obs_fit + obs_forecast * sample_ratio
    elif eval_s > 0.0:
        est_submit_s = (
            obs_fit + max(0.0, eval_s - obs_fit) * sample_ratio
            if eval_s > obs_fit
            else eval_s * sample_ratio
        )
    else:
        return None

    submit_budget_info = compute_local_probe_budget(
        summary,
        limits,
        probe_sample_size=LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
        left_seconds=left_seconds,
        ignore_deadline=(left_seconds is None),
    )
    ref_budget = max(1.0, float(submit_budget_info["effective_total_seconds"]))
    share = est_submit_s / ref_budget
    if share < float(warn_share) - 1e-9 or est_submit_s < 10.0:
        return None
    warning_text = (
        f"⚠ submit_full 探针耗时悬崖预警（外推占预算 {share:.0%} >= {float(warn_share):.0%}）："
        f"当前 evaluate_local（{LOCAL_EVAL_PROBE_SAMPLE_SIZE} 样本，fit={obs_fit:.1f}s / "
        f"forecast={obs_forecast:.1f}s / total={obs_total:.1f}s）按 "
        f"{LOCAL_SUBMIT_PROBE_SAMPLE_SIZE}/{LOCAL_EVAL_PROBE_SAMPLE_SIZE}（{sample_ratio:.1f}×）"
        f"外推至 submit() 24-样本探针约需 {est_submit_s:.1f}s（预算约 {ref_budget:.0f}s），"
        "高风险触发 fail-closed `probe_run_timeout`；"
        "建议在 submit() 前放宽在线重拟合步幅（如每 10–20 行而非每 5 行）、"
        "降低 max_iter/n_estimators 或缓存逐起点特征！"
    )
    return {
        "extrapolated_submit_probe_seconds": round(est_submit_s, 1),
        "submit_probe_budget_seconds": round(ref_budget, 1),
        "budget_share": round(share, 3),
        "obs_fit_seconds": round(obs_fit, 2),
        "obs_forecast_seconds": round(obs_forecast, 2),
        "sample_ratio": round(sample_ratio, 2),
        "warning": warning_text,
    }


def _is_probe_timeout_failure(probes: Mapping[str, Any] | None) -> bool:
    """Return True when a local probe result failed or skipped due to timeout / budget exhaustion."""

    if not isinstance(probes, Mapping):
        return False
    status = str(probes.get("status") or "").strip().lower()
    err = str(probes.get("error") or "").strip().lower()
    return bool(
        probes.get("wall_deadline_exceeded")
        or status in ("timeout", "fit_timeout", "skipped_low_budget")
        or "timeout" in err
    )


def walk_forward_selection(
    candidate: Evaluation,
    start: Evaluation,
    *,
    candidate_pre: Evaluation | None = None,
    start_pre: Evaluation | None = None,
    pre_available: bool = True,
    pre_invalid: bool = False,
    pre_report: Mapping[str, Any] | None = None,
    margin: float | None = None,
    unique_evals: int = 1,
    candidate_probes: Mapping[str, Any] | None = None,
    start_probes: Mapping[str, Any] | None = None,
    require_probes: bool = False,
    has_task_probes: bool = False,
    probe_drop_cap: float = WALK_FORWARD_PROBE_DROP_CAP,
    min_probe_pass_rate: float | None = None,
    target_probe_bar: float | None = None,
    candidate_errors: int | None = None,
    start_errors: int | None = None,
    candidate_coverage: float | None = None,
    candidate_violation_rate: float | None = None,
    start_violation_rate: float | None = None,
    max_violation_rate: float | None = None,
    _two_fold_prelim: bool = False,
) -> dict[str, Any]:
    """Non-short-circuiting two-fold causal walk-forward selection gated by paired moving-block SE."""

    def _finalize(res: dict[str, Any]) -> dict[str, Any]:
        if candidate_probes is not None and (start_probes is not None or require_probes):
            guarded, warn = apply_probe_non_regression_guard(
                res,
                candidate_probes,
                start_probes,
                require_probes=require_probes,
                drop_cap=probe_drop_cap,
                min_probe_pass_rate=min_probe_pass_rate,
            )
            if warn:
                guarded = {**guarded, "probe_warning": warn}
            return guarded
        return res

    uq_se_stats = paired_block_se_stats(candidate, start)
    raw_se_uq = uq_se_stats["se"]
    has_uq_se = (
        isinstance(raw_se_uq, (int, float))
        and math.isfinite(float(raw_se_uq))
        and float(raw_se_uq) > 1e-9
    )
    se_uq = float(raw_se_uq) if has_uq_se else None
    ladder_mult = _se_ladder_multiplier(unique_evals)

    two_fold_scale = bool(pre_available or _two_fold_prelim)
    if margin is not None:
        base_m = float(margin)
        if has_uq_se and se_uq is not None:
            se_scale = se_uq / math.sqrt(2.0) if two_fold_scale else se_uq
            eff_margin = round(max(base_m, se_scale * ladder_mult), 6)
        else:
            eff_margin = base_m
    elif has_uq_se and se_uq is not None:
        se_scale = se_uq / math.sqrt(2.0) if two_fold_scale else se_uq
        eff_margin = round(max(MIN_PRACTICAL_GAIN, se_scale * ladder_mult), 6)
    else:
        eff_margin = effective_replace_margin(start.score(), unique_evals)

    eff_mean_margin = (
        round(max(MIN_PRACTICAL_GAIN, (se_uq / math.sqrt(2.0)) * ladder_mult), 6)
        if (has_uq_se and se_uq is not None and margin is None)
        else round(0.75 * eff_margin, 6)
    )

    diagnostic = rolling_selection(candidate, start, margin=eff_margin)
    uq_delta = diagnostic["delta"]
    cand_h = candidate.horizon_scores()
    start_h = start.horizon_scores()
    uq_h_raw = {h: cand_h[h] - start_h[h] for h in start_h if h in cand_h}
    uq_h_deltas = {str(h): round(val, 4) for h, val in uq_h_raw.items()}
    min_uq_h = min(uq_h_raw.values(), default=0.0) if all(math.isfinite(v) for v in uq_h_raw.values()) else math.nan

    win_se_list: list[float | None] = list(uq_se_stats["windows"])
    enriched_windows: list[dict[str, Any]] = []
    win_caps: list[float] = []
    window_loss_exceeded = False
    win_gains: list[float] = []
    for w_idx, w in enumerate(diagnostic["windows"]):
        w_delta = w.get("delta")
        se_w = win_se_list[w_idx] if w_idx < len(win_se_list) else None
        if isinstance(se_w, (int, float)) and math.isfinite(float(se_w)) and float(se_w) > 1e-9:
            w_cap = round(max(WALK_FORWARD_WINDOW_LOSS_CAP, SE_WINDOW_Z * float(se_w)), 4)
            se_w_out: float | None = round(float(se_w), 5)
        else:
            w_cap = WALK_FORWARD_WINDOW_LOSS_CAP
            se_w_out = None
        win_caps.append(w_cap)
        if isinstance(w_delta, (int, float)):
            win_gains.append(float(w_delta))
            if math.isfinite(float(w_delta)) and float(w_delta) < -w_cap - SCORE_TOLERANCE:
                window_loss_exceeded = True
        enriched_windows.append({
            **w,
            **({"se_paired": se_w_out} if se_w_out is not None else {}),
            "loss_cap": w_cap,
        })
    min_win = (
        (min(win_gains) if all(math.isfinite(v) for v in win_gains) else math.nan)
        if len(win_gains) >= WINDOW_COUNT
        else 0.0
    )
    eff_window_cap = round(max(win_caps), 4) if win_caps else WALK_FORWARD_WINDOW_LOSS_CAP

    start_score = start.score()
    cand_score = candidate.score()
    cand_pr_for_pre = _probe_pass_rate(candidate_probes)
    start_pr_for_pre = _probe_pass_rate(start_probes)
    cand_probe_status_for_pre = (
        str(candidate_probes.get("status") or "").strip().lower()
        if isinstance(candidate_probes, Mapping)
        else ""
    )
    min_req_for_pre = (
        min(float(min_probe_pass_rate), CALIBRATED_PROBE_FLOOR)
        if (min_probe_pass_rate is not None and float(min_probe_pass_rate) > 0.0)
        else CALIBRATED_PROBE_FLOOR
    )
    probes_ok_for_relax = bool(
        (candidate_probes is None and not require_probes and not has_task_probes)
        or (
            candidate_probes is not None
            and (
                cand_probe_status_for_pre in ("skipped_inactive", "not_declared")
                or (cand_pr_for_pre is not None and cand_pr_for_pre + 1e-9 >= min_req_for_pre)
            )
        )
    )
    probe_gain = (
        (cand_pr_for_pre - start_pr_for_pre)
        if (cand_pr_for_pre is not None and start_pr_for_pre is not None)
        else None
    )
    probe_repair_floor = (
        float(min_probe_pass_rate)
        if (min_probe_pass_rate is not None and float(min_probe_pass_rate) > 0.0)
        else CALIBRATED_PROBE_FLOOR
    )
    eff_target_bar = _calibrated_target_probe_bar(min_probe_pass_rate, target_probe_bar)
    # NEVER bypass Ladder penalty when start_pr already meets or exceeds the calibrated target_probe_bar
    # unless an explicit active-control probe failure is strictly repaired with zero invariance regressions!
    start_below_target_bar = bool(
        start_pr_for_pre is not None and start_pr_for_pre + 1e-9 < eff_target_bar
    )
    start_ac_passed, _start_ac_total, start_ac_r = _extract_local_active_control(start_probes)
    cand_ac_passed, _cand_ac_total, cand_ac_r = _extract_local_active_control(candidate_probes)
    start_inv_info = _extract_local_invariance(start_probes)
    cand_inv_info = _extract_local_invariance(candidate_probes)
    inv_regressed_for_fix = bool(
        (start_inv_info["passed_names"] & cand_inv_info["failed_names"])
        or (
            start_inv_info["pass_rate"] is not None
            and cand_inv_info["pass_rate"] is not None
            and start_inv_info["pass_rate"] > 0.0
            and cand_inv_info["pass_rate"] + 1e-9 < start_inv_info["pass_rate"]
        )
    )
    ac_probe_gain = (
        (cand_ac_r - start_ac_r)
        if (cand_ac_r is not None and start_ac_r is not None)
        else None
    )
    base_strong_start_probe_fix = bool(
        math.isfinite(start_score)
        and start_score > STRONG_START_FLOOR
        and start_below_target_bar
        and probe_gain is not None
        and probe_gain + 1e-9 >= PROBE_FIX_MIN_GAIN
        and cand_pr_for_pre is not None
        and cand_pr_for_pre + 1e-9 >= min_req_for_pre
    )
    active_control_probe_fix = bool(
        math.isfinite(start_score)
        and start_score > STRONG_START_FLOOR
        and start_below_target_bar
        and cand_ac_r is not None
        and start_ac_r is not None
        and start_ac_r + 1e-9 < 1.0
        and ac_probe_gain is not None
        and (
            ac_probe_gain + 1e-9 >= PROBE_FIX_MIN_GAIN
            or (
                ac_probe_gain > 1e-9
                and cand_ac_r >= 1.0 - 1e-9
                and (
                    start_ac_passed is None
                    or cand_ac_passed is None
                    or cand_ac_passed > start_ac_passed
                )
            )
        )
        and not inv_regressed_for_fix
        and cand_pr_for_pre is not None
        and (start_pr_for_pre is None or cand_pr_for_pre + 1e-9 >= start_pr_for_pre)
        and cand_pr_for_pre + 1e-9 >= min_req_for_pre
    )
    strong_start_probe_fix = bool(base_strong_start_probe_fix or active_control_probe_fix)
    # Tier 1: hard-floor repair (start_pr < min_probe_pass_rate/0.50 -> tolerates -PROBE_REPAIR_SKILL_TOL)
    strong_start_probe_floor_repair = bool(
        base_strong_start_probe_fix
        and start_pr_for_pre is not None
        and start_pr_for_pre + 1e-9 < probe_repair_floor
        and cand_pr_for_pre is not None
        and cand_pr_for_pre + 1e-9 >= probe_repair_floor
        and probe_gain is not None
        and probe_gain + 1e-9 >= PROBE_REPAIR_MIN_GAIN
    )
    # Tier 2: calibrated-bar repair (e.g. start 0.80 -> cand 1.00 when min_probe_pass_rate=0.70 / target_bar=0.85,
    # non-regressing skill band: score_delta >= -0.002 and wf_delta >= -0.005).
    calibrated_bar_active = bool(
        (min_probe_pass_rate is not None and float(min_probe_pass_rate) > 0.0)
        or (target_probe_bar is not None and float(target_probe_bar) > 0.0)
    )
    strong_start_probe_bar_repair = bool(
        calibrated_bar_active
        and base_strong_start_probe_fix
        and start_pr_for_pre is not None
        and start_pr_for_pre + 1e-9 < eff_target_bar
        and cand_pr_for_pre is not None
        and cand_pr_for_pre + 1e-9 >= eff_target_bar
        and probe_gain is not None
        and probe_gain + 1e-9 >= PROBE_REPAIR_MIN_GAIN
    )
    strong_start_probe_repair = bool(strong_start_probe_floor_repair or strong_start_probe_bar_repair)
    repair_uq_tol = (
        PROBE_REPAIR_SKILL_TOL if strong_start_probe_floor_repair else PROBE_BAR_REPAIR_UQ_TOL
    )
    repair_wf_tol = (
        PROBE_REPAIR_SKILL_TOL if strong_start_probe_floor_repair else PROBE_BAR_REPAIR_WF_TOL
    )
    start_min_horizon = (
        min(start_h.values())
        if (start_h and all(math.isfinite(v) for v in start_h.values()))
        else start_score
    )
    start_has_severe_neg_horizon = bool(
        math.isfinite(start_min_horizon)
        and start_min_horizon < STRONG_TEMPLATE_HORIZON_MIN_FLOOR - SCORE_TOLERANCE
    )
    # Require genuine template strength (start_score >= 0.15 AND no severely negative horizon);
    # removes the discontinuous start_score > 0.05 + probe >= 0.90 cliff.
    is_strong_template_start = bool(
        math.isfinite(start_score)
        and start_score + SCORE_TOLERANCE >= STRONG_TEMPLATE_SCORE_FLOOR
        and not start_has_severe_neg_horizon
    )
    tighten_strong_template = bool(
        is_strong_template_start and not strong_start_probe_repair and not strong_start_probe_fix
    )
    eff_base_h_cap = STRONG_TEMPLATE_HORIZON_CAP if tighten_strong_template else WALK_FORWARD_HORIZON_CAP
    eff_max_h_cap = WALK_FORWARD_HORIZON_MAX_CAP

    uq_h_se: dict[int, float] = dict(uq_se_stats["horizons"])
    uq_h_caps: dict[int, float] = {}
    uq_tripped: list[tuple[int, float, float]] = []
    uq_catastrophic_tripped: list[tuple[int, float, float]] = []
    for h, h_delta in uq_h_raw.items():
        se_h = uq_h_se.get(h)
        if tighten_strong_template:
            h_cap = (
                min(WALK_FORWARD_HORIZON_MAX_CAP, round(max(STRONG_TEMPLATE_HORIZON_CAP, 2.0 * float(se_h)), 4))
                if (isinstance(se_h, (int, float)) and math.isfinite(float(se_h)) and float(se_h) > 1e-9)
                else STRONG_TEMPLATE_HORIZON_CAP
            )
        else:
            h_cap = (
                round(max(eff_base_h_cap, SE_HORIZON_Z * float(se_h)), 4)
                if (isinstance(se_h, (int, float)) and math.isfinite(float(se_h)) and float(se_h) > 1e-9)
                else eff_base_h_cap
            )
        uq_h_caps[h] = h_cap
        if math.isfinite(h_delta):
            if h_delta < -h_cap - SCORE_TOLERANCE:
                uq_tripped.append((h, h_delta, h_cap))
            cat_cap = round(UQ_CATASTROPHIC_HORIZON_MULT * h_cap, 4)
            if h_delta < -cat_cap - SCORE_TOLERANCE:
                uq_catastrophic_tripped.append((h, h_delta, cat_cap))
    uq_horizon_exceeded = bool(uq_tripped)
    uq_horizon_catastrophic = bool(uq_catastrophic_tripped)
    uq_h_caps_out = {str(h): cap for h, cap in uq_h_caps.items()}
    eff_horizon_cap = round(max(uq_h_caps.values()), 4) if uq_h_caps else eff_base_h_cap
    blend50_score = _blend50_uq_score(candidate, start) if is_strong_template_start else None

    # Non-blocking advisory when 50/50 blend with start exceeds standalone replacement:
    # never penalizes genuinely orthogonal models that beat start on UQ/pre/horizons/probes.
    blend_opportunity: dict[str, Any] | None = None
    if (
        tighten_strong_template
        and blend50_score is not None
        and math.isfinite(cand_score)
        and blend50_score > cand_score + BLEND_SHRINKAGE_TOL
    ):
        b50_gap = round(cand_score - blend50_score, 4)
        blend_opportunity = {
            "blend50_uq_score": round(blend50_score, 4),
            "blend50_uq_gap": b50_gap,
            "tip": (
                f"0.5*start + 0.5*candidate 本地得分 {blend50_score:+.4f} 高于独立替换 {cand_score:+.4f}"
                f"（潜在融合增益 {blend50_score - cand_score:+.4f}）；候选误差与起始模板互补，"
                "建议考虑与起始模板融合以获取额外收益（非阻塞提示）。"
            ),
        }

    base: dict[str, Any] = {
        **diagnostic,
        "windows": enriched_windows,
        "policy": WALK_FORWARD_SELECTION,
        "passed": False,
        "window_passed": diagnostic["passed"],
        "window_reason": diagnostic["reason"],
        "uq_horizons": uq_h_deltas,
        "uq_horizon_caps": uq_h_caps_out,
        "pre_available": pre_available,
        "effective_margin": eff_margin,
        "effective_mean_margin": eff_mean_margin,
        "effective_window_loss_cap": eff_window_cap,
        "effective_horizon_loss_cap": eff_horizon_cap,
        "strong_template_guard": tighten_strong_template,
        **(
            {"start_min_horizon": round(float(start_min_horizon), 4)}
            if (start_h and math.isfinite(start_min_horizon))
            else {}
        ),
        **({"start_has_severe_neg_horizon": True} if start_has_severe_neg_horizon else {}),
        **(
            {
                "blend50_uq_score": round(blend50_score, 4),
                "blend50_uq_gap": round(cand_score - blend50_score, 4),
            }
            if (blend50_score is not None and math.isfinite(cand_score))
            else {}
        ),
        **({"blend_opportunity": blend_opportunity} if blend_opportunity is not None else {}),
        **({"se_uq_paired": round(se_uq, 6)} if se_uq is not None else {}),
    }

    # Accumulate ALL failing Phase-1 (UQ) gates without short-circuiting.
    failed_gates: list[str] = []

    def _add_fail(gate: str) -> None:
        if gate not in failed_gates:
            failed_gates.append(gate)

    if not math.isfinite(uq_delta) or not math.isfinite(min_uq_h) or not math.isfinite(min_win):
        _add_fail("nonfinite_score")

    # Strict runtime error-elimination tie-break (ONLY active when start_errors > 0 and candidate strictly
    # reduces runtime prediction errors with full coverage, non-inferior score >= -1e-4, non-degrading
    # diagnostic violation rate within gate, and non-degrading local probes). NEVER weakens the 0.003
    # anti-noise threshold when start_errors == 0.
    eff_cand_cov = (
        float(candidate_coverage)
        if (
            isinstance(candidate_coverage, (int, float))
            and not isinstance(candidate_coverage, bool)
            and math.isfinite(float(candidate_coverage))
        )
        else _evaluation_coverage(candidate)
    )
    eff_max_vr = (
        float(max_violation_rate)
        if (
            isinstance(max_violation_rate, (int, float))
            and not isinstance(max_violation_rate, bool)
            and math.isfinite(float(max_violation_rate))
        )
        else ERROR_ELIMINATION_MAX_VIOLATION_RATE
    )
    cand_vr_ok = True
    if candidate_violation_rate is not None:
        if (
            not isinstance(candidate_violation_rate, (int, float))
            or isinstance(candidate_violation_rate, bool)
            or not math.isfinite(float(candidate_violation_rate))
        ):
            cand_vr_ok = False
        else:
            cand_vr_val = float(candidate_violation_rate)
            if cand_vr_val > eff_max_vr + 1e-12 or (
                isinstance(start_violation_rate, (int, float))
                and not isinstance(start_violation_rate, bool)
                and math.isfinite(float(start_violation_rate))
                and cand_vr_val > float(start_violation_rate) + 1e-12
            ):
                cand_vr_ok = False
    probes_non_degrading_for_err_fix = bool(
        candidate_probes is None
        or (
            cand_probe_status_for_pre not in ("error", "skipped_low_budget")
            and (
                start_pr_for_pre is None
                or (cand_pr_for_pre is not None and cand_pr_for_pre + 1e-9 >= start_pr_for_pre)
            )
            and (
                start_ac_r is None
                or (cand_ac_r is not None and cand_ac_r + 1e-9 >= start_ac_r)
            )
            and not inv_regressed_for_fix
        )
    )
    error_elimination_eligible = bool(
        isinstance(start_errors, int)
        and not isinstance(start_errors, bool)
        and start_errors > 0
        and isinstance(candidate_errors, int)
        and not isinstance(candidate_errors, bool)
        and 0 <= candidate_errors < start_errors
        and math.isfinite(eff_cand_cov)
        and eff_cand_cov >= 1.0 - 1e-12
        and cand_vr_ok
        and probes_non_degrading_for_err_fix
    )

    uq_probe_fix_bypass = False
    error_elimination_uq_bypass = False
    if math.isfinite(uq_delta):
        if uq_delta + SCORE_TOLERANCE < eff_margin:
            if (
                (strong_start_probe_repair and uq_delta + SCORE_TOLERANCE >= -repair_uq_tol)
                or (
                    base_strong_start_probe_fix
                    and (
                        (two_fold_scale and uq_delta >= -SCORE_TOLERANCE)
                        or (not two_fold_scale and uq_delta > SCORE_TOLERANCE)
                    )
                )
                or (active_control_probe_fix and uq_delta > SCORE_TOLERANCE)
            ):
                uq_probe_fix_bypass = True
            elif (
                error_elimination_eligible
                and uq_delta + SCORE_TOLERANCE >= -ERROR_ELIMINATION_SCORE_TOL
            ):
                error_elimination_uq_bypass = True
            else:
                _add_fail("overall_gain_below_margin")
        if (
            tighten_strong_template
            and start_score + SCORE_TOLERANCE >= STRONG_TEMPLATE_STRICT_PRE_FLOOR
            and uq_delta <= SCORE_TOLERANCE
            and not error_elimination_uq_bypass
        ):
            if (
                error_elimination_eligible
                and uq_delta + SCORE_TOLERANCE >= -ERROR_ELIMINATION_SCORE_TOL
            ):
                error_elimination_uq_bypass = True
            else:
                _add_fail("overall_gain_below_margin")

    has_uq_window_regression = bool(len(win_gains) >= WINDOW_COUNT and window_loss_exceeded)
    if has_uq_window_regression:
        _add_fail("window_loss_above_cap")
    has_uq_diag_regression = bool(has_uq_window_regression or uq_horizon_exceeded or uq_horizon_catastrophic)

    horizon_meta: dict[str, Any] = {}
    if two_fold_scale:
        if uq_horizon_catastrophic:
            tripped_h, tripped_delta, tripped_cap = min(
                uq_catastrophic_tripped, key=lambda item: (item[1] + item[2], item[0])
            )
            _add_fail("horizon_loss_above_cap")
            horizon_meta = {
                "effective_horizon_loss_cap": tripped_cap,
                "tripped_horizon": tripped_h,
                "tripped_horizon_delta": round(tripped_delta, 4),
                "tripped_horizon_cap": tripped_cap,
                "tripped_horizon_scope": "uq_catastrophic",
            }
    elif uq_horizon_exceeded:
        tripped_h, tripped_delta, tripped_cap = min(
            uq_tripped, key=lambda item: (item[1] + item[2], item[0])
        )
        _add_fail("horizon_loss_above_cap")
        horizon_meta = {
            "effective_horizon_loss_cap": tripped_cap,
            "tripped_horizon": tripped_h,
            "tripped_horizon_delta": round(tripped_delta, 4),
            "tripped_horizon_cap": tripped_cap,
            "tripped_horizon_scope": "uq",
        }

    if not pre_available:
        passed_p1 = len(failed_gates) == 0
        p1_err_tiebreak = bool(passed_p1 and error_elimination_uq_bypass)
        p1_reason = (
            "error_elimination_tiebreak"
            if p1_err_tiebreak
            else ("passed_single_fold" if passed_p1 else failed_gates[0])
        )
        p1_result: dict[str, Any] = {
            **base,
            **horizon_meta,
            "passed": passed_p1,
            "reason": p1_reason,
            "failed_gates": list(failed_gates),
            "walk_forward_score": cand_score,
            **(
                {
                    "error_elimination_tiebreak": True,
                    "start_errors": int(start_errors or 0),
                    "candidate_errors": int(candidate_errors or 0),
                    **(
                        {"candidate_violation_rate": round(float(candidate_violation_rate), 6)}
                        if isinstance(candidate_violation_rate, (int, float))
                        and math.isfinite(float(candidate_violation_rate))
                        else {}
                    ),
                    **(
                        {"start_violation_rate": round(float(start_violation_rate), 6)}
                        if isinstance(start_violation_rate, (int, float))
                        and math.isfinite(float(start_violation_rate))
                        else {}
                    ),
                }
                if p1_err_tiebreak
                else {}
            ),
            **(
                {
                    "probe_fix_unblocked": True,
                    **({"probe_gain": round(float(probe_gain), 4)} if probe_gain is not None else {}),
                    **(
                        {
                            "active_control_probe_fix": True,
                            "active_control_probe_gain": round(float(ac_probe_gain), 4),
                        }
                        if (active_control_probe_fix and ac_probe_gain is not None)
                        else {}
                    ),
                    **(
                        {"probe_repair_skill_tolerated": True}
                        if (strong_start_probe_repair and uq_delta <= SCORE_TOLERANCE)
                        else {}
                    ),
                }
                if (
                    passed_p1
                    and uq_probe_fix_bypass
                    and not _two_fold_prelim
                    and (probe_gain is not None or ac_probe_gain is not None)
                )
                else {}
            ),
        }
        return p1_result if _two_fold_prelim else _finalize(p1_result)

    if pre_invalid or candidate_pre is None or start_pre is None:
        _add_fail("pre_fold_invalid")
        pre_diag = _pre_invalid_diagnostics(pre_report)
        invalid_res = {
            **base,
            **horizon_meta,
            **pre_diag,
            "passed": False,
            "reason": failed_gates[0],
            "failed_gates": list(failed_gates),
        }
        return invalid_res if _two_fold_prelim else _finalize(invalid_res)

    pre_degen = _assess_pre_fold_degeneracy(candidate_pre, start_pre)
    pre_fold_degenerate = bool(pre_degen["degenerate"])
    n_eff_ratio = float(pre_degen.get("n_eff_ratio", 1.0))
    pre_weight = float(pre_degen.get("pre_weight", 0.5))
    uq_weight = float(pre_degen.get("uq_weight", 0.5))

    pre_score = candidate_pre.score()
    pre_base = start_pre.score()
    pre_delta = pre_score - pre_base
    cand_pre_h = candidate_pre.horizon_scores()
    start_pre_h = start_pre.horizon_scores()
    pre_h_raw = {h: cand_pre_h[h] - start_pre_h[h] for h in start_pre_h if h in cand_pre_h}
    pre_h_deltas = {str(h): round(val, 4) for h, val in pre_h_raw.items()}
    min_pre_h = min(pre_h_raw.values(), default=0.0) if all(math.isfinite(v) for v in pre_h_raw.values()) else math.nan
    shared_h = [h for h in start_h if h in cand_h and h in start_pre_h and h in cand_pre_h]
    wf_h_raw = {
        h: uq_weight * (cand_h[h] - start_h[h]) + pre_weight * (cand_pre_h[h] - start_pre_h[h])
        for h in shared_h
    }
    wf_h_deltas = {str(h): round(val, 4) for h, val in wf_h_raw.items()}
    min_wf_h = (
        min(wf_h_raw.values(), default=0.0) if all(math.isfinite(v) for v in wf_h_raw.values()) else math.nan
    )
    wf_delta = uq_weight * uq_delta + pre_weight * pre_delta
    wf_score = uq_weight * cand_score + pre_weight * pre_score

    pre_se_stats = paired_block_se_stats(candidate_pre, start_pre)
    raw_se_pre = pre_se_stats["se"]
    has_pre_se = (
        isinstance(raw_se_pre, (int, float))
        and math.isfinite(float(raw_se_pre))
        and float(raw_se_pre) > 1e-9
    )
    se_pre = float(raw_se_pre) if has_pre_se else None
    if se_uq is not None and se_pre is not None:
        se_wf: float | None = math.sqrt((uq_weight * se_uq) ** 2 + (pre_weight * se_pre) ** 2)
    elif se_uq is not None:
        se_wf = se_uq
    elif se_pre is not None:
        se_wf = (pre_weight * se_pre) if pre_fold_degenerate else se_pre
    else:
        se_wf = None

    if se_wf is not None and se_wf > 1e-9:
        eff_wf_margin = round(max(MIN_PRACTICAL_GAIN, se_wf * ladder_mult), 6)
        if margin is not None:
            eff_wf_margin = round(max(eff_wf_margin, 0.75 * float(margin)), 6)
    else:
        eff_wf_margin = eff_mean_margin

    eligible_blocks = int(diagnostic.get("eligible_blocks") or 0)
    raw_pre_blocks = getattr(getattr(candidate_pre, "stage", None), "blocks", None)
    pre_blocks = int(np.unique(raw_pre_blocks).size) if raw_pre_blocks is not None else 0
    block_counts = [b for b in (eligible_blocks, pre_blocks) if b > 0]
    eff_pre_blocks = min(block_counts) if block_counts else 0
    if eff_pre_blocks > 0:
        pre_block_scale = min(
            PRE_SMALL_BLOCK_MAX_SCALE,
            max(1.0, math.sqrt(float(PRE_BLOCK_REF) / float(eff_pre_blocks))),
        )
    else:
        pre_block_scale = 1.0
    eff_pre_z = SE_PRE_Z * pre_block_scale
    base_pre_floor = (
        round(max(-PRE_MAX_LOSS_CAP, -eff_pre_z * se_pre), 6)
        if (has_pre_se and se_pre is not None)
        else WALK_FORWARD_PRE_FLOOR
    )

    # Smooth strength factor tau in [0, 1] across (NAIVE_START_SCORE_THRESHOLD=0.05, STRONG_TEMPLATE_SCORE_FLOOR=0.15];
    # uses max(start_score, pre_base) so strong pre-fold anchors aren't treated as naive, while dropping to 0.0
    # whenever the start template has a severely negative/broken horizon.
    eff_start_strength = (
        max(start_score, pre_base)
        if (math.isfinite(start_score) and math.isfinite(pre_base))
        else start_score
    )
    if start_has_severe_neg_horizon or not math.isfinite(eff_start_strength):
        strength_tau = 0.0
    else:
        strength_span = max(1e-9, STRONG_TEMPLATE_SCORE_FLOOR - NAIVE_START_SCORE_THRESHOLD)
        strength_tau = max(0.0, min(1.0, (eff_start_strength - NAIVE_START_SCORE_THRESHOLD) / strength_span))
    calibrated_min_tol = STRONG_PRE_MIN_TOL + (1.0 - strength_tau) * (PRE_MAX_LOSS_CAP - STRONG_PRE_MIN_TOL)
    calibrated_se_tol = STRONG_PRE_SE_Z * float(se_pre) if (has_pre_se and se_pre is not None) else 0.0
    calibrated_pre_floor = round(-min(STRONG_PRE_MAX_CAP, max(calibrated_min_tol, calibrated_se_tol)), 6)

    # Three mutually disjoint pre_floor regimes: "probe_repair" | "naive_start" | "standard".
    is_naive_start = bool(
        math.isfinite(start_score)
        and start_score <= NON_TRIVIAL_START_SCORE
        and math.isfinite(pre_base)
        and pre_base <= NON_TRIVIAL_START_SCORE
    )
    start_is_naive_baseline = bool(
        math.isfinite(start_score)
        and start_score <= NAIVE_START_SCORE_THRESHOLD + SCORE_TOLERANCE
        and math.isfinite(pre_base)
        and pre_base <= NAIVE_START_SCORE_THRESHOLD + SCORE_TOLERANCE
    )
    start_is_probe_failing = bool(
        start_pr_for_pre is not None
        and start_pr_for_pre + 1e-9 < probe_repair_floor
        and math.isfinite(pre_base)
        and pre_base <= NON_TRIVIAL_START_SCORE
    )
    cand_has_verified_probes = bool(
        cand_pr_for_pre is not None
        and cand_probe_status_for_pre not in ("skipped_inactive", "not_declared", "error")
        and cand_pr_for_pre + 1e-9 >= min_req_for_pre
        and (start_pr_for_pre is None or cand_pr_for_pre + 1e-9 >= start_pr_for_pre)
        and (
            not start_is_probe_failing
            or (start_pr_for_pre is not None and cand_pr_for_pre > start_pr_for_pre + 1e-9)
        )
    )

    pre_floor = base_pre_floor
    naive_start_pre_relaxed = False
    naive_start_composite_relaxed = False
    naive_start_composite_score: float | None = None
    probe_repair_pre_relaxed = False
    pre_fold_degenerate_relaxed = False

    if strong_start_probe_repair:
        pre_regime = "probe_repair"
        if (
            math.isfinite(uq_delta)
            and uq_delta + SCORE_TOLERANCE >= -repair_uq_tol
            and math.isfinite(wf_delta)
            and wf_delta + SCORE_TOLERANCE >= -repair_wf_tol
            and pre_floor > -repair_wf_tol
        ):
            pre_floor = round(-repair_wf_tol, 6)
            probe_repair_pre_relaxed = True
    elif start_is_naive_baseline or start_is_probe_failing:
        pre_regime = "naive_start"
        if (
            is_naive_start
            and probes_ok_for_relax
            and math.isfinite(wf_score)
            and math.isfinite(wf_delta)
            and wf_score >= NAIVE_START_STRONG_WF_SCORE
            and wf_delta + SCORE_TOLERANCE >= eff_wf_margin
            and pre_floor > NAIVE_START_PRE_SOFT_FLOOR
        ):
            pre_floor = round(NAIVE_START_PRE_SOFT_FLOOR, 6)
            naive_start_pre_relaxed = True
        if (
            cand_has_verified_probes
            and math.isfinite(uq_delta)
            and uq_delta > SCORE_TOLERANCE
            and math.isfinite(cand_score)
            and cand_score > SCORE_TOLERANCE
            and math.isfinite(pre_score)
            and math.isfinite(pre_delta)
            and pre_delta + SCORE_TOLERANCE < pre_floor
            and pre_score + SCORE_TOLERANCE >= NAIVE_START_PRE_CATASTROPHIC_FLOOR
            and pre_delta + SCORE_TOLERANCE >= NAIVE_START_PRE_CATASTROPHIC_FLOOR
        ):
            probe_bonus = NAIVE_START_COMPOSITE_PROBE_BONUS * max(0.0, float(probe_gain or 0.0))
            comp_score = (
                NAIVE_START_COMPOSITE_UQ_WEIGHT * float(uq_delta)
                + NAIVE_START_COMPOSITE_PRE_WEIGHT * float(pre_delta)
                + probe_bonus
            )
            if math.isfinite(comp_score) and comp_score + SCORE_TOLERANCE >= 0.0:
                pre_floor = round(NAIVE_START_PRE_CATASTROPHIC_FLOOR, 6)
                naive_start_composite_relaxed = True
                naive_start_composite_score = round(comp_score, 4)
    else:
        pre_regime = "standard"
        if math.isfinite(wf_delta) and wf_delta >= -SCORE_TOLERANCE:
            # Statistically calibrated one-sided tolerance: -min(0.05, max(min_tol(tau), 1.65 * se_pre))
            # where min_tol(tau) transitions smoothly from 0.025 at start=0.05 to 0.015 at start>=0.15.
            pre_floor = calibrated_pre_floor
        else:
            # Negative two-fold wf_delta: keep tight pre_floor so true overfitting collapses are caught.
            neg_wf_floor = (
                max(-STRONG_PRE_MIN_TOL, -SE_PRE_Z * float(se_pre))
                if (has_pre_se and se_pre is not None)
                else WALK_FORWARD_PRE_FLOOR
            )
            pre_floor = round(neg_wf_floor, 6)

    if (
        pre_fold_degenerate
        and n_eff_ratio < 1.0 - 1e-9
        and probes_ok_for_relax
        and math.isfinite(uq_delta)
        and uq_delta > SCORE_TOLERANCE
        and not has_uq_diag_regression
        and (
            (math.isfinite(wf_delta) and wf_delta >= -SCORE_TOLERANCE)
            or (
                active_control_probe_fix
                and math.isfinite(wf_delta)
                and wf_delta + SCORE_TOLERANCE >= -PROBE_BAR_REPAIR_WF_TOL
            )
            or (
                strong_start_probe_repair
                and math.isfinite(wf_delta)
                and wf_delta + SCORE_TOLERANCE >= -repair_wf_tol
            )
        )
    ):
        neff_scale = min(PRE_SMALL_BLOCK_MAX_SCALE, 1.0 / math.sqrt(max(n_eff_ratio, 1e-6)))
        neff_tol = min(
            PRE_NEFF_FLOOR_CAP,
            max(
                calibrated_min_tol * neff_scale,
                calibrated_se_tol * neff_scale,
                (1.0 - n_eff_ratio) * PRE_NEFF_FLOOR_CAP,
            ),
        )
        neff_floor = round(-neff_tol, 6)
        if neff_floor < pre_floor:
            pre_floor = neff_floor
            pre_fold_degenerate_relaxed = True

    pre_h_se: dict[int, float] = dict(pre_se_stats["horizons"])
    wf_h_caps: dict[int, float] = {}
    wf_tripped: list[tuple[int, float, float]] = []
    for h, wf_h_val in wf_h_raw.items():
        s_u = uq_h_se.get(h)
        s_p = pre_h_se.get(h)
        u_ok = isinstance(s_u, (int, float)) and math.isfinite(float(s_u)) and float(s_u) > 1e-9
        p_ok = isinstance(s_p, (int, float)) and math.isfinite(float(s_p)) and float(s_p) > 1e-9
        if u_ok and p_ok:
            s_wf_h: float | None = math.sqrt((uq_weight * float(s_u)) ** 2 + (pre_weight * float(s_p)) ** 2)
        elif u_ok:
            s_wf_h = float(s_u)
        elif p_ok:
            s_wf_h = float(s_p)
        else:
            s_wf_h = None
        if tighten_strong_template:
            h_cap = (
                min(WALK_FORWARD_HORIZON_MAX_CAP, round(max(STRONG_TEMPLATE_HORIZON_CAP, 2.0 * float(s_wf_h)), 4))
                if (s_wf_h is not None and math.isfinite(float(s_wf_h)) and float(s_wf_h) > 1e-9)
                else STRONG_TEMPLATE_HORIZON_CAP
            )
        else:
            h_cap = (
                round(min(eff_max_h_cap, max(eff_base_h_cap, SE_HORIZON_Z * s_wf_h)), 4)
                if s_wf_h is not None
                else eff_base_h_cap
            )
        wf_h_caps[h] = h_cap
        if math.isfinite(wf_h_val) and wf_h_val < -h_cap - SCORE_TOLERANCE:
            wf_tripped.append((h, wf_h_val, h_cap))
    selection_warnings: list[str] = []
    if pre_fold_degenerate:
        selection_warnings.append(
            f"pre_fold_degenerate: {pre_degen['reason']} "
            f"(downweighted pre_fold weight to {pre_weight:.4f}; relying primarily on calibration_uq + probes)"
        )
    strong_uq_h_tripped: list[tuple[int, float, float]] = []
    if tighten_strong_template and uq_tripped:
        # V31: When two-fold wf_h >= -cap_h passes its SE-calibrated cap, record the single-fold UQ
        # horizon dip as an advisory warning in selection["warnings"] instead of failing passed.
        for h, h_delta, h_cap in uq_tripped:
            wf_h_val = wf_h_raw.get(h)
            wf_cap_h = wf_h_caps.get(h, h_cap)
            if wf_h_val is None or not math.isfinite(wf_h_val):
                strong_uq_h_tripped.append((h, h_delta, h_cap))
            elif wf_h_val >= -wf_cap_h - SCORE_TOLERANCE:
                selection_warnings.append(
                    f"strong_uq_horizon_dip: h={h} uq_delta={h_delta:+.4f} < -{h_cap:.4f} "
                    f"(two-fold wf_delta={wf_h_val:+.4f} >= -{wf_cap_h:.4f}; advisory only)"
                )
    wf_horizon_exceeded = bool(wf_tripped)
    pre_fold_explicitly_relaxed = bool(naive_start_pre_relaxed or naive_start_composite_relaxed)
    pre_h_cat_cap = PRE_HORIZON_CATASTROPHIC_CAP
    pre_catastrophic_tripped: list[tuple[int, float, float]] = []
    if math.isfinite(pre_base) and pre_base >= 0.0 and not pre_fold_explicitly_relaxed:
        for h, pre_h_val in pre_h_raw.items():
            if math.isfinite(pre_h_val) and pre_h_val < -pre_h_cat_cap - SCORE_TOLERANCE:
                pre_catastrophic_tripped.append((h, pre_h_val, pre_h_cat_cap))
    wf_h_caps_out = {str(h): cap for h, cap in wf_h_caps.items()}
    eff_wf_horizon_cap = round(max(wf_h_caps.values()), 4) if wf_h_caps else eff_horizon_cap

    # Accumulate ALL Phase-2 (pre-fold + walk-forward) failures without short-circuiting.
    if not math.isfinite(pre_delta) or not math.isfinite(min_pre_h) or not math.isfinite(min_wf_h):
        _add_fail("nonfinite_score")

    eff_err_pre_floor = (
        min(pre_floor, -ERROR_ELIMINATION_SCORE_TOL)
        if error_elimination_eligible
        else pre_floor
    )
    pre_noise_tolerated = bool(
        math.isfinite(pre_delta)
        and pre_delta + SCORE_TOLERANCE < WALK_FORWARD_PRE_FLOOR
        and pre_delta + SCORE_TOLERANCE >= eff_err_pre_floor
    )
    if math.isfinite(pre_delta) and pre_delta + SCORE_TOLERANCE < eff_err_pre_floor:
        _add_fail("pre_fold_regression")

    if wf_horizon_exceeded:
        pre_h_catastrophic = any(
            math.isfinite(v) and v + SCORE_TOLERANCE < NAIVE_START_PRE_CATASTROPHIC_FLOOR
            for v in pre_h_raw.values()
        )
        if not (naive_start_composite_relaxed and not uq_horizon_exceeded and not pre_h_catastrophic):
            _add_fail("horizon_loss_above_cap")
            if not horizon_meta:
                tripped_h, tripped_delta, tripped_cap = min(
                    wf_tripped, key=lambda item: (item[1] + item[2], item[0])
                )
                horizon_meta = {
                    "effective_horizon_loss_cap": tripped_cap,
                    "tripped_horizon": tripped_h,
                    "tripped_horizon_delta": round(tripped_delta, 4),
                    "tripped_horizon_cap": tripped_cap,
                    "tripped_horizon_scope": "walk_forward",
                }
    if strong_uq_h_tripped:
        _add_fail("horizon_loss_above_cap")
        if not horizon_meta:
            tripped_h, tripped_delta, tripped_cap = min(
                strong_uq_h_tripped, key=lambda item: (item[1] + item[2], item[0])
            )
            horizon_meta = {
                "effective_horizon_loss_cap": tripped_cap,
                "tripped_horizon": tripped_h,
                "tripped_horizon_delta": round(tripped_delta, 4),
                "tripped_horizon_cap": tripped_cap,
                "tripped_horizon_scope": "uq_strong_template",
            }
    if pre_catastrophic_tripped:
        _add_fail("horizon_loss_above_cap")
        if not horizon_meta:
            tripped_h, tripped_delta, tripped_cap = min(
                pre_catastrophic_tripped, key=lambda item: (item[1] + item[2], item[0])
            )
            horizon_meta = {
                "effective_horizon_loss_cap": tripped_cap,
                "tripped_horizon": tripped_h,
                "tripped_horizon_delta": round(tripped_delta, 4),
                "tripped_horizon_cap": tripped_cap,
                "tripped_horizon_scope": "pre_catastrophic",
            }

    probe_fix_unblocked = False
    error_elimination_wf_bypass = False
    active_control_unblocked = bool(
        active_control_probe_fix
        and math.isfinite(uq_delta)
        and uq_delta > SCORE_TOLERANCE
        and not has_uq_diag_regression
        and not wf_horizon_exceeded
        and not pre_catastrophic_tripped
        and math.isfinite(pre_delta)
        and pre_delta + SCORE_TOLERANCE >= pre_floor
        and math.isfinite(wf_delta)
        and wf_delta + SCORE_TOLERANCE >= -PROBE_BAR_REPAIR_WF_TOL
    )
    if math.isfinite(wf_delta) and wf_delta + SCORE_TOLERANCE < eff_wf_margin:
        if naive_start_composite_relaxed:
            pass
        elif (
            (
                strong_start_probe_repair
                and wf_delta + SCORE_TOLERANCE >= -repair_wf_tol
                and math.isfinite(uq_delta)
                and uq_delta + SCORE_TOLERANCE >= -repair_uq_tol
            )
            or (
                base_strong_start_probe_fix
                and wf_delta > SCORE_TOLERANCE
                and math.isfinite(uq_delta)
                and uq_delta >= -SCORE_TOLERANCE
            )
            or active_control_unblocked
        ):
            probe_fix_unblocked = True
        elif (
            error_elimination_eligible
            and math.isfinite(uq_delta)
            and uq_delta + SCORE_TOLERANCE >= -ERROR_ELIMINATION_SCORE_TOL
            and wf_delta + SCORE_TOLERANCE >= -ERROR_ELIMINATION_SCORE_TOL
        ):
            error_elimination_wf_bypass = True
        else:
            _add_fail("walk_forward_gain_below_margin")

    passed_all = len(failed_gates) == 0
    wf_err_tiebreak = bool(
        passed_all and error_elimination_eligible and (error_elimination_uq_bypass or error_elimination_wf_bypass)
    )
    wf_reason = (
        "error_elimination_tiebreak"
        if wf_err_tiebreak
        else ("passed" if passed_all else failed_gates[0])
    )
    enriched: dict[str, Any] = {
        **base,
        "effective_mean_margin": eff_wf_margin,
        "effective_pre_floor": pre_floor,
        "pre_regime": pre_regime,
        "pre_fold_degenerate": pre_fold_degenerate,
        "pre_fold_weight": pre_weight,
        "n_eff_ratio": n_eff_ratio,
        **(
            {"min_target_pre_units": pre_degen["min_target_units"]}
            if pre_degen["min_target_units"] is not None
            else {}
        ),
        **(
            {"pre_unit_kind": pre_degen["unit_kind"]}
            if pre_degen["unit_kind"] is not None
            else {}
        ),
        **(
            {
                "pre_fold_degenerate_reason": pre_degen["reason"],
                "pre_target_units": dict(pre_degen["target_units"]),
                **(
                    {"min_target_pre_origins": pre_degen["min_target_origins"]}
                    if pre_degen["min_target_origins"] is not None
                    else {}
                ),
            }
            if pre_fold_degenerate
            else {}
        ),
        **({"pre_fold_degenerate_relaxed": True} if (passed_all and pre_fold_degenerate_relaxed) else {}),
        "effective_horizon_loss_cap": eff_wf_horizon_cap,
        "wf_horizon_caps": wf_h_caps_out,
        "pre_score": round(pre_score, 4),
        "pre_start": round(pre_base, 4),
        "pre_delta": pre_delta,
        **({"pre_blocks": pre_blocks} if pre_blocks > 0 else {}),
        "pre_block_scale": round(pre_block_scale, 4),
        "pre_horizons": pre_h_deltas,
        "walk_forward_horizons": wf_h_deltas,
        "walk_forward_delta": wf_delta,
        "walk_forward_score": wf_score,
        **({"se_pre_paired": round(se_pre, 6)} if se_pre is not None else {}),
        **({"se_wf_paired": round(se_wf, 6)} if se_wf is not None else {}),
        **horizon_meta,
        "passed": passed_all,
        "reason": wf_reason,
        "failed_gates": list(failed_gates),
        **(
            {
                "error_elimination_tiebreak": True,
                "start_errors": int(start_errors or 0),
                "candidate_errors": int(candidate_errors or 0),
                **(
                    {"candidate_violation_rate": round(float(candidate_violation_rate), 6)}
                    if isinstance(candidate_violation_rate, (int, float))
                    and math.isfinite(float(candidate_violation_rate))
                    else {}
                ),
                **(
                    {"start_violation_rate": round(float(start_violation_rate), 6)}
                    if isinstance(start_violation_rate, (int, float))
                    and math.isfinite(float(start_violation_rate))
                    else {}
                ),
            }
            if wf_err_tiebreak
            else {}
        ),
        **({"warnings": list(selection_warnings)} if selection_warnings else {}),
        **({"pre_noise_tolerated": True} if (passed_all and pre_noise_tolerated) else {}),
        **(
            {"naive_start_pre_relaxed": True}
            if (passed_all and naive_start_pre_relaxed and pre_noise_tolerated)
            else {}
        ),
        **(
            {
                "naive_start_composite_relaxed": True,
                "composite_score": naive_start_composite_score,
            }
            if (passed_all and naive_start_composite_relaxed)
            else {}
        ),
        **(
            {
                "probe_fix_unblocked": True,
                **({"probe_gain": round(float(probe_gain), 4)} if probe_gain is not None else {}),
                **(
                    {
                        "active_control_probe_fix": True,
                        "active_control_probe_gain": round(float(ac_probe_gain), 4),
                    }
                    if (active_control_probe_fix and ac_probe_gain is not None)
                    else {}
                ),
                **(
                    {"probe_repair_skill_tolerated": True}
                    if (strong_start_probe_repair and (wf_delta <= SCORE_TOLERANCE or probe_repair_pre_relaxed))
                    else {}
                ),
            }
            if (
                passed_all
                and (
                    probe_fix_unblocked
                    or uq_probe_fix_bypass
                    or probe_repair_pre_relaxed
                )
                and (probe_gain is not None or ac_probe_gain is not None)
            )
            else {}
        ),
    }
    return _finalize(enriched)


def _skip_submission_file(name: str) -> bool:
    return name.startswith((".", "_ecogym")) or name.endswith(".pyc") or name == "stderr.log"


def snapshot(source: Path, target: Path, *, harness_modules_dir: Path | None = None) -> str:
    """Copy a submission directory without following links; return its content digest.

    When ``harness_modules_dir`` contains runtime-callable (``predictor``/``shared``) Mode A modules,
    cleanly materializes a fresh host-owned ``harness_modules/`` package into ``target`` before
    hashing so snapshots stay tamper-proof and survive inner-agent clean rewrites.
    """

    if source.is_symlink() or not source.is_dir():
        raise ToolError(f"{source.name} must be a directory")
    if not (source / "predictor.py").is_file():
        raise ToolError("submission/predictor.py is missing")
    has_runtime_mods = False
    if (
        harness_modules_dir is not None
        and not harness_modules_dir.is_symlink()
        and harness_modules_dir.is_dir()
    ):
        valid_mods, _mod_errs = load_modules_isolated_from_dir(harness_modules_dir)
        has_runtime_mods = any(m.is_predictor_callable for m in valid_mods)
    try:
        if not has_runtime_mods:
            return copy_regular_tree(
                source,
                target,
                max_files=MAX_FILES,
                max_bytes=MAX_BYTES,
                skip_dirs=SKIP,
                skip_file=_skip_submission_file,
                hash_header=b"ecogym.submission/1\n",
            )
        copy_regular_tree(
            source,
            target,
            max_files=MAX_FILES,
            max_bytes=MAX_BYTES,
            skip_dirs=SKIP,
            skip_file=_skip_submission_file,
            hash_header=None,
        )
        assert harness_modules_dir is not None
        materialize_modules_from_dir_isolated(harness_modules_dir, target / RUNTIME_MODULES_PACKAGE)
        return hash_regular_tree(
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
    for extra_key in (
        "python_seconds",
        "model_tool_seconds",
        "model_cache_hits",
        "model_cache_misses",
        "model_tool_error_count",
        "model_tool_errors",
        "last_model_tool_error",
        "model_tool_device_used",
        "model_tool_devices_used",
        "median_ms_per_origin",
        "stage_steps",
        "target_count",
        "tabular_calls",
        "tsfm_first_step_calls",
        "tsfm_subsequent_calls",
        "tsfm_first_step_uncached",
        "tsfm_dropoff",
        "quadratic_probe",
        "future_sensitivity",
    ):
        if extra_key in report:
            out[extra_key] = report[extra_key]
    return out


def submission_digest_of(source: Path, *, harness_modules_dir: Path | None = None) -> str | None:
    """Compute the exact ``ecogym.submission/1`` content digest of ``source`` without leaving artifacts."""

    if source.is_symlink() or not source.is_dir() or not (source / "predictor.py").is_file():
        return None
    has_runtime_mods = False
    if (
        harness_modules_dir is not None
        and not harness_modules_dir.is_symlink()
        and harness_modules_dir.is_dir()
    ):
        valid_mods, _mod_errs = load_modules_isolated_from_dir(harness_modules_dir)
        has_runtime_mods = any(m.is_predictor_callable for m in valid_mods)
    if has_runtime_mods:
        try:
            with tempfile.TemporaryDirectory(prefix="ecogym-subdig-", dir=scratch_root()) as tmp:
                return snapshot(source, Path(tmp) / "program", harness_modules_dir=harness_modules_dir)
        except (ToolError, CopyError, OSError):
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

    @staticmethod
    def _snapshot_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "report": entry["report"],
            "evaluation": entry["evaluation"],
            "local": copy.deepcopy(entry["local"]),
        }
        if "pre_evaluation" in entry:
            snap["pre_evaluation"] = entry["pre_evaluation"]
        if "probes" in entry:
            snap["probes"] = copy.deepcopy(entry["probes"])
        return snap

    def get_or_judge(
        self,
        bench: Bench,
        program_digest: str,
        limits: Limits,
        compute: Callable[[], tuple[dict[str, Any], Evaluation]],
        *,
        probes_getter: Callable[[], Mapping[str, Any] | None] | None = None,
        **key_opts: Any,
    ) -> tuple[dict[str, Any], Evaluation, dict[str, Any]]:
        key = self._resolve_key(bench, program_digest, limits, **key_opts)
        with self._lock_for(key):
            with self._guard:
                cached = self._entries.get(key)
                if cached is not None:
                    self.hits += 1
                    snap = self._snapshot_entry(cached)
                    return snap["report"], snap["evaluation"], snap
            report, evaluation = compute()
            entry: dict[str, Any] = {"report": report, "evaluation": evaluation, "local": _summary(report)}
            if probes_getter is not None:
                probes = probes_getter()
                if isinstance(probes, Mapping) and not _is_transient_local_probe(probes):
                    entry["probes"] = copy.deepcopy(dict(probes))
            with self._guard:
                self.misses += 1
                if _healthy(report):
                    self._entries[key] = entry
                snap = self._snapshot_entry(entry)
            return snap["report"], snap["evaluation"], snap

    def peek_local(
        self, bench: Bench, program_digest: str, limits: Limits, **key_opts: Any
    ) -> dict[str, Any] | None:
        key = self._resolve_key(bench, program_digest, limits, **key_opts)
        with self._guard:
            cached = self._entries.get(key)
            return self._snapshot_entry(cached) if cached is not None else None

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

    def get_probes(
        self, bench: Bench, program_digest: str, limits: Limits, **key_opts: Any
    ) -> dict[str, Any] | None:
        key = self._resolve_key(bench, program_digest, limits, **key_opts)
        with self._guard:
            cached = self._entries.get(key)
            if cached is not None and "probes" in cached:
                return copy.deepcopy(cached["probes"])
        return None

    def set_probes_if_absent(
        self,
        bench: Bench,
        program_digest: str,
        limits: Limits,
        probes: Mapping[str, Any] | None,
        **key_opts: Any,
    ) -> dict[str, Any] | None:
        if not isinstance(probes, Mapping) or _is_transient_local_probe(probes):
            return None
        key = self._resolve_key(bench, program_digest, limits, **key_opts)
        with self._guard:
            cached = self._entries.get(key)
            if cached is not None:
                if "probes" not in cached:
                    cached["probes"] = copy.deepcopy(dict(probes))
                return copy.deepcopy(cached["probes"])
        return copy.deepcopy(dict(probes))


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _is_unexecuted_inline_probe_stub_batch(
    inline_runs: Sequence[Run],
    report: Mapping[str, Any],
) -> bool:
    """True when ``inline_runs`` are unexecuted ``judge.py`` fallback stubs copying main-stage timings."""

    if not inline_runs:
        return False
    raw_rep_mt = report.get("model_tool_seconds")
    raw_rep_sec = report.get("seconds")
    if (
        not isinstance(raw_rep_mt, (int, float))
        or isinstance(raw_rep_mt, bool)
        or not math.isfinite(float(raw_rep_mt))
        or float(raw_rep_mt) <= 0.0
        or not isinstance(raw_rep_sec, (int, float))
        or isinstance(raw_rep_sec, bool)
        or not math.isfinite(float(raw_rep_sec))
    ):
        return False
    rep_mt = round(float(raw_rep_mt), 3)
    rep_sec = round(float(raw_rep_sec), 3)
    for r in inline_runs:
        if getattr(r, "status", None) == "ok":
            return False
        pred = getattr(r, "predicted", None)
        if pred is not None and getattr(pred, "size", 0) > 0 and not bool(np.all(np.isnan(pred))):
            return False
        r_mt = getattr(r, "model_tool_seconds", None)
        r_sec = getattr(r, "seconds", None)
        if (
            not isinstance(r_mt, (int, float))
            or isinstance(r_mt, bool)
            or not math.isfinite(float(r_mt))
            or not isinstance(r_sec, (int, float))
            or isinstance(r_sec, bool)
            or not math.isfinite(float(r_sec))
        ):
            return False
        if round(float(r_mt), 3) != rep_mt or round(float(r_sec), 3) != rep_sec:
            return False
    return True


def _filter_optional_kwargs(fn: Any, optional: Mapping[str, Any]) -> dict[str, Any]:
    """Forward only keyword arguments accepted by ``fn`` (cleanly tolerates pre-merge/mock signatures)."""

    target = fn
    side_effect = getattr(fn, "side_effect", None)
    if callable(side_effect) and getattr(fn, "_mock_new_name", None) is not None:
        target = side_effect
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(optional)
    return {k: v for k, v in optional.items() if k in params}


def starting_program(bench: Bench, root: Path, runtime: Runtime, limits: Limits, *,
                     programs: Path | None = None, cache: StartCache | None = None,
                     model_context: Any | None = None,
                     harness_modules_dir: Path | None = None) -> dict[str, Any] | None:
    """Snapshot and judge ``submission/`` as the episode begins (``submissions/start``); None without a program."""

    program = (programs or root) / "submissions" / "start" / "program"
    program.mkdir(parents=True)
    eff_mods = harness_modules_dir
    if eff_mods is None:
        cand_mods = root / "harness" / "modules"
        if not cand_mods.is_symlink() and cand_mods.is_dir():
            eff_mods = cand_mods
    try:
        digest = snapshot(root / "work" / "submission", program, harness_modules_dir=eff_mods)
    except ToolError:
        return None
    active_ctx = _active_model_context(model_context)
    judge_extra: dict[str, Any] = {"model_context": active_ctx} if active_ctx is not None else {}
    planned_scenarios = (
        plan_local_probe_scenarios(bench, LOCAL_STAGE, sample_size=LOCAL_PROBE_SAMPLE_SIZE)
        if (
            getattr(bench.task, "probes", None)
            and runtime is not None
            and _accepts_kwarg(judge_program, "probe_scenarios")
        )
        else []
    )
    inline_probes_box: list[dict[str, Any] | None] = [None]

    def _compute() -> tuple[dict[str, Any], Evaluation]:
        call_extra = {**judge_extra, **({"probe_scenarios": planned_scenarios} if planned_scenarios else {})}
        raw = judge_program(bench, program, LOCAL_STAGE, runtime, limits=limits, **call_extra)
        if len(raw) == 3:
            rep, ev, inline_runs = raw
            if _healthy(rep):
                try:
                    inline_probes_box[0] = run_local_counterfactual_probes(
                        bench,
                        program,
                        runtime,
                        limits=limits,
                        model_context=active_ctx,
                        base_evaluation=ev,
                        sample_size=LOCAL_PROBE_SAMPLE_SIZE,
                        precomputed_runs=inline_runs,
                    )
                except Cancelled:
                    raise
                except Exception:
                    inline_probes_box[0] = None
            return rep, ev
        rep, ev = raw
        return rep, ev

    if cache is not None:
        cache_extra = {"model_context": active_ctx} if active_ctx is not None else {}
        report, evaluation, entry = cache.get_or_judge(
            bench,
            digest,
            limits,
            _compute,
            probes_getter=lambda: inline_probes_box[0],
            **cache_extra,
        )
        local = entry["local"]
        extra: dict[str, Any] = {}
        if "pre_evaluation" in entry:
            extra["pre_evaluation"] = entry["pre_evaluation"]
        if "probes" in entry:
            extra["probes"] = entry["probes"]
        elif inline_probes_box[0] is not None and not _is_transient_local_probe(inline_probes_box[0]):
            stored_probes = cache.set_probes_if_absent(bench, digest, limits, inline_probes_box[0], **cache_extra)
            if stored_probes is not None:
                extra["probes"] = stored_probes
    else:
        report, evaluation = _compute()
        local = _summary(report)
        extra = (
            {"probes": copy.deepcopy(inline_probes_box[0])}
            if (inline_probes_box[0] is not None and not _is_transient_local_probe(inline_probes_box[0]))
            else {}
        )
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
    "_real_stdout = sys.stdout\n"
    "payload = json.load(sys.stdin)\n"
    "sys.stdout = sys.stderr\n"
    "try:\n"
    "    spec = importlib.util.spec_from_file_location('audit_submission', sys.argv[1])\n"
    "    mod = importlib.util.module_from_spec(spec)\n"
    "    sys.modules['audit_submission'] = mod\n"
    "    spec.loader.exec_module(mod)\n"
    "    fn = getattr(mod, 'audit', None)\n"
    "    if not callable(fn):\n"
    "        raise RuntimeError(\n"
    "            'hooks/audit_submission.py must define audit(summary, selection, files) -> list[str]'\n"
    "        )\n"
    "    out = fn(payload['summary'], payload['selection'], payload['files'])\n"
    "finally:\n"
    "    sys.stdout = _real_stdout\n"
    "if out is None:\n"
    "    out = []\n"
    "if not isinstance(out, (list, tuple)):\n"
    "    raise TypeError('audit(summary, selection, files) must return a list of warning strings')\n"
    "_real_stdout.write(json.dumps([str(x)[:300] for x in out[:8] if str(x).strip()], ensure_ascii=False) + '\\n')\n"
    "_real_stdout.flush()\n"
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
_HARDCODED_THRESHOLD_EXEMPT = (
    "不再", "不是", "并非", "反模式", "误称", "旧规则", "过时",
    "不要硬编码", "切勿硬编码", "勿硬编码", "避免硬编码", "不必强求", "无需强求", "不要强求",
    "no longer", "obsolete", "deprecated", "outdated",
    "do not hardcode", "don't hardcode", "avoid hardcoding", "anti-pattern",
)
_LOSS_CAP_CONTEXT = (
    "退化", "回撤", "单窗", "子窗口", "时距", "探针",
    "loss_cap", "loss cap", "regression", "horizon", "probe", "window_loss",
)
_SUBMIT_GATE_ACTION_RE = re.compile(
    r"(?:(?:不要|切勿|勿|禁止|拒绝|不可|不予|无需|跳过|放弃|别|不建议).{0,20}(?:提交|`?submit`?|替换))"
    r"|(?:(?:才|方可|方能|才能|再|才调用|才可|仅在|只在).{0,16}(?:提交|`?submit`?|替换))"
    r"|(?:(?:仅|只|只有|必须|须|需要|需).{0,28}(?:提交|`?submit`?|替换))"
    r"|(?:(?:提交|替换|`?submit`?).{0,16}(?:门槛|阈值|要求|条件|标准|下限))"
    r"|(?:(?:do\s+not|don['’]t|never|avoid|skip|refuse\s+to|refrain\s+from)\b.{0,32}\bsubmit(?:ting)?\b)"
    r"|(?:(?:only|must|require[sd]?|before|prior\s+to)\b.{0,32}\bsubmit(?:ting)?\b)"
    r"|(?:\bsubmit(?:ting)?\b.{0,28}(?:only\s+(?:if|when)|unless|require[sd]?|threshold|margin|gate))",
    re.IGNORECASE,
)
_GAIN_THRESHOLD_NUM_RE = re.compile(
    r"(?:"
    r"(?:(?:双折|两折|前滚|本地|总分|平均|净|相对(?:起始|基线)?|"
    r"walk[-_ ]?forward|local|mean|avg|average|net|overall|"
    r"replace(?:ment)?|submi(?:t|ssion))\s*){0,3}"
    r"(?:增益|提升|余量|门槛|阈值|差值|净增|高出?|gain|delta|margin|improvement|lift|threshold)"
    r"\s*(?:(?:不[足到及满]|未达(?:到)?|小于|低于|大于|高于|达到|超过|至少|须达(?:到)?|需达(?:到)?|为|"
    r"is|of|at\s+least|above|over|below|under|less\s+than|greater\s+than|"
    r">=|<=|≥|≤|>|<|=|:|：)\s*){1,2}"
    r"\+?(?P<val1>0?\.\d+)"
    r"|"
    r"(?:不[足到及满]|未达(?:到)?|小于|低于|大于|高于|达到|超过|至少|"
    r"at\s+least|above|over|below|under|less\s+than|greater\s+than|>=|<=|≥|≤|>|<)\s*"
    r"\+?(?P<val2>0?\.\d+)\s*(?:的\s*)?"
    r"(?:(?:双折|两折|前滚|本地|平均|净|walk[-_ ]?forward|local|mean|avg|average|net)\s*){0,2}"
    r"(?:增益|提升|余量|门槛|阈值|差值|净增|gain|delta|margin|improvement|lift)"
    r")",
    re.IGNORECASE,
)
_WALK_FORWARD_HINTS = ("前滚", "双折", "walk_forward", "有效替换门槛", "自适应门槛", "剩余空间")


def _find_hardcoded_submit_gain_threshold(line: str) -> float | None:
    """Return a hardcoded numeric submission-gain threshold stricter than ``WALK_FORWARD_MEAN_MARGIN``, if any."""

    low = line.lower()
    if any(ex in low for ex in _HARDCODED_THRESHOLD_EXEMPT):
        return None
    if any(ctx in low for ctx in _LOSS_CAP_CONTEXT):
        return None
    if not _SUBMIT_GATE_ACTION_RE.search(line):
        return None
    for match in _GAIN_THRESHOLD_NUM_RE.finditer(line):
        raw = match.group("val1") or match.group("val2")
        if not raw:
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        if WALK_FORWARD_MEAN_MARGIN + 1e-9 < val < 0.5:
            return val
    return None
_NEGATED_HINT = (
    "不再", "不是", "并非", "切勿", "不要", "禁止", "避免", "慎用", "切忌", "反模式", "误称", "旧规则", "过时",
)
_NO_START_GUARD = (
    "无起始模板", "没有起始程序", "没有有效起始", "起始程序缺失", "起始程序无效", "无有效起始", "without a starting",
)


def _tree_uses_cross_target(tree: ast.AST, *, skip_funcs: Sequence[str] = ()) -> bool:
    """Deprecated pre-merge no-op shim; superseded by runtime black-box checks."""

    del tree, skip_funcs
    return False


def template_structure_warnings(template_dir: Path, *, target_count: int = 0) -> list[str]:
    """Deprecated static AST shim; superseded by black-box runtime scaling/telemetry checks in ``judge.py``."""

    del template_dir, target_count
    return []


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
        elif local_selection == WALK_FORWARD_SELECTION:
            hardcoded_thr = next(
                (thr for line in lines if (thr := _find_hardcoded_submit_gain_threshold(line)) is not None),
                None,
            )
            if hardcoded_thr is not None:
                warnings.append(
                    f"{rel} 硬编码了严于 `{local_selection}` 自适应门槛的提交增益阈值（+{hardcoded_thr:g} > "
                    f"+{WALK_FORWARD_MEAN_MARGIN:g}）：请改为以宿主返回的 `local_selection.passed` 为准，"
                    "避免过滤掉已通过自适应门槛的有效改进。"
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


def find_tsfm_latency_kill_switch_fn(
    source: str,
    rel: str = "predictor.py",
    *,
    extra_tsfm_names: Sequence[str] = (),
) -> str | None:
    """Deprecated static AST shim; superseded by runtime TSFM drop-off telemetry in ``judge.py``."""

    del source, rel, extra_tsfm_names
    return None


def find_tsfm_latency_kill_switch_in_files(sources: Mapping[str, str]) -> list[tuple[str, str]]:
    """Deprecated static AST shim; superseded by runtime TSFM drop-off telemetry in ``judge.py``."""

    del sources
    return []


def detect_tsfm_latency_kill_switch(
    source: str,
    rel: str = "predictor.py",
    *,
    extra_tsfm_names: Sequence[str] = (),
) -> str | None:
    """Deprecated static AST shim; superseded by runtime TSFM drop-off telemetry in ``judge.py``."""

    del source, rel, extra_tsfm_names
    return None


def find_unbatched_tabular_predict_in_files(sources: Mapping[str, str]) -> list[tuple[str, str]]:
    """Deprecated static AST shim; superseded by runtime tabular_calls telemetry in ``judge.py``."""

    del sources
    return []


def _resolve_warning_task_id(summary: Mapping[str, Any], task_id: str | None = None) -> str:
    raw = task_id if task_id is not None else (summary.get("task_id") or summary.get("task") or "")
    return str(raw).strip()


def _extract_unbatched_tabular(summary: Mapping[str, Any]) -> tuple[float, int, int, int] | None:
    tab_calls = summary.get("tabular_calls")
    stage_steps = summary.get("stage_steps")
    target_count = summary.get("target_count")
    if not (isinstance(target_count, int) and target_count > 0):
        cells = summary.get("cells")
        if isinstance(cells, Mapping) and cells:
            target_count = len({str(k).rpartition("@")[0] for k in cells if "@" in str(k)})
    if (
        isinstance(tab_calls, int)
        and isinstance(stage_steps, int)
        and isinstance(target_count, int)
        and tab_calls > 0
        and stage_steps > 0
        and target_count > 0
        and (float(tab_calls) / float(stage_steps)) > float(target_count)
    ):
        return float(tab_calls) / float(stage_steps), tab_calls, stage_steps, target_count
    return None


def runtime_blackbox_warnings(summary: Mapping[str, Any], *, task_id: str | None = None) -> list[str]:
    """Obfuscation-invariant runtime black-box diagnostics derived purely from judge execution telemetry."""

    warnings: list[str] = []
    eff_task = _resolve_warning_task_id(summary, task_id)
    task_prefix = f"任务 `{eff_task}`，" if eff_task else ""
    # 1) 2-point synthetic length probe (64 vs 512 rows, 3 steps each, ratio >= 4.0 => real O(T^2))
    qp = summary.get("quadratic_probe")
    if isinstance(qp, Mapping) and qp.get("is_quadratic"):
        ms_s = qp.get("ms_short")
        ms_l = qp.get("ms_long")
        ratio = qp.get("ratio")
        if all(isinstance(v, (int, float)) for v in (ms_s, ms_l, ratio)):
            timing = (
                f"（{task_prefix}64 行中位 {float(ms_s):.2f}ms → 512 行中位 {float(ms_l):.2f}ms，"
                f"倍率 {float(ratio):.2f}× ≥ 4.0×）"
            )
        elif eff_task:
            timing = f"（任务 `{eff_task}`）"
        else:
            timing = ""
        warnings.append(
            f"性能瓶颈告警（实测 O(T²) 推理复杂度）{timing}：单步预报耗时随历史长度近似线性增长，"
            "在长隐藏期会显著拖慢或超时；请将单步推理改为仅截取最大滞后所需尾部窗口或 O(1) 增量状态更新。"
        )
    # 2) Unbatched tabular inference via runtime telemetry: tabular_calls / origins > len(targets)
    tab_info = _extract_unbatched_tabular(summary)
    if tab_info is not None:
        per_origin, tab_calls, stage_steps, target_count = tab_info
        warnings.append(
            f"性能告警（表格推理未批量化）：{task_prefix}运行期实测每预测起点平均调用表格推理 {per_origin:.1f} 次"
            f"（总计 {tab_calls} 次 / {stage_steps} 步 > 目标数 {target_count}）；"
            "请将同句柄特征合并成批量矩阵后调用 `predict_tabular`，多句柄优先用 `predict_tabular_batch` 合并往返。"
        )
    # 3) Runtime TSFM drop-off detection (step-0 uncached warmup calls > 0 then 0 calls on subsequent steps)
    if summary.get("tsfm_dropoff") is True:
        first_calls = int(summary.get("tsfm_first_step_calls") or 0)
        warnings.append(
            f"高危告警（运行期 TSFM 预热后中断）：{task_prefix}第 1 步未缓存预热调用了 "
            f"{first_calls} 次 `forecast_tsfm`，"
            "但后续全部起点调用次数骤降为 0；请移除包含第 1 步预热耗时在内的延迟熔断开关，仅保留异常回退。"
        )
    # 4) Joint all-future-column perturbation check (max|Δy| == 0 on tasks with known_future_columns)
    fs = summary.get("future_sensitivity")
    if isinstance(fs, Mapping) and fs.get("checked") and fs.get("future_ignored"):
        warnings.append(
            f"已知未来特征未使用告警：{task_prefix}对全部 `known_future_columns` 联合施加扰动后，"
            "所有目标与时距的预测变化 max|Δy| = 0；请确认 `fit`/`forecast` 已正确接收并使用 `future` 参数。"
        )
    # 5) Silent/caught ecogym_models RPC failures during judging (model_tool_error_count > 0)
    raw_rpc_err_cnt = summary.get("model_tool_error_count")
    rpc_err_cnt = (
        int(raw_rpc_err_cnt)
        if isinstance(raw_rpc_err_cnt, (int, float))
        and not isinstance(raw_rpc_err_cnt, bool)
        and math.isfinite(float(raw_rpc_err_cnt))
        else 0
    )
    if rpc_err_cnt > 0:
        dedup_errs: list[str] = []
        raw_errs = summary.get("model_tool_errors")
        if isinstance(raw_errs, (list, tuple)):
            for item in raw_errs:
                text = " ".join(str(item).split()).strip()
                if text and text not in dedup_errs:
                    dedup_errs.append(text[:160])
        last_err = summary.get("last_model_tool_error")
        if not dedup_errs and isinstance(last_err, str) and last_err.strip():
            dedup_errs.append(" ".join(last_err.split()).strip()[:160])
        detail = f"（示例：{'；'.join(dedup_errs[:2])}）" if dedup_errs else ""
        warnings.append(
            f"高危告警（运行期 `ecogym_models` RPC 失败）：{task_prefix}裁判期间共发生 {rpc_err_cnt} 次 "
            f"`ecogym_models` 调用失败{detail}；程序可能已静默回退到弱基线，请排查入参格式、制品路径或句柄调用错误。"
        )
    return warnings


def aggregate_runtime_blackbox_warnings(
    reports: Mapping[str, Mapping[str, Any]],
    *,
    include_future_sensitivity: bool = True,
) -> list[str]:
    """Deduplicate and task-label runtime black-box warnings across a multi-task report mapping."""

    quad_hits: list[tuple[str, float | None, float | None, float | None]] = []
    tab_hits: list[tuple[str, float, int, int, int]] = []
    tsfm_hits: list[tuple[str, int]] = []
    future_hits: list[str] = []
    rpc_err_hits: list[tuple[str, int, list[str]]] = []

    for raw_tid, rep in reports.items():
        if not isinstance(rep, Mapping):
            continue
        tid = _resolve_warning_task_id(rep, str(raw_tid))
        qp = rep.get("quadratic_probe")
        if isinstance(qp, Mapping) and qp.get("is_quadratic"):
            ms_s = qp.get("ms_short")
            ms_l = qp.get("ms_long")
            ratio = qp.get("ratio")
            quad_hits.append((
                tid,
                float(ms_s) if isinstance(ms_s, (int, float)) else None,
                float(ms_l) if isinstance(ms_l, (int, float)) else None,
                float(ratio) if isinstance(ratio, (int, float)) else None,
            ))
        tab_info = _extract_unbatched_tabular(rep)
        if tab_info is not None:
            per_origin, tab_calls, stage_steps, target_count = tab_info
            tab_hits.append((tid, per_origin, tab_calls, stage_steps, target_count))
        if rep.get("tsfm_dropoff") is True:
            tsfm_hits.append((tid, int(rep.get("tsfm_first_step_calls") or 0)))
        if include_future_sensitivity:
            fs = rep.get("future_sensitivity")
            if isinstance(fs, Mapping) and fs.get("checked") and fs.get("future_ignored"):
                future_hits.append(tid)
        raw_cnt = rep.get("model_tool_error_count")
        cnt = (
            int(raw_cnt)
            if isinstance(raw_cnt, (int, float))
            and not isinstance(raw_cnt, bool)
            and math.isfinite(float(raw_cnt))
            else 0
        )
        if cnt > 0:
            errs: list[str] = []
            raw_errs = rep.get("model_tool_errors")
            if isinstance(raw_errs, (list, tuple)):
                for item in raw_errs:
                    txt = " ".join(str(item).split()).strip()
                    if txt and txt not in errs:
                        errs.append(txt[:160])
            last_e = rep.get("last_model_tool_error")
            if not errs and isinstance(last_e, str) and last_e.strip():
                errs.append(" ".join(last_e.split()).strip()[:160])
            rpc_err_hits.append((tid, cnt, errs))

    warnings: list[str] = []
    if len(quad_hits) == 1:
        tid, ms_s, ms_l, ratio = quad_hits[0]
        warnings.extend(
            runtime_blackbox_warnings(
                {
                    "quadratic_probe": {
                        "is_quadratic": True,
                        **({"ms_short": ms_s} if ms_s is not None else {}),
                        **({"ms_long": ms_l} if ms_l is not None else {}),
                        **({"ratio": ratio} if ratio is not None else {}),
                    }
                },
                task_id=tid or None,
            )
        )
    elif len(quad_hits) > 1:
        ordered = sorted(
            quad_hits,
            key=lambda item: (
                -(item[3] if item[3] is not None else -1.0),
                -(item[2] if item[2] is not None else -1.0),
                item[0],
            ),
        )
        per_task_parts: list[str] = []
        for tid, _ms_s, _ms_l, ratio in ordered[:8]:
            label = f"`{tid}`" if tid else "未命名任务"
            per_task_parts.append(f"{label} {ratio:.2f}×" if ratio is not None else label)
        if len(ordered) > 8:
            per_task_parts.append(f"等共 {len(ordered)} 个任务")
        w_tid, w_ms_s, w_ms_l, w_ratio = ordered[0]
        worst_txt = (
            f"；最严重 `{w_tid}` 64 行中位 {w_ms_s:.2f}ms → 512 行中位 {w_ms_l:.2f}ms（{w_ratio:.2f}×）"
            if (w_ms_s is not None and w_ms_l is not None and w_ratio is not None)
            else ""
        )
        warnings.append(
            f"性能瓶颈告警（实测 O(T²) 推理复杂度，影响 {len(ordered)} 个任务："
            f"{'、'.join(per_task_parts)}{worst_txt}）：单步预报耗时随历史长度近似线性增长，"
            "在长隐藏期会显著拖慢或超时；请将单步推理改为仅截取最大滞后所需尾部窗口或 O(1) 增量状态更新。"
        )

    if len(tab_hits) == 1:
        tid, _per_origin, tab_calls, stage_steps, target_count = tab_hits[0]
        warnings.extend(
            runtime_blackbox_warnings(
                {"tabular_calls": tab_calls, "stage_steps": stage_steps, "target_count": target_count},
                task_id=tid or None,
            )
        )
    elif len(tab_hits) > 1:
        ordered_tab = sorted(tab_hits, key=lambda item: (-item[1], item[0]))
        parts = [f"`{tid}` {po:.1f}次/步" for tid, po, *_ in ordered_tab[:8]]
        if len(ordered_tab) > 8:
            parts.append(f"等共 {len(ordered_tab)} 个任务")
        warnings.append(
            f"性能告警（表格推理未批量化，影响 {len(ordered_tab)} 个任务：{'、'.join(parts)}）："
            "请将同句柄特征合并成批量矩阵后调用 `predict_tabular`，多句柄优先用 `predict_tabular_batch` 合并往返。"
        )

    if len(tsfm_hits) == 1:
        tid, first_calls = tsfm_hits[0]
        warnings.extend(
            runtime_blackbox_warnings(
                {"tsfm_dropoff": True, "tsfm_first_step_calls": first_calls},
                task_id=tid or None,
            )
        )
    elif len(tsfm_hits) > 1:
        ordered_tsfm = sorted(tsfm_hits, key=lambda item: (-item[1], item[0]))
        parts = [f"`{tid}`({fc}次)" for tid, fc in ordered_tsfm[:8]]
        if len(ordered_tsfm) > 8:
            parts.append(f"等共 {len(ordered_tsfm)} 个任务")
        warnings.append(
            f"高危告警（运行期 TSFM 预热后中断，影响 {len(ordered_tsfm)} 个任务：{'、'.join(parts)}）："
            "第 1 步未缓存预热调用了 `forecast_tsfm`，但后续全部起点调用次数骤降为 0；"
            "请移除包含第 1 步预热耗时在内的延迟熔断开关，仅保留异常回退。"
        )

    if len(future_hits) == 1:
        warnings.extend(
            runtime_blackbox_warnings(
                {"future_sensitivity": {"checked": True, "future_ignored": True}},
                task_id=future_hits[0] or None,
            )
        )
    elif len(future_hits) > 1:
        parts = [f"`{tid}`" for tid in sorted(future_hits)[:8]]
        if len(future_hits) > 8:
            parts.append(f"等共 {len(future_hits)} 个任务")
        warnings.append(
            f"已知未来特征未使用告警（影响 {len(future_hits)} 个任务：{'、'.join(parts)}）："
            "对全部 `known_future_columns` 联合施加扰动后，所有目标与时距的预测变化 max|Δy| = 0；"
            "请确认 `fit`/`forecast` 已正确接收并使用 `future` 参数。"
        )

    if len(rpc_err_hits) == 1:
        tid, cnt, errs = rpc_err_hits[0]
        warnings.extend(
            runtime_blackbox_warnings(
                {
                    "model_tool_error_count": cnt,
                    **({"model_tool_errors": errs} if errs else {}),
                },
                task_id=tid or None,
            )
        )
    elif len(rpc_err_hits) > 1:
        ordered_rpc = sorted(rpc_err_hits, key=lambda item: (-item[1], item[0]))
        total_cnt = sum(item[1] for item in ordered_rpc)
        parts = [f"`{tid}`({cnt}次)" for tid, cnt, _ in ordered_rpc[:8]]
        if len(ordered_rpc) > 8:
            parts.append(f"等共 {len(ordered_rpc)} 个任务")
        dedup_samples: list[str] = []
        for _tid, _cnt, errs in ordered_rpc:
            for e in errs:
                if e not in dedup_samples:
                    dedup_samples.append(e)
                    if len(dedup_samples) >= 2:
                        break
            if len(dedup_samples) >= 2:
                break
        detail = f"（示例：{'；'.join(dedup_samples)}）" if dedup_samples else ""
        warnings.append(
            f"高危告警（运行期 `ecogym_models` RPC 失败，影响 {len(ordered_rpc)} 个任务、累计 {total_cnt} 次："
            f"{'、'.join(parts)}{detail}）：程序可能已静默回退到弱基线，请排查入参格式、制品路径或句柄调用错误。"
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
    task_id: str | None = None,
) -> list[str]:
    """Deterministic local-check warnings surfaced directly to the inner agent on evaluate_local/submit."""

    warnings: list[str] = list(runtime_blackbox_warnings(summary, task_id=task_id))
    del program, files
    if selection.get("local_stage_empty"):
        warnings.append(
            "local_stage_empty: 本地检验期无有效起报点（stage_origins=0），"
            "本次提交已通过语法/运行/有限性校验并放行，评分将以隐藏期为准。"
        )
    if start_digest and digest and digest == start_digest:
        warnings.append(
            "当前 submission/ 与起始模板内容完全相同，未产生有效代码改动"
            "（起始模板完整逐格基准已预置在 data/start_eval.json 与 data/profile.md 中，无需空跑 evaluate_local）。"
        )
    if summary.get("status") == "ok":
        raw_cells = summary.get("cells") or {}
        if isinstance(raw_cells, Mapping):
            cells = raw_cells
        elif isinstance(raw_cells, Sequence):
            cells = {
                str(item.get("cell") or f"{item.get('target')}@{item.get('horizon')}"): item
                for item in raw_cells
                if isinstance(item, Mapping)
            }
        else:
            cells = {}
        if cells and all(
            abs(float(item.get("skill") or 0.0)) < 1e-4
            for item in cells.values()
            if isinstance(item, Mapping)
        ):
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
        (stage_dir / "tmp").mkdir(exist_ok=True)
        target = stage_dir / "audit_submission.py"
        target.write_bytes(source)
        argv = [str(runtime.python), "-I", "-c", _HOOK_RUNNER, str(target)]
        try:
            cmd = confine_program(stage_dir, runtime, stage_dir / "hook.sb", argv)
        except SandboxUnavailable as error:
            return [], str(error)
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(stage_dir),
            "TMPDIR": str(stage_dir / "tmp"),
            "LANG": "en_US.UTF-8",
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            **thread_limits(1),
        }
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=stage_dir,
                env=env,
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(input=json.dumps(payload, ensure_ascii=False), timeout=timeout)
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=5)
                return [], f"hooks/audit_submission.py timed out after {timeout:g}s"
            finally:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=5)
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        with contextlib.suppress(OSError):
                            pipe.close()
        except OSError as error:
            return [], f"hooks/audit_submission.py failed to launch: {error}"
    if returncode != 0:
        err = (stderr or stdout or f"exit {returncode}").strip()[-400:]
        return [], err
    try:
        parsed = json.loads((stdout or "").strip() or "[]")
    except ValueError as error:
        return [], f"hooks/audit_submission.py returned invalid JSON: {error}"
    if not isinstance(parsed, list):
        return [], "hooks/audit_submission.py output must be a JSON list"
    cleaned = [str(item).strip()[:HOOK_WARNING_CHARS] for item in parsed[:HOOK_MAX_WARNINGS] if str(item).strip()]
    return cleaned, None


class _SubmissionRankKey:
    """Pairwise comparable submission rank key with ``SUBMISSION_TIE_TOL`` probe tie-breaking."""

    __slots__ = ("cand_score", "neg_n", "probe_pass_rate", "wf_score")

    def __init__(self, wf_score: float, cand_score: float, probe_pass_rate: float, neg_n: int) -> None:
        self.wf_score = wf_score if math.isfinite(wf_score) else float("-inf")
        self.cand_score = cand_score if math.isfinite(cand_score) else float("-inf")
        self.probe_pass_rate = probe_pass_rate if math.isfinite(probe_pass_rate) else -1.0
        self.neg_n = int(neg_n)

    def _cmp(self, other: _SubmissionRankKey) -> int:
        wf_diff = self.wf_score - other.wf_score
        if math.isfinite(wf_diff) and abs(wf_diff) > SUBMISSION_TIE_TOL + SCORE_TOLERANCE:
            return 1 if wf_diff > 0.0 else -1
        if not math.isfinite(wf_diff) and self.wf_score != other.wf_score:
            return 1 if self.wf_score > other.wf_score else -1
        cand_diff = self.cand_score - other.cand_score
        if math.isfinite(cand_diff) and abs(cand_diff) > SUBMISSION_TIE_TOL + SCORE_TOLERANCE:
            return 1 if cand_diff > 0.0 else -1
        if not math.isfinite(cand_diff) and self.cand_score != other.cand_score:
            return 1 if self.cand_score > other.cand_score else -1
        lhs = (self.probe_pass_rate, self.wf_score, self.cand_score, self.neg_n)
        rhs = (other.probe_pass_rate, other.wf_score, other.cand_score, other.neg_n)
        return (lhs > rhs) - (lhs < rhs)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _SubmissionRankKey):
            return NotImplemented
        return self._cmp(other) == 0

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, _SubmissionRankKey):
            return NotImplemented
        return self._cmp(other) < 0

    def __le__(self, other: object) -> bool:
        if not isinstance(other, _SubmissionRankKey):
            return NotImplemented
        return self._cmp(other) <= 0

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, _SubmissionRankKey):
            return NotImplemented
        return self._cmp(other) > 0

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, _SubmissionRankKey):
            return NotImplemented
        return self._cmp(other) >= 0

    def __repr__(self) -> str:
        return (
            f"_SubmissionRankKey(wf={self.wf_score!r}, cand={self.cand_score!r}, "
            f"probe={self.probe_pass_rate!r}, neg_n={self.neg_n!r})"
        )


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
                 min_probe_pass_rate: float | None = None,
                 target_probe_bar: float | None = None,
                 max_ref_local: float | None = None,
                 model_context: Any | None = None,
                 harness_modules_dir: Path | None = None,
                 gpu_tool_extension_cb: Callable[[float], None] | None = None,
                 gpu_tool_extension_cap_seconds: float | None = None) -> None:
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
        self.min_probe_pass_rate = (
            float(min_probe_pass_rate)
            if isinstance(min_probe_pass_rate, (int, float))
            and not isinstance(min_probe_pass_rate, bool)
            and math.isfinite(float(min_probe_pass_rate))
            else None
        )
        self.target_probe_bar = (
            float(target_probe_bar)
            if isinstance(target_probe_bar, (int, float))
            and not isinstance(target_probe_bar, bool)
            and math.isfinite(float(target_probe_bar))
            and float(target_probe_bar) > 0.0
            else None
        )
        self._max_ref_local_override: float | None = (
            float(max_ref_local)
            if isinstance(max_ref_local, (int, float))
            and not isinstance(max_ref_local, bool)
            and math.isfinite(float(max_ref_local))
            else None
        )
        self._max_ref_local_cached: tuple[bool, float | None] = (False, None)
        self.model_context = _active_model_context(model_context)
        if harness_modules_dir is not None:
            self._harness_modules_dir: Path | None = (
                harness_modules_dir
                if (not harness_modules_dir.is_symlink() and harness_modules_dir.is_dir())
                else None
            )
        else:
            cand_mods = root / "harness" / "modules"
            self._harness_modules_dir = cand_mods if (not cand_mods.is_symlink() and cand_mods.is_dir()) else None
        self._modules: tuple[ModuleSpec, ...] = ()
        self._module_load_errors: list[str] = []
        if self._harness_modules_dir is not None:
            self._modules, self._module_load_errors = load_modules_isolated_from_dir(self._harness_modules_dir)
        self._last_local_timing: tuple[float, float] | None = None
        self._module_calls: dict[str, int] = {}
        self._module_errors: dict[str, int] = {}
        self.selection_policy = selection_policy
        self._reuse_local = (runtime is not None) if reuse_local is None else reuse_local
        self._local_cache: dict[tuple[str, str], tuple[dict[str, Any], Evaluation]] = {}
        self._local_probe_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._inline_probe_results: dict[tuple[str, int], dict[str, Any]] = {}
        if (self._reuse_local and start and start.get("healthy")
                and "digest" in start and "report" in start and "evaluation" in start):
            self._local_cache[(start["digest"], LOCAL_STAGE)] = (start["report"], start["evaluation"])
            if (
                isinstance(start.get("probes"), Mapping)
                and not _is_transient_local_probe(start.get("probes"))
            ):
                start_probe_dict = copy.deepcopy(dict(start["probes"]))
                start_probe_n = _probe_summary_sample_size(start_probe_dict)
                self._local_probe_cache[(str(start["digest"]), start_probe_n)] = start_probe_dict
        self.submissions: list[dict[str, Any]] = []
        self.evaluations = 0
        self.fresh_evaluations = 0  # non-cached evaluate_local calls (so cached re-checks do not trigger follow-ups)
        # digest -> 1-based query index at first healthy evaluation (so later retries do not retroactively raise
        # the Ladder margin for an already-evaluated passing snapshot)
        self._unique_eval_digests: dict[str, int] = {}
        self._unique_eval_scores: list[tuple[str, float]] = []
        self._unique_eval_deltas: list[tuple[str, float]] = []
        self._passing_evals: list[dict[str, Any]] = []
        self._best_passing_eval: dict[str, Any] | None = None
        self.last_ratchet_upgrade_outcome: str | None = None
        self._model_tool_devices_used: set[str] = set()
        self.model_tool_seconds: float = 0.0
        self.warmup_wait_seconds: float = 0.0
        self._gpu_tool_seconds_total: float = 0.0
        self._gpu_warmup_wait_total: float = 0.0
        self._gpu_tool_extended_seconds: float = 0.0
        self._warmup_wait_extended_seconds: float = 0.0
        self._gpu_tool_extension_cb: Callable[[float], None] | None = gpu_tool_extension_cb
        raw_gpu_ext_cap = (
            float(gpu_tool_extension_cap_seconds)
            if isinstance(gpu_tool_extension_cap_seconds, (int, float))
            and not isinstance(gpu_tool_extension_cap_seconds, bool)
            and math.isfinite(float(gpu_tool_extension_cap_seconds))
            else None
        )
        if self.model_context is None:
            self._gpu_tool_extension_cap: float = 0.0
        elif raw_gpu_ext_cap is not None:
            self._gpu_tool_extension_cap = max(0.0, raw_gpu_ext_cap)
        elif (
            isinstance(self.budget_minutes, (int, float))
            and not isinstance(self.budget_minutes, bool)
            and math.isfinite(float(self.budget_minutes))
            and float(self.budget_minutes) > 0.0
        ):
            self._gpu_tool_extension_cap = min(
                EPISODE_GPU_TOOL_EXTENSION_MAX_SECONDS,
                EPISODE_GPU_TOOL_EXTENSION_BUDGET_SHARE * float(self.budget_minutes) * 60.0,
            )
        elif (
            isinstance(deadline, (int, float))
            and not isinstance(deadline, bool)
            and math.isfinite(float(deadline))
        ):
            inferred_budget = max(0.0, float(deadline) - clock.now())
            self._gpu_tool_extension_cap = (
                min(
                    EPISODE_GPU_TOOL_EXTENSION_MAX_SECONDS,
                    EPISODE_GPU_TOOL_EXTENSION_BUDGET_SHARE * inferred_budget,
                )
                if inferred_budget > 0.0
                else EPISODE_GPU_TOOL_EXTENSION_MAX_SECONDS
            )
        else:
            self._gpu_tool_extension_cap = EPISODE_GPU_TOOL_EXTENSION_MAX_SECONDS
        self.last_se_uq_paired: float | None = None
        self.kept_start: dict[str, Any] | None = None
        self._start_pre_failures = 0
        self._start_pre_unhealthy = False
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
        tools = [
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
            Tool("keep_start",
                 "在充分验证候选方案均未优于当前有效起始模板后，结构化声明保留起始模板并结束本轮调优（不再强制续跑）。",
                 {"type": "object", "required": ["reason"],
                  "properties": {"reason": {"type": "string", "description": "保留起始模板的理由与验证结论"}}},
                 self.keep_start),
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
        if self._modules:
            tools.append(
                Tool(
                    "list_modules",
                    "列出当前 Harness 预置的 Mode A 代码规则与功能模块（含作用域、输入/输出契约与归因说明）。",
                    {"type": "object", "properties": {}},
                    self.list_modules,
                )
            )
            if any(m.is_agent_callable for m in self._modules):
                tools.append(
                    Tool(
                        "run_module",
                        (
                            "在离线沙箱中运行指定的 Mode A 能力模块"
                            "（仅限 agent_tool / shared 作用域），返回结构化 JSON 结果。"
                        ),
                        {
                            "type": "object",
                            "required": ["module_id"],
                            "properties": {
                                "module_id": {"type": "string", "description": "模块 ID（见 list_modules）"},
                                "args": {"type": "object", "description": "传给模块入口的参数字典（可选）"},
                            },
                        },
                        self.run_module,
                    )
                )
        return tools

    def list_modules(self) -> dict[str, Any]:
        """Return metadata for every Mode A capability module mounted on this harness."""

        self._open()
        return {
            "minutes_left": self._minutes_left(),
            "modules": [spec.to_dict() for spec in self._modules],
        }

    def run_module(self, module_id: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute an ``agent_tool`` or ``shared`` capability module inside the offline sandbox."""

        self._open()
        clean_id = str(module_id or "").strip()
        spec = next((item for item in self._modules if item.id == clean_id), None)
        if spec is None:
            avail = [m.id for m in self._modules]
            raise ToolError(f"unknown module {module_id!r}; available modules: {avail}")
        if not spec.is_agent_callable:
            raise ToolError(
                f"module {spec.id!r} has scope {spec.scope!r} and cannot be invoked via run_module"
            )
        if self._harness_modules_dir is None:
            raise ToolError("harness modules directory is unavailable")
        result = run_sandboxed_module(
            self._harness_modules_dir,
            spec,
            self.runtime,
            args=args,
            workspace_data_dir=self.root / "work" / "data",
        )
        with self._lock:
            self._module_calls[spec.id] = self._module_calls.get(spec.id, 0) + 1
            if not result.get("ok"):
                self._module_errors[spec.id] = self._module_errors.get(spec.id, 0) + 1
        return {**result, "minutes_left": self._minutes_left()}

    def module_telemetry(self) -> dict[str, object]:
        """Return module invocation/error telemetry for this episode."""

        with self._lock:
            return {
                "calls": dict(self._module_calls),
                "errors": dict(self._module_errors),
                "available": [spec.id for spec in self._modules],
            }

    def _next(self) -> int:
        with self._lock:
            self._counter += 1
            return self._counter

    @staticmethod
    def _normalize_device_name(raw: Any) -> str:
        txt = str(raw or "").strip().lower()
        if txt.startswith("cuda") or txt == "gpu":
            return "cuda"
        if txt.startswith("mps"):
            return "mps"
        if txt == "cpu":
            return "cpu"
        return ""

    @classmethod
    def _extract_report_devices(cls, report: Mapping[str, Any] | None) -> list[str]:
        if not isinstance(report, Mapping):
            return []
        found: list[str] = []
        raw_list = report.get("model_tool_devices_used")
        if isinstance(raw_list, (list, tuple, set)):
            for item in raw_list:
                norm = cls._normalize_device_name(item)
                if norm:
                    found.append(norm)
        raw_single = report.get("model_tool_device_used")
        if raw_single:
            norm = cls._normalize_device_name(raw_single)
            if norm:
                found.append(norm)
        return found

    def _record_report_devices(self, report: Mapping[str, Any] | None) -> None:
        found = self._extract_report_devices(report)
        if found:
            with self._lock:
                self._model_tool_devices_used.update(found)

    def _is_gpu_compute_device_locked(
        self,
        *,
        device: str = "",
        devices: Sequence[str] = (),
        report: Mapping[str, Any] | None = None,
    ) -> bool:
        """True when active ``model_tool_seconds`` ran on a Mode B GPU/MPS accelerator (not pure CPU)."""

        mctx = getattr(self, "model_context", None)
        if mctx is None:
            return False
        explicit: list[str] = []
        norm_single = self._normalize_device_name(device)
        if norm_single:
            explicit.append(norm_single)
        for item in devices or ():
            norm_item = self._normalize_device_name(item)
            if norm_item:
                explicit.append(norm_item)
        if report is not None:
            explicit.extend(self._extract_report_devices(report))
        if explicit:
            return any(d in ("cuda", "mps") for d in explicit)
        broker = getattr(mctx, "broker", None)
        broker_dev = self._normalize_device_name(getattr(broker, "effective_device", ""))
        if broker_dev in ("cuda", "mps"):
            return True
        if broker_dev == "cpu":
            return False
        cfg_dev = self._normalize_device_name(getattr(getattr(mctx, "config", None), "model_device", ""))
        if cfg_dev in ("cuda", "mps"):
            return True
        if cfg_dev == "cpu":
            return False
        seen = getattr(self, "_model_tool_devices_used", ())
        return any(d in ("cuda", "mps") for d in seen)

    def _apply_gpu_tool_extension_locked(
        self,
        *,
        gpu_compute_delta: float = 0.0,
        warmup_wait_delta: float = 0.0,
    ) -> tuple[float, Callable[[float], None] | None]:
        """Credit bounded Mode B GPU compute / warmup-wait seconds onto the episode deadline (under ``self._lock``)."""

        if getattr(self, "model_context", None) is None:
            return 0.0, None
        closing = getattr(self, "closing", None)
        if closing is not None and closing.is_set():
            return 0.0, None
        cap = float(getattr(self, "_gpu_tool_extension_cap", 0.0) or 0.0)
        if not math.isfinite(cap) or cap <= 0.0:
            return 0.0, None
        gpu_add = float(gpu_compute_delta) if (math.isfinite(gpu_compute_delta) and gpu_compute_delta > 0.0) else 0.0
        ww_add = float(warmup_wait_delta) if (math.isfinite(warmup_wait_delta) and warmup_wait_delta > 0.0) else 0.0
        if gpu_add <= 0.0 and ww_add <= 0.0:
            return 0.0, None
        cur_gpu_tot = float(getattr(self, "_gpu_tool_seconds_total", 0.0) or 0.0) + gpu_add
        cur_ww_tot = float(getattr(self, "_gpu_warmup_wait_total", 0.0) or 0.0) + ww_add
        self._gpu_tool_seconds_total = cur_gpu_tot
        self._gpu_warmup_wait_total = cur_ww_tot
        prev_ext = float(getattr(self, "_gpu_tool_extended_seconds", 0.0) or 0.0)
        target_ext = min(cur_gpu_tot + cur_ww_tot, cap)
        ext_delta = max(0.0, target_ext - prev_ext)
        if ext_delta <= 1e-6:
            return 0.0, None
        self._gpu_tool_extended_seconds = prev_ext + ext_delta
        if ww_add > 0.0:
            ww_credit = min(ext_delta, ww_add)
            self._warmup_wait_extended_seconds = (
                float(getattr(self, "_warmup_wait_extended_seconds", 0.0) or 0.0) + ww_credit
            )
        cur_dl = getattr(self, "deadline", None)
        if isinstance(cur_dl, (int, float)) and not isinstance(cur_dl, bool) and math.isfinite(float(cur_dl)):
            self.deadline = float(cur_dl) + ext_delta
        ext_cb = getattr(self, "_gpu_tool_extension_cb", None)
        return ext_delta, (ext_cb if callable(ext_cb) else None)

    @property
    def gpu_tool_seconds(self) -> float:
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                return round(float(getattr(self, "_gpu_tool_seconds_total", 0.0) or 0.0), 3)
        return round(float(getattr(self, "_gpu_tool_seconds_total", 0.0) or 0.0), 3)

    @property
    def gpu_tool_extended_seconds(self) -> float:
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                return round(float(getattr(self, "_gpu_tool_extended_seconds", 0.0) or 0.0), 3)
        return round(float(getattr(self, "_gpu_tool_extended_seconds", 0.0) or 0.0), 3)

    @property
    def warmup_wait_extended_seconds(self) -> float:
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                return round(float(getattr(self, "_warmup_wait_extended_seconds", 0.0) or 0.0), 3)
        return round(float(getattr(self, "_warmup_wait_extended_seconds", 0.0) or 0.0), 3)

    def gpu_tool_telemetry(self) -> dict[str, float]:
        """Return bounded Mode B GPU compute & warmup-wait deadline extension telemetry."""

        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                gpu_sec = round(float(getattr(self, "_gpu_tool_seconds_total", 0.0) or 0.0), 3)
                gpu_ext = round(float(getattr(self, "_gpu_tool_extended_seconds", 0.0) or 0.0), 3)
                ww_ext = round(float(getattr(self, "_warmup_wait_extended_seconds", 0.0) or 0.0), 3)
                gpu_cap = round(float(getattr(self, "_gpu_tool_extension_cap", 0.0) or 0.0), 3)
        else:
            gpu_sec = round(float(getattr(self, "_gpu_tool_seconds_total", 0.0) or 0.0), 3)
            gpu_ext = round(float(getattr(self, "_gpu_tool_extended_seconds", 0.0) or 0.0), 3)
            ww_ext = round(float(getattr(self, "_warmup_wait_extended_seconds", 0.0) or 0.0), 3)
            gpu_cap = round(float(getattr(self, "_gpu_tool_extension_cap", 0.0) or 0.0), 3)
        out: dict[str, float] = {}
        if gpu_sec > 0.0:
            out["gpu_tool_seconds"] = gpu_sec
        if gpu_ext > 0.0:
            out["gpu_tool_extended_seconds"] = gpu_ext
        if ww_ext > 0.0:
            out["warmup_wait_extended_seconds"] = ww_ext
        if gpu_cap > 0.0 and (gpu_sec > 0.0 or gpu_ext > 0.0 or ww_ext > 0.0):
            out["gpu_tool_extension_cap_seconds"] = gpu_cap
        return out

    def model_tool_devices_used(self) -> list[str]:
        """Sorted unique normalized compute devices observed across local model-tool checks."""

        with self._lock:
            return sorted(self._model_tool_devices_used)

    def model_tool_device_used(self) -> str | None:
        """Primary compute device observed across local model-tool checks (preferring CUDA/MPS)."""

        devs = self.model_tool_devices_used()
        if not devs:
            return None
        if "cuda" in devs:
            return "cuda"
        if "mps" in devs:
            return "mps"
        return devs[0]

    def _store_local_probe_cache(self, digest: str, sample_size: int, probe_res: Mapping[str, Any]) -> None:
        """Store a non-transient probe summary under ``(digest, sample_size)``, superseding lower-n entries.

        Must be called while holding ``self._lock``.
        """

        n = max(1, int(sample_size))
        stale_keys = [
            k
            for k in self._local_probe_cache
            if isinstance(k, tuple) and len(k) == 2 and k[0] == digest and int(k[1]) < n
        ]
        for k in stale_keys:
            self._local_probe_cache.pop(k, None)
        self._local_probe_cache[(digest, n)] = copy.deepcopy(dict(probe_res))

    def _record_model_tool_seconds(
        self,
        seconds: Any,
        *,
        device: str = "",
        devices: Sequence[str] = (),
        report: Mapping[str, Any] | None = None,
    ) -> float:
        ext_delta = 0.0
        ext_cb: Callable[[float], None] | None = None
        if isinstance(seconds, (int, float)) and not isinstance(seconds, bool):
            val = float(seconds)
            if math.isfinite(val) and val > 0.0:
                with self._lock:
                    self.model_tool_seconds += val
                    if self._is_gpu_compute_device_locked(device=device, devices=devices, report=report):
                        ext_delta, ext_cb = self._apply_gpu_tool_extension_locked(gpu_compute_delta=val)
        if ext_delta > 1e-6 and ext_cb is not None:
            with contextlib.suppress(Exception):
                ext_cb(ext_delta)
        return ext_delta

    def _record_warmup_wait_seconds(self, seconds: Any) -> float:
        ext_delta = 0.0
        ext_cb: Callable[[float], None] | None = None
        if isinstance(seconds, (int, float)) and not isinstance(seconds, bool):
            val = float(seconds)
            if math.isfinite(val) and val > 0.0:
                with self._lock:
                    self.warmup_wait_seconds += val
                    ext_delta, ext_cb = self._apply_gpu_tool_extension_locked(warmup_wait_delta=val)
        if ext_delta > 1e-6 and ext_cb is not None:
            with contextlib.suppress(Exception):
                ext_cb(ext_delta)
        return ext_delta

    def _wall_deadline(
        self,
        *,
        grace_seconds: float = 0.0,
        ignore_deadline: bool = False,
    ) -> float | None:
        """Compute monotonic ``wall_deadline`` for inner judge/probe calls when the deadline is active."""

        if ignore_deadline:
            return None
        dl_awake = self._current_deadline()
        if (
            not isinstance(dl_awake, (int, float))
            or isinstance(dl_awake, bool)
            or not math.isfinite(float(dl_awake))
        ):
            return None
        left = (float(dl_awake) + max(0.0, float(grace_seconds))) - clock.now()
        return time.monotonic() + left

    def _judge_stage(
        self,
        program: Path,
        digest: str | None,
        stage: str,
        *,
        cancel: threading.Event | None = None,
        check_open: bool = True,
        run_inline_probes: bool = False,
        probe_sample_size: int = LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
        grace_seconds: float = 0.0,
    ) -> tuple[dict[str, Any], Evaluation, bool]:
        if self._reuse_local and digest:
            with self._lock:
                cached = self._local_cache.get((digest, stage))
            if cached is not None:
                self._record_report_devices(cached[0])
                return cached[0], cached[1], True
        with self._slots:
            if check_open:
                self._open()
            if self._reuse_local and digest:
                with self._lock:
                    cached = self._local_cache.get((digest, stage))
                if cached is not None:
                    self._record_report_devices(cached[0])
                    return cached[0], cached[1], True
            stop_event = (self.closing if check_open else None) if cancel is None else cancel
            judge_extra: dict[str, Any] = (
                {"model_context": self.model_context} if self.model_context is not None else {}
            )
            wall_dl = self._wall_deadline(grace_seconds=grace_seconds, ignore_deadline=not check_open)
            if wall_dl is not None:
                judge_extra.update(_filter_optional_kwargs(judge_program, {"wall_deadline": wall_dl}))
            req_probe_n = max(1, int(probe_sample_size))
            planned_scenarios: list[ProbeScenario] = []
            if (
                run_inline_probes
                and stage == LOCAL_STAGE
                and self.runtime is not None
                and getattr(self.bench.task, "probes", None)
                and _accepts_kwarg(judge_program, "probe_scenarios")
            ):
                with self._lock:
                    cached_probe = (
                        _lookup_probe_cache(self._local_probe_cache, digest, req_probe_n) if digest else None
                    )
                if cached_probe is None or _is_transient_local_probe(cached_probe):
                    planned_scenarios = plan_local_probe_scenarios(
                        self.bench, LOCAL_STAGE, sample_size=req_probe_n
                    )
            if planned_scenarios:
                judge_extra["probe_scenarios"] = planned_scenarios
            judge_limits = self.limits
            if planned_scenarios and req_probe_n > LOCAL_EVAL_PROBE_SAMPLE_SIZE:
                sample_ratio = float(req_probe_n) / float(max(1, LOCAL_EVAL_PROBE_SAMPLE_SIZE))
                with self._lock:
                    last_timing = getattr(self, "_last_local_timing", None)
                if last_timing is not None:
                    obs_fit_i, obs_fc_i = last_timing
                else:
                    start_loc = self.start.get("local") if isinstance(self.start, Mapping) else None
                    obs_fit_i, obs_fc_i, _ = _extract_observed_fit_forecast_seconds(start_loc)
                extra_inline = max(0.0, (sample_ratio - 1.0) * max(15.0, obs_fc_i)) + (
                    0.5 * obs_fit_i if obs_fit_i > 0.0 else 0.0
                )
                inline_cap = max(
                    float(self.limits.total_seconds),
                    LOCAL_PROBE_MAX_TOTAL_SECONDS * min(sample_ratio, 2.5),
                )
                target_total = min(inline_cap, float(self.limits.total_seconds) + extra_inline)
                if wall_dl is not None:
                    avail_wall = max(0.0, float(wall_dl) - time.monotonic() - 2.0)
                    target_total = max(float(self.limits.total_seconds), min(target_total, avail_wall))
                if target_total > float(self.limits.total_seconds) + 1e-6:
                    judge_limits = replace(self.limits, total_seconds=target_total)
            raw = judge_program(self.bench, program, stage, self.runtime, limits=judge_limits,
                                cancel=stop_event, **judge_extra)
            inline_runs: list[Run] | None = None
            if len(raw) == 3:
                report, evaluation, inline_runs = raw
            else:
                report, evaluation = raw
            self._record_report_devices(report)
            self._record_warmup_wait_seconds(report.get("warmup_wait_seconds"))
            self._record_model_tool_seconds(report.get("model_tool_seconds"), report=report)
            if stage == LOCAL_STAGE and report.get("status") == "ok":
                rf, rfc, _rt = _extract_observed_fit_forecast_seconds(report)
                if rf > 0.0 or rfc > 0.0:
                    with self._lock:
                        self._last_local_timing = (rf, rfc)
            if self._reuse_local and digest and (
                _healthy(report)
                or (
                    _is_empty_local_stage(report, evaluation)
                    and report.get("status") == "ok"
                    and not report.get("errors")
                )
            ):
                with self._lock:
                    self._local_cache[(digest, stage)] = (report, evaluation)
            if inline_runs is not None and _healthy(report) and digest:
                eff_inline_runs = (
                    [replace(r, model_tool_seconds=0.0, warmup_wait_seconds=0.0) for r in inline_runs]
                    if _is_unexecuted_inline_probe_stub_batch(inline_runs, report)
                    else inline_runs
                )
                try:
                    inline_wall_dl = self._wall_deadline(
                        grace_seconds=grace_seconds, ignore_deadline=not check_open
                    )
                    probe_opt = (
                        _filter_optional_kwargs(
                            run_local_counterfactual_probes, {"wall_deadline": inline_wall_dl}
                        )
                        if inline_wall_dl is not None
                        else {}
                    )
                    probe_res = run_local_counterfactual_probes(
                        self.bench,
                        program,
                        self.runtime,
                        limits=self.limits,
                        cancel=stop_event,
                        model_context=self.model_context,
                        base_evaluation=evaluation,
                        sample_size=req_probe_n,
                        precomputed_runs=eff_inline_runs,
                        **probe_opt,
                    )
                except Cancelled:
                    raise
                except Exception as exc:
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
                        "sample_size": req_probe_n,
                        "failed_probes": [],
                    }
                if probe_res is not None:
                    self._record_report_devices(probe_res)
                    self._record_warmup_wait_seconds(probe_res.get("warmup_wait_seconds"))
                    probe_dev_rep = probe_res if self._extract_report_devices(probe_res) else report
                    self._record_model_tool_seconds(probe_res.get("model_tool_seconds"), report=probe_dev_rep)
                    res_n = _probe_summary_sample_size(probe_res, default=req_probe_n)
                    with self._lock:
                        # Always record the just-computed inline result (including status="error") in
                        # _inline_probe_results keyed by (digest, sample_size) so evaluate_local()/submit()
                        # consumes it immediately instead of launching a duplicate 210s standalone re-fit.
                        # Only non-transient results populate the long-lived _local_probe_cache.
                        self._inline_probe_results[(digest, res_n)] = copy.deepcopy(probe_res)
                        if not _is_transient_local_probe(probe_res):
                            self._store_local_probe_cache(digest, res_n, probe_res)
        return report, evaluation, False

    def _start_pre_evaluation(self, *, cancel: threading.Event | None = None,
                              check_open: bool = True,
                              grace_seconds: float = 0.0) -> Evaluation | None:
        if self.start is None:
            return None
        with self._pre_lock:
            cached = self.start.get("pre_evaluation")
            if cached is not None:
                return cached
            if getattr(self, "_start_pre_unhealthy", False) or self.start.get("pre_unhealthy"):
                return None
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
            wall_dl = self._wall_deadline(grace_seconds=grace_seconds, ignore_deadline=not check_open)
            pre_call_extra = dict(ctx_extra)
            if wall_dl is not None:
                pre_call_extra.update(_filter_optional_kwargs(judge_program, {"wall_deadline": wall_dl}))
            with self._slots:
                if check_open:
                    self._open()
                raw_pre = judge_program(
                    self.bench, Path(start_program), PRE_LOCAL_STAGE, self.runtime,
                    limits=self.limits, cancel=stop_event, **pre_call_extra,
                )
                report, evaluation = raw_pre[0], raw_pre[1]
            self._record_report_devices(report)
            self._record_warmup_wait_seconds(report.get("warmup_wait_seconds"))
            self._record_model_tool_seconds(report.get("model_tool_seconds"), report=report)
            if not _healthy(report):
                status = str(report.get("status") or "").strip().lower()
                was_cancelled = status == "cancelled" or (stop_event is not None and stop_event.is_set())
                if not was_cancelled:
                    if status not in ("timeout", "fit_timeout"):
                        # Deterministic non-timeout failure on PRE_LOCAL_STAGE (error/invalid/low coverage):
                        # mark unhealthy immediately so the episode never deadlocks on a broken start template.
                        self._start_pre_unhealthy = True
                        self.start["pre_unhealthy"] = True
                    else:
                        fails = int(getattr(self, "_start_pre_failures", 0)) + 1
                        self._start_pre_failures = fails
                        if fails >= 2:
                            # Persistently timing out even after retry: break the infinite pre_fold_unavailable lock.
                            self._start_pre_unhealthy = True
                            self.start["pre_unhealthy"] = True
                return None
            self._start_pre_failures = 0
            self.start["pre_evaluation"] = evaluation
            self.start["pre_errors"] = _count_report_errors(report)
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
        return LADDER_FREE_EVALS

    def _effective_margin(self, unique_evals: int) -> float:
        return effective_replace_margin(
            self._start_local_score(),
            unique_evals,
            paired_se=self.last_se_uq_paired,
        )

    def _record_paired_se(self, selection: Mapping[str, Any]) -> None:
        raw_se = selection.get("se_uq_paired")
        if isinstance(raw_se, (int, float)) and not isinstance(raw_se, bool) and math.isfinite(float(raw_se)):
            val = float(raw_se)
            if val > 1e-9:
                self.last_se_uq_paired = val

    def _run_local(
        self,
        kind: str,
        *,
        probe_sample_size: int = LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
    ) -> tuple[int, str, Path, dict[str, Any], bool, dict[str, Any]]:
        number, digest, program, summary, accepted, selection, _evaluation = self._run_local_with_eval(
            kind, probe_sample_size=probe_sample_size
        )
        return number, digest, program, summary, accepted, selection

    def _run_local_with_eval(
        self,
        kind: str,
        *,
        probe_sample_size: int = LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
    ) -> tuple[int, str, Path, dict[str, Any], bool, dict[str, Any], Evaluation]:
        self._open()
        extra_grace = self.grace_seconds if kind == "submissions" else 0.0
        cutoff = self._current_deadline() + extra_grace
        left = cutoff - clock.now()
        if left < 0.0:
            raise ToolError("the episode deadline has passed")
        number = self._next()
        program = self.programs / kind / f"{number:03d}" / "program"
        program.mkdir(parents=True)
        digest = snapshot(
            self.root / "work" / "submission",
            program,
            harness_modules_dir=self._harness_modules_dir,
        )
        cached_sp = self._cached_start_probes()
        sp_pr = _probe_pass_rate(cached_sp)
        wants_inline = bool(
            getattr(self.bench.task, "probes", None)
            and left >= LOCAL_PROBE_MIN_BUDGET_LEFT_SECONDS
            and (
                kind in ("evals", "submissions")
                or self.require_probes
                or (
                    self.selection_policy == WALK_FORWARD_SELECTION
                    and self.start is not None
                    and self.start.get("healthy")
                    and (
                        not self._has_nontrivial_start()
                        or (sp_pr is not None and sp_pr <= 1.0 - PROBE_FIX_MIN_GAIN + 1e-9)
                    )
                )
            )
        )
        req_probe_n = max(1, int(probe_sample_size))
        stage_grace_kw = _filter_optional_kwargs(self._judge_stage, {"grace_seconds": extra_grace})
        report, evaluation, reused = self._judge_stage(
            program,
            digest,
            LOCAL_STAGE,
            run_inline_probes=wants_inline,
            probe_sample_size=req_probe_n,
            **stage_grace_kw,
        )
        summary = _summary(report)
        unique_evals = self._unique_eval_count(digest, healthy=_healthy(report))
        accepted, selection = self._selection(
            report,
            evaluation,
            summary,
            program=program,
            digest=digest,
            unique_evals=unique_evals,
            probe_sample_size=req_probe_n,
            grace_seconds=extra_grace,
        )
        selection["candidate_score"] = report["score"]
        selection["unique_evaluations"] = unique_evals
        selection["probe_sample_size"] = req_probe_n
        selection["probe_tier"] = _probe_tier_for_sample_size(req_probe_n)
        if reused:
            selection["reused_local"] = True
        start_digest = self.start.get("digest") if self.start else None
        if accepted and digest and digest != start_digest:
            wf_s = selection.get("walk_forward_score")
            tracked_s = (
                float(wf_s)
                if isinstance(wf_s, (int, float)) and not isinstance(wf_s, bool) and math.isfinite(float(wf_s))
                else float(report["score"])
            )
            wf_d = selection.get("walk_forward_delta")
            tracked_delta: float | None = None
            if isinstance(wf_d, (int, float)) and not isinstance(wf_d, bool) and math.isfinite(float(wf_d)):
                tracked_delta = float(wf_d)
            elif self.start and self.start.get("healthy"):
                start_uq = (self.start.get("local") or {}).get("score")
                if (
                    isinstance(start_uq, (int, float))
                    and not isinstance(start_uq, bool)
                    and math.isfinite(float(start_uq))
                    and math.isfinite(float(report["score"]))
                ):
                    tracked_delta = float(report["score"]) - float(start_uq)
            with self._lock:
                if math.isfinite(tracked_s) and not any(d == digest for d, _ in self._unique_eval_scores):
                    self._unique_eval_scores.append((digest, tracked_s))
                if (
                    tracked_delta is not None
                    and math.isfinite(tracked_delta)
                    and not any(d == digest for d, _ in self._unique_eval_deltas)
                ):
                    self._unique_eval_deltas.append((digest, tracked_delta))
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
        with self._lock:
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
            cached = _lookup_probe_cache(self._local_probe_cache, start_dig, LOCAL_SUBMIT_PROBE_SAMPLE_SIZE)
        if cached is not None and not _is_transient_local_probe(cached):
            return copy.deepcopy(cached)
        start_cache = getattr(self, "start_cache", None)
        model_ctx = getattr(self, "model_context", None)
        ctx_extra = {"model_context": model_ctx} if model_ctx is not None else {}
        if start_cache is not None:
            shared_probes = start_cache.get_probes(self.bench, start_dig, self.limits, **ctx_extra)
            if shared_probes is not None and not _is_transient_local_probe(shared_probes):
                shared_n = _probe_summary_sample_size(shared_probes)
                with self._lock:
                    self._store_local_probe_cache(start_dig, shared_n, shared_probes)
                    self.start["probes"] = copy.deepcopy(shared_probes)
                return shared_probes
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
            probe_sample_size=LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
            **extra_kw,
        )
        if (
            res is not None
            and str(res.get("status") or "").strip().lower() not in ("skipped_low_budget", "skipped_inactive", "error")
        ):
            res_n = _probe_summary_sample_size(res)
            with self._lock:
                self._store_local_probe_cache(start_dig, res_n, res)
                self.start["probes"] = copy.deepcopy(res)
            if start_cache is not None:
                start_cache.set_probes_if_absent(self.bench, start_dig, self.limits, res, **ctx_extra)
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
        """Apply local probe non-regression check/warning against starting template probes.

        Enforced across ALL selection policies whenever ``require_probes=True`` (and advisory under
        ``walk_forward/1`` when starting template probes are available).
        """

        if (
            (not self.require_probes and self.selection_policy != WALK_FORWARD_SELECTION)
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
        else:
            start_probes = self._cached_start_probes()
        return apply_probe_non_regression_guard(
            selection,
            probes,
            start_probes,
            require_probes=self.require_probes,
            min_probe_pass_rate=self.min_probe_pass_rate,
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
        probe_sample_size: int = LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
        max_total_seconds: float | None = None,
    ) -> dict[str, Any] | None:
        if not getattr(self.bench.task, "probes", None):
            return None
        if summary.get("status") != "ok" or self.runtime is None:
            return None
        req_n = max(1, int(probe_sample_size))
        with self._lock:
            inline_hit = _lookup_probe_cache(self._inline_probe_results, digest, req_n, pop=True)
            cached = _lookup_probe_cache(self._local_probe_cache, digest, req_n)
        if inline_hit is not None:
            inline_st = str(inline_hit.get("status") or "").strip().lower()
            if not _is_transient_local_probe(inline_hit) or inline_st == "error":
                return copy.deepcopy(inline_hit)
        if cached is not None and not _is_transient_local_probe(cached):
            return copy.deepcopy(cached)
        # Standalone fallback (only reached when inline single-fit probes did not run or need upgrade,
        # e.g. start template without cached probes, submit(24) upgrading after evaluate_local(10),
        # or direct unit-test invocation).
        left = self._current_deadline() + max(0.0, float(grace_seconds)) - clock.now()
        budget_info = compute_local_probe_budget(
            summary,
            self.limits,
            probe_sample_size=req_n,
            left_seconds=left,
            ignore_deadline=ignore_deadline,
            max_total_seconds=max_total_seconds,
            model_context_active=(self.model_context is not None),
        )
        obs_fit = float(budget_info["obs_fit_seconds"])
        desired_fit = float(budget_info["desired_fit"])
        fit_cap = float(budget_info["fit_cap"])
        eff_fit_cap = float(budget_info["effective_fit_seconds"])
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
                "sample_size": req_n,
                "failed_probes": [],
            }
        probe_limits = replace(
            self.limits,
            total_seconds=float(budget_info["effective_total_seconds"]),
            fit_seconds=eff_fit_cap,
            forecast_seconds=float(budget_info["effective_forecast_seconds"]),
        )
        eff_cancel = self.closing if (cancel is None and check_open) else cancel
        wall_dl = self._wall_deadline(
            grace_seconds=grace_seconds,
            ignore_deadline=(ignore_deadline or not check_open),
        )
        if max_total_seconds is not None:
            cap_dl = time.monotonic() + max(10.0, float(max_total_seconds))
            wall_dl = cap_dl if wall_dl is None else min(wall_dl, cap_dl)
        try:
            with self._slots:
                if check_open:
                    self._open()
                with self._lock:
                    cached = _lookup_probe_cache(self._local_probe_cache, digest, req_n)
                if cached is not None and not _is_transient_local_probe(cached):
                    return copy.deepcopy(cached)
                probe_opt = (
                    _filter_optional_kwargs(run_local_counterfactual_probes, {"wall_deadline": wall_dl})
                    if wall_dl is not None
                    else {}
                )
                probe_res = run_local_counterfactual_probes(
                    self.bench,
                    program,
                    self.runtime,
                    base_evaluation=evaluation,
                    limits=probe_limits,
                    sample_size=req_n,
                    cancel=eff_cancel,
                    model_context=self.model_context,
                    **probe_opt,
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
                "sample_size": req_n,
                "failed_probes": [],
            }
        if isinstance(probe_res, Mapping):
            self._record_report_devices(probe_res)
            self._record_warmup_wait_seconds(probe_res.get("warmup_wait_seconds"))
            self._record_model_tool_seconds(probe_res.get("model_tool_seconds"), report=probe_res)
        if probe_res is not None and not _is_transient_local_probe(probe_res):
            res_n = _probe_summary_sample_size(probe_res, default=req_n)
            with self._lock:
                self._store_local_probe_cache(digest, res_n, probe_res)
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
        report, evaluation, reused = self._judge_stage(
            program,
            digest,
            LOCAL_STAGE,
            cancel=cancel,
            check_open=False,
            run_inline_probes=bool(self.require_probes),
            probe_sample_size=LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
        )
        summary = _summary(report)
        unique_evals = self._unique_eval_count(digest, healthy=_healthy(report))
        accepted, selection = self._selection(
            report, evaluation, summary, program=program, digest=digest, unique_evals=unique_evals,
            cancel=cancel, check_open=False,
            probe_sample_size=LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
        )
        selection["candidate_score"] = report["score"]
        selection["unique_evaluations"] = unique_evals
        selection["probe_sample_size"] = LOCAL_SUBMIT_PROBE_SAMPLE_SIZE
        selection["probe_tier"] = "submit_full"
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
                probe_sample_size=LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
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
            "probe_sample_size": LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
            "probe_tier": "submit_full",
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
                "probe_sample_size": LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
                "probe_tier": "submit_full",
                **({"probes": local_probes} if local_probes is not None else {}),
            }
        return None

    def upgrade_ratchet_eval(
        self,
        cand: dict[str, Any],
        *,
        cancel: threading.Event | None = None,
        grace_seconds: float | None = None,
    ) -> dict[str, Any] | None:
        """Upgrade a ``fast_eval`` (n=10) auto-ratchet candidate to ``submit_full`` (n=24) probes on timeout.

        Returns the upgraded candidate dict when it still passes local selection & probe gates at n=24,
        or ``None`` (fail-closed) if upgraded probes fail, error, or cannot run within bounded grace.
        Records a structured outcome in ``self.last_ratchet_upgrade_outcome`` (``upgraded``,
        ``timeout_reverted``, ``probe_failed_reverted``, or ``skipped``).
        """

        if not self.require_probes or not getattr(self.bench.task, "probes", None):
            self.last_ratchet_upgrade_outcome = "skipped"
            return cand
        cur_probes = cand.get("probes") if isinstance(cand.get("probes"), Mapping) else None
        cur_n = _probe_summary_sample_size(
            cur_probes,
            default=int(cand.get("probe_sample_size") or LOCAL_EVAL_PROBE_SAMPLE_SIZE),
        )
        cur_tier = str(cand.get("probe_tier") or "")
        if cur_tier != "fast_eval" and cur_n >= LOCAL_SUBMIT_PROBE_SAMPLE_SIZE:
            self.last_ratchet_upgrade_outcome = "skipped"
            return cand
        digest = str(cand.get("digest") or "")
        raw_program = cand.get("program")
        if not digest or not raw_program:
            self.last_ratchet_upgrade_outcome = "probe_failed_reverted"
            return None
        program = Path(raw_program)
        summary = dict(cand.get("local") or {"status": "ok"})
        with self._lock:
            cached_eval_entry = self._local_cache.get((digest, LOCAL_STAGE))
        cached_report = cached_eval_entry[0] if cached_eval_entry is not None else None
        evaluation = cached_eval_entry[1] if cached_eval_entry is not None else None
        base_grace = (
            max(0.0, float(grace_seconds))
            if grace_seconds is not None
            else max(LOCAL_PROBE_MAX_SECONDS, float(self.grace_seconds or 0.0))
        )
        # Mode B (TSFM/TabFM GPU warmup + n=24 counterfactual probes) requires wider wall grace than Mode A
        # so passing fast_eval ratchets are not silently dropped during post-timeout n=24 upgrade.
        if grace_seconds is None and self.model_context is not None:
            eff_grace = max(base_grace, MODE_B_RATCHET_UPGRADE_GRACE_SECONDS)
        else:
            eff_grace = base_grace
        if eff_grace < LOCAL_PROBE_MIN_BUDGET_LEFT_SECONDS:
            self.last_ratchet_upgrade_outcome = "timeout_reverted"
            return None
        wall_ceiling = LOCAL_PROBE_MAX_TOTAL_SECONDS
        raw_lim_total = getattr(self.limits, "total_seconds", None)
        if (
            isinstance(raw_lim_total, (int, float))
            and not isinstance(raw_lim_total, bool)
            and math.isfinite(float(raw_lim_total))
            and float(raw_lim_total) >= LOCAL_PROBE_MIN_BUDGET_LEFT_SECONDS
        ):
            wall_ceiling = min(wall_ceiling, float(raw_lim_total))
        bounded_cap = min(wall_ceiling, eff_grace)
        upgraded_probes = self._run_local_probes(
            program,
            digest,
            evaluation,
            summary,
            cancel=cancel,
            check_open=False,
            ignore_deadline=True,
            probe_sample_size=LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
            max_total_seconds=bounded_cap,
        )
        if upgraded_probes is None:
            self.last_ratchet_upgrade_outcome = "timeout_reverted"
            return None
        base_sel = dict(cand.get("local_selection") or {})
        if cached_report is not None and evaluation is not None and program.is_dir():
            unique_evals = int(base_sel.get("unique_evaluations") or len(self._unique_eval_digests))
            accepted, sel = self._selection(
                cached_report,
                evaluation,
                summary,
                program=program,
                digest=digest,
                unique_evals=unique_evals,
                cancel=cancel,
                check_open=False,
                probe_sample_size=LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
                grace_seconds=bounded_cap,
            )
            sel["candidate_score"] = cached_report.get("score")
            sel["unique_evaluations"] = unique_evals
            sel["probe_sample_size"] = LOCAL_SUBMIT_PROBE_SAMPLE_SIZE
            sel["probe_tier"] = "submit_full"
        else:
            accepted = True
            sel = {
                **base_sel,
                "probe_sample_size": LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
                "probe_tier": "submit_full",
            }
        sel, _ = self._apply_local_probe_guard(
            sel,
            upgraded_probes,
            accepted=accepted,
            cancel=cancel,
            check_open=False,
            ignore_deadline=True,
        )
        if not (accepted and sel.get("passed")):
            sel_reason = str(sel.get("reason") or "").strip().lower()
            if _is_probe_timeout_failure(upgraded_probes) or "timeout" in sel_reason or "low_budget" in sel_reason:
                self.last_ratchet_upgrade_outcome = "timeout_reverted"
            else:
                self.last_ratchet_upgrade_outcome = "probe_failed_reverted"
            return None
        self.last_ratchet_upgrade_outcome = "upgraded"
        return {
            **cand,
            "local_selection": sel,
            "probes": upgraded_probes,
            "probe_sample_size": LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
            "probe_tier": "submit_full",
            "ratchet_upgrade_outcome": "upgraded",
        }

    def _cached_candidate_probes(
        self,
        digest: str | None,
        *,
        probe_sample_size: int = LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
    ) -> dict[str, Any] | None:
        if not digest:
            return None
        req_n = max(1, int(probe_sample_size))
        with self._lock:
            inline_hit = _lookup_probe_cache(self._inline_probe_results, digest, req_n)
            cached = _lookup_probe_cache(self._local_probe_cache, digest, req_n)
        if inline_hit is not None and not _is_transient_local_probe(inline_hit):
            return copy.deepcopy(inline_hit)
        if cached is not None and not _is_transient_local_probe(cached):
            return copy.deepcopy(cached)
        return None

    def _cached_start_probes(self) -> dict[str, Any] | None:
        if not self.start or not self.start.get("healthy"):
            return None
        with self._lock:
            existing_start = self.start.get("probes")
        if isinstance(existing_start, Mapping) and not _is_transient_local_probe(existing_start):
            return copy.deepcopy(dict(existing_start))
        start_dig = str(self.start.get("digest") or "")
        if not start_dig:
            return None
        with self._lock:
            cached = _lookup_probe_cache(self._local_probe_cache, start_dig, LOCAL_SUBMIT_PROBE_SAMPLE_SIZE)
        if cached is not None and not _is_transient_local_probe(cached):
            return copy.deepcopy(cached)
        start_cache = getattr(self, "start_cache", None)
        if start_cache is not None:
            model_ctx = getattr(self, "model_context", None)
            ctx_extra = {"model_context": model_ctx} if model_ctx is not None else {}
            shared = start_cache.get_probes(self.bench, start_dig, self.limits, **ctx_extra)
            if shared is not None and not _is_transient_local_probe(shared):
                return copy.deepcopy(shared)
        return None

    def _max_ref_local(self) -> float | None:
        if self._max_ref_local_override is not None:
            return self._max_ref_local_override
        cached_done, cached_val = self._max_ref_local_cached
        if cached_done:
            return cached_val
        resolved: float | None = None
        try:
            refs = reference_scores(self.bench, LOCAL_STAGE)
            if isinstance(refs, Mapping):
                vals = [
                    float(v)
                    for v in refs.values()
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                ]
                if vals:
                    resolved = max(vals)
        except Exception:
            resolved = None
        self._max_ref_local_cached = (True, resolved)
        return resolved

    def _keep_start_zero_eval_floor(self) -> float:
        return keep_start_zero_eval_floor(self._max_ref_local())

    def can_zero_eval_keep_start(self) -> bool:
        """Whether 0-eval ``keep_start()`` would currently be accepted (single source of truth for guidance)."""

        if not self._has_nontrivial_start():
            return False
        start_score = self._start_local_score()
        if start_score is None or start_score < self._keep_start_zero_eval_floor() - SCORE_TOLERANCE:
            return False
        if getattr(self, "require_probes", False):
            start_probes = self._cached_start_probes()
            start_pr = _probe_pass_rate(start_probes)
            probe_bar = _calibrated_target_probe_bar(
                getattr(self, "min_probe_pass_rate", None),
                getattr(self, "target_probe_bar", None),
            )
            if start_pr is not None and start_pr + 1e-9 < probe_bar:
                return False
        return True

    def _verify_empty_local_finite_sanity(
        self,
        program: Path | None,
        report: Mapping[str, Any],
        evaluation: Evaluation | None,
        *,
        cancel: threading.Event | None = None,
        check_open: bool = True,
        grace_seconds: float = 0.0,
    ) -> tuple[bool, str | None]:
        """Verify syntax, runtime, and finite-prediction sanity when ``stage_origins == 0``."""

        if report.get("status") != "ok":
            return False, f"local status={report.get('status')!r}"
        errs = report.get("errors") or []
        if errs:
            return False, f"local errors={errs[0]!s}"[:200]
        pred = getattr(evaluation, "predicted", None)
        if pred is not None and getattr(pred, "size", 0) > 0 and not bool(np.all(np.isfinite(pred))):
            return False, "non-finite predictions on local stage"
        syn_ok, syn_err = _check_empty_local_program_syntax(program)
        if not syn_ok:
            return False, syn_err
        if (
            program is None
            or self.runtime is None
            or not isinstance(self.bench, Bench)
            or judge_program is not _DEFAULT_JUDGE_PROGRAM
        ):
            return True, None
        py_path = getattr(self.runtime, "python", None)
        if py_path is None or not Path(py_path).is_file():
            return True, None
        try:
            base_stream, _ = stage_stream(self.bench, LOCAL_STAGE)
            n_stage_rows = int(base_stream.values.shape[0])
            if n_stage_rows > 0:
                picks = sorted({0, n_stage_rows // 2, n_stage_rows - 1})
                sanity_stream = Stream(
                    stage=base_stream.stage,
                    columns=base_stream.columns,
                    fit_time=base_stream.fit_time,
                    fit_values=base_stream.fit_values,
                    time=base_stream.time,
                    values=base_stream.values,
                    ask=np.array(picks, dtype=np.int64),
                    future_columns=base_stream.future_columns,
                    fit_future=base_stream.fit_future,
                    stage_future=base_stream.stage_future,
                    fit_segment_id=base_stream.fit_segment_id,
                    stage_segment_id=base_stream.stage_segment_id,
                )
            elif int(base_stream.fit_values.shape[0]) >= 2:
                tail_n = min(2, int(base_stream.fit_values.shape[0]) - 1)
                fit_end = int(base_stream.fit_values.shape[0]) - tail_n
                sanity_stream = Stream(
                    stage=base_stream.stage,
                    columns=base_stream.columns,
                    fit_time=base_stream.fit_time[:fit_end],
                    fit_values=base_stream.fit_values[:fit_end],
                    time=base_stream.fit_time[fit_end:],
                    values=base_stream.fit_values[fit_end:],
                    ask=np.arange(tail_n, dtype=np.int64),
                    future_columns=base_stream.future_columns,
                    fit_future=(
                        base_stream.fit_future[:fit_end] if base_stream.fit_future is not None else None
                    ),
                    stage_future=(
                        base_stream.fit_future[fit_end:] if base_stream.fit_future is not None else None
                    ),
                    fit_segment_id=(
                        base_stream.fit_segment_id[:fit_end]
                        if base_stream.fit_segment_id is not None
                        else None
                    ),
                    stage_segment_id=(
                        base_stream.fit_segment_id[fit_end:]
                        if base_stream.fit_segment_id is not None
                        else None
                    ),
                )
            else:
                return True, None
            stop_event = (self.closing if check_open else None) if cancel is None else cancel
            wall_dl = self._wall_deadline(grace_seconds=grace_seconds, ignore_deadline=not check_open)
            sanity_opt = (
                _filter_optional_kwargs(run_predictor, {"wall_deadline": wall_dl})
                if wall_dl is not None
                else {}
            )
            sanity_run = run_predictor(
                program,
                sanity_stream,
                predictor_spec(self.bench),
                self.runtime,
                limits=self.limits,
                step=self.bench.frame.step,
                cancel=stop_event,
                model_context=self.model_context,
                check_runtime_diagnostics=False,
                **sanity_opt,
            )
            sanity_devs = tuple(getattr(sanity_run, "model_tool_devices_used", ()) or ())
            sanity_dev = str(getattr(sanity_run, "model_tool_device_used", "") or "")
            self._record_warmup_wait_seconds(getattr(sanity_run, "warmup_wait_seconds", 0.0))
            self._record_model_tool_seconds(
                getattr(sanity_run, "model_tool_seconds", 0.0),
                device=sanity_dev,
                devices=sanity_devs,
            )
        except Cancelled:
            raise
        except SandboxUnavailable:
            return True, None
        except Exception as exc:
            return False, f"empty-local finite sanity check failed: {type(exc).__name__}: {exc}"[:200]
        if sanity_run.status != "ok":
            return False, f"empty-local sanity status={sanity_run.status!r}"
        if sanity_run.errors:
            return False, f"empty-local sanity error={sanity_run.errors[0]!s}"[:200]
        if sanity_run.predicted.size == 0 or not bool(np.all(np.isfinite(sanity_run.predicted))):
            return False, "empty-local sanity produced non-finite predictions"
        return True, None

    def _empty_local_selection(
        self,
        policy: str,
        report: dict[str, Any],
        evaluation: Evaluation,
        *,
        program: Path | None = None,
        digest: str | None = None,
        cancel: threading.Event | None = None,
        check_open: bool = True,
        grace_seconds: float = 0.0,
    ) -> tuple[bool, dict[str, Any]]:
        """Handle legitimate ``stage_origins == 0`` local stages cleanly without ``invalid_submission`` deadlock."""

        if report.get("status") != "ok" or report.get("errors"):
            return False, {
                "policy": policy,
                "passed": False,
                "reason": "invalid_submission",
                "local_stage_empty": True,
                "stage_origins": 0,
            }
        syn_ok, syn_err = _check_empty_local_program_syntax(program)
        if not syn_ok:
            return False, {
                "policy": policy,
                "passed": False,
                "reason": "invalid_submission",
                "local_stage_empty": True,
                "stage_origins": 0,
                "empty_local_sanity_error": syn_err,
            }
        if program is not None:
            pre_stage = calibration_pre_stage(self.bench)
            if pre_stage is not None:
                stage_grace_kw = _filter_optional_kwargs(self._judge_stage, {"grace_seconds": grace_seconds})
                pre_report, cand_pre, _ = self._judge_stage(
                    program, digest, PRE_LOCAL_STAGE, cancel=cancel, check_open=check_open, **stage_grace_kw
                )
                pre_origins = int(pre_report.get("origins") or 0)
                if pre_origins > 0:
                    if not _healthy(pre_report):
                        return False, {
                            "policy": policy,
                            "passed": False,
                            "reason": "pre_fold_invalid",
                            "failed_gates": ["pre_fold_invalid"],
                            "local_stage_empty": True,
                            "stage_origins": 0,
                            "pre_available": True,
                            **_pre_invalid_diagnostics(pre_report),
                        }
                    cand_pre_score = cand_pre.score()
                    pre_start_kw = _filter_optional_kwargs(
                        self._start_pre_evaluation, {"grace_seconds": grace_seconds}
                    )
                    start_pre = self._start_pre_evaluation(cancel=cancel, check_open=check_open, **pre_start_kw)
                    start_pre_score: float | None = None
                    if start_pre is not None:
                        raw_sp = start_pre.score()
                        if isinstance(raw_sp, (int, float)) and math.isfinite(float(raw_sp)):
                            start_pre_score = float(raw_sp)
                    eff_pre_floor = (
                        round(start_pre_score - PRE_MAX_LOSS_CAP, 6)
                        if start_pre_score is not None
                        else RECOVERY_SCORE_FLOOR
                    )
                    if not math.isfinite(cand_pre_score) or cand_pre_score + SCORE_TOLERANCE < eff_pre_floor:
                        return True, {
                            "policy": policy,
                            "passed": False,
                            "reason": "pre_fold_regression",
                            "failed_gates": ["pre_fold_regression"],
                            "local_stage_empty": True,
                            "stage_origins": 0,
                            "pre_available": True,
                            "pre_score": round(cand_pre_score, 4) if math.isfinite(cand_pre_score) else None,
                            **({"pre_start": round(start_pre_score, 4)} if start_pre_score is not None else {}),
                            **(
                                {"pre_delta": round(cand_pre_score - start_pre_score, 6)}
                                if (start_pre_score is not None and math.isfinite(cand_pre_score))
                                else {}
                            ),
                            "pre_floor": eff_pre_floor,
                        }
                    return True, {
                        "policy": policy,
                        "passed": True,
                        "reason": "local_stage_empty",
                        "failed_gates": [],
                        "local_stage_empty": True,
                        "stage_origins": 0,
                        "pre_available": True,
                        "pre_score": round(cand_pre_score, 4),
                        **({"pre_start": round(start_pre_score, 4)} if start_pre_score is not None else {}),
                        **(
                            {"pre_delta": round(cand_pre_score - start_pre_score, 6)}
                            if start_pre_score is not None
                            else {}
                        ),
                        "pre_floor": eff_pre_floor,
                        "walk_forward_score": round(cand_pre_score, 6),
                    }
                if pre_report.get("status") != "ok" or pre_report.get("errors"):
                    return False, {
                        "policy": policy,
                        "passed": False,
                        "reason": "invalid_submission",
                        "local_stage_empty": True,
                        "stage_origins": 0,
                        "pre_available": True,
                    }
        finite_ok, finite_err = self._verify_empty_local_finite_sanity(
            program, report, evaluation, cancel=cancel, check_open=check_open, grace_seconds=grace_seconds
        )
        if not finite_ok:
            return False, {
                "policy": policy,
                "passed": False,
                "reason": "invalid_submission",
                "local_stage_empty": True,
                "stage_origins": 0,
                **({"empty_local_sanity_error": finite_err} if finite_err else {}),
            }
        return True, {
            "policy": policy,
            "passed": True,
            "reason": "local_stage_empty",
            "local_stage_empty": True,
            "stage_origins": 0,
            "pre_available": False,
        }

    def _selection(self, report: dict[str, Any], evaluation: Evaluation, summary: dict[str, Any], *,
                   program: Path | None = None, digest: str | None = None,
                   unique_evals: int = 0, cancel: threading.Event | None = None,
                   check_open: bool = True,
                   probe_sample_size: int = LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
                   grace_seconds: float = 0.0) -> tuple[bool, dict[str, Any]]:
        policy = self.selection_policy
        margin = self._effective_margin(unique_evals)
        if policy == SINGLE_WINDOW_SELECTION:
            accepted = summary["status"] == "ok" and summary["coverage"] > 0
            if not accepted and _is_empty_local_stage(report, evaluation):
                return self._empty_local_selection(
                    policy, report, evaluation, program=program, digest=digest,
                    cancel=cancel, check_open=check_open, grace_seconds=grace_seconds,
                )
            gain = None if self.start is None else summary["score"] - self.start["local"]["score"]
            passed = accepted and (self.start is None or
                                   summary["score"] >= self.start["local"]["score"] + REPLACE_MARGIN)
            return accepted, {"policy": policy, "passed": passed, "delta": gain,
                              "effective_margin": REPLACE_MARGIN,
                              "reason": "passed" if passed else "below_margin" if accepted else "invalid_submission"}
        accepted = _healthy(report)
        if not accepted:
            if _is_empty_local_stage(report, evaluation):
                return self._empty_local_selection(
                    policy, report, evaluation, program=program, digest=digest,
                    cancel=cancel, check_open=check_open, grace_seconds=grace_seconds,
                )
            return False, {"policy": policy, "passed": False, "reason": "invalid_submission"}
        if self.start is None or self.start.get("healthy") is False:
            reason = "no_start" if self.start is None else "recover_invalid_start"
            raw_cand_score = report.get("score")
            cand_score = (
                float(raw_cand_score)
                if isinstance(raw_cand_score, (int, float))
                and not isinstance(raw_cand_score, bool)
                and math.isfinite(float(raw_cand_score))
                else evaluation.score()
            )
            recovery_floor = RECOVERY_SCORE_FLOOR
            if not math.isfinite(cand_score) or cand_score < recovery_floor:
                return True, {
                    "policy": policy,
                    "passed": False,
                    "reason": "recovery_score_below_floor",
                    "recovery_reason": reason,
                    "score_floor": recovery_floor,
                }
            if policy == WALK_FORWARD_SELECTION and program is not None:
                pre_stage = calibration_pre_stage(self.bench)
                if pre_stage is not None:
                    stage_grace_kw = _filter_optional_kwargs(self._judge_stage, {"grace_seconds": grace_seconds})
                    pre_report, cand_pre, _ = self._judge_stage(
                        program, digest, PRE_LOCAL_STAGE, cancel=cancel, check_open=check_open, **stage_grace_kw
                    )
                    if not _healthy(pre_report):
                        return True, {
                            "policy": policy,
                            "passed": False,
                            "reason": "pre_fold_invalid",
                            "failed_gates": ["pre_fold_invalid"],
                            "recovery_reason": reason,
                            "pre_available": True,
                            **_pre_invalid_diagnostics(pre_report),
                        }
                    cand_pre_score = cand_pre.score()
                    eff_rec_pre_floor = recovery_floor
                    rec_composite_relaxed = False
                    if (
                        math.isfinite(cand_score)
                        and cand_score >= REPLACE_MARGIN
                        and math.isfinite(cand_pre_score)
                        and cand_pre_score < recovery_floor
                        and cand_pre_score >= NAIVE_START_PRE_CATASTROPHIC_FLOOR
                        and (
                            NAIVE_START_COMPOSITE_UQ_WEIGHT * cand_score
                            + NAIVE_START_COMPOSITE_PRE_WEIGHT * cand_pre_score
                        ) >= -SCORE_TOLERANCE
                    ):
                        eff_rec_pre_floor = NAIVE_START_PRE_CATASTROPHIC_FLOOR
                        rec_composite_relaxed = True
                    if not math.isfinite(cand_pre_score) or cand_pre_score < eff_rec_pre_floor:
                        return True, {
                            "policy": policy,
                            "passed": False,
                            "reason": "pre_fold_regression",
                            "recovery_reason": reason,
                            "pre_available": True,
                            "pre_score": round(cand_pre_score, 4) if math.isfinite(cand_pre_score) else None,
                            "pre_floor": eff_rec_pre_floor,
                        }
                    return True, {
                        "policy": policy,
                        "passed": True,
                        "reason": reason,
                        "pre_available": True,
                        "pre_score": round(cand_pre_score, 4),
                        "walk_forward_score": round(0.5 * (cand_score + cand_pre_score), 6),
                        **({"naive_start_composite_relaxed": True} if rec_composite_relaxed else {}),
                    }
            return True, {"policy": policy, "passed": True, "reason": reason}
        if "evaluation" not in self.start:
            return True, {"policy": policy, "passed": False, "reason": "missing_start_predictions"}
        if policy == WALK_FORWARD_SELECTION:
            cand_probes = self._cached_candidate_probes(digest, probe_sample_size=probe_sample_size)
            fast_probe_hint = (
                self._cached_candidate_probes(digest, probe_sample_size=1)
                if (cand_probes is None and int(probe_sample_size) > 1)
                else None
            )
            start_probes = self._cached_start_probes()
            _, _, start_ac_rate = _extract_local_active_control(start_probes)
            start_uq_errors = _count_report_errors(self.start.get("report") or self.start.get("local"))
            cand_uq_errors = _count_report_errors(report)
            raw_cand_cov = report.get("coverage")
            cand_cov = (
                float(raw_cand_cov)
                if isinstance(raw_cand_cov, (int, float))
                and not isinstance(raw_cand_cov, bool)
                and math.isfinite(float(raw_cand_cov))
                else _evaluation_coverage(evaluation)
            )
            raw_gate_vr = getattr(getattr(self.bench.task, "gates", None), "max_diagnostic_violation_rate", None)
            max_diag_vr = (
                float(raw_gate_vr)
                if isinstance(raw_gate_vr, (int, float))
                and not isinstance(raw_gate_vr, bool)
                and math.isfinite(float(raw_gate_vr))
                else ERROR_ELIMINATION_MAX_VIOLATION_RATE
            )

            def _eval_violation_rate(ev: Evaluation | None) -> float | None:
                if ev is None or not getattr(self.bench.task, "diagnostics", None):
                    return None
                eval_diag_fn = getattr(self.bench, "evaluate_diagnostics", None)
                if not callable(eval_diag_fn):
                    return None
                try:
                    diag_rep = eval_diag_fn(ev)
                except Exception:
                    return None
                return extract_diagnostic_violation_rate(diag_rep)

            def _start_uq_violation_rate() -> float | None:
                if "diagnostic_violation_rate" in self.start:
                    return self.start["diagnostic_violation_rate"]
                vr = _eval_violation_rate(self.start.get("evaluation"))
                self.start["diagnostic_violation_rate"] = vr
                return vr

            def _combine_vr(a: float | None, b: float | None) -> float | None:
                vals = [
                    float(v)
                    for v in (a, b)
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                ]
                return max(vals) if vals else None

            uq_cand_vr: float | None = None
            uq_start_vr: float | None = None
            cached_start_pre_errors = int(self.start.get("pre_errors") or 0)
            if (start_uq_errors > 0 and cand_uq_errors < start_uq_errors) or (
                cached_start_pre_errors > 0 and cand_uq_errors <= start_uq_errors
            ):
                uq_cand_vr = _eval_violation_rate(evaluation)
                uq_start_vr = _start_uq_violation_rate()
            probe_repair_floor = (
                float(self.min_probe_pass_rate)
                if (self.min_probe_pass_rate is not None and float(self.min_probe_pass_rate) > 0.0)
                else CALIBRATED_PROBE_FLOOR
            )
            eff_target_bar = _calibrated_target_probe_bar(self.min_probe_pass_rate, self.target_probe_bar)
            calibrated_bar_active = bool(
                (self.min_probe_pass_rate is not None and float(self.min_probe_pass_rate) > 0.0)
                or (self.target_probe_bar is not None and float(self.target_probe_bar) > 0.0)
            )
            _probe_relaxable_gates = frozenset({"overall_gain_below_margin", "horizon_loss_above_cap"})

            def _maybe_fetch_repair_probes(
                sel_result: Mapping[str, Any],
                *,
                two_fold_prelim: bool = False,
            ) -> dict[str, Any] | None:
                if (
                    cand_probes is not None
                    or program is None
                    or not digest
                    or not getattr(self.bench.task, "probes", None)
                ):
                    return None
                raw_fg = sel_result.get("failed_gates")
                fg_set = (
                    {str(g) for g in raw_fg if g}
                    if isinstance(raw_fg, (list, tuple)) and raw_fg
                    else ({str(sel_result.get("reason"))} if sel_result.get("reason") else set())
                )
                if not fg_set or not fg_set.issubset(_probe_relaxable_gates):
                    return None
                s_uq_v = self.start["evaluation"].score()
                c_uq_v = evaluation.score()
                sp_r = _probe_pass_rate(start_probes)
                if (
                    math.isfinite(s_uq_v)
                    and math.isfinite(c_uq_v)
                    and s_uq_v > STRONG_START_FLOOR
                    and sp_r is not None
                ):
                    hint_pr = _probe_pass_rate(fast_probe_hint)
                    hint_triggers_upgrade = bool(
                        hint_pr is not None
                        and sp_r + 1e-9 < eff_target_bar
                        and (hint_pr - sp_r) + 1e-9 >= PROBE_FIX_MIN_GAIN
                    )
                    in_floor_band = (
                        sp_r + 1e-9 < probe_repair_floor
                        and (c_uq_v - s_uq_v) + SCORE_TOLERANCE >= -PROBE_REPAIR_SKILL_TOL
                    )
                    in_bar_band = (
                        calibrated_bar_active
                        and sp_r + 1e-9 < eff_target_bar
                        and (c_uq_v - s_uq_v) + SCORE_TOLERANCE >= -PROBE_BAR_REPAIR_UQ_TOL
                    )
                    in_fix_band = (
                        sp_r + 1e-9 < eff_target_bar
                        and sp_r <= 1.0 - PROBE_FIX_MIN_GAIN + 1e-9
                        and (c_uq_v - s_uq_v) >= (-SCORE_TOLERANCE if two_fold_prelim else SCORE_TOLERANCE)
                    )
                    in_ac_fix_band = (
                        sp_r + 1e-9 < eff_target_bar
                        and start_ac_rate is not None
                        and start_ac_rate + 1e-9 < 1.0
                        and (c_uq_v - s_uq_v) > SCORE_TOLERANCE
                    )
                    if hint_triggers_upgrade or in_floor_band or in_bar_band or in_fix_band or in_ac_fix_band:
                        return self._run_local_probes(
                            program,
                            digest,
                            evaluation,
                            summary,
                            cancel=cancel,
                            check_open=check_open,
                            ignore_deadline=not check_open,
                            grace_seconds=grace_seconds,
                            probe_sample_size=probe_sample_size,
                        )
                return None

            has_task_probes = bool(getattr(self.bench.task, "probes", None))
            pre_stage = calibration_pre_stage(self.bench)
            if pre_stage is None:
                if (
                    cand_probes is None
                    and digest
                    and program is not None
                    and has_task_probes
                    and start_uq_errors > 0
                    and cand_uq_errors < start_uq_errors
                ):
                    cand_probes = self._run_local_probes(
                        program,
                        digest,
                        evaluation,
                        summary,
                        cancel=cancel,
                        check_open=check_open,
                        ignore_deadline=not check_open,
                        grace_seconds=grace_seconds,
                        probe_sample_size=probe_sample_size,
                    )
                res = walk_forward_selection(
                    evaluation,
                    self.start["evaluation"],
                    pre_available=False,
                    unique_evals=unique_evals,
                    candidate_probes=cand_probes,
                    start_probes=start_probes,
                    has_task_probes=has_task_probes,
                    min_probe_pass_rate=self.min_probe_pass_rate,
                    target_probe_bar=self.target_probe_bar,
                    candidate_errors=cand_uq_errors,
                    start_errors=start_uq_errors,
                    candidate_coverage=cand_cov,
                    candidate_violation_rate=uq_cand_vr,
                    start_violation_rate=uq_start_vr,
                    max_violation_rate=max_diag_vr,
                )
                if not res["passed"]:
                    fetched_p = _maybe_fetch_repair_probes(res, two_fold_prelim=False)
                    if fetched_p is not None:
                        cand_probes = fetched_p
                        res = walk_forward_selection(
                            evaluation,
                            self.start["evaluation"],
                            pre_available=False,
                            unique_evals=unique_evals,
                            candidate_probes=cand_probes,
                            start_probes=start_probes,
                            has_task_probes=has_task_probes,
                            min_probe_pass_rate=self.min_probe_pass_rate,
                            target_probe_bar=self.target_probe_bar,
                            candidate_errors=cand_uq_errors,
                            start_errors=start_uq_errors,
                            candidate_coverage=cand_cov,
                            candidate_violation_rate=uq_cand_vr,
                            start_violation_rate=uq_start_vr,
                            max_violation_rate=max_diag_vr,
                        )
                self._record_paired_se(res)
                return True, res
            prelim_start_errors = (
                start_uq_errors + cached_start_pre_errors
                if (cached_start_pre_errors > 0 and cand_uq_errors <= start_uq_errors)
                else start_uq_errors
            )
            prelim = walk_forward_selection(
                evaluation,
                self.start["evaluation"],
                pre_available=False,
                unique_evals=unique_evals,
                candidate_probes=cand_probes,
                start_probes=start_probes,
                has_task_probes=has_task_probes,
                min_probe_pass_rate=self.min_probe_pass_rate,
                target_probe_bar=self.target_probe_bar,
                candidate_errors=cand_uq_errors,
                start_errors=prelim_start_errors,
                candidate_coverage=cand_cov,
                candidate_violation_rate=uq_cand_vr,
                start_violation_rate=uq_start_vr,
                max_violation_rate=max_diag_vr,
                _two_fold_prelim=True,
            )
            if not prelim["passed"]:
                fetched_p = _maybe_fetch_repair_probes(prelim, two_fold_prelim=True)
                if fetched_p is not None:
                    cand_probes = fetched_p
                    prelim = walk_forward_selection(
                        evaluation,
                        self.start["evaluation"],
                        pre_available=False,
                        unique_evals=unique_evals,
                        candidate_probes=cand_probes,
                        start_probes=start_probes,
                        has_task_probes=has_task_probes,
                        min_probe_pass_rate=self.min_probe_pass_rate,
                        target_probe_bar=self.target_probe_bar,
                        candidate_errors=cand_uq_errors,
                        start_errors=prelim_start_errors,
                        candidate_coverage=cand_cov,
                        candidate_violation_rate=uq_cand_vr,
                        start_violation_rate=uq_start_vr,
                        max_violation_rate=max_diag_vr,
                        _two_fold_prelim=True,
                    )
            self._record_paired_se(prelim)
            if not prelim["passed"]:
                return True, {**prelim, "passed": False, "pre_available": True}
            pre_start_kw = _filter_optional_kwargs(
                self._start_pre_evaluation, {"grace_seconds": grace_seconds}
            )
            start_pre = self._start_pre_evaluation(cancel=cancel, check_open=check_open, **pre_start_kw)
            if start_pre is None or program is None:
                start_pre_broken = bool(
                    getattr(self, "_start_pre_unhealthy", False)
                    or (isinstance(self.start, Mapping) and self.start.get("pre_unhealthy"))
                )
                if start_pre_broken and program is not None:
                    stage_grace_kw = _filter_optional_kwargs(self._judge_stage, {"grace_seconds": grace_seconds})
                    pre_report, cand_pre, _ = self._judge_stage(
                        program, digest, PRE_LOCAL_STAGE, cancel=cancel, check_open=check_open, **stage_grace_kw
                    )
                    if not _healthy(pre_report):
                        unverified = walk_forward_selection(
                            evaluation,
                            self.start["evaluation"],
                            candidate_pre=None,
                            start_pre=None,
                            pre_available=True,
                            pre_invalid=True,
                            pre_report=pre_report,
                            unique_evals=unique_evals,
                        )
                        return True, {
                            **unverified,
                            "passed": False,
                            "reason": "pre_fold_invalid",
                            "start_pre_unhealthy": True,
                            **_pre_invalid_diagnostics(pre_report),
                        }
                    cand_pre_score = cand_pre.score()
                    start_loc_score = self._start_local_score()
                    pre_floor = min(-0.05, (start_loc_score - 0.10) if start_loc_score is not None else -0.05)
                    if not math.isfinite(cand_pre_score) or cand_pre_score < pre_floor:
                        unverified = walk_forward_selection(
                            evaluation,
                            self.start["evaluation"],
                            candidate_pre=None,
                            start_pre=None,
                            pre_available=True,
                            pre_invalid=True,
                            unique_evals=unique_evals,
                        )
                        return True, {
                            **unverified,
                            "passed": False,
                            "reason": "pre_fold_regression",
                            "start_pre_unhealthy": True,
                            "pre_score": round(cand_pre_score, 4) if math.isfinite(cand_pre_score) else None,
                            "pre_floor": round(pre_floor, 4),
                        }
                    res = walk_forward_selection(
                        evaluation,
                        self.start["evaluation"],
                        pre_available=False,
                        unique_evals=unique_evals,
                        candidate_probes=cand_probes,
                        start_probes=start_probes,
                        has_task_probes=has_task_probes,
                        min_probe_pass_rate=self.min_probe_pass_rate,
                        target_probe_bar=self.target_probe_bar,
                    )
                    res = {
                        **res,
                        "start_pre_unhealthy": True,
                        "pre_available": True,
                        "pre_score": round(cand_pre_score, 4),
                        "walk_forward_score": round(0.5 * (evaluation.score() + cand_pre_score), 6),
                    }
                    self._record_paired_se(res)
                    return True, res
                unverified = walk_forward_selection(
                    evaluation,
                    self.start["evaluation"],
                    candidate_pre=None,
                    start_pre=None,
                    pre_available=True,
                    pre_invalid=True,
                    unique_evals=unique_evals,
                )
                return True, {
                    **unverified,
                    "passed": False,
                    "reason": "pre_fold_unavailable",
                    "pre_retryable": True,
                }
            stage_grace_kw = _filter_optional_kwargs(self._judge_stage, {"grace_seconds": grace_seconds})
            pre_report, cand_pre, _ = self._judge_stage(
                program, digest, PRE_LOCAL_STAGE, cancel=cancel, check_open=check_open, **stage_grace_kw
            )
            start_pre_errors = int(self.start.get("pre_errors") or 0)
            cand_pre_errors = _count_report_errors(pre_report)
            total_start_errors = start_uq_errors + start_pre_errors
            if cand_uq_errors <= start_uq_errors and cand_pre_errors <= start_pre_errors:
                total_cand_errors = cand_uq_errors + cand_pre_errors
            else:
                # Introducing any new error on either fold disqualifies error-elimination tie-break.
                total_cand_errors = max(total_start_errors, cand_uq_errors + cand_pre_errors)
            wf_err_reduced = bool(total_start_errors > 0 and total_cand_errors < total_start_errors)
            wf_cand_vr = uq_cand_vr
            wf_start_vr = uq_start_vr
            if wf_err_reduced and _healthy(pre_report):
                if wf_cand_vr is None:
                    wf_cand_vr = _eval_violation_rate(evaluation)
                if wf_start_vr is None:
                    wf_start_vr = _start_uq_violation_rate()
                wf_cand_vr = _combine_vr(wf_cand_vr, _eval_violation_rate(cand_pre))
                if "pre_diagnostic_violation_rate" in self.start:
                    start_pre_vr = self.start["pre_diagnostic_violation_rate"]
                else:
                    start_pre_vr = _eval_violation_rate(start_pre)
                    self.start["pre_diagnostic_violation_rate"] = start_pre_vr
                wf_start_vr = _combine_vr(wf_start_vr, start_pre_vr)
            if (
                cand_probes is None
                and digest
                and has_task_probes
                and _healthy(pre_report)
            ):
                s_uq_val = self.start["evaluation"].score()
                s_pre_val = start_pre.score()
                c_uq_val = evaluation.score()
                c_pre_val = cand_pre.score()
                sp_rate = _probe_pass_rate(start_probes)
                hint_rate = _probe_pass_rate(fast_probe_hint)
                pre_degen_info = _assess_pre_fold_degeneracy(cand_pre, start_pre)
                eff_uq_w = float(pre_degen_info.get("uq_weight", 0.5))
                eff_pre_w = float(pre_degen_info.get("pre_weight", 0.5))
                wf_val = eff_uq_w * (c_uq_val - s_uq_val) + eff_pre_w * (c_pre_val - s_pre_val)
                need_probe_check = bool(
                    self.require_probes
                    or pre_degen_info.get("degenerate")
                    or wf_err_reduced
                    or (
                        math.isfinite(s_uq_val)
                        and math.isfinite(s_pre_val)
                        and math.isfinite(c_uq_val)
                        and math.isfinite(c_pre_val)
                        and (
                            (s_uq_val <= NAIVE_START_SCORE_THRESHOLD and s_pre_val <= NAIVE_START_SCORE_THRESHOLD)
                            or (
                                sp_rate is not None
                                and sp_rate + 1e-9 < probe_repair_floor
                                and s_pre_val <= NAIVE_START_SCORE_THRESHOLD
                                and c_pre_val < s_pre_val
                            )
                            or (
                                s_uq_val > STRONG_START_FLOOR
                                and sp_rate is not None
                                and (
                                    (
                                        hint_rate is not None
                                        and sp_rate + 1e-9 < eff_target_bar
                                        and (hint_rate - sp_rate) + 1e-9 >= PROBE_FIX_MIN_GAIN
                                    )
                                    or (
                                        sp_rate + 1e-9 < eff_target_bar
                                        and sp_rate <= 1.0 - PROBE_FIX_MIN_GAIN + 1e-9
                                        and wf_val > 0.0
                                    )
                                    or (
                                        sp_rate + 1e-9 < probe_repair_floor
                                        and (c_uq_val - s_uq_val) + SCORE_TOLERANCE >= -PROBE_REPAIR_SKILL_TOL
                                        and wf_val + SCORE_TOLERANCE >= -PROBE_REPAIR_SKILL_TOL
                                    )
                                    or (
                                        calibrated_bar_active
                                        and sp_rate + 1e-9 < eff_target_bar
                                        and (c_uq_val - s_uq_val) + SCORE_TOLERANCE >= -PROBE_BAR_REPAIR_UQ_TOL
                                        and wf_val + SCORE_TOLERANCE >= -PROBE_BAR_REPAIR_WF_TOL
                                    )
                                    or (
                                        sp_rate + 1e-9 < eff_target_bar
                                        and start_ac_rate is not None
                                        and start_ac_rate + 1e-9 < 1.0
                                        and (c_uq_val - s_uq_val) > SCORE_TOLERANCE
                                    )
                                )
                            )
                        )
                    )
                )
                if need_probe_check:
                    cand_probes = self._run_local_probes(
                        program,
                        digest,
                        evaluation,
                        summary,
                        cancel=cancel,
                        check_open=check_open,
                        ignore_deadline=not check_open,
                        grace_seconds=grace_seconds,
                        probe_sample_size=probe_sample_size,
                    )
            res = walk_forward_selection(
                evaluation,
                self.start["evaluation"],
                candidate_pre=cand_pre if _healthy(pre_report) else None,
                start_pre=start_pre,
                pre_available=True,
                pre_invalid=not _healthy(pre_report),
                pre_report=pre_report,
                unique_evals=unique_evals,
                candidate_probes=cand_probes,
                start_probes=start_probes,
                has_task_probes=has_task_probes,
                min_probe_pass_rate=self.min_probe_pass_rate,
                target_probe_bar=self.target_probe_bar,
                candidate_errors=total_cand_errors,
                start_errors=total_start_errors,
                candidate_coverage=cand_cov,
                candidate_violation_rate=wf_cand_vr,
                start_violation_rate=wf_start_vr,
                max_violation_rate=max_diag_vr,
            )
            self._record_paired_se(res)
            return True, res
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
        """Best passing ``evaluate_local`` snapshot saved as an auto-ratchet safety net on timeout.

        Selected transitively across all passing evaluations (order-independent) rather than pairwise.
        """

        with self._lock:
            passing = list(getattr(self, "_passing_evals", ()))
            fallback = self._best_passing_eval
        if passing:
            picked = self._select_best_passing(passing, prefer_last_single_window=False)
            return dict(picked) if picked is not None else None
        return dict(fallback) if fallback is not None else None

    def _has_nontrivial_start(self) -> bool:
        """Whether start is healthy AND strictly above naive persistence (> NON_TRIVIAL_START_SCORE)."""

        if self.start is None or not self.start.get("healthy"):
            return False
        score = self._start_local_score()
        return score is not None and score > NON_TRIVIAL_START_SCORE

    def _item_scores(self, item: Mapping[str, Any]) -> tuple[float, float, float, int]:
        sel = item["local_selection"]
        cand_score = float(sel["candidate_score"])
        wf_score = (
            float(sel.get("walk_forward_score", cand_score))
            if self.selection_policy == WALK_FORWARD_SELECTION
            else cand_score
        )
        raw_pr = sel.get("probe_pass_rate")
        if isinstance(raw_pr, (int, float)) and not isinstance(raw_pr, bool) and math.isfinite(float(raw_pr)):
            pr = float(raw_pr)
        else:
            parsed = _probe_pass_rate(item.get("probes"))
            pr = float(parsed) if parsed is not None else -1.0
        if sel.get("local_stage_empty") and "pre_score" not in sel:
            return wf_score, cand_score, pr, int(item["n"])
        return wf_score, cand_score, pr, -int(item["n"])

    def _rank_key(self, item: dict[str, Any]) -> _SubmissionRankKey:
        wf_score, cand_score, pr, neg_n = self._item_scores(item)
        return _SubmissionRankKey(wf_score, cand_score, pr, neg_n)

    def replaces_start(self, item: dict[str, Any]) -> bool:
        """Whether the submission passed the replacement policy at the time of its local check."""

        return bool(item["local_selection"]["passed"])

    def scored_text(self) -> str:
        """Which program would be scored now, in words for the agent."""

        final = self.final()
        if final is not None:
            sel = final.get("local_selection") or {}
            if sel.get("local_stage_empty"):
                pre_s = sel.get("pre_score")
                pre_txt = f"，前折 {float(pre_s):+.4f}" if isinstance(pre_s, (int, float)) else ""
                return f"第 {final['n']} 次提交（local_stage_empty，已通过语法/运行/有限性校验{pre_txt}）"
            score = final["local"]["score"]
            gain = "" if self.start is None else f"，相对起始程序 {score - self.start['local']['score']:+.4f}"
            wf = sel.get("walk_forward_delta")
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
        has_healthy_start = bool(self.start is not None and self.start.get("healthy"))
        start_score = self._start_local_score() if has_healthy_start else None
        has_valid_start = self._has_nontrivial_start()
        custom = self.root / "harness" / "hooks" / "rescue.md"
        if custom.is_file() and not custom.is_symlink():
            try:
                text = custom.read_text(encoding="utf-8", errors="replace").strip()[:1500]
                if text:
                    if has_valid_start and start_score is not None:
                        anchor = (
                            f"（注：当前存在有效非朴素起始模板保底（本地 {start_score:+.4f}），"
                            "未替换时默认按起始模板评分，不会记 0 分。）\n"
                        )
                    elif has_healthy_start:
                        score_txt = f"（本地 {start_score:+.4f}）" if start_score is not None else ""
                        anchor = (
                            f"（警告：当前起始模板为朴素/低分基线{score_txt}，"
                            "若未提交合格方案，回退至起始模板得分将接近 0 分！"
                            "请优先将双折 walk_forward 为正且通过探针的最佳已验证模型提交锁定。）\n"
                        )
                    else:
                        anchor = ""
                    return f"[预算告急救援 · 剩 {left / 60:.1f} 分钟]\n{anchor}{text}"
            except OSError:
                pass
        has_task_probes = bool(getattr(getattr(self.bench, "task", None), "probes", None))
        submit_cache_note = (
            f"复用本地得分缓存，但会补跑完整 {LOCAL_SUBMIT_PROBE_SAMPLE_SIZE}-样本反事实探针校验，"
            "请预留少量时间提前 submit"
            if (has_task_probes and LOCAL_SUBMIT_PROBE_SAMPLE_SIZE > LOCAL_EVAL_PROBE_SAMPLE_SIZE)
            else "复用缓存、零额外耗时"
        )
        if has_valid_start and start_score is not None:
            return (
                f"[预算告急救援 · 剩 {left / 60:.1f} 分钟] 尚无通过替换条件的合格提交"
                f"（当前自动保底使用起始模板，本地 {start_score:+.4f}，不会记 0 分）。"
                "请立即停止开放式探索：若工作区有尚未检验的潜力改动，先调一次 evaluate_local 确认，"
                f"仅当 local_selection.passed 为 true 时立即 submit 锁定（{submit_cache_note}）；"
                "未过替换门槛切勿额外调用 submit，直接用 note 记录关键多窗结果与死路"
                "（evaluate_local 快照已自动归档供提取），"
                "并立即写出中文最终回复。"
            )
        if has_healthy_start:
            score_txt = f"（本地 {start_score:+.4f}）" if start_score is not None else ""
            return (
                f"[预算告急救援 · 剩 {left / 60:.1f} 分钟] 尚无合格提交，"
                f"且当前起始模板仅为朴素/近零基线{score_txt}——若不提交，回退到起始模板将只得约 0 分！"
                "请立即停止开放式探索：优先恢复你已验证、双折 walk_forward 为正且通过本地反事实探针的最佳模型，"
                f"调用 evaluate_local 确认覆盖率与替换条件后立刻 submit 锁定（{submit_cache_note}）；"
                "切勿空手退出回退到 ~0.0 朴素基线。锁定后用 note 记录要点并写出中文最终回复。"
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
            task_id=getattr(getattr(self.bench, "task", None), "id", None),
        )
        hook = self.root / "harness" / "hooks" / "audit_submission.py"
        hook_error: str | None = None
        audit_mods = [m for m in self._modules if m.is_audit_rule]
        enriched_sel: dict[str, Any] | None = None
        if (hook.is_file() and not hook.is_symlink()) or audit_mods:
            final = self.final()
            enriched_sel = {
                **selection,
                "has_valid_start": self._has_nontrivial_start(),
                "has_healthy_start": bool(self.start is not None and self.start.get("healthy")),
                "start_local_score": self._start_local_score(),
                "scored_now": final["n"] if final is not None else ("start" if self.start is not None else None),
                "evaluations_count": self.evaluations,
                "unique_evaluations": len(self._unique_eval_digests),
            }
        if hook.is_file() and not hook.is_symlink() and enriched_sel is not None:
            extra, error = run_audit_hook(hook, self.runtime, summary=summary, selection=enriched_sel, program=program)
            if extra:
                self.hook_fired = True
                warnings.extend(extra)
            elif error and not error.startswith("audit hook skipped:"):
                hook_error = error
        if audit_mods and self._harness_modules_dir is not None and enriched_sel is not None:
            prog_files = _read_program_texts(program)
            mod_warnings, mod_errors = run_audit_rule_modules(
                self._harness_modules_dir,
                self.runtime,
                summary=summary,
                selection=enriched_sel,
                files=prog_files,
            )
            with self._lock:
                for am in audit_mods:
                    self._module_calls[am.id] = self._module_calls.get(am.id, 0) + 1
                for err in mod_errors:
                    for am in audit_mods:
                        if err.startswith(f"modules/{am.id}:"):
                            self._module_errors[am.id] = self._module_errors.get(am.id, 0) + 1
            if mod_warnings:
                self.hook_fired = True
                warnings.extend(mod_warnings)
            if mod_errors and hook_error is None:
                filtered_errs = [e for e in mod_errors if not e.startswith("audit_rule modules skipped:")]
                if filtered_errs:
                    hook_error = "; ".join(filtered_errs[:3])
        return warnings[:HOOK_MAX_WARNINGS], hook_error

    def _zero_eval_checkpoint_notice(self) -> str | None:
        """Mid-episode checkpoint when >50% of wall budget is spent with 0 local evaluations."""

        if self.final() is not None or self.kept_start is not None or self.evaluations > 0:
            return None
        if not self.budget_minutes or self.budget_minutes <= 0:
            return None
        budget_s = float(self.budget_minutes) * 60.0
        left = self._current_deadline() - clock.now()
        rescue_win = min(RESCUE_MAX_SECONDS, RESCUE_SHARE * budget_s)
        if left <= rescue_win or left >= 0.50 * budget_s:
            return None
        free_evals = self._ladder_free_evals()
        can_keep = self.can_zero_eval_keep_start()
        start_score = self._start_local_score()
        if can_keep and start_score is not None:
            return (
                f"[中段检查点 · 已过半程，剩 {left / 60:.1f} 分钟] 仍未调用过 evaluate_local"
                f"（前 {free_evals} 次不同代码检验免费、无 Ladder 抬升；起始模板本地 {start_score:+.4f}）。"
                "请立即将最有把握的改动调用 evaluate_local 核验真实双折与反事实探针；"
                "若多窗离线实验已充分证实无法超越当前强起始模板，可直接调用 keep_start(reason) 干净收尾。"
            )
        return (
            f"[中段检查点 · 已过半程，剩 {left / 60:.1f} 分钟] 仍未调用过 evaluate_local"
            f"（前 {free_evals} 次不同代码检验免费、无 Ladder 抬升），且当前起始模板未达到 0-eval keep_start 门槛。"
            "请停止纯离线 bash 探索，立即将第一版干净有效模型提交给 evaluate_local 检验，"
            "通过替换门槛后立刻 submit 锁定保底里程碑。"
        )

    def _token_budget_notice(self) -> str | None:
        """Surface metered token-budget pressure once remaining tokens drop to <=25%."""

        usage = self.usage()
        if not isinstance(usage, Mapping):
            return None
        used = usage.get("tokens_used")
        left = usage.get("tokens_left")
        if (
            not isinstance(used, int)
            or isinstance(used, bool)
            or not isinstance(left, int)
            or isinstance(left, bool)
            or used < 0
            or left < 0
            or (used + left) <= 0
        ):
            return None
        total = used + left
        ratio_left = float(left) / float(total)
        if ratio_left > 0.25:
            return None
        if self.final() is not None:
            return (
                f"[Token 预算提醒 · 剩余 {ratio_left:.0%}，剩 {self._minutes_left():.1f} 分钟] "
                f"已锁定合格提交（{self.scored_text()}），耗尽 Token 将立即终止，请尽快收尾写 note 与最终回复。"
            )
        return (
            f"[Token 预算提醒 · 剩余 {ratio_left:.0%}，剩 {self._minutes_left():.1f} 分钟] "
            f"尚无合格提交（已做 {self.evaluations} 次 evaluate_local）；耗尽 Token 将立即拒绝调用且不触发自动兜底，"
            "请尽快调用 evaluate_local 并 submit 锁定（或调用 keep_start 干净收尾）。"
        )

    def task_info(self) -> dict[str, Any]:
        best, final = self.best_local(), self.final()
        rescue = self._pacing_notice()
        wrap_up = self._wrap_up_notice()
        zero_eval_cp = None if rescue else self._zero_eval_checkpoint_notice()
        token_warn = self._token_budget_notice()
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
            "kept_start": self.kept_start is not None,
            **({"se_uq_paired": round(self.last_se_uq_paired, 6)} if self.last_se_uq_paired is not None else {}),
            **({"budget_rescue": rescue} if rescue else {}),
            **({"wrap_up_notice": wrap_up} if wrap_up else {}),
            **({"zero_eval_checkpoint": zero_eval_cp} if zero_eval_cp else {}),
            **({"token_budget_warning": token_warn} if token_warn else {}),
        }

    def evaluate_local(self) -> dict[str, Any]:
        eval_t0 = time.monotonic()
        eval_kw: dict[str, Any] = (
            {"probe_sample_size": LOCAL_EVAL_PROBE_SAMPLE_SIZE}
            if _accepts_kwarg(self._run_local_with_eval, "probe_sample_size")
            else {}
        )
        number, digest, program, summary, accepted, selection, evaluation = self._run_local_with_eval(
            "evals", **eval_kw
        )
        probe_t0 = time.monotonic()
        probe_kw: dict[str, Any] = (
            {"probe_sample_size": LOCAL_EVAL_PROBE_SAMPLE_SIZE}
            if _accepts_kwarg(self._run_local_probes, "probe_sample_size")
            else {}
        )
        local_probes = self._run_local_probes(
            program,
            digest,
            evaluation,
            summary,
            **probe_kw,
        )
        probe_elapsed = max(0.0, time.monotonic() - probe_t0)
        eval_elapsed = max(0.0, time.monotonic() - eval_t0)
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
                    "probe_sample_size": LOCAL_EVAL_PROBE_SAMPLE_SIZE,
                    "probe_tier": "fast_eval",
                    **({"probes": local_probes} if local_probes is not None else {}),
                }
                self._passing_evals.append(cand)
                self._best_passing_eval = self._select_best_passing(
                    self._passing_evals,
                    prefer_last_single_window=False,
                )
            unique_evals = len(self._unique_eval_digests)
        audit_warnings, hook_error = self._audit_submission(program, digest, summary, selection)
        if probe_guard_warn:
            audit_warnings = [probe_guard_warn, *audit_warnings][:HOOK_MAX_WARNINGS]
        has_task_probes = bool(
            getattr(getattr(self, "bench", None), "task", None) and getattr(self.bench.task, "probes", None)
        )
        submit_probe_rt_est = estimate_submit_probe_runtime_warning(
            summary,
            self.limits,
            has_task_probes=has_task_probes,
            probe_wall_seconds=(probe_elapsed if probe_elapsed >= 1.0 else None),
            eval_wall_seconds=(eval_elapsed if eval_elapsed >= 1.0 else None),
            left_seconds=max(0.0, self._current_deadline() + float(self.grace_seconds or 0.0) - clock.now()),
        )
        if submit_probe_rt_est is not None:
            audit_warnings = [submit_probe_rt_est["warning"], *audit_warnings][:HOOK_MAX_WARNINGS]
        if isinstance(local_probes, Mapping) and local_probes.get("failed_probes"):
            pr = local_probes.get("pass_rate")
            pr_txt = f"{float(pr):.1%}" if isinstance(pr, (int, float)) else "?"

            def _fmt_failed_probe(fp: Mapping[str, Any]) -> str:
                exp_s = fp.get("expected_sign")
                obs_s = fp.get("observed_sign")
                exp_txt = f"{int(exp_s):+d}" if isinstance(exp_s, int) and not isinstance(exp_s, bool) else "?"
                obs_txt = f"{int(obs_s):+d}" if isinstance(obs_s, int) and not isinstance(obs_s, bool) else "NaN"
                extras: list[str] = []
                comp = fp.get("compliance_rate")
                if isinstance(comp, (int, float)) and not isinstance(comp, bool) and math.isfinite(float(comp)):
                    extras.append(f"合规率 {float(comp):.0%}")
                act_med = fp.get("active_median_delta")
                med = (
                    act_med
                    if isinstance(act_med, (int, float))
                    and not isinstance(act_med, bool)
                    and math.isfinite(float(act_med))
                    else fp.get("median_delta")
                )
                if isinstance(med, (int, float)) and not isinstance(med, bool) and math.isfinite(float(med)):
                    extras.append(f"中位Δ={float(med):+.4g}")
                fh = fp.get("failed_horizons")
                if isinstance(fh, list) and fh:
                    extras.append("失败步 h=" + ",".join(str(x) for x in fh[:6]))
                reason = str(fp.get("reason") or "").strip()
                if reason and reason != "ok":
                    extras.append(reason)
                fhr = fp.get("failed_horizon_reasons")
                if isinstance(fhr, Mapping) and fhr:
                    def _h_sort_key(item: tuple[Any, Any]) -> tuple[int, str]:
                        ks = str(item[0]).strip()
                        return (int(ks), ks) if ks.isdigit() else (10**9, ks)

                    fhr_parts = [
                        f"h={str(hk).strip()}:{str(hv).strip()}"
                        for hk, hv in sorted(fhr.items(), key=_h_sort_key)
                        if str(hk).strip() and str(hv).strip() and str(hv).strip() != "ok"
                    ][:6]
                    if fhr_parts:
                        extras.append("分步原因 " + ",".join(fhr_parts))
                pms_fp = fp.get("past_missing_share")
                if (
                    isinstance(pms_fp, (int, float))
                    and not isinstance(pms_fp, bool)
                    and math.isfinite(float(pms_fp))
                    and float(pms_fp) >= 0.25
                ):
                    extras.append(f"past缺失 {float(pms_fp):.0%}")
                extra_txt = ("，" + " / ".join(extras)) if extras else ""
                rel_label = str(fp.get("relation") or fp.get("name") or "").strip() or "?"
                return f"{rel_label}（期望 {exp_txt}，实测 {obs_txt}{extra_txt}）"

            details = "；".join(
                _fmt_failed_probe(fp) for fp in (local_probes.get("failed_probes") or ())[:3]
            )
            first_hint = next(
                (
                    str(h.get("diagnostic_hint") or "").strip()
                    for h in (local_probes.get("probe_diagnostic_hints") or ())
                    if isinstance(h, Mapping) and str(h.get("diagnostic_hint") or "").strip()
                ),
                "",
            )
            hint_suffix = f" 诊断提示：{first_hint[:240]}" if first_hint else ""
            audit_warnings = [
                *audit_warnings,
                f"本地反事实探针通过 {local_probes.get('passed')}/{local_probes.get('evaluated')} ({pr_txt})，"
                f"失败项：{details}。请检查已知未来控制特征与符号方向。{hint_suffix}",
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
                                         "probe_sample_size": LOCAL_EVAL_PROBE_SAMPLE_SIZE,
                                         "probe_tier": "fast_eval",
                                         **({"probes": local_probes} if local_probes is not None else {}),
                                         **(
                                             {"submit_probe_runtime_estimate": submit_probe_rt_est}
                                             if submit_probe_rt_est is not None
                                             else {}
                                         ),
                                         **({"audit_warnings": audit_warnings} if audit_warnings else {}),
                                         **({"hook_error": hook_error} if hook_error else {})})
        return {"digest": digest[:12], "minutes_left": self._minutes_left(), "local_selection": selection,
                "probe_sample_size": LOCAL_EVAL_PROBE_SAMPLE_SIZE, "probe_tier": "fast_eval", **summary,
                **({"probes": local_probes} if local_probes is not None else {}),
                **({"submit_probe_runtime_warning": submit_probe_rt_est["warning"],
                    "submit_probe_runtime_estimate": submit_probe_rt_est} if submit_probe_rt_est is not None else {}),
                **({"audit_warnings": audit_warnings} if audit_warnings else {}),
                **({"budget_rescue": rescue} if rescue else {}),
                **({"wrap_up_notice": wrap_up} if wrap_up else {})}

    def submit(self, note: str = "") -> dict[str, Any]:
        run_local_kw: dict[str, Any] = (
            {"probe_sample_size": LOCAL_SUBMIT_PROBE_SAMPLE_SIZE}
            if _accepts_kwarg(self._run_local, "probe_sample_size")
            else {}
        )
        number, digest, program, summary, accepted, selection = self._run_local(
            "submissions", **run_local_kw
        )
        with self._lock:
            inline_hit = _lookup_probe_cache(
                self._inline_probe_results, digest, LOCAL_SUBMIT_PROBE_SAMPLE_SIZE, pop=True
            )
            inline_st = str((inline_hit or {}).get("status") or "").strip().lower()
            cached_probes = (
                copy.deepcopy(inline_hit)
                if (inline_hit is not None and (not _is_transient_local_probe(inline_hit) or inline_st == "error"))
                else copy.deepcopy(
                    _lookup_probe_cache(self._local_probe_cache, digest, LOCAL_SUBMIT_PROBE_SAMPLE_SIZE)
                )
            )
            cached_eval_entry = self._local_cache.get((digest, LOCAL_STAGE))
            evaluation = cached_eval_entry[1] if cached_eval_entry is not None else None
        has_task_probes = bool(
            getattr(getattr(getattr(self, "bench", None), "task", None), "probes", None)
        )
        if (
            cached_probes is None
            and (self.require_probes or has_task_probes)
            and accepted
            and selection.get("passed")
        ):
            cached_probes = self._run_local_probes(
                program,
                digest,
                evaluation,
                summary,
                grace_seconds=self.grace_seconds,
                probe_sample_size=LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
            )
        selection, probe_guard_warn = self._apply_local_probe_guard(
            selection, cached_probes, accepted=accepted, grace_seconds=self.grace_seconds
        )
        record = {"n": number, "digest": digest, "program": str(program), "accepted": accepted,
                  "note": str(note)[:4000], "at": time.time(), "local": summary, "local_selection": selection,
                  "probe_sample_size": LOCAL_SUBMIT_PROBE_SAMPLE_SIZE, "probe_tier": "submit_full",
                  **({"probes": cached_probes} if cached_probes is not None else {})}
        self._record(self.submissions, record)
        replaces = self.replaces_start(record)
        if replaces:
            with self._lock:
                self.kept_start = None
        audit_warnings, hook_error = self._audit_submission(program, digest, summary, selection)
        if probe_guard_warn:
            audit_warnings = [probe_guard_warn, *audit_warnings][:HOOK_MAX_WARNINGS]
        rescue = self._pacing_notice()
        wrap_up = self._wrap_up_notice()
        self.event("episode_submitted", {**{key: record[key] for key in ("n", "digest", "accepted", "note", "local",
                                                                        "local_selection", "probe_sample_size",
                                                                        "probe_tier")},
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
                diag_bits: list[str] = []
                if selection.get("pre_status"):
                    diag_bits.append(f"status={selection['pre_status']}")
                if selection.get("pre_coverage") is not None:
                    diag_bits.append(f"coverage={selection['pre_coverage']}")
                if selection.get("pre_origins") is not None:
                    diag_bits.append(f"origins={selection['pre_origins']}")
                if selection.get("pre_error"):
                    diag_bits.append(f"error={str(selection['pre_error'])[:160]}")
                diag_txt = f"（{', '.join(diag_bits)}）" if diag_bits else "（可能超时或异常）"
                detail = f"：候选程序在更早拟合折前滚检验未通过完整性检查{diag_txt}"
            elif reason == "pre_fold_unavailable":
                detail = "：起始程序在更早拟合折前滚检验暂时失败（可重试），无法完成双折校验"
            elif reason == "pre_fold_regression" and isinstance(selection.get("pre_delta"), (int, float)):
                detail = (f"：近期窗口 {gain:+.4f}，但更早拟合折前滚检验 {selection['pre_delta']:+.4f}"
                          "（发生跨时间段退化，疑似过拟合近期窗口）")
            elif reason == "pre_fold_regression" and selection.get("start_pre_unhealthy"):
                ps = selection.get("pre_score")
                pf = selection.get("pre_floor")
                ps_txt = f"{float(ps):+.4f}" if isinstance(ps, (int, float)) else "NaN"
                pf_txt = f"{float(pf):+.4f}" if isinstance(pf, (int, float)) else "-0.0500"
                detail = (
                    f"：起始程序前折不可用时，候选在更早拟合折得分 {ps_txt} 低于安全底线 {pf_txt}"
                    "（疑似在历史时段退化，请先修复跨时段稳定性）"
                )
            elif reason == "horizon_loss_above_cap":
                eff_h_cap = selection.get(
                    "tripped_horizon_cap", selection.get("effective_horizon_loss_cap", WALK_FORWARD_HORIZON_CAP)
                )
                tripped_h = selection.get("tripped_horizon")
                tripped_d = selection.get("tripped_horizon_delta")
                if tripped_h is not None and isinstance(tripped_d, (int, float)):
                    detail = f"：单时距 h={tripped_h} 退化 {float(tripped_d):+.4f} 超过上限 {float(eff_h_cap):g}"
                else:
                    detail = f"：单时距退化超过上限 {eff_h_cap:g}"
            elif reason == "walk_forward_gain_below_margin" and isinstance(
                selection.get("walk_forward_delta"), (int, float)
            ):
                detail = (f"：双折平均增益 {selection['walk_forward_delta']:+.4f}，"
                          f"至少需要 {eff_mean_margin:g}")
            elif reason == "probe_below_required_floor":
                c_pr = selection.get("probe_pass_rate")
                req_pr = selection.get("required_probe_pass_rate")
                if isinstance(c_pr, (int, float)) and isinstance(req_pr, (int, float)):
                    detail = f"：本地反事实探针未达到最低要求（{c_pr:.1%} < {req_pr:.1%}）"
                else:
                    detail = "：本地反事实探针未达到最低要求"
            elif reason == "probe_regression_above_cap":
                c_pr = selection.get("probe_pass_rate")
                s_pr = selection.get("start_probe_pass_rate")
                if isinstance(c_pr, (int, float)) and isinstance(s_pr, (int, float)):
                    detail = f"：本地反事实探针较起始模板大幅退步（{s_pr:.1%} -> {c_pr:.1%}）"
                else:
                    detail = "：本地反事实探针较起始模板大幅退步"
            elif reason == "probe_invariance_regression":
                bad_inv = selection.get("regressed_invariance_probes")
                inv_txt = (
                    f"（{', '.join(str(x) for x in bad_inv[:4])}）"
                    if isinstance(bad_inv, list) and bad_inv
                    else ""
                )
                detail = f"：本地中性/不变性反事实探针发生零容忍退步{inv_txt}，起始模板已通过的中性约束不可破坏"
            elif reason == "probe_active_control_regression":
                c_ac = selection.get("active_control_pass_rate")
                s_ac = selection.get("start_active_control_pass_rate")
                if isinstance(c_ac, (int, float)) and isinstance(s_ac, (int, float)):
                    detail = f"：本地主动控制方向探针退步（active_control {s_ac:.1%} -> {c_ac:.1%}）"
                else:
                    detail = "：本地主动控制方向探针较起始模板退步"
            elif reason == "probe_unverified_low_budget":
                detail = "：剩余预算不足未能完成本地反事实探针校验，require_probes 门控拦截替换"
            elif reason == "recovery_score_below_floor":
                sf = selection.get("score_floor", RECOVERY_SCORE_FLOOR)
                detail = f"：恢复无效起始模板时，候选本地得分低于安全底线 {float(sf):+.4f}"
            elif reason == "probe_below_recovery_floor":
                c_pr = selection.get("probe_pass_rate")
                req_pr = selection.get("required_probe_pass_rate")
                if isinstance(c_pr, (int, float)) and isinstance(req_pr, (int, float)):
                    detail = f"：本地反事实探针通过率 {c_pr:.1%} 低于最低要求 {req_pr:.1%}，require_probes 门控拦截替换"
                else:
                    detail = "：本地反事实探针通过率低于最低要求，require_probes 门控拦截替换"
            elif reason == "probe_eval_error":
                p_err = selection.get("probe_error")
                detail = (
                    f"：本地反事实探针执行失败（{p_err}），require_probes 门控按 fail-closed 拦截替换"
                    if p_err
                    else "：本地反事实探针执行失败，require_probes 门控按 fail-closed 拦截替换"
                )
            verdict = (
                f"【提交未通过替换门控 · 不会被用于评分（replaces_start=false）】"
                f"代码已归档但未达到本地替换条件{detail}。"
                f"现在评分用{self.scored_text()}。"
                f"请先根据失败原因修复模型并重新 evaluate_local 确认 local_selection.passed=true 后再 submit！{caution}"
            )
        selection_rejected = bool(accepted and not replaces)
        submission_status = (
            "invalid_submission"
            if not accepted
            else "accepted_replaces_start"
            if replaces
            else "rejected_does_not_replace_start"
        )
        rejection_reason = selection.get("reason") if selection_rejected else None
        rejection_warning = (
            f"WARNING: submit() did NOT pass the replacement gate (replaces_start=False, "
            f"reason={rejection_reason or 'gate_rejected'}). Scored program remains: {self.scored_text()}. "
            "Do NOT finish assuming this submission replaced the baseline; fix the issue and resubmit."
            if selection_rejected
            else None
        )
        return {"n": number, "digest": digest[:12], "minutes_left": self._minutes_left(), "accepted": accepted,
                "replaces_start": replaces, "submission_status": submission_status,
                "selection_rejected": selection_rejected, "verdict": verdict, "local_selection": selection,
                "probe_sample_size": LOCAL_SUBMIT_PROBE_SAMPLE_SIZE, "probe_tier": "submit_full", **summary,
                **({"rejection_reason": rejection_reason} if rejection_reason else {}),
                **({"rejection_warning": rejection_warning} if rejection_warning else {}),
                **({"probes": cached_probes} if cached_probes is not None else {}),
                **({"audit_warnings": audit_warnings} if audit_warnings else {}),
                **({"budget_rescue": rescue} if rescue else {}),
                **({"wrap_up_notice": wrap_up} if wrap_up else {})}

    def _item_probe_compliance(self, item: Mapping[str, Any]) -> tuple[float | None, bool, bool]:
        """Extract ``(probe_pass_rate, has_probe_error, probe_passed_flag)`` for a submission/eval record."""

        sel = item.get("local_selection") if isinstance(item.get("local_selection"), Mapping) else {}
        probes = item.get("probes") if isinstance(item.get("probes"), Mapping) else None
        sel_status = str(sel.get("probe_status") or "").strip().lower()
        p_status = str((probes or {}).get("status") or (probes or {}).get("probe_status") or "").strip().lower()
        raw_p_errors = (probes or {}).get("probe_errors")
        has_p_errors = (
            (isinstance(raw_p_errors, (int, float)) and not isinstance(raw_p_errors, bool) and float(raw_p_errors) > 0)
            or (isinstance(raw_p_errors, (list, tuple, dict, set)) and len(raw_p_errors) > 0)
            or bool((probes or {}).get("error"))
        )
        has_error = bool(
            sel.get("probe_error")
            or sel_status in ("error", "start_error", "missing")
            or p_status in ("error", "missing")
            or has_p_errors
        )
        if has_error:
            return None, True, False

        pr: float | None = None
        raw_sel_pr = sel.get("probe_pass_rate")
        if (
            isinstance(raw_sel_pr, (int, float))
            and not isinstance(raw_sel_pr, bool)
            and math.isfinite(float(raw_sel_pr))
        ):
            pr = float(raw_sel_pr)
        elif probes is not None:
            parsed = _probe_pass_rate(probes)
            if parsed is not None:
                pr = float(parsed)
            else:
                raw_p_pr = probes.get("probe_pass_rate")
                if (
                    isinstance(raw_p_pr, (int, float))
                    and not isinstance(raw_p_pr, bool)
                    and math.isfinite(float(raw_p_pr))
                ):
                    pr = float(raw_p_pr)

        passed_flag = bool(
            sel.get("probe_passed") is True
            or (probes is not None and (probes.get("all_passed") is True or probes.get("probe_passed") is True))
            or p_status == "passed"
        )
        return pr, False, passed_flag

    def _pick_by_score(self, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        scored = [(item, self._item_scores(item)) for item in items]
        if self.selection_policy == WALK_FORWARD_SELECTION:
            best_wf = max(s[0] for _, s in scored)
            wf_tied = [(item, s) for item, s in scored if best_wf - s[0] <= SUBMISSION_TIE_TOL + SCORE_TOLERANCE]
            best_cand = max(s[1] for _, s in wf_tied)
            cand_tied = [(item, s) for item, s in wf_tied if best_cand - s[1] <= SUBMISSION_TIE_TOL + SCORE_TOLERANCE]
            return max(cand_tied, key=lambda pair: (pair[1][2], pair[1][0], pair[1][1], pair[1][3]))[0]
        best_cand = max(s[1] for _, s in scored)
        cand_tied = [(item, s) for item, s in scored if best_cand - s[1] <= SUBMISSION_TIE_TOL + SCORE_TOLERANCE]
        return max(cand_tied, key=lambda pair: (pair[1][2], pair[1][1], pair[1][3]))[0]

    def _select_best_passing(
        self,
        passing: Sequence[dict[str, Any]],
        *,
        prefer_last_single_window: bool = True,
    ) -> dict[str, Any] | None:
        if not passing:
            return None
        if prefer_last_single_window and self.selection_policy == SINGLE_WINDOW_SELECTION:
            return passing[-1]
        if len(passing) == 1 or not self.require_probes:
            return self._pick_by_score(passing)

        pool = list(passing)
        if self.min_probe_pass_rate is not None and self.min_probe_pass_rate > 0.0:
            floor = float(self.min_probe_pass_rate)
            min_compliant: list[dict[str, Any]] = []
            for item in pool:
                pr, has_err, passed_flag = self._item_probe_compliance(item)
                if not has_err and ((pr is not None and pr >= floor - 1e-9) or (pr is None and passed_flag)):
                    min_compliant.append(item)
            if min_compliant:
                pool = min_compliant

        overall_best = self._pick_by_score(pool)
        target_floor = max(
            PROBE_COMPLIANCE_PREFERENCE_FLOOR,
            float(self.min_probe_pass_rate or 0.0),
            float(self.target_probe_bar or 0.0),
        )

        def _is_calibrated(item: Mapping[str, Any]) -> bool:
            pr, has_err, passed_flag = self._item_probe_compliance(item)
            if has_err:
                return False
            if pr is not None:
                return pr >= target_floor - 1e-9
            return passed_flag

        if not _is_calibrated(overall_best):
            cal_pool = [item for item in pool if _is_calibrated(item)]
            if cal_pool:
                best_cal = self._pick_by_score(cal_pool)
                overall_scores = self._item_scores(overall_best)
                cal_scores = self._item_scores(best_cal)
                obj_idx = 0 if self.selection_policy == WALK_FORWARD_SELECTION else 1
                if (
                    math.isfinite(overall_scores[obj_idx])
                    and math.isfinite(cal_scores[obj_idx])
                    and overall_scores[obj_idx] - cal_scores[obj_idx] <= PROBE_REPAIR_SKILL_TOL + SCORE_TOLERANCE
                ):
                    return best_cal
        return overall_best

    def final(self) -> dict[str, Any] | None:
        """Pick a qualifying submission under the recorded policy.

        When ``require_probes`` is enabled and multiple submissions qualify:
        1. If ``min_probe_pass_rate`` is set, prefers probe-compliant submissions
           (``probe_pass_rate >= min_probe_pass_rate - 1e-9`` with zero probe errors) when any exist.
        2. Even when ``min_probe_pass_rate`` is below ``PROBE_COMPLIANCE_PREFERENCE_FLOOR`` (0.70,
           e.g. a seed 0.50 floor), prefers the best calibrated-probe-passing submission
           (``>= 0.70`` or ``probe_passed``) whose objective stays within ``PROBE_REPAIR_SKILL_TOL``
           (0.015) of the top non-calibrated submission so probe-repair submissions are never discarded.
        3. Within ``SUBMISSION_TIE_TOL`` (1e-4) on ``(walk_forward_score, candidate_score)``, prefers
           higher counterfactual ``probe_pass_rate`` before breaking remaining ties by earliest ``-n``.
        """

        passing = [item for item in self.submissions if self.replaces_start(item)]
        return self._select_best_passing(passing)

    def keep_start(self, reason: str) -> dict[str, Any]:
        """Explicitly declare that the healthy starting template should be kept after investigation."""

        self._open()
        cleaned = str(reason or "").strip()
        if not cleaned:
            raise ToolError("keep_start requires a non-empty reason")
        if self.start is None or not self.start.get("healthy"):
            raise ToolError("no healthy starting program available to keep")
        final_sub = self.final()
        if final_sub is not None:
            return {
                "recorded": False,
                "kept_start": False,
                "scored_now": final_sub["n"],
                "minutes_left": self._minutes_left(),
                "message": f"已有通过替换条件的提交（{self.scored_text()}），当前评分仍使用该提交。",
            }
        start_score = self._start_local_score()
        if not self._has_nontrivial_start():
            score_txt = f"{start_score:+.4f}" if start_score is not None else "NaN"
            return {
                "recorded": False,
                "kept_start": False,
                "refused_reason": "start_not_nontrivial",
                "start_score": start_score,
                "scored_now": "start",
                "minutes_left": self._minutes_left(),
                "message": (
                    f"拒绝 keep_start：当前起始模板本地得分 {score_txt} ≤ {NON_TRIVIAL_START_SCORE:+.2f}"
                    "（朴素或负分基线不允许直接保留退出）。请构建有效模型，经 evaluate_local 验证后调用 submit 锁定。"
                ),
            }
        zero_eval_floor = self._keep_start_zero_eval_floor()
        if self.evaluations == 0 and (start_score is None or start_score < zero_eval_floor - SCORE_TOLERANCE):
            score_txt = f"{start_score:+.4f}" if start_score is not None else "NaN"
            return {
                "recorded": False,
                "kept_start": False,
                "refused_reason": "zero_eval_below_strong_floor",
                "start_score": start_score,
                "required_start_score_for_zero_eval": round(zero_eval_floor, 4),
                "evaluations": self.evaluations,
                "scored_now": "start",
                "minutes_left": self._minutes_left(),
                "message": (
                    f"拒绝 0-eval keep_start：当前起始模板本地分 {score_txt} 低于参考强起始门槛 "
                    f"{zero_eval_floor:+.4f}，且尚未调用 evaluate_local 做实测对比。"
                    "请先实现改进或干净重写模型并至少运行一次 evaluate_local 对比后再决定。"
                ),
            }
        probe_warning: str | None = None
        if self.evaluations == 0:
            start_probes = self._cached_start_probes()
            start_pr = _probe_pass_rate(start_probes)
            probe_bar = _calibrated_target_probe_bar(
                getattr(self, "min_probe_pass_rate", None),
                getattr(self, "target_probe_bar", None),
            )
            if start_pr is not None and start_pr + 1e-9 < probe_bar:
                failed_names = [
                    str(item.get("name") or item.get("relation") or "").strip()
                    for item in ((start_probes or {}).get("failed_probes") or ())
                    if isinstance(item, Mapping) and (item.get("name") or item.get("relation"))
                ]
                failed_txt = (
                    f"（失败探针：{', '.join(failed_names[:5])}）" if failed_names else ""
                )
                probe_warning = (
                    f"起始模板本地反事实探针通过率 {start_pr:.1%} 低于目标门槛 {probe_bar:.1%}"
                    f"{failed_txt}，且尚未调用 evaluate_local 排查/修复控制方向缺陷；"
                    "请先检查 data/profile.md 中的失败探针并至少完成一次修复尝试与 evaluate_local 验证。"
                )
                if getattr(self, "require_probes", False):
                    return {
                        "recorded": False,
                        "kept_start": False,
                        "refused_reason": "zero_eval_start_probes_below_bar",
                        "start_score": start_score,
                        "start_probe_pass_rate": round(start_pr, 4),
                        "target_probe_pass_rate": round(probe_bar, 4),
                        "failed_probes": failed_names,
                        "evaluations": self.evaluations,
                        "scored_now": "start",
                        "minutes_left": self._minutes_left(),
                        "warning": probe_warning,
                        "message": f"拒绝 0-eval keep_start：{probe_warning}",
                    }
        record = {
            "reason": cleaned[:4000],
            "at": time.time(),
            "start_score": start_score,
            "evaluations": self.evaluations,
            "notes": len(self.notes),
        }
        with self._lock:
            self._open()
            self.kept_start = record
        self.event(
            "episode_note",
            {
                "kind": "lesson",
                "keep_start": True,
                "text": f"[keep_start] {record['reason']}"[:4000],
                "sources": [],
                "at": record["at"],
            },
        )
        return {
            "recorded": True,
            "kept_start": True,
            "reason": record["reason"],
            "scored_now": "start",
            "minutes_left": self._minutes_left(),
            **({"warning": probe_warning} if probe_warning else {}),
        }

    def note(self, kind: str, text: str, sources: list[str] | None = None) -> dict[str, Any]:
        if kind not in NOTE_KINDS:
            raise ToolError(f"kind must be one of {NOTE_KINDS}")
        record = {"kind": kind, "text": str(text)[:4000], "sources": [str(item)[:500] for item in (sources or [])][:20],
                  "at": time.time()}
        self._record(self.notes, record)
        self.event("episode_note", record)
        rescue = self._pacing_notice()
        zero_eval_cp = None if rescue else self._zero_eval_checkpoint_notice()
        token_warn = self._token_budget_notice()
        return {"recorded": len(self.notes), "minutes_left": self._minutes_left(),
                **({"budget_rescue": rescue} if rescue else {}),
                **({"zero_eval_checkpoint": zero_eval_cp} if zero_eval_cp else {}),
                **({"token_budget_warning": token_warn} if token_warn else {})}

    def ask_expert(self, question: str, context: str = "") -> dict[str, Any]:
        record = {"question": str(question)[:4000], "context": str(context)[:4000], "at": time.time()}
        self._record(self.questions, record)
        self.event("expert_question", record)
        return {"recorded": True, "minutes_left": self._minutes_left(),
                "message": "已转给专家；不会立即回答，请继续工作。"}


__all__ = ["BEST_LOCAL_SELECTION", "BLEND_SHRINKAGE_TOL", "CALIBRATED_PROBE_TARGET_BAR", "DEFAULT_LOCAL_SELECTION",
           "EPISODE_GPU_TOOL_EXTENSION_BUDGET_SHARE", "EPISODE_GPU_TOOL_EXTENSION_MAX_SECONDS",
           "ERROR_ELIMINATION_MAX_VIOLATION_RATE", "ERROR_ELIMINATION_SCORE_TOL",
           "HEADROOM_MARGIN_SCALE", "KEEP_START_ZERO_EVAL_FLOOR", "LADDER_FREE_EVALS",
           "LADDER_MAX_PENALTY", "LADDER_STEP_PENALTY", "LOCAL_ACTIVE_CONTROL_NONREG_TOL",
           "LOCAL_EVAL_PROBE_SAMPLE_SIZE", "LOCAL_PROBE_MAX_SECONDS", "LOCAL_PROBE_MAX_TOTAL_SECONDS",
           "LOCAL_PROBE_SAMPLE_SIZE",
           "LOCAL_SELECTION_POLICIES", "LOCAL_SUBMIT_PROBE_SAMPLE_SIZE", "MIN_PRACTICAL_GAIN",
           "MIN_REPLACE_MARGIN", "MODE_B_RATCHET_UPGRADE_GRACE_SECONDS",
           "NAIVE_START_COMPOSITE_PRE_WEIGHT", "NAIVE_START_COMPOSITE_PROBE_BONUS",
           "NAIVE_START_COMPOSITE_UQ_WEIGHT", "NAIVE_START_PRE_CATASTROPHIC_FLOOR",
           "NAIVE_START_PRE_SOFT_FLOOR", "NAIVE_START_SCORE_THRESHOLD", "NAIVE_START_STRONG_WF_SCORE",
           "NON_TRIVIAL_START_SCORE", "PAIRED_SE_RESAMPLES",
           "PRE_BLOCK_REF", "PRE_DEGENERATE_MIN_CONTINUOUS_BLOCKS",
           "PRE_DEGENERATE_MIN_TARGET_ORIGINS", "PRE_DEGENERATE_MIN_TARGET_UNITS",
           "PRE_DEGENERATE_MIN_WEIGHT", "PRE_DEGENERATE_WEIGHT_CAP", "PRE_MAX_LOSS_CAP",
           "PRE_NEFF_FLOOR_CAP", "PRE_SMALL_BLOCK_MAX_SCALE", "PROBE_BAR_REPAIR_UQ_TOL", "PROBE_BAR_REPAIR_WF_TOL",
           "PROBE_COMPLIANCE_PREFERENCE_FLOOR", "PROBE_FIX_MIN_GAIN",
           "PROBE_REPAIR_SKILL_TOL", "REPLACE_MARGIN", "ROLLING_SELECTION",
           "SE_HORIZON_Z", "SE_LADDER_C0", "SE_LADDER_C1", "SE_PRE_Z", "SE_WINDOW_Z",
           "SINGLE_WINDOW_SELECTION", "STRONG_PRE_MAX_CAP", "STRONG_PRE_MIN_TOL", "STRONG_PRE_SE_Z",
           "STRONG_TEMPLATE_HORIZON_CAP", "STRONG_TEMPLATE_HORIZON_MIN_FLOOR",
           "STRONG_TEMPLATE_PRE_SOFT_FLOOR",
           "STRONG_TEMPLATE_PROBE_FLOOR", "STRONG_TEMPLATE_SCORE_FLOOR", "STRONG_TEMPLATE_STRICT_PRE_FLOOR",
           "SUBMISSION_TIE_TOL", "UQ_CATASTROPHIC_HORIZON_MULT",
           "WALK_FORWARD_HORIZON_CAP", "WALK_FORWARD_MEAN_MARGIN",
           "WALK_FORWARD_PRE_FLOOR", "WALK_FORWARD_PROBE_DROP_CAP", "WALK_FORWARD_PROBE_WARN_DROP",
           "WALK_FORWARD_SELECTION", "WALK_FORWARD_WINDOW_LOSS_CAP",
           "EpisodeTools", "StartCache", "_assess_pre_fold_degeneracy", "_lookup_probe_cache",
           "_pre_invalid_diagnostics",
           "aggregate_runtime_blackbox_warnings",
           "apply_probe_non_regression_guard",
           "build_probe_scenario", "builtin_submission_audit",
           "detect_tsfm_latency_kill_switch", "effective_replace_margin", "find_tsfm_latency_kill_switch_fn",
           "find_tsfm_latency_kill_switch_in_files", "find_unbatched_tabular_predict_in_files",
           "instruction_warnings", "is_scalar_only_template_diff", "keep_start_zero_eval_floor",
           "paired_block_se", "paired_block_se_stats",
           "plan_local_probe_scenarios", "reuse_base_predictions", "rolling_selection",
           "run_audit_hook", "run_local_counterfactual_probes", "runtime_blackbox_warnings",
           "selection_rule_text", "snapshot", "starting_program", "submission_digest_of",
           "summarize_local_probes", "template_structure_warnings", "walk_forward_selection"]
