"""Is one agent harness credibly better than another across a suite of tasks?

Each task contributes replicate evaluations of both versions (one per agent
episode) on the same scored origins. The task gain is the mean objective of
the candidate's replicates minus the incumbent's; its interval comes from a
day-block bootstrap of the stage with the replicates resampled too.

The suite gain is the mean of the task gains. With three or more tasks its
interval is a t interval over the task gains (``basis = "tasks_t"``): every
task gain already carries its episodes' run-to-run noise, and with a handful
of tasks a bootstrap over tasks is too narrow (its variance is (N − 1)/N of
the sample variance, and its quantiles are normal-like where t with N − 1
degrees of freedom applies). With one or two tasks the spread between tasks
cannot be estimated, so the interval resamples tasks, then replicates, then
days (``basis = "bootstrap"``), and tasks of one group (dataset) share their
day draws because they share weather and calendar. That interval covers
within-task noise only; a real test needs three or more tasks.

Gates with ``test = "signed_rank"`` replace the t interval with the interval
that belongs to the exact Wilcoxon signed-rank test over the task gains
(``basis = "tasks_signed_rank"``; Demšar 2006 recommends this test for two
methods compared over several data sets). The t interval grows with the
spread of the gains, so one task with an exceptionally large gain (a crash
fixed) can push a candidate that is better on every task below the gate; the
signed-rank test only uses the signs and the ranks of the gains' sizes. The
interval runs between order statistics of the Walsh averages (the means of
every pair of task gains, each gain paired with itself included): its lower
bound lies above zero exactly when the one-sided test at ``1 - level``
rejects, a zero gain counting against the candidate. The exact test cannot
reject with too few tasks (all N gains positive has probability 2^-N under
the null); there the t interval is used instead, so the gate's suite loader
and the evolution loop refuse such a configuration.

A candidate is adopted only if all hold:

1. the mean gain over the tasks exceeds ``min_delta``;
2. the suite interval's lower bound lies above zero. All suite tests
   (``tasks_signed_rank``, ``tasks_t``, and ``bootstrap``) use the same
   one-sided directional adoption tail ``1 - confidence`` (5 % at the default
   0.95) so small suites and larger suites share identical Type-I error
   semantics;
3. no task regresses credibly: a task whose own interval lies below zero and
   whose loss exceeds ``task_cap`` blocks adoption. Task intervals always use
   the gates' own ``confidence``. The veto needs two replicates of each
   version on the task: with a single candidate episode the interval covers
   day-block noise only, and one unlucky run would read as a credible loss
   (such a task is reported as ``unconfirmed_regression``). A deterministic
   comparison (templates judged without agents, ``deterministic``) has no such
   spread, and its veto needs one judgment per side. Verification
   (``ecogym.evolution.verify``) has one result per version and task, so its
   verdicts never carry a per-task veto.

Several candidates compared with one incumbent in the same round should pass
a Bonferroni-adjusted ``confidence`` (see ``adjusted_confidence``); it widens
the suite interval only, so more candidates never loosen the per-task veto.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from ..kernel.canonical import digest
from ..task.suite import SuiteGates
from .bootstrap import iid_counts, percentile
from .gates import (
    CALIBRATED_PROBE_FLOOR,
    CALIBRATED_PROBE_RATCHET_CAP,
    GatePolicy,
    evaluate_candidate_gates,
    evaluate_pareto_modularize,
    evaluate_pareto_speedup,
    evaluate_protocol_feasibility,
    filter_clean_incumbent_indices,
    lexicographic_dominates_infeasible,
)
from .harness import Evaluation
from .scoring import BlockSums, block_sums, objective

MIN_TAIL_DRAWS = 10  # bootstrap draws beyond the quantile that bounds an interval
VETO_REPLICATES = 2  # replicates each version needs on a task before its regression can block adoption
SMALL_FIXED_SUITE_MAX_TASKS = 7  # K < 8 fixed benchmarks use prepivoted stratified fixed-task bootstrap
STRATIFIED_MIN_DF_REP = 4  # below this replicate df, enforce exact analytical Welch-Satterthwaite Student-t
STRATIFIED_MIN_WIN_SHARE = 0.75  # anti-specialization task breadth floor for small-K stratified adoption
STRATIFIED_GROUP_TOL = 0.005  # material group-mean loss threshold for stratified anti-specialization veto
STRATIFIED_MAX_RESAMPLES = 20_000  # upper resample cap for prepivoted small-K tail accuracy
PARETO_SUITE_ALPHA_SHARE = 0.80  # analytical union-FWER alpha split fallback (80% suite, 20% Pareto)
PARETO_WY_WEIGHT_TOTAL = 0.25  # relative Pareto weight in correlated Westfall-Young joint min-p calibration
SKEWED_SMALL_BLOCK_MAX_B = 30  # small-block upper threshold for skewness-aware pivotal bootstrap-t
SKEWED_BLOCK_MIN_ABS_G1 = 1.0  # dimensionless |skewness| threshold for heavy-skewed small-b block regimes
SKEWED_STRATUM_MIN_VAR_SHARE = 0.15  # minimum variance share for a skewed small-b stratum to trigger pivotal-t
STUDENTIZED_VAR_COLLAPSE_RATIO = 0.25  # scale-invariant resample/observed variance collapse ratio
STUDENTIZED_VAR_COLLAPSE_MAX_FRAC = 0.10  # fallback to Welch-Satterthwaite Student-t when collapse share >= 10%
LOO_JACKKNIFE_MAX_BLOCKS = 200  # cap for exact O(cells * b) leave-one-block-out jackknife variance tracking
PARETO_TIE = 0.0005  # a deterministic task loss this small counts as no loss (``compare_suite(deterministic=True)``)
PARETO_MIN_DELTA = 0.001  # minimum mean gain for a strict plateau Pareto improvement below min_delta
PARETO_DELTA_SHARE = 0.2  # plateau Pareto improvement needs at least 20 % of min_delta when interval[0] > 0
PLATEAU_TASK_TOLERANCE = 0.002  # max single-task dip tolerated when interval[0] > 0 confirms suite-wide gain
PARETO_PROBE_REPAIR_MIN_LIFT = 0.10  # >= +10pp probe pass-rate lift for non-regressing pareto_probe_repair
PARETO_PROBE_REPAIR_COMPLETE_MIN_LIFT = 0.05  # >= +5pp lift when repairing physical/control probes to 100%/100%
PARETO_PROBE_REPAIR_NONINF_EPS = 0.002  # scale-adjusted non-inferiority CI floor for pareto_probe_repair (INV-8)
PARETO_PROBE_REPAIR_FULL_TASK_DIP_SHARE = 0.65  # max single-task noise dip as share of min_delta on complete repair
PARETO_PROBE_REPAIR_FULL_MEAN_DIP_SHARE = 0.50  # max single-task noise dip as share of mean_delta on complete repair
PARETO_PROBE_REPAIR_FULL_TASK_CAP_SHARE = 0.25  # hard ceiling relative to task_cap for complete-repair task noise dip
PARETO_PROBE_REPAIR_FULL_MIN_TASKS = 4  # require >= 4 tasks before allowing bounded single-task noise dip


@dataclass(frozen=True, slots=True)
class TaskPair:
    task: str
    candidate: tuple[Evaluation, ...]  # replicates
    incumbent: tuple[Evaluation, ...]
    group: str = ""  # tasks of one group (their dataset) share day draws; empty: the task alone
    probe_passed: bool | None = None
    probe_pass_rate: float | None = None
    diagnostic_violation_rate: float | None = None
    failed_probes: tuple[str, ...] = ()
    probe_status: str | None = None  # "passed" | "failed" | "skipped_inactive" | "not_declared" | "missing" | "error"
    diagnostic_status: str | None = None  # "ok" | "not_declared" | "missing" | "error"
    incumbent_probe_pass_rate: float | None = None
    active_control_pass_rate: float | None = None
    active_control_total: int | None = None
    incumbent_active_control_pass_rate: float | None = None
    incumbent_diagnostic_violation_rate: float | None = None
    incumbent_diagnostic_status: str | None = None
    incumbent_episode_violation_rates: tuple[float | None, ...] = ()
    zero_variance_paired: bool = False  # exact reused incumbent episodes on behaviorally-unchanged task (delta == 0.0)


@dataclass(frozen=True, slots=True)
class TaskVerdict:
    task: str
    candidate: float
    incumbent: float
    delta: float
    interval: tuple[float, float]
    replicates: tuple[int, int]  # candidate, incumbent
    passed: bool
    reason: str  # better | within_uncertainty | credible_regression | unconfirmed_regression | paired_unchanged
    probe_passed: bool | None = None
    probe_pass_rate: float | None = None
    diagnostic_violation_rate: float | None = None
    failed_probes: tuple[str, ...] = ()
    probe_status: str | None = None
    diagnostic_status: str | None = None
    incumbent_probe_pass_rate: float | None = None
    zero_variance_paired: bool = False


@dataclass(frozen=True, slots=True)
class ProbeGateVerdict:
    """Reusable verdict for counterfactual probe adoption & candidate screening gates."""

    passed: bool
    reason: str  # "not_required" | "ok" | "skipped_all" | "probe_gate_failed:<tasks>"
    mode: str  # "disabled" | "strict" | "calibrated"
    candidate_pass_rate: float | None = None
    incumbent_pass_rate: float | None = None
    required_pass_rate: float | None = None
    probe_errors: dict[str, list[str]] = field(default_factory=dict)
    probe_failures: dict[str, list[str]] = field(default_factory=dict)
    active_control_pass_rate: float | None = None
    min_group_probe_pass_rate: float | None = None
    required_group_probe_pass_rate: float | None = None
    required_group_probe_pass_rates: dict[str, float] = field(default_factory=dict)
    group_probe_pass_rates: dict[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    incumbent_active_control_pass_rate: float | None = None
    required_active_control_pass_rate: float | None = None
    group_active_control_pass_rates: dict[str, float] = field(default_factory=dict)
    required_group_active_control_pass_rates: dict[str, float] = field(default_factory=dict)
    zero_variance_paired_tasks: tuple[str, ...] = ()
    group_active_control_counts: dict[str, int] = field(default_factory=dict)
    incumbent_probe_baseline: str = "incumbent"
    pareto_speedup_adopted: bool = False
    pareto_modularize_adopted: bool = False
    pareto_probe_repair_adopted: bool = False
    speedup_ratio: float | None = None
    incumbent_runtime_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SuiteDecision:
    adopted: bool
    reason: str
    delta: float
    interval: tuple[float, float]
    confidence: float  # of the suite interval (Bonferroni-adjusted when given)
    tasks: tuple[TaskVerdict, ...]
    cells: dict[str, float]  # mean per-cell objective gain over the tasks that have the cell
    basis: str = "tasks_t"  # tasks_t | tasks_signed_rank | stratified_bootstrap | bootstrap
    task_confidence: float = 0.95  # of the per-task intervals
    interval_target: str = "mean_task_gain"
    scope: str = "observed_task_suite"
    groups: dict[str, dict[str, float | int]] = field(default_factory=dict)
    horizons: dict[int | str, float] = field(default_factory=dict)
    probe_failures: dict[str, list[str]] = field(default_factory=dict)
    diagnostic_violations: dict[str, float] = field(default_factory=dict)
    diagnostic_errors: dict[str, str] = field(default_factory=dict)
    probe_pass_rate: float | None = None
    incumbent_probe_pass_rate: float | None = None
    required_probe_pass_rate: float | None = None
    active_control_pass_rate: float | None = None
    min_group_probe_pass_rate: float | None = None
    incumbent_active_control_pass_rate: float | None = None
    required_active_control_pass_rate: float | None = None
    group_active_control_pass_rates: dict[str, float] = field(default_factory=dict)
    required_group_active_control_pass_rates: dict[str, float] = field(default_factory=dict)
    zero_variance_paired_tasks: tuple[str, ...] = ()
    group_active_control_counts: dict[str, int] = field(default_factory=dict)
    incumbent_probe_baseline: str = "incumbent"
    pareto_speedup_adopted: bool = False
    pareto_modularize_adopted: bool = False
    pareto_probe_repair_adopted: bool = False
    speedup_ratio: float | None = None
    incumbent_runtime_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_probes(report: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Distill a ``run_counterfactual_probe`` report into compact gate metadata."""

    if not isinstance(report, Mapping):
        return None
    summary = report.get("summary")
    if not isinstance(summary, Mapping):
        return None
    total = int(summary.get("total") or 0)
    if total <= 0:
        return None
    passed = int(summary.get("passed") or 0)
    failed = int(summary.get("failed") or 0)
    skipped = int(summary.get("skipped") or 0)
    evaluated = passed + failed
    failed_names = [str(name) for name in (summary.get("failed_probes") or ()) if str(name)]
    out: dict[str, Any] = {
        "total": total,
        "evaluated": evaluated,
        "passed_count": passed,
        "failed_count": failed,
        "skipped_count": skipped,
        "probe_passed": None if evaluated == 0 else (failed == 0),
        "probe_pass_rate": None if evaluated == 0 else round(float(passed) / float(evaluated), 4),
        "probe_status": "skipped_inactive" if evaluated == 0 else ("passed" if failed == 0 else "failed"),
        "failed_probes": failed_names,
    }
    ac_total = summary.get("active_control_total")
    ac_passed = summary.get("active_control_passed")
    ac_rate = summary.get("active_control_pass_rate")
    inv_total = summary.get("invariance_total")
    inv_passed = summary.get("invariance_passed")
    inv_rate = summary.get("invariance_pass_rate")
    if ac_total is None and isinstance(report.get("probes"), Sequence) and not isinstance(
        report.get("probes"), (str, bytes)
    ):
        ac_t = ac_p = inv_t = inv_p = 0
        saw_sign = False
        for item in report["probes"]:
            if not isinstance(item, Mapping) or item.get("passed") is None:
                continue
            st = str(item.get("status") or "").strip().lower()
            if st.startswith("skipped"):
                continue
            if "expected_sign" not in item:
                continue
            saw_sign = True
            sign = int(item["expected_sign"])
            if sign != 0:
                ac_t += 1
                if bool(item["passed"]):
                    ac_p += 1
            else:
                inv_t += 1
                if bool(item["passed"]):
                    inv_p += 1
        if saw_sign:
            ac_total, ac_passed = ac_t, ac_p
            ac_rate = None if ac_t == 0 else round(float(ac_p) / float(ac_t), 4)
            inv_total, inv_passed = inv_t, inv_p
            inv_rate = None if inv_t == 0 else round(float(inv_p) / float(inv_t), 4)
    if ac_total is not None:
        ac_t_int = int(ac_total)
        ac_p_int = int(ac_passed or 0)
        out["active_control_total"] = ac_t_int
        out["active_control_passed"] = ac_p_int
        out["active_control_pass_rate"] = (
            _finite_rate(ac_rate)
            if ac_rate is not None
            else (None if ac_t_int <= 0 else round(float(ac_p_int) / float(ac_t_int), 4))
        )
    if inv_total is not None:
        inv_t_int = int(inv_total)
        inv_p_int = int(inv_passed or 0)
        out["invariance_total"] = inv_t_int
        out["invariance_passed"] = inv_p_int
        out["invariance_pass_rate"] = (
            _finite_rate(inv_rate)
            if inv_rate is not None
            else (None if inv_t_int <= 0 else round(float(inv_p_int) / float(inv_t_int), 4))
        )
    if isinstance(report.get("probes"), Sequence) and not isinstance(report.get("probes"), (str, bytes)):
        probe_hints: list[dict[str, Any]] = []
        seen_hints: set[tuple[str, str]] = set()
        for item in report["probes"]:
            if not isinstance(item, Mapping):
                continue
            hint = str(item.get("diagnostic_hint") or "").strip()
            if not hint:
                continue
            pname = str(item.get("name") or f"{item.get('column', '')}->{item.get('target', '')}")
            hkey = (pname, hint)
            if hkey in seen_hints or len(probe_hints) >= 6:
                continue
            seen_hints.add(hkey)
            pms_raw = item.get("past_missing_share")
            pms_v = (
                round(float(pms_raw), 4)
                if isinstance(pms_raw, (int, float))
                and not isinstance(pms_raw, bool)
                and math.isfinite(float(pms_raw))
                else None
            )
            probe_hints.append({
                "probe": pname,
                **({"past_missing_share": pms_v} if pms_v is not None else {}),
                "diagnostic_hint": hint[:320],
            })
        if probe_hints:
            out["probe_diagnostic_hints"] = probe_hints
    for margin_key in ("mean_compliance_rate", "active_control_mean_compliance_rate", "min_compliance_margin"):
        m_val = summary.get(margin_key)
        if isinstance(m_val, (int, float)) and not isinstance(m_val, bool) and math.isfinite(float(m_val)):
            out[margin_key] = round(float(m_val), 4)
    raw_borderline = summary.get("borderline_probes")
    if isinstance(raw_borderline, Sequence) and not isinstance(raw_borderline, (str, bytes)):
        cleaned_bl = [dict(item) for item in raw_borderline[:12] if isinstance(item, Mapping)]
        if cleaned_bl:
            out["borderline_probes"] = cleaned_bl
    return out


def _finite_rate(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return max(0.0, min(1.0, float(value)))
    return None


def evaluate_probe_gate(
    task_probes: Mapping[str, Mapping[str, Any] | None] | Sequence[TaskPair],
    gates: SuiteGates | GatePolicy,
    *,
    incumbent_probes: Mapping[str, Mapping[str, Any] | float | None] | None = None,
    incumbent_pass_rate: float | None = None,
    min_required_rate: float | None = None,
    task_groups: Mapping[str, str] | None = None,
    min_group_probe_rate: float | None = None,
    incumbent_is_naive_template: bool = False,
) -> ProbeGateVerdict:
    """Evaluate counterfactual probe gate semantics via ``evaluation.gates.evaluate_candidate_gates``.

    Delegates directly to the single-source-of-truth ``GatePolicy`` / ``evaluate_candidate_gates`` engine,
    exposing additive ``active_control_pass_rate`` and per-group pass-rate enforcement when ``task_groups``
    or ``min_group_probe_rate`` is provided.
    """

    policy = GatePolicy.from_suite_gates(gates, min_group_probe_rate=min_group_probe_rate)
    verdict = evaluate_candidate_gates(
        task_probes,
        None,
        policy,
        task_groups=task_groups,
        incumbent_probes=incumbent_probes,
        incumbent_pass_rate=incumbent_pass_rate,
        min_required_probe_rate=min_required_rate,
        incumbent_is_naive_template=incumbent_is_naive_template,
        mode="outer",
    )
    return ProbeGateVerdict(
        passed=verdict.probe_passed,
        reason=verdict.probe_reason,
        mode=verdict.probe_mode,
        candidate_pass_rate=verdict.probe_pass_rate,
        incumbent_pass_rate=verdict.incumbent_probe_pass_rate,
        required_pass_rate=verdict.required_probe_pass_rate,
        probe_errors=dict(verdict.probe_errors),
        probe_failures=dict(verdict.probe_failures),
        active_control_pass_rate=verdict.active_control_pass_rate,
        min_group_probe_pass_rate=verdict.min_group_probe_pass_rate,
        required_group_probe_pass_rate=verdict.required_group_probe_pass_rate,
        required_group_probe_pass_rates=dict(verdict.required_group_probe_pass_rates),
        group_probe_pass_rates=dict(verdict.group_probe_pass_rates),
        warnings=tuple(verdict.warnings),
        incumbent_active_control_pass_rate=verdict.incumbent_active_control_pass_rate,
        required_active_control_pass_rate=verdict.required_active_control_pass_rate,
        group_active_control_pass_rates=dict(verdict.group_active_control_pass_rates),
        required_group_active_control_pass_rates=dict(verdict.required_group_active_control_pass_rates),
    )


_DIAGNOSTIC_ERROR_COUNT_PREFIXES = (
    "n_viol",
    "n_fail",
    "n_err",
    "n_clip",
    "n_bad",
    "n_anom",
    "n_miss",
    "n_nan",
    "n_inf",
    "n_out",
    "n_exceed",
    "n_breach",
    "n_neg",
    "n_skip",
)


def _is_empty_diagnostic_block(node: Mapping[str, Any]) -> bool:
    """Return True when a diagnostic block reports zero evaluated samples via ``n`` or denominator ``n_*`` counts."""

    if "n" in node:
        raw_n = node.get("n")
        return isinstance(raw_n, (int, float)) and not isinstance(raw_n, bool) and raw_n <= 0
    denom_counts: list[float] = []
    for key, raw_n in node.items():
        skey = str(key).lower()
        if not skey.startswith("n_") or any(skey.startswith(pfx) for pfx in _DIAGNOSTIC_ERROR_COUNT_PREFIXES):
            continue
        if isinstance(raw_n, (int, float)) and not isinstance(raw_n, bool):
            denom_counts.append(float(raw_n))
    return bool(denom_counts) and all(val <= 0.0 for val in denom_counts)


def _collect_pre_clip_violation_rates(node: Any, rates: list[float]) -> None:
    if not isinstance(node, Mapping):
        return
    # Skip empty check blocks where sample count is zero and violation_rate is NaN/undefined.
    if _is_empty_diagnostic_block(node):
        return
    raw_rate = node.get("violation_rate")
    if isinstance(raw_rate, (int, float)) and not isinstance(raw_rate, bool) and math.isfinite(float(raw_rate)):
        rates.append(float(raw_rate))
    for key, value in node.items():
        skey = str(key)
        if skey in ("horizons", "clipped", "post_clip") or skey.startswith("post_clip"):
            continue
        if isinstance(value, Mapping):
            _collect_pre_clip_violation_rates(value, rates)


def extract_diagnostic_violation_rate(report: Mapping[str, Any] | None) -> float | None:
    """Extract the worst pre-clip ``violation_rate`` across all declared diagnostics in ``report``."""

    if not isinstance(report, Mapping):
        return None
    diags = report.get("diagnostics")
    entries = diags.values() if isinstance(diags, Mapping) else (report,)
    rates: list[float] = []
    for entry in entries:
        _collect_pre_clip_violation_rates(entry, rates)
    return max(rates) if rates else None


def _extract_check_counts(node: Mapping[str, Any], rate: float) -> tuple[int, int]:
    """Extract ``(violations, total)`` sample counts from a diagnostic check block without domain assumptions."""

    total: int | None = None
    for key in ("n", "total", "n_total"):
        raw = node.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)) and raw >= 0:
            total = round(float(raw))
            break
    if total is None:
        denom_counts: list[int] = []
        for key, raw in node.items():
            skey = str(key).lower()
            if not skey.startswith("n_") or any(skey.startswith(pfx) for pfx in _DIAGNOSTIC_ERROR_COUNT_PREFIXES):
                continue
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)) and raw >= 0:
                denom_counts.append(round(float(raw)))
        if denom_counts:
            total = max(denom_counts)
    eff_total = total if total is not None else 0

    violations: int | None = None
    for key in ("violation_count", "violations", "n_violations", "n_viol"):
        raw = node.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)) and raw >= 0:
            violations = round(float(raw))
            break
    if violations is None:
        violations = round(rate * eff_total) if eff_total > 0 else 0
    return violations, eff_total


def _collect_pre_clip_checks(
    node: Any,
    path: tuple[str, ...],
    out: list[tuple[str, int, int, float]],
) -> bool:
    """Collect leaf pre-clip diagnostic checks as ``(check_name, violations, total, rate)``.

    Returns True when ``node`` or any descendant yielded at least one check so parent wrapper blocks
    that mirror a child check's ``violation_rate`` at top level are not double-counted.
    """

    if not isinstance(node, Mapping):
        return False
    if _is_empty_diagnostic_block(node):
        return False
    found_child = False
    for key, value in node.items():
        skey = str(key)
        if skey in ("horizons", "clipped", "post_clip") or skey.startswith("post_clip"):
            continue
        if isinstance(value, Mapping) and _collect_pre_clip_checks(value, (*path, skey), out):
            found_child = True
    if found_child:
        return True
    raw_rate = node.get("violation_rate")
    if isinstance(raw_rate, (int, float)) and not isinstance(raw_rate, bool) and math.isfinite(float(raw_rate)):
        rate = float(raw_rate)
        violations, total = _extract_check_counts(node, rate)
        out.append((".".join(path), violations, total, rate))
        return True
    return False


def _merge_check_entries(
    observations: Sequence[tuple[str, int, int, float, Sequence[str]]],
) -> dict[str, dict[str, Any]]:
    """Aggregate check observations into ``by_check`` sorted descending by ``(violation_rate, violations)``."""

    buckets: dict[str, dict[str, Any]] = {}
    for name, violations, total, rate, tasks in observations:
        entry = buckets.get(name)
        if entry is None:
            entry = {"violations": 0, "total": 0, "rates": [], "tasks": set()}
            buckets[name] = entry
        entry["violations"] += int(violations)
        entry["total"] += int(total)
        entry["rates"].append(float(rate))
        if violations > 0 or rate > 0.0:
            for tid in tasks:
                if tid:
                    entry["tasks"].add(str(tid))

    merged: dict[str, dict[str, Any]] = {}
    for name, entry in buckets.items():
        rates: list[float] = entry["rates"]
        total_n = int(entry["total"])
        viol_n = int(entry["violations"])
        if len(rates) == 1:
            agg_rate = rates[0]
        elif total_n > 0 and (viol_n > 0 or all(r <= 0.0 for r in rates)):
            agg_rate = float(viol_n) / float(total_n)
        else:
            agg_rate = max(rates)
        merged[name] = {
            "violations": viol_n,
            "total": total_n,
            "violation_rate": float(agg_rate),
            "tasks": sorted(entry["tasks"]),
        }
    return dict(
        sorted(
            merged.items(),
            key=lambda item: (-item[1]["violation_rate"], -item[1]["violations"], item[0]),
        )
    )


def summarize_diagnostics(
    report: Mapping[str, Any] | None,
    *,
    task_id: str | None = None,
) -> dict[str, Any] | None:
    """Distill an ``evaluate_diagnostics`` report into compact gate metadata with per-check breakdown."""

    if not isinstance(report, Mapping):
        return None
    diags = report.get("diagnostics")
    if not isinstance(diags, Mapping) or not diags:
        return None
    eff_task = str(task_id) if task_id else str(report.get("task_id") or report.get("task") or "")
    task_tuple: tuple[str, ...] = (eff_task,) if eff_task else ()
    by_diag: dict[str, dict[str, Any]] = {}
    all_check_obs: list[tuple[str, int, int, float, Sequence[str]]] = []
    all_passed = True
    rates: list[float] = []
    for name, body in diags.items():
        if not isinstance(body, Mapping):
            continue
        d_rates: list[float] = []
        _collect_pre_clip_violation_rates(body, d_rates)
        d_rate = max(d_rates) if d_rates else None
        if d_rate is not None:
            rates.append(d_rate)
        d_passed = bool(body.get("passed", True))
        if not d_passed:
            all_passed = False
        raw_checks: list[tuple[str, int, int, float]] = []
        _collect_pre_clip_checks(body, (), raw_checks)
        d_obs = [
            (chk_name or str(name), viol, tot, r, task_tuple)
            for chk_name, viol, tot, r in raw_checks
        ]
        all_check_obs.extend(d_obs)
        d_by_check = _merge_check_entries(d_obs)
        by_diag[str(name)] = {
            "passed": d_passed,
            "violation_rate": d_rate,
            "by_check": d_by_check,
        }
    if not by_diag:
        return None
    return {
        "count": len(by_diag),
        "passed": all_passed,
        "violation_rate": max(rates) if rates else None,
        "by_diagnostic": by_diag,
        "by_check": _merge_check_entries(all_check_obs),
    }


def aggregate_diagnostic_summaries(by_task: Mapping[str, Mapping[str, Any]]) -> dict[str, Any] | None:
    """Aggregate per-task ``summarize_diagnostics`` outputs into suite-level counts and ``by_check`` breakdown."""

    if not by_task:
        return None
    rates: list[float] = []
    per_task_rate: dict[str, float] = {}
    all_passed = True
    check_obs: list[tuple[str, int, int, float, Sequence[str]]] = []
    for tid, dsum in sorted(by_task.items()):
        if not isinstance(dsum, Mapping):
            continue
        if dsum.get("passed") is False:
            all_passed = False
        vr = dsum.get("violation_rate")
        if isinstance(vr, (int, float)) and not isinstance(vr, bool) and math.isfinite(float(vr)):
            fv = float(vr)
            rates.append(fv)
            if fv > 0.0:
                per_task_rate[str(tid)] = round(fv, 6)
        raw_by_check = dsum.get("by_check")
        check_sources: list[Mapping[str, Any]] = []
        if isinstance(raw_by_check, Mapping) and raw_by_check:
            check_sources.append(raw_by_check)
        else:
            by_diag = dsum.get("by_diagnostic")
            if isinstance(by_diag, Mapping):
                for diag_body in by_diag.values():
                    if isinstance(diag_body, Mapping) and isinstance(diag_body.get("by_check"), Mapping):
                        check_sources.append(diag_body["by_check"])
        for src in check_sources:
            for chk_name, chk_body in src.items():
                if not isinstance(chk_body, Mapping):
                    continue
                c_viol = chk_body.get("violations")
                c_tot = chk_body.get("total")
                iv = (
                    int(c_viol)
                    if isinstance(c_viol, (int, float))
                    and not isinstance(c_viol, bool)
                    and math.isfinite(float(c_viol))
                    else 0
                )
                it = (
                    int(c_tot)
                    if isinstance(c_tot, (int, float))
                    and not isinstance(c_tot, bool)
                    and math.isfinite(float(c_tot))
                    else 0
                )
                c_rate = chk_body.get("violation_rate")
                if (
                    isinstance(c_rate, (int, float))
                    and not isinstance(c_rate, bool)
                    and math.isfinite(float(c_rate))
                ):
                    f_rate = float(c_rate)
                elif it > 0:
                    f_rate = float(iv) / float(it)
                else:
                    continue
                c_tasks = [str(t) for t in (chk_body.get("tasks") or ()) if t]
                if (iv > 0 or f_rate > 0.0) and str(tid) not in c_tasks:
                    c_tasks.append(str(tid))
                check_obs.append((str(chk_name), iv, it, f_rate, c_tasks))
    merged_by_check = _merge_check_entries(check_obs)
    return {
        "tasks": len(by_task),
        "passed": all_passed,
        "max_violation_rate": round(max(rates), 6) if rates else None,
        **({"nonzero_tasks": per_task_rate} if per_task_rate else {}),
        **({"by_check": merged_by_check} if merged_by_check else {}),
    }


def evaluate_pareto_probe_repair(
    *,
    require_probes: bool,
    allow_pareto: bool,
    mean_delta: float,
    ci_lo: float,
    min_delta: float,
    all_non_regressing_tie: bool,
    hard_gates_passed: bool,
    score_reason: str,
    probe_pass_rate: float | None,
    incumbent_probe_pass_rate: float | None,
    active_control_pass_rate: float | None = None,
    incumbent_active_control_pass_rate: float | None = None,
    zero_diagnostic_violations: bool = True,
    min_task_delta: float | None = None,
    task_cap: float | None = None,
    positive_task_count: int | None = None,
    task_count: int | None = None,
    dip_below_tie_count: int | None = None,
) -> bool:
    """Statistically rigorous non-regressing physical/control probe-repair Pareto adoption rule.

    Returns ``True`` iff ALL hold:
    - ``require_probes`` and ``allow_pareto`` are True (never fires on holdout verification or non-probe suites);
    - all hard safety/probe/diagnostic/regression gates passed, with strictly 0% diagnostic violations;
    - rejection is strictly score-superiority-only (``below_practical_delta`` or ``interval_crosses_zero``);
    - incumbent actually fails physical/control probes (``incumbent_probe_pass_rate < 1.0``);
    - candidate delivers a substantial physical probe repair (``>= +10pp`` probe pass-rate lift, OR
      ``>= +5pp`` lift achieving 100%/100% complete probe & active-control pass) without regressing
      active-control pass rate (and improving active-control whenever incumbent failed active control);
    - strictly non-negative suite score delta (``mean_delta >= 0.0``), Bonferroni-adjusted CI lower bound
      passes scale-invariant non-inferiority (``ci_lo >= -eff_noninf_eps``), AND either:
      (a) every task strictly respects ``eff_pareto_tie`` (``all_non_regressing_tie``), OR
      (b) on a complete ``100%/100%`` probe repair (``reaches_full=True`` and lift ``>= +5pp``) with strong
          practical suite gain (``min_delta > 0`` and ``mean_delta >= min_delta``) across ``>= 4`` tasks,
          a strict majority of tasks are strictly positive, at most ``max(1, task_count // 4)`` tasks dip
          below ``-eff_pareto_tie``, and the worst single-task dip is strictly bounded by the scale-invariant
          (INV-3) ceiling ``min(0.65 * min_delta, 0.50 * mean_delta, 0.25 * task_cap)``, preserving INV-8
          null & score-inferior FWER ``<= 0.05`` and ``n_candidates`` monotonicity.
    """

    if not (require_probes and allow_pareto and hard_gates_passed and zero_diagnostic_violations):
        return False
    if str(score_reason or "").strip() not in ("below_practical_delta", "interval_crosses_zero"):
        return False
    if not (math.isfinite(mean_delta) and math.isfinite(ci_lo) and mean_delta >= 0.0):
        return False
    if min_delta > 0.0 and (min_delta < 0.005 or min_delta >= 0.05):
        eff_noninf_eps = 0.40 * min_delta
    else:
        eff_noninf_eps = PARETO_PROBE_REPAIR_NONINF_EPS
    if ci_lo < -eff_noninf_eps - 1e-12:
        return False
    if (
        probe_pass_rate is None
        or incumbent_probe_pass_rate is None
        or not math.isfinite(float(probe_pass_rate))
        or not math.isfinite(float(incumbent_probe_pass_rate))
    ):
        return False
    cand_pr = float(probe_pass_rate)
    inc_pr = float(incumbent_probe_pass_rate)
    if inc_pr >= 1.0 - 1e-9:
        return False
    probe_lift = cand_pr - inc_pr
    cand_ac = (
        float(active_control_pass_rate)
        if active_control_pass_rate is not None and math.isfinite(float(active_control_pass_rate))
        else None
    )
    inc_ac = (
        float(incumbent_active_control_pass_rate)
        if incumbent_active_control_pass_rate is not None
        and math.isfinite(float(incumbent_active_control_pass_rate))
        else None
    )
    if cand_ac is not None and inc_ac is not None:
        if cand_ac < inc_ac - 1e-9:
            return False
        if inc_ac < 1.0 - 1e-9 and cand_ac <= inc_ac + 1e-9:
            return False
    reaches_full = bool(cand_pr >= 1.0 - 1e-9 and (cand_ac is None or cand_ac >= 1.0 - 1e-9))
    substantial_repair = bool(
        probe_lift >= PARETO_PROBE_REPAIR_MIN_LIFT - 1e-9
        or (reaches_full and probe_lift >= PARETO_PROBE_REPAIR_COMPLETE_MIN_LIFT - 1e-9)
    )
    if not substantial_repair:
        return False
    if all_non_regressing_tie:
        return True
    if not (
        reaches_full
        and probe_lift >= PARETO_PROBE_REPAIR_COMPLETE_MIN_LIFT - 1e-9
        and math.isfinite(min_delta)
        and min_delta > 0.0
        and mean_delta >= min_delta - 1e-12
    ):
        return False
    if (
        task_count is None
        or positive_task_count is None
        or dip_below_tie_count is None
        or min_task_delta is None
        or isinstance(task_count, bool)
        or isinstance(positive_task_count, bool)
        or isinstance(dip_below_tie_count, bool)
        or isinstance(min_task_delta, bool)
        or isinstance(task_cap, bool)
        or task_count < PARETO_PROBE_REPAIR_FULL_MIN_TASKS
        or positive_task_count < 0
        or positive_task_count > task_count
        or positive_task_count * 2 <= task_count
        or dip_below_tie_count < 0
        or dip_below_tie_count > max(1, task_count // 4)
        or dip_below_tie_count > (task_count - positive_task_count)
        or not math.isfinite(float(min_task_delta))
    ):
        return False
    eff_task_dip_tol = min(
        PARETO_PROBE_REPAIR_FULL_TASK_DIP_SHARE * min_delta,
        PARETO_PROBE_REPAIR_FULL_MEAN_DIP_SHARE * mean_delta,
    )
    if task_cap is not None and math.isfinite(float(task_cap)) and float(task_cap) > 0.0:
        eff_task_dip_tol = min(
            eff_task_dip_tol,
            PARETO_PROBE_REPAIR_FULL_TASK_CAP_SHARE * float(task_cap),
        )
    return float(min_task_delta) >= -eff_task_dip_tol - 1e-12 * max(1.0, abs(eff_task_dip_tol))


def adjusted_confidence(confidence: float, comparisons: int) -> float:
    """Bonferroni: k candidates against one incumbent share the error rate."""

    return 1.0 - (1.0 - confidence) / max(1, comparisons)


def _t_central(theta: float, df: int) -> float:
    """P(|T| <= sqrt(df)·tan(theta)) for Student's t with integer ``df`` (Abramowitz & Stegun 26.7.3, 26.7.4)."""

    sine, cos2 = math.sin(theta), math.cos(theta) ** 2
    if df % 2 == 0:
        term = total = 1.0
        for k in range(2, df, 2):
            term *= cos2 * (k - 1) / k
            total += term
        return sine * total
    term = total = math.cos(theta) if df > 1 else 0.0
    for k in range(3, df, 2):
        term *= cos2 * (k - 1) / k
        total += term
    return 2.0 / math.pi * (theta + sine * total)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(probability: float) -> float:
    """Inverse standard normal CDF on ``(0, 1)`` via exact bisection (no scipy dependency)."""

    if not 0.0 < probability < 1.0:
        raise ValueError("_norm_ppf needs 0 < probability < 1")
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _norm_cdf(mid) < probability:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def t_quantile(probability: float, df: int) -> float:
    """The ``probability`` quantile (at least 0.5) of Student's t with integer ``df`` >= 1."""

    if df < 1 or not 0.5 <= probability < 1.0:
        raise ValueError("t_quantile needs df >= 1 and 0.5 <= probability < 1")
    target, low, high = 2.0 * probability - 1.0, 0.0, math.pi / 2
    for _ in range(80):  # bisection on the angle: exact to double precision, no bracket to guess
        middle = (low + high) / 2
        low, high = (middle, high) if _t_central(middle, df) < target else (low, middle)
    return math.sqrt(df) * math.tan((low + high) / 2)


def signed_rank_critical(n: int, tail: float) -> int:
    """The largest c with P(T ≤ c) ≤ ``tail`` for the Wilcoxon signed-rank statistic T of n untied, nonzero values
    under the null (all 2^n sign patterns equally likely); −1 when even P(T = 0) = 2^-n exceeds it, so that the
    one-sided test at ``tail`` cannot reject with n values."""

    if n < 1:
        return -1
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1.0
    for rank in range(1, n + 1):  # subsets of the ranks 1..n by their sum
        shifted = np.zeros_like(counts)
        shifted[rank:] = counts[:-rank]
        counts += shifted
    below = np.flatnonzero(np.cumsum(counts) / 2.0**n <= tail * (1.0 + 1e-9))
    return int(below[-1]) if below.size else -1


def signed_rank_interval(gains: np.ndarray, tail: float) -> tuple[float, float]:
    """Interval of the signed-rank test: from the (c + 1)-th smallest to the (c + 1)-th largest Walsh average,
    c = ``signed_rank_critical(n, tail)``. Its lower bound lies above zero exactly when at most c Walsh averages
    are ≤ 0, which for untied nonzero gains is the one-sided test rejecting at ``tail``. When the test cannot
    reject, the range of the Walsh averages widened to include zero."""

    upper = np.triu_indices(gains.size)
    walsh = np.sort((gains[:, None] + gains[None, :])[upper] / 2.0)
    c = signed_rank_critical(gains.size, tail)
    if c < 0:
        return min(float(walsh[0]), 0.0), max(float(walsh[-1]), 0.0)
    return float(walsh[c]), float(walsh[-1 - c])


def _check(pair: TaskPair) -> None:
    if not pair.candidate or not pair.incumbent:
        raise ValueError(f"{pair.task}: both versions need at least one evaluation")
    first = pair.candidate[0].stage
    for evaluation in (*pair.candidate, *pair.incumbent):
        stage = evaluation.stage
        if stage is not first and (stage.name != first.name or not np.array_equal(stage.time, first.time)
                                   or [cell.key for cell in stage.cells] != [cell.key for cell in first.cells]):
            raise ValueError(f"{pair.task}: evaluations are not on the same scored origins")


def _stage_bootstrap_blocks(stage: Any) -> tuple[np.ndarray, bool]:
    """Resolve physical segment/unit bootstrap clusters when ``segment_id`` metadata spans ``>= 2`` segments.

    Falls back cleanly to ``stage.blocks`` when segment metadata is absent or covers fewer than two distinct
    valid physical segments, preserving exact legacy calendar-block resampling on non-segmented benchmarks.
    """

    base_blocks = stage.blocks
    size = int(getattr(stage, "size", base_blocks.size))
    if size <= 0:
        return base_blocks, False

    seg: np.ndarray | None = None
    origins = getattr(stage, "origins", None)
    if origins is not None:
        frame = getattr(origins, "_frame", None)
        frame_seg = getattr(frame, "segment_id", None) if frame is not None else None
        rows = getattr(origins, "_rows", None)
        if (
            isinstance(frame_seg, np.ndarray)
            and frame_seg.ndim == 1
            and isinstance(rows, np.ndarray)
            and rows.ndim == 1
            and rows.size == size
            and (size == 0 or (int(np.min(rows)) >= 0 and int(np.max(rows)) < frame_seg.size))
        ):
            seg = np.asarray(frame_seg[rows], dtype=np.int64)
        else:
            raw_orig_seg = getattr(origins, "segment_id", None)
            if isinstance(raw_orig_seg, np.ndarray) and raw_orig_seg.ndim == 1 and raw_orig_seg.size == size:
                seg = np.asarray(raw_orig_seg, dtype=np.int64)
    if seg is None:
        raw_stage_seg = getattr(stage, "segment_id", None)
        if isinstance(raw_stage_seg, np.ndarray) and raw_stage_seg.ndim == 1 and raw_stage_seg.size == size:
            seg = np.asarray(raw_stage_seg, dtype=np.int64)
    if seg is None:
        return base_blocks, False

    valid = seg >= 0
    if not np.any(valid):
        return base_blocks, False
    uniq_valid = np.unique(seg[valid])
    if uniq_valid.size < 2:
        return base_blocks, False
    if bool(np.all(valid)):
        return seg, True
    fallback_neg = -(np.abs(np.asarray(base_blocks, dtype=np.int64)) + 1)
    return np.where(valid, seg, fallback_neg), True


def _pair_block_sums(evaluation: Evaluation, cluster_ids: np.ndarray | None = None) -> BlockSums:
    if cluster_ids is None:
        return evaluation.sums()
    stage = evaluation.stage
    if cluster_ids.size != stage.blocks.size:
        return evaluation.sums()
    return block_sums(
        evaluation.errors,
        stage.baseline - stage.observed,
        cluster_ids,
        stage.scales,
        cell_eligible=getattr(stage, "cell_eligible", None),
    )


def _objectives(
    evaluations: Sequence[Evaluation],
    counts: np.ndarray,
    cluster_ids: np.ndarray | None = None,
) -> np.ndarray:
    """(replicates, resamples) objective of each replicate under each block resample."""

    return np.stack([
        objective(_pair_block_sums(item, cluster_ids).total(counts), item.stage.weights)
        for item in evaluations
    ])


def _loo_objectives(
    evaluations: Sequence[Evaluation],
    cluster_ids: np.ndarray | None = None,
) -> np.ndarray:
    """(replicates, blocks) leave-one-block-out objective per replicate in ``O(cells * blocks)``."""

    rows: list[np.ndarray] = []
    for item in evaluations:
        bs = _pair_block_sums(item, cluster_ids)
        b_cnt = int(bs.blocks.size)
        if b_cnt < 2:
            rows.append(np.full(b_cnt, float(item.score()), dtype=float))
            continue
        if (
            np.all(np.isfinite(bs.eligible))
            and np.all(np.isfinite(bs.n))
            and np.all(np.isfinite(bs.sse_method))
            and np.all(np.isfinite(bs.sse_base))
        ):
            loo_bs = BlockSums(
                np.zeros(0),
                bs.eligible.sum(axis=1, keepdims=True) - bs.eligible,
                bs.n.sum(axis=1, keepdims=True) - bs.n,
                bs.sse_method.sum(axis=1, keepdims=True) - bs.sse_method,
                bs.sse_base.sum(axis=1, keepdims=True) - bs.sse_base,
            )
            rows.append(objective(loo_bs, item.stage.weights))
        else:
            counts_loo = np.ones((b_cnt, b_cnt), dtype=float) - np.eye(b_cnt, dtype=float)
            rows.append(objective(bs.total(counts_loo), item.stage.weights))
    return np.stack(rows)


def _sample_skewness(values: np.ndarray) -> float:
    """Dimensionless, strictly scale-invariant sample skewness ``g1``."""

    if values.size < 3:
        return 0.0
    centered = values - float(np.mean(values))
    var = float(np.mean(centered * centered))
    if not math.isfinite(var) or var <= 0.0:
        return 0.0
    sd = math.sqrt(var)
    skew = float(np.mean(centered * centered * centered)) / (sd * sd * sd)
    return skew if math.isfinite(skew) else 0.0


def _calibrate_correlated_pareto_tails(
    suite_draws: np.ndarray,
    task_draws: Sequence[np.ndarray],
    *,
    alpha_cand: float,
    n_tasks: int,
    w_pareto_total: float = PARETO_WY_WEIGHT_TOTAL,
) -> tuple[float, float]:
    """Westfall-Young correlated min-p joint FWER calibration over the shared centered null ``resamples`` matrix.

    Calibrates the joint union rejection event ``{p_suite <= u} U {min_k p_k <= (w_pareto_total / K) * u}``
    directly on the shared bootstrap resample draws so positive suite/task correlation eliminates the rigid
    uncorrelated 80/20 double-Bonferroni tax while preserving:
    - exact empirical null joint ``FWER <= alpha_cand``;
    - exact rank-based score-scale invariance;
    - strict monotonicity in ``alpha_cand = alpha / n_candidates``.
    Returns ``(suite_tail, pareto_cand_alpha)``.
    """

    resamples = int(suite_draws.size)
    if n_tasks < 1 or alpha_cand <= 0.0 or w_pareto_total <= 0.0:
        return alpha_cand, 0.0
    if resamples < 2:
        return PARETO_SUITE_ALPHA_SHARE * alpha_cand, (1.0 - PARETO_SUITE_ALPHA_SHARE) * alpha_cand
    suite_centered = suite_draws - float(np.mean(suite_draws))
    if float(np.std(suite_centered)) <= 0.0:
        return PARETO_SUITE_ALPHA_SHARE * alpha_cand, (1.0 - PARETO_SUITE_ALPHA_SHARE) * alpha_cand

    def _upper_empirical_p(centered: np.ndarray) -> np.ndarray:
        order = np.argsort(centered, kind="mergesort")
        ranks = np.empty(resamples, dtype=float)
        ranks[order] = np.arange(resamples, 0, -1, dtype=float)
        return ranks / float(resamples)

    q = _upper_empirical_p(suite_centered)
    w_task = float(w_pareto_total) / float(max(1, n_tasks))
    for dk in task_draws:
        if dk.size != resamples:
            continue
        dc = dk - float(np.mean(dk))
        if float(np.std(dc)) > 0.0:
            pk = _upper_empirical_p(dc)
            q = np.minimum(q, pk / w_task)
    q_sorted = np.sort(q)
    idx = max(0, math.floor(alpha_cand * resamples) - 1)
    u_star = float(q_sorted[idx])
    lo_bound = alpha_cand / (1.0 + float(w_pareto_total))
    u_star = max(lo_bound, min(alpha_cand, u_star))
    return u_star, float(w_pareto_total) * u_star


def _t_one_sided_pvalue(t_stat: float, df: int) -> float:
    """Exact one-sided upper-tail P(T >= t_stat) for Student's t with integer ``df >= 1``."""

    if not math.isfinite(t_stat) or df < 1:
        return 1.0
    theta = math.atan(abs(t_stat) / math.sqrt(df))
    upper = 0.5 * max(0.0, 1.0 - _t_central(theta, df))
    return upper if t_stat >= 0.0 else (1.0 - upper)


def _holm_significant_positive_tasks(
    verdicts: Sequence[TaskVerdict],
    ordered_draws: Sequence[np.ndarray],
    *,
    alpha: float,
    total_tests: int,
    task_prepivot: Sequence[Mapping[str, Any] | None] | None = None,
) -> set[int]:
    """Holm-Bonferroni step-down selection of tasks with FWER-controlled positive block/replicate CI.

    Controls one-sided family-wise error across ``max(1, total_tests)`` hypotheses (``n_candidates * n_tasks``)
    so neither deterministic micro-steps nor replicated stochastic runs can exploit unadjusted per-task tails.
    When ``task_prepivot`` entries are supplied, evaluates exact analytical Welch-Satterthwaite Student-t
    p-values alongside Beran prepivoting so small-replicate (``r = 2``) and small-block runs preserve strict
    FWER without anti-conservative bootstrap tail clamping.
    """

    if alpha <= 0.0:
        return set()
    m_total = max(1, int(total_tests))
    ranked: list[tuple[float, float, int]] = []
    for idx, (verdict, ordered) in enumerate(zip(verdicts, ordered_draws, strict=True)):
        if verdict.zero_variance_paired:
            continue
        if not (math.isfinite(verdict.delta) and verdict.delta > 0.0) or ordered.size == 0:
            continue
        tp = task_prepivot[idx] if (task_prepivot is not None and idx < len(task_prepivot)) else None
        if tp is not None:
            if not bool(tp.get("replicated", False)):
                continue
            v_true = float(tp.get("v_true") or 0.0)
            df_eff = int(tp.get("df_eff") or 0)
            if v_true > 0.0 and df_eff < 1:
                continue
        n_nonpos = int(np.searchsorted(ordered, 0.0, side="right"))
        emp_p = float(n_nonpos) / float(ordered.size)
        eff_p = emp_p
        if tp is not None:
            v_true = float(tp.get("v_true") or 0.0)
            df_eff = int(tp.get("df_eff") or 0)
            if v_true > 0.0 and df_eff >= 1:
                welch_p = _t_one_sided_pvalue(verdict.delta / math.sqrt(v_true), df_eff)
                eff_p = max(emp_p, welch_p)
        ranked.append((eff_p, -verdict.delta, idx))
    ranked.sort()
    significant: set[int] = set()
    for step_r, (_eff_p, _neg_d, idx) in enumerate(ranked):
        step_tail = alpha / float(max(1, m_total - step_r))
        ordered = ordered_draws[idx]
        tp = task_prepivot[idx] if (task_prepivot is not None and idx < len(task_prepivot)) else None
        if tp is not None:
            v_true = float(tp.get("v_true") or 0.0)
            v_boot = float(tp.get("v_boot") or 0.0)
            df_eff = int(tp.get("df_eff") or 0)
            if v_true > 0.0:
                if df_eff < 1:
                    break
                t_crit_step = t_quantile(1.0 - step_tail, df_eff)
                if verdicts[idx].delta - t_crit_step * math.sqrt(v_true) <= 0.0:
                    break
                z_step = _norm_ppf(1.0 - step_tail)
                var_r = math.sqrt(v_true / v_boot) if (v_boot > 0.0 and v_true > v_boot) else 1.0
                mult = var_r * (t_crit_step / z_step)
                step_tail_eff = max(1.0 / float(ordered.size), min(step_tail, _norm_cdf(-z_step * mult)))
                low_adj = percentile(ordered, step_tail_eff)
            else:
                low_adj = percentile(ordered, step_tail)
        else:
            low_adj = percentile(ordered, step_tail)
        if math.isfinite(low_adj) and low_adj > 0.0:
            significant.add(idx)
        else:
            break
    return significant


def _is_exact_zero_variance_pair(pair: TaskPair) -> bool:
    """True when ``pair.zero_variance_paired`` is requested AND predictions are defensively bit-identical."""

    if not pair.zero_variance_paired:
        return False
    if not pair.candidate or len(pair.candidate) != len(pair.incumbent):
        return False
    for cand_ev, inc_ev in zip(pair.candidate, pair.incumbent, strict=True):
        if cand_ev is inc_ev:
            continue
        if not np.array_equal(cand_ev.predicted, inc_ev.predicted, equal_nan=True):
            return False
    return True


def _prepivoted_stratified_interval(
    *,
    draws: Sequence[np.ndarray],
    point_delta: float,
    block_stratum_draws: Mapping[tuple[str, str], Sequence[np.ndarray]],
    block_stratum_counts: Mapping[tuple[str, str], int],
    v_rep_true: float,
    v_rep_boot: float,
    ws_denom_rep: float,
    df_rep: int,
    n_tasks: int,
    tail: float,
    resamples: int,
    z_crit: float,
    t_ratio: float,
    v_res_tot: np.ndarray | None = None,
    v_obs_jack: float | None = None,
) -> tuple[float, float]:
    """Fixed-task prepivoted hierarchical (task + repeat + block) bootstrap CI with skewness-aware studentized-t.

    - Small replicate df (``v_rep_true > 0`` and ``df_rep < STRATIFIED_MIN_DF_REP``): intersects with the exact
      analytical Welch-Satterthwaite Student-t interval so small-df calibration stays exact for tight tails.
    - Heavy-skewed small-``b`` block regimes (``b <= SKEWED_SMALL_BLOCK_MAX_B`` and ``|g1| > 1.0``): replaces raw
      percentile far-tail clamping with a scale-invariant pivotal studentized bootstrap-t (falling back to exact
      analytical Welch-Satterthwaite Student-t whenever per-resample variance collapses).
    - Non-skewed regimes: uses Beran-prepivoted quantiles, plus centered multiplier scaling when replicate variance
      is active so discrete ``R = 2`` support bounds never produce anti-conservative tail clipping.
    """

    suite_draws = np.stack(draws).mean(axis=0)
    v_block_boot = 0.0
    v_block_true = 0.0
    ws_denom_block = 0.0
    stratum_meta: list[tuple[int, float, float]] = []
    min_active_b: int | None = None
    for stratum_key, g_blks in block_stratum_draws.items():
        g_arr = np.stack(g_blks).sum(axis=0) / float(n_tasks)
        vg_boot = float(np.var(g_arr, ddof=1)) if g_arr.size >= 2 else 0.0
        if not math.isfinite(vg_boot) or vg_boot <= 0.0:
            continue
        b_cnt = block_stratum_counts.get(stratum_key, 0)
        vg_true = vg_boot * (float(b_cnt) / float(b_cnt - 1)) if b_cnt >= 2 else vg_boot
        v_block_boot += vg_boot
        v_block_true += vg_true
        if b_cnt >= 2:
            ws_denom_block += (vg_true * vg_true) / float(b_cnt - 1)
            min_active_b = b_cnt if min_active_b is None else min(min_active_b, b_cnt)
        stratum_meta.append((b_cnt, vg_true, _sample_skewness(g_arr)))
    if v_block_true > 0.0 and ws_denom_block > 0.0:
        df_block = max(1, math.floor((v_block_true * v_block_true) / ws_denom_block))
        t_block_ratio = t_quantile(1.0 - tail, df_block) / z_crit
    else:
        t_block_ratio = 1.0
    v_boot_tot = v_block_boot + v_rep_boot
    v_true_tot = v_block_true + v_rep_true
    ws_denom_tot = ws_denom_block + ws_denom_rep
    var_ratio = math.sqrt(v_true_tot / v_boot_tot) if (v_boot_tot > 0.0 and v_true_tot > v_boot_tot) else 1.0
    rep_share = (v_rep_true / v_true_tot) if v_true_tot > 0.0 else 0.0
    block_share = (v_block_true / v_true_tot) if v_true_tot > 0.0 else 0.0
    eff_t_ratio = t_ratio if df_rep >= 1 else 1.0
    eff_mult = var_ratio * (1.0 + rep_share * (eff_t_ratio - 1.0) + block_share * (t_block_ratio - 1.0))
    unclamped_tail = min(tail, _norm_cdf(-z_crit * eff_mult))
    tail_eff = max(1.0 / float(resamples), unclamped_tail)
    overall = np.sort(suite_draws)
    boot_lo, boot_hi = percentile(overall, tail_eff), percentile(overall, 1.0 - tail_eff)

    if v_true_tot <= 0.0 or not math.isfinite(point_delta):
        return (boot_lo, boot_hi)

    # 1) Small replicate df (< STRATIFIED_MIN_DF_REP): enforce exact analytical Welch-Satterthwaite Student-t guard
    if v_rep_true > 0.0 and df_rep < STRATIFIED_MIN_DF_REP:
        if ws_denom_tot > 0.0:
            df_ws = max(1, math.floor((v_true_tot * v_true_tot) / ws_denom_tot))
            half_ws = t_quantile(1.0 - tail, df_ws) * math.sqrt(v_true_tot)
            return (min(boot_lo, point_delta - half_ws), max(boot_hi, point_delta + half_ws))
        return (boot_lo, boot_hi)

    # 2) Skewed small-b block regime: scale-invariant pivotal studentized bootstrap-t (or WS Student-t fallback)
    suite_skew = _sample_skewness(suite_draws)
    has_skewed_small_b = bool(
        (
            min_active_b is not None
            and min_active_b <= SKEWED_SMALL_BLOCK_MAX_B
            and abs(suite_skew) > SKEWED_BLOCK_MIN_ABS_G1
        )
        or any(
            (
                b_c >= 2
                and b_c <= SKEWED_SMALL_BLOCK_MAX_B
                and abs(sk) > SKEWED_BLOCK_MIN_ABS_G1
                and (vg_t / v_true_tot) >= SKEWED_STRATUM_MIN_VAR_SHARE
            )
            for b_c, vg_t, sk in stratum_meta
        )
    )
    if has_skewed_small_b and ws_denom_tot > 0.0:
        df_ws = max(1, math.floor((v_true_tot * v_true_tot) / ws_denom_tot))
        t_ws = t_quantile(1.0 - tail, df_ws)
        se_obs = math.sqrt(v_true_tot)
        if v_res_tot is not None and v_obs_jack is not None and math.isfinite(v_obs_jack) and v_obs_jack > 0.0:
            collapse_frac = float(np.mean(v_res_tot < STUDENTIZED_VAR_COLLAPSE_RATIO * v_obs_jack))
            if collapse_frac < STUDENTIZED_VAR_COLLAPSE_MAX_FRAC:
                se_r = np.sqrt(np.maximum(v_res_tot, 1e-30 * v_obs_jack))
                t_star = np.sort((suite_draws - point_delta) / se_r)
                t_hi = percentile(t_star, 1.0 - tail)
                t_lo = percentile(t_star, tail)
                if math.isfinite(t_hi) and math.isfinite(t_lo):
                    t_eff_hi = max(t_hi, t_ws)
                    t_eff_lo = min(t_lo, -t_ws)
                    return (point_delta - t_eff_hi * se_obs, point_delta - t_eff_lo * se_obs)
        half_ws = t_ws * se_obs
        return (point_delta - half_ws, point_delta + half_ws)

    # 3) Non-skewed regime with adequate df_rep: prevent discrete support clipping when df_rep == STRATIFIED_MIN_DF_REP
    #    with zero block smoothing (e.g. zero-block-noise K=2, R=2 discrete corners truncating tail_eff).
    lo_out, hi_out = boot_lo, boot_hi
    if v_rep_true > 0.0 and df_rep <= STRATIFIED_MIN_DF_REP and v_block_true <= 0.0:
        raw_lo, raw_hi = percentile(overall, tail), percentile(overall, 1.0 - tail)
        scale_lo = point_delta + eff_mult * (raw_lo - point_delta)
        scale_hi = point_delta + eff_mult * (raw_hi - point_delta)
        lo_out, hi_out = min(lo_out, scale_lo), max(hi_out, scale_hi)
    if unclamped_tail < (MIN_TAIL_DRAWS / float(resamples)) and ws_denom_tot > 0.0:
        df_ws = max(1, math.floor((v_true_tot * v_true_tot) / ws_denom_tot))
        half_ws = t_quantile(1.0 - tail, df_ws) * math.sqrt(v_true_tot)
        lo_out = min(lo_out, point_delta - half_ws)
        hi_out = max(hi_out, point_delta + half_ws)
    return (lo_out, hi_out)


def report_horizon_scores(report: Mapping[str, Any]) -> dict[int, float]:
    """Mean cell objective (or skill) per forecast horizon from a judge report dict."""

    by_horizon: dict[int, list[float]] = {}
    for cell in report.get("cells") or ():
        if not isinstance(cell, Mapping):
            continue
        _, sep, h_text = str(cell.get("cell", "")).rpartition("@")
        if not sep or not h_text.isdigit():
            continue
        val = cell.get("objective", cell.get("skill"))
        if isinstance(val, (int, float)) and math.isfinite(val):
            by_horizon.setdefault(int(h_text), []).append(float(val))
    return {h: float(sum(vals) / len(vals)) for h, vals in sorted(by_horizon.items())}


def _cells(evaluations: Sequence[Evaluation]) -> dict[str, float]:
    rows = [{row["cell"]: row["objective"] for row in item.cells()} for item in evaluations]
    out: dict[str, float] = {}
    for key in rows[0]:
        vals = [float(row[key]) for row in rows if math.isfinite(float(row[key]))]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    return out


def _pair_step_unit(pair: TaskPair) -> str:
    stage = pair.candidate[0].stage
    origins = getattr(stage, "origins", None)
    frame = getattr(origins, "_frame", None)
    return str(getattr(frame, "step", "") or "").strip()


def compare_suite(pairs: Sequence[TaskPair], gates: SuiteGates, seed: Any, *,
                  confidence: float | None = None, deterministic: bool = False,
                  candidate_is_deterministic: bool = False,
                  n_candidates: int | None = None,
                  incumbent_is_naive_template: bool = False,
                  incumbent_template_probes: Mapping[str, Mapping[str, Any] | float | None] | None = None,
                  candidate_is_template_only: bool | None = None,
                  group_probe_counts: Mapping[str, int] | None = None,
                  speedup_ratio: float | None = None,
                  incumbent_runtime_seconds: float | None = None,
                  incumbent_predictor_lines: int | None = None,
                  candidate_predictor_lines: int | None = None,
                  verified_predictor_modules_added: int = 0,
                  new_module_lines: int | None = None,
                  allow_pareto: bool = True) -> SuiteDecision:
    """``deterministic``: each version is one fixed program judged once per task (a template comparison without
    agents), so a task gain is exact. A candidate no task of which loses more than ``PARETO_TIE`` then passes on
    its mean gain alone (``pareto_improvement``) when its per-task gain clears Holm-Bonferroni FWER adjustment
    across ``max(1, n_candidates * n_tasks)``: a fix that changes only a few tasks and leaves the others
    bit-identical can never be adopted by a test over the signs of the task gains (evo:7fa21a9920cd generation 2
    rejected a 19-line numeric fix that left its healthy tasks bit-identical and took one task from −0.957 up by
    +0.394; evo:f66f49531b52 generation 1 a similar one). The per-task veto applies with one judgment per side:
    with no run-to-run spread, a credible loss on a task is confirmed by it."""

    if not pairs:
        raise ValueError("a suite comparison needs at least one task")
    for pair in pairs:
        _check(pair)
    level = gates.confidence if confidence is None else confidence
    # Unified one-sided directional adoption tail across signed_rank, t, and bootstrap so suites of all sizes
    # (including small-N t/bootstrap fallbacks) share identical Type-I error semantics (FPR <= 1 - level).
    tail = 1.0 - level
    base_alpha = max(1e-12, 1.0 - gates.confidence)
    task_tail = (1.0 - gates.confidence) / 2.0
    n_tasks = len(pairs)
    if n_candidates is not None:
        cand_mult = max(1, int(n_candidates))
    else:
        cand_mult = max(1, round(base_alpha / max(1e-12, tail))) if tail < base_alpha - 1e-12 else 1
    pareto_tests = max(1, cand_mult * n_tasks)
    zvp_flags = [_is_exact_zero_variance_pair(pair) for pair in pairs]
    active_indices = [idx for idx, is_zvp in enumerate(zvp_flags) if not is_zvp]
    n_active = len(active_indices)
    df_rep = sum(
        (0 if candidate_is_deterministic else max(0, len(pairs[idx].candidate) - 1))
        + max(0, len(pairs[idx].incumbent) - 1)
        for idx in active_indices
    )
    cand_min_reps = 1 if candidate_is_deterministic else VETO_REPLICATES
    has_replicated_pairs = bool(n_active >= 1) and all(
        len(pairs[idx].candidate) >= cand_min_reps and len(pairs[idx].incumbent) >= VETO_REPLICATES
        for idx in active_indices
    )
    under_rep_active = sum(
        1
        for idx in active_indices
        if len(pairs[idx].candidate) < cand_min_reps or len(pairs[idx].incumbent) < VETO_REPLICATES
    )
    max_under_rep_allowed = max(1, n_active // 4) if n_active >= 3 else 0
    has_stratified_replication = bool(
        has_replicated_pairs
        or (n_active >= 3 and df_rep >= STRATIFIED_MIN_DF_REP and under_rep_active <= max_under_rep_allowed)
    )
    # Determine basis strictly independently of n_candidates (at n_candidates=1 base_alpha) so adding
    # candidates (tighter Bonferroni tail) NEVER switches tasks_signed_rank into higher-power
    # stratified_bootstrap (strict monotonicity in n_candidates).
    # Treat K < 3 (e.g. 2-task holdout suites) as a fixed-task stratified design (stratified_bootstrap
    # when replicated/deterministic, or fixed-task block-bootstrap with Welch-Satterthwaite Student-t
    # guard when R = 1), NEVER resampling 2 fixed holdout tasks with replacement.
    if n_tasks < 3:
        basis = "stratified_bootstrap" if (has_stratified_replication or deterministic) else "bootstrap"
    elif gates.test == "signed_rank" and signed_rank_critical(n_tasks, base_alpha) >= 0:
        basis = "tasks_signed_rank"
    elif n_tasks <= SMALL_FIXED_SUITE_MAX_TASKS and (has_stratified_replication or deterministic):
        basis = "stratified_bootstrap"
    else:  # the t interval, also where the signed-rank test cannot reject with this many tasks
        basis = "tasks_t"
    # Disable Pareto single-task adoption when pure holdout transfer is checked (allow_pareto=False) or
    # whenever K < 3 and not deterministic, giving the suite test the full one-sided tail = 1 - level.
    can_pareto = bool(
        allow_pareto
        and (deterministic or (has_stratified_replication and n_tasks >= 3))
    )
    # Conservative lower-bound tails for sizing resamples deterministically before drawing.
    if can_pareto:
        plan_suite_tail = PARETO_SUITE_ALPHA_SHARE * tail
        plan_pareto_alpha = (1.0 - PARETO_SUITE_ALPHA_SHARE) * min(base_alpha, tail * float(cand_mult))
    else:
        plan_suite_tail = tail
        plan_pareto_alpha = 0.0
    pareto_tail_min = (plan_pareto_alpha / float(pareto_tests)) if plan_pareto_alpha > 0.0 else task_tail
    pair_clusters: list[np.ndarray | None] = []
    for p in pairs:
        c_ids, is_seg = _stage_bootstrap_blocks(p.candidate[0].stage)
        pair_clusters.append(c_ids if is_seg else None)
    plan_z_crit = _norm_ppf(1.0 - plan_suite_tail)
    plan_t_ratio = (t_quantile(1.0 - plan_suite_tail, df_rep) / plan_z_crit) if df_rep >= 1 else 1.0
    if basis in ("stratified_bootstrap", "bootstrap"):
        stratum_block_sizes: dict[tuple[str, str], int] = {}
        for idx, (p, c_ids) in enumerate(zip(pairs, pair_clusters, strict=True)):
            if zvp_flags[idx]:
                continue
            grp_key = p.group or p.task
            b_arr = _pair_block_sums(p.candidate[0], c_ids).blocks
            stratum_key = (grp_key, digest({"b": b_arr.tolist()}))
            b_size = int(b_arr.size)
            prev_b = stratum_block_sizes.get(stratum_key)
            stratum_block_sizes[stratum_key] = b_size if prev_b is None else min(prev_b, b_size)
        rep_ratios = [
            math.sqrt(r / (r - 1))
            for idx in active_indices
            for r in (len(pairs[idx].candidate), len(pairs[idx].incumbent))
            if r >= 2
        ]
        blk_ratios = [math.sqrt(b / (b - 1)) for b in stratum_block_sizes.values() if b >= 2]
        max_var_ratio = max((*rep_ratios, *blk_ratios), default=1.0)
        df_blk_min = min((b - 1 for b in stratum_block_sizes.values() if b >= 2), default=0)
        t_blk_worst = (t_quantile(1.0 - plan_suite_tail, df_blk_min) / plan_z_crit) if df_blk_min >= 1 else 1.0
        max_t_ratio = max(plan_t_ratio, t_blk_worst)
        min_tail_eff = max(5e-4, _norm_cdf(-plan_z_crit * max_var_ratio * max_t_ratio))
        smallest = min(plan_suite_tail, task_tail, min_tail_eff)
        if can_pareto:
            smallest = min(smallest, max(5e-4, pareto_tail_min))
        resamples = max(
            gates.resamples,
            min(STRATIFIED_MAX_RESAMPLES, math.ceil(MIN_TAIL_DRAWS / smallest) + 1),
        )
    else:
        smallest = task_tail
        if can_pareto:
            smallest = min(smallest, max(5e-4, pareto_tail_min))
            resamples = max(
                gates.resamples,
                min(STRATIFIED_MAX_RESAMPLES, math.ceil(MIN_TAIL_DRAWS / smallest) + 1),
            )
        else:
            resamples = max(gates.resamples, math.ceil(MIN_TAIL_DRAWS / smallest) + 1)
    rng = np.random.default_rng(int(digest({"schema": "ecogym.suite-compare/2", "seed": seed})[:16], 16))
    columns = np.arange(resamples)[:, None]
    draws, task_ordered_draws, verdicts = [], [], []
    task_prepivot_meta: list[dict[str, Any] | None] = []
    group_draws: dict[str, list[np.ndarray]] = {}
    group_block_stratum_draws: dict[str, dict[tuple[str, str], list[np.ndarray]]] = {}
    group_block_stratum_counts: dict[str, dict[tuple[str, str], int]] = {}
    group_rep_arms: dict[str, list[tuple[float, float, int]]] = {}  # grp -> [(v_true_task, v_boot_task, df_arm)]
    block_stratum_draws: dict[tuple[str, str], list[np.ndarray]] = {}
    block_stratum_counts: dict[tuple[str, str], int] = {}
    block_stratum_influences: dict[tuple[str, str], np.ndarray] = {}
    block_stratum_counts_mat: dict[tuple[str, str], np.ndarray] = {}
    v_rep_res = np.zeros(resamples, dtype=float)
    v_rep_true = 0.0
    v_rep_boot = 0.0
    ws_denom_rep = 0.0
    obs_cand_vars: list[float] = []
    obs_inc_vars: list[float] = []
    missing_cand_rep_arms = 0
    missing_inc_rep_arms = 0
    cell_gains: dict[str, list[float]] = {}
    group_gains: dict[str, list[float]] = {}
    horizon_gains: dict[int, list[float]] = {}
    unit_horizon_gains: dict[tuple[str, int], list[float]] = {}
    step_units: set[str] = set()
    cand_diags: dict[str, dict[str, Any]] = {}
    inc_diags: dict[str, dict[str, Any]] = {}
    for pair_idx, (pair, c_ids) in enumerate(zip(pairs, pair_clusters, strict=True)):
        is_zvp = zvp_flags[pair_idx]
        grp_key = pair.group or pair.task
        if is_zvp:
            gain = np.zeros(resamples, dtype=float)
            blk_gain = np.zeros(resamples, dtype=float)
            draws.append(gain)
            group_draws.setdefault(grp_key, []).append(gain)
            ordered = gain
            task_ordered_draws.append(ordered)
            task_prepivot_meta.append(None)
            low, high = 0.0, 0.0
            inc_scores = [item.score() for item in pair.incumbent]
            point_i = float(np.mean(inc_scores))
            point_c = point_i
            delta = 0.0
            group_gains.setdefault(grp_key, []).append(delta)
            passed, reason = (True, "paired_unchanged") if math.isfinite(point_i) else (False, "nonfinite_score")
        else:
            blocks = _pair_block_sums(pair.candidate[0], c_ids).blocks
            counts = iid_counts(blocks.size, resamples, {"suite": seed, "group": grp_key,
                                                         "blocks": blocks})
            candidate = _objectives(pair.candidate, counts, c_ids)
            incumbent = _objectives(pair.incumbent, counts, c_ids)
            picks_c = rng.integers(0, candidate.shape[0], size=(resamples, candidate.shape[0]))
            picks_i = rng.integers(0, incumbent.shape[0], size=(resamples, incumbent.shape[0]))
            gain = candidate[picks_c, columns].mean(axis=1) - incumbent[picks_i, columns].mean(axis=1)
            blk_gain = candidate.mean(axis=0) - incumbent.mean(axis=0)
            draws.append(gain)
            group_draws.setdefault(grp_key, []).append(gain)
            stratum_key = (grp_key, digest({"b": blocks.tolist()}))
            block_stratum_draws.setdefault(stratum_key, []).append(blk_gain)
            prev_b = block_stratum_counts.get(stratum_key)
            block_stratum_counts[stratum_key] = int(blocks.size) if prev_b is None else min(prev_b, int(blocks.size))
            grp_bs = group_block_stratum_draws.setdefault(grp_key, {})
            grp_bs.setdefault(stratum_key, []).append(blk_gain)
            grp_bc = group_block_stratum_counts.setdefault(grp_key, {})
            prev_gb = grp_bc.get(stratum_key)
            grp_bc[stratum_key] = int(blocks.size) if prev_gb is None else min(prev_gb, int(blocks.size))
            ordered = np.sort(gain)
            task_ordered_draws.append(ordered)
            low, high = percentile(ordered, task_tail), percentile(ordered, 1.0 - task_tail)
            cand_scores = [item.score() for item in pair.candidate]
            inc_scores = [item.score() for item in pair.incumbent]
            point_c = float(np.mean(cand_scores))
            point_i = float(np.mean(inc_scores))
            vc_t = 0.0
            vi_t = 0.0
            vc_b = 0.0
            vi_b = 0.0
            inv_n2 = 1.0 / float(n_tasks * n_tasks)
            if (
                not candidate_is_deterministic
                and len(cand_scores) >= 2
                and all(math.isfinite(x) for x in cand_scores)
            ):
                sc_var = float(np.var(cand_scores, ddof=1))
                obs_cand_vars.append(sc_var)
                vc_t = sc_var / len(cand_scores)
                vc_b = vc_t * (len(cand_scores) - 1) / len(cand_scores)
                vc_suite = vc_t * inv_n2
                v_rep_true += vc_suite
                v_rep_boot += vc_b * inv_n2
                ws_denom_rep += (vc_suite * vc_suite) / float(len(cand_scores) - 1)
                group_rep_arms.setdefault(grp_key, []).append((vc_t, vc_b, len(cand_scores) - 1))
                c_arr = np.asarray(cand_scores, dtype=float)
                v_rep_res += (np.var(c_arr[picks_c], axis=1, ddof=1) / float(len(cand_scores))) * inv_n2
            elif not deterministic and not candidate_is_deterministic:
                missing_cand_rep_arms += 1
            if len(inc_scores) >= 2 and all(math.isfinite(x) for x in inc_scores):
                si_var = float(np.var(inc_scores, ddof=1))
                obs_inc_vars.append(si_var)
                vi_t = si_var / len(inc_scores)
                vi_b = vi_t * (len(inc_scores) - 1) / len(inc_scores)
                vi_suite = vi_t * inv_n2
                v_rep_true += vi_suite
                v_rep_boot += vi_b * inv_n2
                ws_denom_rep += (vi_suite * vi_suite) / float(len(inc_scores) - 1)
                group_rep_arms.setdefault(grp_key, []).append((vi_t, vi_b, len(inc_scores) - 1))
                i_arr = np.asarray(inc_scores, dtype=float)
                v_rep_res += (np.var(i_arr[picks_i], axis=1, ddof=1) / float(len(inc_scores))) * inv_n2
            elif not deterministic:
                missing_inc_rep_arms += 1
            b_cnt_t = int(blocks.size)
            if (
                basis in ("stratified_bootstrap", "bootstrap")
                and 2 <= b_cnt_t <= LOO_JACKKNIFE_MAX_BLOCKS
                and math.isfinite(point_c)
                and math.isfinite(point_i)
            ):
                loo_c = _loo_objectives(pair.candidate, c_ids).mean(axis=0)
                loo_i = _loo_objectives(pair.incumbent, c_ids).mean(axis=0)
                loo_d = loo_c - loo_i
                pt_d = point_c - point_i
                loo_safe = np.where(np.isfinite(loo_d), loo_d, pt_d)
                u_task = (float(b_cnt_t - 1) * (pt_d - loo_safe)) / float(n_tasks)
                if stratum_key in block_stratum_influences:
                    block_stratum_influences[stratum_key] = block_stratum_influences[stratum_key] + u_task
                else:
                    block_stratum_influences[stratum_key] = u_task
                    block_stratum_counts_mat[stratum_key] = counts
            vb_boot_t = float(np.var(blk_gain, ddof=1)) if blk_gain.size >= 2 else 0.0
            if not math.isfinite(vb_boot_t) or vb_boot_t < 0.0:
                vb_boot_t = 0.0
            vb_true_t = vb_boot_t * (float(b_cnt_t) / float(b_cnt_t - 1)) if b_cnt_t >= 2 else vb_boot_t
            if not deterministic:
                v_true_t = vc_t + vi_t + vb_true_t
                v_boot_t = vc_b + vi_b + vb_boot_t
                ws_t = 0.0
                if vc_t > 0.0 and len(cand_scores) >= 2:
                    ws_t += (vc_t * vc_t) / float(len(cand_scores) - 1)
                if vi_t > 0.0 and len(inc_scores) >= 2:
                    ws_t += (vi_t * vi_t) / float(len(inc_scores) - 1)
                if vb_true_t > 0.0 and b_cnt_t >= 2:
                    ws_t += (vb_true_t * vb_true_t) / float(b_cnt_t - 1)
                df_eff_t = (
                    max(1, math.floor((v_true_t * v_true_t) / ws_t))
                    if (v_true_t > 0.0 and ws_t > 0.0)
                    else 0
                )
                task_prepivot_meta.append({
                    "replicated": bool(
                        len(pair.candidate) >= cand_min_reps and len(pair.incumbent) >= VETO_REPLICATES
                    ),
                    "v_true": v_true_t,
                    "v_boot": v_boot_t,
                    "df_eff": df_eff_t,
                })
            else:
                df_blk_t = (b_cnt_t - 1) if (vb_true_t > 0.0 and b_cnt_t >= 2) else 0
                task_prepivot_meta.append({
                    "replicated": True,
                    "v_true": vb_true_t,
                    "v_boot": vb_boot_t,
                    "df_eff": df_blk_t,
                })
            delta = point_c - point_i
            group_gains.setdefault(grp_key, []).append(delta)
            d_rate_chk = (
                float(pair.diagnostic_violation_rate)
                if isinstance(pair.diagnostic_violation_rate, (int, float))
                and not isinstance(pair.diagnostic_violation_rate, bool)
                and math.isfinite(float(pair.diagnostic_violation_rate))
                else None
            )
            d_status_chk = str(pair.diagnostic_status).strip().lower() if pair.diagnostic_status else None
            inc_d_rate_chk = (
                float(pair.incumbent_diagnostic_violation_rate)
                if isinstance(pair.incumbent_diagnostic_violation_rate, (int, float))
                and not isinstance(pair.incumbent_diagnostic_violation_rate, bool)
                and math.isfinite(float(pair.incumbent_diagnostic_violation_rate))
                else None
            )
            if not (math.isfinite(point_c) and math.isfinite(point_i) and math.isfinite(delta)):
                passed, reason = False, "nonfinite_score"
            elif high < 0.0 and -delta > gates.task_cap:
                # one run per side: the interval holds day-block noise only, not the agent's run-to-run spread. A
                # deterministic comparison has no such spread, so its single judgment confirms the loss
                confirmed = (
                    deterministic
                    or (candidate_is_deterministic and len(pair.incumbent) >= VETO_REPLICATES)
                    or min(len(pair.candidate), len(pair.incumbent)) >= VETO_REPLICATES
                )
                if not confirmed:
                    passed, reason = True, "unconfirmed_regression"
                else:
                    # Feasibility-first lexicographic task_cap guard (matching V35): when the candidate has 0.0
                    # diagnostic violations on this task while one or more incumbent episodes violated
                    # diagnostics (violation_rate > 0), exclude those violated incumbent episodes from this
                    # task's task_cap upper-bound baseline while keeping main suite delta/CI untouched.
                    clean_inc_idx, viol_inc_idx = filter_clean_incumbent_indices(
                        d_rate_chk,
                        d_status_chk,
                        pair.incumbent_episode_violation_rates,
                        incumbent_aggregate_violation_rate=inc_d_rate_chk,
                        n_incumbent=len(pair.incumbent),
                    )
                    if viol_inc_idx:
                        if not clean_inc_idx:
                            passed, reason = True, "incumbent_violated_task_cap_exempt"
                        else:
                            clean_confirmed = (
                                deterministic
                                or (candidate_is_deterministic and len(clean_inc_idx) >= VETO_REPLICATES)
                                or min(len(pair.candidate), len(clean_inc_idx)) >= VETO_REPLICATES
                            )
                            if not clean_confirmed:
                                passed, reason = True, "unconfirmed_feasible_regression"
                            else:
                                clean_rng = np.random.default_rng(
                                    int(
                                        digest({
                                            "schema": "ecogym.suite-clean-taskcap/1",
                                            "seed": seed,
                                            "task": pair.task,
                                        })[:16],
                                        16,
                                    )
                                )
                                clean_inc_arr = incumbent[list(clean_inc_idx), :]
                                clean_picks_i = clean_rng.integers(
                                    0, clean_inc_arr.shape[0], size=(resamples, clean_inc_arr.shape[0])
                                )
                                clean_gain = (
                                    candidate[picks_c, columns].mean(axis=1)
                                    - clean_inc_arr[clean_picks_i, columns].mean(axis=1)
                                )
                                clean_high = percentile(np.sort(clean_gain), 1.0 - task_tail)
                                clean_point_i = float(np.mean([inc_scores[j] for j in clean_inc_idx]))
                                clean_delta = point_c - clean_point_i
                                if (
                                    math.isfinite(clean_delta)
                                    and clean_high < 0.0
                                    and -clean_delta > gates.task_cap
                                ):
                                    passed, reason = False, "credible_regression"
                                else:
                                    passed, reason = True, "incumbent_violated_task_cap_exempt"
                    else:
                        passed, reason = False, "credible_regression"
            else:
                passed, reason = True, "better" if delta > 0 else "within_uncertainty"
        failed_probes = tuple(str(name) for name in pair.failed_probes if str(name))
        p_passed = pair.probe_passed
        p_rate = _finite_rate(pair.probe_pass_rate)
        inc_p_rate = _finite_rate(pair.incumbent_probe_pass_rate)
        d_rate = (
            float(pair.diagnostic_violation_rate)
            if isinstance(pair.diagnostic_violation_rate, (int, float))
            and not isinstance(pair.diagnostic_violation_rate, bool)
            and math.isfinite(float(pair.diagnostic_violation_rate))
            else None
        )
        p_status = str(pair.probe_status).strip().lower() if pair.probe_status else None
        d_status = str(pair.diagnostic_status).strip().lower() if pair.diagnostic_status else None
        cand_empty = bool(pair.candidate) and all(ev.stage.size == 0 for ev in pair.candidate)
        inc_empty = bool(pair.incumbent) and all(ev.stage.size == 0 for ev in pair.incumbent)
        cand_diags[pair.task] = {
            "violation_rate": d_rate,
            "diagnostic_status": d_status,
            "stage_origins": 0 if cand_empty else max((int(ev.stage.size) for ev in pair.candidate), default=1),
        }
        inc_d_rate = (
            float(pair.incumbent_diagnostic_violation_rate)
            if isinstance(pair.incumbent_diagnostic_violation_rate, (int, float))
            and not isinstance(pair.incumbent_diagnostic_violation_rate, bool)
            and math.isfinite(float(pair.incumbent_diagnostic_violation_rate))
            else None
        )
        inc_d_status = (
            str(pair.incumbent_diagnostic_status).strip().lower()
            if pair.incumbent_diagnostic_status
            else ("skipped_empty" if inc_empty else "ok")
        )
        inc_diags[pair.task] = {
            "violation_rate": inc_d_rate,
            "diagnostic_status": inc_d_status,
            "stage_origins": 0 if inc_empty else max((int(ev.stage.size) for ev in pair.incumbent), default=1),
        }
        verdicts.append(TaskVerdict(
            pair.task, point_c, point_i, delta, (low, high),
            (len(pair.candidate), len(pair.incumbent)), passed, reason,
            probe_passed=p_passed, probe_pass_rate=p_rate,
            diagnostic_violation_rate=d_rate, failed_probes=failed_probes,
            probe_status=p_status, diagnostic_status=d_status,
            incumbent_probe_pass_rate=inc_p_rate,
            zero_variance_paired=is_zvp,
        ))
        before, after = _cells(pair.incumbent), _cells(pair.candidate)
        stage = pair.candidate[0].stage
        unit = _pair_step_unit(pair)
        if unit:
            step_units.add(unit)
        unit_key = unit or "step"
        by_horizon: dict[int, list[tuple[float, float]]] = {}
        for cell, weight in zip(stage.cells, stage.weights, strict=True):
            gain = after[cell.key] - before[cell.key]
            if not math.isfinite(gain):
                continue
            cell_gains.setdefault(cell.key, []).append(gain)
            by_horizon.setdefault(cell.horizon, []).append((gain, float(weight)))
        for horizon, values in by_horizon.items():
            total_w = sum(weight for _, weight in values)
            if total_w <= 0.0:
                continue
            h_gain = sum(gain * weight for gain, weight in values) / total_w
            horizon_gains.setdefault(horizon, []).append(h_gain)
            unit_horizon_gains.setdefault((unit_key, horizon), []).append(h_gain)
    # Conservatively impute unobserved replicate variance on any single under-replicated active arm
    # (e.g., 1 timeout on 1 of 4 tasks) from the suite's pooled observed per-replicate variance so
    # stratified_bootstrap stays well-powered without ever underestimating run-to-run variance.
    if not deterministic and (missing_cand_rep_arms > 0 or missing_inc_rep_arms > 0):
        all_obs_vars = [*obs_cand_vars, *obs_inc_vars]
        if all_obs_vars:
            pooled_all = sum(all_obs_vars) / float(len(all_obs_vars))
            pooled_c = (sum(obs_cand_vars) / float(len(obs_cand_vars))) if obs_cand_vars else pooled_all
            pooled_i = (sum(obs_inc_vars) / float(len(obs_inc_vars))) if obs_inc_vars else pooled_all
            v_imp = (missing_cand_rep_arms * pooled_c + missing_inc_rep_arms * pooled_i) / float(
                n_tasks * n_tasks
            )
            v_rep_true += v_imp
            if v_imp > 0.0:
                ws_denom_rep += (v_imp * v_imp) / float(max(1, df_rep))
                v_rep_res += v_imp
    # Calibrate joint FWER across `improved` U `pareto_improvement` over the shared centered null resamples
    # matrix for stratified_bootstrap when replicate df is adequate (or deterministic), replacing the rigid
    # uncorrelated 80/20 double-Bonferroni tax while keeping exact analytical calibration for small df_rep
    # and between-task tests (tasks_signed_rank / tasks_t).
    suite_draws_arr = np.stack(draws).mean(axis=0)
    if not can_pareto:
        suite_tail = tail
        pareto_alpha = 0.0
    elif (
        basis == "stratified_bootstrap"
        and (deterministic or v_rep_true <= 0.0 or df_rep >= STRATIFIED_MIN_DF_REP)
    ):
        suite_tail, pareto_cand_alpha = _calibrate_correlated_pareto_tails(
            suite_draws_arr,
            draws,
            alpha_cand=tail,
            n_tasks=n_tasks,
            w_pareto_total=PARETO_WY_WEIGHT_TOTAL,
        )
        pareto_alpha = pareto_cand_alpha * float(cand_mult)
    else:
        suite_tail = PARETO_SUITE_ALPHA_SHARE * tail
        pareto_alpha = (1.0 - PARETO_SUITE_ALPHA_SHARE) * min(base_alpha, tail * float(cand_mult))
    z_crit = _norm_ppf(1.0 - suite_tail)
    t_ratio = (t_quantile(1.0 - suite_tail, df_rep) / z_crit) if df_rep >= 1 else 1.0

    # Assemble per-resample jackknife + replicate variance for pivotal studentized bootstrap-t.
    v_res_tot: np.ndarray | None = None
    v_obs_jack: float | None = None
    if basis in ("stratified_bootstrap", "bootstrap") and block_stratum_draws:
        v_res_acc = v_rep_res.copy()
        v_obs_acc = float(v_rep_true)
        for skey, g_blks in block_stratum_draws.items():
            if skey in block_stratum_influences:
                u_s = block_stratum_influences[skey]
                cnt_s = block_stratum_counts_mat[skey]
                b_s = int(u_s.size)
                v_s_jack = float(np.var(u_s, ddof=1)) / float(b_s) if b_s >= 2 else 0.0
                if math.isfinite(v_s_jack) and v_s_jack > 0.0:
                    v_obs_acc += v_s_jack
                    mu_r = (cnt_s @ u_s) / float(b_s)
                    v_s_res = np.maximum(
                        0.0, (cnt_s @ (u_s * u_s)) - float(b_s) * (mu_r * mu_r)
                    ) / float(b_s * (b_s - 1))
                    v_res_acc += v_s_res
            else:
                # Large-b (>200) stratum: variance of sample variance is negligible; add constant vg_true.
                g_arr = np.stack(g_blks).sum(axis=0) / float(n_tasks)
                vg_boot = float(np.var(g_arr, ddof=1)) if g_arr.size >= 2 else 0.0
                b_cnt = block_stratum_counts.get(skey, 0)
                vg_true = vg_boot * (float(b_cnt) / float(b_cnt - 1)) if b_cnt >= 2 else vg_boot
                if math.isfinite(vg_true) and vg_true > 0.0:
                    v_obs_acc += vg_true
                    v_res_acc += vg_true
        if math.isfinite(v_obs_acc) and v_obs_acc > 0.0:
            v_res_tot = v_res_acc
            v_obs_jack = v_obs_acc

    gains = np.array([verdict.delta for verdict in verdicts])
    delta = float(gains.mean())
    if basis == "tasks_t":
        half = t_quantile(1.0 - suite_tail, gains.size - 1) * float(gains.std(ddof=1)) / math.sqrt(gains.size)
        interval = (delta - half, delta + half)
    elif basis == "tasks_signed_rank":
        interval = signed_rank_interval(gains, suite_tail)
    else:  # fixed-task stratified_bootstrap or fixed-task R=1 block-bootstrap (NEVER resamples fixed tasks!)
        interval = _prepivoted_stratified_interval(
            draws=draws,
            point_delta=delta,
            block_stratum_draws=block_stratum_draws,
            block_stratum_counts=block_stratum_counts,
            v_rep_true=v_rep_true,
            v_rep_boot=v_rep_boot,
            ws_denom_rep=ws_denom_rep,
            df_rep=df_rep,
            n_tasks=n_tasks,
            tail=suite_tail,
            resamples=resamples,
            z_crit=z_crit,
            t_ratio=t_ratio,
            v_res_tot=v_res_tot,
            v_obs_jack=v_obs_jack,
        )
    failed = [verdict.task for verdict in verdicts if not verdict.passed]
    multi_unit = len(step_units) > 1
    if multi_unit:
        horizons: dict[int | str, float] = {
            f"{unit}:{horizon}": float(np.mean(values))
            for (unit, horizon), values in sorted(unit_horizon_gains.items())
        }
        degraded = []
        for horizon, cap in gates.max_horizon_loss:
            matching = [
                float(np.mean(values))
                for (_unit, h), values in unit_horizon_gains.items()
                if h == horizon
            ]
            if not matching or any(val < -cap for val in matching):
                degraded.append(str(horizon))
    else:
        horizons = {horizon: float(np.mean(values)) for horizon, values in sorted(horizon_gains.items())}
        degraded = [str(horizon) for horizon, cap in gates.max_horizon_loss
                    if horizon not in horizons or horizons[horizon] < -cap]
    gate_policy = GatePolicy.from_suite_gates(gates)
    gate_verdict = evaluate_candidate_gates(
        pairs,
        cand_diags,
        gate_policy,
        incumbent_template_probes=incumbent_template_probes,
        candidate_is_template_only=candidate_is_template_only,
        group_probe_counts=group_probe_counts,
        incumbent_diagnostics=inc_diags,
        incumbent_is_naive_template=incumbent_is_naive_template,
        mode="outer",
    )
    probe_failures = dict(gate_verdict.probe_failures)
    diagnostic_violations = dict(gate_verdict.diagnostic_violations)
    diagnostic_errors = dict(gate_verdict.diagnostic_errors)
    probe_blocked = not gate_verdict.probe_passed
    diag_blocked = not gate_verdict.diag_passed

    # Symmetric lexicographic (feasibility-first) dominance: judge incumbent and candidate identically
    # against GatePolicy's protocol floor across BOTH probes and diagnostics. An infeasible incumbent
    # must never impose a non-regression ratchet above the symmetric protocol floor to veto a candidate
    # that satisfies evaluate_protocol_feasibility; when incumbent is protocol-infeasible and candidate
    # is protocol-feasible & non-collapsing, feasibility strictly dominates raw score.
    pair_groups = {p.task: p.group for p in pairs if p.group}
    inc_probe_map: dict[str, dict[str, Any]] = {}
    if gate_policy.require_probes:
        for p in pairs:
            inc_r = _finite_rate(p.incumbent_probe_pass_rate)
            if inc_r is None:
                continue
            rec_i: dict[str, Any] = {
                "probe_pass_rate": inc_r,
                "probe_passed": inc_r >= 1.0 - 1e-9,
                "probe_status": "passed" if inc_r >= 1.0 - 1e-9 else "failed",
            }
            inc_ac_r = _finite_rate(p.incumbent_active_control_pass_rate)
            if inc_ac_r is not None:
                rec_i["active_control_pass_rate"] = inc_ac_r
                if p.active_control_total is not None:
                    rec_i["active_control_total"] = int(p.active_control_total)
            inc_probe_map[p.task] = rec_i
    inc_diag_obs_map: dict[str, dict[str, Any]] = {}
    if gate_policy.max_diagnostic_violation_rate is not None:
        for p in pairs:
            if p.incumbent_diagnostic_violation_rate is not None or (
                p.incumbent_diagnostic_status is not None
                and str(p.incumbent_diagnostic_status).strip().lower()
                not in ("not_declared", "skipped_empty")
            ):
                inc_diag_obs_map[p.task] = inc_diags[p.task]

    inc_check_probes = bool(gate_policy.require_probes and inc_probe_map)
    inc_check_diags = bool(gate_policy.max_diagnostic_violation_rate is not None and inc_diag_obs_map)
    feasibility_dominates = False
    if inc_check_probes or inc_check_diags:
        inc_proto_policy = GatePolicy(
            min_delta=gate_policy.min_delta,
            confidence=gate_policy.confidence,
            task_cap=gate_policy.task_cap,
            require_probes=inc_check_probes,
            min_probe_pass_rate=gate_policy.min_probe_pass_rate,
            min_group_probe_rate=gate_policy.min_group_probe_rate,
            probe_regression_tol=gate_policy.probe_regression_tol,
            probe_ratchet_cap=gate_policy.probe_ratchet_cap,
            max_diagnostic_violation_rate=(
                gate_policy.max_diagnostic_violation_rate if inc_check_diags else None
            ),
            allow_preexisting_diag_exemption=False,
        )
        inc_proto_v = evaluate_protocol_feasibility(
            inc_probe_map if inc_check_probes else None,
            inc_diag_obs_map if inc_check_diags else None,
            inc_proto_policy,
            task_groups=pair_groups or None,
            mode="outer",
        )
        if not inc_proto_v.ok:
            cand_proto_v = evaluate_protocol_feasibility(
                pairs,
                cand_diags,
                gate_policy,
                task_groups=pair_groups or None,
                incumbent_diagnostics=inc_diags,
                mode="outer",
            )
            if cand_proto_v.ok:
                if not gate_verdict.ok:
                    gate_verdict = replace(
                        cand_proto_v,
                        incumbent_probe_pass_rate=(
                            cand_proto_v.incumbent_probe_pass_rate
                            if cand_proto_v.incumbent_probe_pass_rate is not None
                            else gate_verdict.incumbent_probe_pass_rate
                        ),
                    )
                    probe_failures = dict(gate_verdict.probe_failures)
                    diagnostic_violations = dict(gate_verdict.diagnostic_violations)
                    diagnostic_errors = dict(gate_verdict.diagnostic_errors)
                    probe_blocked = not gate_verdict.probe_passed
                    diag_blocked = not gate_verdict.diag_passed
                if not degraded:
                    cand_scores_v = [v.candidate for v in verdicts if math.isfinite(v.candidate)]
                    cand_mean_score = (
                        float(np.mean(cand_scores_v)) if len(cand_scores_v) == len(verdicts) else None
                    )
                    min_task_score = float(min(cand_scores_v)) if len(cand_scores_v) == len(verdicts) else None
                    min_task_delta = (
                        float(min(v.delta for v in verdicts))
                        if all(math.isfinite(v.delta) for v in verdicts)
                        else None
                    )
                    feasibility_dominates = lexicographic_dominates_infeasible(
                        candidate_feasible=True,
                        incumbent_feasible=False,
                        candidate_mean_score=cand_mean_score,
                        min_task_delta=min_task_delta,
                        min_task_score=min_task_score,
                        task_cap=gates.task_cap,
                        diag_ok=bool(gate_verdict.diag_passed),
                    )

    holm_sig = (
        _holm_significant_positive_tasks(
            verdicts,
            task_ordered_draws,
            alpha=pareto_alpha,
            total_tests=pareto_tests,
            task_prepivot=task_prepivot_meta,
        )
        if can_pareto and pareto_alpha > 0.0
        else set()
    )
    has_credible_task_gain = bool(holm_sig)
    has_substantial_task_gain = any(
        idx in holm_sig and math.isfinite(verdicts[idx].delta) and verdicts[idx].delta >= gates.min_delta
        for idx in range(len(verdicts))
    )
    # Scale-consistent tie/plateau tolerances when gates.min_delta is rescaled outside the standard [0.005, 0.05) band.
    if gates.min_delta > 0.0 and (gates.min_delta < 0.005 or gates.min_delta >= 0.05):
        eff_pareto_tie = 0.10 * gates.min_delta
        eff_plateau_tol = 0.40 * gates.min_delta
        eff_group_tol_base = gates.min_delta
    else:
        eff_pareto_tie = PARETO_TIE
        eff_plateau_tol = PLATEAU_TASK_TOLERANCE
        eff_group_tol_base = STRATIFIED_GROUP_TOL
    all_non_regressing_tie = all(
        math.isfinite(verdict.delta) and verdict.delta >= -eff_pareto_tie for verdict in verdicts
    )
    better_count = sum(1 for verdict in verdicts if math.isfinite(verdict.delta) and verdict.delta > eff_pareto_tie)
    req_better = math.ceil(STRATIFIED_MIN_WIN_SHARE * len(verdicts))
    regressed_groups: list[str] = []
    uncapped_task_losses: list[str] = []
    if basis == "stratified_bootstrap":
        group_tol = min(eff_group_tol_base, gates.task_cap) if gates.task_cap > 0.0 else eff_group_tol_base
        z_task = _norm_ppf(1.0 - task_tail)
        for grp, vals in sorted(group_gains.items()):
            if len(vals) < 2:
                continue
            grp_mean = float(np.mean(vals))
            if not math.isfinite(grp_mean):
                regressed_groups.append(grp)
                continue
            if grp_mean < -group_tol - 1e-12:
                regressed_groups.append(grp)
                continue
            if grp_mean < -eff_plateau_tol - 1e-12:
                n_g = len(vals)
                inv_ng2 = 1.0 / float(n_g * n_g)
                g_arms = group_rep_arms.get(grp, ())
                g_v_rep_true = sum(vt * inv_ng2 for vt, _vb, _df in g_arms)
                g_v_rep_boot = sum(vb * inv_ng2 for _vt, vb, _df in g_arms)
                g_ws_rep = sum(((vt * inv_ng2) ** 2) / float(df_a) for vt, _vb, df_a in g_arms if df_a >= 1)
                g_df_rep = sum(df_a for _vt, _vb, df_a in g_arms)
                g_t_ratio = (t_quantile(1.0 - task_tail, g_df_rep) / z_task) if g_df_rep >= 1 else 1.0
                _g_lo, g_hi = _prepivoted_stratified_interval(
                    draws=group_draws[grp],
                    point_delta=grp_mean,
                    block_stratum_draws=group_block_stratum_draws.get(grp, {}),
                    block_stratum_counts=group_block_stratum_counts.get(grp, {}),
                    v_rep_true=g_v_rep_true,
                    v_rep_boot=g_v_rep_boot,
                    ws_denom_rep=g_ws_rep,
                    df_rep=g_df_rep,
                    n_tasks=n_g,
                    tail=task_tail,
                    resamples=resamples,
                    z_crit=z_task,
                    t_ratio=g_t_ratio,
                )
                if g_hi < 0.0:
                    regressed_groups.append(grp)
        uncapped_task_losses = [
            verdict.task for verdict in verdicts
            if not verdict.passed
            and math.isfinite(verdict.delta)
            and -verdict.delta > gates.task_cap
            and verdict.interval[1] < 0.0
            and (
                deterministic
                or (candidate_is_deterministic and verdict.replicates[1] >= VETO_REPLICATES)
                or min(verdict.replicates) >= VETO_REPLICATES
            )
        ]
    stratified_safety_ok = (basis != "stratified_bootstrap") or (
        not uncapped_task_losses and not regressed_groups
    )
    # On K=2 pure holdout suites (allow_pareto=False), prevent an artificial R=1 vs R>=2 tie discontinuity
    # where ceil(0.75 * 2) = 2 would reject (+gain, 0.00) under R>=2 while passing it under R=1: accept
    # better_count >= 1 with strict non-regression across all tasks (still rejecting any loss < -eff_pareto_tie).
    k2_holdout_tie_breadth_ok = bool(
        basis == "stratified_bootstrap"
        and n_tasks == 2
        and not allow_pareto
        and better_count >= 1
        and all_non_regressing_tie
    )
    stratified_breadth_ok = stratified_safety_ok and (
        basis != "stratified_bootstrap"
        or better_count >= req_better
        or k2_holdout_tie_breadth_ok
    )
    if not (math.isfinite(delta) and math.isfinite(interval[0]) and math.isfinite(interval[1])):
        adopted, reason = False, "nonfinite_score"
    elif probe_blocked:
        adopted, reason = False, gate_verdict.probe_reason
    elif diag_blocked:
        if diagnostic_violations:
            bad_diag = sorted(set(diagnostic_violations) | set(diagnostic_errors))
            adopted, reason = False, "diagnostic_violation_above_cap:" + ",".join(bad_diag)
        else:
            adopted, reason = False, "diagnostic_gate_failed:" + ",".join(sorted(diagnostic_errors))
    elif delta <= gates.min_delta:
        pareto_floor = max(PARETO_MIN_DELTA, PARETO_DELTA_SHARE * gates.min_delta) if gates.min_delta > 0 else 0.0
        if deterministic:
            suite_wide_plateau = (
                interval[0] > 0.0
                and stratified_breadth_ok
                and all(
                    math.isfinite(verdict.delta) and verdict.delta >= -eff_plateau_tol
                    for verdict in verdicts
                )
            )
            strict_tie_pareto = (
                stratified_safety_ok
                and ((has_credible_task_gain and interval[0] >= 0.0) or has_substantial_task_gain)
                and all_non_regressing_tie
            )
        else:
            # Unified FWER-controlled Pareto adoption on replicated non-deterministic rounds:
            # ZVP tasks contribute exact delta=0 with zero replicate variance into the unchanged test
            # and never receive a relaxed breadth or statistical bar.
            suite_wide_plateau = (
                interval[0] > 0.0
                and stratified_breadth_ok
                and all_non_regressing_tie
            )
            strict_tie_pareto = (
                stratified_safety_ok
                and all_non_regressing_tie
                and stratified_breadth_ok
                and has_credible_task_gain
                and interval[0] >= 0.0
            )
        if (
            can_pareto
            and not failed
            and not degraded
            and delta > pareto_floor
            and (suite_wide_plateau or strict_tie_pareto)
        ):
            adopted, reason = True, "pareto_improvement"
        elif feasibility_dominates:
            adopted, reason = True, "feasibility_improvement"
        else:
            adopted, reason = False, "below_practical_delta"
    elif interval[0] <= 0.0:
        if (
            can_pareto
            and not failed
            and not degraded
            and stratified_safety_ok
            and all_non_regressing_tie
            and (
                (deterministic and has_credible_task_gain)
                or (not deterministic and stratified_breadth_ok and has_credible_task_gain)
            )
        ):
            adopted, reason = True, "pareto_improvement"
        elif feasibility_dominates:
            adopted, reason = True, "feasibility_improvement"
        else:
            adopted, reason = False, "interval_crosses_zero"
    elif failed:
        adopted, reason = (True, "feasibility_improvement") if feasibility_dominates else (
            False, "task_regression:" + ",".join(failed)
        )
    elif degraded:
        adopted, reason = False, "horizon_regression:" + ",".join(degraded)
    elif basis == "stratified_bootstrap":
        if uncapped_task_losses:
            adopted, reason = (True, "feasibility_improvement") if feasibility_dominates else (
                False, "task_regression:" + ",".join(uncapped_task_losses)
            )
        elif regressed_groups:
            adopted, reason = (True, "feasibility_improvement") if feasibility_dominates else (
                False, "group_regression:" + ",".join(regressed_groups)
            )
        elif better_count < req_better and not k2_holdout_tie_breadth_ok:
            if can_pareto and all_non_regressing_tie and deterministic and has_credible_task_gain:
                adopted, reason = True, "pareto_improvement"
            elif feasibility_dominates:
                adopted, reason = True, "feasibility_improvement"
            else:
                adopted, reason = False, "insufficient_task_breadth"
        else:
            adopted, reason = True, "improved"
    else:
        adopted, reason = True, "improved"
    pareto_speedup_adopted = False
    pareto_modularize_adopted = False
    pareto_probe_repair_adopted = False
    if not adopted and reason in ("below_practical_delta", "interval_crosses_zero"):
        hard_gates_ok = bool(
            not probe_blocked
            and not diag_blocked
            and not failed
            and not degraded
            and stratified_safety_ok
        )
        zero_diag_violations = bool(
            not diagnostic_violations
            and not diagnostic_errors
            and all(
                p.diagnostic_violation_rate is None
                or (
                    math.isfinite(float(p.diagnostic_violation_rate))
                    and float(p.diagnostic_violation_rate) <= 1e-9
                )
                for p in pairs
            )
        )
        min_task_delta_val = (
            min(float(verdict.delta) for verdict in verdicts)
            if verdicts and all(math.isfinite(verdict.delta) for verdict in verdicts)
            else None
        )
        dip_below_tie_cnt = sum(
            1
            for verdict in verdicts
            if math.isfinite(verdict.delta)
            and verdict.delta < -eff_pareto_tie - 1e-12 * max(1.0, abs(eff_pareto_tie))
        )
        if evaluate_pareto_probe_repair(
            require_probes=gate_policy.require_probes,
            allow_pareto=can_pareto,
            mean_delta=delta,
            ci_lo=interval[0],
            min_delta=gates.min_delta,
            all_non_regressing_tie=all_non_regressing_tie,
            hard_gates_passed=hard_gates_ok,
            score_reason=reason,
            probe_pass_rate=gate_verdict.probe_pass_rate,
            incumbent_probe_pass_rate=gate_verdict.incumbent_probe_pass_rate,
            active_control_pass_rate=gate_verdict.active_control_pass_rate,
            incumbent_active_control_pass_rate=gate_verdict.incumbent_active_control_pass_rate,
            zero_diagnostic_violations=zero_diag_violations,
            min_task_delta=min_task_delta_val,
            task_cap=gates.task_cap,
            positive_task_count=better_count,
            task_count=len(verdicts),
            dip_below_tie_count=dip_below_tie_cnt,
        ):
            adopted, reason = True, "pareto_probe_repair"
            pareto_probe_repair_adopted = True
        elif evaluate_pareto_speedup(
            gate_policy,
            mean_delta=delta,
            ci_lo=interval[0],
            speedup_ratio=speedup_ratio,
            incumbent_runtime_seconds=incumbent_runtime_seconds,
            hard_gates_passed=hard_gates_ok,
            score_reason=reason,
        ):
            adopted, reason = True, "pareto_speedup"
            pareto_speedup_adopted = True
        elif evaluate_pareto_modularize(
            gate_policy,
            mean_delta=delta,
            ci_lo=interval[0],
            incumbent_predictor_lines=incumbent_predictor_lines,
            candidate_predictor_lines=candidate_predictor_lines,
            verified_predictor_modules_added=verified_predictor_modules_added,
            new_module_lines=new_module_lines,
            hard_gates_passed=hard_gates_ok,
            score_reason=reason,
        ):
            adopted, reason = True, "pareto_modularize"
            pareto_modularize_adopted = True
    cells = {key: float(np.mean(values)) for key, values in sorted(cell_gains.items())}
    groups = {key: {"tasks": len(values), "delta": float(np.mean(values))}
              for key, values in sorted(group_gains.items())}
    interval_target = "hodges_lehmann_task_gain" if basis == "tasks_signed_rank" else "mean_task_gain"
    zvp_tasks_out = tuple(verdict.task for verdict in verdicts if verdict.zero_variance_paired)
    return SuiteDecision(
        adopted, reason, delta, interval, level, tuple(verdicts), cells, basis, gates.confidence,
        interval_target=interval_target, groups=groups, horizons=horizons,
        probe_failures=probe_failures, diagnostic_violations=diagnostic_violations,
        diagnostic_errors=diagnostic_errors,
        probe_pass_rate=gate_verdict.probe_pass_rate,
        incumbent_probe_pass_rate=gate_verdict.incumbent_probe_pass_rate,
        required_probe_pass_rate=gate_verdict.required_probe_pass_rate,
        active_control_pass_rate=gate_verdict.active_control_pass_rate,
        min_group_probe_pass_rate=gate_verdict.min_group_probe_pass_rate,
        incumbent_active_control_pass_rate=gate_verdict.incumbent_active_control_pass_rate,
        required_active_control_pass_rate=gate_verdict.required_active_control_pass_rate,
        group_active_control_pass_rates=dict(gate_verdict.group_active_control_pass_rates),
        required_group_active_control_pass_rates=dict(gate_verdict.required_group_active_control_pass_rates),
        zero_variance_paired_tasks=zvp_tasks_out,
        group_active_control_counts=dict(gate_verdict.group_active_control_counts),
        incumbent_probe_baseline=str(gate_verdict.incumbent_probe_baseline or "incumbent"),
        pareto_speedup_adopted=pareto_speedup_adopted,
        pareto_modularize_adopted=pareto_modularize_adopted,
        pareto_probe_repair_adopted=pareto_probe_repair_adopted,
        speedup_ratio=(
            round(float(speedup_ratio), 4)
            if isinstance(speedup_ratio, (int, float))
            and not isinstance(speedup_ratio, bool)
            and math.isfinite(float(speedup_ratio))
            else None
        ),
        incumbent_runtime_seconds=(
            round(float(incumbent_runtime_seconds), 3)
            if isinstance(incumbent_runtime_seconds, (int, float))
            and not isinstance(incumbent_runtime_seconds, bool)
            and math.isfinite(float(incumbent_runtime_seconds))
            else None
        ),
    )


__all__ = [
    "CALIBRATED_PROBE_FLOOR", "CALIBRATED_PROBE_RATCHET_CAP", "PARETO_PROBE_REPAIR_COMPLETE_MIN_LIFT",
    "PARETO_PROBE_REPAIR_MIN_LIFT", "PARETO_PROBE_REPAIR_NONINF_EPS", "ProbeGateVerdict", "SuiteDecision",
    "TaskPair", "TaskVerdict", "adjusted_confidence", "aggregate_diagnostic_summaries", "compare_suite",
    "evaluate_pareto_probe_repair", "evaluate_probe_gate", "extract_diagnostic_violation_rate",
    "report_horizon_scores", "signed_rank_critical", "signed_rank_interval", "summarize_diagnostics",
    "summarize_probes", "t_quantile",
]
