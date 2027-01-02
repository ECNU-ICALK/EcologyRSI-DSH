"""Promotion gates: is a candidate really better than the incumbent?

On a cohort's origins, a candidate replaces the incumbent only if all hold:

1. practical gain: objective(candidate) - objective(incumbent) > ``min_delta``;
2. enough evidence: at least ``min_blocks`` calendar blocks;
3. the paired block bootstrap interval of that gain (``confidence``, blocks
   drawn with replacement) lies above zero;
4. no cell regresses: for every cell, with d = nRMSE(candidate) -
   nRMSE(incumbent) on rows both forecast, the lower ``cell_alpha``/2 bound
   of a moving-block bootstrap of d is <= 0 (no credible regression) and
   d <= ``cell_cap`` * nRMSE(incumbent) (a small point loss is the most a
   wide interval may excuse). This needs ``min_starts`` legal block starts.

These are the v0.10.33 rules with one change of reference: the per-cell
check compares against the incumbent, not the naive baseline, so a promotion
can never trade away a cell the incumbent had already won.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from ..task.spec import GateSpec
from ..task.suite import SuiteGates
from .bootstrap import iid_counts, legal_starts, moving_counts, percentile
from .harness import Evaluation
from .scoring import objective

CALIBRATED_PROBE_FLOOR = 0.50  # minimum pass-rate floor when incumbent is below threshold or unavailable
CALIBRATED_PROBE_RATCHET_CAP = 0.90  # ceiling on calibrated non-regression ratchet so >90% anchors don't lock out wins
AUTO_MIN_GROUP_PROBE_FLOOR = 0.50  # automatic per-group floor on multi-group suites to prevent domain collapse
AUTO_MIN_GROUP_PROBE_SLACK = 0.20  # max slack below required overall pass rate for per-group floor
LEXICOGRAPHIC_CATASTROPHIC_DROP_MULT = 3.5  # max single-task drop (x task_cap) for feasible-beats-infeasible dominance
LEXICOGRAPHIC_MIN_TASK_FLOOR = -0.05  # min per-task score floor for feasible-beats-infeasible dominance
PARETO_MODULARIZE_DEFAULT_MIN_REDUCTION_RATIO = 0.15  # incremental LOC reduction threshold for pareto_modularize
PARETO_MODULARIZE_DEFAULT_MIN_EXTRACTED_LINES = 100  # absolute extracted-LOC alternative for large monoliths
PARETO_MODULARIZE_DEFAULT_MIN_REDUCED_WITH_NEW_MODULE = 50  # min predictor.py LOC drop when >=100L moved into modules/
PARETO_MODULARIZE_NEAR_TIE_EPS = 0.001  # tight delta tie window where verified active modules/ wins
LOCAL_TASK_SPARSE_HARD_FLOOR = -0.15  # unconditional hard floor regardless of small-n sparse cushion
LOCAL_TASK_SPARSE_REF_ORIGINS = 60  # reference eligible origin count above which zero sparse cushion applies
LOCAL_TASK_SPARSE_MAX_CUSHION = 0.08  # maximum bounded statistical small-n cushion on sparse tasks
LOCAL_TASK_SPARSE_SE_SCALE = 0.50  # 1/sqrt(n) SE scaling factor for sparse-task collapse cushion
ADOPTION_REASON_RANKS: Mapping[str, int] = {
    "improved": 4,
    "pareto_improvement": 3,
    "feasibility_improvement": 2,
    "pareto_probe_repair": 2,
    "pareto_speedup": 1,
    "pareto_modularize": 1,
}
_SCORE_SUPERIORITY_ONLY_REASONS = frozenset({"below_practical_delta", "interval_crosses_zero"})
_RATE_EPS = 1e-9


def adoption_reason_rank(reason: str | None) -> int:
    """Strict precedence ranking of adoption reasons (genuine score wins always outrank Pareto speedups)."""

    if not reason:
        return 0
    return int(ADOPTION_REASON_RANKS.get(str(reason).strip(), 0))


def _effective_adoption_rank(decision: Mapping[str, Any]) -> int:
    reason = str(decision.get("reason") or "").strip()
    rank = adoption_reason_rank(reason)
    if rank == 0 and reason in (
        "deterministic_template_superior_nondegrading",
        "deterministic_template_beats_seed_agent",
    ):
        return 3
    if rank == 0 and decision.get("adopted"):
        return 2
    return rank


def select_winning_adoption(
    passing: Sequence[tuple[Mapping[str, Any], Any]],
    *,
    near_tie_eps: float = PARETO_MODULARIZE_NEAR_TIE_EPS,
) -> tuple[Mapping[str, Any], Any]:
    """Select the winning adopted candidate from ``passing`` ``(decision, candidate)`` pairs.

    Precedence:
    1. Strictly highest ``adoption_reason_rank`` (e.g. ``improved`` > ``pareto_improvement`` >
       ``feasibility_improvement`` > ``pareto_speedup`` / ``pareto_modularize``).
    2. When top-ranked winners are ``improved`` and within a tight near-tie
       (``abs(delta_diff) <= near_tie_eps``, default ``0.001``), prefer a candidate that extracted
       verified active ``scope='predictor'``/``'shared'`` ``modules/`` imported by ``template/``.
    3. Otherwise highest suite ``delta``.
    """

    if not passing:
        raise ValueError("passing must be non-empty")
    eps = max(0.0, float(near_tie_eps))

    def _delta_val(dec: Mapping[str, Any]) -> float:
        d = _finite_float(dec.get("delta"))
        return d if d is not None else float("-inf")

    def _active_mods(dec: Mapping[str, Any]) -> int:
        raw = dec.get("verified_predictor_modules_added")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
            return max(0, int(raw))
        return 1 if bool(dec.get("extracted_active_modules")) else 0

    max_rank = max(_effective_adoption_rank(dec) for dec, _ in passing)
    top_rank_items = [(dec, cand) for dec, cand in passing if _effective_adoption_rank(dec) == max_rank]
    best_delta = max(_delta_val(dec) for dec, _ in top_rank_items)
    if max_rank == adoption_reason_rank("improved") and math.isfinite(best_delta):
        near_tie_mod_items = [
            (dec, cand)
            for dec, cand in top_rank_items
            if _active_mods(dec) > 0 and _delta_val(dec) >= best_delta - eps - _RATE_EPS
        ]
        if near_tie_mod_items:
            return max(
                near_tie_mod_items,
                key=lambda item: (_delta_val(item[0]), _active_mods(item[0])),
            )
    return max(top_rank_items, key=lambda item: (_delta_val(item[0]), _active_mods(item[0])))


@dataclass(frozen=True, slots=True)
class CellVerdict:
    cell: str
    n: int
    nrmse_candidate: float
    nrmse_incumbent: float
    d: float
    d_lower: float | None
    d_upper: float | None
    cap: float
    passed: bool
    reason: str


@dataclass(frozen=True, slots=True)
class Decision:
    promoted: bool
    reason: str
    candidate: float
    incumbent: float
    delta: float
    interval: tuple[float, float]
    blocks: int
    starts: int
    cells: tuple[CellVerdict, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def objective_interval(
    evaluation: Evaluation, subset: np.ndarray | None, gates: GateSpec, seed: Any
) -> tuple[float, float]:
    """Block bootstrap interval of one method's objective (its skill against the baseline)."""

    sums = evaluation.sums(subset)
    counts = iid_counts(sums.blocks.size, gates.resamples, {"interval": seed, "blocks": sums.blocks})
    values = np.sort(objective(sums.total(counts), evaluation.stage.weights))
    tail = (1.0 - gates.confidence) / 2.0
    return percentile(values, tail), percentile(values, 1.0 - tail)


def _paired_cell_sums(candidate: Evaluation, incumbent: Evaluation, subset: np.ndarray, blocks: np.ndarray):
    stage = candidate.stage
    scales = stage.scales[:, None]
    a = candidate.errors[:, subset] / scales
    b = incumbent.errors[:, subset] / scales
    both = np.isfinite(a) & np.isfinite(b)
    stage_cell_elig = getattr(stage, "cell_eligible", None)
    if stage_cell_elig is not None:
        base_ok = np.isfinite(stage.baseline[:, subset] - stage.observed[:, subset])
        both &= stage_cell_elig[:, subset] & base_ok
    position = np.searchsorted(blocks, stage.blocks[subset])
    shape = (len(stage.cells), blocks.size)
    n, sse_a, sse_b = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    for cell in range(len(stage.cells)):
        n[cell] = np.bincount(position, weights=both[cell].astype(float), minlength=blocks.size)
        sse_a[cell] = np.bincount(position, weights=np.where(both[cell], a[cell], 0.0) ** 2, minlength=blocks.size)
        sse_b[cell] = np.bincount(position, weights=np.where(both[cell], b[cell], 0.0) ** 2, minlength=blocks.size)
    return n, sse_a, sse_b


def compare(
    candidate: Evaluation,
    incumbent: Evaluation,
    subset: np.ndarray,
    gates: GateSpec,
    seed: Any,
    *,
    policy: GatePolicy | None = None,
    speedup_ratio: float | None = None,
    incumbent_runtime_seconds: float | None = None,
) -> Decision:
    if candidate.stage is not incumbent.stage:
        raise ValueError("candidate and incumbent must be evaluated on the same stage")
    stage = candidate.stage
    cand_sums, inc_sums = candidate.sums(subset), incumbent.sums(subset)
    blocks = cand_sums.blocks
    cand_score = float(objective(cand_sums.total(), stage.weights)[0])
    inc_score = float(objective(inc_sums.total(), stage.weights)[0])
    delta = cand_score - inc_score
    material = {"candidate": candidate.genome.digest, "incumbent": incumbent.genome.digest,
                "blocks": blocks, "seed": seed}

    counts = iid_counts(blocks.size, gates.resamples, {"gate": "overall", **material})
    resampled = objective(cand_sums.total(counts), stage.weights) - objective(inc_sums.total(counts), stage.weights)
    deltas = np.sort(resampled)
    tail = (1.0 - gates.confidence) / 2.0
    interval = (percentile(deltas, tail), percentile(deltas, 1.0 - tail))

    starts = legal_starts(blocks.tolist(), gates.moving_block)
    sufficient = blocks.size >= gates.min_blocks and len(starts) >= gates.min_starts
    draws = moving_counts(blocks.tolist(), gates.moving_block, gates.resamples, {"gate": "cells", **material})
    n, sse_a, sse_b = _paired_cell_sums(candidate, incumbent, subset, blocks)
    cell_elig_totals = cand_sums.eligible.sum(axis=1)
    verdicts = []
    for position, cell in enumerate(stage.cells):
        total = n[position].sum()
        if total <= 0:
            nan = float("nan")
            if getattr(stage, "cell_eligible", None) is not None and cell_elig_totals[position] <= 0:
                verdicts.append(CellVerdict(cell.key, 0, nan, nan, nan, None, None, nan, True, "no_eligible_origins"))
            else:
                verdicts.append(CellVerdict(cell.key, 0, nan, nan, nan, None, None, nan, False, "no_paired_forecasts"))
            continue
        nrmse_a = float(np.sqrt(sse_a[position].sum() / total))
        nrmse_b = float(np.sqrt(sse_b[position].sum() / total))
        d = nrmse_a - nrmse_b
        cap = gates.cell_cap * nrmse_b
        lower = upper = None
        if sufficient and draws is not None:
            drawn_n = draws @ n[position]
            ok = drawn_n > 0
            resampled = np.sort(np.sqrt((draws @ sse_a[position])[ok] / drawn_n[ok])
                                - np.sqrt((draws @ sse_b[position])[ok] / drawn_n[ok]))
            if resampled.size:
                lower = percentile(resampled, gates.cell_alpha / 2.0)
                upper = percentile(resampled, 1.0 - gates.cell_alpha / 2.0)
        if not (math.isfinite(nrmse_a) and math.isfinite(nrmse_b) and math.isfinite(d)):
            passed, reason = False, "nonfinite_score"
        elif lower is None or not math.isfinite(lower):
            passed, reason = False, "insufficient_evidence"
        elif d > cap:
            passed, reason = False, "regression_above_cap"
        elif lower > 0.0:
            passed, reason = False, "credible_regression"
        else:
            passed, reason = True, "better" if d <= 0 else "within_uncertainty"
        verdicts.append(CellVerdict(cell.key, int(total), nrmse_a, nrmse_b, d, lower, upper, cap, passed, reason))

    all_cells_ok = all(verdict.passed for verdict in verdicts)
    eff_policy = policy if policy is not None else GatePolicy(min_delta=gates.min_delta, confidence=gates.confidence)
    if not (math.isfinite(delta) and math.isfinite(interval[0]) and math.isfinite(interval[1])):
        promoted, reason = False, "nonfinite_score"
    elif delta <= gates.min_delta:
        if (
            blocks.size >= gates.min_blocks
            and all_cells_ok
            and evaluate_pareto_speedup(
                eff_policy,
                mean_delta=delta,
                ci_lo=interval[0],
                speedup_ratio=speedup_ratio,
                incumbent_runtime_seconds=incumbent_runtime_seconds,
                hard_gates_passed=True,
                score_reason="below_practical_delta",
            )
        ):
            promoted, reason = True, "pareto_speedup"
        else:
            promoted, reason = False, "below_practical_delta"
    elif blocks.size < gates.min_blocks:
        promoted, reason = False, "insufficient_evidence"
    elif interval[0] <= 0.0:
        if all_cells_ok and evaluate_pareto_speedup(
            eff_policy,
            mean_delta=delta,
            ci_lo=interval[0],
            speedup_ratio=speedup_ratio,
            incumbent_runtime_seconds=incumbent_runtime_seconds,
            hard_gates_passed=True,
            score_reason="interval_crosses_zero",
        ):
            promoted, reason = True, "pareto_speedup"
        else:
            promoted, reason = False, "interval_crosses_zero"
    elif not all_cells_ok:
        failed = [verdict.cell for verdict in verdicts if not verdict.passed]
        promoted, reason = False, "cell_regression:" + ",".join(failed)
    else:
        promoted, reason = True, "improved"
    return Decision(
        promoted, reason, cand_score, inc_score, delta, interval, int(blocks.size), len(starts), tuple(verdicts)
    )


def _finite_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return float(value)
    return None


def _finite_rate(value: Any) -> float | None:
    val = _finite_float(value)
    if val is None:
        return None
    return max(0.0, min(1.0, val))


def _finite_int(value: Any) -> int | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return int(value)
    return None


def _extract_incumbent_rate(entry: Any) -> float | None:
    if entry is None:
        return None
    direct = _finite_rate(entry)
    if direct is not None:
        return direct
    if isinstance(entry, Mapping):
        status = str(entry.get("probe_status") or entry.get("status") or "").strip().lower()
        if status in (
            "error",
            "missing",
            "skipped_inactive",
            "not_declared",
            "skipped_early_exit",
            "skipped_unavailable",
        ):
            return None
        rate = _finite_rate(entry.get("probe_pass_rate"))
        if rate is None:
            rate = _finite_rate(entry.get("pass_rate"))
        if rate is not None:
            return rate
        evaluated = _finite_float(entry.get("evaluated"))
        passed_cnt = _finite_float(entry.get("passed_count"))
        if passed_cnt is None:
            passed_cnt = _finite_float(entry.get("passed"))
        if evaluated is not None and passed_cnt is not None and evaluated > 0.0:
            return max(0.0, min(1.0, passed_cnt / evaluated))
        total_n = _finite_float(entry.get("total"))
        if total_n is not None and passed_cnt is not None and total_n > 0.0:
            return max(0.0, min(1.0, passed_cnt / total_n))
    return None


def _extract_active_control_info(raw: Any) -> tuple[int | None, int | None, float | None]:
    """Extract ``(active_control_passed, active_control_total, active_control_pass_rate)`` if available."""

    if raw is None:
        return None, None, None
    if isinstance(raw, Mapping):
        summary = raw.get("summary") if isinstance(raw.get("summary"), Mapping) else None
        ac_total = _finite_int(raw.get("active_control_total"))
        if ac_total is None and summary is not None:
            ac_total = _finite_int(summary.get("active_control_total"))
        ac_passed = _finite_int(raw.get("active_control_passed"))
        if ac_passed is None and summary is not None:
            ac_passed = _finite_int(summary.get("active_control_passed"))
        ac_rate = _finite_rate(raw.get("active_control_pass_rate"))
        if ac_rate is None and summary is not None:
            ac_rate = _finite_rate(summary.get("active_control_pass_rate"))

        probes_seq = raw.get("probes")
        if probes_seq is None and summary is not None:
            probes_seq = summary.get("probes")
        if (ac_total is None or (ac_total > 0 and ac_rate is None)) and isinstance(
            probes_seq, Sequence
        ) and not isinstance(probes_seq, (str, bytes)):
            tot = 0
            ok = 0
            saw_eval = False
            for item in probes_seq:
                if not isinstance(item, Mapping):
                    continue
                st = str(item.get("status") or "").strip().lower()
                if st.startswith("skipped") or item.get("passed") is None:
                    continue
                saw_eval = True
                sign = _finite_int(item.get("expected_sign"))
                if sign is not None and sign != 0:
                    tot += 1
                    if bool(item.get("passed")):
                        ok += 1
            if tot > 0:
                if ac_total is None:
                    ac_total = tot
                if ac_passed is None:
                    ac_passed = ok
                if ac_rate is None:
                    ac_rate = round(float(ok) / float(tot), 4)
            elif saw_eval and ac_total is None and ac_rate is None:
                return 0, 0, None

        if ac_total is not None:
            if ac_total <= 0:
                return 0, 0, None
            if ac_rate is None and ac_passed is not None:
                ac_rate = round(max(0.0, min(1.0, float(ac_passed) / float(ac_total))), 4)
            return ac_passed, ac_total, ac_rate
        if ac_rate is not None:
            return ac_passed, None, ac_rate
        return None, None, None
    ac_total = _finite_int(getattr(raw, "active_control_total", None))
    ac_rate = _finite_rate(getattr(raw, "active_control_pass_rate", None))
    if ac_total is not None and ac_total <= 0:
        return 0, 0, None
    return None, ac_total, ac_rate


def _breakdown_has_active_control_probes(raw: Any) -> bool:
    """True when ``raw`` carries an explicit probe breakdown containing non-skipped active directional probes."""

    if not isinstance(raw, Mapping):
        return False
    probes_seq = raw.get("probes")
    if probes_seq is None and isinstance(raw.get("summary"), Mapping):
        probes_seq = raw["summary"].get("probes")
    if not isinstance(probes_seq, Sequence) or isinstance(probes_seq, (str, bytes)):
        return False
    for item in probes_seq:
        if not isinstance(item, Mapping):
            continue
        st = str(item.get("status") or "").strip().lower()
        if st.startswith("skipped") or item.get("passed") is None:
            continue
        sign = _finite_int(item.get("expected_sign"))
        if sign is not None and sign != 0:
            return True
    return False


extract_active_control_info = _extract_active_control_info


def _extract_diag_meta(raw: Any) -> tuple[float | None, str | None, int | None]:
    """Extract ``(violation_rate, diagnostic_status, stage_origins)`` from a mapping, scalar, or pair-like object."""

    if raw is None:
        return None, None, None
    direct = _finite_float(raw)
    if direct is not None:
        return direct, "ok", None
    if isinstance(raw, Mapping):
        raw_status = raw.get("diagnostic_status")
        if raw_status is None:
            raw_status = raw.get("status")
        d_status = str(raw_status).strip().lower() if raw_status else None
        d_rate = _finite_float(raw.get("violation_rate"))
        if d_rate is None:
            d_rate = _finite_float(raw.get("max_violation_rate"))
        if d_rate is None:
            d_rate = _finite_float(raw.get("diagnostic_violation_rate"))
        origins: int | None = None
        for key in ("stage_origins", "diagnostic_stage_origins"):
            val = _finite_int(raw.get(key))
            if val is not None and val >= 0:
                origins = val
                break
        return d_rate, d_status, origins
    d_rate = _finite_float(getattr(raw, "diagnostic_violation_rate", None))
    raw_status = getattr(raw, "diagnostic_status", None)
    d_status = str(raw_status).strip().lower() if raw_status else None
    origins = None
    for attr in ("stage_origins", "diagnostic_stage_origins"):
        val = _finite_int(getattr(raw, attr, None))
        if val is not None and val >= 0:
            origins = val
            break
    return d_rate, d_status, origins


def _extract_diag_info(raw: Any) -> tuple[float | None, str | None]:
    """Extract ``(violation_rate, diagnostic_status)`` from a mapping, scalar, or pair-like object."""

    d_rate, d_status, _origins = _extract_diag_meta(raw)
    return d_rate, d_status


@dataclass(frozen=True, slots=True)
class GatePolicy:
    """Single-source-of-truth validity and adoption gate policy shared across screen, relay, and outer gates."""

    min_delta: float = 0.005
    confidence: float = 0.95
    task_cap: float = 0.03
    require_probes: bool = False
    min_probe_pass_rate: float | None = None
    min_group_probe_rate: float | None = None
    probe_regression_tol: float = 0.02
    probe_ratchet_cap: float = CALIBRATED_PROBE_RATCHET_CAP
    max_diagnostic_violation_rate: float | None = None
    allow_preexisting_diag_exemption: bool = False
    group_probe_count_aware: bool = True
    pareto_speedup_enabled: bool = True
    pareto_speedup_min_ratio: float = 2.0
    pareto_speedup_min_incumbent_seconds: float = 30.0
    pareto_speedup_noninf_eps: float = 0.002
    pareto_speedup_max_mean_drop: float = 0.001
    pareto_modularize_enabled: bool = True
    pareto_modularize_min_reduction_ratio: float = PARETO_MODULARIZE_DEFAULT_MIN_REDUCTION_RATIO
    pareto_modularize_min_extracted_lines: int = PARETO_MODULARIZE_DEFAULT_MIN_EXTRACTED_LINES
    pareto_modularize_min_incumbent_lines: int = 500
    pareto_modularize_noninf_eps: float = 0.002
    pareto_modularize_max_mean_drop: float = 0.001

    @classmethod
    def from_suite_gates(
        cls,
        gates: SuiteGates | Any | None,
        *,
        min_group_probe_rate: float | None = None,
        allow_preexisting_diag_exemption: bool = False,
    ) -> GatePolicy:
        """Build an immutable ``GatePolicy`` from a ``SuiteGates`` (or duck-typed gates object)."""

        if isinstance(gates, cls):
            eff_group = (
                _finite_rate(min_group_probe_rate)
                if min_group_probe_rate is not None
                else gates.min_group_probe_rate
            )
            eff_pre = bool(allow_preexisting_diag_exemption or gates.allow_preexisting_diag_exemption)
            if eff_group == gates.min_group_probe_rate and eff_pre == gates.allow_preexisting_diag_exemption:
                return gates
            return cls(
                min_delta=gates.min_delta,
                confidence=gates.confidence,
                task_cap=gates.task_cap,
                require_probes=gates.require_probes,
                min_probe_pass_rate=gates.min_probe_pass_rate,
                min_group_probe_rate=eff_group,
                probe_regression_tol=gates.probe_regression_tol,
                probe_ratchet_cap=gates.probe_ratchet_cap,
                max_diagnostic_violation_rate=gates.max_diagnostic_violation_rate,
                allow_preexisting_diag_exemption=eff_pre,
                group_probe_count_aware=gates.group_probe_count_aware,
                pareto_speedup_enabled=gates.pareto_speedup_enabled,
                pareto_speedup_min_ratio=gates.pareto_speedup_min_ratio,
                pareto_speedup_min_incumbent_seconds=gates.pareto_speedup_min_incumbent_seconds,
                pareto_speedup_noninf_eps=gates.pareto_speedup_noninf_eps,
                pareto_speedup_max_mean_drop=gates.pareto_speedup_max_mean_drop,
                pareto_modularize_enabled=gates.pareto_modularize_enabled,
                pareto_modularize_min_reduction_ratio=gates.pareto_modularize_min_reduction_ratio,
                pareto_modularize_min_extracted_lines=gates.pareto_modularize_min_extracted_lines,
                pareto_modularize_min_incumbent_lines=gates.pareto_modularize_min_incumbent_lines,
                pareto_modularize_noninf_eps=gates.pareto_modularize_noninf_eps,
                pareto_modularize_max_mean_drop=gates.pareto_modularize_max_mean_drop,
            )
        if gates is None:
            return cls(
                min_group_probe_rate=_finite_rate(min_group_probe_rate),
                allow_preexisting_diag_exemption=bool(allow_preexisting_diag_exemption),
            )
        min_delta = _finite_float(getattr(gates, "min_delta", 0.005))
        confidence = _finite_float(getattr(gates, "confidence", 0.95))
        task_cap = _finite_float(getattr(gates, "task_cap", 0.03))
        req_probes = bool(getattr(gates, "require_probes", False))
        min_probe = _finite_rate(getattr(gates, "min_probe_pass_rate", None))
        grp_rate = (
            _finite_rate(min_group_probe_rate)
            if min_group_probe_rate is not None
            else _finite_rate(getattr(gates, "min_group_probe_rate", None))
        )
        tol = _finite_rate(getattr(gates, "probe_regression_tol", 0.02))
        ratchet = _finite_rate(getattr(gates, "probe_ratchet_cap", CALIBRATED_PROBE_RATCHET_CAP))
        max_diag = _finite_rate(getattr(gates, "max_diagnostic_violation_rate", None))
        group_count_aware = bool(getattr(gates, "group_probe_count_aware", True))
        ps_enabled = bool(getattr(gates, "pareto_speedup_enabled", True))
        ps_ratio = _finite_float(getattr(gates, "pareto_speedup_min_ratio", 2.0))
        ps_inc_sec = _finite_float(getattr(gates, "pareto_speedup_min_incumbent_seconds", 30.0))
        ps_noninf = _finite_float(getattr(gates, "pareto_speedup_noninf_eps", 0.002))
        ps_max_drop = _finite_float(getattr(gates, "pareto_speedup_max_mean_drop", 0.001))
        pm_enabled = bool(getattr(gates, "pareto_modularize_enabled", True))
        pm_ratio = _finite_float(
            getattr(gates, "pareto_modularize_min_reduction_ratio", PARETO_MODULARIZE_DEFAULT_MIN_REDUCTION_RATIO)
        )
        pm_extracted = _finite_float(
            getattr(gates, "pareto_modularize_min_extracted_lines", PARETO_MODULARIZE_DEFAULT_MIN_EXTRACTED_LINES)
        )
        pm_lines = _finite_float(getattr(gates, "pareto_modularize_min_incumbent_lines", 500))
        pm_noninf = _finite_float(getattr(gates, "pareto_modularize_noninf_eps", 0.002))
        pm_max_drop = _finite_float(getattr(gates, "pareto_modularize_max_mean_drop", 0.001))
        return cls(
            min_delta=0.005 if min_delta is None else max(0.0, min_delta),
            confidence=0.95 if confidence is None else max(0.5, min(0.9999, confidence)),
            task_cap=0.03 if task_cap is None else max(0.0, task_cap),
            require_probes=req_probes,
            min_probe_pass_rate=min_probe,
            min_group_probe_rate=grp_rate,
            probe_regression_tol=0.02 if tol is None else tol,
            probe_ratchet_cap=CALIBRATED_PROBE_RATCHET_CAP if ratchet is None else ratchet,
            max_diagnostic_violation_rate=max_diag,
            allow_preexisting_diag_exemption=bool(allow_preexisting_diag_exemption),
            group_probe_count_aware=group_count_aware,
            pareto_speedup_enabled=ps_enabled,
            pareto_speedup_min_ratio=2.0 if ps_ratio is None else max(1.0, ps_ratio),
            pareto_speedup_min_incumbent_seconds=30.0 if ps_inc_sec is None else max(0.0, ps_inc_sec),
            pareto_speedup_noninf_eps=0.002 if ps_noninf is None else max(0.0, ps_noninf),
            pareto_speedup_max_mean_drop=0.001 if ps_max_drop is None else max(0.0, ps_max_drop),
            pareto_modularize_enabled=pm_enabled,
            pareto_modularize_min_reduction_ratio=(
                PARETO_MODULARIZE_DEFAULT_MIN_REDUCTION_RATIO
                if pm_ratio is None
                else max(0.05, min(0.95, pm_ratio))
            ),
            pareto_modularize_min_extracted_lines=(
                PARETO_MODULARIZE_DEFAULT_MIN_EXTRACTED_LINES
                if pm_extracted is None
                else max(1, int(pm_extracted))
            ),
            pareto_modularize_min_incumbent_lines=500 if pm_lines is None else max(100, int(pm_lines)),
            pareto_modularize_noninf_eps=0.002 if pm_noninf is None else max(0.0, pm_noninf),
            pareto_modularize_max_mean_drop=0.001 if pm_max_drop is None else max(0.0, pm_max_drop),
        )

    def _calibrated_target(self, ref_rate: float | None) -> float:
        min_rate = _finite_rate(self.min_probe_pass_rate)
        if min_rate is None:
            return 1.0
        tol = _finite_rate(self.probe_regression_tol)
        eff_tol = 0.02 if tol is None else tol
        ratchet_base = _finite_rate(self.probe_ratchet_cap)
        eff_ratchet = CALIBRATED_PROBE_RATCHET_CAP if ratchet_base is None else ratchet_base
        if ref_rate is not None and ref_rate >= min_rate:
            ratchet_cap = max(min_rate, eff_ratchet)
            return round(min(1.0, max(min_rate, min(ref_rate - eff_tol, ratchet_cap))), 4)
        inc_floor = (ref_rate - eff_tol) if ref_rate is not None else 0.0
        return round(max(0.0, min(min_rate, max(CALIBRATED_PROBE_FLOOR, inc_floor))), 4)

    def effective_probe_target(
        self,
        *,
        incumbent_pass_rate: float | None = None,
        incumbent_episode_pass_rate: float | None = None,
        incumbent_is_naive_template: bool = False,
        candidate_local_score: float | None = None,
        anchor_score_floor: float = 0.15,
        mode: str = "outer",
        bootstrap_floor: float | None = None,
        screen_jitter_tol: float = 0.0,
    ) -> float | None:
        """Compute the required probe pass rate across ``outer``, ``screen``, ``relay``, and ``bootstrap`` modes.

        - Monotonic in candidate skill: ``candidate_local_score`` and ``anchor_score_floor`` are retained
          solely for keyword-signature compatibility and never raise the target for stronger candidates.
        - ``mode="bootstrap"``: uses ``bootstrap_floor`` when provided, else ``min_probe_pass_rate``.
        - ``incumbent_is_naive_template=True`` (seed escape): enforces the protocol floor only (zero
          ephemeral episode-probe ratchet). ``mode in ("outer", "relay")`` stays strictly at
          ``min_probe_pass_rate``; ``mode="screen"`` applies ``screen_jitter_tol`` down to
          ``CALIBRATED_PROBE_FLOOR``.
        - ``incumbent_is_naive_template=False``: anchors to matched-scale calibrated non-regression
          ``self._calibrated_target(ref)`` in ``outer``/``relay`` modes, and applies ``screen_jitter_tol``
          down to ``CALIBRATED_PROBE_FLOOR`` in ``screen`` mode.
        """

        del candidate_local_score, anchor_score_floor
        if not self.require_probes:
            return None
        min_rate = _finite_rate(self.min_probe_pass_rate)
        boot_r = _finite_rate(bootstrap_floor)
        eff_mode = str(mode or "outer").strip().lower()
        if min_rate is None:
            if eff_mode == "bootstrap" and boot_r is not None:
                return round(boot_r, 4)
            return 1.0

        inc_r = _finite_rate(incumbent_pass_rate)
        ep_r = _finite_rate(incumbent_episode_pass_rate)
        j_tol = max(0.0, _finite_float(screen_jitter_tol) or 0.0)

        if eff_mode == "bootstrap":
            return round(boot_r, 4) if boot_r is not None else round(min_rate, 4)

        if incumbent_is_naive_template:
            base = boot_r if (eff_mode == "screen" and boot_r is not None) else min_rate
            if eff_mode == "screen" and j_tol > 0.0:
                return round(min(base, max(CALIBRATED_PROBE_FLOOR, base - j_tol)), 4)
            return round(base, 4)

        ref = inc_r if inc_r is not None else ep_r
        outer_target = self._calibrated_target(ref)
        if eff_mode == "screen" and j_tol > 0.0:
            return round(min(outer_target, max(CALIBRATED_PROBE_FLOOR, outer_target - j_tol)), 4)
        return outer_target


@dataclass(frozen=True, slots=True)
class CandidateValidityVerdict:
    """Unified verdict returned by ``evaluate_candidate_gates`` across screening, relay, and outer gates."""

    ok: bool
    probe_passed: bool
    probe_pass_rate: float | None
    active_control_pass_rate: float | None = None
    incumbent_active_control_pass_rate: float | None = None
    required_active_control_pass_rate: float | None = None
    min_group_active_control_pass_rate: float | None = None
    group_active_control_pass_rates: dict[str, float] = field(default_factory=dict)
    required_group_active_control_pass_rates: dict[str, float] = field(default_factory=dict)
    required_probe_pass_rate: float | None = None
    min_group_probe_pass_rate: float | None = None
    required_group_probe_pass_rate: float | None = None
    required_group_probe_pass_rates: dict[str, float] = field(default_factory=dict)
    group_probe_pass_rates: dict[str, float] = field(default_factory=dict)
    probe_deficit: float = 0.0
    probe_mode: str = "disabled"
    probe_reason: str = "not_required"
    probe_errors: dict[str, list[str]] = field(default_factory=dict)
    probe_failures: dict[str, list[str]] = field(default_factory=dict)
    incumbent_probe_pass_rate: float | None = None
    diag_passed: bool = True
    max_diagnostic_violation_rate: float | None = None
    diagnostic_violations: dict[str, float] = field(default_factory=dict)
    diagnostic_errors: dict[str, str] = field(default_factory=dict)
    local_degraded: bool = False
    blockers: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    group_active_control_counts: dict[str, int] = field(default_factory=dict)
    incumbent_probe_baseline: str = "incumbent"
    pareto_speedup_adopted: bool = False
    pareto_modularize_adopted: bool = False
    adoption_reason: str | None = None
    adoption_rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_pareto_modularize(
    policy: GatePolicy,
    *,
    mean_delta: float | None,
    ci_lo: float | None,
    incumbent_predictor_lines: int | None,
    candidate_predictor_lines: int | None,
    verified_predictor_modules_added: int = 0,
    new_module_lines: int | None = None,
    active_predictor_modules_imported: bool | None = None,
    hard_gates_passed: bool = True,
    score_reason: str | None = None,
) -> bool:
    """Lower-priority non-inferiority Pareto modularization tie-breaker (rank 1, strictly below score wins).

    Returns ``True`` iff ALL hold:
    - ``policy.pareto_modularize_enabled`` is True and all hard safety/probe/diagnostic/regression gates passed;
    - failure is strictly score-superiority-only (``below_practical_delta`` or ``interval_crosses_zero``);
    - candidate added >= 1 verified active ``scope='predictor'`` (or ``shared``) module imported by
      ``template/predictor.py`` (unless ``active_predictor_modules_imported`` is omitted for legacy callers);
    - ``incumbent_predictor_lines >= policy.pareto_modularize_min_incumbent_lines`` (default 500)
      and ``0 < candidate_predictor_lines < incumbent_predictor_lines``;
    - ``predictor.py`` line count dropped by >= ``policy.pareto_modularize_min_reduction_ratio`` (default 15%)
      OR ``lines_reduced >= policy.pareto_modularize_min_extracted_lines`` (default 100 lines)
      OR (``new_module_lines >= policy.pareto_modularize_min_extracted_lines`` (default 100 lines of
      non-boilerplate newly added active ``modules/`` code) AND ``lines_reduced >= 50``);
    - ``ci_lo >= -policy.pareto_modularize_noninf_eps`` and ``mean_delta >= -policy.pareto_modularize_max_mean_drop``.
    """

    if not policy.pareto_modularize_enabled or not bool(hard_gates_passed):
        return False
    if int(verified_predictor_modules_added or 0) < 1:
        return False
    if active_predictor_modules_imported is False:
        return False
    if incumbent_predictor_lines is None or candidate_predictor_lines is None:
        return False
    inc_l = int(incumbent_predictor_lines)
    cand_l = int(candidate_predictor_lines)
    if inc_l < max(100, int(policy.pareto_modularize_min_incumbent_lines)) or cand_l <= 0 or cand_l >= inc_l:
        return False
    delta_v = _finite_float(mean_delta)
    ci_lo_v = _finite_float(ci_lo)
    if delta_v is None or ci_lo_v is None:
        return False
    if score_reason is not None:
        if str(score_reason).strip() not in _SCORE_SUPERIORITY_ONLY_REASONS:
            return False
    elif delta_v > float(policy.min_delta) and ci_lo_v > 0.0:
        return False
    lines_reduced = inc_l - cand_l
    reduction_ratio = float(lines_reduced) / float(inc_l)
    min_red = max(0.05, float(policy.pareto_modularize_min_reduction_ratio))
    min_ext = max(1, int(policy.pareto_modularize_min_extracted_lines))
    min_red_with_new_mod = max(
        1,
        min(min_ext, max(PARETO_MODULARIZE_DEFAULT_MIN_REDUCED_WITH_NEW_MODULE, min_ext // 2)),
    )
    new_mod_l: int | None = None
    if new_module_lines is not None and not isinstance(new_module_lines, bool):
        try:
            new_mod_l = int(new_module_lines)
        except (TypeError, ValueError):
            new_mod_l = None
    noninf_eps = max(0.0, float(policy.pareto_modularize_noninf_eps))
    max_drop = max(0.0, float(policy.pareto_modularize_max_mean_drop))
    size_qualified = (
        (reduction_ratio + _RATE_EPS >= min_red)
        or (lines_reduced >= min_ext)
        or (new_mod_l is not None and new_mod_l >= min_ext and lines_reduced >= min_red_with_new_mod)
    )
    return bool(
        size_qualified
        and ci_lo_v + _RATE_EPS >= -noninf_eps
        and delta_v + _RATE_EPS >= -max_drop
    )


def evaluate_pareto_speedup(
    policy: GatePolicy,
    *,
    mean_delta: float | None,
    ci_lo: float | None,
    speedup_ratio: float | None,
    incumbent_runtime_seconds: float | None,
    hard_gates_passed: bool = True,
    score_reason: str | None = None,
) -> bool:
    """Single-source-of-truth non-inferiority Pareto runtime speedup adoption predicate.

    Returns ``True`` iff ALL hold:
    - ``policy.pareto_speedup_enabled`` is True;
    - all hard safety/probe/active-control/diagnostic/task-cap/horizon/cell gates passed;
    - failure is strictly score-superiority-only (``below_practical_delta`` or ``interval_crosses_zero``,
      or when ``score_reason`` is omitted, ``mean_delta <= policy.min_delta`` or ``ci_lo <= 0.0``);
    - ``speedup_ratio >= policy.pareto_speedup_min_ratio``;
    - ``incumbent_runtime_seconds >= policy.pareto_speedup_min_incumbent_seconds``;
    - ``ci_lo >= -policy.pareto_speedup_noninf_eps`` and ``mean_delta >= -policy.pareto_speedup_max_mean_drop``.
    """

    if not policy.pareto_speedup_enabled or not bool(hard_gates_passed):
        return False
    delta_v = _finite_float(mean_delta)
    ci_lo_v = _finite_float(ci_lo)
    ratio_v = _finite_float(speedup_ratio)
    inc_sec_v = _finite_float(incumbent_runtime_seconds)
    if delta_v is None or ci_lo_v is None or ratio_v is None or inc_sec_v is None:
        return False
    if score_reason is not None:
        if str(score_reason).strip() not in _SCORE_SUPERIORITY_ONLY_REASONS:
            return False
    elif delta_v > float(policy.min_delta) and ci_lo_v > 0.0:
        return False
    min_ratio = max(1.0, float(policy.pareto_speedup_min_ratio))
    min_inc_sec = max(0.0, float(policy.pareto_speedup_min_incumbent_seconds))
    noninf_eps = max(0.0, float(policy.pareto_speedup_noninf_eps))
    max_drop = max(0.0, float(policy.pareto_speedup_max_mean_drop))
    return bool(
        ratio_v + _RATE_EPS >= min_ratio
        and inc_sec_v + _RATE_EPS >= min_inc_sec
        and ci_lo_v + _RATE_EPS >= -noninf_eps
        and delta_v + _RATE_EPS >= -max_drop
    )


def evaluate_candidate_gates(
    task_probes: Mapping[str, Mapping[str, Any] | None] | Sequence[Any] | None,
    task_diagnostics: Mapping[str, Mapping[str, Any] | float | None] | Sequence[Any] | None,
    policy: GatePolicy,
    *,
    task_groups: Mapping[str, str] | None = None,
    incumbent_probes: Mapping[str, Mapping[str, Any] | float | None] | None = None,
    incumbent_template_probes: Mapping[str, Mapping[str, Any] | float | None] | None = None,
    candidate_is_template_only: bool | None = None,
    incumbent_pass_rate: float | None = None,
    incumbent_active_control_pass_rate: float | None = None,
    incumbent_group_active_control_rates: Mapping[str, float] | None = None,
    group_probe_counts: Mapping[str, int] | None = None,
    incumbent_diagnostics: Mapping[str, Mapping[str, Any] | float | None] | None = None,
    required_probe_override: float | None = None,
    min_required_probe_rate: float | None = None,
    local_degraded: bool = False,
    incumbent_is_naive_template: bool = False,
    mode: str = "outer",
    screen_jitter_tol: float = 0.0,
    ac_screen_jitter_tol: float | None = None,
    deterministic_full_suite: bool = False,
    speedup_ratio: float | None = None,
    incumbent_runtime_seconds: float | None = None,
    mean_delta: float | None = None,
    ci_lo: float | None = None,
    score_reason: str | None = None,
    hard_score_gates_passed: bool = True,
) -> CandidateValidityVerdict:
    """Pure single-source-of-truth candidate validity gate engine (probes + diagnostics + local health).

    Enforces:
    - Fail-closed probe error/missing checks and strict vs calibrated pass-rate targets;
    - Floor-only naive-seed escape when ``incumbent_is_naive_template=True`` (nulling incumbent probe
      ratchet references while preserving ``incumbent_diagnostics`` anti-spoofing checks and explicit
      active-control floors);
    - Mode-aware screening jitter (``mode="screen"``, ``screen_jitter_tol``) with advisory warnings when
      a passing screen candidate falls below the unjittered outer target, while keeping ``mode="outer"``
      and ``mode="relay"`` strictly at the unjittered target;
    - Separate active-control directional pass rate (``expected_sign != 0``) non-regression and explicit
      ``base_auto_floor`` fallback (even on single-group suites when ``inc_ac_agg is None``) plus per-group
      floors so invariance probes cannot mask directional causal control regressions;
    - Per-group probe floor when ``policy.min_group_probe_rate`` is set OR when ``task_groups`` has
      ``>= 2`` distinct groups and ``policy.require_probes`` is enabled (floor ``max(0.50, required - 0.20)``,
      capped at ``required``), plus rejecting any single task with active directional probes at ``0.0%``;
    - Strict diagnostic violation cap (skipping ``diagnostic_status == "skipped_empty"`` strictly when both
      candidate and incumbent have empty stages ``stage_origins == 0``, while staying fail-closed whenever
      ``stage_origins > 0``) without silent ``preexisting_diag`` bypass unless explicitly enabled via
      ``policy.allow_preexisting_diag_exemption``;
    - Non-blocking ``local_smoke_degraded`` advisory warning (preserving ``local_degraded`` telemetry).
    """

    req_probes = bool(policy.require_probes)
    min_rate = _finite_rate(policy.min_probe_pass_rate)
    explicit_override = _finite_rate(required_probe_override)
    explicit_floor = _finite_rate(min_required_probe_rate)
    explicit_group_floor = _finite_rate(policy.min_group_probe_rate)
    use_template_inc_probes = bool(
        isinstance(incumbent_template_probes, Mapping)
        and any(v is not None for v in incumbent_template_probes.values())
        and (candidate_is_template_only is None or bool(candidate_is_template_only))
    )
    if use_template_inc_probes and isinstance(incumbent_template_probes, Mapping):
        merged_inc_probes: dict[str, Mapping[str, Any] | float | None] = (
            dict(incumbent_probes) if isinstance(incumbent_probes, Mapping) else {}
        )
        for tid_tpl, val_tpl in incumbent_template_probes.items():
            if val_tpl is not None:
                merged_inc_probes[str(tid_tpl)] = val_tpl
        eff_inc_probes: Mapping[str, Mapping[str, Any] | float | None] | None = merged_inc_probes
    else:
        eff_inc_probes = incumbent_probes
    inc_probe_baseline_tag = "template" if use_template_inc_probes else "incumbent"

    rows: list[
        tuple[
            str,
            bool | None,
            float | None,
            str | None,
            list[str],
            float | None,
            float | None,
            int | None,
            int | None,
            float | None,
            str,
            bool,
        ]
    ] = []
    if isinstance(task_probes, Mapping):
        for tid, raw in task_probes.items():
            task_id = str(tid)
            inc_entry = eff_inc_probes.get(task_id) if eff_inc_probes else None
            inc_r = _extract_incumbent_rate(inc_entry)
            _, inc_ac_tot, inc_ac_r = (
                _extract_active_control_info(inc_entry)
                if isinstance(inc_entry, Mapping)
                else (None, None, None)
            )
            grp = str((task_groups or {}).get(task_id) or "").strip()
            if not isinstance(raw, Mapping):
                rows.append((task_id, None, None, None, [], inc_r, inc_ac_r, inc_ac_tot, None, None, grp, False))
                continue
            p_passed = raw.get("probe_passed")
            if p_passed is not None:
                p_passed = bool(p_passed)
            p_rate = _finite_rate(raw.get("probe_pass_rate"))
            if p_rate is None:
                p_rate = _finite_rate(raw.get("pass_rate"))
            if p_rate is None:
                ev_n = _finite_float(raw.get("evaluated"))
                pass_n = _finite_float(raw.get("passed_count"))
                if pass_n is None:
                    pass_n = _finite_float(raw.get("passed"))
                if ev_n is not None and pass_n is not None and ev_n > 0.0:
                    p_rate = max(0.0, min(1.0, pass_n / ev_n))
            p_status_raw = raw.get("probe_status")
            if p_status_raw is None:
                p_status_raw = raw.get("status")
            p_status = str(p_status_raw).strip().lower() if p_status_raw else None
            failed_names = [
                str(name.get("name") if isinstance(name, Mapping) else name)
                for name in (raw.get("failed_probes") or ())
                if name
            ]
            _ac_passed, ac_total, ac_rate = _extract_active_control_info(raw)
            has_bd_ac = _breakdown_has_active_control_probes(raw)
            rows.append((
                task_id, p_passed, p_rate, p_status, failed_names,
                inc_r, inc_ac_r, inc_ac_tot, ac_total, ac_rate, grp, has_bd_ac,
            ))
    elif task_probes is not None:
        for pair in task_probes:
            task_id = str(pair.task)
            p_passed = getattr(pair, "probe_passed", None)
            p_rate = _finite_rate(getattr(pair, "probe_pass_rate", None))
            raw_st = getattr(pair, "probe_status", None)
            p_status = str(raw_st).strip().lower() if raw_st else None
            failed_names = [str(name) for name in (getattr(pair, "failed_probes", ()) or ()) if str(name)]
            inc_entry = eff_inc_probes.get(task_id) if eff_inc_probes else None
            has_tpl_entry = bool(
                use_template_inc_probes
                and isinstance(incumbent_template_probes, Mapping)
                and incumbent_template_probes.get(task_id) is not None
            )
            if has_tpl_entry and inc_entry is not None:
                inc_r = _extract_incumbent_rate(inc_entry)
                _, inc_ac_tot, inc_ac_r = (
                    _extract_active_control_info(inc_entry)
                    if isinstance(inc_entry, Mapping)
                    else (None, None, None)
                )
            else:
                inc_r = _finite_rate(getattr(pair, "incumbent_probe_pass_rate", None))
                if inc_r is None and inc_entry is not None:
                    inc_r = _extract_incumbent_rate(inc_entry)
                inc_ac_r = _finite_rate(getattr(pair, "incumbent_active_control_pass_rate", None))
                inc_ac_tot: int | None = None
                if isinstance(inc_entry, Mapping):
                    _, inc_ac_tot, entry_ac_r = _extract_active_control_info(inc_entry)
                    if inc_ac_r is None:
                        inc_ac_r = entry_ac_r
            _ac_passed, ac_total, ac_rate = _extract_active_control_info(pair)
            grp = (
                str(task_groups[task_id]).strip()
                if (task_groups is not None and task_id in task_groups)
                else str(getattr(pair, "group", "") or "").strip()
            )
            rows.append((
                task_id, p_passed, p_rate, p_status, failed_names,
                inc_r, inc_ac_r, inc_ac_tot, ac_total, ac_rate, grp, False,
            ))

    probe_errors: dict[str, list[str]] = {}
    strict_failures: dict[str, list[str]] = {}
    active_rates: dict[str, float] = {}
    active_failed_names: dict[str, list[str]] = {}
    active_ctrl_rates: dict[str, float] = {}
    active_ctrl_totals: dict[str, int] = {}
    inc_ac_totals: dict[str, int] = {}
    breakdown_active_ctrl_tasks: set[str] = set()
    active_groups: dict[str, str] = {}
    inc_rates_for_active: list[float] = []
    inc_rates_by_task: dict[str, float] = {}
    inc_ac_rates_by_task: dict[str, float] = {}
    early_exit_tasks: list[str] = []

    for (
        task_id,
        p_passed,
        p_rate,
        p_status,
        failed_names,
        inc_r,
        inc_ac_r,
        inc_ac_tot,
        ac_total,
        ac_rate,
        grp,
        has_bd_ac,
    ) in rows:
        if p_status in ("skipped_inactive", "not_declared"):
            continue
        if p_status == "skipped_early_exit":
            early_exit_tasks.append(task_id)
            continue
        if p_status in ("missing", "error", "skipped_unavailable"):
            probe_errors[task_id] = failed_names or [f"probe_{p_status}"]
            continue
        if p_passed is None and p_rate is None:
            if req_probes:
                probe_errors[task_id] = failed_names or ["probe_missing"]
            continue
        eff_rate = p_rate if p_rate is not None else (1.0 if p_passed is True else 0.0)
        active_rates[task_id] = eff_rate
        if grp:
            active_groups[task_id] = grp
        if ac_total is not None:
            active_ctrl_totals[task_id] = ac_total
        if inc_ac_tot is not None and inc_ac_tot > 0:
            inc_ac_totals[task_id] = inc_ac_tot
        if ac_rate is not None:
            active_ctrl_rates[task_id] = ac_rate
        if has_bd_ac:
            breakdown_active_ctrl_tasks.add(task_id)
        if failed_names:
            active_failed_names[task_id] = failed_names
        if inc_r is not None:
            inc_rates_for_active.append(inc_r)
            inc_rates_by_task[task_id] = inc_r
        if inc_ac_r is not None:
            inc_ac_rates_by_task[task_id] = inc_ac_r
        if p_passed is False or p_status == "failed" or eff_rate < 1.0 - _RATE_EPS or bool(failed_names):
            strict_failures[task_id] = failed_names or [
                f"probe_pass_rate={eff_rate:.2f}<1.00" if eff_rate < 1.0 - _RATE_EPS else "probe_failed"
            ]

    is_calibrated = min_rate is not None or explicit_override is not None
    # Guard against spoofed/stray skipped_early_exit when no guaranteeing failure exists
    if early_exit_tasks and req_probes and not probe_errors and (is_calibrated or not strict_failures):
        for task_id in early_exit_tasks:
            probe_errors[task_id] = ["probe_missing"]

    cand_agg = round(sum(active_rates.values()) / len(active_rates), 4) if active_rates else None
    active_ctrl_agg = (
        round(sum(active_ctrl_rates.values()) / len(active_ctrl_rates), 4) if active_ctrl_rates else None
    )
    explicit_inc = _finite_rate(incumbent_pass_rate)
    if use_template_inc_probes and inc_rates_for_active:
        inc_agg: float | None = round(sum(inc_rates_for_active) / len(inc_rates_for_active), 4)
    elif explicit_inc is not None:
        inc_agg = round(explicit_inc, 4)
    elif inc_rates_for_active:
        inc_agg = round(sum(inc_rates_for_active) / len(inc_rates_for_active), 4)
    else:
        inc_agg = None

    explicit_inc_ac = _finite_rate(incumbent_active_control_pass_rate)
    inc_ac_for_active = [inc_ac_rates_by_task[tid] for tid in active_ctrl_rates if tid in inc_ac_rates_by_task]
    if use_template_inc_probes and inc_ac_for_active:
        inc_ac_agg: float | None = round(sum(inc_ac_for_active) / len(inc_ac_for_active), 4)
    elif explicit_inc_ac is not None:
        inc_ac_agg = round(explicit_inc_ac, 4)
    elif inc_ac_for_active:
        inc_ac_agg = round(sum(inc_ac_for_active) / len(inc_ac_for_active), 4)
    else:
        inc_ac_agg = None

    # Compute per-group candidate and incumbent probe & active-control pass rates
    group_lists: dict[str, list[float]] = {}
    group_task_ids: dict[str, list[str]] = {}
    inc_group_lists: dict[str, list[float]] = {}
    group_ac_lists: dict[str, list[float]] = {}
    group_ac_task_ids: dict[str, list[str]] = {}
    inc_group_ac_lists: dict[str, list[float]] = {}
    for task_id, rate in active_rates.items():
        gname = active_groups.get(task_id, "")
        if not gname and explicit_group_floor is not None:
            gname = task_id
        if gname:
            group_lists.setdefault(gname, []).append(rate)
            group_task_ids.setdefault(gname, []).append(task_id)
            if task_id in inc_rates_by_task:
                inc_group_lists.setdefault(gname, []).append(inc_rates_by_task[task_id])
            if task_id in active_ctrl_rates:
                group_ac_lists.setdefault(gname, []).append(active_ctrl_rates[task_id])
                group_ac_task_ids.setdefault(gname, []).append(task_id)
                if task_id in inc_ac_rates_by_task:
                    inc_group_ac_lists.setdefault(gname, []).append(inc_ac_rates_by_task[task_id])
    group_rates = {g: round(sum(vals) / len(vals), 4) for g, vals in sorted(group_lists.items()) if vals}
    inc_group_rates = {g: round(sum(vals) / len(vals), 4) for g, vals in sorted(inc_group_lists.items()) if vals}
    min_group_rate = round(min(group_rates.values()), 4) if group_rates else None
    group_ac_rates = {g: round(sum(vals) / len(vals), 4) for g, vals in sorted(group_ac_lists.items()) if vals}
    inc_group_ac_rates = {
        g: round(sum(vals) / len(vals), 4) for g, vals in sorted(inc_group_ac_lists.items()) if vals
    }
    if isinstance(incumbent_group_active_control_rates, Mapping) and not (
        use_template_inc_probes and inc_group_ac_rates
    ):
        for raw_g, raw_r in incumbent_group_active_control_rates.items():
            gkey = str(raw_g or "").strip()
            rval = _finite_rate(raw_r)
            if gkey and rval is not None:
                inc_group_ac_rates[gkey] = round(rval, 4)
    min_group_ac_rate = round(min(group_ac_rates.values()), 4) if group_ac_rates else None

    group_ac_counts: dict[str, int] = {}
    for gname, g_tids in sorted(group_ac_task_ids.items()):
        t_counts: list[int] = []
        all_known = True
        for tid in g_tids:
            cnt = active_ctrl_totals.get(tid)
            if cnt is None or cnt <= 0:
                cnt = inc_ac_totals.get(tid)
            if cnt is not None and cnt > 0:
                t_counts.append(cnt)
            else:
                all_known = False
                break
        if all_known and t_counts:
            group_ac_counts[gname] = int(sum(t_counts))
    if isinstance(group_probe_counts, Mapping):
        for raw_g, raw_n in group_probe_counts.items():
            gkey = str(raw_g or "").strip()
            n_val = _finite_int(raw_n)
            if gkey and n_val is not None and n_val > 0:
                group_ac_counts[gkey] = n_val

    if incumbent_is_naive_template:
        inc_agg = None
        inc_ac_agg = None
        inc_group_rates = {}
        inc_group_ac_rates = {}

    blockers: list[str] = []
    warnings: list[str] = []

    probe_passed: bool
    probe_mode: str
    probe_reason: str
    required_rate: float | None = None
    required_ac_rate: float | None = None
    req_group_rate: float | None = None
    req_group_rates: dict[str, float] = {}
    req_group_ac_rates: dict[str, float] = {}
    probe_failures_out: dict[str, list[str]] = {}
    probe_deficit = 0.0

    # Fail-closed guard when active directional probes exist in a probe breakdown yet active_control
    # metadata was dropped/corrupted, or when active_control_total > 0 arrived without active_control_pass_rate.
    active_ctrl_dropped_tasks: dict[str, str] = {}
    if req_probes and active_rates:
        for tid in active_rates:
            ac_tot = active_ctrl_totals.get(tid)
            if ac_tot is not None and ac_tot > 0 and tid not in active_ctrl_rates:
                active_ctrl_dropped_tasks[tid] = "active_control_pass_rate_missing"
            elif tid in breakdown_active_ctrl_tasks and (
                ac_tot is None or ac_tot <= 0 or tid not in active_ctrl_rates
            ):
                active_ctrl_dropped_tasks[tid] = "active_control_metadata_dropped"
        if breakdown_active_ctrl_tasks and not active_ctrl_totals:
            for tid in sorted(breakdown_active_ctrl_tasks):
                active_ctrl_dropped_tasks.setdefault(tid, "active_control_totals_empty")
        elif not active_ctrl_totals and not active_ctrl_rates:
            warnings.append("active_control_metadata_missing")
        else:
            for tid in sorted(active_ctrl_rates):
                if tid not in active_ctrl_totals:
                    warnings.append(f"active_control_total_missing:{tid}")

    if not req_probes:
        probe_passed = True
        probe_mode = "disabled"
        probe_reason = "not_required"
        probe_failures_out = {**strict_failures, **probe_errors}
    elif not is_calibrated:
        probe_mode = "strict"
        required_rate = 1.0
        for tid, drop_reason in sorted(active_ctrl_dropped_tasks.items()):
            probe_errors.setdefault(tid, [drop_reason])
            blockers.append(f"probe_active_control_dropped:{tid}")
        all_failures = {**strict_failures, **probe_errors}
        if all_failures:
            probe_passed = False
            probe_reason = "probe_gate_failed:" + ",".join(sorted(all_failures))
            probe_failures_out = all_failures
            probe_deficit = round(max(0.0, 1.0 - (cand_agg if cand_agg is not None else 0.0)), 4)
            blockers.insert(0, probe_reason)
        else:
            probe_passed = True
            probe_reason = "ok" if active_rates else "skipped_all"
            probe_failures_out = {}
    else:
        probe_mode = "calibrated"
        eff_mode = str(mode or "outer").strip().lower()
        # Full-suite deterministic screening evaluates every training task deterministically (zero LLM
        # sampling variance): eliminate the stochastic 0.10 screen jitter slack against non-naive incumbents
        # so locally regressed templates are blocked before burning outer evaluation.
        eff_det_full = bool(
            deterministic_full_suite
            and eff_mode == "screen"
            and not incumbent_is_naive_template
        )
        eff_jitter_tol = 0.0 if eff_det_full else max(0.0, _finite_float(screen_jitter_tol) or 0.0)
        unjittered_target = policy.effective_probe_target(
            incumbent_pass_rate=inc_agg,
            incumbent_is_naive_template=incumbent_is_naive_template,
            mode="outer",
            screen_jitter_tol=0.0,
        )
        if explicit_override is not None:
            required_rate = round(explicit_override, 4)
        else:
            target = policy.effective_probe_target(
                incumbent_pass_rate=inc_agg,
                incumbent_is_naive_template=incumbent_is_naive_template,
                mode=eff_mode,
                screen_jitter_tol=eff_jitter_tol,
            )
            required_rate = 0.0 if target is None else target
        if explicit_floor is not None:
            required_rate = round(min(1.0, max(required_rate, explicit_floor)), 4)

        tol_val = _finite_rate(policy.probe_regression_tol)
        eff_tol = 0.02 if tol_val is None else tol_val
        ratchet_val = _finite_rate(policy.probe_ratchet_cap)
        eff_ac_ratchet = max(
            min_rate if min_rate is not None else 0.0,
            CALIBRATED_PROBE_RATCHET_CAP if ratchet_val is None else ratchet_val,
        )
        base_auto_floor = round(
            min(required_rate, max(AUTO_MIN_GROUP_PROBE_FLOOR, required_rate - AUTO_MIN_GROUP_PROBE_SLACK)),
            4,
        )
        unknown_auto_floor = round(min(required_rate, AUTO_MIN_GROUP_PROBE_FLOOR), 4)
        screen_jitter = eff_jitter_tol if (eff_mode == "screen" and eff_jitter_tol > 0.0) else 0.0
        eff_ac_jitter_tol = (
            0.0
            if eff_det_full
            else (
                max(0.0, _finite_float(ac_screen_jitter_tol) or 0.0)
                if ac_screen_jitter_tol is not None
                else eff_jitter_tol
            )
        )
        ac_screen_jitter = eff_ac_jitter_tol if (eff_mode == "screen" and eff_ac_jitter_tol > 0.0) else 0.0

        def _apply_screen_jitter(unjittered: float) -> float:
            val = round(max(0.0, unjittered), 4)
            if screen_jitter <= 0.0:
                return val
            floor = min(AUTO_MIN_GROUP_PROBE_FLOOR, val)
            return round(max(floor, val - screen_jitter), 4)

        def _apply_ac_screen_jitter(unjittered: float) -> float:
            val = round(max(0.0, unjittered), 4)
            if ac_screen_jitter <= 0.0:
                return val
            floor = min(AUTO_MIN_GROUP_PROBE_FLOOR, val)
            return round(max(floor, val - ac_screen_jitter), 4)

        if explicit_group_floor is not None:
            base_exp = _apply_screen_jitter(explicit_group_floor)
            for gname in group_rates:
                inc_g = inc_group_rates.get(gname)
                req_group_rates[gname] = (
                    _apply_screen_jitter(max(0.0, min(explicit_group_floor, inc_g - eff_tol)))
                    if inc_g is not None
                    else base_exp
                )
            req_group_rate = round(min(req_group_rates.values()), 4) if req_group_rates else base_exp
        elif len(group_rates) >= 2:
            for gname in group_rates:
                inc_g = inc_group_rates.get(gname)
                if inc_g is not None:
                    if eff_det_full:
                        # Deterministic full-suite check enforces per-group non-regression up to
                        # min_rate so groups near/below the suite target cannot regress silently
                        # without over-ratcheting healthy groups above min_rate.
                        g_cap = min_rate if min_rate is not None else required_rate
                        g_nonreg = max(0.0, min(g_cap, inc_g - eff_tol))
                        req_group_rates[gname] = round(
                            max(base_auto_floor, g_nonreg)
                            if inc_g + _RATE_EPS >= base_auto_floor
                            else g_nonreg,
                            4,
                        )
                    else:
                        req_group_rates[gname] = round(max(0.0, min(inc_g - eff_tol, base_auto_floor)), 4)
                else:
                    req_group_rates[gname] = unknown_auto_floor
            req_group_rate = round(min(req_group_rates.values()), 4) if req_group_rates else unknown_auto_floor

        # Active-control directional non-regression & explicit floor (closing single-group hole when
        # inc_ac_agg is None, e.g. under naive-seed escape) so invariance probes cannot mask active-control
        # degradation or collapse. In screen mode with screen_jitter_tol > 0, apply the same bounded
        # jitter tolerance (clamped at min(AUTO_MIN_GROUP_PROBE_FLOOR, unjittered)) while keeping
        # outer/relay/bootstrap strictly unjittered.
        unjittered_ac_rate: float | None = None
        if active_ctrl_agg is not None:
            if inc_ac_agg is not None:
                unjittered_ac_rate = round(max(0.0, min(inc_ac_agg - eff_tol, eff_ac_ratchet)), 4)
                required_ac_rate = _apply_ac_screen_jitter(unjittered_ac_rate)
            else:
                required_ac_rate = base_auto_floor
        overall_ac_non_regressing = bool(
            active_ctrl_agg is not None
            and unjittered_ac_rate is not None
            and (active_ctrl_agg + _RATE_EPS) >= unjittered_ac_rate
        )
        group_safety_floor = (
            explicit_group_floor
            if explicit_group_floor is not None
            else (min_rate if min_rate is not None else base_auto_floor)
        )
        small_group_cutoff = round(1.0 / max(eff_tol, 1e-6))
        for gname in group_ac_rates:
            inc_g_ac = inc_group_ac_rates.get(gname)
            if inc_g_ac is not None:
                n_grp = group_ac_counts.get(gname)
                cand_g_ac = group_ac_rates[gname]
                if (
                    policy.group_probe_count_aware
                    and overall_ac_non_regressing
                    and (cand_g_ac + _RATE_EPS) >= group_safety_floor
                    and n_grp is not None
                    and 0 < n_grp < small_group_cutoff
                ):
                    eff_group_tol = max(eff_tol, (1.0 / float(n_grp)) + _RATE_EPS)
                    floor_bound = group_safety_floor if (inc_g_ac + _RATE_EPS) >= group_safety_floor else 0.0
                    raw_g_req = max(floor_bound, min(inc_g_ac - eff_group_tol, eff_ac_ratchet))
                    # Floor to 4-decimal grid so 4-decimal rate rounding cannot re-introduce a 1-flip cliff
                    # on small probe groups while still blocking every >=2-flip regression.
                    quantized_g_req = math.floor(raw_g_req * 10000.0 + 1e-4) / 10000.0
                    req_group_ac_rates[gname] = _apply_ac_screen_jitter(quantized_g_req)
                else:
                    req_group_ac_rates[gname] = _apply_ac_screen_jitter(
                        max(0.0, min(inc_g_ac - eff_tol, eff_ac_ratchet))
                    )
            elif explicit_group_floor is not None:
                req_group_ac_rates[gname] = _apply_ac_screen_jitter(explicit_group_floor)
            elif len(group_ac_rates) >= 2:
                req_group_ac_rates[gname] = unknown_auto_floor

        if probe_errors:
            probe_passed = False
            probe_reason = "probe_gate_failed:" + ",".join(sorted(probe_errors))
            probe_failures_out = {**strict_failures, **probe_errors}
            probe_deficit = round(
                max(0.0, required_rate - (cand_agg if cand_agg is not None else 0.0)), 4
            )
            blockers.append(probe_reason)
        elif cand_agg is None:
            probe_passed = True
            probe_reason = "skipped_all"
            probe_failures_out = {}
        else:
            overall_ok = (cand_agg + _RATE_EPS) >= required_rate
            if (
                eff_mode == "screen"
                and overall_ok
                and unjittered_target is not None
                and (cand_agg + _RATE_EPS) < unjittered_target
            ):
                warnings.append(f"screen_probe_below_outer_target:{cand_agg:.4f}<{unjittered_target:.4f}")
            overall_ac_ok = (
                required_ac_rate is None
                or active_ctrl_agg is None
                or (active_ctrl_agg + _RATE_EPS) >= required_ac_rate
            )
            if (
                eff_mode == "screen"
                and overall_ac_ok
                and unjittered_ac_rate is not None
                and active_ctrl_agg is not None
                and (active_ctrl_agg + _RATE_EPS) < unjittered_ac_rate
            ):
                warnings.append(
                    f"screen_ac_probe_below_outer_target:{active_ctrl_agg:.4f}<{unjittered_ac_rate:.4f}"
                )
            failing_groups: dict[str, tuple[float, float]] = {}
            for gname, g_rate in group_rates.items():
                g_req = req_group_rates.get(gname)
                if g_req is not None and g_rate + _RATE_EPS < g_req:
                    failing_groups[gname] = (g_rate, g_req)
            failing_ac_groups: dict[str, tuple[float, float]] = {}
            for gname, g_ac_rate in group_ac_rates.items():
                g_ac_req = req_group_ac_rates.get(gname)
                if g_ac_req is not None and g_ac_rate + _RATE_EPS < g_ac_req:
                    failing_ac_groups[gname] = (g_ac_rate, g_ac_req)

            zero_collapse_tasks: dict[str, float] = {}
            for tid, rate in active_rates.items():
                ac_tot = active_ctrl_totals.get(tid)
                if ac_tot is not None:
                    if ac_tot > 0 and tid in active_ctrl_rates and active_ctrl_rates[tid] <= _RATE_EPS:
                        zero_collapse_tasks[tid] = active_ctrl_rates[tid]
                elif tid in active_ctrl_rates:
                    if active_ctrl_rates[tid] <= _RATE_EPS:
                        zero_collapse_tasks[tid] = active_ctrl_rates[tid]
                elif req_group_rate is not None and rate <= _RATE_EPS:
                    zero_collapse_tasks[tid] = rate

            if (
                overall_ok
                and overall_ac_ok
                and not failing_groups
                and not failing_ac_groups
                and not zero_collapse_tasks
                and not active_ctrl_dropped_tasks
            ):
                probe_passed = True
                probe_reason = "ok"
                probe_failures_out = {}
                probe_deficit = 0.0
            else:
                probe_passed = False
                below_failures: dict[str, list[str]] = {}
                if not overall_ok:
                    if eff_det_full:
                        blockers.append(
                            f"probe_outer_target_regression:{cand_agg:.4f}<{required_rate:.4f}"
                        )
                    for task_id, rate in active_rates.items():
                        inc_task_r = inc_rates_by_task.get(task_id)
                        task_regressed = bool(
                            eff_det_full
                            and inc_task_r is not None
                            and rate + _RATE_EPS < inc_task_r
                            and active_failed_names.get(task_id)
                        )
                        if rate + _RATE_EPS < required_rate or task_regressed:
                            below_failures[task_id] = active_failed_names.get(task_id) or [
                                f"probe_pass_rate={rate:.2f}<{required_rate:.2f}"
                            ]
                if not overall_ac_ok and required_ac_rate is not None and active_ctrl_agg is not None:
                    blockers.append(
                        f"probe_active_control_regression:{active_ctrl_agg:.2f}<{required_ac_rate:.2f}"
                    )
                    bad_ac_tasks = [
                        tid for tid, ac_r in active_ctrl_rates.items() if ac_r + _RATE_EPS < required_ac_rate
                    ] or list(active_ctrl_rates)
                    for tid in bad_ac_tasks:
                        below_failures.setdefault(
                            tid,
                            active_failed_names.get(tid)
                            or [f"active_control_pass_rate={active_ctrl_rates[tid]:.2f}<{required_ac_rate:.2f}"],
                        )
                if failing_groups:
                    for gname, (g_rate, g_req) in sorted(failing_groups.items()):
                        blockers.append(f"probe_group_floor_failed:{gname}={g_rate:.2f}<{g_req:.2f}")
                        g_tids = group_task_ids.get(gname, [])
                        bad_in_g = [
                            t
                            for t in g_tids
                            if active_rates[t] + _RATE_EPS < g_req
                            or (
                                eff_det_full
                                and t in inc_rates_by_task
                                and active_rates[t] + _RATE_EPS < inc_rates_by_task[t]
                                and active_failed_names.get(t)
                            )
                        ] or g_tids
                        for tid in bad_in_g:
                            below_failures.setdefault(
                                tid,
                                active_failed_names.get(tid)
                                or [f"group_probe_pass_rate={g_rate:.2f}<{g_req:.2f}"],
                            )
                if failing_ac_groups:
                    for gname, (g_ac_rate, g_ac_req) in sorted(failing_ac_groups.items()):
                        blockers.append(
                            f"probe_active_control_group_failed:{gname}={g_ac_rate:.2f}<{g_ac_req:.2f}"
                        )
                        g_tids = group_ac_task_ids.get(gname, [])
                        bad_in_g = [t for t in g_tids if active_ctrl_rates[t] + _RATE_EPS < g_ac_req] or g_tids
                        for tid in bad_in_g:
                            below_failures.setdefault(
                                tid,
                                active_failed_names.get(tid)
                                or [f"group_active_control_pass_rate={g_ac_rate:.2f}<{g_ac_req:.2f}"],
                            )
                if zero_collapse_tasks:
                    for tid, z_rate in sorted(zero_collapse_tasks.items()):
                        blockers.append(f"probe_zero_task_collapse:{tid}")
                        below_failures.setdefault(
                            tid,
                            active_failed_names.get(tid) or [f"active_control_pass_rate={z_rate:.2f}==0.00"],
                        )
                if active_ctrl_dropped_tasks:
                    for tid, drop_reason in sorted(active_ctrl_dropped_tasks.items()):
                        blockers.append(f"probe_active_control_dropped:{tid}")
                        probe_errors.setdefault(tid, [drop_reason])
                        below_failures.setdefault(tid, [drop_reason])
                if not below_failures:
                    below_failures = dict(strict_failures) or {
                        task_id: [f"probe_pass_rate={rate:.2f}<{required_rate:.2f}"]
                        for task_id, rate in active_rates.items()
                    }
                probe_failures_out = below_failures
                probe_reason = "probe_gate_failed:" + ",".join(sorted(below_failures))
                blockers.insert(0, probe_reason)
                overall_def = max(0.0, required_rate - cand_agg)
                overall_ac_def = (
                    max(0.0, required_ac_rate - active_ctrl_agg)
                    if (not overall_ac_ok and required_ac_rate is not None and active_ctrl_agg is not None)
                    else 0.0
                )
                group_def = max(
                    (max(0.0, g_req - g_rate) for g_rate, g_req in failing_groups.values()),
                    default=0.0,
                )
                group_ac_def = max(
                    (max(0.0, g_ac_req - g_ac_rate) for g_ac_rate, g_ac_req in failing_ac_groups.values()),
                    default=0.0,
                )
                zero_def = (
                    max(
                        (max(0.0, (req_group_rate if req_group_rate is not None else required_rate) - r)
                         for r in zero_collapse_tasks.values()),
                        default=0.0,
                    )
                    if zero_collapse_tasks
                    else 0.0
                )
                drop_def = required_rate if active_ctrl_dropped_tasks else 0.0
                probe_deficit = round(max(overall_def, overall_ac_def, group_def, group_ac_def, zero_def, drop_def), 4)

    # Diagnostic violation cap enforcement
    cap_vr = _finite_rate(policy.max_diagnostic_violation_rate)
    diag_rows: list[tuple[str, float | None, str | None, int | None]] = []
    if isinstance(task_diagnostics, Mapping):
        for tid, raw_d in task_diagnostics.items():
            d_rate, d_status, d_origins = _extract_diag_meta(raw_d)
            diag_rows.append((str(tid), d_rate, d_status, d_origins))
    elif task_diagnostics is not None:
        for item in task_diagnostics:
            tid = str(getattr(item, "task", ""))
            if not tid:
                continue
            d_rate, d_status, d_origins = _extract_diag_meta(item)
            diag_rows.append((tid, d_rate, d_status, d_origins))

    diagnostic_violations: dict[str, float] = {}
    diagnostic_errors: dict[str, str] = {}
    observed_diag_rates: list[float] = []
    for tid, d_rate, d_status, d_origins in diag_rows:
        if d_status == "not_declared":
            continue
        if d_status == "skipped_empty":
            # Empty-stage diagnostics contract: skip strictly when stage_origins == 0 (or unspecified empty)
            # AND incumbent also has an empty stage when incumbent_diagnostics is provided; stay strictly
            # fail-closed whenever stage_origins > 0 or incumbent evaluated non-empty diagnostics.
            if d_origins is not None and d_origins > 0:
                if cap_vr is not None:
                    diagnostic_errors[tid] = "skipped_empty_nonempty_stage"
                continue
            if incumbent_diagnostics is not None and tid in incumbent_diagnostics:
                ref_rate, ref_status, ref_origins = _extract_diag_meta(incumbent_diagnostics.get(tid))
                inc_empty = (
                    ref_status == "skipped_empty"
                    or (ref_origins is not None and ref_origins == 0)
                )
                inc_nonempty = (
                    (ref_origins is not None and ref_origins > 0)
                    or (ref_rate is not None and ref_status not in ("skipped_empty", "not_declared"))
                )
                if inc_nonempty or not inc_empty:
                    if cap_vr is not None:
                        diagnostic_errors[tid] = "skipped_empty_incumbent_nonempty"
                    continue
            warnings.append(f"diagnostic_skipped_empty:{tid}")
            continue
        if d_rate is not None:
            observed_diag_rates.append(d_rate)
        if cap_vr is None:
            continue
        if d_status in ("missing", "error"):
            diagnostic_errors[tid] = d_status
        elif d_rate is None:
            diagnostic_errors[tid] = "missing"
        elif d_rate > cap_vr + _RATE_EPS:
            exempted = False
            if policy.allow_preexisting_diag_exemption and incumbent_diagnostics is not None:
                ref_rate, ref_status = _extract_diag_info(incumbent_diagnostics.get(tid))
                if (
                    ref_rate is not None
                    and ref_status not in ("error", "missing", "skipped_empty")
                    and ref_rate > cap_vr + _RATE_EPS
                    and d_rate <= ref_rate + _RATE_EPS
                ):
                    exempted = True
                    warnings.append(f"preexisting_diagnostic_violation:{tid}={d_rate:.4f}<={ref_rate:.4f}")
            if not exempted:
                diagnostic_violations[tid] = d_rate

    max_diag_vr = round(max(observed_diag_rates), 6) if observed_diag_rates else None
    diag_passed = not bool(diagnostic_violations or diagnostic_errors)
    if not diag_passed:
        if diagnostic_violations:
            bad_diag = sorted(set(diagnostic_violations) | set(diagnostic_errors))
            blockers.append("diagnostic_violation_above_cap:" + ",".join(bad_diag))
        else:
            blockers.append("diagnostic_gate_failed:" + ",".join(sorted(diagnostic_errors)))

    if local_degraded:
        warnings.append("local_smoke_degraded")

    ok = bool(probe_passed and diag_passed)
    pareto_speedup_adopted = evaluate_pareto_speedup(
        policy,
        mean_delta=mean_delta,
        ci_lo=ci_lo,
        speedup_ratio=speedup_ratio,
        incumbent_runtime_seconds=incumbent_runtime_seconds,
        hard_gates_passed=bool(ok and hard_score_gates_passed),
        score_reason=score_reason,
    )
    adoption_reason: str | None = None
    if pareto_speedup_adopted:
        adoption_reason = "pareto_speedup"
    elif ok and hard_score_gates_passed:
        clean_score_reason = str(score_reason).strip() if score_reason is not None else ""
        if clean_score_reason in ADOPTION_REASON_RANKS:
            adoption_reason = clean_score_reason
        elif (
            score_reason is None
            and _finite_float(mean_delta) is not None
            and _finite_float(ci_lo) is not None
            and float(mean_delta) > float(policy.min_delta)
            and float(ci_lo) > 0.0
        ):
            adoption_reason = "improved"
    return CandidateValidityVerdict(
        ok=ok,
        probe_passed=probe_passed,
        probe_pass_rate=cand_agg,
        active_control_pass_rate=active_ctrl_agg,
        incumbent_active_control_pass_rate=inc_ac_agg,
        required_active_control_pass_rate=required_ac_rate,
        min_group_active_control_pass_rate=min_group_ac_rate,
        group_active_control_pass_rates=group_ac_rates,
        required_group_active_control_pass_rates=req_group_ac_rates,
        required_probe_pass_rate=required_rate,
        min_group_probe_pass_rate=min_group_rate,
        required_group_probe_pass_rate=req_group_rate,
        required_group_probe_pass_rates=req_group_rates,
        group_probe_pass_rates=group_rates,
        probe_deficit=probe_deficit,
        probe_mode=probe_mode,
        probe_reason=probe_reason,
        probe_errors=probe_errors,
        probe_failures=probe_failures_out,
        incumbent_probe_pass_rate=inc_agg,
        diag_passed=diag_passed,
        max_diagnostic_violation_rate=max_diag_vr,
        diagnostic_violations=diagnostic_violations,
        diagnostic_errors=diagnostic_errors,
        local_degraded=bool(local_degraded),
        blockers=tuple(blockers),
        warnings=tuple(warnings),
        group_active_control_counts=group_ac_counts,
        incumbent_probe_baseline=inc_probe_baseline_tag,
        pareto_speedup_adopted=pareto_speedup_adopted,
        adoption_reason=adoption_reason,
        adoption_rank=adoption_reason_rank(adoption_reason),
    )


@dataclass(frozen=True, slots=True)
class LocalCollapseVerdict:
    """Canonical local collapse detection verdict shared by template screening and candidate checks."""

    collapsed_tasks: list[dict[str, Any]] = field(default_factory=list)
    collapsed_cells: list[dict[str, Any]] = field(default_factory=list)
    tiny_n_tasks: list[dict[str, Any]] = field(default_factory=list)
    tiny_n_cells: list[dict[str, Any]] = field(default_factory=list)
    sparse_cushioned_tasks: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_blocking_collapse(self) -> bool:
        return bool(self.collapsed_tasks or self.collapsed_cells)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _exact_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    return None


def _iter_cell_entries(raw_cells: Any) -> list[tuple[str, Mapping[str, Any]]]:
    entries: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(raw_cells, Mapping):
        for c_key, c_val in raw_cells.items():
            if isinstance(c_val, Mapping):
                entries.append((str(c_val.get("cell") or c_key or "?"), c_val))
    elif isinstance(raw_cells, Sequence) and not isinstance(raw_cells, (str, bytes)):
        for c_val in raw_cells:
            if isinstance(c_val, Mapping):
                entries.append((str(c_val.get("cell") or "?"), c_val))
    return entries


def check_local_collapse(
    reports: Mapping[str, Any],
    reference: Mapping[str, Any] | None = None,
    *,
    min_cell_n: int = 10,
    task_floor: float = -0.05,
    task_drop: float = 0.15,
    task_neg_drop: float = 0.10,
    cell_floor: float = -0.50,
    explosive_skill: float = 5.0,
    explosive_rmse_ratio: float = 20.0,
    skipped_empty: Iterable[str] | None = None,
    task_origins_fallback: Mapping[str, int] | None = None,
    sparse_hard_floor: float = LOCAL_TASK_SPARSE_HARD_FLOOR,
    sparse_ref_origins: int = LOCAL_TASK_SPARSE_REF_ORIGINS,
    sparse_max_cushion: float = LOCAL_TASK_SPARSE_MAX_CUSHION,
    sparse_se_scale: float = LOCAL_TASK_SPARSE_SE_SCALE,
    enable_sparse_cushion: bool = True,
) -> LocalCollapseVerdict:
    """Single-source-of-truth local task/cell collapse guard shared by screening and candidate validation.

    Preserves exact sparse-sensor and explosive-prediction semantics:
    - Offline sparse cell (``eligible == 0``, or legacy stub without ``eligible`` where ``n == 0`` and
      ``objective`` is absent/non-finite): skipped cleanly.
    - Online all-NaN/Inf cell (``eligible > 0`` and ``n == 0``): hard-blocked in ``collapsed_cells``.
    - Non-finite or explosive predictions (non-finite score/skill/rmse, ``|skill| > explosive_skill``,
      or ``rmse > explosive_rmse_ratio * baseline_rmse``): always hard-blocked regardless of ``n``.
    - Severe finite drawdown on tiny samples (``0 < n < min_cell_n``): downgraded to non-blocking
      ``tiny_n_tasks`` / ``tiny_n_cells`` warnings; ``n >= min_cell_n`` (or unknown ``n``) hard-blocks.
    - Bounded statistical small-n cushion on sparse tasks (``min_cell_n <= n_eff < sparse_ref_origins``):
      when suite mean delta is strictly positive, relaxes ``task_floor`` by a bounded ``1/sqrt(n)``
      SE cushion while ALWAYS hard-blocking explosive collapse (``< sparse_hard_floor``, default ``-0.15``)
      or large-n collapse (``n_eff >= sparse_ref_origins``).
    """

    collapsed_tasks: list[dict[str, Any]] = []
    collapsed_cells: list[dict[str, Any]] = []
    tiny_n_tasks: list[dict[str, Any]] = []
    tiny_n_cells: list[dict[str, Any]] = []
    sparse_cushioned_tasks: list[dict[str, Any]] = []

    if not isinstance(reports, Mapping):
        return LocalCollapseVerdict()

    ref_map: Mapping[str, Any] = reference if isinstance(reference, Mapping) else {}
    skipped_set = {str(tid) for tid in (skipped_empty or ())}
    origins_fb: Mapping[str, int] = task_origins_fallback if isinstance(task_origins_fallback, Mapping) else {}

    # Compute suite mean delta across eligible ok tasks so sparse-task small-n cushion only unlocks
    # when overall suite performance is strictly positive.
    suite_deltas: list[float] = []
    for t_id_s, t_rep_s in sorted(reports.items(), key=lambda item: str(item[0])):
        tid_str = str(t_id_s)
        if not isinstance(t_rep_s, Mapping) or tid_str in skipped_set:
            continue
        if "status" in t_rep_s:
            raw_st_s = str(t_rep_s.get("status") or "").strip().lower()
            if raw_st_s and raw_st_s != "ok":
                continue
        sc_s = _finite_float(t_rep_s.get("score"))
        if sc_s is None:
            continue
        ref_s = ref_map.get(tid_str) if isinstance(ref_map.get(tid_str), Mapping) else None
        inc_s = _finite_float(ref_s.get("score")) if isinstance(ref_s, Mapping) else None
        suite_deltas.append(sc_s - (inc_s if inc_s is not None else 0.0))
    suite_mean_delta: float | None = (
        (sum(suite_deltas) / len(suite_deltas)) if suite_deltas else None
    )
    eff_sparse_hard_floor = min(float(task_floor), float(sparse_hard_floor))

    for t_id_raw, t_rep in sorted(reports.items(), key=lambda item: str(item[0])):
        t_id = str(t_id_raw)
        if not isinstance(t_rep, Mapping) or t_id in skipped_set:
            continue
        if "status" in t_rep:
            raw_status = str(t_rep.get("status") or "").strip().lower()
            if raw_status and raw_status != "ok":
                continue

        cell_entries = _iter_cell_entries(t_rep.get("cells"))
        task_origins = _exact_int(t_rep.get("origins"))
        if task_origins is None and cell_entries:
            cell_ns = [
                v
                for _, c_item in cell_entries
                for v in (_exact_int(c_item.get("n")), _exact_int(c_item.get("eligible")))
                if v is not None
            ]
            if cell_ns:
                task_origins = max(cell_ns)
        if task_origins is None and t_id in origins_fb:
            fb_orig = _exact_int(origins_fb.get(t_id))
            if fb_orig is not None and fb_orig > 0:
                task_origins = fb_orig

        # Effective eligible origin count for sparse-site statistical cushion (respects sparse cell
        # eligibility when calendar stage size exceeds actual sensor-eligible origins).
        pos_cell_elig = sorted(
            v
            for _, c_item in cell_entries
            if (v := _exact_int(c_item.get("eligible"))) is not None and v > 0
        )
        if not pos_cell_elig:
            pos_cell_elig = sorted(
                v
                for _, c_item in cell_entries
                if (v := _exact_int(c_item.get("n"))) is not None and v > 0
            )
        if pos_cell_elig:
            med_elig = pos_cell_elig[len(pos_cell_elig) // 2]
            eff_eligible_origins: int | None = (
                min(task_origins, med_elig) if task_origins is not None else med_elig
            )
        else:
            eff_eligible_origins = task_origins

        ref_t = ref_map.get(t_id) if isinstance(ref_map.get(t_id), Mapping) else None
        inc_sc = _finite_float(ref_t.get("score")) if isinstance(ref_t, Mapping) else None
        base_inc_sc = inc_sc if inc_sc is not None else 0.0
        if base_inc_sc >= 0.0:
            eff_task_floor = max(float(task_floor), base_inc_sc - float(task_drop))
        else:
            eff_task_floor = min(float(task_floor), base_inc_sc - float(task_neg_drop))

        raw_t_sc = t_rep.get("score")
        t_sc = _finite_float(raw_t_sc)
        if raw_t_sc is not None and t_sc is None:
            collapsed_tasks.append({
                "task": t_id,
                "reason": "nonfinite_score",
                "score": None,
                "incumbent_score": inc_sc,
                "floor": round(eff_task_floor, 6),
                "origins": task_origins,
            })
        elif t_sc is not None and abs(t_sc) > float(explosive_skill):
            collapsed_tasks.append({
                "task": t_id,
                "reason": "explosive_score",
                "score": t_sc,
                "incumbent_score": inc_sc,
                "floor": round(eff_task_floor, 6),
                "origins": task_origins,
            })
        elif t_sc is not None and t_sc < eff_task_floor - _RATE_EPS:
            task_finding: dict[str, Any] = {
                "task": t_id,
                "reason": "score_below_floor",
                "score": t_sc,
                "incumbent_score": inc_sc,
                "floor": round(eff_task_floor, 6),
                "origins": task_origins,
            }
            if task_origins is not None and task_origins < int(min_cell_n):
                tiny_n_tasks.append(task_finding)
            else:
                sparse_cushioned = False
                if (
                    enable_sparse_cushion
                    and suite_mean_delta is not None
                    and suite_mean_delta > 0.0
                    and eff_eligible_origins is not None
                    and int(min_cell_n) <= eff_eligible_origins < int(sparse_ref_origins)
                    and t_sc >= eff_sparse_hard_floor - _RATE_EPS
                ):
                    raw_cushion = float(sparse_se_scale) * (
                        (1.0 / math.sqrt(float(eff_eligible_origins)))
                        - (1.0 / math.sqrt(float(sparse_ref_origins)))
                    )
                    cushion = min(max(0.0, float(sparse_max_cushion)), max(0.0, raw_cushion))
                    cushioned_floor = max(eff_sparse_hard_floor, eff_task_floor - cushion)
                    if t_sc >= cushioned_floor - _RATE_EPS:
                        sparse_cushioned = True
                        sparse_cushioned_tasks.append({
                            **task_finding,
                            "reason": "sparse_small_n_cushioned",
                            "eligible_origins": eff_eligible_origins,
                            "cushioned_floor": round(cushioned_floor, 6),
                            "cushion": round(cushion, 6),
                            "suite_mean_delta": round(suite_mean_delta, 6),
                        })
                if not sparse_cushioned:
                    collapsed_tasks.append(task_finding)

        ref_cell_map: dict[str, float] = {}
        if isinstance(ref_t, Mapping):
            for rc_name, rc_item in _iter_cell_entries(ref_t.get("cells")):
                rv = _finite_float(rc_item.get("skill"))
                if rv is not None:
                    ref_cell_map[rc_name] = rv

        for c_name, cell in cell_entries:
            explicit_elig = _exact_int(cell.get("eligible"))
            explicit_n = _exact_int(cell.get("n"))

            # Offline sparse cell: skip ONLY when eligible == 0 (or legacy stub omitting
            # "eligible" with n == 0 and absent/non-finite objective). NEVER skip an online
            # cell (eligible > 0, n == 0) whose candidate output all NaN/Inf!
            if explicit_elig == 0:
                continue
            if (
                explicit_elig is None
                and explicit_n == 0
                and _finite_float(cell.get("objective")) is None
            ):
                continue
            if explicit_elig is not None and explicit_elig > 0 and explicit_n == 0:
                collapsed_cells.append({
                    "task": t_id,
                    "cell": c_name,
                    "reason": "all_nonfinite_online_cell",
                    "skill": None,
                    "n": 0,
                    "eligible": explicit_elig,
                    "floor": float(cell_floor),
                })
                continue

            cell_n: int | None = (
                explicit_elig
                if explicit_elig is not None
                else (explicit_n if explicit_n is not None else task_origins)
            )
            raw_c_val = cell.get("skill")
            c_val = _finite_float(raw_c_val)
            raw_rmse = cell.get("rmse")
            c_rmse = _finite_float(raw_rmse)
            base_rmse = _finite_float(cell.get("baseline_rmse"))

            is_nonfinite_cell = (raw_c_val is not None and c_val is None) or (
                raw_rmse is not None and c_rmse is None
            )
            is_explosive_cell = bool(
                (c_val is not None and abs(c_val) > float(explosive_skill))
                or (
                    c_rmse is not None
                    and base_rmse is not None
                    and base_rmse > 1e-12
                    and c_rmse > float(explosive_rmse_ratio) * base_rmse
                )
                or (
                    c_rmse is not None
                    and (base_rmse is None or base_rmse <= 1e-12)
                    and c_rmse > 1e6
                )
            )
            if is_nonfinite_cell:
                collapsed_cells.append({
                    "task": t_id,
                    "cell": c_name,
                    "reason": "nonfinite_cell",
                    "skill": None,
                    "n": cell_n,
                    "eligible": explicit_elig,
                    "floor": float(cell_floor),
                })
                continue
            if is_explosive_cell:
                collapsed_cells.append({
                    "task": t_id,
                    "cell": c_name,
                    "reason": "explosive_cell",
                    "skill": c_val,
                    "rmse": c_rmse,
                    "baseline_rmse": base_rmse,
                    "n": cell_n,
                    "eligible": explicit_elig,
                    "floor": float(cell_floor),
                })
                continue
            if c_val is None or c_val >= float(cell_floor) - _RATE_EPS:
                continue

            ref_cv = ref_cell_map.get(c_name)
            if ref_cv is not None and ref_cv <= c_val + 0.05:
                continue
            if (
                ref_cv is None
                and inc_sc is not None
                and inc_sc <= float(cell_floor) + 0.15
                and t_sc is not None
                and t_sc >= inc_sc - 1e-6
            ):
                continue

            cell_finding: dict[str, Any] = {
                "task": t_id,
                "cell": c_name,
                "reason": "skill_below_floor",
                "skill": c_val,
                "ref_skill": ref_cv,
                "n": cell_n,
                "eligible": explicit_elig,
                "floor": float(cell_floor),
            }
            if cell_n is not None and cell_n < int(min_cell_n):
                tiny_n_cells.append(cell_finding)
            else:
                collapsed_cells.append(cell_finding)

    return LocalCollapseVerdict(
        collapsed_tasks=collapsed_tasks,
        collapsed_cells=collapsed_cells,
        tiny_n_tasks=tiny_n_tasks,
        tiny_n_cells=tiny_n_cells,
        sparse_cushioned_tasks=sparse_cushioned_tasks,
    )


def is_probe_record_feasible(
    probe_rec: Mapping[str, Any] | None,
    *,
    required_probe_pass_rate: float | None = None,
    required_active_control_pass_rate: float | None = None,
) -> bool:
    """Canonical calibrated/strict probe feasibility predicate for a single task or episode probe summary.

    In calibrated mode (``0.0 <= required_probe_pass_rate < 1.0``), judges strictly against
    ``required_probe_pass_rate`` and active-control non-collapse rather than rejecting records solely
    because ``summarize_probes()`` emitted ``probe_passed=False`` / ``probe_status="failed"`` when
    fewer than 100% of probes passed (e.g. ``15/16 = 93.75%`` or ``7/8 = 87.5%`` vs ``0.70`` bar).
    """

    if not isinstance(probe_rec, Mapping):
        return True
    st = str(probe_rec.get("probe_status") or probe_rec.get("status") or "").strip().lower()
    if st in ("skipped_inactive", "not_declared"):
        return True
    if st in ("error", "missing", "skipped_unavailable", "skipped_early_exit"):
        return False
    _ac_passed, ac_total, ac_rate = _extract_active_control_info(probe_rec)
    if ac_total is not None and ac_total > 0 and (ac_rate is None or ac_rate <= _RATE_EPS):
        return False
    if ac_total is None and _breakdown_has_active_control_probes(probe_rec):
        return False

    rate = _finite_rate(probe_rec.get("probe_pass_rate"))
    if rate is None:
        rate = _finite_rate(probe_rec.get("pass_rate"))
    if rate is None:
        ev_n = _finite_float(probe_rec.get("evaluated"))
        pass_n = _finite_float(probe_rec.get("passed_count"))
        if pass_n is None:
            pass_n = _finite_float(probe_rec.get("passed"))
        if ev_n is not None and pass_n is not None and ev_n > 0.0:
            rate = max(0.0, min(1.0, pass_n / ev_n))

    req_rate = _finite_rate(required_probe_pass_rate)
    strict = req_rate is None or req_rate >= 1.0 - _RATE_EPS
    if strict:
        if st == "failed" or probe_rec.get("probe_passed") is False:
            return False
        if probe_rec.get("failed_probes"):
            return False
        if rate is not None:
            if rate < 1.0 - _RATE_EPS:
                return False
        elif probe_rec.get("probe_passed") is not True:
            return False
    else:
        assert req_rate is not None
        if rate is not None:
            if rate + _RATE_EPS < req_rate:
                return False
        elif probe_rec.get("probe_passed") is not True:
            return False

    req_ac = _finite_rate(required_active_control_pass_rate)
    return not (req_ac is not None and ac_rate is not None and ac_rate + _RATE_EPS < req_ac)


def evaluate_protocol_feasibility(
    task_probes: Mapping[str, Mapping[str, Any] | None] | Sequence[Any] | None,
    task_diagnostics: Mapping[str, Mapping[str, Any] | float | None] | Sequence[Any] | None,
    policy: GatePolicy,
    *,
    task_groups: Mapping[str, str] | None = None,
    incumbent_diagnostics: Mapping[str, Mapping[str, Any] | float | None] | None = None,
    mode: str = "outer",
) -> CandidateValidityVerdict:
    """Evaluate any arm (incumbent or candidate) symmetrically against ``policy``'s protocol floor.

    Uses ``evaluate_candidate_gates`` with no incumbent ratchet so incumbent and candidate arms are
    classified feasible/infeasible under the exact same protocol probe, active-control, group-floor,
    and diagnostic constraints.
    """

    return evaluate_candidate_gates(
        task_probes,
        task_diagnostics,
        policy,
        task_groups=task_groups,
        incumbent_probes=None,
        incumbent_pass_rate=None,
        incumbent_active_control_pass_rate=None,
        incumbent_group_active_control_rates=None,
        incumbent_diagnostics=incumbent_diagnostics,
        incumbent_is_naive_template=True,
        mode=mode,
        screen_jitter_tol=0.0,
    )


def lexicographic_dominates_infeasible(
    *,
    candidate_feasible: bool,
    incumbent_feasible: bool,
    candidate_mean_score: float | None,
    min_task_delta: float | None = None,
    min_task_score: float | None = None,
    task_cap: float = 0.03,
    diag_ok: bool = True,
    catastrophic_drop_mult: float = LEXICOGRAPHIC_CATASTROPHIC_DROP_MULT,
    min_task_floor: float = LEXICOGRAPHIC_MIN_TASK_FLOOR,
) -> bool:
    """Symmetric lexicographic (feasibility-first) dominance shared identically by Relay and Outer gates.

    A protocol-feasible, diagnostic-clean candidate strictly dominates a protocol-infeasible incumbent
    iff the candidate is non-collapsing:
    - ``candidate_mean_score > 0.0`` (strictly above naive baseline);
    - no catastrophic single-task drop (``min_task_delta >= -max(3.5 * task_cap, 0.06)``);
    - no severe collapse below naive baseline on any task (``min_task_score >= -0.05``).
    When both arms are feasible (or both infeasible), returns ``False`` so comparison proceeds strictly
    on raw undiscounted scores.
    """

    if not (bool(candidate_feasible) and not bool(incumbent_feasible) and bool(diag_ok)):
        return False
    cand_mean = _finite_float(candidate_mean_score)
    if cand_mean is None or cand_mean <= 0.0:
        return False
    if min_task_score is not None:
        min_sc = _finite_float(min_task_score)
        if min_sc is None or min_sc < float(min_task_floor) - _RATE_EPS:
            return False
    if min_task_delta is not None:
        min_d = _finite_float(min_task_delta)
        eff_cap = max(0.0, _finite_float(task_cap) or 0.0)
        catastrophic_cap = max(float(catastrophic_drop_mult) * eff_cap, 0.06)
        if min_d is None or min_d < -catastrophic_cap - _RATE_EPS:
            return False
    return True


def filter_clean_incumbent_indices(
    candidate_violation_rate: float | None,
    candidate_diagnostic_status: str | None,
    incumbent_episode_violation_rates: Sequence[float | None] = (),
    *,
    incumbent_aggregate_violation_rate: float | None = None,
    n_incumbent: int = 0,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Partition incumbent episode indices into ``(clean_indices, violated_indices)`` for feasibility-first
    per-task ``task_cap`` checks (matching V35 lexicographic feasibility ordering).

    Applies strictly when the candidate has verified ``0.0`` diagnostic violations on the task while one or
    more incumbent episodes on that task recorded ``violation_rate > 0.0``. When the candidate is not
    verified violation-free or no incumbent episode violated diagnostics, returns ``(tuple(range(n)), ())``.
    """

    has_per_ep = bool(incumbent_episode_violation_rates)
    n = len(incumbent_episode_violation_rates) if has_per_ep else max(0, int(n_incumbent))
    if n <= 0:
        return (), ()
    all_idx = tuple(range(n))
    cand_st = str(candidate_diagnostic_status or "").strip().lower()
    cand_vr = _finite_float(candidate_violation_rate)
    cand_clean = bool(
        cand_vr is not None
        and cand_vr <= _RATE_EPS
        and cand_st not in ("error", "missing", "not_declared", "skipped_empty")
    )
    if not cand_clean:
        return all_idx, ()
    if has_per_ep and (n_incumbent <= 0 or len(incumbent_episode_violation_rates) == int(n_incumbent)):
        violated = tuple(
            j
            for j, raw_vr in enumerate(incumbent_episode_violation_rates)
            if (vr := _finite_float(raw_vr)) is not None and vr > _RATE_EPS
        )
        if not violated:
            return all_idx, ()
        viol_set = set(violated)
        clean = tuple(j for j in range(len(incumbent_episode_violation_rates)) if j not in viol_set)
        return clean, violated
    inc_agg = _finite_float(incumbent_aggregate_violation_rate)
    if not has_per_ep and n == 1 and inc_agg is not None and inc_agg > _RATE_EPS:
        return (), (0,)
    return all_idx, ()


__all__ = [
    "ADOPTION_REASON_RANKS",
    "AUTO_MIN_GROUP_PROBE_FLOOR",
    "AUTO_MIN_GROUP_PROBE_SLACK",
    "CALIBRATED_PROBE_FLOOR",
    "CALIBRATED_PROBE_RATCHET_CAP",
    "LEXICOGRAPHIC_CATASTROPHIC_DROP_MULT",
    "LEXICOGRAPHIC_MIN_TASK_FLOOR",
    "LOCAL_TASK_SPARSE_HARD_FLOOR",
    "LOCAL_TASK_SPARSE_MAX_CUSHION",
    "LOCAL_TASK_SPARSE_REF_ORIGINS",
    "LOCAL_TASK_SPARSE_SE_SCALE",
    "PARETO_MODULARIZE_DEFAULT_MIN_EXTRACTED_LINES",
    "PARETO_MODULARIZE_DEFAULT_MIN_REDUCED_WITH_NEW_MODULE",
    "PARETO_MODULARIZE_DEFAULT_MIN_REDUCTION_RATIO",
    "PARETO_MODULARIZE_NEAR_TIE_EPS",
    "CandidateValidityVerdict",
    "CellVerdict",
    "Decision",
    "GatePolicy",
    "LocalCollapseVerdict",
    "adoption_reason_rank",
    "check_local_collapse",
    "compare",
    "evaluate_candidate_gates",
    "evaluate_pareto_modularize",
    "evaluate_pareto_speedup",
    "evaluate_protocol_feasibility",
    "extract_active_control_info",
    "filter_clean_incumbent_indices",
    "is_probe_record_feasible",
    "lexicographic_dominates_infeasible",
    "objective_interval",
    "select_winning_adoption",
]
