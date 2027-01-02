"""Intra-generation mini-batch relay evolution: stratified sampling, stage ranking, and finalist selection.

A generation with ``relay_stages >= 2`` explores multiple candidates cheaply on complementary mini-batches of
training tasks (1 replicate each), immediately feeds the winning harness and raw trajectories into the next
intra-generation evolver stage, and promotes only the best distinct finalist(s) into the clean full-suite
adoption gate. This increases effective evolution steps per generation while preserving full Bonferroni
statistical power and zero selection-bias contamination at the final adoption gate.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

from ..episodes.judge import score_usable
from ..episodes.outcome import classify_episode_outcome
from ..evaluation.gates import (
    GatePolicy,
    evaluate_candidate_gates,
    evaluate_protocol_feasibility,
    lexicographic_dominates_infeasible,
)
from ..evaluation.suite import signed_rank_critical
from ..kernel.canonical import finite_float, is_finite
from ..task.spec import TaskSpec
from .fold import SCORED_STATUSES


def effective_relay_candidates(
    candidates: int, relay_candidates: int, *, beam_width: int = 1
) -> int:
    """Candidates explored per relay screening stage.

    In auto mode (``relay_candidates <= 0``), picks at least ``2`` (and at least ``beam_width + 1`` when
    ``beam_width > 1``, so Stage 2+ keeps all ``beam_width`` branches active after reserving 1 slot for
    the carried Stage-1 leader), capped at ``4`` (or ``min(6, beam_width + 1)`` for ``beam_width >= 4``).
    """

    if relay_candidates > 0:
        return min(6, max(1, relay_candidates))
    bw = max(1, min(4, int(beam_width)))
    min_auto = bw + 1 if bw > 1 else 2
    cap = max(4, min(6, min_auto))
    return min(cap, max(min_auto, candidates))


MIN_STAGE_MINUTES = 20.0  # evolver minutes each relay stage needs at least; enables 2-stage relay at 60m
TAIL_TOLERANCE = 0.0005  # single-task dip below this noise floor does not incur tail penalty (matches PARETO_TIE)
ROBUST_TAIL_DEADZONE_CAP_SHARE = 0.25  # stage-ranking noise-calibrated tail deadzone floor as share of task_cap
ROBUST_TAIL_DEADZONE_SD_MULT = 1.0  # stage-ranking noise-calibrated tail deadzone scaling on incumbent task SD
DEFAULT_MIN_DELTA = 0.005  # default practical suite delta (matches SuiteGates.min_delta)
DEFAULT_TASK_CAP = 0.03  # default per-task regression cap (matches SuiteGates.task_cap)
SPLIT_MIN_DELTA_SHARE = 0.4  # 50%-split & stepping-stone mean floor relative to practical min_delta
SPLIT_HL_TO_LOSS_RATIO = 0.30  # dimensionless HL-lift / tail-loss floor on 50%-splits with robust_delta <= 0
SPLIT_MAX_LOSS_CAP_MULT = 1.5  # max single-task tail loss on a 50%-split relative to task_cap
MAJORITY_HL_TO_LOSS_RATIO = 0.25  # fallback dimensionless HL / tail-loss floor when practical min_delta == 0
MAJORITY_MAX_LOSS_CAP_MULT = 2.0  # majority-win worst-task loss threshold requiring >= 0.5x HL lift
MAJORITY_TAIL_HL_RATIO = 0.50  # required hl_delta / worst_loss when worst_loss > 2.0 * task_cap
MAJORITY_CATASTROPHIC_LOSS_CAP_MULT = 3.5  # unconditional worst-task crash rejection (> 3.5 * task_cap)
MAJORITY_SD_TAIL_RELAX_MULT = 1.5  # modest R=1 incumbent-SD relaxation on non-catastrophic 2.0*task_cap tail bound
MAJORITY_SD_TAIL_RELAX_CAP_MULT = 1.0  # cap SD relaxation at +1.0 * task_cap on <=4-task screening
MAJORITY_SD_TAIL_RELAX_WIDE_CAP_MULT = 1.35  # wider R=1 extreme-value / kept_start cap on paired>=8 (still < 3.5*cap)
MAJORITY_KEPT_START_TAIL_RELAX_MULT = 0.5  # R=1 kept_start anchoring variance buffer on paired>=8 (still < 3.5*cap)
STEPPING_STONE_LOSS_CAP_MULT = 2.0  # base max single-task dip for an intermediate stepping stone (x task_cap)
STEPPING_STONE_SD_MAX_LOSS_CAP_MULT = 2.5  # hard ceiling for SD-aware R=1 stepping-stone tolerance (x task_cap)
STEPPING_STONE_SD_MULT = 2.0  # modest incumbent-SD scaling factor on R=1 screening with better >= 0.75 * paired
RELAY_STEPPING_STONE_MAX_LOSS = STEPPING_STONE_LOSS_CAP_MULT * DEFAULT_TASK_CAP  # default 0.06
SINGLE_ANCHOR_CRASH_MEAN_MULT = 2.0 / 3.0  # mean drop <= -(2/3) * task_cap signals a crashed single anchor
SINGLE_ANCHOR_CRASH_MIN_MULT = 2.0  # worst-task drop <= -2 * task_cap signals a crashed single anchor
SINGLE_ANCHOR_NEG_OFFSET_CAP_MULT = 1.0  # cap negative stage offset from a single crashed anchor at -task_cap
SINGLE_CARRIED_ANCHOR_EB_SHRINK = 0.25  # Empirical Bayes shrinkage on a single S1 carried_leader anchor shift
SEVERE_SLOW_RUNTIME_SECONDS = 75.0  # local runtime above which a runner-up risks hidden judge timeout
_JUDGE_TIMEOUT_STATUSES = frozenset({"timeout", "fit_timeout"})


def effective_relay_finalists(requested: int, *, tasks: int, test: str, confidence: float) -> int:
    """Power-preserving cap on relay finalists promoted into the full-suite adoption gate.

    Uses the continuous Wilcoxon signed-rank rank-sum power criterion: retain the largest ``k <= requested``
    such that ``signed_rank_critical(tasks, (1 - confidence) / k) >= math.ceil(tasks / 2)`` (preserving
    tolerance for a median-rank single-task dip without collapsing adoption power), always returning at least
    ``1`` whenever one-sided signed-rank is reachable at ``k=1``.
    """

    req = max(1, int(requested))
    if req <= 1 or test != "signed_rank" or tasks < 3 or not is_finite(confidence):
        return req
    conf = float(confidence)
    if not (0.0 < conf < 1.0):
        return req
    c_best = signed_rank_critical(tasks, 1.0 - conf)
    if c_best < 0:
        # compare_suite falls back to tasks_t whenever even k=1 cannot run signed_rank
        return req
    min_critical = math.ceil(tasks / 2)
    for k in range(req, 0, -1):
        if signed_rank_critical(tasks, (1.0 - conf) / k) >= min_critical:
            return k
    return 1


STAGE1_FRONT_LOAD_SHARE_2 = 0.56
STAGE1_FRONT_LOAD_SHARE_N = 0.42
STAGE1_MODE_B_FRONT_LOAD_SHARE_2 = 0.60
STAGE1_MODE_B_FRONT_LOAD_SHARE_N = 0.45


def effective_relay_stages(relay_stages: int, evolver_minutes: float) -> int:
    """Relay stages a generation runs: ``relay_stages``, but no more than ``evolver_minutes`` gives each stage
    ``MIN_STAGE_MINUTES``; 1 is a standard round. With 20 minutes split in two, each stage's evolver had 10 (8 at
    least): too little to read the evidence, screen variants and check candidates (2026-11-30 review)."""

    return max(1, min(relay_stages, math.floor(evolver_minutes / MIN_STAGE_MINUTES)))


def effective_stage_minutes(
    evolver_minutes: float,
    total_stages: int,
    stage: int,
    *,
    front_load: bool = False,
    model_tools_enabled: bool = False,
) -> float:
    """Evolver wall-clock budget for relay ``stage`` (1-indexed), preserving total ``evolver_minutes``.

    When ``front_load`` or ``model_tools_enabled`` is True (Stage 1 runs discovery, builds cold-start
    templates, or performs cold Mode B pretrained probing and GPU stage warmups while later stages reuse
    warmed caches and trained artifacts), allocates a larger share to Stage 1 while guaranteeing every
    stage keeps at least ``MIN_STAGE_MINUTES`` whenever ``evolver_minutes >= total_stages * MIN_STAGE_MINUTES``.
    """

    total = float(evolver_minutes)
    if not is_finite(total) or total <= 0.0:
        return 0.0
    stages = max(1, int(total_stages))
    if stages <= 1:
        return round(total, 1)
    eff_front_load = bool(front_load or model_tools_enabled)
    if not eff_front_load or total <= stages * MIN_STAGE_MINUTES:
        return round(total / stages, 1)
    reserve_rest = (stages - 1) * MIN_STAGE_MINUTES
    max_s1 = max(MIN_STAGE_MINUTES, total - reserve_rest)
    if model_tools_enabled:
        target_share = (
            STAGE1_MODE_B_FRONT_LOAD_SHARE_2 if stages == 2 else STAGE1_MODE_B_FRONT_LOAD_SHARE_N
        )
    else:
        target_share = STAGE1_FRONT_LOAD_SHARE_2 if stages == 2 else STAGE1_FRONT_LOAD_SHARE_N
    s1 = round(min(max_s1, max(MIN_STAGE_MINUTES, total * target_share)), 1)
    if int(stage) <= 1:
        return s1
    rest_total = max(MIN_STAGE_MINUTES * (stages - 1), total - s1)
    return round(rest_total / (stages - 1), 1)


def effective_relay_batch(total_tasks: int, *, total_stages: int, batch_size: int = 0) -> int:
    """Number of training tasks screened per relay stage."""

    if total_tasks <= 0:
        return 0
    if batch_size > 0:
        return min(total_tasks, max(1, batch_size))
    return max(1, min(total_tasks, math.ceil(total_tasks / max(1, total_stages))))


def select_stage_tasks(
    tasks: Sequence[TaskSpec],
    *,
    generation: int,
    stage: int,
    total_stages: int,
    batch_size: int = 0,
    task_difficulty: Mapping[str, float] | None = None,
    balance_scores: Mapping[str, float] | None = None,
) -> list[TaskSpec]:
    """Deterministically pick a stratified, complementary mini-batch of training tasks for a relay stage.

    Tasks are interleaved across ``task.dataset`` groups before slicing so every mini-batch balances groups and
    consecutive stages within a generation draw complementary slices. When ``balance_scores`` (e.g. Gen-0
    baseline scores) is provided, tasks within each dataset bucket are serpentine-interleaved by score across
    stages so Stage 1 and Stage 2 have matched baseline difficulty (preventing uncalibrated easy/hard splits).
    Otherwise, when ``task_difficulty`` is provided, each dataset bucket is sorted by descending difficulty/regret
    so Stage 1 screens the highest-regret tasks across every dataset first; else successive generations rotate.
    """

    if not tasks:
        return []
    groups: dict[str, list[tuple[int, TaskSpec]]] = {}
    for idx, task in enumerate(tasks):
        groups.setdefault(task.dataset, []).append((idx, task))
    count = effective_relay_batch(len(tasks), total_stages=total_stages, batch_size=batch_size)
    if count >= len(tasks):
        ring_all: list[TaskSpec] = []
        raw_buckets = [[t for _, t in bucket] for bucket in groups.values()]
        max_len_all = max(len(bucket) for bucket in raw_buckets)
        for index in range(max_len_all):
            for bucket in raw_buckets:
                if index < len(bucket):
                    ring_all.append(bucket[index])
        return ring_all

    use_balance = bool(
        balance_scores and any(t.id in balance_scores and is_finite(balance_scores[t.id]) for t in tasks)
    )
    if use_balance and balance_scores is not None:
        n_slots = max(1, int(total_stages))
        known_vals = [
            float(balance_scores[t.id])
            for t in tasks
            if t.id in balance_scores and is_finite(balance_scores[t.id])
        ]
        fallback_score = (sum(known_vals) / len(known_vals)) if known_vals else 0.0

        def _bscore(task: TaskSpec) -> float:
            raw = balance_scores.get(task.id)
            return float(raw) if raw is not None and is_finite(raw) else fallback_score

        # Keep dataset stratification for multi-task datasets, coalesce singleton datasets by domain prefix
        # (e.g. two 1-task datasets sharing a prefix) so every stage balances both domains and baseline difficulty.
        bal_buckets: list[list[tuple[int, TaskSpec]]] = []
        small_by_prefix: dict[str, list[tuple[int, TaskSpec]]] = {}
        for bucket in groups.values():
            if len(bucket) >= n_slots:
                bal_buckets.append(list(bucket))
            else:
                for orig_idx, task in bucket:
                    pfx = task.id.split(".", 1)[0] if "." in task.id else ""
                    small_by_prefix.setdefault(pfx, []).append((orig_idx, task))
        leftovers: list[tuple[int, TaskSpec]] = []
        for pfx_bucket in small_by_prefix.values():
            if len(pfx_bucket) >= 2:
                bal_buckets.append(pfx_bucket)
            else:
                leftovers.extend(pfx_bucket)
        if leftovers:
            bal_buckets.append(leftovers)

        sorted_buckets = [
            sorted(bucket, key=lambda pair: (-_bscore(pair[1]), pair[0]))
            for bucket in bal_buckets
        ]
        # Process highest score-spread buckets first so later smaller-spread buckets fine-tune slot balance.
        sorted_buckets.sort(
            key=lambda b: (-(_bscore(b[0][1]) - _bscore(b[-1][1])), b[0][0])
        )
        stage_slots: list[list[TaskSpec]] = [[] for _ in range(n_slots)]
        slot_sums: list[float] = [0.0 for _ in range(n_slots)]
        for bucket in sorted_buckets:
            for start in range(0, len(bucket), n_slots):
                chunk = bucket[start : start + n_slots]
                target_slots = sorted(
                    range(n_slots),
                    key=lambda s: (len(stage_slots[s]), slot_sums[s], s),
                )[: len(chunk)]
                # Pair highest-score task in chunk with lowest-score target slot, down to lowest -> highest.
                target_slots.sort(key=lambda s: (slot_sums[s], len(stage_slots[s]), s))
                for (_, task), s in zip(chunk, target_slots, strict=True):
                    stage_slots[s].append(task)
                    slot_sums[s] += _bscore(task)
        # Deterministic per-generation cyclic rotation of which balanced slot goes first
        rot = (max(1, generation) - 1) % n_slots
        rotated_slots = [stage_slots[(rot + i) % n_slots] for i in range(n_slots)]
        ring_bal: list[TaskSpec] = [t for slot_tasks in rotated_slots for t in slot_tasks]
        s_idx = (max(1, stage) - 1) % n_slots
        if batch_size <= 0 and len(rotated_slots[s_idx]) == count:
            return list(rotated_slots[s_idx])
        offset_bal = sum(len(rotated_slots[i]) for i in range(s_idx)) % len(ring_bal)
        chosen_bal: list[TaskSpec] = []
        seen_bal: set[str] = set()
        for step in range(len(ring_bal)):
            task = ring_bal[(offset_bal + step) % len(ring_bal)]
            if task.id not in seen_bal:
                seen_bal.add(task.id)
                chosen_bal.append(task)
                if len(chosen_bal) >= count:
                    break
        return chosen_bal

    use_diff = bool(task_difficulty)
    ordered_groups: list[list[TaskSpec]] = []
    for bucket in groups.values():
        if use_diff and task_difficulty is not None:
            bucket = sorted(
                bucket,
                key=lambda pair: (
                    -float(task_difficulty[pair[1].id])
                    if pair[1].id in task_difficulty and is_finite(task_difficulty[pair[1].id])
                    else 0.0,
                    pair[0],
                ),
            )
        ordered_groups.append([task for _, task in bucket])
    ring: list[TaskSpec] = []
    max_len = max(len(bucket) for bucket in ordered_groups)
    for index in range(max_len):
        for bucket in ordered_groups:
            if index < len(bucket):
                ring.append(bucket[index])
    if use_diff:
        offset = ((max(1, stage) - 1) * count) % len(ring)
    else:
        offset = ((max(1, generation) - 1) + (max(1, stage) - 1) * count) % len(ring)
    chosen: list[TaskSpec] = []
    seen: set[str] = set()
    for step in range(len(ring)):
        task = ring[(offset + step) % len(ring)]
        if task.id not in seen:
            seen.add(task.id)
            chosen.append(task)
            if len(chosen) >= count:
                break
    return chosen


def _hodges_lehmann(deltas: Sequence[float]) -> float | None:
    """Hodges-Lehmann estimator (median of all Walsh pairwise averages), robust to single-task outliers."""

    n = len(deltas)
    if n == 0:
        return None
    walsh = sorted(0.5 * (deltas[i] + deltas[j]) for i in range(n) for j in range(i, n))
    mid = len(walsh) // 2
    if len(walsh) % 2 == 1:
        return walsh[mid]
    return 0.5 * (walsh[mid - 1] + walsh[mid])


def _min_paired_tasks(total_tasks: int) -> int:
    """Minimum paired tasks required in a relay stage (strict majority of stage tasks)."""

    return (int(total_tasks) // 2) + 1 if int(total_tasks) > 0 else 1


def _coalesce_min_delta(value: float | None) -> float:
    parsed = finite_float(value)
    return max(0.0, parsed if parsed is not None else DEFAULT_MIN_DELTA)


def _coalesce_task_cap(value: float | None) -> float:
    parsed = finite_float(value)
    return max(1e-9, parsed if parsed is not None else DEFAULT_TASK_CAP)


def _relay_tail_loss_rejected(
    *,
    worst_loss: float,
    hl_delta: float | None,
    task_cap: float,
    worst_task_sd: float | None = None,
    candidate_replicates: int | None = None,
    better: int | None = None,
    paired: int | None = None,
    worst_task_kept_start: bool = False,
) -> bool:
    """True when a single-task tail loss violates the relay majority/catastrophic crash guard.

    Always rejects catastrophic single-task crashes (``worst_loss > 3.5 * task_cap``), and rejects deep
    tail losses (``worst_loss > 2.0 * task_cap``) unless median Hodges-Lehmann lift covers at least half
    of the worst-task loss (``hl_delta >= 0.5 * worst_loss``).

    On single-replicate (``candidate_replicates == 1``) screening where ``better >= 0.75 * paired``,
    modestly relaxes the non-catastrophic ``2.0 * task_cap`` bound using per-task incumbent replicate SD
    (capped at ``+1.0 * task_cap`` for ``paired < 8``; expanded to ``+1.35 * task_cap`` and accounting for
    ``R=1 kept_start`` anchoring variance when ``paired >= 8``) while ALWAYS enforcing the
    ``3.5 * task_cap`` catastrophic ceiling.
    """

    if worst_loss > MAJORITY_CATASTROPHIC_LOSS_CAP_MULT * task_cap:
        return True
    tail_limit = MAJORITY_MAX_LOSS_CAP_MULT * task_cap
    sd_val = finite_float(worst_task_sd)
    if (
        candidate_replicates == 1
        and paired is not None
        and paired > 0
        and better is not None
        and better >= 0.75 * paired
    ):
        is_wide = paired >= 8
        cap_mult = MAJORITY_SD_TAIL_RELAX_WIDE_CAP_MULT if is_wide else MAJORITY_SD_TAIL_RELAX_CAP_MULT
        raw_relax = 0.0
        if sd_val is not None and sd_val > 0.0:
            raw_relax += MAJORITY_SD_TAIL_RELAX_MULT * sd_val
        if is_wide and worst_task_kept_start:
            raw_relax += MAJORITY_KEPT_START_TAIL_RELAX_MULT * task_cap
        if raw_relax > 0.0:
            sd_relax = min(raw_relax, cap_mult * task_cap)
            tail_limit = min(
                MAJORITY_CATASTROPHIC_LOSS_CAP_MULT * task_cap,
                tail_limit + sd_relax,
            )
    return bool(
        worst_loss > tail_limit
        and (hl_delta is None or hl_delta < MAJORITY_TAIL_HL_RATIO * worst_loss)
    )


def _relay_beats_incumbent(
    *,
    paired: int,
    better: int,
    mean_delta: float | None,
    hl_delta: float | None,
    robust_delta: float | None,
    total_tasks: int = 0,
    min_delta: float | None = None,
    practical_delta: float | None = DEFAULT_MIN_DELTA,
    task_cap: float | None = DEFAULT_TASK_CAP,
    worst_task_sd: float | None = None,
    candidate_replicates: int | None = None,
    worst_task_kept_start: bool = False,
) -> bool:
    """Whether a relay screening candidate shows credible net improvement over incumbent.

    Uses dimensionless Hodges-Lehmann / ``task_cap``-relative criteria to block:
    1) Sparse partial coverage (fewer than a strict majority of stage tasks paired);
    2) Single-task outliers pulling ``mean_delta > 0`` while ``hl_delta <= 0``;
    3) Catastrophic single-task crashes (``worst_loss > 3.5 * task_cap``) or deep tail losses
       (``worst_loss > 2.0 * task_cap``, modestly SD-relaxed on ``R=1`` when ``better >= 0.75 * paired``,
       with ``hl_delta < 0.5 * worst_loss``) even on majority wins;
    4) Noisy 50%-splits where worst-task loss dominates the Hodges-Lehmann median lift
       (``hl_delta < SPLIT_HL_TO_LOSS_RATIO * loss``) or exceeds ``SPLIT_MAX_LOSS_CAP_MULT * task_cap``;
    5) Sub-threshold tail-crashing majority candidates (``mean_delta < practical_delta`` while
       ``robust_delta <= 0``).
    """

    min_paired = _min_paired_tasks(total_tasks) if total_tasks > 0 else 1
    if paired < min_paired or mean_delta is None or mean_delta <= 0.0 or better < paired / 2.0:
        return False
    if hl_delta is not None and hl_delta <= 0.0:
        return False
    eff_min = _coalesce_min_delta(practical_delta)
    eff_cap = _coalesce_task_cap(task_cap)
    tail_tol = min(TAIL_TOLERANCE, 0.1 * eff_cap)
    if min_delta is not None:
        worst_loss = max(0.0, -float(min_delta))
        loss = max(0.0, -float(min_delta) - tail_tol)
    elif hl_delta is not None and robust_delta is not None:
        loss = max(0.0, float(hl_delta) - float(robust_delta))
        worst_loss = loss
    else:
        loss = 0.0
        worst_loss = 0.0
    if _relay_tail_loss_rejected(
        worst_loss=worst_loss,
        hl_delta=hl_delta,
        task_cap=eff_cap,
        worst_task_sd=worst_task_sd,
        candidate_replicates=candidate_replicates,
        better=better,
        paired=paired,
        worst_task_kept_start=worst_task_kept_start,
    ):
        return False
    if paired >= 4:
        raw_robust = (hl_delta - loss) if hl_delta is not None else robust_delta
        if better <= paired / 2.0:
            if mean_delta < SPLIT_MIN_DELTA_SHARE * eff_min:
                return False
            if robust_delta is not None and robust_delta <= 0.0 and (
                hl_delta is None
                or mean_delta < eff_min
                or loss > SPLIT_MAX_LOSS_CAP_MULT * eff_cap
                or hl_delta < SPLIT_HL_TO_LOSS_RATIO * loss
            ):
                return False
        elif robust_delta is not None and robust_delta <= 0.0:
            if eff_min > 0.0:
                if mean_delta < eff_min:
                    return False
            elif hl_delta is None or hl_delta < MAJORITY_HL_TO_LOSS_RATIO * loss:
                return False
        elif (
            raw_robust is not None
            and raw_robust <= 0.0
            and eff_min > 0.0
            and mean_delta < SPLIT_MIN_DELTA_SHARE * eff_min
        ):
            return False
    return True


def _tla_ratchet_recovered(entry: Mapping[str, Any]) -> bool:
    """True when a ``tool_loop_aborted`` episode recovered a valid workspace-ratcheted submission
    strictly by ex-ante validity (no conditioning on hidden score or hidden probe outcomes)."""

    if not bool(entry.get("auto_workspace_ratchet")):
        return False
    if entry.get("status") not in SCORED_STATUSES:
        return False
    score_status = entry.get("score_status")
    if score_status is not None and not score_usable(score_status, entry.get("score_rejudged")):
        return False
    return classify_episode_outcome(entry).infra_valid


def _entry_kept_start(entry: Mapping[str, Any]) -> bool:
    """True when a clean finished (or workspace-ratchet recovered) episode scored on its start template."""

    outcome = classify_episode_outcome(entry)
    tla_recovered = outcome.tool_loop_aborted and _tla_ratchet_recovered(entry)
    if entry.get("status") != "finished" and not tla_recovered:
        return False
    if not tla_recovered and (entry.get("exit_code") not in (0, None) or outcome.tool_loop_aborted):
        return False
    score_status = entry.get("score_status")
    if score_status is not None and not score_usable(score_status, entry.get("score_rejudged")):
        return False
    if "scored_start" in entry:
        return bool(entry.get("scored_start"))
    return bool(entry.get("kept_start"))


def _finite_unit_rate(value: Any) -> float | None:
    parsed = finite_float(value)
    if parsed is None:
        return None
    return max(0.0, min(1.0, parsed))


def _extract_probe_dict(raw: Any) -> dict[str, Any] | None:
    """Normalize a probe summary dict from episode, smoke, or candidate metadata."""

    if not isinstance(raw, Mapping):
        direct = _finite_unit_rate(raw)
        if direct is None:
            return None
        return {
            "probe_pass_rate": round(direct, 4),
            "probe_passed": direct >= 1.0 - 1e-9,
            "probe_status": "passed" if direct >= 1.0 - 1e-9 else "failed",
        }
    src: Mapping[str, Any] = raw.get("summary") if isinstance(raw.get("summary"), Mapping) else raw
    raw_st = src.get("probe_status") if src.get("probe_status") is not None else src.get("status")
    status = str(raw_st).strip().lower() if raw_st else None
    rate = _finite_unit_rate(src.get("probe_pass_rate"))
    if rate is None:
        rate = _finite_unit_rate(src.get("pass_rate"))
    if rate is None:
        ev = finite_float(src.get("evaluated"))
        ps = finite_float(src.get("passed_count"))
        if ps is None:
            ps = finite_float(src.get("passed"))
        if ev is not None and ps is not None and ev > 0.0:
            rate = max(0.0, min(1.0, ps / ev))
    p_passed = src.get("probe_passed")
    if p_passed is None and "all_passed" in src:
        p_passed = src.get("all_passed")
    if p_passed is not None:
        p_passed = bool(p_passed)
    ac_total_raw = src.get("active_control_total")
    ac_total = (
        int(ac_total_raw)
        if isinstance(ac_total_raw, (int, float)) and not isinstance(ac_total_raw, bool)
        else None
    )
    ac_rate = _finite_unit_rate(src.get("active_control_pass_rate"))
    if status is None and rate is None and p_passed is None and ac_rate is None and ac_total is None:
        return None
    out: dict[str, Any] = {}
    if rate is not None:
        out["probe_pass_rate"] = round(rate, 4)
    if p_passed is not None:
        out["probe_passed"] = p_passed
    if status is not None:
        out["probe_status"] = status
    elif rate is not None:
        out["probe_status"] = "passed" if (p_passed is True or rate >= 1.0 - 1e-9) else "failed"
    if ac_total is not None:
        out["active_control_total"] = ac_total
    if ac_rate is not None:
        out["active_control_pass_rate"] = round(ac_rate, 4)
    failed_raw = src.get("failed_probes")
    if isinstance(failed_raw, Sequence) and not isinstance(failed_raw, (str, bytes)):
        names = [
            str(item.get("name") if isinstance(item, Mapping) else item)
            for item in failed_raw
            if item
        ]
        if names:
            out["failed_probes"] = names
    return out


def _extract_entry_probe(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    if isinstance(entry.get("probes"), Mapping):
        parsed = _extract_probe_dict(entry["probes"])
        if parsed is not None:
            return parsed
    flat = {
        k: entry[k]
        for k in (
            "probe_pass_rate",
            "probe_passed",
            "probe_status",
            "failed_probes",
            "active_control_pass_rate",
            "active_control_total",
        )
        if k in entry
    }
    return _extract_probe_dict(flat) if flat else None


def _extract_diag_dict(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    direct = finite_float(raw)
    if direct is not None:
        return {"violation_rate": round(max(0.0, direct), 6), "diagnostic_status": "ok"}
    if not isinstance(raw, Mapping):
        return None
    raw_st = raw.get("diagnostic_status")
    if raw_st is None:
        raw_st = raw.get("status")
    status = str(raw_st).strip().lower() if raw_st else None
    rate = finite_float(raw.get("violation_rate"))
    if rate is None:
        rate = finite_float(raw.get("max_violation_rate"))
    if rate is None:
        rate = finite_float(raw.get("diagnostic_violation_rate"))
    if raw.get("error_tasks") and status not in ("error", "missing"):
        status = "error"
    if status is None and rate is None:
        return None
    out: dict[str, Any] = {}
    if rate is not None:
        out["violation_rate"] = round(max(0.0, rate), 6)
    if status is not None:
        out["diagnostic_status"] = status
    elif rate is not None:
        out["diagnostic_status"] = "ok"
    for key in ("stage_origins", "diagnostic_stage_origins"):
        raw_n = raw.get(key)
        if (
            isinstance(raw_n, (int, float))
            and not isinstance(raw_n, bool)
            and math.isfinite(float(raw_n))
            and int(raw_n) >= 0
        ):
            out["stage_origins"] = int(raw_n)
            break
    return out


def _extract_entry_diag(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    if isinstance(entry.get("diagnostics"), Mapping):
        parsed = _extract_diag_dict(entry["diagnostics"])
        if parsed is not None:
            return parsed
    flat = {
        k: entry[k]
        for k in ("diagnostic_violation_rate", "max_diagnostic_violation_rate", "diagnostic_status")
        if k in entry
    }
    return _extract_diag_dict(flat) if flat else None


def _merge_task_probe_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    if not records:
        return None
    rates: list[float] = []
    ac_rates: list[float] = []
    ac_totals: list[int] = []
    failed_names: list[str] = []
    saw_failed = False
    saw_passed = False
    statuses: list[str] = []
    for rec in records:
        st = str(rec.get("probe_status") or "").strip().lower()
        if st:
            statuses.append(st)
        if st in ("error", "missing"):
            return {"probe_status": st, "probe_pass_rate": None, "probe_passed": False}
        if st in ("skipped_inactive", "not_declared"):
            continue
        r = _finite_unit_rate(rec.get("probe_pass_rate"))
        if r is not None:
            rates.append(r)
        ac_r = _finite_unit_rate(rec.get("active_control_pass_rate"))
        if ac_r is not None:
            ac_rates.append(ac_r)
        ac_t = rec.get("active_control_total")
        if isinstance(ac_t, int) and not isinstance(ac_t, bool):
            ac_totals.append(ac_t)
        if rec.get("probe_passed") is False or st == "failed":
            saw_failed = True
        elif rec.get("probe_passed") is True or st in ("passed", "ok"):
            saw_passed = True
        for name in rec.get("failed_probes") or ():
            sname = str(name)
            if sname and sname not in failed_names:
                failed_names.append(sname)
    if not rates and not saw_failed and not saw_passed:
        if any(st == "skipped_inactive" for st in statuses):
            return {"probe_status": "skipped_inactive", "probe_pass_rate": None, "probe_passed": None}
        if any(st == "not_declared" for st in statuses):
            return {"probe_status": "not_declared", "probe_pass_rate": None, "probe_passed": None}
        return None
    mean_r = round(sum(rates) / len(rates), 4) if rates else (0.0 if saw_failed else 1.0)
    all_ok = (not saw_failed) and (mean_r >= 1.0 - 1e-9) and (not failed_names)
    out: dict[str, Any] = {
        "probe_pass_rate": mean_r,
        "probe_passed": all_ok,
        "probe_status": "passed" if all_ok else "failed",
    }
    if failed_names:
        out["failed_probes"] = failed_names
    if ac_totals:
        out["active_control_total"] = max(ac_totals)
    if ac_rates:
        out["active_control_pass_rate"] = round(sum(ac_rates) / len(ac_rates), 4)
    return out


def _merge_task_diag_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    if not records:
        return None
    rates: list[float] = []
    statuses: list[str] = []
    origins_vals: list[int] = []
    for rec in records:
        st = str(rec.get("diagnostic_status") or "").strip().lower()
        if st:
            statuses.append(st)
        raw_orig = rec.get("stage_origins")
        if isinstance(raw_orig, int) and not isinstance(raw_orig, bool) and raw_orig >= 0:
            origins_vals.append(raw_orig)
        if st in ("error", "missing"):
            return {"diagnostic_status": st, "violation_rate": None}
        if st in ("not_declared", "skipped_empty"):
            continue
        r = finite_float(rec.get("violation_rate"))
        if r is not None:
            rates.append(max(0.0, r))
    if not rates:
        if any(st == "skipped_empty" for st in statuses):
            out_empty: dict[str, Any] = {"diagnostic_status": "skipped_empty", "violation_rate": None}
            if origins_vals:
                out_empty["stage_origins"] = max(origins_vals)
            return out_empty
        if any(st == "not_declared" for st in statuses):
            return {"diagnostic_status": "not_declared", "violation_rate": None}
        return None
    return {"violation_rate": round(max(rates), 6), "diagnostic_status": "ok"}


def _extract_candidate_fallback_meta(
    candidate: Mapping[str, Any],
    task_ids: Sequence[str] = (),
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None, dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Extract per-task and aggregate fallback probe & diagnostic metadata from candidate/smoke dicts."""

    task_probes: dict[str, dict[str, Any]] = {}
    task_diags: dict[str, dict[str, Any]] = {}
    agg_probe: dict[str, Any] | None = None
    agg_diag: dict[str, Any] | None = None
    wanted = set(task_ids) if task_ids else None

    raw_tp = candidate.get("task_probes")
    if isinstance(raw_tp, Mapping):
        for tid, val in raw_tp.items():
            if wanted is not None and str(tid) not in wanted:
                continue
            parsed = _extract_probe_dict(val)
            if parsed is not None:
                task_probes[str(tid)] = parsed
    raw_td = candidate.get("task_diagnostics")
    if isinstance(raw_td, Mapping):
        for tid, val in raw_td.items():
            if wanted is not None and str(tid) not in wanted:
                continue
            parsed = _extract_diag_dict(val)
            if parsed is not None:
                task_diags[str(tid)] = parsed

    smoke = candidate.get("smoke")
    if isinstance(smoke, Mapping):
        smoke_tasks = smoke.get("tasks")
        if isinstance(smoke_tasks, Mapping):
            for tid, t_body in smoke_tasks.items():
                if not isinstance(t_body, Mapping):
                    continue
                if wanted is not None and str(tid) not in wanted:
                    continue
                if str(tid) not in task_probes:
                    parsed_p = _extract_entry_probe(t_body)
                    if parsed_p is not None:
                        task_probes[str(tid)] = parsed_p
                if str(tid) not in task_diags:
                    parsed_d = _extract_entry_diag(t_body)
                    if parsed_d is not None:
                        task_diags[str(tid)] = parsed_d
        agg_probe = _extract_probe_dict(smoke.get("probes"))
        agg_diag = _extract_diag_dict(smoke.get("diagnostics"))

    if agg_probe is None:
        agg_probe = _extract_entry_probe(candidate)
    if agg_probe is None and candidate.get("smoke_probe_pass_rate") is not None:
        agg_probe = _extract_probe_dict(candidate.get("smoke_probe_pass_rate"))
    if agg_diag is None:
        agg_diag = _extract_entry_diag(candidate)
    return task_probes, agg_probe, task_diags, agg_diag


def _evaluate_relay_constraints(
    *,
    task_probes: Mapping[str, Mapping[str, Any]],
    agg_probe: Mapping[str, Any] | None,
    task_diags: Mapping[str, Mapping[str, Any]],
    agg_diag: Mapping[str, Any] | None,
    required_probe_pass_rate: float | None,
    max_diagnostic_violation_rate: float | None,
    task_groups: Mapping[str, str] | None,
    min_group_probe_rate: float | None,
    incumbent_probes: Mapping[str, Any] | None = None,
    incumbent_diagnostics: Mapping[str, Any] | None = None,
    incumbent_is_naive_template: bool = False,
) -> dict[str, Any]:
    """Evaluate relay candidate probe & diagnostic feasibility via ``evaluation.gates``."""

    req_probe = _finite_unit_rate(required_probe_pass_rate)
    max_diag = _finite_unit_rate(max_diagnostic_violation_rate)
    req_group = _finite_unit_rate(min_group_probe_rate)
    probe_active = req_probe is not None or req_group is not None

    eff_probes: dict[str, Mapping[str, Any]] = {}
    eff_groups: Mapping[str, str] | None = None
    eff_inc_probes: Mapping[str, Any] | None = None
    if task_probes:
        eff_probes = dict(task_probes)
        eff_groups = task_groups
        if incumbent_probes:
            eff_inc_probes = dict(incumbent_probes)
    elif agg_probe is not None:
        eff_probes = {"__aggregate__": agg_probe}

    eff_diags: dict[str, Mapping[str, Any]] | None = None
    eff_inc_diags: Mapping[str, Any] | None = None
    if task_diags:
        eff_diags = dict(task_diags)
        if incumbent_diagnostics:
            eff_inc_diags = dict(incumbent_diagnostics)
    elif agg_diag is not None:
        eff_diags = {"__aggregate__": agg_diag}

    has_matched_inc_probes = bool(eff_inc_probes) and bool(task_probes) and any(
        tid in eff_inc_probes for tid in task_probes
    )
    strict_probe_bar = req_probe is not None and req_probe >= 1.0 - 1e-9
    use_probe_override = (
        req_probe
        if (not strict_probe_bar and not has_matched_inc_probes)
        else None
    )
    policy_min_probe = (
        None
        if strict_probe_bar
        else (req_probe if req_probe is not None else (req_group if req_group is not None else None))
    )
    policy = GatePolicy(
        require_probes=probe_active,
        min_probe_pass_rate=policy_min_probe,
        min_group_probe_rate=req_group,
        max_diagnostic_violation_rate=max_diag,
    )
    verdict = evaluate_candidate_gates(
        eff_probes if eff_probes else None,
        eff_diags,
        policy,
        task_groups=eff_groups,
        incumbent_probes=eff_inc_probes,
        incumbent_diagnostics=eff_inc_diags,
        required_probe_override=use_probe_override,
        incumbent_is_naive_template=incumbent_is_naive_template,
        mode="relay",
        screen_jitter_tol=0.0,
    )

    if probe_active and not eff_probes:
        # Missing probe evidence while probe constraint is actively enforced fails closed.
        probe_feasible = False
        probe_deficit = round(req_probe if req_probe is not None else (req_group or 0.0), 4)
    else:
        probe_feasible = bool(verdict.probe_passed)
        probe_deficit = float(verdict.probe_deficit)

    diag_feasible = bool(verdict.diag_passed)
    feasible = bool(probe_feasible and diag_feasible)
    return {
        "probe_pass_rate": verdict.probe_pass_rate,
        "active_control_pass_rate": verdict.active_control_pass_rate,
        "min_group_probe_pass_rate": verdict.min_group_probe_pass_rate,
        "probe_feasible": probe_feasible,
        "probe_deficit": round(max(0.0, probe_deficit), 4),
        "diagnostic_violation_rate": verdict.max_diagnostic_violation_rate,
        "diag_feasible": diag_feasible,
        "feasible": feasible,
    }


def rank_stage_candidates(
    candidates: Sequence[Mapping[str, Any]],
    entries: Sequence[Mapping[str, Any]],
    tasks: Sequence[TaskSpec],
    *,
    incumbent_baseline: Mapping[str, float] | None = None,
    incumbent_prior_scores: Mapping[str, Sequence[float]] | None = None,
    incumbent_prior_entries: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    incumbent_template_scores: Mapping[str, float] | None = None,
    min_delta: float | None = DEFAULT_MIN_DELTA,
    task_cap: float | None = DEFAULT_TASK_CAP,
    required_probe_pass_rate: float | None = None,
    max_diagnostic_violation_rate: float | None = None,
    task_groups: Mapping[str, str] | None = None,
    min_group_probe_rate: float | None = None,
    incumbent_probes: Mapping[str, Any] | None = None,
    incumbent_diagnostics: Mapping[str, Any] | None = None,
    incumbent_is_naive_template: bool = False,
    probe_target: float | None = None,
    diag_cap: float | None = None,
) -> list[dict[str, Any]]:
    """Score and rank one relay stage's candidates by symmetric lexicographic (feasibility-first) dominance.

    When ``required_probe_pass_rate`` (alias ``probe_target``), ``max_diagnostic_violation_rate``
    (alias ``diag_cap``), or ``min_group_probe_rate`` is provided, evaluates probe and diagnostic
    feasibility symmetrically for BOTH incumbent and candidates via ``evaluation.gates``:
    1. A protocol-feasible, non-collapsing candidate strictly dominates a protocol-infeasible incumbent
       (matching Outer ``compare_suite()`` identically, without score discounting or episode cherry-picking);
    2. When both incumbent and candidate are feasible (or both infeasible), ranks strictly by raw
       undiscounted scores, guaranteeing pairwise transitivity and exact Relay↔Outer alignment.
    """

    del incumbent_template_scores
    practical_delta = _coalesce_min_delta(min_delta)
    eff_cap = _coalesce_task_cap(task_cap)
    eff_req_probe = _finite_unit_rate(
        required_probe_pass_rate if required_probe_pass_rate is not None else probe_target
    )
    eff_diag_cap = _finite_unit_rate(
        max_diagnostic_violation_rate if max_diagnostic_violation_rate is not None else diag_cap
    )
    eff_group_floor = _finite_unit_rate(min_group_probe_rate)
    probe_constraints_active = eff_req_probe is not None or eff_group_floor is not None
    constraints_active = any(v is not None for v in (eff_req_probe, eff_diag_cap, eff_group_floor))

    task_ids = [task.id for task in tasks]
    eff_task_groups: dict[str, str] = (
        {str(k): str(v).strip() for k, v in task_groups.items() if str(v).strip()}
        if task_groups is not None
        else {
            str(task.id): str(getattr(task, "dataset", "") or "").strip()
            for task in tasks
            if str(getattr(task, "dataset", "") or "").strip()
        }
    )

    inc_scores: dict[str, list[float]] = {}
    inc_seen_ep_ids: dict[str, set[str]] = {}
    inc_ep_probes: dict[str, list[dict[str, Any]]] = {}
    inc_ep_diags: dict[str, list[dict[str, Any]]] = {}
    cand_scores: dict[tuple[str, str], list[float]] = {}
    cand_kept_start: dict[tuple[str, str], list[bool]] = {}
    cand_ep_probes: dict[tuple[str, str], list[dict[str, Any]]] = {}
    cand_ep_diags: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in entries:
        if (entry.get("status") not in SCORED_STATUSES
                or not score_usable(entry.get("score_status"), entry.get("score_rejudged"))
                or not is_finite(entry.get("score"))):
            continue
        task_id = str(entry.get("task") or "")
        if task_id not in task_ids:
            continue
        score = float(entry["score"])
        if entry.get("role") == "incumbent":
            inc_scores.setdefault(task_id, []).append(score)
            ep_id = str(entry.get("episode") or "")
            if ep_id:
                inc_seen_ep_ids.setdefault(task_id, set()).add(ep_id)
            inc_p = _extract_entry_probe(entry)
            if inc_p is not None:
                inc_ep_probes.setdefault(task_id, []).append(inc_p)
            inc_d = _extract_entry_diag(entry)
            if inc_d is not None:
                inc_ep_diags.setdefault(task_id, []).append(inc_d)
        elif entry.get("role") == "candidate" and entry.get("candidate"):
            cname = str(entry["candidate"])
            cand_scores.setdefault((cname, task_id), []).append(score)
            cand_kept_start.setdefault((cname, task_id), []).append(_entry_kept_start(entry))
            ep_p = _extract_entry_probe(entry)
            if ep_p is not None:
                cand_ep_probes.setdefault((cname, task_id), []).append(ep_p)
            ep_d = _extract_entry_diag(entry)
            if ep_d is not None:
                cand_ep_diags.setdefault((cname, task_id), []).append(ep_d)

    if isinstance(incumbent_prior_entries, Mapping):
        for task_id in task_ids:
            prior_eps = incumbent_prior_entries.get(task_id) or ()
            seen_ids = inc_seen_ep_ids.setdefault(task_id, set())
            for entry in prior_eps:
                if not isinstance(entry, Mapping):
                    continue
                if not is_finite(entry.get("score")):
                    continue
                ep_id = str(entry.get("episode") or "")
                if ep_id and ep_id in seen_ids:
                    continue
                if ep_id:
                    seen_ids.add(ep_id)
                inc_p = _extract_entry_probe(entry)
                if inc_p is not None:
                    inc_ep_probes.setdefault(task_id, []).append(inc_p)
                inc_d = _extract_entry_diag(entry)
                if inc_d is not None:
                    inc_ep_diags.setdefault(task_id, []).append(inc_d)

    resolved_inc_probes: dict[str, Any] = {}
    if isinstance(incumbent_probes, Mapping):
        for tid, raw_ip in incumbent_probes.items():
            parsed_ip = _extract_probe_dict(raw_ip)
            if parsed_ip is not None:
                resolved_inc_probes[str(tid)] = parsed_ip
    for task_id in task_ids:
        if task_id not in resolved_inc_probes:
            merged_ip = _merge_task_probe_records(inc_ep_probes.get(task_id, ()))
            if merged_ip is not None:
                resolved_inc_probes[task_id] = merged_ip

    resolved_inc_diags: dict[str, Any] = {}
    if isinstance(incumbent_diagnostics, Mapping):
        for tid, raw_id in incumbent_diagnostics.items():
            parsed_id = _extract_diag_dict(raw_id)
            if parsed_id is not None:
                resolved_inc_diags[str(tid)] = parsed_id
    for task_id in task_ids:
        if task_id not in resolved_inc_diags:
            merged_id = _merge_task_diag_records(inc_ep_diags.get(task_id, ()))
            if merged_id is not None:
                resolved_inc_diags[task_id] = merged_id

    # Symmetric stage-level incumbent protocol feasibility against the exact same GatePolicy bar.
    inc_stage_probes = {tid: resolved_inc_probes[tid] for tid in task_ids if tid in resolved_inc_probes}
    inc_stage_diags = {tid: resolved_inc_diags[tid] for tid in task_ids if tid in resolved_inc_diags}
    strict_probe_bar = eff_req_probe is not None and eff_req_probe >= 1.0 - 1e-9
    stage_proto_policy = GatePolicy(
        require_probes=probe_constraints_active,
        min_probe_pass_rate=(
            None
            if strict_probe_bar
            else (eff_req_probe if eff_req_probe is not None else eff_group_floor)
        ),
        min_group_probe_rate=eff_group_floor,
        max_diagnostic_violation_rate=eff_diag_cap,
    )
    inc_infeasible_tasks: list[str] = []
    if constraints_active and (
        (probe_constraints_active and inc_stage_probes)
        or (eff_diag_cap is not None and inc_stage_diags)
    ):
        inc_proto_policy = GatePolicy(
            require_probes=bool(probe_constraints_active and inc_stage_probes),
            min_probe_pass_rate=stage_proto_policy.min_probe_pass_rate,
            min_group_probe_rate=eff_group_floor,
            max_diagnostic_violation_rate=eff_diag_cap,
        )
        inc_proto_v = evaluate_protocol_feasibility(
            inc_stage_probes if (probe_constraints_active and inc_stage_probes) else None,
            inc_stage_diags if inc_stage_diags else None,
            inc_proto_policy,
            task_groups=eff_task_groups or None,
            mode="relay",
        )
        inc_suite_probe_feasible = bool(inc_proto_v.probe_passed)
        inc_suite_feasible = bool(inc_proto_v.ok)
        inc_suite_probe_rate = inc_proto_v.probe_pass_rate
        if not inc_suite_probe_feasible:
            inc_infeasible_tasks = sorted(inc_proto_v.probe_failures)
    else:
        inc_suite_probe_feasible = True
        inc_suite_feasible = True
        inc_suite_probe_rate = None

    # Raw undiscounted incumbent baseline per task (identical across all candidates for transitivity).
    inc_mean_by_task: dict[str, tuple[float, bool]] = {}
    inc_sd_by_task: dict[str, float] = {}
    for task_id in task_ids:
        contemporary = inc_scores.get(task_id)
        prior_vals = [
            float(v)
            for v in ((incumbent_prior_scores or {}).get(task_id) or ())
            if is_finite(v)
        ]
        if not prior_vals and isinstance(incumbent_prior_entries, Mapping):
            prior_vals = [
                float(e["score"])
                for e in (incumbent_prior_entries.get(task_id) or ())
                if isinstance(e, Mapping) and is_finite(e.get("score"))
            ]
        unified_pool: list[float] = []
        if contemporary:
            unified_pool = [*contemporary, *prior_vals] if prior_vals else list(contemporary)
            inc_val_task = sum(unified_pool) / len(unified_pool)
            from_prior_task = False
        elif incumbent_baseline and is_finite(incumbent_baseline.get(task_id)):
            if prior_vals:
                unified_pool = list(prior_vals)
                inc_val_task = sum(unified_pool) / len(unified_pool)
            else:
                inc_val_task = float(incumbent_baseline[task_id])
            from_prior_task = True
        elif prior_vals:
            unified_pool = list(prior_vals)
            inc_val_task = sum(unified_pool) / len(unified_pool)
            from_prior_task = True
        else:
            inc_val_task = None
            from_prior_task = False
        if inc_val_task is not None:
            inc_mean_by_task[task_id] = (inc_val_task, from_prior_task)
        if len(unified_pool) >= 2:
            sd_mean = sum(unified_pool) / len(unified_pool)
            sd_var = sum((x - sd_mean) ** 2 for x in unified_pool) / (len(unified_pool) - 1)
            inc_sd_by_task[task_id] = math.sqrt(max(0.0, sd_var))

    ranked: list[dict[str, Any]] = []
    for candidate in candidates:
        name = str(candidate["name"])
        task_deltas: list[dict[str, Any]] = []
        raw_means: list[float] = []
        paired_deltas: list[float] = []
        inc_means: list[float] = []
        cand_rep_counts: list[int] = []
        worst_task_id: str | None = None
        worst_task_delta: float | None = None
        fb_task_probes, fb_agg_probe, fb_task_diags, fb_agg_diag = _extract_candidate_fallback_meta(
            candidate, task_ids
        )
        resolved_task_probes: dict[str, dict[str, Any]] = {}
        resolved_task_diags: dict[str, dict[str, Any]] = {}
        for task_id in task_ids:
            ep_p_merged = _merge_task_probe_records(cand_ep_probes.get((name, task_id), ()))
            if ep_p_merged is not None:
                resolved_task_probes[task_id] = ep_p_merged
            elif task_id in fb_task_probes:
                resolved_task_probes[task_id] = dict(fb_task_probes[task_id])
            ep_d_merged = _merge_task_diag_records(cand_ep_diags.get((name, task_id), ()))
            if ep_d_merged is not None:
                resolved_task_diags[task_id] = ep_d_merged
            elif task_id in fb_task_diags:
                resolved_task_diags[task_id] = dict(fb_task_diags[task_id])

        c_meta = _evaluate_relay_constraints(
            task_probes=resolved_task_probes,
            agg_probe=fb_agg_probe,
            task_diags=resolved_task_diags,
            agg_diag=fb_agg_diag,
            required_probe_pass_rate=eff_req_probe,
            max_diagnostic_violation_rate=eff_diag_cap,
            task_groups=eff_task_groups or None,
            min_group_probe_rate=eff_group_floor,
            incumbent_probes=resolved_inc_probes or None,
            incumbent_diagnostics=resolved_inc_diags or None,
            incumbent_is_naive_template=incumbent_is_naive_template,
        )

        # Protocol-floor feasibility check for symmetric feasible-dominates-infeasible rule.
        # An infeasible incumbent must NEVER impose a non-regression ratchet above the symmetric
        # protocol floor to veto a candidate that satisfies evaluate_protocol_feasibility.
        cand_protocol_feasible = bool(c_meta["feasible"])
        if constraints_active and not inc_suite_feasible:
            cand_proto_probes: dict[str, Mapping[str, Any]] | None = (
                dict(resolved_task_probes)
                if resolved_task_probes
                else ({"__aggregate__": fb_agg_probe} if fb_agg_probe is not None else None)
            )
            cand_proto_diags: dict[str, Mapping[str, Any]] | None = (
                dict(resolved_task_diags)
                if resolved_task_diags
                else ({"__aggregate__": fb_agg_diag} if fb_agg_diag is not None else None)
            )
            if probe_constraints_active and not cand_proto_probes:
                cand_protocol_feasible = False
            else:
                cand_proto_v = evaluate_protocol_feasibility(
                    cand_proto_probes,
                    cand_proto_diags,
                    stage_proto_policy,
                    task_groups=(eff_task_groups or None) if resolved_task_probes else None,
                    mode="relay",
                )
                cand_protocol_feasible = bool(cand_proto_v.ok)
                if cand_protocol_feasible and not c_meta["feasible"]:
                    c_meta["probe_feasible"] = True
                    c_meta["diag_feasible"] = True
                    c_meta["feasible"] = True
                    c_meta["probe_deficit"] = 0.0

        for task_id in task_ids:
            values = cand_scores.get((name, task_id))
            if not values:
                continue
            cand_mean = sum(values) / len(values)
            raw_means.append(cand_mean)
            cand_rep_counts.append(len(values))
            inc_ref = inc_mean_by_task.get(task_id)
            task_sd = inc_sd_by_task.get(task_id)
            if inc_ref is not None:
                inc_val, from_prior = inc_ref
                inc_tp_rec = resolved_inc_probes.get(task_id)
                inc_tp_rate = (
                    _finite_unit_rate(inc_tp_rec.get("probe_pass_rate"))
                    if isinstance(inc_tp_rec, Mapping)
                    else None
                )
                delta = cand_mean - inc_val
                paired_deltas.append(delta)
                inc_means.append(inc_val)
                if worst_task_delta is None or delta < worst_task_delta:
                    worst_task_delta = delta
                    worst_task_id = task_id
                ks_flags = cand_kept_start.get((name, task_id)) or ()
                td_item: dict[str, Any] = {
                    "task": task_id,
                    "candidate": round(cand_mean, 6),
                    "incumbent": round(inc_val, 6),
                    "delta": round(delta, 6),
                    "incumbent_from_prior": from_prior,
                    "candidate_replicates": len(values),
                }
                if task_id in inc_infeasible_tasks:
                    td_item["incumbent_probe_infeasible"] = True
                if inc_tp_rate is not None:
                    td_item["incumbent_probe_pass_rate"] = inc_tp_rate
                if task_sd is not None:
                    td_item["incumbent_sd"] = round(task_sd, 6)
                if ks_flags and all(ks_flags):
                    td_item["kept_start"] = True
                if task_id in resolved_task_probes and resolved_task_probes[task_id].get("probe_pass_rate") is not None:
                    td_item["probe_pass_rate"] = resolved_task_probes[task_id]["probe_pass_rate"]
                if task_id in resolved_task_diags and resolved_task_diags[task_id].get("violation_rate") is not None:
                    td_item["diagnostic_violation_rate"] = resolved_task_diags[task_id]["violation_rate"]
                task_deltas.append(td_item)
            else:
                task_deltas.append({
                    "task": task_id,
                    "candidate": round(cand_mean, 6),
                    "incumbent": None,
                    "delta": None,
                    "incumbent_from_prior": False,
                })
        paired = len(paired_deltas)
        better = sum(1 for d in paired_deltas if d > 0.0)
        worse = sum(1 for d in paired_deltas if d < 0.0)
        mean_delta = sum(paired_deltas) / paired if paired else None
        hl_delta = _hodges_lehmann(paired_deltas)
        mean_score = sum(raw_means) / len(raw_means) if raw_means else None
        min_raw_score = min(raw_means) if raw_means else None
        incumbent_mean = sum(inc_means) / len(inc_means) if inc_means else None
        min_task_delta = min(paired_deltas) if paired_deltas else None
        min_delta_task_sd = inc_sd_by_task.get(worst_task_id) if worst_task_id is not None else None
        worst_task_reps = len(cand_scores.get((name, worst_task_id), ())) if worst_task_id is not None else None
        worst_ks_flags = cand_kept_start.get((name, worst_task_id), ()) if worst_task_id is not None else ()
        worst_task_ks = bool(worst_ks_flags and all(worst_ks_flags))
        robust_delta = _robust_stage_delta(
            paired_deltas,
            None,
            task_cap=eff_cap,
            worst_task_sd=min_delta_task_sd,
        )
        win_rate = better / paired if paired else 0.0
        score_beats = _relay_beats_incumbent(
            paired=paired,
            better=better,
            mean_delta=mean_delta,
            hl_delta=hl_delta,
            robust_delta=robust_delta,
            total_tasks=len(task_ids),
            min_delta=min_task_delta,
            practical_delta=practical_delta,
            task_cap=eff_cap,
            worst_task_sd=min_delta_task_sd,
            candidate_replicates=worst_task_reps,
            worst_task_kept_start=worst_task_ks,
        )
        has_min_paired = paired >= (_min_paired_tasks(len(task_ids)) if task_ids else 1)
        feas_dominates = bool(
            constraints_active
            and has_min_paired
            and lexicographic_dominates_infeasible(
                candidate_feasible=cand_protocol_feasible,
                incumbent_feasible=inc_suite_feasible,
                candidate_mean_score=mean_score,
                min_task_delta=min_task_delta,
                min_task_score=min_raw_score,
                task_cap=eff_cap,
                diag_ok=bool(c_meta["diag_feasible"]),
            )
        )
        beats = bool(score_beats or feas_dominates)
        row_out: dict[str, Any] = {
            "name": name,
            "label": str(candidate.get("label") or name),
            "digest": candidate.get("digest"),
            "behavior": candidate.get("behavior"),
            "summary": candidate.get("summary", ""),
            "paired": paired,
            "total_tasks": len(task_ids),
            "better": better,
            "worse": worse,
            "mean_delta": round(mean_delta, 6) if mean_delta is not None else None,
            "hl_delta": round(hl_delta, 6) if hl_delta is not None else None,
            "robust_delta": round(robust_delta, 6) if robust_delta is not None else None,
            "mean_score": round(mean_score, 6) if mean_score is not None else None,
            "incumbent_mean": round(incumbent_mean, 6) if incumbent_mean is not None else None,
            "min_delta": round(min_task_delta, 6) if min_task_delta is not None else None,
            "win_rate": round(win_rate, 4),
            "beats_incumbent": beats,
            **({"feasibility_dominates_incumbent": True} if feas_dominates else {}),
            "probe_pass_rate": c_meta["probe_pass_rate"],
            "probe_feasible": c_meta["probe_feasible"],
            "probe_deficit": c_meta["probe_deficit"],
            "diag_feasible": c_meta["diag_feasible"],
            "feasible": c_meta["feasible"],
            "task_deltas": task_deltas,
        }
        if constraints_active:
            row_out["incumbent_feasible"] = inc_suite_feasible
        if probe_constraints_active:
            row_out["incumbent_probe_feasible"] = inc_suite_probe_feasible
            if inc_suite_probe_rate is not None:
                row_out["incumbent_probe_pass_rate"] = inc_suite_probe_rate
            if inc_infeasible_tasks:
                row_out["incumbent_probe_infeasible_tasks"] = list(inc_infeasible_tasks)
        if c_meta["active_control_pass_rate"] is not None:
            row_out["active_control_pass_rate"] = c_meta["active_control_pass_rate"]
        if c_meta["min_group_probe_pass_rate"] is not None:
            row_out["min_group_probe_pass_rate"] = c_meta["min_group_probe_pass_rate"]
        if c_meta["diagnostic_violation_rate"] is not None:
            row_out["diagnostic_violation_rate"] = c_meta["diagnostic_violation_rate"]
        if resolved_task_probes:
            row_out["task_probes"] = resolved_task_probes
        if resolved_inc_probes:
            row_out["incumbent_task_probes"] = dict(resolved_inc_probes)
        if eff_task_groups:
            row_out["task_groups"] = dict(eff_task_groups)
        if resolved_task_diags:
            row_out["task_diagnostics"] = resolved_task_diags
        if resolved_inc_diags:
            row_out["incumbent_task_diagnostics"] = dict(resolved_inc_diags)
        if min_delta_task_sd is not None:
            row_out["min_delta_task_sd"] = round(min_delta_task_sd, 6)
        if cand_rep_counts:
            row_out["candidate_replicates"] = max(cand_rep_counts)
        ranked.append(row_out)

    def _rank_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        paired = int(row["paired"])
        total = int(row["total_tasks"])
        has_min = paired >= _min_paired_tasks(total) if total > 0 else paired > 0
        full_cov = total > 0 and paired >= total
        if constraints_active:
            is_feas = bool(row.get("feasible", True))
            feas_dom = bool(row.get("feasibility_dominates_incumbent"))
            feas_healthy = is_feas and (feas_dom or _is_feasible_non_tail_vetoed(row, task_cap=eff_cap))
            return (
                paired > 0,
                feas_dom,
                feas_healthy,
                is_feas,
                bool(row["beats_incumbent"]),
                has_min,
                full_cov,
                -float(row.get("probe_deficit") or 0.0),
                row["robust_delta"] if row["robust_delta"] is not None else -math.inf,
                row["mean_delta"] if row["mean_delta"] is not None else -math.inf,
                row["win_rate"],
                row["min_delta"] if row["min_delta"] is not None else -math.inf,
                row["mean_score"] if row["mean_score"] is not None else -math.inf,
            )
        return (
            paired > 0,
            bool(row["beats_incumbent"]),
            has_min,
            full_cov,
            row["robust_delta"] if row["robust_delta"] is not None else -math.inf,
            row["mean_delta"] if row["mean_delta"] is not None else -math.inf,
            row["win_rate"],
            row["min_delta"] if row["min_delta"] is not None else -math.inf,
            row["mean_score"] if row["mean_score"] is not None else -math.inf,
        )

    ranked.sort(key=_rank_key, reverse=True)
    return ranked


def _finite_or_ninf(value: Any) -> float:
    parsed = finite_float(value)
    return parsed if parsed is not None else -math.inf


def _stepping_stone_worst_task_sd(
    row: Mapping[str, Any],
    incumbent_task_sd: Mapping[str, float] | float | None = None,
) -> float | None:
    """Resolve incumbent replicate SD for the worst-delta task on a relay screening row."""

    if isinstance(incumbent_task_sd, (int, float)) and not isinstance(incumbent_task_sd, bool):
        val = finite_float(incumbent_task_sd)
        return val if val is not None and val > 0.0 else None
    worst_tid: str | None = None
    worst_td_sd: float | None = None
    best_td_val: float | None = None
    for td in row.get("task_deltas") or ():
        if not isinstance(td, Mapping):
            continue
        d_val = finite_float(td.get("delta"))
        if d_val is None:
            continue
        if best_td_val is None or d_val < best_td_val:
            best_td_val = d_val
            worst_tid = str(td.get("task") or "") or None
            worst_td_sd = finite_float(td.get("incumbent_sd"))
    if isinstance(incumbent_task_sd, Mapping):
        if worst_tid and worst_tid in incumbent_task_sd:
            mapped = finite_float(incumbent_task_sd.get(worst_tid))
            if mapped is not None and mapped > 0.0:
                return mapped
        if not worst_tid:
            vals = [v for raw in incumbent_task_sd.values() if (v := finite_float(raw)) is not None and v > 0.0]
            if vals:
                vals.sort()
                return vals[len(vals) // 2]
    direct = finite_float(row.get("min_delta_task_sd"))
    if direct is not None and direct > 0.0:
        return direct
    if worst_td_sd is not None and worst_td_sd > 0.0:
        return worst_td_sd
    return None


def _relay_stepping_stone(
    row: Mapping[str, Any],
    *,
    practical_delta: float | None = DEFAULT_MIN_DELTA,
    task_cap: float | None = DEFAULT_TASK_CAP,
    incumbent_task_sd: Mapping[str, float] | float | None = None,
    single_replicate: bool | None = None,
) -> bool:
    """Whether a sub-threshold Stage-1 candidate is still viable as an intermediate stepping stone to Stage 2.

    Used ONLY when zero candidates strictly cleared ``beats_incumbent`` on an intermediate relay stage.
    Strict ``beats_incumbent`` remains unchanged for final-gate promotion in ``select_finalists``, and
    the carried stepping stone is cross-checked on the complementary Stage-2 batch before any final-gate cost.

    On single-replicate (``R=1``) screening where ``better >= 0.75 * paired``, widens tail tolerance modestly
    with incumbent task replicate SD (when available), strictly capped at ``2.5 * task_cap`` so genuine crashes
    are always rejected.
    """

    if not row.get("digest"):
        return False
    paired = int(row.get("paired") or 0)
    total_tasks = int(row.get("total_tasks") or 0)
    better = int(row.get("better") or 0)
    mean_d = finite_float(row.get("mean_delta"))
    hl_d = finite_float(row.get("hl_delta"))
    min_d = finite_float(row.get("min_delta"))
    min_paired = max(2, _min_paired_tasks(total_tasks)) if total_tasks > 0 else 2
    if paired < min_paired or better < paired / 2.0:
        return False
    eff_cap = _coalesce_task_cap(task_cap)
    min_mean = SPLIT_MIN_DELTA_SHARE * _coalesce_min_delta(practical_delta)
    max_loss = STEPPING_STONE_LOSS_CAP_MULT * eff_cap
    raw_reps = row.get("candidate_replicates")
    is_single_rep = (
        bool(single_replicate)
        if single_replicate is not None
        else (int(raw_reps) == 1 if isinstance(raw_reps, int) and not isinstance(raw_reps, bool) else True)
    )
    if is_single_rep and better >= 0.75 * paired:
        worst_sd = _stepping_stone_worst_task_sd(row, incumbent_task_sd)
        if worst_sd is not None and worst_sd > 0.0:
            max_loss = min(
                STEPPING_STONE_SD_MAX_LOSS_CAP_MULT * eff_cap,
                max(max_loss, STEPPING_STONE_SD_MULT * worst_sd),
            )
    if mean_d is None or mean_d < min_mean:
        return False
    if hl_d is None or hl_d <= 0.0:
        return False
    return not (min_d is not None and min_d < -max_loss)


def _fallback_item_feasible(
    item: Mapping[str, Any],
    *,
    required_probe_pass_rate: float | None,
    max_diagnostic_violation_rate: float | None,
    task_groups: Mapping[str, str] | None,
    min_group_probe_rate: float | None,
    incumbent_probes: Mapping[str, Any] | None = None,
    incumbent_is_naive_template: bool = False,
) -> bool:
    if item.get("feasible") is False or item.get("probe_feasible") is False or item.get("diag_feasible") is False:
        return False
    if (
        required_probe_pass_rate is None
        and max_diagnostic_violation_rate is None
        and min_group_probe_rate is None
    ):
        return True
    fb_tp, fb_ap, fb_td, fb_ad = _extract_candidate_fallback_meta(item)
    if not fb_tp and fb_ap is None and not fb_td and fb_ad is None:
        return bool(item.get("feasible", True))
    eff_inc = incumbent_probes
    if eff_inc is None and isinstance(item.get("incumbent_task_probes"), Mapping):
        eff_inc = item["incumbent_task_probes"]
    eff_groups = (
        task_groups
        if task_groups is not None
        else (item.get("task_groups") if isinstance(item.get("task_groups"), Mapping) else None)
    )
    meta = _evaluate_relay_constraints(
        task_probes=fb_tp,
        agg_probe=fb_ap,
        task_diags=fb_td,
        agg_diag=fb_ad,
        required_probe_pass_rate=required_probe_pass_rate,
        max_diagnostic_violation_rate=max_diagnostic_violation_rate,
        task_groups=eff_groups,
        min_group_probe_rate=min_group_probe_rate,
        incumbent_probes=eff_inc,
        incumbent_is_naive_template=incumbent_is_naive_template,
    )
    return bool(meta["feasible"])


def _row_constraint_summary(
    row: Mapping[str, Any],
    *,
    required_probe_pass_rate: float | None,
    max_diagnostic_violation_rate: float | None,
    task_groups: Mapping[str, str] | None,
    min_group_probe_rate: float | None,
    incumbent_probes: Mapping[str, Any] | None = None,
    incumbent_diagnostics: Mapping[str, Any] | None = None,
    incumbent_is_naive_template: bool = False,
) -> dict[str, Any]:
    explicit = any(
        v is not None for v in (required_probe_pass_rate, max_diagnostic_violation_rate, min_group_probe_rate)
    )
    if explicit:
        fb_tp, fb_ap, fb_td, fb_ad = _extract_candidate_fallback_meta(row)
        merged_inc: dict[str, Any] = {}
        if isinstance(row.get("incumbent_task_probes"), Mapping):
            merged_inc.update(row["incumbent_task_probes"])
        if isinstance(incumbent_probes, Mapping):
            for tid, raw_ip in incumbent_probes.items():
                parsed_ip = _extract_probe_dict(raw_ip)
                if parsed_ip is not None:
                    merged_inc[str(tid)] = parsed_ip
        merged_inc_d: dict[str, Any] = {}
        if isinstance(row.get("incumbent_task_diagnostics"), Mapping):
            merged_inc_d.update(row["incumbent_task_diagnostics"])
        if isinstance(incumbent_diagnostics, Mapping):
            for tid, raw_id in incumbent_diagnostics.items():
                parsed_id = _extract_diag_dict(raw_id)
                if parsed_id is not None:
                    merged_inc_d[str(tid)] = parsed_id
        eff_groups = (
            task_groups
            if task_groups is not None
            else (row.get("task_groups") if isinstance(row.get("task_groups"), Mapping) else None)
        )
        return _evaluate_relay_constraints(
            task_probes=fb_tp,
            agg_probe=fb_ap,
            task_diags=fb_td,
            agg_diag=fb_ad,
            required_probe_pass_rate=required_probe_pass_rate,
            max_diagnostic_violation_rate=max_diagnostic_violation_rate,
            task_groups=eff_groups,
            min_group_probe_rate=min_group_probe_rate,
            incumbent_probes=merged_inc or None,
            incumbent_diagnostics=merged_inc_d or None,
            incumbent_is_naive_template=incumbent_is_naive_template,
        )
    p_feas = bool(row.get("probe_feasible", True))
    d_feas = bool(row.get("diag_feasible", True))
    feas = bool(row.get("feasible", p_feas and d_feas))
    return {
        "probe_pass_rate": _finite_unit_rate(row.get("probe_pass_rate")),
        "active_control_pass_rate": _finite_unit_rate(row.get("active_control_pass_rate")),
        "min_group_probe_pass_rate": _finite_unit_rate(row.get("min_group_probe_pass_rate")),
        "probe_feasible": p_feas,
        "probe_deficit": round(max(0.0, finite_float(row.get("probe_deficit")) or 0.0), 4),
        "diagnostic_violation_rate": finite_float(row.get("diagnostic_violation_rate")),
        "diag_feasible": d_feas,
        "feasible": feas,
    }


def _attach_constraint_fields(
    entry: dict[str, Any],
    c_meta: Mapping[str, Any],
    *,
    include_flags: bool,
) -> None:
    if c_meta.get("probe_pass_rate") is not None:
        entry["probe_pass_rate"] = c_meta["probe_pass_rate"]
    if c_meta.get("active_control_pass_rate") is not None:
        entry["active_control_pass_rate"] = c_meta["active_control_pass_rate"]
    if c_meta.get("min_group_probe_pass_rate") is not None:
        entry["min_group_probe_pass_rate"] = c_meta["min_group_probe_pass_rate"]
    if c_meta.get("diagnostic_violation_rate") is not None:
        entry["diagnostic_violation_rate"] = c_meta["diagnostic_violation_rate"]
    if include_flags:
        entry["probe_feasible"] = bool(c_meta.get("probe_feasible", True))
        entry["probe_deficit"] = round(max(0.0, finite_float(c_meta.get("probe_deficit")) or 0.0), 4)
        entry["diag_feasible"] = bool(c_meta.get("diag_feasible", True))
        entry["feasible"] = bool(c_meta.get("feasible", True))


def _is_feasible_non_tail_vetoed(
    row: Mapping[str, Any],
    *,
    task_cap: float | None = DEFAULT_TASK_CAP,
    incumbent_task_sd: Mapping[str, float] | float | None = None,
) -> bool:
    """True when a candidate has sufficient pairing and is neither tail-vetoed nor suite-collapsed.

    Unlike strict ``beats_incumbent``, does NOT require ``mean_delta > 0``: a probe-compliant
    candidate with a small non-collapsed dip (e.g. ``-0.0032``) remains eligible for beam-width
    feasible-slot preservation so probe-infeasible candidates never wipe out all compliant lineages.
    """

    if not row.get("digest"):
        return False
    paired = int(row.get("paired") or 0)
    total_tasks = int(row.get("total_tasks") or 0)
    min_paired = _min_paired_tasks(total_tasks) if total_tasks > 0 else 1
    if paired < min_paired:
        return False
    eff_cap = _coalesce_task_cap(task_cap)
    mean_d = finite_float(row.get("mean_delta"))
    if mean_d is None or mean_d < -eff_cap:
        return False
    min_d = finite_float(row.get("min_delta"))
    if min_d is not None:
        worst_loss = max(0.0, -min_d)
        cat_cap = MAJORITY_CATASTROPHIC_LOSS_CAP_MULT * eff_cap
        if worst_loss > cat_cap:
            return False
        hl_d = finite_float(row.get("hl_delta"))
        better = int(row.get("better") or 0)
        worst_sd = _stepping_stone_worst_task_sd(row, incumbent_task_sd)
        raw_reps = row.get("candidate_replicates")
        cand_reps = int(raw_reps) if isinstance(raw_reps, int) and not isinstance(raw_reps, bool) else None
        is_single_rep = cand_reps == 1 or cand_reps is None
        if is_single_rep and worst_sd is not None and worst_sd > 0.0:
            sd_limit = min(cat_cap, MAJORITY_MAX_LOSS_CAP_MULT * eff_cap + MAJORITY_SD_TAIL_RELAX_MULT * worst_sd)
            if worst_loss <= sd_limit:
                return True
        if _relay_tail_loss_rejected(
            worst_loss=worst_loss,
            hl_delta=hl_d,
            task_cap=eff_cap,
            worst_task_sd=worst_sd,
            candidate_replicates=cand_reps,
            better=better,
            paired=paired,
        ):
            return False
    return True


def _is_positive_feasible_candidate(
    row: Mapping[str, Any],
    *,
    practical_delta: float | None,
    task_cap: float | None,
    incumbent_task_sd: Mapping[str, float] | float | None,
) -> bool:
    if not row.get("digest"):
        return False
    if row.get("beats_incumbent"):
        return True
    if _relay_stepping_stone(
        row,
        practical_delta=practical_delta,
        task_cap=task_cap,
        incumbent_task_sd=incumbent_task_sd,
    ):
        return True
    paired = int(row.get("paired") or 0)
    total_tasks = int(row.get("total_tasks") or 0)
    better = int(row.get("better") or 0)
    mean_d = finite_float(row.get("mean_delta"))
    hl_d = finite_float(row.get("hl_delta"))
    min_paired = _min_paired_tasks(total_tasks) if total_tasks > 0 else 1
    return bool(
        paired >= min_paired
        and better >= paired / 2.0
        and mean_d is not None
        and mean_d > 0.0
        and (hl_d is None or hl_d > 0.0)
    )


def pick_stage_elites(
    ranked: Sequence[Mapping[str, Any]],
    *,
    k: int = 1,
    beam_width: int | None = None,
    fallback_elites: Sequence[Mapping[str, Any]] = (),
    allow_stepping_stone: bool = False,
    min_delta: float | None = DEFAULT_MIN_DELTA,
    task_cap: float | None = DEFAULT_TASK_CAP,
    incumbent_task_sd: Mapping[str, float] | float | None = None,
    required_probe_pass_rate: float | None = None,
    max_diagnostic_violation_rate: float | None = None,
    task_groups: Mapping[str, str] | None = None,
    min_group_probe_rate: float | None = None,
    incumbent_probes: Mapping[str, Any] | None = None,
    incumbent_diagnostics: Mapping[str, Any] | None = None,
    incumbent_is_naive_template: bool = False,
    probe_target: float | None = None,
    diag_cap: float | None = None,
) -> list[dict[str, Any]]:
    """Choose up to ``k`` distinct advancing stage elites (``beats_incumbent``) for the next relay stage.

    Strictly bounded to ``<= max(1, k)`` entries and deduplicated by ``behavior`` (fallback ``digest``).
    When constraint thresholds are active (either explicitly passed or carried on ``ranked`` rows),
    ranks constraint-first (feasible winners strictly ahead of infeasible winners) and, for ``k > 1``
    (or ``beam_width > 1``), reserves at least one probe- & diagnostic-feasible non-tail-vetoed elite
    slot when available (preferring positive candidates, and preserving non-collapsed feasible candidates
    even with slightly negative delta so infeasible candidates never evict all compliant lineages).
    """

    limit = max(1, int(beam_width if beam_width is not None else k))
    eff_cap = _coalesce_task_cap(task_cap)
    eff_req_probe = _finite_unit_rate(
        required_probe_pass_rate if required_probe_pass_rate is not None else probe_target
    )
    eff_diag_cap = _finite_unit_rate(
        max_diagnostic_violation_rate if max_diagnostic_violation_rate is not None else diag_cap
    )
    eff_group_floor = _finite_unit_rate(min_group_probe_rate)
    explicit_constraints = any(v is not None for v in (eff_req_probe, eff_diag_cap, eff_group_floor))

    row_metas = [
        _row_constraint_summary(
            row,
            required_probe_pass_rate=eff_req_probe,
            max_diagnostic_violation_rate=eff_diag_cap,
            task_groups=task_groups,
            min_group_probe_rate=eff_group_floor,
            incumbent_probes=incumbent_probes,
            incumbent_diagnostics=incumbent_diagnostics,
            incumbent_is_naive_template=incumbent_is_naive_template,
        )
        for row in ranked
    ]
    constraints_active = explicit_constraints or any(not meta["feasible"] for meta in row_metas)
    has_constraint_fields = explicit_constraints or any(
        "feasible" in row or "probe_pass_rate" in row for row in ranked
    )

    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    ranked_by_key: dict[str, tuple[Mapping[str, Any], dict[str, Any]]] = {}
    for row, meta in zip(ranked, row_metas, strict=True):
        dig = str(row.get("digest") or "")
        if dig:
            ranked_by_key.setdefault(str(row.get("behavior") or dig), (row, meta))
            ranked_by_key.setdefault(dig, (row, meta))

    def _build_winner_entry(row: Mapping[str, Any], meta: Mapping[str, Any], *, role: str) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "advanced": True,
            "role": role,
            "name": row["name"],
            "label": row.get("label") or row["name"],
            "digest": row["digest"],
            "behavior": row.get("behavior"),
            "mean_delta": row.get("mean_delta"),
            "better": row.get("better", 0),
            "paired": row.get("paired", 0),
            "total_tasks": row.get("total_tasks", 0),
        }
        if role == "stepping_stone":
            entry["stepping_stone"] = True
        if isinstance(row.get("horizon_deltas"), Mapping) and row["horizon_deltas"]:
            entry["horizon_deltas"] = dict(row["horizon_deltas"])
        _attach_constraint_fields(entry, meta, include_flags=has_constraint_fields)
        return entry

    feasible_winners: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
    infeasible_winners: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
    for row, meta in zip(ranked, row_metas, strict=True):
        if not (row.get("beats_incumbent") and row.get("digest")):
            continue
        if constraints_active and not meta["feasible"]:
            infeasible_winners.append((row, meta))
        else:
            feasible_winners.append((row, meta))

    for row, meta in feasible_winners:
        key = str(row.get("behavior") or row["digest"])
        if key in seen:
            continue
        seen.add(key)
        chosen.append(_build_winner_entry(row, meta, role="stage_winner"))
        if len(chosen) >= limit:
            return chosen

    # When beam_width > 1 and constraints are active with zero feasible strict winners AND at least one
    # infeasible winner threatening to evict compliant lineages, reserve 1 slot for a probe- & diagnostic-feasible
    # non-tail-vetoed candidate. Never fire when infeasible_winners is empty (otherwise negative-delta candidates
    # bypass _relay_stepping_stone and get promoted ahead of incumbent).
    has_feasible_chosen = bool(chosen)
    reserve_fallback_slot = False
    if constraints_active and limit > 1 and not has_feasible_chosen and bool(infeasible_winners):
        feasible_pool = [
            (row, meta)
            for row, meta in zip(ranked, row_metas, strict=True)
            if meta["feasible"]
            and row.get("digest")
            and str(row.get("behavior") or row["digest"]) not in seen
            and (
                _is_positive_feasible_candidate(
                    row,
                    practical_delta=min_delta,
                    task_cap=task_cap,
                    incumbent_task_sd=incumbent_task_sd,
                )
                or _is_feasible_non_tail_vetoed(
                    row,
                    task_cap=eff_cap,
                    incumbent_task_sd=incumbent_task_sd,
                )
            )
        ]
        if feasible_pool:
            best_fp, best_fp_meta = max(
                feasible_pool,
                key=lambda pair: (
                    _is_positive_feasible_candidate(
                        pair[0],
                        practical_delta=min_delta,
                        task_cap=task_cap,
                        incumbent_task_sd=incumbent_task_sd,
                    ),
                    _relay_stepping_stone(
                        pair[0],
                        practical_delta=min_delta,
                        task_cap=task_cap,
                        incumbent_task_sd=incumbent_task_sd,
                    ),
                    _finite_or_ninf(pair[0].get("mean_delta")) > 0.0,
                    _finite_or_ninf(pair[0].get("robust_delta")),
                    _finite_or_ninf(pair[0].get("mean_delta")),
                    _finite_or_ninf(pair[0].get("hl_delta")),
                    float(pair[0].get("win_rate") or 0.0),
                ),
            )
            key = str(best_fp.get("behavior") or best_fp["digest"])
            seen.add(key)
            chosen_fp = _build_winner_entry(best_fp, best_fp_meta, role="stepping_stone")
            chosen_fp["feasible_preserved"] = True
            chosen.append(chosen_fp)
            has_feasible_chosen = True
        else:
            # Check if fallback_elites has a feasible non-collapsed elite to protect from eviction.
            for fb in fallback_elites:
                dig = str(fb.get("digest") or "")
                if not dig or str(fb.get("behavior") or dig) in seen:
                    continue
                prior_role = str(fb.get("role") or "")
                if prior_role == "incumbent":
                    continue
                fb_delta = finite_float(fb.get("mean_delta", fb.get("delta")))
                if (
                    (fb_delta is None or fb_delta >= -eff_cap)
                    and _fallback_item_feasible(
                        fb,
                        required_probe_pass_rate=eff_req_probe,
                        max_diagnostic_violation_rate=eff_diag_cap,
                        task_groups=task_groups,
                        min_group_probe_rate=eff_group_floor,
                        incumbent_probes=incumbent_probes,
                        incumbent_is_naive_template=incumbent_is_naive_template,
                    )
                ):
                    reserve_fallback_slot = True
                    break

    infeas_cap = (limit - 1) if (reserve_fallback_slot and limit > 1) else limit
    if constraints_active and limit == 1 and not chosen and allow_stepping_stone:
        feas_pos_stepping = [
            (row, meta)
            for row, meta in zip(ranked, row_metas, strict=True)
            if meta["feasible"]
            and row.get("digest")
            and str(row.get("behavior") or row["digest"]) not in seen
            and (finite_float(row.get("mean_delta")) or 0.0) > 0.0
            and _relay_stepping_stone(
                row,
                practical_delta=min_delta,
                task_cap=task_cap,
                incumbent_task_sd=incumbent_task_sd,
            )
        ]
        if feas_pos_stepping:
            best_fps, best_fps_meta = max(
                feas_pos_stepping,
                key=lambda pair: (
                    _finite_or_ninf(pair[0].get("mean_delta")) > 0.0,
                    _finite_or_ninf(pair[0].get("robust_delta")),
                    _finite_or_ninf(pair[0].get("mean_delta")),
                    _finite_or_ninf(pair[0].get("hl_delta")),
                    float(pair[0].get("win_rate") or 0.0),
                ),
            )
            key = str(best_fps.get("behavior") or best_fps["digest"])
            seen.add(key)
            chosen.append(_build_winner_entry(best_fps, best_fps_meta, role="stepping_stone"))
            return chosen

    ordered_infeasible = (
        sorted(
            infeasible_winners,
            key=lambda pair: (
                bool(pair[1]["diag_feasible"]),
                -float(pair[1]["probe_deficit"]),
                _finite_or_ninf(pair[0].get("robust_delta")),
                _finite_or_ninf(pair[0].get("mean_delta")),
                float(pair[0].get("win_rate") or 0.0),
            ),
            reverse=True,
        )
        if constraints_active
        else infeasible_winners
    )
    for row, meta in ordered_infeasible:
        if len(chosen) >= infeas_cap:
            break
        key = str(row.get("behavior") or row["digest"])
        if key in seen:
            continue
        seen.add(key)
        chosen.append(_build_winner_entry(row, meta, role="stage_winner"))

    if not chosen and allow_stepping_stone:
        stepping = [
            (row, meta)
            for row, meta in zip(ranked, row_metas, strict=True)
            if _relay_stepping_stone(
                row,
                practical_delta=min_delta,
                task_cap=task_cap,
                incumbent_task_sd=incumbent_task_sd,
            )
        ]
        if stepping:
            best_ss, best_ss_meta = max(
                stepping,
                key=lambda pair: (
                    bool(pair[1]["feasible"]) if constraints_active else True,
                    -float(pair[1]["probe_deficit"]) if constraints_active else 0.0,
                    _finite_or_ninf(pair[0].get("mean_delta")) > 0.0,
                    _finite_or_ninf(pair[0].get("robust_delta")),
                    _finite_or_ninf(pair[0].get("mean_delta")),
                    _finite_or_ninf(pair[0].get("hl_delta")),
                    float(pair[0].get("win_rate") or 0.0),
                ),
            )
            key = str(best_ss.get("behavior") or best_ss["digest"])
            seen.add(key)
            chosen.append(_build_winner_entry(best_ss, best_ss_meta, role="stepping_stone"))
    if len(chosen) >= limit:
        return chosen
    top = ranked[0] if (ranked and not chosen) else None
    ordered_fallbacks: Sequence[Mapping[str, Any]] = fallback_elites
    if (chosen or reserve_fallback_slot) and len(fallback_elites) > 1:
        def _fallback_sort_key(indexed: tuple[int, Mapping[str, Any]]) -> tuple[int, int, float, int]:
            idx, item = indexed
            dig = str(item.get("digest") or "")
            key = str(item.get("behavior") or dig)
            prior_role = str(item.get("role") or "")
            is_prior_non_inc = bool(
                item.get("stepping_stone")
                or prior_role in ("elite", "stage_winner", "stepping_stone")
                or (item.get("advanced") and item.get("name"))
            )
            own_pair = (ranked_by_key.get(key) or ranked_by_key.get(dig)) if is_prior_non_inc else None
            own_row = own_pair[0] if own_pair is not None else None
            own_meta = own_pair[1] if own_pair is not None else None
            own_delta = (
                0.0
                if (prior_role == "incumbent" and item.get("mean_delta") is None and item.get("delta") is None)
                else item.get("mean_delta", item.get("delta"))
            )
            eff_delta = finite_float(own_row.get("mean_delta")) if own_row is not None else finite_float(own_delta)
            is_inc = prior_role == "incumbent" or (not is_prior_non_inc and not prior_role)
            if constraints_active:
                is_feas = (
                    bool(own_meta["feasible"])
                    if own_meta is not None
                    else (
                        True
                        if is_inc
                        else _fallback_item_feasible(
                            item,
                            required_probe_pass_rate=eff_req_probe,
                            max_diagnostic_violation_rate=eff_diag_cap,
                            task_groups=task_groups,
                            min_group_probe_rate=eff_group_floor,
                            incumbent_probes=incumbent_probes,
                            incumbent_is_naive_template=incumbent_is_naive_template,
                        )
                    )
                )
            else:
                is_feas = True
            feas_rank = 1 if is_feas else 0
            if not is_inc and eff_delta is not None and eff_delta > 0.0:
                return (feas_rank, 2, eff_delta, -idx)
            if is_inc:
                return (feas_rank, 1, eff_delta if eff_delta is not None else 0.0, -idx)
            return (feas_rank, 0, eff_delta if eff_delta is not None else -math.inf, -idx)

        ordered_fallbacks = [
            item for _, item in sorted(enumerate(fallback_elites), key=_fallback_sort_key, reverse=True)
        ]
    for item in ordered_fallbacks:
        dig = str(item.get("digest") or "")
        if not dig:
            continue
        key = str(item.get("behavior") or dig)
        if key in seen:
            continue
        seen.add(key)
        prior_role = str(item.get("role") or "")
        is_prior_non_inc = bool(
            item.get("stepping_stone")
            or prior_role in ("elite", "stage_winner", "stepping_stone")
            or (item.get("advanced") and item.get("name"))
        )
        own_pair = (ranked_by_key.get(key) or ranked_by_key.get(dig)) if is_prior_non_inc else None
        own_row = own_pair[0] if own_pair is not None else None
        use_top = top is not None and not chosen and not is_prior_non_inc
        own_delta = (
            0.0
            if (prior_role == "incumbent" and item.get("mean_delta") is None and item.get("delta") is None)
            else item.get("mean_delta", item.get("delta"))
        )
        entry: dict[str, Any] = {
            "advanced": False,
            "name": None,
            "label": str(item.get("label") or dig[:12]),
            "digest": dig,
            "behavior": item.get("behavior"),
            "mean_delta": (own_row.get("mean_delta") if own_row is not None else own_delta),
            "better": own_row.get("better", 0) if own_row is not None else item.get("better", 0),
            "paired": own_row.get("paired", 0) if own_row is not None else item.get("paired", 0),
            "total_tasks": own_row.get("total_tasks", 0) if own_row is not None else item.get("total_tasks", 0),
        }
        if use_top and top is not None:
            entry["best_candidate_name"] = top.get("name")
            entry["best_candidate_label"] = top.get("label") or top.get("name")
            entry["best_candidate_delta"] = top.get("mean_delta")
            entry["best_candidate_better"] = top.get("better", 0)
            entry["best_candidate_paired"] = top.get("paired", 0)
            entry["best_candidate_total_tasks"] = top.get("total_tasks", 0)
        if item.get("stepping_stone"):
            entry["stepping_stone"] = True
        if prior_role:
            entry["role"] = prior_role
        elif item.get("stepping_stone"):
            entry["role"] = "stepping_stone"
        elif item.get("advanced") and item.get("name"):
            entry["role"] = "stage_winner"
        if finite_float(item.get("score")) is not None:
            entry["score"] = round(float(item["score"]), 6)
        if finite_float(item.get("parent_gain")) is not None:
            entry["parent_gain"] = round(float(item["parent_gain"]), 6)
        if own_pair is not None:
            _attach_constraint_fields(entry, own_pair[1], include_flags=has_constraint_fields)
        elif has_constraint_fields and "probe_pass_rate" in item:
            entry["probe_pass_rate"] = item["probe_pass_rate"]
        src_h = (
            own_row.get("horizon_deltas")
            if isinstance(own_row, Mapping)
            and isinstance(own_row.get("horizon_deltas"), Mapping)
            and own_row["horizon_deltas"]
            else None
        )
        raw_h = src_h if src_h else item.get("horizon_deltas")
        if isinstance(raw_h, Mapping) and raw_h:
            entry["horizon_deltas"] = dict(raw_h)
        chosen.append(entry)
        if len(chosen) >= limit:
            break
    return chosen


def pick_stage_leader(
    ranked: Sequence[Mapping[str, Any]],
    *,
    fallback_digest: str,
    fallback_label: str,
    allow_stepping_stone: bool = False,
    min_delta: float | None = DEFAULT_MIN_DELTA,
    task_cap: float | None = DEFAULT_TASK_CAP,
    incumbent_task_sd: Mapping[str, float] | float | None = None,
    required_probe_pass_rate: float | None = None,
    max_diagnostic_violation_rate: float | None = None,
    task_groups: Mapping[str, str] | None = None,
    min_group_probe_rate: float | None = None,
    incumbent_probes: Mapping[str, Any] | None = None,
    incumbent_is_naive_template: bool = False,
    probe_target: float | None = None,
    diag_cap: float | None = None,
) -> dict[str, Any]:
    """Choose the next relay stage's starting harness: advance on ``beats_incumbent`` (or stepping stone if allowed)."""

    elites = pick_stage_elites(
        ranked,
        k=1,
        fallback_elites=[{"digest": fallback_digest, "label": fallback_label, "behavior": None}],
        allow_stepping_stone=allow_stepping_stone,
        min_delta=min_delta,
        task_cap=task_cap,
        incumbent_task_sd=incumbent_task_sd,
        required_probe_pass_rate=required_probe_pass_rate,
        max_diagnostic_violation_rate=max_diagnostic_violation_rate,
        task_groups=task_groups,
        min_group_probe_rate=min_group_probe_rate,
        incumbent_probes=incumbent_probes,
        incumbent_is_naive_template=incumbent_is_naive_template,
        probe_target=probe_target,
        diag_cap=diag_cap,
    )
    return elites[0]


def _robust_stage_delta(
    per_task: Sequence[float],
    norm_per_task: Sequence[float] | None = None,
    *,
    task_cap: float | None = DEFAULT_TASK_CAP,
    worst_task_sd: float | None = None,
) -> float | None:
    """Unified outlier-robust stage delta with noise-calibrated deadzone and convex raw-scale tail penalty.

    Shared by both ``rank_stage_candidates`` (``pick_stage_leader``) and ``select_finalists`` so
    stage-leader selection and finalist selection apply identical tail-penalty geometry:
    - Computes Hodges-Lehmann location on ``norm_per_task`` when supplied, else raw ``per_task``.
    - Uses a noise-calibrated deadzone ``min(cap, max(TAIL_TOLERANCE, 0.25 * cap, sd_deadzone))``.
    - Applies ``0.5x`` weight to excess raw worst-task losses up to ``2.0 * task_cap`` so modest dips on
      high-incumbent tasks are not headroom-amplified into false negatives, and escalates to ``2.0x``
      marginal weight above ``2.0 * task_cap`` so severe tail crashes cannot beat undefeated peers.
    """

    values = norm_per_task if norm_per_task else per_task
    if not values:
        return None
    hl_loc = _hodges_lehmann(values)
    if hl_loc is None:
        return None
    raw_vals = per_task if per_task else values
    eff_cap = _coalesce_task_cap(task_cap)
    sd_deadzone = (
        ROBUST_TAIL_DEADZONE_SD_MULT * float(worst_task_sd)
        if (worst_task_sd is not None and is_finite(worst_task_sd) and float(worst_task_sd) > 0.0)
        else 0.0
    )
    tail_deadzone = min(
        eff_cap,
        max(TAIL_TOLERANCE, ROBUST_TAIL_DEADZONE_CAP_SHARE * eff_cap, sd_deadzone),
    )
    severe_thresh = MAJORITY_MAX_LOSS_CAP_MULT * eff_cap
    worst_loss = max(0.0, -min(raw_vals) - tail_deadzone)
    tail_penalty = 0.5 * min(worst_loss, severe_thresh) + 2.0 * max(0.0, worst_loss - severe_thresh)
    return round(hl_loc - tail_penalty, 6)


def _robust_norm_from_deltas(
    per_task: Sequence[float],
    norm_per_task: Sequence[float],
    *,
    task_cap: float | None = DEFAULT_TASK_CAP,
    worst_task_sd: float | None = None,
) -> float | None:
    """Compatibility wrapper delegating to ``_robust_stage_delta``."""

    return _robust_stage_delta(
        per_task,
        norm_per_task,
        task_cap=task_cap,
        worst_task_sd=worst_task_sd,
    )


def is_prose_or_memory_only_candidate(row: Mapping[str, Any]) -> bool:
    """True when a relay candidate/row leaves ``template/`` and ``modules/`` identical to incumbent.

    Detects pure prose / ``memory/lessons.md`` edits via explicit flags, ``template_delta == 0``,
    or inspection of ``changes`` so split-lane ranking NEVER awards ``+0.5 * voi_shift`` to
    pure prose/memory tweaks.
    """

    if not isinstance(row, Mapping):
        return False
    if bool(row.get("prose_only_edit") or row.get("memory_only_edit")):
        return True
    paths: list[str] = []
    raw_changes = row.get("changes")
    if isinstance(raw_changes, Sequence) and not isinstance(raw_changes, (str, bytes)) and raw_changes:
        paths = [
            str(item.get("path") or "").strip()
            for item in raw_changes
            if isinstance(item, Mapping) and str(item.get("path") or "").strip()
        ]
    has_mod_change = bool(row.get("modules_changed")) or any(p.startswith("modules/") for p in paths)
    if bool(row.get("template_unchanged")) and not has_mod_change:
        return True
    tpl_d = finite_float(row.get("template_delta"))
    if tpl_d is not None and abs(tpl_d) <= 1e-12 and not has_mod_change:
        return True
    return bool(paths and not any(p.startswith(("template/", "modules/")) for p in paths))


def shrink_stochastic_lane_delta(
    delta: float | None,
    *,
    task_deltas: Sequence[Any] | None = None,
    incumbent_sds: Sequence[float] | None = None,
    paired: int = 0,
    min_delta: float | None = None,
    min_delta_task_sd: float | None = None,
    replicates: int = 1,
    reference_mean: float | None = None,
) -> tuple[float | None, float]:
    """Empirical-SE uncertainty shrinkage (1-SE LCB / James-Stein) for 1-rep stochastic ``agent_lane`` deltas.

    Prevents single-replicate winner's-curse noise from beating zero-variance deterministic ``fast_track``
    gains while leaving low-variance, consistent multi-task agent gains virtually unpenalized.
    When ``reference_mean`` (or ``task_deltas`` mean) is available, applies the candidate's mean-based
    signal-to-noise shrinkage factor ``max(0, 1 - SE / mean)`` consistently so outlier-trimmed medians
    (Hodges-Lehmann) cannot mask single-task regressions. Returns ``(shrunk_delta, empirical_se)``.
    """

    d_val = finite_float(delta)
    if d_val is None:
        return None, 0.0
    d_vals: list[float] = []
    sd_vals: list[float] = [
        float(sv) for raw_s in (incumbent_sds or ()) if (sv := finite_float(raw_s)) is not None and sv > 0.0
    ]
    if task_deltas:
        for item in task_deltas:
            if isinstance(item, Mapping):
                dv = finite_float(item.get("delta"))
                if dv is not None:
                    d_vals.append(dv)
                sv = finite_float(item.get("incumbent_sd"))
                if sv is not None and sv > 0.0:
                    sd_vals.append(sv)
            else:
                dv = finite_float(item)
                if dv is not None:
                    d_vals.append(dv)
    sample_se = 0.0
    sample_mean: float | None = None
    if len(d_vals) >= 2:
        sample_mean = sum(d_vals) / len(d_vals)
        var_d = sum((x - sample_mean) ** 2 for x in d_vals) / (len(d_vals) - 1)
        sample_se = math.sqrt(max(0.0, var_d) / len(d_vals))
    elif len(d_vals) == 1:
        sample_mean = d_vals[0]
    inc_se = 0.0
    eff_n = len(d_vals) if d_vals else max(0, int(paired or 0))
    if sd_vals and eff_n >= 1:
        inc_se = math.sqrt(sum(s * s for s in sd_vals)) / float(max(eff_n, len(sd_vals)))
    se = max(sample_se, inc_se)
    if se <= 0.0:
        min_sd = finite_float(min_delta_task_sd)
        if min_sd is not None and min_sd > 0.0 and eff_n >= 1:
            se = min_sd / math.sqrt(float(eff_n))
        else:
            min_d = finite_float(min_delta)
            if min_d is not None and min_d < d_val and eff_n >= 2:
                se = (d_val - min_d) / max(2.0, math.sqrt(float(eff_n)) * 1.5)
    if d_val <= 0.0 or int(replicates or 1) > 1 or se <= 0.0:
        return round(d_val, 6), round(se, 6)
    ref_m = finite_float(reference_mean)
    if ref_m is None:
        ref_m = sample_mean if sample_mean is not None else d_val
    if ref_m <= 0.0:
        return 0.0, round(se, 6)
    # Consistent 1-SE LCB / James-Stein shrinkage factor grounded in observed mean SNR (ref_m / se):
    # - SNR <= 1 (se >= ref_m): shrinks cleanly to 0.0;
    # - Noisy 1-rep split (e.g. mean=+0.0104, se=0.0067 -> factor=0.35): prevents beating clean FT gain;
    # - Low-variance consistent win (e.g. mean=+0.030, se=0.0009 -> factor=0.97): retains ~97% of gain.
    lcb_factor = max(0.0, 1.0 - (se / ref_m))
    js_factor = max(0.0, 1.0 - (se * se) / (ref_m * ref_m))
    factor = min(lcb_factor, js_factor)
    return round(d_val * factor, 6), round(se, 6)


class RelayFinalistSelection(list[dict[str, Any]]):
    """List-compatible relay finalist selection carrying structured cross-check metadata.

    Behaves identically to ``list[dict[str, Any]]`` for all existing callers (indexing, iteration,
    equality with plain lists, JSON serialization), while exposing:
    - ``crosscheck_candidates``: tuple of selected unverified earlier-stage finalists whose
      ``stages_tested`` omits ``final_stage`` and should be cross-checked deterministically on
      ``final_stage`` before expensive Outer promotion;
    - ``protected_fast_track_finalists``: tuple of feasible, zero-regression ``fast_track`` relay
      winners that were outside ``limit`` (e.g. ``limit=1`` behind an ``agent`` finalist) and should
      still be allowed to complete their cheap deterministic gate without burning agent episodes;
    - ``stage_offsets``: calibrated cross-stage anchor shifts ``{stage: offset}``;
    - ``final_stage``: integer index of the final completed relay stage.
    """

    def __init__(
        self,
        items: Sequence[dict[str, Any]] = (),
        *,
        crosscheck_candidates: Sequence[dict[str, Any]] = (),
        protected_fast_track_finalists: Sequence[dict[str, Any]] = (),
        stage_offsets: Mapping[int, float] | None = None,
        final_stage: int = 0,
    ) -> None:
        super().__init__(items)
        self.crosscheck_candidates: tuple[dict[str, Any], ...] = tuple(crosscheck_candidates)
        self.protected_fast_track_finalists: tuple[dict[str, Any], ...] = tuple(
            protected_fast_track_finalists
        )
        self.stage_offsets: dict[int, float] = {
            int(k): round(float(v), 6) for k, v in (stage_offsets or {}).items()
        }
        self.final_stage: int = int(final_stage)


def select_finalists(
    stage_records: Sequence[Mapping[str, Any]],
    *,
    limit: int,
    min_delta: float | None = DEFAULT_MIN_DELTA,
    task_cap: float | None = DEFAULT_TASK_CAP,
    required_probe_pass_rate: float | None = None,
    max_diagnostic_violation_rate: float | None = None,
    task_groups: Mapping[str, str] | None = None,
    min_group_probe_rate: float | None = None,
    incumbent_probes: Mapping[str, Any] | None = None,
    incumbent_template_probes: Mapping[str, Any] | None = None,
    incumbent_diagnostics: Mapping[str, Any] | None = None,
    incumbent_is_naive_template: bool = False,
    incumbent_voi_offset: float | None = None,
    probe_target: float | None = None,
    diag_cap: float | None = None,
    include_protected_fast_track: bool = False,
) -> RelayFinalistSelection:
    """Select up to ``limit`` best distinct candidates across all completed relay stages for the final gate.

    When the same candidate (matched by behavior/digest, e.g. a stage-1 leader cross-checked on stage-2's
    complementary tasks) was evaluated in multiple stages, its per-task paired deltas are merged across stages
    so cross-batch generalization directly governs finalist selection. To eliminate cross-subset baseline-difficulty
    bias without penalizing final-stage runners-up that beat the carried leader head-to-head, cross-stage carried
    leaders serve as calibration anchors aligning every stage's outlier-robust headroom-normalized gain onto the
    final stage's common difficulty scale.

    When ``required_probe_pass_rate`` (alias ``probe_target``), ``max_diagnostic_violation_rate``
    (alias ``diag_cap``), or ``min_group_probe_rate`` is active (or carried from constraint-aware stage
    rankings), ranks constraint-first so probe- & diagnostic-feasible candidates strictly outrank infeasible
    ones and infeasible candidates never evict feasible positive finalists.

    A candidate whose merged screening gain is zero or less never goes on: a finalist costs every training task
    ``repeats`` episodes, and one no better than the incumbent on its own screening tasks is not expected to pass
    on all of them. Until 0.6.0 only a run with ``early_prune`` dropped them, and only when every candidate was
    worse by more than ``min_delta``. A candidate the screening could not measure (no paired task) still goes:
    the gate is its first measurement.
    """

    if limit <= 0:
        return RelayFinalistSelection()
    eff_min = _coalesce_min_delta(min_delta)
    eff_cap = _coalesce_task_cap(task_cap)
    eff_req_probe = _finite_unit_rate(
        required_probe_pass_rate if required_probe_pass_rate is not None else probe_target
    )
    eff_diag_cap = _finite_unit_rate(
        max_diagnostic_violation_rate if max_diagnostic_violation_rate is not None else diag_cap
    )
    eff_group_floor = _finite_unit_rate(min_group_probe_rate)
    explicit_constraints = any(v is not None for v in (eff_req_probe, eff_diag_cap, eff_group_floor))
    neg_offset_cap = -SINGLE_ANCHOR_NEG_OFFSET_CAP_MULT * eff_cap
    merged: dict[str, dict[str, Any]] = {}
    inc_ep_probes_all: dict[str, list[dict[str, Any]]] = {}
    inc_ep_probes_ft: dict[str, list[dict[str, Any]]] = {}
    inc_ep_probes_agent: dict[str, list[dict[str, Any]]] = {}
    row_inc_probes_all: dict[str, Any] = {}
    row_inc_probes_ft: dict[str, Any] = {}
    row_inc_probes_agent: dict[str, Any] = {}
    row_task_groups_all: dict[str, str] = {}
    inc_ep_diags_all: dict[str, list[dict[str, Any]]] = {}
    inc_ep_diags_ft: dict[str, list[dict[str, Any]]] = {}
    inc_ep_diags_agent: dict[str, list[dict[str, Any]]] = {}
    row_inc_diags_all: dict[str, dict[str, Any]] = {}
    row_inc_diags_ft: dict[str, dict[str, Any]] = {}
    row_inc_diags_agent: dict[str, dict[str, Any]] = {}
    parsed_inc_probes: dict[str, Any] = {}
    if isinstance(incumbent_probes, Mapping):
        for inc_tid, raw_ip in incumbent_probes.items():
            parsed_ip = _extract_probe_dict(raw_ip)
            if parsed_ip is not None:
                parsed_inc_probes[str(inc_tid)] = parsed_ip
    parsed_inc_tpl_probes: dict[str, Any] = {}
    if isinstance(incumbent_template_probes, Mapping):
        for inc_tid, raw_ip in incumbent_template_probes.items():
            parsed_ip = _extract_probe_dict(raw_ip)
            if parsed_ip is not None:
                parsed_inc_tpl_probes[str(inc_tid)] = parsed_ip
    parsed_inc_diags: dict[str, Any] = {}
    if isinstance(incumbent_diagnostics, Mapping):
        for inc_tid, raw_id in incumbent_diagnostics.items():
            parsed_id = _extract_diag_dict(raw_id)
            if parsed_id is not None:
                parsed_inc_diags[str(inc_tid)] = parsed_id
    final_stage = max((int(sr.get("stage") or 0) for sr in stage_records), default=0)
    final_stage_deltas: dict[str, tuple[bool, float]] = {}  # key -> (beats_incumbent, stage_signal)
    final_carried_keys: set[str] = set()
    stage_scores: dict[str, dict[int, float]] = {}  # key -> {stage_num -> stage_robust_norm_delta}
    stage_loc_scores: dict[str, dict[int, float]] = {}  # key -> {stage_num -> pure HL norm location (no tail crash)}
    stage_task_deltas: dict[tuple[str, int], dict[str, list[float]]] = {}
    stage_task_norm_deltas: dict[tuple[str, int], dict[str, list[float]]] = {}
    stage_task_inc_sd: dict[tuple[str, int], dict[str, list[float]]] = {}
    stage_task_reps: dict[tuple[str, int], dict[str, list[int]]] = {}
    stage_task_kept_start: dict[tuple[str, int], dict[str, list[bool]]] = {}
    stage_fallback_signals: dict[tuple[str, int], list[float]] = {}
    stage_fallback_paired: dict[tuple[str, int], int] = {}
    stage_fallback_means: dict[tuple[str, int], list[float]] = {}
    stage_fallback_hls: dict[tuple[str, int], list[float]] = {}
    stage_total_tasks: dict[tuple[str, int], int] = {}
    stage_task_sets: dict[int, set[str]] = {}
    stage_inferred_tasks: dict[int, set[str]] = {}
    stage_beats: dict[tuple[str, int], bool] = {}
    final_stage_outcomes: dict[str, tuple[int, bool, float | None]] = {}
    final_stage_raw_stats: dict[str, tuple[float | None, float | None]] = {}
    final_stage_feasible: dict[str, bool] = {}
    stage_carried_keys: set[tuple[int, str]] = set()
    parent_by_digest: dict[str, str] = {}
    timeout_digests: set[str] = set()
    ft_inc_scores_by_task: dict[str, list[float]] = {}
    agent_inc_scores_by_task: dict[str, list[float]] = {}
    stage_explicit_voi_offsets: list[float] = []
    saw_ranking_infeasible = False
    for stage_rec in stage_records:
        stage_num = int(stage_rec.get("stage") or 0)
        stage_is_ft = bool(stage_rec.get("fast_track"))
        raw_stage_voi = finite_float(stage_rec.get("incumbent_voi_offset"))
        if raw_stage_voi is not None and raw_stage_voi >= 0.0:
            stage_explicit_voi_offsets.append(float(raw_stage_voi))
        rec_tasks = [str(t) for t in (stage_rec.get("tasks") or ()) if t]
        if rec_tasks:
            stage_task_sets.setdefault(stage_num, set()).update(rec_tasks)
        by_name = {str(item["name"]): item for item in stage_rec.get("candidates") or [] if item.get("digest")}
        for item in by_name.values():
            dig = str(item.get("digest") or "")
            base_dig = str((item.get("base") or {}).get("digest") or "")
            if dig and base_dig and base_dig != dig:
                parent_by_digest.setdefault(dig, base_dig)
        stage_ep_kept_start: dict[tuple[str, str], list[bool]] = {}
        stage_ep_probes: dict[tuple[str, str], list[dict[str, Any]]] = {}
        stage_ep_diags: dict[tuple[str, str], list[dict[str, Any]]] = {}
        stage_ep_lanes: dict[tuple[str, str], set[str]] = {}
        stage_cand_lanes: dict[str, set[str]] = {}
        for ep in stage_rec.get("episodes") or ():
            if not isinstance(ep, Mapping):
                continue
            if ep.get("role") == "incumbent":
                ep_tid = str(ep.get("task") or "")
                if ep_tid:
                    ep_is_ft = bool(ep.get("fast_track") or ep.get("scored_start") or stage_is_ft)
                    ep_inc_sc = finite_float(ep.get("score"))
                    if (
                        ep_inc_sc is not None
                        and ep.get("status") in SCORED_STATUSES
                        and score_usable(ep.get("score_status"), ep.get("score_rejudged"))
                    ):
                        if ep_is_ft:
                            ft_inc_scores_by_task.setdefault(ep_tid, []).append(ep_inc_sc)
                        else:
                            agent_inc_scores_by_task.setdefault(ep_tid, []).append(ep_inc_sc)
                    inc_p = _extract_entry_probe(ep)
                    if inc_p is not None:
                        inc_ep_probes_all.setdefault(ep_tid, []).append(inc_p)
                        if ep_is_ft:
                            inc_ep_probes_ft.setdefault(ep_tid, []).append(inc_p)
                        else:
                            inc_ep_probes_agent.setdefault(ep_tid, []).append(inc_p)
                    inc_d = _extract_entry_diag(ep)
                    if inc_d is not None:
                        inc_ep_diags_all.setdefault(ep_tid, []).append(inc_d)
                        if ep_is_ft:
                            inc_ep_diags_ft.setdefault(ep_tid, []).append(inc_d)
                        else:
                            inc_ep_diags_agent.setdefault(ep_tid, []).append(inc_d)
                continue
            if ep.get("role") != "candidate":
                continue
            ep_cand_name = str(ep.get("candidate") or "")
            ep_cand = by_name.get(ep_cand_name)
            ep_dig = str(ep.get("harness") or "")
            if not ep_dig and ep_cand is not None:
                ep_dig = str(ep_cand.get("digest") or "")
            if str(ep.get("score_status") or "") in _JUDGE_TIMEOUT_STATUSES and ep_dig:
                timeout_digests.add(ep_dig)
            ep_tid = str(ep.get("task") or "")
            if ep_tid and ep_cand is not None:
                ep_key = str(ep_cand.get("behavior") or ep_cand["digest"])
                ep_lane = (
                    "fast_track"
                    if bool(ep.get("fast_track") or ep.get("scored_start") or stage_is_ft)
                    else "agent"
                )
                stage_ep_lanes.setdefault((ep_key, ep_tid), set()).add(ep_lane)
                stage_cand_lanes.setdefault(ep_key, set()).add(ep_lane)
                stage_ep_kept_start.setdefault((ep_key, ep_tid), []).append(_entry_kept_start(ep))
                ep_p = _extract_entry_probe(ep)
                if ep_p is not None:
                    stage_ep_probes.setdefault((ep_key, ep_tid), []).append(ep_p)
                ep_d = _extract_entry_diag(ep)
                if ep_d is not None:
                    stage_ep_diags.setdefault((ep_key, ep_tid), []).append(ep_d)
        for row in stage_rec.get("ranking") or []:
            cand = by_name.get(str(row.get("name") or ""))
            cand_key_peek = str(cand.get("behavior") or cand["digest"]) if (cand and cand.get("digest")) else ""
            raw_eval_lane = str(row.get("eval_lane") or "").strip().lower()
            if raw_eval_lane in ("fast_track", "agent"):
                row_lane = raw_eval_lane
            elif cand_key_peek and stage_cand_lanes.get(cand_key_peek):
                lanes_seen_ep = stage_cand_lanes[cand_key_peek]
                row_lane = "fast_track" if lanes_seen_ep == {"fast_track"} else "agent"
            elif stage_is_ft or (cand and (cand.get("template_only") or cand.get("trivial_doc_edit"))):
                row_lane = "fast_track"
            else:
                row_lane = ""
            row_parsed_inc_p: dict[str, Any] = {}
            if isinstance(row.get("incumbent_task_probes"), Mapping):
                for inc_tid, inc_val in row["incumbent_task_probes"].items():
                    parsed_ip = _extract_probe_dict(inc_val)
                    if parsed_ip is not None:
                        s_tid = str(inc_tid)
                        row_parsed_inc_p[s_tid] = parsed_ip
                        row_inc_probes_all.setdefault(s_tid, parsed_ip)
                        if row_lane == "fast_track":
                            row_inc_probes_ft.setdefault(s_tid, parsed_ip)
                        elif row_lane == "agent":
                            row_inc_probes_agent.setdefault(s_tid, parsed_ip)
            row_parsed_inc_d: dict[str, Any] = {}
            if isinstance(row.get("incumbent_task_diagnostics"), Mapping):
                for inc_tid, inc_dval in row["incumbent_task_diagnostics"].items():
                    parsed_id = _extract_diag_dict(inc_dval)
                    if parsed_id is not None:
                        s_tid = str(inc_tid)
                        row_parsed_inc_d[s_tid] = parsed_id
                        row_inc_diags_all.setdefault(s_tid, parsed_id)
                        if row_lane == "fast_track":
                            row_inc_diags_ft.setdefault(s_tid, parsed_id)
                        elif row_lane == "agent":
                            row_inc_diags_agent.setdefault(s_tid, parsed_id)
            if isinstance(row.get("task_groups"), Mapping):
                for g_tid, g_val in row["task_groups"].items():
                    g_str = str(g_val or "").strip()
                    if g_tid and g_str:
                        row_task_groups_all.setdefault(str(g_tid), g_str)
            if not cand or not cand.get("digest"):
                continue
            key = cand_key_peek
            if row.get("feasible") is False:
                saw_ranking_infeasible = True
            if cand.get("carried_leader"):
                stage_carried_keys.add((stage_num, key))
            bucket = merged.get(key)
            if bucket is None:
                bucket = {
                    "cand": dict(cand),
                    "stage": stage_num,
                    "label": str(row.get("label") or cand.get("label") or cand["name"]),
                    "name": str(cand["name"]),
                    "task_deltas": {},  # task_id -> list[float]
                    "task_norm_deltas": {},  # task_id -> list[float]
                    "task_inc_sd": {},  # task_id -> list[float]
                    "task_reps": {},  # task_id -> list[int]
                    "task_kept_start": {},  # task_id -> list[bool]
                    "hidden_task_probes": {},  # task_id -> list[dict] (real hidden-stage probes only)
                    "fallback_task_probes": {},  # task_id -> list[dict] (stage-scoped fallback only)
                    "hidden_task_diags": {},  # task_id -> list[dict] (real hidden-stage diags only)
                    "fallback_task_diags": {},  # task_id -> list[dict] (stage-scoped fallback only)
                    "hidden_agg_probes": [],  # list[dict] (real stage ranking aggregate probes)
                    "fallback_agg_probes": [],  # list[dict] (candidate/smoke fallback aggregate probes)
                    "hidden_agg_diags": [],  # list[dict]
                    "fallback_agg_diags": [],  # list[dict]
                    "row_constraints": [],  # list[dict]
                    "eval_lanes": set(),  # {"fast_track", "agent"}
                    "task_lanes": {},  # task_id -> set[str]
                    "ft_row_inc_probes": {},  # task_id -> dict
                    "agent_row_inc_probes": {},  # task_id -> dict
                    "ft_row_inc_diags": {},  # task_id -> dict
                    "agent_row_inc_diags": {},  # task_id -> dict
                    "raw_scores": {},  # task_id -> list[float]
                    "stages_seen": [],
                    "fallback_row": row,
                }
                merged[key] = bucket
            else:
                if stage_num > bucket["stage"] and not cand.get("carried_leader"):
                    bucket["cand"] = dict(cand)
                    bucket["stage"] = stage_num
                    bucket["label"] = str(row.get("label") or cand.get("label") or cand["name"])
                    bucket["name"] = str(cand["name"])
            if stage_num not in bucket["stages_seen"]:
                bucket["stages_seen"].append(stage_num)
            has_row_constraint_flags = (
                "feasible" in row or "probe_feasible" in row or "diag_feasible" in row
            )
            if has_row_constraint_flags:
                rc_probe_feas = bool(row.get("probe_feasible", True))
                rc_diag_feas = bool(row.get("diag_feasible", True))
                rc_feas = bool(row.get("feasible", rc_probe_feas and rc_diag_feas))
                bucket["row_constraints"].append({
                    "stage": stage_num,
                    "probe_feasible": rc_probe_feas,
                    "diag_feasible": rc_diag_feas,
                    "feasible": rc_feas,
                    "probe_deficit": finite_float(row.get("probe_deficit")) or 0.0,
                    "probe_pass_rate": _finite_unit_rate(row.get("probe_pass_rate")),
                })
                if stage_num == final_stage:
                    final_stage_feasible[key] = final_stage_feasible.get(key, True) and rc_feas
            # Strictly separate real hidden-episode / stage-ranking probes from local calibration_uq smoke
            # metadata: NEVER backfill untested tasks with local smoke.tasks, and NEVER average local smoke
            # probes with hidden-episode probes (hidden probes strictly supersede fallback metadata).
            row_tp, row_ap, row_td, row_ad = _extract_candidate_fallback_meta(row)
            stage_tids = set(rec_tasks) | set(row_tp) | set(row_td) | {
                tid for (ek, tid) in stage_ep_probes if ek == key
            } | {
                tid for (ek, tid) in stage_ep_diags if ek == key
            } | {
                str(td.get("task") or "") for td in (row.get("task_deltas") or ()) if td.get("task")
            }
            cand_tp, cand_ap, cand_td, cand_ad = (
                _extract_candidate_fallback_meta(cand, sorted(stage_tids))
                if stage_tids
                else ({}, _extract_candidate_fallback_meta(cand)[1], {}, _extract_candidate_fallback_meta(cand)[3])
            )
            st_row_tp: dict[str, dict[str, Any]] = {}
            st_row_td: dict[str, dict[str, Any]] = {}
            for tid in stage_tids:
                ep_ps = stage_ep_probes.get((key, tid))
                if ep_ps:
                    bucket["hidden_task_probes"].setdefault(tid, []).extend(ep_ps)
                    if (mp := _merge_task_probe_records(ep_ps)) is not None:
                        st_row_tp[tid] = mp
                elif tid in row_tp:
                    bucket["hidden_task_probes"].setdefault(tid, []).append(row_tp[tid])
                    st_row_tp[tid] = dict(row_tp[tid])
                elif tid in cand_tp:
                    bucket["fallback_task_probes"].setdefault(tid, []).append(cand_tp[tid])
                    st_row_tp[tid] = dict(cand_tp[tid])
                ep_ds = stage_ep_diags.get((key, tid))
                if ep_ds:
                    bucket["hidden_task_diags"].setdefault(tid, []).extend(ep_ds)
                    if (md := _merge_task_diag_records(ep_ds)) is not None:
                        st_row_td[tid] = md
                elif tid in row_td:
                    bucket["hidden_task_diags"].setdefault(tid, []).append(row_td[tid])
                    st_row_td[tid] = dict(row_td[tid])
                elif tid in cand_td:
                    bucket["fallback_task_diags"].setdefault(tid, []).append(cand_td[tid])
                    st_row_td[tid] = dict(cand_td[tid])
            if row_ap is not None:
                bucket["hidden_agg_probes"].append(row_ap)
            if cand_ap is not None:
                bucket["fallback_agg_probes"].append(cand_ap)
            if row_ad is not None:
                bucket["hidden_agg_diags"].append(row_ad)
            if cand_ad is not None:
                bucket["fallback_agg_diags"].append(cand_ad)
            if row_lane:
                bucket["eval_lanes"].add(row_lane)
            for tid in stage_tids:
                ep_ls = stage_ep_lanes.get((key, tid))
                if ep_ls:
                    bucket["task_lanes"].setdefault(tid, set()).update(ep_ls)
                elif row_lane:
                    bucket["task_lanes"].setdefault(tid, set()).add(row_lane)
            if row_parsed_inc_p:
                if row_lane == "fast_track":
                    bucket["ft_row_inc_probes"].update(row_parsed_inc_p)
                else:
                    bucket["agent_row_inc_probes"].update(row_parsed_inc_p)
            if row_parsed_inc_d:
                if row_lane == "fast_track":
                    bucket["ft_row_inc_diags"].update(row_parsed_inc_d)
                else:
                    bucket["agent_row_inc_diags"].update(row_parsed_inc_d)
            if not has_row_constraint_flags and explicit_constraints:
                st_ap = row_ap if row_ap is not None else cand_ap
                st_ad = row_ad if row_ad is not None else cand_ad
                if st_row_tp or st_ap is not None or st_row_td or st_ad is not None:
                    row_is_ft = row_lane == "fast_track"
                    st_inc_p: dict[str, Any] = {}
                    for tid in stage_tids:
                        if row_is_ft:
                            if tid in parsed_inc_tpl_probes:
                                st_inc_p[tid] = parsed_inc_tpl_probes[tid]
                            elif tid in row_parsed_inc_p:
                                st_inc_p[tid] = row_parsed_inc_p[tid]
                            elif tid in inc_ep_probes_ft:
                                if (pip := _merge_task_probe_records(inc_ep_probes_ft[tid])) is not None:
                                    st_inc_p[tid] = pip
                            elif tid in row_inc_probes_ft:
                                st_inc_p[tid] = row_inc_probes_ft[tid]
                            elif tid in parsed_inc_probes:
                                st_inc_p[tid] = parsed_inc_probes[tid]
                            elif tid in inc_ep_probes_agent:
                                if (pip := _merge_task_probe_records(inc_ep_probes_agent[tid])) is not None:
                                    st_inc_p[tid] = pip
                            elif tid in row_inc_probes_all:
                                st_inc_p[tid] = row_inc_probes_all[tid]
                        else:
                            if tid in parsed_inc_probes:
                                st_inc_p[tid] = parsed_inc_probes[tid]
                            elif tid in row_parsed_inc_p:
                                st_inc_p[tid] = row_parsed_inc_p[tid]
                            elif tid in inc_ep_probes_agent:
                                if (pip := _merge_task_probe_records(inc_ep_probes_agent[tid])) is not None:
                                    st_inc_p[tid] = pip
                            elif tid in row_inc_probes_agent:
                                st_inc_p[tid] = row_inc_probes_agent[tid]
                            elif tid in inc_ep_probes_ft:
                                if (pip := _merge_task_probe_records(inc_ep_probes_ft[tid])) is not None:
                                    st_inc_p[tid] = pip
                            elif tid in row_inc_probes_all:
                                st_inc_p[tid] = row_inc_probes_all[tid]
                    st_inc_d: dict[str, Any] = {}
                    for tid in stage_tids:
                        if row_is_ft:
                            if tid in row_parsed_inc_d:
                                st_inc_d[tid] = row_parsed_inc_d[tid]
                            elif tid in inc_ep_diags_ft:
                                if (pid := _merge_task_diag_records(inc_ep_diags_ft[tid])) is not None:
                                    st_inc_d[tid] = pid
                            elif tid in row_inc_diags_ft:
                                st_inc_d[tid] = row_inc_diags_ft[tid]
                            elif tid in parsed_inc_diags:
                                st_inc_d[tid] = parsed_inc_diags[tid]
                            elif tid in inc_ep_diags_agent:
                                if (pid := _merge_task_diag_records(inc_ep_diags_agent[tid])) is not None:
                                    st_inc_d[tid] = pid
                            elif tid in row_inc_diags_all:
                                st_inc_d[tid] = row_inc_diags_all[tid]
                        else:
                            if tid in parsed_inc_diags:
                                st_inc_d[tid] = parsed_inc_diags[tid]
                            elif tid in row_parsed_inc_d:
                                st_inc_d[tid] = row_parsed_inc_d[tid]
                            elif tid in inc_ep_diags_agent:
                                if (pid := _merge_task_diag_records(inc_ep_diags_agent[tid])) is not None:
                                    st_inc_d[tid] = pid
                            elif tid in row_inc_diags_agent:
                                st_inc_d[tid] = row_inc_diags_agent[tid]
                            elif tid in inc_ep_diags_ft:
                                if (pid := _merge_task_diag_records(inc_ep_diags_ft[tid])) is not None:
                                    st_inc_d[tid] = pid
                            elif tid in row_inc_diags_all:
                                st_inc_d[tid] = row_inc_diags_all[tid]
                    st_groups = (
                        task_groups
                        if task_groups is not None
                        else (row_task_groups_all or None)
                    )
                    st_cm = _evaluate_relay_constraints(
                        task_probes=st_row_tp,
                        agg_probe=st_ap,
                        task_diags=st_row_td,
                        agg_diag=st_ad,
                        required_probe_pass_rate=eff_req_probe,
                        max_diagnostic_violation_rate=eff_diag_cap,
                        task_groups=st_groups,
                        min_group_probe_rate=eff_group_floor,
                        incumbent_probes=st_inc_p or None,
                        incumbent_diagnostics=st_inc_d or None,
                        incumbent_is_naive_template=incumbent_is_naive_template,
                    )
                    bucket["row_constraints"].append({
                        "stage": stage_num,
                        "probe_feasible": bool(st_cm["probe_feasible"]),
                        "diag_feasible": bool(st_cm["diag_feasible"]),
                        "feasible": bool(st_cm["feasible"]),
                        "probe_deficit": float(st_cm["probe_deficit"]),
                        "probe_pass_rate": st_cm["probe_pass_rate"],
                    })
                    if stage_num == final_stage:
                        final_stage_feasible[key] = final_stage_feasible.get(key, True) and bool(
                            st_cm["feasible"]
                        )
            st_td = stage_task_deltas.setdefault((key, stage_num), {})
            st_norm = stage_task_norm_deltas.setdefault((key, stage_num), {})
            st_sd = stage_task_inc_sd.setdefault((key, stage_num), {})
            st_reps = stage_task_reps.setdefault((key, stage_num), {})
            st_ks = stage_task_kept_start.setdefault((key, stage_num), {})
            raw_row_reps = row.get("candidate_replicates")
            row_reps = (
                int(raw_row_reps)
                if isinstance(raw_row_reps, int) and not isinstance(raw_row_reps, bool) and raw_row_reps > 0
                else None
            )
            row_has_tasks = False
            for td in row.get("task_deltas") or ():
                tid = str(td.get("task") or "")
                if not tid:
                    continue
                stage_inferred_tasks.setdefault(stage_num, set()).add(tid)
                if td.get("probe_pass_rate") is not None and tid not in bucket["hidden_task_probes"]:
                    td_p = _extract_probe_dict(td.get("probe_pass_rate"))
                    if td_p is not None:
                        bucket["hidden_task_probes"].setdefault(tid, []).append(td_p)
                if td.get("diagnostic_violation_rate") is not None and tid not in bucket["hidden_task_diags"]:
                    td_d = _extract_diag_dict(td.get("diagnostic_violation_rate"))
                    if td_d is not None:
                        bucket["hidden_task_diags"].setdefault(tid, []).append(td_d)
                if is_finite(td.get("delta")):
                    row_has_tasks = True
                    d_val = float(td["delta"])
                    bucket["task_deltas"].setdefault(tid, []).append(d_val)
                    st_td.setdefault(tid, []).append(d_val)
                    td_sd = finite_float(td.get("incumbent_sd"))
                    if td_sd is not None and td_sd > 0.0:
                        bucket["task_inc_sd"].setdefault(tid, []).append(td_sd)
                        st_sd.setdefault(tid, []).append(td_sd)
                    raw_td_reps = td.get("candidate_replicates")
                    td_reps = (
                        int(raw_td_reps)
                        if isinstance(raw_td_reps, int) and not isinstance(raw_td_reps, bool) and raw_td_reps > 0
                        else row_reps
                    )
                    if td_reps is not None:
                        bucket["task_reps"].setdefault(tid, []).append(td_reps)
                        st_reps.setdefault(tid, []).append(td_reps)
                    ep_ks = stage_ep_kept_start.get((key, tid))
                    if "kept_start" in td:
                        ks_flag = bool(td.get("kept_start"))
                    elif ep_ks:
                        ks_flag = all(ep_ks)
                    else:
                        ks_flag = False
                    bucket["task_kept_start"].setdefault(tid, []).append(ks_flag)
                    st_ks.setdefault(tid, []).append(ks_flag)
                    inc_val = td.get("incumbent")
                    if is_finite(inc_val):
                        f_inc_val = float(inc_val)
                        if row_lane == "fast_track":
                            ft_inc_scores_by_task.setdefault(tid, []).append(f_inc_val)
                        elif row_lane == "agent":
                            agent_inc_scores_by_task.setdefault(tid, []).append(f_inc_val)
                        headroom = max(0.20, 1.0 - max(0.0, f_inc_val))
                        norm_val = d_val / headroom
                    else:
                        norm_val = d_val
                    bucket["task_norm_deltas"].setdefault(tid, []).append(norm_val)
                    st_norm.setdefault(tid, []).append(norm_val)
                if is_finite(td.get("candidate")):
                    bucket["raw_scores"].setdefault(tid, []).append(float(td["candidate"]))
            if not row_has_tasks:
                raw_sig = row.get("robust_delta") if is_finite(row.get("robust_delta")) else row.get("mean_delta")
                if is_finite(raw_sig):
                    stage_fallback_signals.setdefault((key, stage_num), []).append(float(raw_sig))
                fb_paired = int(row.get("paired") or 0)
                if fb_paired > 0:
                    stage_fallback_paired[(key, stage_num)] = max(
                        stage_fallback_paired.get((key, stage_num), 0), fb_paired
                    )
                if is_finite(row.get("mean_delta")):
                    stage_fallback_means.setdefault((key, stage_num), []).append(float(row["mean_delta"]))
                if is_finite(row.get("hl_delta")):
                    stage_fallback_hls.setdefault((key, stage_num), []).append(float(row["hl_delta"]))
            stage_beats[(key, stage_num)] = stage_beats.get((key, stage_num), False) or bool(row.get("beats_incumbent"))
            row_total = max(int(row.get("total_tasks") or 0), len(rec_tasks))
            if row_total > 0:
                stage_total_tasks[(key, stage_num)] = max(stage_total_tasks.get((key, stage_num), 0), row_total)
            if stage_num == final_stage and cand.get("carried_leader"):
                final_carried_keys.add(key)

    def _worst_task_sd_reps_and_kept(
        td_map: Mapping[str, Sequence[float]],
        sd_map: Mapping[str, Sequence[float]],
        reps_map: Mapping[str, Sequence[int]],
        ks_map: Mapping[str, Sequence[bool]] | None = None,
    ) -> tuple[float | None, int | None, bool]:
        worst_tid: str | None = None
        worst_val: float | None = None
        for tid, vals in td_map.items():
            if not vals:
                continue
            mean_v = sum(vals) / len(vals)
            if worst_val is None or mean_v < worst_val:
                worst_val = mean_v
                worst_tid = tid
        if worst_tid is None:
            return None, None, False
        sd_vals = sd_map.get(worst_tid) or ()
        rep_vals = reps_map.get(worst_tid) or ()
        ks_vals = (ks_map or {}).get(worst_tid) or ()
        w_sd = max(sd_vals) if sd_vals else None
        w_reps = sum(rep_vals) if rep_vals else None
        w_ks = bool(ks_vals and all(ks_vals))
        return w_sd, w_reps, w_ks

    def _fallback_sd_and_reps(fb_row: Mapping[str, Any]) -> tuple[float | None, int | None, int, int]:
        raw_reps = fb_row.get("candidate_replicates")
        fb_reps = (
            int(raw_reps)
            if isinstance(raw_reps, int) and not isinstance(raw_reps, bool) and raw_reps > 0
            else None
        )
        return (
            _stepping_stone_worst_task_sd(fb_row),
            fb_reps,
            int(fb_row.get("better") or 0),
            int(fb_row.get("paired") or 0),
        )

    stage_outcomes: dict[tuple[str, int], tuple[int, int, bool, float | None, float | None]] = {}
    for (key, stage_num), st_td in stage_task_deltas.items():
        if st_td:
            stage_per_task = [sum(vals) / len(vals) for vals in st_td.values()]
            stage_norm_per_task = [sum(vals) / len(vals) for vals in stage_task_norm_deltas[(key, stage_num)].values()]
            st_w_sd, st_w_reps, st_w_ks = _worst_task_sd_reps_and_kept(
                st_td,
                stage_task_inc_sd.get((key, stage_num), {}),
                stage_task_reps.get((key, stage_num), {}),
                stage_task_kept_start.get((key, stage_num), {}),
            )
            row_signal = _robust_stage_delta(
                stage_per_task,
                stage_norm_per_task,
                task_cap=eff_cap,
                worst_task_sd=st_w_sd,
            )
            loc_signal = _hodges_lehmann(stage_norm_per_task or stage_per_task)
            st_paired = len(stage_per_task)
            st_better = sum(1 for d in stage_per_task if d > 0.0)
            st_mean = sum(stage_per_task) / st_paired if st_paired else None
            st_hl = _hodges_lehmann(stage_per_task)
            st_min = min(stage_per_task) if stage_per_task else None
            st_raw_robust = (
                (st_hl - max(0.0, -st_min - TAIL_TOLERANCE))
                if (st_hl is not None and st_min is not None)
                else row_signal
            )
            st_beats = _relay_beats_incumbent(
                paired=st_paired,
                better=st_better,
                mean_delta=st_mean,
                hl_delta=st_hl,
                robust_delta=st_raw_robust,
                total_tasks=stage_total_tasks.get((key, stage_num), 0),
                min_delta=st_min,
                practical_delta=eff_min,
                task_cap=eff_cap,
                worst_task_sd=st_w_sd,
                candidate_replicates=st_w_reps,
                worst_task_kept_start=st_w_ks,
            )
        else:
            fbs = stage_fallback_signals.get((key, stage_num))
            row_signal = (sum(fbs) / len(fbs)) if fbs else None
            loc_signal = row_signal
            st_paired = stage_fallback_paired.get((key, stage_num), 0)
            st_better = st_paired
            fb_means = stage_fallback_means.get((key, stage_num))
            st_mean = (sum(fb_means) / len(fb_means)) if fb_means else None
            fb_hls = stage_fallback_hls.get((key, stage_num))
            st_hl = (sum(fb_hls) / len(fb_hls)) if fb_hls else st_mean
            st_min = None
            st_beats = stage_beats.get((key, stage_num), False)
        stage_outcomes[(key, stage_num)] = (st_paired, st_better, st_beats, st_mean, st_min)
        if stage_num == final_stage:
            final_stage_outcomes[key] = (st_paired, st_beats, st_mean)
            final_stage_raw_stats[key] = (st_hl, st_mean)
        if row_signal is not None:
            stage_scores.setdefault(key, {})[stage_num] = row_signal
            if loc_signal is not None:
                stage_loc_scores.setdefault(key, {})[stage_num] = round(float(loc_signal), 6)
            if stage_num == final_stage:
                final_stage_deltas[key] = (st_beats, float(row_signal))

    def _expected_stage_tasks(cand_key: str, seen_stages: Sequence[int]) -> int:
        if not seen_stages:
            return 0
        if all(s in stage_task_sets for s in seen_stages):
            union_tasks: set[str] = set()
            for s in seen_stages:
                union_tasks.update(stage_task_sets[s])
            return len(union_tasks)
        union_tasks = set()
        missing_extra = 0
        for s in seen_stages:
            known_s = stage_task_sets.get(s) or stage_inferred_tasks.get(s) or set()
            union_tasks.update(known_s)
            missing_extra += max(0, stage_total_tasks.get((cand_key, s), 0) - len(known_s))
        return len(union_tasks) + missing_extra

    # Determine whether any candidate actually verified on final_stage already beats incumbent (either on
    # final_stage alone or across its merged stages, e.g. a Stage-1+Stage-2 carried leader).
    merged_verified_beats: set[str] = set()
    if final_stage > 0:
        for _bkey, _bucket in merged.items():
            if final_stage not in _bucket["stages_seen"]:
                continue
            if _bucket["task_deltas"]:
                _pt = [sum(vs) / len(vs) for vs in _bucket["task_deltas"].values()]
                _p = len(_pt)
                _b = sum(1 for d in _pt if d > 0.0)
                _m = (sum(_pt) / _p) if _p else None
                _hl = _hodges_lehmann(_pt)
                _mn = min(_pt) if _pt else None
                _exp = _expected_stage_tasks(_bkey, _bucket["stages_seen"])
                _w_sd, _w_reps, _w_ks = _worst_task_sd_reps_and_kept(
                    _bucket["task_deltas"],
                    _bucket["task_inc_sd"],
                    _bucket["task_reps"],
                    _bucket["task_kept_start"],
                )
                _rob = (
                    (_hl - max(0.0, -_mn - TAIL_TOLERANCE))
                    if (_hl is not None and _mn is not None)
                    else _m
                )
                if _m is not None and _m > 0.0 and _relay_beats_incumbent(
                    paired=_p,
                    better=_b,
                    mean_delta=_m,
                    hl_delta=_hl,
                    robust_delta=_rob,
                    total_tasks=_exp,
                    min_delta=_mn,
                    practical_delta=eff_min,
                    task_cap=eff_cap,
                    worst_task_sd=_w_sd,
                    candidate_replicates=_w_reps,
                    worst_task_kept_start=_w_ks,
                ):
                    merged_verified_beats.add(_bkey)
            else:
                _fb = _bucket["fallback_row"]
                _fb_min = finite_float(_fb.get("min_delta"))
                _fb_hl = finite_float(_fb.get("hl_delta"))
                _fb_sd, _fb_reps, _fb_b, _fb_p = _fallback_sd_and_reps(_fb)
                _fb_tail_bad = _fb_min is not None and _relay_tail_loss_rejected(
                    worst_loss=max(0.0, -_fb_min),
                    hl_delta=_fb_hl,
                    task_cap=eff_cap,
                    worst_task_sd=_fb_sd,
                    candidate_replicates=_fb_reps,
                    better=_fb_b,
                    paired=_fb_p,
                )
                if (
                    not _fb_tail_bad
                    and bool(_fb.get("beats_incumbent"))
                    and is_finite(_fb.get("mean_delta"))
                    and float(_fb["mean_delta"]) > 0.0
                ):
                    merged_verified_beats.add(_bkey)
    has_verified_final_viable = any(b for b, _ in final_stage_deltas.values()) or bool(merged_verified_beats)

    # Calibrate additive stage difficulty offsets onto the final stage's scale using symmetric Hodges-Lehmann
    # location shifts (without single-task asymmetric crash tail_penalty, so one anchor's single-task crash cannot
    # inject a -0.20 bias onto unrelated earlier-stage model families). Candidate calibrated_delta uses the exact
    # same tail-penalty-free stage_loc_scores scale so earlier-stage candidates do not escape final-stage tail
    # penalties while robust_norm_delta remains the tail-penalized tie-breaker and positive-robust gate.
    stage_offsets: dict[int, float] = {}
    stage_single_crashed_anchor: dict[int, bool] = {}
    stage_single_eb_neg_anchor: dict[int, bool] = {}
    if final_stage > 0:
        stage_offsets[final_stage] = 0.0
        all_stages = sorted({s for s_map in stage_scores.values() for s in s_map}, reverse=True)
        changed = True
        while changed:
            changed = False
            for s in all_stages:
                if s in stage_offsets:
                    continue
                carried_shifts: list[tuple[float, str, int]] = []
                any_shifts: list[tuple[float, str, int]] = []
                for cand_key, s_map in stage_loc_scores.items():
                    if s not in s_map:
                        continue
                    for t, t_offset in stage_offsets.items():
                        if t in s_map:
                            shift = (s_map[t] + t_offset) - s_map[s]
                            if (t, cand_key) in stage_carried_keys or (s, cand_key) in stage_carried_keys:
                                carried_shifts.append((shift, cand_key, t))
                            any_shifts.append((shift, cand_key, t))
                chosen_shifts = carried_shifts or any_shifts
                if chosen_shifts:
                    raw_offset = sum(item[0] for item in chosen_shifts) / len(chosen_shifts)
                    crashed_single = False
                    single_carried_s1 = False
                    if len(chosen_shifts) == 1:
                        _, anchor_key, later_stage = chosen_shifts[0]
                        single_carried_s1 = (
                            bool(carried_shifts)
                            and s == 1
                            and later_stage > s
                            and (later_stage, anchor_key) in stage_carried_keys
                        )
                        if raw_offset < neg_offset_cap:
                            a_paired, a_better, a_beats, a_mean, a_min = stage_outcomes.get(
                                (anchor_key, later_stage), (0, 0, False, None, None)
                            )
                            crashed_single = (not a_beats) and (
                                (a_mean is not None and a_mean <= -SINGLE_ANCHOR_CRASH_MEAN_MULT * eff_cap)
                                or (a_min is not None and a_min <= -SINGLE_ANCHOR_CRASH_MIN_MULT * eff_cap)
                                or (a_paired > 0 and a_better < a_paired / 2.0)
                            )
                    if single_carried_s1 and not has_verified_final_viable:
                        # Single S1 carried_leader anchor regressed on S2 with zero verified S2 winners:
                        # apply Empirical Bayes shrinkage (0.25x) and RETAIN the conservative negative shift
                        # (never inflating eb_offset < 0 upward to 0.0!). Cap severe single-anchor crashes at
                        # neg_offset_cap (-task_cap) while ensuring marginal unverified S1 arms cannot
                        # bypass Stage-2 verification unpenalized.
                        eb_offset = SINGLE_CARRIED_ANCHOR_EB_SHRINK * raw_offset
                        if eb_offset < 0.0:
                            stage_offsets[s] = (
                                max(neg_offset_cap, eb_offset) if crashed_single else min(0.0, eb_offset)
                            )
                            stage_single_eb_neg_anchor[s] = True
                            if crashed_single:
                                stage_single_crashed_anchor[s] = True
                        else:
                            stage_offsets[s] = eb_offset
                    elif single_carried_s1 and raw_offset > 0.0:
                        # Single S1 carried_leader anchor with positive Stage-2 surge: EB-shrink positive upward
                        # extrapolation so an untested Stage-1 runner-up cannot ride the anchor's Stage-2 spike.
                        stage_offsets[s] = SINGLE_CARRIED_ANCHOR_EB_SHRINK * raw_offset
                    elif crashed_single:
                        # Cap negative stage_offset propagation from a single crashed leader relative to
                        # task_cap so one model-specific collapse cannot auto-kill an untested majority winner.
                        stage_offsets[s] = neg_offset_cap
                        stage_single_crashed_anchor[s] = True
                    else:
                        stage_offsets[s] = raw_offset
                    changed = True
        for s in all_stages:
            stage_offsets.setdefault(s, 0.0)

    # Classify each merged candidate's evaluation lane ("fast_track" vs "agent") so cross-lane
    # comparisons apply empirical-SE uncertainty shrinkage to 1-replicate stochastic agent candidates.
    bucket_eval_lane: dict[str, str] = {}
    for _lk, _lb in merged.items():
        _is_ft = (
            ("fast_track" in _lb["eval_lanes"] and "agent" not in _lb["eval_lanes"])
            or (
                not _lb["eval_lanes"]
                and bool(_lb["cand"].get("template_only") or _lb["cand"].get("trivial_doc_edit"))
            )
        )
        bucket_eval_lane[_lk] = "fast_track" if _is_ft else "agent"
    has_mixed_lanes = (
        "fast_track" in bucket_eval_lane.values() and "agent" in bucket_eval_lane.values()
    )
    eff_voi_shift = 0.0
    if has_mixed_lanes:
        if incumbent_voi_offset is not None and is_finite(incumbent_voi_offset):
            eff_voi_shift = max(0.0, float(incumbent_voi_offset))
        elif stage_explicit_voi_offsets:
            eff_voi_shift = max(0.0, sum(stage_explicit_voi_offsets) / len(stage_explicit_voi_offsets))
        else:
            shared_inc_tids = sorted(set(ft_inc_scores_by_task) & set(agent_inc_scores_by_task))
            if shared_inc_tids:
                ft_inc_means = [
                    sum(ft_inc_scores_by_task[t]) / len(ft_inc_scores_by_task[t])
                    for t in shared_inc_tids
                ]
                ag_inc_means = [
                    sum(agent_inc_scores_by_task[t]) / len(agent_inc_scores_by_task[t])
                    for t in shared_inc_tids
                ]
                avg_ft_inc = sum(ft_inc_means) / len(ft_inc_means)
                if incumbent_is_naive_template or avg_ft_inc <= 0.02 + 1e-9:
                    voi_diffs = [a - f for a, f in zip(ag_inc_means, ft_inc_means, strict=True)]
                    eff_voi_shift = max(0.0, sum(voi_diffs) / len(voi_diffs))
            elif incumbent_is_naive_template and ft_inc_scores_by_task and agent_inc_scores_by_task:
                ft_all_means = [sum(vs) / len(vs) for vs in ft_inc_scores_by_task.values() if vs]
                ag_all_means = [sum(vs) / len(vs) for vs in agent_inc_scores_by_task.values() if vs]
                if ft_all_means and ag_all_means:
                    avg_ft_all = sum(ft_all_means) / len(ft_all_means)
                    if avg_ft_all <= 0.02 + 1e-9:
                        eff_voi_shift = max(0.0, (sum(ag_all_means) / len(ag_all_means)) - avg_ft_all)

    bucket_prose_only: dict[str, bool] = {
        _pk: bool(
            is_prose_or_memory_only_candidate(_pb["cand"])
            or is_prose_or_memory_only_candidate(_pb["fallback_row"])
        )
        for _pk, _pb in merged.items()
    }

    def _agent_voi_align(cand_key: str, *, beats_flag: bool, mean_d: float | None) -> float:
        """Full 1.0 * incumbent_voi_offset alignment for winning, non-prose agent_lane candidates
        under mixed-lane ranking (strictly 0.0 for pure prose/memory-only edits)."""

        if (
            not has_mixed_lanes
            or eff_voi_shift <= 0.0
            or bucket_eval_lane.get(cand_key) != "agent"
            or not beats_flag
            or bucket_prose_only.get(cand_key, False)
        ):
            return 0.0
        m_val = finite_float(mean_d)
        if m_val is None or m_val < -0.5 * eff_cap:
            return 0.0
        return eff_voi_shift

    def _effective_final_stage_signal(cand_key: str, raw_sig: float) -> float:
        if not has_mixed_lanes or bucket_eval_lane.get(cand_key) != "agent":
            return raw_sig
        st_td = stage_task_deltas.get((cand_key, final_stage)) or {}
        st_sds_map = stage_task_inc_sd.get((cand_key, final_stage)) or {}
        st_reps_map = stage_task_reps.get((cand_key, final_stage)) or {}
        rep_vals = [r for rs in st_reps_map.values() for r in rs]
        st_reps = max(rep_vals) if rep_vals else int(
            (merged.get(cand_key) or {}).get("fallback_row", {}).get("candidate_replicates") or 1
        )
        st_per_task = [sum(vs) / len(vs) for vs in st_td.values() if vs]
        st_sds = [sum(vs) / len(vs) for vs in st_sds_map.values() if vs]
        fb_r = (merged.get(cand_key) or {}).get("fallback_row") or {}
        shrunk, _ = shrink_stochastic_lane_delta(
            raw_sig,
            task_deltas=st_per_task or None,
            incumbent_sds=st_sds or None,
            paired=len(st_per_task) or int(fb_r.get("paired") or 0),
            min_delta=(min(st_per_task) if st_per_task else fb_r.get("min_delta")),
            min_delta_task_sd=fb_r.get("min_delta_task_sd"),
            replicates=st_reps,
        )
        eff_val = float(shrunk) if shrunk is not None else raw_sig
        f_out = final_stage_outcomes.get(cand_key)
        f_beats = bool(f_out[1]) if f_out is not None else bool(final_stage_deltas.get(cand_key, (False, 0.0))[0])
        f_mean = f_out[2] if f_out is not None else (
            (sum(st_per_task) / len(st_per_task)) if st_per_task else finite_float(fb_r.get("mean_delta"))
        )
        return eff_val + _agent_voi_align(cand_key, beats_flag=f_beats, mean_d=f_mean)

    # Determine head-to-head champion on the final relay stage when a carried leader was cross-checked there.
    # Require full coverage on final_stage so a partial-coverage candidate that crashed/missed a task cannot
    # outrank a full-coverage candidate as h2h champion.
    h2h_champion_key: str | None = None
    if final_stage > 1 and final_carried_keys:
        final_stage_task_count = len(stage_task_sets.get(final_stage, ()))

        def _has_full_final_coverage(cand_key: str) -> bool:
            f_total = max(final_stage_task_count, stage_total_tasks.get((cand_key, final_stage), 0))
            if f_total <= 0:
                return True
            f_paired = final_stage_outcomes.get(cand_key, (0, False, None))[0]
            return f_paired >= f_total

        def _single_stage_blocked_by_carried(cand_key: str) -> bool:
            """Forbid a single-stage candidate from winning h2h_champion over a carried leader that
            achieves strictly higher final-stage baseline-aligned hl_delta AND mean_delta."""
            if cand_key in final_carried_keys:
                return False
            if len((merged.get(cand_key) or {}).get("stages_seen") or ()) > 1:
                return False
            c_hl, c_mean = final_stage_raw_stats.get(cand_key, (None, None))
            if c_hl is None or c_mean is None:
                return False
            c_lane = bucket_eval_lane.get(cand_key)
            c_f_beats = bool(final_stage_outcomes.get(cand_key, (0, False, None))[1])
            for ck in final_carried_keys:
                if not final_stage_feasible.get(ck, True):
                    continue
                if not _has_full_final_coverage(ck):
                    continue
                ck_viable = final_stage_deltas.get(ck, (False, 0.0))[0] or (ck in merged_verified_beats)
                if not ck_viable:
                    continue
                ck_hl, ck_mean = final_stage_raw_stats.get(ck, (None, None))
                if ck_hl is None or ck_mean is None:
                    continue
                cross_lane = c_lane != bucket_eval_lane.get(ck)
                c_align = (
                    _agent_voi_align(cand_key, beats_flag=c_f_beats, mean_d=c_mean)
                    if cross_lane
                    else 0.0
                )
                ck_f_beats = bool(final_stage_outcomes.get(ck, (0, False, None))[1]) or ck_viable
                ck_align = (
                    _agent_voi_align(ck, beats_flag=ck_f_beats, mean_d=ck_mean)
                    if cross_lane
                    else 0.0
                )
                if (
                    (ck_hl + ck_align) > (c_hl + c_align) + 1e-9
                    and (ck_mean + ck_align) > (c_mean + c_align) + 1e-9
                ):
                    return True
            return False

        beating_final = [
            (k, _effective_final_stage_signal(k, d))
            for k, (b, d) in final_stage_deltas.items()
            if b
            and final_stage_feasible.get(k, True)
            and _has_full_final_coverage(k)
            and not _single_stage_blocked_by_carried(k)
        ]
        if beating_final:
            best_k, best_d = max(beating_final, key=lambda pair: pair[1])
            feasible_final_carried = [
                k for k in final_carried_keys if final_stage_feasible.get(k, True)
            ]
            carried_deltas = [
                _effective_final_stage_signal(k, final_stage_deltas[k][1])
                for k in feasible_final_carried
                if k in final_stage_deltas
            ]
            carried_beats = any(
                final_stage_deltas[k][0] for k in feasible_final_carried if k in final_stage_deltas
            )
            carried_locs = [
                _effective_final_stage_signal(k, stage_loc_scores[k][final_stage])
                for k in feasible_final_carried
                if k in stage_loc_scores and final_stage in stage_loc_scores[k]
            ]
            best_loc_raw = (stage_loc_scores.get(best_k) or {}).get(final_stage)
            best_loc = (
                _effective_final_stage_signal(best_k, best_loc_raw)
                if best_loc_raw is not None
                else None
            )
            if (
                best_k in final_carried_keys
                or not feasible_final_carried
                or (carried_deltas and best_d > max(carried_deltas) + 1e-9)
                or (
                    not carried_beats
                    and best_loc is not None
                    and carried_locs
                    and best_loc > max(carried_locs) + 1e-9
                )
            ):
                h2h_champion_key = best_k

    # Track earlier-stage parents whose direct descendant was actually tested on final_stage and failed.
    parents_with_failed_final_child: set[str] = set()
    if final_stage > 1:
        for stage_rec in stage_records:
            if int(stage_rec.get("stage") or 0) != final_stage:
                continue
            for cand in stage_rec.get("candidates") or ():
                if not isinstance(cand, Mapping) or not cand.get("digest") or cand.get("carried_leader"):
                    continue
                dig = str(cand["digest"])
                parent_dig = str((cand.get("base") or {}).get("digest") or "") or parent_by_digest.get(dig, "")
                if not parent_dig or parent_dig == dig:
                    continue
                ckey = str(cand.get("behavior") or dig)
                outcome = final_stage_outcomes.get(ckey)
                if outcome is None:
                    continue
                f_paired, f_beats, f_mean = outcome
                if f_paired > 0 and (not f_beats or f_mean is None or f_mean <= 0.0):
                    parents_with_failed_final_child.add(parent_dig)

    constraints_active = explicit_constraints or saw_ranking_infeasible
    scored: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for key, bucket in merged.items():
        fb = bucket["fallback_row"]
        if bucket["task_deltas"]:
            per_task = [sum(vals) / len(vals) for vals in bucket["task_deltas"].values()]
            paired = len(per_task)
            better = sum(1 for d in per_task if d > 0.0)
            mean_delta: float | None = round(sum(per_task) / paired, 6)
            norm_per_task = [sum(vals) / len(vals) for vals in bucket["task_norm_deltas"].values()]
            norm_mean_delta: float | None = (round(sum(norm_per_task) / len(norm_per_task), 6) if norm_per_task
                                             else mean_delta)
            expected_total = _expected_stage_tasks(key, bucket["stages_seen"])
            m_w_sd, m_w_reps, m_w_ks = _worst_task_sd_reps_and_kept(
                bucket["task_deltas"],
                bucket["task_inc_sd"],
                bucket["task_reps"],
                bucket["task_kept_start"],
            )
            robust_norm_delta: float | None = _robust_stage_delta(
                per_task,
                norm_per_task,
                task_cap=eff_cap,
                worst_task_sd=m_w_sd,
            )
            if robust_norm_delta is None:
                robust_norm_delta = norm_mean_delta
            win_rate = better / paired
            hl_merged = _hodges_lehmann(per_task)
            min_merged = min(per_task) if per_task else None
            raw_robust_merged = (
                (hl_merged - max(0.0, -min_merged - TAIL_TOLERANCE))
                if (hl_merged is not None and min_merged is not None)
                else robust_norm_delta
            )
            beats = _relay_beats_incumbent(
                paired=paired,
                better=better,
                mean_delta=mean_delta,
                hl_delta=hl_merged,
                robust_delta=raw_robust_merged,
                total_tasks=expected_total,
                min_delta=min_merged,
                practical_delta=eff_min,
                task_cap=eff_cap,
                worst_task_sd=m_w_sd,
                candidate_replicates=m_w_reps,
                worst_task_kept_start=m_w_ks,
            )
            total_tasks = max(paired, expected_total, int(fb.get("total_tasks") or paired))
        else:
            paired = int(fb.get("paired") or 0)
            better = int(fb.get("better") or 0)
            mean_delta = float(fb["mean_delta"]) if is_finite(fb.get("mean_delta")) else None
            norm_mean_delta = mean_delta
            robust_norm_delta = float(fb["robust_delta"]) if is_finite(fb.get("robust_delta")) else norm_mean_delta
            win_rate = float(fb.get("win_rate") or 0.0)
            fb_min = finite_float(fb.get("min_delta"))
            fb_hl = finite_float(fb.get("hl_delta"))
            hl_merged = fb_hl
            min_merged = fb_min
            fb_sd, fb_reps, fb_b, fb_p = _fallback_sd_and_reps(fb)
            fb_tail_bad = fb_min is not None and _relay_tail_loss_rejected(
                worst_loss=max(0.0, -fb_min),
                hl_delta=fb_hl,
                task_cap=eff_cap,
                worst_task_sd=fb_sd,
                candidate_replicates=fb_reps,
                better=fb_b,
                paired=fb_p,
            )
            beats = bool(fb.get("beats_incumbent")) and not fb_tail_bad
            raw_robust_merged = robust_norm_delta
            total_tasks = int(fb.get("total_tasks") or 0)
        merged_tp: dict[str, dict[str, Any]] = {}
        for tid in set(bucket["hidden_task_probes"]) | set(bucket["fallback_task_probes"]):
            recs = bucket["hidden_task_probes"].get(tid) or bucket["fallback_task_probes"].get(tid) or ()
            if (merged_p := _merge_task_probe_records(recs)) is not None:
                merged_tp[tid] = merged_p
        merged_ap = (
            _merge_task_probe_records(bucket["hidden_agg_probes"])
            if bucket["hidden_agg_probes"]
            else _merge_task_probe_records(bucket["fallback_agg_probes"])
        )
        merged_td: dict[str, dict[str, Any]] = {}
        for tid in set(bucket["hidden_task_diags"]) | set(bucket["fallback_task_diags"]):
            recs = bucket["hidden_task_diags"].get(tid) or bucket["fallback_task_diags"].get(tid) or ()
            if (merged_d := _merge_task_diag_records(recs)) is not None:
                merged_td[tid] = merged_d
        merged_ad = (
            _merge_task_diag_records(bucket["hidden_agg_diags"])
            if bucket["hidden_agg_diags"]
            else _merge_task_diag_records(bucket["fallback_agg_diags"])
        )
        merged_ep_inc_ft = {
            inc_tid: mp
            for inc_tid, inc_recs in inc_ep_probes_ft.items()
            if (mp := _merge_task_probe_records(inc_recs)) is not None
        }
        merged_ep_inc_agent = {
            inc_tid: mp
            for inc_tid, inc_recs in inc_ep_probes_agent.items()
            if (mp := _merge_task_probe_records(inc_recs)) is not None
        }
        merged_ep_inc_all = {
            inc_tid: mp
            for inc_tid, inc_recs in inc_ep_probes_all.items()
            if (mp := _merge_task_probe_records(inc_recs)) is not None
        }
        cand_is_ft_default = (
            ("fast_track" in bucket["eval_lanes"] and "agent" not in bucket["eval_lanes"])
            or (
                not bucket["eval_lanes"]
                and bool(bucket["cand"].get("template_only") or bucket["cand"].get("trivial_doc_edit"))
            )
        )
        all_inc_probe_tids = (
            set(row_inc_probes_all)
            | set(merged_ep_inc_all)
            | set(parsed_inc_probes)
            | set(parsed_inc_tpl_probes)
            | set(bucket["ft_row_inc_probes"])
            | set(bucket["agent_row_inc_probes"])
        )
        resolved_final_inc_probes: dict[str, Any] = {}
        for inc_tid in all_inc_probe_tids:
            t_lanes = bucket["task_lanes"].get(inc_tid)
            use_ft_inc = (t_lanes == {"fast_track"}) if t_lanes else cand_is_ft_default
            if use_ft_inc:
                val = (
                    parsed_inc_tpl_probes.get(inc_tid)
                    or bucket["ft_row_inc_probes"].get(inc_tid)
                    or merged_ep_inc_ft.get(inc_tid)
                    or row_inc_probes_ft.get(inc_tid)
                    or parsed_inc_probes.get(inc_tid)
                    or merged_ep_inc_agent.get(inc_tid)
                    or row_inc_probes_agent.get(inc_tid)
                    or merged_ep_inc_all.get(inc_tid)
                    or row_inc_probes_all.get(inc_tid)
                )
            else:
                val = (
                    parsed_inc_probes.get(inc_tid)
                    or bucket["agent_row_inc_probes"].get(inc_tid)
                    or merged_ep_inc_agent.get(inc_tid)
                    or row_inc_probes_agent.get(inc_tid)
                    or merged_ep_inc_ft.get(inc_tid)
                    or row_inc_probes_ft.get(inc_tid)
                    or parsed_inc_tpl_probes.get(inc_tid)
                    or merged_ep_inc_all.get(inc_tid)
                    or row_inc_probes_all.get(inc_tid)
                )
            if val is not None:
                resolved_final_inc_probes[inc_tid] = val

        merged_ep_diag_ft = {
            inc_tid: md
            for inc_tid, inc_drecs in inc_ep_diags_ft.items()
            if (md := _merge_task_diag_records(inc_drecs)) is not None
        }
        merged_ep_diag_agent = {
            inc_tid: md
            for inc_tid, inc_drecs in inc_ep_diags_agent.items()
            if (md := _merge_task_diag_records(inc_drecs)) is not None
        }
        merged_ep_diag_all = {
            inc_tid: md
            for inc_tid, inc_drecs in inc_ep_diags_all.items()
            if (md := _merge_task_diag_records(inc_drecs)) is not None
        }
        all_inc_diag_tids = (
            set(row_inc_diags_all)
            | set(merged_ep_diag_all)
            | set(parsed_inc_diags)
            | set(bucket["ft_row_inc_diags"])
            | set(bucket["agent_row_inc_diags"])
        )
        resolved_final_inc_diags: dict[str, Any] = {}
        for inc_tid in all_inc_diag_tids:
            t_lanes = bucket["task_lanes"].get(inc_tid)
            use_ft_inc = (t_lanes == {"fast_track"}) if t_lanes else cand_is_ft_default
            if use_ft_inc:
                dval = (
                    bucket["ft_row_inc_diags"].get(inc_tid)
                    or merged_ep_diag_ft.get(inc_tid)
                    or row_inc_diags_ft.get(inc_tid)
                    or parsed_inc_diags.get(inc_tid)
                    or merged_ep_diag_agent.get(inc_tid)
                    or row_inc_diags_agent.get(inc_tid)
                    or merged_ep_diag_all.get(inc_tid)
                    or row_inc_diags_all.get(inc_tid)
                )
            else:
                dval = (
                    parsed_inc_diags.get(inc_tid)
                    or bucket["agent_row_inc_diags"].get(inc_tid)
                    or merged_ep_diag_agent.get(inc_tid)
                    or row_inc_diags_agent.get(inc_tid)
                    or merged_ep_diag_ft.get(inc_tid)
                    or row_inc_diags_ft.get(inc_tid)
                    or merged_ep_diag_all.get(inc_tid)
                    or row_inc_diags_all.get(inc_tid)
                )
            if dval is not None:
                resolved_final_inc_diags[inc_tid] = dval
        eff_final_groups: Mapping[str, str] | None = (
            task_groups if task_groups is not None else (row_task_groups_all or None)
        )
        if explicit_constraints:
            c_meta = _evaluate_relay_constraints(
                task_probes=merged_tp,
                agg_probe=merged_ap,
                task_diags=merged_td,
                agg_diag=merged_ad,
                required_probe_pass_rate=eff_req_probe,
                max_diagnostic_violation_rate=eff_diag_cap,
                task_groups=eff_final_groups,
                min_group_probe_rate=eff_group_floor,
                incumbent_probes=resolved_final_inc_probes or None,
                incumbent_diagnostics=resolved_final_inc_diags or None,
                incumbent_is_naive_template=incumbent_is_naive_template,
            )
        else:
            c_meta = _evaluate_relay_constraints(
                task_probes=merged_tp,
                agg_probe=merged_ap,
                task_diags=merged_td,
                agg_diag=merged_ad,
                required_probe_pass_rate=None,
                max_diagnostic_violation_rate=None,
                task_groups=eff_final_groups,
                min_group_probe_rate=None,
                incumbent_probes=resolved_final_inc_probes or None,
                incumbent_diagnostics=resolved_final_inc_diags or None,
                incumbent_is_naive_template=incumbent_is_naive_template,
            )
            if bucket["row_constraints"]:
                rc_list = bucket["row_constraints"]
                c_meta["probe_feasible"] = all(rc["probe_feasible"] for rc in rc_list)
                c_meta["diag_feasible"] = all(rc["diag_feasible"] for rc in rc_list)
                c_meta["feasible"] = all(rc["feasible"] for rc in rc_list)
                c_meta["probe_deficit"] = round(max(rc["probe_deficit"] for rc in rc_list), 4)
        is_feasible = bool(c_meta["feasible"])
        probe_deficit = float(c_meta["probe_deficit"])
        if bucket["raw_scores"]:
            raw_means = [sum(vals) / len(vals) for vals in bucket["raw_scores"].values()]
            mean_score: float | None = sum(raw_means) / len(raw_means)
            min_raw_score: float | None = min(raw_means) if raw_means else None
        else:
            mean_score = float(fb["mean_score"]) if is_finite(fb.get("mean_score")) else None
            min_raw_score = None
        # Symmetric lexicographic dominance in finalist selection (identical to rank_stage_candidates & Outer):
        # evaluate incumbent and candidate identically on the candidate's tested tasks against GatePolicy.
        # An infeasible incumbent must NEVER impose a non-regression ratchet above the symmetric protocol
        # floor to veto a protocol-feasible finalist.
        feas_dominates = False
        if explicit_constraints and paired > 0:
            fin_probe_active = eff_req_probe is not None or eff_group_floor is not None
            fin_strict_bar = eff_req_probe is not None and eff_req_probe >= 1.0 - 1e-9
            fin_proto_policy = GatePolicy(
                require_probes=fin_probe_active,
                min_probe_pass_rate=(
                    None
                    if fin_strict_bar
                    else (eff_req_probe if eff_req_probe is not None else eff_group_floor)
                ),
                min_group_probe_rate=eff_group_floor,
                max_diagnostic_violation_rate=eff_diag_cap,
            )
            tested_tids = set(bucket["task_deltas"]) or set(merged_tp)
            fin_inc_p = {
                tid: resolved_final_inc_probes[tid]
                for tid in tested_tids
                if tid in resolved_final_inc_probes
            }
            fin_inc_d = {
                tid: resolved_final_inc_diags[tid]
                for tid in tested_tids
                if tid in resolved_final_inc_diags
            }
            if (fin_probe_active and fin_inc_p) or (eff_diag_cap is not None and fin_inc_d):
                fin_inc_policy = GatePolicy(
                    require_probes=bool(fin_probe_active and fin_inc_p),
                    min_probe_pass_rate=fin_proto_policy.min_probe_pass_rate,
                    min_group_probe_rate=eff_group_floor,
                    max_diagnostic_violation_rate=eff_diag_cap,
                )
                fin_inc_v = evaluate_protocol_feasibility(
                    fin_inc_p if (fin_probe_active and fin_inc_p) else None,
                    fin_inc_d if fin_inc_d else None,
                    fin_inc_policy,
                    task_groups=eff_final_groups,
                    mode="relay",
                )
                if not fin_inc_v.ok:
                    cand_fin_probes: dict[str, Mapping[str, Any]] | None = (
                        dict(merged_tp)
                        if merged_tp
                        else ({"__aggregate__": merged_ap} if merged_ap is not None else None)
                    )
                    cand_fin_diags: dict[str, Mapping[str, Any]] | None = (
                        dict(merged_td)
                        if merged_td
                        else ({"__aggregate__": merged_ad} if merged_ad is not None else None)
                    )
                    cand_proto_ok = False
                    if not (fin_probe_active and not cand_fin_probes):
                        fin_cand_v = evaluate_protocol_feasibility(
                            cand_fin_probes,
                            cand_fin_diags,
                            fin_proto_policy,
                            task_groups=eff_final_groups if merged_tp else None,
                            mode="relay",
                        )
                        cand_proto_ok = bool(fin_cand_v.ok)
                    if cand_proto_ok:
                        is_feasible = True
                        probe_deficit = 0.0
                        c_meta["probe_feasible"] = True
                        c_meta["diag_feasible"] = True
                        c_meta["feasible"] = True
                        c_meta["probe_deficit"] = 0.0
                    min_req_p = _min_paired_tasks(total_tasks) if total_tasks > 0 else 1
                    if paired >= min_req_p:
                        feas_dominates = lexicographic_dominates_infeasible(
                            candidate_feasible=cand_proto_ok,
                            incumbent_feasible=False,
                            candidate_mean_score=mean_score,
                            min_task_delta=min_merged,
                            min_task_score=min_raw_score,
                            task_cap=eff_cap,
                            diag_ok=bool(c_meta["diag_feasible"]),
                        )
        elif not explicit_constraints and is_feasible and bool(fb.get("feasibility_dominates_incumbent")):
            feas_dominates = True
        beats = bool(beats or feas_dominates)
        cand_loc_map = stage_loc_scores.get(key) or stage_scores.get(key) or {}
        own_tail_penalty = 0.0
        if bucket["task_deltas"] and robust_norm_delta is not None:
            merged_loc_norm = _hodges_lehmann(norm_per_task or per_task)
            if merged_loc_norm is not None:
                own_tail_penalty = max(0.0, float(merged_loc_norm) - float(robust_norm_delta))
        unverified_earlier = final_stage > 1 and final_stage not in bucket["stages_seen"]
        if not unverified_earlier:
            # Candidate ran on final_stage (including multi-stage carried leaders):
            # score by its unshifted pooled multi-stage location across all unique tasks (no self-cancellation!).
            if bucket["task_deltas"]:
                pooled_loc = _hodges_lehmann(norm_per_task or per_task)
                calibrated_delta: float | None = (
                    round(float(pooled_loc), 6) if pooled_loc is not None else robust_norm_delta
                )
            elif cand_loc_map:
                calibrated_delta = round(sum(cand_loc_map.values()) / len(cand_loc_map), 6)
            else:
                calibrated_delta = robust_norm_delta
            calibrated_robust: float | None = (
                round(float(calibrated_delta) - own_tail_penalty, 6)
                if calibrated_delta is not None
                else robust_norm_delta
            )
        elif cand_loc_map:
            cal_vals = [val + stage_offsets.get(s, 0.0) for s, val in cand_loc_map.items()]
            calibrated_delta = round(sum(cal_vals) / len(cal_vals), 6)
            calibrated_robust = round(float(calibrated_delta) - own_tail_penalty, 6)
        else:
            calibrated_delta = robust_norm_delta
            calibrated_robust = robust_norm_delta
        all_stages_feasible = (
            all(rc["feasible"] for rc in bucket["row_constraints"])
            if bucket["row_constraints"]
            else is_feasible
        )
        is_h2h_champ = bool(
            beats
            and is_feasible
            and final_stage_feasible.get(key, True)
            and key == h2h_champion_key
            and mean_delta is not None
            and mean_delta > 0.0
        )
        # Prevent unverified earlier-stage candidates with sub-threshold or negative anchor-calibrated gains
        # from outranking a Stage-2-verified carried leader that was actually cross-checked across both batches.
        verified_tier = (not unverified_earlier) or (
            calibrated_delta is not None and float(calibrated_delta) >= eff_min
        )
        positive_robust = (
            (robust_norm_delta is None or float(robust_norm_delta) > 0.0)
            and (calibrated_robust is None or float(calibrated_robust) > 0.0)
        )
        full_coverage = total_tasks <= 0 or paired >= total_tasks
        cand_row_health = {
            "digest": bucket["cand"].get("digest"),
            "paired": paired,
            "total_tasks": total_tasks,
            "better": better,
            "mean_delta": mean_delta,
            "hl_delta": hl_merged,
            "min_delta": min_merged,
        }
        feas_healthy = is_feasible and (
            paired <= 0
            or feas_dominates
            or _is_feasible_non_tail_vetoed(cand_row_health, task_cap=eff_cap)
        )
        stage_means_seen = [
            stage_outcomes[(key, s)][3]
            for s in bucket["stages_seen"]
            if (key, s) in stage_outcomes and stage_outcomes[(key, s)][3] is not None
        ]
        all_stages_nonpositive = bool(stage_means_seen) and all(float(m) <= 0.0 for m in stage_means_seen)
        cand_eval_lane = bucket_eval_lane.get(key, "fast_track" if cand_is_ft_default else "agent")
        cand_reps_all = [r for rs in bucket["task_reps"].values() for r in rs]
        cand_max_reps = max(cand_reps_all) if cand_reps_all else int(fb.get("candidate_replicates") or 1)
        cand_inc_sds_all = [sum(vs) / len(vs) for vs in bucket["task_inc_sd"].values() if vs]
        cand_per_task_vals = (
            [sum(vs) / len(vs) for vs in bucket["task_deltas"].values() if vs]
            if bucket["task_deltas"]
            else []
        )
        rank_cal_rob = calibrated_robust
        rank_cal_delta = calibrated_delta
        rank_rob_norm = robust_norm_delta
        rank_norm_mean = norm_mean_delta
        rank_mean_delta = mean_delta
        empirical_se = 0.0
        if has_mixed_lanes and cand_eval_lane == "agent" and cand_max_reps <= 1:
            rank_mean_delta, empirical_se = shrink_stochastic_lane_delta(
                mean_delta,
                task_deltas=cand_per_task_vals or None,
                incumbent_sds=cand_inc_sds_all or None,
                paired=paired,
                min_delta=min_merged,
                min_delta_task_sd=fb.get("min_delta_task_sd"),
                replicates=cand_max_reps,
            )
            rank_cal_rob, _ = shrink_stochastic_lane_delta(
                calibrated_robust,
                task_deltas=cand_per_task_vals or None,
                incumbent_sds=cand_inc_sds_all or None,
                paired=paired,
                min_delta=min_merged,
                min_delta_task_sd=fb.get("min_delta_task_sd"),
                replicates=cand_max_reps,
                reference_mean=mean_delta,
            )
            rank_cal_delta, _ = shrink_stochastic_lane_delta(
                calibrated_delta,
                task_deltas=cand_per_task_vals or None,
                incumbent_sds=cand_inc_sds_all or None,
                paired=paired,
                min_delta=min_merged,
                min_delta_task_sd=fb.get("min_delta_task_sd"),
                replicates=cand_max_reps,
                reference_mean=mean_delta,
            )
            rank_rob_norm, _ = shrink_stochastic_lane_delta(
                robust_norm_delta,
                task_deltas=cand_per_task_vals or None,
                incumbent_sds=cand_inc_sds_all or None,
                paired=paired,
                min_delta=min_merged,
                min_delta_task_sd=fb.get("min_delta_task_sd"),
                replicates=cand_max_reps,
                reference_mean=mean_delta,
            )
            rank_norm_mean, _ = shrink_stochastic_lane_delta(
                norm_mean_delta,
                task_deltas=cand_per_task_vals or None,
                incumbent_sds=cand_inc_sds_all or None,
                paired=paired,
                min_delta=min_merged,
                min_delta_task_sd=fb.get("min_delta_task_sd"),
                replicates=cand_max_reps,
                reference_mean=mean_delta,
            )
        voi_align = _agent_voi_align(key, beats_flag=beats, mean_d=mean_delta)
        if voi_align > 0.0:
            if rank_cal_rob is not None:
                rank_cal_rob = round(float(rank_cal_rob) + voi_align, 6)
            if rank_cal_delta is not None:
                rank_cal_delta = round(float(rank_cal_delta) + voi_align, 6)
            if rank_rob_norm is not None:
                rank_rob_norm = round(float(rank_rob_norm) + voi_align, 6)
            if rank_norm_mean is not None:
                rank_norm_mean = round(float(rank_norm_mean) + voi_align, 6)
            if rank_mean_delta is not None:
                rank_mean_delta = round(float(rank_mean_delta) + voi_align, 6)
        is_zero_regression_ft = bool(
            cand_eval_lane == "fast_track"
            and is_feasible
            and all_stages_feasible
            and beats
            and paired > 0
            and mean_delta is not None
            and float(mean_delta) > 0.0
            and (min_merged is None or float(min_merged) >= -TAIL_TOLERANCE - 1e-9)
        )
        # In mixed-lane finalist selection (ft_lane vs agent_lane), neutralize cross-lane
        # feasibility_dominates_incumbent asymmetry in the sort key so a feasible ft_lane candidate
        # evaluated against an infeasible naive seed template cannot lexicographically override a
        # feasible agent_lane winner evaluated against a feasible agent incumbent.
        eff_feas_dominates = False if has_mixed_lanes else feas_dominates
        if constraints_active:
            score_key: tuple[Any, ...] = (
                eff_feas_dominates,
                feas_healthy,
                is_feasible,
                bool(is_feasible and beats),
                -probe_deficit,
                bool(c_meta["diag_feasible"]),
                beats,
                paired > 0,
                full_coverage,
                is_h2h_champ,
                verified_tier,
                all_stages_feasible,
                positive_robust,
                rank_cal_rob if rank_cal_rob is not None else -math.inf,
                rank_cal_delta if rank_cal_delta is not None else -math.inf,
                rank_rob_norm if rank_rob_norm is not None else -math.inf,
                rank_norm_mean if rank_norm_mean is not None else -math.inf,
                rank_mean_delta if rank_mean_delta is not None else -math.inf,
                len(bucket["stages_seen"]),
                bucket["stage"],
                win_rate,
                mean_score if mean_score is not None else -math.inf,
            )
        else:
            score_key = (
                beats,
                paired > 0,
                full_coverage,
                is_h2h_champ,
                verified_tier,
                positive_robust,
                rank_cal_rob if rank_cal_rob is not None else -math.inf,
                rank_cal_delta if rank_cal_delta is not None else -math.inf,
                rank_rob_norm if rank_rob_norm is not None else -math.inf,
                rank_norm_mean if rank_norm_mean is not None else -math.inf,
                rank_mean_delta if rank_mean_delta is not None else -math.inf,
                len(bucket["stages_seen"]),
                bucket["stage"],
                win_rate,
                mean_score if mean_score is not None else -math.inf,
            )
        relay_origin_dict: dict[str, Any] = {
            "stage": bucket["stage"],
            "stages_tested": list(bucket["stages_seen"]),
            "name": bucket["name"],
            "label": bucket["label"],
            "eval_lane": cand_eval_lane,
            "mean_delta": mean_delta,
            "hl_delta": round(float(hl_merged), 6) if hl_merged is not None else None,
            "min_delta": round(float(min_merged), 6) if min_merged is not None else None,
            "norm_mean_delta": norm_mean_delta,
            "robust_norm_delta": robust_norm_delta,
            "raw_robust_delta": round(float(raw_robust_merged), 6) if raw_robust_merged is not None else None,
            "calibrated_delta": calibrated_delta,
            "calibrated_robust": calibrated_robust,
            "h2h_champion": is_h2h_champ,
            "better": better,
            "paired": paired,
            "total_tasks": total_tasks,
            "beats_incumbent": beats,
            **({"feasibility_dominates_incumbent": True} if feas_dominates else {}),
            **(
                {
                    "shrunk_delta": rank_mean_delta,
                    "empirical_se": empirical_se,
                }
                if (has_mixed_lanes and cand_eval_lane == "agent" and cand_max_reps <= 1)
                else {}
            ),
            **(
                {
                    "voi_aligned_delta": rank_mean_delta,
                    "incumbent_voi_offset": round(voi_align, 6),
                }
                if voi_align > 0.0
                else {}
            ),
            **({"zero_regression_fast_track": True} if is_zero_regression_ft else {}),
            "probe_pass_rate": c_meta["probe_pass_rate"],
            "probe_feasible": c_meta["probe_feasible"],
            "probe_deficit": c_meta["probe_deficit"],
            "diag_feasible": c_meta["diag_feasible"],
            "feasible": c_meta["feasible"],
            "all_stages_feasible": all_stages_feasible,
            "all_stages_nonpositive": all_stages_nonpositive,
        }
        if c_meta["active_control_pass_rate"] is not None:
            relay_origin_dict["active_control_pass_rate"] = c_meta["active_control_pass_rate"]
        if c_meta["min_group_probe_pass_rate"] is not None:
            relay_origin_dict["min_group_probe_pass_rate"] = c_meta["min_group_probe_pass_rate"]
        if c_meta["diagnostic_violation_rate"] is not None:
            relay_origin_dict["diagnostic_violation_rate"] = c_meta["diagnostic_violation_rate"]
        item = {
            **bucket["cand"],
            "probe_pass_rate": c_meta["probe_pass_rate"],
            "probe_feasible": c_meta["probe_feasible"],
            "probe_deficit": c_meta["probe_deficit"],
            "diag_feasible": c_meta["diag_feasible"],
            "feasible": c_meta["feasible"],
            "relay_origin": relay_origin_dict,
        }
        scored.append((score_key, item))

    has_final_stage_winner = any(b for b, _ in final_stage_deltas.values())
    ordered = sorted(scored, key=lambda pair: pair[0], reverse=True)
    viable: list[dict[str, Any]] = []
    feasible_positive_stepping: list[dict[str, Any]] = []
    feasible_stepping_candidates: list[dict[str, Any]] = []
    for _, item in ordered:
        ro = item["relay_origin"]
        all_nonpos = bool(ro.pop("all_stages_nonpositive", False))
        if ro["paired"] <= 0:
            viable.append(item)
            continue
        is_feas_dom = bool(ro.get("feasibility_dominates_incumbent"))
        if not is_feas_dom and (
            all_nonpos or not (ro["beats_incumbent"] and ro["mean_delta"] is not None and ro["mean_delta"] > 0.0)
        ):
            if constraints_active and bool(ro.get("feasible")):
                cand_row_view = {
                    "digest": item.get("digest"),
                    "paired": ro.get("paired"),
                    "total_tasks": ro.get("total_tasks"),
                    "better": ro.get("better"),
                    "mean_delta": ro.get("mean_delta"),
                    "hl_delta": ro.get("hl_delta"),
                    "min_delta": ro.get("min_delta"),
                }
                is_pos_ss = bool(
                    not all_nonpos
                    and ro["mean_delta"] is not None
                    and float(ro["mean_delta"]) > 0.0
                    and _relay_stepping_stone(cand_row_view, practical_delta=eff_min, task_cap=eff_cap)
                )
                if is_pos_ss:
                    feasible_positive_stepping.append(item)
                    if limit > 1:
                        feasible_stepping_candidates.append(item)
                elif limit > 1 and _is_feasible_non_tail_vetoed(cand_row_view, task_cap=eff_cap):
                    feasible_stepping_candidates.append(item)
            continue
        # Reject an unverified earlier-stage candidate when cross-stage anchor calibration turns <= 0:
        # escaping Stage-2 cross-checking must never let an unverified Stage-1 runner-up with non-positive
        # calibrated gain steal final-gate slots over a candidate actually verified across stages — EXCEPT
        # do not let a single crashed leader auto-kill a clean untested Stage-1 majority winner
        # (robust_norm_delta > 0, better > paired/2) when zero final-stage candidates beat incumbent.
        unverified_earlier = final_stage > 1 and final_stage not in (ro.get("stages_tested") or ())
        cal = ro.get("calibrated_delta")
        rob_val = ro.get("robust_norm_delta")
        raw_rob_val = ro.get("raw_robust_delta")
        dig = str(item.get("digest") or "")
        if (
            unverified_earlier
            and stage_single_eb_neg_anchor.get(int(ro.get("stage") or 0), False)
            and (
                (rob_val is not None and float(rob_val) <= 0.0)
                or (raw_rob_val is not None and float(raw_rob_val) <= 0.0)
            )
        ):
            # When a single S1 carried_leader regressed on Stage 2 (negative EB shift active),
            # require any surviving unverified earlier-stage candidate to have positive robust delta (no tail crash).
            continue
        if unverified_earlier and cal is not None and float(cal) <= 0.0:
            clean_stage1_majority = (
                not has_final_stage_winner
                and stage_single_crashed_anchor.get(int(ro.get("stage") or 0), False)
                and int(ro.get("better") or 0) > int(ro.get("paired") or 0) / 2.0
                and rob_val is not None
                and float(rob_val) > 0.0
                and (raw_rob_val is None or float(raw_rob_val) > 0.0)
                and not (dig and dig in parents_with_failed_final_child)
            )
            if not clean_stage1_majority:
                continue
        if (
            unverified_earlier
            and dig
            and dig in parents_with_failed_final_child
            and (
                has_final_stage_winner
                or (rob_val is not None and float(rob_val) <= 0.0)
                or (raw_rob_val is not None and float(raw_rob_val) <= 0.0)
                or (cal is not None and float(cal) < eff_min)
            )
        ):
            continue
        viable.append(item)

    if constraints_active:
        has_viable_feasible = any(
            bool((v.get("relay_origin") or {}).get("feasible"))
            and int((v.get("relay_origin") or {}).get("paired") or 0) > 0
            for v in viable
        )
        if has_viable_feasible:
            viable = [v for v in viable if bool((v.get("relay_origin") or {}).get("feasible"))]
        elif feasible_positive_stepping:
            viable = [feasible_positive_stepping[0], *viable]
        elif limit > 1 and feasible_stepping_candidates:
            viable = [feasible_stepping_candidates[0], *viable]
        elif any(bool((v.get("relay_origin") or {}).get("diag_feasible", True)) for v in viable):
            viable = [v for v in viable if bool((v.get("relay_origin") or {}).get("diag_feasible", True))]

    def _finalize_selection(selected_items: Sequence[dict[str, Any]]) -> RelayFinalistSelection:
        out_items: list[dict[str, Any]] = []
        cc_items: list[dict[str, Any]] = []
        selected_digests: set[str] = set()
        selected_has_agent = False
        for sel_item in selected_items:
            ro_sel = sel_item.get("relay_origin")
            stages_seen_sel = (ro_sel.get("stages_tested") or ()) if isinstance(ro_sel, Mapping) else ()
            paired_sel = int(ro_sel.get("paired") or 0) if isinstance(ro_sel, Mapping) else 0
            needs_cc = bool(final_stage > 1 and final_stage not in stages_seen_sel and paired_sel > 0)
            if isinstance(ro_sel, dict):
                ro_sel["needs_final_stage_crosscheck"] = needs_cc
                if str(ro_sel.get("eval_lane") or "") == "agent":
                    selected_has_agent = True
            sel_item["needs_final_stage_crosscheck"] = needs_cc
            out_items.append(sel_item)
            if sel_item.get("digest"):
                selected_digests.add(str(sel_item["digest"]))
            if needs_cc:
                cc_items.append(sel_item)

        # Protect a surviving feasible, zero-regression fast_track relay winner from eviction under
        # limit=1 (or whenever an agent finalist fills the primary slot): expose it as a dedicated
        # zero-cost deterministic companion finalist so it completes its ~20s deterministic gate
        # without adding any stochastic agent episodes.
        protected_ft_items: list[dict[str, Any]] = []
        if selected_has_agent:
            for cand_v in viable:
                v_dig = str(cand_v.get("digest") or "")
                if v_dig and v_dig in selected_digests:
                    continue
                ro_v = cand_v.get("relay_origin")
                if not isinstance(ro_v, Mapping):
                    continue
                if not bool(ro_v.get("zero_regression_fast_track")):
                    continue
                comp = dict(cand_v)
                comp_ro = dict(ro_v)
                stages_seen_v = comp_ro.get("stages_tested") or ()
                paired_v = int(comp_ro.get("paired") or 0)
                needs_cc_v = bool(final_stage > 1 and final_stage not in stages_seen_v and paired_v > 0)
                comp_ro["needs_final_stage_crosscheck"] = needs_cc_v
                comp_ro["protected_fast_track_finalist"] = True
                comp["relay_origin"] = comp_ro
                comp["needs_final_stage_crosscheck"] = needs_cc_v
                comp["fast_track_only_gate"] = True
                comp["protected_fast_track_finalist"] = True
                protected_ft_items.append(comp)
                if include_protected_fast_track:
                    out_items.append(comp)
                    if needs_cc_v:
                        cc_items.append(comp)
                break

        return RelayFinalistSelection(
            out_items,
            crosscheck_candidates=cc_items,
            protected_fast_track_finalists=protected_ft_items,
            stage_offsets=stage_offsets,
            final_stage=final_stage,
        )

    if limit <= 1 or len(viable) <= 1:
        return _finalize_selection(viable[:limit])

    def _structured_runtime_seconds(cand: Mapping[str, Any]) -> list[float]:
        observed: list[float] = []
        for key in ("max_task_seconds", "slowest_seconds", "runtime_seconds", "seconds", "fit_seconds"):
            val = cand.get(key)
            if is_finite(val):
                observed.append(float(val))
        smoke = cand.get("smoke")
        if isinstance(smoke, Mapping):
            for key in ("max_task_seconds", "slowest_seconds", "seconds", "fit_seconds"):
                val = smoke.get(key)
                if is_finite(val):
                    observed.append(float(val))
            tasks_map = smoke.get("tasks")
            if isinstance(tasks_map, Mapping):
                for item in tasks_map.values():
                    if not isinstance(item, Mapping):
                        continue
                    for key in ("seconds", "python_seconds", "fit_seconds"):
                        val = item.get(key)
                        if is_finite(val):
                            observed.append(float(val))
        return observed

    def _is_slow_runtime(cand: Mapping[str, Any]) -> bool:
        dig = str(cand.get("digest") or "")
        if dig and dig in timeout_digests:
            return True
        smoke = cand.get("smoke")
        if isinstance(smoke, Mapping) and str(smoke.get("status") or "") in _JUDGE_TIMEOUT_STATUSES:
            return True
        runtimes = _structured_runtime_seconds(cand)
        if runtimes:
            return max(runtimes) >= SEVERE_SLOW_RUNTIME_SECONDS
        return False

    def _ancestors_of(start_digest: str) -> set[str]:
        found: set[str] = set()
        cur = parent_by_digest.get(start_digest)
        while cur and cur not in found and cur != start_digest:
            found.add(cur)
            cur = parent_by_digest.get(cur)
        return found

    chosen: list[dict[str, Any]] = []
    chosen_ancestors: set[str] = set()
    chosen_has_fast = False
    chosen_has_positive_robust = False
    chosen_has_final_stage_winner = False
    chosen_has_feasible = False
    for item in viable:
        if len(chosen) >= limit:
            break
        dig = str(item.get("digest") or "")
        slow = _is_slow_runtime(item)
        ro = item["relay_origin"]
        is_feasible = bool(ro.get("feasible", True))
        rob = ro.get("robust_norm_delta")
        raw_rob = ro.get("raw_robust_delta")
        cal = ro.get("calibrated_delta")
        cal_rob = ro.get("calibrated_robust")
        stages_tested = ro.get("stages_tested") or ()
        unverified_earlier = final_stage > 1 and final_stage not in stages_tested
        is_final_stage_winner = (
            final_stage > 0
            and final_stage in stages_tested
            and bool(ro.get("beats_incumbent"))
            and ro.get("mean_delta") is not None
            and float(ro["mean_delta"]) > 0.0
        )
        is_positive_robust = (
            bool(ro.get("beats_incumbent"))
            and (rob is None or float(rob) > 0.0)
            and (raw_rob is None or float(raw_rob) > 0.0)
            and (cal is None or float(cal) > 0.0)
            and (cal_rob is None or float(cal_rob) > 0.0)
        )
        if chosen:
            # When constraints are active and a probe- & diagnostic-feasible finalist is already chosen,
            # never waste final-gate budget or Bonferroni power on an infeasible runner-up.
            if constraints_active and chosen_has_feasible and not is_feasible:
                continue
            # Skip a lower-ranked ancestor already superseded by a better descendant in chosen
            if dig and dig in chosen_ancestors:
                continue
            # Skip a lower-ranked severe slow/timeout-prone runner-up when a faster viable finalist already beat it
            if slow and chosen_has_fast:
                continue
            # Skip a negative-robust or negative-calibrated runner-up once a genuinely positive-robust and
            # positive-calibrated finalist is chosen (prevents noisy or unverified earlier-stage runners-up whose
            # anchor-calibrated delta turned <= 0 from wasting final-gate episodes & Bonferroni power), while
            # never letting an unverified earlier-stage candidate evict a final-stage-verified candidate.
            if (
                chosen_has_positive_robust
                and ro.get("paired", 0) > 0
                and not is_positive_robust
                and not (is_final_stage_winner and not chosen_has_final_stage_winner)
            ):
                continue
            # Once a final-stage verified winner is already chosen, tighten the gate for unverified earlier-stage
            # runners-up: drop any with sub-threshold calibrated gain (< min_delta) or whose direct
            # descendant was tested on final_stage and failed.
            if chosen_has_final_stage_winner and unverified_earlier and ro.get("paired", 0) > 0:
                if cal is not None and float(cal) < eff_min:
                    continue
                if dig and dig in parents_with_failed_final_child:
                    continue
        chosen.append(item)
        if dig:
            chosen_ancestors.update(_ancestors_of(dig))
        base_dig = str((item.get("base") or {}).get("digest") or "")
        if base_dig:
            chosen_ancestors.add(base_dig)
            chosen_ancestors.update(_ancestors_of(base_dig))
        if not slow:
            chosen_has_fast = True
        if is_positive_robust:
            chosen_has_positive_robust = True
        if is_final_stage_winner:
            chosen_has_final_stage_winner = True
        if is_feasible:
            chosen_has_feasible = True
    return _finalize_selection(chosen)


def _fmt_delta(value: Any) -> str:
    return f"{float(value):+.4f}" if is_finite(value) else "–"


def render_relay_brief(
    *,
    generation: int,
    stage: int,
    total_stages: int,
    stage_tasks: Sequence[TaskSpec],
    prior_stages: Sequence[Mapping[str, Any]],
    starting_label: str,
    starting_digest: str,
    incumbent_digest: str,
    final_limit: int,
    requested_limit: int | None = None,
    beam_mode: bool = False,
) -> str:
    """Markdown guidance explaining the current intra-generation relay stage to the evolver."""

    task_list = "、".join(f"`{task.id}`" for task in stage_tasks)
    cap_note = (
        f"（已按符号秩 Bonferroni 检验力上限从配置的 {requested_limit} 自动收紧至 {final_limit}，避免落入 c=0 悬崖）"
        if requested_limit is not None and requested_limit > final_limit
        else ""
    )
    lines = [
        f"## 代内小批接力进化（第 {generation} 代 · 阶段 {stage}/{total_stages}）",
        "",
        f"本代启用了 **{total_stages} 阶段小批接力筛选 + 全量终审**。",
        f"- **本阶段评测子批（{len(stage_tasks)} 个分层任务，每任务 1 重复）**：{task_list}。",
        f"- **终审晋级名额**：全部 {total_stages} 个接力阶段结束后，宿主从各阶段优胜候选中选出最好的 {final_limit} 个"
        f"{cap_note}，与本代在任版本在**全部训练任务**上做干净的正式配对门控。",
    ]
    strict_won_digests = {
        str(row.get("digest") or "")
        for rec in prior_stages
        for row in (rec.get("ranking") or ())
        if isinstance(row, Mapping) and row.get("beats_incumbent") and row.get("digest")
    }
    stepping_leader_digests = {
        str((rec.get("leader") or {}).get("digest") or "")
        for rec in prior_stages
        if isinstance(rec, Mapping) and (rec.get("leader") or {}).get("stepping_stone")
    }
    is_stepping_start = bool(
        starting_digest != incumbent_digest
        and starting_digest in stepping_leader_digests
        and starting_digest not in strict_won_digests
    )
    if beam_mode:
        if starting_digest != incumbent_digest:
            if is_stepping_start:
                lead_summary = (
                    f"- **上段暂行领跑（踏脚石）**：`{starting_label}`（`{starting_digest[:12]}`；"
                    "上段未严格跨过在任门槛，宿主已自动将其纳入本阶段互补对照验证，须跨批达标才可进入终审）。"
                )
            else:
                lead_summary = (
                    f"- **上段胜出领跑**：`{starting_label}`（`{starting_digest[:12]}`；"
                    "宿主已自动将其纳入本阶段互补对照验证并保留在终审候选池中）。"
                )
            lines += [
                lead_summary,
                "- **本阶段束进化分工**：本阶段启用并行 Top-K 束进化，你的 `candidates/` 目录已按下方"
                "「本分支独立进化起点」初始化（不要原样提交未修改的 "
                f"`{starting_label}` 或其他并行分支起点）；`incumbent/` 仍保留本代真正在任版本"
                f"（`{incumbent_digest[:12]}`），所有前序阶段候选也保存在 `archive/` 中。",
            ]
        else:
            lines += [
                "- **本阶段束进化分工**：本阶段启用并行 Top-K 束进化，你的 `candidates/` 目录已按下方"
                f"「本分支独立进化起点」初始化（`incumbent/` 为本代在任版本 `{incumbent_digest[:12]}`）。",
            ]
    elif starting_digest != incumbent_digest:
        if is_stepping_start:
            start_desc = (
                f"- **本阶段默认出发版本**：上一阶段暂行晋级的踏脚石 `{starting_label}`"
                f"（`{starting_digest[:12]}`；上段未严格跨过在任门槛，需在本阶段互补任务上修正尾损）。"
            )
            carry_tail = (
                f"不要原样提交未修改的 `{starting_label}`"
                "（宿主已自动将其纳入本阶段互补对照验证，须跨批达标才可进入终审）。"
            )
        else:
            start_desc = f"- **本阶段默认出发版本**：上一阶段胜出的 `{starting_label}`（`{starting_digest[:12]}`）。"
            carry_tail = f"不要原样提交未修改的 `{starting_label}`（它已保留在终审候选池中）。"
        lines += [
            start_desc
            + f"`candidates/` 下的每个候选目录已经初始化为 `{starting_label}` 的完整副本；"
            "`incumbent/` 仍保留本代真正在任版本"
            f"（`{incumbent_digest[:12]}`），所有阶段候选也保存在 `archive/` 中。",
            "- **你的目标**：先阅读 `evidence/` 中上一阶段各回合的摘要、程序与会话记录，针对薄弱任务或可泛化方向在 "
            f"`{starting_label}` 之上进一步改进（如要回退或组合，"
            "可用 `reset_candidate` 切回 `incumbent` 或其他阶段版本）。"
            + carry_tail,
        ]
    else:
        lines += [
            f"- **本阶段默认出发版本**：本代在任版本 `{incumbent_digest[:12]}`。",
            "- **你的目标**：提出结构互补、各有侧重的候选，在当前小批任务上并行试错，"
            "挑出更有潜力的方向交给下一阶段继续精修。",
        ]
    if prior_stages:
        lines += ["", "### 本代前序接力阶段结果", ""]
        for rec in prior_stages:
            s_num = rec.get("stage")
            s_tasks = "、".join(f"`{t}`" for t in rec.get("tasks") or [])
            leader = rec.get("leader") or {}
            if leader.get("advanced"):
                if leader.get("stepping_stone"):
                    lead_note = (
                        f"踏脚石暂行晋级下段起点：`{leader.get('label')}`"
                        f"（Δ {_fmt_delta(leader.get('mean_delta'))}，"
                        f"{leader.get('better', 0)}/{leader.get('paired', 0)} 更好；"
                        "作为阶段踏脚石暂行晋级，须在下一阶段互补任务上进一步修正尾损）"
                    )
                else:
                    lead_note = (
                        f"胜出并晋级下段起点：`{leader.get('label')}`"
                        f"（Δ {_fmt_delta(leader.get('mean_delta'))}，"
                        f"{leader.get('better', 0)}/{leader.get('paired', 0)} 更好）"
                    )
            else:
                lead_note = f"未超过在任版本，下段保持从 `{leader.get('label') or '在任'}` 出发"
            lines.append(f"#### 阶段 {s_num}/{total_stages}（子批：{s_tasks}）— {lead_note}")
            lines.append("")
            ranking = rec.get("ranking") or []
            if not ranking:
                lines.append("- 本阶段没有产出可比较的候选。")
            else:
                for row in ranking:
                    per_task = "；".join(
                        f"`{item['task']}` {_fmt_delta(item['delta'])}"
                        for item in row.get("task_deltas") or []
                    )
                    tag = "✓ 优于在任" if row.get("beats_incumbent") else "未超过在任"
                    summary = " ".join(str(row.get("summary") or "").split())[:160]
                    lines.append(
                        f"- 候选 `{row.get('label')}`（`{str(row.get('digest') or '')[:12]}`，{tag}）："
                        f"配对平均 Δ {_fmt_delta(row.get('mean_delta'))}，"
                        f"{row.get('better', 0)}/{row.get('paired', 0)} 任务更好；"
                        f"各任务：{per_task or '无'}"
                        + (f"。摘要：{summary}" if summary else "")
                    )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def is_locally_degraded_smoke(
    mean_delta: float | None,
    improved_tasks: int,
    total_tasks: int,
) -> bool:
    """Canonical predicate for locally degraded visible ``calibration_uq`` smoke scores.

    Requires at least 2 paired tasks and a finite ``mean_delta``. Returns ``True`` when either zero
    tasks improved with ``mean_delta < -0.001`` or ``mean_delta <= -0.005`` with at most half the
    paired tasks improving (``improved_tasks <= total_tasks // 2``).
    """

    if int(total_tasks) < 2:
        return False
    delta = finite_float(mean_delta)
    if delta is None:
        return False
    better = int(improved_tasks)
    return (better == 0 and delta < -0.001) or (delta <= -0.005 and better <= int(total_tasks) // 2)


def _local_smoke_stats(smoke: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Summarize strictly visible local-check (``calibration_uq``) paired deltas against the incumbent."""

    tasks = smoke.get("tasks") if isinstance(smoke, Mapping) else None
    if not isinstance(tasks, Mapping) or not tasks:
        return None
    deltas: list[float] = []
    scores: list[float] = []
    for item in tasks.values():
        if not isinstance(item, Mapping) or item.get("status") != "ok":
            continue
        sc = finite_float(item.get("score"))
        if sc is None:
            continue
        scores.append(sc)
        inc_sc = finite_float(item.get("incumbent_score"))
        if inc_sc is not None:
            deltas.append(sc - inc_sc)
    if len(deltas) < 2:
        return None
    paired = len(deltas)
    mean_delta = sum(deltas) / paired
    better = sum(1 for d in deltas if d > 1e-9)
    hl_delta = _hodges_lehmann(deltas)
    min_delta = min(deltas)
    degraded = is_locally_degraded_smoke(mean_delta, better, paired)
    tail_loss = max(0.0, -min_delta - TAIL_TOLERANCE)
    # Soften single-task tail penalty on short noisy calibration_uq so one -0.004 local dip does not invert a
    # broad +0.003 (6/8) gain below an unscreened smoke=None candidate.
    robust_delta = (hl_delta - 0.5 * tail_loss) if hl_delta is not None else mean_delta
    positive_local = bool(
        not degraded
        and mean_delta > 0.0
        and (hl_delta is None or hl_delta > 0.0)
        and better > paired / 2.0
    )
    return {
        "paired": paired,
        "better": better,
        "mean_delta": round(mean_delta, 6),
        "hl_delta": round(hl_delta, 6) if hl_delta is not None else None,
        "robust_delta": round(robust_delta, 6),
        "min_delta": round(min_delta, 6),
        "mean_score": round(sum(scores) / len(scores), 6),
        "degraded": degraded,
        "positive_local": positive_local,
    }


MATERIAL_FULL_HARNESS_OVERRIDE_MARGIN = 0.015
_WORKFLOW_CHANGE_PREFIXES = ("skills/", "hooks/", "memory/")
_WORKFLOW_CHANGE_EXACT = frozenset({"instructions.md", "harness.toml"})


def _is_protected_orthogonal_lane(item: Mapping[str, Any]) -> bool:
    """True when a candidate belongs to an orthogonal workflow or reusable-module lane.

    Protected lanes cannot be reliably rejected solely by visible template smoke scores because their
    primary mechanism acts through inner-agent workflow guidance, skills/hooks, or modular extraction.
    """

    body = item.get("_body") if isinstance(item.get("_body"), Mapping) else {}
    for container in (item, body):
        for flag in (
            "protected_workflow_slot",
            "protected_lane",
            "protected_module_lane",
            "workflow_lane",
            "module_lane",
        ):
            if bool(container.get(flag)):
                return True
        mods_added = container.get("verified_predictor_modules_added")
        if isinstance(mods_added, (int, float)) and not isinstance(mods_added, bool) and int(mods_added) >= 1:
            return True
        for seq_key in ("modules_added", "added_modules"):
            seq = container.get(seq_key)
            if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)) and len(seq) > 0:
                return True
    is_tpl_like = bool(
        item.get("template_only")
        or item.get("trivial_doc_edit")
        or body.get("trivial_doc_edit")
    )
    if not is_tpl_like:
        for container in (item, body):
            if str(container.get("eval_lane") or "").strip().lower() == "agent":
                return True
    raw_changes = item.get("changes")
    if not isinstance(raw_changes, Sequence) or isinstance(raw_changes, (str, bytes)):
        raw_changes = body.get("changes")
    if isinstance(raw_changes, Sequence) and not isinstance(raw_changes, (str, bytes)):
        for ch in raw_changes:
            path = str(ch.get("path") if isinstance(ch, Mapping) else ch or "").strip().lstrip("./")
            if not path:
                continue
            if path.startswith("modules/"):
                return True
            if not is_tpl_like and (
                path in _WORKFLOW_CHANGE_EXACT
                or any(path.startswith(prefix) for prefix in _WORKFLOW_CHANGE_PREFIXES)
            ):
                return True
    return False


def select_local_finalists(
    candidates: Sequence[Mapping[str, Any]],
    *,
    limit: int,
    total_tasks: int = 0,
    prefer_template_only: bool = False,
    min_delta: float = 0.005,
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    """Pre-select up to ``limit`` finalists before the hidden adoption gate using ONLY visible local smoke scores.

    Preserves statistical validity (zero peeking at hidden ``model_selection``), prevents small-N Bonferroni collapse
    (e.g. ``k=4 -> c=0`` cliff on N=8 Wilcoxon signed-rank suites during fast-track or final-generation rounds),
    ex-ante prunes strictly degraded local-smoke siblings (``paired >= 2``, ``degraded``,
    ``robust_delta < -min_delta``, ``< 50%`` tasks improved, and not a protected orthogonal workflow/module lane)
    whenever at least one non-degraded positive candidate exists (even when ``len(candidates) <= limit``),
    preserves Top-K beam branch diversity, recognizes both ``template_only`` and bounded linted
    ``trivial_doc_edit`` candidates for fast-track preference, and ensures a weaker fast-track candidate cannot
    evict a materially stronger (``robust_delta > best_ft + 0.015``) paired full-harness candidate.
    """

    items = [dict(c) for c in candidates]
    if not items:
        return [], []
    cap = max(1, int(limit))
    stats_by_idx = [_local_smoke_stats(item.get("smoke")) for item in items]
    pruned_reasons: dict[int, str] = {}

    eff_min_delta_raw = finite_float(min_delta)
    eff_min_delta = max(0.0, 0.005 if eff_min_delta_raw is None else eff_min_delta_raw)
    has_positive_non_degraded = any(
        st is not None
        and not st["degraded"]
        and (
            bool(st.get("positive_local"))
            or (float(st["robust_delta"]) > 0.0 and float(st["mean_delta"]) > 0.0)
        )
        for st in stats_by_idx
    )
    survivors: list[int] = []
    for idx, item in enumerate(items):
        st = stats_by_idx[idx]
        if (
            has_positive_non_degraded
            and st is not None
            and bool(st["degraded"])
            and int(st["paired"]) >= 2
            and float(st["robust_delta"]) < -eff_min_delta
            and int(st["better"]) * 2 < int(st["paired"])
            and not _is_protected_orthogonal_lane(item)
        ):
            pruned_reasons[idx] = (
                f"本地检验明显退化（ex-ante 淘汰以保护 Bonferroni 检验力：稳健差 {st['robust_delta']:+.4f} "
                f"< -{eff_min_delta:.4f}，均值差 {st['mean_delta']:+.4f}，"
                f"仅 {st['better']}/{st['paired']} 个任务优于在任）"
            )
            continue
        survivors.append(idx)
    if len(survivors) > cap:
        def _is_ft_cand(idx: int) -> bool:
            return bool(items[idx].get("template_only") or items[idx].get("trivial_doc_edit"))

        def _is_ft_pref(idx: int) -> bool:
            if not prefer_template_only:
                return False
            st = stats_by_idx[idx]
            return _is_ft_cand(idx) and (st is None or not st["degraded"])

        ft_pref_idxs = [idx for idx in survivors if _is_ft_pref(idx)]
        ft_deltas = [
            float(stats_by_idx[idx]["robust_delta"])
            for idx in ft_pref_idxs
            if stats_by_idx[idx] is not None
        ]
        best_ft: float | None = (
            max(ft_deltas) if ft_deltas else (0.0 if ft_pref_idxs else None)
        )

        def _is_material_full_harness(idx: int) -> bool:
            if not prefer_template_only or _is_ft_cand(idx) or best_ft is None:
                return False
            st = stats_by_idx[idx]
            return (
                st is not None
                and not st["degraded"]
                and float(st["robust_delta"]) > best_ft + MATERIAL_FULL_HARNESS_OVERRIDE_MARGIN
            )

        def _effective_ft_tier(idx: int) -> bool:
            return _is_ft_pref(idx) or _is_material_full_harness(idx)

        def _rank_key(idx: int) -> tuple[Any, ...]:
            st = stats_by_idx[idx]
            # In fast-track regime, keep non-degraded fast-track (template_only / trivial_doc_edit) candidates
            # ahead of routine non-template edits, UNLESS a paired full-harness candidate is materially stronger
            # (robust_delta > best_ft + 0.015).
            ft_tier = _effective_ft_tier(idx)
            if st is None:
                return (ft_tier, True, False, 0.0, 0.0, 0.5, 0.0, -idx)
            return (
                ft_tier,
                not st["degraded"],
                bool(st.get("positive_local")) or _is_material_full_harness(idx),
                round(float(st["robust_delta"]), 6),
                round(float(st["mean_delta"]), 6),
                round(st["better"] / st["paired"], 4),
                round(float(st["min_delta"]), 6),
                -idx,
            )

        # Preserve Top-K beam branch diversity while letting materially stronger full-harness branches compete
        # alongside fast-track branches, and never letting an all-degraded branch steal a diversity slot from a
        # healthy branch when non-degraded candidates exist.
        has_ft_tier = prefer_template_only and any(_effective_ft_tier(idx) for idx in survivors)
        has_non_degraded = any(
            stats_by_idx[idx] is None or not stats_by_idx[idx]["degraded"]
            for idx in survivors
        )
        by_branch: dict[Any, list[int]] = {}
        for idx in survivors:
            if has_ft_tier and not _effective_ft_tier(idx):
                continue
            if has_non_degraded and stats_by_idx[idx] is not None and stats_by_idx[idx]["degraded"]:
                continue
            br = items[idx].get("beam_branch")
            if br is not None:
                by_branch.setdefault(br, []).append(idx)

        selected: list[int] = []
        selected_set: set[int] = set()
        if len(by_branch) >= 2 and cap >= 2:
            branch_tops = [max(idxs, key=_rank_key) for idxs in by_branch.values()]
            branch_tops.sort(key=_rank_key, reverse=True)
            for idx in branch_tops[:cap]:
                selected.append(idx)
                selected_set.add(idx)
        remaining = sorted((i for i in survivors if i not in selected_set), key=_rank_key, reverse=True)
        for idx in remaining:
            if len(selected) >= cap:
                break
            selected.append(idx)
            selected_set.add(idx)

        task_txt = f" {total_tasks} 任务" if total_tasks > 0 else ""
        for idx in survivors:
            if idx in selected_set:
                continue
            st = stats_by_idx[idx]
            if st is not None:
                pruned_reasons[idx] = (
                    f"本地检验初筛未入围终审（为保护{task_txt} Bonferroni 检验力，本代择优保留最多 {cap} 个候选；"
                    f"本地均值差 {st['mean_delta']:+.4f}，{st['better']}/{st['paired']} 个任务优于在任）"
                )
            else:
                pruned_reasons[idx] = (
                    f"本地初筛未入围终审（为保护{task_txt} Bonferroni 检验力，本代择优保留最多 {cap} 个候选）"
                )

    kept = [items[i] for i in range(len(items)) if i not in pruned_reasons]
    pruned = [(items[i], pruned_reasons[i]) for i in range(len(items)) if i in pruned_reasons]
    return kept, pruned


RELAY_STAGE_CHECKPOINT_SCHEMA = "ecogym.relay-stage-checkpoint/1"


def _serialize_fp_keys(fps: Sequence[Any] | set[Any] | None) -> list[Any]:
    """Encode nested fingerprint tuples into deterministic JSON-safe lists."""

    if not fps:
        return []
    out: list[Any] = []
    for item in fps:
        if isinstance(item, (list, tuple)):
            out.append([
                list(elem) if isinstance(elem, (list, tuple)) else elem
                for elem in item
            ])
        elif item is not None:
            out.append(item)
    out.sort(key=lambda x: str(x))
    return out


def _deserialize_fp_keys(raw_fps: Sequence[Any] | None) -> set[tuple[Any, ...]]:
    """Restore JSON-serialized fingerprint keys back into hashable nested tuples."""

    out: set[tuple[Any, ...]] = set()
    if not isinstance(raw_fps, Sequence) or isinstance(raw_fps, (str, bytes)):
        return out
    for item in raw_fps:
        if not isinstance(item, (list, tuple)) or not item:
            continue
        norm: list[Any] = []
        valid = True
        for elem in item:
            if isinstance(elem, (list, tuple)):
                if all(isinstance(s, (str, int, float, bool)) or s is None for s in elem):
                    norm.append(tuple(elem))
                else:
                    valid = False
                    break
            elif isinstance(elem, (str, int, float, bool)) or elem is None:
                norm.append(elem)
            else:
                valid = False
                break
        if valid and norm:
            out.add(tuple(norm))
    return out


def build_relay_stage_checkpoint(
    *,
    run_id: str,
    generation: int,
    stage: int,
    total_stages: int,
    plan_id: str,
    incumbent_digest: str,
    measurement: str,
    base_measurement: str | None = None,
    orchestration_digest: str | None = None,
    expert_until: int | str | None = None,
    guidance: Mapping[str, str] | None = None,
    tasks: Sequence[str] = (),
    candidates: Sequence[Mapping[str, Any]] = (),
    episodes: Sequence[Mapping[str, Any]] = (),
    ranking: Sequence[Mapping[str, Any]] = (),
    leader: Mapping[str, Any] | None = None,
    elites: Sequence[Mapping[str, Any]] = (),
    fast_track: bool = False,
    starting_next_digest: str = "",
    starting_next_label: str = "incumbent",
    incumbent_baseline: Mapping[str, float] | None = None,
    stage_seen: Sequence[str] | set[str] | None = None,
    stage_seen_fps: Sequence[Any] | set[Any] | None = None,
    balance_scores: Mapping[str, float] | None = None,
    task_difficulty: Mapping[str, float] | None = None,
    checkpointed_at: float | None = None,
) -> dict[str, Any]:
    """Build a canonical JSON-safe mid-round relay stage checkpoint for ledger persistence.

    Persisted inside ``relay_stage_finished`` so a VM preemption mid-round (e.g. after Stage 1 or
    Stage 2 completes) resumes cleanly from the next stage or finalist promotion without discarding
    hours of completed relay work or losing fresh stage incumbent baselines.
    """

    clean_cands = [
        {k: v for k, v in cand.items() if k != "harness"}
        for cand in candidates
        if isinstance(cand, Mapping)
    ]
    clean_baseline = {
        str(k): round(float(v), 6)
        for k, v in (incumbent_baseline or {}).items()
        if is_finite(v)
    }
    clean_balance = {
        str(k): round(float(v), 6)
        for k, v in (balance_scores or {}).items()
        if is_finite(v)
    }
    clean_diff = {
        str(k): round(float(v), 6)
        for k, v in (task_difficulty or {}).items()
        if is_finite(v)
    }
    clean_guidance = (
        {str(k): str(v) for k, v in guidance.items()}
        if isinstance(guidance, Mapping)
        else None
    )
    return {
        "schema": RELAY_STAGE_CHECKPOINT_SCHEMA,
        "run_id": str(run_id),
        "generation": int(generation),
        "stage": int(stage),
        "total_stages": int(total_stages),
        "plan_id": str(plan_id),
        "incumbent": str(incumbent_digest),
        "measurement": str(measurement),
        **({"base_measurement": str(base_measurement)} if base_measurement else {}),
        **({"orchestration_digest": str(orchestration_digest)} if orchestration_digest else {}),
        **(
            {"expert_until": expert_until}
            if isinstance(expert_until, (int, str)) and not isinstance(expert_until, bool)
            else {}
        ),
        **({"guidance": clean_guidance} if clean_guidance is not None else {}),
        "tasks": [str(t) for t in tasks if t],
        "candidates": clean_cands,
        "episodes": [dict(ep) for ep in episodes if isinstance(ep, Mapping)],
        "ranking": [dict(row) for row in ranking if isinstance(row, Mapping)],
        "leader": dict(leader) if isinstance(leader, Mapping) else {},
        "elites": [dict(el) for el in elites if isinstance(el, Mapping)],
        "fast_track": bool(fast_track),
        "starting_next": {
            "digest": str(starting_next_digest or incumbent_digest),
            "label": str(starting_next_label or "incumbent"),
        },
        "incumbent_baseline": clean_baseline,
        "stage_seen": sorted({str(b) for b in (stage_seen or ()) if b}),
        "stage_seen_fps": _serialize_fp_keys(stage_seen_fps),
        **({"balance_scores": clean_balance} if clean_balance else {}),
        **({"task_difficulty": clean_diff} if clean_diff else {}),
        "finished": True,
        "checkpointed_at": float(checkpointed_at if checkpointed_at is not None else time.time()),
    }


def extract_relay_stage_checkpoints(
    records: Sequence[Mapping[str, Any]],
    *,
    generation: int,
    incumbent_digest: str,
    measurement: str,
    base_measurement: str | None = None,
    allow_base_measurement: bool = False,
) -> dict[int, dict[str, Any]]:
    """Extract valid completed mid-round relay stage checkpoints matching ``generation``, ``incumbent_digest``,
    and ``measurement`` (or ``base_measurement`` when ``allow_base_measurement=True``).

    Accepts both raw ``relay_stage_finished`` event bodies (carrying a nested ``checkpoint`` dict) and
    folded ``view['rounds'][-1]['relay_stages']`` entries, returning the latest valid checkpoint per stage.
    """

    found: dict[int, dict[str, Any]] = {}
    for raw in records:
        if not isinstance(raw, Mapping):
            continue
        nested = raw.get("checkpoint")
        src: Mapping[str, Any] = nested if isinstance(nested, Mapping) else raw
        stage_num_raw = src.get("stage", raw.get("stage"))
        if isinstance(stage_num_raw, bool) or not isinstance(stage_num_raw, int) or stage_num_raw < 1:
            continue
        rec_gen = src.get("generation", raw.get("generation"))
        if rec_gen is not None:
            if isinstance(rec_gen, bool):
                continue
            try:
                if int(rec_gen) != int(generation):
                    continue
            except (TypeError, ValueError):
                continue
        raw_fin = src.get("finished") if "finished" in src else raw.get("finished")
        if raw_fin is False:
            continue
        is_finished = bool(raw_fin) if raw_fin is not None else isinstance(nested, Mapping)
        if not is_finished:
            continue
        rec_inc = str(src.get("incumbent") or raw.get("incumbent") or "")
        if incumbent_digest:
            if rec_inc:
                if rec_inc != incumbent_digest:
                    continue
            elif isinstance(nested, Mapping):
                continue
        rec_meas = str(src.get("measurement") or raw.get("measurement") or "")
        rec_base = str(src.get("base_measurement") or raw.get("base_measurement") or "")
        if rec_meas:
            meas_ok = rec_meas == measurement or (
                allow_base_measurement
                and bool(base_measurement)
                and bool(rec_base)
                and rec_base == base_measurement
            )
            if not meas_ok:
                continue
        else:
            # Reject checkpoints lacking measurement identity unless caller explicitly passed empty measurement
            if measurement:
                continue
        plan_id = str(src.get("plan_id") or raw.get("plan_id") or "")
        if not plan_id:
            continue
        normalized: dict[str, Any] = {
            **dict(raw),
            **dict(src),
            "stage": int(stage_num_raw),
            "generation": int(generation),
            "plan_id": plan_id,
            "finished": True,
        }
        if not normalized.get("candidates") and isinstance(raw.get("candidates"), Sequence):
            normalized["candidates"] = [dict(c) for c in raw["candidates"] if isinstance(c, Mapping)]
        if not normalized.get("tasks") and isinstance(raw.get("tasks"), Sequence):
            normalized["tasks"] = [str(t) for t in raw["tasks"] if t]
        found[int(stage_num_raw)] = normalized
    return found


def restore_relay_checkpoint_state(
    checkpoints: Mapping[int, Mapping[str, Any]],
    *,
    total_stages: int,
    default_starting_digest: str,
    default_starting_label: str = "incumbent",
    default_elites: Sequence[Mapping[str, Any]] = (),
    beam_width: int = 1,
) -> dict[str, Any]:
    """Reconstruct contiguous completed relay stage state ``1..k`` for clean preemption resume.

    Stops at the first missing stage so out-of-order/incomplete stages are never skipped. Restores
    ``completed_stages``, ``starting_digest``/``starting_label``, ``stage_elites``, ``stage_seen``,
    ``stage_seen_fps``, merged ``incumbent_baseline``, ``balance_scores``, ``task_difficulty``, and
    ``expert_until``/``guidance`` snapshot metadata.
    """

    bw = max(1, int(beam_width))
    completed_stages: list[dict[str, Any]] = []
    starting_digest = str(default_starting_digest)
    starting_label = str(default_starting_label or "incumbent")
    stage_elites: list[dict[str, Any]] = [dict(item) for item in default_elites[:bw] if isinstance(item, Mapping)]
    stage_seen: set[str] = set()
    stage_seen_fps: set[tuple[Any, ...]] = set()
    incumbent_baseline: dict[str, float] = {}
    balance_scores: dict[str, float] = {}
    task_difficulty: dict[str, float] = {}
    archived_digests: dict[str, str] = {}
    expert_until: int | str | None = None
    guidance: dict[str, str] | None = None

    last_completed = 0
    for stage in range(1, max(1, int(total_stages)) + 1):
        ckpt = checkpoints.get(stage)
        if not isinstance(ckpt, Mapping) or not ckpt.get("finished"):
            break
        last_completed = stage
        stage_rec = dict(ckpt)
        completed_stages.append(stage_rec)
        for cand in stage_rec.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            dig = str(cand.get("digest") or "")
            if dig:
                lbl = str(cand.get("label") or cand.get("name") or dig[:12])
                archived_digests[lbl] = dig
            beh = str(cand.get("behavior") or "")
            if beh:
                stage_seen.add(beh)
        for beh in stage_rec.get("stage_seen") or ():
            if beh:
                stage_seen.add(str(beh))
        stage_seen_fps.update(_deserialize_fp_keys(stage_rec.get("stage_seen_fps")))
        if isinstance(stage_rec.get("incumbent_baseline"), Mapping):
            for tid, val in stage_rec["incumbent_baseline"].items():
                fv = finite_float(val)
                if fv is not None:
                    incumbent_baseline[str(tid)] = fv
        # Also fold any fresh usable incumbent episodes directly from the stage's episode list
        ep_inc_by_task: dict[str, list[float]] = {}
        for ep in stage_rec.get("episodes") or ():
            if (
                isinstance(ep, Mapping)
                and ep.get("role") == "incumbent"
                and ep.get("status") in SCORED_STATUSES
                and score_usable(ep.get("score_status"), ep.get("score_rejudged"))
                and is_finite(ep.get("score"))
            ):
                tid = str(ep.get("task") or "")
                if tid:
                    ep_inc_by_task.setdefault(tid, []).append(float(ep["score"]))
        for tid, vals in ep_inc_by_task.items():
            if tid not in incumbent_baseline and vals:
                incumbent_baseline[tid] = round(sum(vals) / len(vals), 6)
        if isinstance(stage_rec.get("balance_scores"), Mapping) and stage_rec["balance_scores"]:
            balance_scores = {
                str(k): float(v)
                for k, v in stage_rec["balance_scores"].items()
                if is_finite(v)
            }
        if isinstance(stage_rec.get("task_difficulty"), Mapping) and stage_rec["task_difficulty"]:
            task_difficulty = {
                str(k): float(v)
                for k, v in stage_rec["task_difficulty"].items()
                if is_finite(v)
            }
        raw_until = stage_rec.get("expert_until")
        if isinstance(raw_until, (int, str)) and not isinstance(raw_until, bool):
            expert_until = raw_until
        if isinstance(stage_rec.get("guidance"), Mapping):
            guidance = {str(k): str(v) for k, v in stage_rec["guidance"].items()}
        sn = stage_rec.get("starting_next")
        leader = stage_rec.get("leader")
        if isinstance(sn, Mapping) and sn.get("digest"):
            starting_digest = str(sn["digest"])
            starting_label = str(sn.get("label") or starting_digest[:12])
        elif isinstance(leader, Mapping) and leader.get("advanced") and leader.get("digest"):
            starting_digest = str(leader["digest"])
            starting_label = str(leader.get("label") or leader.get("name") or starting_digest[:12])
        if isinstance(stage_rec.get("elites"), list) and stage_rec["elites"]:
            stage_elites = [dict(item) for item in stage_rec["elites"][:bw] if isinstance(item, Mapping)]

    return {
        "completed_stages": completed_stages,
        "last_completed_stage": last_completed,
        "next_stage": last_completed + 1,
        "all_stages_complete": last_completed >= max(1, int(total_stages)),
        "starting_digest": starting_digest,
        "starting_label": starting_label,
        "stage_elites": stage_elites,
        "stage_seen": stage_seen,
        "stage_seen_fps": stage_seen_fps,
        "incumbent_baseline": incumbent_baseline,
        "balance_scores": balance_scores,
        "task_difficulty": task_difficulty,
        "archived_digests": archived_digests,
        "expert_until": expert_until,
        "guidance": guidance,
    }


__all__ = [
    "MIN_STAGE_MINUTES",
    "RELAY_STAGE_CHECKPOINT_SCHEMA",
    "RELAY_STEPPING_STONE_MAX_LOSS",
    "SEVERE_SLOW_RUNTIME_SECONDS",
    "RelayFinalistSelection",
    "build_relay_stage_checkpoint",
    "effective_relay_batch",
    "effective_relay_candidates",
    "effective_relay_finalists",
    "effective_relay_stages",
    "effective_stage_minutes",
    "extract_relay_stage_checkpoints",
    "is_locally_degraded_smoke",
    "is_prose_or_memory_only_candidate",
    "pick_stage_elites",
    "pick_stage_leader",
    "rank_stage_candidates",
    "render_relay_brief",
    "restore_relay_checkpoint_state",
    "select_finalists",
    "select_local_finalists",
    "select_stage_tasks",
    "shrink_stochastic_lane_delta",
]
