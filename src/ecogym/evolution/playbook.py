"""Host-verified Experience Playbook & 7-dimension coverage auditing (extracted from ``experience.py``).

Provides deterministic lifecycle folding, anti-hallucination delta verification, incremental
delta application, round curation, dead-end extraction, and markdown rendering for the
Verified Evolutionary Experience Loop (VEEL).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..kernel.canonical import finite_float
from .fold import finished_rounds

SCHEMA_PLAYBOOK = "ecogym.experience-playbook/1"
MAX_PLAYBOOK_ENTRIES = 36
EVIDENCE_DELTA_TOL = 5e-4

# 6 primary confirmation verdicts (+ inconclusive noise bucket so ambiguous noise is never misclassified)
VERDICT_CONFIRMED_WIN = "CONFIRMED_WIN"
VERDICT_CONFIRMED_MICRO_STEP = "CONFIRMED_MICRO_STEP"
VERDICT_TRADE_OFF_SPECIALIST = "TRADE_OFF_SPECIALIST"
VERDICT_INEFFECTIVE_NOOP = "INEFFECTIVE_NOOP"
VERDICT_LOCAL_TO_HIDDEN_ILLUSION = "LOCAL_TO_HIDDEN_ILLUSION"
VERDICT_CONFIRMED_REGRESSION = "CONFIRMED_REGRESSION"
VERDICT_INCONCLUSIVE_NOISE = "INCONCLUSIVE_NOISE"

ALL_VERDICTS = frozenset({
    VERDICT_CONFIRMED_WIN,
    VERDICT_CONFIRMED_MICRO_STEP,
    VERDICT_TRADE_OFF_SPECIALIST,
    VERDICT_INEFFECTIVE_NOOP,
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    VERDICT_CONFIRMED_REGRESSION,
    VERDICT_INCONCLUSIVE_NOISE,
})

VERDICT_LABELS: dict[str, str] = {
    VERDICT_CONFIRMED_WIN: "已确认胜出 (CONFIRMED_WIN)",
    VERDICT_CONFIRMED_MICRO_STEP: "已确认微步踏脚石 (CONFIRMED_MICRO_STEP)",
    VERDICT_TRADE_OFF_SPECIALIST: "维度权衡专长 (TRADE_OFF_SPECIALIST)",
    VERDICT_INEFFECTIVE_NOOP: "无效空改 (INEFFECTIVE_NOOP)",
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION: "本地→隐藏期反转假象 (LOCAL_TO_HIDDEN_ILLUSION)",
    VERDICT_CONFIRMED_REGRESSION: "已确认退化 (CONFIRMED_REGRESSION)",
    VERDICT_INCONCLUSIVE_NOISE: "噪声/未决 (INCONCLUSIVE_NOISE)",
}

PLAYBOOK_STATUSES = frozenset({
    "provisional",
    "inherited_provisional",
    "confirmed",
    "contested",
    "absorbed_in_incumbent",
    "refuted",
    "deprecated",
})

PLAYBOOK_CATEGORIES = frozenset({
    "confirmed_mechanism",
    "regime_boundary",
    "overfit_trap",
    "dead_end",
    "harness_ops",
    "engineering_ops",
})

ENGINEERING_OPS_TAGS = frozenset({
    "vectorized_feature_cache",
    "o1_future_tail_slice",
    "numeric_hygiene_guard",
    "stage_dense_cache",
    "batch_ipc_opt",
    "fast_path_vectorization",
})

_ENGINEERING_OPS_TAG_RE = re.compile(
    r"(?:^|_)(?:vectoriz\w*|cache\w*|caching|memoiz\w*|tail_slice|o1|speedup|runtime_opt|latency_opt|"
    r"fast_path|precomput\w*|batch_ipc|stage_dense|perf_opt|memory_opt|engineering_ops|compile_opt|jit)(?:$|_)",
    re.IGNORECASE,
)

CAUSAL_INVARIANT_TAGS = frozenset({
    "control_monotonicity",
    "known_future_covariate_path",
    "physical_constraint",
    "conservation_law",
    "action_policy_compliance",
})

_CAUSAL_INVARIANT_TAG_RE = re.compile(
    r"(?:^|_)(?:control_monotonicit\w*|known_future_covariate\w*|physical_constraint\w*|"
    r"conservation_law\w*|action_policy_compliance|causal_invariant\w*|counterfactual_probe\w*|"
    r"active_control_compliance)(?:$|_)",
    re.IGNORECASE,
)

MECHANISM_UNADOPTED_COOLDOWN_ROUNDS = 2


def is_engineering_ops_tag(mech_id: str) -> bool:
    """True when ``mech_id`` denotes a pure performance/runtime/caching/vectorization speedup tag.

    Such behavior-preserving engineering optimizations are partitioned into ``engineering_ops`` and
    strictly exempt from ``regime_boundary`` / ``REFUTE`` accuracy blame when bundled with modeling edits.
    """

    tag = str(mech_id or "").strip().lower()
    if not tag:
        return False
    if tag in ENGINEERING_OPS_TAGS:
        return True
    return bool(_ENGINEERING_OPS_TAG_RE.search(tag))


def is_causal_invariant_tag(mech_id: str) -> bool:
    """True when ``mech_id`` denotes a core causal/physical/counterfactual-compliance invariant tag.

    When a failed candidate passed counterfactual/active-control probes (zero probe regression) while
    bundling model/feature/artifact changes alongside a causal-invariant tag, the causal-invariant tag
    is exempt from ``overfit_trap`` / ``REFUTE`` accuracy blame (mirroring ``is_engineering_ops_tag``).
    """

    tag = str(mech_id or "").strip().lower()
    if not tag:
        return False
    if tag in CAUSAL_INVARIANT_TAGS:
        return True
    return bool(_CAUSAL_INVARIANT_TAG_RE.search(tag))


def _passed_probes_without_regression(rec: Mapping[str, Any] | None) -> bool:
    """True when ``rec`` passed counterfactual/active-control probes with zero probe regression."""

    if not isinstance(rec, Mapping):
        return False
    reason_l = str(rec.get("reason") or "").strip().lower()
    if reason_l.startswith("probe_gate_failed"):
        return False
    p_status = str(rec.get("probe_status") or "").strip().lower()
    if p_status == "failed":
        return False
    p_delta = finite_float(rec.get("probe_delta"))
    if p_delta is not None and p_delta < -1e-9:
        return False
    p_rate = finite_float(rec.get("probe_pass_rate"))
    if p_status == "passed":
        return True
    if p_delta is not None and p_delta >= -1e-9:
        return True
    if p_rate is not None:
        return p_rate >= 1.0 - 1e-9
    return True


def _has_bundled_model_feature_or_artifact_changes(
    rec: Mapping[str, Any] | None,
    *,
    target_mechs: Sequence[str] | None = None,
) -> bool:
    """True when ``rec`` bundles model, feature, template-code, or artifact changes alongside a causal tag."""

    if not isinstance(rec, Mapping):
        return False
    for raw_seq in (
        target_mechs or (),
        rec.get("mechanism_tags") or (),
        rec.get("template_mechanisms") or (),
    ):
        for raw_t in raw_seq:
            ts = str(raw_t).strip()
            if (
                ts
                and not is_causal_invariant_tag(ts)
                and not is_engineering_ops_tag(ts)
                and ts != "harness_workflow_prose"
            ):
                return True
    if any(str(f).strip() for f in (rec.get("model_families") or ())):
        return True
    if any(str(s).strip() for s in (rec.get("mode_b_scopes") or ())):
        return True
    for raw_path in rec.get("changed_files") or ():
        p = str(raw_path).strip().replace("\\", "/")
        if p.startswith(("template/", "models/", "modules/")):
            return True
    for raw_scope in rec.get("edit_scopes") or ():
        sc = str(raw_scope).strip().lower()
        if sc and sc not in ("prose", "harness_prose", "instructions", "skills", "memory", "hooks"):
            return True
    return False


def _is_causal_invariant_accuracy_exempt(
    mech_id: str,
    rec: Mapping[str, Any] | None,
    *,
    target_mechs: Sequence[str] | None = None,
) -> bool:
    """True when ``mech_id`` is a causal-invariant tag exempt from ``overfit_trap`` / ``REFUTE`` blame on ``rec``."""

    if not is_causal_invariant_tag(mech_id) or not isinstance(rec, Mapping):
        return False
    return _passed_probes_without_regression(rec) and _has_bundled_model_feature_or_artifact_changes(
        rec, target_mechs=target_mechs
    )

PLAYBOOK_OPS = frozenset({
    "ADD",
    "SUPPORT",
    "REFUTE",
    "REFINE_CONDITION",
    "MERGE",
    "MARK_ABSORBED",
    "DEPRECATE",
})

# 7 orthogonal improvement axes for MetaShare Task-Blind Mechanism Coverage Auditing
EXPLORATION_DIMENSIONS: tuple[tuple[str, str], ...] = (
    ("input_exog", "输入与外生特征选择/变换"),
    ("cross_target", "跨目标耦合与联合状态"),
    ("anchor_baseline", "基线与季节/廓线锚点构造"),
    ("nonlinear_model", "异构非线性模型族与容量"),
    ("oof_stacking", "多尺度/多模型集成与因果 OOF 凸堆叠"),
    ("residual_dynamics", "残差时序动力学、门控与数值/一致性修复"),
    ("harness_workflow", "内循环指令、技能、经验、钩子与流程"),
)
DIMENSION_LABELS: dict[str, str] = dict(EXPLORATION_DIMENSIONS)

# Canonical alias table unifying beam.py legacy axis IDs with playbook.py EXPLORATION_DIMENSIONS.
DIMENSION_ALIASES: dict[str, str] = {
    "representation_features": "input_exog",
    "model_family": "nonlinear_model",
    "control_coupling": "cross_target",
    "horizon_calibration": "oof_stacking",
    "regularization_loss": "anchor_baseline",
    "residual_dynamics": "residual_dynamics",
    "harness_workflow": "harness_workflow",
}


def canonical_exploration_dimension(dim_id: str) -> str:
    """Map legacy or canonical axis identifiers onto the single ``EXPLORATION_DIMENSIONS`` taxonomy."""

    key = str(dim_id or "").strip()
    return DIMENSION_ALIASES.get(key, key)

_POSITIVE_VERDICTS = frozenset({VERDICT_CONFIRMED_WIN, VERDICT_CONFIRMED_MICRO_STEP})
_NEGATIVE_VERDICTS = frozenset({VERDICT_CONFIRMED_REGRESSION, VERDICT_LOCAL_TO_HIDDEN_ILLUSION})
_BAD_TRAILING_VERDICTS = frozenset({
    VERDICT_CONFIRMED_REGRESSION,
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    VERDICT_INEFFECTIVE_NOOP,
})
_PARENT_DIFF_VERDICTS = frozenset({
    VERDICT_TRADE_OFF_SPECIALIST,
    VERDICT_CONFIRMED_REGRESSION,
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    VERDICT_INEFFECTIVE_NOOP,
})
PARETO_STRUCTURAL_REASONS: frozenset[str] = frozenset({
    "pareto_modularize",
    "pareto_speedup",
    "pareto_probe_repair",
})


def _is_pareto_structural_candidate(rec: Mapping[str, Any] | None) -> bool:
    """True when ``rec`` represents a passing/eligible score-preserving Pareto candidate
    (``pareto_modularize``, ``pareto_speedup``, or ``pareto_probe_repair``).

    Such candidates intentionally preserve accuracy (``Δ ≈ 0``, ``err_corr ≈ 1``) while delivering
    modularization, speedup, or counterfactual probe repair; losing a multi-candidate tie-break to
    a higher-scoring sibling MUST NEVER mislabel them ``INEFFECTIVE_NOOP`` or emit ``REFUTE``/``dead_end``.
    """

    if not isinstance(rec, Mapping):
        return False
    if rec.get("pareto_structural_pass"):
        return True
    reason_l = str(rec.get("reason") or "").strip().lower()
    if reason_l in PARETO_STRUCTURAL_REASONS:
        return True
    return bool(
        rec.get("pareto_modularize_adopted")
        or rec.get("pareto_speedup_adopted")
        or rec.get("pareto_probe_repair_adopted")
    )


def _clip(text: str, limit: int) -> str:
    cleaned = " ".join(str(text or "").split())
    return cleaned if len(cleaned) <= limit else cleaned[:limit] + "…"


def _mechanism_maps() -> tuple[Mapping[str, str], Mapping[str, str]]:
    from .experience import MECHANISM_LABELS, MECHANISM_TO_DIM

    return MECHANISM_LABELS, MECHANISM_TO_DIM


def _summarize_dim_effects(effect_map: Mapping[Any, Sequence[float]]) -> dict[str, float]:
    return {
        str(k): round(float(sum(vs) / len(vs)), 4)
        for k, vs in sorted(effect_map.items(), key=lambda kv: str(kv[0]))
        if vs
    }


def _dedup_refs(raw_refs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, str]] = set()
    for r in raw_refs:
        if not isinstance(r, Mapping):
            continue
        rk = (int(r.get("gen") or 0), str(r.get("cand") or ""))
        if rk in seen_keys:
            continue
        seen_keys.add(rk)
        deduped.append(dict(r))
    return deduped


def _template_mech_tags(tags: Sequence[Any]) -> list[str]:
    return [
        str(t)
        for t in tags
        if str(t) and str(t) not in ("harness_workflow_prose", "template_code_edit")
    ]


def _completed_rounds(view: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    raw = [r for r in (view.get("rounds") or ()) if isinstance(r, Mapping)]
    if not raw:
        return []
    normalized = [{**r, "finished": bool(r.get("finished", True))} for r in raw]
    return finished_rounds({"rounds": normalized}, include_gen0=True)


def _has_positive_template_scissors(rec: Mapping[str, Any] | None) -> bool:
    """Whether fixed-template direct hidden gain is genuinely positive (>= +0.005), making negative
    noisy episode outcomes a template-vs-episode scissors divergence rather than a mechanism failure.

    Uses ``base_template_delta`` (ceteris-paribus) when present so zero-gain clones of a rejected
    non-incumbent base never inherit stale parent-vs-incumbent template gain.
    """

    if not isinstance(rec, Mapping):
        return False
    btd = finite_float(rec.get("base_template_delta"))
    tg = btd if btd is not None else finite_float(rec.get("template_gain"))
    return tg is not None and round(tg, 6) >= 0.005


def _record_ci_crosses_zero(rec: Mapping[str, Any] | None) -> bool:
    """True when the record's 95% hidden-stage confidence interval crosses zero."""

    if not isinstance(rec, Mapping):
        return False
    if rec.get("ci_crosses_zero") is True:
        return True
    if rec.get("ci_crosses_zero") is False:
        return False
    interval = rec.get("interval")
    if isinstance(interval, (list, tuple)) and len(interval) >= 2:
        lo, hi = finite_float(interval[0]), finite_float(interval[1])
        if lo is not None and hi is not None:
            return bool(lo <= 0.0 <= hi)
    return False


def _has_non_incumbent_base_protection(rec: Mapping[str, Any] | None) -> bool:
    """Whether a non-incumbent-base candidate improved over (or stayed within noise of) its own base,
    meaning a negative delta vs incumbent reflects pre-existing base deficit rather than mechanism failure.

    Never protects candidates that inherited an unadopted failed base (``base_unadopted_failed=True``)
    while still losing to the actual adopted incumbent (``hidden_delta <= 0``).
    """

    if not isinstance(rec, Mapping):
        return False
    hd = finite_float(rec.get("hidden_delta"))
    if rec.get("base_unadopted_failed") and hd is not None and hd <= 0.0:
        return False
    bhd = finite_float(rec.get("base_hidden_delta"))
    if bhd is None:
        return False
    if bhd > 0.0:
        return True
    if bhd >= -0.0005:
        bdef = finite_float(rec.get("base_deficit"))
        if bdef is None and hd is not None:
            bdef = hd - bhd
        if bdef is not None and bdef < -0.0005:
            return True
    return False


def _is_non_refutable_single_candidate(
    rec: Mapping[str, Any] | None,
    *,
    target_mechs: Sequence[str] | None = None,
    verdict: str = "",
    recurring_poison_mechs: set[str] | frozenset[str] | None = None,
    mech_id: str | None = None,
    allow_multi_mech_refute: bool = False,
) -> bool:
    """Whether a single candidate record must NOT emit permanent REFUTE / single-shot refuted status.

    Blocks false refutations from:
    1) template-positive scissors divergence (`template_gain >= +0.005`),
    2) non-incumbent-base candidates that improved over (or stayed within noise of) their actual base,
    3) single-shot multi-mechanism (`>= 3` template tags) bundles — UNLESS the mechanism is a cross-round
       recurring poison pill (``recurring_poison_mechs`` / ``allow_multi_mech_refute``) OR the candidate
       suffered a catastrophic local-to-hidden illusion collapse (``hidden_delta <= -0.020`` with
       ``local_uq_delta >= +0.015`` and no ``local_baseline_mismatch``),
    4) naive-template vs strong-agent `local_baseline_mismatch=True` (except isolated single-tag
       absolute hidden collapse `LOCAL_TO_HIDDEN_ILLUSION` without positive template gain).
    """

    if not isinstance(rec, Mapping):
        return False
    if (
        _has_positive_template_scissors(rec)
        or _has_non_incumbent_base_protection(rec)
        or _is_pareto_structural_candidate(rec)
    ):
        return True
    eff_verdict = verdict or str(rec.get("verdict") or "")
    mechs = _template_mech_tags(
        target_mechs if target_mechs is not None else (rec.get("mechanism_tags") or ())
    )
    if len(mechs) >= 3:
        is_recurring = bool(allow_multi_mech_refute)
        if not is_recurring and recurring_poison_mechs:
            if mech_id is not None:
                is_recurring = str(mech_id) in recurring_poison_mechs
            else:
                is_recurring = any(m in recurring_poison_mechs for m in mechs)
        hd_v = finite_float(rec.get("hidden_delta"))
        luq_v = finite_float(rec.get("local_uq_delta"))
        severe_illusion_collapse = bool(
            eff_verdict == VERDICT_LOCAL_TO_HIDDEN_ILLUSION
            and not rec.get("local_baseline_mismatch")
            and hd_v is not None
            and hd_v <= -0.020
            and luq_v is not None
            and luq_v >= 0.015
        )
        if not is_recurring and not severe_illusion_collapse:
            return True
    if rec.get("local_baseline_mismatch"):
        all_mechs = _template_mech_tags(rec.get("mechanism_tags") or ())
        if (
            eff_verdict != VERDICT_LOCAL_TO_HIDDEN_ILLUSION
            or len(all_mechs) >= 2
            or bool(rec.get("confounded"))
        ):
            return True
    return False


def _ref_stats(
    refs: Sequence[Mapping[str, Any]],
    *,
    records_by_key: Mapping[tuple[int, str], Mapping[str, Any]] | None = None,
    mech_id: str | None = None,
) -> dict[str, Any]:
    """Single canonical evidence-reference counter shared by ADD, MERGE, and REFUTE transitions."""

    pos = neg = illusions = sig_illusions = noops = noise = tradeoffs = 0
    pos_gens: set[int] = set()
    severe_reg = False
    raw_neg_cands: set[tuple[int, str]] = set()
    for r in refs:
        verdict = str(r.get("verdict") or "")
        if verdict not in _NEGATIVE_VERDICTS:
            continue
        gen = int(r.get("gen") or 0)
        cand = str(r.get("cand") or "")
        rec = records_by_key.get((gen, cand)) if records_by_key else None
        if (
            _has_positive_template_scissors(rec)
            or _has_non_incumbent_base_protection(rec)
            or _is_pareto_structural_candidate(rec)
            or (mech_id and _is_causal_invariant_accuracy_exempt(mech_id, rec))
        ):
            continue
        raw_neg_cands.add((gen, cand))
    multi_cand_recurring = len(raw_neg_cands) >= 2
    for r in refs:
        verdict = str(r.get("verdict") or "")
        gen = int(r.get("gen") or 0)
        cand = str(r.get("cand") or "")
        rec = records_by_key.get((gen, cand)) if records_by_key else None
        if verdict in _POSITIVE_VERDICTS:
            pos += 1
            pos_gens.add(gen)
        elif verdict in _NEGATIVE_VERDICTS:
            if (
                _has_positive_template_scissors(rec)
                or _has_non_incumbent_base_protection(rec)
                or _is_pareto_structural_candidate(rec)
                or (mech_id and _is_causal_invariant_accuracy_exempt(mech_id, rec))
            ):
                noise += 1
                continue
            neg += 1
            non_refutable = _is_non_refutable_single_candidate(
                rec, verdict=verdict, allow_multi_mech_refute=multi_cand_recurring
            )
            if verdict == VERDICT_LOCAL_TO_HIDDEN_ILLUSION and not non_refutable:
                illusions += 1
                if not _record_ci_crosses_zero(rec):
                    sig_illusions += 1
            if float(r.get("delta") or 0.0) <= -0.005 and (
                rec is None or (not rec.get("confounded") and not non_refutable)
            ):
                severe_reg = True
        elif verdict == VERDICT_INEFFECTIVE_NOOP:
            if _is_pareto_structural_candidate(rec) or (
                mech_id and _is_causal_invariant_accuracy_exempt(mech_id, rec)
            ):
                noise += 1
            else:
                noops += 1
        elif verdict == VERDICT_INCONCLUSIVE_NOISE:
            noise += 1
        elif verdict == VERDICT_TRADE_OFF_SPECIALIST:
            tradeoffs += 1
    ordered = sorted(enumerate(refs), key=lambda ir: (int(ir[1].get("gen") or 0), ir[0]))
    trailing_two_bad = len(ordered) >= 2 and all(
        str(r.get("verdict") or "") in _BAD_TRAILING_VERDICTS
        and not _has_positive_template_scissors(
            records_by_key.get((int(r.get("gen") or 0), str(r.get("cand") or "")))
            if records_by_key
            else None
        )
        and not _has_non_incumbent_base_protection(
            records_by_key.get((int(r.get("gen") or 0), str(r.get("cand") or "")))
            if records_by_key
            else None
        )
        and not _is_pareto_structural_candidate(
            records_by_key.get((int(r.get("gen") or 0), str(r.get("cand") or "")))
            if records_by_key
            else None
        )
        and not (
            mech_id
            and _is_causal_invariant_accuracy_exempt(
                mech_id,
                records_by_key.get((int(r.get("gen") or 0), str(r.get("cand") or "")))
                if records_by_key
                else None,
            )
        )
        for _, r in ordered[-2:]
    )
    return {
        "pos": pos,
        "pos_gens": len(pos_gens),
        "neg": neg,
        "illusions": illusions,
        "sig_illusions": sig_illusions,
        "noops": noops,
        "noise": noise,
        "tradeoffs": tradeoffs,
        "severe_reg": severe_reg,
        "trailing_two_bad": trailing_two_bad,
    }


def _parent_mechanisms_by_digest(
    attribution_records: Sequence[Mapping[str, Any]],
    view: Mapping[str, Any] | None = None,
    *,
    harness_templates: Mapping[str, Path] | None = None,
) -> dict[str, set[str]]:
    """Map known candidate digests to their cumulative live mechanism sets (full-template AST when
    available, or ancestor-propagated additions minus removals) so refactored incumbent core engine
    code in a child's diff hunk is never falsely attributed or refuted."""

    own: dict[str, set[str]] = {}
    removed_by_dig: dict[str, set[str]] = {}
    parent_link: dict[str, str] = {}
    full_ast_digests: set[str] = set()

    if harness_templates:
        from .experience import _extract_template_dir_mechanisms

        for dig, tpl_dir in harness_templates.items():
            if dig and isinstance(tpl_dir, Path) and tpl_dir.is_dir():
                fams, mode_b, struct = _extract_template_dir_mechanisms(tpl_dir)
                own[str(dig)] = fams | mode_b | struct
                full_ast_digests.add(str(dig))

    for rec in attribution_records:
        dig = str(rec.get("digest") or "")
        if not dig:
            continue
        if dig not in full_ast_digests:
            tpl_mechs = {str(t) for t in (rec.get("template_mechanisms") or ()) if str(t)}
            tags = {str(t) for t in (rec.get("mechanism_tags") or ()) if str(t)}
            fams = {str(f) for f in (rec.get("model_families") or ()) if str(f)}
            own.setdefault(dig, set()).update(tpl_mechs | tags | fams)
            rem = {str(t) for t in (rec.get("removed_mechanisms") or ()) if str(t)}
            if rem:
                removed_by_dig.setdefault(dig, set()).update(rem)
        b_dig = str(rec.get("base_digest") or "")
        p_dig = str(rec.get("parent") or "")
        origin = b_dig if (b_dig and b_dig != dig) else (p_dig if (p_dig and p_dig != dig) else "")
        if origin:
            parent_link.setdefault(dig, origin)

    if isinstance(view, Mapping):
        from .experience import extract_change_profile

        view_artifacts = tuple(
            item for item in (view.get("model_artifacts") or ()) if isinstance(item, Mapping)
        )
        for round_ in _completed_rounds(view):
            round_inc = str(round_.get("incumbent") or "")
            round_artifacts = tuple(
                item for item in (round_.get("model_artifacts") or ()) if isinstance(item, Mapping)
            )
            cand_pools: list[Sequence[Any]] = [round_.get("candidates") or ()]
            for st in round_.get("relay_stages") or ():
                if isinstance(st, Mapping):
                    cand_pools.append(st.get("candidates") or ())
            for pool in cand_pools:
                for cand in pool:
                    if not isinstance(cand, Mapping):
                        continue
                    dig = str(cand.get("digest") or "")
                    if not dig:
                        continue
                    base_obj = cand.get("base") if isinstance(cand.get("base"), Mapping) else {}
                    b_dig = str(base_obj.get("digest") or "")
                    p_dig = str(cand.get("parent") or round_inc)
                    origin = b_dig if (b_dig and b_dig != dig) else (p_dig if (p_dig and p_dig != dig) else "")
                    if origin:
                        parent_link.setdefault(dig, origin)
                    if dig in own:
                        continue
                    hyp_raw = cand.get("hypothesis")
                    prof = extract_change_profile(
                        cand.get("changes") or (),
                        summary=str(cand.get("summary") or ""),
                        proposal=str(cand.get("proposal") or ""),
                        hypothesis=hyp_raw if isinstance(hyp_raw, Mapping) else None,
                        model_artifacts=(*view_artifacts, *round_artifacts),
                    )
                    tpl_m = {str(t) for t in (prof.get("template_mechanisms") or ()) if str(t)}
                    tags = {str(t) for t in (prof.get("mechanism_tags") or ()) if str(t)}
                    if tpl_m or tags:
                        own[dig] = tpl_m | tags
                    rem = {str(t) for t in (prof.get("removed_mechanisms") or ()) if str(t)}
                    if rem:
                        removed_by_dig.setdefault(dig, set()).update(rem)

    # Propagate cumulative ancestor mechanisms along parent/base chains so every node reflects the
    # full set of mechanisms inherited from earlier adopted ancestors (minus explicit removals).
    out: dict[str, set[str]] = {}
    resolving: set[str] = set()

    def _resolve_cum(dig: str, depth: int = 0) -> set[str]:
        if dig in out:
            return out[dig]
        if not dig or dig in resolving or depth > 32:
            return set(own.get(dig) or ())
        if dig in full_ast_digests:
            out[dig] = set(own.get(dig) or ())
            return out[dig]
        resolving.add(dig)
        anc = parent_link.get(dig, "")
        inherited_m = _resolve_cum(anc, depth + 1) if (anc and anc != dig) else set()
        cum = (inherited_m - removed_by_dig.get(dig, set())) | set(own.get(dig) or ())
        resolving.discard(dig)
        out[dig] = cum
        return cum

    for dig in list(own) + list(parent_link):
        _resolve_cum(dig)
    return {k: v for k, v in out.items() if v}


def _inferred_parents_by_digest(
    attribution_records: Sequence[Mapping[str, Any]],
    view: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Infer prior stepping-stone / frontier base digests when copied without ``reset_candidate``."""

    inferred: dict[str, str] = {}
    if not isinstance(view, Mapping):
        return inferred
    from .experience import _infer_prior_base_candidate, _template_added_lines, parse_hypothesis

    seed_dig = str((view.get("seed") or {}).get("digest") or "")
    adopted_gen_by_digest: dict[str, int] = {}
    prior_candidates: list[tuple[int, str, str, str, set[str]]] = []
    for round_ in view.get("rounds") or ():
        if not isinstance(round_, Mapping):
            continue
        gen = int(round_.get("generation") or 0)
        if gen <= 0 or round_.get("finished") is False:
            continue
        round_inc = str(round_.get("incumbent") or "")
        if round_inc and round_inc != seed_dig and gen > 1 and round_inc not in adopted_gen_by_digest:
            adopted_gen_by_digest[round_inc] = max(1, gen - 1)
        for cand in round_.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            dig = str(cand.get("digest") or "")
            if not dig:
                continue
            name = str(cand.get("name") or "")
            label = f"g{gen}{name}"
            origin = str(cand.get("origin_label") or label).strip()
            parent_dig = str(cand.get("parent") or round_inc)
            parent_is_adopted = bool(
                parent_dig and parent_dig != seed_dig and parent_dig in adopted_gen_by_digest
            )
            parent_generation = adopted_gen_by_digest.get(parent_dig, 0)
            base_obj = cand.get("base") if isinstance(cand.get("base"), Mapping) else {}
            beam_parent_dig = str(cand.get("beam_parent") or "")
            tpl_lines = _template_added_lines(cand.get("changes") or ())
            if not base_obj.get("digest") and not (beam_parent_dig and beam_parent_dig != round_inc):
                hyp_raw = cand.get("hypothesis")
                spec_base = (
                    str(hyp_raw.get("base") or "")
                    if isinstance(hyp_raw, Mapping)
                    else parse_hypothesis(str(cand.get("proposal") or "")).base
                )
                hit = _infer_prior_base_candidate(
                    generation=gen,
                    digest_id=dig,
                    parent_digest=parent_dig,
                    spec_base=spec_base,
                    cand_tpl_lines=tpl_lines,
                    prior_candidates=prior_candidates,
                    parent_generation=parent_generation,
                    parent_is_adopted=parent_is_adopted,
                )
                if hit is not None:
                    inferred[dig] = hit[1]
            prior_candidates.append((gen, label, origin, dig, tpl_lines))
            is_adopted = (cand.get("status") == "adopted") or (
                bool(round_.get("finished")) and bool(name) and round_.get("adopted") == name
            )
            if is_adopted:
                adopted_gen_by_digest[dig] = gen
    # Also respect any explicit hypothesis.base on records not found in view
    rec_by_label: dict[str, tuple[int, str]] = {}
    for rec in attribution_records:
        rlbl = str(rec.get("label") or "")
        rdig = str(rec.get("digest") or "")
        rgen = int(rec.get("generation") or 0)
        if rlbl and rdig:
            rec_by_label[rlbl] = (rgen, rdig)
        orig = str(rec.get("origin_label") or "")
        if orig and rdig:
            rec_by_label[orig] = (rgen, rdig)
    for rec in attribution_records:
        rdig = str(rec.get("digest") or "")
        if not rdig or rdig in inferred:
            continue
        rgen = int(rec.get("generation") or 0)
        hyp = rec.get("hypothesis")
        sb = str(hyp.get("base") or "").strip() if isinstance(hyp, Mapping) else ""
        if sb and sb.lower() not in ("incumbent", "seed") and sb in rec_by_label:
            pgen, pdig = rec_by_label[sb]
            if pgen < rgen and pdig != rdig:
                inferred[rdig] = pdig
    return inferred


def _adopted_or_positive_digests(
    attribution_records: Sequence[Mapping[str, Any]],
    *,
    view: Mapping[str, Any] | None = None,
    trunk_digests: set[str] | frozenset[str] | None = None,
) -> set[str]:
    """Digests of adopted incumbents, trunk checkpoints, or positive stepping stones safe to diff against."""

    good: set[str] = set(trunk_digests or ())
    if isinstance(view, Mapping):
        seed_dig = str((view.get("seed") or {}).get("digest") or "")
        if seed_dig:
            good.add(seed_dig)
        inc_dig = str(view.get("incumbent") or "")
        if inc_dig:
            good.add(inc_dig)
        for round_ in _completed_rounds(view):
            r_inc = str(round_.get("incumbent") or "")
            if r_inc:
                good.add(r_inc)
            for cand in round_.get("candidates") or ():
                if not isinstance(cand, Mapping):
                    continue
                dig = str(cand.get("digest") or "")
                if not dig:
                    continue
                dec = cand.get("decision") if isinstance(cand.get("decision"), Mapping) else {}
                c_delta = finite_float(dec.get("delta"))
                is_adopted = (cand.get("status") == "adopted") or bool(dec.get("adopted"))
                is_positive_incomplete = bool(cand.get("missing")) and c_delta is not None and c_delta > 0.0
                if is_adopted or is_positive_incomplete:
                    good.add(dig)
    for rec in attribution_records:
        dig = str(rec.get("digest") or "")
        if not dig:
            continue
        if (
            rec.get("adopted")
            or rec.get("passed_gate")
            or str(rec.get("verdict") or "") in _POSITIVE_VERDICTS
        ):
            good.add(dig)
    return good


def _tradeoff_diff_mechanisms(
    rec: Mapping[str, Any],
    parent_mechs_by_digest: Mapping[str, set[str]],
    inferred_parents_by_digest: Mapping[str, str] | None = None,
    *,
    adopted_or_positive_digests: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Return ONLY mechanisms newly introduced relative to the candidate's adopted incumbent or winning parent.

    - For negative verdicts losing to the adopted incumbent (``LOCAL_TO_HIDDEN_ILLUSION``,
      ``CONFIRMED_REGRESSION``, ``INEFFECTIVE_NOOP`` with ``hidden_delta <= 0``), diffs against the
      adopted incumbent (``parent``) rather than subtracting an unadopted failed sibling whose tags
      would cancel to ``[]`` and blind the playbook to recurring poison pills.
    - For mixed/positive trade-offs (or children of verified adopted/positive stepping stones),
      preserves direct/inferred parent differencing so inherited winning core mechanisms are protected.
    """

    raw_tags = [str(t) for t in (rec.get("mechanism_tags") or ()) if str(t)]
    if not raw_tags:
        return []
    self_dig = str(rec.get("digest") or "")
    base_dig = str(rec.get("base_digest") or "")
    parent_dig = str(rec.get("parent") or "")
    inferred_dig = (
        str(inferred_parents_by_digest.get(self_dig) or "")
        if (inferred_parents_by_digest and self_dig)
        else ""
    )
    verdict = str(rec.get("verdict") or "")
    hd = finite_float(rec.get("hidden_delta"))
    loses_to_incumbent = verdict in _BAD_TRAILING_VERDICTS and (hd is None or hd <= 0.0)
    if loses_to_incumbent:
        if (
            base_dig
            and base_dig != self_dig
            and base_dig != parent_dig
            and not rec.get("base_unadopted_failed")
            and (adopted_or_positive_digests is None or base_dig in adopted_or_positive_digests)
            and base_dig in parent_mechs_by_digest
        ):
            base_diff = [m for m in raw_tags if m not in parent_mechs_by_digest[base_dig]]
            if base_diff:
                return base_diff
        if parent_dig and parent_dig != self_dig and parent_dig in parent_mechs_by_digest:
            return [m for m in raw_tags if m not in parent_mechs_by_digest[parent_dig]]
        return raw_tags

    inherited: set[str] | None = None
    for cand_parent in (base_dig, inferred_dig, parent_dig):
        if cand_parent and cand_parent != self_dig and cand_parent in parent_mechs_by_digest:
            inherited = parent_mechs_by_digest[cand_parent]
            break
    if not inherited:
        return raw_tags
    return [m for m in raw_tags if m not in inherited]


def _recurring_poison_mechanisms(
    attribution_records: Sequence[Mapping[str, Any]],
    *,
    up_to_generation: int | None = None,
    parent_mechs_by_digest: Mapping[str, set[str]] | None = None,
    inferred_parents_by_digest: Mapping[str, str] | None = None,
    adopted_or_positive_digests: set[str] | frozenset[str] | None = None,
) -> set[str]:
    """Identify non-engineering mechanisms recurring across multiple rejected/regressing candidates/rounds.

    A mechanism qualifies as a recurring poison pill (eligible to bypass single-candidate
    ``len(mechs) >= 3`` suppression) iff it has ZERO positive/adopted outcomes AND either:
    - appeared in >= 2 distinct negative candidates (``LOCAL_TO_HIDDEN_ILLUSION``,
      ``CONFIRMED_REGRESSION``, ``INEFFECTIVE_NOOP``; non-pruned, non-scissors, non-base-protected), OR
    - appeared in >= 1 negative candidate AND >= 1 additional unadopted/failing candidate from a
      distinct generation (with ``hidden_delta <= 0.002`` or local mirage ``local_uq_delta >= 0.010``).
    """

    parent_map = parent_mechs_by_digest or {}
    inferred_map = inferred_parents_by_digest or {}
    pos_mechs: set[str] = set()
    neg_cands_by_mech: dict[str, set[tuple[int, str]]] = {}
    unadopted_gens_by_mech: dict[str, set[int]] = {}
    for rec in attribution_records:
        gen = int(rec.get("generation") or 0)
        if up_to_generation is not None and gen > int(up_to_generation):
            continue
        if rec.get("timeout_contaminated"):
            continue
        verdict = str(rec.get("verdict") or "")
        cand_lbl = str(rec.get("label") or rec.get("name") or "")
        is_pruned = bool(rec.get("early_pruned") or str(rec.get("reason") or "") == "pruned_after_replicate_0")
        tags = (
            _tradeoff_diff_mechanisms(
                rec,
                parent_map,
                inferred_map,
                adopted_or_positive_digests=adopted_or_positive_digests,
            )
            if verdict in _PARENT_DIFF_VERDICTS
            else [str(t) for t in (rec.get("mechanism_tags") or ()) if str(t)]
        )
        tags = [
            t
            for t in tags
            if t
            and not is_engineering_ops_tag(t)
            and not _is_causal_invariant_accuracy_exempt(t, rec, target_mechs=tags)
        ]
        if not tags:
            continue
        if rec.get("adopted") or verdict in _POSITIVE_VERDICTS:
            pos_mechs.update(tags)
            continue
        if _has_positive_template_scissors(rec) or _has_non_incumbent_base_protection(rec):
            continue
        hd = finite_float(rec.get("hidden_delta"))
        luq = finite_float(rec.get("local_uq_delta"))
        if not is_pruned and verdict in _BAD_TRAILING_VERDICTS:
            for t in tags:
                neg_cands_by_mech.setdefault(t, set()).add((gen, cand_lbl))
                unadopted_gens_by_mech.setdefault(t, set()).add(gen)
        elif (hd is not None and hd <= 0.002) or (luq is not None and luq >= 0.010):
            for t in tags:
                unadopted_gens_by_mech.setdefault(t, set()).add(gen)
    recurring: set[str] = set()
    for mech, neg_set in neg_cands_by_mech.items():
        if mech in pos_mechs:
            continue
        if len(neg_set) >= 2 or (len(neg_set) >= 1 and len(unadopted_gens_by_mech.get(mech, ())) >= 2):
            recurring.add(mech)
    return recurring


def _synthesize_deterministic_entries(
    attribution_records: Sequence[Mapping[str, Any]],
    *,
    trunk_digests: set[str],
    inherited: bool = False,
    parent_mechs_by_digest: Mapping[str, set[str]] | None = None,
    inferred_parents_by_digest: Mapping[str, str] | None = None,
    adopted_or_positive_digests: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically fold attribution records into lifecycle-managed Playbook entries by mechanism."""

    mech_labels, mech_to_dim = _mechanism_maps()
    parent_map = (
        parent_mechs_by_digest
        if parent_mechs_by_digest is not None
        else _parent_mechanisms_by_digest(attribution_records)
    )
    inferred_map = inferred_parents_by_digest if inferred_parents_by_digest is not None else {}
    good_digests = (
        adopted_or_positive_digests
        if adopted_or_positive_digests is not None
        else _adopted_or_positive_digests(attribution_records, trunk_digests=trunk_digests)
    )
    recurring_poison = _recurring_poison_mechanisms(
        attribution_records,
        parent_mechs_by_digest=parent_map,
        inferred_parents_by_digest=inferred_map,
        adopted_or_positive_digests=good_digests,
    )
    buckets: dict[str, list[Mapping[str, Any]]] = {}
    tags_by_rec_id: dict[int, list[str]] = {}
    for rec in attribution_records:
        if (
            rec.get("early_pruned")
            or rec.get("timeout_contaminated")
            or str(rec.get("reason") or "") == "pruned_after_replicate_0"
        ):
            continue
        tags_for_rec = (
            _tradeoff_diff_mechanisms(
                rec,
                parent_map,
                inferred_map,
                adopted_or_positive_digests=good_digests,
            )
            if str(rec.get("verdict") or "") in _PARENT_DIFF_VERDICTS
            else [str(t) for t in (rec.get("mechanism_tags") or ()) if str(t)]
        )
        tags_by_rec_id[id(rec)] = tags_for_rec
        for tag in tags_for_rec:
            buckets.setdefault(tag, []).append(rec)

    entries: list[dict[str, Any]] = []
    for mech_id, raw_recs in sorted(buckets.items()):
        recs = sorted(
            raw_recs,
            key=lambda r: (int(r.get("generation") or 0), str(r.get("label") or r.get("name") or "")),
        )
        # Track per-generation adoption & positive outcomes for unadopted mechanism cooldown.
        # Only consecutive prior unadopted POSITIVE generations trigger cooldown (never regressions/noops,
        # and never once the mechanism is adopted on the incumbent trunk).
        will_adopt_on_trunk = any(
            bool(rec.get("adopted")) and str(rec.get("digest") or "") in trunk_digests
            for rec in recs
        )
        by_gen_adopted: dict[int, bool] = {}
        by_gen_positive: dict[int, bool] = {}
        for rec in recs:
            g_r = int(rec.get("generation") or 0)
            by_gen_adopted[g_r] = bool(by_gen_adopted.get(g_r, False) or bool(rec.get("adopted")))
            is_pos_r = str(rec.get("verdict") or "") in _POSITIVE_VERDICTS
            by_gen_positive[g_r] = bool(by_gen_positive.get(g_r, False) or is_pos_r)
        sorted_gen_outcomes = [
            (g_r, by_gen_adopted[g_r], by_gen_positive[g_r]) for g_r in sorted(by_gen_adopted)
        ]

        def _in_unadopted_cooldown_at(
            gen_now: int,
            _outcomes: Sequence[tuple[int, bool, bool]] = sorted_gen_outcomes,
            _adopted_trunk: bool = will_adopt_on_trunk,
        ) -> bool:
            if _adopted_trunk:
                return False
            streak = 0
            for g_prev, adopted_flag, pos_flag in _outcomes:
                if g_prev >= gen_now:
                    break
                if adopted_flag:
                    streak = 0
                elif pos_flag:
                    streak += 1
                else:
                    streak = 0
            return streak >= MECHANISM_UNADOPTED_COOLDOWN_ROUNDS

        helpful = harmful = neutral = l2h_hits = l2h_total = illusions = refutable_illusions = 0
        sig_refutable_illusions = 0
        noops = tradeoffs = pos_tradeoffs = non_mismatch_harmful = 0
        cooldown_suppressed = 0
        causal_exempt_count = 0
        severe_unconfounded = False
        adopted_on_trunk = False
        adopted_gens: list[int] = []
        supporting_gens: set[int] = set()
        h_effects: dict[int | str, list[float]] = {}
        g_effects: dict[str, list[float]] = {}
        refs: list[dict[str, Any]] = []
        recent_outcomes: list[str] = []

        for rec in recs:
            verdict = str(rec.get("verdict") or VERDICT_INCONCLUSIVE_NOISE)
            hd = float(rec.get("hidden_delta") or 0.0)
            ld = finite_float(rec.get("local_uq_delta"))
            gen = int(rec.get("generation") or 0)
            rec_tags = tags_by_rec_id.get(id(rec), [])
            is_scissors = _has_positive_template_scissors(rec)
            is_base_protected = _has_non_incumbent_base_protection(rec)
            is_causal_exempt = _is_causal_invariant_accuracy_exempt(mech_id, rec, target_mechs=rec_tags)
            causal_exempt_non_pos = bool(
                is_causal_exempt
                and (
                    verdict in _BAD_TRAILING_VERDICTS
                    or (verdict == VERDICT_TRADE_OFF_SPECIALIST and hd <= 0.0)
                )
            )
            bhd = finite_float(rec.get("base_hidden_delta"))
            unadopted_failed_loses = bool(rec.get("base_unadopted_failed") and hd <= 0.0)
            cmp_hd = hd if unadopted_failed_loses else (bhd if bhd is not None else hd)
            if (
                ld is not None
                and abs(ld) >= 0.001
                and not rec.get("local_baseline_mismatch")
                and not is_scissors
                and not (is_base_protected and cmp_hd <= 0.0)
                and not causal_exempt_non_pos
            ):
                l2h_total += 1
                if (ld > 0 and cmp_hd > 0) or (ld < 0 and cmp_hd < 0):
                    l2h_hits += 1
            if verdict in _POSITIVE_VERDICTS:
                if (
                    not rec.get("adopted")
                    and not adopted_on_trunk
                    and not will_adopt_on_trunk
                    and _in_unadopted_cooldown_at(gen)
                ):
                    neutral += 1
                    cooldown_suppressed += 1
                    recent_outcomes.append("cooldown")
                else:
                    helpful += 1
                    supporting_gens.add(gen)
                    recent_outcomes.append("pos")
            elif verdict in _NEGATIVE_VERDICTS:
                if is_scissors or is_base_protected or is_causal_exempt or _is_pareto_structural_candidate(rec):
                    neutral += 1
                    if is_causal_exempt:
                        causal_exempt_count += 1
                    recent_outcomes.append("noise")
                else:
                    harmful += 1
                    recent_outcomes.append("neg")
                    non_refutable = _is_non_refutable_single_candidate(
                        rec,
                        target_mechs=rec_tags,
                        verdict=verdict,
                        recurring_poison_mechs=recurring_poison,
                        mech_id=mech_id,
                    )
                    if not rec.get("local_baseline_mismatch"):
                        non_mismatch_harmful += 1
                    if verdict == VERDICT_LOCAL_TO_HIDDEN_ILLUSION:
                        illusions += 1
                        if not non_refutable:
                            refutable_illusions += 1
                            if not _record_ci_crosses_zero(rec):
                                sig_refutable_illusions += 1
                    if cmp_hd <= -0.005 and not rec.get("confounded") and not non_refutable:
                        severe_unconfounded = True
            elif verdict == VERDICT_INEFFECTIVE_NOOP:
                neutral += 1
                if _is_pareto_structural_candidate(rec):
                    recent_outcomes.append("noise")
                elif is_causal_exempt:
                    causal_exempt_count += 1
                    recent_outcomes.append("noise")
                else:
                    noops += 1
                    recent_outcomes.append("noop")
            elif verdict == VERDICT_TRADE_OFF_SPECIALIST:
                if causal_exempt_non_pos:
                    neutral += 1
                    causal_exempt_count += 1
                    recent_outcomes.append("noise")
                else:
                    tradeoffs += 1
                    if hd > 0.002:
                        pos_tradeoffs += 1
                    recent_outcomes.append("tradeoff")
            else:
                neutral += 1
                recent_outcomes.append("noise")

            if rec.get("adopted") and str(rec.get("digest") or "") in trunk_digests:
                adopted_on_trunk = True
                adopted_gens.append(gen)

            bdef = finite_float(rec.get("base_deficit"))
            if bdef is None and bhd is not None:
                bdef = hd - bhd
            shifted_non_inc = bool(
                bhd is not None and is_base_protected and hd <= 0.0 and bdef is not None and bdef < -0.001
            )
            if not shifted_non_inc and not causal_exempt_non_pos:
                for h, hv in (rec.get("horizons") or {}).items():
                    is_int_h = (isinstance(h, int) and not isinstance(h, bool)) or str(h).isdigit()
                    hk: int | str = int(h) if is_int_h else str(h)
                    h_effects.setdefault(hk, []).append(float(hv))
            rec_base_groups = rec.get("base_groups") if isinstance(rec.get("base_groups"), Mapping) else None
            rec_base_groups_ok = bool(rec.get("base_groups_reliable", True))
            if not causal_exempt_non_pos:
                if shifted_non_inc and rec_base_groups and rec_base_groups_ok:
                    for g, gv in rec_base_groups.items():
                        g_effects.setdefault(str(g), []).append(float(gv))
                elif not shifted_non_inc:
                    for g, gv in (rec.get("groups") or {}).items():
                        g_effects.setdefault(str(g), []).append(float(gv))
            ref_item: dict[str, Any] = {
                "gen": gen,
                "cand": str(rec.get("label") or rec.get("name") or ""),
                "verdict": verdict,
                "delta": round(hd, 4),
                "incumbent_delta": round(hd, 4),
                "attr_delta": round(cmp_hd, 4),
            }
            if bhd is not None:
                b_lbl_ref = str(rec.get("base_label") or "base")
                b_sc_ref = str(rec.get("base_hidden_scale") or "")
                ref_item["ref_baseline"] = f"base:{b_lbl_ref}" + (f"({b_sc_ref})" if b_sc_ref else "")
            else:
                ref_item["ref_baseline"] = "incumbent"
            refs.append(ref_item)

        last_adopted_gen = max(adopted_gens) if adopted_gens else -1
        # Use >= (not >) so same-round adoption + regression on the same mechanism (e.g. Run 4 G6:
        # g6a adopted while g6b regressed) resolves to contested/regime_boundary rather than absorbed.
        post_adopt_failures = sum(
            1 for r in recs
            if int(r.get("generation") or 0) >= last_adopted_gen
            and not r.get("adopted")
            and r.get("verdict") in _NEGATIVE_VERDICTS
            and not _has_positive_template_scissors(r)
            and not _has_non_incumbent_base_protection(r)
            and not _is_causal_invariant_accuracy_exempt(
                mech_id, r, target_mechs=tags_by_rec_id.get(id(r))
            )
        )
        post_adopt_micro = sum(
            1 for r in recs
            if int(r.get("generation") or 0) > last_adopted_gen
            and r.get("verdict") == VERDICT_CONFIRMED_MICRO_STEP
        )
        trailing_two_bad = len(recent_outcomes) >= 2 and all(o in ("neg", "noop") for o in recent_outcomes[-2:])

        h_avg = _summarize_dim_effects(h_effects)
        g_avg = _summarize_dim_effects(g_effects)
        pos_h = [f"h={k}({v:+.3f})" for k, v in h_avg.items() if v >= 0.002]
        neg_h = [f"h={k}({v:+.3f})" for k, v in h_avg.items() if v <= -0.0015]
        pos_g = [f"{k}({v:+.3f})" for k, v in g_avg.items() if v >= 0.002]
        neg_g = [f"{k}({v:+.3f})" for k, v in g_avg.items() if v <= -0.0015]
        has_dim_split = bool((pos_h and neg_h) or (pos_g and neg_g))

        # Permanent overfit_trap lockout requires statistical significance (not ci_crosses_zero)
        # OR >= 2 consistent refutable illusion trials, plus local->hidden agreement <= 50% and
        # refutable illusions outnumbering positive hidden-gain trade-off specialists.
        genuine_overfit_trap = (
            (sig_refutable_illusions >= 1 or refutable_illusions >= 2)
            and helpful == 0
            and illusions > pos_tradeoffs
            and (l2h_total == 0 or (l2h_hits / l2h_total) <= 0.5)
        )

        human = mech_labels.get(mech_id, mech_id)
        dim = mech_to_dim.get(mech_id, "residual_dynamics")

        if is_engineering_ops_tag(mech_id):
            if adopted_on_trunk:
                status = "absorbed_in_incumbent"
                category = "engineering_ops"
                condition = "工程提速/缓存优化已合入当前在任版本主干（与精度归因隔离）"
                guidance = "纯工程/运行时优化已生效，勿重复实现；不得因捆绑建模实验的精度波动误判为死路或边界冲突。"
            else:
                status = "provisional"
                category = "engineering_ops"
                condition = "工程提速/缓存/向量化优化标签（按设计免于精度证伪或工况边界归责）"
                guidance = "仅以运行时耗时与数值等价性评估该工程优化，勿因同批建模改动波动而否决。"
            inherited_from_status = None
            if inherited:
                inherited_from_status = status
                status = "inherited_provisional"
                condition = f"[跨运行继承·待本运行复核] {condition}"
            entry_obj = {
                "id": f"exp-{mech_id}",
                "mechanism_id": mech_id,
                "category": category,
                "title": human,
                "condition": condition,
                "guidance": guidance,
                "mechanism_tags": [mech_id],
                "dimensions": [dim],
                "status": status,
                "helpful_count": helpful,
                "harmful_count": 0,
                "neutral_count": neutral + harmful + tradeoffs,
                "local_to_hidden_hits": l2h_hits,
                "local_to_hidden_total": l2h_total,
                "horizon_effects": {},
                "group_effects": {},
                "evidence_refs": refs[-6:],
                "last_updated_gen": max((int(r["gen"]) for r in refs), default=0),
                "source": "inherited" if inherited else "deterministic",
            }
            if inherited_from_status is not None:
                entry_obj["inherited_from_status"] = inherited_from_status
            entries.append(entry_obj)
            continue

        active_cooldown = cooldown_suppressed > 0 and not adopted_on_trunk
        if adopted_on_trunk and post_adopt_failures == 0 and not has_dim_split and post_adopt_micro == 0:
            status = "absorbed_in_incumbent"
            category = "confirmed_mechanism"
            condition = "该机制核心改动已合入当前在任版本主干"
            guidance = "勿重复实现相同改动；仅在具备新正交证据时考虑扩展其适用时距或模型族。"
        elif genuine_overfit_trap:
            status = "refuted"
            category = "overfit_trap"
            condition = f"本地→隐藏期同号率 {l2h_hits}/{l2h_total}（出现 {illusions} 次显著反转）"
            guidance = "本地短期窗口改善极易在隐藏期反转；严禁仅凭单折本地增益提交，须双折+强正则验证。"
        elif has_dim_split or (helpful >= 1 and harmful >= 1) or (tradeoffs >= 1 and helpful == 0):
            status = "contested"
            category = "regime_boundary"
            cond_bits: list[str] = []
            if pos_h and neg_h:
                cond_bits.append(f"时距边界：正向 {', '.join(pos_h)} vs 负向 {', '.join(neg_h)}")
            if pos_g and neg_g:
                cond_bits.append(f"分组边界：正向 {', '.join(pos_g)} vs 负向 {', '.join(neg_g)}")
            if not cond_bits:
                if pos_h or pos_g:
                    pos_summary = ", ".join(pos_h or pos_g)
                    cond_bits.append(f"单任务波动分化（均值均为正：{pos_summary}，需收敛单任务尾损）")
                elif neg_h or neg_g:
                    neg_summary = ", ".join(neg_h or neg_g)
                    cond_bits.append(f"偏负分化（负向 {neg_summary}）")
            if helpful >= 1 and harmful >= 1:
                cond_bits.append(f"正向 {helpful} 次 vs 负向/反转 {harmful} 次（扩展适用范围易退化）")
            elif pos_tradeoffs >= 1 and illusions >= 1:
                cond_bits.append(f"正向权衡 {pos_tradeoffs} 次 vs 局部反转 {illusions} 次（需收敛尾部失控任务）")
            condition = "；".join(cond_bits) or "不同时距或数据组表现方向相反"
            guidance = "切忌全局无条件替换；按正向时距/工况做显式分流或条件门控隔离。"
        elif helpful >= 1 and trailing_two_bad and not adopted_on_trunk:
            status = "deprecated"
            category = "dead_end"
            condition = "早期有正向记录，但最近连续 2 次独立验证均退化或无效果"
            guidance = "该方向边际收益已枯竭，自动清退活跃建议区；转向其他正交维度。"
        elif (
            non_mismatch_harmful >= 2
            or (harmful >= 1 and severe_unconfounded)
            or noops >= 2
        ) and helpful == 0:
            status = "refuted"
            category = "dead_end"
            condition = f"累计负向/空改 {harmful + noops} 次、零正向兑现"
            guidance = "已证伪或无效方向；如确需重探，必须在提案 falsification 中写明打破了哪条旧边界条件。"
        elif helpful >= 2 and len(supporting_gens) >= 2 and harmful == 0 and not active_cooldown:
            status = "confirmed"
            category = "harness_ops" if mech_id == "harness_workflow_prose" else "confirmed_mechanism"
            condition = (
                f"多代隐藏期独立同向兑现（{helpful} 正 / {len(supporting_gens)} 代 / 0 负"
                + ("；主干已含初版，且有更新正向微步待叠加" if adopted_on_trunk else "")
                + "）"
            )
            guidance = f"优先在 {', '.join(pos_h) or '全时距'} 上保留或与其他微步踏脚石正交叠加。"
        elif helpful >= 1 and harmful == 0:
            status = "provisional"
            category = "harness_ops" if mech_id == "harness_workflow_prose" else "confirmed_mechanism"
            if active_cooldown:
                condition = (
                    f"连续 {MECHANISM_UNADOPTED_COOLDOWN_ROUNDS}+ 代未采纳，已触发冷却"
                    f"（已抑制 {cooldown_suppressed} 次未采纳正向累计）"
                )
                guidance = "该方向连续多代未跨过采纳门槛，已暂停自动推广；请与其他正交机制组合或转向盲区维度。"
            else:
                condition = (
                    "同代多候选隐藏期正向兑现（待跨代独立二次确认或与正交踏脚石叠加）"
                    if helpful >= 2
                    else "单次隐藏期正向兑现（待独立二次确认或与正交踏脚石叠加）"
                )
                guidance = "可作为踏脚石组合候选，优先与作用在不同时距/维度的正增益机制叠加。"
        else:
            status = "provisional"
            if is_causal_invariant_tag(mech_id) and causal_exempt_count > 0 and harmful == 0:
                category = "confirmed_mechanism"
                condition = (
                    "核心因果/物理合规不变量标签（反事实/主动控制探针零退化通过；"
                    "按设计免于同批模型/特征/制品改动带来的过拟合证伪归责）"
                )
                guidance = (
                    "保留该因果合规不变量约束；若同批候选隐藏期退化，请排查捆绑的模型族、特征或制品改动，"
                    "切勿因过拟合模型波及而废除因果不变量。"
                )
            else:
                if harmful > helpful:
                    category = "dead_end"
                elif mech_id == "harness_workflow_prose":
                    category = "harness_ops"
                else:
                    category = "confirmed_mechanism"
                condition = f"历史信号偏弱或混杂（正 {helpful} / 负 {harmful} / 中性 {neutral}）"
                guidance = "避免孤立微调，需通过单因子消融确认净贡献后再决定去留。"

        inherited_from_status: str | None = None
        if inherited:
            inherited_from_status = status
            status = "inherited_provisional"
            condition = f"[跨运行继承·待本运行复核] {condition}"

        entry_obj: dict[str, Any] = {
            "id": f"exp-{mech_id}",
            "mechanism_id": mech_id,
            "category": category,
            "title": human,
            "condition": condition,
            "guidance": guidance,
            "mechanism_tags": [mech_id],
            "dimensions": [dim],
            "status": status,
            "helpful_count": helpful,
            "harmful_count": harmful,
            "neutral_count": neutral,
            "local_to_hidden_hits": l2h_hits,
            "local_to_hidden_total": l2h_total,
            "horizon_effects": h_avg,
            "group_effects": g_avg,
            "evidence_refs": refs[-6:],
            "last_updated_gen": max((int(r["gen"]) for r in refs), default=0),
            "source": "inherited" if inherited else "deterministic",
            **(
                {"cooldown_suppressed": cooldown_suppressed, "cooldown_active": True}
                if active_cooldown
                else {}
            ),
        }
        if inherited_from_status is not None:
            entry_obj["inherited_from_status"] = inherited_from_status
        entries.append(entry_obj)
    return entries


def verify_playbook_delta(
    delta_ops: Sequence[Mapping[str, Any]],
    attribution_records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Host anti-hallucination verification gate for ACE incremental Playbook delta operations."""

    by_gen_cand: dict[tuple[int, str], Mapping[str, Any]] = {}
    by_label: dict[str, Mapping[str, Any]] = {}
    for rec in attribution_records:
        gen = int(rec.get("generation") or 0)
        name = str(rec.get("name") or "")
        label = str(rec.get("label") or f"g{gen}{name}")
        by_gen_cand[(gen, name)] = rec
        by_gen_cand[(gen, label)] = rec
        by_label[label] = rec

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for raw_op in delta_ops or ():
        if not isinstance(raw_op, Mapping):
            rejected.append({"op": raw_op, "reason": "non_mapping_op"})
            continue
        op_type = str(raw_op.get("op") or "").strip().upper()
        if op_type not in PLAYBOOK_OPS:
            rejected.append({"op": dict(raw_op), "reason": f"unknown_op:{op_type}"})
            continue
        eid = str(raw_op.get("id") or "").strip()
        if not eid:
            rejected.append({"op": dict(raw_op), "reason": "missing_id"})
            continue
        if op_type == "ADD" and not str(raw_op.get("title") or "").strip():
            rejected.append({"op": dict(raw_op), "reason": "missing_title"})
            continue
        if op_type == "MERGE":
            tgt = str(raw_op.get("target_id") or "").strip()
            if not tgt or tgt == eid:
                rejected.append({"op": dict(raw_op), "reason": "invalid_merge_target"})
                continue
        if op_type == "REFINE_CONDITION" and not (
            str(raw_op.get("condition") or "").strip() or str(raw_op.get("guidance") or "").strip()
        ):
            rejected.append({"op": dict(raw_op), "reason": "missing_refinement"})
            continue
        refs = raw_op.get("evidence_refs") or ()
        if not isinstance(refs, (list, tuple)):
            rejected.append({"op": dict(raw_op), "reason": "invalid_evidence_refs_type"})
            continue
        if op_type in ("SUPPORT", "REFUTE", "MARK_ABSORBED", "DEPRECATE") and not refs:
            rejected.append({"op": dict(raw_op), "reason": "missing_evidence_refs"})
            continue
        op_tags = [str(t) for t in (raw_op.get("mechanism_tags") or ()) if str(t).strip()]
        op_mech_ids = op_tags or [eid.removeprefix("exp-")]
        if (
            op_mech_ids
            and all(is_engineering_ops_tag(m) for m in op_mech_ids)
            and (
                op_type in ("REFUTE", "DEPRECATE")
                or (op_type == "REFINE_CONDITION" and str(raw_op.get("category") or "") == "regime_boundary")
            )
        ):
            rejected.append({
                "op": dict(raw_op),
                "reason": f"engineering_ops_exempt_from_accuracy_blame:{','.join(op_mech_ids)}",
            })
            continue
        bad_reason: str | None = None
        verified_refs: list[dict[str, Any]] = []
        seen_in_op: set[tuple[int, str]] = set()
        for ref in refs:
            if not isinstance(ref, Mapping):
                bad_reason = "invalid_evidence_ref_type"
                break
            gen = ref.get("gen")
            if isinstance(gen, bool):
                bad_reason = "invalid_gen_bool"
                break
            cand = str(ref.get("cand") or "").strip()
            matched = None
            if isinstance(gen, int) and cand:
                matched = by_gen_cand.get((gen, cand))
            elif gen is None and cand:
                matched = by_label.get(cand)
            if matched is None:
                bad_reason = f"unknown_evidence_ref:g{gen}:{cand}"
                break
            if "delta" in ref and ref.get("delta") is not None:
                claimed_delta = finite_float(ref.get("delta"))
                if claimed_delta is None:
                    bad_reason = f"invalid_delta:{ref.get('delta')!r}"
                    break
            else:
                claimed_delta = None
            actual_delta = float(matched["hidden_delta"])
            if claimed_delta is not None and abs(claimed_delta - actual_delta) > EVIDENCE_DELTA_TOL:
                bad_reason = f"delta_mismatch:{claimed_delta:+.4f}!={actual_delta:+.4f}"
                break
            claimed_verdict = str(ref.get("verdict") or "").strip()
            actual_verdict = str(matched.get("verdict") or "")
            if claimed_verdict and claimed_verdict != actual_verdict:
                bad_reason = f"verdict_mismatch:{claimed_verdict}!={actual_verdict}"
                break
            if op_type == "SUPPORT" and not (
                actual_verdict in _POSITIVE_VERDICTS
                or (actual_verdict == VERDICT_TRADE_OFF_SPECIALIST and actual_delta > 0.001)
            ):
                bad_reason = f"polarity_mismatch:SUPPORT_on_{actual_verdict or 'unknown'}"
                break
            if op_type in ("REFUTE", "DEPRECATE") and matched.get("timeout_contaminated"):
                bad_reason = f"timeout_contaminated_evidence:{matched.get('label')}"
                break
            if op_type in ("REFUTE", "DEPRECATE") and _has_positive_template_scissors(matched):
                bad_reason = f"template_positive_scissors_evidence:{matched.get('label')}"
                break
            if op_type in ("REFUTE", "DEPRECATE") and _has_non_incumbent_base_protection(matched):
                bad_reason = f"non_incumbent_base_improved_evidence:{matched.get('label')}"
                break
            if op_type in ("REFUTE", "DEPRECATE") and _is_pareto_structural_candidate(matched):
                bad_reason = f"pareto_structural_pass_evidence:{matched.get('label')}"
                break
            if (
                op_mech_ids
                and all(is_causal_invariant_tag(m) for m in op_mech_ids)
                and (
                    op_type in ("REFUTE", "DEPRECATE")
                    or (
                        op_type == "ADD"
                        and (
                            str(raw_op.get("category") or "") == "overfit_trap"
                            or str(raw_op.get("status") or "") == "refuted"
                        )
                    )
                )
                and all(_is_causal_invariant_accuracy_exempt(m, matched) for m in op_mech_ids)
            ):
                bad_reason = (
                    f"causal_invariant_exempt_from_accuracy_blame:"
                    f"{','.join(op_mech_ids)}:{matched.get('label')}"
                )
                break
            if op_type in ("REFUTE", "DEPRECATE") and (
                matched.get("early_pruned") or str(matched.get("reason") or "") == "pruned_after_replicate_0"
            ):
                bad_reason = f"early_pruned_evidence:{matched.get('label')}"
                break
            if op_type in ("REFUTE", "DEPRECATE") and not (
                actual_verdict in _BAD_TRAILING_VERDICTS or actual_delta <= 0.0
            ):
                bad_reason = f"polarity_mismatch:{op_type}_on_{actual_verdict or 'unknown'}"
                break
            if op_type == "MARK_ABSORBED" and not matched.get("adopted"):
                bad_reason = f"not_adopted:{matched.get('label')}"
                break
            ref_key = (int(matched["generation"]), str(matched["label"]))
            if ref_key in seen_in_op:
                continue
            seen_in_op.add(ref_key)
            matched_bhd = finite_float(matched.get("base_hidden_delta"))
            matched_attr = matched_bhd if matched_bhd is not None else actual_delta
            if matched_bhd is not None:
                m_blbl = str(matched.get("base_label") or "base")
                m_bsc = str(matched.get("base_hidden_scale") or "")
                m_ref_base = f"base:{m_blbl}" + (f"({m_bsc})" if m_bsc else "")
            else:
                m_ref_base = "incumbent"
            verified_refs.append({
                "gen": ref_key[0],
                "cand": ref_key[1],
                "verdict": actual_verdict,
                "delta": round(actual_delta, 4),
                "incumbent_delta": round(actual_delta, 4),
                "attr_delta": round(matched_attr, 4),
                "ref_baseline": str(ref.get("ref_baseline") or m_ref_base),
            })
        if bad_reason is not None:
            rejected.append({"op": dict(raw_op), "reason": bad_reason})
            continue
        clean = dict(raw_op)
        clean["op"] = op_type
        if verified_refs:
            clean["evidence_refs"] = verified_refs
        accepted.append(clean)
    return accepted, rejected


def apply_playbook_deltas(
    base_entries: Sequence[Mapping[str, Any]],
    delta_events: Sequence[Mapping[str, Any]],
    attribution_records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Apply host-verified incremental ACE delta operations onto base Playbook entries (never full rewrite)."""

    mech_labels, mech_to_dim = _mechanism_maps()
    by_id: dict[str, dict[str, Any]] = {}
    seen_refs_by_id: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}
    for e in base_entries:
        if not isinstance(e, Mapping) or not e.get("id"):
            continue
        eid0 = str(e["id"])
        copied = dict(e)
        copied["evidence_refs"] = list(e.get("evidence_refs") or ())
        copied["mechanism_tags"] = list(e.get("mechanism_tags") or ())
        copied["dimensions"] = list(e.get("dimensions") or ())
        by_id[eid0] = copied
        seen_map: dict[tuple[int, str], dict[str, Any]] = {}
        for r in copied["evidence_refs"]:
            if isinstance(r, Mapping):
                seen_map.setdefault((int(r.get("gen") or 0), str(r.get("cand") or "")), dict(r))
        seen_refs_by_id[eid0] = seen_map
    records_by_key: dict[tuple[int, str], Mapping[str, Any]] = {}
    adopted_ref_keys: set[tuple[int, str]] = set()
    for r in attribution_records:
        if not isinstance(r, Mapping):
            continue
        rgen = int(r.get("generation") or 0)
        rlbl = str(r.get("label") or f"g{rgen}{r.get('name') or ''}")
        records_by_key[(rgen, rlbl)] = r
        if r.get("name"):
            records_by_key[(rgen, str(r["name"]))] = r
        if r.get("adopted"):
            adopted_ref_keys.add((rgen, rlbl))
    rejected_total = 0

    def _make_entry(
        eid: str, op: Mapping[str, Any], gen: int, source: str, *, refs_init: list[dict[str, Any]]
    ) -> dict[str, Any]:
        refs_clean = _dedup_refs(refs_init)
        cat = str(op.get("category") or "confirmed_mechanism")
        if cat not in PLAYBOOK_CATEGORIES:
            cat = "confirmed_mechanism"
        st = str(op.get("status") or "provisional")
        if st not in PLAYBOOK_STATUSES:
            st = "provisional"
        tags = [str(t) for t in (op.get("mechanism_tags") or ()) if str(t).strip()]
        mech_id = tags[0] if tags else eid.removeprefix("exp-")
        if not tags and mech_id:
            tags = [mech_id]
        dims = list(dict.fromkeys(mech_to_dim.get(t, "residual_dynamics") for t in tags)) or ["residual_dynamics"]
        rs = _ref_stats(refs_clean, records_by_key=records_by_key, mech_id=mech_id)
        has_adopted_ref = any(
            (int(r.get("gen") or 0), str(r.get("cand") or "")) in adopted_ref_keys for r in refs_clean
        )
        if cat == "overfit_trap":
            if rs["illusions"] == 0:
                cat = "dead_end"
            elif rs["pos"] > 0:
                cat = "regime_boundary"
        if st == "confirmed":
            if rs["pos"] < 2 or rs["pos_gens"] < 2 or rs["neg"] > 0:
                st = "provisional"
        elif st == "refuted":
            if not (
                rs["pos"] == 0
                and (
                    rs["neg"] >= 2
                    or rs["noops"] >= 2
                    or (cat == "overfit_trap" and (rs["sig_illusions"] >= 1 or rs["illusions"] >= 2))
                    or (rs["neg"] >= 1 and rs["severe_reg"])
                )
            ):
                st = "provisional"
        elif st == "absorbed_in_incumbent":
            if not (has_adopted_ref and rs["neg"] == 0):
                st = "provisional"
            elif cat != "harness_ops":
                cat = "confirmed_mechanism"
        elif st == "contested":
            if not ((rs["pos"] >= 1 and rs["neg"] >= 1) or rs["tradeoffs"] >= 1):
                st = "provisional"
        elif st == "deprecated":
            if not (rs["pos"] >= 1 and rs["trailing_two_bad"] and not has_adopted_ref):
                st = "provisional"
        elif st == "inherited_provisional":
            if source != "inherited":
                st = "provisional"
        elif st != "provisional":
            st = "provisional"
        return {
            "id": eid,
            "mechanism_id": mech_id,
            "category": cat,
            "title": _clip(str(op.get("title") or mech_labels.get(mech_id, eid)), 120),
            "condition": _clip(str(op.get("condition") or ""), 240),
            "guidance": _clip(str(op.get("guidance") or ""), 300),
            "mechanism_tags": tags,
            "dimensions": dims,
            "status": st,
            "helpful_count": rs["pos"],
            "harmful_count": rs["neg"],
            "neutral_count": max(0, len(refs_clean) - rs["pos"] - rs["neg"] - rs["tradeoffs"]),
            "local_to_hidden_hits": 0,
            "local_to_hidden_total": 0,
            "horizon_effects": {},
            "group_effects": {},
            "evidence_refs": refs_clean[-8:],
            "last_updated_gen": gen,
            "source": source,
        }

    for event in delta_events or ():
        if not isinstance(event, Mapping):
            continue
        ops = event.get("ops") or ()
        gen = int(event.get("generation") or 0)
        source = str(event.get("source") or "curated")
        accepted, rejected = verify_playbook_delta(ops, attribution_records)
        rejected_total += len(rejected)
        for op in accepted:
            kind = op["op"]
            eid = str(op.get("id") or "").strip()
            if kind == "ADD":
                if not eid or eid in by_id:
                    continue
                init_refs = _dedup_refs(list(op.get("evidence_refs") or ()))
                by_id[eid] = _make_entry(eid, op, gen, source, refs_init=init_refs)
                seen_refs_by_id[eid] = {(int(r.get("gen") or 0), str(r.get("cand") or "")): dict(r) for r in init_refs}
                continue
            if kind == "MERGE":
                target_id = str(op.get("target_id") or "").strip()
                if eid in by_id and target_id and target_id in by_id and target_id != eid:
                    entry, tgt = by_id[eid], by_id[target_id]
                    tgt_seen = seen_refs_by_id.setdefault(target_id, {})
                    src_seen = seen_refs_by_id.get(eid) or {
                        (int(r.get("gen") or 0), str(r.get("cand") or "")): dict(r)
                        for r in (entry.get("evidence_refs") or ())
                        if isinstance(r, Mapping)
                    }
                    overlap_refs: list[dict[str, Any]] = []
                    extra_refs: list[dict[str, Any]] = []
                    for rk, r in src_seen.items():
                        if rk in tgt_seen:
                            overlap_refs.append(r)
                        else:
                            tgt_seen[rk] = dict(r)
                            extra_refs.append(dict(r))
                    ov = _ref_stats(overlap_refs, records_by_key=records_by_key)
                    ov_neu = max(0, len(overlap_refs) - ov["pos"] - ov["neg"] - ov["tradeoffs"])
                    tgt["helpful_count"] = int(tgt.get("helpful_count") or 0) + max(
                        0, int(entry.get("helpful_count") or 0) - ov["pos"]
                    )
                    tgt["harmful_count"] = int(tgt.get("harmful_count") or 0) + max(
                        0, int(entry.get("harmful_count") or 0) - ov["neg"]
                    )
                    tgt["neutral_count"] = int(tgt.get("neutral_count") or 0) + max(
                        0, int(entry.get("neutral_count") or 0) - ov_neu
                    )
                    direct_extra: list[dict[str, Any]] = []
                    for r in op.get("evidence_refs") or ():
                        rk = (int(r.get("gen") or 0), str(r.get("cand") or ""))
                        if rk in tgt_seen:
                            continue
                        tgt_seen[rk] = dict(r)
                        direct_extra.append(dict(r))
                    tgt_mech_id = str(
                        tgt.get("mechanism_id") or str(tgt.get("id") or "").removeprefix("exp-")
                    )
                    if direct_extra:
                        ds = _ref_stats(direct_extra, records_by_key=records_by_key, mech_id=tgt_mech_id)
                        tgt["helpful_count"] = int(tgt.get("helpful_count") or 0) + ds["pos"]
                        tgt["harmful_count"] = int(tgt.get("harmful_count") or 0) + ds["neg"]
                        tgt["neutral_count"] = int(tgt.get("neutral_count") or 0) + max(
                            0, len(direct_extra) - ds["pos"] - ds["neg"] - ds["tradeoffs"]
                        )
                        extra_refs.extend(direct_extra)
                    if extra_refs:
                        tgt["evidence_refs"] = (list(tgt.get("evidence_refs") or ()) + extra_refs)[-8:]
                    tgt["mechanism_tags"] = list(dict.fromkeys([
                        *(tgt.get("mechanism_tags") or ()), *(entry.get("mechanism_tags") or ()),
                    ]))
                    tgt["dimensions"] = list(dict.fromkeys([
                        *(tgt.get("dimensions") or ()), *(entry.get("dimensions") or ()),
                    ]))
                    src_cond = str(entry.get("condition") or "").strip()
                    tgt_cond = str(tgt.get("condition") or "").strip()
                    if src_cond:
                        if not tgt_cond or tgt_cond in src_cond:
                            tgt["condition"] = src_cond
                        elif src_cond not in tgt_cond:
                            tgt["condition"] = _clip(f"{tgt_cond}；{src_cond}", 240)
                    if not str(tgt.get("guidance") or "").strip() and str(entry.get("guidance") or "").strip():
                        tgt["guidance"] = _clip(str(entry["guidance"]), 300)
                    tgt["last_updated_gen"] = max(
                        int(tgt.get("last_updated_gen") or 0), int(entry.get("last_updated_gen") or 0), gen
                    )
                    ms = _ref_stats(
                        list(tgt_seen.values()), records_by_key=records_by_key, mech_id=tgt_mech_id
                    )
                    m_help = int(tgt.get("helpful_count") or 0)
                    m_harm = int(tgt.get("harmful_count") or 0)
                    m_neu = int(tgt.get("neutral_count") or 0)
                    m_illusion = (
                        tgt.get("category") == "overfit_trap"
                        or entry.get("category") == "overfit_trap"
                        or ms["sig_illusions"] >= 1
                        or ms["illusions"] >= 2
                    )
                    m_tradeoff = (
                        tgt.get("status") == "contested"
                        or entry.get("status") == "contested"
                        or ms["tradeoffs"] > 0
                    )
                    m_absorbed = (
                        tgt.get("status") == "absorbed_in_incumbent"
                        or entry.get("status") == "absorbed_in_incumbent"
                    )
                    m_enough_noops = ms["noops"] >= 2 or (ms["noise"] == 0 and m_neu >= 2 and ms["noops"] >= 1)
                    if m_illusion and m_help == 0 and m_harm >= 1:
                        tgt["status"], tgt["category"] = "refuted", "overfit_trap"
                    elif (m_help >= 1 and m_harm >= 1) or (m_tradeoff and m_help == 0):
                        tgt["status"], tgt["category"] = "contested", "regime_boundary"
                    elif m_absorbed and m_harm == 0:
                        tgt["status"] = "absorbed_in_incumbent"
                        if tgt.get("category") != "harness_ops":
                            tgt["category"] = "confirmed_mechanism"
                    elif m_help == 0 and (m_harm >= 2 or (m_harm >= 1 and ms["severe_reg"]) or m_enough_noops):
                        tgt["status"] = "refuted"
                        if tgt.get("category") != "overfit_trap":
                            tgt["category"] = "dead_end"
                    elif m_help >= 2 and ms["pos_gens"] >= 2 and m_harm == 0 and tgt.get("status") in (
                        "provisional", "inherited_provisional", "confirmed"
                    ):
                        tgt["status"] = "confirmed"
                    by_id.pop(eid, None)
                    seen_refs_by_id.pop(eid, None)
                continue
            if eid not in by_id:
                if kind in ("SUPPORT", "REFUTE", "MARK_ABSORBED", "REFINE_CONDITION") and (
                    op.get("title") or op.get("mechanism_tags")
                ):
                    by_id[eid] = _make_entry(eid, op, gen, source, refs_init=[])
                    seen_refs_by_id[eid] = {}
                else:
                    continue
            entry = by_id[eid]
            existing_refs = list(entry.get("evidence_refs") or ())
            entry_seen = seen_refs_by_id.setdefault(
                eid,
                {(int(r.get("gen") or 0), str(r.get("cand") or "")): dict(r) for r in existing_refs},
            )
            new_refs: list[dict[str, Any]] = []
            for r in op.get("evidence_refs") or ():
                rk = (int(r.get("gen") or 0), str(r.get("cand") or ""))
                if rk in entry_seen:
                    continue
                rec_copy = dict(r)
                entry_seen[rk] = rec_copy
                new_refs.append(rec_copy)
            if new_refs:
                entry["evidence_refs"] = (existing_refs + new_refs)[-8:]
            entry_mech_id = str(entry.get("mechanism_id") or eid.removeprefix("exp-"))
            all_rs = _ref_stats(
                list(entry_seen.values()), records_by_key=records_by_key, mech_id=entry_mech_id
            )
            new_rs = _ref_stats(new_refs, records_by_key=records_by_key, mech_id=entry_mech_id)

            def _record_non_positive(target: dict[str, Any] = entry, stats: dict[str, Any] = new_rs) -> None:
                if stats["neg"]:
                    target["harmful_count"] = int(target.get("harmful_count") or 0) + stats["neg"]
                if stats["noops"] + stats["noise"]:
                    target["neutral_count"] = (
                        int(target.get("neutral_count") or 0) + stats["noops"] + stats["noise"]
                    )

            if kind == "SUPPORT":
                if new_refs:
                    entry["helpful_count"] = int(entry.get("helpful_count") or 0) + len(new_refs)
                help_cnt = int(entry.get("helpful_count") or 0)
                harm_cnt = int(entry.get("harmful_count") or 0)
                if harm_cnt > 0 and help_cnt >= 1 and new_refs:
                    entry["status"], entry["category"] = "contested", "regime_boundary"
                elif harm_cnt == 0 and help_cnt >= 2 and all_rs["pos_gens"] >= 2 and (
                    entry.get("status") in ("provisional", "inherited_provisional")
                    or (
                        entry.get("status") == "absorbed_in_incumbent"
                        and any(int(r.get("gen") or 0) > int(entry.get("last_updated_gen") or 0) for r in new_refs)
                    )
                ):
                    entry["status"] = "confirmed"
            elif kind == "REFUTE":
                if new_refs:
                    _record_non_positive()
                    if new_rs["sig_illusions"] >= 1 or all_rs["illusions"] >= 2:
                        entry["category"] = "overfit_trap"
                harm_cnt = int(entry.get("harmful_count") or 0)
                neu_cnt = int(entry.get("neutral_count") or 0)
                help_cnt = int(entry.get("helpful_count") or 0)
                enough_noops = all_rs["noops"] >= 2 or (
                    all_rs["noise"] == 0 and neu_cnt >= 2 and (all_rs["noops"] >= 1 or new_rs["noops"] >= 1)
                )
                sig_overfit = entry.get("category") == "overfit_trap" and (
                    all_rs["sig_illusions"] >= 1 or all_rs["illusions"] >= 2
                )
                if help_cnt == 0 and (
                    harm_cnt >= 2
                    or (sig_overfit and harm_cnt >= 1)
                    or (harm_cnt >= 1 and all_rs["severe_reg"])
                    or enough_noops
                ):
                    entry["status"] = "refuted"
                    if entry.get("category") != "overfit_trap":
                        entry["category"] = "dead_end"
                elif help_cnt == 0 and new_rs["tradeoffs"] and entry.get("category") != "overfit_trap":
                    entry["status"], entry["category"] = "contested", "regime_boundary"
                elif help_cnt > 0 and new_refs:
                    if harm_cnt >= 1 or new_rs["tradeoffs"]:
                        entry["status"], entry["category"] = "contested", "regime_boundary"
                    elif all_rs["trailing_two_bad"] and entry.get("status") != "absorbed_in_incumbent":
                        entry["status"], entry["category"] = "deprecated", "dead_end"
            elif kind == "REFINE_CONDITION":
                if new_refs:
                    if new_rs["pos"]:
                        entry["helpful_count"] = int(entry.get("helpful_count") or 0) + new_rs["pos"]
                    _record_non_positive()
                if op.get("condition"):
                    new_cond = _clip(str(op["condition"]), 240)
                    old_cond = str(entry.get("condition") or "").strip()
                    if not old_cond or new_cond in old_cond:
                        entry["condition"] = old_cond or new_cond
                    elif old_cond in new_cond:
                        entry["condition"] = new_cond
                    else:
                        entry["condition"] = _clip(f"{old_cond}；{new_cond}", 240)
                if op.get("guidance"):
                    entry["guidance"] = _clip(str(op["guidance"]), 300)
                mixed_pos_neg = (
                    (int(entry.get("helpful_count") or 0) >= 1 and int(entry.get("harmful_count") or 0) >= 1)
                    or (all_rs["pos"] >= 1 and (all_rs["neg"] >= 1 or all_rs["noops"] >= 1))
                )
                if (new_rs["tradeoffs"] or mixed_pos_neg or op.get("status") == "contested") and not (
                    entry.get("category") == "overfit_trap" and int(entry.get("helpful_count") or 0) == 0
                ):
                    entry["status"], entry["category"] = "contested", "regime_boundary"
            elif kind == "MARK_ABSORBED":
                if new_refs:
                    entry["helpful_count"] = int(entry.get("helpful_count") or 0) + len(new_refs)
                if int(entry.get("harmful_count") or 0) > 0:
                    entry["status"], entry["category"] = "contested", "regime_boundary"
                else:
                    entry["status"] = "absorbed_in_incumbent"
                    if entry.get("category") not in ("harness_ops", "engineering_ops"):
                        entry["category"] = "confirmed_mechanism"
            elif kind == "DEPRECATE":
                if new_refs:
                    _record_non_positive()
                entry["status"] = "deprecated"
            entry["last_updated_gen"] = max(int(entry.get("last_updated_gen") or 0), gen)

    priority = {
        "overfit_trap": 0,
        "regime_boundary": 1,
        "confirmed_mechanism": 2,
        "dead_end": 3,
        "harness_ops": 4,
        "engineering_ops": 5,
    }
    status_rank = {
        "confirmed": 0,
        "contested": 1,
        "refuted": 2,
        "provisional": 3,
        "inherited_provisional": 4,
        "absorbed_in_incumbent": 5,
        "deprecated": 6,
    }
    ordered = sorted(
        by_id.values(),
        key=lambda e: (
            status_rank.get(str(e.get("status") or ""), 9),
            priority.get(str(e.get("category") or ""), 9),
            -(int(e.get("helpful_count") or 0) + int(e.get("harmful_count") or 0)),
            -int(e.get("last_updated_gen") or 0),
            str(e.get("id") or ""),
        ),
    )
    return ordered[:MAX_PLAYBOOK_ENTRIES], rejected_total


def _collapse_same_round_ops(raw_ops: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Collapse same-round conflicting/duplicate Playbook ops per entry ID so a single round NEVER
    emits opposing ops (e.g. MARK_ABSORBED+REFUTE or SUPPORT+REFUTE) on the same entry ID."""

    pos_kinds = frozenset({"MARK_ABSORBED", "SUPPORT"})
    neg_kinds = frozenset({"REFUTE", "DEPRECATE"})
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    order: list[str] = []
    for op in raw_ops:
        eid = str(op.get("id") or "").strip()
        if not eid:
            continue
        if eid not in grouped:
            grouped[eid] = []
            order.append(eid)
        grouped[eid].append(op)

    collapsed: list[dict[str, Any]] = []
    for eid in order:
        group = grouped[eid]
        if len(group) == 1:
            collapsed.append(dict(group[0]))
            continue
        kinds = {str(o.get("op") or "").upper() for o in group}
        has_pos = bool(kinds & pos_kinds)
        has_neg = bool(kinds & neg_kinds)
        has_cond = "REFINE_CONDITION" in kinds
        combined_refs = _dedup_refs([
            r for o in group for r in (o.get("evidence_refs") or ()) if isinstance(r, Mapping)
        ])
        tags = list(dict.fromkeys(
            str(t) for o in group for t in (o.get("mechanism_tags") or ()) if str(t)
        ))
        title = str(group[0].get("title") or eid)

        if (has_pos and has_neg) or (has_cond and (has_pos or has_neg)):
            pos_cands = [str(r["cand"]) for r in combined_refs if r.get("verdict") in _POSITIVE_VERDICTS]
            neg_cands = [str(r["cand"]) for r in combined_refs if r.get("verdict") in _BAD_TRAILING_VERDICTS]
            had_absorbed = "MARK_ABSORBED" in kinds
            cond_parts: list[str] = []
            if had_absorbed and pos_cands:
                cond_parts.append(f"同代采纳 {', '.join(pos_cands)}")
            elif pos_cands:
                cond_parts.append(f"同代正向 {', '.join(pos_cands)}")
            if neg_cands:
                cond_parts.append(f"同代负向/反转 {', '.join(neg_cands)}")
            extra_conds: list[str] = []
            for o in group:
                c = str(o.get("condition") or "").strip()
                if c and c not in extra_conds:
                    extra_conds.append(c)
            conflict_desc = " vs ".join(cond_parts) if cond_parts else "正负结果并存"
            if extra_conds:
                conflict_desc = f"{conflict_desc}（{'；'.join(extra_conds[:2])}）"
            collapsed.append({
                "op": "REFINE_CONDITION",
                "id": eid,
                "category": "regime_boundary",
                "status": "contested",
                "title": title,
                "mechanism_tags": tags,
                "condition": _clip(f"同代结果冲突：{conflict_desc}；须按工况/时距条件隔离", 240),
                "guidance": "切忌全局无条件替换；对比同代正负样本差异，仅在正向条件边界内保留。",
                "evidence_refs": combined_refs,
            })
            continue

        # Same-polarity or purely conditional group: merge duplicates per op kind (preserving verified refs).
        # V27 P1-2a: Prioritize MARK_ABSORBED over SUPPORT on the same entry ID within one round
        # (never emitting both MARK_ABSORBED and SUPPORT simultaneously for the same mechanism!).
        by_kind: dict[str, list[Mapping[str, Any]]] = {}
        kind_order: list[str] = []
        for o in group:
            k = str(o.get("op") or "").upper()
            if k not in by_kind:
                by_kind[k] = []
                kind_order.append(k)
            by_kind[k].append(o)
        if "MARK_ABSORBED" in by_kind and "SUPPORT" in by_kind:
            by_kind.pop("SUPPORT", None)
            kind_order = [k for k in kind_order if k != "SUPPORT"]
        for k in kind_order:
            sub = by_kind[k]
            merged_op = dict(sub[0])
            merged_op["evidence_refs"] = _dedup_refs([
                r for o in sub for r in (o.get("evidence_refs") or ()) if isinstance(r, Mapping)
            ])
            merged_op["mechanism_tags"] = tags
            if k == "REFUTE" and any(o.get("category") == "overfit_trap" for o in sub):
                merged_op["category"] = "overfit_trap"
            elif k == "REFINE_CONDITION":
                conds = list(dict.fromkeys(
                    str(o.get("condition") or "").strip() for o in sub if str(o.get("condition") or "").strip()
                ))
                if conds:
                    merged_op["condition"] = _clip("；".join(conds), 240)
            collapsed.append(merged_op)
    return collapsed


def curate_round_deltas(
    view: Mapping[str, Any],
    generation: int,
    *,
    task_groups: Mapping[str, str] | None = None,
    diversity: Mapping[str, Any] | None = None,
    harness_templates: Mapping[str, Path] | None = None,
) -> dict[str, Any] | None:
    """Deterministically generate a host-verified ``playbook_updated`` delta event for one finished round."""

    from .experience import MECHANISM_LABELS, build_attribution_records, build_lineage_chain

    all_records = build_attribution_records(
        view,
        task_groups=task_groups,
        diversity=diversity,
        harness_templates=harness_templates,
    )
    round_records = [r for r in all_records if int(r.get("generation") or 0) == int(generation)]
    if not round_records:
        return None
    chain = build_lineage_chain(view, all_records)
    trunk = chain["trunk_digests"]
    parent_mechs_by_digest = _parent_mechanisms_by_digest(
        all_records, view=view, harness_templates=harness_templates
    )
    inferred_parents = _inferred_parents_by_digest(all_records, view=view)
    good_digests = _adopted_or_positive_digests(all_records, view=view, trunk_digests=trunk)
    recurring_poison = _recurring_poison_mechanisms(
        all_records,
        up_to_generation=int(generation),
        parent_mechs_by_digest=parent_mechs_by_digest,
        inferred_parents_by_digest=inferred_parents,
        adopted_or_positive_digests=good_digests,
    )

    # Track mechanisms already absorbed into earlier trunk generations so MARK_ABSORBED is not
    # spammed generation after generation on inherited trunk tags (e.g. exp-oof_stacking in Gens 2-4).
    prior_trunk_absorbed: set[str] = set()
    # Track trailing consecutive unadopted rounds per mechanism for V27 P1-2a mechanism cooldown.
    mech_round_outcomes: dict[str, list[tuple[int, bool]]] = {}
    by_prior_gen_mech: dict[tuple[int, str], bool] = {}
    for prev_rec in all_records:
        prev_gen = int(prev_rec.get("generation") or 0)
        if prev_gen >= int(generation):
            continue
        if (
            prev_rec.get("early_pruned")
            or prev_rec.get("timeout_contaminated")
            or str(prev_rec.get("reason") or "") == "pruned_after_replicate_0"
        ):
            continue
        prev_adopted = bool(prev_rec.get("adopted"))
        prev_on_trunk = prev_adopted and str(prev_rec.get("digest") or "") in trunk
        prev_tags = [str(t) for t in (prev_rec.get("mechanism_tags") or ()) if str(t)]
        if prev_on_trunk:
            prior_trunk_absorbed.update(prev_tags)
            p_dig_t = str(prev_rec.get("digest") or "")
            if p_dig_t and p_dig_t in parent_mechs_by_digest:
                prior_trunk_absorbed.update(parent_mechs_by_digest[p_dig_t])
        for m_tag in prev_tags:
            key_gm = (prev_gen, m_tag)
            by_prior_gen_mech[key_gm] = bool(by_prior_gen_mech.get(key_gm, False) or prev_adopted)
    for (g_prev, m_tag), was_adopted in sorted(by_prior_gen_mech.items()):
        mech_round_outcomes.setdefault(m_tag, []).append((g_prev, was_adopted))

    def _in_unadopted_cooldown(mech_id: str) -> bool:
        hist = mech_round_outcomes.get(mech_id) or ()
        if len(hist) < MECHANISM_UNADOPTED_COOLDOWN_ROUNDS:
            return False
        return all(not adopted_flag for _, adopted_flag in hist[-MECHANISM_UNADOPTED_COOLDOWN_ROUNDS:])

    ops: list[dict[str, Any]] = []
    for rec in round_records:
        if (
            rec.get("early_pruned")
            or rec.get("timeout_contaminated")
            or str(rec.get("reason") or "") == "pruned_after_replicate_0"
        ):
            continue
        verdict = str(rec.get("verdict") or "")
        hd_val = float(rec["hidden_delta"])
        bhd_val = finite_float(rec.get("base_hidden_delta"))
        attr_val = bhd_val if bhd_val is not None else hd_val
        b_lbl_str = str(rec.get("base_label") or "").strip()
        b_scale_str = str(rec.get("base_hidden_scale") or "").strip()
        ref_baseline = (
            f"base:{b_lbl_str or 'base'}" + (f"({b_scale_str})" if b_scale_str else "")
            if bhd_val is not None
            else "incumbent"
        )
        ref = {
            "gen": int(rec["generation"]),
            "cand": str(rec["label"]),
            "verdict": verdict,
            "delta": round(hd_val, 4),
            "incumbent_delta": round(hd_val, 4),
            "attr_delta": round(attr_val, 4),
            "ref_baseline": ref_baseline,
        }
        is_trunk_adopted = bool(rec.get("adopted") and str(rec.get("digest") or "") in trunk)
        if verdict in _PARENT_DIFF_VERDICTS:
            target_mechs = _tradeoff_diff_mechanisms(
                rec,
                parent_mechs_by_digest,
                inferred_parents,
                adopted_or_positive_digests=good_digests,
            )
        elif is_trunk_adopted:
            # Diff adopted trunk candidate tags against mechanisms already absorbed in prior trunk generations
            # so exp-oof_stacking etc. are not re-emitted with MARK_ABSORBED every generation.
            raw_mechs = [str(t) for t in (rec.get("mechanism_tags") or ()) if str(t)]
            target_mechs = [m for m in raw_mechs if m not in prior_trunk_absorbed]
        else:
            target_mechs = [str(t) for t in (rec.get("mechanism_tags") or ()) if str(t)]
        for mech_id in target_mechs:
            eid = f"exp-{mech_id}"
            is_eng_tag = is_engineering_ops_tag(mech_id)
            common = {
                "id": eid,
                "title": MECHANISM_LABELS.get(mech_id, mech_id),
                "mechanism_tags": [mech_id],
                "evidence_refs": [ref],
            }
            if is_trunk_adopted:
                ops.append({
                    "op": "MARK_ABSORBED",
                    "category": (
                        "engineering_ops"
                        if is_eng_tag
                        else ("harness_ops" if mech_id == "harness_workflow_prose" else "confirmed_mechanism")
                    ),
                    **common,
                })
            elif verdict in _POSITIVE_VERDICTS:
                if not rec.get("adopted") and _in_unadopted_cooldown(mech_id):
                    continue
                ops.append({
                    "op": "SUPPORT",
                    "category": (
                        "engineering_ops"
                        if is_eng_tag
                        else ("harness_ops" if mech_id == "harness_workflow_prose" else "confirmed_mechanism")
                    ),
                    **common,
                })
            elif verdict in _BAD_TRAILING_VERDICTS:
                if (
                    is_eng_tag
                    or _is_pareto_structural_candidate(rec)
                    or _is_causal_invariant_accuracy_exempt(
                        mech_id, rec, target_mechs=target_mechs
                    )
                ):
                    continue
                # Never emit permanent REFUTE ops from template-positive scissors divergence,
                # non-incumbent-base candidates that improved over their own base,
                # single-shot multi-mechanism (>=3 tags) bundles (unless cross-round recurring poison-pill
                # or severe illusion collapse), or naive-incumbent local_baseline_mismatch=True.
                if _is_non_refutable_single_candidate(
                    rec,
                    target_mechs=target_mechs,
                    verdict=verdict,
                    recurring_poison_mechs=recurring_poison,
                    mech_id=mech_id,
                ):
                    continue
                ops.append({
                    "op": "REFUTE",
                    "category": "overfit_trap" if verdict == VERDICT_LOCAL_TO_HIDDEN_ILLUSION else "dead_end",
                    **common,
                })
            elif verdict == VERDICT_TRADE_OFF_SPECIALIST:
                if is_eng_tag or (
                    hd_val <= 0.0
                    and _is_causal_invariant_accuracy_exempt(mech_id, rec, target_mechs=target_mechs)
                ):
                    continue
                # P0-2: Do not emit Playbook REFINE_CONDITION solely from unreliable R=1 relay base_groups!
                if (
                    bhd_val is not None
                    and rec.get("base_groups")
                    and rec.get("base_groups_reliable") is False
                ):
                    continue
                flags_txt = "；".join(rec.get("verdict_flags") or ())
                if not flags_txt:
                    ref_tag_fb = (
                        f"相对起点 `{b_lbl_str or '非在任起点'}`" if bhd_val is not None else "相对在任"
                    )
                    flags_txt = f"存在跨时距或跨数据组方向分化（{ref_tag_fb}）"
                ops.append({
                    "op": "REFINE_CONDITION",
                    "category": "regime_boundary",
                    "condition": flags_txt,
                    **common,
                })
    if not ops:
        return None
    collapsed_ops = _collapse_same_round_ops(ops)
    verified_ops, _ = verify_playbook_delta(collapsed_ops, all_records)
    if not verified_ops:
        return None
    return {
        "schema": SCHEMA_PLAYBOOK,
        "generation": int(generation),
        "source": "deterministic",
        "ops": verified_ops[:32],
        "summary": {
            "compared": len(round_records),
            "verdicts": {
                v: sum(1 for r in round_records if r.get("verdict") == v)
                for v in sorted({str(r.get("verdict") or "") for r in round_records})
            },
        },
    }


def audit_mechanism_coverage(
    attribution_records: Sequence[Mapping[str, Any]],
    screens: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """MetaShare Task-Blind Mechanism Auditor: coverage & outcome stats across 7 orthogonal axes."""

    _, mech_to_dim = _mechanism_maps()
    stats: dict[str, dict[str, Any]] = {
        dim_id: {
            "dimension": dim_id,
            "label": dim_label,
            "candidates": 0,
            "screen_variants": 0,
            "wins": 0,
            "micro_steps": 0,
            "tradeoffs": 0,
            "illusions": 0,
            "failures": 0,
        }
        for dim_id, dim_label in EXPLORATION_DIMENSIONS
    }
    for rec in attribution_records:
        if (
            rec.get("early_pruned")
            or rec.get("timeout_contaminated")
            or str(rec.get("reason") or "") == "pruned_after_replicate_0"
        ):
            continue
        verdict = str(rec.get("verdict") or "")
        for dim in rec.get("dimensions") or ():
            if dim not in stats:
                continue
            row = stats[dim]
            row["candidates"] += 1
            if verdict == VERDICT_CONFIRMED_WIN:
                row["wins"] += 1
            elif verdict == VERDICT_CONFIRMED_MICRO_STEP:
                row["micro_steps"] += 1
            elif verdict == VERDICT_TRADE_OFF_SPECIALIST:
                row["tradeoffs"] += 1
            elif verdict == VERDICT_LOCAL_TO_HIDDEN_ILLUSION:
                row["illusions"] += 1
            elif (
                verdict in (VERDICT_CONFIRMED_REGRESSION, VERDICT_INEFFECTIVE_NOOP)
                and not _is_pareto_structural_candidate(rec)
            ):
                row["failures"] += 1

    for batch in screens or ():
        for var in batch.get("variants") or ():
            if not isinstance(var, Mapping):
                continue
            dims = {mech_to_dim.get(str(m), "residual_dynamics") for m in (var.get("mechanisms") or ())}
            for dim in dims:
                if dim in stats:
                    stats[dim]["screen_variants"] += 1

    rows = list(stats.values())
    blind_spots = [row["dimension"] for row in rows if row["candidates"] == 0]
    under_explored = [
        row["dimension"] for row in rows
        if row["candidates"] <= 1 and row["wins"] == 0 and row["dimension"] != "harness_workflow"
    ]
    return {"rows": rows, "blind_spots": blind_spots, "under_explored": under_explored}


def build_experience_playbook(
    view: Mapping[str, Any],
    *,
    prior: Sequence[Mapping[str, Any]] = (),
    task_groups: Mapping[str, str] | None = None,
    diversity: Mapping[str, Any] | None = None,
    attribution_records: Sequence[Mapping[str, Any]] | None = None,
    harness_templates: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Fold current run (and strictly allowed ``prior`` runs, downgraded to ``inherited_provisional``)
    into the canonical Verified Experience Playbook + 7-dimension coverage audit."""

    from .experience import build_attribution_records, build_lineage_chain

    own_records = (
        list(attribution_records)
        if attribution_records is not None
        else build_attribution_records(
            view,
            task_groups=task_groups,
            diversity=diversity,
            harness_templates=harness_templates,
        )
    )
    chain = build_lineage_chain(view, own_records)
    own_pmechs = _parent_mechanisms_by_digest(
        own_records, view=view, harness_templates=harness_templates
    )
    own_inferred = _inferred_parents_by_digest(own_records, view=view)
    own_good_digests = _adopted_or_positive_digests(
        own_records, view=view, trunk_digests=chain["trunk_digests"]
    )
    own_entries = _synthesize_deterministic_entries(
        own_records,
        trunk_digests=chain["trunk_digests"],
        inherited=False,
        parent_mechs_by_digest=own_pmechs,
        inferred_parents_by_digest=own_inferred,
        adopted_or_positive_digests=own_good_digests,
    )

    own_ids = {e["id"] for e in own_entries}
    merged: dict[str, dict[str, Any]] = {e["id"]: e for e in own_entries}
    prior_all_records: list[dict[str, Any]] = []
    prior_all_trunks: set[str] = set()
    prior_good_digests: set[str] = set()
    prior_parent_mechs: dict[str, set[str]] = {}
    prior_inferred_parents: dict[str, str] = {}
    prior_curated_by_id: dict[str, dict[str, Any]] = {}
    for other in reversed(prior or ()):
        p_records = build_attribution_records(
            other, task_groups=task_groups, harness_templates=harness_templates
        )
        if not p_records:
            continue
        p_chain = build_lineage_chain(other, p_records)
        p_pmechs = _parent_mechanisms_by_digest(
            p_records, view=other, harness_templates=harness_templates
        )
        p_inferred = _inferred_parents_by_digest(p_records, view=other)
        p_good = _adopted_or_positive_digests(
            p_records, view=other, trunk_digests=p_chain["trunk_digests"]
        )
        for d_k, m_set in p_pmechs.items():
            prior_parent_mechs.setdefault(d_k, set()).update(m_set)
        prior_inferred_parents.update(p_inferred)
        prior_all_records.extend(p_records)
        prior_all_trunks |= set(p_chain["trunk_digests"])
        prior_good_digests |= p_good
        p_curated = [
            ev for ev in (other.get("playbook_deltas") or ())
            if isinstance(ev, Mapping) and str(ev.get("source") or "curated") != "deterministic"
        ]
        if p_curated:
            p_base = _synthesize_deterministic_entries(
                p_records,
                trunk_digests=p_chain["trunk_digests"],
                inherited=True,
                parent_mechs_by_digest=p_pmechs,
                inferred_parents_by_digest=p_inferred,
                adopted_or_positive_digests=p_good,
            )
            p_base_by_id = {e["id"]: e for e in p_base}
            p_applied, _ = apply_playbook_deltas(p_base, p_curated, p_records)
            for pe in p_applied:
                eid = pe["id"]
                if eid in p_base_by_id and pe == p_base_by_id[eid]:
                    continue
                pe["status"] = "inherited_provisional"
                if not str(pe.get("condition") or "").startswith("[跨运行继承"):
                    pe["condition"] = f"[跨运行继承·待本运行复核] {pe.get('condition') or ''}".strip()
                prior_curated_by_id[eid] = pe
    if prior_all_records:
        for pe in _synthesize_deterministic_entries(
            prior_all_records,
            trunk_digests=prior_all_trunks,
            inherited=True,
            parent_mechs_by_digest=prior_parent_mechs,
            inferred_parents_by_digest=prior_inferred_parents,
            adopted_or_positive_digests=prior_good_digests,
        ):
            if pe["id"] not in own_ids:
                merged[pe["id"]] = pe
    for eid, pe in prior_curated_by_id.items():
        if eid not in own_ids:
            merged[eid] = pe

    curated_events = [
        ev for ev in (view.get("playbook_deltas") or ())
        if isinstance(ev, Mapping) and str(ev.get("source") or "curated") != "deterministic"
    ]
    entries, rejected_ops = apply_playbook_deltas(list(merged.values()), curated_events, own_records)
    coverage = audit_mechanism_coverage(own_records, view.get("screens") or ())
    return {
        "schema": SCHEMA_PLAYBOOK,
        "run_id": str(view.get("run_id") or ""),
        "incumbent": str(view.get("incumbent") or ""),
        "entries": entries,
        "rejected_curated_ops": rejected_ops,
        "coverage": coverage,
    }


def playbook_dead_ends(playbook: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract active refuted dead-ends and local→hidden overfit traps for dynamic ``dead_end_warnings``.

    Unified lockout invariant: a single provisional, non-significant trial (``status == "provisional"``
    with ``harmful_count < 2``) never locks out a mechanism; permanent lockout requires ``refuted`` /
    ``deprecated`` status (backed by statistical significance or >= 2 consistent trials).
    """

    found: list[dict[str, Any]] = []
    for entry in playbook.get("entries") or ():
        if not isinstance(entry, Mapping):
            continue
        status = str(entry.get("status") or "")
        category = str(entry.get("category") or "")
        harmful = int(entry.get("harmful_count") or 0)
        is_inherited = status == "inherited_provisional" or entry.get("source") == "inherited"
        if is_inherited:
            if not (
                (category == "overfit_trap" and entry.get("inherited_from_status") != "provisional")
                or (category == "dead_end" and harmful >= 2)
            ):
                continue
        elif status in ("refuted", "deprecated") or category in ("dead_end", "overfit_trap"):
            if status == "provisional" and harmful < 2:
                continue
        else:
            continue
        found.append({
            "id": str(entry.get("id") or ""),
            "mechanism_id": str(entry.get("mechanism_id") or ""),
            "mechanism_tags": list(entry.get("mechanism_tags") or ()),
            "category": category,
            "status": status,
            "inherited": is_inherited,
            "title": str(entry.get("title") or ""),
            "condition": str(entry.get("condition") or ""),
            "guidance": str(entry.get("guidance") or ""),
            "harmful_count": harmful,
            "evidence_refs": list(entry.get("evidence_refs") or ()),
        })
    return found


def unified_dead_end_mechanisms(
    playbook: Mapping[str, Any] | None,
    *,
    saturated_families: Iterable[str] = (),
) -> list[str]:
    """Return the unified locked dead-end mechanism/family set across ``playbook.py`` and ``pareto.py``."""

    locked: set[str] = {str(f).strip() for f in saturated_families if str(f).strip()}
    if isinstance(playbook, Mapping):
        for item in playbook_dead_ends(playbook):
            if item.get("inherited"):
                continue
            if item.get("status") in ("refuted", "deprecated"):
                mid = str(item.get("mechanism_id") or "").strip()
                if mid:
                    locked.add(mid)
                for tag in item.get("mechanism_tags") or ():
                    if str(tag).strip():
                        locked.add(str(tag).strip())
    return sorted(locked)


def render_experience_bank(playbook: Mapping[str, Any]) -> str:
    """Render ``evidence/experience_bank.md``: structured lifecycle Playbook + 7-dim coverage auditor."""

    entries = list(playbook.get("entries") or ())
    coverage = playbook.get("coverage") or {}
    lines = [
        "# 结构化进化经验库（Verified Experience Playbook & 机制覆盖审计）",
        "",
        "基于宿主隐藏期确认账本自动归纳与增量策展，严格区分**已确认有效**、**边界分化/条件适用**、"
        "**本地→隐藏期过拟合陷阱**、**已证伪死路**与**已合入当前在任模板（勿重复实现）**。",
        "",
    ]
    if not entries:
        lines += ["（尚无经过隐藏期核销的机制经验条目；完成第 1 代比较后将自动填充。）", ""]
    else:
        sections: tuple[tuple[str, str, Any], ...] = (
            (
                "## 1. 已确认有效机制与待叠加踏脚石",
                "这些方向在隐藏期已出现正向兑现且尚未完全吸收进在任主干，优先保留或正交叠加：",
                lambda e: e.get("category") in ("confirmed_mechanism", "harness_ops", "engineering_ops")
                and e.get("status") in ("confirmed", "provisional", "inherited_provisional"),
            ),
            (
                "## 2. 工况与时距边界条件（Contested / Regime Boundaries）",
                "同一机制在不同时距或不同数据组方向相反，**切忌全局替换**，须按条件隔离或分时距门控：",
                lambda e: e.get("status") != "absorbed_in_incumbent"
                and (e.get("category") == "regime_boundary" or e.get("status") == "contested"),
            ),
            (
                "## 3. 本地→隐藏期过拟合陷阱（Overfit Traps）",
                "在本地检验期表现显著为正却在隐藏期反转/归零的高惊奇方向：",
                lambda e: e.get("status") != "absorbed_in_incumbent" and e.get("category") == "overfit_trap",
            ),
            (
                "## 4. 已证伪死路与自动清退方向（Dead Ends & Deprecated）",
                "多次验证负向或无效的方向；如确需重探，必须在提案 `falsification` 中明示打破了哪条旧边界条件：",
                lambda e: e.get("status") != "absorbed_in_incumbent"
                and (
                    e.get("status") in ("refuted", "deprecated")
                    or (
                        e.get("category") == "dead_end"
                        and (
                            e.get("status") not in ("provisional", "inherited_provisional")
                            or int(e.get("harmful_count") or 0) >= 2
                        )
                    )
                ),
            ),
            (
                "## 4b. 待单因子复核的混杂/弱负信号（Provisional — 尚未证伪，非死路）",
                "仅出现单次混杂或轻微负向（如冷启动多机制捆绑），尚未构成证伪；保留核心机制并在单因子消融下继续探索：",
                lambda e: e.get("status") in ("provisional", "inherited_provisional")
                and e.get("category") == "dead_end"
                and int(e.get("harmful_count") or 0) < 2,
            ),
        )
        emitted_ids: set[str] = set()
        for heading, desc, pred in sections:
            matched = [e for e in entries if e.get("id") not in emitted_ids and pred(e)]
            if not matched:
                continue
            for e in matched:
                emitted_ids.add(str(e.get("id")))
            lines += [heading, "", desc, ""]
            for e in matched:
                refs_txt = "、".join(
                    f"`{r['cand']}`({r['delta']:+.4f})" for r in (e.get("evidence_refs") or ())[-3:]
                )
                l2h = (
                    f"，本地→隐藏同号 {e['local_to_hidden_hits']}/{e['local_to_hidden_total']}"
                    if int(e.get("local_to_hidden_total") or 0) > 0
                    else ""
                )
                lines.append(
                    f"- **`{e['mechanism_id']}` · {e['title']}** [`{e['status']}` | "
                    f"正 {e.get('helpful_count', 0)} / 负 {e.get('harmful_count', 0)}{l2h}]"
                )
                lines.append(f"  - 边界与证据：{e.get('condition') or '–'}（证据：{refs_txt or '无'}）")
                lines.append(f"  - 执行建议：{e.get('guidance') or '–'}")
            lines.append("")

        absorbed = [
            e for e in entries
            if e.get("id") not in emitted_ids and e.get("status") == "absorbed_in_incumbent"
        ]
        if absorbed:
            names_txt = "、".join(f"`{e['mechanism_id']}`（{e['title']}）" for e in absorbed)
            lines += [
                "## 5. 已合入当前在任模板的机制（已折叠，勿重复探索）",
                "",
                f"- 当前在任主干已内置：{names_txt}。",
                "",
            ]

    rows = coverage.get("rows") or ()
    if rows:
        lines += [
            "## 6. 七维正交机制覆盖度审计（MetaShare Task-Blind Auditor）",
            "",
            "| 改进维度 | 已比较候选 | 本地筛选变体 | 胜出 | 微步踏脚石 | 维度分化 | 本地反转 | 退化/空改 | 审计建议 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for row in rows:
            cands = int(row.get("candidates") or 0)
            wins = int(row.get("wins") or 0)
            micros = int(row.get("micro_steps") or 0)
            ill = int(row.get("illusions") or 0)
            fails = int(row.get("failures") or 0)
            if cands == 0:
                hint = "★ 零尝试盲区（优先探索）"
            elif ill >= 2 and wins == 0:
                hint = "⚠ 高反转区（严控双折）"
            elif fails >= 2 and wins == 0 and micros == 0:
                hint = "已饱和/多败（换思路）"
            elif wins > 0 or micros > 0:
                hint = "已证实有效维度"
            else:
                hint = "常规"
            lines.append(
                f"| `{row['dimension']}` {row['label']} | {cands} | {row.get('screen_variants', 0)} | "
                f"{wins} | {micros} | {row.get('tradeoffs', 0)} | {ill} | {fails} | {hint} |"
            )
        blind = coverage.get("blind_spots") or ()
        if blind:
            blind_names = "、".join(f"`{d}`（{DIMENSION_LABELS.get(d, d)}）" for d in blind)
            lines += ["", f"- **当前零尝试盲区维度**：{blind_names}。停滞期探索槽位应优先切入上述空白维度。"]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_evolve_experience_summary(playbook: Mapping[str, Any], *, stagnant_rounds: int = 0) -> str:
    """Compact high-signal Playbook & blind-spot digest embedded directly in ``EVOLVE.md``."""

    entries = list(playbook.get("entries") or ())
    coverage = playbook.get("coverage") or {}
    blind = [d for d in (coverage.get("blind_spots") or ()) if d != "harness_workflow"]
    dead = playbook_dead_ends(playbook)
    contested = [e for e in entries if e.get("status") == "contested"]
    micros = [
        e for e in entries
        if e.get("category") == "confirmed_mechanism"
        and e.get("status") in ("confirmed", "provisional")
        and int(e.get("helpful_count") or 0) >= 1
        and not e.get("cooldown_active")
    ]
    if not dead and not contested and not micros and not (stagnant_rounds >= 1 and blind):
        return ""
    lines = ["### 确认式经验闭环摘要（详见 `evidence/experience_bank.md` 与 `attribution_ledger.md`）", ""]
    if micros:
        top = "；".join(
            f"`{e['mechanism_id']}`（{e['title']}，正 {e.get('helpful_count', 0)}）" for e in micros[:4]
        )
        lines.append(f"- **已确认正向/可叠加机制**：{top}。")
    if contested:
        top = "；".join(f"`{e['mechanism_id']}`（{e.get('condition', '')}）" for e in contested[:3])
        lines.append(f"- **边界分化机制（禁全局替换，须条件/分时距隔离）**：{top}。")
    if dead:
        top = "；".join(
            f"`{e['mechanism_id']}`（{e['title']}：{e.get('condition', '')}）" for e in dead[:4]
        )
        lines.append(f"- **动态已证伪/反转陷阱（勿重蹈覆辙）**：{top}。")
    if blind:
        b_txt = "、".join(f"`{d}`（{DIMENSION_LABELS.get(d, d)}）" for d in blind[:4])
        lines.append(f"- **机制覆盖盲区（0 尝试维度）**：{b_txt}。")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "ALL_VERDICTS",
    "CAUSAL_INVARIANT_TAGS",
    "DIMENSION_ALIASES",
    "DIMENSION_LABELS",
    "ENGINEERING_OPS_TAGS",
    "EVIDENCE_DELTA_TOL",
    "EXPLORATION_DIMENSIONS",
    "MAX_PLAYBOOK_ENTRIES",
    "MECHANISM_UNADOPTED_COOLDOWN_ROUNDS",
    "PARETO_STRUCTURAL_REASONS",
    "PLAYBOOK_CATEGORIES",
    "PLAYBOOK_OPS",
    "PLAYBOOK_STATUSES",
    "SCHEMA_PLAYBOOK",
    "VERDICT_CONFIRMED_MICRO_STEP",
    "VERDICT_CONFIRMED_REGRESSION",
    "VERDICT_CONFIRMED_WIN",
    "VERDICT_INCONCLUSIVE_NOISE",
    "VERDICT_INEFFECTIVE_NOOP",
    "VERDICT_LABELS",
    "VERDICT_LOCAL_TO_HIDDEN_ILLUSION",
    "VERDICT_TRADE_OFF_SPECIALIST",
    "apply_playbook_deltas",
    "audit_mechanism_coverage",
    "build_experience_playbook",
    "canonical_exploration_dimension",
    "curate_round_deltas",
    "is_causal_invariant_tag",
    "is_engineering_ops_tag",
    "playbook_dead_ends",
    "render_evolve_experience_summary",
    "render_experience_bank",
    "unified_dead_end_mechanisms",
    "verify_playbook_delta",
]
