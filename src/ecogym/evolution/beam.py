"""Bounded Top-K Beam Evolution: fixed-width frontier selection and slot allocation.

Each generation maintains a strictly bounded active elite frontier of at most ``K``
distinct harnesses (``1 <= len(frontier) <= beam_width``):

1. Generation 0 starts with ``[seed]`` (width 1).
2. Generation ``g >= 1`` distributes the round's fixed candidate budget ``C`` across
   the active frontier parents (``sum(quotas) == C``, never ``K * C``), letting each
   selected elite evolve independently.
3. After evaluation, ``{previous frontier} U {this generation's valid candidates}``
   is ranked and pruned back down to at most ``K`` distinct elites (slot 0 is always
   the formally adopted ``incumbent``, followed by up to ``K - 1`` top distinct
   improving lineages).

This preserves parallel lineage diversity and stepping stones without unbounded
candidate or episode growth across generations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..episodes.judge import score_usable
from ..kernel.canonical import finite_float
from .experience import candidate_judge_timeout_info

MAX_BEAM_WIDTH = 4
ELITE_LAG_TOLERANCE = 0.02  # keep strong non-incumbent elites only within this score gap of current incumbent


def _candidate_score(decision: Mapping[str, Any]) -> tuple[float | None, float, float | None]:
    """Return ``(mean_candidate_score, win_rate, min_task_delta)`` from a suite decision."""

    tasks = [t for t in (decision.get("tasks") or ()) if isinstance(t, Mapping)]
    cand_scores = [v for t in tasks if (v := finite_float(t.get("candidate"))) is not None]
    deltas = [v for t in tasks if (v := finite_float(t.get("delta"))) is not None]
    mean_score = (sum(cand_scores) / len(cand_scores)) if cand_scores else None
    win_rate = (sum(1 for d in deltas if d > 0.0) / len(deltas)) if deltas else 0.0
    min_delta = min(deltas) if deltas else None
    return mean_score, win_rate, min_delta


def _incumbent_score_from_episodes(
    episodes: Sequence[Mapping[str, Any]], incumbent_digest: str
) -> float | None:
    """Mean per-task usable score of ``incumbent_digest`` from a round's episodes."""

    by_task: dict[str, list[float]] = {}
    for ep in episodes:
        if not isinstance(ep, Mapping) or ep.get("harness") != incumbent_digest:
            continue
        score = finite_float(ep.get("score"))
        if score is None or ep.get("status") not in ("finished", "timeout"):
            continue
        if not score_usable(ep.get("score_status"), ep.get("score_rejudged")):
            continue
        task_id = str(ep.get("task") or "")
        if task_id:
            by_task.setdefault(task_id, []).append(score)
    if not by_task:
        return None
    means = [sum(vals) / len(vals) for vals in by_task.values() if vals]
    return (sum(means) / len(means)) if means else None


def _member_key(item: Mapping[str, Any]) -> str:
    return str(item.get("behavior") or item.get("digest") or "")


def _elite_rank_key(item: Mapping[str, Any], incumbent_score: float | None) -> tuple[Any, ...]:
    """Deterministic ranking key for non-incumbent elite candidates (higher is better)."""

    score = finite_float(item.get("score"))
    delta = finite_float(item.get("delta"))
    # Prefer direct comparable suite score when both incumbent and member have it; fall back to paired delta.
    if score is not None and incumbent_score is not None:
        effective_gain = score - incumbent_score
    elif delta is not None:
        effective_gain = delta
    else:
        effective_gain = float("-inf")
    win_rate = float(item.get("win_rate") or 0.0)
    min_delta = finite_float(item.get("min_task_delta"))
    return (
        effective_gain > 0.0,
        round(effective_gain, 6),
        bool(item.get("passed")),
        round(score, 6) if score is not None else float("-inf"),
        round(win_rate, 4),
        round(min_delta, 6) if min_delta is not None else float("-inf"),
        int(item.get("generation") or 0),
    )


def select_top_k_frontier(
    prev_frontier: Sequence[Mapping[str, Any]],
    *,
    incumbent_digest: str,
    incumbent_behavior: str | None = None,
    incumbent_label: str = "incumbent",
    incumbent_score: float | None = None,
    generation: int,
    round_candidates: Sequence[Mapping[str, Any]] = (),
    round_episodes: Sequence[Mapping[str, Any]] = (),
    beam_width: int = 1,
    seed_digest: str | None = None,
) -> list[dict[str, Any]]:
    """Select the bounded top-``K`` distinct elite frontier after a round finishes.

    Slot 0 is always the formally adopted ``incumbent``. Remaining ``K - 1`` slots
    keep the best distinct competitive candidates from ``prev_frontier`` and this
    round's compared candidates (skipping baseline ``seed`` once superseded, lagging
    elites beyond ``ELITE_LAG_TOLERANCE``, and missing-task, pruned, or timeout-tainted
    candidates). Always returns between ``1`` and ``max(1, beam_width)`` entries.
    """

    k = max(1, min(MAX_BEAM_WIDTH, int(beam_width)))
    inc_score = incumbent_score
    if inc_score is None:
        inc_score = _incumbent_score_from_episodes(round_episodes, incumbent_digest)
    prev_inc = next((item for item in prev_frontier if item.get("digest") == incumbent_digest), None)
    if inc_score is None and prev_inc is not None:
        inc_score = finite_float(prev_inc.get("score"))

    inc_beh = incumbent_behavior
    if not inc_beh:
        for item in (*round_candidates, *prev_frontier):
            if item.get("digest") == incumbent_digest and item.get("behavior"):
                inc_beh = str(item["behavior"])
                break

    inc_gen = int(prev_inc.get("generation", generation)) if prev_inc is not None else int(generation)
    inc_entry: dict[str, Any] = {
        "digest": incumbent_digest,
        "behavior": inc_beh or incumbent_digest,
        "label": incumbent_label,
        "score": round(inc_score, 6) if inc_score is not None else None,
        "delta": 0.0,
        "generation": inc_gen,
        "role": "incumbent",
        "passed": True,
    }
    if k == 1:
        return [inc_entry]

    inc_key = _member_key(inc_entry)
    pool_by_key: dict[str, dict[str, Any]] = {}

    def _consider(candidate_item: dict[str, Any]) -> None:
        key = _member_key(candidate_item)
        if not key or key == inc_key or candidate_item.get("digest") == incumbent_digest:
            return
        existing = pool_by_key.get(key)
        if existing is None or _elite_rank_key(candidate_item, inc_score) > _elite_rank_key(existing, inc_score):
            pool_by_key[key] = candidate_item

    # Track prior frontier scores by digest so non-incumbent elite branches can climb iteratively when a child
    # genuinely beats its own branch parent (even if it has not yet overtaken the incumbent in a single step).
    prev_scores: dict[str, float] = {}
    prev_inc_digest = ""
    for idx_p, item in enumerate(prev_frontier):
        p_dig = str(item.get("digest") or "")
        if not p_dig:
            continue
        if idx_p == 0 or item.get("role") == "incumbent":
            prev_inc_digest = p_dig
        p_sc = finite_float(item.get("score"))
        if p_sc is not None:
            prev_scores[p_dig] = p_sc

    # Retain eligible prior elites (always re-anchored against current incumbent_score; never keep superseded seed
    # or carry stale ``passed=True`` immunity past ELITE_LAG_TOLERANCE).
    for item in prev_frontier:
        dig = str(item.get("digest") or "")
        if not dig or dig == incumbent_digest:
            continue
        if (seed_digest and dig == seed_digest) or (
            item.get("role") == "incumbent" and int(item.get("generation") or 0) == 0
        ):
            continue
        score = finite_float(item.get("score"))
        prior_delta = finite_float(item.get("delta"))
        rel_delta = (score - inc_score) if (score is not None and inc_score is not None) else prior_delta
        if rel_delta is not None and round(rel_delta, 6) < -ELITE_LAG_TOLERANCE:
            continue
        retained = {
            "digest": dig,
            "behavior": str(item.get("behavior") or dig),
            "label": str(item.get("label") or dig[:12]),
            "score": round(score, 6) if score is not None else None,
            "delta": round(rel_delta, 6) if rel_delta is not None else None,
            "win_rate": float(item.get("win_rate") or 0.0),
            "min_task_delta": finite_float(item.get("min_task_delta")),
            "generation": int(item.get("generation") or 0),
            "role": "elite",
            "passed": False,
        }
        if item.get("beam_parent"):
            retained["beam_parent"] = str(item["beam_parent"])
        if finite_float(item.get("parent_gain")) is not None:
            retained["parent_gain"] = round(float(item["parent_gain"]), 6)
        _consider(retained)

    # Add valid compared candidates from this round
    fake_round = {"episodes": list(round_episodes)}
    for cand in round_candidates:
        dig = str(cand.get("digest") or "")
        if not dig or dig == incumbent_digest or (seed_digest and dig == seed_digest):
            continue
        decision = cand.get("decision")
        if not isinstance(decision, Mapping):
            continue
        reason = str(decision.get("reason") or "")
        if cand.get("missing") or reason.startswith("missing_tasks") or reason == "pruned_after_replicate_0":
            continue
        delta = finite_float(decision.get("delta"))
        if delta is None:
            continue
        contaminated, _, _ = candidate_judge_timeout_info(fake_round, cand)
        if contaminated:
            continue
        passed = bool(decision.get("adopted")) or cand.get("status") in ("adopted", "passed")
        mean_score, win_rate, min_task_delta = _candidate_score(decision)
        base_obj = cand.get("base") if isinstance(cand.get("base"), Mapping) else {}
        beam_parent = str(cand.get("beam_parent") or base_obj.get("digest") or "")
        is_non_inc_branch = bool(
            beam_parent
            and beam_parent != incumbent_digest
            and beam_parent != prev_inc_digest
            and beam_parent in prev_scores
        )
        parent_gain = (
            round(mean_score - prev_scores[beam_parent], 6)
            if (is_non_inc_branch and mean_score is not None)
            else None
        )
        improved_over_branch_parent = bool(parent_gain is not None and parent_gain > 0.0)
        if not passed and delta <= 0.0 and not improved_over_branch_parent:
            continue
        # Express candidate's score directly on the same round's scale relative to post-round incumbent
        rel_delta = (mean_score - inc_score) if (mean_score is not None and inc_score is not None) else delta
        if round(rel_delta, 6) < -ELITE_LAG_TOLERANCE:
            continue
        entry: dict[str, Any] = {
            "digest": dig,
            "behavior": str(cand.get("behavior") or dig),
            "label": f"g{generation}{cand.get('name', '')}",
            "score": round(mean_score, 6) if mean_score is not None else None,
            "delta": round(rel_delta, 6),
            "win_rate": round(win_rate, 4),
            "min_task_delta": round(min_task_delta, 6) if min_task_delta is not None else None,
            "generation": int(generation),
            "role": "elite",
            "passed": passed,
        }
        if beam_parent:
            entry["beam_parent"] = beam_parent
        if parent_gain is not None:
            entry["parent_gain"] = parent_gain
        _consider(entry)

    viable = sorted(pool_by_key.values(), key=lambda item: _elite_rank_key(item, inc_score), reverse=True)
    return [inc_entry, *viable[: k - 1]]


def extract_frontier(view: Mapping[str, Any], *, beam_width: int = 1) -> list[dict[str, Any]]:
    """Deterministically reconstruct the current bounded Top-``K`` frontier from a folded run view."""

    k = max(1, min(MAX_BEAM_WIDTH, int(beam_width)))
    seed = view.get("seed") or {}
    seed_digest = str(seed.get("digest") or "")
    seed_behavior = str(seed.get("behavior") or seed_digest)
    seed_entry: dict[str, Any] = {
        "digest": seed_digest,
        "behavior": seed_behavior,
        "label": str(seed.get("name") or "seed"),
        "score": None,
        "delta": 0.0,
        "generation": 0,
        "role": "incumbent",
        "passed": True,
    }
    finished = [r for r in (view.get("rounds") or ()) if isinstance(r, Mapping) and r.get("finished")]
    if not finished:
        return [seed_entry]

    last = finished[-1]
    incumbent = str(last.get("incumbent_after") or view.get("incumbent") or seed_digest)
    recorded = last.get("frontier")
    if isinstance(recorded, Sequence) and recorded and not isinstance(recorded, (str, bytes)):
        cleaned: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for raw in recorded:
            if not isinstance(raw, Mapping) or not raw.get("digest"):
                continue
            item = dict(raw)
            key = _member_key(item)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            cleaned.append(item)
            if len(cleaned) >= k:
                break
        if cleaned and cleaned[0].get("digest") == incumbent:
            return cleaned

    # Deterministically fold across finished rounds when frontier was not explicitly logged
    frontier: list[dict[str, Any]] = [seed_entry]
    for round_ in finished:
        gen = int(round_.get("generation") or 0)
        inc_after = str(round_.get("incumbent_after") or round_.get("incumbent") or seed_digest)
        adopted_name = round_.get("adopted")
        inc_label = f"g{gen}{adopted_name}" if adopted_name else (
            frontier[0].get("label", "incumbent") if frontier and frontier[0].get("digest") == inc_after
            else inc_after[:12]
        )
        inc_score = None
        if adopted_name:
            for cand in round_.get("candidates") or ():
                if cand.get("name") == adopted_name and isinstance(cand.get("decision"), Mapping):
                    inc_score = _candidate_score(cand["decision"])[0]
                    break
        frontier = select_top_k_frontier(
            frontier,
            incumbent_digest=inc_after,
            incumbent_label=str(inc_label),
            incumbent_score=inc_score,
            generation=gen,
            round_candidates=round_.get("candidates") or (),
            round_episodes=round_.get("episodes") or (),
            beam_width=k,
            seed_digest=seed_digest,
        )
    return frontier


def allocate_beam_slots(
    frontier: Sequence[Mapping[str, Any]],
    total_candidates: int,
) -> list[tuple[dict[str, Any], int]]:
    """Distribute ``total_candidates`` round-robin across active frontier parents.

    Strict invariant: ``sum(quota for _, quota in plan) == total_candidates`` and
    each active parent gets at least 1 candidate slot (never multiplying ``K * C``).
    """

    budget = max(1, int(total_candidates))
    parents = [dict(item) for item in frontier if isinstance(item, Mapping) and item.get("digest")]
    if not parents:
        return []
    active = parents[: min(len(parents), budget)]
    base, extra = divmod(budget, len(active))
    return [(parent, base + (1 if idx < extra else 0)) for idx, parent in enumerate(active)]


def render_beam_brief(
    *,
    generation: int,
    branch_index: int,
    total_branches: int,
    parent: Mapping[str, Any],
    frontier: Sequence[Mapping[str, Any]],
    branch_quota: int,
    beam_width: int,
    fast_track_active: bool = False,
    incumbent_digest: str | None = None,
) -> str:
    """Concise markdown brief for one independent Top-K beam branch evolver."""

    def _is_incumbent(item: Mapping[str, Any], idx: int | None) -> bool:
        dig = str(item.get("digest") or "")
        if incumbent_digest:
            return bool(dig and dig == incumbent_digest)
        role = str(item.get("role") or "")
        if role == "incumbent":
            return True
        if role or item.get("stepping_stone") or item.get("advanced"):
            return False
        if item.get("advanced") is False and str(item.get("label") or "") == "incumbent":
            return True
        return idx == 0

    parent_is_inc = _is_incumbent(parent, branch_index)
    p_label = str(parent.get("label") or str(parent.get("digest") or "")[:12])
    p_dig = str(parent.get("digest") or "")[:12]
    p_score = finite_float(parent.get("score"))
    p_delta = finite_float(parent.get("delta"))
    if p_delta is None:
        p_delta = finite_float(parent.get("mean_delta"))
    p_metrics: list[str] = []
    if p_score is not None:
        p_metrics.append(f"均分 {p_score:+.4f}")
    if p_delta is not None and not parent_is_inc:
        p_metrics.append(f"相对在任 {p_delta:+.4f}")
    if (parent.get("stepping_stone") or parent.get("role") == "stepping_stone") and not parent_is_inc:
        p_metrics.append("上段暂行踏脚石，须跨批达标才可进终审")
    score_txt = f"（{'，'.join(p_metrics)}）" if p_metrics else ""
    init_note = (
        f"`candidates/` 下的 {branch_quota} 个候选目录已保留当前在任版本的非模板外壳并移植了 "
        f"`{p_label}` 的 `template/`，请**仅修改 `template/`** 以保持 2 分钟模板直评快速通道。"
        if fast_track_active and not parent_is_inc
        else f"`candidates/` 下的 {branch_quota} 个候选目录均已初始化为该版本的完整副本。"
    )
    lines = [
        f"## 有限宽度 Top-{beam_width} 束进化（第 {generation} 代 · 分支 {branch_index + 1}/{total_branches}）",
        "",
        f"- **本分支独立进化起点**：`{p_label}`（`{p_dig}`）{score_txt}；{init_note}",
        f"- **严格容量上限**：本代全部 {total_branches} 个活跃分支合计只产出固定数量的新候选，评估后仅保留表现最好的 "
        f"**Top-{beam_width}** 个互异精英进入下一代，候选池绝不无限膨胀。",
        "- **独立性与互补性**：请专注在当前起点谱系上做实质性改进（不要与下列其他并行分支重复相同补丁；"
        "所有分支的候选最终都会与在任版本同场配对评估并择优留存 Top-K）。",
        "",
        "### 本代并行活跃 Top-K 精英池",
        "",
    ]
    for idx, item in enumerate(frontier):
        lbl = str(item.get("label") or str(item.get("digest") or "")[:12])
        dig = str(item.get("digest") or "")[:12]
        sc = finite_float(item.get("score"))
        dl = finite_float(item.get("delta"))
        if dl is None:
            dl = finite_float(item.get("mean_delta"))
        item_is_inc = _is_incumbent(item, idx)
        marker = " ← 本分支起点" if idx == branch_index else ""
        if item_is_inc:
            role_txt = "在任主干"
        elif item.get("stepping_stone") or item.get("role") == "stepping_stone":
            role_txt = "上段踏脚石（待跨批复核）"
        elif item.get("advanced") or item.get("role") == "stage_winner":
            role_txt = f"上段胜出分支 #{idx + 1}"
        else:
            role_txt = f"精英分支 #{idx + 1}"
        metrics = []
        if sc is not None:
            metrics.append(f"均分 {sc:+.4f}")
        if dl is not None and not item_is_inc:
            metrics.append(f"相对在任 {dl:+.4f}")
        paired = int(item.get("paired") or 0)
        better = int(item.get("better") or 0)
        if paired > 0 and not item_is_inc and (
            item.get("advanced")
            or item.get("stepping_stone")
            or item.get("role") in ("stage_winner", "stepping_stone")
        ):
            metrics.append(f"上段 {better}/{paired} 胜")
        pg = finite_float(item.get("parent_gain"))
        if pg is not None and not item_is_inc:
            metrics.append(f"较分支父代 {pg:+.4f}")
        m_txt = f"（{'，'.join(metrics)}）" if metrics else ""
        lines.append(f"- `{lbl}`（`{dig}`，{role_txt}）{m_txt}{marker}")
    return "\n".join(lines).rstrip() + "\n"


__all__ = [
    "MAX_BEAM_WIDTH",
    "allocate_beam_slots",
    "extract_frontier",
    "render_beam_brief",
    "select_top_k_frontier",
]
