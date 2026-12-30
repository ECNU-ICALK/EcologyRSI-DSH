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

import re
from collections.abc import Mapping, Sequence
from typing import Any

from ..episodes.judge import score_usable
from ..kernel.canonical import finite_float
from .experience import candidate_judge_timeout_info
from .fold import EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE, SCORED_STATUSES, round_eval_scale
from .pareto import is_disqualified_elite_decision
from .playbook import DIMENSION_LABELS, canonical_exploration_dimension

MAX_BEAM_WIDTH = 4
ELITE_LAG_TOLERANCE = 0.02  # keep strong non-incumbent elites only within this score gap of current incumbent
STRICTLY_DOMINATED_LAG_THRESHOLD = 0.005  # prune non-incumbents strictly negative across all horizons beyond this lag
COLD_START_NAIVE_LOCAL_SCORE = 0.05  # incumbent local mean <= this is treated as a naive cold-start template
HORIZON_COMPLEMENT_MIN_WIN = 0.0015
HORIZON_COMPLEMENT_MIN_LAG = -0.0015
HORIZON_SIBLING_CROSSOVER_MIN_WIN = 0.0020
_QUALIFIED_HORIZON_RE = re.compile(r"^[A-Za-z0-9_.-]+[:@]([1-9][0-9]*)$")

DEFAULT_ORTHOGONAL_MECHANISM_AXES: tuple[tuple[str, str, str], ...] = (
    (
        "representation_features",
        "状态表示与外生/滞后特征工程",
        "侧重跨期状态差分、外生驱动交互、多尺度滞后或结构化变换，而非仅微调既有正则超参。",
    ),
    (
        "model_family",
        "异构模型族与非线性/时序架构切换",
        "侧重引入或融合不同模型族（非线性树模型、状态空间、神经或残差模型），探索与主干误差低相关的预测结构。",
    ),
    (
        "control_coupling",
        "因果控制耦合与单调/不变性约束",
        "侧重行动/外生变量的方向性因果约束、解耦或符号保护结构，同时提升预测与反事实探针表现。",
    ),
    (
        "horizon_calibration",
        "分时距路由、多尺度融合与自适应校准",
        "侧重按预测时距拆分建模路径、跨时距一致性融合或分段自适应校准机制。",
    ),
    (
        "regularization_loss",
        "正则化、时间衰减加权与稳健损失",
        "侧重非平凡样本权重、结构化先验收缩或稳健目标函数以降低本地到隐藏期缩水。",
    ),
    (
        "residual_dynamics",
        "残差动力学与误差修正机制",
        "侧重基线之上的一阶/二阶残差演化、自回归误差校正或物理守恒/边界修正路径。",
    ),
)

# Canonical directives for the 7 playbook.EXPLORATION_DIMENSIONS so coverage_audit axes never fall
# back to generic boilerplate or duplicate legacy DEFAULT_ORTHOGONAL_MECHANISM_AXES entries.
_CANONICAL_DIMENSION_DIRECTIVES: dict[str, tuple[str, str]] = {
    "input_exog": (
        DIMENSION_LABELS.get("input_exog", "输入与外生特征选择/变换"),
        "侧重跨期状态差分、外生驱动与已知未来协变量交互、多尺度滞后或结构化特征变换，而非仅微调既有正则超参。",
    ),
    "cross_target": (
        DIMENSION_LABELS.get("cross_target", "跨目标耦合与联合状态"),
        "侧重跨目标联合状态耦合、因果控制方向性响应或符号保护结构，同时提升预测与反事实探针表现。",
    ),
    "anchor_baseline": (
        DIMENSION_LABELS.get("anchor_baseline", "基线与季节/廓线锚点构造"),
        "侧重季节/周期廓线锚点、稳健收缩先验、时间衰减样本权重或稳健损失以降低本地到隐藏期缩水。",
    ),
    "nonlinear_model": (
        DIMENSION_LABELS.get("nonlinear_model", "异构非线性模型族与容量"),
        "侧重引入或融合异构模型族（非线性树模型、状态空间、神经/预训练或独立制品），探索与主干误差低相关的预测结构。",
    ),
    "oof_stacking": (
        DIMENSION_LABELS.get("oof_stacking", "多尺度/多模型集成与因果 OOF 凸堆叠"),
        "侧重按预测时距拆分建模路径、多尺度融合或严格因果前推折（OOF）非负凸堆叠与自适应校准。",
    ),
    "residual_dynamics": (
        DIMENSION_LABELS.get("residual_dynamics", "残差时序动力学、门控与数值/一致性修复"),
        "侧重基线之上的一阶/二阶残差演化、自回归误差校正、状态门控或物理守恒/边界修正路径。",
    ),
    "harness_workflow": (
        DIMENSION_LABELS.get("harness_workflow", "内循环指令、技能、经验、钩子与流程"),
        "侧重优化内循环诊断流程、技能脚本或提交前护栏以提升样本内实验效率与本地验证可靠性。",
    ),
    "modular_capability": (
        "Mode A 模块化能力封装与建模增强（modules/）",
        '调用 `scaffold_module(..., scope="predictor")` 将可跨任务复用的确定性原语封装至 `modules/<id>/`'
        "（附 `contract_test.py` 并由 `template/predictor.py` 经 `harness_modules` 导入调用），"
        "在精简主文件复杂度的同时推进建模性能提升（完全保留快速通道资格）。",
    ),
}

MODULAR_CHARTER_MIN_LINES = 500
MODULAR_CHARTER_PLATEAU_LINES = 800


def _is_strictly_horizon_dominated(
    horizon_deltas: Mapping[str, float],
    rel_delta: float | None,
) -> bool:
    """True when a non-incumbent trails materially in scalar score AND loses on every measured horizon."""

    if not horizon_deltas or rel_delta is None:
        return False
    return (
        round(float(rel_delta), 6) < -STRICTLY_DOMINATED_LAG_THRESHOLD
        and max(float(v) for v in horizon_deltas.values()) <= 0.0
    )


def assign_beam_branch_charters(
    n_branches: int,
    *,
    parents: Sequence[Mapping[str, Any]] = (),
    incumbent_digest: str | None = None,
    coverage_audit: Mapping[str, Any] | None = None,
    fast_track_active: bool = False,
    model_tools_enabled: bool = False,
    incumbent_predictor_lines: int = 0,
    incumbent_module_count: int = 0,
    stagnant_rounds: int = 0,
    monolith_growing: bool = False,
    generation: int | None = None,
) -> list[dict[str, Any]]:
    """Assign complementary primary mechanism-axis focus themes across parallel beam branches.

    Draws unexplored/under-explored axes from ``audit_mechanism_coverage`` when available (filtering out
    ``harness_workflow`` under template-only fast-track), gives each parallel branch a distinct suggested
    ``dimension`` focus, and encourages complementary exploration while permitting cross-axis synthesis when
    empirical evidence warrants.

    - In Mode A (``model_tools_enabled=False``): whenever ``incumbent_predictor_lines >= 500`` and
      ``incumbent_module_count == 0`` (or ``>= 800`` with plateau/growing monolith), actively assigns a
      ``modular_capability`` charter to slot #2 (preserving branch 0 for domain/feature exploration and
      preserving ``fast_track`` eligibility).
    - In Mode B (``model_tools_enabled=True``): never starves domain/feature/coupling exploration on
      2-candidate runs (``n_branches == 2``). Below ``800L`` without monolith growth or stagnation, keeps
      ``[domain_axis, nonlinear_model]`` with an inline modularization tip; at ``>= 800L`` (or growing
      monolith / stagnation), rotates ``modular_capability`` against domain & model-family axes across
      rounds so domain/feature exploration stays alive every cycle (and on ``n_branches >= 3``, assigns
      ``modular_capability`` to slot #3 while preserving both domain and ``nonlinear_model`` slots).
    """

    count = max(1, int(n_branches))
    default_by_dim = {dim: (label, directive) for dim, label, directive in DEFAULT_ORTHOGONAL_MECHANISM_AXES}
    ranked_dims: list[tuple[str, str, str]] = []
    seen_dims: set[str] = set()
    seen_canonical: set[str] = set()

    if isinstance(coverage_audit, Mapping):
        rows_by_dim: dict[str, Mapping[str, Any]] = {}
        for row in coverage_audit.get("rows") or ():
            if isinstance(row, Mapping) and row.get("dimension"):
                rows_by_dim[str(row["dimension"])] = row

        def _append_dim(dim_id: str) -> None:
            canon_id = canonical_exploration_dimension(dim_id)
            if not dim_id or dim_id in seen_dims or canon_id in seen_canonical:
                return
            if fast_track_active and canon_id == "harness_workflow":
                return
            row = rows_by_dim.get(dim_id)
            if dim_id in default_by_dim:
                lbl, desc = default_by_dim[dim_id]
            elif canon_id in _CANONICAL_DIMENSION_DIRECTIVES:
                lbl, desc = _CANONICAL_DIMENSION_DIRECTIVES[canon_id]
            else:
                lbl = str((row or {}).get("label") or dim_id)
                desc = f"围绕维度 `{dim_id}` 探索实质性新机制，优先与并行兄弟分支形成互补。"
            if row and row.get("label"):
                lbl = str(row["label"])
            seen_dims.add(dim_id)
            seen_canonical.add(canon_id)
            ranked_dims.append((dim_id, lbl, desc))

        for dim_id in coverage_audit.get("blind_spots") or ():
            _append_dim(str(dim_id))
        for dim_id in coverage_audit.get("under_explored") or ():
            _append_dim(str(dim_id))
        remaining_rows = sorted(
            (
                (
                    int(r.get("candidates") or 0),
                    int(r.get("screen_variants") or 0),
                    int(r.get("wins") or 0),
                    str(r.get("dimension") or ""),
                )
                for r in rows_by_dim.values()
                if str(r.get("dimension") or "") not in seen_dims
            ),
            key=lambda item: (item[0], item[1], item[2], item[3]),
        )
        for _, _, _, dim_id in remaining_rows:
            _append_dim(dim_id)

    for dim_id, lbl, desc in DEFAULT_ORTHOGONAL_MECHANISM_AXES:
        canon_id = canonical_exploration_dimension(dim_id)
        if dim_id not in seen_dims and canon_id not in seen_canonical:
            seen_dims.add(dim_id)
            seen_canonical.add(canon_id)
            ranked_dims.append((dim_id, lbl, desc))

    # When Mode B model tools are enabled and >= 2 branches run, reserve the model-family axis
    # (canonical "nonlinear_model" / legacy "model_family") for an exploration branch without duplicating it.
    if model_tools_enabled and count >= 2:
        mf_idx = next(
            (i for i, item in enumerate(ranked_dims) if canonical_exploration_dimension(item[0]) == "nonlinear_model"),
            None,
        )
        if mf_idx is not None and mf_idx >= count:
            mf_item = ranked_dims.pop(mf_idx)
            ranked_dims.insert(1, mf_item)
        elif mf_idx == 0 and len(ranked_dims) > 1:
            # Keep branch 0 on an orthogonal feature/coupling axis and branch 1 on model-family exploration
            ranked_dims[0], ranked_dims[1] = ranked_dims[1], ranked_dims[0]

    assigned: list[tuple[str, str, str]] = [ranked_dims[i % len(ranked_dims)] for i in range(count)]

    pred_l = max(0, int(incumbent_predictor_lines or 0))
    mod_cnt = max(0, int(incumbent_module_count or 0))
    stag = max(0, int(stagnant_rounds or 0))
    need_modular_charter = bool(
        (pred_l >= MODULAR_CHARTER_MIN_LINES and mod_cnt == 0)
        or (pred_l >= MODULAR_CHARTER_PLATEAU_LINES and (stag >= 1 or monolith_growing))
    )
    inline_modular_hint_idx: int | None = None
    if need_modular_charter and count >= 2:
        mod_lbl, mod_desc = _CANONICAL_DIMENSION_DIRECTIVES["modular_capability"]
        mod_item = ("modular_capability", mod_lbl, mod_desc)
        if not model_tools_enabled:
            assigned[1] = mod_item
        elif count >= 3:
            # Mode B with >=3 slots: preserve branch 0 (domain/feature) + branch 1 (nonlinear_model)
            # and place modular_capability in branch 2 so all three axes coexist.
            assigned[2] = mod_item
        else:
            # Mode B with count == 2: never lock ["nonlinear_model", "modular_capability"] every round
            # (which starves domain/feature/coupling exploration).
            mode_b_modular_warranted = bool(
                (pred_l >= MODULAR_CHARTER_PLATEAU_LINES and (mod_cnt == 0 or stag >= 1 or monolith_growing))
                or (pred_l >= MODULAR_CHARTER_MIN_LINES and mod_cnt == 0 and (monolith_growing or stag >= 1))
            )
            if not mode_b_modular_warranted:
                inline_modular_hint_idx = 0
            else:
                audit_cands = (
                    sum(
                        int(r.get("candidates") or 0)
                        for r in (coverage_audit.get("rows") or ())
                        if isinstance(r, Mapping)
                    )
                    if isinstance(coverage_audit, Mapping)
                    else 0
                )
                if generation is not None:
                    rot_idx = max(0, int(generation))
                else:
                    rot_idx = max(stag, audit_cands // max(1, count)) + (1 if monolith_growing else 0)
                domain_item = assigned[0]
                model_item = assigned[1]
                if pred_l > 1000 and mod_cnt == 0:
                    # Above the 1000L monolith maintainability gate: keep modular_capability active
                    # while alternating branch 0 between domain/feature and nonlinear_model.
                    assigned[0] = domain_item if (rot_idx % 2 == 0) else model_item
                    assigned[1] = mod_item
                elif rot_idx % 2 == 0:
                    # Even cadence: keep [domain_axis, nonlinear_model] with inline modularization hint
                    assigned[0] = domain_item
                    assigned[1] = model_item
                    inline_modular_hint_idx = 0
                else:
                    # Odd cadence: pair modular_capability with domain_axis on first odd cycle and
                    # nonlinear_model on alternate odd cycle, keeping domain exploration alive >= 75% of rounds.
                    assigned[0] = domain_item if ((rot_idx // 2) % 2 == 0) else model_item
                    assigned[1] = mod_item

    charters: list[dict[str, Any]] = []
    for idx in range(count):
        dim_id, lbl, desc = assigned[idx]
        p_info = parents[idx] if idx < len(parents) else {}
        p_dig = str(p_info.get("digest") or "")
        is_inc_fork = bool(
            idx > 0
            and (
                str(p_info.get("role") or "") == "incumbent_fork"
                or (incumbent_digest and p_dig and p_dig == incumbent_digest)
            )
        )
        sibling_axes = [
            f"分支 {j + 1}：`{assigned[j][0]}`（{assigned[j][1]}）"
            for j in range(count)
            if j != idx
        ]
        lines = [
            f"- **建议优先主攻方向**：`{dim_id}`（{lbl}）—— {desc}",
        ]
        if dim_id == "modular_capability":
            lines.append(
                f"- **Mode A 模块化任务书（当前 `predictor.py` {pred_l} 行、`modules/` {mod_cnt} 个）**："
                '请调用 `scaffold_module(..., scope="predictor")` 封装至少 1 个通用跨任务确定性原语至 '
                "`modules/<id>/`（附 `contract_test.py` 并由 `template/predictor.py` 经 `harness_modules` 导入调用），"
                "同步推进建模性能改进；`scope=\"predictor\"` **保留自动快速通道**，"
                "精简 `>= 15%`（或抽离 `>= 100` 行）可触发 `pareto_modularize`，"
                "主指标 `improved` 接近打平（`|Δ差| <= 0.001`）时优先采纳含已验活跃 `modules/` 的候选。"
            )
        elif need_modular_charter and (count == 1 or inline_modular_hint_idx == idx):
            lines.append(
                f"- **Mode A 模块化抽离建议（当前 `predictor.py` {pred_l} 行、`modules/` {mod_cnt} 个）**："
                '可在推进本轴建模的同时调用 `scaffold_module(..., scope="predictor")` '
                "抽离通用确定性原语至 `modules/<id>/`（附 `contract_test.py`，保留快速通道）。"
            )
        if is_inc_fork:
            lines.append(
                "- **同源在任分叉互补侧重**：本分支与分支 1 共享同一在任起点，建议优先沿着上述机制方向探索与分支 1 "
                "误差低相关的差异化思路，减少重复局部微调。"
            )
        if sibling_axes:
            lines.append(
                f"- **并行兄弟分支侧重**：{'；'.join(sibling_axes)}"
                "（建议保持整体方向互补；当本地双折或探针证据表明跨轴协同/组合更优时，允许并鼓励进行跨轴综合）。"
            )
        entry: dict[str, Any] = {
            "branch_index": idx,
            "dimension": dim_id,
            "label": lbl,
            "directive": desc,
            "incumbent_fork": is_inc_fork,
            "excluded_dimensions": [assigned[j][0] for j in range(count) if j != idx],
            "markdown": "\n".join(lines),
        }
        if dim_id == "modular_capability":
            entry["modular_capability"] = True
            entry["preserves_fast_track"] = True
        charters.append(entry)
    return charters


def _normalize_horizon_key(key: Any) -> str | None:
    """Return canonical horizon key for strictly positive ints or unit/domain-qualified horizon keys."""

    if isinstance(key, bool):
        return None
    if isinstance(key, int):
        return str(key) if key > 0 else None
    if not isinstance(key, str):
        return None
    s = key.strip()
    if not s:
        return None
    if s.isascii() and s.isdigit():
        h = int(s)
        return str(h) if h > 0 else None
    if _QUALIFIED_HORIZON_RE.fullmatch(s):
        return s
    return None


def _horizon_key_order(key: str) -> tuple[int, str, int, str]:
    if key.isascii() and key.isdigit():
        return (0, "", int(key), key)
    m = _QUALIFIED_HORIZON_RE.fullmatch(key)
    if m:
        sep_idx = len(key) - len(m.group(1)) - 1
        return (1, key[:sep_idx], int(m.group(1)), key)
    return (2, key, 0, key)


def _extract_horizon_deltas(source: Mapping[str, Any] | None) -> dict[str, float]:
    """Extract finite per-horizon deltas keyed by positive integer or unit-qualified horizon string."""

    if not isinstance(source, Mapping):
        return {}
    raw = source.get("horizons") if "horizons" in source else source
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for key, val in raw.items():
        norm_key = _normalize_horizon_key(key)
        if norm_key is None:
            continue
        v = finite_float(val)
        if v is not None:
            out[norm_key] = round(v, 6)
    return out


def _reanchor_horizon_deltas(
    deltas: Mapping[str, float], adopted_inc_deltas: Mapping[str, float]
) -> dict[str, float]:
    """Re-anchor horizon deltas from the pre-adoption incumbent onto a newly adopted incumbent."""

    if not deltas or not adopted_inc_deltas:
        return dict(deltas)
    return {
        h: round(float(val) - float(adopted_inc_deltas[h]), 6)
        for h, val in deltas.items()
        if h in adopted_inc_deltas
    }


def _sorted_horizons(horizon_deltas: Mapping[str, Any] | None) -> list[tuple[str, float]]:
    if not isinstance(horizon_deltas, Mapping):
        return []
    items: list[tuple[str, float]] = []
    for k, raw in horizon_deltas.items():
        norm_key = _normalize_horizon_key(k)
        if norm_key is None:
            continue
        v = finite_float(raw)
        if v is not None:
            items.append((norm_key, float(v)))
    items.sort(key=lambda kv: _horizon_key_order(kv[0]))
    return items


def _horizon_complementarity(
    item: Mapping[str, Any],
) -> tuple[list[tuple[str, float]], list[tuple[str, float]], list[tuple[str, float]]]:
    """Return ``(wins, lags, all_sorted)`` for one non-incumbent frontier elite relative to incumbent."""

    ordered = _sorted_horizons(item.get("horizon_deltas"))
    wins = [(h, v) for h, v in ordered if v >= HORIZON_COMPLEMENT_MIN_WIN]
    lags = [(h, v) for h, v in ordered if v <= HORIZON_COMPLEMENT_MIN_LAG]
    return wins, lags, ordered


def _candidate_score(decision: Mapping[str, Any]) -> tuple[float | None, float, float | None]:
    """Return ``(mean_candidate_score, win_rate, min_task_delta)`` from a suite decision."""

    tasks = [t for t in (decision.get("tasks") or ()) if isinstance(t, Mapping)]
    cand_scores = [v for t in tasks if (v := finite_float(t.get("candidate"))) is not None]
    deltas = [v for t in tasks if (v := finite_float(t.get("delta"))) is not None]
    mean_score = (sum(cand_scores) / len(cand_scores)) if cand_scores else None
    win_rate = (sum(1 for d in deltas if d > 0.0) / len(deltas)) if deltas else 0.0
    min_delta = min(deltas) if deltas else None
    return mean_score, win_rate, min_delta


def _demoted_incumbent_stats(
    decision: Mapping[str, Any],
    *,
    new_inc_score: float | None = None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Derive ``(same_round_score, delta_vs_new_inc, win_rate, min_task_delta)`` for a demoted
    incumbent directly from the same round's winning adoption ``decision``."""

    tasks = [t for t in (decision.get("tasks") or ()) if isinstance(t, Mapping)]
    task_deltas = [v for t in tasks if (v := finite_float(t.get("delta"))) is not None]
    inc_scores = [v for t in tasks if (v := finite_float(t.get("incumbent"))) is not None]
    win_delta = finite_float(decision.get("delta"))
    if win_delta is not None:
        demoted_delta: float | None = -win_delta
    elif task_deltas:
        demoted_delta = -(sum(task_deltas) / len(task_deltas))
    else:
        demoted_delta = None
    if inc_scores:
        demoted_score: float | None = sum(inc_scores) / len(inc_scores)
    elif new_inc_score is not None and demoted_delta is not None:
        demoted_score = new_inc_score + demoted_delta
    else:
        demoted_score = None
    demoted_win_rate = (
        (sum(1 for d in task_deltas if d < 0.0) / len(task_deltas))
        if task_deltas
        else None
    )
    if task_deltas:
        demoted_min_task_delta: float | None = min(-d for d in task_deltas)
    elif demoted_delta is not None:
        demoted_min_task_delta = demoted_delta
    else:
        demoted_min_task_delta = None
    return demoted_score, demoted_delta, demoted_win_rate, demoted_min_task_delta


def _incumbent_score_from_episodes(
    episodes: Sequence[Mapping[str, Any]],
    incumbent_digest: str,
    *,
    eval_scale: str = "",
) -> float | None:
    """Mean per-task usable score of ``incumbent_digest`` from a round's episodes on ``eval_scale``."""

    want_scale = _normalize_eval_scale(eval_scale)
    by_task: dict[str, list[float]] = {}
    for ep in episodes:
        if not isinstance(ep, Mapping) or ep.get("harness") != incumbent_digest:
            continue
        score = finite_float(ep.get("score"))
        if score is None or ep.get("status") not in SCORED_STATUSES:
            continue
        if not score_usable(ep.get("score_status"), ep.get("score_rejudged")):
            continue
        if want_scale:
            ep_scale = _normalize_eval_scale(ep.get("eval_scale"))
            if not ep_scale and ep.get("fast_track") is not None:
                ep_scale = EVAL_SCALE_TEMPLATE if bool(ep.get("fast_track")) else EVAL_SCALE_EPISODE
            if ep_scale and ep_scale != want_scale:
                continue
        task_id = str(ep.get("task") or "")
        if task_id:
            by_task.setdefault(task_id, []).append(score)
    if not by_task:
        return None
    means = [sum(vals) / len(vals) for vals in by_task.values() if vals]
    return (sum(means) / len(means)) if means else None


def _normalize_eval_scale(raw: Any) -> str:
    s = str(raw or "").strip()
    if s in (EVAL_SCALE_TEMPLATE, EVAL_SCALE_EPISODE):
        return s
    return ""


def _entry_scores_by_scale(item: Mapping[str, Any] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(item, Mapping):
        return out
    raw_map = item.get("scores_by_scale")
    if isinstance(raw_map, Mapping):
        for k, v in raw_map.items():
            sc_k = _normalize_eval_scale(k)
            val = finite_float(v)
            if sc_k and val is not None:
                out[sc_k] = round(val, 6)
    item_scale = _normalize_eval_scale(item.get("eval_scale"))
    item_score = finite_float(item.get("score"))
    if item_scale and item_score is not None and item_scale not in out:
        out[item_scale] = round(item_score, 6)
    return out


def _same_scale_score(item: Mapping[str, Any] | None, active_scale: str) -> float | None:
    """Return ``item``'s score on ``active_scale``, or ``None`` if only measured on an incompatible scale."""

    if not isinstance(item, Mapping):
        return None
    if not active_scale:
        return finite_float(item.get("score"))
    by_scale = _entry_scores_by_scale(item)
    if active_scale in by_scale:
        return by_scale[active_scale]
    item_scale = _normalize_eval_scale(item.get("eval_scale"))
    if item_scale and item_scale != active_scale:
        return None
    if by_scale:
        return None
    return finite_float(item.get("score"))


def _infer_round_eval_scale(
    *,
    eval_scale: str | None,
    round_candidates: Sequence[Mapping[str, Any]],
    round_episodes: Sequence[Mapping[str, Any]],
) -> str:
    explicit = _normalize_eval_scale(eval_scale)
    if explicit:
        return explicit
    usable_eps = [
        ep
        for ep in round_episodes
        if isinstance(ep, Mapping)
        and (
            (ep.get("status") in SCORED_STATUSES and score_usable(ep.get("score_status"), ep.get("score_rejudged")))
            or ep.get("fast_track") is not None
        )
    ]
    if usable_eps:
        return EVAL_SCALE_TEMPLATE if all(bool(ep.get("fast_track")) for ep in usable_eps) else EVAL_SCALE_EPISODE
    cand_scales: list[str] = []
    ft_flags: list[bool] = []
    for cand in round_candidates:
        if not isinstance(cand, Mapping):
            continue
        dec = cand.get("decision") if isinstance(cand.get("decision"), Mapping) else {}
        sc = _normalize_eval_scale(cand.get("eval_scale") or dec.get("eval_scale"))
        if sc:
            cand_scales.append(sc)
        if cand.get("fast_track") is not None:
            ft_flags.append(bool(cand.get("fast_track")))
        elif dec.get("fast_track") is not None:
            ft_flags.append(bool(dec.get("fast_track")))
    if cand_scales:
        return EVAL_SCALE_TEMPLATE if all(s == EVAL_SCALE_TEMPLATE for s in cand_scales) else EVAL_SCALE_EPISODE
    if ft_flags:
        return EVAL_SCALE_TEMPLATE if all(ft_flags) else EVAL_SCALE_EPISODE
    return ""


def _candidate_eval_scale(
    cand: Mapping[str, Any],
    round_episodes: Sequence[Mapping[str, Any]],
    *,
    fallback_scale: str = "",
) -> str:
    """Infer an individual candidate's canonical ``eval_scale`` so mixed rounds never cross-stamp scales."""

    dec = cand.get("decision") if isinstance(cand.get("decision"), Mapping) else {}
    explicit = _normalize_eval_scale(cand.get("eval_scale") or dec.get("eval_scale"))
    if explicit:
        return explicit
    if cand.get("fast_track") is not None:
        return EVAL_SCALE_TEMPLATE if bool(cand.get("fast_track")) else EVAL_SCALE_EPISODE
    if dec.get("fast_track") is not None:
        return EVAL_SCALE_TEMPLATE if bool(dec.get("fast_track")) else EVAL_SCALE_EPISODE
    cand_dig = str(cand.get("digest") or "")
    cand_name = str(cand.get("name") or "")
    matched_eps = [
        ep
        for ep in round_episodes
        if isinstance(ep, Mapping)
        and (
            (cand_dig and str(ep.get("harness") or "") == cand_dig)
            or (cand_name and str(ep.get("candidate") or "") == cand_name)
        )
        and (
            (ep.get("status") in SCORED_STATUSES and score_usable(ep.get("score_status"), ep.get("score_rejudged")))
            or ep.get("fast_track") is not None
            or _normalize_eval_scale(ep.get("eval_scale"))
        )
    ]
    if matched_eps:
        ep_scales = []
        for ep in matched_eps:
            esc = _normalize_eval_scale(ep.get("eval_scale"))
            if not esc and ep.get("fast_track") is not None:
                esc = EVAL_SCALE_TEMPLATE if bool(ep.get("fast_track")) else EVAL_SCALE_EPISODE
            if esc:
                ep_scales.append(esc)
        if ep_scales:
            return EVAL_SCALE_TEMPLATE if all(s == EVAL_SCALE_TEMPLATE for s in ep_scales) else EVAL_SCALE_EPISODE
    return _normalize_eval_scale(fallback_scale)


def _is_disqualified_elite_decision(reason: str, decision: Mapping[str, Any], *, passed: bool) -> bool:
    return is_disqualified_elite_decision(reason, decision, passed=passed)


def _member_key(item: Mapping[str, Any]) -> str:
    return str(item.get("behavior") or item.get("digest") or "")


def _elite_rank_key(
    item: Mapping[str, Any],
    incumbent_score: float | None,
    *,
    active_scale: str = "",
) -> tuple[Any, ...]:
    """Deterministic ranking key for non-incumbent elite candidates (higher is better).

    Prioritizes same-scale measured gain over incompatible-scale prior deltas so cross-scale
    deltas are never compared directly against active-scale ``score - incumbent_score``.
    """

    score = _same_scale_score(item, active_scale)
    delta = finite_float(item.get("delta"))
    item_scale = _normalize_eval_scale(item.get("eval_scale"))
    is_same_scale = bool(
        (score is not None and incumbent_score is not None)
        or (active_scale and item_scale == active_scale)
        or (not active_scale)
    )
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
        is_same_scale,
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
    eval_scale: str | None = None,
) -> list[dict[str, Any]]:
    """Select the bounded top-``K`` distinct elite frontier after a round finishes.

    Slot 0 is always the formally adopted ``incumbent``. Remaining ``K - 1`` slots
    keep the best distinct competitive candidates from ``prev_frontier`` and this
    round's compared candidates (skipping baseline ``seed`` once superseded, lagging
    elites beyond ``ELITE_LAG_TOLERANCE``, and missing-task, pruned, probe/diagnostic
    gate-failed, or timeout-tainted candidates). Preserves ``eval_scale`` purity so
    scores are never subtracted across ``template_direct`` vs ``agent_episode`` rounds.
    Always returns between ``1`` and ``max(1, beam_width)`` entries.
    """

    k = max(1, min(MAX_BEAM_WIDTH, int(beam_width)))
    active_scale = _infer_round_eval_scale(
        eval_scale=eval_scale,
        round_candidates=round_candidates,
        round_episodes=round_episodes,
    )
    inc_score = incumbent_score
    if inc_score is None:
        inc_score = _incumbent_score_from_episodes(
            round_episodes, incumbent_digest, eval_scale=active_scale
        )
    prev_inc = next((item for item in prev_frontier if item.get("digest") == incumbent_digest), None)
    if inc_score is None and prev_inc is not None:
        inc_score = _same_scale_score(prev_inc, active_scale)

    inc_beh = incumbent_behavior
    if not inc_beh:
        for item in (*round_candidates, *prev_frontier):
            if item.get("digest") == incumbent_digest and item.get("behavior"):
                inc_beh = str(item["behavior"])
                break

    inc_gen = int(prev_inc.get("generation", generation)) if prev_inc is not None else int(generation)
    inc_scores_by_scale = _entry_scores_by_scale(prev_inc)
    if active_scale and inc_score is not None:
        inc_scores_by_scale[active_scale] = round(inc_score, 6)
    inc_entry_scale = active_scale or _normalize_eval_scale((prev_inc or {}).get("eval_scale"))
    inc_entry: dict[str, Any] = {
        "digest": incumbent_digest,
        "behavior": inc_beh or incumbent_digest,
        "label": incumbent_label,
        "score": round(inc_score, 6) if inc_score is not None else None,
        "delta": 0.0,
        "generation": inc_gen,
        "role": "incumbent",
        "passed": True,
        **({"eval_scale": inc_entry_scale} if inc_entry_scale else {}),
        **({"scores_by_scale": inc_scores_by_scale} if inc_scores_by_scale else {}),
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
        if existing is None or _elite_rank_key(
            candidate_item, inc_score, active_scale=active_scale
        ) > _elite_rank_key(existing, inc_score, active_scale=active_scale):
            pool_by_key[key] = candidate_item

    # Track prior frontier scores by (digest, eval_scale) so mixed rounds never subtract across scales.
    prev_scores_by_scale: dict[tuple[str, str], float] = {}
    prev_scores_untyped: dict[str, float] = {}
    prev_inc_digest = ""
    for idx_p, item in enumerate(prev_frontier):
        p_dig = str(item.get("digest") or "")
        if not p_dig:
            continue
        if idx_p == 0 or item.get("role") == "incumbent":
            prev_inc_digest = p_dig
        for sc_k, sc_v in _entry_scores_by_scale(item).items():
            prev_scores_by_scale[(p_dig, sc_k)] = sc_v
        p_sc = _same_scale_score(item, active_scale)
        if p_sc is not None:
            if active_scale:
                prev_scores_by_scale.setdefault((p_dig, active_scale), p_sc)
            else:
                prev_scores_untyped[p_dig] = p_sc

    # When a new incumbent is adopted in this round, capture its per-horizon deltas against the old incumbent so
    # retained elites and sibling candidates can be re-anchored onto the new incumbent's horizon baseline.
    adopted_in_round = any(str(cand.get("digest") or "") == incumbent_digest for cand in round_candidates)
    incumbent_changed = bool(
        incumbent_digest
        and (
            (prev_inc_digest and incumbent_digest != prev_inc_digest)
            or (not prev_inc_digest and adopted_in_round)
        )
    )
    adopted_decision: Mapping[str, Any] | None = None
    adopted_inc_h: dict[str, float] = {}
    adopted_win_delta: float | None = None
    adopted_scale: str = active_scale
    if incumbent_changed:
        for cand in round_candidates:
            if str(cand.get("digest") or "") == incumbent_digest and isinstance(cand.get("decision"), Mapping):
                adopted_decision = cand["decision"]
                adopted_inc_h = _extract_horizon_deltas(adopted_decision)
                adopted_win_delta = finite_float(adopted_decision.get("delta"))
                adopted_scale = _candidate_eval_scale(cand, round_episodes, fallback_scale=active_scale)
                break

    # Retain eligible prior elites (always re-anchored on same-scale scores or paired delta; never subtract
    # across incompatible scales, never keep superseded seed, and never carry stale passed=True immunity).
    for item in prev_frontier:
        dig = str(item.get("digest") or "")
        if not dig or dig == incumbent_digest:
            continue
        if (seed_digest and dig == seed_digest) or (
            item.get("role") == "incumbent" and int(item.get("generation") or 0) == 0
        ):
            continue
        item_scores_by_scale = _entry_scores_by_scale(item)
        item_own_scale = _normalize_eval_scale(item.get("eval_scale"))
        score = _same_scale_score(item, active_scale)
        raw_prev_score = finite_float(item.get("score"))
        prior_delta = finite_float(item.get("delta"))
        win_rate = float(item.get("win_rate") or 0.0)
        min_task_delta = finite_float(item.get("min_task_delta"))
        entry_scale = item_own_scale
        if incumbent_changed and dig == prev_inc_digest and adopted_decision is not None:
            dem_score, dem_delta, dem_wr, dem_min_td = _demoted_incumbent_stats(
                adopted_decision, new_inc_score=inc_score
            )
            if dem_score is not None:
                score = dem_score
            else:
                ep_prev_score = _incumbent_score_from_episodes(round_episodes, prev_inc_digest)
                if ep_prev_score is not None:
                    score = ep_prev_score
            if active_scale:
                entry_scale = active_scale
                if score is not None:
                    item_scores_by_scale[active_scale] = round(score, 6)
            if dem_delta is not None:
                rel_delta: float | None = dem_delta
            elif score is not None and inc_score is not None:
                rel_delta = score - inc_score
            else:
                rel_delta = prior_delta
            if dem_wr is not None:
                win_rate = dem_wr
            if dem_min_td is not None:
                min_task_delta = dem_min_td
        else:
            if score is not None and inc_score is not None:
                rel_delta = score - inc_score
                if active_scale:
                    entry_scale = active_scale
                    item_scores_by_scale[active_scale] = round(score, 6)
            elif (
                incumbent_changed
                and prior_delta is not None
                and adopted_win_delta is not None
                and (not adopted_scale or not item_own_scale or item_own_scale == adopted_scale)
            ):
                # Never subtract an agent_episode win delta from a template_direct prior delta (or vice versa).
                rel_delta = prior_delta - adopted_win_delta
            else:
                rel_delta = prior_delta
        if rel_delta is not None and round(rel_delta, 6) < -ELITE_LAG_TOLERANCE:
            continue
        prev_h = _extract_horizon_deltas(item.get("horizon_deltas"))
        if incumbent_changed:
            if adopted_inc_h:
                if dig == prev_inc_digest:
                    reanchored_h = {h: round(-v, 6) for h, v in adopted_inc_h.items()}
                else:
                    reanchored_h = _reanchor_horizon_deltas(prev_h, adopted_inc_h) if prev_h else {}
            else:
                reanchored_h = {}
        else:
            reanchored_h = prev_h
        if _is_strictly_horizon_dominated(reanchored_h, rel_delta):
            continue
        kept_score = score if score is not None else raw_prev_score
        retained: dict[str, Any] = {
            "digest": dig,
            "behavior": str(item.get("behavior") or dig),
            "label": str(item.get("label") or dig[:12]),
            "score": round(kept_score, 6) if kept_score is not None else None,
            "delta": round(rel_delta, 6) if rel_delta is not None else None,
            "win_rate": round(win_rate, 4),
            "min_task_delta": round(min_task_delta, 6) if min_task_delta is not None else None,
            "generation": int(item.get("generation") or 0),
            "role": "elite",
            "passed": False,
            **({"eval_scale": entry_scale} if entry_scale else {}),
            **({"scores_by_scale": item_scores_by_scale} if item_scores_by_scale else {}),
        }
        if reanchored_h:
            retained["horizon_deltas"] = reanchored_h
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
        passed = bool(decision.get("adopted")) or cand.get("status") in ("adopted", "passed")
        if cand.get("missing") or _is_disqualified_elite_decision(reason, decision, passed=passed):
            continue
        delta = finite_float(decision.get("delta"))
        if delta is None:
            continue
        contaminated, _, _ = candidate_judge_timeout_info(fake_round, cand)
        if contaminated:
            continue
        mean_score, win_rate, min_task_delta = _candidate_score(decision)
        cand_scale = _candidate_eval_scale(cand, round_episodes, fallback_scale=active_scale)
        same_scale_as_inc = bool(
            not active_scale or not cand_scale or cand_scale == active_scale
        )
        base_obj = cand.get("base") if isinstance(cand.get("base"), Mapping) else {}
        beam_parent = str(cand.get("beam_parent") or base_obj.get("digest") or "")
        parent_prev_score = (
            prev_scores_by_scale.get((beam_parent, cand_scale))
            if cand_scale
            else prev_scores_untyped.get(beam_parent)
        )
        is_non_inc_branch = bool(
            beam_parent
            and beam_parent != incumbent_digest
            and beam_parent != prev_inc_digest
            and parent_prev_score is not None
        )
        parent_gain = (
            round(mean_score - parent_prev_score, 6)
            if (is_non_inc_branch and mean_score is not None and parent_prev_score is not None)
            else None
        )
        improved_over_branch_parent = bool(parent_gain is not None and parent_gain > 0.0)
        if not passed and delta <= 0.0 and not improved_over_branch_parent:
            continue
        # Express candidate's score on the same scale relative to post-round incumbent; never subtract cross-scale.
        rel_delta = (
            (mean_score - inc_score)
            if (same_scale_as_inc and mean_score is not None and inc_score is not None)
            else delta
        )
        if round(rel_delta, 6) < -ELITE_LAG_TOLERANCE:
            continue
        cand_h = _extract_horizon_deltas(decision)
        if incumbent_changed:
            cand_h = (
                _reanchor_horizon_deltas(cand_h, adopted_inc_h)
                if (cand_h and adopted_inc_h and (not adopted_scale or not cand_scale or cand_scale == adopted_scale))
                else {}
            )
        if _is_strictly_horizon_dominated(cand_h, rel_delta):
            continue
        cand_scores_by_scale: dict[str, float] = {}
        if cand_scale and mean_score is not None:
            cand_scores_by_scale[cand_scale] = round(mean_score, 6)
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
            **({"eval_scale": cand_scale} if cand_scale else {}),
            **({"scores_by_scale": cand_scores_by_scale} if cand_scores_by_scale else {}),
        }
        if cand_h:
            entry["horizon_deltas"] = cand_h
        if beam_parent:
            entry["beam_parent"] = beam_parent
        if parent_gain is not None:
            entry["parent_gain"] = parent_gain
        _consider(entry)

    viable = sorted(
        pool_by_key.values(),
        key=lambda item: _elite_rank_key(item, inc_score, active_scale=active_scale),
        reverse=True,
    )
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
            eval_scale=round_eval_scale(round_),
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
    incumbent_local_score: float | None = None,
    branch_charter: Mapping[str, Any] | str | None = None,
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
        f"`{p_label}` 的 `template/`；聚焦 `template/`（或配对精简笔记更新）可沿用模板直评快速通道，"
        "若需实质调整工作流/指令层则会由宿主自动转入配对内循环实测。"
        if fast_track_active and not parent_is_inc
        else f"`candidates/` 下的 {branch_quota} 个候选目录均已初始化为该版本的完整副本。"
    )
    inc_local = finite_float(incumbent_local_score)
    incumbent_is_naive = inc_local is not None and inc_local <= COLD_START_NAIVE_LOCAL_SCORE
    crossover_hints: list[str] = []
    if not parent_is_inc:
        p_wins, p_lags, _ = _horizon_complementarity(parent)
        if p_wins and p_lags:
            win_s = "、".join(f"`h={h}`（{v:+.4f}）" for h, v in p_wins)
            lag_s = "、".join(f"`h={h}`（{v:+.4f}）" for h, v in p_lags)
            lag_hs = "/".join(f"`h={h}`" for h, _ in p_lags)
            if incumbent_is_naive:
                crossover_hints.append(
                    f"- **跨分支分时距短板定向补强（冷启动）**：本分支相对在任主干已在 {win_s} 显著领先，"
                    f"但在 {lag_s} 存在负亏空。当前在任主干模板仍为朴素基线"
                    f"（本地均分 ≤ {COLD_START_NAIVE_LOCAL_SCORE:.2f}），"
                    "**切勿从 `incumbent/template/` 移植朴素预测路径**；"
                    "优先查阅 `evidence/triage.md` 顶部高价值内循环实证与 "
                    f"`evidence/episodes/*/best_attempt/`（或 `submission/`）中在 {lag_hs} 表现突出的代码定向补强短板。"
                )
            else:
                crossover_hints.append(
                    f"- **跨分支分时距互补杂交（建议优先）**：本分支相对在任主干已在 {win_s} 显著领先，"
                    f"但背负 {lag_s} 负亏空。建议避免只在领先时距上反复微调而长期背负短板，"
                    f"优先对照当前在任主干 `incumbent/template/` 将其 {lag_hs} 路径定向移植进本分支以补齐短板。"
                )
    else:
        for idx_s, sib in enumerate(frontier):
            if idx_s == branch_index or _is_incumbent(sib, idx_s):
                continue
            s_wins, s_lags, _ = _horizon_complementarity(sib)
            if s_wins and max(v for _, v in s_wins) >= HORIZON_SIBLING_CROSSOVER_MIN_WIN:
                sib_lbl = str(sib.get("label") or str(sib.get("digest") or "")[:12])
                win_s = "、".join(f"`h={h}`（{v:+.4f}）" for h, v in s_wins)
                lag_clause = (
                    f"（仅在 {'、'.join(f'`h={h}`（{v:+.4f}）' for h, v in s_lags)} 落后）"
                    if s_lags
                    else ""
                )
                lag_hs = "/".join(f"`h={h}`" for h, _ in s_lags) if s_lags else "落后时距"
                if incumbent_is_naive:
                    crossover_hints.append(
                        f"- **跨分支分时距互补杂交（冷启动）**：并行精英分支 `{sib_lbl}` 在 {win_s} 显著领先在任主干"
                        f"{lag_clause}；当前在任主干模板仍为朴素基线（本地均分 ≤ {COLD_START_NAIVE_LOCAL_SCORE:.2f}），"
                        f"建议不要沿用朴素 `incumbent/template/` 路径，优先参考 `archive/{sib_lbl}/template/` "
                        f"并结合 `evidence/triage.md` 与 `evidence/episodes/*/best_attempt/`（或 `submission/`）中在 "
                        f"{lag_hs} 表现突出的内循环实证代码构建强模板。"
                    )
                else:
                    crossover_hints.append(
                        f"- **跨分支分时距互补杂交（建议优先）**：并行精英分支 `{sib_lbl}` 在 {win_s} 显著领先在任主干"
                        f"{lag_clause}；优先参考 `archive/{sib_lbl}/template/` 将其领先时距机制定向合入在任主干，"
                        "同时保留在任主干在优势时距上的表现。"
                    )

    charter_lines: list[str] = []
    if isinstance(branch_charter, Mapping):
        md = str(branch_charter.get("markdown") or "").strip()
        if md:
            charter_lines = ["", "### 本分支互补探索侧重", "", md]
    elif isinstance(branch_charter, str) and branch_charter.strip():
        charter_lines = ["", "### 本分支互补探索侧重", "", branch_charter.strip()]

    lines = [
        f"## 有限宽度 Top-{beam_width} 束进化（第 {generation} 代 · 分支 {branch_index + 1}/{total_branches}）",
        "",
        f"- **本分支独立进化起点**：`{p_label}`（`{p_dig}`）{score_txt}；{init_note}",
        f"- **严格容量上限**：本代全部 {total_branches} 个活跃分支合计只产出固定数量的新候选，评估后仅保留表现最好的 "
        f"**Top-{beam_width}** 个互异精英进入下一代，候选池绝不无限膨胀。",
        "- **独立性与互补性**：建议专注在当前起点谱系上做实质性改进，并与下列并行分支保持思路互补"
        "（若有本地双折或探针证据支持跨轴/跨分支组合，允许直接综合；"
        "所有分支的候选最终都会与在任版本同场配对评估并择优留存 Top-K）。",
        *crossover_hints,
        *charter_lines,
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
        if not item_is_inc:
            _, _, h_ord = _horizon_complementarity(item)
            if len(h_ord) >= 2 and (max(v for _, v in h_ord) - min(v for _, v in h_ord)) >= 0.002:
                h_txt = " / ".join(f"h{h}:{v:+.4f}" for h, v in h_ord)
                metrics.append(f"分时距 {h_txt}")
        m_txt = f"（{'，'.join(metrics)}）" if metrics else ""
        lines.append(f"- `{lbl}`（`{dig}`，{role_txt}）{m_txt}{marker}")
    return "\n".join(lines).rstrip() + "\n"


def is_seed_only_frontier(
    frontier: Sequence[Mapping[str, Any]],
    seed_digest: str | None,
) -> bool:
    """True when the active frontier contains only the initial ``seed_digest`` (cold-start state)."""

    seed_dig = str(seed_digest or "").strip()
    if not seed_dig:
        return False
    members = [item for item in frontier if isinstance(item, Mapping) and item.get("digest")]
    if not members:
        return True
    return len(members) == 1 and str(members[0].get("digest") or "") == seed_dig


__all__ = [
    "COLD_START_NAIVE_LOCAL_SCORE",
    "DEFAULT_ORTHOGONAL_MECHANISM_AXES",
    "MAX_BEAM_WIDTH",
    "STRICTLY_DOMINATED_LAG_THRESHOLD",
    "allocate_beam_slots",
    "assign_beam_branch_charters",
    "extract_frontier",
    "is_seed_only_frontier",
    "render_beam_brief",
    "select_top_k_frontier",
]
