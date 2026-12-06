"""Verified Evolutionary Experience Loop (VEEL): causal attribution, confirmation accounting,
ancestral lineage chains, local trial journaling, incremental playbook curation, and coverage auditing.

Design synthesis grounded in 2025-2026 RSI literature and EcologyRSI-DSH empirical ledger data:
- HGM-Dual + AFlow: hop-by-hop ancestral lineage causal chains (``lineage_chain.md``) listing what
  changed at each jump, per-horizon/group gains, and every failed/ineffective sibling branch tried
  directly off each ancestor node.
- IDM + AdMem: structured pre-test hypothesis frontmatter reconciled deterministically against local
  folds (``pre``/``uq``/``wf``) and hidden-stage outcomes into a 6-state confirmation verdict +
  expectation surprise log (``attribution_ledger.md``), driving lifecycle state transitions
  (``provisional`` -> ``confirmed`` | ``contested`` | ``absorbed_in_incumbent`` | ``refuted`` |
  ``deprecated``).
- MLE-STAR + AFlow: persistent ``screen_templates`` local trial journal (``trial_journal.md``) with
  automatic single-factor marginal & interaction ablation decomposition so local prototypes and
  falsified directions never evaporate between generations.
- ACE + ReasoningBank + MetaShare: strictly incremental, host-verified Experience Playbook
  (``experience_bank.md``) with anti-hallucination ledger-reference checking, dynamic dead-end
  feedback (superseding hardcoded regex-only blacklists), and a 7-dimension Task-Blind Mechanism
  Coverage Auditor.

Zero-leakage invariant: operates strictly on this run's training-task ledger records (plus
``related_runs`` only when explicitly passed via ``prior``, where imported entries stay
``inherited_provisional``). Sealed stages (``validation``, ``final_test``) and holdout tasks are
never read.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..kernel.canonical import finite_float

SCHEMA_PLAYBOOK = "ecogym.experience-playbook/1"
MAX_PLAYBOOK_ENTRIES = 36
MAX_LEDGER_ROWS = 24
MAX_JOURNAL_ROWS = 24
MAX_LINEAGE_HOPS = 16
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
})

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

# Domain-agnostic mechanism taxonomy: (mechanism_id, human_label, parent_dimension, compiled_pattern)
# Preserves all 5 legacy MECHANISM_CLUSTERS ids while covering real recurring mechanisms observed in ledgers.
MECHANISM_TAXONOMY: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        "online_ema_bias",
        "在线 EMA/递推偏差漂移修正",
        "residual_dynamics",
        re.compile(
            r"(?<![A-Za-z0-9])(ema_bias|bias_ema|online_bias|ewma|kalman_bias|drift_ema)"
            r"|在线偏差|递推偏差|在线反馈权重",
            re.I,
        ),
    ),
    (
        "tail_bias_calibration",
        "因果尾部均值偏差直接回加",
        "residual_dynamics",
        re.compile(
            r"(?<![A-Za-z0-9])(tail_bias|bias_corr|mean_bias_shift|residual_bias_add)"
            r"|尾部偏差校准|平均偏差加回|尾部偏差直接加",
            re.I,
        ),
    ),
    (
        "horizon_scalar_reweight",
        "分时距融合/收缩标量微调",
        "anchor_baseline",
        re.compile(
            r"(?<![A-Za-z0-9])(direct_w|w_direct|profile_shrink|blend_w|horizon_weight|shrink_factor|"
            r"profile_w(?:_mid|_long|_short)?|anomaly_w|anom_w)"
            r"|按时距分权|廓线权重(?:整体)?上调|残差阻尼|融合权重微调",
            re.I,
        ),
    ),
    (
        "profile_anchor_structure",
        "同相位季节廓线锚点结构调整",
        "anchor_baseline",
        re.compile(
            r"(?<![A-Za-z0-9])(skip_today|profile_anchor|seasonal_anchor|diurnal_anchor|profile_days|profile_k)"
            r"|同相位廓线锚|同刻廓线锚|跳过当日同相位|廓线\+(?:当日)?异常|输出端.{0,12}廓线.{0,8}收缩",
            re.I,
        ),
    ),
    (
        "profile_median_swap",
        "日廓线均值替换中位数/分位数",
        "anchor_baseline",
        re.compile(
            r"(?<![A-Za-z0-9_])(median_profile|profile_median|profile_quantile|diurnal_median|hod_median|"
            r"phase_median|trimmed_mean)(?![A-Za-z0-9_])"
            r"|中位数廓线|分位数廓线"
            r"|(?<![A-Za-z0-9_])(?:prof(?:ile)?|diurnal|hod|hour|phase|season|slot)(?![A-Za-z0-9_])[^\n]{0,48}"
            r"(?<![A-Za-z0-9_])(?:nanmedian|nanpercentile)(?![A-Za-z0-9_])"
            r"|(?<![A-Za-z0-9_])(?:nanmedian|nanpercentile)(?![A-Za-z0-9_])[^\n]{0,48}"
            r"(?<![A-Za-z0-9_])(?:prof(?:ile)?|diurnal|hod|hour|phase|season|slot)(?![A-Za-z0-9_])",
            re.I,
        ),
    ),
    (
        "exog_corr_rerank",
        "外生变量相关性重排/截断",
        "input_exog",
        re.compile(
            r"(?<![A-Za-z0-9])(corrcoef|spearman|top_k_exog|exog_rank|select_exog)"
            r"|相关性排序|一阶差分.{0,8}相关.{0,6}排序|相关度排序",
            re.I,
        ),
    ),
    (
        "exog_feature_engineering",
        "外生驱动优先级/同相位代理与列预算扩展",
        "input_exog",
        re.compile(
            r"(?<![A-Za-z0-9])(exog_priority|max_exog|_pick_exog|prev_cycle_exog|same_phase_exog|"
            r"driver_diff|cumulative_)"
            r"|物理驱动优先级|同相位外生代理|外生列.{0,10}(?:优先级|扩展|预算|分层)|前一周期.{0,8}外生",
            re.I,
        ),
    ),
    (
        "cross_target_coupling",
        "跨目标因果耦合特征",
        "cross_target",
        re.compile(
            r"(?<![A-Za-z0-9])(cross_target|other_target|multi_target|coupled_target|vpd|dewpoint|"
            r"vapor_pressure)"
            r"|跨目标|其它目标|其他目标.{0,10}(?:水平|动量|耦合)|多目标联合",
            re.I,
        ),
    ),
    (
        "short_horizon_dynamics",
        "短时距动量/短差分与残差上限放宽",
        "residual_dynamics",
        re.compile(
            r"(?<![A-Za-z0-9])(momentum|second_diff|short_diff|resid_cap|cap_sigma|max_sigma)"
            r"|二阶动量|短差分|残差(?:修正)?上限.{0,10}(?:放宽|8σ|σ)|最短时距.{0,10}(?:动量|差分|上限)",
            re.I,
        ),
    ),
    (
        "linear_residual_model",
        "正则化线性残差基线模型（Ridge/ElasticNet/Huber）",
        "residual_dynamics",
        re.compile(
            r"(?<![A-Za-z0-9])(Ridge|RidgeCV|ElasticNet|HuberRegressor|BayesianRidge)"
            r"|残差岭回归|岭回归残差|逐格岭回归|强正则残差|岭正则",
            re.I,
        ),
    ),
    (
        "nonlinear_model_family",
        "异构非线性模型族与容量扩展",
        "nonlinear_model",
        re.compile(
            r"(?<![A-Za-z0-9])(HistGradientBoostingRegressor|GradientBoostingRegressor|ExtraTreesRegressor|"
            r"RandomForestRegressor|MLPRegressor|SVR|KernelRidge|KNeighborsRegressor|PLSRegression|"
            r"SplineTransformer|QuantileRegressor|LGBMRegressor|XGBRegressor|CatBoostRegressor)"
            r"|梯度提升树|极随机树|极端随机树|随机森林|神经网络|核回归|样条|异构模型族|更高容量.{0,8}树",
            re.I,
        ),
    ),
    (
        "multi_scale_ensemble",
        "多时间尺度/多成员残差集成与 OOF 凸堆叠",
        "oof_stacking",
        re.compile(
            r"(?<![A-Za-z0-9])(nnls|oof_blend|convex_blend|stacking|tau_fast|tau_slow|members|ensemble_weights)"
            r"|三成员|四成员|双岭回归|多时间尺度|近因时间常数|因果\s*OOF|凸堆叠|凸融合|残差集成",
            re.I,
        ),
    ),
    (
        "regime_state_gating",
        "相位/工况/因果留出验证门控",
        "residual_dynamics",
        re.compile(
            r"(?<![A-Za-z0-9])(regime_gate|phase_gate|holdout_gate|adaptive_weight|per_cell_weight|"
            r"tail_val_select|causal_gate)"
            r"|因果门控|状态门控|相位门控|逐格因果|逐目标.{0,10}自动选|尾部验证.{0,8}选|逐格自适应权重",
            re.I,
        ),
    ),
    (
        "residual_ar_correction",
        "长时距因果 AR(1)/残差误差反馈校正",
        "residual_dynamics",
        re.compile(
            r"(?<![A-Za-z0-9])(ar1_corr|ar_resid|error_feedback|lag_error|damped_ar|mean_reversion)"
            r"|AR\(1\)|误差反馈|状态均值回归|残差自回归",
            re.I,
        ),
    ),
    (
        "numeric_hygiene_guard",
        "数值卫生、外推守卫、锚点一致性与 O(1) 提速",
        "residual_dynamics",
        re.compile(
            r"(?<![A-Za-z0-9])(extrap_guard|z_clip|near_const|tail_rows|tail_window|last_only|"
            r"anchor_consistent)"
            r"|数值卫生|外推守卫|锚点一致性|训练.?推理锚|尾部切片|O\(1\)",
            re.I,
        ),
    ),
    (
        "cell_zero_gate",
        "单窗弱格逐格置零门控",
        "residual_dynamics",
        re.compile(
            r"(?<![A-Za-z0-9])(zero_cell|disable_cell|cell_gate|mute_cell)|逐格置零|屏蔽弱格",
            re.I,
        ),
    ),
    (
        "harness_workflow_prose",
        "内循环说明、技能、经验或钩子流程调整",
        "harness_workflow",
        re.compile(
            r"(?:instructions\.md|memory/lessons\.md|skills/|hooks/audit_submission|hooks/rescue)"
            r"|流程候选|审计钩子|救援提示",
            re.I,
        ),
    ),
)

MECHANISM_LABELS: dict[str, str] = {mid: label for mid, label, _dim, _pat in MECHANISM_TAXONOMY}
MECHANISM_TO_DIM: dict[str, str] = {mid: dim for mid, _label, dim, _pat in MECHANISM_TAXONOMY}

PROPOSAL_FRONTMATTER_TEMPLATE = """---
base: {base}
mechanism_tags: []
edit_scope: []
expected_direction: {{overall: "+"}}
expected_groups: {{all: "+"}}
falsification: ""
ablation_variants: []
---
"""

_FRONTMATTER_RE = re.compile(
    r"\A\ufeff?\s*(?:```(?:ya?ml)?\s*\r?\n)?---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n```[ \t]*)?(?:\r?\n|\Z)",
    re.DOTALL | re.IGNORECASE,
)
_DEF_CLASS_RE = re.compile(r"^\+\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
_CONST_ASSIGN_RE = re.compile(r"^\+\s*([A-Z][A-Z0-9_]{2,})\s*=")
_IMPORT_FROM_RE = re.compile(r"^\+\s*from\s+[A-Za-z0-9_.]+\s+import\s+([A-Za-z_][A-Za-z0-9_,\s]*)")
_HUNK_CTX_RE = re.compile(r"^@@[^@]*@@\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
_MULTI_WINDOW_CLAIM_RE = re.compile(
    r"多窗口|多窗|前滚验证|滚动窗口|滚动验证|walk[-_ ]?forward|rolling\s*(?:window|val|cv|check)",
    re.I,
)
_VERIFY_CMD_RE = re.compile(
    r"backtest\.windows|walk[_-]?forward|pre_delta|windows\(|cv_fold|multi[_-]?window|"
    r"rolling\s*(?:window|val|cv|check|split)|TimeSeriesSplit",
    re.I,
)
_BOILERPLATE_FALSIFICATIONS = frozenset({
    "若目标时距在隐藏期未见正增益则推翻",
    "若在隐藏期未见正增益则推翻",
    "tbd",
    "none",
    "n/a",
})
_MAX_FRONTMATTER_CHARS = 16_384


def _signed(value: Any, digits: int = 4) -> str:
    fv = finite_float(value)
    return f"{fv:+.{digits}f}" if fv is not None else "–"


def _clip(text: str, limit: int) -> str:
    cleaned = " ".join(str(text or "").split())
    return cleaned if len(cleaned) <= limit else cleaned[:limit] + "…"


def _strip_quotes(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1].strip()
    return text


def _strip_inline_comment(raw: str) -> str:
    in_quote: str | None = None
    out: list[str] = []
    for idx, ch in enumerate(raw):
        if ch in ("'", '"') and (idx == 0 or raw[idx - 1] != "\\"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
        elif ch == "#" and in_quote is None and (idx == 0 or raw[idx - 1].isspace()):
            break
        out.append(ch)
    return "".join(out).strip()


def _parse_inline_list(raw: str) -> list[str]:
    inner = raw.strip()
    if inner.startswith("["):
        inner = inner[1:]
        if inner.endswith("]"):
            inner = inner[:-1]
        inner = inner.strip()
    if not inner:
        return []
    parts: list[str] = []
    buf: list[str] = []
    in_quote: str | None = None
    for ch in inner:
        if ch in ("'", '"'):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            buf.append(ch)
        elif ch in (",", "，") and in_quote is None:
            item = _strip_quotes("".join(buf))
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = _strip_quotes("".join(buf))
    if tail:
        parts.append(tail)
    return parts


def _parse_inline_map(raw: str) -> dict[str, str]:
    inner = raw.strip()
    if inner.startswith("{"):
        inner = inner[1:]
        if inner.endswith("}"):
            inner = inner[:-1]
        inner = inner.strip()
    if not inner:
        return {}
    result: dict[str, str] = {}
    for pair in _parse_inline_list(f"[{inner}]"):
        if ":" not in pair:
            continue
        k, _, v = pair.partition(":")
        key = _strip_quotes(k)
        val = _strip_quotes(v)
        if key:
            result[key] = val
    return result


def _norm_direction(raw: str) -> str:
    text = raw.strip().lower()
    if text in ("+", "up", "pos", "positive", "improve", "better", "gain", "增", "升", "正"):
        return "+"
    if text in ("-", "down", "neg", "negative", "worse", "drop", "risk", "降", "负"):
        return "-"
    if text in ("0", "neutral", "unchanged", "flat", "same", "不变", "零"):
        return "0"
    if text in ("~", "mixed", "uncertain", "split", "分化"):
        return "~"
    return text[:16]


def _norm_tag(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]+", "_", raw.strip().lower()).strip("_")
    return cleaned[:48]


@dataclass(frozen=True, slots=True)
class HypothesisSpec:
    """Structured pre-test hypothesis extracted from proposal YAML-like frontmatter."""

    has_frontmatter: bool = False
    base: str = ""
    mechanism_tags: tuple[str, ...] = ()
    edit_scope: tuple[str, ...] = ()
    expected_direction: dict[str, str] = field(default_factory=dict)
    expected_groups: dict[str, str] = field(default_factory=dict)
    falsification: str = ""
    ablation_variants: tuple[str, ...] = ()
    parse_warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_frontmatter": self.has_frontmatter,
            "base": self.base,
            "mechanism_tags": list(self.mechanism_tags),
            "edit_scope": list(self.edit_scope),
            "expected_direction": dict(self.expected_direction),
            "expected_groups": dict(self.expected_groups),
            "falsification": self.falsification,
            "ablation_variants": list(self.ablation_variants),
        }


def strip_hypothesis_frontmatter(proposal_text: str | None) -> str:
    """Return proposal body text with any leading YAML (or fenced YAML) frontmatter block removed."""

    if not proposal_text or not isinstance(proposal_text, str):
        return ""
    stripped = proposal_text.lstrip("\ufeff")
    match = _FRONTMATTER_RE.match(stripped)
    if not match or len(match.group(1)) > _MAX_FRONTMATTER_CHARS:
        return stripped.strip()
    return stripped[match.end():].strip()


def has_meaningful_falsification(spec: HypothesisSpec) -> bool:
    """True when ``spec.falsification`` states a non-boilerplate, concrete falsification / boundary condition."""

    txt = (spec.falsification or "").strip()
    if len(txt) < 6:
        return False
    return txt.lower().rstrip("。.") not in _BOILERPLATE_FALSIFICATIONS


def parse_hypothesis(proposal_text: str | None) -> HypothesisSpec:
    """Parse optional lightweight YAML-like frontmatter from ``proposals/<name>.md`` using stdlib only."""

    if not proposal_text or not isinstance(proposal_text, str):
        return HypothesisSpec()
    match = _FRONTMATTER_RE.match(proposal_text)
    if not match:
        return HypothesisSpec()
    block = match.group(1)
    if len(block) > _MAX_FRONTMATTER_CHARS:
        return HypothesisSpec(
            has_frontmatter=True,
            parse_warnings=(f"假设头超出长度上限（>{_MAX_FRONTMATTER_CHARS} 字符），已忽略",),
        )
    raw_fields: dict[str, Any] = {}
    parse_warns: list[str] = []
    current_key: str | None = None
    multiline_scalar_key: str | None = None
    for raw_line in block.splitlines():
        if not raw_line.strip():
            continue
        stripped_leading = raw_line.lstrip(" \t")
        if stripped_leading.startswith("#"):
            continue
        indent = len(raw_line) - len(stripped_leading)
        if multiline_scalar_key is not None:
            if indent > 0:
                prev_txt = str(raw_fields.get(multiline_scalar_key) or "")
                line_txt = stripped_leading.strip()
                raw_fields[multiline_scalar_key] = f"{prev_txt} {line_txt}".strip() if prev_txt else line_txt
                continue
            multiline_scalar_key = None
        cleaned = _strip_inline_comment(raw_line)
        if not cleaned:
            continue
        # Support both indented and valid 0-indent YAML block list items under the active key
        if current_key is not None and cleaned.startswith("- ") and (
            indent > 0 or raw_fields.get(current_key) is None or isinstance(raw_fields.get(current_key), list)
        ):
            item = _strip_quotes(cleaned[2:])
            if item:
                existing = raw_fields.get(current_key)
                if not isinstance(existing, list):
                    existing = []
                    raw_fields[current_key] = existing
                existing.append(item)
            continue
        if indent > 0 and current_key is not None:
            if ":" in cleaned:
                sk, _, sv = cleaned.partition(":")
                skey = _strip_quotes(sk)
                sval = _strip_quotes(sv)
                if skey:
                    existing = raw_fields.get(current_key)
                    if not isinstance(existing, dict):
                        existing = {}
                        raw_fields[current_key] = existing
                    existing[skey] = sval
            continue
        if ":" not in cleaned:
            parse_warns.append(f"无法解析假设头行：{cleaned[:60]}")
            current_key = None
            continue
        k, _, v = cleaned.partition(":")
        key = k.strip().lower().replace("-", "_")
        val = v.strip()
        current_key = key
        if not val:
            raw_fields[key] = None
        elif val in ("|", ">", "|-", ">-", "|+", ">+"):
            raw_fields[key] = ""
            multiline_scalar_key = key
        elif val.startswith("["):
            raw_fields[key] = _parse_inline_list(val)
        elif val.startswith("{"):
            raw_fields[key] = _parse_inline_map(val)
        else:
            raw_fields[key] = _strip_quotes(val)

    def _as_list(val: Any) -> tuple[str, ...]:
        if isinstance(val, list):
            return tuple(dict.fromkeys(_norm_tag(str(x)) for x in val if _norm_tag(str(x))))
        if isinstance(val, str) and val.strip():
            return tuple(dict.fromkeys(_norm_tag(x) for x in _parse_inline_list(val) if _norm_tag(x)))
        return ()

    def _as_str_list(val: Any) -> tuple[str, ...]:
        if isinstance(val, list):
            return tuple(dict.fromkeys(str(x).strip() for x in val if str(x).strip()))
        if isinstance(val, str) and val.strip():
            return tuple(dict.fromkeys(x.strip() for x in _parse_inline_list(val) if x.strip()))
        return ()

    def _as_dir_map(val: Any) -> dict[str, str]:
        if isinstance(val, dict):
            return {str(k).strip().lower(): _norm_direction(str(v)) for k, v in val.items() if str(k).strip()}
        if isinstance(val, str) and val.strip():
            parsed = _parse_inline_map(val)
            if parsed:
                return {str(k).strip().lower(): _norm_direction(str(v)) for k, v in parsed.items() if str(k).strip()}
            return {"overall": _norm_direction(val)}
        return {}

    return HypothesisSpec(
        has_frontmatter=True,
        base=str(raw_fields.get("base") or "").strip()[:64],
        mechanism_tags=_as_list(raw_fields.get("mechanism_tags")),
        edit_scope=_as_list(raw_fields.get("edit_scope")),
        expected_direction=_as_dir_map(raw_fields.get("expected_direction")),
        expected_groups=_as_dir_map(raw_fields.get("expected_groups")),
        falsification=str(raw_fields.get("falsification") or "").strip()[:400],
        ablation_variants=_as_str_list(raw_fields.get("ablation_variants")),
        parse_warnings=tuple(parse_warns),
    )


def hypothesis_warnings(
    proposal_text: str | None,
    *,
    is_placeholder: bool = False,
    template_mechanisms: Sequence[str] = (),
) -> list[str]:
    """Non-blocking warnings encouraging structured hypothesis specs and single-factor ablations."""

    if is_placeholder or not (proposal_text or "").strip():
        return []
    spec = parse_hypothesis(proposal_text)
    warns: list[str] = list(spec.parse_warnings)
    if not spec.has_frontmatter:
        warns.append(
            "提案顶部缺少结构化假设头（YAML Frontmatter：mechanism_tags / expected_direction / falsification）："
            "补充这 6 行元数据后，宿主将在隐藏期评测结束时自动完成「事前预期 ↔ 本地 ↔ 隐藏期」确认对账。"
        )
        return warns
    missing = []
    if not spec.mechanism_tags:
        missing.append("mechanism_tags")
    if not spec.expected_direction:
        missing.append("expected_direction")
    if not spec.falsification:
        missing.append("falsification")
    if missing:
        warns.append(
            f"提案假设头未填写 {'、'.join(missing)}：请注明本次核心机制标签、预期改善维度与可证伪条件，"
            "便于后续代准确归因。"
        )
    distinct_mechs = set(spec.mechanism_tags) | set(template_mechanisms)
    distinct_mechs.discard("harness_workflow_prose")
    if len(distinct_mechs) >= 2 and len(spec.ablation_variants) < 2:
        warns.append(
            f"检测到多机制打包改动（{', '.join(sorted(distinct_mechs)[:4])}）"
            "但未在 `ablation_variants` 登记单因子消融变体："
            "建议在 `screen_templates(scope='fast')` 中顺手做单因子对照，防止混杂归因（CONFOUNDED_BUNDLE）。"
        )
    return warns


def extract_diff_symbols(changes: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    """Extract edited harness scopes and modified Python functions/classes/constants from unified diffs."""

    scopes: list[str] = []
    symbols: list[str] = []
    seen_scopes: set[str] = set()
    seen_syms: set[str] = set()

    def _add_scope(sc: str) -> None:
        if sc not in seen_scopes:
            seen_scopes.add(sc)
            scopes.append(sc)

    def _add_sym(sym: str) -> None:
        if sym and sym not in seen_syms and len(symbols) < 12:
            seen_syms.add(sym)
            symbols.append(sym)

    for ch in changes or ():
        if not isinstance(ch, Mapping):
            continue
        path = str(ch.get("path") or "")
        if not path or path == "harness.toml":
            continue
        if path.startswith("template/ecotk/"):
            _add_scope("template_ecotk")
        elif path.startswith("template/"):
            _add_scope("template_code")
        elif path == "instructions.md":
            _add_scope("instructions")
        elif path.startswith("skills/"):
            _add_scope("skills")
        elif path.startswith("memory/"):
            _add_scope("lessons")
        elif path.startswith("hooks/"):
            _add_scope("hooks")
        else:
            _add_scope(path.split("/", 1)[0])

        patch = str(ch.get("patch") or "")
        if not path.endswith(".py") or not patch:
            continue
        for line in patch.splitlines():
            m_ctx = _HUNK_CTX_RE.match(line)
            if m_ctx:
                _add_sym(m_ctx.group(1))
                continue
            if line.startswith("+++") or not line.startswith("+"):
                continue
            m_def = _DEF_CLASS_RE.match(line)
            if m_def:
                _add_sym(m_def.group(1))
                continue
            m_const = _CONST_ASSIGN_RE.match(line)
            if m_const:
                _add_sym(m_const.group(1))
                continue
            m_imp = _IMPORT_FROM_RE.match(line)
            if m_imp:
                for raw_tok in m_imp.group(1).split(","):
                    tok = raw_tok.strip().split(" as ", 1)[0].strip()
                    if tok and tok[0].isupper() and tok.isidentifier():
                        _add_sym(tok)
    return scopes, symbols


_UNCHANGED_CLAUSE_RE = re.compile(
    # Chinese unchanged clauses (do not swallow preceding positive clauses across delimiters/conjunctions)
    r"(?:(?:且|并且|同时|但是|但|而)\s*)?"
    r"(?:(?![，,。；;()\n]|且|并且|同时|但是|但|而|新增|加入|引入|采用|改用|使用|启用|保留).){0,24}"
    r"(?:保持|均|仍)?不变"
    # Chinese removal / avoidance clauses (stop at Chinese or ASCII delimiters and positive clauses)
    r"|(?:移除|删除|去掉|去除|取消|禁用|放弃|不再使用|不再采用|摒弃|避开|避免)"
    r"(?:(?![，,。；;()\n]|(?:并|且)?(?:新增|加入|引入|采用|改用|使用|启用|保留|换成|改为|切换)).){1,32}"
    # English unchanged clauses with explicit keep/leave/with verb
    r"|(?:\b(?:and|while|but)\s+)?\b(?:keep(?:s|ing)?|kept|leav(?:e[ds]?|ing)|left|with)\s+"
    r"[^,.;:，。；()\n]{1,36}\b(?:(?:kept|left|remain(?:s|ed|ing)?)\s+)?unchanged\b"
    # English unchanged clauses at start of sentence/clause (no preceding positive verb)
    r"|(?:^|(?<=[,.;:，。；()\n]))\s*"
    r"(?:(?!\b(?:and|while|with|but|add(?:s|ed|ing)?|us(?:e[ds]?|ing)|train(?:s|ed|ing)?|fit(?:s|ted|ting)?)\b)"
    r"[^,.;:，。；()\n]){1,36}\b(?:(?:kept|left|remain(?:s|ed|ing)?)\s+)?unchanged\b"
    # English replace X with/by Y -> strip "replace X with/by" so Y remains intact
    r"|\breplac(?:e[ds]?|ing)\b(?:(?![,.;:，。；()\n]|\b(?:with|by)\b).){1,40}\b(?:with|by)\b"
    # English removal / avoidance clauses
    r"|\b(?:remov(?:e[ds]?|ing)|drop(?:s|ped|ping)?|disabl(?:e[ds]?|ing)|delet(?:e[ds]?|ing)|"
    r"eliminat(?:e[ds]?|ing)|strip(?:s|ped|ping)?|without|avoid(?:s|ed|ing)?|"
    r"no\s+longer\s+us(?:e[ds]?|ing)|instead\s+of|rather\s+than)\b"
    r"(?:(?![,.;:，。；()\n/&]|->|=>|"
    r"(?:并|且)?(?:新增|加入|引入|采用|改用|使用|启用|保留)|"
    r"\s+(?:but|while|then|plus)\b|"
    r"\s+(?:(?:and|\+|to|we)\s+)*(?:add(?:s|ed|ing)?|introduc(?:e[ds]?|ing)|enabl(?:e[ds]?|ing)|"
    r"us(?:e[ds]?|ing)|keep(?:s|ing)?|kept|retain(?:s|ed|ing)?|replac(?:e[ds]?|ing)|"
    r"switch(?:es|ed|ing)?|try(?:ing)?|tried|build(?:s|ing)?|built|apply(?:ing)?|applied|"
    r"train(?:s|ed|ing)?|fit(?:s|ted|ting)?|forecast(?:s|ed|ing)?|predict(?:s|ed|ing)?|"
    r"adopt(?:s|ed|ing)?|test(?:s|ed|ing)?|tune[ds]?|tuning|stack(?:s|ed|ing)?|blend(?:s|ed|ing)?|"
    r"combin(?:e[ds]?|ing)|upgrad(?:e[ds]?|ing)|improv(?:e[ds]?|ing)|boost(?:s|ed|ing)?|with)\b).){1,48}",
    re.I,
)


def _strip_unchanged_clauses(text: str) -> str:
    """Remove boilerplate unchanged or removal clauses so untouched/removed mechanisms are not mis-tagged."""

    return _UNCHANGED_CLAUSE_RE.sub("", text or "")


def extract_change_profile(
    changes: Sequence[Mapping[str, Any]] = (),
    *,
    summary: str = "",
    proposal: str = "",
    hypothesis: HypothesisSpec | Mapping[str, Any] | None = None,
    added_lines: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Classify a candidate or screened variant into canonical mechanism tags, symbols, and 7 dimensions."""

    if isinstance(hypothesis, Mapping):
        spec = HypothesisSpec(
            has_frontmatter=bool(hypothesis.get("has_frontmatter")),
            base=str(hypothesis.get("base") or ""),
            mechanism_tags=tuple(str(x) for x in (hypothesis.get("mechanism_tags") or ())),
            edit_scope=tuple(str(x) for x in (hypothesis.get("edit_scope") or ())),
            expected_direction=dict(hypothesis.get("expected_direction") or {}),
            expected_groups=dict(hypothesis.get("expected_groups") or {}),
            falsification=str(hypothesis.get("falsification") or ""),
            ablation_variants=tuple(str(x) for x in (hypothesis.get("ablation_variants") or ())),
        )
    elif isinstance(hypothesis, HypothesisSpec):
        spec = hypothesis
    else:
        spec = parse_hypothesis(proposal)

    diff_scopes, symbols = extract_diff_symbols(changes)
    scopes = list(diff_scopes)
    if spec.edit_scope:
        for sc in spec.edit_scope:
            if sc not in scopes:
                scopes.append(sc)

    # Derive template vs prose-only ground truth from actual host diffs whenever changes exist,
    # so copy-pasted frontmatter edit_scope (e.g. template_feature on a prose-only edit) never bypasses isolation.
    scope_basis = diff_scopes if changes else scopes
    has_template_edit = any(s.startswith("template") for s in scope_basis) or any(
        isinstance(ch, Mapping) and str(ch.get("path") or "").startswith("template/") for ch in (changes or ())
    )
    has_prose_edit = any(s in ("instructions", "skills", "lessons", "hooks") for s in scope_basis)
    is_prose_only = has_prose_edit and not has_template_edit

    # Only scan template/ diff lines (or explicit added_lines) for code mechanisms so instructions/lessons prose
    # discussing modeling ideas never falsely tags a prose-only candidate with template mechanisms.
    code_parts: list[str] = []
    if added_lines is not None:
        for line in added_lines:
            prefix, sep, rest = line.partition(":")
            if not sep or prefix.startswith("template/"):
                code_parts.append(rest if sep else line)
    for ch in changes or ():
        if not isinstance(ch, Mapping) or ch.get("path") == "harness.toml":
            continue
        path = str(ch.get("path") or "")
        if not path.startswith("template/"):
            continue
        for line in str(ch.get("patch") or "").splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                stripped = line[1:].strip()
                if stripped:
                    code_parts.append(stripped)

    clean_summary = _strip_unchanged_clauses(summary)
    blob = "\n".join(part for part in (clean_summary, "\n".join(code_parts[:200])) if part)

    inferred: list[str] = []
    if not is_prose_only:
        for mid, _label, _dim, pattern in MECHANISM_TAXONOMY:
            if mid == "harness_workflow_prose":
                continue
            if blob and pattern.search(blob):
                inferred.append(mid)

    if is_prose_only or (not inferred and blob and MECHANISM_TAXONOMY[-1][3].search(blob)):
        inferred.append("harness_workflow_prose")

    tags = list(dict.fromkeys([*spec.mechanism_tags, *inferred]))
    dims: list[str] = []
    for tag in tags:
        dim = MECHANISM_TO_DIM.get(tag)
        if dim is None:
            low = tag.lower()
            if any(k in low for k in ("exog", "feature", "col", "driver", "weather", "input")):
                dim = "input_exog"
            elif any(k in low for k in ("cross", "target", "vpd", "coupl", "multi_output")):
                dim = "cross_target"
            elif any(k in low for k in ("anchor", "profile", "season", "base", "diurnal")):
                dim = "anchor_baseline"
            elif any(k in low for k in ("tree", "gbdt", "mlp", "neural", "svr", "knn", "spline", "forest", "model")):
                dim = "nonlinear_model"
            elif any(k in low for k in ("blend", "stack", "oof", "ensemble", "combine", "mix")):
                dim = "oof_stacking"
            elif any(k in low for k in ("instruction", "skill", "lesson", "hook", "rescue", "workflow", "prompt")):
                dim = "harness_workflow"
            else:
                dim = "residual_dynamics"
        if dim not in dims:
            dims.append(dim)
    if not dims and has_prose_edit:
        dims.append("harness_workflow")

    template_tags = [t for t in tags if t != "harness_workflow_prose"]
    confounded = len(template_tags) >= 2 and len(spec.ablation_variants) < 2
    return {
        "mechanism_tags": tags,
        "edit_scopes": scopes,
        "changed_symbols": symbols,
        "dimensions": dims,
        "confounded": confounded,
        "is_template_change": has_template_edit,
        "is_prose_only": is_prose_only,
    }


def _infer_task_group(task_id: str, task_groups: Mapping[str, str] | None = None) -> str:
    if task_groups and task_id in task_groups:
        return str(task_groups[task_id])
    # Deterministic fallback: strip ':Episode' suffix (e.g. 'domain.site2018.entity.target@1:UnitA')
    base = str(task_id).partition(":")[0]
    parts = base.split(".")
    if len(parts) >= 3:
        return f"{parts[1]}.{parts[2]}"
    return base


def _extract_horizons_from_decision(decision: Mapping[str, Any]) -> dict[int, float]:
    horizons: dict[int, float] = {}
    raw_h = decision.get("horizons")
    if isinstance(raw_h, Mapping):
        for k, v in raw_h.items():
            fv = finite_float(v)
            if str(k).isdigit() and fv is not None:
                horizons[int(k)] = fv
    if horizons:
        return horizons
    # Backward-compatible reconstruction for pre-0.5 ledgers that recorded cells ('air@1') without horizons
    buckets: dict[int, list[float]] = {}
    raw_cells = decision.get("cells")
    if isinstance(raw_cells, Mapping):
        for cell_key, val in raw_cells.items():
            _, sep, h_str = str(cell_key).rpartition("@")
            fv = finite_float(val)
            if sep and h_str.isdigit() and fv is not None:
                buckets.setdefault(int(h_str), []).append(fv)
    return {h: float(sum(vs) / len(vs)) for h, vs in sorted(buckets.items()) if vs}


def _extract_groups_from_decision(
    decision: Mapping[str, Any], task_groups: Mapping[str, str] | None = None
) -> dict[str, float]:
    groups: dict[str, float] = {}
    raw_g = decision.get("groups")
    if isinstance(raw_g, Mapping):
        for g_key, entry in raw_g.items():
            raw_v = entry.get("delta") if isinstance(entry, Mapping) else entry
            fv = finite_float(raw_v)
            if fv is not None:
                groups[str(g_key)] = fv
    if groups:
        return groups
    buckets: dict[str, list[float]] = {}
    for item in decision.get("tasks") or ():
        if not isinstance(item, Mapping) or not item.get("task"):
            continue
        dv = finite_float(item.get("delta"))
        if dv is None:
            continue
        grp = _infer_task_group(str(item["task"]), task_groups)
        buckets.setdefault(grp, []).append(dv)
    return {g: float(sum(vs) / len(vs)) for g, vs in sorted(buckets.items()) if vs}


def _extract_local_smoke_metrics(smoke: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(smoke, Mapping) or not smoke:
        return {}
    tasks_map = smoke.get("tasks")
    deltas: list[float] = []
    if isinstance(tasks_map, Mapping):
        for item in tasks_map.values():
            if not isinstance(item, Mapping):
                continue
            sc = finite_float(item.get("score"))
            inc = finite_float(item.get("incumbent_score"))
            if sc is not None and inc is not None:
                deltas.append(sc - inc)
    if not deltas:
        sc = finite_float(smoke.get("score"))
        inc = finite_float(smoke.get("incumbent_score"))
        if sc is not None and inc is not None:
            deltas.append(sc - inc)
    out: dict[str, Any] = {}
    if deltas:
        out["local_uq_delta"] = round(float(sum(deltas) / len(deltas)), 6)
        out["local_better"] = sum(1 for d in deltas if d > 0.0005)
        out["local_worse"] = sum(1 for d in deltas if d < -0.0005)
        out["local_tasks"] = len(deltas)
    ec = finite_float(smoke.get("err_corr"))
    if ec is not None:
        out["local_err_corr"] = round(ec, 4)
    td = str(smoke.get("template_digest") or "").strip()[:16]
    if td:
        out["template_digest"] = td
    return out


JUDGE_TIMEOUT_STATUSES = frozenset({"timeout", "fit_timeout"})


def candidate_judge_timeout_info(
    round_: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> tuple[bool, int, int]:
    """Return ``(contaminated, timeout_episodes, total_episodes)`` for a compared candidate.

    A negative hidden outcome driven by judge/scoring timeouts (e.g. an O(T²) template hitting the
    scoring time limit and receiving severe timeout penalty scores while non-timeout tasks scored
    positively) reflects a runtime performance bug rather than an algorithmic failure; it must neither
    refute the algorithm's mechanism tags in the Playbook nor poison ``dead_ends`` against faster fixes.
    """

    name = str(candidate.get("name") or "")
    digest_id = str(candidate.get("digest") or "")
    decision = candidate.get("decision")
    if not isinstance(decision, Mapping):
        return False, 0, 0
    if bool(decision.get("adopted")) or candidate.get("status") == "adopted":
        return False, 0, 0

    cand_eps = [
        ep for ep in (round_.get("episodes") or ())
        if isinstance(ep, Mapping)
        and ep.get("role") == "candidate"
        and (
            (name and ep.get("candidate") == name)
            or (digest_id and ep.get("harness") == digest_id)
        )
    ]
    total_eps = len(cand_eps)
    if total_eps == 0:
        return False, 0, 0
    jto_eps = [ep for ep in cand_eps if str(ep.get("score_status") or "") in JUDGE_TIMEOUT_STATUSES]
    jto_count = len(jto_eps)
    if jto_count == 0:
        return False, 0, total_eps

    jto_tasks = {str(ep.get("task") or "") for ep in jto_eps if ep.get("task")}
    tasks_list = decision.get("tasks") or ()
    jto_task_deltas = [
        dv for item in tasks_list
        if isinstance(item, Mapping)
        and str(item.get("task") or "") in jto_tasks
        and (dv := finite_float(item.get("delta"))) is not None
    ]
    non_jto_deltas = [
        dv for item in tasks_list
        if isinstance(item, Mapping)
        and str(item.get("task") or "") not in jto_tasks
        and (dv := finite_float(item.get("delta"))) is not None
    ]
    hurt_by_jto = any(d < 0.0 for d in jto_task_deltas)
    non_jto_positive = bool(non_jto_deltas) and (sum(non_jto_deltas) / len(non_jto_deltas) > 0.0)
    heavy_jto = jto_count >= max(2, math.ceil(0.20 * total_eps))
    contaminated = bool(hurt_by_jto and (heavy_jto or non_jto_positive))
    return contaminated, jto_count, total_eps


def _classify_verdict(
    *,
    adopted: bool,
    status: str,
    hidden_delta: float,
    win_share: float,
    task_deltas: Sequence[float],
    credible_veto: bool,
    horizons: Mapping[int, float],
    groups: Mapping[str, float],
    local_uq_delta: float | None,
    err_corr: float | None,
    timeout_contaminated: bool = False,
    judge_timeout_episodes: int = 0,
    total_episodes: int = 0,
) -> tuple[str, list[str]]:
    """Deterministic 6-state confirmation verdict (+ inconclusive noise) and concrete evidence flags."""

    flags: list[str] = []
    if adopted or (status == "passed" and hidden_delta > 0.0):
        if horizons and min(horizons.values()) <= -0.003:
            flags.append("采纳但伴随单时距轻微回撤")
        return VERDICT_CONFIRMED_WIN, flags

    if timeout_contaminated:
        flags.append(
            f"隐藏期含 {judge_timeout_episodes}/{total_episodes} 个裁判评分超时回合"
            "（运行时超时扣分，不证伪算法机制；排查 O(T²)/慢拟合后再评估）"
        )
        return VERDICT_INCONCLUSIVE_NOISE, flags

    # Check local-to-hidden illusion (IDM high surprise)
    if local_uq_delta is not None and (
        (local_uq_delta >= 0.005 and hidden_delta <= 0.0)
        or (local_uq_delta >= 0.002 and hidden_delta <= -0.001 and (local_uq_delta - hidden_delta) >= 0.003)
        or (local_uq_delta >= 0.02 and hidden_delta <= 0.001)
    ):
        flags.append(f"本地 {local_uq_delta:+.4f} → 隐藏 {hidden_delta:+.4f} 明显反转/缩水")
        return VERDICT_LOCAL_TO_HIDDEN_ILLUSION, flags

    # Confirmed regression vs high-gain trade-off veto
    if credible_veto and hidden_delta >= 0.005 and win_share >= 0.5:
        flags.append("触发单任务可信退化否决（高整体增益但存在退化子集，需条件/分组隔离）")
        return VERDICT_TRADE_OFF_SPECIALIST, flags
    if (
        credible_veto
        or hidden_delta <= -0.002
        or (hidden_delta <= -0.0015 and win_share < 0.5)
        or (hidden_delta < -0.0005 and win_share <= 0.25)
    ):
        if credible_veto:
            flags.append("触发单任务可信退化否决")
        return VERDICT_CONFIRMED_REGRESSION, flags

    # Ineffective no-op (HGM-Dual ineffective edit): genuinely near-identical outputs, not canceling swings
    max_abs_task = max((abs(d) for d in task_deltas), default=abs(hidden_delta))
    if abs(hidden_delta) < 0.001 and (
        (err_corr is not None and err_corr >= 0.998)
        or max_abs_task < 0.0005
    ):
        if err_corr is not None and err_corr >= 0.998:
            flags.append(f"err_corr={err_corr:.4f} 近似恒等输出")
        return VERDICT_INEFFECTIVE_NOOP, flags

    # Trade-off specialist across horizons, task groups, or tasks
    h_vals = list(horizons.values())
    h_tradeoff = len(h_vals) >= 2 and max(h_vals) >= 0.004 and min(h_vals) <= -0.002
    g_vals = list(groups.values())
    g_tradeoff = len(g_vals) >= 2 and (
        (max(g_vals) >= 0.003 and min(g_vals) <= -0.002)
        or (max(g_vals) >= 0.015 and min(g_vals) <= -0.001)
    )
    t_tradeoff = (
        len(task_deltas) >= 2
        and hidden_delta >= 0.005
        and max(task_deltas) >= 0.015
        and min(task_deltas) <= -0.002
    )
    if h_tradeoff or g_tradeoff or t_tradeoff:
        if h_tradeoff:
            best_h = max(horizons, key=horizons.__getitem__)
            worst_h = min(horizons, key=horizons.__getitem__)
            flags.append(f"时距分化：h={best_h} {horizons[best_h]:+.4f} vs h={worst_h} {horizons[worst_h]:+.4f}")
        if g_tradeoff:
            best_g = max(groups, key=groups.__getitem__)
            worst_g = min(groups, key=groups.__getitem__)
            flags.append(f"数据组分化：{best_g} {groups[best_g]:+.4f} vs {worst_g} {groups[worst_g]:+.4f}")
        if t_tradeoff and not (h_tradeoff or g_tradeoff):
            flags.append(f"任务分化：最佳 {max(task_deltas):+.4f} vs 最差 {min(task_deltas):+.4f}")
        return VERDICT_TRADE_OFF_SPECIALIST, flags

    # Confirmed stackable micro-step
    local_ok = local_uq_delta is None or local_uq_delta >= -0.0005
    if hidden_delta > 0.0005 and win_share >= 0.625 and local_ok:
        flags.append("多任务一致正向，适合作为踏脚石叠加")
        return VERDICT_CONFIRMED_MICRO_STEP, flags

    return VERDICT_INCONCLUSIVE_NOISE, flags


def _check_expectations(
    spec: HypothesisSpec,
    *,
    hidden_delta: float,
    horizons: Mapping[int, float],
    groups: Mapping[str, float],
    local_uq_delta: float | None,
) -> dict[str, Any]:
    """Compare structured pre-test expectations against actual hidden outcomes (IDM Surprise)."""

    checked = 0
    matched = 0
    surprises: list[str] = []

    def _matches(expected: str, actual: float) -> bool:
        if expected == "+":
            return actual > 0.0005
        if expected == "-":
            return actual < -0.0005
        if expected == "0":
            return abs(actual) <= 0.0015
        return True

    for key, exp_dir in spec.expected_direction.items():
        if exp_dir not in ("+", "-", "0"):
            continue
        actual: float | None = None
        label = key
        if key in ("overall", "total", "mean"):
            actual = hidden_delta
            label = "overall"
        else:
            digits = key.strip().lower()
            for pref in ("horizon=", "horizon_", "horizon", "h=", "h_", "h"):
                if digits.startswith(pref) and digits[len(pref):].isdigit():
                    digits = digits[len(pref):]
                    break
            if digits.isdigit() and int(digits) in horizons:
                actual = horizons[int(digits)]
                label = f"h={digits}"
        if actual is None:
            continue
        checked += 1
        if _matches(exp_dir, actual):
            matched += 1
        else:
            surprises.append(f"预期 {label}:{exp_dir}，实测 {actual:+.4f}")

    for g_key, exp_dir in spec.expected_groups.items():
        if exp_dir not in ("+", "-", "0") or not groups:
            continue
        if g_key in ("all", "every"):
            for grp, val in sorted(groups.items()):
                checked += 1
                if _matches(exp_dir, val):
                    matched += 1
                else:
                    surprises.append(f"预期组 {grp}:{exp_dir}，实测 {val:+.4f}")
        else:
            hit = next((grp for grp in groups if g_key in grp.lower()), None)
            if hit is not None:
                checked += 1
                if _matches(exp_dir, groups[hit]):
                    matched += 1
                else:
                    surprises.append(f"预期组 {hit}:{exp_dir}，实测 {groups[hit]:+.4f}")

    if local_uq_delta is not None and local_uq_delta >= 0.003 and hidden_delta <= -0.001:
        surprises.append(f"本地→隐藏期符号反转（本地 {local_uq_delta:+.4f} vs 隐藏 {hidden_delta:+.4f}）")
    return {"checked": checked, "matched": matched, "surprises": surprises}


def _match_screen_for_candidate(
    screens: Sequence[Mapping[str, Any]],
    *,
    generation: int,
    candidate_name: str,
    candidate_symbols: Sequence[str],
    candidate_mechs: Sequence[str],
    template_digest: str = "",
) -> Mapping[str, Any] | None:
    """Best-effort link from a round's candidate to its matching ``evolver_screen`` local pre/wf record."""

    gen_variants: list[Mapping[str, Any]] = []
    for batch in screens:
        if int(batch.get("generation") or 0) != generation:
            continue
        for var in batch.get("variants") or ():
            if isinstance(var, Mapping) and var.get("status") == "ok":
                gen_variants.append(var)
    if not gen_variants:
        return None
    cand_td = str(template_digest or "").strip()[:16]
    if cand_td:
        exact_matches = [
            (idx, var)
            for idx, var in enumerate(gen_variants)
            if str(var.get("template_digest") or "").strip()[:16] == cand_td
        ]
        if exact_matches:
            # Prefer full scope over fast scope, and latest record within the same scope
            exact_matches.sort(key=lambda iv: (1 if iv[1].get("scope") == "full" else 0, iv[0]))
            return exact_matches[-1][1]
    sym_set = set(candidate_symbols)
    mech_set = set(candidate_mechs)
    best: tuple[float, Mapping[str, Any]] | None = None
    for var in gen_variants:
        var_td = str(var.get("template_digest") or "").strip()[:16]
        if cand_td and var_td and var_td != cand_td:
            # Provably different templates: never fall back to name/symbol heuristic cross-matching
            continue
        score = 0.0
        v_name = str(var.get("name") or "")
        if v_name == candidate_name or v_name.endswith(f"_{candidate_name}"):
            score += 2.0
        v_syms = set(var.get("changed_symbols") or ())
        if sym_set and v_syms:
            score += 3.0 * (len(sym_set & v_syms) / max(1, len(sym_set | v_syms)))
        v_mechs = set(var.get("mechanisms") or ())
        if mech_set and v_mechs:
            score += 1.5 * (len(mech_set & v_mechs) / max(1, len(mech_set | v_mechs)))
        if var.get("scope") == "full":
            score += 0.5
        if score >= 1.5 and (best is None or score > best[0]):
            best = (score, var)
    return best[1] if best is not None else None


def build_attribution_records(
    view: Mapping[str, Any],
    *,
    task_groups: Mapping[str, str] | None = None,
    diversity: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic 4D attribution records for every compared candidate in a folded run view."""

    err_vs_inc: Mapping[str, Any] = (diversity or {}).get("err_corr_vs_incumbent") or {}
    pairwise_corr: dict[tuple[str, str], float] = {}
    for pair in (diversity or {}).get("pairwise") or ():
        if not isinstance(pair, Mapping):
            continue
        da = str(pair.get("a_digest") or "")
        db = str(pair.get("b_digest") or "")
        cv = finite_float(pair.get("err_corr"))
        if da and db and cv is not None:
            pairwise_corr[(min(da, db), max(da, db))] = cv
    view_inc = str(view.get("incumbent") or "")
    screens = view.get("screens") or ()
    records: list[dict[str, Any]] = []

    for round_ in view.get("rounds") or ():
        gen = int(round_.get("generation") or 0)
        if gen <= 0 or round_.get("finished") is False:
            continue
        round_inc = str(round_.get("incumbent") or "")
        for cand in round_.get("candidates") or ():
            decision = cand.get("decision")
            if not isinstance(decision, Mapping):
                continue
            reason = str(decision.get("reason") or "")
            if cand.get("missing") or reason.startswith("missing_tasks"):
                continue
            hidden_delta = finite_float(decision.get("delta"))
            if hidden_delta is None:
                continue

            name = str(cand.get("name") or "")
            label = f"g{gen}{name}"
            digest_id = str(cand.get("digest") or "")
            base_obj = cand.get("base") if isinstance(cand.get("base"), Mapping) else {}
            base_label = str(base_obj.get("label") or "incumbent")
            base_digest = str(base_obj.get("digest") or cand.get("parent") or round_inc)
            parent_digest = str(cand.get("parent") or round_inc)

            proposal = str(cand.get("proposal") or "")
            summary = str(cand.get("summary") or "")
            changes = cand.get("changes") or ()
            hyp_raw = cand.get("hypothesis")
            spec = parse_hypothesis(proposal) if not isinstance(hyp_raw, Mapping) else HypothesisSpec(
                has_frontmatter=bool(hyp_raw.get("has_frontmatter")),
                base=str(hyp_raw.get("base") or ""),
                mechanism_tags=tuple(str(x) for x in (hyp_raw.get("mechanism_tags") or ())),
                edit_scope=tuple(str(x) for x in (hyp_raw.get("edit_scope") or ())),
                expected_direction=dict(hyp_raw.get("expected_direction") or {}),
                expected_groups=dict(hyp_raw.get("expected_groups") or {}),
                falsification=str(hyp_raw.get("falsification") or ""),
                ablation_variants=tuple(str(x) for x in (hyp_raw.get("ablation_variants") or ())),
            )
            profile = extract_change_profile(changes, summary=summary, proposal=proposal, hypothesis=spec)

            tasks_list = decision.get("tasks") or ()
            task_deltas = [
                dv for item in tasks_list
                if isinstance(item, Mapping) and (dv := finite_float(item.get("delta"))) is not None
            ]
            better = sum(1 for d in task_deltas if d > 0.0)
            total_tasks = len(task_deltas)
            win_share = (better / total_tasks) if total_tasks else (1.0 if hidden_delta > 0 else 0.0)
            credible_veto = any(
                isinstance(item, Mapping) and item.get("reason") == "credible_regression"
                for item in tasks_list
            ) or "regression" in reason

            horizons = _extract_horizons_from_decision(decision)
            groups = _extract_groups_from_decision(decision, task_groups=task_groups)
            smoke_m = _extract_local_smoke_metrics(cand.get("smoke"))
            cand_tpl_digest = str(smoke_m.get("template_digest") or "")
            matched_screen = (
                _match_screen_for_candidate(
                    screens,
                    generation=gen,
                    candidate_name=name,
                    candidate_symbols=profile["changed_symbols"],
                    candidate_mechs=profile["mechanism_tags"],
                    template_digest=cand_tpl_digest,
                )
                if profile["is_template_change"] and not profile["is_prose_only"]
                else None
            )
            local_uq = finite_float(smoke_m.get("local_uq_delta"))
            if local_uq is None and matched_screen is not None:
                local_uq = finite_float(matched_screen.get("gain"))
            local_pre = finite_float(matched_screen.get("pre_gain")) if matched_screen else None
            local_wf = finite_float(matched_screen.get("walk_forward_gain")) if matched_screen else None
            if not view_inc or not round_inc or round_inc == view_inc:
                err_corr = finite_float(err_vs_inc.get(digest_id))
            else:
                # err_vs_inc is measured against view["incumbent"], not this earlier round's incumbent:
                # check exact pairwise hidden correlation vs round_inc before falling back to local smoke/screen.
                err_corr = (
                    pairwise_corr.get((min(round_inc, digest_id), max(round_inc, digest_id)))
                    if digest_id
                    else None
                )
            if err_corr is None:
                err_corr = finite_float(smoke_m.get("local_err_corr"))
            if err_corr is None and matched_screen is not None:
                err_corr = finite_float(matched_screen.get("err_corr"))

            adopted = bool(decision.get("adopted")) or cand.get("status") == "adopted"
            # Check whether this candidate stacked on a previously verified micro-step/win archive base
            prior_verified_bases = {
                str(r.get("digest") or "")
                for r in records
                if r.get("verdict") in (VERDICT_CONFIRMED_WIN, VERDICT_CONFIRMED_MICRO_STEP)
            }
            stacked_on_verified = bool(
                base_label != "incumbent" and base_digest and base_digest != parent_digest
                and base_digest in prior_verified_bases
            )
            confounded = bool(profile["confounded"]) and not stacked_on_verified
            timeout_contaminated, jto_count, cand_ep_total = candidate_judge_timeout_info(round_, cand)
            verdict, verdict_flags = _classify_verdict(
                adopted=adopted,
                status=str(cand.get("status") or ""),
                hidden_delta=hidden_delta,
                win_share=win_share,
                task_deltas=task_deltas,
                credible_veto=credible_veto,
                horizons=horizons,
                groups=groups,
                local_uq_delta=local_uq,
                err_corr=err_corr,
                timeout_contaminated=timeout_contaminated,
                judge_timeout_episodes=jto_count,
                total_episodes=cand_ep_total,
            )
            exp_check = _check_expectations(
                spec,
                hidden_delta=hidden_delta,
                horizons=horizons,
                groups=groups,
                local_uq_delta=local_uq,
            )
            interval = decision.get("interval") or [None, None]
            records.append({
                "generation": gen,
                "name": name,
                "label": label,
                "digest": digest_id,
                "parent": parent_digest,
                "base_label": base_label,
                "base_digest": base_digest,
                "status": str(cand.get("status") or ""),
                "adopted": adopted,
                "summary": summary,
                "mechanism_tags": profile["mechanism_tags"],
                "edit_scopes": profile["edit_scopes"],
                "changed_symbols": profile["changed_symbols"],
                "dimensions": profile["dimensions"],
                "confounded": confounded,
                "is_prose_only": profile["is_prose_only"],
                "template_digest": cand_tpl_digest,
                "hypothesis": spec.to_dict(),
                "local_uq_delta": local_uq,
                "local_pre_delta": local_pre,
                "local_wf_gain": local_wf,
                "err_corr": err_corr,
                "hidden_delta": round(hidden_delta, 6),
                "interval": list(interval) if isinstance(interval, (list, tuple)) else [None, None],
                "reason": reason,
                "better": better,
                "tasks": total_tasks,
                "win_share": round(win_share, 4),
                "horizons": {h: round(v, 4) for h, v in sorted(horizons.items())},
                "groups": {g: round(v, 4) for g, v in sorted(groups.items())},
                "judge_timeout_episodes": jto_count,
                "timeout_contaminated": timeout_contaminated,
                "verdict": verdict,
                "verdict_flags": verdict_flags,
                "expectation_check": exp_check,
            })
    return records


def render_attribution_ledger(records: Sequence[Mapping[str, Any]]) -> str:
    """Render ``evidence/attribution_ledger.md``: 4D Edit-Expectation-Local-Hidden reconciliation table."""

    lines = [
        "# 四维归因与确认账本（改动 ↔ 预期 ↔ 本地 ↔ 隐藏期，零 LLM 自动对账）",
        "",
        "每代隐藏期评测结束后，宿主自动将每个候选的改动机制、事前预期、本地检验期表现与隐藏期多维实测逐项核销，"
        "并给出确定性 6 态确认裁决（区分胜出、可叠加微步、维度分化专长、无效空改、本地→隐藏期反转与确认退化）。",
        "",
    ]
    if not records:
        lines.append("（暂无已完成隐藏期比较的候选记录。）")
        return "\n".join(lines) + "\n"

    # Compact summary counts by verdict
    counts: dict[str, int] = {}
    for rec in records:
        v = str(rec.get("verdict") or VERDICT_INCONCLUSIVE_NOISE)
        counts[v] = counts.get(v, 0) + 1
    summary_bits = [f"`{v}` ×{counts[v]}" for v in (
        VERDICT_CONFIRMED_WIN,
        VERDICT_CONFIRMED_MICRO_STEP,
        VERDICT_TRADE_OFF_SPECIALIST,
        VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
        VERDICT_INEFFECTIVE_NOOP,
        VERDICT_CONFIRMED_REGRESSION,
        VERDICT_INCONCLUSIVE_NOISE,
    ) if counts.get(v)]
    lines += [f"- **累计对账汇总（{len(records)} 个候选）**：{'；'.join(summary_bits)}。", ""]

    lines += [
        "| 候选 | 起点 | 机制标签 / 符号 | 本地 uq (wf) | 隐藏 Δ (胜率) "
        "| 分时距 Δ | err_corr | 确认状态 | 备注 / 惊奇核销 |",
        "|---|---|---|---:|---:|---|---:|---|---|",
    ]
    shown_records = [
        rec
        for _idx, rec in sorted(
            enumerate(records),
            key=lambda ir: (int(ir[1].get("generation") or 0), ir[0]),
            reverse=True,
        )[:MAX_LEDGER_ROWS]
    ]
    for rec in shown_records:
        lbl = f"`{rec['label']}`"
        base = f"`{rec.get('base_label') or 'incumbent'}`"
        mechs = ", ".join(rec.get("mechanism_tags") or ()) or "未分类"
        syms = rec.get("changed_symbols") or ()
        mech_cell = f"{mechs}" + (f" (`{','.join(syms[:3])}`)" if syms else "")
        if rec.get("confounded"):
            mech_cell += " `[CONFOUNDED_BUNDLE]`"
        loc_s = _signed(rec.get("local_uq_delta"), 4)
        if rec.get("local_wf_gain") is not None:
            loc_s += f" (wf {_signed(rec['local_wf_gain'], 4)})"
        hid_s = f"{_signed(rec.get('hidden_delta'), 4)} ({rec.get('better', 0)}/{rec.get('tasks', 0)})"
        h_map = rec.get("horizons") or {}
        h_cell = " / ".join(f"h{h}:{_signed(v, 3)}" for h, v in sorted(h_map.items())) or "–"
        ec = finite_float(rec.get("err_corr"))
        ec_s = f"{ec:.3f}" if ec is not None else "–"
        verdict = str(rec.get("verdict") or "")
        notes_bits: list[str] = list(rec.get("verdict_flags") or ())
        exp_c = rec.get("expectation_check") or {}
        if exp_c.get("checked"):
            notes_bits.append(f"预期命中 {exp_c['matched']}/{exp_c['checked']}")
        for surp in (exp_c.get("surprises") or ())[:2]:
            if surp not in notes_bits:
                notes_bits.append(f"⚡ {surp}")
        note_cell = _clip("；".join(notes_bits) or rec.get("summary") or "–", 140).replace("|", "/")
        lines.append(
            f"| {lbl} | {base} | {mech_cell.replace('|', '/')} | {loc_s} | {hid_s} | {h_cell} | {ec_s} | "
            f"`{verdict}` | {note_cell} |"
        )
    if len(records) > MAX_LEDGER_ROWS:
        lines.append(
            f"\n（共 {len(records)} 个已比较候选，上表仅保留最近 {MAX_LEDGER_ROWS} 条以控制上下文体积；"
            "全量累计汇总见顶部统计与 `experience_bank.md`。）"
        )
    lines.append("")

    # Highlight high-surprise local-to-hidden reversals and stackable micro-steps explicitly
    illusions = [r for r in records if r.get("verdict") == VERDICT_LOCAL_TO_HIDDEN_ILLUSION]
    if illusions:
        lines += ["## 高惊奇预警：本地→隐藏期反转假象（IDM Surprise）", ""]
        for rec in illusions[-6:]:
            mechs = "、".join(MECHANISM_LABELS.get(m, m) for m in (rec.get("mechanism_tags") or ())) or "未知机制"
            lines.append(
                f"- `{rec['label']}`（{mechs}）：本地 {_signed(rec.get('local_uq_delta'), 4)} → "
                f"隐藏 {_signed(rec.get('hidden_delta'), 4)}（{rec.get('better', 0)}/{rec.get('tasks', 0)}）。"
                f"{_clip(rec.get('summary') or '', 120)}"
            )
        lines.append("")

    micros = [r for r in records if r.get("verdict") == VERDICT_CONFIRMED_MICRO_STEP]
    if micros:
        lines += ["## 可叠加微步踏脚石（多任务同向正增益但未过单步门槛）", ""]
        for rec in micros[-6:]:
            h_txt = "，".join(f"h={h} {_signed(v, 3)}" for h, v in sorted((rec.get("horizons") or {}).items()))
            lines.append(
                f"- `{rec['label']}`（Δ {_signed(rec.get('hidden_delta'), 4)}，"
                f"{rec.get('better', 0)}/{rec.get('tasks', 0)}"
                + (f"；{h_txt}" if h_txt else "")
                + f"）：{_clip(rec.get('summary') or '', 140)}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_lineage_chain(
    view: Mapping[str, Any],
    attribution_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build HGM-Dual ancestral lineage causal chain from ``seed`` to ``incumbent`` plus AFlow failed branches."""

    seed_dig = str((view.get("seed") or {}).get("digest") or "")
    seed_name = str((view.get("seed") or {}).get("name") or "seed")
    incumbent = str(view.get("incumbent") or seed_dig)

    by_digest: dict[str, Mapping[str, Any]] = {}
    adopted_by_digest: dict[str, Mapping[str, Any]] = {}
    branches_by_origin: dict[str, list[Mapping[str, Any]]] = {}

    for rec in attribution_records:
        dig = str(rec.get("digest") or "")
        if dig:
            by_digest.setdefault(dig, rec)
            if rec.get("adopted"):
                adopted_by_digest[dig] = rec
        # Index non-adopted sibling/failed branches under both their explicit base and parent incumbent
        if not rec.get("adopted"):
            origins = {str(rec.get("base_digest") or ""), str(rec.get("parent") or "")}
            origins.discard("")
            for orig in origins:
                branches_by_origin.setdefault(orig, []).append(rec)

    # Walk backward from incumbent to seed along explicit stepping-stone base_digest (when archived) or parent
    hops_rev: list[dict[str, Any]] = []
    cur = incumbent
    visited: set[str] = set()
    while cur and cur != seed_dig and cur not in visited and len(hops_rev) < MAX_LINEAGE_HOPS:
        visited.add(cur)
        rec = adopted_by_digest.get(cur) or by_digest.get(cur)
        if rec is None:
            break
        base_dig = str(rec.get("base_digest") or "")
        par_dig = str(rec.get("parent") or "")
        if base_dig and base_dig != cur and base_dig != par_dig and (base_dig in by_digest or base_dig == seed_dig):
            parent_dig = base_dig
        else:
            parent_dig = par_dig or base_dig or seed_dig
        hops_rev.append({
            "digest": cur,
            "parent": parent_dig,
            "label": str(rec.get("label") or cur[:12]),
            "generation": int(rec.get("generation") or 0),
            "is_stepping_stone": not bool(rec.get("adopted")),
            "record": rec,
            "failed_branches": list(branches_by_origin.get(cur, ())),
        })
        if parent_dig == cur:
            break
        cur = parent_dig

    hops = list(reversed(hops_rev))
    trunk_digests = {seed_dig, incumbent, *(h["digest"] for h in hops)}
    return {
        "seed": {"digest": seed_dig, "name": seed_name, "failed_branches": list(branches_by_origin.get(seed_dig, ()))},
        "incumbent": incumbent,
        "hops": hops,
        "incumbent_failed_branches": [
            r for r in branches_by_origin.get(incumbent, ())
            if str(r.get("digest") or "") not in trunk_digests
        ],
        "trunk_digests": trunk_digests,
    }


def render_lineage_chain(
    view: Mapping[str, Any],
    attribution_records: Sequence[Mapping[str, Any]],
) -> str:
    """Render ``evidence/lineage_chain.md``: HGM-Dual ancestral causal chain + AFlow node-local branch log."""

    chain = build_lineage_chain(view, attribution_records)
    seed = chain["seed"]
    hops = chain["hops"]
    inc_failed = chain["incumbent_failed_branches"]

    lines = [
        "# 祖先谱系因果链与节点分支日志（HGM-Dual + AFlow）",
        "",
        "沿 `seed → 当前在任版本` 逐跳展示每一代采纳真正带来增益的机制与分时距变化，"
        "并在每个节点下列出从该节点派生却未通过/无效的分支，防止在同一父本上重复撞墙。",
        "",
        f"- **起点**：{seed['name']} `{seed['digest'][:12]}` → **当前在任**：`{chain['incumbent'][:12]}`"
        f"（共 {len(hops)} 跳采纳）。",
        "",
    ]
    if hops:
        lines += [
            "## 1. 主干采纳因果链（从早到晚）",
            "",
            "| 跳次 | 父本 → 子本 | 核心机制 / 变更符号 | 隐藏 Δ (胜率) | 分时距 Δ | 摘要 |",
            "|---:|---|---|---:|---|---|",
        ]
        for idx, hop in enumerate(hops, 1):
            rec = hop["record"]
            mechs = ", ".join(rec.get("mechanism_tags") or ()) or "未分类"
            syms = rec.get("changed_symbols") or ()
            m_txt = f"{mechs}" + (f" (`{','.join(syms[:3])}`)" if syms else "")
            h_txt = " / ".join(f"h{h}:{_signed(v, 3)}" for h, v in sorted((rec.get("horizons") or {}).items())) or "–"
            role_tag = " [踏脚石]" if hop.get("is_stepping_stone") else ""
            lines.append(
                f"| {idx} | `{hop['parent'][:8]}` → **`{hop['label']}`**{role_tag} (`{hop['digest'][:8]}`) | "
                f"{m_txt.replace('|', '/')} | {_signed(rec.get('hidden_delta'), 4)} "
                f"({rec.get('better', 0)}/{rec.get('tasks', 0)}) | {h_txt} | "
                f"{_clip(rec.get('summary') or '', 110).replace('|', '/')} |"
            )
        lines.append("")
    else:
        lines += ["（当前在任版本仍为起点版本，尚无采纳跳次。）", ""]

    lines += [f"## 2. 当前在任版本 `{chain['incumbent'][:12]}` 上已尝试的派生分支（AFlow 节点局部日志）", ""]
    if inc_failed:
        lines += [
            "以下分支已直接以当前在任版本为父本评测过但未采纳；不要重复提交同机制局部微调，"
            "优先吸收 `CONFIRMED_MICRO_STEP` 叠加或针对 `TRADE_OFF_SPECIALIST` 做分时距/条件解耦：",
            "",
        ]
        for rec in reversed(inc_failed):
            mechs = ", ".join(rec.get("mechanism_tags") or ()) or "未分类"
            h_txt = " / ".join(f"h{h}:{_signed(v, 3)}" for h, v in sorted((rec.get("horizons") or {}).items()))
            flags = "；".join(rec.get("verdict_flags") or ())
            lines.append(
                f"- `{rec['label']}` [`{rec['verdict']}`]：Δ {_signed(rec.get('hidden_delta'), 4)}"
                f"（{rec.get('better', 0)}/{rec.get('tasks', 0)}"
                + (f"；{h_txt}" if h_txt else "")
                + f"）| 机制 `{mechs}`"
                + (f" | {flags}" if flags else "")
                + f" — {_clip(rec.get('summary') or '', 110)}"
            )
        lines.append("")
    else:
        lines += ["（当前在任版本上尚未出现未采纳的派生分支。）", ""]

    # Earlier ancestor failed branches (compact, up to last 3 ancestors)
    earlier_blocks: list[str] = []
    ancestors_to_show = [
        ("起点 seed", seed["digest"], seed["failed_branches"]),
        *((f"节点 `{h['label']}`", h["digest"], h["failed_branches"]) for h in hops[:-1]),
    ]
    for title, dig, branches in ancestors_to_show[-3:]:
        if dig == chain["incumbent"] or not branches:
            continue
        earlier_blocks.append(f"### {title} (`{dig[:8]}`) 上的历史未采纳分支（{len(branches)} 个）")
        for rec in branches[-4:]:
            earlier_blocks.append(
                f"- `{rec['label']}` [`{rec['verdict']}`] Δ {_signed(rec.get('hidden_delta'), 4)}"
                f"（{', '.join(rec.get('mechanism_tags') or ()) or '未分类'}）：{_clip(rec.get('summary') or '', 90)}"
            )
        earlier_blocks.append("")
    if earlier_blocks:
        lines += ["## 3. 早期祖先节点上的历史证伪分支（供参考）", "", *earlier_blocks]
    return "\n".join(lines).rstrip() + "\n"


def summarize_screen_batch(
    *,
    generation: int,
    scope: str,
    incumbent_digest: str,
    incumbent_mean: float | None,
    tasks: Sequence[str],
    results: Sequence[Mapping[str, Any]],
    seconds: float,
    variant_diffs: Mapping[str, Mapping[str, Any]] | None = None,
    relay_stage: int | None = None,
) -> dict[str, Any]:
    """Build compact ``evolver_screen`` ledger event payload from one ``screen_templates`` call."""

    compact_variants: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "")
        if not name or item.get("status") == "skipped":
            continue
        vdiff = (variant_diffs or {}).get(name) or {}
        row: dict[str, Any] = {
            "name": name,
            "status": str(item.get("status") or ""),
            "scope": scope,
        }
        for key in (
            "mean", "gain", "pre_gain", "walk_forward_gain", "err_corr",
            "blend_w", "blend_pre_gain", "blend_uq_gain", "blend_wf_gain",
            "better", "worse", "worst", "group_split", "blend_group_split",
        ):
            val = item.get(key)
            if val is None and key == "blend_w":
                val = item.get("blend_weight")
            if val is not None:
                if isinstance(val, bool):
                    row[key] = val
                elif isinstance(val, float):
                    fv = finite_float(val)
                    if fv is not None:
                        row[key] = round(fv, 4)
                else:
                    row[key] = val
        if isinstance(item.get("horizons"), Mapping) and item["horizons"]:
            row["horizons"] = {
                str(k): round(float(v), 4)
                for k, v in item["horizons"].items()
                if finite_float(v) is not None
            }
        if isinstance(item.get("group_gains"), Mapping) and item["group_gains"]:
            row["group_gains"] = {
                str(k): round(float(v), 4) for k, v in item["group_gains"].items() if finite_float(v) is not None
            }
        if item.get("problem"):
            row["problem"] = str(item["problem"])[:240]
        if vdiff.get("template_digest"):
            row["template_digest"] = str(vdiff["template_digest"])[:16]
        if vdiff.get("mechanisms"):
            row["mechanisms"] = list(vdiff["mechanisms"])[:6]
        if vdiff.get("changed_symbols"):
            row["changed_symbols"] = list(vdiff["changed_symbols"])[:8]
        if isinstance(vdiff.get("added"), int) or isinstance(vdiff.get("removed"), int):
            row["diff_lines"] = {"added": int(vdiff.get("added") or 0), "removed": int(vdiff.get("removed") or 0)}
        compact_variants.append(row)

    body: dict[str, Any] = {
        "generation": int(generation),
        "scope": scope,
        "incumbent": str(incumbent_digest),
        "incumbent_mean": round(float(incumbent_mean), 4) if finite_float(incumbent_mean) is not None else None,
        "task_count": len(tasks),
        "seconds": round(float(seconds), 1),
        "variants": compact_variants,
    }
    if relay_stage is not None:
        body["relay_stage"] = int(relay_stage)
    return body


def analyze_screen_ablations(
    screens: Sequence[Mapping[str, Any]],
    *,
    attribution_records: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Detect single-factor + combined ablation triplets within compatible ``screen_templates`` groups
    ``(generation, scope, task_count, incumbent)`` and compute marginal gains ``Δ(A)``, ``Δ(B)``, ``Δ(A+B)``
    and interaction ``Δ(A+B) - Δ(A) - Δ(B)``."""

    # Group strictly by compatible evaluation basis so fast (subset tasks) is never subtracted from full (all tasks)
    groups: dict[tuple[int, str, int, str], dict[str, Mapping[str, Any]]] = {}
    for batch in screens or ():
        if not isinstance(batch, Mapping):
            continue
        gen = int(batch.get("generation") or 0)
        b_scope = str(batch.get("scope") or "full")
        t_cnt = int(batch.get("task_count") or 0)
        inc_dig = str(batch.get("incumbent") or "")
        for var in batch.get("variants") or ():
            if not isinstance(var, Mapping) or var.get("status") != "ok":
                continue
            vname = str(var.get("name") or "")
            if not vname:
                continue
            v_scope = str(var.get("scope") or b_scope)
            gkey = (gen, v_scope, t_cnt, inc_dig)
            # Keep the LATEST record per variant name in chronological order
            groups.setdefault(gkey, {})[vname] = var

    def _metric(var: Mapping[str, Any]) -> tuple[float | None, str]:
        wf = finite_float(var.get("walk_forward_gain"))
        if wf is not None:
            return wf, "wf"
        g = finite_float(var.get("gain"))
        return g, "uq"

    # Collect explicit hypothesis-declared ablation_variants per generation
    hyp_triplets_by_gen: dict[int, list[tuple[str, str, str]]] = {}
    for rec in attribution_records or ():
        gen = int(rec.get("generation") or 0)
        hyp = rec.get("hypothesis") if isinstance(rec.get("hypothesis"), Mapping) else {}
        avars = [str(x).strip() for x in (hyp.get("ablation_variants") or ()) if str(x).strip()]
        if len(avars) >= 3:
            # Conventional order [v_only_a, v_only_b, v_combined] (or last item as combined)
            hyp_triplets_by_gen.setdefault(gen, []).append((avars[0], avars[1], avars[-1]))

    found: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, str, str, str]] = set()
    # Prefer full scope over fast scope when the same triplet exists in both
    ordered_groups = sorted(
        groups.items(),
        key=lambda kv: (kv[0][0], 0 if kv[0][1] == "full" else 1, -kv[0][2], kv[0][3]),
    )

    def _try_emit(
        gen: int, scope: str, va: Mapping[str, Any], vb: Mapping[str, Any], comb: Mapping[str, Any]
    ) -> bool:
        na, nb, c_name = str(va["name"]), str(vb["name"]), str(comb["name"])
        pair = tuple(sorted((na, nb)))
        dedup_key = (gen, pair[0], pair[1], c_name)
        if dedup_key in seen_keys:
            return False
        da, ka = _metric(va)
        db, kb = _metric(vb)
        dc, kc = _metric(comb)
        if da is None or db is None or dc is None:
            return False
        metric_name = kc if ka == kb == kc else "uq"
        if metric_name == "uq":
            da = finite_float(va.get("gain"))
            db = finite_float(vb.get("gain"))
            dc = finite_float(comb.get("gain"))
            if da is None or db is None or dc is None:
                return False
        seen_keys.add(dedup_key)
        interaction = dc - da - db
        verdict = (
            "正向协同" if interaction > 0.001
            else "负向抵消" if interaction < -0.001
            else "近似可加"
        )
        found.append({
            "generation": gen,
            "scope": scope,
            "a": na,
            "b": nb,
            "combined": c_name,
            "metric": metric_name,
            "delta_a": round(da, 4),
            "delta_b": round(db, 4),
            "delta_ab": round(dc, 4),
            "interaction": round(interaction, 4),
            "verdict": verdict,
        })
        return True

    for (gen, scope, _t_cnt, _inc_dig), latest in ordered_groups:
        if len(latest) < 3:
            continue
        # 1) Prioritize explicit hypothesis-declared ablation_variants triplets
        for na, nb, nc in hyp_triplets_by_gen.get(gen, ()):
            if na in latest and nb in latest and nc in latest and len({na, nb, nc}) == 3:
                _try_emit(gen, scope, latest[na], latest[nb], latest[nc])
                if len(found) >= 10:
                    return found
        # 2) Automatic structural/mechanism/naming decomposition within the same compatible group
        items = list(latest.values())
        for comb in items:
            c_name = str(comb.get("name") or "")
            if _metric(comb)[0] is None:
                continue
            c_syms = set(comb.get("changed_symbols") or ())
            c_mechs = set(comb.get("mechanisms") or ())
            singles = [
                v for v in items
                if str(v.get("name") or "") != c_name and _metric(v)[0] is not None
            ]
            for i in range(len(singles)):
                for j in range(i + 1, len(singles)):
                    va, vb = singles[i], singles[j]
                    na, nb = str(va["name"]), str(vb["name"])
                    a_syms, b_syms = set(va.get("changed_symbols") or ()), set(vb.get("changed_symbols") or ())
                    a_mechs, b_mechs = set(va.get("mechanisms") or ()), set(vb.get("mechanisms") or ())
                    sym_match = (
                        bool(a_syms) and bool(b_syms) and not (a_syms & b_syms)
                        and (a_syms | b_syms) <= c_syms and len(c_syms) <= len(a_syms | b_syms) + 2
                    )
                    mech_match = (
                        not sym_match and bool(a_mechs) and bool(b_mechs) and not (a_mechs & b_mechs)
                        and (a_mechs | b_mechs) == c_mechs
                    )
                    tokens_c = set(re.split(r"[_\-.]+", c_name.lower()))
                    a_core = {t for t in re.split(r"[_\-.]+", na.lower()) if t not in ("v", "only", "ablation", "test")}
                    b_core = {t for t in re.split(r"[_\-.]+", nb.lower()) if t not in ("v", "only", "ablation", "test")}
                    name_match = (
                        not (sym_match or mech_match)
                        and bool(a_core) and bool(b_core) and not (a_core & b_core)
                        and a_core <= tokens_c and b_core <= tokens_c
                        and ("plus" in tokens_c or "both" in tokens_c or "full" in tokens_c or "ab" in tokens_c
                             or len(tokens_c) >= len(a_core) + len(b_core))
                    )
                    if not (sym_match or mech_match or name_match):
                        continue
                    _try_emit(gen, scope, va, vb, comb)
                    if len(found) >= 10:
                        return found
    return found


def render_trial_journal(
    view: Mapping[str, Any],
    attribution_records: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Render ``evidence/trial_journal.md``: cross-generation persistence of ``screen_templates`` trials & ablations."""

    screens = view.get("screens") or ()
    lines = [
        "# 本地试错账本与单因子消融记录（`screen_templates` 跨代持久化）",
        "",
        "汇总历代 `screen_templates` 中试过但未全部进入隐藏期的本地变体原型，避免跨代重复造轮子，"
        "并显式保留低相关性（`err_corr < 0.96`）且因果凸融合为正（`blend_wf_gain > 0`）的正交原型。",
        "",
    ]
    if not screens:
        lines.append("（本次运行尚未记录 `screen_templates` 本地筛选事件。）")
        return "\n".join(lines) + "\n"

    # Flatten variants (newest generation first, deduplicate by (gen, relay_stage, name, scope))
    all_vars: list[dict[str, Any]] = []
    seen: set[tuple[int, int | None, str, str]] = set()
    for batch in reversed(screens):
        gen = int(batch.get("generation") or 0)
        scope = str(batch.get("scope") or "full")
        rstage = batch.get("relay_stage")
        rstage_int = int(rstage) if isinstance(rstage, int) and not isinstance(rstage, bool) else None
        for var in batch.get("variants") or ():
            if not isinstance(var, Mapping):
                continue
            vname = str(var.get("name") or "")
            key = (gen, rstage_int, vname, scope)
            if not vname or key in seen:
                continue
            seen.add(key)
            all_vars.append({"generation": gen, "relay_stage": rstage_int, "scope": scope, **var})

    # Map screened variants to promoted candidates so unpromoted orthogonal leads stand out clearly
    promoted_by_digest: dict[tuple[int, str], str] = {}
    promoted_by_syms: dict[tuple[int, tuple[str, ...]], list[tuple[str, str]]] = {}
    promoted_by_name: dict[tuple[int, str], list[tuple[str, str]]] = {}
    for rec in attribution_records:
        if rec.get("is_prose_only"):
            continue
        gen = int(rec.get("generation") or 0)
        tag_txt = f"已晋级 `{rec.get('label')}`"
        td = str(rec.get("template_digest") or "").strip()[:16]
        if td:
            promoted_by_digest[(gen, td)] = tag_txt
        syms = tuple(sorted(rec.get("changed_symbols") or ()))
        if syms:
            promoted_by_syms.setdefault((gen, syms), []).append((td, tag_txt))
        cname = str(rec.get("name") or "")
        if cname:
            promoted_by_name.setdefault((gen, cname), []).append((td, tag_txt))

    def _promo_status(var: Mapping[str, Any]) -> str:
        gen = int(var.get("generation") or 0)
        td = str(var.get("template_digest") or "").strip()[:16]
        if td and (gen, td) in promoted_by_digest:
            return promoted_by_digest[(gen, td)]
        syms = tuple(sorted(var.get("changed_symbols") or ()))
        if syms and (gen, syms) in promoted_by_syms:
            for rec_td, tag_txt in reversed(promoted_by_syms[(gen, syms)]):
                if not (td and rec_td and rec_td != td):
                    return tag_txt
        vname = str(var.get("name") or "")
        if (gen, vname) in promoted_by_name:
            for rec_td, tag_txt in reversed(promoted_by_name[(gen, vname)]):
                if not (td and rec_td and rec_td != td):
                    return tag_txt
        return "未晋级"

    # 1. Promising orthogonal / positive prototypes
    promising: list[dict[str, Any]] = []
    falsified: list[dict[str, Any]] = []
    for var in all_vars:
        status = str(var.get("status") or "")
        wf = finite_float(var.get("walk_forward_gain"))
        bwf = finite_float(var.get("blend_wf_gain"))
        gain = finite_float(var.get("gain"))
        ec = finite_float(var.get("err_corr"))
        is_ortho_lead = (ec is not None and ec < 0.96 and bwf is not None and bwf > 0.0005)
        is_wf_lead = (wf is not None and wf > 0.0015) or (wf is None and gain is not None and gain > 0.003)
        if status == "ok" and (is_ortho_lead or is_wf_lead):
            promising.append(var)
        elif status == "failed" or (wf is not None and wf <= -0.002) or (gain is not None and gain <= -0.003):
            falsified.append(var)

    promising.sort(
        key=lambda v: -(max(
            float(v["blend_wf_gain"]) if finite_float(v.get("blend_wf_gain")) is not None else -1e9,
            float(v["walk_forward_gain"]) if finite_float(v.get("walk_forward_gain")) is not None else -1e9,
            float(v["gain"]) if finite_float(v.get("gain")) is not None else -1e9,
        ))
    )
    if promising:
        lines += [
            "## 1. 高价值本地原型（正双折增益或正交凸融合潜力）",
            "",
            "| 代 | 变体 | 范围 | 机制 / 符号 | uq Δ | pre Δ | wf Δ | err_corr | blend wf Δ | 分组分裂 | 晋级 |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
        for var in promising[:MAX_JOURNAL_ROWS // 2]:
            mechs = ", ".join(var.get("mechanisms") or ()) or "–"
            syms = ",".join((var.get("changed_symbols") or ())[:3])
            m_cell = f"{mechs}" + (f" (`{syms}`)" if syms else "")
            ec = finite_float(var.get("err_corr"))
            bw = finite_float(var.get("blend_w"))
            if bw is None:
                bw = finite_float(var.get("blend_weight"))
            bwf_cell = _signed(var.get("blend_wf_gain"), 4)
            if bw is not None and bwf_cell != "–":
                bwf_cell += f" (w={bw:.2g})"
            split_s = "⚠ 分裂" if var.get("group_split") else "一致"
            rstage = var.get("relay_stage")
            gen_lbl = f"g{var['generation']}-r{rstage}" if rstage else f"g{var['generation']}"
            lines.append(
                f"| {gen_lbl} | `{var['name']}` | {var['scope']} | {m_cell.replace('|', '/')} | "
                f"{_signed(var.get('gain'), 4)} | {_signed(var.get('pre_gain'), 4)} | "
                f"{_signed(var.get('walk_forward_gain'), 4)} | {f'{ec:.3f}' if ec is not None else '–'} | "
                f"{bwf_cell} | {split_s} | {_promo_status(var)} |"
            )
        lines.append("")

    if falsified:
        lines += [
            "## 2. 已被本地双折证伪或崩溃的变体（请勿跨代重造）",
            "",
            "| 代 | 变体 | 范围 | 状态 | 机制 / 符号 | uq Δ | wf Δ | 备注 |",
            "|---:|---|---|---|---|---:|---:|---|",
        ]
        for var in falsified[:MAX_JOURNAL_ROWS // 2]:
            mechs = ", ".join(var.get("mechanisms") or ()) or "–"
            syms = ",".join((var.get("changed_symbols") or ())[:3])
            m_cell = f"{mechs}" + (f" (`{syms}`)" if syms else "")
            note = _clip(str(var.get("problem") or ("分组符号分裂" if var.get("group_split") else "本地显著为负")), 80)
            rstage = var.get("relay_stage")
            gen_lbl = f"g{var['generation']}-r{rstage}" if rstage else f"g{var['generation']}"
            lines.append(
                f"| {gen_lbl} | `{var['name']}` | {var['scope']} | {var['status']} | "
                f"{m_cell.replace('|', '/')} | {_signed(var.get('gain'), 4)} | "
                f"{_signed(var.get('walk_forward_gain'), 4)} | {note.replace('|', '/')} |"
            )
        lines.append("")

    ablations = analyze_screen_ablations(screens, attribution_records=attribution_records)
    if ablations:
        lines += [
            "## 3. 单因子消融边际贡献与交互分解（MLE-STAR）",
            "",
            "| 代 | 因子 A | 因子 B | 组合 A+B | 指标 | Δ(A) | Δ(B) | Δ(A+B) | 交互项 Δ(AB)−Δ(A)−Δ(B) | 判断 |",
            "|---:|---|---|---|---|---:|---:|---:|---:|---|",
        ]
        for row in ablations:
            lines.append(
                f"| g{row['generation']} | `{row['a']}` | `{row['b']}` | `{row['combined']}` | {row['metric']} | "
                f"{row['delta_a']:+.4f} | {row['delta_b']:+.4f} | {row['delta_ab']:+.4f} | "
                f"{row['interaction']:+.4f} | {row['verdict']} |"
            )
        lines.append("")

    if not promising and not falsified and not ablations:
        lines.append(f"（已记录 {len(all_vars)} 个本地筛选变体，结果均在噪声区间 ±0.002 内。）")
    return "\n".join(lines).rstrip() + "\n"


def _summarize_dim_effects(effect_map: Mapping[Any, Sequence[float]]) -> dict[str, float]:
    return {
        str(k): round(float(sum(vs) / len(vs)), 4)
        for k, vs in sorted(effect_map.items(), key=lambda kv: str(kv[0]))
        if vs
    }


def _synthesize_deterministic_entries(
    attribution_records: Sequence[Mapping[str, Any]],
    *,
    trunk_digests: set[str],
    inherited: bool = False,
) -> list[dict[str, Any]]:
    """Deterministically fold attribution records into lifecycle-managed Playbook entries by mechanism."""

    buckets: dict[str, list[Mapping[str, Any]]] = {}
    for rec in attribution_records:
        tags = rec.get("mechanism_tags") or ()
        if not tags:
            continue
        for tag in tags:
            buckets.setdefault(str(tag), []).append(rec)

    entries: list[dict[str, Any]] = []
    for mech_id, recs in sorted(buckets.items()):
        helpful = 0
        harmful = 0
        neutral = 0
        l2h_hits = 0
        l2h_total = 0
        illusions = 0
        noops = 0
        tradeoffs = 0
        adopted_on_trunk = False
        adopted_gens: list[int] = []
        h_effects: dict[int, list[float]] = {}
        g_effects: dict[str, list[float]] = {}
        refs: list[dict[str, Any]] = []
        recent_outcomes: list[str] = []

        for rec in recs:
            verdict = str(rec.get("verdict") or VERDICT_INCONCLUSIVE_NOISE)
            hd = float(rec.get("hidden_delta") or 0.0)
            ld = finite_float(rec.get("local_uq_delta"))
            gen = int(rec.get("generation") or 0)
            if ld is not None and abs(ld) >= 0.001:
                l2h_total += 1
                if (ld > 0 and hd > 0) or (ld < 0 and hd < 0):
                    l2h_hits += 1
            if verdict in (VERDICT_CONFIRMED_WIN, VERDICT_CONFIRMED_MICRO_STEP):
                helpful += 1
                recent_outcomes.append("pos")
            elif verdict in (VERDICT_CONFIRMED_REGRESSION, VERDICT_LOCAL_TO_HIDDEN_ILLUSION):
                harmful += 1
                recent_outcomes.append("neg")
                if verdict == VERDICT_LOCAL_TO_HIDDEN_ILLUSION:
                    illusions += 1
            elif verdict == VERDICT_INEFFECTIVE_NOOP:
                neutral += 1
                noops += 1
                recent_outcomes.append("noop")
            elif verdict == VERDICT_TRADE_OFF_SPECIALIST:
                tradeoffs += 1
                recent_outcomes.append("tradeoff")
            else:
                neutral += 1
                recent_outcomes.append("noise")

            if rec.get("adopted") and str(rec.get("digest") or "") in trunk_digests:
                adopted_on_trunk = True
                adopted_gens.append(gen)

            for h, hv in (rec.get("horizons") or {}).items():
                h_effects.setdefault(int(h), []).append(float(hv))
            for g, gv in (rec.get("groups") or {}).items():
                g_effects.setdefault(str(g), []).append(float(gv))
            refs.append({
                "gen": gen,
                "cand": str(rec.get("label") or rec.get("name") or ""),
                "verdict": verdict,
                "delta": round(hd, 4),
            })

        # Compute AdMem lifecycle status & category
        last_adopted_gen = max(adopted_gens) if adopted_gens else -1
        post_adopt_failures = sum(
            1 for r in recs
            if int(r.get("generation") or 0) > last_adopted_gen
            and r.get("verdict") in (VERDICT_CONFIRMED_REGRESSION, VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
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

        human = MECHANISM_LABELS.get(mech_id, mech_id)
        dim = MECHANISM_TO_DIM.get(mech_id, "residual_dynamics")

        if adopted_on_trunk and post_adopt_failures == 0 and not has_dim_split and post_adopt_micro == 0:
            status = "absorbed_in_incumbent"
            category = "confirmed_mechanism"
            condition = "该机制核心改动已合入当前在任版本主干"
            guidance = "勿重复实现相同改动；仅在具备新正交证据时考虑扩展其适用时距或模型族。"
        elif illusions >= 1 and helpful == 0:
            status = "refuted"
            category = "overfit_trap"
            condition = f"本地→隐藏期同号率 {l2h_hits}/{l2h_total}（出现 {illusions} 次显著反转）"
            guidance = "本地短期窗口改善极易在隐藏期反转；严禁仅凭单折本地增益提交，须双折+强正则验证。"
        elif has_dim_split or (helpful >= 1 and harmful >= 1) or (tradeoffs >= 1 and helpful == 0):
            status = "contested"
            category = "regime_boundary"
            cond_bits = []
            if pos_h or neg_h:
                cond_bits.append(f"时距边界：正向 {', '.join(pos_h) or '无'} vs 负向 {', '.join(neg_h) or '无'}")
            if pos_g or neg_g:
                cond_bits.append(f"分组边界：正向 {', '.join(pos_g) or '无'} vs 负向 {', '.join(neg_g) or '无'}")
            if helpful >= 1 and harmful >= 1:
                cond_bits.append(f"正向 {helpful} 次 vs 负向/反转 {harmful} 次（扩展适用范围易退化）")
            condition = "；".join(cond_bits) or "不同时距或数据组表现方向相反"
            guidance = "切忌全局无条件替换；按正向时距/工况做显式分流或条件门控隔离。"
        elif helpful >= 1 and trailing_two_bad and not adopted_on_trunk:
            status = "deprecated"
            category = "dead_end"
            condition = "早期有正向记录，但最近连续 2 次独立验证均退化或无效果"
            guidance = "该方向边际收益已枯竭，自动清退活跃建议区；转向其他正交维度。"
        elif (
            harmful >= 2 or (harmful >= 1 and any(r["delta"] <= -0.005 for r in refs)) or noops >= 2
        ) and helpful == 0:
            status = "refuted"
            category = "dead_end"
            condition = f"累计负向/空改 {harmful + noops} 次、零正向兑现"
            guidance = "已证伪或无效方向；如确需重探，必须在提案 falsification 中写明打破了哪条旧边界条件。"
        elif helpful >= 2 and harmful == 0:
            status = "confirmed"
            category = "harness_ops" if mech_id == "harness_workflow_prose" else "confirmed_mechanism"
            condition = (
                f"多次隐藏期独立同向兑现（{helpful} 正 / 0 负"
                + ("；主干已含初版，且有更新正向微步待叠加" if adopted_on_trunk else "")
                + "）"
            )
            guidance = (
                f"优先在 {', '.join(pos_h) or '全时距'} 上保留或与其他微步踏脚石正交叠加。"
            )
        elif helpful >= 1 and harmful == 0:
            status = "provisional"
            category = "harness_ops" if mech_id == "harness_workflow_prose" else "confirmed_mechanism"
            condition = "单次隐藏期正向兑现（待独立二次确认或与正交踏脚石叠加）"
            guidance = "可作为踏脚石组合候选，优先与作用在不同时距/维度的正增益机制叠加。"
        else:
            status = "provisional"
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
        }
        if inherited_from_status is not None:
            entry_obj["inherited_from_status"] = inherited_from_status
        entries.append(entry_obj)
    return entries


def verify_playbook_delta(
    delta_ops: Sequence[Mapping[str, Any]],
    attribution_records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Host anti-hallucination verification gate for ACE incremental Playbook delta operations.

    Every ``evidence_ref`` claiming a ``(gen, cand)`` (and optional ``delta`` / ``verdict``) must match
    the actual folded ledger attribution records and be polarity-consistent with ``SUPPORT`` / ``REFUTE``
    / ``MARK_ABSORBED``; fabricated, non-finite, or polarity-inverted refs are rejected so no hallucinated
    conclusion can poison subsequent generations.
    """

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
                actual_verdict in (VERDICT_CONFIRMED_WIN, VERDICT_CONFIRMED_MICRO_STEP)
                or (actual_verdict == VERDICT_TRADE_OFF_SPECIALIST and actual_delta > 0.001)
            ):
                bad_reason = f"polarity_mismatch:SUPPORT_on_{actual_verdict or 'unknown'}"
                break
            if op_type in ("REFUTE", "DEPRECATE") and matched.get("timeout_contaminated"):
                bad_reason = f"timeout_contaminated_evidence:{matched.get('label')}"
                break
            if op_type in ("REFUTE", "DEPRECATE") and not (
                actual_verdict in (
                    VERDICT_CONFIRMED_REGRESSION,
                    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
                    VERDICT_INEFFECTIVE_NOOP,
                )
                or actual_delta <= 0.0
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
            verified_refs.append({
                "gen": ref_key[0],
                "cand": ref_key[1],
                "verdict": actual_verdict,
                "delta": round(actual_delta, 4),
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
                rk = (int(r.get("gen") or 0), str(r.get("cand") or ""))
                seen_map.setdefault(rk, dict(r))
        seen_refs_by_id[eid0] = seen_map
    adopted_ref_keys: set[tuple[int, str]] = {
        (
            int(r.get("generation") or 0),
            str(r.get("label") or f"g{int(r.get('generation') or 0)}{r.get('name') or ''}"),
        )
        for r in attribution_records
        if isinstance(r, Mapping) and r.get("adopted")
    }
    rejected_total = 0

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
        dims = (
            list(dict.fromkeys(MECHANISM_TO_DIM.get(t, "residual_dynamics") for t in tags))
            or ["residual_dynamics"]
        )
        pos_refs = sum(
            1 for r in refs_clean
            if r.get("verdict") in (VERDICT_CONFIRMED_WIN, VERDICT_CONFIRMED_MICRO_STEP)
        )
        neg_refs = sum(
            1 for r in refs_clean
            if r.get("verdict") in (VERDICT_CONFIRMED_REGRESSION, VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
        )
        illusion_refs = sum(
            1 for r in refs_clean if r.get("verdict") == VERDICT_LOCAL_TO_HIDDEN_ILLUSION
        )
        noop_refs = sum(
            1 for r in refs_clean if r.get("verdict") == VERDICT_INEFFECTIVE_NOOP
        )
        tradeoff_refs = sum(
            1 for r in refs_clean if r.get("verdict") == VERDICT_TRADE_OFF_SPECIALIST
        )
        has_adopted_ref = any(
            (int(r.get("gen") or 0), str(r.get("cand") or "")) in adopted_ref_keys
            for r in refs_clean
        )
        has_severe_reg = any(
            r.get("verdict") in (VERDICT_CONFIRMED_REGRESSION, VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
            and float(r.get("delta") or 0.0) <= -0.005
            for r in refs_clean
        )
        sorted_refs = sorted(refs_clean, key=lambda r: int(r.get("gen") or 0))
        trailing_two_bad = len(sorted_refs) >= 2 and all(
            r.get("verdict") in (
                VERDICT_CONFIRMED_REGRESSION,
                VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
                VERDICT_INEFFECTIVE_NOOP,
            )
            for r in sorted_refs[-2:]
        )
        if cat == "overfit_trap":
            if illusion_refs == 0:
                cat = "dead_end"
            elif pos_refs > 0:
                cat = "regime_boundary"
        # Never allow an ADD op to forge unverified counts or bypass lifecycle promotion rules
        if st == "confirmed":
            if pos_refs < 2 or neg_refs > 0:
                st = "provisional"
        elif st == "refuted":
            if not (
                pos_refs == 0
                and (
                    neg_refs >= 2
                    or noop_refs >= 2
                    or (cat == "overfit_trap" and illusion_refs >= 1)
                    or (neg_refs >= 1 and has_severe_reg)
                )
            ):
                st = "provisional"
        elif st == "absorbed_in_incumbent":
            if not (has_adopted_ref and neg_refs == 0):
                st = "provisional"
            elif cat != "harness_ops":
                cat = "confirmed_mechanism"
        elif st == "contested":
            if not ((pos_refs >= 1 and neg_refs >= 1) or tradeoff_refs >= 1):
                st = "provisional"
        elif st == "deprecated":
            if not (pos_refs >= 1 and trailing_two_bad and not has_adopted_ref):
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
            "title": _clip(str(op.get("title") or MECHANISM_LABELS.get(mech_id, eid)), 120),
            "condition": _clip(str(op.get("condition") or ""), 240),
            "guidance": _clip(str(op.get("guidance") or ""), 300),
            "mechanism_tags": tags,
            "dimensions": dims,
            "status": st,
            "helpful_count": pos_refs,
            "harmful_count": neg_refs,
            "neutral_count": max(0, len(refs_clean) - pos_refs - neg_refs - tradeoff_refs),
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
                seen_refs_by_id[eid] = {
                    (int(r.get("gen") or 0), str(r.get("cand") or "")): dict(r)
                    for r in init_refs
                }
                continue
            if kind == "MERGE":
                target_id = str(op.get("target_id") or "").strip()
                if eid in by_id and target_id and target_id in by_id and target_id != eid:
                    entry = by_id[eid]
                    tgt = by_id[target_id]
                    tgt_seen = seen_refs_by_id.setdefault(target_id, {})
                    src_seen = seen_refs_by_id.get(eid) or {
                        (int(r.get("gen") or 0), str(r.get("cand") or "")): dict(r)
                        for r in (entry.get("evidence_refs") or ())
                        if isinstance(r, Mapping)
                    }
                    tgt_refs = list(tgt.get("evidence_refs") or ())
                    overlap_pos = overlap_neg = overlap_neu = 0
                    extra_refs: list[dict[str, Any]] = []
                    for rk, r in src_seen.items():
                        if rk in tgt_seen:
                            rv = str(r.get("verdict") or "")
                            if rv in (VERDICT_CONFIRMED_WIN, VERDICT_CONFIRMED_MICRO_STEP):
                                overlap_pos += 1
                            elif rv in (VERDICT_CONFIRMED_REGRESSION, VERDICT_LOCAL_TO_HIDDEN_ILLUSION):
                                overlap_neg += 1
                            elif rv != VERDICT_TRADE_OFF_SPECIALIST:
                                overlap_neu += 1
                        else:
                            tgt_seen[rk] = dict(r)
                            extra_refs.append(dict(r))
                    tgt["helpful_count"] = int(tgt.get("helpful_count") or 0) + max(
                        0, int(entry.get("helpful_count") or 0) - overlap_pos
                    )
                    tgt["harmful_count"] = int(tgt.get("harmful_count") or 0) + max(
                        0, int(entry.get("harmful_count") or 0) - overlap_neg
                    )
                    tgt["neutral_count"] = int(tgt.get("neutral_count") or 0) + max(
                        0, int(entry.get("neutral_count") or 0) - overlap_neu
                    )
                    # Also absorb any verified evidence_refs attached directly to the MERGE op
                    for r in op.get("evidence_refs") or ():
                        rk = (int(r.get("gen") or 0), str(r.get("cand") or ""))
                        if rk in tgt_seen:
                            continue
                        tgt_seen[rk] = dict(r)
                        extra_refs.append(dict(r))
                        rv = str(r.get("verdict") or "")
                        if rv in (VERDICT_CONFIRMED_WIN, VERDICT_CONFIRMED_MICRO_STEP):
                            tgt["helpful_count"] = int(tgt.get("helpful_count") or 0) + 1
                        elif rv in (VERDICT_CONFIRMED_REGRESSION, VERDICT_LOCAL_TO_HIDDEN_ILLUSION):
                            tgt["harmful_count"] = int(tgt.get("harmful_count") or 0) + 1
                        elif rv != VERDICT_TRADE_OFF_SPECIALIST:
                            tgt["neutral_count"] = int(tgt.get("neutral_count") or 0) + 1
                    if extra_refs:
                        tgt["evidence_refs"] = (tgt_refs + extra_refs)[-8:]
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
                        int(tgt.get("last_updated_gen") or 0),
                        int(entry.get("last_updated_gen") or 0),
                        gen,
                    )
                    # Recompute merged lifecycle status & category deterministically from combined evidence
                    all_m_refs = list(tgt_seen.values())
                    m_help = int(tgt.get("helpful_count") or 0)
                    m_harm = int(tgt.get("harmful_count") or 0)
                    m_neu = int(tgt.get("neutral_count") or 0)
                    m_illusion = (
                        tgt.get("category") == "overfit_trap"
                        or entry.get("category") == "overfit_trap"
                        or any(r.get("verdict") == VERDICT_LOCAL_TO_HIDDEN_ILLUSION for r in all_m_refs)
                    )
                    m_tradeoff = (
                        tgt.get("status") == "contested"
                        or entry.get("status") == "contested"
                        or any(r.get("verdict") == VERDICT_TRADE_OFF_SPECIALIST for r in all_m_refs)
                    )
                    m_absorbed = (
                        tgt.get("status") == "absorbed_in_incumbent"
                        or entry.get("status") == "absorbed_in_incumbent"
                    )
                    m_noop = sum(1 for r in all_m_refs if r.get("verdict") == VERDICT_INEFFECTIVE_NOOP)
                    m_noise = any(r.get("verdict") == VERDICT_INCONCLUSIVE_NOISE for r in all_m_refs)
                    m_enough_noops = m_noop >= 2 or (not m_noise and m_neu >= 2 and m_noop >= 1)
                    m_severe = any(
                        r.get("verdict") in (VERDICT_CONFIRMED_REGRESSION, VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
                        and float(r.get("delta") or 0.0) <= -0.005
                        for r in all_m_refs
                    )
                    if m_illusion and m_help == 0 and m_harm >= 1:
                        tgt["status"] = "refuted"
                        tgt["category"] = "overfit_trap"
                    elif (m_help >= 1 and m_harm >= 1) or (m_tradeoff and m_help == 0):
                        tgt["status"] = "contested"
                        tgt["category"] = "regime_boundary"
                    elif m_absorbed and m_harm == 0:
                        tgt["status"] = "absorbed_in_incumbent"
                        if tgt.get("category") != "harness_ops":
                            tgt["category"] = "confirmed_mechanism"
                    elif m_help == 0 and (m_harm >= 2 or (m_harm >= 1 and m_severe) or m_enough_noops):
                        tgt["status"] = "refuted"
                        if tgt.get("category") != "overfit_trap":
                            tgt["category"] = "dead_end"
                    elif m_help >= 2 and m_harm == 0 and tgt.get("status") in (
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
            all_entry_refs = list(entry_seen.values())
            if kind == "SUPPORT":
                # Strict idempotency: only increment helpful_count for genuinely new, uncounted evidence_refs
                if new_refs:
                    entry["helpful_count"] = int(entry.get("helpful_count") or 0) + len(new_refs)
                help_cnt = int(entry.get("helpful_count") or 0)
                harm_cnt = int(entry.get("harmful_count") or 0)
                if harm_cnt > 0 and help_cnt >= 1 and new_refs:
                    entry["status"] = "contested"
                    entry["category"] = "regime_boundary"
                elif harm_cnt == 0 and help_cnt >= 2 and (
                    entry.get("status") in ("provisional", "inherited_provisional")
                    or (
                        entry.get("status") == "absorbed_in_incumbent"
                        and any(int(r.get("gen") or 0) > int(entry.get("last_updated_gen") or 0) for r in new_refs)
                    )
                ):
                    entry["status"] = "confirmed"
            elif kind == "REFUTE":
                noop_new = 0
                tradeoff_new = 0
                if new_refs:
                    harm_new = sum(
                        1 for r in new_refs
                        if r.get("verdict") in (VERDICT_CONFIRMED_REGRESSION, VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
                    )
                    noop_new = sum(1 for r in new_refs if r.get("verdict") == VERDICT_INEFFECTIVE_NOOP)
                    noise_new = sum(1 for r in new_refs if r.get("verdict") == VERDICT_INCONCLUSIVE_NOISE)
                    tradeoff_new = sum(1 for r in new_refs if r.get("verdict") == VERDICT_TRADE_OFF_SPECIALIST)
                    if harm_new:
                        entry["harmful_count"] = int(entry.get("harmful_count") or 0) + harm_new
                    if noop_new + noise_new:
                        entry["neutral_count"] = int(entry.get("neutral_count") or 0) + noop_new + noise_new
                    if any(r.get("verdict") == VERDICT_LOCAL_TO_HIDDEN_ILLUSION for r in new_refs):
                        entry["category"] = "overfit_trap"
                harm_cnt = int(entry.get("harmful_count") or 0)
                neu_cnt = int(entry.get("neutral_count") or 0)
                help_cnt = int(entry.get("helpful_count") or 0)
                noop_cnt = sum(1 for r in all_entry_refs if r.get("verdict") == VERDICT_INEFFECTIVE_NOOP)
                has_noise_ref = any(r.get("verdict") == VERDICT_INCONCLUSIVE_NOISE for r in all_entry_refs)
                enough_noops = noop_cnt >= 2 or (
                    not has_noise_ref and neu_cnt >= 2 and (noop_cnt >= 1 or noop_new >= 1)
                )
                has_severe_reg = any(
                    r.get("verdict") in (VERDICT_CONFIRMED_REGRESSION, VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
                    and float(r.get("delta") or 0.0) <= -0.005
                    for r in all_entry_refs
                )
                if help_cnt == 0 and (
                    harm_cnt >= 2
                    or (entry.get("category") == "overfit_trap" and harm_cnt >= 1)
                    or (harm_cnt >= 1 and has_severe_reg)
                    or enough_noops
                ):
                    entry["status"] = "refuted"
                    if entry.get("category") != "overfit_trap":
                        entry["category"] = "dead_end"
                elif help_cnt == 0 and tradeoff_new and entry.get("category") != "overfit_trap":
                    entry["status"] = "contested"
                    entry["category"] = "regime_boundary"
                elif help_cnt > 0 and new_refs:
                    if harm_cnt >= 1 or tradeoff_new:
                        entry["status"] = "contested"
                        entry["category"] = "regime_boundary"
                    else:
                        ordered_refs = sorted(
                            enumerate(all_entry_refs),
                            key=lambda ir: (int(ir[1].get("gen") or 0), ir[0]),
                        )
                        trailing_bad = len(ordered_refs) >= 2 and all(
                            r.get("verdict") in (
                                VERDICT_CONFIRMED_REGRESSION,
                                VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
                                VERDICT_INEFFECTIVE_NOOP,
                            )
                            for _i, r in ordered_refs[-2:]
                        )
                        if trailing_bad and entry.get("status") != "absorbed_in_incumbent":
                            entry["status"] = "deprecated"
                            entry["category"] = "dead_end"
            elif kind == "REFINE_CONDITION":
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
                if any(r.get("verdict") == VERDICT_TRADE_OFF_SPECIALIST for r in new_refs) and not (
                    entry.get("category") == "overfit_trap" and int(entry.get("helpful_count") or 0) == 0
                ):
                    entry["status"] = "contested"
                    entry["category"] = "regime_boundary"
            elif kind == "MARK_ABSORBED":
                if new_refs:
                    entry["helpful_count"] = int(entry.get("helpful_count") or 0) + len(new_refs)
                if int(entry.get("harmful_count") or 0) > 0:
                    entry["status"] = "contested"
                    entry["category"] = "regime_boundary"
                else:
                    entry["status"] = "absorbed_in_incumbent"
                    if entry.get("category") != "harness_ops":
                        entry["category"] = "confirmed_mechanism"
            elif kind == "DEPRECATE":
                if new_refs:
                    harm_new = sum(
                        1 for r in new_refs
                        if r.get("verdict") in (VERDICT_CONFIRMED_REGRESSION, VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
                    )
                    neu_new = sum(
                        1 for r in new_refs
                        if r.get("verdict") in (VERDICT_INEFFECTIVE_NOOP, VERDICT_INCONCLUSIVE_NOISE)
                    )
                    if harm_new:
                        entry["harmful_count"] = int(entry.get("harmful_count") or 0) + harm_new
                    if neu_new:
                        entry["neutral_count"] = int(entry.get("neutral_count") or 0) + neu_new
                entry["status"] = "deprecated"
            entry["last_updated_gen"] = max(int(entry.get("last_updated_gen") or 0), gen)

    # Bound total entries (AdMem utility eviction: retain active confirmed/refuted/contested/overfit first)
    priority = {
        "overfit_trap": 0,
        "regime_boundary": 1,
        "confirmed_mechanism": 2,
        "dead_end": 3,
        "harness_ops": 4,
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


def curate_round_deltas(
    view: Mapping[str, Any],
    generation: int,
    *,
    task_groups: Mapping[str, str] | None = None,
    diversity: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Deterministically generate a host-verified ``playbook_updated`` delta event for one finished round."""

    all_records = build_attribution_records(view, task_groups=task_groups, diversity=diversity)
    round_records = [r for r in all_records if int(r.get("generation") or 0) == int(generation)]
    if not round_records:
        return None
    chain = build_lineage_chain(view, all_records)
    trunk = chain["trunk_digests"]

    ops: list[dict[str, Any]] = []
    for rec in round_records:
        verdict = str(rec.get("verdict") or "")
        ref = {
            "gen": int(rec["generation"]),
            "cand": str(rec["label"]),
            "verdict": verdict,
            "delta": round(float(rec["hidden_delta"]), 4),
        }
        for mech_id in rec.get("mechanism_tags") or ():
            eid = f"exp-{mech_id}"
            common = {
                "id": eid,
                "title": MECHANISM_LABELS.get(mech_id, mech_id),
                "mechanism_tags": [mech_id],
                "evidence_refs": [ref],
            }
            if rec.get("adopted") and str(rec.get("digest") or "") in trunk:
                ops.append({"op": "MARK_ABSORBED", "category": "confirmed_mechanism", **common})
            elif verdict in (VERDICT_CONFIRMED_WIN, VERDICT_CONFIRMED_MICRO_STEP):
                ops.append({
                    "op": "SUPPORT",
                    "category": "harness_ops" if mech_id == "harness_workflow_prose" else "confirmed_mechanism",
                    **common,
                })
            elif verdict in (VERDICT_CONFIRMED_REGRESSION, VERDICT_LOCAL_TO_HIDDEN_ILLUSION, VERDICT_INEFFECTIVE_NOOP):
                ops.append({
                    "op": "REFUTE",
                    "category": "overfit_trap" if verdict == VERDICT_LOCAL_TO_HIDDEN_ILLUSION else "dead_end",
                    **common,
                })
            elif verdict == VERDICT_TRADE_OFF_SPECIALIST:
                flags_txt = "；".join(rec.get("verdict_flags") or ())
                ops.append({
                    "op": "REFINE_CONDITION",
                    "category": "regime_boundary",
                    "condition": flags_txt or "存在跨时距或跨数据组方向分化",
                    **common,
                })
    if not ops:
        return None
    verified_ops, _ = verify_playbook_delta(ops, all_records)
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
            elif verdict in (VERDICT_CONFIRMED_REGRESSION, VERDICT_INEFFECTIVE_NOOP):
                row["failures"] += 1

    for batch in screens or ():
        for var in batch.get("variants") or ():
            if not isinstance(var, Mapping):
                continue
            dims = {MECHANISM_TO_DIM.get(str(m), "residual_dynamics") for m in (var.get("mechanisms") or ())}
            for dim in dims:
                if dim in stats:
                    stats[dim]["screen_variants"] += 1

    rows = list(stats.values())
    blind_spots = [row["dimension"] for row in rows if row["candidates"] == 0]
    under_explored = [
        row["dimension"] for row in rows
        if row["candidates"] <= 1 and row["wins"] == 0 and row["dimension"] != "harness_workflow"
    ]
    return {
        "rows": rows,
        "blind_spots": blind_spots,
        "under_explored": under_explored,
    }


def build_experience_playbook(
    view: Mapping[str, Any],
    *,
    prior: Sequence[Mapping[str, Any]] = (),
    task_groups: Mapping[str, str] | None = None,
    diversity: Mapping[str, Any] | None = None,
    attribution_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fold current run (and strictly allowed ``prior`` runs, downgraded to ``inherited_provisional``)
    into the canonical Verified Experience Playbook + 7-dimension coverage audit."""

    own_records = (
        list(attribution_records)
        if attribution_records is not None
        else build_attribution_records(view, task_groups=task_groups, diversity=diversity)
    )
    chain = build_lineage_chain(view, own_records)
    own_entries = _synthesize_deterministic_entries(own_records, trunk_digests=chain["trunk_digests"], inherited=False)

    # Merge strictly run-allowed prior runs (only populated when use_prior_runs=True) as inherited_provisional.
    # Aggregate across ALL allowed prior runs so later runs are not shadowed by the first, while current-run
    # evidence always takes precedence and inherited entries are never promoted beyond inherited_provisional.
    merged: dict[str, dict[str, Any]] = {e["id"]: e for e in own_entries}
    prior_all_records: list[dict[str, Any]] = []
    prior_all_trunks: set[str] = set()
    prior_curated_entries: list[dict[str, Any]] = []
    for other in prior or ():
        p_records = build_attribution_records(other, task_groups=task_groups)
        if not p_records:
            continue
        p_chain = build_lineage_chain(other, p_records)
        prior_all_records.extend(p_records)
        prior_all_trunks |= set(p_chain["trunk_digests"])
        p_curated = [
            ev for ev in (other.get("playbook_deltas") or ())
            if isinstance(ev, Mapping) and str(ev.get("source") or "curated") != "deterministic"
        ]
        if p_curated:
            p_base = _synthesize_deterministic_entries(
                p_records, trunk_digests=p_chain["trunk_digests"], inherited=True
            )
            p_applied, _ = apply_playbook_deltas(p_base, p_curated, p_records)
            for pe in p_applied:
                pe["status"] = "inherited_provisional"
                if not str(pe.get("condition") or "").startswith("[跨运行继承"):
                    pe["condition"] = f"[跨运行继承·待本运行复核] {pe.get('condition') or ''}".strip()
                prior_curated_entries.append(pe)
    if prior_all_records:
        for pe in _synthesize_deterministic_entries(
            prior_all_records, trunk_digests=prior_all_trunks, inherited=True
        ):
            if pe["id"] not in merged:
                merged[pe["id"]] = pe
    for pe in prior_curated_entries:
        if pe["id"] not in merged:
            merged[pe["id"]] = pe

    # Apply any host-verified curated/external playbook_updated deltas from this run's ledger
    # (Skip purely deterministic round events already reflected in own_entries to avoid redundant work.)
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
    """Extract active refuted dead-ends and local→hidden overfit traps for dynamic ``dead_end_warnings``."""

    found: list[dict[str, Any]] = []
    for entry in playbook.get("entries") or ():
        if not isinstance(entry, Mapping):
            continue
        status = str(entry.get("status") or "")
        category = str(entry.get("category") or "")
        harmful = int(entry.get("harmful_count") or 0)
        is_inherited = status == "inherited_provisional" or entry.get("source") == "inherited"
        if is_inherited:
            # Inherited entries stay advisory-only and only surface high-confidence traps/multi-fail dead ends
            if not (category == "overfit_trap" or (category == "dead_end" and harmful >= 2)):
                continue
        elif status in ("refuted", "deprecated") or category in ("dead_end", "overfit_trap"):
            if status == "provisional" and (
                (category == "overfit_trap" and harmful < 1)
                or (category != "overfit_trap" and harmful < 2)
            ):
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
                lambda e: e.get("category") in ("confirmed_mechanism", "harness_ops")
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
                and (e.get("category") == "dead_end" or e.get("status") in ("refuted", "deprecated")),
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


_NON_EXEC_TOOLS = frozenset({"note", "ask_expert", "task_info"})
_TX_CALL_RE = re.compile(r"^调用\s+`([^`]+)`：")
_TX_RESULT_RE = re.compile(r"^结果（`([^`]+)`）：")
_TX_STRUCTURED_RE = re.compile(
    r"^(?:# 回合 |### 宿主或上级智能体的消息|### 第 \d+ 步|推理：|回复：|调用 `|结果（`)",
    re.M,
)


def _extract_exec_transcript_text(transcript_text: str) -> str:
    """Extract only actual execution tool calls & results from ``transcript.md``, excluding host prompts,
    agent reasoning/replies, and ``note``/``ask_expert`` calls so unverified prose claims cannot spoof checks."""

    if not transcript_text:
        return ""
    if not _TX_STRUCTURED_RE.search(transcript_text):
        return transcript_text
    kept: list[str] = []
    capturing = False
    fence_marker: str | None = None
    for line in transcript_text.splitlines():
        stripped = line.strip()
        if fence_marker is not None:
            if stripped.startswith(fence_marker):
                fence_marker = None
            elif capturing:
                kept.append(line)
            continue
        if stripped.startswith(("~~~~~", "```")):
            fence_marker = "~~~~~" if stripped.startswith("~~~~~") else "```"
            continue
        if line.startswith(("# ", "## ", "### ", "推理：", "回复：", "（系统提示", "（DSH 注入")):
            capturing = False
            continue
        m_call = _TX_CALL_RE.match(line)
        if m_call:
            capturing = m_call.group(1).strip().lower() not in _NON_EXEC_TOOLS
            continue
        m_res = _TX_RESULT_RE.match(line)
        if m_res:
            capturing = m_res.group(1).strip().lower() not in _NON_EXEC_TOOLS
            continue
        if capturing:
            kept.append(line)
    return "\n".join(kept)


def episode_note_veracity_badge(
    record: Mapping[str, Any],
    note_text: str,
    *,
    template_score: float | None = None,
    transcript_text: str = "",
) -> str:
    """Deterministic objective veracity badge for one inner-loop episode note in ``evidence/lessons.md``."""

    from ..episodes.judge import score_usable

    scored = record.get("scored") or {}
    badges: list[str] = []
    if scored:
        if not score_usable(scored.get("status"), scored.get("rejudged")):
            badges.append("⚠ 裁判异常未确认")
        elif scored.get("start"):
            badges.append("未替换模板 · 仅本地观察")
        elif (hid := finite_float(scored.get("score"))) is not None:
            if template_score is not None:
                diff = hid - template_score
                if diff > 0.005:
                    badges.append(f"替换模板 · 隐藏期 {diff:+.3f} ✅")
                elif diff < -0.005:
                    badges.append(f"替换模板 · 隐藏期 {diff:+.3f} ❌ 反转")
                else:
                    badges.append(f"替换模板 · 隐藏期 {diff:+.3f} ≈持平")
            else:
                badges.append(f"自写评分 · 隐藏期 {hid:+.3f}")

    # Detect unverified multi-window / walk-forward claims (2026-12-01 review: ~20% overstated validation)
    if _MULTI_WINDOW_CLAIM_RE.search(note_text or ""):
        has_host_multi = False
        for bucket_key in ("evaluations", "submissions"):
            for item in record.get(bucket_key) or ():
                if not isinstance(item, Mapping):
                    continue
                sel = item.get("local_selection") or {}
                if isinstance(sel.get("windows"), (list, tuple)) and len(sel["windows"]) >= 2:
                    has_host_multi = True
                    break
                if finite_float(sel.get("pre_delta")) is not None:
                    has_host_multi = True
                    break
            if has_host_multi:
                break
        exec_tx = _extract_exec_transcript_text(transcript_text)
        has_cmd_multi = bool(exec_tx and _VERIFY_CMD_RE.search(exec_tx))
        if not (has_host_multi or has_cmd_multi):
            badges.append("⚠ 声称多窗/前滚验证但未检出对应记录")
    return f"[{' | '.join(badges)}]" if badges else ""


def build_experience_artifacts(
    view: Mapping[str, Any],
    *,
    prior: Sequence[Mapping[str, Any]] = (),
    task_groups: Mapping[str, str] | None = None,
    diversity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One-shot deterministic assembly of all VEEL evidence artifacts and structured Playbook state."""

    records = build_attribution_records(view, task_groups=task_groups, diversity=diversity)
    playbook = build_experience_playbook(
        view,
        prior=prior,
        task_groups=task_groups,
        diversity=diversity,
        attribution_records=records,
    )
    has_rounds = any(int(r.get("generation") or 0) > 0 for r in (view.get("rounds") or ()))
    has_screens = bool(view.get("screens"))
    return {
        "attribution_records": records,
        "playbook": playbook,
        "playbook_dead_ends": playbook_dead_ends(playbook),
        "attribution_md": render_attribution_ledger(records) if records else "",
        "lineage_md": render_lineage_chain(view, records) if (records or has_rounds) else "",
        "trial_journal_md": render_trial_journal(view, records) if has_screens else "",
        "experience_bank_md": (
            render_experience_bank(playbook)
            if (playbook["entries"] or records or has_screens)
            else ""
        ),
    }


__all__ = [
    "ALL_VERDICTS",
    "DIMENSION_LABELS",
    "EVIDENCE_DELTA_TOL",
    "EXPLORATION_DIMENSIONS",
    "MAX_LEDGER_ROWS",
    "MAX_PLAYBOOK_ENTRIES",
    "MECHANISM_LABELS",
    "MECHANISM_TAXONOMY",
    "MECHANISM_TO_DIM",
    "PLAYBOOK_CATEGORIES",
    "PLAYBOOK_OPS",
    "PLAYBOOK_STATUSES",
    "PROPOSAL_FRONTMATTER_TEMPLATE",
    "SCHEMA_PLAYBOOK",
    "VERDICT_CONFIRMED_MICRO_STEP",
    "VERDICT_CONFIRMED_REGRESSION",
    "VERDICT_CONFIRMED_WIN",
    "VERDICT_INCONCLUSIVE_NOISE",
    "VERDICT_INEFFECTIVE_NOOP",
    "VERDICT_LABELS",
    "VERDICT_LOCAL_TO_HIDDEN_ILLUSION",
    "VERDICT_TRADE_OFF_SPECIALIST",
    "HypothesisSpec",
    "analyze_screen_ablations",
    "apply_playbook_deltas",
    "audit_mechanism_coverage",
    "build_attribution_records",
    "build_experience_artifacts",
    "build_experience_playbook",
    "build_lineage_chain",
    "curate_round_deltas",
    "episode_note_veracity_badge",
    "extract_change_profile",
    "extract_diff_symbols",
    "has_meaningful_falsification",
    "hypothesis_warnings",
    "parse_hypothesis",
    "playbook_dead_ends",
    "render_attribution_ledger",
    "render_evolve_experience_summary",
    "render_experience_bank",
    "render_lineage_chain",
    "render_trial_journal",
    "strip_hypothesis_frontmatter",
    "summarize_screen_batch",
    "verify_playbook_delta",
]
