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

import ast
import copy
import math
import re
import textwrap
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..episodes.models import ALL_MODEL_TOOLS
from ..kernel.canonical import finite_float
from .ancestry import resolve_candidate_origin
from .antipatch import (
    CAPABILITY_FORMS,
    ROOT_CAUSE_CLASSES,
    compute_gain_concentration,
    validate_attribution_fields,
)
from .fold import finished_rounds
from .pareto import (
    _ECOGYM_ARTIFACT_CALLS,
    _ECOGYM_CUSTOM_MODEL_CALLS,
    _ECOGYM_MODEL_CALLS,
    _FAMILY_LABELS,
    _FAMILY_TOKENS,
    _LINALG_SOLVERS,
    _MODE_B_RUNTIME_FAMILIES,
    _parse_horizon_key,
    collect_live_ast_modules,
    collect_live_template_py_files,
    extract_model_families,
    filter_families_by_runtime_telemetry,
    resolve_live_ecogym_model_calls,
)
from .playbook import (
    ALL_VERDICTS as _PLAYBOOK_ALL_VERDICTS,
)
from .playbook import (
    DIMENSION_LABELS,
    EVIDENCE_DELTA_TOL,
    EXPLORATION_DIMENSIONS,
    MAX_PLAYBOOK_ENTRIES,
    PARETO_STRUCTURAL_REASONS,
    PLAYBOOK_CATEGORIES,
    PLAYBOOK_OPS,
    PLAYBOOK_STATUSES,
    SCHEMA_PLAYBOOK,
    VERDICT_CONFIRMED_MICRO_STEP,
    VERDICT_CONFIRMED_REGRESSION,
    VERDICT_CONFIRMED_WIN,
    VERDICT_INCONCLUSIVE_NOISE,
    VERDICT_INEFFECTIVE_NOOP,
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    VERDICT_TRADE_OFF_SPECIALIST,
    _clip,
    apply_playbook_deltas,
    audit_mechanism_coverage,
    build_experience_playbook,
    playbook_dead_ends,
    render_evolve_experience_summary,
    render_experience_bank,
    verify_playbook_delta,
)
from .playbook import (
    VERDICT_LABELS as _PLAYBOOK_VERDICT_LABELS,
)
from .playbook import (
    curate_round_deltas as _playbook_curate_round_deltas,
)

VERDICT_HARD_GATE_BLOCKED_GAIN = "HARD_GATE_BLOCKED_GAIN"
ALL_VERDICTS = _PLAYBOOK_ALL_VERDICTS | {VERDICT_HARD_GATE_BLOCKED_GAIN}
VERDICT_LABELS: dict[str, str] = {
    **_PLAYBOOK_VERDICT_LABELS,
    VERDICT_HARD_GATE_BLOCKED_GAIN: "硬门控拦截正向增益 (HARD_GATE_BLOCKED_GAIN)",
}

MAX_LEDGER_ROWS = 24
MAX_JOURNAL_ROWS = 24
MAX_LINEAGE_HOPS = 16

# Retired legacy keyword-regex taxonomy (kept empty for backward-compatible imports).
# Objective experiment attribution uses structured changed files, live model families,
# per-domain/horizon/probe deltas, err_corr, and local-to-hidden consistency instead.
MECHANISM_TAXONOMY: tuple[tuple[str, str, str, re.Pattern[str]], ...] = ()

# Human-readable labels and parent exploration dimensions for objective tags + legacy ledger replay.
MECHANISM_LABELS: dict[str, str] = {
    # Objective structural & tool tags
    **_FAMILY_LABELS,
    "pretrained_model_tool": "开源预训练预测模型工具（TSFM/TabFM）",
    "causal_model_training": "按任务因果现训模型工具",
    "standalone_model_artifact": "独立训练模型制品工具（predict_artifact/load_artifact_tensors）",
    "template_code_edit": "模板预测代码结构改动",
    "code_capability_module": "Mode A 可复用代码规则与功能模块（modules/）",
    "harness_workflow_prose": "内循环说明、技能、经验或钩子流程调整",
    # Objective AST structural mechanism tags covering all 7 MetaShare exploration dimensions
    "ast_exog_features": "外生协变量与已知未来特征管线（AST 结构）",
    "ast_anchor_baseline": "周期/同相位基线锚点结构（AST 结构）",
    "ast_oof_stacking": "样本外 OOF 折交叉融合/堆叠（AST 结构）",
    # Backward-compatible labels for historical ledger replay
    "online_ema_bias": "在线偏差漂移修正",
    "tail_bias_calibration": "因果尾部均值偏差校准",
    "horizon_scalar_reweight": "分时距融合/收缩权重调整",
    "profile_anchor_structure": "同相位季节锚点结构调整",
    "profile_median_swap": "周期锚点稳健分位数替换",
    "exog_corr_rerank": "外生变量相关性排序/筛选",
    "exog_feature_engineering": "外生特征构造与列选择",
    "cross_target_coupling": "跨目标因果耦合特征",
    "short_horizon_dynamics": "短时距动量与差分特征",
    "linear_residual_model": "正则化线性残差基线模型",
    "nonlinear_model_family": "异构非线性模型族",
    "multi_scale_ensemble": "多尺度/多成员集成与因果 OOF 凸融合",
    "regime_state_gating": "相位/工况状态门控",
    "residual_ar_correction": "残差自回归误差反馈校正",
    "numeric_hygiene_guard": "数值卫生与推理提速",
    "cell_zero_gate": "单格弱信号屏蔽门控",
}

MECHANISM_TO_DIM: dict[str, str] = {
    # Objective model family & tool dimensions
    "linear_ridge": "residual_dynamics",
    "gbdt": "nonlinear_model",
    "random_forest": "nonlinear_model",
    "mlp_neural": "nonlinear_model",
    "kernel_svm": "nonlinear_model",
    "knn_local": "nonlinear_model",
    "pls_factor": "cross_target",
    "state_space": "residual_dynamics",
    "spline_gam": "nonlinear_model",
    "quantile_robust": "residual_dynamics",
    "tsfm_foundation": "nonlinear_model",
    "tabfm_foundation": "nonlinear_model",
    "deep_ts": "nonlinear_model",
    "deep_tabular": "nonlinear_model",
    "sciml_neural": "nonlinear_model",
    "standalone_artifact": "nonlinear_model",
    "custom_model": "nonlinear_model",
    "pretrained_model_tool": "nonlinear_model",
    "causal_model_training": "nonlinear_model",
    "standalone_model_artifact": "nonlinear_model",
    "template_code_edit": "residual_dynamics",
    "code_capability_module": "residual_dynamics",
    "harness_workflow_prose": "harness_workflow",
    "ast_exog_features": "input_exog",
    "ast_anchor_baseline": "anchor_baseline",
    "ast_oof_stacking": "oof_stacking",
    # Backward-compatible dimensions for historical ledger replay
    "online_ema_bias": "residual_dynamics",
    "tail_bias_calibration": "residual_dynamics",
    "horizon_scalar_reweight": "anchor_baseline",
    "profile_anchor_structure": "anchor_baseline",
    "profile_median_swap": "anchor_baseline",
    "exog_corr_rerank": "input_exog",
    "exog_feature_engineering": "input_exog",
    "cross_target_coupling": "cross_target",
    "short_horizon_dynamics": "residual_dynamics",
    "linear_residual_model": "residual_dynamics",
    "nonlinear_model_family": "nonlinear_model",
    "multi_scale_ensemble": "oof_stacking",
    "regime_state_gating": "residual_dynamics",
    "residual_ar_correction": "residual_dynamics",
    "numeric_hygiene_guard": "residual_dynamics",
    "cell_zero_gate": "residual_dynamics",
}

PROPOSAL_FRONTMATTER_TEMPLATE = """---
base: {base}
evidence_refs: []
observed_failure: ""
root_cause_class: ""
root_cause: ""
generalizable_capability: ""
capability_form: ""
why_not_patch: ""
transfer_scope: ""
mechanism_tags: []
edit_scope: []
expected_direction: {{overall: "+"}}
expected_groups: {{all: "+"}}
falsification: ""
ablation_variants: []
---
"""

_V37_ATTRIBUTION_KEYS: frozenset[str] = frozenset({
    "observed_failure",
    "root_cause_class",
    "root_cause",
    "generalizable_capability",
    "capability_form",
    "why_not_patch",
    "transfer_scope",
})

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

MODE_B_SCOPED_MECHANISMS: frozenset[str] = frozenset({
    "standalone_model_artifact",
    "causal_model_training",
    "pretrained_model_tool",
    "deep_ts",
    "deep_tabular",
    "sciml_neural",
    "tsfm_foundation",
    "tabfm_foundation",
    "standalone_artifact",
    "custom_model",
})
_MODE_B_BUILTIN_TRAINER_RE = re.compile(
    r"\b(dlinear_revin|itransformer_revin|timexer_revin|patchtst_revin|"
    r"mirnn_masked|nsm_ude_pulse|builtin_ridge_mlp|realmlp|tabm|"
    r"chronos3_cov|chronos3_univar|timesfm25|tabpfn_v2|tabicl_v2|"
    r"custom:[A-Za-z0-9_./-]+)\b",
    re.I,
)
_MODE_B_TOPIC_RE = re.compile(
    r"(?:mode\s*[-_]?b|gpu|standalone[_ ]?model|predict_artifact|train_standalone|"
    r"sandbox_py|model_def\.py|sequence_forecaster|tabular_regressor|"
    r"dlinear_revin|itransformer_revin|timexer_revin|patchtst_revin|"
    r"mirnn_masked|nsm_ude_pulse|realmlp|tabm|tsfm|tabfm|"
    r"深度模型|神经模型|神经网络|模型制品|独立训练|独立模型)",
    re.I,
)
_MODE_B_NEGATIVE_RE = re.compile(
    r"(?:失败|无效|证伪|跳过|放弃|不适用|退化|崩塌|崩溃|停用|禁用|黑名单|"
    r"fail(?:ed|ure)?|falsif(?:y|ied)|skip(?:ped)?|drop(?:ped)?|abandon|"
    r"blacklist|dead[_ -]?end|negative|worse|regress(?:ion|ed)?|unusable|harmful)",
    re.I,
)
_MODE_B_SCOPE_TAG_RE = re.compile(r"\[mode_b_scope:", re.I)
_UNSPECIFIED_SCOPE_TOKENS: frozenset[str] = frozenset({"", "unspecified", "unknown", "none", "n/a", "all", "*"})


@dataclass(frozen=True, slots=True)
class ModeBFailureScope:
    """Explicit scope tuple ``(trainer, feature_schema_version, action_policy_enforced)`` for Mode B outcomes."""

    trainer: str = ""
    feature_schema_version: str = ""
    action_policy_enforced: bool | None = None

    def scope_key(self) -> tuple[str, str, bool | None]:
        return (
            str(self.trainer or "").strip().lower(),
            str(self.feature_schema_version or "").strip().lower(),
            self.action_policy_enforced if isinstance(self.action_policy_enforced, bool) else None,
        )

    def is_specified(self) -> bool:
        t_norm = str(self.trainer or "").strip().lower()
        return t_norm not in _UNSPECIFIED_SCOPE_TOKENS

    def label(self) -> str:
        t_val = str(self.trainer or "").strip() or "unspecified"
        s_val = str(self.feature_schema_version or "").strip() or "unspecified"
        e_val = (
            "true"
            if self.action_policy_enforced is True
            else ("false" if self.action_policy_enforced is False else "unknown")
        )
        return f"trainer={t_val}, feature_schema_version={s_val}, action_policy_enforced={e_val}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "trainer": str(self.trainer or "").strip() or "unspecified",
            "feature_schema_version": str(self.feature_schema_version or "").strip() or "unspecified",
            "action_policy_enforced": (
                self.action_policy_enforced if isinstance(self.action_policy_enforced, bool) else None
            ),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | ModeBFailureScope | None) -> ModeBFailureScope:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            return cls()
        raw_enf = raw.get("action_policy_enforced")
        enf: bool | None = raw_enf if isinstance(raw_enf, bool) else None
        return cls(
            trainer=str(raw.get("trainer") or "").strip(),
            feature_schema_version=str(raw.get("feature_schema_version") or "").strip(),
            action_policy_enforced=enf,
        )


def extract_mode_b_failure_scope(
    item: Mapping[str, Any] | None,
    *,
    fallback_text: str = "",
) -> ModeBFailureScope:
    """Extract canonical ``(trainer, feature_schema_version, action_policy_enforced)`` from an artifact or note."""

    raw = item if isinstance(item, Mapping) else {}
    nested_scope = raw.get("mode_b_scope") if isinstance(raw.get("mode_b_scope"), Mapping) else {}
    metrics = raw.get("metrics") if isinstance(raw.get("metrics"), Mapping) else {}
    fs = raw.get("feature_schema") if isinstance(raw.get("feature_schema"), Mapping) else {}
    cfg = raw.get("config") if isinstance(raw.get("config"), Mapping) else {}

    trainer = ""
    for cand_t in (
        nested_scope.get("trainer"),
        raw.get("trainer"),
        raw.get("trainer_or_script"),
        raw.get("model_id"),
        metrics.get("trainer"),
    ):
        s = str(cand_t or "").strip()
        if s and s.lower() not in _UNSPECIFIED_SCOPE_TOKENS:
            trainer = s
            break
    if not trainer and fallback_text:
        m_tr = _MODE_B_BUILTIN_TRAINER_RE.search(fallback_text)
        if m_tr:
            trainer = m_tr.group(1)

    schema_ver = ""
    for cand_s in (
        nested_scope.get("feature_schema_version"),
        raw.get("feature_schema_version"),
        fs.get("feature_schema_version"),
        metrics.get("feature_schema_version"),
    ):
        s = str(cand_s or "").strip()
        if s and s.lower() not in _UNSPECIFIED_SCOPE_TOKENS:
            schema_ver = s
            break
    if not schema_ver:
        seq_v = fs.get("sequence_feature_version")
        tab_v = fs.get("tabular_feature_version")
        if isinstance(seq_v, int) and not isinstance(seq_v, bool) and seq_v > 0:
            schema_ver = f"seq_v{seq_v}"
        elif isinstance(tab_v, int) and not isinstance(tab_v, bool) and tab_v > 0:
            schema_ver = f"tab_v{tab_v}"
        else:
            cv = str(raw.get("contract_version") or metrics.get("contract_version") or "").strip()
            track_val = str(raw.get("inference_track") or metrics.get("inference_track") or "").strip().lower()
            if cv:
                schema_ver = cv
            elif track_val == "sandbox_py":
                schema_ver = "sandbox_py_v2"

    enf: bool | None = None
    for container in (nested_scope, raw, metrics, fs, cfg):
        v = container.get("action_policy_enforced")
        if isinstance(v, bool):
            enf = v
            break

    return ModeBFailureScope(
        trainer=trainer,
        feature_schema_version=schema_ver,
        action_policy_enforced=enf,
    )


def is_mode_b_negative_note(text: str, *, kind: str = "") -> bool:
    """True when a note records a negative outcome or falsification claim involving Mode B modeling."""

    txt = str(text or "").strip()
    if not txt or not _MODE_B_TOPIC_RE.search(txt):
        return False
    if str(kind or "").strip().lower() == "dead_end":
        return True
    return bool(_MODE_B_NEGATIVE_RE.search(txt))


def scope_mode_b_note(
    text: str,
    *,
    kind: str = "dead_end",
    trainer: str = "",
    feature_schema_version: str = "",
    action_policy_enforced: bool | None = None,
    model_artifacts: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Attach an explicit ``(trainer, feature_schema_version, action_policy_enforced)`` scope to Mode B notes.

    Prevents a single misconfigured built-in call or pre-V30 schema failure from becoming an unscoped
    blanket blacklist against Mode B GPU modeling across future generations.
    """

    clean_text = str(text or "").strip()
    has_explicit_scope = bool(
        str(trainer or "").strip()
        or str(feature_schema_version or "").strip()
        or isinstance(action_policy_enforced, bool)
    )
    if not has_explicit_scope and not is_mode_b_negative_note(clean_text, kind=kind):
        return {"scoped": False, "text": clean_text, "mode_b_scope": None}

    inferred = extract_mode_b_failure_scope({}, fallback_text=clean_text)
    matched_art: Mapping[str, Any] | None = None
    low_txt = clean_text.lower()
    for art in reversed(list(model_artifacts or ())):
        if not isinstance(art, Mapping):
            continue
        a_tr = str(art.get("trainer") or "").strip().lower()
        a_name = str(art.get("name") or "").strip().lower()
        a_dig = str(art.get("artifact_digest") or art.get("digest") or "").strip().lower()[:12]
        if (
            (trainer and a_tr == str(trainer).strip().lower())
            or (inferred.trainer and a_tr == inferred.trainer.lower())
            or (a_name and len(a_name) >= 4 and a_name in low_txt)
            or (a_dig and len(a_dig) >= 8 and a_dig in low_txt)
        ):
            matched_art = art
            break
    art_scope = extract_mode_b_failure_scope(matched_art) if matched_art is not None else ModeBFailureScope()

    eff_trainer = str(trainer or "").strip() or art_scope.trainer or inferred.trainer or "unspecified"
    eff_schema = (
        str(feature_schema_version or "").strip()
        or art_scope.feature_schema_version
        or inferred.feature_schema_version
        or "unspecified"
    )
    eff_enf: bool | None = (
        action_policy_enforced
        if isinstance(action_policy_enforced, bool)
        else (
            art_scope.action_policy_enforced
            if isinstance(art_scope.action_policy_enforced, bool)
            else inferred.action_policy_enforced
        )
    )
    scope = ModeBFailureScope(
        trainer=eff_trainer,
        feature_schema_version=eff_schema,
        action_policy_enforced=eff_enf,
    )
    if _MODE_B_SCOPE_TAG_RE.search(clean_text):
        scoped_text = clean_text
    else:
        tag = (
            f"[mode_b_scope: {scope.label()} | "
            "仅限该具体配置，不证伪其他 Mode B 训练器/轨道或升级后契约]"
        )
        scoped_text = f"{clean_text} {tag}".strip()
    return {
        "scoped": True,
        "text": scoped_text,
        "mode_b_scope": scope.to_dict(),
    }


def mode_b_falsification_applies(
    recorded_scope: Mapping[str, Any] | ModeBFailureScope | None,
    target_scope: Mapping[str, Any] | ModeBFailureScope | None,
) -> bool:
    """Return True ONLY when a Mode B falsification scope matches the target's exact configuration.

    Guarantees:
    - Unscoped blanket notes (``trainer`` missing/unspecified) NEVER block any Mode B configuration.
    - Unenforced/misconfigured failures (``action_policy_enforced`` is False/None) NEVER block enforced runs.
    - Different trainers or upgraded ``feature_schema_version`` (e.g. pre-V30 -> V30) NEVER cross-block.
    """

    rec = ModeBFailureScope.from_mapping(recorded_scope)
    tgt = ModeBFailureScope.from_mapping(target_scope)
    rec_t, rec_s, rec_e = rec.scope_key()
    tgt_t, tgt_s, tgt_e = tgt.scope_key()

    if rec_t in _UNSPECIFIED_SCOPE_TOKENS or tgt_t in _UNSPECIFIED_SCOPE_TOKENS:
        return False
    if rec_t != tgt_t:
        return False
    if tgt_e is True and rec_e is not True:
        return False
    if rec_e is not None and tgt_e is not None and rec_e != tgt_e:
        return False
    if rec_s in _UNSPECIFIED_SCOPE_TOKENS and tgt_s not in _UNSPECIFIED_SCOPE_TOKENS:
        return False
    return not (rec_s not in _UNSPECIFIED_SCOPE_TOKENS and tgt_s not in _UNSPECIFIED_SCOPE_TOKENS and rec_s != tgt_s)


def _extract_candidate_mode_b_scopes(
    changes: Sequence[Mapping[str, Any]],
    *,
    mechanism_tags: Sequence[str],
    model_artifacts: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Collect deduplicated ``ModeBFailureScope`` dicts for Mode B artifacts referenced by a candidate."""

    if not (set(mechanism_tags or ()) & MODE_B_SCOPED_MECHANISMS):
        return []
    blob = "\n".join(
        str(ch.get("patch") or "")
        for ch in (changes or ())
        if isinstance(ch, Mapping) and str(ch.get("path") or "").startswith("template/")
    ).lower()
    scopes: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, bool | None]] = set()
    for art in model_artifacts or ():
        if not isinstance(art, Mapping):
            continue
        dig = str(art.get("artifact_digest") or art.get("digest") or "").strip().lower()
        name = str(art.get("name") or "").strip().lower()
        trainer = str(art.get("trainer") or "").strip().lower()
        matched = bool(
            (dig and len(dig) >= 12 and dig[:12] in blob)
            or (name and len(name) >= 4 and name in blob)
            or (trainer and len(trainer) >= 4 and trainer in blob)
        )
        if not matched:
            continue
        sc = extract_mode_b_failure_scope(art)
        sk = sc.scope_key()
        if sk not in seen_keys:
            seen_keys.add(sk)
            scopes.append(sc.to_dict())
    if not scopes and blob:
        inferred = extract_mode_b_failure_scope({}, fallback_text=blob)
        if inferred.is_specified():
            scopes.append(inferred.to_dict())
    return scopes


def _signed(value: Any, digits: int = 4) -> str:
    fv = finite_float(value)
    return f"{fv:+.{digits}f}" if fv is not None else "–"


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
    """Parse an inline YAML list, splitting on commas only outside quotes and nested brackets/parens/braces."""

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
    escaped = False
    depth_paren = 0
    depth_bracket = 0
    depth_brace = 0
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_quote is not None:
            buf.append(ch)
            escaped = True
            continue
        if ch in ("'", '"'):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            buf.append(ch)
        elif in_quote is None and ch in ("(", "（"):
            depth_paren += 1
            buf.append(ch)
        elif in_quote is None and ch in (")", "）"):
            depth_paren = max(0, depth_paren - 1)
            buf.append(ch)
        elif in_quote is None and ch == "[":
            depth_bracket += 1
            buf.append(ch)
        elif in_quote is None and ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
            buf.append(ch)
        elif in_quote is None and ch == "{":
            depth_brace += 1
            buf.append(ch)
        elif in_quote is None and ch == "}":
            depth_brace = max(0, depth_brace - 1)
            buf.append(ch)
        elif (
            ch in (",", "，")
            and in_quote is None
            and depth_paren == 0
            and depth_bracket == 0
            and depth_brace == 0
        ):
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


def _split_top_level_items(raw: str) -> list[str]:
    """Split comma-separated YAML inline items outside quotes and nested brackets/parens/braces."""

    parts: list[str] = []
    buf: list[str] = []
    in_quote: str | None = None
    escaped = False
    depth_paren = 0
    depth_bracket = 0
    depth_brace = 0
    for ch in raw:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_quote is not None:
            buf.append(ch)
            escaped = True
            continue
        if ch in ("'", '"'):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            buf.append(ch)
        elif in_quote is None and ch in ("(", "（"):
            depth_paren += 1
            buf.append(ch)
        elif in_quote is None and ch in (")", "）"):
            depth_paren = max(0, depth_paren - 1)
            buf.append(ch)
        elif in_quote is None and ch == "[":
            depth_bracket += 1
            buf.append(ch)
        elif in_quote is None and ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
            buf.append(ch)
        elif in_quote is None and ch == "{":
            depth_brace += 1
            buf.append(ch)
        elif in_quote is None and ch == "}":
            depth_brace = max(0, depth_brace - 1)
            buf.append(ch)
        elif (
            ch in (",", "，")
            and in_quote is None
            and depth_paren == 0
            and depth_bracket == 0
            and depth_brace == 0
        ):
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _split_yaml_kv(text: str) -> tuple[str, str] | None:
    """Split a YAML ``key: value`` entry on the first ``:`` outside quotes followed by whitespace/EOL."""

    in_quote: str | None = None
    escaped = False
    fallback_idx: int | None = None
    n = len(text)
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote is not None:
            escaped = True
            continue
        if ch in ("'", '"'):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
        elif ch == ":" and in_quote is None:
            if idx + 1 == n or text[idx + 1].isspace():
                return text[:idx], text[idx + 1 :]
            if fallback_idx is None:
                fallback_idx = idx
    if fallback_idx is not None:
        return text[:fallback_idx], text[fallback_idx + 1 :]
    return None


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
    for pair in _split_top_level_items(inner):
        split = _split_yaml_kv(pair)
        if split is None:
            continue
        k, v = split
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
    """Structured pre-test hypothesis & V37 root-cause attribution extracted from proposal frontmatter."""

    has_frontmatter: bool = False
    base: str = ""
    evidence_refs: tuple[str, ...] = ()
    mechanism_tags: tuple[str, ...] = ()
    edit_scope: tuple[str, ...] = ()
    expected_direction: dict[str, str] = field(default_factory=dict)
    expected_groups: dict[str, str] = field(default_factory=dict)
    falsification: str = ""
    ablation_variants: tuple[str, ...] = ()
    observed_failure: str = ""
    root_cause_class: str = ""
    root_cause: str = ""
    generalizable_capability: str = ""
    capability_form: str = ""
    why_not_patch: str = ""
    transfer_scope: str = ""
    has_attribution_fields: bool = False
    parse_warnings: tuple[str, ...] = ()

    def to_mapping(self) -> dict[str, Any]:
        """Canonical lossless serialization of all ``HypothesisSpec`` fields (including V37 attribution)."""

        out: dict[str, Any] = {
            "has_frontmatter": self.has_frontmatter,
            "base": self.base,
            "evidence_refs": list(self.evidence_refs),
            "mechanism_tags": list(self.mechanism_tags),
            "edit_scope": list(self.edit_scope),
            "expected_direction": dict(self.expected_direction),
            "expected_groups": dict(self.expected_groups),
            "falsification": self.falsification,
            "ablation_variants": list(self.ablation_variants),
            "observed_failure": self.observed_failure,
            "root_cause_class": self.root_cause_class,
            "root_cause": self.root_cause,
            "generalizable_capability": self.generalizable_capability,
            "capability_form": self.capability_form,
            "why_not_patch": self.why_not_patch,
            "transfer_scope": self.transfer_scope,
            "has_attribution_fields": self.has_attribution_fields,
        }
        if self.parse_warnings:
            out["parse_warnings"] = list(self.parse_warnings)
        return out

    def to_dict(self) -> dict[str, Any]:
        return self.to_mapping()

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | HypothesisSpec | None) -> HypothesisSpec:
        """Canonical deserialization preserving all fields (including all 7 V37 attribution fields)."""

        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            return cls()

        def _seq(val: Any) -> tuple[str, ...]:
            if isinstance(val, str):
                s = val.strip()
                return (s,) if s else ()
            if isinstance(val, Iterable):
                return tuple(str(x) for x in val if str(x))
            return ()

        def _mapping(val: Any) -> dict[str, str]:
            if isinstance(val, Mapping):
                return {str(k): str(v) for k, v in val.items() if str(k)}
            return {}

        observed_failure = str(data.get("observed_failure") or "")
        root_cause_class = str(data.get("root_cause_class") or "")
        root_cause = str(data.get("root_cause") or "")
        generalizable_capability = str(data.get("generalizable_capability") or "")
        capability_form = str(data.get("capability_form") or "")
        why_not_patch = str(data.get("why_not_patch") or "")
        transfer_scope = str(data.get("transfer_scope") or "")
        has_attr = bool(data.get("has_attribution_fields")) or any(
            bool(val.strip())
            for val in (
                observed_failure,
                root_cause_class,
                root_cause,
                generalizable_capability,
                capability_form,
                why_not_patch,
                transfer_scope,
            )
        )
        return cls(
            has_frontmatter=bool(data.get("has_frontmatter")),
            base=str(data.get("base") or ""),
            evidence_refs=_seq(data.get("evidence_refs")),
            mechanism_tags=_seq(data.get("mechanism_tags")),
            edit_scope=_seq(data.get("edit_scope")),
            expected_direction=_mapping(data.get("expected_direction")),
            expected_groups=_mapping(data.get("expected_groups")),
            falsification=str(data.get("falsification") or ""),
            ablation_variants=_seq(data.get("ablation_variants")),
            observed_failure=observed_failure,
            root_cause_class=root_cause_class,
            root_cause=root_cause,
            generalizable_capability=generalizable_capability,
            capability_form=capability_form,
            why_not_patch=why_not_patch,
            transfer_scope=transfer_scope,
            has_attribution_fields=has_attr,
            parse_warnings=_seq(data.get("parse_warnings")),
        )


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
            split = _split_yaml_kv(cleaned)
            if split is not None:
                sk, sv = split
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

    raw_evidence = raw_fields.get("evidence_refs")
    if not raw_evidence:
        raw_evidence = raw_fields.get("evidence")
    has_attr_keys = any(k in raw_fields for k in _V37_ATTRIBUTION_KEYS)
    return HypothesisSpec(
        has_frontmatter=True,
        base=str(raw_fields.get("base") or "").strip()[:64],
        evidence_refs=tuple(item[:120] for item in _as_str_list(raw_evidence)[:8]),
        mechanism_tags=_as_list(raw_fields.get("mechanism_tags")),
        edit_scope=_as_list(raw_fields.get("edit_scope")),
        expected_direction=_as_dir_map(raw_fields.get("expected_direction")),
        expected_groups=_as_dir_map(raw_fields.get("expected_groups")),
        falsification=str(raw_fields.get("falsification") or "").strip()[:400],
        ablation_variants=_as_str_list(raw_fields.get("ablation_variants")),
        observed_failure=str(raw_fields.get("observed_failure") or "").strip()[:400],
        root_cause_class=_norm_tag(str(raw_fields.get("root_cause_class") or ""))[:64],
        root_cause=str(raw_fields.get("root_cause") or "").strip()[:400],
        generalizable_capability=str(raw_fields.get("generalizable_capability") or "").strip()[:400],
        capability_form=_norm_tag(str(raw_fields.get("capability_form") or ""))[:64],
        why_not_patch=str(raw_fields.get("why_not_patch") or "").strip()[:400],
        transfer_scope=str(raw_fields.get("transfer_scope") or "").strip()[:300],
        has_attribution_fields=has_attr_keys,
        parse_warnings=tuple(parse_warns),
    )


def attribution_warnings(
    proposal_text: str | None,
    *,
    is_placeholder: bool = False,
) -> list[str]:
    """Non-blocking V37 root-cause attribution advisories extracted from proposal frontmatter."""

    if is_placeholder or not (proposal_text or "").strip():
        return []
    spec = parse_hypothesis(proposal_text)
    if not spec.has_frontmatter:
        return []
    return validate_attribution_fields(spec)


def hypothesis_warnings(
    proposal_text: str | None,
    *,
    is_placeholder: bool = False,
    template_mechanisms: Sequence[str] = (),
    require_attribution: bool = False,
) -> list[str]:
    """Non-blocking warnings encouraging structured hypothesis specs, root-cause attribution, and ablations."""

    if is_placeholder or not (proposal_text or "").strip():
        return []
    spec = parse_hypothesis(proposal_text)
    warns: list[str] = list(spec.parse_warnings)
    if not spec.has_frontmatter:
        warns.append(
            "提案顶部缺少结构化假设头（YAML Frontmatter：evidence_refs / mechanism_tags / "
            "expected_direction / falsification）："
            "补充这组元数据后，宿主将在隐藏期评测结束时自动完成「修改依据 ↔ 事前预期 ↔ 本地 ↔ 隐藏期」确认对账。"
        )
        return warns
    missing = []
    if not spec.evidence_refs:
        missing.append("evidence_refs")
    if not spec.mechanism_tags:
        missing.append("mechanism_tags")
    if not spec.expected_direction:
        missing.append("expected_direction")
    if not spec.falsification:
        missing.append("falsification")
    if missing:
        warns.append(
            f"提案假设头未填写 {'、'.join(missing)}：请注明本次修改依据、核心机制标签、预期改善维度与可证伪条件，"
            "便于后续代准确归因。"
        )
    if spec.has_attribution_fields or require_attribution:
        warns.extend(validate_attribution_fields(spec))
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
        if path == "template/model_tools.json":
            _add_scope("template_model_tools")
        elif path.startswith("template/ecotk/"):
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
        elif path.startswith("modules/"):
            _add_scope("code_module")
        else:
            _add_scope(path.split("/", 1)[0])

        patch = str(ch.get("patch") or "")
        if path == "template/model_tools.json" and patch:
            for line in patch.splitlines():
                if line.startswith("+++") or not line.startswith("+"):
                    continue
                for m_tok in re.finditer(r'"(?:model_id|trainer|alias)"\s*:\s*"([A-Za-z0-9_.-]{2,48})"', line):
                    _add_sym(m_tok.group(1))
            continue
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


_PRETRAINED_TOOL_IDS = frozenset({
    "chronos2_univar", "chronos2_cov", "chronos3_univar", "chronos3_cov",
    "timesfm25", "tirex2", "tabicl_v2", "tabpfn_v2", "tabpfn_25",
})
_TRAINER_TOOL_IDS = frozenset({
    "lightgbm", "xgboost", "catboost", "tabm", "realmlp",
    "patchtst_revin", "dlinear_revin", "itransformer_revin", "timexer_revin",
    "mirnn_masked", "nsm_ude_pulse", "chronos_lora", "builtin_ridge_mlp",
})
_MODE_B_MECH_TAGS = frozenset({
    "pretrained_model_tool",
    "causal_model_training",
    "standalone_model_artifact",
})
_DOCSTRING_OPEN_RE = re.compile(r'^[rRuUfFbB]{0,2}("""|\'\'\')')
_IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_LINALG_SOLVER_RE = re.compile(r"\blinalg\.(?:" + "|".join(sorted(_LINALG_SOLVERS)) + r")\b")
_EM_CALL_RE = re.compile(
    r"\b(forecast_tsfm_batch|forecast_tsfm|fit_tabular|fit_sequence|predict_sequence|"
    r"fit_custom_model|predict_custom_model|predict_artifact|load_artifact_tensors)\s*\(([^)]{0,240})"
)
_QUOTED_STR_RE = re.compile(r"""(['"])([^'"\n]+)\1""")


def _normalize_diff_trees(parsed_py_sources: Sequence[tuple[str, ast.Module]]) -> list[ast.Module]:
    """Keep top-level private helper defs reachable in partial diff hunks while preserving dead-branch pruning."""

    norm_trees: list[ast.Module] = []
    for _src, t in parsed_py_sources:
        has_cls = any(isinstance(n, ast.ClassDef) for n in t.body)
        if has_cls:
            norm_trees.append(t)
        else:
            refs = [
                ast.Expr(value=ast.Name(id=n.name, ctx=ast.Load()))
                for n in t.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("_")
            ]
            norm_trees.append(ast.Module(body=[*t.body, *refs], type_ignores=[]) if refs else t)
    return norm_trees


_EXP_UNKNOWN_CONST = object()
_EXP_DICT_MUTATORS: frozenset[str] = frozenset({
    "clear", "pop", "popitem", "setdefault", "update",
})


def _exp_eval_const(node: ast.AST | None, env: Mapping[str, Any]) -> Any:
    if node is None:
        return _EXP_UNKNOWN_CONST
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (bool, int, float, str, type(None))):
            return node.value
        return _EXP_UNKNOWN_CONST
    if isinstance(node, ast.Name):
        return env.get(node.id, _EXP_UNKNOWN_CONST)
    if isinstance(node, ast.UnaryOp):
        val = _exp_eval_const(node.operand, env)
        if val is _EXP_UNKNOWN_CONST:
            return _EXP_UNKNOWN_CONST
        if isinstance(node.op, ast.Not):
            return not bool(val)
        if isinstance(node.op, ast.USub) and isinstance(val, (int, float)) and not isinstance(val, bool):
            return -val
        if isinstance(node.op, ast.UAdd) and isinstance(val, (int, float)) and not isinstance(val, bool):
            return +val
        return _EXP_UNKNOWN_CONST
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k_n, v_n in zip(node.keys, node.values, strict=False):
            if k_n is None:
                return _EXP_UNKNOWN_CONST
            kv = _exp_eval_const(k_n, env)
            vv = _exp_eval_const(v_n, env)
            if kv is _EXP_UNKNOWN_CONST:
                return _EXP_UNKNOWN_CONST
            try:
                hash(kv)
            except TypeError:
                return _EXP_UNKNOWN_CONST
            out[kv] = vv
        return out
    if isinstance(node, ast.Subscript):
        base = _exp_eval_const(node.value, env)
        key = _exp_eval_const(node.slice, env)
        if isinstance(base, dict) and key is not _EXP_UNKNOWN_CONST and key in base:
            return base[key]
        return _EXP_UNKNOWN_CONST
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and node.args
    ):
        base = _exp_eval_const(node.func.value, env)
        key = _exp_eval_const(node.args[0], env)
        if isinstance(base, dict) and key is not _EXP_UNKNOWN_CONST:
            if key in base:
                return base[key]
            if len(node.args) >= 2:
                return _exp_eval_const(node.args[1], env)
            return None
        return _EXP_UNKNOWN_CONST
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            unknown = False
            last_val: Any = True
            for v in node.values:
                tv = _exp_eval_truthiness(v, env)
                if tv is False:
                    return False
                if tv is None:
                    unknown = True
                else:
                    last_val = True
            return _EXP_UNKNOWN_CONST if unknown else last_val
        if isinstance(node.op, ast.Or):
            unknown = False
            for v in node.values:
                tv = _exp_eval_truthiness(v, env)
                if tv is True:
                    return True
                if tv is None:
                    unknown = True
            return _EXP_UNKNOWN_CONST if unknown else False
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        lv = _exp_eval_const(node.left, env)
        rv = _exp_eval_const(node.comparators[0], env)
        if lv is _EXP_UNKNOWN_CONST or rv is _EXP_UNKNOWN_CONST:
            return _EXP_UNKNOWN_CONST
        op = node.ops[0]
        try:
            if isinstance(op, ast.Eq):
                return bool(lv == rv)
            if isinstance(op, ast.NotEq):
                return bool(lv != rv)
            if isinstance(op, ast.Is):
                return bool(lv is rv)
            if isinstance(op, ast.IsNot):
                return bool(lv is not rv)
            if isinstance(op, ast.Lt):
                return bool(lv < rv)
            if isinstance(op, ast.LtE):
                return bool(lv <= rv)
            if isinstance(op, ast.Gt):
                return bool(lv > rv)
            if isinstance(op, ast.GtE):
                return bool(lv >= rv)
        except TypeError:
            return _EXP_UNKNOWN_CONST
    return _EXP_UNKNOWN_CONST


def _exp_eval_truthiness(node: ast.AST | None, env: Mapping[str, Any]) -> bool | None:
    if node is None:
        return None
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            unknown = False
            for v in node.values:
                tv = _exp_eval_truthiness(v, env)
                if tv is False:
                    return False
                if tv is None:
                    unknown = True
            return None if unknown else True
        if isinstance(node.op, ast.Or):
            unknown = False
            for v in node.values:
                tv = _exp_eval_truthiness(v, env)
                if tv is True:
                    return True
                if tv is None:
                    unknown = True
            return None if unknown else False
    val = _exp_eval_const(node, env)
    if val is _EXP_UNKNOWN_CONST:
        return None
    return bool(val)


def _extract_shared_module_constants(trees: Sequence[ast.Module]) -> dict[str, Any]:
    """Resolve unambiguous, unmutated module-level boolean/scalar/dict constants across ``trees``."""

    assign_counts: dict[str, int] = {}
    mutated: set[str] = set()
    mutated_keys: dict[str, set[Any]] = {}

    def _mark(tgt: ast.AST) -> None:
        if isinstance(tgt, ast.Name):
            mutated.add(tgt.id)
        elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
            kv = _exp_eval_const(tgt.slice, {})
            if kv is _EXP_UNKNOWN_CONST:
                mutated.add(tgt.value.id)
            else:
                try:
                    hash(kv)
                    mutated_keys.setdefault(tgt.value.id, set()).add(kv)
                except TypeError:
                    mutated.add(tgt.value.id)
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            for e in tgt.elts:
                _mark(e)

    for tree in trees:
        top_set = set(tree.body)
        for st in tree.body:
            if isinstance(st, ast.Assign):
                for t in st.targets:
                    if isinstance(t, ast.Name):
                        assign_counts[t.id] = assign_counts.get(t.id, 0) + 1
                    else:
                        _mark(t)
            elif isinstance(st, ast.AnnAssign):
                if isinstance(st.target, ast.Name):
                    assign_counts[st.target.id] = assign_counts.get(st.target.id, 0) + 1
                else:
                    _mark(st.target)
            elif isinstance(st, ast.AugAssign):
                _mark(st.target)
            elif isinstance(st, ast.Delete):
                for t in st.targets:
                    _mark(t)

        for node in ast.walk(tree):
            if isinstance(node, ast.Global):
                mutated.update(node.names)
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                _mark(node)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in _EXP_DICT_MUTATORS
                and isinstance(node.func.value, ast.Name)
            ):
                mutated.add(node.func.value.id)

        def _scan_nested(stmts: Sequence[ast.stmt], _top: set[ast.stmt] = top_set) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if st not in _top:
                    if isinstance(st, ast.Assign):
                        for t in st.targets:
                            _mark(t)
                    elif isinstance(st, (ast.AnnAssign, ast.AugAssign)):
                        _mark(st.target)
                    elif isinstance(st, ast.Delete):
                        for t in st.targets:
                            _mark(t)
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(st, attr, None)
                    if isinstance(sub, list):
                        _scan_nested(sub, _top)
                for handler in getattr(st, "handlers", ()) or ():
                    if isinstance(handler, ast.ExceptHandler):
                        _scan_nested(handler.body, _top)

        _scan_nested(tree.body)

    for nm, cnt in assign_counts.items():
        if cnt > 1:
            mutated.add(nm)

    env: dict[str, Any] = {}
    for tree in trees:
        for st in tree.body:
            target: ast.AST | None = None
            value: ast.AST | None = None
            if isinstance(st, ast.Assign) and len(st.targets) == 1:
                target, value = st.targets[0], st.value
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                target, value = st.target, st.value
            if isinstance(target, ast.Name) and target.id not in mutated:
                val = _exp_eval_const(value, env)
                if val is not _EXP_UNKNOWN_CONST:
                    if isinstance(val, dict) and target.id in mutated_keys:
                        val = {k: (_EXP_UNKNOWN_CONST if k in mutated_keys[target.id] else v) for k, v in val.items()}
                    env[target.id] = val
    return env


def _fn_shadowed_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    bound: set[str] = {
        a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
    }
    if fn.args.vararg is not None:
        bound.add(fn.args.vararg.arg)
    if fn.args.kwarg is not None:
        bound.add(fn.args.kwarg.arg)
    globals_decl: set[str] = set()

    def _collect_tgt(t: ast.AST) -> None:
        if isinstance(t, ast.Name):
            bound.add(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                _collect_tgt(e)
        elif isinstance(t, ast.Starred):
            _collect_tgt(t.value)

    def _walk(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, ast.Global):
            globals_decl.update(node.names)
            return
        if isinstance(node, ast.Assign):
            for t in node.targets:
                _collect_tgt(t)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For, ast.AsyncFor)):
            _collect_tgt(node.target)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for it in node.items:
                if it.optional_vars is not None:
                    _collect_tgt(it.optional_vars)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.NamedExpr):
            _collect_tgt(node.target)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for al in node.names:
                if al.name != "*":
                    bound.add((al.asname or al.name).split(".")[0])
        for ch in ast.iter_child_nodes(node):
            _walk(ch)

    for st in fn.body:
        _walk(st)
    bound -= globals_decl
    return bound


def _prune_dead_const_branches(trees: Sequence[ast.Module]) -> list[ast.Module]:
    """Prune dead ``if CONST:`` / ``if False:`` / ``if X and CONST:`` branches (any operand order)."""

    if not trees:
        return []
    shared_env = _extract_shared_module_constants(trees)

    class _DeadBranchPruner(ast.NodeTransformer):
        def __init__(self, env: Mapping[str, Any]) -> None:
            self.env = env

        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            shadowed = _fn_shadowed_names(node)
            if not shadowed:
                return self.generic_visit(node)
            sub_env = {k: v for k, v in self.env.items() if k not in shadowed}
            sub = _DeadBranchPruner(sub_env)
            node.decorator_list = [sub.visit(d) for d in node.decorator_list]
            node.body = _visit_stmt_list(node.body, sub)
            return node

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
            shadowed = _fn_shadowed_names(node)
            if not shadowed:
                return self.generic_visit(node)
            sub_env = {k: v for k, v in self.env.items() if k not in shadowed}
            sub = _DeadBranchPruner(sub_env)
            node.decorator_list = [sub.visit(d) for d in node.decorator_list]
            node.body = _visit_stmt_list(node.body, sub)
            return node

        def visit_If(self, node: ast.If) -> Any:
            tv = _exp_eval_truthiness(node.test, self.env)
            if tv is False:
                return _visit_stmt_list(node.orelse, self)
            if tv is True:
                return _visit_stmt_list(node.body, self)
            return self.generic_visit(node)

        def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
            tv = _exp_eval_truthiness(node.test, self.env)
            if tv is False:
                return self.visit(node.orelse)
            if tv is True:
                return self.visit(node.body)
            return self.generic_visit(node)

        def visit_While(self, node: ast.While) -> Any:
            tv = _exp_eval_truthiness(node.test, self.env)
            if tv is False:
                return _visit_stmt_list(node.orelse, self)
            return self.generic_visit(node)

        def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
            tv = _exp_eval_truthiness(node, self.env)
            if tv is False and isinstance(node.op, ast.And):
                return ast.copy_location(ast.Constant(value=False), node)
            if tv is True and isinstance(node.op, ast.Or):
                return ast.copy_location(ast.Constant(value=True), node)
            return self.generic_visit(node)

    def _visit_stmt_list(stmts: list[ast.stmt], pruner: _DeadBranchPruner) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for st in stmts:
            res = pruner.visit(st)
            if isinstance(res, list):
                out.extend(res)
            elif isinstance(res, ast.stmt):
                out.append(res)
        return out

    pruned: list[ast.Module] = []
    pruner = _DeadBranchPruner(shared_env)
    for tree in trees:
        copied = copy.deepcopy(tree)
        copied.body = _visit_stmt_list(copied.body, pruner)
        pruned.append(copied)
    return pruned


def _is_bare_import_only_module(tree: ast.Module) -> bool:
    """True when a parsed diff snippet contains only imports (plus optional non-bool scalar constants).

    Returns ``False`` for full modules with functions/classes, ``try/except ImportError`` optional-import
    blocks, or modules with boolean feature flags (e.g. ``NONLINEAR = False``).
    """

    has_import = False
    for st in tree.body:
        if (
            isinstance(st, ast.Expr)
            and isinstance(st.value, ast.Constant)
            and isinstance(st.value.value, str)
        ):
            continue
        if isinstance(st, (ast.Import, ast.ImportFrom)):
            has_import = True
            continue
        if isinstance(st, ast.Assign):
            val = st.value
            if (
                isinstance(val, ast.Constant)
                and not isinstance(val.value, bool)
                and isinstance(val.value, (int, float, str, bytes))
            ):
                continue
        if isinstance(st, ast.AnnAssign) and st.value is not None:
            val = st.value
            if (
                isinstance(val, ast.Constant)
                and not isinstance(val.value, bool)
                and isinstance(val.value, (int, float, str, bytes))
            ):
                continue
        return False
    return has_import


def _try_parse_py_lines(lines: Sequence[str], filename: str) -> tuple[str, ast.Module] | None:
    """Parse Python lines directly or after ``textwrap.dedent`` for indented diff hunks."""

    raw_src = "\n".join(lines)
    if not raw_src.strip():
        return None
    for candidate in (raw_src, textwrap.dedent(raw_src)):
        try:
            return candidate, ast.parse(candidate, filename=filename)
        except SyntaxError:
            continue
    return None


def _completed_rounds(view: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return completed rounds via ``fold.finished_rounds`` (tolerating synthetic fixtures omitting ``finished``)."""

    raw = [r for r in (view.get("rounds") or ()) if isinstance(r, Mapping)]
    if not raw:
        return []
    normalized = [{**r, "finished": bool(r.get("finished", True))} for r in raw]
    return finished_rounds({"rounds": normalized}, include_gen0=True)


_AST_STRUCTURAL_TOKEN_MAP: tuple[tuple[str, frozenset[str]], ...] = (
    (
        "ast_exog_features",
        frozenset({
            "known_future_columns",
            "future_pairings",
            "exog_columns",
            "exog_cols",
            "exog_features",
            "exogenous_cols",
            "exogenous_features",
            "future_exog",
            "select_exog",
            "rank_exog",
        }),
    ),
    (
        "ast_anchor_baseline",
        frozenset({
            "season_steps",
            "seasonal_anchor",
            "seasonal_profile",
            "phase_anchor",
            "phase_profile",
            "periodic_anchor",
            "cycle_anchor",
            "baseline_anchor",
            "anchor_profile",
            "phase_baseline",
        }),
    ),
    (
        "ast_oof_stacking",
        frozenset({
            "nnls",
            "StackingRegressor",
            "VotingRegressor",
            "TimeSeriesSplit",
            "oof_preds",
            "oof_predictions",
            "oof_stack",
            "oof_weights",
            "stacking_weights",
            "convex_blend",
            "blend_weights",
        }),
    ),
    (
        "cross_target_coupling",
        frozenset({
            "MultiOutputRegressor",
            "RegressorChain",
            "cross_target",
            "cross_target_lags",
            "cross_target_features",
            "other_targets",
            "coupled_targets",
        }),
    ),
)


def _extract_ast_structural_tags(
    parsed_py_sources: Sequence[tuple[str, ast.Module]],
    *,
    unparsed_blob: str = "",
    from_diff: bool = False,
) -> set[str]:
    """Extract objective AST structural mechanism tags covering input_exog, anchor_baseline, oof_stacking,
    and cross_target (zero prose keyword regexes; live AST branches only)."""

    tokens: set[str] = set()
    if parsed_py_sources:
        trees = _normalize_diff_trees(parsed_py_sources) if from_diff else [tree for _src, tree in parsed_py_sources]
        pruned_trees = _prune_dead_const_branches(trees)
        for cur_tree, _const_env, live_nodes in collect_live_ast_modules(pruned_trees):
            bare_imports = from_diff and _is_bare_import_only_module(cur_tree)
            loaded_names: set[str] = set()
            imported_bindings: list[tuple[str, str]] = []
            imported_bound_names: set[str] = set()
            for node in live_nodes:
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        bound = alias.asname or alias.name
                        if bare_imports:
                            tokens.add(alias.name)
                        else:
                            imported_bindings.append((bound, alias.name))
                            imported_bound_names.add(bound)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        bound = alias.asname or alias.name.split(".")[0]
                        if not bare_imports:
                            imported_bound_names.add(bound)
            for node in live_nodes:
                if isinstance(node, ast.Name):
                    if isinstance(node.ctx, ast.Load):
                        tokens.add(node.id)
                        loaded_names.add(node.id)
                    elif node.id not in imported_bound_names:
                        tokens.add(node.id)
                elif isinstance(node, ast.Attribute):
                    tokens.add(node.attr)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    tokens.add(node.name)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    s = node.value.strip()
                    if s and len(s) <= 48 and s.isidentifier():
                        tokens.add(s)
            for bound, orig in imported_bindings:
                if bound in loaded_names:
                    tokens.add(orig)
    if unparsed_blob:
        tokens |= set(_IDENT_TOKEN_RE.findall(unparsed_blob))
    tags: set[str] = set()
    for tag_name, tag_tokens in _AST_STRUCTURAL_TOKEN_MAP:
        if tokens & tag_tokens:
            tags.add(tag_name)
    return tags


def _parse_py_patch_hunks(
    patch: str,
    filename: str,
    *,
    sign: str = "+",
) -> tuple[list[tuple[str, ast.Module]], list[str]]:
    """Parse added (``sign='+'``) or removed (``sign='-'``) lines of a unified ``.py`` diff."""

    header = "+++" if sign == "+" else "---"
    patch_lines = patch.splitlines()
    raw_lines = [
        line[1:]
        for line in patch_lines
        if line.startswith(sign) and not line.startswith(header)
    ]
    if not raw_lines:
        return [], []
    whole = _try_parse_py_lines(raw_lines, filename)
    if whole is not None:
        return [whole], []

    hunks: list[list[str]] = []
    cur: list[str] = []
    for line in patch_lines:
        if line.startswith("@@"):
            if cur:
                hunks.append(cur)
                cur = []
        elif line.startswith(sign) and not line.startswith(header):
            cur.append(line[1:])
    if cur:
        hunks.append(cur)

    parsed: list[tuple[str, ast.Module]] = []
    unparsed: list[str] = []
    for hunk_lines in hunks:
        if not hunk_lines:
            continue
        res = _try_parse_py_lines(hunk_lines, filename)
        if res is not None:
            parsed.append(res)
        else:
            unparsed.extend(_strip_python_comments_and_docstrings(hunk_lines))
    return parsed, unparsed


def _artifact_trainer_family(art: Mapping[str, Any]) -> str:
    """Resolve one artifact metadata record to its canonical trainer model family."""

    trainer = str(art.get("trainer") or "").strip()
    if trainer:
        spec = ALL_MODEL_TOOLS.get(trainer) or ALL_MODEL_TOOLS.get(trainer.lower())
        if spec is not None and spec.family:
            return str(spec.family)
    raw_fam = str(art.get("family") or "").strip()
    if raw_fam and raw_fam != "standalone_artifact":
        return raw_fam
    return "custom_model"


def _build_artifact_family_map(model_artifacts: Sequence[Mapping[str, Any]] = ()) -> dict[str, str]:
    """Build ``{digest_lower: canonical_family}`` from artifact metadata records."""

    mapping: dict[str, str] = {}
    for art in model_artifacts or ():
        if not isinstance(art, Mapping):
            continue
        dig = str(art.get("artifact_digest") or art.get("digest") or "").strip().lower()
        if not dig:
            continue
        mapping[dig] = _artifact_trainer_family(art)
    return mapping


def _resolve_artifact_families_from_ids(
    raw_ids: Iterable[str],
    artifact_family_map: Mapping[str, str] | None,
    *,
    fallback_blob: str = "",
) -> set[str]:
    """Resolve artifact digest strings (or digests referenced in ``fallback_blob``) to canonical families."""

    if not artifact_family_map:
        return set()
    norm_map = {str(k).strip().lower(): str(v).strip() for k, v in artifact_family_map.items() if k and v}
    if not norm_map:
        return set()

    resolved: set[str] = set()
    for raw in raw_ids or ():
        cand = str(raw or "").strip().lower()
        if not cand:
            continue
        exact = norm_map.get(cand)
        if exact:
            resolved.add(exact)
            continue
        if len(cand) >= 8:
            for dig, fam in norm_map.items():
                if dig.startswith(cand) or cand.startswith(dig):
                    resolved.add(fam)
    if not resolved and fallback_blob:
        blob_l = fallback_blob.lower()
        for dig, fam in norm_map.items():
            if dig in blob_l or (len(dig) >= 12 and dig[:12] in blob_l):
                resolved.add(fam)
    return resolved


def _extract_live_artifact_call_digests(
    live_nodes: Sequence[ast.AST],
    *,
    em_aliases: set[str],
    em_direct_fns: Mapping[str, str],
    str_name_vals: Mapping[str, set[str]],
    str_attr_vals: Mapping[str, set[str]],
) -> set[str]:
    """Extract digest strings passed to ``predict_artifact`` / ``load_artifact_tensors`` on live AST nodes."""

    digests: set[str] = set()
    for node in live_nodes:
        if not isinstance(node, ast.Call):
            continue
        fn_name: str | None = None
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in em_aliases
        ):
            fn_name = node.func.attr
        elif isinstance(node.func, ast.Name) and node.func.id in em_direct_fns:
            fn_name = em_direct_fns[node.func.id]
        if fn_name not in _ECOGYM_ARTIFACT_CALLS:
            continue
        arg_nodes = [
            *node.args[:1],
            *(kw.value for kw in node.keywords if kw.arg == "digest"),
        ]
        for arg_node in arg_nodes:
            if isinstance(arg_node, ast.Constant) and isinstance(arg_node.value, str) and arg_node.value.strip():
                digests.add(arg_node.value.strip())
            elif isinstance(arg_node, ast.Name):
                digests.update(str_name_vals.get(arg_node.id, ()))
            elif isinstance(arg_node, ast.Attribute):
                digests.update(str_attr_vals.get(arg_node.attr, ()))
    return digests


def _extract_unparsed_code_signals(
    unparsed_blob: str,
    *,
    artifact_family_map: Mapping[str, str] | None = None,
    fallback_blob: str = "",
) -> tuple[set[str], set[str]]:
    """Extract canonical model families and Mode B mechanism tags from unparsed (comment-stripped) Python text."""

    families: set[str] = set()
    mode_b_tags: set[str] = set()
    if not unparsed_blob:
        return families, mode_b_tags

    tokens = set(_IDENT_TOKEN_RE.findall(unparsed_blob))
    for fam, fam_tokens in _FAMILY_TOKENS:
        if tokens & fam_tokens:
            families.add(fam)
    if _LINALG_SOLVER_RE.search(unparsed_blob):
        families.add("linear_ridge")

    for match in _EM_CALL_RE.finditer(unparsed_blob):
        fn_name = match.group(1)
        args_text = match.group(2)
        raw_ids = [m.group(2).strip() for m in _QUOTED_STR_RE.finditer(args_text) if m.group(2).strip()]
        if fn_name in _ECOGYM_ARTIFACT_CALLS:
            resolved_art = _resolve_artifact_families_from_ids(
                raw_ids,
                artifact_family_map,
                fallback_blob=fallback_blob or unparsed_blob,
            )
            if resolved_art:
                families |= resolved_art
            else:
                families.add("standalone_artifact")
            mode_b_tags.add("standalone_model_artifact")
        elif fn_name in _ECOGYM_CUSTOM_MODEL_CALLS:
            families.add("custom_model")
            mode_b_tags.add("causal_model_training")
        elif fn_name in ("forecast_tsfm", "forecast_tsfm_batch"):
            mode_b_tags.add("pretrained_model_tool")
            matched_spec = False
            for rid in raw_ids:
                spec = ALL_MODEL_TOOLS.get(rid) or ALL_MODEL_TOOLS.get(rid.lower())
                if spec is not None:
                    families.add(spec.family)
                    matched_spec = True
            if not matched_spec:
                families.add("tsfm_foundation")
        elif fn_name in ("fit_sequence", "predict_sequence"):
            mode_b_tags.add("causal_model_training")
            if fn_name == "fit_sequence":
                matched_spec = False
                for rid in raw_ids:
                    spec = ALL_MODEL_TOOLS.get(rid) or ALL_MODEL_TOOLS.get(rid.lower())
                    if spec is not None:
                        families.add(spec.family)
                        matched_spec = True
                if not matched_spec:
                    families.add("deep_ts")
        elif fn_name == "fit_tabular":
            matched_pre = False
            matched_tr = False
            for rid in raw_ids:
                spec = ALL_MODEL_TOOLS.get(rid) or ALL_MODEL_TOOLS.get(rid.lower())
                if spec is not None:
                    families.add(spec.family)
                rid_l = rid.lower()
                if (spec is not None and spec.category == "pretrained") or rid_l in _PRETRAINED_TOOL_IDS:
                    matched_pre = True
                else:
                    matched_tr = True
            if matched_pre:
                mode_b_tags.add("pretrained_model_tool")
            if matched_tr or not matched_pre:
                mode_b_tags.add("causal_model_training")
    return families, mode_b_tags


def _extract_code_model_families(
    parsed_py_sources: Sequence[tuple[str, ast.Module]],
    code_blob: str,
    *,
    unparsed_code_blob: str = "",
    template_dir: Path | None = None,
    runtime_reports: Mapping[str, Any] | None = None,
    artifact_family_map: Mapping[str, str] | None = None,
) -> list[str]:
    """Objectively extract live model families from template AST / changed code (zero prose keyword regexes)."""

    found: set[str] = set()
    if template_dir is not None and template_dir.is_dir():
        raw_tpl_fams = set(
            extract_model_families(
                template_dir,
                require_used=True,
                artifact_family_map=artifact_family_map or None,
            )
        )
        # Re-verify AST-extracted families after order-independent dead-constant branch pruning
        # (e.g. `if HistGradientBoostingRegressor is not None and NONLINEAR:` when `NONLINEAR = False`).
        live_tpl_trees = _prune_dead_const_branches(
            [py_tree for _p, py_tree in collect_live_template_py_files(template_dir)]
        )
        if live_tpl_trees:
            pruned_tokens: set[str] = set()
            pruned_has_linalg = False
            for _t, _cenv, l_nodes in collect_live_ast_modules(live_tpl_trees):
                f_imps: list[tuple[str, set[str]]] = []
                l_names: set[str] = set()
                l_linalg: set[str] = set()
                for n in l_nodes:
                    if isinstance(n, ast.Import):
                        for al in n.names:
                            top = al.name.split(".")[0]
                            f_imps.append((al.asname or top, {top}))
                    elif isinstance(n, ast.ImportFrom):
                        mod = n.module or ""
                        mod_top = mod.split(".")[0] if mod else ""
                        is_la = mod == "linalg" or mod.endswith(".linalg")
                        for al in n.names:
                            if al.name != "*":
                                bound = al.asname or al.name
                                toks_i = {al.name}
                                if mod_top:
                                    toks_i.add(mod_top)
                                f_imps.append((bound, toks_i))
                                if is_la and al.name in _LINALG_SOLVERS:
                                    l_linalg.add(bound)
                    elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        pruned_tokens.add(n.id)
                        l_names.add(n.id)
                        if n.id in l_linalg:
                            pruned_has_linalg = True
                    elif isinstance(n, ast.Attribute):
                        pruned_tokens.add(n.attr)
                        if n.attr in _LINALG_SOLVERS and (
                            (isinstance(n.value, ast.Attribute) and n.value.attr == "linalg")
                            or (isinstance(n.value, ast.Name) and n.value.id == "linalg")
                        ):
                            pruned_has_linalg = True
                for bound, toks_i in f_imps:
                    if bound in l_names:
                        pruned_tokens.update(toks_i)
            pruned_ast_fams: set[str] = set()
            for fam, fam_tokens in _FAMILY_TOKENS:
                if pruned_tokens & fam_tokens:
                    pruned_ast_fams.add(fam)
            if pruned_has_linalg:
                pruned_ast_fams.add("linear_ridge")
            # Keep Mode B runtime/manifest families resolved by extract_model_families,
            # while dropping any pure-AST family that vanished after dead-branch pruning.
            ast_only_fams = {fam for fam, _ in _FAMILY_TOKENS}
            found |= {
                fam
                for fam in raw_tpl_fams
                if (fam not in ast_only_fams) or (fam in _MODE_B_RUNTIME_FAMILIES) or (fam in pruned_ast_fams)
            }
        else:
            found |= raw_tpl_fams
    else:
        if parsed_py_sources:
            tokens: set[str] = set()
            has_linalg_solve = False
            all_em_fns = _ECOGYM_MODEL_CALLS | _ECOGYM_ARTIFACT_CALLS | _ECOGYM_CUSTOM_MODEL_CALLS | {
                "list_available",
                "predict_tabular",
                "predict_tabular_batch",
                "predict_sequence",
            }
            norm_trees = _prune_dead_const_branches(_normalize_diff_trees(parsed_py_sources))
            for cur_tree, const_env, live_nodes in collect_live_ast_modules(norm_trees):
                bare_import_only = _is_bare_import_only_module(cur_tree)
                file_imports: list[tuple[str, set[str]]] = []
                loaded_names: set[str] = set()
                alias_map: dict[str, str] = {}
                linalg_direct_names: set[str] = set()
                em_aliases: set[str] = {"ecogym_models"}
                em_direct_fns: dict[str, str] = {}
                str_name_vals: dict[str, set[str]] = {}
                str_attr_vals: dict[str, set[str]] = {}
                for node in live_nodes:
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            bound = alias.asname or top
                            if top == "ecogym_models":
                                em_aliases.add(bound)
                            if bare_import_only:
                                tokens.add(top)
                            else:
                                file_imports.append((bound, {top}))
                    elif isinstance(node, ast.ImportFrom):
                        mod = node.module or ""
                        mod_top = mod.split(".")[0] if mod else ""
                        is_linalg_mod = mod == "linalg" or mod.endswith(".linalg")
                        for alias in node.names:
                            if mod_top == "ecogym_models":
                                if alias.name == "*":
                                    for fn in all_em_fns:
                                        em_direct_fns[fn] = fn
                                else:
                                    em_direct_fns[alias.asname or alias.name] = alias.name
                            if is_linalg_mod and alias.name in _LINALG_SOLVERS:
                                linalg_direct_names.add(alias.asname or alias.name)
                                if bare_import_only:
                                    has_linalg_solve = True
                            if alias.asname:
                                alias_map[alias.asname] = alias.name
                            if bare_import_only:
                                tokens.add(alias.name)
                            elif alias.name != "*":
                                bound = alias.asname or alias.name
                                toks_i = {alias.name}
                                if mod_top:
                                    toks_i.add(mod_top)
                                file_imports.append((bound, toks_i))
                    elif isinstance(node, ast.Assign):
                        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                            txt = node.value.value.strip()
                            if txt:
                                for tgt in node.targets:
                                    if isinstance(tgt, ast.Name):
                                        str_name_vals.setdefault(tgt.id, set()).add(txt)
                                    elif isinstance(tgt, ast.Attribute):
                                        str_attr_vals.setdefault(tgt.attr, set()).add(txt)
                    elif (
                        isinstance(node, ast.AnnAssign)
                        and isinstance(node.value, ast.Constant)
                        and isinstance(node.value.value, str)
                    ):
                        txt = node.value.value.strip()
                        if txt:
                            if isinstance(node.target, ast.Name):
                                str_name_vals.setdefault(node.target.id, set()).add(txt)
                            elif isinstance(node.target, ast.Attribute):
                                str_attr_vals.setdefault(node.target.attr, set()).add(txt)
                imported_bound_names = {bound for bound, _ in file_imports}
                for node in live_nodes:
                    if isinstance(node, ast.Name):
                        if isinstance(node.ctx, ast.Load):
                            tokens.add(node.id)
                            loaded_names.add(node.id)
                            if node.id in alias_map:
                                tokens.add(alias_map[node.id])
                            if node.id in linalg_direct_names:
                                has_linalg_solve = True
                        elif node.id not in imported_bound_names:
                            tokens.add(node.id)
                    elif isinstance(node, ast.Attribute):
                        tokens.add(node.attr)
                        if node.attr in _LINALG_SOLVERS and (
                            (isinstance(node.value, ast.Attribute) and node.value.attr == "linalg")
                            or (isinstance(node.value, ast.Name) and node.value.id == "linalg")
                        ):
                            has_linalg_solve = True
                for bound, toks_i in file_imports:
                    if bound in loaded_names:
                        tokens.update(toks_i)
                _had_em, active_em_calls = resolve_live_ecogym_model_calls(
                    live_nodes,
                    const_env,
                    em_aliases=em_aliases,
                    em_direct_fns=em_direct_fns,
                    str_name_vals=str_name_vals,
                    str_attr_vals=str_attr_vals,
                )
                art_call_digests = _extract_live_artifact_call_digests(
                    live_nodes,
                    em_aliases=em_aliases,
                    em_direct_fns=em_direct_fns,
                    str_name_vals=str_name_vals,
                    str_attr_vals=str_attr_vals,
                )
                for fn_name, resolved_vals in active_em_calls:
                    if fn_name in _ECOGYM_ARTIFACT_CALLS:
                        resolved_art = _resolve_artifact_families_from_ids(
                            set(resolved_vals) | art_call_digests,
                            artifact_family_map,
                            fallback_blob=code_blob,
                        )
                        if resolved_art:
                            found |= resolved_art
                        else:
                            found.add("standalone_artifact")
                    elif fn_name in _ECOGYM_CUSTOM_MODEL_CALLS:
                        found.add("custom_model")
                    elif fn_name in _ECOGYM_MODEL_CALLS:
                        matched_spec = False
                        for candidate_id in resolved_vals:
                            spec = ALL_MODEL_TOOLS.get(candidate_id) or ALL_MODEL_TOOLS.get(candidate_id.lower())
                            if spec is not None:
                                found.add(spec.family)
                                matched_spec = True
                        if not matched_spec:
                            if fn_name in ("forecast_tsfm", "forecast_tsfm_batch"):
                                found.add("tsfm_foundation")
                            elif fn_name == "fit_sequence":
                                found.add("deep_ts")
            for fam, fam_tokens in _FAMILY_TOKENS:
                if tokens & fam_tokens:
                    found.add(fam)
            if has_linalg_solve:
                found.add("linear_ridge")
        if unparsed_code_blob:
            u_fams, _ = _extract_unparsed_code_signals(
                unparsed_code_blob,
                artifact_family_map=artifact_family_map,
                fallback_blob=code_blob,
            )
            found |= u_fams
        elif not parsed_py_sources and code_blob:
            u_fams, _ = _extract_unparsed_code_signals(
                code_blob,
                artifact_family_map=artifact_family_map,
                fallback_blob=code_blob,
            )
            found |= u_fams
    if runtime_reports:
        found = set(filter_families_by_runtime_telemetry(found, runtime_reports))
        if _has_zero_model_tool_telemetry(runtime_reports):
            found -= set(_MODE_B_RUNTIME_FAMILIES)
    return sorted(found)


def _strip_python_comments_and_docstrings(lines: Sequence[str]) -> list[str]:
    """Strip Python ``# ...`` comments and standalone triple-quoted docstrings from code or diff lines."""

    cleaned: list[str] = []
    in_docstring: str | None = None
    in_multiline_str: str | None = None
    for raw_line in lines:
        line = str(raw_line or "")
        stripped = line.lstrip()
        if in_docstring is not None:
            end_pos = line.find(in_docstring)
            if end_pos != -1:
                in_docstring = None
            continue
        if in_multiline_str is None:
            if not stripped or stripped.startswith("#"):
                continue
            m_doc = _DOCSTRING_OPEN_RE.match(stripped)
            if m_doc:
                quote = m_doc.group(1)
                rest = stripped[m_doc.end():]
                if quote not in rest:
                    in_docstring = quote
                continue
        out_chars: list[str] = []
        i = 0
        n = len(line)
        in_quote: str | None = in_multiline_str
        while i < n:
            ch = line[i]
            if in_quote is not None:
                if ch == "\\" and i + 1 < n:
                    out_chars.append(line[i : i + 2])
                    i += 2
                    continue
                if len(in_quote) == 3 and line[i : i + 3] == in_quote:
                    out_chars.append(in_quote)
                    in_quote = None
                    i += 3
                    continue
                if len(in_quote) == 1 and ch == in_quote:
                    out_chars.append(ch)
                    in_quote = None
                    i += 1
                    continue
                out_chars.append(ch)
                i += 1
                continue
            if ch == "#":
                break
            if line[i : i + 3] in ('"""', "'''"):
                q3 = line[i : i + 3]
                out_chars.append(q3)
                in_quote = q3
                i += 3
                continue
            if ch in ('"', "'"):
                out_chars.append(ch)
                in_quote = ch
                i += 1
                continue
            out_chars.append(ch)
            i += 1
        in_multiline_str = in_quote if (in_quote is not None and len(in_quote) == 3) else None
        text = "".join(out_chars).strip()
        if text:
            cleaned.append(text)
    return cleaned


def _has_zero_model_tool_telemetry(runtime_reports: Mapping[str, Any] | None) -> bool:
    """True when executed judge telemetry explicitly records zero or 100%-erroring Mode B tool usage."""

    if not isinstance(runtime_reports, Mapping) or not runtime_reports:
        return False
    tel_keys = ("model_tool_seconds", "model_cache_hits", "model_cache_misses", "model_tool_error_count")
    if "status" in runtime_reports and isinstance(runtime_reports.get("status"), str):
        items: list[Mapping[str, Any]] = [runtime_reports]
        if not any(k in runtime_reports for k in tel_keys) and isinstance(runtime_reports.get("tasks"), Mapping):
            task_items = [v for v in runtime_reports["tasks"].values() if isinstance(v, Mapping)]
            if any(any(k in rep for k in tel_keys) for rep in task_items):
                items = task_items
    elif isinstance(runtime_reports.get("tasks"), Mapping):
        items = [v for v in runtime_reports["tasks"].values() if isinstance(v, Mapping)]
        if not any(any(k in rep for k in tel_keys) for rep in items):
            items = [runtime_reports]
    else:
        items = [v for v in runtime_reports.values() if isinstance(v, Mapping)]
    ok_with_tel = [
        rep
        for rep in items
        if rep.get("status") == "ok" and any(k in rep for k in tel_keys)
    ]
    if not ok_with_tel:
        return False
    tot_sec = sum(finite_float(rep.get("model_tool_seconds")) or 0.0 for rep in ok_with_tel)
    tot_hits = sum(int(rep.get("model_cache_hits") or 0) for rep in ok_with_tel)
    tot_misses = sum(int(rep.get("model_cache_misses") or 0) for rep in ok_with_tel)
    tot_errs = sum(int(rep.get("model_tool_error_count") or 0) for rep in ok_with_tel)
    has_cache_counts = any("model_cache_hits" in rep and "model_cache_misses" in rep for rep in ok_with_tel)
    if tot_sec <= 0.0 and tot_hits == 0 and tot_misses == 0:
        return True
    if tot_errs > 0 and tot_hits == 0 and tot_misses == 0:
        return True
    return bool(has_cache_counts and tot_hits == 0 and tot_misses == 0)


def _active_ast_lines_and_mode_b_tags(
    parsed_sources: Sequence[tuple[str, ast.Module]],
    *,
    from_diff: bool = False,
) -> tuple[list[str], set[str]]:
    """Extract live-branch code lines (comments/docstrings stripped) and active Mode B mechanism tags."""

    trees = _normalize_diff_trees(parsed_sources) if from_diff else [tree for _src, tree in parsed_sources]
    trees = _prune_dead_const_branches(trees)
    sources = [src for src, _tree in parsed_sources]
    live_modules = collect_live_ast_modules(trees)
    active_lines: list[str] = []
    mode_b_tags: set[str] = set()
    all_em_fns = {
        "forecast_tsfm", "forecast_tsfm_batch", "fit_tabular", "predict_tabular", "predict_tabular_batch",
        "fit_sequence", "predict_sequence", "fit_custom_model", "predict_custom_model",
        "predict_artifact", "load_artifact_tensors", "list_available",
    }
    simple_stmt_types = (
        ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Return,
        ast.Import, ast.ImportFrom, ast.Raise, ast.Assert, ast.Delete,
    )

    for idx, (_tree, const_env, live_nodes) in enumerate(live_modules):
        src_lines = sources[idx].splitlines()
        docstring_expr_ids: set[int] = set()
        for node in live_nodes:
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                body = getattr(node, "body", None) or ()
                if (
                    body
                    and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)
                ):
                    docstring_expr_ids.add(id(body[0]))

        em_aliases: set[str] = {"ecogym_models"}
        em_direct_fns: dict[str, str] = {}
        str_name_vals: dict[str, set[str]] = {}
        str_attr_vals: dict[str, set[str]] = {}
        live_line_nos: set[int] = set()

        for node in live_nodes:
            if id(node) in docstring_expr_ids:
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top == "ecogym_models":
                        em_aliases.add(alias.asname or top)
            elif isinstance(node, ast.ImportFrom):
                mod_top = node.module.split(".")[0] if node.module else ""
                if mod_top == "ecogym_models":
                    for alias in node.names:
                        if alias.name == "*":
                            for fn in all_em_fns:
                                em_direct_fns[fn] = fn
                        else:
                            em_direct_fns[alias.asname or alias.name] = alias.name
            elif isinstance(node, ast.Assign):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    txt = node.value.value.strip()
                    if txt:
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Name):
                                str_name_vals.setdefault(tgt.id, set()).add(txt)
                            elif isinstance(tgt, ast.Attribute):
                                str_attr_vals.setdefault(tgt.attr, set()).add(txt)
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                txt = node.value.value.strip()
                if txt:
                    if isinstance(node.target, ast.Name):
                        str_name_vals.setdefault(node.target.id, set()).add(txt)
                    elif isinstance(node.target, ast.Attribute):
                        str_attr_vals.setdefault(node.target.attr, set()).add(txt)

            if isinstance(node, simple_stmt_types):
                start_ln = getattr(node, "lineno", None)
                end_ln = getattr(node, "end_lineno", start_ln)
                if isinstance(start_ln, int) and isinstance(end_ln, int):
                    for ln in range(start_ln, end_ln + 1):
                        live_line_nos.add(ln)
            elif isinstance(node, (ast.Call, ast.Name, ast.Attribute, ast.Compare, ast.BoolOp)):
                ln = getattr(node, "lineno", None)
                if isinstance(ln, int):
                    live_line_nos.add(ln)

        selected_raw = [
            src_lines[ln - 1]
            for ln in sorted(live_line_nos)
            if 1 <= ln <= len(src_lines)
        ]
        active_lines.extend(_strip_python_comments_and_docstrings(selected_raw))

        _had_em, active_em_calls = resolve_live_ecogym_model_calls(
            live_nodes,
            const_env,
            em_aliases=em_aliases,
            em_direct_fns=em_direct_fns,
            str_name_vals=str_name_vals,
            str_attr_vals=str_attr_vals,
        )
        for fn_name, raw_ids in active_em_calls:
            if fn_name in ("predict_artifact", "load_artifact_tensors"):
                mode_b_tags.add("standalone_model_artifact")
            elif fn_name in ("forecast_tsfm", "forecast_tsfm_batch"):
                mode_b_tags.add("pretrained_model_tool")
            elif fn_name in ("fit_sequence", "predict_sequence", "fit_custom_model", "predict_custom_model"):
                mode_b_tags.add("causal_model_training")
            elif fn_name == "fit_tabular":
                matched_pre = False
                matched_tr = False
                for rid in (v.lower() for v in raw_ids):
                    spec = ALL_MODEL_TOOLS.get(rid)
                    if (spec is not None and spec.category == "pretrained") or rid in _PRETRAINED_TOOL_IDS:
                        matched_pre = True
                    else:
                        matched_tr = True
                if matched_pre:
                    mode_b_tags.add("pretrained_model_tool")
                if matched_tr or not matched_pre:
                    mode_b_tags.add("causal_model_training")
    return active_lines, mode_b_tags


def _extract_model_tools_tags(
    changes: Sequence[Mapping[str, Any]],
    *,
    blob: str = "",
    model_artifacts: Sequence[Mapping[str, Any]] = (),
    sign: str = "+",
) -> list[str]:
    """Detect Mode B model-tool mechanisms from ``template/model_tools.json`` diffs and trained artifact digests."""

    header = "+++" if sign == "+" else "---"
    tags: list[str] = []
    for ch in changes or ():
        if not isinstance(ch, Mapping) or str(ch.get("path") or "") != "template/model_tools.json":
            continue
        patch = str(ch.get("patch") or "")
        diff_lines = [
            line[1:].strip()
            for line in patch.splitlines()
            if line.startswith(sign) and not line.startswith(header) and line[1:].strip()
        ]
        if not diff_lines:
            continue
        section = ""
        for raw_line in diff_lines:
            if '"pretrained"' in raw_line:
                section = "pretrained"
            elif '"trainers"' in raw_line:
                section = "trainers"
            elif '"artifacts"' in raw_line:
                section = "artifacts"
            m_mid = re.search(r'"model_id"\s*:\s*"([^"]+)"', raw_line)
            if m_mid:
                mid = m_mid.group(1).strip().lower()
                if mid in _PRETRAINED_TOOL_IDS or section == "pretrained":
                    if "pretrained_model_tool" not in tags:
                        tags.append("pretrained_model_tool")
                elif (mid in _TRAINER_TOOL_IDS or section == "trainers") and "causal_model_training" not in tags:
                    tags.append("causal_model_training")
            if (
                re.search(r'"digest"\s*:\s*"[0-9a-f]{8,}"', raw_line, re.I)
                or (section == "artifacts" and '"alias"' in raw_line)
            ) and "standalone_model_artifact" not in tags:
                tags.append("standalone_model_artifact")

    if sign == "+" and blob and model_artifacts and "standalone_model_artifact" not in tags:
        for art in model_artifacts:
            if not isinstance(art, Mapping):
                continue
            dig = str(art.get("artifact_digest") or art.get("digest") or "").strip()
            if dig and (dig in blob or dig[:12] in blob):
                tags.append("standalone_model_artifact")
                break
    return tags


def _extract_template_dir_mechanisms(
    tpl_dir: Path,
    *,
    artifact_family_map: Mapping[str, str] | None = None,
    runtime_reports: Mapping[str, Any] | None = None,
) -> tuple[set[str], set[str], set[str]]:
    """Extract live ``(model_families, mode_b_tags, structural_tags)`` from a full template directory."""

    parsed_sources: list[tuple[str, ast.Module]] = []
    for py_path, py_tree in collect_live_template_py_files(tpl_dir):
        try:
            src_txt = py_path.read_text(encoding="utf-8", errors="replace")[:300_000]
        except OSError:
            continue
        parsed_sources.append((src_txt, py_tree))
    fams = set(
        _extract_code_model_families(
            parsed_sources,
            "",
            template_dir=tpl_dir,
            runtime_reports=runtime_reports,
            artifact_family_map=artifact_family_map,
        )
    )
    mode_b: set[str] = set()
    if parsed_sources:
        _, mode_b = _active_ast_lines_and_mode_b_tags(parsed_sources, from_diff=False)
    if runtime_reports and _has_zero_model_tool_telemetry(runtime_reports):
        mode_b = set()
    struct = _extract_ast_structural_tags(parsed_sources, from_diff=False)
    return fams, mode_b, struct


def extract_change_profile(
    changes: Sequence[Mapping[str, Any]] = (),
    *,
    summary: str = "",
    proposal: str = "",
    hypothesis: HypothesisSpec | Mapping[str, Any] | None = None,
    added_lines: Iterable[str] | None = None,
    screened_variants: Iterable[str] | None = None,
    model_artifacts: Sequence[Mapping[str, Any]] = (),
    template_dir: Path | None = None,
    base_template_dir: Path | None = None,
    runtime_reports: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a candidate or screened variant into canonical mechanism tags, symbols, and 7 dimensions.

    When both ``template_dir`` and ``base_template_dir`` are provided, computes exact full-template
    AST/import deltas (``mechanisms(cand) - mechanisms(base)``) so untouched incumbent core engine code
    inside refactored diff hunks is never falsely attributed or refuted. In patch-only mode, mechanisms
    present symmetrically on both ``-`` and ``+`` lines of the same candidate's diff are similarly
    excluded as refactored base code.
    """

    if isinstance(hypothesis, (Mapping, HypothesisSpec)):
        spec = HypothesisSpec.from_mapping(hypothesis)
    else:
        spec = parse_hypothesis(proposal)

    diff_scopes, symbols = extract_diff_symbols(changes)
    changed_files = sorted({
        str(ch.get("path") or "").strip()
        for ch in (changes or ())
        if isinstance(ch, Mapping)
        and str(ch.get("path") or "").strip()
        and str(ch.get("path") or "").strip() != "harness.toml"
    })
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
    has_code_module_edit = ("code_module" in scope_basis) or any(
        isinstance(ch, Mapping) and str(ch.get("path") or "").startswith("modules/") for ch in (changes or ())
    )
    has_prose_edit = any(s in ("instructions", "skills", "lessons", "hooks") for s in scope_basis)
    is_prose_only = has_prose_edit and not has_template_edit and not has_code_module_edit

    # Only scan template/ diff lines (or explicit added_lines) for code mechanisms so instructions/lessons prose
    # discussing modeling ideas never falsely tags a prose-only candidate with template mechanisms.
    # Strip Python comments & docstrings and prune statically false branches on parseable Python files so
    # dead CONFIG branches or comment examples (e.g. `# e.g. "chronos3_cov"`) never mislabel mechanisms.
    code_parts: list[str] = []
    unparsed_code_parts: list[str] = []
    parsed_py_sources: list[tuple[str, ast.Module]] = []
    removed_code_parts: list[str] = []
    removed_unparsed_parts: list[str] = []
    removed_py_sources: list[tuple[str, ast.Module]] = []

    has_template_dir = template_dir is not None and template_dir.is_dir()
    has_base_template_dir = base_template_dir is not None and base_template_dir.is_dir()
    template_py_changes = [
        ch
        for ch in (changes or ())
        if isinstance(ch, Mapping)
        and str(ch.get("path") or "").startswith("template/")
        and str(ch.get("patch") or "").strip()
    ]
    has_template_patch = bool(template_py_changes)

    # When template_dir is supplied WITHOUT base_template_dir alongside real template diff hunks,
    # keep template_mechanisms from the full template_dir while computing delta mechanism_tags /
    # model_families from the diff (+ minus -) intersected with live template_dir (pruning dead
    # branches like CONFIG['use_tsfm']=False without dumping untouched incumbent core mechanisms).
    # Only fall back to full-template inspection when changes have no template patches, or when a
    # synthetic caller supplies a purely additive non-matching stub patch against a live ecotk/ template.
    use_patch_delta_with_tpl = False
    if has_template_dir and not has_base_template_dir and has_template_patch:
        assert template_dir is not None
        any_removed_line = False
        any_added_matches_disk = False
        for ch in template_py_changes:
            rel_p = str(ch.get("path") or "").removeprefix("template/")
            disk_txt = ""
            disk_file = template_dir / rel_p
            if disk_file.is_file():
                try:
                    disk_txt = disk_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    disk_txt = ""
            for raw_ln in str(ch.get("patch") or "").splitlines():
                if raw_ln.startswith("-") and not raw_ln.startswith("---"):
                    if raw_ln[1:].strip():
                        any_removed_line = True
                elif raw_ln.startswith("+") and not raw_ln.startswith("+++"):
                    s_ln = raw_ln[1:].strip()
                    if s_ln and disk_txt and s_ln in disk_txt:
                        any_added_matches_disk = True
        has_ecotk_helpers = any(
            py_p != (template_dir / "predictor.py")
            for py_p, _ in collect_live_template_py_files(template_dir)
        )
        use_patch_delta_with_tpl = bool(any_removed_line or any_added_matches_disk or not has_ecotk_helpers)

    tpl_parsed_py_sources: list[tuple[str, ast.Module]] = []
    if has_template_dir:
        assert template_dir is not None
        for py_path, py_tree in collect_live_template_py_files(template_dir):
            try:
                src_txt = py_path.read_text(encoding="utf-8", errors="replace")[:300_000]
            except OSError:
                continue
            tpl_parsed_py_sources.append((src_txt, py_tree))
        if not use_patch_delta_with_tpl:
            parsed_py_sources.extend(tpl_parsed_py_sources)

    parse_diff_py = (not has_template_dir) or use_patch_delta_with_tpl
    if added_lines is not None:
        raw_py_added: list[str] = []
        for line in added_lines:
            prefix, sep, rest = line.partition(":")
            if not sep:
                if parse_diff_py:
                    raw_py_added.append(line)
            elif prefix.startswith("template/"):
                if prefix.endswith(".py"):
                    if parse_diff_py:
                        raw_py_added.append(rest)
                else:
                    s_rest = rest.strip()
                    if s_rest:
                        code_parts.append(s_rest)
        if raw_py_added:
            parsed_added = _try_parse_py_lines(raw_py_added, "<added_lines>")
            if parsed_added is not None:
                parsed_py_sources.append(parsed_added)
            else:
                stripped_added = _strip_python_comments_and_docstrings(raw_py_added)
                unparsed_code_parts.extend(stripped_added)
                code_parts.extend(stripped_added)

    for ch in changes or ():
        if not isinstance(ch, Mapping) or ch.get("path") == "harness.toml":
            continue
        path = str(ch.get("path") or "")
        if not path.startswith("template/"):
            continue
        patch_text = str(ch.get("patch") or "")
        if path.endswith(".py"):
            if parse_diff_py:
                parsed_hunks, unparsed_lines = _parse_py_patch_hunks(patch_text, path, sign="+")
                parsed_py_sources.extend(parsed_hunks)
                if unparsed_lines:
                    unparsed_code_parts.extend(unparsed_lines)
                    code_parts.extend(unparsed_lines)
                rem_hunks, rem_unparsed = _parse_py_patch_hunks(patch_text, path, sign="-")
                removed_py_sources.extend(rem_hunks)
                if rem_unparsed:
                    removed_unparsed_parts.extend(rem_unparsed)
                    removed_code_parts.extend(rem_unparsed)
        else:
            for line in patch_text.splitlines():
                if line.startswith("+") and not line.startswith("+++"):
                    s_item = line[1:].strip()
                    if s_item:
                        code_parts.append(s_item)
                elif line.startswith("-") and not line.startswith("---"):
                    s_item = line[1:].strip()
                    if s_item:
                        removed_code_parts.append(s_item)

    ast_mode_b_tags: set[str] = set()
    if parsed_py_sources:
        ast_live_lines, ast_mode_b_tags = _active_ast_lines_and_mode_b_tags(
            parsed_py_sources,
            from_diff=parse_diff_py,
        )
        code_parts.extend(ast_live_lines)

    rem_ast_mode_b_tags: set[str] = set()
    if removed_py_sources:
        rem_live_lines, rem_ast_mode_b_tags = _active_ast_lines_and_mode_b_tags(
            removed_py_sources,
            from_diff=True,
        )
        removed_code_parts.extend(rem_live_lines)

    clean_summary = _strip_unchanged_clauses(summary)
    code_blob = "\n".join(code_parts[:400])
    unparsed_code_blob = "\n".join(unparsed_code_parts[:400])
    rem_code_blob = "\n".join(removed_code_parts[:400])
    rem_unparsed_blob = "\n".join(removed_unparsed_parts[:400])
    zero_runtime_mt = _has_zero_model_tool_telemetry(runtime_reports)

    inferred: list[str] = []
    model_families: list[str] = []
    template_mechanisms: list[str] = []
    removed_mechanisms: list[str] = []
    if not is_prose_only:
        artifact_family_map = _build_artifact_family_map(model_artifacts)
        mt_tags = set(_extract_model_tools_tags(changes, blob=code_blob, model_artifacts=model_artifacts, sign="+"))
        cand_fams_list = _extract_code_model_families(
            parsed_py_sources,
            code_blob,
            unparsed_code_blob=unparsed_code_blob,
            template_dir=None if use_patch_delta_with_tpl else template_dir,
            runtime_reports=runtime_reports,
            artifact_family_map=artifact_family_map,
        )
        unparsed_mode_b_tags: set[str] = set()
        if parse_diff_py and unparsed_code_blob:
            _, unparsed_mode_b_tags = _extract_unparsed_code_signals(
                unparsed_code_blob,
                artifact_family_map=artifact_family_map,
                fallback_blob=code_blob,
            )
        mode_b_candidates = mt_tags | ast_mode_b_tags | unparsed_mode_b_tags
        if zero_runtime_mt:
            mode_b_candidates = set()
        struct_tags = _extract_ast_structural_tags(
            parsed_py_sources,
            unparsed_blob=unparsed_code_blob if parse_diff_py else "",
            from_diff=parse_diff_py,
        )
        cand_fam_set = set(cand_fams_list)
        cand_all_mechs = cand_fam_set | mode_b_candidates | struct_tags

        tpl_fams: set[str] = set()
        tpl_mode_b: set[str] = set()
        tpl_struct: set[str] = set()
        if use_patch_delta_with_tpl and template_dir is not None:
            tpl_fams, tpl_mode_b, tpl_struct = _extract_template_dir_mechanisms(
                template_dir,
                artifact_family_map=artifact_family_map,
                runtime_reports=runtime_reports,
            )
            template_mechanisms = sorted(tpl_fams | tpl_mode_b | tpl_struct)
        else:
            template_mechanisms = sorted(cand_all_mechs)

        if has_template_dir and has_base_template_dir:
            assert base_template_dir is not None
            base_fams, base_mode_b, base_struct = _extract_template_dir_mechanisms(
                base_template_dir,
                artifact_family_map=artifact_family_map,
            )
            base_all = base_fams | base_mode_b | base_struct
            added_fams = cand_fam_set - base_fams
            added_mode_b = mode_b_candidates - base_mode_b
            added_struct = struct_tags - base_struct
            removed_mechanisms = sorted(base_all - cand_all_mechs)
            model_families = sorted(added_fams)
            eff_mode_b = added_mode_b
            eff_struct = added_struct
        elif parse_diff_py and (removed_py_sources or rem_code_blob or rem_unparsed_blob or use_patch_delta_with_tpl):
            # Patch-only / template_dir-without-base refactor guard:
            # mechanisms symmetrically appearing on both '-' and '+' lines are refactored base code,
            # and when template_dir is available, intersect with live template_dir to prune dead branches.
            rem_fams = set(
                _extract_code_model_families(
                    removed_py_sources,
                    rem_code_blob,
                    unparsed_code_blob=rem_unparsed_blob,
                    artifact_family_map=artifact_family_map,
                )
            )
            rem_mt_tags = set(_extract_model_tools_tags(changes, model_artifacts=model_artifacts, sign="-"))
            rem_unparsed_mb: set[str] = set()
            if rem_unparsed_blob:
                _, rem_unparsed_mb = _extract_unparsed_code_signals(
                    rem_unparsed_blob,
                    artifact_family_map=artifact_family_map,
                    fallback_blob=rem_code_blob,
                )
            rem_mode_b = rem_mt_tags | rem_ast_mode_b_tags | rem_unparsed_mb
            rem_struct = _extract_ast_structural_tags(
                removed_py_sources,
                unparsed_blob=rem_unparsed_blob,
                from_diff=True,
            )
            rem_all = rem_fams | rem_mode_b | rem_struct
            live_pool = (tpl_fams | tpl_mode_b | tpl_struct) if use_patch_delta_with_tpl else cand_all_mechs
            removed_mechanisms = sorted(rem_all - live_pool)
            delta_fams = cand_fam_set - rem_fams
            delta_mode_b = mode_b_candidates - rem_mode_b
            delta_struct = struct_tags - rem_struct
            if use_patch_delta_with_tpl:
                # Prune dead-branch tags not live in template_dir (e.g. CONFIG['use_tsfm']=False)
                delta_fams &= tpl_fams
                delta_mode_b &= tpl_mode_b
                delta_struct &= tpl_struct
            model_families = sorted(delta_fams)
            eff_mode_b = delta_mode_b
            eff_struct = delta_struct
        else:
            model_families = cand_fams_list
            eff_mode_b = mode_b_candidates
            eff_struct = struct_tags

        for fam in model_families:
            if fam not in inferred:
                inferred.append(fam)
        for mt_tag in sorted(eff_mode_b):
            if mt_tag not in inferred:
                inferred.append(mt_tag)
        for st_tag in sorted(eff_struct):
            if st_tag not in inferred:
                inferred.append(st_tag)
        if not inferred and not spec.mechanism_tags and has_template_edit:
            inferred.append("template_code_edit")

    if has_code_module_edit and "code_capability_module" not in inferred:
        inferred.append("code_capability_module")

    if (
        (is_prose_only or (not inferred and has_prose_edit and not has_template_edit and not has_code_module_edit))
        and "harness_workflow_prose" not in inferred
    ):
        inferred.append("harness_workflow_prose")

    _ = clean_summary
    tags = list(dict.fromkeys([*spec.mechanism_tags, *inferred]))
    dims: list[str] = []
    for tag in tags:
        dim = MECHANISM_TO_DIM.get(tag)
        if dim is None:
            low = tag.lower()
            if any(k in low for k in ("exog", "feature", "col", "driver", "weather", "input")):
                dim = "input_exog"
            elif any(k in low for k in ("cross", "target", "coupl", "multi_output")):
                dim = "cross_target"
            elif any(k in low for k in ("anchor", "profile", "season", "base", "diurnal")):
                dim = "anchor_baseline"
            elif any(k in low for k in (
                "tree", "gbdt", "mlp", "neural", "svr", "knn", "spline", "forest", "model",
                "tsfm", "tabfm", "pretrained", "artifact", "trainer",
            )):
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

    template_tags = [t for t in tags if t not in ("harness_workflow_prose", "template_code_edit")]
    executed_screens = {str(v).strip() for v in (screened_variants or ()) if str(v).strip()}
    verified_ablations = [
        v
        for v in dict.fromkeys(str(x).strip() for x in spec.ablation_variants if str(x).strip())
        if v in executed_screens
    ]
    confounded = len(template_tags) >= 2 and len(verified_ablations) < 2
    return {
        "mechanism_tags": tags,
        "changed_files": changed_files,
        "model_families": model_families,
        "template_mechanisms": template_mechanisms,
        "removed_mechanisms": removed_mechanisms,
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


def _horizon_sort_key(key: int | str) -> tuple[int, str, int, str]:
    if isinstance(key, int) and not isinstance(key, bool):
        return (0, "", key, str(key))
    s = str(key).strip()
    if s.isdigit():
        return (0, "", int(s), s)
    unit, sep, h_str = s.partition(":")
    if sep and h_str.isdigit():
        return (1, unit, int(h_str), s)
    return (2, s, 0, s)


def _extract_horizons_from_decision(decision: Mapping[str, Any]) -> dict[int | str, float]:
    horizons: dict[int | str, float] = {}
    raw_h = decision.get("horizons")
    if isinstance(raw_h, Mapping):
        for k, v in raw_h.items():
            fv = finite_float(v)
            if fv is None:
                continue
            s = str(k).strip()
            if s.isdigit() and int(s) > 0:
                horizons[int(s)] = fv
            else:
                unit, sep, h_str = s.partition(":")
                if sep and unit and h_str.isdigit() and int(h_str) > 0:
                    horizons[s] = fv
    if horizons:
        return horizons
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
    cand_scores: list[float] = []
    inc_scores: list[float] = []
    if isinstance(tasks_map, Mapping):
        for item in tasks_map.values():
            if not isinstance(item, Mapping):
                continue
            sc = finite_float(item.get("score"))
            inc = finite_float(item.get("incumbent_score"))
            if sc is not None and inc is not None:
                deltas.append(sc - inc)
                cand_scores.append(sc)
                inc_scores.append(inc)
    if not deltas:
        sc = finite_float(smoke.get("score"))
        inc = finite_float(smoke.get("incumbent_score"))
        if sc is not None and inc is not None:
            deltas.append(sc - inc)
            cand_scores.append(sc)
            inc_scores.append(inc)
    out: dict[str, Any] = {}
    if deltas:
        out["local_uq_delta"] = round(float(sum(deltas) / len(deltas)), 6)
        out["local_cand_mean"] = round(float(sum(cand_scores) / len(cand_scores)), 6)
        out["local_incumbent_mean"] = round(float(sum(inc_scores) / len(inc_scores)), 6)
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
    passed_gate = bool(decision.get("adopted")) or candidate.get("status") == "passed"
    adopted = candidate.get("status") == "adopted" or (
        bool(round_.get("finished")) and bool(name) and round_.get("adopted") == name
    )
    if passed_gate or adopted:
        return False, 0, 0

    def _match_eps(ep_list: Sequence[Any]) -> list[Mapping[str, Any]]:
        return [
            ep for ep in ep_list
            if isinstance(ep, Mapping)
            and ep.get("role") == "candidate"
            and (
                (name and ep.get("candidate") == name)
                or (digest_id and ep.get("harness") == digest_id)
            )
        ]

    cand_eps = _match_eps(round_.get("episodes") or ())
    if not cand_eps:
        relay_eps = [
            ep
            for st in (round_.get("relay_stages") or ())
            if isinstance(st, Mapping)
            for ep in (st.get("episodes") or ())
        ]
        cand_eps = _match_eps(relay_eps)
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


def _extract_candidate_template_gain(
    round_: Mapping[str, Any],
    cand: Mapping[str, Any],
    *,
    name: str,
    digest_id: str,
) -> float | None:
    """Extract hidden fixed-template gain vs incumbent template for a candidate if available."""

    tattr = round_.get("template_attribution")
    if isinstance(tattr, Mapping):
        comps = tattr.get("comparisons")
        if isinstance(comps, Mapping) and name and isinstance(comps.get(name), Mapping):
            comp = comps[name]
            comp_status = str(comp.get("status") or "").strip().lower()
            matched_n = comp.get("matched_tasks")
            expected_n = comp.get("expected_tasks")
            comp_complete = comp_status not in ("partial", "unavailable")
            if (
                isinstance(matched_n, int)
                and not isinstance(matched_n, bool)
                and isinstance(expected_n, int)
                and not isinstance(expected_n, bool)
            ):
                comp_complete = comp_complete and (expected_n > 0 and matched_n == expected_n)
            if comp_complete:
                mean_matched = comp.get("mean_on_matched_tasks")
                if isinstance(mean_matched, Mapping):
                    tg = finite_float(mean_matched.get("template_gain"))
                    if tg is not None:
                        return tg
        arms = tattr.get("arms")
        if isinstance(arms, Mapping):
            inc_arm = arms.get("incumbent")
            cand_arm = arms.get(name) if name else None
            if not isinstance(cand_arm, Mapping) and digest_id:
                for arm_lbl, arm_val in arms.items():
                    if (
                        arm_lbl != "incumbent"
                        and isinstance(arm_val, Mapping)
                        and str(arm_val.get("harness") or "") == digest_id
                    ):
                        cand_arm = arm_val
                        break
            if isinstance(inc_arm, Mapping) and isinstance(cand_arm, Mapping):
                inc_tasks = inc_arm.get("tasks") if isinstance(inc_arm.get("tasks"), Mapping) else {}
                cand_tasks = cand_arm.get("tasks") if isinstance(cand_arm.get("tasks"), Mapping) else {}
                inc_ok_tasks = [
                    tid
                    for tid, i_row in inc_tasks.items()
                    if isinstance(i_row, Mapping)
                    and isinstance(i_row.get("template"), Mapping)
                    and i_row["template"].get("status") == "ok"
                    and finite_float(i_row["template"].get("score")) is not None
                ]
                diffs: list[float] = []
                for tid in inc_ok_tasks:
                    c_row = cand_tasks.get(tid)
                    i_row = inc_tasks[tid]
                    if not isinstance(c_row, Mapping):
                        continue
                    c_tpl = c_row.get("template") if isinstance(c_row.get("template"), Mapping) else {}
                    i_tpl = i_row["template"]
                    if c_tpl.get("status") != "ok":
                        continue
                    c_sc = finite_float(c_tpl.get("score"))
                    i_sc = finite_float(i_tpl.get("score"))
                    if c_sc is not None and i_sc is not None:
                        diffs.append(c_sc - i_sc)
                if inc_ok_tasks and len(diffs) == len(inc_ok_tasks):
                    return float(sum(diffs) / len(diffs))
    tg_direct = finite_float(cand.get("template_gain"))
    if tg_direct is not None:
        return tg_direct
    dec = cand.get("decision")
    if isinstance(dec, Mapping):
        tg_dec = finite_float(dec.get("template_gain"))
        if tg_dec is not None:
            return tg_dec
    return None


INCUMBENT_STOCHASTIC_CRASH_EOT_THRESHOLD = -0.02


def _extract_template_attribution_tradeoff_context(
    round_: Mapping[str, Any],
    cand: Mapping[str, Any],
    *,
    name: str,
    digest_id: str,
    task_groups: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Extract deterministic template task/group deltas and incumbent stochastic crash signals."""

    out: dict[str, Any] = {
        "template_task_deltas": {},
        "template_groups": {},
        "inc_task_eots": {},
        "incumbent_crash_tasks": [],
        "incumbent_stochastic_crash": False,
    }
    tattr = round_.get("template_attribution")
    if not isinstance(tattr, Mapping) or not isinstance(tattr.get("arms"), Mapping):
        return out
    arms = tattr["arms"]
    inc_arm = arms.get("incumbent")
    cand_arm = arms.get(name) if name else None
    if not isinstance(cand_arm, Mapping) and digest_id:
        for arm_lbl, arm_val in arms.items():
            if (
                arm_lbl != "incumbent"
                and isinstance(arm_val, Mapping)
                and str(arm_val.get("harness") or "") == digest_id
            ):
                cand_arm = arm_val
                break
    if not isinstance(inc_arm, Mapping) or not isinstance(cand_arm, Mapping):
        return out
    inc_tasks = inc_arm.get("tasks") if isinstance(inc_arm.get("tasks"), Mapping) else {}
    cand_tasks = cand_arm.get("tasks") if isinstance(cand_arm.get("tasks"), Mapping) else {}

    dec_inc_by_task: dict[str, float] = {}
    dec = cand.get("decision")
    if isinstance(dec, Mapping):
        for item in dec.get("tasks") or ():
            if isinstance(item, Mapping):
                tid_s = str(item.get("task") or "")
                iv = finite_float(item.get("incumbent"))
                if tid_s and iv is not None:
                    dec_inc_by_task[tid_s] = iv

    tpl_deltas: dict[str, float] = {}
    inc_eots: dict[str, float] = {}
    crash_tasks: list[str] = []
    for tid, i_row in inc_tasks.items():
        if not isinstance(i_row, Mapping):
            continue
        i_tpl = i_row.get("template") if isinstance(i_row.get("template"), Mapping) else {}
        if i_tpl.get("status") != "ok":
            continue
        i_sc = finite_float(i_tpl.get("score"))
        if i_sc is None:
            continue
        tid_s = str(tid)
        i_eot = finite_float(i_row.get("episode_over_template"))
        if i_eot is None:
            i_ep = finite_float(i_row.get("episode_mean"))
            if i_ep is None:
                i_ep = dec_inc_by_task.get(tid_s)
            if i_ep is not None:
                i_eot = i_ep - i_sc
        if i_eot is not None:
            inc_eots[tid_s] = float(i_eot)
            # Detect both stochastic episode crashes (inc_eot < -0.02) AND positive lucky throwaway spikes
            # on weak incumbent templates (inc_eot >= +0.05 when inc_tpl < 0.05) that distort stochastic deltas.
            if (
                i_eot < INCUMBENT_STOCHASTIC_CRASH_EOT_THRESHOLD
                or (i_eot >= 0.05 and i_sc < 0.05)
            ):
                crash_tasks.append(tid_s)

        c_row = cand_tasks.get(tid)
        if not isinstance(c_row, Mapping):
            continue
        c_tpl = c_row.get("template") if isinstance(c_row.get("template"), Mapping) else {}
        if c_tpl.get("status") != "ok":
            continue
        c_sc = finite_float(c_tpl.get("score"))
        if c_sc is None:
            continue
        tpl_deltas[tid_s] = float(c_sc - i_sc)

    g_buckets: dict[str, list[float]] = {}
    for tid_s, dv in tpl_deltas.items():
        grp = _infer_task_group(tid_s, task_groups)
        g_buckets.setdefault(grp, []).append(dv)
    tpl_groups = (
        {g: round(float(sum(vs) / len(vs)), 4) for g, vs in sorted(g_buckets.items()) if vs}
        if g_buckets
        else {}
    )
    out["template_task_deltas"] = tpl_deltas
    out["template_groups"] = tpl_groups
    out["inc_task_eots"] = inc_eots
    out["incumbent_crash_tasks"] = sorted(crash_tasks)
    out["incumbent_stochastic_crash"] = bool(crash_tasks)
    return out


def _paired_positive_support(deltas: Sequence[float]) -> bool:
    """Return True when per-task paired deltas show statistical positive support beyond coin-flip noise.

    Checks exact one-sided binomial sign test (p <= 0.05) OR paired one-sample Student-t (one-sided p <= 0.05)
    with >= 75% task win share so 5/8 coin-flip noise (p = 0.363) can never pass as confirmed micro-step.
    """

    vals = [float(d) for d in deltas if isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(d)]
    n = len(vals)
    if n < 2:
        return False
    mean = sum(vals) / n
    if mean <= 0.0:
        return False
    k_pos = sum(1 for v in vals if v > 0.0)
    if n == 2:
        return k_pos == 2
    sign_p = sum(math.comb(n, k) for k in range(k_pos, n + 1)) / float(2 ** n)
    if sign_p <= 0.05 + 1e-12:
        return True
    if (k_pos / float(n)) < 0.75 - 1e-9:
        return False
    var = sum((v - mean) ** 2 for v in vals) / float(n - 1)
    sd = math.sqrt(max(0.0, var))
    if sd <= 1e-12:
        return True
    t_stat = mean / (sd / math.sqrt(float(n)))
    # Exact one-sided Student-t 95% critical values by df = n - 1
    df = n - 1
    t_crit_table = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833}
    t_crit = t_crit_table.get(df, 1.812 if df < 15 else 1.725)
    return t_stat >= t_crit


def _classify_verdict(
    *,
    adopted: bool,
    passed_gate: bool = False,
    status: str,
    hidden_delta: float,
    win_share: float,
    task_deltas: Sequence[float],
    credible_veto: bool,
    horizons: Mapping[int | str, float],
    groups: Mapping[str, float],
    local_uq_delta: float | None,
    err_corr: float | None,
    timeout_contaminated: bool = False,
    judge_timeout_episodes: int = 0,
    total_episodes: int = 0,
    local_baseline_mismatch: bool = False,
    local_cand_mean: float | None = None,
    hidden_cand_mean: float | None = None,
    ci_crosses_zero: bool | None = None,
    ci_lo: float | None = None,
    min_delta: float = 0.005,
    template_gain: float | None = None,
    decision_reason: str = "",
    base_hidden_delta: float | None = None,
    base_deficit: float | None = None,
    base_template_delta: float | None = None,
    base_groups: Mapping[str, float] | None = None,
    base_hidden_scale: str = "",
    base_groups_reliable: bool = True,
    base_label: str = "",
    base_win_share: float | None = None,
    base_task_deltas: Sequence[float] | None = None,
    base_err_corr: float | None = None,
    template_task_deltas: Sequence[float] | None = None,
    template_groups: Mapping[str, float] | None = None,
    template_only: bool = False,
    incumbent_stochastic_crash: bool = False,
    base_unadopted_failed: bool = False,
    pareto_structural_pass: bool = False,
) -> tuple[str, list[str]]:
    """Deterministic 6-state confirmation verdict (+ inconclusive noise) and concrete evidence flags."""

    flags: list[str] = []
    reason_l = str(decision_reason or "").strip().lower()
    safety_hard_gate_rejected = bool(
        reason_l.startswith("probe_gate_failed")
        or reason_l.startswith("diagnostic_violation_above_cap")
        or reason_l.startswith("diagnostic_gate_failed")
    )
    hard_gate_rejected = bool(
        safety_hard_gate_rejected
        or reason_l.startswith("nonfinite_score")
    )
    if not hard_gate_rejected and (adopted or ((passed_gate or status == "passed") and hidden_delta > 0.0)):
        if horizons and min(horizons.values()) <= -0.003:
            flags.append("采纳但伴随单时距轻微回撤" if adopted else "过门但伴随单时距轻微回撤")
        return VERDICT_CONFIRMED_WIN, flags

    is_pareto_structural = bool(
        not hard_gate_rejected
        and (pareto_structural_pass or reason_l in PARETO_STRUCTURAL_REASONS)
    )
    if is_pareto_structural:
        pareto_tag = reason_l if reason_l in PARETO_STRUCTURAL_REASONS else "pareto_structural"
        flags.append(
            f"通过 {pareto_tag} 门控（保分 Δ={hidden_delta:+.4f}，仅因同轮多候选平局让位于优胜兄弟未采纳；"
            "属有效结构/效率/探针改进，非无效空改，不触发 REFUTE）"
        )
        return VERDICT_INCONCLUSIVE_NOISE, flags

    if timeout_contaminated:
        flags.append(
            f"隐藏期含 {judge_timeout_episodes}/{total_episodes} 个裁判评分超时回合"
            "（运行时超时扣分，不证伪算法机制；排查 O(T²)/慢拟合后再评估）"
        )
        return VERDICT_INCONCLUSIVE_NOISE, flags

    # Ceteris paribus attribution for non-incumbent bases:
    # When a candidate was built on an archived non-incumbent base (base_digest != round_incumbent),
    # attribute mechanism reversal/regression/noop/micro-step strictly against its actual base
    # (`base_hidden_delta`, `base_template_delta`, `base_win_share`, `base_task_deltas`, `base_err_corr`)
    # rather than inheriting stale gains or deficits from the rejected parent against an older incumbent.
    eff_base_deficit = base_deficit
    if eff_base_deficit is None and base_hidden_delta is not None:
        eff_base_deficit = hidden_delta - base_hidden_delta
    # Never exempt a candidate from LOCAL_TO_HIDDEN_ILLUSION / failure attribution merely because
    # it edged out an unadopted failed (or auto-inferred failed) base while still losing to the
    # actual adopted incumbent.
    unadopted_failed_loses_to_inc = bool(base_unadopted_failed and hidden_delta <= 0.0)
    non_inc_base_protected = bool(
        not unadopted_failed_loses_to_inc
        and base_hidden_delta is not None
        and (
            base_hidden_delta > 0.0
            or (
                base_hidden_delta >= -0.0005
                and eff_base_deficit is not None
                and eff_base_deficit < -0.0005
            )
        )
    )
    attr_delta = base_hidden_delta if base_hidden_delta is not None else hidden_delta
    illusion_delta = hidden_delta if unadopted_failed_loses_to_inc else attr_delta
    eff_template_gain = base_template_delta if base_template_delta is not None else template_gain
    eff_win_share = (
        base_win_share
        if (base_hidden_delta is not None and base_win_share is not None)
        else win_share
    )
    eff_task_deltas = (
        list(base_task_deltas)
        if (base_hidden_delta is not None and base_task_deltas)
        else list(task_deltas)
    )
    eff_err_corr = (
        base_err_corr
        if (base_hidden_delta is not None and base_err_corr is not None)
        else err_corr
    )

    # Site 1 (ceteris-paribus scissors divergence protection): use eff_template_gain (base-relative when
    # base_template_delta is available) so a zero-gain clone of a rejected parent cannot inherit stale
    # parent-vs-incumbent template_gain and skip LOCAL_TO_HIDDEN_ILLUSION.
    tpl_scissors = eff_template_gain is not None and round(eff_template_gain, 6) >= 0.005
    tpl_transferred_local = bool(
        local_uq_delta is not None
        and local_uq_delta > 0.0
        and eff_template_gain is not None
        and eff_template_gain > 0.002
        and eff_template_gain >= 0.5 * local_uq_delta
    )
    tpl_not_positive = eff_template_gain is None or eff_template_gain <= 0.0

    # Check local-to-hidden illusion (IDM high surprise).
    # When the incumbent template is still naive (local <= 0.05) while hidden evaluation runs full agent
    # episodes (hidden incumbent >= local + 0.05), local_uq_delta (vs 0.0 naive template) and hidden_delta
    # (vs ~0.14 agent baseline) are on incompatible baselines; only flag illusion if the candidate's own
    # absolute score genuinely collapsed from local to hidden.
    if tpl_scissors or tpl_transferred_local:
        if attr_delta <= 0.0 and eff_template_gain is not None:
            flags.append(
                f"模板直评正向 ({eff_template_gain:+.4f}) 与噪声回合 ({attr_delta:+.4f}) 出现剪刀差"
                "（不判本地→隐藏期假象，不证伪机制）"
            )
    elif non_inc_base_protected:
        if hidden_delta <= 0.0 and base_hidden_delta is not None:
            b_lbl = base_label or "非在任起点"
            def_txt = f"，起点基线差 {eff_base_deficit:+.4f}" if eff_base_deficit is not None else ""
            flags.append(
                f"相对自身起点 `{b_lbl}` 隐藏期 {base_hidden_delta:+.4f}"
                f"（低于在任 {hidden_delta:+.4f}{def_txt}，不判本地→隐藏期假象/退化）"
            )
    elif local_baseline_mismatch:
        if (
            local_cand_mean is not None
            and hidden_cand_mean is not None
            and local_cand_mean >= 0.05
            and (
                hidden_cand_mean <= 0.0
                or (local_cand_mean - hidden_cand_mean >= 0.05 and hidden_cand_mean < 0.6 * local_cand_mean)
            )
        ):
            flags.append(f"本地模板绝对分 {local_cand_mean:+.4f} → 隐藏绝对分 {hidden_cand_mean:+.4f} 明显坍塌")
            if ci_crosses_zero is True:
                flags.append("95% 置信区间跨零（单次样本不直接永久锁定过拟合陷阱，需显著或≥2次一致复现）")
            return VERDICT_LOCAL_TO_HIDDEN_ILLUSION, flags
    elif local_uq_delta is not None and (
        (local_uq_delta >= 0.005 and illusion_delta <= 0.0)
        or (local_uq_delta >= 0.002 and illusion_delta <= -0.001 and (local_uq_delta - illusion_delta) >= 0.003)
        or (local_uq_delta >= 0.02 and illusion_delta <= 0.001)
    ):
        if unadopted_failed_loses_to_inc:
            b_lbl = base_label or "未采纳起点"
            flags.append(
                f"本地 {local_uq_delta:+.4f} → 相对在任隐藏 {hidden_delta:+.4f} 明显反转/缩水"
                f"（继承未采纳失效起点 `{b_lbl}` 不免除过拟合假象归因）"
            )
        elif base_hidden_delta is not None:
            b_lbl = base_label or "非在任起点"
            flags.append(
                f"本地 {local_uq_delta:+.4f} → 相对起点 `{b_lbl}` 隐藏 {base_hidden_delta:+.4f} 明显反转/缩水"
            )
        else:
            flags.append(f"本地 {local_uq_delta:+.4f} → 隐藏 {hidden_delta:+.4f} 明显反转/缩水")
        if ci_crosses_zero is True:
            flags.append("95% 置信区间跨零（单次样本不直接永久锁定过拟合陷阱，需显著或≥2次一致复现）")
        return VERDICT_LOCAL_TO_HIDDEN_ILLUSION, flags

    # Confirmed regression vs high-gain / mixed-signal trade-off veto
    using_base_groups = bool(base_hidden_delta is not None and base_groups and base_groups_reliable)
    suppress_unreliable_base_groups = bool(
        base_hidden_delta is not None and base_groups and not base_groups_reliable
    )
    eff_groups = (
        base_groups
        if using_base_groups
        else ({} if (suppress_unreliable_base_groups and non_inc_base_protected) else groups)
    )
    max_group_gain = max(eff_groups.values()) if eff_groups else (max(eff_task_deltas) if eff_task_deltas else 0.0)
    non_neg_or_ci_zero = hidden_delta >= 0.0 or (
        hidden_delta > -0.002 and (ci_crosses_zero is True or ci_crosses_zero is None)
    )
    if credible_veto and win_share >= 0.5 and (
        hidden_delta >= 0.005
        or (max_group_gain >= 0.01 and non_neg_or_ci_zero)
    ):
        flags.append(
            "触发单任务可信退化否决（存在显著正向分组增益且整体未明确退化，需条件/分组隔离）"
            if hidden_delta < 0.005
            else "触发单任务可信退化否决（高整体增益但存在退化子集，需条件/分组隔离）"
        )
        return VERDICT_TRADE_OFF_SPECIALIST, flags

    # Confirmed regression (tautology removed): fire on either practical magnitude (|reg_delta| >= 0.005)
    # OR unanimous statistically significant per-task regression (0/K wins, CI < 0, reg_delta <= -0.003,
    # eff_template_gain <= 0) so consistent -0.004 regressions are not dropped while noisy single-task dips stay safe.
    reg_delta = hidden_delta if unadopted_failed_loses_to_inc else attr_delta
    reg_win_share = win_share if unadopted_failed_loses_to_inc else eff_win_share
    reg_task_deltas = list(task_deltas) if unadopted_failed_loses_to_inc else eff_task_deltas
    has_practical_regression_mag = abs(reg_delta) >= 0.005
    has_consistent_ci_regression = bool(
        ci_crosses_zero is False
        and reg_delta <= -0.003
        and reg_win_share == 0.0
        and len(reg_task_deltas) >= 2
        and all(d < 0.0 for d in reg_task_deltas)
        and tpl_not_positive
    )
    ci_blocks_regression = (ci_crosses_zero is True) and not (credible_veto and tpl_not_positive)
    if (
        not tpl_scissors
        and not non_inc_base_protected
        and (has_practical_regression_mag or has_consistent_ci_regression)
        and (hidden_delta < 0.0 or base_hidden_delta is not None)
        and reg_delta < 0.0
        and not ci_blocks_regression
    ):
        if credible_veto:
            flags.append("触发单任务可信退化否决")
        elif has_consistent_ci_regression and not has_practical_regression_mag:
            flags.append(
                f"全任务一致退化（0/{len(reg_task_deltas)} 胜且 95% CI < 0，Δ={reg_delta:+.4f}）"
            )
        return VERDICT_CONFIRMED_REGRESSION, flags
    if not tpl_scissors and not non_inc_base_protected and reg_delta < 0.0 and (
        ci_blocks_regression or not (has_practical_regression_mag or has_consistent_ci_regression)
    ):
        if ci_crosses_zero is True:
            flags.append("95% 置信区间跨零（未触发有效模板退化否决，不判确认退化）")
        elif not has_practical_regression_mag:
            flags.append(f"隐藏期幅度 |Δ|={abs(reg_delta):.4f} < 0.005（噪声量级，不判确认退化）")

    # Site 2 (ceteris-paribus INEFFECTIVE_NOOP): when base_hidden_delta is available (base != incumbent),
    # trigger on abs(attr_delta) < 0.001 against actual base rather than requiring abs(hidden_delta) < 0.001
    # against an old incumbent.
    max_abs_task = max((abs(d) for d in eff_task_deltas), default=abs(attr_delta))
    noop_delta_ok = (
        abs(attr_delta) < 0.001
        if base_hidden_delta is not None
        else (abs(hidden_delta) < 0.001 and abs(attr_delta) < 0.001)
    )
    if noop_delta_ok and (
        (eff_err_corr is not None and eff_err_corr >= 0.998)
        or max_abs_task < 0.0005
    ):
        if eff_err_corr is not None and eff_err_corr >= 0.998:
            flags.append(f"err_corr={eff_err_corr:.4f} 近似恒等输出")
        if base_hidden_delta is not None and hidden_delta >= float(min_delta) - 1e-9:
            b_lbl = base_label or "非在任起点"
            flags.append(
                f"踏脚石增量空改（相对起点 `{b_lbl}` 增量 {base_hidden_delta:+.4f} ≈0，"
                f"但相对在任仍领先 {hidden_delta:+.4f} ≥ {float(min_delta):.3f}）"
            )
        return VERDICT_INEFFECTIVE_NOOP, flags

    # Trade-off specialist across horizons, task groups, or severe/inconsistent single-task regressions.
    # Avoid downgrading broad high-gain candidates (all horizons & groups positive, win_share >= 0.625,
    # no credible task veto, and only mild stochastic noise dips > -0.020) from CONFIRMED_MICRO_STEP.
    # When deterministic template_task_deltas are available AND (candidate is template_only OR incumbent
    # suffered a stochastic episode crash inc_eot < -0.02 on an outlier task), evaluate t_tradeoff and
    # g_tradeoff on deterministic template deltas instead of noisy stochastic episode deltas.
    clean_det_deltas = [
        float(d)
        for d in (template_task_deltas or ())
        if isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(float(d))
    ]
    use_det_tradeoff = bool(
        len(clean_det_deltas) >= 2 and (template_only or incumbent_stochastic_crash)
    )
    if use_det_tradeoff:
        tradeoff_task_deltas = clean_det_deltas
        tradeoff_mean_delta = float(sum(clean_det_deltas) / len(clean_det_deltas))
        tradeoff_win_share = float(sum(1 for d in clean_det_deltas if d > 0.0) / len(clean_det_deltas))
        tradeoff_groups = (
            template_groups
            if (not using_base_groups and template_groups)
            else eff_groups
        )
    else:
        tradeoff_task_deltas = list(task_deltas)
        tradeoff_mean_delta = hidden_delta
        tradeoff_win_share = win_share
        tradeoff_groups = eff_groups

    h_vals = list(horizons.values())
    suppress_inc_horizon_split = bool(
        non_inc_base_protected and eff_base_deficit is not None and eff_base_deficit < -0.001
    )
    h_tradeoff = (
        not suppress_inc_horizon_split
        and len(h_vals) >= 2
        and max(h_vals) >= 0.004
        and min(h_vals) <= -0.002
    )
    g_vals = list(tradeoff_groups.values())
    g_tradeoff = len(g_vals) >= 2 and (
        (max(g_vals) >= 0.003 and min(g_vals) <= -0.002)
        or (max(g_vals) >= 0.015 and min(g_vals) <= -0.001)
    )
    t_tradeoff = (
        len(tradeoff_task_deltas) >= 2
        and tradeoff_mean_delta >= 0.005
        and max(tradeoff_task_deltas) >= 0.015
        and (
            min(tradeoff_task_deltas) <= -0.020
            or (tradeoff_win_share < 0.625 and min(tradeoff_task_deltas) <= -0.005)
        )
    )
    if h_tradeoff or g_tradeoff or t_tradeoff:
        if h_tradeoff:
            best_h = max(horizons, key=horizons.__getitem__)
            worst_h = min(horizons, key=horizons.__getitem__)
            flags.append(
                f"时距分化（相对在任）：h={best_h} {horizons[best_h]:+.4f} vs h={worst_h} {horizons[worst_h]:+.4f}"
            )
        if g_tradeoff:
            best_g = max(tradeoff_groups, key=tradeoff_groups.__getitem__)
            worst_g = min(tradeoff_groups, key=tradeoff_groups.__getitem__)
            if using_base_groups:
                b_lbl = base_label or "非在任起点"
                scale_lbl = "·模板直评" if base_hidden_scale == "template" else ""
                ref_prefix = f"相对起点 `{b_lbl}`{scale_lbl}"
            elif use_det_tradeoff and template_groups:
                ref_prefix = "相对在任·模板直评"
            else:
                ref_prefix = "相对在任"
            flags.append(
                f"数据组分化（{ref_prefix}）："
                f"{best_g} {tradeoff_groups[best_g]:+.4f} vs {worst_g} {tradeoff_groups[worst_g]:+.4f}"
            )
        if t_tradeoff and not (h_tradeoff or g_tradeoff):
            t_ref = "相对在任·模板直评" if use_det_tradeoff else "相对在任"
            flags.append(
                f"任务分化（{t_ref}）：最佳 {max(tradeoff_task_deltas):+.4f} vs 最差 {min(tradeoff_task_deltas):+.4f}"
            )
        return VERDICT_TRADE_OFF_SPECIALIST, flags

    # Site 3 (ceteris-paribus CONFIRMED_MICRO_STEP, V27 noise-echo shutdown):
    # Require practical magnitude >= max(0.002, 0.4 * min_delta) on both hidden_delta and attr_delta,
    # consistent multi-task win share >= 0.625, AND statistical positive support (lower CI bound > 0, or
    # paired t/sign evidence beyond coin-flip noise when CI crosses zero due to FWER widening — NEVER
    # emitting CONFIRMED_MICRO_STEP / SUPPORT on tiny < 0.002 deltas or 5/8 coin-flip noise).
    eff_min_delta = finite_float(min_delta)
    eff_min_delta_pos = eff_min_delta if (eff_min_delta is not None and eff_min_delta > 0.0) else 0.005
    micro_floor = max(0.002, 0.4 * eff_min_delta_pos)
    local_ok = local_uq_delta is None or local_uq_delta >= -0.0005
    ci_strictly_pos = bool(
        (ci_lo is not None and ci_lo > 0.0)
        or (ci_lo is None and ci_crosses_zero is False and hidden_delta > 0.0)
    )
    stat_supported = ci_strictly_pos or (
        _paired_positive_support(eff_task_deltas)
        and (base_hidden_delta is None or _paired_positive_support(task_deltas))
    )
    is_genuine_positive_gain = (
        hidden_delta >= micro_floor - 1e-9
        and attr_delta >= micro_floor - 1e-9
        and win_share >= 0.625
        and eff_win_share >= 0.625
        and local_ok
        and stat_supported
    )
    is_safety_blocked_positive_gain = safety_hard_gate_rejected and local_ok and (
        is_genuine_positive_gain
        or (
            hidden_delta >= eff_min_delta_pos - 1e-9
            and attr_delta >= eff_min_delta_pos - 1e-9
            and win_share >= 0.625
            and eff_win_share >= 0.625
        )
        or (
            ci_strictly_pos
            and hidden_delta > 0.0
            and attr_delta > 0.0
            and win_share > 0.5
            and eff_win_share > 0.5
        )
    )
    if is_safety_blocked_positive_gain:
        flags.append(f"多任务正向增益但被硬门控拦截 ({decision_reason})，保留机制归因，需修复门控后复验")
        return VERDICT_HARD_GATE_BLOCKED_GAIN, flags
    if is_genuine_positive_gain:
        if hard_gate_rejected:
            flags.append(f"触发硬门控拒绝 ({decision_reason})，不可作为可叠加微步踏脚石")
            return VERDICT_INCONCLUSIVE_NOISE, flags
        flags.append("多任务一致正向且具统计支持，适合作为踏脚石叠加")
        return VERDICT_CONFIRMED_MICRO_STEP, flags

    return VERDICT_INCONCLUSIVE_NOISE, flags


def _check_expectations(
    spec: HypothesisSpec,
    *,
    hidden_delta: float,
    horizons: Mapping[int | str, float],
    groups: Mapping[str, float],
    local_uq_delta: float | None,
    template_gain: float | None = None,
    local_baseline_mismatch: bool = False,
    verdict: str = "",
    base_hidden_delta: float | None = None,
    base_template_delta: float | None = None,
    non_inc_base_protected: bool = False,
) -> dict[str, Any]:
    """Compare structured pre-test expectations against actual hidden outcomes (IDM Surprise)."""

    checked = 0
    matched = 0
    surprises: list[str] = []
    attr_delta = base_hidden_delta if base_hidden_delta is not None else hidden_delta

    def _matches(expected: str, actual: float) -> bool:
        if expected == "+":
            return actual > 0.0005
        if expected == "-":
            return actual < -0.0005
        if expected == "0":
            return abs(actual) <= 0.0015
        return True

    horizons_lower: dict[str, float] = {}
    for hk, hv in horizons.items():
        horizons_lower[str(hk).strip().lower()] = hv
        pk = _parse_horizon_key(hk)
        if pk is not None:
            horizons_lower.setdefault(str(pk).lower(), hv)
    for key, exp_dir in spec.expected_direction.items():
        if exp_dir not in ("+", "-", "0"):
            continue
        actual: float | None = None
        label = key
        norm_key = str(key).strip().lower()
        if norm_key in ("overall", "total", "mean"):
            actual = attr_delta
            label = "overall"
        elif key in horizons:
            actual = horizons[key]
            label = f"h={key}"
        elif norm_key in horizons_lower:
            actual = horizons_lower[norm_key]
            label = f"h={norm_key}"
        else:
            candidates = [norm_key]
            for pref in ("horizon=", "horizon_", "horizon", "h=", "h_", "h"):
                if norm_key.startswith(pref):
                    rest = norm_key[len(pref):].strip()
                    if rest:
                        candidates.append(rest)
            for cand_k in candidates:
                if cand_k in horizons_lower:
                    actual = horizons_lower[cand_k]
                    label = f"h={cand_k}"
                    break
                pk = _parse_horizon_key(cand_k)
                if pk is not None:
                    pk_str = str(pk).lower()
                    if pk in horizons:
                        actual = horizons[pk]
                        label = f"h={pk}"
                        break
                    if pk_str in horizons_lower:
                        actual = horizons_lower[pk_str]
                        label = f"h={pk_str}"
                        break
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

    eff_template_gain = base_template_delta if base_template_delta is not None else template_gain
    tpl_scissors = eff_template_gain is not None and round(eff_template_gain, 6) >= 0.005
    tpl_transferred_local = bool(
        local_uq_delta is not None
        and local_uq_delta > 0.0
        and eff_template_gain is not None
        and eff_template_gain > 0.002
        and eff_template_gain >= 0.5 * local_uq_delta
    )
    suppress_reversal = (
        tpl_scissors
        or tpl_transferred_local
        or non_inc_base_protected
        or (local_baseline_mismatch and verdict != VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
    )
    if (
        local_uq_delta is not None
        and local_uq_delta >= 0.003
        and attr_delta <= -0.001
        and not suppress_reversal
    ):
        surprises.append(f"本地→隐藏期符号反转（本地 {local_uq_delta:+.4f} vs 隐藏 {attr_delta:+.4f}）")
    return {"checked": checked, "matched": matched, "surprises": surprises}


def _match_screen_for_candidate(
    screens: Sequence[Mapping[str, Any]],
    *,
    generation: int,
    candidate_name: str,
    candidate_symbols: Sequence[str],
    candidate_mechs: Sequence[str],
    template_digest: str = "",
    relay_stage: int | None = None,
) -> Mapping[str, Any] | None:
    """Best-effort link from a round's candidate to its matching ``evolver_screen`` local pre/wf record."""

    gen_variants: list[tuple[int | None, Mapping[str, Any]]] = []
    for batch in screens:
        if int(batch.get("generation") or 0) != generation:
            continue
        b_stage_raw = batch.get("relay_stage")
        b_stage = (
            int(b_stage_raw)
            if isinstance(b_stage_raw, int) and not isinstance(b_stage_raw, bool)
            else None
        )
        for var in batch.get("variants") or ():
            if isinstance(var, Mapping) and var.get("status") == "ok":
                gen_variants.append((b_stage, var))
    if not gen_variants:
        return None
    cand_td = str(template_digest or "").strip()[:16]
    if cand_td:
        exact_matches = [
            (idx, b_stage, var)
            for idx, (b_stage, var) in enumerate(gen_variants)
            if str(var.get("template_digest") or "").strip()[:16] == cand_td
        ]
        if exact_matches:
            # Prefer matching relay_stage, then full scope over fast scope, then latest record
            exact_matches.sort(
                key=lambda item: (
                    1 if (relay_stage is not None and item[1] == relay_stage) else 0,
                    1 if item[2].get("scope") == "full" else 0,
                    item[0],
                )
            )
            return exact_matches[-1][2]
    sym_set = set(candidate_symbols)
    mech_set = set(candidate_mechs)
    best: tuple[float, Mapping[str, Any]] | None = None
    for b_stage, var in gen_variants:
        var_td = str(var.get("template_digest") or "").strip()[:16]
        if cand_td and var_td and var_td != cand_td:
            # Provably different templates: never fall back to name/symbol heuristic cross-matching
            continue
        if cand_td and not var_td:
            # Candidate has a known template_digest: never fall back to heuristic name/symbol matching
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
        if relay_stage is not None and b_stage == relay_stage:
            score += 0.4
        if score >= 1.5 and (best is None or score > best[0]):
            best = (score, var)
    return best[1] if best is not None else None


def _template_added_lines(changes: Sequence[Mapping[str, Any]]) -> set[str]:
    """Extract normalized added ``template/`` lines from a candidate's recorded diff patches."""

    lines: set[str] = set()
    for item in changes or ():
        if not isinstance(item, Mapping):
            continue
        path = str(item.get("path") or "")
        if not path.startswith("template/"):
            continue
        patch = str(item.get("patch") or "")
        for raw in patch.splitlines():
            if raw.startswith("+") and not raw.startswith("+++"):
                stripped = raw[1:].strip()
                if stripped and not stripped.startswith("#"):
                    lines.add(f"{path}:{stripped}")
    return lines


def _infer_prior_base_candidate(
    *,
    generation: int,
    digest_id: str,
    parent_digest: str,
    spec_base: str,
    cand_tpl_lines: set[str],
    prior_candidates: Sequence[tuple[int, str, str, str, set[str]]],
    parent_generation: int = 0,
    parent_is_adopted: bool = False,
) -> tuple[str, str] | None:
    """Auto-infer a prior stepping-stone / frontier base when copied without ``reset_candidate``.

    When ``parent_is_adopted`` is True, line-overlap inference only considers post-parent stepping stones
    (``prev_gen > parent_generation``): a candidate whose diff against an adopted ``parent`` contains
    lines from an older pre-parent branch (``prev_gen <= parent_generation``) is a crossover child that
    merged donor lines into ``parent``, NOT a copy of that older branch replacing ``parent``.
    """

    clean_spec_base = str(spec_base or "").strip()
    if clean_spec_base and clean_spec_base.lower() not in ("incumbent", "seed"):
        for prev_gen, prev_lbl, prev_origin, prev_dig, _ in reversed(prior_candidates):
            if prev_gen >= generation or not prev_dig or prev_dig in (digest_id, parent_digest):
                continue
            if clean_spec_base in (prev_lbl, prev_origin):
                return prev_lbl, prev_dig

    if len(cand_tpl_lines) < 15:
        return None
    best_match: tuple[tuple[float, float, int], str, str] | None = None
    for prev_gen, prev_lbl, _prev_origin, prev_dig, prev_lines in prior_candidates:
        if prev_gen >= generation or not prev_dig or prev_dig in (digest_id, parent_digest):
            continue
        if parent_is_adopted and prev_gen <= parent_generation:
            continue
        if len(prev_lines) < 15:
            continue
        shared = len(cand_tpl_lines & prev_lines)
        if shared < 12:
            continue
        containment = shared / len(prev_lines)
        union = len(cand_tpl_lines | prev_lines)
        jaccard = (shared / union) if union > 0 else 0.0
        if containment >= 0.65 and (jaccard >= 0.40 or containment >= 0.75):
            rank = (containment, jaccard, prev_gen)
            if best_match is None or rank > best_match[0]:
                best_match = (rank, prev_lbl, prev_dig)
    if best_match is None:
        return None
    return best_match[1], best_match[2]


def _infer_crossover_donors(
    *,
    generation: int,
    digest_id: str,
    parent_digest: str,
    cand_tpl_lines: set[str],
    prior_candidates: Sequence[tuple[int, str, str, str, set[str]]],
    parent_generation: int,
    parent_is_adopted: bool,
) -> list[str]:
    """Identify secondary pre-parent crossover donor digests whose template lines were merged into ``parent``."""

    if not parent_is_adopted or len(cand_tpl_lines) < 15:
        return []
    donors: list[tuple[tuple[float, float, int], str]] = []
    for prev_gen, _prev_lbl, _prev_origin, prev_dig, prev_lines in prior_candidates:
        if prev_gen >= generation or prev_gen > parent_generation:
            continue
        if not prev_dig or prev_dig in (digest_id, parent_digest) or len(prev_lines) < 15:
            continue
        shared = len(cand_tpl_lines & prev_lines)
        if shared < 12:
            continue
        containment = shared / len(prev_lines)
        union = len(cand_tpl_lines | prev_lines)
        jaccard = (shared / union) if union > 0 else 0.0
        if containment >= 0.65 and (jaccard >= 0.40 or containment >= 0.75):
            donors.append(((containment, jaccard, prev_gen), prev_dig))
    donors.sort(key=lambda item: item[0], reverse=True)
    seen: set[str] = set()
    ordered: list[str] = []
    for _, dig in donors:
        if dig not in seen:
            seen.add(dig)
            ordered.append(dig)
    return ordered


def _ingest_container_hidden_scores(
    container: Mapping[str, Any],
    *,
    tpl_map: dict[str, dict[str, float]],
    llm_ep_map: dict[str, dict[str, float]],
    dec_map: dict[str, dict[str, float]],
    llm_rep_map: dict[str, dict[str, int]] | None = None,
) -> None:
    """Ingest per-digest template-direct and episode hidden scores (+ replicate counts) from one round/stage."""

    from ..episodes.judge import score_usable

    tattr_tpl_set: set[tuple[str, str]] = set()
    tattr_ep_set: set[tuple[str, str]] = set()
    tattr = container.get("template_attribution")
    if isinstance(tattr, Mapping):
        for arm in (tattr.get("arms") or {}).values():
            if not isinstance(arm, Mapping):
                continue
            h_dig = str(arm.get("harness") or "")
            if not h_dig:
                continue
            for tid, row in (arm.get("tasks") or {}).items():
                if not isinstance(row, Mapping):
                    continue
                tid_s = str(tid)
                tpl_obj = row.get("template") if isinstance(row.get("template"), Mapping) else {}
                if tpl_obj.get("status") == "ok" and (tsc := finite_float(tpl_obj.get("score"))) is not None:
                    tpl_map.setdefault(h_dig, {})[tid_s] = tsc
                    tattr_tpl_set.add((h_dig, tid_s))
                if (esc := finite_float(row.get("episode_mean"))) is not None:
                    llm_ep_map.setdefault(h_dig, {})[tid_s] = esc
                    tattr_ep_set.add((h_dig, tid_s))
                    if llm_rep_map is not None:
                        ep_cnt = row.get("episode_count")
                        if isinstance(ep_cnt, int) and not isinstance(ep_cnt, bool) and ep_cnt > 0:
                            cur_c = llm_rep_map.setdefault(h_dig, {}).get(tid_s, 0)
                            llm_rep_map[h_dig][tid_s] = max(cur_c, ep_cnt)

    ft_vals: dict[tuple[str, str], list[float]] = {}
    start_vals: dict[tuple[str, str], list[float]] = {}
    llm_vals: dict[tuple[str, str], list[float]] = {}
    ft_digests: set[str] = set()
    llm_digests: set[str] = set()
    for ep in container.get("episodes") or ():
        if not isinstance(ep, Mapping):
            continue
        st = str(ep.get("status") or "")
        if st and st not in ("finished", "timeout", "tool_loop_aborted"):
            continue
        if not score_usable(ep.get("score_status"), ep.get("score_rejudged")):
            continue
        h_dig = str(ep.get("harness") or "")
        tid_s = str(ep.get("task") or "")
        sc = finite_float(ep.get("score"))
        if not h_dig or not tid_s or sc is None:
            continue
        if ep.get("fast_track"):
            ft_digests.add(h_dig)
            ft_vals.setdefault((h_dig, tid_s), []).append(sc)
        else:
            llm_digests.add(h_dig)
            llm_vals.setdefault((h_dig, tid_s), []).append(sc)
            if ep.get("scored_start"):
                start_vals.setdefault((h_dig, tid_s), []).append(sc)

    for (h_dig, tid_s), vs in ft_vals.items():
        if (h_dig, tid_s) not in tattr_tpl_set:
            tpl_map.setdefault(h_dig, {})[tid_s] = float(sum(vs) / len(vs))
    for (h_dig, tid_s), vs in start_vals.items():
        if (h_dig, tid_s) not in tattr_tpl_set and (h_dig, tid_s) not in ft_vals:
            tpl_map.setdefault(h_dig, {}).setdefault(tid_s, float(sum(vs) / len(vs)))
    for (h_dig, tid_s), vs in llm_vals.items():
        if (h_dig, tid_s) not in tattr_ep_set:
            llm_ep_map.setdefault(h_dig, {})[tid_s] = float(sum(vs) / len(vs))
        if llm_rep_map is not None:
            cur_c = llm_rep_map.setdefault(h_dig, {}).get(tid_s, 0)
            llm_rep_map[h_dig][tid_s] = max(cur_c, len(vs))

    ft_only_digests = ft_digests - llm_digests
    container_inc = str(container.get("incumbent") or "")
    for cand in container.get("candidates") or ():
        if not isinstance(cand, Mapping):
            continue
        c_dig = str(cand.get("digest") or "")
        inline_tpl = cand.get("template_scores")
        if c_dig and isinstance(inline_tpl, Mapping):
            for tid, raw in inline_tpl.items():
                if (tsc := finite_float(raw)) is not None:
                    tpl_map.setdefault(c_dig, {}).setdefault(str(tid), tsc)
        dec = cand.get("decision")
        if not isinstance(dec, Mapping):
            continue
        c_is_ft = bool(cand.get("fast_track") or container.get("fast_track") or (c_dig and c_dig in ft_only_digests))
        c_has_llm = bool(c_dig and c_dig in llm_digests)
        c_par = str(cand.get("parent") or container_inc)
        par_is_ft = bool(container.get("fast_track") or (c_par and c_par in ft_only_digests))
        par_has_llm = bool(c_par and c_par in llm_digests)
        for item in dec.get("tasks") or ():
            if not isinstance(item, Mapping):
                continue
            tid_s = str(item.get("task") or "")
            if not tid_s:
                continue
            if c_dig and (cv := finite_float(item.get("candidate"))) is not None:
                dec_map.setdefault(c_dig, {})[tid_s] = cv
                if c_is_ft and (c_dig, tid_s) not in tattr_tpl_set:
                    tpl_map.setdefault(c_dig, {}).setdefault(tid_s, cv)
                elif c_has_llm and (c_dig, tid_s) not in tattr_ep_set:
                    llm_ep_map.setdefault(c_dig, {})[tid_s] = cv
            if c_par and (iv := finite_float(item.get("incumbent"))) is not None:
                dec_map.setdefault(c_par, {})[tid_s] = iv
                if par_is_ft and (c_par, tid_s) not in tattr_tpl_set:
                    tpl_map.setdefault(c_par, {}).setdefault(tid_s, iv)
                elif par_has_llm and (c_par, tid_s) not in tattr_ep_set:
                    llm_ep_map.setdefault(c_par, {})[tid_s] = iv


def _paired_task_mean_diff(
    cand_map: Mapping[str, float],
    base_map: Mapping[str, float],
    inc_map: Mapping[str, float],
    *,
    expected_tasks: int = 0,
) -> tuple[float, float, float | None, dict[str, float]] | None:
    """Return ``(base_mean, cand_minus_base, inc_mean_or_None, task_diffs)`` on paired tasks."""

    shared = [t for t in cand_map if t in base_map]
    if not shared:
        return None
    min_req = max(1, (expected_tasks + 1) // 2) if expected_tasks > 0 else 1
    if len(shared) < min_req:
        return None
    c_mean = float(sum(cand_map[t] for t in shared) / len(shared))
    b_mean = float(sum(base_map[t] for t in shared) / len(shared))
    inc_shared = [t for t in shared if t in inc_map]
    i_mean = float(sum(inc_map[t] for t in inc_shared) / len(inc_shared)) if len(inc_shared) == len(shared) else None
    diffs = {t: float(cand_map[t] - base_map[t]) for t in shared}
    return b_mean, c_mean - b_mean, i_mean, diffs


def _resolve_base_hidden_comparison(
    round_: Mapping[str, Any],
    cand: Mapping[str, Any],
    *,
    name: str,
    digest_id: str,
    base_digest: str,
    tasks_list: Sequence[Any],
    tpl_map: Mapping[str, Mapping[str, float]],
    llm_ep_map: Mapping[str, Mapping[str, float]],
    dec_map: Mapping[str, Mapping[str, float]],
    local_baseline_mismatch: bool,
    task_groups: Mapping[str, str] | None = None,
    llm_rep_map: Mapping[str, Mapping[str, int]] | None = None,
) -> dict[str, Any]:
    """Compute scale-matched ceteris paribus hidden comparison against a non-incumbent ``base_digest``.

    V27 P0-2 invariant: when ``base_digest`` only has noisy ``R=1`` relay episodes (``min_reps < 2``)
    and deterministic zero-variance ``tpl_pair`` exists, ALWAYS prefer ``tpl_pair`` (scale ``"template"``)
    over ``R=1`` episode noise so relay variance never flips domain trade-off signs in the Playbook.
    """

    cand_dec: dict[str, float] = {}
    inc_dec: dict[str, float] = {}
    for item in tasks_list:
        if not isinstance(item, Mapping):
            continue
        tid_s = str(item.get("task") or "")
        if not tid_s:
            continue
        if (cv := finite_float(item.get("candidate"))) is not None:
            cand_dec[tid_s] = cv
        if (iv := finite_float(item.get("incumbent"))) is not None:
            inc_dec[tid_s] = iv

    cand_tattr_tpl: dict[str, float] = {}
    cand_tattr_ep: dict[str, float] = {}
    cand_tattr_reps: dict[str, int] = {}
    inc_tattr_tpl: dict[str, float] = {}
    inc_tattr_ep: dict[str, float] = {}
    tattr = round_.get("template_attribution")
    if isinstance(tattr, Mapping) and isinstance(tattr.get("arms"), Mapping):
        arms = tattr["arms"]
        inc_arm = arms.get("incumbent")
        cand_arm = arms.get(name) if name else None
        if not isinstance(cand_arm, Mapping) and digest_id:
            for arm_lbl, arm_val in arms.items():
                if (
                    arm_lbl != "incumbent"
                    and isinstance(arm_val, Mapping)
                    and str(arm_val.get("harness") or "") == digest_id
                ):
                    cand_arm = arm_val
                    break
        for is_cand, arm_obj, tpl_dst, ep_dst in (
            (True, cand_arm, cand_tattr_tpl, cand_tattr_ep),
            (False, inc_arm, inc_tattr_tpl, inc_tattr_ep),
        ):
            if not isinstance(arm_obj, Mapping):
                continue
            for tid, row in (arm_obj.get("tasks") or {}).items():
                if not isinstance(row, Mapping):
                    continue
                tid_s = str(tid)
                tpl_obj = row.get("template") if isinstance(row.get("template"), Mapping) else {}
                if tpl_obj.get("status") == "ok" and (tsc := finite_float(tpl_obj.get("score"))) is not None:
                    tpl_dst[tid_s] = tsc
                if (esc := finite_float(row.get("episode_mean"))) is not None:
                    ep_dst[tid_s] = esc
                    if is_cand:
                        ep_cnt = row.get("episode_count")
                        if isinstance(ep_cnt, int) and not isinstance(ep_cnt, bool) and ep_cnt > 0:
                            cand_tattr_reps[tid_s] = ep_cnt

    cand_eps = [
        ep
        for ep in (round_.get("episodes") or ())
        if isinstance(ep, Mapping)
        and ep.get("role") == "candidate"
        and ((name and ep.get("candidate") == name) or (digest_id and ep.get("harness") == digest_id))
    ]
    cand_is_ft = bool(
        cand.get("fast_track")
        or round_.get("fast_track")
        or (cand_eps and all(ep.get("fast_track") for ep in cand_eps))
    )
    cand_has_llm = bool(cand_eps and any(not ep.get("fast_track") for ep in cand_eps))
    cand_ep_reps: dict[str, int] = dict(cand_tattr_reps)
    ep_task_counts: dict[str, int] = {}
    for ep in cand_eps:
        if ep.get("fast_track"):
            continue
        tid_e = str(ep.get("task") or "")
        if tid_e:
            ep_task_counts[tid_e] = ep_task_counts.get(tid_e, 0) + 1
    for tid_e, cnt_e in ep_task_counts.items():
        cand_ep_reps[tid_e] = max(cand_ep_reps.get(tid_e, 0), cnt_e)

    inline_tpl: dict[str, float] = {}
    if isinstance(cand.get("template_scores"), Mapping):
        for tid, raw in cand["template_scores"].items():
            if (tsc := finite_float(raw)) is not None:
                inline_tpl[str(tid)] = tsc

    cand_tpl = cand_tattr_tpl or (cand_dec if cand_is_ft else inline_tpl)
    inc_tpl = inc_tattr_tpl or (inc_dec if cand_is_ft else {})
    cand_llm = (
        cand_dec
        if (cand_dec and not cand_is_ft and (cand_has_llm or cand_tattr_ep))
        else cand_tattr_ep
    )
    inc_llm = (
        inc_dec
        if (inc_dec and not cand_is_ft and (cand_has_llm or inc_tattr_ep))
        else inc_tattr_ep
    )

    base_tpl = tpl_map.get(base_digest) or {}
    base_llm = llm_ep_map.get(base_digest) or {}
    base_dec = dec_map.get(base_digest) or {}
    base_reps_by_task = (llm_rep_map or {}).get(base_digest) or {}

    def _min_reps_over(tasks: Iterable[str], rep_counts: Mapping[str, int]) -> int | None:
        counts = [int(rep_counts[t]) for t in tasks if t in rep_counts and int(rep_counts[t]) > 0]
        return min(counts) if counts else None

    tpl_pair = (
        _paired_task_mean_diff(cand_tpl, base_tpl, inc_tpl, expected_tasks=len(cand_tpl))
        if (cand_tpl and base_tpl)
        else None
    )
    ep_pair = (
        _paired_task_mean_diff(cand_llm, base_llm, inc_llm, expected_tasks=len(cand_llm))
        if (cand_llm and base_llm)
        else None
    )
    base_ep_min_reps = (
        _min_reps_over(ep_pair[3].keys(), base_reps_by_task) if ep_pair is not None else None
    )
    base_ep_low_reps = base_ep_min_reps is not None and base_ep_min_reps < 2

    chosen: tuple[float, float, float | None, dict[str, float]] | None = None
    scale = ""
    if cand_is_ft:
        if tpl_pair is not None:
            chosen, scale = tpl_pair, "template"
        elif cand_dec and base_dec and not base_llm:
            chosen = _paired_task_mean_diff(cand_dec, base_dec, inc_dec, expected_tasks=len(cand_dec))
            scale = "template" if chosen is not None else ""
    elif cand_llm:
        # P0-2: Never subtract noisy R=1 relay base episodes from final-round episodes when
        # zero-variance deterministic tpl_pair is available!
        if base_ep_low_reps and tpl_pair is not None:
            chosen, scale = tpl_pair, "template"
        elif ep_pair is not None:
            chosen, scale = ep_pair, "episode"
        if chosen is None and tpl_pair is not None:
            # Candidate ran LLM episodes with template_attribution while base only ran fast-track templates:
            # compare strictly on the matching template-direct scale.
            chosen, scale = tpl_pair, "template"
        if chosen is None and cand_dec and base_dec:
            base_dec_mean = float(sum(base_dec.values()) / len(base_dec))
            if (base_digest not in tpl_map) or (not local_baseline_mismatch and base_dec_mean > 0.05):
                chosen = _paired_task_mean_diff(cand_dec, base_dec, inc_dec, expected_tasks=len(cand_dec))
                scale = "episode" if chosen is not None else ""
    else:
        if cand_dec and base_dec:
            chosen = _paired_task_mean_diff(cand_dec, base_dec, inc_dec, expected_tasks=len(cand_dec))
            scale = "episode" if chosen is not None else ""
        elif tpl_pair is not None:
            chosen, scale = tpl_pair, "template"

    if chosen is None:
        return {}
    base_mean, base_delta, inc_ref_mean, task_diffs = chosen
    base_deficit = (base_mean - inc_ref_mean) if inc_ref_mean is not None else None
    g_buckets: dict[str, list[float]] = {}
    for tid, dv in task_diffs.items():
        grp = _infer_task_group(tid, task_groups)
        g_buckets.setdefault(grp, []).append(dv)
    base_groups = (
        {g: round(float(sum(vs) / len(vs)), 4) for g, vs in sorted(g_buckets.items()) if vs}
        if len(g_buckets) >= 1
        else {}
    )
    base_task_deltas = [round(v, 6) for v in task_diffs.values()]
    base_win_share = (
        round(sum(1 for v in task_diffs.values() if v > 0.0) / len(task_diffs), 4)
        if task_diffs
        else None
    )
    if scale == "template":
        base_groups_reliable = True
        eff_min_reps: int | None = None
    else:
        b_min = _min_reps_over(task_diffs.keys(), base_reps_by_task)
        c_min = _min_reps_over(task_diffs.keys(), cand_ep_reps)
        known_mins = [r for r in (b_min, c_min) if r is not None]
        eff_min_reps = min(known_mins) if known_mins else None
        base_groups_reliable = not (
            (b_min is not None and b_min < 2) or (c_min is not None and c_min < 2)
        )
    out: dict[str, Any] = {
        "base_hidden_mean": base_mean,
        "base_hidden_delta": base_delta,
        "base_hidden_scale": scale,
        "base_groups": base_groups,
        "base_groups_reliable": base_groups_reliable,
        **({"base_min_reps": eff_min_reps} if eff_min_reps is not None else {}),
        "base_task_deltas": base_task_deltas,
        **({"base_win_share": base_win_share} if base_win_share is not None else {}),
    }
    if base_deficit is not None:
        out["base_deficit"] = base_deficit
    if tpl_pair is not None:
        out["base_template_delta"] = tpl_pair[1]
    return out


def _hidden_episodes_used_mode_b(round_: Mapping[str, Any], cand_name: str, digest_id: str) -> bool:
    """True when hidden-stage episodes for this candidate recorded live Mode B tool execution."""

    for ep in round_.get("episodes") or ():
        if not isinstance(ep, Mapping):
            continue
        if (cand_name and ep.get("candidate") == cand_name) or (digest_id and ep.get("harness") == digest_id):
            sec = finite_float(ep.get("model_tool_seconds")) or 0.0
            hits = int(ep.get("model_cache_hits") or 0)
            misses = int(ep.get("model_cache_misses") or 0)
            if sec > 0.0 or hits > 0 or misses > 0:
                return True
    return False


def build_attribution_records(
    view: Mapping[str, Any],
    *,
    task_groups: Mapping[str, str] | None = None,
    diversity: Mapping[str, Any] | None = None,
    harness_templates: Mapping[str, Path] | None = None,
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
    # Ingest preserved historical pairwise err_corr for superseded incumbents & non-incumbent bases
    for raw_k, raw_v in ((diversity or {}).get("historical_err_corr") or {}).items():
        if isinstance(raw_k, str) and "|" in raw_k:
            pa, _, pb = raw_k.partition("|")
            cv = finite_float(raw_v)
            if pa and pb and cv is not None:
                pairwise_corr.setdefault((min(pa, pb), max(pa, pb)), cv)
    seed_dig = str((view.get("seed") or {}).get("digest") or "")
    view_inc = str(view.get("incumbent") or "")
    screens = view.get("screens") or ()
    all_model_artifacts = tuple(
        item for item in (view.get("model_artifacts") or ()) if isinstance(item, Mapping)
    )
    records: list[dict[str, Any]] = []
    prior_candidates: list[tuple[int, str, str, str, set[str]]] = []
    adopted_gen_by_digest: dict[str, int] = {}
    tpl_tasks_by_digest: dict[str, dict[str, float]] = {}
    llm_ep_tasks_by_digest: dict[str, dict[str, float]] = {}
    llm_rep_counts_by_digest: dict[str, dict[str, int]] = {}
    dec_tasks_by_digest: dict[str, dict[str, float]] = {}
    view_cfg = view.get("config") if isinstance(view.get("config"), Mapping) else {}
    view_min_delta = finite_float(view_cfg.get("min_delta")) or 0.005

    for round_ in _completed_rounds(view):
        gen = int(round_.get("generation") or 0)
        if gen <= 0:
            _ingest_container_hidden_scores(
                round_,
                tpl_map=tpl_tasks_by_digest,
                llm_ep_map=llm_ep_tasks_by_digest,
                dec_map=dec_tasks_by_digest,
                llm_rep_map=llm_rep_counts_by_digest,
            )
            continue
        for st in round_.get("relay_stages") or ():
            if isinstance(st, Mapping):
                _ingest_container_hidden_scores(
                    st,
                    tpl_map=tpl_tasks_by_digest,
                    llm_ep_map=llm_ep_tasks_by_digest,
                    dec_map=dec_tasks_by_digest,
                    llm_rep_map=llm_rep_counts_by_digest,
                )
        round_inc = str(round_.get("incumbent") or "")
        if round_inc and round_inc != seed_dig and gen > 1 and round_inc not in adopted_gen_by_digest:
            adopted_gen_by_digest[round_inc] = max(1, gen - 1)
        gen_screened_variants: set[str] = {
            str(var.get("name") or "").strip()
            for batch in screens
            if isinstance(batch, Mapping) and int(batch.get("generation") or 0) == gen
            for var in (batch.get("variants") or ())
            if isinstance(var, Mapping) and var.get("status") == "ok" and str(var.get("name") or "").strip()
        }
        for batch in round_.get("screens") or ():
            if isinstance(batch, Mapping) and int(batch.get("generation") or gen) == gen:
                for var in batch.get("variants") or ():
                    if isinstance(var, Mapping) and var.get("status") == "ok" and str(var.get("name") or "").strip():
                        gen_screened_variants.add(str(var["name"]).strip())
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
            relay_origin = cand.get("relay_origin") if isinstance(cand.get("relay_origin"), Mapping) else {}
            origin_label = str(
                cand.get("origin_label")
                or relay_origin.get("label")
                or relay_origin.get("name")
                or cand.get("label")
                or label
            ).strip()
            digest_id = str(cand.get("digest") or "")
            base_obj = cand.get("base") if isinstance(cand.get("base"), Mapping) else {}
            beam_parent_dig = str(cand.get("beam_parent") or "")
            beam_parent_lbl = str(cand.get("beam_parent_label") or "")
            resolved_origin_dig, origin_src = resolve_candidate_origin(
                cand, round_incumbent=round_inc
            )
            parent_digest = str(cand.get("parent") or round_inc)
            if resolved_origin_dig and resolved_origin_dig != parent_digest:
                base_digest = resolved_origin_dig
                if origin_src == "base":
                    base_label = str(base_obj.get("label") or resolved_origin_dig[:12])
                elif origin_src == "beam_parent":
                    base_label = beam_parent_lbl or resolved_origin_dig[:12]
                else:
                    base_label = str(base_obj.get("label") or resolved_origin_dig[:12])
            else:
                base_label = str(base_obj.get("label") or "incumbent")
                base_digest = parent_digest
            parent_is_adopted = bool(
                parent_digest and parent_digest != seed_dig and parent_digest in adopted_gen_by_digest
            )
            parent_generation = adopted_gen_by_digest.get(parent_digest, 0)

            proposal = str(cand.get("proposal") or "")
            summary = str(cand.get("summary") or "")
            changes = cand.get("changes") or ()
            cand_tpl_lines = _template_added_lines(changes)
            hyp_raw = cand.get("hypothesis")
            spec = (
                HypothesisSpec.from_mapping(hyp_raw)
                if isinstance(hyp_raw, (Mapping, HypothesisSpec))
                else parse_hypothesis(proposal)
            )
            base_inferred = False
            crossover_donors: list[str] = []
            if not base_obj.get("digest") and not (beam_parent_dig and beam_parent_dig != round_inc):
                inferred = _infer_prior_base_candidate(
                    generation=gen,
                    digest_id=digest_id,
                    parent_digest=parent_digest,
                    spec_base=spec.base,
                    cand_tpl_lines=cand_tpl_lines,
                    prior_candidates=prior_candidates,
                    parent_generation=parent_generation,
                    parent_is_adopted=parent_is_adopted,
                )
                if inferred is not None:
                    base_label, base_digest = inferred
                    base_inferred = True
                elif parent_is_adopted:
                    crossover_donors = _infer_crossover_donors(
                        generation=gen,
                        digest_id=digest_id,
                        parent_digest=parent_digest,
                        cand_tpl_lines=cand_tpl_lines,
                        prior_candidates=prior_candidates,
                        parent_generation=parent_generation,
                        parent_is_adopted=parent_is_adopted,
                    )
            round_artifacts = tuple(
                item for item in (round_.get("model_artifacts") or ()) if isinstance(item, Mapping)
            )
            cand_smoke_rep = cand.get("smoke") if isinstance(cand.get("smoke"), Mapping) else None
            if (
                cand_smoke_rep is not None
                and _has_zero_model_tool_telemetry(cand_smoke_rep)
                and _hidden_episodes_used_mode_b(round_, name, digest_id)
            ):
                # Do not let an errored/zero local smoke strip Mode B tags when hidden episodes ran Mode B.
                cand_smoke_rep = None
            cand_tpl_dir = (harness_templates or {}).get(digest_id) if digest_id else None
            base_tpl_dir = (
                (harness_templates or {}).get(base_digest)
                if (base_digest and base_digest != digest_id)
                else ((harness_templates or {}).get(parent_digest) if parent_digest else None)
            )
            profile = extract_change_profile(
                changes,
                summary=summary,
                proposal=proposal,
                hypothesis=spec,
                screened_variants=gen_screened_variants,
                model_artifacts=(*all_model_artifacts, *round_artifacts),
                template_dir=cand_tpl_dir,
                base_template_dir=base_tpl_dir,
                runtime_reports=cand_smoke_rep,
            )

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
            cand_tpl_digest = str(cand.get("template_digest") or smoke_m.get("template_digest") or "").strip()[:16]
            cand_rstage_raw = cand.get("relay_stage")
            cand_rstage = (
                int(cand_rstage_raw)
                if isinstance(cand_rstage_raw, int) and not isinstance(cand_rstage_raw, bool)
                else None
            )
            matched_screen = (
                _match_screen_for_candidate(
                    screens,
                    generation=gen,
                    candidate_name=name,
                    candidate_symbols=profile["changed_symbols"],
                    candidate_mechs=profile["mechanism_tags"],
                    template_digest=cand_tpl_digest,
                    relay_stage=cand_rstage,
                )
                if profile["is_template_change"] and not profile["is_prose_only"]
                else None
            )
            screen_unmatched = bool(
                profile["is_template_change"]
                and not profile["is_prose_only"]
                and (matched_screen is None or str(matched_screen.get("scope") or "") != "full")
            )
            local_uq = finite_float(smoke_m.get("local_uq_delta"))
            if local_uq is None and matched_screen is not None:
                ms_tids = matched_screen.get("task_ids")
                fast_strict_subset = bool(
                    str(matched_screen.get("scope") or "") == "fast"
                    and isinstance(ms_tids, (list, tuple))
                    and 0 < len(ms_tids) < total_tasks
                )
                if not fast_strict_subset:
                    local_uq = finite_float(matched_screen.get("gain"))
            local_cand_mean = finite_float(smoke_m.get("local_cand_mean"))
            local_inc_mean = finite_float(smoke_m.get("local_incumbent_mean"))
            if (local_cand_mean is None or local_inc_mean is None) and matched_screen is not None:
                sc_mean = finite_float(matched_screen.get("mean"))
                sc_gain = finite_float(matched_screen.get("gain"))
                if sc_mean is not None and sc_gain is not None:
                    local_cand_mean = sc_mean
                    local_inc_mean = sc_mean - sc_gain
            hidden_inc_vals = [
                v for item in tasks_list
                if isinstance(item, Mapping) and (v := finite_float(item.get("incumbent"))) is not None
            ]
            hidden_cand_vals = [
                v for item in tasks_list
                if isinstance(item, Mapping) and (v := finite_float(item.get("candidate"))) is not None
            ]
            hidden_inc_mean = (sum(hidden_inc_vals) / len(hidden_inc_vals)) if hidden_inc_vals else None
            hidden_cand_mean = (sum(hidden_cand_vals) / len(hidden_cand_vals)) if hidden_cand_vals else None
            local_baseline_mismatch = bool(
                local_inc_mean is not None
                and hidden_inc_mean is not None
                and local_inc_mean <= 0.05
                and (hidden_inc_mean - local_inc_mean) >= 0.05
            )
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

            passed_gate = bool(decision.get("adopted"))
            pareto_structural_pass = bool(
                str(reason or "").strip().lower() in PARETO_STRUCTURAL_REASONS
                or decision.get("pareto_modularize_adopted")
                or decision.get("pareto_speedup_adopted")
                or decision.get("pareto_probe_repair_adopted")
            )
            adopted = (cand.get("status") == "adopted") or (
                bool(round_.get("finished")) and bool(name) and round_.get("adopted") == name
            )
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
            early_pruned = reason == "pruned_after_replicate_0"
            timeout_contaminated, jto_count, cand_ep_total = candidate_judge_timeout_info(round_, cand)
            template_gain = _extract_candidate_template_gain(round_, cand, name=name, digest_id=digest_id)
            tattr_tradeoff = _extract_template_attribution_tradeoff_context(
                round_,
                cand,
                name=name,
                digest_id=digest_id,
                task_groups=task_groups,
            )
            cand_changed_paths = [
                str(ch.get("path") or "")
                for ch in changes
                if isinstance(ch, Mapping) and str(ch.get("path") or "")
            ]
            cand_template_only = (
                bool(cand.get("template_only"))
                or bool(cand.get("trivial_doc_edit"))
                or (
                    bool(profile["is_template_change"])
                    and not bool(profile["is_prose_only"])
                    and bool(cand_changed_paths)
                    and all(p.startswith("template/") or p == "harness.toml" for p in cand_changed_paths)
                )
            )
            tpl_task_deltas_list = list(tattr_tradeoff["template_task_deltas"].values())
            tpl_groups_map = tattr_tradeoff["template_groups"]
            inc_stochastic_crash = bool(tattr_tradeoff["incumbent_stochastic_crash"])
            base_cmp = (
                _resolve_base_hidden_comparison(
                    round_,
                    cand,
                    name=name,
                    digest_id=digest_id,
                    base_digest=base_digest,
                    tasks_list=tasks_list,
                    tpl_map=tpl_tasks_by_digest,
                    llm_ep_map=llm_ep_tasks_by_digest,
                    dec_map=dec_tasks_by_digest,
                    local_baseline_mismatch=local_baseline_mismatch,
                    task_groups=task_groups,
                    llm_rep_map=llm_rep_counts_by_digest,
                )
                if (base_digest and base_digest != round_inc and base_digest != digest_id)
                else {}
            )
            base_hidden_mean = finite_float(base_cmp.get("base_hidden_mean"))
            base_hidden_delta = finite_float(base_cmp.get("base_hidden_delta"))
            base_deficit = finite_float(base_cmp.get("base_deficit"))
            base_hidden_scale = str(base_cmp.get("base_hidden_scale") or "")
            base_template_delta = finite_float(base_cmp.get("base_template_delta"))
            base_groups = base_cmp.get("base_groups") if isinstance(base_cmp.get("base_groups"), Mapping) else {}
            base_groups_reliable = bool(base_cmp.get("base_groups_reliable", True))
            base_min_reps = base_cmp.get("base_min_reps")
            base_win_share = finite_float(base_cmp.get("base_win_share"))
            base_task_deltas = (
                [v for raw in (base_cmp.get("base_task_deltas") or ()) if (v := finite_float(raw)) is not None]
                if base_cmp
                else []
            )
            base_err_corr: float | None = None
            if base_digest and digest_id and base_digest != digest_id and base_digest != round_inc:
                base_err_corr = pairwise_corr.get((min(base_digest, digest_id), max(base_digest, digest_id)))
                if base_err_corr is None and view_inc and base_digest == view_inc:
                    base_err_corr = finite_float(err_vs_inc.get(digest_id))
            eff_base_deficit_rec = (
                base_deficit
                if base_deficit is not None
                else ((hidden_delta - base_hidden_delta) if base_hidden_delta is not None else None)
            )
            base_rec = (
                next((r for r in reversed(records) if str(r.get("digest") or "") == base_digest), None)
                if (base_digest and base_digest != round_inc and base_digest != digest_id)
                else None
            )
            base_was_adopted_or_positive = bool(
                base_digest in adopted_gen_by_digest
                or base_digest == seed_dig
                or base_digest in prior_verified_bases
                or (
                    base_rec is not None
                    and (
                        bool(base_rec.get("adopted"))
                        or bool(base_rec.get("passed_gate"))
                        or str(base_rec.get("verdict") or "")
                        in (VERDICT_CONFIRMED_WIN, VERDICT_CONFIRMED_MICRO_STEP)
                    )
                )
            )
            base_rec_hd = finite_float(base_rec.get("hidden_delta")) if base_rec is not None else None
            base_rec_verdict = str(base_rec.get("verdict") or "") if base_rec is not None else ""
            base_shows_failure_or_deficit = bool(
                base_rec_verdict in (
                    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
                    VERDICT_CONFIRMED_REGRESSION,
                    VERDICT_INEFFECTIVE_NOOP,
                )
                or (eff_base_deficit_rec is not None and eff_base_deficit_rec < -0.0005)
                or (base_rec_hd is not None and base_rec_hd <= 0.0)
            )
            base_unadopted_failed = bool(
                base_digest
                and base_digest != round_inc
                and base_digest != digest_id
                and not base_was_adopted_or_positive
                and (
                    (base_inferred and (base_rec is None or base_shows_failure_or_deficit))
                    or (base_rec is not None and base_shows_failure_or_deficit)
                )
            )
            unadopted_failed_loses_to_inc_rec = bool(base_unadopted_failed and hidden_delta <= 0.0)
            non_inc_base_protected_rec = bool(
                not unadopted_failed_loses_to_inc_rec
                and base_hidden_delta is not None
                and (
                    base_hidden_delta > 0.0
                    or (
                        base_hidden_delta >= -0.0005
                        and eff_base_deficit_rec is not None
                        and eff_base_deficit_rec < -0.0005
                    )
                )
            )
            interval = decision.get("interval") or [None, None]
            ci_lo = finite_float(interval[0]) if isinstance(interval, (list, tuple)) and len(interval) >= 2 else None
            ci_hi = finite_float(interval[1]) if isinstance(interval, (list, tuple)) and len(interval) >= 2 else None
            ci_crosses_zero = (ci_lo <= 0.0 <= ci_hi) if (ci_lo is not None and ci_hi is not None) else None
            dec_min_delta = finite_float(decision.get("min_delta")) or view_min_delta
            if early_pruned:
                verdict = VERDICT_INCONCLUSIVE_NOISE
                verdict_flags = ["仅跑第 0 重复即早剪枝（不计入机制证伪）"]
            else:
                verdict, verdict_flags = _classify_verdict(
                    adopted=adopted,
                    passed_gate=passed_gate,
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
                    local_baseline_mismatch=local_baseline_mismatch,
                    local_cand_mean=local_cand_mean,
                    hidden_cand_mean=hidden_cand_mean,
                    ci_crosses_zero=ci_crosses_zero,
                    ci_lo=ci_lo,
                    min_delta=dec_min_delta,
                    template_gain=template_gain,
                    decision_reason=reason,
                    base_hidden_delta=base_hidden_delta,
                    base_deficit=base_deficit,
                    base_template_delta=base_template_delta,
                    base_groups=base_groups,
                    base_hidden_scale=base_hidden_scale,
                    base_groups_reliable=base_groups_reliable,
                    base_label=base_label,
                    base_win_share=base_win_share,
                    base_task_deltas=base_task_deltas or None,
                    base_err_corr=base_err_corr,
                    template_task_deltas=tpl_task_deltas_list or None,
                    template_groups=tpl_groups_map or None,
                    template_only=cand_template_only,
                    incumbent_stochastic_crash=inc_stochastic_crash,
                    base_unadopted_failed=base_unadopted_failed,
                    pareto_structural_pass=pareto_structural_pass,
                )
            exp_check = _check_expectations(
                spec,
                hidden_delta=hidden_delta,
                horizons=horizons,
                groups=(
                    base_groups
                    if (base_hidden_delta is not None and base_groups and base_groups_reliable)
                    else groups
                ),
                local_uq_delta=local_uq,
                template_gain=template_gain,
                local_baseline_mismatch=local_baseline_mismatch,
                verdict=verdict,
                base_hidden_delta=base_hidden_delta,
                base_template_delta=base_template_delta,
                non_inc_base_protected=non_inc_base_protected_rec,
            )
            cand_probe_rate = finite_float(decision.get("probe_pass_rate"))
            inc_probe_rate = finite_float(decision.get("incumbent_probe_pass_rate"))
            if cand_probe_rate is None and isinstance(cand.get("smoke"), Mapping):
                sm_probes = cand["smoke"].get("probes")
                if isinstance(sm_probes, Mapping):
                    cand_probe_rate = finite_float(sm_probes.get("pass_rate"))
            probe_delta = (
                round(cand_probe_rate - inc_probe_rate, 4)
                if cand_probe_rate is not None and inc_probe_rate is not None
                else None
            )
            req_probe_rate = finite_float(decision.get("required_probe_pass_rate"))
            dec_probe_rate = finite_float(decision.get("probe_pass_rate"))
            probe_status: str | None = None
            if decision.get("probe_gate_passed") is not None:
                probe_status = "passed" if bool(decision.get("probe_gate_passed")) else "failed"
            elif reason.startswith("probe_gate_failed"):
                probe_status = "failed"
            elif dec_probe_rate is not None and req_probe_rate is not None:
                probe_status = "passed" if dec_probe_rate + 1e-9 >= req_probe_rate else "failed"
            elif isinstance(cand.get("smoke"), Mapping) and isinstance(cand["smoke"].get("probe_gate"), Mapping):
                pg_ok = cand["smoke"]["probe_gate"].get("passed")
                if pg_ok is not None:
                    probe_status = "passed" if bool(pg_ok) else "failed"
            local_ref = (
                local_wf if (local_wf is not None and (not screen_unmatched or local_uq is None)) else local_uq
            )
            eff_tpl_gain_rec = base_template_delta if base_template_delta is not None else template_gain
            tpl_scissors_rec = eff_tpl_gain_rec is not None and round(eff_tpl_gain_rec, 6) >= 0.005
            tpl_transferred_rec = bool(
                local_ref is not None
                and local_ref > 0.0
                and eff_tpl_gain_rec is not None
                and eff_tpl_gain_rec > 0.002
                and eff_tpl_gain_rec >= 0.5 * local_ref
            )
            attr_delta_rec = base_hidden_delta if base_hidden_delta is not None else hidden_delta
            consistency_delta_rec = hidden_delta if unadopted_failed_loses_to_inc_rec else attr_delta_rec
            if local_ref is None:
                local_hidden_consistency = "no_local_signal"
            elif (tpl_scissors_rec or tpl_transferred_rec) and hidden_delta <= 0.0:
                local_hidden_consistency = "template_episode_scissors"
            elif non_inc_base_protected_rec and hidden_delta <= 0.0:
                local_hidden_consistency = "base_improved_below_incumbent"
            elif local_baseline_mismatch and verdict != VERDICT_LOCAL_TO_HIDDEN_ILLUSION:
                local_hidden_consistency = "baseline_mismatch"
            elif local_ref >= 0.002 and consistency_delta_rec <= -0.001:
                local_hidden_consistency = "local_to_hidden_reversal"
            elif local_ref > 0.0 and consistency_delta_rec > 0.0:
                local_hidden_consistency = "consistent_positive"
            elif local_ref <= 0.0 and consistency_delta_rec <= 0.0:
                local_hidden_consistency = "consistent_negative"
            elif local_ref <= 0.0 and consistency_delta_rec > 0.0:
                local_hidden_consistency = "hidden_only_positive"
            else:
                local_hidden_consistency = "local_only_positive"
            cand_families = sorted(
                set(profile.get("model_families") or ())
                | {str(f) for f in (cand.get("families") or ()) if str(f)}
            )
            cand_mode_b_scopes = _extract_candidate_mode_b_scopes(
                changes,
                mechanism_tags=(*profile["mechanism_tags"], *cand_families),
                model_artifacts=(*all_model_artifacts, *round_artifacts),
            )
            outer_task_gains: dict[str, float] = {}
            for idx_t, item in enumerate(tasks_list):
                if isinstance(item, Mapping) and (dv := finite_float(item.get("delta"))) is not None:
                    t_key = str(item.get("task") or f"task_{idx_t}")
                    outer_task_gains[t_key] = dv
            outer_gain_conc = (
                compute_gain_concentration(outer_task_gains, group_gains=groups or None)
                if outer_task_gains
                else None
            )
            local_gain_conc = (
                dict(matched_screen["gain_concentration"])
                if matched_screen is not None and isinstance(matched_screen.get("gain_concentration"), Mapping)
                else None
            )
            records.append({
                "generation": gen,
                "name": name,
                "label": label,
                "origin_label": origin_label,
                "digest": digest_id,
                "parent": parent_digest,
                "base_label": base_label,
                "base_digest": base_digest,
                **({"base_inferred": True} if base_inferred else {}),
                **({"base_unadopted_failed": True} if base_unadopted_failed else {}),
                **({"crossover_donors": crossover_donors} if crossover_donors else {}),
                **({"base_hidden_mean": round(base_hidden_mean, 6)} if base_hidden_mean is not None else {}),
                **({"base_hidden_delta": round(base_hidden_delta, 6)} if base_hidden_delta is not None else {}),
                **({"base_hidden_scale": base_hidden_scale} if base_hidden_scale else {}),
                **({"base_deficit": round(base_deficit, 6)} if base_deficit is not None else {}),
                **({"base_template_delta": round(base_template_delta, 6)} if base_template_delta is not None else {}),
                **({"base_groups": dict(base_groups)} if base_groups else {}),
                **({"base_groups_reliable": base_groups_reliable} if base_groups else {}),
                **({"base_min_reps": int(base_min_reps)} if isinstance(base_min_reps, int) else {}),
                **({"base_win_share": round(base_win_share, 4)} if base_win_share is not None else {}),
                **({"base_err_corr": round(base_err_corr, 4)} if base_err_corr is not None else {}),
                "attr_delta": round(attr_delta_rec, 6),
                **({"beam_branch": int(cand["beam_branch"])} if cand.get("beam_branch") is not None else {}),
                **({"beam_parent": str(cand["beam_parent"])} if cand.get("beam_parent") else {}),
                "status": str(cand.get("status") or ""),
                "passed_gate": passed_gate,
                **({"pareto_structural_pass": True} if pareto_structural_pass else {}),
                "adopted": adopted,
                "summary": summary,
                "evidence_refs": list(spec.evidence_refs),
                "changed_files": list(profile.get("changed_files") or ()),
                "model_families": cand_families,
                **(
                    {"template_mechanisms": list(profile.get("template_mechanisms") or ())}
                    if profile.get("template_mechanisms")
                    else {}
                ),
                **(
                    {"removed_mechanisms": list(profile.get("removed_mechanisms") or ())}
                    if profile.get("removed_mechanisms")
                    else {}
                ),
                "mechanism_tags": profile["mechanism_tags"],
                **({"mode_b_scopes": cand_mode_b_scopes} if cand_mode_b_scopes else {}),
                "edit_scopes": profile["edit_scopes"],
                "changed_symbols": profile["changed_symbols"],
                "dimensions": profile["dimensions"],
                "confounded": confounded,
                "is_prose_only": profile["is_prose_only"],
                "early_pruned": early_pruned,
                "template_digest": cand_tpl_digest,
                "screen_unmatched": screen_unmatched,
                "hypothesis": spec.to_dict(),
                **({"root_cause_class": spec.root_cause_class} if spec.root_cause_class else {}),
                **(
                    {"capability_form": spec.capability_form}
                    if spec.capability_form
                    else (
                        {"capability_form": "code_module"}
                        if any(p.startswith("modules/") for p in (profile.get("changed_files") or ()))
                        else {}
                    )
                ),
                "local_uq_delta": local_uq,
                "local_pre_delta": local_pre,
                "local_wf_gain": local_wf,
                "local_hidden_consistency": local_hidden_consistency,
                **({"local_baseline_mismatch": True} if local_baseline_mismatch else {}),
                **({"template_gain": round(template_gain, 6)} if template_gain is not None else {}),
                "err_corr": err_corr,
                **({"probe_pass_rate": round(cand_probe_rate, 4)} if cand_probe_rate is not None else {}),
                **({"probe_delta": probe_delta} if probe_delta is not None else {}),
                **({"probe_status": probe_status} if probe_status is not None else {}),
                "hidden_delta": round(hidden_delta, 6),
                "interval": list(interval) if isinstance(interval, (list, tuple)) else [None, None],
                **({"ci_crosses_zero": ci_crosses_zero} if ci_crosses_zero is not None else {}),
                "reason": reason,
                "better": better,
                "tasks": total_tasks,
                "win_share": round(win_share, 4),
                "horizons": {
                    h: round(v, 4) for h, v in sorted(horizons.items(), key=lambda kv: _horizon_sort_key(kv[0]))
                },
                "groups": {g: round(v, 4) for g, v in sorted(groups.items())},
                **({"gain_concentration": outer_gain_conc} if outer_gain_conc is not None else {}),
                **({"local_gain_concentration": local_gain_conc} if local_gain_conc is not None else {}),
                "judge_timeout_episodes": jto_count,
                "timeout_contaminated": timeout_contaminated,
                "verdict": verdict,
                **(
                    {"stepping_stone_noop": True}
                    if (
                        verdict == VERDICT_INEFFECTIVE_NOOP
                        and base_hidden_delta is not None
                        and hidden_delta >= dec_min_delta - 1e-9
                    )
                    else {}
                ),
                "verdict_flags": verdict_flags,
                "expectation_check": exp_check,
            })
            if digest_id:
                prior_candidates.append((gen, label, origin_label, digest_id, cand_tpl_lines))
                if adopted:
                    adopted_gen_by_digest[digest_id] = gen
        _ingest_container_hidden_scores(
            round_,
            tpl_map=tpl_tasks_by_digest,
            llm_ep_map=llm_ep_tasks_by_digest,
            dec_map=dec_tasks_by_digest,
            llm_rep_map=llm_rep_counts_by_digest,
        )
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
        VERDICT_HARD_GATE_BLOCKED_GAIN,
        VERDICT_TRADE_OFF_SPECIALIST,
        VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
        VERDICT_INEFFECTIVE_NOOP,
        VERDICT_CONFIRMED_REGRESSION,
        VERDICT_INCONCLUSIVE_NOISE,
    ) if counts.get(v)]
    lines += [f"- **累计对账汇总（{len(records)} 个候选）**：{'；'.join(summary_bits)}。", ""]

    lines += [
        "| 候选 | 起点 | 文件 / 模型族 / 标签 | 本地 uq (wf) | 隐藏 Δ (胜率) "
        "| 分时距 Δ | 探针 / err_corr | 确认状态 | 备注 / 一致性核销 |",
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
        fams = list(rec.get("model_families") or ())
        cfiles = [Path(p).name for p in (rec.get("changed_files") or ())[:2]]
        mechs = ", ".join(rec.get("mechanism_tags") or fams) or "未分类"
        syms = rec.get("changed_symbols") or ()
        meta_bits: list[str] = []
        if cfiles:
            meta_bits.append(f"`{','.join(cfiles)}`")
        if syms:
            meta_bits.append(f"`{','.join(syms[:2])}`")
        mech_cell = f"{mechs}" + (f" ({' '.join(meta_bits)})" if meta_bits else "")
        if rec.get("confounded"):
            mech_cell += " `[CONFOUNDED_BUNDLE]`"
        loc_s = _signed(rec.get("local_uq_delta"), 4)
        if rec.get("local_wf_gain") is not None:
            loc_s += f" (wf {_signed(rec['local_wf_gain'], 4)})"
        tpl_g = finite_float(rec.get("template_gain"))
        tpl_bit = f", tpl {_signed(tpl_g, 4)}" if tpl_g is not None else ""
        hid_s = f"{_signed(rec.get('hidden_delta'), 4)} ({rec.get('better', 0)}/{rec.get('tasks', 0)}{tpl_bit})"
        h_map = rec.get("horizons") or {}
        h_cell = " / ".join(
            f"h{h}:{_signed(v, 3)}" for h, v in sorted(h_map.items(), key=lambda kv: _horizon_sort_key(kv[0]))
        ) or "–"
        ec = finite_float(rec.get("err_corr"))
        pr = finite_float(rec.get("probe_pass_rate"))
        pd = finite_float(rec.get("probe_delta"))
        diag_bits: list[str] = []
        if pr is not None:
            p_txt = f"p={pr:.0%}" + (f"({pd:+.0%})" if pd is not None else "")
            diag_bits.append(p_txt)
        if ec is not None:
            diag_bits.append(f"r={ec:.3f}")
        ec_s = " / ".join(diag_bits) or "–"
        verdict = str(rec.get("verdict") or "")
        notes_bits: list[str] = list(rec.get("verdict_flags") or ())
        consistency = str(rec.get("local_hidden_consistency") or "")
        if consistency and consistency != "no_local_signal":
            notes_bits.append(f"一致性:{consistency}")
        ev_refs = rec.get("evidence_refs") or (rec.get("hypothesis") or {}).get("evidence_refs") or ()
        if ev_refs:
            notes_bits.append(f"依据:{','.join(str(x) for x in ev_refs[:2])}")
        rc_cls = str(
            rec.get("root_cause_class")
            or (rec.get("hypothesis") or {}).get("root_cause_class")
            or ""
        ).strip()
        cap_form = str(
            rec.get("capability_form")
            or (rec.get("hypothesis") or {}).get("capability_form")
            or ""
        ).strip()
        if rc_cls:
            notes_bits.append(f"根因:{rc_cls}")
        if cap_form:
            notes_bits.append(f"载体:{cap_form}")
        gc_outer = rec.get("gain_concentration") if isinstance(rec.get("gain_concentration"), Mapping) else None
        gc_local = (
            rec.get("local_gain_concentration")
            if isinstance(rec.get("local_gain_concentration"), Mapping)
            else None
        )
        gc_flag = (
            gc_outer
            if (gc_outer and gc_outer.get("is_concentrated_patch_risk"))
            else (gc_local if (gc_local and gc_local.get("is_concentrated_patch_risk")) else None)
        )
        if gc_flag is not None:
            top1_sh = finite_float(gc_flag.get("top1_share"))
            pos_t = int(gc_flag.get("positive_tasks") or 0)
            tot_t = int(gc_flag.get("total_tasks") or 0)
            sh_s = f"{top1_sh:.0%}" if top1_sh is not None else "–"
            notes_bits.append(f"⚠增益集中(top1={sh_s},{pos_t}/{tot_t}正)")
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
            h_txt = "，".join(
                f"h={h} {_signed(v, 3)}"
                for h, v in sorted((rec.get("horizons") or {}).items(), key=lambda kv: _horizon_sort_key(kv[0]))
            )
            lines.append(
                f"- `{rec['label']}`（Δ {_signed(rec.get('hidden_delta'), 4)}，"
                f"{rec.get('better', 0)}/{rec.get('tasks', 0)}"
                + (f"；{h_txt}" if h_txt else "")
                + f"）：{_clip(rec.get('summary') or '', 140)}"
            )
        lines.append("")
    blocked_gains = [r for r in records if r.get("verdict") == VERDICT_HARD_GATE_BLOCKED_GAIN]
    if blocked_gains:
        lines += ["## 硬门控拦截正向增益（未证伪机制，待修复探针/诊断门控后复用）", ""]
        for rec in blocked_gains[-6:]:
            mechs = "、".join(MECHANISM_LABELS.get(m, m) for m in (rec.get("mechanism_tags") or ())) or "未分类"
            rc_c = str(rec.get("root_cause_class") or (rec.get("hypothesis") or {}).get("root_cause_class") or "")
            rc_bit = f"；根因 `{rc_c}`" if rc_c else ""
            gate_reason = str(rec.get("reason") or "hard_gate_failed")
            lines.append(
                f"- `{rec['label']}`（Δ {_signed(rec.get('hidden_delta'), 4)}，"
                f"{rec.get('better', 0)}/{rec.get('tasks', 0)}；机制：{mechs}{rc_bit}；"
                f"拦截门控：`{gate_reason}`）：{_clip(rec.get('summary') or '', 120)}"
            )
        lines.append("")

    conc_risks = [
        r for r in records
        if (
            isinstance(r.get("gain_concentration"), Mapping)
            and r["gain_concentration"].get("is_concentrated_patch_risk")
        ) or (
            isinstance(r.get("local_gain_concentration"), Mapping)
            and r["local_gain_concentration"].get("is_concentrated_patch_risk")
        )
    ]
    if conc_risks:
        lines += ["## 单任务/单组增益集中度告警（疑似局部补丁风险）", ""]
        for rec in conc_risks[-6:]:
            gc = (
                rec["gain_concentration"]
                if (
                    isinstance(rec.get("gain_concentration"), Mapping)
                    and rec["gain_concentration"].get("is_concentrated_patch_risk")
                )
                else rec["local_gain_concentration"]
            )
            sh = finite_float(gc.get("top1_share"))
            sh_s = f"{sh:.0%}" if sh is not None else "–"
            top1_t = f" `{gc['top1_task']}`" if gc.get("top1_task") else ""
            lines.append(
                f"- `{rec['label']}`：top1{top1_t} 占正增益 {sh_s}（{int(gc.get('positive_tasks') or 0)}/"
                f"{int(gc.get('total_tasks') or 0)} 任务为正）— {_clip(str(gc.get('warning') or ''), 140)}"
            )
        lines.append("")

    cap_summary = render_capability_transfer_summary(records)
    if cap_summary:
        lines.append(cap_summary.rstrip())
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_capability_transfer_summary(records: Sequence[Mapping[str, Any]]) -> str:
    """Summarize hidden-stage transfer and adoption stats by ``capability_form`` and ``root_cause_class``."""

    by_form: dict[str, list[Mapping[str, Any]]] = {}
    by_rc: dict[str, list[Mapping[str, Any]]] = {}
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        hyp = rec.get("hypothesis") if isinstance(rec.get("hypothesis"), Mapping) else {}
        cap_form = str(rec.get("capability_form") or hyp.get("capability_form") or "").strip().lower()
        rc_cls = str(rec.get("root_cause_class") or hyp.get("root_cause_class") or "").strip().lower()
        if cap_form:
            by_form.setdefault(cap_form, []).append(rec)
        if rc_cls:
            by_rc.setdefault(rc_cls, []).append(rec)
    if not by_form and not by_rc:
        return ""
    lines: list[str] = ["## 载体形态与根因归因迁移统计（V37 Attribution Summary）", ""]
    if by_form:
        lines += [
            "| 载体形态 (`capability_form`) | 候选数 | 采纳数 (采纳率) | 隐藏期均 Δ | 本地→隐藏一致率 | 反转假象数 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        order = [*CAPABILITY_FORMS, *(k for k in sorted(by_form) if k not in CAPABILITY_FORMS)]
        for form in order:
            items = by_form.get(form)
            if not items:
                continue
            n_tot = len(items)
            n_adopted = sum(1 for r in items if bool(r.get("adopted")))
            deltas = [d for r in items if (d := finite_float(r.get("hidden_delta"))) is not None]
            mean_d = (sum(deltas) / len(deltas)) if deltas else None
            local_pos = [
                r for r in items
                if (ld := finite_float(r.get("local_uq_delta"))) is not None and ld > 0.0
            ]
            if local_pos:
                hits = sum(
                    1 for r in local_pos
                    if (hd := finite_float(r.get("hidden_delta"))) is not None and hd > 0.0
                )
                transfer_s = f"{hits}/{len(local_pos)} ({hits / len(local_pos):.0%})"
            else:
                transfer_s = "–"
            illusions_n = sum(1 for r in items if r.get("verdict") == VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
            lines.append(
                f"| `{form}` | {n_tot} | {n_adopted} ({n_adopted / n_tot:.0%}) | "
                f"{_signed(mean_d, 4)} | {transfer_s} | {illusions_n} |"
            )
        lines.append("")
    if by_rc:
        rc_bits: list[str] = []
        order_rc = [*ROOT_CAUSE_CLASSES, *(k for k in sorted(by_rc) if k not in ROOT_CAUSE_CLASSES)]
        for rc in order_rc:
            items = by_rc.get(rc)
            if not items:
                continue
            n_ad = sum(1 for r in items if bool(r.get("adopted")))
            deltas = [d for r in items if (d := finite_float(r.get("hidden_delta"))) is not None]
            md_s = _signed(sum(deltas) / len(deltas), 4) if deltas else "–"
            rc_bits.append(f"`{rc}`({len(items)}次/采纳{n_ad}/均Δ{md_s})")
        if rc_bits:
            lines.append(f"- **按根因类别汇总**：{'；'.join(rc_bits)}。")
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
    passed_alts_by_origin: dict[str, list[Mapping[str, Any]]] = {}

    for rec in attribution_records:
        dig = str(rec.get("digest") or "")
        if dig:
            by_digest.setdefault(dig, rec)
            if rec.get("adopted"):
                adopted_by_digest[dig] = rec
        # Index non-adopted branches under both their explicit base and parent incumbent,
        # strictly separating gate-passing positive runner-ups from failed/non-passing branches.
        if not rec.get("adopted"):
            origins = {
                str(rec.get("base_digest") or ""),
                str(rec.get("beam_parent") or ""),
                str(rec.get("parent") or ""),
            }
            origins.discard("")
            is_passed_alt = bool(rec.get("passed_gate")) or (
                str(rec.get("status") or "") == "passed" and float(rec.get("hidden_delta") or 0.0) > 0.0
            )
            target_map = passed_alts_by_origin if is_passed_alt else branches_by_origin
            for orig in origins:
                target_map.setdefault(orig, []).append(rec)

    adopted_digests: set[str] = set(adopted_by_digest)
    digest_gen: dict[str, int] = {seed_dig: 0} if seed_dig else {}
    for rec in attribution_records:
        dig = str(rec.get("digest") or "")
        if dig:
            digest_gen[dig] = int(rec.get("generation") or 0)
    for round_ in view.get("rounds") or ():
        if not isinstance(round_, Mapping) or round_.get("finished") is False:
            continue
        rgen = int(round_.get("generation") or 0)
        r_inc = str(round_.get("incumbent") or "")
        if r_inc and r_inc != seed_dig and rgen > 1:
            adopted_digests.add(r_inc)
            digest_gen.setdefault(r_inc, max(1, rgen - 1))
        r_after = str(round_.get("incumbent_after") or "")
        if r_after and r_after != seed_dig and round_.get("adopted"):
            adopted_digests.add(r_after)
            digest_gen.setdefault(r_after, rgen)
    for adopt in view.get("adoptions") or ():
        if isinstance(adopt, Mapping):
            adig = str(adopt.get("digest") or adopt.get("harness") or "")
            if adig and adig != seed_dig:
                adopted_digests.add(adig)
                if adopt.get("generation") is not None:
                    digest_gen.setdefault(adig, int(adopt["generation"]))

    def _edge_reaches(start: str, target: str) -> bool:
        """Whether walking ancestral edges from ``start`` reaches ``target`` (post-parent stepping stone)."""

        if not start or not target:
            return False
        cur_n = start
        seen_n: set[str] = set()
        while cur_n and cur_n not in seen_n and len(seen_n) < MAX_LINEAGE_HOPS:
            if cur_n == target:
                return True
            seen_n.add(cur_n)
            r_n = adopted_by_digest.get(cur_n) or by_digest.get(cur_n)
            if r_n is None:
                break
            b_n = str(r_n.get("base_digest") or "")
            p_n = str(r_n.get("parent") or "")
            bp_n = str(r_n.get("beam_parent") or "")
            inf_n = bool(r_n.get("base_inferred"))
            # Explicit beam branch genuinely follows beam_parent rather than parent
            if bp_n and bp_n != p_n and not inf_n and (bp_n in by_digest or bp_n == seed_dig):
                nxt_candidates = [bp_n]
            else:
                nxt_candidates = [d for d in (b_n, bp_n, p_n) if d and d != cur_n]
            if target in nxt_candidates:
                return True
            nxt = next((d for d in nxt_candidates if d in by_digest or d == seed_dig), "")
            if not nxt:
                break
            cur_n = nxt
        return cur_n == target

    # Walk backward from incumbent to seed along the true adoption parent chain and post-parent stepping stones.
    # Never let an inferred or older crossover donor base_digest replace/sever an adopted parent edge.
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
        beam_par_dig = str(rec.get("beam_parent") or "")
        base_inferred = bool(rec.get("base_inferred"))
        step_dig = base_dig if (base_dig and base_dig != par_dig) else beam_par_dig
        step_valid = bool(
            step_dig
            and step_dig != cur
            and step_dig != par_dig
            and (step_dig in by_digest or step_dig == seed_dig)
        )
        is_explicit_beam = bool(beam_par_dig and step_dig == beam_par_dig and not base_inferred)
        par_is_adopted = bool(par_dig and par_dig != seed_dig and par_dig in adopted_digests)
        crossover_donors: list[str] = []
        for donor in rec.get("crossover_donors") or ():
            ds = str(donor or "")
            if ds and ds != cur and ds != par_dig and ds not in crossover_donors:
                crossover_donors.append(ds)

        use_step = False
        if step_valid:
            if not par_is_adopted or is_explicit_beam or _edge_reaches(step_dig, par_dig):
                use_step = True
            else:
                step_gen = digest_gen.get(step_dig, -1)
                par_gen = digest_gen.get(par_dig, 0)
                if base_inferred or (0 <= step_gen < par_gen):
                    # Secondary crossover link: keep adopted parent on the trunk instead of severing it.
                    use_step = False
                    if step_dig not in crossover_donors:
                        crossover_donors.append(step_dig)
                else:
                    use_step = True

        parent_dig = step_dig if use_step else (par_dig or base_dig or seed_dig)
        hop_obj: dict[str, Any] = {
            "digest": cur,
            "parent": parent_dig,
            "label": str(rec.get("label") or cur[:12]),
            "generation": int(rec.get("generation") or 0),
            "is_stepping_stone": not bool(rec.get("adopted")),
            "record": rec,
            "failed_branches": list(branches_by_origin.get(cur, ())),
            "passed_alternatives": list(passed_alts_by_origin.get(cur, ())),
        }
        if crossover_donors:
            hop_obj["crossover_donors"] = crossover_donors
        hops_rev.append(hop_obj)
        if parent_dig == cur:
            break
        cur = parent_dig

    hops = list(reversed(hops_rev))
    trunk_digests = {seed_dig, incumbent, *(h["digest"] for h in hops)}
    for hop in hops:
        hop["failed_branches"] = [
            r for r in hop["failed_branches"]
            if str(r.get("digest") or "") not in trunk_digests
        ]
        hop["passed_alternatives"] = [
            r for r in hop["passed_alternatives"]
            if str(r.get("digest") or "") not in trunk_digests
        ]
    return {
        "seed": {
            "digest": seed_dig,
            "name": seed_name,
            "failed_branches": [
                r for r in branches_by_origin.get(seed_dig, ())
                if str(r.get("digest") or "") not in trunk_digests
            ],
            "passed_alternatives": [
                r for r in passed_alts_by_origin.get(seed_dig, ())
                if str(r.get("digest") or "") not in trunk_digests
            ],
        },
        "incumbent": incumbent,
        "hops": hops,
        "incumbent_failed_branches": [
            r for r in branches_by_origin.get(incumbent, ())
            if str(r.get("digest") or "") not in trunk_digests
        ],
        "incumbent_passed_alternatives": [
            r for r in passed_alts_by_origin.get(incumbent, ())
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
    inc_passed = chain.get("incumbent_passed_alternatives") or []

    lines = [
        "# 祖先谱系因果链与节点分支日志（HGM-Dual + AFlow）",
        "",
        "沿 `seed → 当前在任版本` 逐跳展示每一代采纳真正带来增益的机制与分时距变化，"
        "并在每个节点下分别列出过门正面备选与未通过/无效分支，防止把正增益备选误当证伪或在同一父本上重复撞墙。",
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
        label_by_dig = {
            str(r.get("digest") or ""): str(r.get("label") or "")
            for r in attribution_records
            if r.get("digest") and r.get("label")
        }
        for idx, hop in enumerate(hops, 1):
            rec = hop["record"]
            mechs = ", ".join(rec.get("mechanism_tags") or ()) or "未分类"
            syms = rec.get("changed_symbols") or ()
            m_txt = f"{mechs}" + (f" (`{','.join(syms[:3])}`)" if syms else "")
            h_txt = " / ".join(
                f"h{h}:{_signed(v, 3)}"
                for h, v in sorted((rec.get("horizons") or {}).items(), key=lambda kv: _horizon_sort_key(kv[0]))
            ) or "–"
            role_tag = " [踏脚石]" if hop.get("is_stepping_stone") else ""
            donors = hop.get("crossover_donors") or ()
            if donors:
                donor_txt = "+".join(label_by_dig.get(str(d), str(d)[:8]) for d in donors[:2])
                role_tag += f" [交叉←{donor_txt}]"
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
    if inc_passed:
        lines += [
            "### 过门正面备选（通过统计门禁，可作为交叉/叠加正样本）",
            "",
        ]
        for rec in reversed(inc_passed):
            mechs = ", ".join(rec.get("mechanism_tags") or ()) or "未分类"
            h_txt = " / ".join(
                f"h{h}:{_signed(v, 3)}"
                for h, v in sorted((rec.get("horizons") or {}).items(), key=lambda kv: _horizon_sort_key(kv[0]))
            )
            lines.append(
                f"- `{rec['label']}` [过门正面备选 | `{rec['verdict']}`]：Δ {_signed(rec.get('hidden_delta'), 4)}"
                f"（{rec.get('better', 0)}/{rec.get('tasks', 0)}"
                + (f"；{h_txt}" if h_txt else "")
                + f"）| 机制 `{mechs}` — {_clip(rec.get('summary') or '', 110)}"
            )
        lines.append("")
    if inc_failed:
        lines += [
            "以下分支已直接以当前在任版本为父本评测过但未通过门禁；不要重复提交同机制局部微调，"
            "优先吸收 `CONFIRMED_MICRO_STEP` 叠加或针对 `TRADE_OFF_SPECIALIST` 做分时距/条件解耦：",
            "",
        ]
        for rec in reversed(inc_failed):
            mechs = ", ".join(rec.get("mechanism_tags") or ()) or "未分类"
            h_txt = " / ".join(
                f"h{h}:{_signed(v, 3)}"
                for h, v in sorted((rec.get("horizons") or {}).items(), key=lambda kv: _horizon_sort_key(kv[0]))
            )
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
    elif not inc_passed:
        lines += ["（当前在任版本上尚未出现未采纳的派生分支。）", ""]

    # Earlier ancestor gate-passing positive alternatives (separate from failed/falsified branches)
    passed_alt_blocks: list[str] = []
    ancestors_passed = [
        (title, dig, alts)
        for title, dig, alts in (
            ("起点 seed", seed["digest"], seed.get("passed_alternatives") or ()),
            *((f"节点 `{h['label']}`", h["digest"], h.get("passed_alternatives") or ()) for h in hops[:-1]),
        )
        if dig != chain["incumbent"] and alts
    ]
    for title, dig, alts in ancestors_passed[-3:]:
        passed_alt_blocks.append(f"### {title} (`{dig[:8]}`) 上的过门正面备选（{len(alts)} 个）")
        for rec in alts[-4:]:
            passed_alt_blocks.append(
                f"- `{rec['label']}` [过门正面备选 | `{rec['verdict']}`] Δ {_signed(rec.get('hidden_delta'), 4)}"
                f"（{', '.join(rec.get('mechanism_tags') or ()) or '未分类'}）：{_clip(rec.get('summary') or '', 90)}"
            )
        passed_alt_blocks.append("")

    # Earlier ancestor failed branches (compact, up to last 3 ancestors)
    earlier_blocks: list[str] = []
    ancestors_to_show = [
        (title, dig, branches)
        for title, dig, branches in (
            ("起点 seed", seed["digest"], seed["failed_branches"]),
            *((f"节点 `{h['label']}`", h["digest"], h["failed_branches"]) for h in hops[:-1]),
        )
        if dig != chain["incumbent"] and branches
    ]
    for title, dig, branches in ancestors_to_show[-3:]:
        earlier_blocks.append(f"### {title} (`{dig[:8]}`) 上的历史未通过分支（{len(branches)} 个）")
        for rec in branches[-4:]:
            earlier_blocks.append(
                f"- `{rec['label']}` [`{rec['verdict']}`] Δ {_signed(rec.get('hidden_delta'), 4)}"
                f"（{', '.join(rec.get('mechanism_tags') or ()) or '未分类'}）：{_clip(rec.get('summary') or '', 90)}"
            )
        earlier_blocks.append("")

    next_sec = 3
    if passed_alt_blocks:
        lines += [f"## {next_sec}. 历史过门正面备选（通过门禁但同代未被采纳，非证伪分支）", "", *passed_alt_blocks]
        next_sec += 1
    if earlier_blocks:
        lines += [f"## {next_sec}. 早期祖先节点上的历史证伪分支（供参考）", "", *earlier_blocks]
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

    batch_task_ids = sorted({str(t).strip() for t in (tasks or ()) if str(t).strip()})
    compact_variants: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "")
        if not name or item.get("status") == "skipped":
            continue
        vdiff = (variant_diffs or {}).get(name) or {}
        raw_var_tasks = item.get("task_ids")
        if isinstance(raw_var_tasks, (list, tuple)) and raw_var_tasks:
            var_task_ids = sorted({str(t).strip() for t in raw_var_tasks if str(t).strip()})
        elif isinstance(item.get("tasks"), Mapping) and item["tasks"]:
            var_task_ids = sorted({str(t).strip() for t in item["tasks"] if str(t).strip()})
        else:
            var_task_ids = list(batch_task_ids)
        row: dict[str, Any] = {
            "name": name,
            "status": str(item.get("status") or ""),
            "scope": scope,
            **({"task_ids": var_task_ids} if var_task_ids else {}),
        }
        for key in (
            "mean", "gain", "pre_gain", "walk_forward_gain", "err_corr", "pred_rms_dist",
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
        gc_raw = item.get("gain_concentration")
        if isinstance(gc_raw, Mapping):
            top1_share_f = finite_float(gc_raw.get("top1_share"))
            gc_compact: dict[str, Any] = {
                "top1_share": round(top1_share_f, 4) if top1_share_f is not None else 0.0,
                "positive_tasks": int(gc_raw.get("positive_tasks") or 0),
                "total_tasks": int(gc_raw.get("total_tasks") or 0),
                "is_concentrated_patch_risk": bool(gc_raw.get("is_concentrated_patch_risk")),
            }
            if gc_raw.get("top1_task"):
                gc_compact["top1_task"] = str(gc_raw["top1_task"])[:80]
            if (top1_gain_f := finite_float(gc_raw.get("top1_gain"))) is not None:
                gc_compact["top1_gain"] = round(top1_gain_f, 4)
            if gc_raw.get("positive_groups") is not None:
                gc_compact["positive_groups"] = int(gc_raw.get("positive_groups") or 0)
            if gc_raw.get("total_groups") is not None:
                gc_compact["total_groups"] = int(gc_raw.get("total_groups") or 0)
            gc_warn = str(gc_raw.get("warning") or item.get("gain_concentration_warning") or "").strip()
            gc_compact["warning"] = gc_warn[:300] if gc_warn else None
            row["gain_concentration"] = gc_compact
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
        "task_ids": batch_task_ids,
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

    # Group strictly by compatible evaluation basis (including exact task_ids when recorded) so
    # fast (subset tasks) or different task subsets of equal size are never subtracted from each other.
    groups: dict[tuple[int, str, int, tuple[str, ...], str], dict[str, Mapping[str, Any]]] = {}
    for batch in screens or ():
        if not isinstance(batch, Mapping):
            continue
        gen = int(batch.get("generation") or 0)
        b_scope = str(batch.get("scope") or "full")
        raw_batch_tids = batch.get("task_ids")
        batch_tids = (
            tuple(sorted({str(t).strip() for t in raw_batch_tids if str(t).strip()}))
            if isinstance(raw_batch_tids, (list, tuple)) and raw_batch_tids
            else ()
        )
        t_cnt = int(batch.get("task_count") or len(batch_tids) or 0)
        inc_dig = str(batch.get("incumbent") or "")
        for var in batch.get("variants") or ():
            if not isinstance(var, Mapping) or var.get("status") != "ok":
                continue
            vname = str(var.get("name") or "")
            if not vname:
                continue
            v_scope = str(var.get("scope") or b_scope)
            raw_var_tids = var.get("task_ids")
            var_tids = (
                tuple(sorted({str(t).strip() for t in raw_var_tids if str(t).strip()}))
                if isinstance(raw_var_tids, (list, tuple)) and raw_var_tids
                else batch_tids
            )
            eff_cnt = len(var_tids) if var_tids else t_cnt
            gkey = (gen, v_scope, eff_cnt, var_tids, inc_dig)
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
    # Prefer newest generations first, and full scope over fast scope when the same triplet exists in both
    ordered_groups = sorted(
        groups.items(),
        key=lambda kv: (-kv[0][0], 0 if kv[0][1] == "full" else 1, -kv[0][2], kv[0][3], kv[0][4]),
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

    # Phase 1: prioritize explicit hypothesis-declared ablation_variants across all groups (newest gen first)
    for (gen, scope, _t_cnt, _tids, _inc_dig), latest in ordered_groups:
        if len(latest) < 3:
            continue
        for na, nb, nc in hyp_triplets_by_gen.get(gen, ()):
            if na in latest and nb in latest and nc in latest and len({na, nb, nc}) == 3:
                _try_emit(gen, scope, latest[na], latest[nb], latest[nc])
                if len(found) >= 10:
                    return found

    # Phase 2: automatic structural/mechanism/naming decomposition across all groups (newest gen first)
    for (gen, scope, _t_cnt, _tids, _inc_dig), latest in ordered_groups:
        if len(latest) < 3:
            continue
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


def _render_model_artifacts_section(view: Mapping[str, Any]) -> list[str]:
    model_artifacts = [
        item for item in (view.get("model_artifacts") or ()) if isinstance(item, Mapping)
    ]
    if not model_artifacts:
        return []
    out = [
        "",
        "## 4. 独立训练模型制品记录（`evolver_model_trained`）",
        "",
        "> 负向结果严格限定在对应 `(trainer, feature_schema_version, action_policy_enforced)` 配置内，"
        "不代表整个 Mode B GPU 建模或其他训练器/升级后契约失效。",
        "",
        "| 代 | 名称 | 类型 | 训练器 | Schema / 策略约束 | 制品摘要 | 样本外 pre | 样本外 uq | 耗时(s) |",
        "|---:|---|---|---|---|---|---:|---:|---:|",
    ]
    for art in model_artifacts[-12:]:
        dig = str(art.get("artifact_digest") or art.get("digest") or "")[:12]
        metrics = art.get("metrics") if isinstance(art.get("metrics"), Mapping) else {}
        pre_s = _signed(metrics.get("calibration_pre_mean", art.get("pre_mean")), 4)
        uq_s = _signed(metrics.get("calibration_uq_mean", art.get("uq_mean")), 4)
        sec_v = finite_float(art.get("seconds"))
        sec_s = f"{sec_v:.1f}" if sec_v is not None else "–"
        sc = extract_mode_b_failure_scope(art)
        enf_lbl = "enforced=true" if sc.action_policy_enforced is True else (
            "enforced=false" if sc.action_policy_enforced is False else "enforced=?"
        )
        scope_cell = f"`{sc.feature_schema_version or 'unspecified'}` / `{enf_lbl}`"
        out.append(
            f"| g{int(art.get('generation') or 0)} | `{art.get('name', '')}` | `{art.get('kind', '')}` | "
            f"`{art.get('trainer', '')}` | {scope_cell} | `{dig}` | {pre_s} | {uq_s} | {sec_s} |"
        )
    return out


def render_trial_journal(
    view: Mapping[str, Any],
    attribution_records: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Render ``evidence/trial_journal.md``: cross-generation persistence of ``screen_templates`` trials & ablations."""

    screens = view.get("screens") or ()
    art_lines = _render_model_artifacts_section(view)
    lines = [
        "# 本地试错账本与单因子消融记录（`screen_templates` 跨代持久化）",
        "",
        "汇总历代 `screen_templates` 中试过但未全部进入隐藏期的本地变体原型，避免跨代重复造轮子，"
        "并显式保留低相关性（`err_corr < 0.96`）且严格样本外因果凸融合为正（`blend_uq_gain > 0`）的正交原型。",
        "",
    ]
    if not screens:
        lines.append("（本次运行尚未记录 `screen_templates` 本地筛选事件。）")
        if art_lines:
            lines.extend(art_lines)
        return "\n".join(lines).rstrip() + "\n"

    # Flatten variants (newest generation first, retain batch incumbent, deduplicate by (gen, relay_stage, name, scope),
    # and collapse superseded fast-scope rows when a full-scope row exists for the same variant/digest).
    cur_inc = str(view.get("incumbent") or "").strip()
    raw_vars: list[dict[str, Any]] = []
    seen: set[tuple[int, int | None, str, str]] = set()
    for batch in reversed(screens):
        gen = int(batch.get("generation") or 0)
        scope = str(batch.get("scope") or "full")
        batch_inc = str(batch.get("incumbent") or "").strip()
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
            raw_vars.append({
                "generation": gen,
                "relay_stage": rstage_int,
                "scope": scope,
                "incumbent": batch_inc,
                **var,
            })

    full_name_keys: set[tuple[int, int | None, str]] = {
        (v["generation"], v["relay_stage"], str(v["name"]))
        for v in raw_vars
        if v["scope"] == "full"
    }
    full_td_keys: set[tuple[int, str]] = {
        (v["generation"], td)
        for v in raw_vars
        if v["scope"] == "full" and (td := str(v.get("template_digest") or "").strip()[:16])
    }
    all_vars: list[dict[str, Any]] = [
        v
        for v in raw_vars
        if v["scope"] == "full"
        or (
            (v["generation"], v["relay_stage"], str(v["name"])) not in full_name_keys
            and not (
                (td := str(v.get("template_digest") or "").strip()[:16])
                and (v["generation"], td) in full_td_keys
            )
        )
    ]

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
                if not (rec_td and rec_td != td):
                    return tag_txt
        vname = str(var.get("name") or "")
        if (gen, vname) in promoted_by_name:
            for rec_td, tag_txt in reversed(promoted_by_name[(gen, vname)]):
                if not (rec_td and rec_td != td):
                    return tag_txt
        return "未晋级"

    def _oos_blend_gain(var: Mapping[str, Any]) -> float | None:
        val = finite_float(var.get("blend_uq_gain"))
        if val is not None:
            return val
        return finite_float(var.get("blend_wf_gain"))

    # 1. Promising orthogonal / positive prototypes
    promising: list[dict[str, Any]] = []
    falsified: list[dict[str, Any]] = []
    for var in all_vars:
        status = str(var.get("status") or "")
        wf = finite_float(var.get("walk_forward_gain"))
        buq = _oos_blend_gain(var)
        gain = finite_float(var.get("gain"))
        ec = finite_float(var.get("err_corr"))
        is_ortho_lead = (ec is not None and ec < 0.96 and buq is not None and buq > 0.0005)
        is_wf_lead = (wf is not None and wf > 0.0015) or (wf is None and gain is not None and gain > 0.003)
        if status == "ok" and (is_ortho_lead or is_wf_lead):
            promising.append(var)
        elif status == "failed" or (wf is not None and wf <= -0.002) or (gain is not None and gain <= -0.003):
            falsified.append(var)

    def _is_old_incumbent(v: Mapping[str, Any]) -> bool:
        v_inc = str(v.get("incumbent") or "").strip()
        return bool(cur_inc and v_inc and v_inc != cur_inc)

    promising.sort(
        key=lambda v: (
            1 if _is_old_incumbent(v) else 0,
            0 if str(v.get("scope") or "full") == "full" else 1,
            -(max(
                float(buq_v) if (buq_v := _oos_blend_gain(v)) is not None else -1e9,
                float(v["walk_forward_gain"]) if finite_float(v.get("walk_forward_gain")) is not None else -1e9,
                float(v["gain"]) if finite_float(v.get("gain")) is not None else -1e9,
            )),
        )
    )
    if promising:
        lines += [
            "## 1. 高价值本地原型（正双折增益或正交凸融合潜力）",
            "",
            "| 代 | 变体 | 范围 | 机制 / 符号 | uq Δ | pre Δ | wf Δ | err_corr | blend uq Δ | 分组分裂 | 晋级 |",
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
            bwf_cell = _signed(_oos_blend_gain(var), 4)
            if bw is not None and bwf_cell != "–":
                bwf_cell += f" (w={bw:.2g})"
            split_bits: list[str] = []
            if var.get("group_split"):
                split_bits.append("⚠ 分裂")
            gc_v = var.get("gain_concentration") if isinstance(var.get("gain_concentration"), Mapping) else None
            if gc_v and gc_v.get("is_concentrated_patch_risk"):
                sh_v = finite_float(gc_v.get("top1_share"))
                split_bits.append(f"⚠ 增益集中({sh_v:.0%})" if sh_v is not None else "⚠ 增益集中")
            split_s = " / ".join(split_bits) if split_bits else "一致"
            rstage = var.get("relay_stage")
            gen_lbl = f"g{var['generation']}-r{rstage}" if rstage else f"g{var['generation']}"
            scope_cell = f"{var['scope']} [旧在任]" if _is_old_incumbent(var) else str(var["scope"])
            lines.append(
                f"| {gen_lbl} | `{var['name']}` | {scope_cell} | {m_cell.replace('|', '/')} | "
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
            if set(var.get("mechanisms") or ()) & MODE_B_SCOPED_MECHANISMS and not _MODE_B_SCOPE_TAG_RE.search(note):
                note = f"{note} [仅限该 Mode B 配置，不证伪其他训练器/契约]"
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
    if art_lines:
        lines.extend(art_lines)
    return "\n".join(lines).rstrip() + "\n"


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
    transcript_materialized: bool = True,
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

    # Detect unverified multi-window / walk-forward claims (2026-12-01 review: ~20% overstated validation).
    # For episodes beyond MAX_MATERIALIZED_EPISODES whose transcripts were not materialized to disk,
    # label neutrally as ``unmaterialized`` instead of emitting a false unverified-claim warning.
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
        if not has_host_multi:
            if not transcript_materialized and not transcript_text:
                badges.append("unmaterialized")
            else:
                exec_tx = _extract_exec_transcript_text(transcript_text)
                has_cmd_multi = bool(exec_tx and _VERIFY_CMD_RE.search(exec_tx))
                if not has_cmd_multi:
                    badges.append("⚠ 声称多窗/前滚验证但未检出对应记录")
    return f"[{' | '.join(badges)}]" if badges else ""


def curate_round_deltas(
    view: Mapping[str, Any],
    generation: int,
    *,
    task_groups: Mapping[str, str] | None = None,
    diversity: Mapping[str, Any] | None = None,
    harness_templates: Mapping[str, Path] | None = None,
) -> dict[str, Any] | None:
    """Wrap ``playbook.curate_round_deltas`` and annotate stepping-stone ceteris-paribus noops in ``summary``."""

    delta = _playbook_curate_round_deltas(
        view,
        generation,
        task_groups=task_groups,
        diversity=diversity,
        harness_templates=harness_templates,
    )
    if not isinstance(delta, dict):
        return delta
    all_records = build_attribution_records(
        view,
        task_groups=task_groups,
        diversity=diversity,
        harness_templates=harness_templates,
    )
    round_records = [r for r in all_records if int(r.get("generation") or 0) == int(generation)]
    stepping_noops = [
        {
            "label": str(r.get("label") or ""),
            "base_label": str(r.get("base_label") or ""),
            "base_delta": round(float(r["base_hidden_delta"]), 6),
            "incumbent_delta": round(float(r["hidden_delta"]), 6),
        }
        for r in round_records
        if r.get("stepping_stone_noop") is True
        and finite_float(r.get("base_hidden_delta")) is not None
        and finite_float(r.get("hidden_delta")) is not None
    ]
    summary = delta.get("summary")
    if isinstance(summary, dict) and stepping_noops:
        summary["stepping_stone_noops"] = stepping_noops
        summary["stepping_stone_noop_count"] = len(stepping_noops)
        verdicts_detail: dict[str, int] = {}
        for r in round_records:
            v = str(r.get("verdict") or "")
            if v == VERDICT_INEFFECTIVE_NOOP:
                v_key = (
                    "INEFFECTIVE_NOOP_STEPPING_STONE"
                    if r.get("stepping_stone_noop")
                    else "INEFFECTIVE_NOOP_INCUMBENT"
                )
            else:
                v_key = v
            verdicts_detail[v_key] = verdicts_detail.get(v_key, 0) + 1
        summary["verdicts_detail"] = verdicts_detail
    return delta


def build_experience_artifacts(
    view: Mapping[str, Any],
    *,
    prior: Sequence[Mapping[str, Any]] = (),
    task_groups: Mapping[str, str] | None = None,
    diversity: Mapping[str, Any] | None = None,
    harness_templates: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """One-shot deterministic assembly of all VEEL evidence artifacts and structured Playbook state."""

    records = build_attribution_records(
        view,
        task_groups=task_groups,
        diversity=diversity,
        harness_templates=harness_templates,
    )
    playbook = build_experience_playbook(
        view,
        prior=prior,
        task_groups=task_groups,
        diversity=diversity,
        attribution_records=records,
        harness_templates=harness_templates,
    )
    has_rounds = any(int(r.get("generation") or 0) > 0 for r in (view.get("rounds") or ()))
    has_screens = bool(view.get("screens"))
    has_artifacts = bool(view.get("model_artifacts"))
    dead_ends_raw = playbook_dead_ends(playbook)
    # Attach explicit Mode B failure scopes strictly from negative attribution records (full history,
    # never truncated by playbook.py's refs[-6:] display window) so neutral/winning trainers under the
    # same coarse Mode B tag never cross-contaminate and >6 later trials never evict earlier failure scopes.
    neg_ref_verdicts = frozenset({
        VERDICT_CONFIRMED_REGRESSION,
        VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
        VERDICT_INEFFECTIVE_NOOP,
    })
    records_by_ref_key: dict[tuple[int, str], list[Mapping[str, Any]]] = {}
    negative_mode_b_records: list[tuple[set[str], Mapping[str, Any]]] = []
    for rec in records:
        rec_scopes = rec.get("mode_b_scopes")
        if not isinstance(rec_scopes, list) or not rec_scopes:
            continue
        r_key = (int(rec.get("generation") or 0), str(rec.get("label") or rec.get("name") or ""))
        records_by_ref_key.setdefault(r_key, []).append(rec)
        if (
            rec.get("early_pruned")
            or rec.get("timeout_contaminated")
            or rec.get("pareto_structural_pass")
            or str(rec.get("reason") or "") == "pruned_after_replicate_0"
            or str(rec.get("reason") or "").strip().lower() in PARETO_STRUCTURAL_REASONS
        ):
            continue
        rec_verdict = str(rec.get("verdict") or "")
        if rec_verdict in neg_ref_verdicts:
            rec_tags = {
                str(t)
                for t in (*(rec.get("mechanism_tags") or ()), *(rec.get("model_families") or ()))
                if str(t)
            }
            if rec_tags:
                negative_mode_b_records.append((rec_tags, rec))
    scoped_dead_ends: list[dict[str, Any]] = []
    for item in dead_ends_raw:
        entry_copy = dict(item)
        e_tags = set(entry_copy.get("mechanism_tags") or ())
        if entry_copy.get("mechanism_id"):
            e_tags.add(str(entry_copy["mechanism_id"]))
        mb_hits = sorted(e_tags & MODE_B_SCOPED_MECHANISMS)
        if mb_hits:
            mb_hit_set = set(mb_hits)
            collected: list[dict[str, Any]] = []

            def _ingest_rec_scopes(rec_obj: Mapping[str, Any], _dst: list[dict[str, Any]] = collected) -> None:
                for sc in rec_obj.get("mode_b_scopes") or ():
                    if isinstance(sc, Mapping):
                        sc_dict = dict(sc)
                        if sc_dict not in _dst:
                            _dst.append(sc_dict)

            # 1) Full-history scan over negative records matching this entry's Mode B mechanism tags
            for rec_tags, rec in negative_mode_b_records:
                if rec_tags & mb_hit_set:
                    _ingest_rec_scopes(rec)

            # 2) Also include any negative evidence_refs directly referenced by custom/inherited entries
            for ref in entry_copy.get("evidence_refs") or ():
                if not isinstance(ref, Mapping):
                    continue
                ref_verdict = str(ref.get("verdict") or "")
                ref_delta = finite_float(ref.get("attr_delta") if "attr_delta" in ref else ref.get("delta"))
                is_neg_ref = (ref_verdict in neg_ref_verdicts) or (
                    not ref_verdict and ref_delta is not None and ref_delta <= 0.0
                )
                if not is_neg_ref:
                    continue
                ref_key = (int(ref.get("gen") or 0), str(ref.get("cand") or ""))
                for rec in records_by_ref_key.get(ref_key, ()):
                    rec_verdict = str(rec.get("verdict") or "")
                    if rec_verdict and rec_verdict not in neg_ref_verdicts:
                        continue
                    rec_tags = {
                        str(t)
                        for t in (*(rec.get("mechanism_tags") or ()), *(rec.get("model_families") or ()))
                        if str(t)
                    }
                    if rec_tags and not (rec_tags & mb_hit_set):
                        continue
                    _ingest_rec_scopes(rec)
            entry_copy["scoped_mode_b_only"] = True
            entry_copy["mode_b_scopes"] = collected
        scoped_dead_ends.append(entry_copy)
    exp_bank_md = (
        render_experience_bank(playbook)
        if (playbook["entries"] or records or has_screens)
        else ""
    )
    blocked_gains_bank = [r for r in records if r.get("verdict") == VERDICT_HARD_GATE_BLOCKED_GAIN]
    if exp_bank_md and blocked_gains_bank:
        bg_lines = [
            "## 硬门控拦截正向增益（HARD_GATE_BLOCKED_GAIN，未证伪机制，待修复探针/诊断门控）",
            "",
        ]
        for rec in blocked_gains_bank[-6:]:
            mechs = "、".join(MECHANISM_LABELS.get(m, m) for m in (rec.get("mechanism_tags") or ())) or "未分类"
            rc_c = str(rec.get("root_cause_class") or (rec.get("hypothesis") or {}).get("root_cause_class") or "")
            rc_bit = f"；根因 `{rc_c}`" if rc_c else ""
            bg_lines.append(
                f"- `{rec['label']}`（Δ {_signed(rec.get('hidden_delta'), 4)}，"
                f"{rec.get('better', 0)}/{rec.get('tasks', 0)}；机制：{mechs}{rc_bit}；"
                f"拦截门控：`{rec.get('reason') or 'hard_gate_failed'}`）"
            )
        exp_bank_md = exp_bank_md.rstrip() + "\n\n" + "\n".join(bg_lines) + "\n"
    cap_transfer_md = render_capability_transfer_summary(records) if records else ""
    if exp_bank_md and cap_transfer_md:
        exp_bank_md = exp_bank_md.rstrip() + "\n\n" + cap_transfer_md
    return {
        "attribution_records": records,
        "playbook": playbook,
        "playbook_dead_ends": scoped_dead_ends,
        "attribution_md": render_attribution_ledger(records) if records else "",
        "lineage_md": render_lineage_chain(view, records) if (records or has_rounds) else "",
        "trial_journal_md": render_trial_journal(view, records) if (has_screens or has_artifacts) else "",
        "experience_bank_md": exp_bank_md,
    }


__all__ = [
    "ALL_VERDICTS",
    "CAPABILITY_FORMS",
    "DIMENSION_LABELS",
    "EVIDENCE_DELTA_TOL",
    "EXPLORATION_DIMENSIONS",
    "MAX_LEDGER_ROWS",
    "MAX_PLAYBOOK_ENTRIES",
    "MECHANISM_LABELS",
    "MECHANISM_TAXONOMY",
    "MECHANISM_TO_DIM",
    "MODE_B_SCOPED_MECHANISMS",
    "PLAYBOOK_CATEGORIES",
    "PLAYBOOK_OPS",
    "PLAYBOOK_STATUSES",
    "PROPOSAL_FRONTMATTER_TEMPLATE",
    "ROOT_CAUSE_CLASSES",
    "SCHEMA_PLAYBOOK",
    "VERDICT_CONFIRMED_MICRO_STEP",
    "VERDICT_CONFIRMED_REGRESSION",
    "VERDICT_CONFIRMED_WIN",
    "VERDICT_HARD_GATE_BLOCKED_GAIN",
    "VERDICT_INCONCLUSIVE_NOISE",
    "VERDICT_INEFFECTIVE_NOOP",
    "VERDICT_LABELS",
    "VERDICT_LOCAL_TO_HIDDEN_ILLUSION",
    "VERDICT_TRADE_OFF_SPECIALIST",
    "HypothesisSpec",
    "ModeBFailureScope",
    "analyze_screen_ablations",
    "apply_playbook_deltas",
    "attribution_warnings",
    "audit_mechanism_coverage",
    "build_attribution_records",
    "build_experience_artifacts",
    "build_experience_playbook",
    "build_lineage_chain",
    "curate_round_deltas",
    "episode_note_veracity_badge",
    "extract_change_profile",
    "extract_diff_symbols",
    "extract_mode_b_failure_scope",
    "has_meaningful_falsification",
    "hypothesis_warnings",
    "is_mode_b_negative_note",
    "mode_b_falsification_applies",
    "parse_hypothesis",
    "playbook_dead_ends",
    "render_attribution_ledger",
    "render_capability_transfer_summary",
    "render_evolve_experience_summary",
    "render_experience_bank",
    "render_lineage_chain",
    "render_trial_journal",
    "scope_mode_b_note",
    "strip_hypothesis_frontmatter",
    "summarize_screen_batch",
    "verify_playbook_delta",
]
