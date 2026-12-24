"""Comprehensive unit, integration, and real-ledger replay tests for VEEL (ecogym.evolution.experience)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.agent import Session
from ecogym.episodes.judge import Limits, Run, report_of
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.evidence import lessons, write_evidence
from ecogym.evolution.evolver import (
    PROPOSAL_MIN,
    EvolverSettings,
    EvolverTools,
    _discovery_bottleneck_hint,
    _proposal_body_text,
    _synthesize_summary,
    _variant_diff_meta,
    brief,
    run_evolver,
    template_digest,
)
from ecogym.evolution.experience import (
    MAX_LEDGER_ROWS,
    MAX_PLAYBOOK_ENTRIES,
    PROPOSAL_FRONTMATTER_TEMPLATE,
    VERDICT_CONFIRMED_MICRO_STEP,
    VERDICT_CONFIRMED_REGRESSION,
    VERDICT_CONFIRMED_WIN,
    VERDICT_INCONCLUSIVE_NOISE,
    VERDICT_INEFFECTIVE_NOOP,
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    VERDICT_TRADE_OFF_SPECIALIST,
    analyze_screen_ablations,
    apply_playbook_deltas,
    build_attribution_records,
    build_experience_artifacts,
    build_experience_playbook,
    build_lineage_chain,
    curate_round_deltas,
    episode_note_veracity_badge,
    extract_change_profile,
    extract_diff_symbols,
    has_meaningful_falsification,
    hypothesis_warnings,
    parse_hypothesis,
    playbook_dead_ends,
    render_attribution_ledger,
    render_experience_bank,
    render_lineage_chain,
    render_trial_journal,
    summarize_screen_batch,
    verify_playbook_delta,
)
from ecogym.evolution.fold import EVENT_KINDS, fold
from ecogym.evolution.loop import Evolution, EvolveConfig
from ecogym.harness import Harness, fork
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers import Genome
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench, synthetic_task


def _make_harness(
    root: Path,
    *,
    name: str = "h",
    summary: str = "test harness",
    predictor: str = "SCALE = 1.0\nclass Predictor:\n    def fit(self, history, spec):\n        pass\n",
) -> Harness:
    (root / "template" / "ecotk").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{summary}"\n\n[agent]\nmodel = "deepseek-v4-flash"\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text("Use walk_forward/1 validation.\n", encoding="utf-8")
    (root / "memory" / "lessons.md").write_text("- Keep features causal.\n", encoding="utf-8")
    (root / "template" / "predictor.py").write_text(predictor, encoding="utf-8")
    (root / "template" / "ecotk" / "backtest.py").write_text(
        "def windows(df, spec):\n    _ = spec.get('local_fit_end')\n    return []\n",
        encoding="utf-8",
    )
    return Harness.load(root)


def _mock_gateway() -> SimpleNamespace:
    return SimpleNamespace(has_deepseek=True, on_call=None, usage=dict, token_budget=100_000, deadline=0.0)


def _fake_session() -> Session:
    return Session(
        status="finished",
        exit_code=0,
        killed=None,
        seconds=1.0,
        tokens=100,
        metered_tokens=100,
        llm_calls=1,
        answered_calls=1,
        failed_calls=0,
        refused_calls=0,
        trajectory={},
        final_text="done",
        activity={},
    )


def _candidate(
    name: str,
    *,
    digest: str,
    parent: str,
    delta: float,
    adopted: bool = False,
    status: str = "not_adopted",
    summary: str = "",
    proposal: str = "",
    changes: list[dict] | None = None,
    smoke: dict | None = None,
    tasks: list[dict] | None = None,
    horizons: dict | None = None,
    groups: dict | None = None,
    cells: dict | None = None,
    reason: str = "below_practical_delta",
    base: dict | None = None,
) -> dict:
    task_rows = tasks if tasks is not None else [
        {"task": f"ecology.dsA.crop@1:t{i}", "delta": delta, "reason": "better" if delta > 0 else "within_uncertainty"}
        for i in range(4)
    ]
    dec: dict = {
        "adopted": adopted,
        "reason": "improved" if adopted else reason,
        "delta": delta,
        "interval": [delta - 0.002, delta + 0.002],
        "tasks": task_rows,
        "cells": cells or {},
    }
    if horizons is not None:
        dec["horizons"] = horizons
    if groups is not None:
        dec["groups"] = groups
    return {
        "name": name,
        "digest": digest,
        "parent": parent,
        "base": base,
        "status": "adopted" if adopted else status,
        "summary": summary,
        "proposal": proposal,
        "changes": changes or [],
        "smoke": smoke or {},
        "decision": dec,
    }


class HypothesisAndTaxonomyTests(unittest.TestCase):
    def test_parse_hypothesis_frontmatter_and_edge_cases(self) -> None:
        proposal = (
            "---\r\n"
            "base: g2a  # archived stepping stone\r\n"
            "evidence_refs: [triage.md:residual_profile]\r\n"
            "mechanism_tags: [cross_target_coupling, nonlinear_model_family]\r\n"
            "edit_scope:\r\n"
            "  - template_feature\r\n"
            "  - template_model\r\n"
            "expected_direction: {overall: '+', h1: up, h6: '+', h24: '0'}\r\n"
            "expected_groups:\r\n"
            "  all: '+'\r\n"
            'falsification: "若 h=6 退化 >0.003 或 2019 组转负则推翻"\r\n'
            "ablation_variants: [v_only_ct, v_only_tree, v_both]\r\n"
            "---\r\n"
            "# 候选 a\n\n正文说明足够长。\n"
        )
        spec = parse_hypothesis(proposal)
        self.assertTrue(spec.has_frontmatter)
        self.assertEqual(spec.base, "g2a")
        self.assertEqual(spec.evidence_refs, ("triage.md:residual_profile",))
        self.assertEqual(spec.mechanism_tags, ("cross_target_coupling", "nonlinear_model_family"))
        self.assertEqual(spec.edit_scope, ("template_feature", "template_model"))
        self.assertEqual(spec.expected_direction, {"overall": "+", "h1": "+", "h6": "+", "h24": "0"})
        self.assertEqual(spec.expected_groups, {"all": "+"})
        self.assertIn("推翻", spec.falsification)
        self.assertEqual(spec.ablation_variants, ("v_only_ct", "v_only_tree", "v_both"))
        self.assertEqual(spec.parse_warnings, ())
        # Complete ablated proposal emits zero hypothesis warnings
        self.assertEqual(hypothesis_warnings(proposal, template_mechanisms=spec.mechanism_tags), [])

        # Missing / empty / malformed frontmatter handled cleanly without crashing
        self.assertFalse(parse_hypothesis(None).has_frontmatter)
        self.assertFalse(parse_hypothesis("").has_frontmatter)
        self.assertFalse(parse_hypothesis("# plain markdown\nno frontmatter").has_frontmatter)
        malformed = "---\nnot_a_key_value_line\nmechanism_tags: [foo]\n---\nBody"
        mspec = parse_hypothesis(malformed)
        self.assertTrue(mspec.has_frontmatter)
        self.assertEqual(mspec.mechanism_tags, ("foo",))
        self.assertTrue(mspec.parse_warnings)

        # Untouched pre-populated proposal template MUST still have body length < PROPOSAL_MIN!
        untouched = (
            PROPOSAL_FRONTMATTER_TEMPLATE.format(base="incumbent")
            + "\n# 候选 a\n\n## 起点\n\n## 改了什么\n\n## 依据\n\n## 预期\n\n## 风险\n"
        )
        self.assertLess(len(_proposal_body_text(untouched)), PROPOSAL_MIN)

        # Missing frontmatter warns gently on real proposal, stays silent on placeholder
        self.assertTrue(hypothesis_warnings("# 候选 a\n\n" + "详细说明" * 30, is_placeholder=False))
        self.assertEqual(hypothesis_warnings("# 候选 a\n\n" + "详细说明" * 30, is_placeholder=True), [])

        # Multi-mechanism bundle without ablation_variants warns CONFOUNDED_BUNDLE
        bundled = (
            "---\nmechanism_tags: [cross_target_coupling, nonlinear_model_family]\n"
            "expected_direction: {overall: '+'}\nfalsification: 'fail if negative'\n---\nbody"
        )
        b_warns = hypothesis_warnings(bundled, template_mechanisms=("cross_target_coupling", "nonlinear_model_family"))
        self.assertTrue(any("CONFOUNDED_BUNDLE" in w for w in b_warns))

    def test_taxonomy_prose_isolation_and_negation_stripping(self) -> None:
        # Pure prose change talking about template concepts must NOT trigger template mechanisms
        prose_changes = [{
            "path": "memory/lessons.md",
            "status": "modified",
            "patch": "+不要调 PROFILE_SHRINK，也不要退回基线或滥用 ExtraTreesRegressor\n",
        }]
        prof_prose = extract_change_profile(
            prose_changes,
            summary="流程候选：补充 PROFILE_SHRINK 与 ExtraTreesRegressor 教训；模板不变",
        )
        self.assertTrue(prof_prose["is_prose_only"])
        self.assertEqual(prof_prose["mechanism_tags"], ["harness_workflow_prose"])
        self.assertEqual(prof_prose["dimensions"], ["harness_workflow"])

        # Negation clauses like '锚点与数值卫生不变' must NOT trigger numeric_hygiene_guard / anchor
        code_changes = [{
            "path": "template/predictor.py",
            "status": "modified",
            "patch": (
                "@@ -10,2 +10,5 @@ def fit(self, history, spec):\n"
                "+TREE_DEPTH = 4\n"
                "+def _build_gbr():\n"
                "+    return HistGradientBoostingRegressor(max_depth=TREE_DEPTH)\n"
            ),
        }]
        scopes, syms = extract_diff_symbols(code_changes)
        self.assertIn("template_code", scopes)
        self.assertIn("fit", syms)
        self.assertIn("TREE_DEPTH", syms)
        self.assertIn("_build_gbr", syms)

        prof_code = extract_change_profile(
            code_changes,
            summary="加入梯度提升树成员，锚点与数值卫生不变，三成员集成不变",
        )
        self.assertEqual(prof_code["mechanism_tags"], ["gbdt"])
        self.assertNotIn("numeric_hygiene_guard", prof_code["mechanism_tags"])
        self.assertNotIn("multi_scale_ensemble", prof_code["mechanism_tags"])


class AttributionLineagePlaybookTests(unittest.TestCase):
    def test_all_six_verdicts_expectations_lineage_and_cycle_safety(self) -> None:
        prop_surprise = (
            "---\nbase: incumbent\nmechanism_tags: [horizon_scalar_reweight]\n"
            "expected_direction: {overall: '+', h6: '+'}\nexpected_groups: {all: '+'}\n"
            "falsification: 'if h6 drops'\n---\n调长时距权重"
        )
        view = {
            "run_id": "evo:synth1",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_g1a",
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "d_seed",
                    "finished": True,
                    "outcome": "adopted",
                    "adopted": "a",
                    "candidates": [
                        _candidate(
                            "a", digest="d_g1a", parent="d_seed", delta=0.012, adopted=True,
                            summary="三成员集成 + 梯度提升树",
                            changes=[{"path": "template/predictor.py", "patch": "+HistGradientBoostingRegressor()\n"}],
                            smoke={"score": 0.21, "incumbent_score": 0.20},
                            horizons={"1": 0.020, "6": 0.008, "24": 0.006},
                            groups={"dsA": {"delta": 0.011}, "dsB": {"delta": 0.013}},
                        ),
                        _candidate(
                            "b", digest="d_g1b", parent="d_seed", delta=0.0032, adopted=False,
                            summary="锚点一致性修复",
                            changes=[{"path": "template/predictor.py", "patch": "+anchor_consistent = True\n"}],
                            smoke={"score": 0.203, "incumbent_score": 0.20},
                            horizons={"1": 0.004, "6": 0.003, "24": 0.002},
                        ),
                    ],
                },
                {
                    "generation": 2,
                    "incumbent": "d_g1a",
                    "finished": True,
                    "outcome": "kept",
                    "candidates": [
                        # LOCAL_TO_HIDDEN_ILLUSION + expectation surprise
                        _candidate(
                            "a", digest="d_g2a", parent="d_g1a", delta=-0.0025, adopted=False,
                            summary="PROFILE_SHRINK 0.5->0.35",
                            proposal=prop_surprise,
                            changes=[{"path": "template/predictor.py", "patch": "+PROFILE_SHRINK = 0.35\n"}],
                            smoke={"score": 0.218, "incumbent_score": 0.210},
                            horizons={"1": 0.0, "6": -0.006, "24": -0.001},
                            groups={"dsA": {"delta": -0.002}, "dsB": {"delta": -0.003}},
                        ),
                        # TRADE_OFF_SPECIALIST (horizon split) + legacy cells reconstruction (no horizons key)
                        _candidate(
                            "b", digest="d_g2b", parent="d_g1a", delta=0.0020, adopted=False,
                            summary="物理驱动优先级外生列扩展",
                            proposal="---\nmechanism_tags: [exog_feature_engineering]\n---\n外生列扩展",
                            changes=[{"path": "template/predictor.py", "patch": "+exog_priority = ['rad']\n"}],
                            smoke={"score": 0.212, "incumbent_score": 0.210},
                            cells={"air@1": 0.014, "rh@1": 0.012, "air@24": -0.005, "rh@24": -0.004},
                        ),
                        # INEFFECTIVE_NOOP (high err_corr + near-zero delta)
                        _candidate(
                            "c", digest="d_g2c", parent="d_g1a", delta=0.0002, adopted=False,
                            summary="在线 EMA 偏差漂移修正",
                            proposal="---\nmechanism_tags: [online_ema_bias]\n---\nEMA 修正",
                            changes=[{"path": "template/predictor.py", "patch": "+ema_bias = 0.01\n"}],
                            smoke={"score": 0.2101, "incumbent_score": 0.210, "err_corr": 0.9992},
                            tasks=[{"task": f"ecology.dsA.crop@1:t{i}", "delta": 0.0002} for i in range(4)],
                        ),
                        # CONFIRMED_REGRESSION
                        _candidate(
                            "d", digest="d_g2d", parent="d_g1a", delta=-0.0085, adopted=False,
                            summary="因果尾部均值偏差直接回加",
                            proposal="---\nmechanism_tags: [tail_bias_calibration]\n---\n尾部偏差回加",
                            changes=[{"path": "template/predictor.py", "patch": "+tail_bias = -0.1\n"}],
                            smoke={"score": 0.205, "incumbent_score": 0.210},
                            tasks=[{"task": "ecology.dsA.crop@1:t0", "delta": -0.02, "reason": "credible_regression"}],
                        ),
                        # INCONCLUSIVE_NOISE
                        _candidate(
                            "e", digest="d_g2e", parent="d_g1a", delta=0.0003, adopted=False,
                            summary="跨目标耦合微调",
                            changes=[{"path": "template/predictor.py", "patch": "+cross_target = 1\n"}],
                            smoke={"score": 0.2102, "incumbent_score": 0.210},
                            tasks=[
                                {"task": "t0", "delta": 0.002}, {"task": "t1", "delta": -0.001},
                                {"task": "t2", "delta": 0.001}, {"task": "t3", "delta": -0.001},
                            ],
                        ),
                    ],
                },
            ],
        }
        recs = build_attribution_records(view)
        by_lbl = {r["label"]: r for r in recs}
        self.assertEqual(by_lbl["g1a"]["verdict"], VERDICT_CONFIRMED_WIN)
        self.assertEqual(by_lbl["g1b"]["verdict"], VERDICT_CONFIRMED_MICRO_STEP)
        self.assertEqual(by_lbl["g2a"]["verdict"], VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
        self.assertEqual(by_lbl["g2b"]["verdict"], VERDICT_TRADE_OFF_SPECIALIST)
        self.assertEqual(by_lbl["g2c"]["verdict"], VERDICT_INEFFECTIVE_NOOP)
        self.assertEqual(by_lbl["g2d"]["verdict"], VERDICT_CONFIRMED_REGRESSION)
        self.assertEqual(by_lbl["g2e"]["verdict"], VERDICT_INCONCLUSIVE_NOISE)

        # Legacy cell->horizon reconstruction worked on g2b
        self.assertAlmostEqual(by_lbl["g2b"]["horizons"][1], 0.013, places=3)
        self.assertAlmostEqual(by_lbl["g2b"]["horizons"][24], -0.0045, places=3)

        # Expectation check caught g2a's surprises
        exp_c = by_lbl["g2a"]["expectation_check"]
        self.assertEqual(exp_c["checked"], 4)
        self.assertEqual(exp_c["matched"], 0)
        self.assertTrue(any("h=6" in s for s in exp_c["surprises"]))

        # Render attribution ledger and lineage chain
        attr_md = render_attribution_ledger(recs)
        self.assertIn("LOCAL_TO_HIDDEN_ILLUSION", attr_md)
        self.assertIn("CONFIRMED_MICRO_STEP", attr_md)
        lineage = build_lineage_chain(view, recs)
        self.assertEqual(len(lineage["hops"]), 1)
        self.assertEqual(lineage["hops"][0]["label"], "g1a")
        self.assertEqual(len(lineage["incumbent_failed_branches"]), 5)
        lineage_md = render_lineage_chain(view, recs)
        self.assertIn("g1a", lineage_md)
        self.assertIn("g2a", lineage_md)

        # Cycle safety: cyclic parent pointers terminate cleanly
        cyclic_recs = [
            {**by_lbl["g1a"], "digest": "x", "parent": "y", "adopted": True},
            {**by_lbl["g1a"], "digest": "y", "parent": "x", "adopted": True},
        ]
        cyclic_chain = build_lineage_chain({"seed": {"digest": "s"}, "incumbent": "x"}, cyclic_recs)
        self.assertLessEqual(len(cyclic_chain["hops"]), 2)

        # Playbook lifecycle & coverage audit
        pb = build_experience_playbook(view)
        entries_by_m = {e["mechanism_id"]: e for e in pb["entries"]}
        self.assertEqual(entries_by_m["gbdt"]["status"], "absorbed_in_incumbent")
        self.assertEqual(entries_by_m["horizon_scalar_reweight"]["category"], "overfit_trap")
        self.assertEqual(entries_by_m["tail_bias_calibration"]["status"], "refuted")
        self.assertEqual(entries_by_m["exog_feature_engineering"]["status"], "contested")
        self.assertIn("harness_workflow", pb["coverage"]["blind_spots"])
        pb_md = render_experience_bank(pb)
        self.assertIn("已合入当前在任模板", pb_md)
        self.assertIn("本地→隐藏期过拟合陷阱", pb_md)
        self.assertIn("七维正交机制覆盖度审计", pb_md)

    def test_anti_hallucination_delta_gate_lifecycle_and_cross_run_isolation(self) -> None:
        base_rec = {
            "generation": 1, "name": "a", "label": "g1a", "digest": "da", "parent": "seed",
            "base_label": "incumbent", "base_digest": "seed", "status": "not_adopted", "adopted": False,
            "summary": "test", "mechanism_tags": ["cross_target_coupling"], "edit_scopes": ["template_code"],
            "changed_symbols": ["_feat"], "dimensions": ["cross_target"], "confounded": False,
            "is_prose_only": False, "hypothesis": {}, "local_uq_delta": 0.004, "local_pre_delta": None,
            "local_wf_gain": None, "err_corr": None, "hidden_delta": 0.0035, "interval": [0.001, 0.006],
            "reason": "below_practical_delta", "better": 4, "tasks": 4, "win_share": 1.0,
            "horizons": {1: 0.006}, "groups": {}, "verdict": VERDICT_CONFIRMED_MICRO_STEP,
            "verdict_flags": [], "expectation_check": {"checked": 0, "matched": 0, "surprises": []},
        }
        ops = [
            # Valid SUPPORT with exact matching delta & verdict -> ACCEPTED
            {"op": "SUPPORT", "id": "exp-cross_target_coupling",
             "evidence_refs": [{"gen": 1, "cand": "g1a", "verdict": VERDICT_CONFIRMED_MICRO_STEP, "delta": 0.0035}]},
            # Fabricated candidate -> REJECTED
            {"op": "SUPPORT", "id": "exp-cross_target_coupling",
             "evidence_refs": [{"gen": 9, "cand": "g9z", "delta": 0.05}]},
            # Hallucinated delta mismatch -> REJECTED
            {"op": "SUPPORT", "id": "exp-cross_target_coupling",
             "evidence_refs": [{"gen": 1, "cand": "g1a", "delta": 0.045}]},
            # Hallucinated verdict mismatch -> REJECTED
            {"op": "REFUTE", "id": "exp-cross_target_coupling",
             "evidence_refs": [{"gen": 1, "cand": "g1a", "verdict": VERDICT_CONFIRMED_REGRESSION, "delta": 0.0035}]},
            # Missing evidence_refs on SUPPORT -> REJECTED
            {"op": "SUPPORT", "id": "exp-cross_target_coupling", "evidence_refs": []},
            # Unknown op -> REJECTED
            {"op": "OVERWRITE_ALL", "id": "exp-cross_target_coupling"},
        ]
        accepted, rejected = verify_playbook_delta(ops, [base_rec])
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 5)
        reasons = [r["reason"] for r in rejected]
        self.assertTrue(any("unknown_evidence_ref" in r for r in reasons))
        self.assertTrue(any("delta_mismatch" in r for r in reasons))
        self.assertTrue(any("verdict_mismatch" in r for r in reasons))
        self.assertIn("missing_evidence_refs", reasons)

        # Cap enforcement at MAX_PLAYBOOK_ENTRIES
        many_adds = [
            {"op": "ADD", "id": f"exp-custom-{i:03d}", "title": f"t{i}", "category": "confirmed_mechanism",
             "mechanism_tags": [f"custom_{i}"]}
            for i in range(MAX_PLAYBOOK_ENTRIES + 12)
        ]
        applied, rej_cnt = apply_playbook_deltas([], [{"generation": 1, "source": "curated", "ops": many_adds}], [])
        self.assertEqual(rej_cnt, 0)
        self.assertEqual(len(applied), MAX_PLAYBOOK_ENTRIES)

        # Cross-run isolation: prior run confirmed entries downgrade to inherited_provisional
        prior_run = {
            "run_id": "evo:prior1",
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "d1",
            "rounds": [{
                "generation": 1, "incumbent": "s0", "finished": True, "outcome": "adopted", "adopted": "a",
                "candidates": [_candidate(
                    "a", digest="d1", parent="s0", delta=0.015, adopted=True,
                    summary="短时距二阶动量特征",
                    changes=[{"path": "template/predictor.py", "patch": "+momentum = x - y\n"}],
                )],
            }],
        }
        cur_empty = {"run_id": "evo:cur1", "seed": {"digest": "s0", "name": "seed"}, "incumbent": "s0", "rounds": []}
        pb_isolated = build_experience_playbook(cur_empty, prior=())
        self.assertEqual(pb_isolated["entries"], [])
        pb_with_prior = build_experience_playbook(cur_empty, prior=[prior_run])
        self.assertEqual(len(pb_with_prior["entries"]), 1)
        self.assertEqual(pb_with_prior["entries"][0]["status"], "inherited_provisional")

    def test_deprecated_lifecycle_after_two_consecutive_post_positive_failures(self) -> None:
        ct_prop = "---\nmechanism_tags: [cross_target_coupling]\n---\n跨目标特征"
        view = {
            "run_id": "evo:decay",
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "s0",
            "rounds": [
                {"generation": 1, "incumbent": "s0", "finished": True, "candidates": [
                    _candidate("a", digest="d1", parent="s0", delta=0.003, summary="跨目标特征",
                               proposal=ct_prop,
                               changes=[{"path": "template/predictor.py", "patch": "+cross_target = 1\n"}],
                               smoke={"score": 0.203, "incumbent_score": 0.200}),
                ]},
                {"generation": 2, "incumbent": "s0", "finished": True, "candidates": [
                    _candidate("a", digest="d2", parent="s0", delta=0.0001, summary="跨目标特征 v2",
                               proposal=ct_prop,
                               changes=[{"path": "template/predictor.py", "patch": "+cross_target = 2\n"}],
                               smoke={"score": 0.2001, "incumbent_score": 0.200, "err_corr": 0.999}),
                ]},
                {"generation": 3, "incumbent": "s0", "finished": True, "candidates": [
                    _candidate("a", digest="d3", parent="s0", delta=0.0001, summary="跨目标特征 v3",
                               proposal=ct_prop,
                               changes=[{"path": "template/predictor.py", "patch": "+cross_target = 3\n"}],
                               smoke={"score": 0.2001, "incumbent_score": 0.200, "err_corr": 0.999}),
                ]},
            ],
        }
        pb = build_experience_playbook(view)
        entry = next(e for e in pb["entries"] if e["mechanism_id"] == "cross_target_coupling")
        self.assertEqual(entry["status"], "deprecated")

    def test_screen_trial_journal_and_ablation_decomposition(self) -> None:
        batch = summarize_screen_batch(
            generation=2,
            scope="fast",
            incumbent_digest="inc_dig",
            incumbent_mean=0.200,
            tasks=["t1", "t2"],
            results=[
                {"name": "v_only_ct", "status": "ok", "mean": 0.204, "gain": 0.004, "pre_gain": 0.003,
                 "walk_forward_gain": 0.0035, "err_corr": 0.97, "better": 2, "worse": 0},
                {"name": "v_only_et", "status": "ok", "mean": 0.199, "gain": -0.001, "pre_gain": 0.002,
                 "walk_forward_gain": 0.0005, "err_corr": 0.89, "blend_wf_gain": 0.0042, "better": 1, "worse": 1},
                {"name": "v_ct_plus_et", "status": "ok", "mean": 0.209, "gain": 0.009, "pre_gain": 0.006,
                 "walk_forward_gain": 0.0075, "err_corr": 0.92, "better": 2, "worse": 0},
                {"name": "v_bad_tail", "status": "ok", "mean": 0.175, "gain": -0.025, "pre_gain": -0.020,
                 "walk_forward_gain": -0.0225, "err_corr": 0.94, "group_split": True},
            ],
            seconds=4.2,
            variant_diffs={
                "v_only_ct": {
                    "changed_symbols": ["_cross_feat"], "mechanisms": ["cross_target_coupling"],
                    "added": 8, "removed": 0,
                },
                "v_only_et": {
                    "changed_symbols": ["_extra_trees"], "mechanisms": ["nonlinear_model_family"],
                    "added": 12, "removed": 0,
                },
                "v_ct_plus_et": {
                    "changed_symbols": ["_cross_feat", "_extra_trees"],
                    "mechanisms": ["cross_target_coupling", "nonlinear_model_family"],
                    "added": 20, "removed": 0,
                },
                "v_bad_tail": {
                    "changed_symbols": ["_tail_bias"], "mechanisms": ["tail_bias_calibration"],
                    "added": 5, "removed": 0,
                },
            },
        )
        ablations = analyze_screen_ablations([batch])
        self.assertEqual(len(ablations), 1)
        row = ablations[0]
        self.assertEqual(row["combined"], "v_ct_plus_et")
        self.assertEqual(row["metric"], "wf")
        self.assertAlmostEqual(row["interaction"], 0.0075 - 0.0035 - 0.0005, places=4)
        self.assertEqual(row["verdict"], "正向协同")

        journal_md = render_trial_journal({"screens": [batch]})
        self.assertIn("v_only_et", journal_md)  # retained orthogonal blend lead even with solo gain < 0!
        self.assertIn("v_bad_tail", journal_md)  # retained falsified prototype
        self.assertIn("单因子消融边际贡献与交互分解", journal_md)
        self.assertIn("正向协同", journal_md)


class InnerLoopLessonsBadgeTests(unittest.TestCase):
    def test_lessons_veracity_badges_and_unverified_claim_detection(self) -> None:
        rec_win = {
            "episode": "ep:1", "task_id": "t1", "harness": {"digest": "h1" * 16},
            "scored": {"score": 0.240, "status": "ok", "start": False},
            "evaluations": [{"local_selection": {"pre_delta": 0.01}}],
            "submissions": [],
            "notes": [{"kind": "lesson", "text": "前滚验证多窗口均提升，加入短差分特征有效"}],
        }
        rec_rev = {
            "episode": "ep:2", "task_id": "t1", "harness": {"digest": "h1" * 16},
            "scored": {"score": 0.180, "status": "ok", "start": False},
            "evaluations": [{"local_selection": {}}],
            "submissions": [],
            "notes": [{"kind": "finding", "text": "多窗口滚动验证均改善，把 rh@6 置零后本地更好"}],
        }
        rec_start = {
            "episode": "ep:3", "task_id": "t1", "harness": {"digest": "h1" * 16},
            "scored": {"score": 0.210, "status": "ok", "start": True},
            "evaluations": [],
            "submissions": [],
            "notes": [{"kind": "dead_end", "text": "单窗调参无效"}],
        }
        rec_timeout = {
            "episode": "ep:4", "task_id": "t1", "harness": {"digest": "h1" * 16},
            "scored": {"score": -0.5, "status": "timeout", "start": True},
            "evaluations": [],
            "submissions": [],
            "notes": [{"kind": "finding", "text": "超时异常笔记"}],
        }
        tpl_scores = {("h1" * 16, "t1"): 0.210}
        b_win = episode_note_veracity_badge(rec_win, rec_win["notes"][0]["text"], template_score=0.210)
        self.assertIn("隐藏期 +0.030 ✅", b_win)
        self.assertNotIn("声称多窗/前滚验证但未检出对应记录", b_win)  # genuinely had pre_delta!

        b_rev = episode_note_veracity_badge(rec_rev, rec_rev["notes"][0]["text"], template_score=0.210)
        self.assertIn("隐藏期 -0.030 ❌ 反转", b_rev)
        self.assertIn("声称多窗/前滚验证但未检出对应记录", b_rev)  # claimed multi-window without any host/cmd record!

        b_start = episode_note_veracity_badge(rec_start, rec_start["notes"][0]["text"], template_score=0.210)
        self.assertIn("未替换模板 · 仅本地观察", b_start)

        b_to = episode_note_veracity_badge(rec_timeout, rec_timeout["notes"][0]["text"], template_score=0.210)
        self.assertIn("裁判异常未确认", b_to)

        md = lessons([rec_win, rec_rev, rec_start, rec_timeout], {"h1" * 16: "g1a"}, template_scores=tpl_scores)
        self.assertIn("✅", md)
        self.assertIn("❌ 反转", md)
        self.assertIn("声称多窗/前滚验证但未检出对应记录", md)


class IntegrationAndReplayTests(unittest.TestCase):
    def test_fold_round_playbook_and_evolver_screen_end_to_end(self) -> None:
        self.assertIn("evolver_screen", EVENT_KINDS)
        self.assertIn("playbook_updated", EVENT_KINDS)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            stage = synthetic_bench().stage("model_selection")
            unscored = np.zeros(len(stage.cells), dtype=int)
            better = Evaluation(Genome("cand"), stage, stage.observed.copy(), unscored)
            base = Evaluation(Genome("inc"), stage, stage.baseline.copy(), unscored)
            tasks = [SimpleNamespace(id=f"ecology.ds{i % 2}.crop@1:t{i}", dataset=f"ds{i % 2}") for i in range(4)]
            harnesses = {name: SimpleNamespace(digest=name) for name in ("inc", "cand")}
            suite = SimpleNamespace(
                id="s", title="s", train=[t.id for t in tasks], holdout=[], digest="sd",
                gates=SuiteGates(), tasks=lambda _: tasks,
            )
            config = EvolveConfig(suite="s", harness="seed", template_fast_track=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(config, ledger_path)
            run_id = "evo:veel-e2e"
            with Ledger(ledger_path) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "seed": {"digest": "inc", "name": "seed"},
                    "suite": {"id": "s", "digest": "sd", "train": [t.id for t in tasks]},
                    "config": config.to_dict(),
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "inc"})
                ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "inc", "outcome": "baseline"})

            fast_entries = [
                {"episode": f"fast:{ver}-{t.id}", "task": t.id, "harness": ver, "role": role,
                 "candidate": cname, "replicate": 0, "status": "finished", "score": 0.0,
                 "predictions": "p.npz", "fast_track": True}
                for t in tasks
                for role, cname, ver in (("incumbent", None, "inc"), ("candidate", "a", "cand"))
            ]

            def propose(rid, gen, *args):
                evo._log(rid, "evolver_screen", {
                    "generation": gen, "scope": "fast", "incumbent": "inc", "incumbent_mean": 0.1,
                    "task_count": 2, "seconds": 1.2,
                    "variants": [{"name": "v_tree", "status": "ok", "gain": 0.02, "walk_forward_gain": 0.015,
                                  "err_corr": 0.91, "blend_wf_gain": 0.018, "mechanisms": ["nonlinear_model_family"],
                                  "changed_symbols": ["_tree"]}],
                })
                evo._log(rid, "candidate_proposed", {
                    "generation": gen, "name": "a", "digest": "cand", "parent": "inc",
                    "summary": "新增 HistGradientBoostingRegressor 残差成员",
                    "changes": [{
                        "path": "template/predictor.py", "status": "modified", "added": 1, "removed": 0,
                        "patch": "+HistGradientBoostingRegressor()\n",
                    }],
                    "smoke": {"score": 0.22, "incumbent_score": 0.10},
                })
                return [{"name": "a", "digest": "cand", "harness": harnesses["cand"], "template_only": True}]

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_propose", side_effect=propose),
                patch.object(evo, "_fast_track_templates", return_value=fast_entries),
                patch.object(evo, "_evaluation", side_effect=lambda e: better if e["role"] == "candidate" else base),
                patch.object(evo, "_record_template_attribution"),
            ):
                v0 = evo.view(run_id)
                evo._round(run_id, v0, evo.state(v0))

            v1 = evo.view(run_id)
            self.assertEqual(len(v1["screens"]), 1)
            self.assertEqual(len(v1["playbook_deltas"]), 1)
            self.assertEqual(v1["rounds"][-1]["playbook_update"]["source"], "deterministic")
            self.assertEqual(v1["rounds"][-1]["playbook_update"]["ops"][0]["op"], "MARK_ABSORBED")

            # write_evidence writes all 4 VEEL artifacts cleanly
            ev_dir = root / "evidence"
            with Ledger(ledger_path) as ledger:
                meta = write_evidence(
                    ev_dir, ledger=ledger, view=v1, tasks=[t.id for t in tasks],
                    names={"inc": "seed", "cand": "g1a"}, prior=[],
                )
            self.assertTrue(meta["attribution"])
            self.assertTrue(meta["lineage_chain"])
            self.assertTrue(meta["trial_journal"])
            self.assertTrue(meta["experience_bank"])
            self.assertTrue((ev_dir / "attribution_ledger.md").is_file())
            self.assertTrue((ev_dir / "lineage_chain.md").is_file())
            self.assertTrue((ev_dir / "trial_journal.md").is_file())
            self.assertTrue((ev_dir / "experience_bank.md").is_file())

    def test_evolver_tools_dynamic_playbook_dead_end_and_screen_logging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            inc = _make_harness(root / "inc")
            logged: list[tuple[str, dict]] = []
            pb_dead = [{
                "id": "exp-tail_bias_calibration",
                "mechanism_id": "tail_bias_calibration",
                "mechanism_tags": ["tail_bias_calibration"],
                "category": "overfit_trap",
                "status": "refuted",
                "title": "因果尾部均值偏差直接回加",
                "condition": "本地→隐藏期同号率 0/2（出现 2 次显著反转）",
                "guidance": "严禁直接加回尾部均值偏差",
                "harmful_count": 2,
                "evidence_refs": [{"gen": 2, "cand": "g2a", "delta": -0.045}],
            }]
            tools = EvolverTools(
                root=root / "sess",
                incumbent=inc,
                names=("a",),
                tag="t",
                smoke=bench,
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600,
                usage=dict,
                event=lambda kind, body: logged.append((kind, body)),
                generation=3,
                playbook_dead_ends=pb_dead,
            )
            # Dynamic Playbook warning fires via explicit frontmatter mechanism_tags without legacy regex clusters
            tools._edits["a"] = (
                {"template/predictor.py:tail_bias = float(np.mean(resid[-24:]))"},
                {"template/predictor.py:tail_bias = float(np.mean(resid[-24:]))"},
            )
            prop_no_falsif = "---\nmechanism_tags: [tail_bias_calibration]\n---\n尝试尾部均值偏差回加"
            warns_no_falsif = tools.dead_end_warnings("a", proposal=prop_no_falsif)
            self.assertTrue(any("反转陷阱预警" in w and "g2a(-0.0450)" in w for w in warns_no_falsif))
            self.assertTrue(any("falsification" in w for w in warns_no_falsif))

            # When falsification explicitly states a broken boundary condition, warning acknowledges it
            prop_with_falsif = (
                "---\nmechanism_tags: [tail_bias_calibration]\n"
                "falsification: '仅在 ACF>0.6 时启用有界阻尼，打破旧无界加回条件'\n---\n"
            )
            warns_with_falsif = tools.dead_end_warnings("a", proposal=prop_with_falsif)
            self.assertTrue(any("已检测到你在 falsification 中声明了破界条件" in w for w in warns_with_falsif))

            # screen_templates emits evolver_screen event
            vdir = tools.work / "variants" / "v_demo"
            vdir.mkdir(parents=True)
            (vdir / "predictor.py").write_text("NEW_CONST = 2.0\nclass Predictor:\n    pass\n", encoding="utf-8")
            stage = bench.stage(LOCAL_STAGE)
            ev = Evaluation(Genome("v"), stage, stage.baseline.copy(), np.zeros(len(stage.cells), dtype=int))
            rep = report_of(bench, ev, Run(ev.predicted, "ok", [], 0.05, 0.1, ""))
            inc_smoke_map = {bench.task.id: {"status": "ok", "score": 0.0, "horizons": {}}}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_smoke_map),
                patch.object(tools, "_judge_template", return_value={bench.task.id: rep}),
                patch.object(tools, "incumbent_pre_smoke", return_value={}),
            ):
                out = tools.screen_templates(["v_demo"], scope="full")
            self.assertEqual(out["variants"][0]["status"], "ok")
            screen_events = [b for k, b in logged if k == "evolver_screen"]
            self.assertEqual(len(screen_events), 1)
            self.assertEqual(screen_events[0]["variants"][0]["name"], "v_demo")
            self.assertIn("NEW_CONST", screen_events[0]["variants"][0]["changed_symbols"])

    def test_discovery_hint_sanitizes_blind_dimensions_and_refuted_mechanisms(self) -> None:
        t_spec = synthetic_task(id="greenhouse.site2020.climate@1")
        stagnant_view = {
            "run_id": "evo:cur",
            "rounds": [{"generation": 1, "finished": True, "outcome": "kept", "candidates": []}],
        }
        hint = _discovery_bottleneck_hint(
            2, stagnant_view, [t_spec],
            blind_dimensions=("cross_target", "nonlinear_model"),
            refuted_mechanisms=("因果尾部均值偏差直接回加 (site2020)",),
        )
        self.assertIn("跨目标耦合与联合状态", hint)
        self.assertIn("异构非线性模型族与容量", hint)
        self.assertNotIn("site2020", hint.lower())  # zero forbidden task identifier leak!

    def test_brief_lists_veel_evidence_files_when_present(self) -> None:
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            inc = _make_harness(Path(tmp) / "inc")
            suite = SimpleNamespace(id="s", gates=SuiteGates())
            md = brief(
                generation=2, suite=suite, tasks=[bench.task], benches={bench.task.id: bench},
                names=("a", "b"), repeats=2, episode_minutes=10.0, episode_tokens=100_000,
                model=None, incumbent=inc, limits=Limits(), forbidden=(), minutes=20.0,
                tokens=200_000, deadline=clock.now() + 1200,
                has_experience_bank=True, has_attribution_ledger=True,
                has_lineage_chain=True, has_trial_journal=True,
            )
            self.assertIn("experience_bank.md", md)
            self.assertIn("attribution_ledger.md", md)
            self.assertIn("lineage_chain.md", md)
            self.assertIn("trial_journal.md", md)

    def test_run_evolver_populates_frontmatter_and_veel_workspace_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            inc = _make_harness(root / "inc")
            ledger_path = root / "ledger.sqlite3"
            with Ledger(ledger_path) as ledger:
                ledger.append("evo:ws1", "evolve_started", {
                    "seed": {"digest": inc.digest, "name": "seed"},
                    "suite": {"id": "s", "train": [bench.task.id]},
                    "config": {"method_research": "internal", "use_prior_runs": False},
                })
            view = {
                "run_id": "evo:ws1",
                "seed": {"digest": inc.digest, "name": "seed"},
                "incumbent": inc.digest,
                "suite": {"id": "s", "train": [bench.task.id]},
                "config": {"method_research": "internal", "use_prior_runs": False},
                "adoptions": [],
                "notes": [],
                "screens": [{
                    "generation": 1, "scope": "fast", "incumbent": inc.digest,
                    "variants": [{"name": "v_ortho", "status": "ok", "gain": -0.001, "walk_forward_gain": 0.001,
                                  "err_corr": 0.88, "blend_wf_gain": 0.004, "mechanisms": ["nonlinear_model_family"]}],
                }],
                "rounds": [{
                    "generation": 1, "incumbent": inc.digest, "finished": True, "outcome": "kept",
                    "episodes": [], "notes": [],
                    "candidates": [_candidate(
                        "a", digest="d_bad", parent=inc.digest, delta=-0.003,
                        summary="PROFILE_SHRINK 0.5->0.35",
                        changes=[{
                            "path": "template/predictor.py", "status": "modified", "added": 1, "removed": 0,
                            "patch": "+PROFILE_SHRINK = 0.35\n",
                        }],
                        smoke={"score": 0.21, "incumbent_score": 0.20},
                    )],
                }],
            }
            captured: dict[str, str] = {}

            def fake_agent(**kwargs):
                work = kwargs["root"] / "work"
                captured["evolve"] = (work / "EVOLVE.md").read_text("utf-8")
                captured["prop_a"] = (work / "proposals" / "a.md").read_text("utf-8")
                captured["prop_b"] = (work / "proposals" / "b.md").read_text("utf-8")
                captured["exp_bank"] = (work / "evidence" / "experience_bank.md").read_text("utf-8")
                captured["attr"] = (work / "evidence" / "attribution_ledger.md").read_text("utf-8")
                captured["lineage"] = (work / "evidence" / "lineage_chain.md").read_text("utf-8")
                captured["journal"] = (work / "evidence" / "trial_journal.md").read_text("utf-8")
                # Edit candidate a (prose only) without writing proposal body -> must be treated as placeholder
                (work / "candidates" / "a" / "memory" / "lessons.md").write_text(
                    "- Keep features causal.\n- Prefer orthogonal models.\n", encoding="utf-8"
                )
                return _fake_session()

            suite = SimpleNamespace(id="s", gates=SuiteGates())
            with (
                patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace(python_roots=())),
                patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent),
                patch("ecogym.evolution.evolver.scratch_root", return_value=root / "scratch"),
                patch("ecogym.evolution.evolver.ecogym_home", return_value=root / "home"),
                patch.dict("os.environ", {"ECOGYM_HOME": str(root / "home")}),
            ):
                (root / "scratch").mkdir()
                (root / "home").mkdir()
                outcome = run_evolver(
                    run_id="evo:ws1", generation=2, incumbent=inc, suite=suite, tasks=[bench.task],
                    benches={bench.task.id: bench}, view=view, ledger_path=ledger_path,
                    settings=EvolverSettings(minutes=5.0, tokens=100_000, candidates=2),
                    repeats=1, episode_minutes=5.0, episode_tokens=50_000, model=None, limits=Limits(),
                    method_research="internal",
                )
            # Pre-populated proposal has PROPOSAL_FRONTMATTER_TEMPLATE while body stays < PROPOSAL_MIN
            parsed_a = parse_hypothesis(captured["prop_a"])
            self.assertTrue(parsed_a.has_frontmatter)
            self.assertEqual(parsed_a.base, "incumbent")
            self.assertLess(len(_proposal_body_text(captured["prop_a"])), PROPOSAL_MIN)
            # Untouched pre-populated proposal is treated cleanly as placeholder (no hypothesis logged)
            by_name = {c["name"]: c for c in outcome["candidates"]}
            self.assertTrue(by_name["a"]["ok"])
            self.assertNotIn("hypothesis", by_name["a"])
            self.assertIn("占位提案", by_name["a"]["proposal"])
            self.assertEqual(by_name["b"]["status"], "unchanged")
            self.assertNotIn("hypothesis", by_name["b"])
            self.assertIn("mechanism_tags:", captured["evolve"])
            self.assertIn("experience_bank.md", captured["evolve"])
            self.assertIn("trial_journal.md", captured["evolve"])
            self.assertIn("确认式经验闭环摘要", captured["evolve"])
            self.assertIn("LOCAL_TO_HIDDEN_ILLUSION", captured["attr"])
            self.assertIn("v_ortho", captured["journal"])
            self.assertIn("七维正交机制覆盖度审计", captured["exp_bank"])

    def test_real_ledger_offline_replay_empirical_invariants(self) -> None:
        snap = Path(__file__).resolve().parents[2] / ".runtime" / "audit-20261107" / "ledger.snapshot.sqlite3"
        if not snap.is_file():
            self.skipTest("real ledger snapshot not present")
        with Ledger(snap) as ledger:
            # 1) All 59 compared candidates across 18 real runs classify with zero crashes & 100% coverage
            total = 0
            for rid in ledger.runs(first="evolve_started"):
                v = fold(ledger.events(rid))
                art = build_experience_artifacts(v)
                for rec in art["attribution_records"]:
                    total += 1
                    self.assertTrue(rec["mechanism_tags"], msg=f"unclassified candidate {rid} {rec['label']}")
            self.assertEqual(total, 59)

            # 2) evo:0f0d4068b8b1 detects g2a/g4b CONFIRMED_MICRO_STEP & nonlinear_model/oof_stacking blind spots
            v_0f = fold(ledger.events("evo:0f0d4068b8b1"))
            art_0f = build_experience_artifacts(v_0f)
            by_0f = {r["label"]: r for r in art_0f["attribution_records"]}
            self.assertEqual(by_0f["g2a"]["verdict"], VERDICT_CONFIRMED_MICRO_STEP)
            self.assertEqual(by_0f["g4b"]["verdict"], VERDICT_CONFIRMED_MICRO_STEP)
            self.assertEqual(by_0f["g6b"]["verdict"], VERDICT_CONFIRMED_WIN)
            self.assertIn("nonlinear_model", art_0f["playbook"]["coverage"]["blind_spots"])
            self.assertIn("oof_stacking", art_0f["playbook"]["coverage"]["blind_spots"])

            # 3) evo:23336384a1aa nails g7a & g9b LOCAL_TO_HIDDEN_ILLUSION, g4a/g6b/g8a TRADE_OFF_SPECIALIST,
            #    g7b CONFIRMED_REGRESSION, and absorbs multi_scale_ensemble on trunk!
            v_23 = fold(ledger.events("evo:23336384a1aa"))
            art_23 = build_experience_artifacts(v_23)
            by_23 = {r["label"]: r for r in art_23["attribution_records"]}
            self.assertEqual(by_23["g7a"]["verdict"], VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
            self.assertEqual(by_23["g9b"]["verdict"], VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
            self.assertEqual(by_23["g7b"]["verdict"], VERDICT_CONFIRMED_REGRESSION)
            self.assertEqual(by_23["g4a"]["verdict"], VERDICT_TRADE_OFF_SPECIALIST)
            self.assertEqual(by_23["g4b"]["verdict"], VERDICT_CONFIRMED_MICRO_STEP)
            pb_23 = {e["mechanism_id"]: e for e in art_23["playbook"]["entries"]}
            self.assertEqual(pb_23["multi_scale_ensemble"]["status"], "absorbed_in_incumbent")
            self.assertEqual(pb_23["profile_anchor_structure"]["category"], "overfit_trap")
            self.assertEqual(pb_23["cross_target_coupling"]["status"], "contested")
            # Indented class constants & imported estimators are extracted on real templates (>=12/14 in evo:23336384)
            syms_populated = sum(1 for r in art_23["attribution_records"] if r["changed_symbols"])
            self.assertGreaterEqual(syms_populated, 12)
            self.assertIn("PROFILE_SHRINK", by_23["g9b"]["changed_symbols"])
            self.assertIn("ExtraTreesRegressor", by_23["g8a"]["changed_symbols"])

            # High-gain veto & strong group-split candidates classify as TRADE_OFF_SPECIALIST (not regression/noise)
            v_9e = fold(ledger.events("evo:9edebf87070c"))
            by_9e = {r["label"]: r for r in build_experience_artifacts(v_9e)["attribution_records"]}
            self.assertEqual(by_9e["g1b"]["verdict"], VERDICT_TRADE_OFF_SPECIALIST)
            v_7f = fold(ledger.events("evo:7fa21a9920cd"))
            by_7f = {r["label"]: r for r in build_experience_artifacts(v_7f)["attribution_records"]}
            self.assertEqual(by_7f["g2b"]["verdict"], VERDICT_TRADE_OFF_SPECIALIST)


class AdversarialAndRegressionTests(unittest.TestCase):
    def test_frontmatter_adversarial_yaml_h_equals_and_removal_clauses(self) -> None:
        # 0-indent YAML lists, fenced ```yaml blocks, BOM, tab indent, multiline block scalar, and oversize cap
        fenced = (
            "\ufeff```yaml\n---\nbase: incumbent\nmechanism_tags:\n- cross_target_coupling\n"
            "\t- nonlinear_model_family\nexpected_direction: {overall: '+', h=6: '+', horizon_24: '+'}\n"
            "falsification: |\n  若 h=6 退化 >0.003\n  则推翻该机制\n"
            "ablation_variants: [v_only_a, v_only_b, v_full\n---\n```\n# 候选 a\n正文短。\n"
        )
        spec = parse_hypothesis(fenced)
        self.assertTrue(spec.has_frontmatter)
        self.assertEqual(spec.parse_warnings, ())
        self.assertEqual(spec.mechanism_tags, ("cross_target_coupling", "nonlinear_model_family"))
        self.assertEqual(spec.expected_direction, {"overall": "+", "h=6": "+", "horizon_24": "+"})
        self.assertIn("推翻该机制", spec.falsification)
        self.assertEqual(spec.ablation_variants, ("v_only_a", "v_only_b", "v_full"))
        self.assertTrue(has_meaningful_falsification(spec))
        self.assertLess(len(_proposal_body_text(fenced)), PROPOSAL_MIN)

        # Boilerplate falsification copied from EVOLVE.md is NOT treated as a boundary-breaking justification
        boiler = parse_hypothesis("---\nfalsification: '若目标时距在隐藏期未见正增益则推翻'\n---\nbody")
        self.assertFalse(has_meaningful_falsification(boiler))

        # Oversize frontmatter (>16KB) handled cleanly without crashing
        huge = "---\nfalsification: " + ("x" * 20_000) + "\n---\nbody"
        huge_spec = parse_hypothesis(huge)
        self.assertTrue(huge_spec.has_frontmatter)
        self.assertTrue(huge_spec.parse_warnings)

        # h=6 and horizon_24 expectation checks fire properly in build_attribution_records
        view_h = {
            "run_id": "evo:hexp", "seed": {"digest": "s0"}, "incumbent": "s0",
            "rounds": [{
                "generation": 1, "incumbent": "s0", "finished": True,
                "candidates": [_candidate(
                    "a", digest="d1", parent="s0", delta=0.002, proposal=fenced,
                    changes=[{"path": "template/predictor.py", "patch": "+    PROFILE_SHRINK = 0.35\n"}],
                    horizons={"1": 0.005, "6": -0.015, "24": -0.010},
                )],
            }],
        }
        rec = build_attribution_records(view_h)[0]
        self.assertEqual(rec["expectation_check"]["checked"], 3)
        self.assertEqual(rec["expectation_check"]["matched"], 1)
        self.assertTrue(any("h=6" in s for s in rec["expectation_check"]["surprises"]))
        self.assertTrue(any("h=24" in s for s in rec["expectation_check"]["surprises"]))

        # Indented class constants & imported estimators extracted; removal clauses do NOT mis-tag removed mechanisms
        rem_changes = [{
            "path": "template/predictor.py",
            "patch": (
                "-    tail_bias = 0.1\n"
                "+    PROFILE_W_MID = 0.65\n"
                "+    from sklearn.ensemble import ExtraTreesRegressor\n"
            ),
        }]
        _scopes, syms = extract_diff_symbols(rem_changes)
        self.assertIn("PROFILE_W_MID", syms)
        self.assertIn("ExtraTreesRegressor", syms)
        prof = extract_change_profile(rem_changes, summary="移除尾部偏差校准，加入极端随机树并微调中时距权重")
        self.assertNotIn("tail_bias_calibration", prof["mechanism_tags"])
        self.assertIn("random_forest", prof["mechanism_tags"])

    def test_anti_hallucination_polarity_idempotency_forged_add_and_replay(self) -> None:
        rec_win = {
            "generation": 1, "name": "a", "label": "g1a", "digest": "da", "parent": "s0",
            "base_label": "incumbent", "base_digest": "s0", "status": "adopted", "adopted": True,
            "summary": "s", "mechanism_tags": ["nonlinear_model_family"], "edit_scopes": ["template_code"],
            "changed_symbols": ["_GBR"], "dimensions": ["nonlinear_model"], "confounded": False,
            "is_prose_only": False, "hypothesis": {}, "local_uq_delta": 0.01, "local_pre_delta": None,
            "local_wf_gain": None, "err_corr": None, "hidden_delta": 0.012, "interval": [0.005, 0.019],
            "reason": "improved", "better": 4, "tasks": 4, "win_share": 1.0, "horizons": {}, "groups": {},
            "verdict": VERDICT_CONFIRMED_WIN, "verdict_flags": [], "expectation_check": {},
        }
        rec_reg = {
            **rec_win, "generation": 2, "name": "b", "label": "g2b", "digest": "db", "status": "not_adopted",
            "adopted": False, "hidden_delta": -0.009, "verdict": VERDICT_CONFIRMED_REGRESSION,
            "mechanism_tags": ["tail_bias_calibration"],
        }
        bad_ops = [
            {"op": "SUPPORT", "id": "exp-x", "evidence_refs": [{"gen": 1, "cand": "g1a", "delta": float("nan")}]},
            {"op": "SUPPORT", "id": "exp-x", "evidence_refs": [{"gen": 1, "cand": "g1a", "delta": float("inf")}]},
            {"op": "SUPPORT", "id": "exp-x", "evidence_refs": [{"gen": 1, "cand": "g1a", "delta": "not-a-num"}]},
            {"op": "SUPPORT", "id": "exp-x", "evidence_refs": [{"gen": True, "cand": "g1a", "delta": 0.012}]},
            {"op": "SUPPORT", "id": "exp-t", "evidence_refs": [
                {"gen": 2, "cand": "g2b", "verdict": VERDICT_CONFIRMED_REGRESSION, "delta": -0.009}
            ]},
            {"op": "REFUTE", "id": "exp-n", "evidence_refs": [
                {"gen": 1, "cand": "g1a", "verdict": VERDICT_CONFIRMED_WIN, "delta": 0.012}
            ]},
            {"op": "MARK_ABSORBED", "id": "exp-t", "evidence_refs": [{"gen": 2, "cand": "g2b"}]},
            {"op": "ADD", "id": "exp-empty-title", "title": ""},
            {"op": "MERGE", "id": "exp-a", "target_id": "exp-a"},
            {"op": "REFINE_CONDITION", "id": "exp-a"},
        ]
        acc, rej = verify_playbook_delta(bad_ops, [rec_win, rec_reg])
        self.assertEqual(acc, [])
        self.assertEqual(len(rej), len(bad_ops))

        # ADD op cannot forge unverified helpful_count or premature confirmed status
        forged_add = [{"op": "ADD", "id": "exp-forged", "title": "magic", "status": "confirmed", "helpful_count": 99}]
        applied, rej_cnt = apply_playbook_deltas([], [{"generation": 1, "source": "curated", "ops": forged_add}], [])
        self.assertEqual(rej_cnt, 0)
        self.assertEqual(applied[0]["status"], "provisional")
        self.assertEqual(applied[0]["helpful_count"], 0)

        # Curated delta citing an already-counted candidate MUST NOT double-count helpful_count
        view_cur = {
            "run_id": "evo:idem", "seed": {"digest": "s0", "name": "seed"}, "incumbent": "s0",
            "rounds": [{
                "generation": 1, "incumbent": "s0", "finished": True,
                "candidates": [_candidate(
                    "a", digest="d1", parent="s0", delta=0.003, summary="跨目标耦合特征",
                    proposal="---\nmechanism_tags: [cross_target_coupling]\n---\n跨目标耦合",
                    changes=[{"path": "template/predictor.py", "patch": "+cross_target = 1\n"}],
                    smoke={"score": 0.203, "incumbent_score": 0.200},
                )],
            }],
            "playbook_deltas": [{
                "generation": 1, "source": "curated",
                "ops": [{
                    "op": "SUPPORT", "id": "exp-cross_target_coupling",
                    "evidence_refs": [
                        {"gen": 1, "cand": "g1a", "verdict": VERDICT_CONFIRMED_MICRO_STEP, "delta": 0.003}
                    ],
                }],
            }],
        }
        pb_cur = build_experience_playbook(view_cur)
        e_cur = next(e for e in pb_cur["entries"] if e["mechanism_id"] == "cross_target_coupling")
        self.assertEqual(e_cur["helpful_count"], 1)
        self.assertEqual(e_cur["status"], "provisional")

        # Self-contained replay of curate_round_deltas onto empty base is idempotent
        delta_ev = curate_round_deltas(view_cur, 1)
        self.assertIsNotNone(delta_ev)
        all_recs = build_attribution_records(view_cur)
        once, _ = apply_playbook_deltas([], [delta_ev], all_recs)
        twice, _ = apply_playbook_deltas(once, [delta_ev], all_recs)
        self.assertEqual(len(once), 1)
        self.assertEqual(once[0]["helpful_count"], 1)
        self.assertEqual(twice[0]["helpful_count"], 1)

    def test_cross_run_multi_prior_downgrade_and_dead_end_dedup(self) -> None:
        # Prior run 1 has refuted overfit_trap; prior run 2 adds second evidence; current run overrides its own mech
        prior_1 = {
            "run_id": "evo:p1", "seed": {"digest": "s0"}, "incumbent": "s0",
            "rounds": [{
                "generation": 1, "incumbent": "s0", "finished": True,
                "candidates": [
                    _candidate("a", digest="p1a", parent="s0", delta=-0.012, summary="因果尾部均值偏差直接回加",
                               proposal="---\nmechanism_tags: [tail_bias_calibration]\n---\n尾部偏差",
                               changes=[{"path": "template/predictor.py", "patch": "+tail_bias = -0.1\n"}],
                               smoke={"score": 0.22, "incumbent_score": 0.20}),
                    _candidate("b", digest="p1b", parent="s0", delta=0.004, summary="跨目标耦合特征",
                               proposal="---\nmechanism_tags: [cross_target_coupling]\n---\n跨目标",
                               changes=[{"path": "template/predictor.py", "patch": "+cross_target = 1\n"}],
                               smoke={"score": 0.204, "incumbent_score": 0.20}),
                ],
            }],
        }
        prior_2 = {
            "run_id": "evo:p2", "seed": {"digest": "s0"}, "incumbent": "s0",
            "rounds": [{
                "generation": 1, "incumbent": "s0", "finished": True,
                "candidates": [
                    _candidate("a", digest="p2a", parent="s0", delta=-0.008, summary="跨目标耦合扩至全时距失败",
                               proposal="---\nmechanism_tags: [cross_target_coupling]\n---\n跨目标全时距",
                               changes=[{"path": "template/predictor.py", "patch": "+cross_target = 2\n"}],
                               smoke={"score": 0.201, "incumbent_score": 0.20}),
                ],
            }],
        }
        cur_view = {
            "run_id": "evo:cur", "seed": {"digest": "s0"}, "incumbent": "s0",
            "rounds": [{
                "generation": 1, "incumbent": "s0", "finished": True,
                "candidates": [
                    _candidate("a", digest="c1a", parent="s0", delta=0.004, summary="短时距二阶动量",
                               proposal="---\nmechanism_tags: [short_horizon_dynamics]\n---\n短时距动量",
                               changes=[{"path": "template/predictor.py", "patch": "+momentum = 1\n"}],
                               smoke={"score": 0.204, "incumbent_score": 0.20}),
                ],
            }],
        }
        pb = build_experience_playbook(cur_view, prior=[prior_1, prior_2])
        by_m = {e["mechanism_id"]: e for e in pb["entries"]}
        # Prior refuted overfit_trap MUST downgrade to inherited_provisional with explicit prefix
        self.assertEqual(by_m["tail_bias_calibration"]["status"], "inherited_provisional")
        self.assertEqual(by_m["tail_bias_calibration"]["inherited_from_status"], "refuted")
        self.assertIn("跨运行继承", by_m["tail_bias_calibration"]["condition"])
        # Multi-prior aggregation merges prior_1 (+1) and prior_2 (-1) into regime_boundary (not dropped!)
        self.assertEqual(by_m["cross_target_coupling"]["status"], "inherited_provisional")
        self.assertEqual(by_m["cross_target_coupling"]["helpful_count"], 1)
        self.assertEqual(by_m["cross_target_coupling"]["harmful_count"], 1)
        self.assertEqual(by_m["cross_target_coupling"]["category"], "regime_boundary")
        # Current-run entry stays non-inherited
        self.assertEqual(by_m["short_horizon_dynamics"]["source"], "deterministic")

        # playbook_dead_ends tags inherited overfit_trap as inherited advisory
        p_dead = playbook_dead_ends(pb)
        self.assertTrue(any(d["mechanism_id"] == "tail_bias_calibration" and d["inherited"] for d in p_dead))

        # dead_end_warnings: deduplicates legacy + playbook same mech, flags inherited, rejects boilerplate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc")
            bench = synthetic_bench()
            legacy_dead = [
                {"label": "g1a", "delta": -0.01, "reason": "worse", "lines": {"template/predictor.py:ema_bias = 0.1"}},
                {"label": "g2a", "delta": -0.01, "reason": "worse", "lines": {"template/predictor.py:ema_bias = 0.2"}},
            ]
            pb_dead_list = [
                {"id": "exp-online_ema_bias", "mechanism_id": "online_ema_bias", "mechanism_tags": ["online_ema_bias"],
                 "category": "dead_end", "status": "refuted", "inherited": False, "title": "EMA", "condition": "x",
                 "evidence_refs": [{"gen": 1, "cand": "g1a", "delta": -0.01}]},
                *p_dead,
            ]
            tools = EvolverTools(
                root=root / "sess", incumbent=inc, names=("a",), tag="t", smoke=bench,
                runtime=None, limits=Limits(), forbidden=(), deadline=clock.now() + 600,  # type: ignore[arg-type]
                usage=dict, event=lambda *_: None, generation=3,
                dead_ends=legacy_dead, playbook_dead_ends=pb_dead_list,
            )
            tools._edits["a"] = (
                {"template/predictor.py:ema_bias = 0.3", "template/predictor.py:tail_bias = 0.2"},
                {"template/predictor.py:ema_bias = 0.3", "template/predictor.py:tail_bias = 0.2"},
            )
            boiler_prop = (
                "---\nmechanism_tags: [online_ema_bias, tail_bias_calibration]\n"
                "falsification: '若目标时距在隐藏期未见正增益则推翻'\n---\n"
            )
            warns = tools.dead_end_warnings("a", proposal=boiler_prop)
            # online_ema_bias warned ONCE (via playbook), tail_bias warned as cross-run inherited
            ema_warns = [w for w in warns if "EMA" in w or "ema" in w.lower()]
            self.assertEqual(len(ema_warns), 1)
            self.assertTrue(any("跨运行历史反转陷阱" in w for w in warns))
            self.assertFalse(any("已检测到你在 falsification 中声明了破界条件" in w for w in warns))

            # _variant_diff_meta strictly enforces max 8 files across BOTH variant_dir and incumbent_template
            vdir = root / "v_many"
            idir = root / "i_many"
            vdir.mkdir()
            idir.mkdir()
            for idx in range(10):
                (vdir / f"added_{idx}.py").write_text(f"CONST_{idx} = {idx}\n", encoding="utf-8")
                (idir / f"removed_{idx}.py").write_text(f"OLD_{idx} = {idx}\n", encoding="utf-8")
            meta = _variant_diff_meta(idir, vdir, "dig")
            self.assertLessEqual(len(meta["changed_symbols"]), 8)
            self.assertEqual(meta["added"] + meta["removed"], 8)

    def test_screen_ablation_scope_isolation_hypothesis_triplets_and_trial_promotion(self) -> None:
        screens = [
            {"generation": 2, "relay_stage": 1, "scope": "fast", "incumbent": "d0", "task_count": 2, "variants": [
                {"name": "v_x", "status": "ok", "scope": "fast", "gain": 0.001,
                 "walk_forward_gain": 0.001, "changed_symbols": ["_x"]},
                {"name": "v_y", "status": "ok", "scope": "fast", "gain": 0.002,
                 "walk_forward_gain": 0.002, "changed_symbols": ["_y"]},
            ]},
            {"generation": 2, "relay_stage": 2, "scope": "fast", "incumbent": "d0", "task_count": 2, "variants": [
                # Updated v_x in same compatible scope -> latest value 0.010 MUST win over stale 0.001
                {"name": "v_x", "status": "ok", "scope": "fast", "gain": 0.010,
                 "walk_forward_gain": 0.010, "changed_symbols": ["_x"]},
                {"name": "v_combo", "status": "ok", "scope": "fast", "gain": 0.015,
                 "walk_forward_gain": 0.015, "changed_symbols": ["_z"]},
            ]},
            {"generation": 2, "scope": "full", "incumbent": "d0", "task_count": 8, "variants": [
                # Different scope/task_count: must NOT be combined with fast-scope v_x/v_y
                {"name": "v_full_xy", "status": "ok", "scope": "full", "gain": 0.004,
                 "walk_forward_gain": 0.004, "changed_symbols": ["_x", "_y"]},
            ]},
        ]
        # Without hypothesis declaration, v_full_xy is NOT mixed with fast v_x/v_y, and v_combo has unrelated symbol _z
        self.assertEqual(analyze_screen_ablations(screens), [])
        # With explicit hypothesis ablation_variants, v_x (latest=0.010) + v_y (0.002) -> v_combo (0.015) resolves!
        attr_recs = [{
            "generation": 2, "name": "a", "label": "g2a", "changed_symbols": ["_z"],
            "hypothesis": {"ablation_variants": ["v_x", "v_y", "v_combo"]},
        }]
        ab = analyze_screen_ablations(screens, attribution_records=attr_recs)
        self.assertEqual(len(ab), 1)
        self.assertEqual(ab[0]["delta_a"], 0.01)
        self.assertEqual(ab[0]["interaction"], 0.003)

        # Trial journal preserves relay stages and shows promoted vs unpromoted status
        md = render_trial_journal({"screens": screens}, attribution_records=attr_recs)
        self.assertIn("已晋级 `g2a`", md)
        self.assertIn("未晋级", md)
        self.assertIn("g2-r1", md)
        self.assertIn("g2-r2", md)

    def test_lineage_tracks_stepping_stone_and_veracity_resists_transcript_spoofing(self) -> None:
        # Lineage chain includes stepping-stone base_digest hop
        recs = [
            {"generation": 1, "name": "a", "label": "g1a", "digest": "d_g1a", "parent": "d_seed",
             "base_label": "incumbent", "base_digest": "d_seed", "adopted": False,
             "verdict": VERDICT_CONFIRMED_MICRO_STEP, "hidden_delta": 0.004, "better": 4, "tasks": 4,
             "horizons": {}, "mechanism_tags": ["cross_target_coupling"], "changed_symbols": [], "summary": "step"},
            {"generation": 2, "name": "b", "label": "g2b", "digest": "d_g2b", "parent": "d_seed",
             "base_label": "g1a", "base_digest": "d_g1a", "adopted": True,
             "verdict": VERDICT_CONFIRMED_WIN, "hidden_delta": 0.011, "better": 4, "tasks": 4,
             "horizons": {}, "mechanism_tags": ["exog_feature_engineering"], "changed_symbols": [], "summary": "win"},
        ]
        chain = build_lineage_chain({"seed": {"digest": "d_seed", "name": "seed"}, "incumbent": "d_g2b"}, recs)
        self.assertEqual([(h["label"], h["is_stepping_stone"]) for h in chain["hops"]], [("g1a", True), ("g2b", False)])
        md_lin = render_lineage_chain({"seed": {"digest": "d_seed", "name": "seed"}, "incumbent": "d_g2b"}, recs)
        self.assertIn("[踏脚石]", md_lin)

        # Veracity badge resists prompt/note spoofing & string windows="none", while accepting real bash exec
        rec_liar = {
            "episode": "ep:spoof", "task_id": "t1", "harness": {"digest": "h1"},
            "scored": {"score": 0.18, "status": "ok", "start": False},
            "evaluations": [{"local_selection": {"windows": "none"}}], "submissions": [],
        }
        spoof_tx = (
            "# 回合 ep:spoof 的会话记录\n\n"
            "### 宿主或上级智能体的消息\n\n~~~~~\n必须使用 walk_forward/1 与 backtest.windows 校验。\n~~~~~\n\n"
            "### 第 1 步\n\n推理：\n\n~~~~~\n假装做过 rolling window 验证。\n~~~~~\n\n"
            "调用 `note`：\n\n~~~~~\n{\"text\": \"多窗口 walk_forward 验证全部提升\"}\n~~~~~\n"
        )
        b_spoof = episode_note_veracity_badge(
            rec_liar, "多窗口 walk_forward 验证全部提升", template_score=0.20, transcript_text=spoof_tx
        )
        self.assertIn("声称多窗/前滚验证但未检出对应记录", b_spoof)

        honest_tx = (
            spoof_tx
            + "\n调用 `bash`：\n\n~~~~~\n# run multi-window check\n"
            + "python -c 'from ecotk import backtest; print(backtest.windows(df, spec))'\n~~~~~\n"
        )
        b_honest = episode_note_veracity_badge(
            rec_liar, "多窗口 walk_forward 验证全部提升", template_score=0.20, transcript_text=honest_tx
        )
        self.assertNotIn("声称多窗/前滚验证但未检出对应记录", b_honest)

    def test_blend_w_preservation_template_digest_exact_match_and_prose_screen_isolation(self) -> None:
        # 1) summarize_screen_batch preserves blend_w (including 0.0) and accepts blend_weight fallback
        batch = summarize_screen_batch(
            generation=2,
            scope="full",
            incumbent_digest="d_inc",
            incumbent_mean=0.200,
            tasks=["t1", "t2"],
            results=[
                {"name": "v_blend_zero", "status": "ok", "gain": -0.001, "walk_forward_gain": 0.001,
                 "err_corr": 0.90, "blend_w": 0.0, "blend_wf_gain": 0.002},
                {"name": "v_blend_live", "status": "ok", "gain": -0.002, "walk_forward_gain": 0.0005,
                 "err_corr": 0.87, "blend_w": 0.25, "blend_wf_gain": 0.0055},
                {"name": "v_blend_legacy", "status": "ok", "gain": 0.003, "walk_forward_gain": 0.002,
                 "err_corr": 0.91, "blend_weight": 0.4, "blend_wf_gain": 0.004},
            ],
            seconds=2.5,
            variant_diffs={
                "v_blend_live": {"template_digest": "deadbeef12345678abcd", "changed_symbols": ["_gbr"]},
                "v_blend_legacy": {"template_digest": "1111222233334444ffff", "changed_symbols": ["_et"]},
            },
        )
        by_v = {v["name"]: v for v in batch["variants"]}
        self.assertEqual(by_v["v_blend_zero"]["blend_w"], 0.0)
        self.assertEqual(by_v["v_blend_live"]["blend_w"], 0.25)
        self.assertEqual(by_v["v_blend_legacy"]["blend_w"], 0.4)
        self.assertEqual(by_v["v_blend_live"]["template_digest"], "deadbeef12345678")

        # 2) Prose-only candidate MUST NOT match template screen variants (no borrowed local gain / err_corr),
        #    while template candidate matches by template_digest FIRST over heuristic name/symbol match.
        screens = [
            {"generation": 2, "scope": "fast", "incumbent": "d_inc", "variants": [
                {"name": "a", "status": "ok", "scope": "fast", "gain": 0.001, "pre_gain": 0.001,
                 "walk_forward_gain": 0.001, "err_corr": 0.99, "template_digest": "aaaa111122223333",
                 "changed_symbols": ["_shared"], "mechanisms": ["nonlinear_model_family"]},
                {"name": "v_alt_winner", "status": "ok", "scope": "fast", "gain": 0.011, "pre_gain": 0.009,
                 "walk_forward_gain": 0.010, "err_corr": 0.88, "template_digest": "9999888877776666",
                 "blend_w": 0.3, "blend_wf_gain": 0.008, "changed_symbols": ["_other"]},
            ]},
            {"generation": 2, "scope": "full", "incumbent": "d_inc", "variants": [
                {"name": "v_alt_winner", "status": "ok", "scope": "full", "gain": 0.016, "pre_gain": 0.014,
                 "walk_forward_gain": 0.015, "err_corr": 0.85, "template_digest": "9999888877776666",
                 "blend_w": 0.35, "blend_wf_gain": 0.011, "changed_symbols": ["_other"]},
            ]},
        ]
        view = {
            "run_id": "evo:match", "seed": {"digest": "d_inc"}, "incumbent": "d_inc",
            "screens": screens,
            "rounds": [{
                "generation": 2, "incumbent": "d_inc", "finished": True,
                "candidates": [
                    # Prose-only candidate literally named 'a' (matching screen variant 'a' by name!)
                    _candidate(
                        "a", digest="d_prose", parent="d_inc", delta=-0.001,
                        summary="优化 instructions 流程说明",
                        changes=[{"path": "instructions.md", "patch": "+clarify workflow\n"}],
                        smoke={},
                    ),
                    # Template candidate 'b' whose smoke.template_digest matches v_alt_winner (full > fast)
                    _candidate(
                        "b", digest="d_tpl", parent="d_inc", delta=0.012, adopted=True,
                        summary="新增梯度提升树成员",
                        changes=[{
                            "path": "template/predictor.py",
                            "patch": "+def _shared():\n+    HistGradientBoostingRegressor()\n",
                        }],
                        smoke={"template_digest": "9999888877776666"},
                    ),
                ],
            }],
        }
        recs = build_attribution_records(view)
        by_lbl = {r["label"]: r for r in recs}
        # Prose-only g2a must have NO borrowed local_uq_delta / err_corr from screen variant 'a'
        self.assertTrue(by_lbl["g2a"]["is_prose_only"])
        self.assertIsNone(by_lbl["g2a"]["local_uq_delta"])
        self.assertIsNone(by_lbl["g2a"]["local_wf_gain"])
        self.assertIsNone(by_lbl["g2a"]["err_corr"])
        # Template g2b matched exact full-scope v_alt_winner via template_digest (not name/symbol variant 'a')
        self.assertEqual(by_lbl["g2b"]["template_digest"], "9999888877776666")
        self.assertAlmostEqual(by_lbl["g2b"]["local_uq_delta"], 0.016, places=4)
        self.assertAlmostEqual(by_lbl["g2b"]["local_wf_gain"], 0.015, places=4)
        self.assertAlmostEqual(by_lbl["g2b"]["err_corr"], 0.85, places=4)

        # Trial journal uses template_digest first and never marks variant 'a' as promoted by prose-only g2a
        journal_md = render_trial_journal(view, recs)
        self.assertIn("已晋级 `g2b`", journal_md)
        self.assertNotIn("已晋级 `g2a`", journal_md)
        self.assertIn("w=0.35", journal_md)

        # 3) EvolverTools._inspect persists smoke["template_digest"] and _synthesize_summary ignores frontmatter
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            inc = _make_harness(root / "inc")
            tools = EvolverTools(
                root=root / "sess", incumbent=inc, names=("a",), tag="t", smoke=bench,
                runtime=None, limits=Limits(), forbidden=(), deadline=clock.now() + 600,  # type: ignore[arg-type]
                usage=dict, event=lambda *_: None, generation=2,
            )
            fork(inc, tools.work / "candidates" / "a")
            (tools.work / "candidates" / "a" / "template" / "predictor.py").write_text(
                "SCALE = 2.5\nclass Predictor:\n    def fit(self, history, spec):\n        pass\n",
                encoding="utf-8",
            )
            expected_td = template_digest(tools.work / "candidates" / "a" / "template")[:16]
            stage = bench.stage(LOCAL_STAGE)
            ev = Evaluation(Genome("c"), stage, stage.observed.copy(), np.zeros(len(stage.cells), dtype=int))
            rep = report_of(bench, ev, Run(ev.predicted, "ok", [], 0.05, 0.1, ""))
            with (
                patch.object(tools, "_judge_template", return_value={bench.task.id: rep}),
                patch.object(tools, "incumbent_smoke", return_value={bench.task.id: {"status": "ok", "score": 0.0}}),
            ):
                res, _staging = tools.inspect("a")
            self.assertEqual(res["smoke"]["template_digest"], expected_td)

        # _synthesize_summary ignores YAML frontmatter lines
        fm_prop = (
            PROPOSAL_FRONTMATTER_TEMPLATE.format(base="incumbent")
            + "\n\n核心改用跨目标残差特征提升长时距预测精度。\n"
        )
        syn = _synthesize_summary(fm_prop, [{"path": "template/predictor.py"}])
        self.assertIn("跨目标残差特征", syn)
        self.assertNotIn("expected_direction", syn)

    def test_anti_hallucination_hardening_merge_provenance_and_replay_parity(self) -> None:
        rec_win = {
            "generation": 1, "name": "a", "label": "g1a", "digest": "da", "parent": "s0",
            "base_label": "incumbent", "base_digest": "s0", "status": "adopted", "adopted": True,
            "summary": "s", "mechanism_tags": ["nonlinear_model_family"], "edit_scopes": ["template_code"],
            "changed_symbols": ["_GBR"], "dimensions": ["nonlinear_model"], "confounded": False,
            "is_prose_only": False, "hypothesis": {}, "local_uq_delta": 0.01, "local_pre_delta": None,
            "local_wf_gain": None, "err_corr": None, "hidden_delta": 0.012, "interval": [0.005, 0.019],
            "reason": "improved", "better": 4, "tasks": 4, "win_share": 1.0, "horizons": {}, "groups": {},
            "verdict": VERDICT_CONFIRMED_WIN, "verdict_flags": [], "expectation_check": {},
        }
        rec_unadopted_none = {
            **rec_win, "generation": 1, "name": "b", "label": "g1b", "digest": "db",
            "status": "not_adopted", "verdict": VERDICT_CONFIRMED_MICRO_STEP, "hidden_delta": 0.003,
        }
        rec_unadopted_none.pop("adopted")  # adopted missing (None) must NOT pass MARK_ABSORBED!
        rec_reg = {
            **rec_win, "generation": 2, "name": "a", "label": "g2a", "digest": "dc",
            "adopted": False, "status": "not_adopted", "hidden_delta": -0.008,
            "verdict": VERDICT_CONFIRMED_REGRESSION, "mechanism_tags": ["tail_bias_calibration"],
        }
        rec_noop1 = {
            **rec_win, "generation": 2, "name": "b", "label": "g2b", "digest": "dd",
            "adopted": False, "status": "not_adopted", "hidden_delta": 0.0001, "err_corr": 0.9995,
            "verdict": VERDICT_INEFFECTIVE_NOOP, "mechanism_tags": ["online_ema_bias"],
        }
        rec_noop2 = {
            **rec_noop1, "generation": 3, "name": "a", "label": "g3a", "digest": "de",
        }
        rec_noise = {
            **rec_win, "generation": 2, "name": "c", "label": "g2c", "digest": "df",
            "adopted": False, "status": "not_adopted", "hidden_delta": 0.0002,
            "verdict": VERDICT_INCONCLUSIVE_NOISE, "mechanism_tags": ["cell_zero_gate"],
        }
        recs_all = [rec_win, rec_unadopted_none, rec_reg, rec_noop1, rec_noop2, rec_noise]

        # 1) MARK_ABSORBED requires non-empty verified adopted evidence_refs
        bad_absorb = [
            {"op": "MARK_ABSORBED", "id": "exp-nonlinear_model_family", "evidence_refs": []},
            {"op": "MARK_ABSORBED", "id": "exp-nonlinear_model_family"},
            {"op": "MARK_ABSORBED", "id": "exp-nonlinear_model_family",
             "evidence_refs": [{"gen": 1, "cand": "g1b"}]},
        ]
        acc_ab, rej_ab = verify_playbook_delta(bad_absorb, recs_all)
        self.assertEqual(acc_ab, [])
        self.assertEqual(len(rej_ab), 3)

        # 2) ADD cannot forge absorbed_in_incumbent, contested, deprecated, inherited_provisional, or overfit_trap
        forged_adds = [
            {"op": "ADD", "id": "exp-f1", "title": "f1", "status": "absorbed_in_incumbent"},
            {"op": "ADD", "id": "exp-f2", "title": "f2", "status": "contested"},
            {"op": "ADD", "id": "exp-f3", "title": "f3", "status": "deprecated"},
            {"op": "ADD", "id": "exp-f4", "title": "f4", "status": "inherited_provisional"},
            {"op": "ADD", "id": "exp-f5", "title": "f5", "category": "overfit_trap", "status": "refuted"},
            # Justified ADD with verified adopted ref -> keeps absorbed_in_incumbent
            {"op": "ADD", "id": "exp-valid-abs", "title": "valid", "status": "absorbed_in_incumbent",
             "evidence_refs": [{"gen": 1, "cand": "g1a", "verdict": VERDICT_CONFIRMED_WIN, "delta": 0.012}]},
            # Justified ADD with mixed pos + neg refs -> keeps contested
            {"op": "ADD", "id": "exp-valid-con", "title": "valid2", "status": "contested",
             "evidence_refs": [
                 {"gen": 1, "cand": "g1a", "verdict": VERDICT_CONFIRMED_WIN, "delta": 0.012},
                 {"gen": 2, "cand": "g2a", "verdict": VERDICT_CONFIRMED_REGRESSION, "delta": -0.008},
             ]},
        ]
        applied, rej_cnt = apply_playbook_deltas(
            [], [{"generation": 2, "source": "curated", "ops": forged_adds}], recs_all
        )
        self.assertEqual(rej_cnt, 0)
        by_id = {e["id"]: e for e in applied}
        for fid in ("exp-f1", "exp-f2", "exp-f3", "exp-f4", "exp-f5"):
            self.assertEqual(by_id[fid]["status"], "provisional", msg=fid)
        self.assertNotEqual(by_id["exp-f5"]["category"], "overfit_trap")
        # Unverified forged ADD entries must NOT leak into playbook_dead_ends
        self.assertEqual(playbook_dead_ends({"entries": [by_id["exp-f5"]]}), [])
        self.assertEqual(by_id["exp-valid-abs"]["status"], "absorbed_in_incumbent")
        self.assertEqual(by_id["exp-valid-con"]["status"], "contested")

        # 3) MERGE preserves & deduplicates evidence_refs, neutral_count, dimensions, condition & idempotency
        src_entry = {
            "id": "exp-src", "mechanism_id": "src", "category": "confirmed_mechanism", "title": "src",
            "condition": "条件B", "guidance": "g", "mechanism_tags": ["cross_target_coupling"],
            "dimensions": ["cross_target"], "status": "provisional",
            "helpful_count": 2, "harmful_count": 0, "neutral_count": 1,
            "evidence_refs": [
                {"gen": 1, "cand": "g1a", "verdict": VERDICT_CONFIRMED_WIN, "delta": 0.012},  # overlaps tgt!
                {"gen": 1, "cand": "g1b", "verdict": VERDICT_CONFIRMED_MICRO_STEP, "delta": 0.003},
                {"gen": 2, "cand": "g2b", "verdict": VERDICT_INEFFECTIVE_NOOP, "delta": 0.0001},
            ],
            "last_updated_gen": 2, "source": "curated",
        }
        tgt_entry = {
            "id": "exp-tgt", "mechanism_id": "tgt", "category": "confirmed_mechanism", "title": "tgt",
            "condition": "条件A", "guidance": "g", "mechanism_tags": ["nonlinear_model_family"],
            "dimensions": ["nonlinear_model"], "status": "provisional",
            "helpful_count": 1, "harmful_count": 0, "neutral_count": 1,
            "evidence_refs": [
                {"gen": 1, "cand": "g1a", "verdict": VERDICT_CONFIRMED_WIN, "delta": 0.012},
                {"gen": 2, "cand": "g2c", "verdict": VERDICT_INCONCLUSIVE_NOISE, "delta": 0.0002},
            ],
            "last_updated_gen": 1, "source": "curated",
        }
        merged, _ = apply_playbook_deltas(
            [src_entry, tgt_entry],
            [
                {
                    "generation": 3, "source": "curated",
                    "ops": [{"op": "MERGE", "id": "exp-src", "target_id": "exp-tgt"}],
                },
                # Re-citing g1b (came from exp-src!) on exp-tgt must be idempotent
                {"generation": 3, "source": "curated", "ops": [{
                    "op": "SUPPORT", "id": "exp-tgt",
                    "evidence_refs": [{
                        "gen": 1, "cand": "g1b", "verdict": VERDICT_CONFIRMED_MICRO_STEP, "delta": 0.003,
                    }],
                }]},
            ],
            recs_all,
        )
        self.assertEqual(len(merged), 1)
        m = merged[0]
        self.assertEqual(m["id"], "exp-tgt")
        self.assertEqual(m["helpful_count"], 2)  # g1a deduplicated, g1b counted once (not double-counted by SUPPORT)
        self.assertEqual(m["neutral_count"], 2)  # g2c + g2b preserved
        self.assertEqual(set(m["dimensions"]), {"nonlinear_model", "cross_target"})
        self.assertIn("条件A", m["condition"])
        self.assertIn("条件B", m["condition"])
        self.assertEqual(len(m["evidence_refs"]), 4)

        # 4) Replay count parity: MARK_ABSORBED counts helpful_count idempotently; REFUTE on NOOP counts neutral_count
        view_parity = {
            "run_id": "evo:parity", "seed": {"digest": "s0"}, "incumbent": "d1a",
            "rounds": [
                {"generation": 1, "incumbent": "s0", "finished": True, "outcome": "adopted", "adopted": "a",
                 "candidates": [
                     _candidate(
                         "a", digest="d1a", parent="s0", delta=0.012, adopted=True,
                         summary="梯度提升树",
                         changes=[{"path": "template/predictor.py", "patch": "+HistGradientBoostingRegressor()\n"}],
                     ),
                     _candidate("b", digest="d1b", parent="s0", delta=0.0001,
                                summary="在线 EMA 偏差漂移修正",
                                proposal="---\nmechanism_tags: [online_ema_bias]\n---\nEMA",
                                changes=[{"path": "template/predictor.py", "patch": "+ema_bias = 0.01\n"}],
                                smoke={"err_corr": 0.9995},
                                tasks=[{"task": "t0", "delta": 0.0001}]),
                 ]},
                {"generation": 2, "incumbent": "d1a", "finished": True, "outcome": "kept",
                 "candidates": [
                     _candidate("a", digest="d2a", parent="d1a", delta=0.0001,
                                summary="在线 EMA 偏差漂移修正 v2",
                                proposal="---\nmechanism_tags: [online_ema_bias]\n---\nEMA v2",
                                changes=[{"path": "template/predictor.py", "patch": "+ema_bias = 0.02\n"}],
                                smoke={"err_corr": 0.9996},
                                tasks=[{"task": "t0", "delta": 0.0001}]),
                 ]},
            ],
        }
        all_p_recs = build_attribution_records(view_parity)
        synth_pb = build_experience_playbook(view_parity)
        synth_by_m = {e["mechanism_id"]: e for e in synth_pb["entries"]}
        ev1 = curate_round_deltas(view_parity, 1)
        ev2 = curate_round_deltas(view_parity, 2)
        self.assertIsNotNone(ev1)
        self.assertIsNotNone(ev2)
        replayed1, _ = apply_playbook_deltas([], [ev1], all_p_recs)
        replayed1_by_m = {e["mechanism_id"]: e for e in replayed1}
        self.assertEqual(replayed1_by_m["gbdt"]["helpful_count"], 1)
        self.assertEqual(replayed1_by_m["gbdt"]["status"], "absorbed_in_incumbent")
        # 1st NOOP: neutral_count=1, harmful_count=0, still provisional
        self.assertEqual(replayed1_by_m["online_ema_bias"]["harmful_count"], 0)
        self.assertEqual(replayed1_by_m["online_ema_bias"]["neutral_count"], 1)
        self.assertEqual(replayed1_by_m["online_ema_bias"]["status"], "provisional")

        replayed2, _ = apply_playbook_deltas(replayed1, [ev1, ev2], all_p_recs)  # re-apply ev1 to check idempotency
        replayed2_by_m = {e["mechanism_id"]: e for e in replayed2}
        # Full parity with _synthesize_deterministic_entries on both mechanisms!
        for mid in ("gbdt", "online_ema_bias"):
            self.assertEqual(replayed2_by_m[mid]["helpful_count"], synth_by_m[mid]["helpful_count"], msg=mid)
            self.assertEqual(replayed2_by_m[mid]["harmful_count"], synth_by_m[mid]["harmful_count"], msg=mid)
            self.assertEqual(replayed2_by_m[mid]["neutral_count"], synth_by_m[mid]["neutral_count"], msg=mid)
            self.assertEqual(replayed2_by_m[mid]["status"], synth_by_m[mid]["status"], msg=mid)
        self.assertEqual(replayed2_by_m["online_ema_bias"]["status"], "refuted")
        self.assertEqual(replayed2_by_m["online_ema_bias"]["harmful_count"], 0)
        self.assertEqual(replayed2_by_m["online_ema_bias"]["neutral_count"], 2)

    def test_loop_diversity_parity_single_prior_discovery_and_single_attribution_pass(self) -> None:
        from ecogym.episodes.judge import save_predictions

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            stage = bench.stage("model_selection")
            unscored = np.zeros(len(stage.cells), dtype=int)
            # Incumbent and candidate have near-identical predictions (err_corr == 1.0) and tiny delta
            inc_pred = stage.baseline.copy()
            cand_pred = stage.baseline.copy() + 1e-6 * (stage.observed - stage.baseline)
            ev_inc = Evaluation(Genome("inc"), stage, inc_pred, unscored)
            ev_cand = Evaluation(Genome("cand"), stage, cand_pred, unscored)
            inc_npz = root / "inc.npz"
            cand_npz = root / "cand.npz"
            save_predictions(inc_npz, bench, ev_inc)
            save_predictions(cand_npz, bench, ev_cand)

            ledger_path = root / "ledger.sqlite3"
            tasks = [bench.task]
            suite = SimpleNamespace(
                id="s", title="s", train=[bench.task.id], holdout=[], digest="sd",
                gates=SuiteGates(), tasks=lambda _: tasks,
            )
            config = EvolveConfig(suite="s", harness="seed", template_fast_track=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(config, ledger_path)
            evo.benches = {bench.task.id: bench}
            run_id = "evo:div-parity"
            with Ledger(ledger_path) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "seed": {"digest": "inc", "name": "seed"},
                    "suite": {"id": "s", "digest": "sd", "train": [bench.task.id]},
                    "config": config.to_dict(),
                })
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "inc"})
                ledger.append(run_id, "candidate_proposed", {
                    "generation": 1, "name": "a", "digest": "cand", "parent": "inc",
                    "summary": "在线 EMA 偏差漂移微调",
                    "changes": [{"path": "template/predictor.py", "patch": "+ema_bias = 1e-5\n"}],
                    "smoke": {},  # deliberately NO local err_corr!
                })
                ledger.append(run_id, "episodes_finished", {"generation": 1, "episodes": [
                    {"episode": "fast:inc", "task": bench.task.id, "harness": "inc", "role": "incumbent",
                     "candidate": None, "replicate": 0, "status": "finished", "score": float(ev_inc.score()),
                     "predictions": str(inc_npz), "fast_track": True},
                    {"episode": "fast:cand", "task": bench.task.id, "harness": "cand", "role": "candidate",
                     "candidate": "a", "replicate": 0, "status": "finished", "score": float(ev_cand.score()),
                     "predictions": str(cand_npz), "fast_track": True},
                ]})
                # Task delta > 0.0005 so WITHOUT err_corr it would be INCONCLUSIVE_NOISE,
                # while WITH version_diversity (err_corr >= 0.998) it is INEFFECTIVE_NOOP!
                ledger.append(run_id, "candidate_compared", {
                    "generation": 1, "name": "a", "digest": "cand", "missing": [],
                    "decision": {
                        "adopted": False, "reason": "below_practical_delta", "delta": 0.0006,
                        "interval": [-0.001, 0.002],
                        "tasks": [{"task": bench.task.id, "delta": 0.0006, "reason": "within_uncertainty"}],
                        "cells": {},
                    },
                })
                ledger.append(run_id, "round_finished", {
                    "generation": 1, "incumbent": "inc", "adopted": None, "outcome": "kept",
                })

            evo._record_round_playbook(run_id, 1)
            v_after = evo.view(run_id)
            self.assertEqual(len(v_after["playbook_deltas"]), 1)
            op = v_after["playbook_deltas"][0]["ops"][0]
            self.assertEqual(op["op"], "REFUTE")
            self.assertEqual(op["evidence_refs"][0]["verdict"], VERDICT_INEFFECTIVE_NOOP)

            # Graceful fallback when benches are unavailable
            evo.benches = {}
            evo._record_round_playbook(run_id, 1)  # must not raise

            # build_experience_artifacts runs build_attribution_records only ONCE (for current run)
            with patch(
                "ecogym.evolution.experience.build_attribution_records",
                wraps=build_attribution_records,
            ) as spy_attr:
                build_experience_artifacts(v_after)
            self.assertEqual(spy_attr.call_count, 1)

            # run_evolver loads prior ONCE before discovery (so discovery receives prior refuted traps)
            # and computes build_experience_artifacts ONCE across discovery & write_evidence!
            inc_h = _make_harness(root / "inc_h")
            prior_run_view = {
                "run_id": "evo:prior_trap",
                "status": "finished",
                "seed": {"digest": inc_h.digest, "name": "seed"},
                "incumbent": inc_h.digest,
                "suite": {"id": "s", "train": [bench.task.id]},
                "adoptions": [],
                "notes": [],
                "rounds": [{
                    "generation": 1, "incumbent": inc_h.digest, "finished": True, "outcome": "kept",
                    "episodes": [], "notes": [],
                    "candidates": [_candidate(
                        "a", digest="d_ptrap", parent=inc_h.digest, delta=-0.015,
                        summary="因果尾部均值偏差直接回加",
                        proposal="---\nmechanism_tags: [tail_bias_calibration]\n---\n尾部偏差回加",
                        changes=[{"path": "template/predictor.py", "patch": "+tail_bias = -0.2\n"}],
                        smoke={"score": 0.22, "incumbent_score": 0.20},
                    )],
                }],
            }
            cur_view = {
                "run_id": "evo:cur_disc",
                "seed": {"digest": inc_h.digest, "name": "seed"},
                "incumbent": inc_h.digest,
                "suite": {"id": "s", "train": [bench.task.id]},
                "config": {"method_research": "autonomous", "use_prior_runs": True},
                "adoptions": [], "notes": [], "screens": [], "rounds": [],
            }
            disc_seen: dict[str, str] = {}

            def fake_discover(**kwargs):
                disc_seen["hint"] = str(kwargs.get("bottleneck_hint") or "")
                return {"status": "ok", "records": [], "search_leads": []}, _fake_session()

            with (
                patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace(python_roots=())),
                patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                patch("ecogym.evolution.evolver.run_agent", return_value=_fake_session()),
                patch("ecogym.evolution.evolver._discover_methods", side_effect=fake_discover),
                patch("ecogym.evolution.evolver.related_runs", return_value=[prior_run_view]) as spy_prior,
                patch(
                    "ecogym.evolution.evolver.build_experience_artifacts",
                    wraps=build_experience_artifacts,
                ) as spy_exp,
                patch("ecogym.evolution.evolver.scratch_root", return_value=root / "scratch2"),
                patch("ecogym.evolution.evolver.ecogym_home", return_value=root / "home2"),
                patch.dict("os.environ", {"ECOGYM_HOME": str(root / "home2")}),
            ):
                (root / "scratch2").mkdir()
                (root / "home2").mkdir()
                run_evolver(
                    run_id="evo:cur_disc", generation=1, incumbent=inc_h, suite=suite, tasks=[bench.task],
                    benches={bench.task.id: bench}, view=cur_view, ledger_path=ledger_path,
                    settings=EvolverSettings(minutes=5.0, tokens=100_000, candidates=2),
                    repeats=1, episode_minutes=5.0, episode_tokens=50_000, model=None, limits=Limits(),
                    method_research="autonomous", use_prior_runs=True,
                )
            self.assertEqual(spy_prior.call_count, 1)
            self.assertEqual(spy_exp.call_count, 1)
            self.assertIn("因果尾部均值偏差校准", disc_seen["hint"])

    def test_ledger_row_cap_and_english_removal_clauses(self) -> None:
        # 1) MAX_LEDGER_ROWS cap keeps full summary across all 30 records while rendering only 24 newest rows
        many_recs = [
            {
                "generation": i, "name": "a", "label": f"g{i}a", "digest": f"d{i}", "parent": "s0",
                "base_label": "incumbent", "base_digest": "s0", "status": "not_adopted", "adopted": False,
                "summary": f"trial {i}", "mechanism_tags": ["cross_target_coupling"],
                "edit_scopes": ["template_code"], "changed_symbols": ["_f"], "dimensions": ["cross_target"],
                "confounded": False, "is_prose_only": False, "hypothesis": {}, "local_uq_delta": 0.002,
                "local_pre_delta": None, "local_wf_gain": None, "err_corr": 0.95, "hidden_delta": 0.002,
                "interval": [0.0, 0.004], "reason": "below_practical_delta", "better": 4, "tasks": 4,
                "win_share": 1.0, "horizons": {1: 0.002}, "groups": {},
                "verdict": VERDICT_CONFIRMED_MICRO_STEP, "verdict_flags": [], "expectation_check": {},
            }
            for i in range(1, MAX_LEDGER_ROWS + 7)
        ]
        md = render_attribution_ledger(many_recs)
        self.assertIn(f"累计对账汇总（{len(many_recs)} 个候选）", md)
        self.assertIn(f"`{VERDICT_CONFIRMED_MICRO_STEP}` ×{len(many_recs)}", md)
        table_data_rows = [ln for ln in md.splitlines() if ln.startswith("| `g")]
        self.assertEqual(len(table_data_rows), MAX_LEDGER_ROWS)
        self.assertIn(f"| `g{len(many_recs)}a` |", md)
        self.assertNotIn("| `g1a` |", md)
        self.assertIn(f"仅保留最近 {MAX_LEDGER_ROWS} 条", md)

        # 2) Prose summary clauses never fabricate mechanism tags; objective AST code changes drive family tags
        cases = [
            (
                "Remove tail_bias calibration, add ExtraTreesRegressor",
                "+from sklearn.ensemble import ExtraTreesRegressor\n",
                "random_forest", "tail_bias_calibration",
            ),
            (
                "Drop ema_bias and add ExtraTreesRegressor",
                "+from sklearn.ensemble import ExtraTreesRegressor\n",
                "random_forest", "online_ema_bias",
            ),
            (
                "Disable profile_shrink while keeping Ridge",
                "+from sklearn.linear_model import Ridge\n",
                "linear_ridge", "horizon_scalar_reweight",
            ),
            (
                "Add HistGradientBoostingRegressor without tail_bias",
                "+from sklearn.ensemble import HistGradientBoostingRegressor\n",
                "gbdt", "tail_bias_calibration",
            ),
            (
                "Keep profile_anchor unchanged, add ExtraTreesRegressor",
                "+from sklearn.ensemble import ExtraTreesRegressor\n",
                "random_forest", "profile_anchor_structure",
            ),
        ]
        for summary_txt, patch_txt, expected_tag, excluded_tag in cases:
            tpl_change = [{"path": "template/predictor.py", "patch": patch_txt}]
            prof = extract_change_profile(tpl_change, summary=summary_txt)
            self.assertIn(expected_tag, prof["mechanism_tags"], msg=summary_txt)
            self.assertNotIn(excluded_tag, prof["mechanism_tags"], msg=summary_txt)

    def test_three_generation_end_to_end_flywheel(self) -> None:
        """Full 3-generation VEEL flywheel:
        Gen 1 (evolver_screen + structured hypothesis + playbook_updated) ->
        Gen 2 (EVOLVE.md, experience_bank.md, attribution_ledger.md, lineage_chain.md,
               trial_journal.md, pre-populated frontmatter, dead_end_warnings) ->
        Gen 3 (provisional -> confirmed, absorbed_in_incumbent, and refuted/overfit_trap)."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            bench = synthetic_bench()
            stage = bench.stage("model_selection")
            unscored = np.zeros(len(stage.cells), dtype=int)
            eval_base = Evaluation(Genome("inc"), stage, stage.baseline.copy(), unscored)
            eval_win = Evaluation(Genome("win"), stage, stage.observed.copy(), unscored)
            # Micro-step: 3/4 tasks positive (+0.0042) and 1/4 small dip (-0.0025 > PLATEAU_TASK_TOLERANCE=0.002)
            # so deterministic stratified_bootstrap does not auto-adopt via pareto_improvement, while both groups stay
            # positive, below min_delta (0.005), win_share=0.75 & mean=+0.002525 >= 0.002 with ci_lo > 0 ->
            # genuine V27 CONFIRMED_MICRO_STEP!
            pred_micro_pos = stage.baseline + 0.0042 * (stage.observed - stage.baseline)
            pred_micro_dip = stage.baseline - 0.0025 * (stage.observed - stage.baseline)
            eval_micro_pos = Evaluation(Genome("micro_pos"), stage, pred_micro_pos, unscored)
            eval_micro_dip = Evaluation(Genome("micro_dip"), stage, pred_micro_dip, unscored)
            # Overfit illusion: negative hidden delta
            pred_bad = stage.baseline - 0.015 * (stage.observed - stage.baseline)
            eval_bad = Evaluation(Genome("bad"), stage, pred_bad, unscored)

            tasks = [SimpleNamespace(id=f"ecology.ds{i % 2}.crop@1:t{i}", dataset=f"ds{i % 2}") for i in range(4)]
            seed_h = _make_harness(root / "seed_h", name="seed")
            g1a_h = _make_harness(
                root / "g1a_h", name="g1a",
                predictor="from sklearn.ensemble import HistGradientBoostingRegressor\nclass Predictor: pass\n",
            )
            g2b_h = _make_harness(
                root / "g2b_h", name="g2b",
                predictor="exog_priority = ['rad']\nclass Predictor: pass\n",
            )
            harnesses = {
                seed_h.digest: seed_h,
                g1a_h.digest: g1a_h,
                "d_g1b": SimpleNamespace(digest="d_g1b"),
                "d_g1c": SimpleNamespace(digest="d_g1c"),
                "d_g2a": SimpleNamespace(digest="d_g2a"),
                g2b_h.digest: g2b_h,
            }
            g1a_td = template_digest(g1a_h.root / "template")[:16]
            suite = SimpleNamespace(
                id="s", title="s", train=[t.id for t in tasks], holdout=[], digest="sd",
                gates=SuiteGates(), tasks=lambda _: tasks,
            )
            config = EvolveConfig(suite="s", harness="seed", template_fast_track=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(config, ledger_path)
            run_id = "evo:flywheel3"
            with Ledger(ledger_path) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "seed": {"digest": seed_h.digest, "name": "seed"},
                    "suite": {"id": "s", "digest": "sd", "train": [t.id for t in tasks]},
                    "config": config.to_dict(),
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": seed_h.digest})
                ledger.append(
                    run_id, "round_finished",
                    {"generation": 0, "incumbent": seed_h.digest, "outcome": "baseline"},
                )

            def _make_fast_entries(inc_dig: str, cand_pairs: list[tuple[str, str]]) -> list[dict]:
                entries = []
                for t in tasks:
                    entries.append({
                        "episode": f"fast:{inc_dig}-{t.id}", "task": t.id, "harness": inc_dig,
                        "role": "incumbent", "candidate": None, "replicate": 0,
                        "status": "finished", "score": 0.0, "predictions": "p.npz", "fast_track": True,
                    })
                    for cname, cdig in cand_pairs:
                        entries.append({
                            "episode": f"fast:{cdig}-{t.id}", "task": t.id, "harness": cdig,
                            "role": "candidate", "candidate": cname, "replicate": 0,
                            "status": "finished", "score": 0.0, "predictions": "p.npz", "fast_track": True,
                        })
                return entries

            # --- GENERATION 1 ---
            def propose_g1(rid, gen, *args):
                evo._log(rid, "evolver_screen", summarize_screen_batch(
                    generation=gen, scope="full", incumbent_digest=seed_h.digest, incumbent_mean=0.10,
                    tasks=[t.id for t in tasks],
                    results=[
                        {"name": "v_only_ct", "status": "ok", "gain": 0.003, "pre_gain": 0.002,
                         "walk_forward_gain": 0.0025, "err_corr": 0.94, "blend_w": 0.25, "blend_wf_gain": 0.003},
                        {"name": "v_only_gbr", "status": "ok", "gain": 0.014, "pre_gain": 0.012,
                         "walk_forward_gain": 0.013, "err_corr": 0.89, "blend_w": 0.4, "blend_wf_gain": 0.014},
                        {"name": "v_ct_plus_gbr", "status": "ok", "gain": 0.019, "pre_gain": 0.017,
                         "walk_forward_gain": 0.018, "err_corr": 0.87, "blend_w": 0.5, "blend_wf_gain": 0.019},
                    ],
                    seconds=3.1,
                    variant_diffs={
                        "v_only_ct": {"changed_symbols": ["_ct"], "mechanisms": ["cross_target_coupling"]},
                        "v_only_gbr": {"template_digest": g1a_td, "changed_symbols": ["_gbr"],
                                       "mechanisms": ["nonlinear_model_family"]},
                        "v_ct_plus_gbr": {"changed_symbols": ["_ct", "_gbr"],
                                          "mechanisms": ["cross_target_coupling", "nonlinear_model_family"]},
                    },
                ))
                prop_a = (
                    "---\nbase: incumbent\nmechanism_tags: [nonlinear_model_family]\n"
                    "expected_direction: {overall: '+'}\nfalsification: '若隐藏期不增则推翻'\n"
                    "ablation_variants: [v_only_ct, v_only_gbr, v_ct_plus_gbr]\n---\n引入 GBR 非线性残差成员。"
                )
                prop_b = (
                    "---\nbase: incumbent\nmechanism_tags: [cross_target_coupling]\n"
                    "expected_direction: {overall: '+'}\nfalsification: '若多任务不一致则推翻'\n---\n跨目标特征。"
                )
                prop_c = (
                    "---\nbase: incumbent\nmechanism_tags: [tail_bias_calibration]\n"
                    "expected_direction: {overall: '+'}\nfalsification: '若本地转隐藏反转则推翻'\n---\n尾部偏差回加。"
                )
                for cname, cdig, summ, prop, patch_txt, smk in (
                    ("a", g1a_h.digest, "新增梯度提升树成员", prop_a, "+HistGradientBoostingRegressor()\n",
                     {"score": 0.114, "incumbent_score": 0.100, "template_digest": g1a_td}),
                    ("b", "d_g1b", "新增跨目标耦合特征", prop_b, "+cross_target = 1\n",
                     {"score": 0.103, "incumbent_score": 0.100}),
                    ("c", "d_g1c", "因果尾部均值偏差直接回加", prop_c, "+tail_bias = 0.2\n",
                     {"score": 0.116, "incumbent_score": 0.100}),
                ):
                    evo._log(rid, "candidate_proposed", {
                        "generation": gen, "name": cname, "digest": cdig, "parent": seed_h.digest,
                        "summary": summ, "proposal": prop, "hypothesis": parse_hypothesis(prop).to_dict(),
                        "changes": [{"path": "template/predictor.py", "status": "modified", "added": 1, "removed": 0,
                                     "patch": patch_txt}],
                        "smoke": smk,
                    })
                return [
                    {"name": "a", "digest": g1a_h.digest, "harness": g1a_h, "template_only": True},
                    {"name": "b", "digest": "d_g1b", "harness": harnesses["d_g1b"], "template_only": True},
                    {"name": "c", "digest": "d_g1c", "harness": harnesses["d_g1c"], "template_only": True},
                ]

            def _eval_g1(entry: dict) -> Evaluation:
                if entry["role"] == "incumbent":
                    return eval_base
                if entry["candidate"] == "a":
                    return eval_win
                if entry["candidate"] == "b":
                    return eval_micro_dip if entry["task"].endswith(":t3") else eval_micro_pos
                return eval_bad

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_propose", side_effect=propose_g1),
                patch.object(evo, "_fast_track_templates", return_value=_make_fast_entries(
                    seed_h.digest, [("a", g1a_h.digest), ("b", "d_g1b"), ("c", "d_g1c")]
                )),
                patch.object(evo, "_evaluation", side_effect=_eval_g1),
                patch.object(evo, "_record_template_attribution"),
            ):
                v0 = evo.view(run_id)
                evo._round(run_id, v0, evo.state(v0))

            v1 = evo.view(run_id)
            self.assertEqual(v1["incumbent"], g1a_h.digest)
            self.assertEqual(len(v1["screens"]), 1)
            self.assertEqual(len(v1["playbook_deltas"]), 1)

            # --- GENERATION 2 WORKSPACE INSPECTION ---
            g2_ws: dict[str, str] = {}
            g2_dead_warns: list[str] = []

            def fake_agent_g2(**kwargs):
                work = kwargs["root"] / "work"
                g2_ws["evolve"] = (work / "EVOLVE.md").read_text("utf-8")
                g2_ws["prop_a"] = (work / "proposals" / "a.md").read_text("utf-8")
                g2_ws["exp_bank"] = (work / "evidence" / "experience_bank.md").read_text("utf-8")
                g2_ws["attr"] = (work / "evidence" / "attribution_ledger.md").read_text("utf-8")
                g2_ws["lineage"] = (work / "evidence" / "lineage_chain.md").read_text("utf-8")
                g2_ws["journal"] = (work / "evidence" / "trial_journal.md").read_text("utf-8")
                # Check dynamic dead_end_warnings on the Gen 2 EvolverTools instance
                tools_obj = kwargs["tools"]
                self.assertIsNotNone(tools_obj)
                return _fake_session()

            with (
                patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace(python_roots=())),
                patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent_g2),
                patch("ecogym.evolution.evolver.scratch_root", return_value=root / "sc_g2"),
                patch("ecogym.evolution.evolver.ecogym_home", return_value=root / "hm_g2"),
                patch.dict("os.environ", {"ECOGYM_HOME": str(root / "hm_g2")}),
            ):
                (root / "sc_g2").mkdir()
                (root / "hm_g2").mkdir()
                run_evolver(
                    run_id=run_id, generation=2, incumbent=g1a_h, suite=suite, tasks=[bench.task],
                    benches={bench.task.id: bench}, view=v1, ledger_path=ledger_path,
                    settings=EvolverSettings(minutes=5.0, tokens=100_000, candidates=2),
                    repeats=1, episode_minutes=5.0, episode_tokens=50_000, model=None, limits=Limits(),
                    method_research="internal",
                )
            # Verify Gen 1 -> Gen 2 artifact flow
            self.assertTrue(parse_hypothesis(g2_ws["prop_a"]).has_frontmatter)
            self.assertLess(len(_proposal_body_text(g2_ws["prop_a"])), PROPOSAL_MIN)
            self.assertIn("确认式经验闭环摘要", g2_ws["evolve"])
            self.assertIn("experience_bank.md", g2_ws["evolve"])
            self.assertIn("attribution_ledger.md", g2_ws["evolve"])
            self.assertIn("lineage_chain.md", g2_ws["evolve"])
            self.assertIn("trial_journal.md", g2_ws["evolve"])
            self.assertIn("CONFIRMED_MICRO_STEP", g2_ws["attr"])
            self.assertIn("LOCAL_TO_HIDDEN_ILLUSION", g2_ws["attr"])
            self.assertIn("⚡", g2_ws["attr"])
            self.assertIn("g1a", g2_ws["lineage"])
            self.assertIn("已晋级 `g1a`", g2_ws["journal"])
            self.assertIn("w=0.4", g2_ws["journal"])
            self.assertIn("单因子消融边际贡献与交互分解", g2_ws["journal"])
            self.assertIn("nonlinear_model_family", g2_ws["exp_bank"])
            self.assertIn("已合入当前在任模板", g2_ws["exp_bank"])
            self.assertIn("cross_target_coupling", g2_ws["exp_bank"])
            self.assertIn("provisional", g2_ws["exp_bank"])
            self.assertIn("本地→隐藏期过拟合陷阱", g2_ws["exp_bank"])

            # Verify Gen 2 dead_end_warnings fires dynamically on Gen 1 overfit_trap
            art_g1 = build_experience_artifacts(v1)
            tools_g2 = EvolverTools(
                root=root / "t_g2", incumbent=g1a_h, names=("a",), tag="t", smoke=bench,
                runtime=None, limits=Limits(), forbidden=(), deadline=clock.now() + 600,  # type: ignore[arg-type]
                usage=dict, event=lambda *_: None, generation=2,
                playbook_dead_ends=art_g1["playbook_dead_ends"],
            )
            tools_g2._edits["a"] = (
                {"template/predictor.py:tail_bias = 0.15"},
                {"template/predictor.py:tail_bias = 0.15"},
            )
            g2_dead_warns = tools_g2.dead_end_warnings(
                "a", proposal="---\nmechanism_tags: [tail_bias_calibration]\n---\n尝试尾部偏差"
            )
            self.assertTrue(any("反转陷阱预警" in w and "g1c" in w for w in g2_dead_warns))

            # --- GENERATION 2 ROUND EXECUTION ---
            def propose_g2(rid, gen, *args):
                prop_2a = (
                    "---\nbase: incumbent\nmechanism_tags: [cross_target_coupling]\n"
                    "expected_direction: {overall: '+'}\nfalsification: '若隐藏期不增则推翻'\n---\n跨目标二阶耦合。"
                )
                prop_2b = (
                    "---\nbase: incumbent\nmechanism_tags: [exog_feature_engineering]\n"
                    "expected_direction: {overall: '+'}\nfalsification: '若隐藏期不增则推翻'\n---\n外生驱动优先级。"
                )
                for cname, cdig, summ, prop, patch_txt, smk in (
                    ("a", "d_g2a", "跨目标耦合特征 v2", prop_2a, "+cross_target = 2\n",
                     {"score": 0.118, "incumbent_score": 0.114}),
                    ("b", g2b_h.digest, "外生驱动优先级扩展", prop_2b, "+exog_priority = ['rad']\n",
                     {"score": 0.130, "incumbent_score": 0.114}),
                ):
                    evo._log(rid, "candidate_proposed", {
                        "generation": gen, "name": cname, "digest": cdig, "parent": g1a_h.digest,
                        "summary": summ, "proposal": prop, "hypothesis": parse_hypothesis(prop).to_dict(),
                        "changes": [{"path": "template/predictor.py", "status": "modified", "added": 1, "removed": 0,
                                     "patch": patch_txt}],
                        "smoke": smk,
                    })
                return [
                    {"name": "a", "digest": "d_g2a", "harness": harnesses["d_g2a"], "template_only": True},
                    {"name": "b", "digest": g2b_h.digest, "harness": g2b_h, "template_only": True},
                ]

            def _eval_g2(entry: dict) -> Evaluation:
                if entry["role"] == "incumbent":
                    return eval_base
                if entry["candidate"] == "a":
                    return eval_micro_dip if entry["task"].endswith(":t3") else eval_micro_pos
                return eval_win

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_propose", side_effect=propose_g2),
                patch.object(evo, "_fast_track_templates", return_value=_make_fast_entries(
                    g1a_h.digest, [("a", "d_g2a"), ("b", g2b_h.digest)]
                )),
                patch.object(evo, "_evaluation", side_effect=_eval_g2),
                patch.object(evo, "_record_template_attribution"),
            ):
                v1_cur = evo.view(run_id)
                evo._round(run_id, v1_cur, evo.state(v1_cur))

            v2 = evo.view(run_id)
            self.assertEqual(v2["incumbent"], g2b_h.digest)
            self.assertEqual(len(v2["playbook_deltas"]), 2)

            # --- GENERATION 3 LIFECYCLE TRANSITION VERIFICATION ---
            art_g3 = build_experience_artifacts(v2)
            pb_g3 = {e["mechanism_id"]: e for e in art_g3["playbook"]["entries"]}
            # provisional -> confirmed after 2nd independent positive micro-step!
            self.assertEqual(pb_g3["cross_target_coupling"]["status"], "confirmed")
            self.assertEqual(pb_g3["cross_target_coupling"]["helpful_count"], 2)
            # Both trunk winners absorbed_in_incumbent!
            self.assertEqual(pb_g3["nonlinear_model_family"]["status"], "absorbed_in_incumbent")
            self.assertEqual(pb_g3["exog_feature_engineering"]["status"], "absorbed_in_incumbent")
            # Gen 1 overfit trap persists as refuted/overfit_trap!
            self.assertEqual(pb_g3["tail_bias_calibration"]["status"], "refuted")
            self.assertEqual(pb_g3["tail_bias_calibration"]["category"], "overfit_trap")

            # Verify deterministic ledger delta replay matches Gen 3 Playbook state!
            replayed_g3, rej_g3 = apply_playbook_deltas(
                [], v2["playbook_deltas"], art_g3["attribution_records"]
            )
            self.assertEqual(rej_g3, 0)
            rep_g3 = {e["mechanism_id"]: e for e in replayed_g3}
            self.assertEqual(rep_g3["cross_target_coupling"]["status"], "confirmed")
            self.assertEqual(rep_g3["cross_target_coupling"]["helpful_count"], 2)
            self.assertEqual(rep_g3["nonlinear_model_family"]["status"], "absorbed_in_incumbent")
            self.assertEqual(rep_g3["nonlinear_model_family"]["helpful_count"], 1)
            self.assertEqual(rep_g3["exog_feature_engineering"]["status"], "absorbed_in_incumbent")
            self.assertEqual(rep_g3["tail_bias_calibration"]["status"], "refuted")
            self.assertEqual(rep_g3["tail_bias_calibration"]["category"], "overfit_trap")

            # Verify Gen 3 workspace rendering (EVOLVE.md, experience_bank.md, lineage_chain.md)
            g3_ws: dict[str, str] = {}

            def fake_agent_g3(**kwargs):
                work = kwargs["root"] / "work"
                g3_ws["evolve"] = (work / "EVOLVE.md").read_text("utf-8")
                g3_ws["exp_bank"] = (work / "evidence" / "experience_bank.md").read_text("utf-8")
                g3_ws["lineage"] = (work / "evidence" / "lineage_chain.md").read_text("utf-8")
                return _fake_session()

            with (
                patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace(python_roots=())),
                patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent_g3),
                patch("ecogym.evolution.evolver.scratch_root", return_value=root / "sc_g3"),
                patch("ecogym.evolution.evolver.ecogym_home", return_value=root / "hm_g3"),
                patch.dict("os.environ", {"ECOGYM_HOME": str(root / "hm_g3")}),
            ):
                (root / "sc_g3").mkdir()
                (root / "hm_g3").mkdir()
                run_evolver(
                    run_id=run_id, generation=3, incumbent=g2b_h, suite=suite, tasks=[bench.task],
                    benches={bench.task.id: bench}, view=v2, ledger_path=ledger_path,
                    settings=EvolverSettings(minutes=5.0, tokens=100_000, candidates=2),
                    repeats=1, episode_minutes=5.0, episode_tokens=50_000, model=None, limits=Limits(),
                    method_research="internal",
                )
            self.assertIn("cross_target_coupling", g3_ws["evolve"])
            self.assertIn("tail_bias_calibration", g3_ws["evolve"])
            self.assertIn("confirmed", g3_ws["exp_bank"])
            self.assertIn("exog_feature_engineering", g3_ws["exp_bank"])
            self.assertIn("g1a", g3_ws["lineage"])
            self.assertIn("g2b", g3_ws["lineage"])

    def test_duplicate_refs_unverified_deprecate_merge_lifecycle_and_render_dedup(self) -> None:
        recs = [
            {"generation": 1, "name": "a", "label": "g1a", "digest": "da", "adopted": False,
             "hidden_delta": 0.003, "verdict": VERDICT_CONFIRMED_MICRO_STEP},
            {"generation": 1, "name": "b", "label": "g1b", "digest": "db", "adopted": False,
             "hidden_delta": 0.0001, "verdict": VERDICT_INEFFECTIVE_NOOP},
            {"generation": 2, "name": "a", "label": "g2a", "digest": "dc", "adopted": False,
             "hidden_delta": 0.004, "verdict": VERDICT_CONFIRMED_MICRO_STEP},
            {"generation": 2, "name": "b", "label": "g2b", "digest": "dd", "adopted": False,
             "hidden_delta": -0.010, "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION},
            {"generation": 2, "name": "c", "label": "g2c", "digest": "de", "adopted": False,
             "hidden_delta": -0.0001, "verdict": VERDICT_INCONCLUSIVE_NOISE},
            {"generation": 2, "name": "d", "label": "g2d", "digest": "df", "adopted": False,
             "hidden_delta": 0.002, "verdict": VERDICT_TRADE_OFF_SPECIALIST},
            {"generation": 3, "name": "a", "label": "g3a", "digest": "dg", "adopted": True,
             "hidden_delta": 0.012, "verdict": VERDICT_CONFIRMED_WIN},
            {"generation": 3, "name": "b", "label": "g3b", "digest": "dh", "adopted": False,
             "hidden_delta": 0.0001, "verdict": VERDICT_INEFFECTIVE_NOOP},
        ]

        # 1) Duplicate alias refs inside a single ADD / SUPPORT / REFUTE op collapse to 1 ref (no gate bypass!)
        dup_add, _ = apply_playbook_deltas([], [{"generation": 1, "source": "curated", "ops": [{
            "op": "ADD", "id": "exp-da", "title": "da", "status": "confirmed",
            "evidence_refs": [{"gen": 1, "cand": "g1a"}, {"gen": 1, "cand": "a"}],
        }]}], recs)
        self.assertEqual(dup_add[0]["status"], "provisional")
        self.assertEqual(dup_add[0]["helpful_count"], 1)

        dup_sup, _ = apply_playbook_deltas([], [{"generation": 1, "source": "curated", "ops": [{
            "op": "SUPPORT", "id": "exp-ds", "title": "ds",
            "evidence_refs": [{"gen": 1, "cand": "g1a"}, {"gen": 1, "cand": "a"}],
        }]}], recs)
        self.assertEqual(dup_sup[0]["status"], "provisional")
        self.assertEqual(dup_sup[0]["helpful_count"], 1)

        dup_ref, _ = apply_playbook_deltas([], [{"generation": 1, "source": "curated", "ops": [{
            "op": "REFUTE", "id": "exp-dr", "title": "dr",
            "evidence_refs": [{"gen": 1, "cand": "g1b"}, {"gen": 1, "cand": "b"}],
        }]}], recs)
        self.assertEqual(dup_ref[0]["status"], "provisional")
        self.assertEqual(dup_ref[0]["neutral_count"], 1)

        # 2) Unverified or positive DEPRECATE is rejected; negative/noop DEPRECATE is accepted
        e_good = {
            "id": "exp-good", "mechanism_id": "good", "category": "confirmed_mechanism", "title": "Good",
            "status": "confirmed", "helpful_count": 2, "harmful_count": 0, "neutral_count": 0,
            "evidence_refs": [{"gen": 1, "cand": "g1a", "verdict": VERDICT_CONFIRMED_MICRO_STEP, "delta": 0.003}],
        }
        res_dep_bad, rej_dep_bad = apply_playbook_deltas([e_good], [{"generation": 2, "source": "curated", "ops": [
            {"op": "DEPRECATE", "id": "exp-good"},
            {"op": "DEPRECATE", "id": "exp-good", "evidence_refs": []},
            {"op": "DEPRECATE", "id": "exp-good", "evidence_refs": [{"gen": 1, "cand": "g1a"}]},
        ]}], recs)
        self.assertEqual(rej_dep_bad, 3)
        self.assertEqual(res_dep_bad[0]["status"], "confirmed")
        res_dep_ok, rej_dep_ok = apply_playbook_deltas([e_good], [{"generation": 2, "source": "curated", "ops": [
            {"op": "DEPRECATE", "id": "exp-good", "evidence_refs": [{"gen": 1, "cand": "g1b"}]},
        ]}], recs)
        self.assertEqual(rej_dep_ok, 0)
        self.assertEqual(res_dep_ok[0]["status"], "deprecated")
        self.assertEqual(res_dep_ok[0]["neutral_count"], 1)

        # 3) REFUTE on INCONCLUSIVE_NOISE counts neutral_count (not harmful_count);
        #    REFINE_CONDITION on TRADE_OFF_SPECIALIST never clobbers overfit_trap with 0 wins
        r_noise, _ = apply_playbook_deltas([], [{"generation": 2, "source": "curated", "ops": [
            {"op": "REFUTE", "id": "exp-noise", "title": "n", "evidence_refs": [{"gen": 2, "cand": "g2c"}]},
        ]}], recs)
        self.assertEqual(r_noise[0]["harmful_count"], 0)
        self.assertEqual(r_noise[0]["neutral_count"], 1)

        r_trap, _ = apply_playbook_deltas([], [{"generation": 2, "source": "curated", "ops": [
            {"op": "REFUTE", "id": "exp-trap", "title": "t", "evidence_refs": [{"gen": 2, "cand": "g2b"}]},
            {"op": "REFINE_CONDITION", "id": "exp-trap", "condition": "split",
             "evidence_refs": [{"gen": 2, "cand": "g2d"}]},
        ]}], recs)
        self.assertEqual(r_trap[0]["status"], "refuted")
        self.assertEqual(r_trap[0]["category"], "overfit_trap")

        # 4) MERGE recomputes status & category across all transitions, preserves guidance, and stays idempotent >8 refs
        e_p1 = {
            "id": "exp-p1", "mechanism_id": "p1", "category": "confirmed_mechanism", "title": "p1",
            "status": "provisional", "guidance": "keep p1", "helpful_count": 1, "harmful_count": 0, "neutral_count": 0,
            "evidence_refs": [{"gen": 1, "cand": "g1a", "verdict": VERDICT_CONFIRMED_MICRO_STEP, "delta": 0.003}],
        }
        e_p2 = {
            "id": "exp-p2", "mechanism_id": "p2", "category": "confirmed_mechanism", "title": "p2",
            "status": "provisional", "guidance": "", "helpful_count": 1, "harmful_count": 0, "neutral_count": 0,
            "evidence_refs": [{"gen": 2, "cand": "g2a", "verdict": VERDICT_CONFIRMED_MICRO_STEP, "delta": 0.004}],
        }
        m_conf, _ = apply_playbook_deltas([e_p1, e_p2], [{"generation": 2, "source": "curated", "ops": [
            {"op": "MERGE", "id": "exp-p1", "target_id": "exp-p2"},
        ]}], recs)
        self.assertEqual(m_conf[0]["status"], "confirmed")
        self.assertEqual(m_conf[0]["helpful_count"], 2)
        self.assertEqual(m_conf[0]["guidance"], "keep p1")

        e_tr = {
            "id": "exp-tr", "mechanism_id": "tr", "category": "overfit_trap", "title": "tr",
            "status": "refuted", "helpful_count": 0, "harmful_count": 1, "neutral_count": 0,
            "evidence_refs": [{"gen": 2, "cand": "g2b", "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION, "delta": -0.01}],
        }
        m_mix, _ = apply_playbook_deltas([e_tr, e_p2], [{"generation": 2, "source": "curated", "ops": [
            {"op": "MERGE", "id": "exp-tr", "target_id": "exp-p2"},
        ]}], recs)
        self.assertEqual(m_mix[0]["status"], "contested")
        self.assertEqual(m_mix[0]["category"], "regime_boundary")

        e_n1 = {
            "id": "exp-n1", "mechanism_id": "n1", "category": "dead_end", "title": "n1",
            "status": "provisional", "helpful_count": 0, "harmful_count": 0, "neutral_count": 1,
            "evidence_refs": [{"gen": 1, "cand": "g1b", "verdict": VERDICT_INEFFECTIVE_NOOP, "delta": 0.0001}],
        }
        e_n2 = {
            "id": "exp-n2", "mechanism_id": "n2", "category": "dead_end", "title": "n2",
            "status": "provisional", "helpful_count": 0, "harmful_count": 0, "neutral_count": 1,
            "evidence_refs": [{"gen": 3, "cand": "g3b", "verdict": VERDICT_INEFFECTIVE_NOOP, "delta": 0.0001}],
        }
        m_noop, _ = apply_playbook_deltas([e_n1, e_n2], [{"generation": 3, "source": "curated", "ops": [
            {"op": "MERGE", "id": "exp-n1", "target_id": "exp-n2"},
        ]}], recs)
        self.assertEqual(m_noop[0]["status"], "refuted")
        self.assertEqual(m_noop[0]["category"], "dead_end")

        # >8 refs idempotency when an evicted early event is replayed
        many_recs = [
            {"generation": i, "name": "a", "label": f"g{i}a", "digest": f"d{i}", "adopted": False,
             "hidden_delta": 0.003, "verdict": VERDICT_CONFIRMED_MICRO_STEP}
            for i in range(1, 12)
        ]
        many_evs = [{
            "generation": i, "source": "curated",
            "ops": [{
                "op": "SUPPORT", "id": "exp-long", "title": "long",
                "evidence_refs": [{"gen": i, "cand": f"g{i}a"}],
            }],
        } for i in range(1, 12)]
        many_evs.append(many_evs[0])
        r_long, _ = apply_playbook_deltas([], many_evs, many_recs)
        self.assertEqual(r_long[0]["helpful_count"], 11)
        self.assertEqual(len(r_long[0]["evidence_refs"]), 8)

        # 5) render_experience_bank never double-emits absorbed_in_incumbent entries with legacy category
        e_abs_dup = {
            "id": "exp-exog", "mechanism_id": "exog_feature_engineering", "category": "regime_boundary",
            "title": "Exog", "status": "absorbed_in_incumbent", "helpful_count": 1, "harmful_count": 0,
            "evidence_refs": [{"gen": 3, "cand": "g3a", "verdict": VERDICT_CONFIRMED_WIN, "delta": 0.012}],
        }
        md_single = render_experience_bank({"entries": [e_abs_dup], "coverage": {}})
        self.assertEqual(md_single.count("`exog_feature_engineering`"), 1)

    def test_prose_edit_scope_guard_digest_mismatch_cross_incumbent_and_clause_stripping(self) -> None:
        # 1) Copy-pasted frontmatter edit_scope=[template_feature] cannot bypass prose-only isolation
        prof_prose = extract_change_profile(
            [{"path": "instructions.md", "patch": "+prefer ExtraTreesRegressor\n"}],
            proposal="---\nedit_scope: [template_feature]\n---\nClarify workflow instructions.",
        )
        self.assertTrue(prof_prose["is_prose_only"])
        self.assertFalse(prof_prose["is_template_change"])

        # 2) Provably different template_digest blocks false heuristic screen match & false trial_journal promotion
        view_td = {
            "run_id": "evo:td-guard", "seed": {"digest": "s0"}, "incumbent": "s0",
            "screens": [
                {"generation": 2, "relay_stage": 1, "scope": "fast", "incumbent": "s0", "variants": [
                    {"name": "a", "status": "ok", "scope": "fast", "gain": 0.015, "walk_forward_gain": 0.014,
                     "err_corr": 0.86, "template_digest": "aaaa111122223333", "changed_symbols": ["_shared"]},
                ]},
                {"generation": 2, "relay_stage": 2, "scope": "full", "incumbent": "s0", "variants": [
                    {"name": "v_stage2", "status": "ok", "scope": "full", "gain": 0.018, "walk_forward_gain": 0.017,
                     "err_corr": 0.84, "template_digest": "cccc555566667777", "changed_symbols": ["_s2"]},
                ]},
            ],
            "rounds": [{"generation": 2, "incumbent": "s0", "finished": True, "candidates": [
                _candidate(
                    "a", digest="d_other", parent="s0", delta=0.001, summary="different template named a",
                    changes=[{"path": "template/predictor.py", "patch": "+def _shared(): return 2\n"}],
                    smoke={"template_digest": "bbbb999988887777"},
                ),
                _candidate(
                    "b", digest="d_s2", parent="s0", delta=0.014, adopted=True, summary="stage2 relay winner",
                    changes=[{"path": "template/predictor.py", "patch": "+def _s2(): return 1\n"}],
                    smoke={"template_digest": "cccc555566667777"},
                ),
            ]}],
        }
        recs_td = build_attribution_records(view_td)
        by_lbl = {r["label"]: r for r in recs_td}
        self.assertIsNone(by_lbl["g2a"]["local_uq_delta"])
        self.assertIsNone(by_lbl["g2a"]["err_corr"])
        self.assertAlmostEqual(by_lbl["g2b"]["local_uq_delta"], 0.018, places=4)
        tj_md = render_trial_journal(view_td, recs_td)
        self.assertNotIn("已晋级 `g2a`", tj_md)
        self.assertIn("已晋级 `g2b`", tj_md)

        # 3) After an adoption, diversity["err_corr_vs_incumbent"] (vs NEW incumbent) does NOT clobber
        #    earlier round sibling's smoke["err_corr"] (vs earlier round's incumbent)
        view_ci = {
            "run_id": "evo:ci", "seed": {"digest": "s0"}, "incumbent": "d1a",
            "rounds": [{"generation": 1, "incumbent": "s0", "finished": True, "outcome": "adopted", "adopted": "a",
                        "candidates": [
                            _candidate("a", digest="d1a", parent="s0", delta=0.05, adopted=True, summary="win",
                                       changes=[{"path": "template/predictor.py",
                                                 "patch": "+HistGradientBoostingRegressor()\n"}]),
                            _candidate("b", digest="d1b", parent="s0", delta=0.0006, summary="ema",
                                       changes=[{"path": "template/predictor.py", "patch": "+ema_bias = 0.01\n"}],
                                       smoke={"err_corr": 0.9995},
                                       tasks=[{"task": "t0", "delta": 0.0006}]),
                        ]}],
        }
        recs_ci = build_attribution_records(
            view_ci, diversity={"err_corr_vs_incumbent": {"d1b": 0.80}, "pairwise": []}
        )
        g1b = next(r for r in recs_ci if r["label"] == "g1b")
        self.assertAlmostEqual(g1b["err_corr"], 0.9995, places=4)
        self.assertEqual(g1b["verdict"], VERDICT_INEFFECTIVE_NOOP)

        # 4) Out-of-order records in render_attribution_ledger still keep MAX_LEDGER_ROWS newest generations
        ooo_recs = [
            {"generation": g, "name": "a", "label": f"g{g}a", "base_label": "incumbent",
             "mechanism_tags": ["cross_target_coupling"], "changed_symbols": [], "confounded": False,
             "local_uq_delta": 0.002, "local_wf_gain": None, "hidden_delta": 0.002, "better": 4, "tasks": 4,
             "horizons": {}, "err_corr": 0.95, "verdict": VERDICT_CONFIRMED_MICRO_STEP,
             "verdict_flags": [], "expectation_check": {}, "summary": f"gen {g}"}
            for g in [MAX_LEDGER_ROWS + 4, 1, MAX_LEDGER_ROWS + 5, 2, *range(3, MAX_LEDGER_ROWS + 4)]
        ]
        md_ooo = render_attribution_ledger(ooo_recs)
        self.assertIn(f"| `g{MAX_LEDGER_ROWS + 5}a` |", md_ooo)
        self.assertNotIn("| `g1a` |", md_ooo)

        # 5) Non-finite floats (NaN/Inf) are filtered out of summarize_screen_batch
        sb = summarize_screen_batch(
            generation=1, scope="fast", incumbent_digest="s0", incumbent_mean=0.1,
            tasks=["t0"],
            results=[{"name": "v1", "status": "ok", "blend_w": float("nan"), "gain": float("inf"), "pre_gain": 0.01}],
            seconds=1.0,
        )
        self.assertNotIn("blend_w", sb["variants"][0])
        self.assertNotIn("gain", sb["variants"][0])
        self.assertEqual(sb["variants"][0]["pre_gain"], 0.01)

        # 6) Prose summaries NEVER inject retired keyword tags; AST code imports drive objective family tags
        hard_cases = [
            ("Add Ridge and keep ema_bias unchanged", "+from sklearn.linear_model import Ridge\n",
             "linear_ridge", "online_ema_bias"),
            ("Add ExtraTreesRegressor with profile_anchor unchanged",
             "+from sklearn.ensemble import ExtraTreesRegressor\n",
             "random_forest", "profile_anchor_structure"),
            ("新增梯度提升树且锚点不变", "+from sklearn.ensemble import HistGradientBoostingRegressor\n",
             "gbdt", "profile_anchor_structure"),
            ("Remove ema_bias and train HistGradientBoostingRegressor",
             "+from sklearn.ensemble import HistGradientBoostingRegressor\n",
             "gbdt", "online_ema_bias"),
            ("Drop tail_bias and fit Ridge", "+from sklearn.linear_model import Ridge\n",
             "linear_ridge", "tail_bias_calibration"),
            ("Remove ema_bias + tail_bias, add Ridge", "+from sklearn.linear_model import Ridge\n",
             "linear_ridge", "tail_bias_calibration"),
            ("移除 ema_bias, 新增 Ridge", "+from sklearn.linear_model import Ridge\n",
             "linear_ridge", "online_ema_bias"),
            ("Replace tail_bias with ExtraTreesRegressor", "+from sklearn.ensemble import ExtraTreesRegressor\n",
             "random_forest", "tail_bias_calibration"),
            ("Use drop_na and dropout with Ridge", "+from sklearn.linear_model import Ridge\n",
             "linear_ridge", None),
        ]
        for text, patch_txt, exp_tag, excl_tag in hard_cases:
            prof = extract_change_profile([{"path": "template/predictor.py", "patch": patch_txt}], summary=text)
            self.assertIn(exp_tag, prof["mechanism_tags"], msg=text)
            if excl_tag is not None:
                self.assertNotIn(excl_tag, prof["mechanism_tags"], msg=text)

    def test_judge_timeout_contaminated_candidate_does_not_refute_algorithm_or_poison_dead_ends(self):
        from ecogym.evolution.evolver import dead_ends
        from ecogym.evolution.experience import (
            VERDICT_CONFIRMED_REGRESSION,
            VERDICT_INCONCLUSIVE_NOISE,
            build_attribution_records,
            candidate_judge_timeout_info,
            curate_round_deltas,
            verify_playbook_delta,
        )

        tasks = [f"greenhouse.agc2018.cucumber.climate@1:T{i}" for i in range(4)] + [
            f"greenhouse.agc2019.tomato.climate@1:T{i}" for i in range(4, 8)
        ]
        # Mirror evo:bf0c6c988b25 Gen 1:
        # - g1d (slow O(T^2) ridge) hits 4/16 judge timeouts -> negative on those 4 tasks, +0.0284 on other 4 tasks
        # - g1b (genuine bad edit, all score_status="ok") -> real regression
        # - g1e (1/16 judge timeout + genuinely bad on all other 7 tasks) -> still a real regression!
        g1d_deltas = [-0.126, -0.142, -0.140, -0.010, 0.012, 0.047, 0.064, -0.147]
        g1b_deltas = [-0.04, -0.03, -0.02, -0.05, -0.02, -0.01, -0.03, 0.01]
        g1e_deltas = [-0.12, -0.04, -0.05, -0.03, -0.04, -0.02, -0.03, -0.04]

        def _dec(deltas):
            return {
                "adopted": False,
                "reason": "task_regression:T0",
                "delta": sum(deltas) / len(deltas),
                "interval": [min(deltas), max(deltas)],
                "tasks": [
                    {"task": t, "delta": d, "incumbent": 0.15, "candidate": 0.15 + d,
                     "reason": "credible_regression" if d < -0.05 else "ok"}
                    for t, d in zip(tasks, deltas, strict=True)
                ],
            }

        episodes = []
        for cname, dig, jto_idxs in [
            ("d", "dig_g1d", {0, 1, 2, 7}),
            ("b", "dig_g1b", set()),
            ("e", "dig_g1e", {0}),
        ]:
            for idx, t in enumerate(tasks):
                for rep in (0, 1):
                    is_jto = (rep == 0 and idx in jto_idxs)
                    episodes.append({
                        "episode": f"ep:{cname}-{idx}-{rep}",
                        "task": t,
                        "harness": dig,
                        "role": "candidate",
                        "candidate": cname,
                        "replicate": rep,
                        "status": "finished",
                        "score": -0.14 if is_jto else 0.16,
                        "score_status": "timeout" if is_jto else "ok",
                        "score_rejudged": is_jto,
                    })

        ridge_patch = [{"path": "template/predictor.py", "patch": "+def build_profiles(): pass\n+class _Ridge: pass\n"}]
        bad_patch = [{"path": "template/predictor.py", "patch": "+def bad_model(): return 0\n"}]
        view = {
            "run_id": "evo:bf0c6c988b25",
            "incumbent": "seed0",
            "seed": {"digest": "seed0", "name": "seed"},
            "rounds": [{
                "generation": 1,
                "finished": True,
                "incumbent": "seed0",
                "episodes": episodes,
                "candidates": [
                    {
                        "name": "d", "digest": "dig_g1d", "parent": "seed0", "status": "not_adopted",
                        "summary": "causal rolling diurnal profile + ridge residual",
                        "proposal": "---\nmechanism_tags: [diurnal_profile, anomaly_ridge]\n---\n# d\n",
                        "changes": ridge_patch,
                        "smoke": {"score": 0.16, "incumbent_score": 0.0, "status": "ok"},
                        "decision": _dec(g1d_deltas),
                    },
                    {
                        "name": "b", "digest": "dig_g1b", "parent": "seed0", "status": "not_adopted",
                        "summary": "bad_model",
                        "proposal": "---\nmechanism_tags: [online_ema_bias]\n---\n# b\n",
                        "changes": bad_patch,
                        "decision": _dec(g1b_deltas),
                    },
                    {
                        "name": "e", "digest": "dig_g1e", "parent": "seed0", "status": "not_adopted",
                        "summary": "bad_model_with_one_timeout",
                        "proposal": "---\nmechanism_tags: [tail_bias_calibration]\n---\n# e\n",
                        "changes": [{"path": "template/predictor.py", "patch": "+def bad_e(): return -1\n"}],
                        "decision": _dec(g1e_deltas),
                    },
                ],
            }],
        }

        c_d, c_b, c_e = view["rounds"][0]["candidates"]
        self.assertEqual(candidate_judge_timeout_info(view["rounds"][0], c_d), (True, 4, 16))
        self.assertEqual(candidate_judge_timeout_info(view["rounds"][0], c_b), (False, 0, 16))
        self.assertEqual(candidate_judge_timeout_info(view["rounds"][0], c_e), (False, 1, 16))

        recs = build_attribution_records(view)
        rec_d = next(r for r in recs if r["label"] == "g1d")
        rec_b = next(r for r in recs if r["label"] == "g1b")
        rec_e = next(r for r in recs if r["label"] == "g1e")
        self.assertTrue(rec_d["timeout_contaminated"])
        self.assertEqual(rec_d["judge_timeout_episodes"], 4)
        self.assertEqual(rec_d["verdict"], VERDICT_INCONCLUSIVE_NOISE)
        self.assertEqual(rec_b["verdict"], VERDICT_CONFIRMED_REGRESSION)
        self.assertEqual(rec_e["verdict"], VERDICT_CONFIRMED_REGRESSION)

        # Deterministic playbook delta must NOT refute g1d's algorithmic tags
        delta = curate_round_deltas(view, generation=1)
        self.assertIsNotNone(delta)
        refuted_cands = {
            ref["cand"] for op in delta["ops"] if op["op"] == "REFUTE" for ref in op.get("evidence_refs") or ()
        }
        self.assertNotIn("g1d", refuted_cands)
        self.assertIn("g1b", refuted_cands)
        self.assertIn("g1e", refuted_cands)

        # Even a manually supplied REFUTE op citing g1d must be rejected by verify_playbook_delta
        accepted, rejected = verify_playbook_delta(
            [{"op": "REFUTE", "id": "exp-anomaly_ridge", "title": "anomaly_ridge",
              "evidence_refs": [{"gen": 1, "cand": "g1d", "delta": round(rec_d["hidden_delta"], 4)}]}],
            recs,
        )
        self.assertEqual(accepted, [])
        self.assertEqual(len(rejected), 1)
        self.assertIn("timeout_contaminated_evidence", rejected[0]["reason"])

        # evolver.dead_ends must exclude timeout-contaminated g1d, while keeping g1b and g1e
        de = dead_ends([view], min_delta=0.005, current="evo:bf0c6c988b25")
        de_labels = {item["label"] for item in de}
        self.assertNotIn("g1d", de_labels)
        self.assertIn("g1b", de_labels)
        self.assertIn("g1e", de_labels)


if __name__ == "__main__":
    unittest.main()
