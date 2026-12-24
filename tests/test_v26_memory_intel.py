"""Comprehensive unit and replay tests for V26 WS-4 cross-round memory, dual-scale purity,
ceteris-paribus attribution, clade/basin exhaustion, bounded single-pass evidence, and atlas hygiene.

Covers all WS-4 root-cause fixes:
1. experience.py: all 4 ceteris-paribus sites (tpl_scissors, INEFFECTIVE_NOOP, CONFIRMED_MICRO_STEP,
   LOCAL_TO_HIDDEN_ILLUSION significance & CONFIRMED_REGRESSION tautology), full-template AST-delta
   7-dim MetaShare tagging & refactor subtraction, pred_rms_dist screen persistence, and unmaterialized
   veracity badges.
2. playbook.py: zero same-round opposing Playbook ops (Run 3 G7 SUPPORT+REFUTE & Run 4 G6
   MARK_ABSORBED+REFUTE replays) while preserving deterministic playbook_updated schema, statistical
   significance lockout on overfit_trap, cumulative ancestor protection, and unified dead-end lockout.
3. pareto.py: three-part clade exhaustion (downward propagation across unadopted subtrees,
   zero-marginal-gain child exclusion, behavioral task-delta basin clustering closing base=None
   lineage laundering), dual-scale structural partition in extract_absolute_scores & extract_points,
   pred_rms_dist wiring, and incumbent/ancestor/tried_pairs exclusion in render_pareto_section.
4. ensemble.py: strict dual-scale separation in ensemble_scores & version_diversity, zero Jensen
   inflation on multi-replicate stochastic episodes (R >= 2), and preserved historical_err_corr
   for superseded incumbents.
5. evidence.py: 1-hop & 2-hop transitive holdout / Mode B / method_research anti-leakage in
   related_runs via ancestry.provenance_runs, unfinished round exclusion, scale-pure archive intel
   and triage, step=="1h" diurnal fix in render_local_residual_profile, single-pass write_evidence,
   >64 unmaterialized labeling, and hard byte/round caps on rendered markdown files.
6. atlas.py: 100% deterministic output (zero random noise), multi-episode task profiling & lag-ACF
   isolation, per-run cumulative uq query budget cap, is_diurnal_cycle step fix, and zero raw
   uncontracted uq floats printed in atlas.markdown.
"""

from __future__ import annotations

import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import save_predictions
from ecogym.episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.atlas import (
    MAX_UQ_QUERIES_PER_RUN,
    build_data_atlas,
    is_diurnal_cycle,
)
from ecogym.evolution.ensemble import EVERY, ensemble_scores, version_diversity
from ecogym.evolution.evidence import (
    MAX_ARCHIVE_BYTES,
    MAX_ARCHIVE_ROUNDS,
    MAX_LESSONS_BYTES,
    MAX_LESSONS_PER_KIND,
    MAX_MATERIALIZED_EPISODES,
    MAX_MODEL_ARTIFACTS_BYTES,
    MAX_OVERVIEW_BYTES,
    MAX_TRIAGE_BYTES,
    _collect_archive_task_cell_intel,
    archive,
    contrast_pairs,
    lessons,
    model_artifacts_summary,
    overview,
    related_runs,
    render_local_residual_profile,
    triage,
    write_evidence,
)
from ecogym.evolution.evidence import (
    _completed_rounds as evidence_completed_rounds,
)
from ecogym.evolution.experience import (
    VERDICT_CONFIRMED_MICRO_STEP,
    VERDICT_CONFIRMED_REGRESSION,
    VERDICT_INEFFECTIVE_NOOP,
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    _classify_verdict,
    build_attribution_records,
    episode_note_veracity_badge,
    extract_change_profile,
    summarize_screen_batch,
)
from ecogym.evolution.fold import EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE, fold
from ecogym.evolution.pareto import (
    ArchivePoint,
    _behavioral_basin_stats,
    build_island_table,
    clade_progress,
    extract_absolute_scores,
    extract_points,
    operator_schedule_section,
    render_pareto_section,
    select_stepping_stone_parent,
)
from ecogym.evolution.pareto import (
    _completed_rounds as pareto_completed_rounds,
)
from ecogym.evolution.playbook import (
    SCHEMA_PLAYBOOK,
    apply_playbook_deltas,
    build_experience_playbook,
    curate_round_deltas,
    playbook_dead_ends,
    unified_dead_end_mechanisms,
)
from ecogym.kernel.ledger import Ledger
from ecogym.solvers import Genome
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _eval_with_noise(
    stage: Any,
    target_score: float,
    *,
    seed: int = 0,
    orth_mix: float = 0.0,
) -> Evaluation:
    """Create an aligned Evaluation with controlled skill and orthogonal error direction."""

    obs = np.asarray(stage.observed, dtype=np.float64)
    baseline = np.asarray(stage.baseline, dtype=np.float64)
    base_err = obs - baseline
    scale = max(0.0, 1.0 - float(target_score))
    if orth_mix <= 0.0:
        pred = obs - scale * base_err
    else:
        rng = np.random.default_rng(seed)
        pert = rng.standard_normal(obs.shape)
        out_err = np.zeros_like(base_err)
        base_mix = float(np.sqrt(max(0.0, 1.0 - orth_mix * orth_mix)))
        for ci in range(obs.shape[0]):
            mask = np.isfinite(base_err[ci])
            b = base_err[ci, mask]
            p = pert[ci, mask]
            b_norm = float(np.linalg.norm(b))
            if b_norm > 1e-12:
                p = p - (float(np.dot(p, b)) / (b_norm * b_norm)) * b
                p_norm = float(np.linalg.norm(p))
                if p_norm > 1e-12:
                    p = p * (b_norm / p_norm)
            out_err[ci, mask] = scale * (base_mix * b + orth_mix * p)
        pred = obs - out_err
    return Evaluation(
        Genome(f"v26-{seed}", {}),
        stage,
        pred,
        np.zeros(len(stage.cells), dtype=int),
    )


def _decision(
    inc_scores: dict[str, float],
    cand_scores: dict[str, float],
    *,
    adopted: bool = False,
    reason: str = "below_practical_delta",
    interval: list[float] | None = None,
) -> dict[str, Any]:
    tasks = [
        {
            "task": tid,
            "incumbent": inc_scores[tid],
            "candidate": cand_scores[tid],
            "delta": cand_scores[tid] - inc_scores[tid],
        }
        for tid in sorted(cand_scores)
    ]
    mean_d = sum(t["delta"] for t in tasks) / len(tasks)
    return {
        "adopted": adopted,
        "reason": reason,
        "delta": mean_d,
        "interval": interval if interval is not None else [mean_d - 0.004, mean_d + 0.004],
        "tasks": tasks,
        "horizons": {},
        "groups": {},
        "cells": {},
    }


class TestV26ExperienceCeterisParibusAndAST(unittest.TestCase):
    """Verify all 4 experience.py ceteris-paribus sites, AST-delta 7-dim tagging, and veracity badges."""

    def test_site1_tpl_scissors_uses_base_relative_gain_run3_g9b_replay(self) -> None:
        # g7a had +0.009 template gain over incumbent, but g9b (built on g7a) degraded template by -0.001
        # while claiming +0.025 local_uq_delta and ending with base_hidden_delta = -0.001 (CI crosses zero).
        verdict, flags = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=0.004,
            win_share=0.75,
            task_deltas=[0.006, 0.006, 0.006, -0.002],
            credible_veto=False,
            horizons={},
            groups={},
            local_uq_delta=0.025,
            err_corr=0.980,
            ci_crosses_zero=True,
            template_gain=0.008,  # inherited stale gain from g7a vs old incumbent!
            base_hidden_delta=-0.001,
            base_template_delta=-0.001,  # actual base-relative template delta is NEGATIVE!
            base_win_share=0.25,
            base_task_deltas=[-0.001, -0.001, -0.001, -0.001],
            base_err_corr=0.985,
        )
        self.assertEqual(verdict, VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
        self.assertTrue(any("置信区间跨零" in f for f in flags))

    def test_site2_ineffective_noop_triggers_on_base_relative_delta(self) -> None:
        # Built on rejected g7a (+0.0052 vs incumbent): candidate changes nothing relative to g7a
        # (base_hidden_delta=+0.0001, base_task_deltas all <=0.0002), while hidden_delta=+0.0053 vs incumbent!
        verdict, _flags = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=0.0053,
            win_share=0.75,
            task_deltas=[0.012, 0.010, 0.008, -0.009],
            credible_veto=False,
            horizons={},
            groups={},
            local_uq_delta=0.0002,
            err_corr=0.960,
            ci_crosses_zero=True,
            base_hidden_delta=0.0001,
            base_win_share=0.50,
            base_task_deltas=[0.0002, 0.0001, 0.0001, 0.0000],
            base_err_corr=0.9996,
        )
        self.assertEqual(verdict, VERDICT_INEFFECTIVE_NOOP)

    def test_site3_confirmed_micro_step_blocks_zero_marginal_gain_clones_run3_replay(self) -> None:
        # Run 3 g8a/g8b/g9b replay: rejected parent g7a has +0.0052 over incumbent, clone g8b built on g7a
        # achieves +0.0053 (+0.0001 marginal over g7a). Must NEVER emit CONFIRMED_MICRO_STEP or SUPPORT!
        inc_t = {"t1": 0.500, "t2": 0.500, "t3": 0.500, "t4": 0.500}
        g7a_t = {"t1": 0.512, "t2": 0.510, "t3": 0.508, "t4": 0.491}  # mean +0.00525, 3/4 wins
        g8b_t = {"t1": 0.5121, "t2": 0.5101, "t3": 0.5081, "t4": 0.4911}  # +0.0001 over g7a!
        view = {
            "run_id": "evo:run3-micro",
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "s0",
            "rounds": [
                {
                    "generation": 7,
                    "incumbent": "s0",
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g7a",
                            "parent": "s0",
                            "status": "not_adopted",
                            "summary": "外生特征筛选",
                            "changes": [{"path": "template/predictor.py", "patch": "+known_future_columns = []\n"}],
                            "smoke": {"score": 0.506, "incumbent_score": 0.500},
                            "decision": _decision(inc_t, g7a_t, interval=[-0.001, 0.011]),
                        }
                    ],
                    "episodes": [],
                },
                {
                    "generation": 8,
                    "incumbent": "s0",
                    "finished": True,
                    "candidates": [
                        {
                            "name": "b",
                            "digest": "d_g8b",
                            "parent": "s0",
                            "base": {"label": "g7a", "digest": "d_g7a"},
                            "status": "not_adopted",
                            "summary": "微调同相位锚点",
                            "changes": [{"path": "template/predictor.py", "patch": "+seasonal_anchor = 1.0\n"}],
                            "smoke": {"score": 0.5061, "incumbent_score": 0.500},
                            "decision": _decision(inc_t, g8b_t, interval=[-0.001, 0.011]),
                        }
                    ],
                    "episodes": [],
                },
            ],
        }
        recs = build_attribution_records(view)
        rec_g8b = next(r for r in recs if r["label"] == "g8b")
        self.assertNotEqual(rec_g8b["verdict"], VERDICT_CONFIRMED_MICRO_STEP)
        self.assertEqual(rec_g8b["verdict"], VERDICT_INEFFECTIVE_NOOP)

        delta_g8 = curate_round_deltas(view, 8)
        support_ops = [op for op in (delta_g8 or {}).get("ops", ()) if op.get("op") == "SUPPORT"]
        self.assertEqual(support_ops, [])

        # Genuine statistically supported base-relative micro-step (>= 0.002 over base, CI > 0) DOES pass
        v_ok, _ = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=0.0064,
            win_share=0.75,
            task_deltas=[0.013, 0.011, 0.009, -0.008],
            credible_veto=False,
            horizons={},
            groups={},
            local_uq_delta=0.003,
            err_corr=0.970,
            ci_crosses_zero=False,
            ci_lo=0.0006,
            base_hidden_delta=0.0032,
            base_win_share=0.75,
            base_task_deltas=[0.0040, 0.0040, 0.0048, 0.0000],
            base_err_corr=0.985,
        )
        self.assertEqual(v_ok, VERDICT_CONFIRMED_MICRO_STEP)

    def test_site4_consistent_ci_regression_not_dropped_by_tautology(self) -> None:
        # Unanimous 0/4 regression of -0.004 with CI strictly below 0 -> CONFIRMED_REGRESSION!
        verdict, _ = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=-0.004,
            win_share=0.0,
            task_deltas=[-0.004, -0.004, -0.004, -0.004],
            credible_veto=False,
            horizons={},
            groups={},
            local_uq_delta=0.001,
            err_corr=0.970,
            ci_crosses_zero=False,
        )
        self.assertEqual(verdict, VERDICT_CONFIRMED_REGRESSION)

    def test_ast_delta_7dim_coverage_and_refactor_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base_tpl"
            cand_dir = root / "cand_tpl"
            base_dir.mkdir()
            cand_dir.mkdir()
            (base_dir / "predictor.py").write_text(
                "from sklearn.linear_model import Ridge\n"
                "from sklearn.ensemble import HistGradientBoostingRegressor\n"
                "def fit_core(X, y):\n"
                "    m1 = Ridge()\n"
                "    m2 = HistGradientBoostingRegressor()\n"
                "    return m1, m2\n",
                encoding="utf-8",
            )
            # Candidate keeps Ridge + HistGradientBoostingRegressor untouched (only refactored formatting)
            # and genuinely adds input_exog, anchor_baseline, oof_stacking, and cross_target mechanisms!
            (cand_dir / "predictor.py").write_text(
                "from sklearn.linear_model import Ridge\n"
                "from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor\n"
                "from sklearn.multioutput import MultiOutputRegressor\n"
                "def fit_core(X, y, known_future_columns, season_steps):\n"
                "    seasonal_anchor = season_steps\n"
                "    m1 = Ridge()\n"
                "    m2 = HistGradientBoostingRegressor()\n"
                "    stack = StackingRegressor([('r', m1), ('g', m2)])\n"
                "    multi = MultiOutputRegressor(stack)\n"
                "    return multi, known_future_columns, seasonal_anchor\n",
                encoding="utf-8",
            )
            # Diff hunk touches HistGradientBoostingRegressor lines (symmetric refactor!)
            refactor_patch = (
                "-    m2 = HistGradientBoostingRegressor()\n"
                "+    m2 = HistGradientBoostingRegressor()\n"
                "+from sklearn.ensemble import StackingRegressor\n"
                "+from sklearn.multioutput import MultiOutputRegressor\n"
                "+seasonal_anchor = season_steps\n"
                "+exog = known_future_columns\n"
            )
            prof = extract_change_profile(
                changes=[{"path": "template/predictor.py", "patch": refactor_patch}],
                template_dir=cand_dir,
                base_template_dir=base_dir,
            )
            tags = set(prof["mechanism_tags"])
            dims = set(prof["dimensions"])
            # Incumbent core engine (gbdt, linear_ridge) MUST NOT be attributed in cand - base delta!
            self.assertNotIn("gbdt", tags)
            self.assertNotIn("linear_ridge", tags)
            # Previously 0-tag blind spots MUST be detected via AST!
            self.assertIn("ast_exog_features", tags)
            self.assertIn("ast_anchor_baseline", tags)
            self.assertIn("ast_oof_stacking", tags)
            self.assertIn("cross_target_coupling", tags)
            expected_code_dims = {"input_exog", "anchor_baseline", "oof_stacking", "cross_target"}
            self.assertTrue(expected_code_dims <= dims)
            # Full template_mechanisms retains incumbent core engine for downstream ancestor protection
            self.assertIn("gbdt", prof["template_mechanisms"])
            self.assertIn("linear_ridge", prof["template_mechanisms"])

            # Patch-only fallback (without template_dir) ALSO subtracts symmetric refactored core lines
            prof_patch = extract_change_profile(
                changes=[{"path": "template/predictor.py", "patch": refactor_patch}],
            )
            self.assertNotIn("gbdt", prof_patch["mechanism_tags"])
            self.assertIn("ast_oof_stacking", prof_patch["mechanism_tags"])

            # Together with linear_ridge (residual_dynamics), gbdt (nonlinear_model), and prose edit
            # (harness_workflow), ALL 7 MetaShare exploration dimensions are objectively covered!
            prof_prose = extract_change_profile(
                changes=[{"path": "instructions.md", "patch": "+keep concise\n"}],
            )
            prof_base = extract_change_profile(
                changes=(),
                template_dir=base_dir,
            )
            all_dims = dims | set(prof_prose["dimensions"]) | set(prof_base["dimensions"])
            self.assertEqual(
                all_dims,
                {
                    "residual_dynamics",
                    "nonlinear_model",
                    "input_exog",
                    "anchor_baseline",
                    "oof_stacking",
                    "cross_target",
                    "harness_workflow",
                },
            )

            # Audit #73 defect 2: passing template_dir WITHOUT base_template_dir on a 1-line scalar edit
            # MUST NOT dump untouched incumbent core mechanisms into mechanism_tags/model_families,
            # while still populating full template_mechanisms for ancestor protection.
            prof_1line = extract_change_profile(
                changes=[{
                    "path": "template/predictor.py",
                    "patch": "-    self.lr = 0.05\n+    self.lr = 0.06\n",
                }],
                template_dir=cand_dir,
                base_template_dir=None,
            )
            self.assertEqual(prof_1line["mechanism_tags"], ["template_code_edit"])
            self.assertEqual(prof_1line["model_families"], [])
            self.assertTrue(
                {"gbdt", "linear_ridge", "ast_exog_features", "ast_anchor_baseline", "ast_oof_stacking"}
                <= set(prof_1line["template_mechanisms"])
            )

    def test_summarize_screen_batch_persists_pred_rms_dist_and_unmaterialized_badge(self) -> None:
        batch = summarize_screen_batch(
            generation=2,
            scope="full",
            incumbent_digest="s0",
            incumbent_mean=0.50,
            tasks=["t1"],
            results=[
                {
                    "name": "v1",
                    "status": "ok",
                    "mean": 0.51,
                    "delta": 0.01,
                    "err_corr": 0.94,
                    "pred_rms_dist": 0.3125,
                    "template_digest": "td1",
                }
            ],
            seconds=1.5,
        )
        self.assertAlmostEqual(batch["variants"][0]["pred_rms_dist"], 0.3125, places=4)

        rec = {"scored": {"score": 0.62, "start": False, "status": "ok"}, "evaluations": [], "submissions": []}
        badge_unmat = episode_note_veracity_badge(
            rec,
            "已通过多窗口 walk-forward 验证稳定提升",
            template_score=0.60,
            transcript_text="",
            transcript_materialized=False,
        )
        self.assertIn("unmaterialized", badge_unmat)
        self.assertNotIn("未检出对应记录", badge_unmat)


class TestV26PlaybookSameRoundOpsAndLockout(unittest.TestCase):
    """Verify 0 same-round opposing Playbook ops (Run 3 G7 & Run 4 G6), significance lockout, and schema."""

    def test_run3_g7_same_round_support_and_refute_collapse_to_contested(self) -> None:
        inc_t = {"t1": 0.50, "t2": 0.50, "t3": 0.50, "t4": 0.50}
        win_t = {"t1": 0.503, "t2": 0.503, "t3": 0.503, "t4": 0.500}  # micro step (+0.00225, 3/4)
        reg_t = {"t1": 0.485, "t2": 0.485, "t3": 0.485, "t4": 0.485}  # confirmed regression (-0.015)
        view = {
            "run_id": "evo:run3-g7",
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "s0",
            "rounds": [
                {
                    "generation": 7,
                    "incumbent": "s0",
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d7a",
                            "parent": "s0",
                            "status": "not_adopted",
                            "summary": "外生特征筛选正向",
                            "changes": [{"path": "template/predictor.py", "patch": "+known_future_columns = ['a']\n"}],
                            "smoke": {"score": 0.503, "incumbent_score": 0.500},
                            "decision": _decision(inc_t, win_t, interval=[-0.001, 0.006]),
                        },
                        {
                            "name": "b",
                            "digest": "d7b",
                            "parent": "s0",
                            "status": "not_adopted",
                            "summary": "外生特征筛选退化",
                            "changes": [{"path": "template/predictor.py", "patch": "+known_future_columns = ['b']\n"}],
                            "smoke": {"score": 0.504, "incumbent_score": 0.500},
                            "decision": _decision(inc_t, reg_t, interval=[-0.020, -0.010]),
                        },
                    ],
                    "episodes": [],
                }
            ],
        }
        delta_ev = curate_round_deltas(view, 7)
        self.assertIsNotNone(delta_ev)
        assert delta_ev is not None
        # Critical compatibility lock (#17): schema and source="deterministic" stay intact!
        self.assertEqual(delta_ev["schema"], SCHEMA_PLAYBOOK)
        self.assertEqual(delta_ev["source"], "deterministic")
        # Strictly ZERO opposing ops on the same ID within one round!
        ops_by_id: dict[str, list[dict[str, Any]]] = {}
        for op in delta_ev["ops"]:
            ops_by_id.setdefault(op["id"], []).append(op)
        exog_ops = ops_by_id.get("exp-ast_exog_features", [])
        self.assertEqual(len(exog_ops), 1)
        self.assertEqual(exog_ops[0]["op"], "REFINE_CONDITION")
        self.assertEqual(exog_ops[0]["status"], "contested")
        self.assertEqual(exog_ops[0]["category"], "regime_boundary")
        self.assertEqual({r["cand"] for r in exog_ops[0]["evidence_refs"]}, {"g7a", "g7b"})

        # Apply and synthesize both agree on contested / regime_boundary
        pb = build_experience_playbook(view)
        entry = next(e for e in pb["entries"] if e["mechanism_id"] == "ast_exog_features")
        self.assertEqual(entry["status"], "contested")
        self.assertEqual(entry["category"], "regime_boundary")

    def test_run4_g6_same_round_mark_absorbed_and_refute_collapse_to_contested(self) -> None:
        inc_t = {"t1": 0.50, "t2": 0.50, "t3": 0.50, "t4": 0.50}
        adopt_t = {"t1": 0.52, "t2": 0.52, "t3": 0.52, "t4": 0.52}
        reg_t = {"t1": 0.48, "t2": 0.48, "t3": 0.48, "t4": 0.48}
        view = {
            "run_id": "evo:run4-g6",
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "d6a",
            "adoptions": [{"generation": 6, "name": "a", "digest": "d6a", "delta": 0.02}],
            "rounds": [
                {
                    "generation": 6,
                    "incumbent": "s0",
                    "incumbent_after": "d6a",
                    "adopted": "a",
                    "outcome": "adopted",
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d6a",
                            "parent": "s0",
                            "status": "adopted",
                            "summary": "OOF 堆叠采纳",
                            "changes": [{"path": "template/predictor.py", "patch": "+oof_preds = []\n"}],
                            "smoke": {"score": 0.52, "incumbent_score": 0.50},
                            "decision": _decision(
                                inc_t, adopt_t, adopted=True, reason="adopted", interval=[0.015, 0.025]
                            ),
                        },
                        {
                            "name": "b",
                            "digest": "d6b",
                            "parent": "s0",
                            "status": "not_adopted",
                            "summary": "OOF 堆叠同代退化",
                            "changes": [{"path": "template/predictor.py", "patch": "+oof_preds = [1]\n"}],
                            "smoke": {"score": 0.51, "incumbent_score": 0.50},
                            "decision": _decision(inc_t, reg_t, interval=[-0.025, -0.015]),
                        },
                    ],
                    "episodes": [],
                }
            ],
        }
        delta_ev = curate_round_deltas(view, 6)
        assert delta_ev is not None
        oof_ops = [op for op in delta_ev["ops"] if op["id"] == "exp-ast_oof_stacking"]
        self.assertEqual(len(oof_ops), 1)
        self.assertEqual(oof_ops[0]["op"], "REFINE_CONDITION")
        self.assertEqual(oof_ops[0]["status"], "contested")

        # Synthesized playbook ALSO reflects same-round post/concurrent failure -> contested!
        pb = build_experience_playbook(view)
        entry = next(e for e in pb["entries"] if e["mechanism_id"] == "ast_oof_stacking")
        self.assertEqual(entry["status"], "contested")
        self.assertEqual(entry["category"], "regime_boundary")

        # Replay via apply_playbook_deltas produces contested entry without losing evidence refs
        recs = build_attribution_records(view)
        applied, rej = apply_playbook_deltas([], [delta_ev], recs)
        self.assertEqual(rej, 0)
        e_app = next(e for e in applied if e["id"] == "exp-ast_oof_stacking")
        self.assertEqual(e_app["status"], "contested")
        self.assertGreaterEqual(e_app["harmful_count"], 1)

    def test_overfit_trap_requires_significance_or_two_trials_and_unified_dead_ends(self) -> None:
        inc_t = {"t1": 0.50, "t2": 0.50, "t3": 0.50, "t4": 0.50}
        noisy_drop = {"t1": 0.498, "t2": 0.498, "t3": 0.498, "t4": 0.498}
        # Trial 1: illusion with CI crossing zero -> MUST stay provisional (NOT permanent overfit_trap lockout!)
        view_1 = {
            "run_id": "evo:trap-ci",
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "s0",
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "s0",
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d1a",
                            "parent": "s0",
                            "status": "not_adopted",
                            "summary": "周期锚点实验1",
                            "changes": [{"path": "template/predictor.py", "patch": "+seasonal_anchor = 24\n"}],
                            "smoke": {"score": 0.530, "incumbent_score": 0.500},
                            "decision": _decision(inc_t, noisy_drop, interval=[-0.008, 0.004]),
                        }
                    ],
                    "episodes": [],
                }
            ],
        }
        pb1 = build_experience_playbook(view_1)
        e1 = next(e for e in pb1["entries"] if e["mechanism_id"] == "ast_anchor_baseline")
        self.assertNotEqual(e1["status"], "refuted")
        self.assertEqual(playbook_dead_ends(pb1), [])
        self.assertEqual(unified_dead_end_mechanisms(pb1), [])

        # Trial 2: second consistent illusion trial -> NOW permanently locked out as overfit_trap!
        view_2 = copy.deepcopy(view_1)
        view_2["rounds"].append(
            {
                "generation": 2,
                "incumbent": "s0",
                "finished": True,
                "candidates": [
                    {
                        "name": "a",
                        "digest": "d2a",
                        "parent": "s0",
                        "status": "not_adopted",
                        "summary": "周期锚点实验2",
                        "changes": [{"path": "template/predictor.py", "patch": "+seasonal_anchor = 12\n"}],
                        "smoke": {"score": 0.532, "incumbent_score": 0.500},
                        "decision": _decision(inc_t, noisy_drop, interval=[-0.007, 0.003]),
                    }
                ],
                "episodes": [],
            }
        )
        pb2 = build_experience_playbook(view_2)
        e2 = next(e for e in pb2["entries"] if e["mechanism_id"] == "ast_anchor_baseline")
        self.assertEqual(e2["status"], "refuted")
        self.assertEqual(e2["category"], "overfit_trap")
        self.assertIn("ast_anchor_baseline", unified_dead_end_mechanisms(pb2))

        # Statistically significant single illusion (CI strictly < 0) DOES lock out immediately
        view_sig = copy.deepcopy(view_1)
        view_sig["rounds"][0]["candidates"][0]["decision"]["interval"] = [-0.010, -0.002]
        pb_sig = build_experience_playbook(view_sig)
        e_sig = next(e for e in pb_sig["entries"] if e["mechanism_id"] == "ast_anchor_baseline")
        self.assertEqual(e_sig["status"], "refuted")
        self.assertEqual(e_sig["category"], "overfit_trap")


class TestV26ParetoCladeBasinAndDualScale(unittest.TestCase):
    """Verify 3-part clade/basin exhaustion, dual-scale purity, pred_rms_dist, and crossover filters."""

    def test_downward_propagation_and_zero_marginal_gain_child_run3_g7_g9(self) -> None:
        inc_t = {"t1": 0.500, "t2": 0.500, "t3": 0.500, "t4": 0.500}
        g7a_t = {"t1": 0.512, "t2": 0.510, "t3": 0.508, "t4": 0.491}  # +0.00525
        g8b_t = {"t1": 0.5121, "t2": 0.5101, "t3": 0.5081, "t4": 0.4911}  # +0.0001 over g7a
        g9b_t = {"t1": 0.5121, "t2": 0.5101, "t3": 0.5081, "t4": 0.4911}  # +0.0000 over g8b
        view = {
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "s0",
            "rounds": [
                {
                    "generation": 7,
                    "incumbent": "s0",
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g7a",
                            "parent": "s0",
                            "status": "not_adopted",
                            "decision": _decision(inc_t, g7a_t),
                        }
                    ],
                    "episodes": [],
                },
                {
                    "generation": 8,
                    "incumbent": "s0",
                    "finished": True,
                    "candidates": [
                        {
                            "name": "b",
                            "digest": "d_g8b",
                            "parent": "s0",
                            "base": {"label": "g7a", "digest": "d_g7a"},
                            "status": "not_adopted",
                            "decision": _decision(inc_t, g8b_t),
                        }
                    ],
                    "episodes": [],
                },
                {
                    "generation": 9,
                    "incumbent": "s0",
                    "finished": True,
                    "candidates": [
                        {
                            "name": "b",
                            "digest": "d_g9b",
                            "parent": "s0",
                            "base": {"label": "g8b", "digest": "d_g8b"},
                            "status": "not_adopted",
                            "decision": _decision(inc_t, g9b_t),
                        }
                    ],
                    "episodes": [],
                },
            ],
        }
        abs_m = extract_absolute_scores(view)
        cp = clade_progress(view, abs_by_digest=abs_m)
        # g7a has 2 descendants (g8b, g9b) with max_gain ~0.0001 < 0.001 -> stagnant & exhausted
        self.assertTrue(cp["d_g7a"]["stagnant"])
        self.assertTrue(cp["d_g7a"]["exhausted"])
        # Part 1 downward propagation: leaf g9b (children=0) MUST inherit stagnant=True, exhausted=True!
        self.assertTrue(cp["d_g8b"]["stagnant"])
        self.assertTrue(cp["d_g8b"]["exhausted"])
        self.assertTrue(cp["d_g9b"]["stagnant"])
        self.assertTrue(cp["d_g9b"]["exhausted"])
        # Part 2 zero-marginal-gain child exclusion: both g8b and g9b flagged
        self.assertTrue(cp["d_g8b"]["zero_marginal_gain_child"])
        self.assertTrue(cp["d_g9b"]["zero_marginal_gain_child"])

        pts = [
            ArchivePoint(
                label="g7a", digest="d_g7a", generation=7, parent="s0", base="s0",
                delta=0.00525, effective_delta=0.00525, win_share=0.75, abs_score=0.50525,
                horizons={}, groups={}, status="not_adopted",
                tasks={t: g7a_t[t] - inc_t[t] for t in inc_t},
            ),
            ArchivePoint(
                label="g8b", digest="d_g8b", generation=8, parent="s0", base="d_g7a",
                delta=0.00535, effective_delta=0.00535, win_share=0.75, abs_score=0.50535,
                horizons={}, groups={}, status="not_adopted",
                tasks={t: g8b_t[t] - inc_t[t] for t in inc_t},
            ),
            ArchivePoint(
                label="g9b", digest="d_g9b", generation=9, parent="s0", base="d_g8b",
                delta=0.00535, effective_delta=0.00535, win_share=0.75, abs_score=0.50535,
                horizons={}, groups={}, status="not_adopted",
                tasks={t: g9b_t[t] - inc_t[t] for t in inc_t},
            ),
        ]
        # Neither select_stepping_stone_parent nor Island 0 may pick exhausted leaf g9b!
        counts = {"d_g7a": 1, "d_g8b": 1, "d_g9b": 0}
        self.assertIsNone(select_stepping_stone_parent(pts, counts, clade_stats=cp))
        islands = build_island_table(
            pts, incumbent_digest="s0", incumbent_abs={"score": 0.500},
            children_counts=counts, clade_stats=cp,
        )
        self.assertIsNone(islands["island_0"]["leader"])

    def test_behavioral_basin_clustering_closes_base_none_lineage_laundering(self) -> None:
        # g7a, g8a (base=None manual copy!), g9a (base=None manual copy!) all share identical
        # per-task delta vectors within max |Δ_t| < 0.0015 and a regressing task t4 < -0.005!
        p7a = ArchivePoint(
            label="g7a", digest="d7a", generation=7, parent="s0", base="",
            delta=0.0052, effective_delta=0.0052, win_share=0.75, abs_score=0.5052,
            horizons={}, groups={}, status="not_adopted",
            tasks={"t1": 0.0150, "t2": 0.0100, "t3": 0.0080, "t4": -0.0122},
        )
        p8a = ArchivePoint(
            label="g8a", digest="d8a", generation=8, parent="s0", base="",  # manual copy: base=None!
            delta=0.0053, effective_delta=0.0053, win_share=0.75, abs_score=0.5053,
            horizons={}, groups={}, status="not_adopted",
            tasks={"t1": 0.0152, "t2": 0.0101, "t3": 0.0079, "t4": -0.0120},
        )
        p9a = ArchivePoint(
            label="g9a", digest="d9a", generation=9, parent="s0", base="",  # manual copy: base=None!
            delta=0.0053, effective_delta=0.0053, win_share=0.75, abs_score=0.5053,
            horizons={}, groups={}, status="not_adopted",
            tasks={"t1": 0.0151, "t2": 0.0102, "t3": 0.0080, "t4": -0.0121},
        )
        basins = _behavioral_basin_stats([p7a, p8a, p9a], {}, {})
        self.assertEqual(basins["d8a"]["size"], 3)
        self.assertTrue(basins["d8a"]["exhausted"])
        self.assertIsNone(select_stepping_stone_parent([p7a, p8a, p9a], {}, clade_stats={}))

        # A genuinely distinct non-regressing candidate outside the basin IS still selected!
        p_fresh = ArchivePoint(
            label="g9c", digest="d9c", generation=9, parent="s0", base="",
            delta=0.0040, effective_delta=0.0040, win_share=0.75, abs_score=0.5040,
            horizons={}, groups={}, status="not_adopted",
            tasks={"t1": 0.0040, "t2": 0.0050, "t3": 0.0080, "t4": -0.0010},
        )
        picked = select_stepping_stone_parent([p7a, p8a, p9a, p_fresh], {}, clade_stats={})
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertEqual(picked["label"], "g9c")

    def test_manual_copy_base_none_with_mlp_shift_exhausts_entire_plateau_run3_replay(self) -> None:
        # Audit #73 defect 3: Run 3 G7-G9 where g8a manually copied g7a (base=None) + added an MLP
        # shifting task t2 by 0.007 (> BEHAVIORAL_BASIN_MAX_TASK_DIFF=0.0015), splitting basins into
        # {g7a, g8b} and {g8a, g9b}. Manual-copy diff containment links g8a -> g7a and g9a -> g8a,
        # exhausting g7a and propagating downward across g8a, g8b, g9a, g9b.
        inc_t = {"t1": 0.260, "t2": 0.260, "t3": 0.260, "t4": 0.260}
        g7a_t = {"t1": 0.275, "t2": 0.270, "t3": 0.268, "t4": 0.253}  # mean 0.2665 (+0.0065)
        g8a_t = {"t1": 0.270, "t2": 0.277, "t3": 0.266, "t4": 0.2534}  # t2 shifted +0.007, mean 0.2666
        g8b_t = {"t1": 0.2751, "t2": 0.2701, "t3": 0.2681, "t4": 0.2531}  # mean 0.2666
        g9a_t = {"t1": 0.2701, "t2": 0.2771, "t3": 0.2661, "t4": 0.2531}  # mean 0.2666
        g9b_t = {"t1": 0.2702, "t2": 0.2770, "t3": 0.2660, "t4": 0.2532}  # mean 0.2666
        shared_g7a_lines = "\n".join(f"+feat_g7a_{i} = x_{i} * {i}" for i in range(18)) + "\n"
        g8a_extra = "\n".join(f"+mlp_layer_{i} = w_{i} + {i}" for i in range(4)) + "\n"
        view = {
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "s0",
            "rounds": [
                {
                    "generation": 7,
                    "incumbent": "s0",
                    "finished": True,
                    "candidates": [{
                        "name": "a", "digest": "d_g7a", "parent": "s0", "status": "not_adopted",
                        "changes": [{"path": "template/predictor.py", "patch": shared_g7a_lines}],
                        "decision": _decision(inc_t, g7a_t),
                    }],
                    "episodes": [],
                },
                {
                    "generation": 8,
                    "incumbent": "s0",
                    "finished": True,
                    "candidates": [
                        {
                            # Manual copy of g7a with base=None + MLP shift!
                            "name": "a", "digest": "d_g8a", "parent": "s0", "status": "not_adopted",
                            "changes": [{"path": "template/predictor.py", "patch": shared_g7a_lines + g8a_extra}],
                            "decision": _decision(inc_t, g8a_t),
                        },
                        {
                            "name": "b", "digest": "d_g8b", "parent": "s0",
                            "base": {"label": "g7a", "digest": "d_g7a"},
                            "status": "not_adopted",
                            "decision": _decision(inc_t, g8b_t),
                        },
                    ],
                    "episodes": [],
                },
                {
                    "generation": 9,
                    "incumbent": "s0",
                    "finished": True,
                    "candidates": [
                        {
                            # Manual copy of g8a with base=None!
                            "name": "a", "digest": "d_g9a", "parent": "s0", "status": "not_adopted",
                            "changes": [{
                                "path": "template/predictor.py",
                                "patch": shared_g7a_lines + g8a_extra + "+clip_lo = 0.0\n",
                            }],
                            "decision": _decision(inc_t, g9a_t),
                        },
                        {
                            "name": "b", "digest": "d_g9b", "parent": "s0",
                            "base": {"label": "g8a", "digest": "d_g8a"},
                            "status": "not_adopted",
                            "decision": _decision(inc_t, g9b_t),
                        },
                    ],
                    "episodes": [],
                },
            ],
        }
        abs_m = extract_absolute_scores(view)
        cp = clade_progress(view, abs_by_digest=abs_m)
        self.assertGreaterEqual(cp["d_g7a"]["children"], 2)
        self.assertTrue(cp["d_g7a"]["stagnant"])
        self.assertTrue(cp["d_g7a"]["exhausted"])
        for dig in ("d_g8a", "d_g8b", "d_g9a", "d_g9b"):
            self.assertTrue(cp[dig]["stagnant"], msg=f"{dig} must inherit stagnant=True")
            self.assertTrue(cp[dig]["exhausted"], msg=f"{dig} must inherit exhausted=True")

        pts = [
            ArchivePoint(
                label=lbl, digest=dig, generation=gen, parent="s0", base=base_d,
                delta=sum(tmap[t] - inc_t[t] for t in inc_t) / 4.0,
                effective_delta=sum(tmap[t] - inc_t[t] for t in inc_t) / 4.0,
                win_share=0.75, abs_score=sum(tmap.values()) / 4.0,
                horizons={}, groups={}, status="not_adopted",
                tasks={t: tmap[t] - inc_t[t] for t in inc_t},
            )
            for lbl, dig, gen, base_d, tmap in (
                ("g7a", "d_g7a", 7, "", g7a_t),
                ("g8a", "d_g8a", 8, "", g8a_t),
                ("g8b", "d_g8b", 8, "d_g7a", g8b_t),
                ("g9a", "d_g9a", 9, "", g9a_t),
                ("g9b", "d_g9b", 9, "d_g8a", g9b_t),
            )
        ]
        self.assertIsNone(select_stepping_stone_parent(pts, {"d_g7a": 1, "d_g8a": 1}, clade_stats=cp))

    def test_completed_rounds_parity_when_gen0_omits_finished(self) -> None:
        # Audit #73 defect 4: Gen 0 omitting 'finished' while Gen 1 has finished=True MUST NOT drop Gen 0!
        view_mixed_flag = {"rounds": [{"generation": 0}, {"generation": 1, "finished": True}]}
        p_gens = [r["generation"] for r in pareto_completed_rounds(view_mixed_flag)]
        e_gens = [r["generation"] for r in evidence_completed_rounds(view_mixed_flag)]
        self.assertEqual(p_gens, [0, 1])
        self.assertEqual(p_gens, e_gens)

    def test_dual_scale_purity_pred_rms_dist_and_crossover_filtering(self) -> None:
        # Mixed run: Gen 1 ran agent_episode (0.85), Gen 2 ran template_direct fast-track (0.72).
        # Top-level scores MUST default to incumbent's latest scale with ZERO cross-scale averaging!
        view = {
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "d1",
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "s0",
                    "incumbent_after": "d1",
                    "adopted": "a",
                    "outcome": "adopted",
                    "finished": True,
                    "episodes": [
                        {
                            "episode": "ep1_s0", "harness": "s0", "task": "t1",
                            "status": "finished", "score": 0.80, "fast_track": False,
                        },
                        {
                            "episode": "ep1_d1", "harness": "d1", "task": "t1",
                            "status": "finished", "score": 0.85, "fast_track": False,
                        },
                    ],
                    "candidates": [
                        {
                            "name": "a", "digest": "d1", "parent": "s0", "status": "adopted",
                            "decision": _decision({"t1": 0.80}, {"t1": 0.85}, adopted=True, reason="adopted"),
                        }
                    ],
                },
                {
                    "generation": 2,
                    "incumbent": "d1",
                    "finished": True,
                    "fast_track": True,
                    "episodes": [
                        {
                            "episode": "ft2_d1", "harness": "d1", "task": "t1",
                            "status": "finished", "score": 0.72, "fast_track": True,
                        },
                        {
                            "episode": "ft2_d2", "harness": "d2", "task": "t1",
                            "status": "finished", "score": 0.74, "fast_track": True,
                        },
                    ],
                    "candidates": [
                        {
                            "name": "a", "digest": "d2", "parent": "d1", "status": "not_adopted",
                            "smoke": {"pred_rms_dist": 0.275},
                            "decision": _decision({"t1": 0.72}, {"t1": 0.74}),
                        }
                    ],
                },
            ],
        }
        abs_default = extract_absolute_scores(view)
        # Incumbent d1's latest scale is template_direct (Gen 2) -> score == 0.72, NOT mean(0.85, 0.72)!
        self.assertEqual(abs_default["d1"]["eval_scale"], EVAL_SCALE_TEMPLATE)
        self.assertAlmostEqual(abs_default["d1"]["score"], 0.72, places=6)
        self.assertAlmostEqual(abs_default["d1"]["by_scale"][EVAL_SCALE_TEMPLATE]["score"], 0.72, places=6)
        self.assertAlmostEqual(abs_default["d1"]["by_scale"][EVAL_SCALE_EPISODE]["score"], 0.85, places=6)

        abs_ep = extract_absolute_scores(view, scale=EVAL_SCALE_EPISODE)
        self.assertAlmostEqual(abs_ep["d1"]["score"], 0.85, places=6)
        self.assertIsNone(abs_ep["d2"]["score"])  # d2 only has template_direct, NOT agent_episode!

        # extract_points wires pred_rms_dist from smoke fallback and guards scale mismatch
        by_lbl = {
            "g2a": {
                "generation": 2, "parent": "d1", "status": "not_adopted",
                "smoke": {"pred_rms_dist": 0.275},
                "decision": _decision({"t1": 0.72}, {"t1": 0.74}),
            }
        }
        pts_tpl = extract_points(
            by_lbl, {"g2a": "d2"}, parent="d1", cross_generation=True,
            incumbent_abs=abs_default["d1"], abs_by_digest=abs_default,
        )
        self.assertEqual(len(pts_tpl), 1)
        self.assertAlmostEqual(pts_tpl[0].pred_rms_dist or 0.0, 0.275, places=4)

        pts_ep = extract_points(
            by_lbl, {"g2a": "d2"}, parent="d1", cross_generation=True,
            incumbent_abs=abs_ep["d1"], abs_by_digest=abs_ep,
        )
        # Scale mismatch between d2 (template_direct) and abs_ep (agent_episode): no cross-scale leakage
        self.assertEqual(pts_ep, [])

        # render_pareto_section excludes incumbent, ancestor_digests, and tried_pairs from crossover pairs
        by_lbl_cx = {
            "g1a": {
                "generation": 1, "parent": "s0", "status": "adopted",
                "decision": {
                    "adopted": True, "delta": 0.02, "tasks": [{"task": "t1", "delta": 0.02}],
                    "horizons": {1: 0.03, 6: -0.01}, "groups": {},
                },
            },
            "g2a": {
                "generation": 2, "parent": "d1", "status": "not_adopted",
                "decision": {
                    "adopted": False, "delta": 0.005, "tasks": [{"task": "t1", "delta": 0.005}],
                    "horizons": {1: 0.025, 6: -0.005}, "groups": {},
                },
            },
            "g2b": {
                "generation": 2, "parent": "d1", "status": "not_adopted",
                "decision": {
                    "adopted": False, "delta": 0.004, "tasks": [{"task": "t1", "delta": 0.004}],
                    "horizons": {1: -0.005, 6: 0.025}, "groups": {},
                },
            },
        }
        md = render_pareto_section(
            by_lbl_cx, {"g1a": "d1", "g2a": "d2a", "g2b": "d2b"},
            parent="d1",
            ancestor_digests={"s0"},
            tried_pairs={("d2a", "d2b")},
        )
        # Because (d2a, d2b) is already in tried_pairs and d1 is incumbent, no duplicate crossover pair is proposed
        self.assertNotIn("`g2a` × `g2b`", md)

        # operator_schedule_section integrates playbook_dead_ends cleanly
        sched = operator_schedule_section(
            ["a", "b"],
            generation=4,
            playbook_dead_ends=["ast_anchor_baseline"],
        )
        self.assertIn("ast_anchor_baseline", sched)


class TestV26EnsembleScaleJensenAndHistory(unittest.TestCase):
    """Verify dual-scale purity, zero Jensen inflation (R >= 2), and superseded-incumbent historical_err_corr."""

    def test_dual_scale_purity_zero_jensen_inflation_and_superseded_incumbent_err_corr(self) -> None:
        task = synthetic_task(id="v26_ens_t1")
        bench = synthetic_bench(task, frame=synthetic_frame(seed=101))
        stage = bench.stage(SCORED_STAGE)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Create R=3 stochastic agent episodes for incumbent and 2 versions with IDENTICAL expected
            # quality (0.40) and independent orthogonal noise of equal magnitude (orth_mix=0.50).
            # Comparing matched 2-episode cross blends vs matched 2-episode within-version/incumbent means
            # MUST yield blend_gain ~= 0 and excess_over_incumbent ~= 0 (ZERO Jensen inflation!).
            ep_items: list[dict[str, Any]] = []
            specs = (("h_inc", "incumbent", None), ("h_a", "candidate", "a"), ("h_b", "candidate", "b"))
            for v_idx, (h_dig, role, cname) in enumerate(specs):
                for rep in range(3):
                    ev = _eval_with_noise(stage, 0.40, seed=1000 + v_idx * 100 + rep, orth_mix=0.50)
                    npz = root / f"{h_dig}_r{rep}.npz"
                    save_predictions(npz, bench, ev)
                    ep_items.append({
                        "episode": f"ep:{h_dig}:{rep}",
                        "task": task.id,
                        "harness": h_dig,
                        "role": role,
                        "candidate": cname,
                        "replicate": rep,
                        "status": "finished",
                        "score": float(ev.score()),
                        "predictions": str(npz),
                        "fast_track": False,
                    })

            # Also add template_direct fast-track evaluations at a deliberately DIFFERENT scale (0.15)!
            ev_inc_ft = _eval_with_noise(stage, 0.15, seed=0, orth_mix=0.0)
            ev_a_ft = _eval_with_noise(stage, 0.16, seed=11, orth_mix=0.25)
            p_inc_ft = root / "inc_ft.npz"
            p_a_ft = root / "a_ft.npz"
            save_predictions(p_inc_ft, bench, ev_inc_ft)
            save_predictions(p_a_ft, bench, ev_a_ft)

            view_mixed = {
                "seed": {"digest": "h_inc", "name": "seed"},
                "incumbent": "h_inc",
                "rounds": [
                    {
                        "generation": 1,
                        "incumbent": "h_inc",
                        "finished": True,
                        "episodes": ep_items,
                        "candidates": [
                            {
                                "name": "a", "digest": "h_a", "parent": "h_inc", "status": "not_adopted",
                                "decision": {
                                    "adopted": False, "delta": 0.0,
                                    "tasks": [{"task": task.id, "delta": 0.0}],
                                },
                            },
                            {
                                "name": "b", "digest": "h_b", "parent": "h_inc", "status": "not_adopted",
                                "decision": {
                                    "adopted": False, "delta": 0.0,
                                    "tasks": [{"task": task.id, "delta": 0.0}],
                                },
                            },
                        ],
                    },
                    {
                        "generation": 2,
                        "incumbent": "h_inc",
                        "finished": True,
                        "fast_track": True,
                        "episodes": [
                            {
                                "episode": "fast:inc", "task": task.id, "harness": "h_inc", "role": "incumbent",
                                "candidate": None, "replicate": 0, "status": "finished",
                                "score": float(ev_inc_ft.score()), "predictions": str(p_inc_ft), "fast_track": True,
                            },
                            {
                                "episode": "fast:a", "task": task.id, "harness": "h_a", "role": "candidate",
                                "candidate": "a", "replicate": 0, "status": "finished",
                                "score": float(ev_a_ft.score()), "predictions": str(p_a_ft), "fast_track": True,
                            },
                        ],
                        "candidates": [
                            {
                                "name": "a", "digest": "h_a", "parent": "h_inc", "status": "not_adopted",
                                "fast_track": True,
                                "decision": {
                                    "adopted": False, "delta": 0.01,
                                    "tasks": [{"task": task.id, "delta": 0.01}],
                                },
                            },
                        ],
                    },
                ],
            }

            # ensemble_scores strictly partitions EVERY by eval_scale (NEVER mixing 9 agent eps + 2 fast-track!)
            ens_ep = ensemble_scores(view_mixed, lambda _t: bench, include_fast_track=True, scale=EVAL_SCALE_EPISODE)
            self.assertEqual(ens_ep[EVERY][task.id]["n"], 9)
            ens_tpl = ensemble_scores(view_mixed, lambda _t: bench, include_fast_track=True, scale=EVAL_SCALE_TEMPLATE)
            self.assertEqual(ens_tpl[EVERY][task.id]["n"], 2)

            # version_diversity: zero Jensen inflation on (h_a, h_b) agent episodes + strict by_scale partition
            div = version_diversity(view_mixed, lambda _t: bench, incumbent="h_inc")
            self.assertIn(EVAL_SCALE_EPISODE, div["by_scale"])
            self.assertIn(EVAL_SCALE_TEMPLATE, div["by_scale"])
            ep_pairs = div["by_scale"][EVAL_SCALE_EPISODE]["pairwise"]
            ab_pair = next((p for p in ep_pairs if {p["a_digest"], p["b_digest"]} == {"h_a", "h_b"}), None)
            self.assertIsNotNone(ab_pair)
            assert ab_pair is not None
            # Matched 2-replicate comparison eliminates Jensen inflation (<= 0.02 instead of +0.08!)
            self.assertLess(abs(ab_pair["blend_gain"]), 0.02)
            self.assertLess(abs(ab_pair["excess_over_incumbent"]), 0.02)
            # pred_rms_dist_vs_incumbent populated on both scales
            self.assertIn("h_a", div["by_scale"][EVAL_SCALE_EPISODE]["pred_rms_dist_vs_incumbent"])
            self.assertIn("h_a", div["by_scale"][EVAL_SCALE_TEMPLATE]["pred_rms_dist_vs_incumbent"])

            # 2) Superseded incumbent historical_err_corr preservation:
            # Gen 1 compares h_noop vs h_inc0 (identical predictions -> err_corr ~= 1.0, delta = +0.0006).
            # Gen 2 adopts h_inc1 (superseding h_inc0!). Gen 1 h_noop MUST stay VERDICT_INEFFECTIVE_NOOP!
            ev_inc0 = _eval_with_noise(stage, 0.30, seed=1, orth_mix=0.10)
            ev_noop = _eval_with_noise(stage, 0.3006, seed=1, orth_mix=0.10)  # identical error direction!
            ev_inc1 = _eval_with_noise(stage, 0.45, seed=77, orth_mix=0.60)
            p_inc0 = root / "inc0.npz"
            p_noop = root / "noop.npz"
            p_inc1 = root / "inc1.npz"
            save_predictions(p_inc0, bench, ev_inc0)
            save_predictions(p_noop, bench, ev_noop)
            save_predictions(p_inc1, bench, ev_inc1)

            view_sup = {
                "run_id": "evo:superseded-corr",
                "seed": {"digest": "h_inc0", "name": "seed"},
                "incumbent": "h_inc1",
                "adoptions": [{"generation": 2, "name": "a", "digest": "h_inc1", "delta": 0.15}],
                "rounds": [
                    {
                        "generation": 1,
                        "incumbent": "h_inc0",
                        "finished": True,
                        "fast_track": True,
                        "episodes": [
                            {
                                "episode": "f1_0", "task": task.id, "harness": "h_inc0", "role": "incumbent",
                                "status": "finished", "score": 0.30, "predictions": str(p_inc0), "fast_track": True,
                            },
                            {
                                "episode": "f1_n", "task": task.id, "harness": "h_noop", "role": "candidate",
                                "candidate": "a", "status": "finished", "score": 0.3006,
                                "predictions": str(p_noop), "fast_track": True,
                            },
                        ],
                        "candidates": [
                            {
                                "name": "a", "digest": "h_noop", "parent": "h_inc0", "status": "not_adopted",
                                "summary": "微小标量调整",
                                "changes": [{"path": "template/predictor.py", "patch": "+x = 1e-6\n"}],
                                "decision": {
                                    "adopted": False, "reason": "below_practical_delta", "delta": 0.0006,
                                    "interval": [-0.001, 0.002],
                                    "tasks": [{
                                        "task": task.id, "incumbent": 0.30, "candidate": 0.3006, "delta": 0.0006,
                                    }],
                                },
                            }
                        ],
                    },
                    {
                        "generation": 2,
                        "incumbent": "h_inc0",
                        "incumbent_after": "h_inc1",
                        "adopted": "a",
                        "outcome": "adopted",
                        "finished": True,
                        "fast_track": True,
                        "episodes": [
                            {
                                "episode": "f2_0", "task": task.id, "harness": "h_inc0", "role": "incumbent",
                                "status": "finished", "score": 0.30, "predictions": str(p_inc0), "fast_track": True,
                            },
                            {
                                "episode": "f2_1", "task": task.id, "harness": "h_inc1", "role": "candidate",
                                "candidate": "a", "status": "finished", "score": 0.45,
                                "predictions": str(p_inc1), "fast_track": True,
                            },
                        ],
                        "candidates": [
                            {
                                "name": "a", "digest": "h_inc1", "parent": "h_inc0", "status": "adopted",
                                "summary": "重大模型升级",
                                "changes": [{
                                    "path": "template/predictor.py",
                                    "patch": "+from sklearn.ensemble import ExtraTreesRegressor\n",
                                }],
                                "decision": {
                                    "adopted": True, "reason": "adopted", "delta": 0.15,
                                    "interval": [0.10, 0.20],
                                    "tasks": [{
                                        "task": task.id, "incumbent": 0.30, "candidate": 0.45, "delta": 0.15,
                                    }],
                                },
                            }
                        ],
                    },
                ],
            }
            div_sup = version_diversity(view_sup, lambda _t: bench, incumbent="h_inc1")
            pair_k = "h_inc0|h_noop"
            self.assertIn(pair_k, div_sup["historical_err_corr"])
            self.assertGreaterEqual(div_sup["historical_err_corr"][pair_k], 0.998)

            recs_sup = build_attribution_records(view_sup, diversity=div_sup)
            rec_g1a = next(r for r in recs_sup if r["label"] == "g1a")
            # Historical INEFFECTIVE_NOOP stays intact even after h_inc0 was superseded by h_inc1!
            self.assertEqual(rec_g1a["verdict"], VERDICT_INEFFECTIVE_NOOP)


class TestV26EvidenceAntiLeakageAndSinglePass(unittest.TestCase):
    """Verify transitive related_runs anti-leakage, scale-pure triage/intel, single-pass write_evidence,
    >64 unmaterialized labels, diurnal step fix, and bounded artifact sizes."""

    def test_transitive_related_runs_blocks_1hop_and_2hop_holdout_modeb_and_research_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            with Ledger(ledger_path) as ledger:
                # 1) Holdout-contaminated ancestor run -> 1-hop & 2-hop descendants on clean train=[t1]
                ledger.append("evo:bad_hold", "evolve_started", {
                    "seed": {"digest": "d_naive", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1", "t_holdout"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                })
                ledger.append("evo:bad_hold", "harness_adopted", {
                    "generation": 1, "name": "a", "digest": "d_hold1", "delta": 0.05,
                })
                ledger.append("evo:bad_hold", "round_finished", {
                    "generation": 1, "incumbent": "d_hold1", "adopted": "a", "outcome": "adopted",
                })

                ledger.append("evo:hop1_hold", "evolve_started", {
                    "seed": {"digest": "d_hold1", "name": "from_bad"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                })
                ledger.append("evo:hop1_hold", "harness_adopted", {
                    "generation": 1, "name": "a", "digest": "d_hold2", "delta": 0.02,
                })
                ledger.append("evo:hop1_hold", "round_finished", {
                    "generation": 1, "incumbent": "d_hold2", "adopted": "a", "outcome": "adopted",
                })

                ledger.append("evo:hop2_hold", "evolve_started", {
                    "seed": {"digest": "d_hold2", "name": "from_hop1"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                })

                # 2) Mode B -> Mode A 1-hop leak via candidate base.digest
                ledger.append("evo:bad_modeb", "evolve_started", {
                    "seed": {"digest": "d_naive", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": True, "method_research": "internal"},
                })
                ledger.append("evo:bad_modeb", "candidate_proposed", {
                    "generation": 1, "name": "a", "digest": "d_modeb", "parent": "d_naive",
                })

                ledger.append("evo:hop1_modeb", "evolve_started", {
                    "seed": {"digest": "d_naive", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                })
                ledger.append("evo:hop1_modeb", "round_started", {"generation": 1, "incumbent": "d_naive"})
                ledger.append("evo:hop1_modeb", "candidate_proposed", {
                    "generation": 1, "name": "a", "digest": "d_smuggled", "parent": "d_naive",
                    "base": {"label": "ext", "digest": "d_modeb"},
                })
                ledger.append("evo:hop1_modeb", "round_finished", {
                    "generation": 1, "incumbent": "d_naive", "adopted": None, "outcome": "kept",
                })

                # 3) External method_research 1-hop leak via explicit seed.from_run
                ledger.append("evo:bad_research", "evolve_started", {
                    "seed": {"digest": "d_naive", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": False, "method_research": "supplied"},
                    "method_registry_digest": "reg_secret",
                })
                ledger.append("evo:hop1_research", "evolve_started", {
                    "seed": {"digest": "d_unrelated", "name": "seed", "from_run": "evo:bad_research"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                })

                # 4) Genuinely clean 2-hop chain MUST still be allowed!
                ledger.append("evo:clean1", "evolve_started", {
                    "seed": {"digest": "d_naive", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                })
                ledger.append("evo:clean1", "harness_adopted", {
                    "generation": 1, "name": "a", "digest": "d_clean1", "delta": 0.01,
                })
                ledger.append("evo:clean1", "round_finished", {
                    "generation": 1, "incumbent": "d_clean1", "adopted": "a", "outcome": "adopted",
                })

                ledger.append("evo:clean2", "evolve_started", {
                    "seed": {"digest": "d_clean1", "name": "from_clean1"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                })

                # Current run: Mode A, internal, train=["t1"]
                ledger.append("evo:current", "evolve_started", {
                    "seed": {"digest": "d_naive", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                })
                cur_view = fold(ledger.events("evo:current"))
                rel_ids = {r["run_id"] for r in related_runs(ledger, cur_view)}

                self.assertEqual(rel_ids, {"evo:clean1", "evo:clean2"})

    def test_mixed_scale_intel_resolves_incumbent_latest_scale_run4_replay(self) -> None:
        # Audit #73 defect 1 (Run 4 replay): Gen 1 ran agent_episode (adopted d1), Gens 2..9 ran
        # template_direct fast-track (Gen 9 adopted d9). intel["eval_scale"] MUST match pareto's
        # incumbent latest scale ("template_direct"), keeping d9 in intel["inc_row"] and archive.md!
        view_r4 = {
            "run_id": "evo:run4-mixed-scale",
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "d9",
            "adoptions": [
                {"generation": 1, "name": "a", "digest": "d1", "delta": 0.05},
                {"generation": 9, "name": "a", "digest": "d9", "delta": 0.03},
            ],
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "s0",
                    "incumbent_after": "d1",
                    "adopted": "a",
                    "outcome": "adopted",
                    "finished": True,
                    "episodes": [
                        {"episode": "ep1_s0", "harness": "s0", "task": "t1", "status": "finished",
                         "score": 0.70, "fast_track": False},
                        {"episode": "ep1_d1", "harness": "d1", "task": "t1", "status": "finished",
                         "score": 0.75, "fast_track": False},
                    ],
                    "candidates": [{
                        "name": "a", "digest": "d1", "parent": "s0", "status": "adopted",
                        "decision": _decision({"t1": 0.70}, {"t1": 0.75}, adopted=True, reason="adopted"),
                    }],
                },
                {
                    "generation": 2,
                    "incumbent": "d1",
                    "finished": True,
                    "fast_track": True,
                    "episodes": [
                        {"episode": "ft2_d1", "harness": "d1", "task": "t1", "status": "finished",
                         "score": 0.65, "fast_track": True},
                        {"episode": "ft2_d2", "harness": "d2", "task": "t1", "status": "finished",
                         "score": 0.66, "fast_track": True},
                    ],
                    "candidates": [{
                        "name": "a", "digest": "d2", "parent": "d1", "status": "not_adopted", "fast_track": True,
                        "decision": _decision({"t1": 0.65}, {"t1": 0.66}),
                    }],
                },
                {
                    "generation": 9,
                    "incumbent": "d1",
                    "incumbent_after": "d9",
                    "adopted": "a",
                    "outcome": "adopted",
                    "finished": True,
                    "fast_track": True,
                    "episodes": [
                        {"episode": "ft9_d1", "harness": "d1", "task": "t1", "status": "finished",
                         "score": 0.65, "fast_track": True},
                        {"episode": "ft9_d9", "harness": "d9", "task": "t1", "status": "finished",
                         "score": 0.68, "fast_track": True},
                    ],
                    "candidates": [{
                        "name": "a", "digest": "d9", "parent": "d1", "status": "adopted", "fast_track": True,
                        "decision": _decision({"t1": 0.65}, {"t1": 0.68}, adopted=True, reason="adopted"),
                    }],
                },
            ],
        }
        pareto_abs = extract_absolute_scores(view_r4)
        intel = _collect_archive_task_cell_intel(view_r4, {})
        self.assertEqual(pareto_abs["d9"]["eval_scale"], EVAL_SCALE_TEMPLATE)
        self.assertEqual(intel["eval_scale"], EVAL_SCALE_TEMPLATE)
        self.assertIsNotNone(intel["inc_row"])
        assert intel["inc_row"] is not None
        self.assertEqual(intel["inc_row"]["digest"], "d9")
        self.assertAlmostEqual(intel["inc_row"]["tasks"]["t1"], 0.68, places=6)
        row_digs = {r["digest"] for r in intel["version_rows"]}
        self.assertIn("d2", row_digs)
        self.assertIn("d9", row_digs)
        arch_md = archive(view_r4, records={}, intel=intel)
        self.assertIn("在任 (`g9a`)", arch_md)
        self.assertIn("`g2a`", arch_md)

    def test_unfinished_rounds_excluded_and_scale_pure_intel_triage_and_diurnal_step(self) -> None:
        # Gen 1 ran agent_episode (score 0.85); Gen 2 ran template_direct fast-track (0.78 vs 0.77 = +0.01).
        # Gen 3 is unfinished (finished=False) with corrupted -0.99 score.
        view = {
            "run_id": "evo:scale-pure",
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "d1",
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "s0",
                    "incumbent_after": "d1",
                    "adopted": "a",
                    "outcome": "adopted",
                    "finished": True,
                    "episodes": [
                        {"episode": "ep1_s0", "harness": "s0", "task": "t1", "status": "finished", "score": 0.80,
                         "fast_track": False, "cells": [{"cell": "y@1", "skill": 0.80}]},
                        {"episode": "ep1_d1", "harness": "d1", "task": "t1", "status": "finished", "score": 0.85,
                         "fast_track": False, "cells": [{"cell": "y@1", "skill": 0.85}]},
                    ],
                    "candidates": [
                        {"name": "a", "digest": "d1", "parent": "s0", "status": "adopted",
                         "decision": _decision({"t1": 0.80}, {"t1": 0.85}, adopted=True, reason="adopted")}
                    ],
                },
                {
                    "generation": 2,
                    "incumbent": "d1",
                    "finished": True,
                    "fast_track": True,
                    "episodes": [
                        {"episode": "ft2_d1", "harness": "d1", "task": "t1", "status": "finished", "score": 0.77,
                         "fast_track": True, "cells": [{"cell": "y@1", "skill": 0.77}]},
                        {"episode": "ft2_d2", "harness": "d2", "task": "t1", "status": "finished", "score": 0.78,
                         "fast_track": True, "cells": [{"cell": "y@1", "skill": 0.78}]},
                    ],
                    "candidates": [
                        {"name": "a", "digest": "d2", "parent": "d1", "status": "not_adopted", "fast_track": True,
                         "decision": _decision({"t1": 0.77}, {"t1": 0.78})}
                    ],
                },
                {
                    "generation": 3,
                    "incumbent": "d1",
                    "finished": False,
                    "episodes": [
                        {"episode": "ft3_bad", "harness": "d_unfinished", "task": "t1", "status": "finished",
                         "score": -0.99, "fast_track": True},
                    ],
                    "candidates": [
                        {"name": "z", "digest": "d_unfinished", "parent": "d1", "status": "proposed",
                         "decision": _decision({"t1": 0.77}, {"t1": -0.99})}
                    ],
                },
            ],
        }
        records = {
            "ep1_s0": {
                "episode": "ep1_s0", "task_id": "t1", "harness": {"digest": "s0"},
                "scored": {"score": 0.80, "status": "ok", "cells": [{"cell": "y@1", "skill": 0.80}]},
                "evaluations": [], "submissions": [{"n": 1}], "notes": [],
            },
            "ep1_d1": {
                "episode": "ep1_d1", "task_id": "t1", "harness": {"digest": "d1"},
                "scored": {"score": 0.85, "status": "ok", "cells": [{"cell": "y@1", "skill": 0.85}]},
                "evaluations": [], "submissions": [{"n": 1}], "notes": [],
            },
        }
        intel = _collect_archive_task_cell_intel(view, records)
        # ZERO false <-0.02 regression flags on Gen 2 fast-track (0.78 vs 0.77, NOT compared to Gen 1 episode 0.85!)
        self.assertNotIn((2, "a"), intel["cand_regressions_by_key"])
        # Unfinished Gen 3 candidate MUST NOT appear anywhere!
        self.assertNotIn("d_unfinished", intel["names_by_digest"])

        ov_md = overview(view, records, ["t1"], {"s0": "seed", "d1": "g1a", "d2": "g2a"})
        self.assertNotIn("d_unfinished", ov_md)

        tri_md = triage(view, records, {"s0": "seed", "d1": "g1a", "d2": "g2a"}, intel=intel)
        # Triage MUST separate agent-episode horizon skills (+0.8500) from template-direct (+0.7700)!
        self.assertIn("分时距隐藏期瓶颈（由弱到强）", tri_md)
        self.assertIn("分时距隐藏期瓶颈（模板直评，由弱到强）", tri_md)
        self.assertIn("+0.8500", tri_md)
        self.assertIn("+0.7700", tri_md)
        # Must NOT contain cross-scale average (0.85 + 0.77) / 2 = 0.8100!
        self.assertNotIn("+0.8100", tri_md)

        # Diurnal step=="1h" fix in render_local_residual_profile:
        # Daily step="1d" with season=24 MUST NOT be labeled diurnal ("日内相位" / "Q1 夜间")!
        t_daily = synthetic_task(id="daily_s24")
        f_daily = replace(synthetic_frame(seed=12), step="1d")
        b_daily = synthetic_bench(t_daily, frame=f_daily)
        stg_d = b_daily.stage(LOCAL_STAGE)
        ev_d = _eval_with_noise(stg_d, 0.30, seed=5, orth_mix=0.2)
        daily_md = "\n".join(render_local_residual_profile({t_daily.id: ev_d}, {t_daily.id: 24}))
        self.assertIn("周期相位", daily_md)
        self.assertIn("Q1 周期第1象限", daily_md)
        self.assertNotIn("日内相位", daily_md)
        self.assertNotIn("Q1 夜间", daily_md)

        # Hourly step="1h" with season=24 IS diurnal!
        t_hourly = synthetic_task(id="hourly_s24")
        b_hourly = synthetic_bench(t_hourly, frame=synthetic_frame(seed=13))
        stg_h = b_hourly.stage(LOCAL_STAGE)
        ev_h = _eval_with_noise(stg_h, 0.30, seed=6, orth_mix=0.2)
        hourly_md = "\n".join(render_local_residual_profile({t_hourly.id: ev_h}, {t_hourly.id: 24}))
        self.assertIn("日内相位", hourly_md)
        self.assertIn("Q1 夜间", hourly_md)

    def test_single_pass_write_evidence_unmaterialized_over_64_and_bounded_caps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            out_dir = root / "evidence"
            n_eps = MAX_MATERIALIZED_EPISODES + 4  # 68 episodes -> 4 beyond cap!
            ep_entries: list[dict[str, Any]] = []
            with Ledger(ledger_path) as ledger:
                ledger.append("evo:singlepass", "evolve_started", {
                    "seed": {"digest": "s0", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                })
                for idx in range(n_eps):
                    ep_id = f"ep:sp:{idx:03d}"
                    sc = 0.50 + 0.0005 * (idx % 3)
                    ledger.append(ep_id, "episode_started", {
                        "task_id": "t1", "harness": {"digest": "s0", "name": "seed"},
                        "model": "m", "minutes": 5, "tokens": 1000,
                    })
                    # Give the oldest 4 (which stay unmaterialized) distinct notes that survive MAX_LESSONS_PER_KIND
                    if idx < 4 or idx >= n_eps - 2:
                        ledger.append(ep_id, "episode_note", {
                            "kind": "finding",
                            "text": f"回合 {idx} 已完成多窗口 walk-forward 验证并稳定提升",
                        })
                    ledger.append(ep_id, "episode_scored", {
                        "score": sc, "status": "ok", "start": False, "origins": 10,
                        "cells": [{"cell": "y@1", "skill": sc}],
                    })
                    ledger.append(ep_id, "episode_finished", {
                        "status": "finished", "seconds": 10, "tokens": 1000,
                        "trajectory": {"dir": ""},
                    })
                    ep_entries.append({
                        "episode": ep_id, "task": "t1", "harness": "s0", "role": "incumbent",
                        "status": "finished", "score": sc, "fast_track": False,
                    })
                view = {
                    "run_id": "evo:singlepass",
                    "seed": {"digest": "s0", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                    "incumbent": "s0",
                    "adoptions": [],
                    "rounds": [
                        {
                            "generation": 0, "incumbent": "s0", "finished": True,
                            "episodes": ep_entries, "candidates": [], "notes": [],
                        }
                    ],
                }
                with (
                    patch(
                        "ecogym.evolution.evidence._collect_archive_task_cell_intel",
                        wraps=_collect_archive_task_cell_intel,
                    ) as spy_intel,
                    patch(
                        "ecogym.evolution.evidence.contrast_pairs",
                        wraps=contrast_pairs,
                    ) as spy_pairs,
                ):
                    write_evidence(
                        out_dir,
                        ledger=ledger,
                        view=view,
                        tasks=["t1"],
                        names={"s0": "seed"},
                        prior=[],
                    )
                # Single-pass invariant: computed strictly ONCE per write_evidence call!
                self.assertEqual(spy_intel.call_count, 1)
                self.assertEqual(spy_pairs.call_count, 1)

            # Episodes beyond MAX_MATERIALIZED_EPISODES=64 are labeled unmaterialized in summary.md & lessons.md
            # with ZERO false multi-window unverified warnings on those unmaterialized episodes!
            lessons_md = (out_dir / "lessons.md").read_text(encoding="utf-8")
            self.assertIn("unmaterialized", lessons_md)
            unmat_summaries = [
                p.read_text(encoding="utf-8")
                for p in (out_dir / "episodes").glob("*/summary.md")
                if "unmaterialized" in p.read_text(encoding="utf-8")
            ]
            self.assertGreaterEqual(len(unmat_summaries), 4)
            unmat_ep_ids = [
                p.parent.name.replace("-", ":", 2)
                for p in (out_dir / "episodes").glob("*/summary.md")
                if "unmaterialized" in p.read_text(encoding="utf-8")
            ]
            for line in lessons_md.splitlines():
                if any(eid in line for eid in unmat_ep_ids):
                    self.assertIn("unmaterialized", line)
                    self.assertNotIn("未检出对应记录", line)

        # Bounded byte/round caps on archive.md, lessons.md, overview.md, triage.md, model_artifacts.md
        big_rounds = []
        big_records: dict[str, dict[str, Any]] = {}
        big_names: dict[str, str] = {"s0": "seed"}
        for g in range(1, MAX_ARCHIVE_ROUNDS + 10):
            dig = f"d{g:04d}"
            big_names[dig] = f"g{g}a"
            ep_id = f"ep:big:{g}"
            big_records[ep_id] = {
                "episode": ep_id, "task_id": "t1", "harness": {"digest": dig},
                "scored": {
                    "score": 0.5 + 0.001 * g, "status": "ok", "start": False,
                    "cells": [{"cell": "y@1", "skill": 0.5}],
                },
                "evaluations": [], "submissions": [{"n": 1}],
                "notes": [{"kind": "finding", "text": f"note-{g} " + ("x" * 1000)}],
                "finished": {"tokens": 5000, "seconds": 20},
            }
            big_rounds.append({
                "generation": g, "incumbent": "s0", "finished": True,
                "episodes": [{
                    "episode": ep_id, "task": "t1", "harness": dig, "role": "candidate", "status": "finished",
                }],
                "candidates": [{
                    "name": "a", "digest": dig, "parent": "s0", "status": "not_adopted",
                    "summary": "S" * 550, "proposal": "P" * 1450,
                    "decision": _decision({"t1": 0.5}, {"t1": 0.5 + 0.001 * g}),
                }],
                "notes": [{"kind": "note", "text": "N" * 1100}],
            })
        big_view = {
            "run_id": "evo:big",
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "s0",
            "rounds": big_rounds,
            "model_artifacts": [
                {
                    "generation": i, "name": f"art_{i}", "kind": "mlp", "trainer": "t",
                    "artifact_digest": f"{i:064x}", "weights_file": "w.npz", "train_tasks": ["t1"],
                    "optimization_note": "O" * 190,
                }
                for i in range(80)
            ],
        }
        arch_md = archive(big_view, records=big_records)
        self.assertLessEqual(len(arch_md.encode("utf-8")), MAX_ARCHIVE_BYTES)
        self.assertIn(f"最近 {MAX_ARCHIVE_ROUNDS} 个已完成代数", arch_md)

        less_md = lessons(big_records.values(), big_names)
        self.assertLessEqual(len(less_md.encode("utf-8")), MAX_LESSONS_BYTES)
        self.assertLessEqual(
            sum(1 for ln in less_md.splitlines() if ln.startswith("- ")),
            MAX_LESSONS_PER_KIND * 3,
        )

        ov_big = overview(big_view, big_records, ["t1"], big_names)
        self.assertLessEqual(len(ov_big.encode("utf-8")), MAX_OVERVIEW_BYTES)

        tri_big = triage(big_view, big_records, big_names)
        self.assertLessEqual(len(tri_big.encode("utf-8")), MAX_TRIAGE_BYTES)

        ma_big = model_artifacts_summary(big_view)
        self.assertLessEqual(len(ma_big.encode("utf-8")), MAX_MODEL_ARTIFACTS_BYTES)


class TestV26AtlasDeterminismAndBudget(unittest.TestCase):
    """Verify deterministic atlas.py (zero noise), multi-episode support, per-run uq budget,
    step=='1h' diurnal fix, and zero raw uncontracted uq floats."""

    def test_is_diurnal_cycle_step_normalization(self) -> None:
        self.assertTrue(is_diurnal_cycle("1h", 24))
        self.assertTrue(is_diurnal_cycle(" 1H ", 24))
        self.assertTrue(is_diurnal_cycle("30min", 48))
        self.assertFalse(is_diurnal_cycle("1d", 24))
        self.assertFalse(is_diurnal_cycle("1d", 7))
        self.assertFalse(is_diurnal_cycle("", 24))

    def test_deterministic_multi_episode_per_run_budget_and_no_raw_uq_floats(self) -> None:
        task_h = synthetic_task(id="atlas_h1", episodes=("A",))
        bench_h = synthetic_bench(task_h, frame=synthetic_frame(seed=31))
        # Multi-episode task (2 episodes A & B on same bench): MUST NOT be silently dropped!
        task_multi = synthetic_task(id="atlas_multi", episodes=("A", "B"))
        bench_multi = synthetic_bench(task_multi, frame=synthetic_frame(seed=32))

        benches = {task_h.id: bench_h, task_multi.id: bench_multi}
        tasks = [task_h, task_multi]
        local_evals = {
            tid: _eval_with_noise(b.stage(LOCAL_STAGE), 0.25, seed=40 + idx, orth_mix=0.35)
            for idx, (tid, b) in enumerate(benches.items())
        }

        # 1) 100% deterministic across repeated calls (ZERO random Laplace noise!)
        a1 = build_data_atlas(tasks, benches, local_evals=local_evals)
        a2 = build_data_atlas(tasks, benches, local_evals=local_evals)
        self.assertEqual(a1.markdown, a2.markdown)
        self.assertEqual(a1.confirmed_signals, a2.confirmed_signals)
        self.assertEqual(a1.discovery_bullets, a2.discovery_bullets)
        # Multi-episode task MUST be included in groups & profiling (not silently dropped!)
        all_grouped_tids = {tid for tids in a1.groups.values() for tid in tids}
        self.assertIn(task_multi.id, all_grouped_tids)
        # Zero raw uncontracted uq floats printed in drift tags or Section 3 markdown
        self.assertNotIn("d=+", a1.markdown)
        self.assertNotIn("d=-", a1.markdown)
        self.assertNotIn("uq 技能", a1.markdown)
        self.assertNotIn("uq MSE 占比", a1.markdown)

        # 2) Per-run cumulative uq query budget cap across generations via shared budget_state!
        budget_state = {"used": 0}
        budget_cap = 3
        first = build_data_atlas(
            tasks, benches, local_evals=local_evals,
            uq_query_budget=budget_cap, budget_state=budget_state,
        )
        self.assertLessEqual(first.uq_queries_used, budget_cap)
        self.assertEqual(first.uq_queries_budget, budget_cap)
        self.assertEqual(budget_state["used"], first.uq_queries_used)

        # Once per-run budget is exhausted, subsequent generations perform 0 new uq queries!
        exhausted_state = {"used": MAX_UQ_QUERIES_PER_RUN}
        later = build_data_atlas(
            tasks, benches, local_evals=local_evals,
            uq_query_budget=MAX_UQ_QUERIES_PER_RUN, budget_state=exhausted_state,
        )
        self.assertEqual(later.uq_queries_used, MAX_UQ_QUERIES_PER_RUN)
        self.assertEqual(later.confirmed_signals, ())


if __name__ == "__main__":
    unittest.main()
