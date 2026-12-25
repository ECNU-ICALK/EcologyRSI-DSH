"""V18 root-cause regression and replay tests for evolver, playbook, experience, acquire, and discovery."""

from __future__ import annotations

import copy
import gzip
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.agent import Session
from ecogym.episodes.judge import Limits
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.sandbox import discover_runtime
from ecogym.evaluation.harness import Bench
from ecogym.evaluation.suite import evaluate_probe_gate
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution.discovery import (
    _mode_b_training_profile,
    discover_methods,
    discovery_handoff,
    method_guidance,
    should_discover_methods,
)
from ecogym.evolution.evolver import (
    EvolverSettings,
    EvolverTools,
    _resolve_probe_gate_incumbent,
    _smoke_check_installed_packages,
    copy_tree,
    dead_ends,
    template_warnings,
)
from ecogym.evolution.experience import (
    VERDICT_CONFIRMED_REGRESSION,
    VERDICT_TRADE_OFF_SPECIALIST,
    _classify_verdict,
    build_attribution_records,
)
from ecogym.evolution.fold import fold
from ecogym.evolution.playbook import (
    build_experience_playbook,
    curate_round_deltas,
)
from ecogym.harness import Harness, seed
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _dual_future_bench(
    task_id: str = "v18.ctrl@1",
    *,
    days: int = 24,
    seed_val: int = 11,
) -> Bench:
    """Synthetic control bench with one environment and one binary known-future action column."""
    rng = np.random.default_rng(seed_val)
    n_rows = days * 24
    hours = np.arange(1_000_000, 1_000_000 + n_rows, dtype=np.int64)
    exog = np.sin(2.0 * np.pi * (hours % 24) / 24.0) + 0.1 * rng.normal(size=n_rows)
    act = (rng.random(n_rows) < 0.25).astype(np.float64)
    y = 10.0 + 0.8 * exog - 1.5 * act + 0.2 * rng.normal(size=n_rows)
    specs = {
        "y": ColumnSpec("y", "state", "u"),
        "exog_temp": ColumnSpec("exog_temp", "environment", "u"),
        "act_dil": ColumnSpec("act_dil", "action", "u"),
    }
    frame = Frame.build("v18_ctrl_ds", "1h", [("A", hours, {"y": y, "exog_temp": exog, "act_dil": act})], specs)
    task = synthetic_task(
        id=task_id,
        dataset="v18_ctrl_ds",
        targets=(Target("y", 1.0),),
        horizons=(1, 3),
        exogenous_roles=("environment", "action"),
        known_future_roles=("environment", "action"),
    )
    return synthetic_bench(task=task, frame=frame)


def _make_tools(
    root: Path,
    *,
    benches: list[Bench],
    incumbent=None,
    names: tuple[str, ...] = ("a",),
    workers: int = 4,
    stagnant_rounds: int = 0,
    dead_ends_list=(),
    archived=None,
    suite_gates: SuiteGates | None = None,
    incumbent_episode_probe_rate: float | None = None,
    model_context: ModelToolsContext | None = None,
    model_acquire_enabled: bool | None = None,
    events_log: list | None = None,
    stepping_stone_labels=(),
    stepping_stone_digests=(),
) -> EvolverTools:
    inc = incumbent if incumbent is not None else seed()
    (root / "work" / "candidates").mkdir(parents=True, exist_ok=True)
    (root / "work" / "proposals").mkdir(parents=True, exist_ok=True)
    (root / "work" / "variants").mkdir(parents=True, exist_ok=True)
    (root / "work" / "evidence").mkdir(parents=True, exist_ok=True)
    for nm in names:
        cdir = root / "work" / "candidates" / nm
        if not cdir.exists():
            copy_tree(inc.root, cdir)
    rt = discover_runtime()
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="v18test",
        smoke=benches[0],
        others=benches[1:],
        runtime=rt,
        limits=Limits(),
        forbidden=(),
        deadline=clock.now() + 3600.0,
        usage=dict,
        event=(lambda k, b: events_log.append((k, b))) if events_log is not None else (lambda *_: None),
        generation=2,
        workers=workers,
        stagnant_rounds=stagnant_rounds,
        dead_ends=dead_ends_list,
        archived=archived,
        suite_gates=suite_gates,
        incumbent_episode_probe_rate=incumbent_episode_probe_rate,
        model_context=model_context,
        model_acquire_enabled=model_acquire_enabled,
        stepping_stone_labels=stepping_stone_labels,
        stepping_stone_digests=stepping_stone_digests,
    )


def _patch_candidate_summary_and_template(cand_dir: Path, summary: str, extra_code: str) -> None:
    ht = cand_dir / "harness.toml"
    ht.write_text(
        ht.read_text(encoding="utf-8").replace('summary = "seed"', f'summary = "{summary}"'),
        encoding="utf-8",
    )
    pred = cand_dir / "template" / "predictor.py"
    pred.write_text(pred.read_text(encoding="utf-8") + "\n" + extra_code + "\n", encoding="utf-8")


class TestP0PlaybookExperienceAndDeadEndCatch22(unittest.TestCase):
    def test_playbook_parent_diff_applies_to_confirmed_regression_and_preserves_parent_core(self) -> None:
        g1a_lines = "\n".join(f"+core_step_{i} = {i}" for i in range(25))
        g2b_lines = (
            g1a_lines
            + "\n+from sklearn.ensemble import HistGradientBoostingRegressor\n+from sklearn.svm import SVR\n"
        )
        view = {
            "run_id": "evo:p0_reg_diff",
            "seed": {"digest": "d_seed"},
            "incumbent": "d_seed",
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": "d_seed",
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g1a",
                            "parent": "d_seed",
                            "status": "not_adopted",
                            "summary": "direct multi-horizon mechanistic dilution",
                            "proposal": (
                                "---\nmechanism_tags: [direct_multi_horizon, mechanistic_dilution, "
                                "oof_shrinkage, structural_zero_inoculation]\n---\n# g1a\n"
                            ),
                            "changes": [{"path": "template/predictor.py", "patch": g1a_lines}],
                            "decision": {
                                "adopted": False,
                                "delta": 0.0286,
                                "reason": "interval_crosses_zero",
                                "interval": [-0.0029, 0.0601],
                                "tasks": [
                                    {"task": "b1", "delta": 0.02},
                                    {"task": "b1_ood", "delta": 0.04},
                                    {"task": "b2", "delta": 0.03},
                                    {"task": "b2_ood", "delta": 0.025},
                                ],
                            },
                        }
                    ],
                },
                {
                    "generation": 2,
                    "finished": True,
                    "incumbent": "d_seed",
                    "candidates": [
                        {
                            "name": "b",
                            "digest": "d_g2b",
                            "parent": "d_seed",
                            "base": {"digest": "d_g1a", "label": "g1a"},
                            "status": "not_adopted",
                            "summary": "add gbdt and kernel svm on top of g1a",
                            "proposal": (
                                "---\nbase: g1a\nmechanism_tags: [direct_multi_horizon, mechanistic_dilution, "
                                "oof_shrinkage, structural_zero_inoculation, gbdt, kernel_svm]\n---\n# g2b\n"
                            ),
                            "changes": [{"path": "template/predictor.py", "patch": g2b_lines}],
                            "decision": {
                                "adopted": False,
                                "delta": -0.015,
                                "reason": "credible_regression",
                                "interval": [-0.035, -0.001],
                                "tasks": [
                                    {"task": "b1", "delta": -0.02, "reason": "credible_regression"},
                                    {"task": "b1_ood", "delta": -0.03},
                                    {"task": "b2", "delta": -0.005},
                                    {"task": "b2_ood", "delta": -0.005},
                                ],
                            },
                        }
                    ],
                },
            ],
        }
        recs = build_attribution_records(view)
        by_lbl = {r["label"]: r for r in recs}
        self.assertEqual(by_lbl["g2b"]["verdict"], VERDICT_CONFIRMED_REGRESSION)

        delta_ev = curate_round_deltas(view, 2)
        self.assertIsNotNone(delta_ev)
        refuted = {
            m
            for op in (delta_ev or {}).get("ops", ())
            if op.get("op") == "REFUTE"
            for m in op.get("mechanism_tags", ())
        }
        # Only newly introduced child mechanisms are refuted; all 4 g1a core tags stay protected!
        self.assertIn("gbdt", refuted)
        self.assertIn("kernel_svm", refuted)
        for core in ("direct_multi_horizon", "mechanistic_dilution", "oof_shrinkage", "structural_zero_inoculation"):
            self.assertNotIn(core, refuted)

        pb = build_experience_playbook(view)
        by_m = {e["mechanism_id"]: e for e in pb["entries"]}
        for core in ("direct_multi_horizon", "mechanistic_dilution", "oof_shrinkage", "structural_zero_inoculation"):
            self.assertEqual(by_m[core]["harmful_count"], 0, msg=core)
            self.assertEqual(by_m[core]["helpful_count"], 1, msg=core)
            self.assertEqual(by_m[core]["category"], "confirmed_mechanism", msg=core)
        self.assertEqual(by_m["gbdt"]["harmful_count"], 1)
        self.assertEqual(by_m["kernel_svm"]["harmful_count"], 1)

    def test_auto_infer_base_when_copied_without_reset_candidate(self) -> None:
        g1a_lines = "\n".join(f"+shared_backbone_line_{i} = {i}" for i in range(30))
        g2a_lines = g1a_lines + "\n+adaptive_view_weight = 0.5\n+solo_pooled_blend = True\n"
        view = {
            "run_id": "evo:p0_infer_base",
            "seed": {"digest": "d_seed"},
            "incumbent": "d_seed",
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": "d_seed",
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g1a",
                            "parent": "d_seed",
                            "status": "not_adopted",
                            "summary": "g1a core backbone",
                            "proposal": (
                                "---\nmechanism_tags: [direct_multi_horizon, mechanistic_dilution]\n---\n# g1a\n"
                            ),
                            "changes": [{"path": "template/predictor.py", "patch": g1a_lines}],
                            "decision": {
                                "adopted": False,
                                "delta": 0.025,
                                "reason": "interval_crosses_zero",
                                "tasks": [{"task": "b1", "delta": 0.02}, {"task": "b2", "delta": 0.03}],
                            },
                        }
                    ],
                },
                {
                    "generation": 2,
                    "finished": True,
                    "incumbent": "d_seed",
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g2a",
                            "parent": "d_seed",
                            # No explicit "base" field (agent copied g1a without calling reset_candidate)
                            "status": "not_adopted",
                            "summary": "copied g1a plus adaptive view weighting",
                            "proposal": (
                                "---\nmechanism_tags: [direct_multi_horizon, mechanistic_dilution, "
                                "adaptive_view_weighting]\n---\n# g2a\n"
                            ),
                            "changes": [{"path": "template/predictor.py", "patch": g2a_lines}],
                            "decision": {
                                "adopted": False,
                                "delta": -0.012,
                                "reason": "credible_regression",
                                "interval": [-0.03, -0.002],
                                "tasks": [{"task": "b1", "delta": -0.02}, {"task": "b2", "delta": -0.004}],
                            },
                        }
                    ],
                },
            ],
        }
        recs = build_attribution_records(view)
        by_lbl = {r["label"]: r for r in recs}
        self.assertEqual(by_lbl["g2a"]["base_label"], "g1a")
        self.assertEqual(by_lbl["g2a"]["base_digest"], "d_g1a")
        self.assertTrue(by_lbl["g2a"].get("base_inferred"))

        pb = build_experience_playbook(view)
        by_m = {e["mechanism_id"]: e for e in pb["entries"]}
        self.assertEqual(by_m["direct_multi_horizon"]["harmful_count"], 0)
        self.assertEqual(by_m["mechanistic_dilution"]["harmful_count"], 0)
        self.assertEqual(by_m["adaptive_view_weighting"]["harmful_count"], 1)

    def test_credible_veto_with_positive_group_gains_and_ci_crossing_zero_is_tradeoff_specialist(self) -> None:
        # Run #2 g1a pattern: delta=-0.0015, CI crosses zero, win_share=0.5, positive groups >= +0.01
        v_r2, _ = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=-0.001465,
            win_share=0.5,
            task_deltas=[0.0257, 0.0506, -0.0756, -0.0304, -0.0047, -0.0050, 0.0089, 0.0187],
            credible_veto=True,
            horizons={"1h:1": -0.009, "1d:1": 0.0082},
            groups={"gh_cuc": -0.025, "gh_tom": 0.0101, "mc_b1": -0.0048, "mc_b2": 0.0138},
            local_uq_delta=0.16,
            err_corr=0.72,
            local_baseline_mismatch=True,
            local_cand_mean=0.16,
            hidden_cand_mean=0.2655,
            ci_crosses_zero=True,
        )
        self.assertEqual(v_r2, VERDICT_TRADE_OFF_SPECIALIST)

        # Run #3 g2b pattern: delta=+0.0049 (< 0.005), win_share=0.5, positive group +0.0115 >= +0.01
        v_r3, _ = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=0.004946,
            win_share=0.5,
            task_deltas=[-0.001, -0.048, 0.064, 0.005],
            credible_veto=True,
            horizons={1: -0.0603, 2: 0.0249, 3: 0.0503},
            groups={"b1": -0.0016, "b2": 0.0115},
            local_uq_delta=0.20,
            err_corr=0.65,
            local_baseline_mismatch=True,
            local_cand_mean=0.20,
            hidden_cand_mean=0.227,
            ci_crosses_zero=True,
        )
        self.assertEqual(v_r3, VERDICT_TRADE_OFF_SPECIALIST)

        # Sub-practical magnitude (|hidden_delta| < 0.005) stays TRADE_OFF_SPECIALIST even if CI doesn't cross 0;
        # genuine regression (|hidden_delta| >= 0.005 with negative CI or credible veto) is CONFIRMED_REGRESSION
        v_small_neg_ci, _ = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=-0.0015,
            win_share=0.5,
            task_deltas=[0.015, -0.018],
            credible_veto=True,
            horizons={},
            groups={"g1": 0.015, "g2": -0.018},
            local_uq_delta=None,
            err_corr=None,
            ci_crosses_zero=False,
        )
        self.assertEqual(v_small_neg_ci, VERDICT_TRADE_OFF_SPECIALIST)

        v_neg_ci, _ = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=-0.006,
            win_share=0.5,
            task_deltas=[0.015, -0.027],
            credible_veto=True,
            horizons={},
            groups={"g1": 0.015, "g2": -0.027},
            local_uq_delta=None,
            err_corr=None,
            ci_crosses_zero=False,
        )
        self.assertEqual(v_neg_ci, VERDICT_CONFIRMED_REGRESSION)

        v_deep, _ = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=-0.006,
            win_share=0.5,
            task_deltas=[0.015, -0.027],
            credible_veto=True,
            horizons={},
            groups={"g1": 0.015, "g2": -0.027},
            local_uq_delta=None,
            err_corr=None,
            ci_crosses_zero=True,
        )
        self.assertEqual(v_deep, VERDICT_CONFIRMED_REGRESSION)

    def test_dead_end_cold_start_stepping_stone_and_workflow_catch22_resolved(self) -> None:
        # 1) dead_ends() excludes active frontier/stepping-stone ancestors and cold-start strong noise baselines
        cold_patch = "\n".join(f"+line_{i} = {i}" for i in range(20))
        view = {
            "run_id": "evo:r2_catch22",
            "frontier": [{"digest": "d_frontier"}],
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g1a_cold",
                            "status": "not_adopted",
                            "summary": "strong cold-start template",
                            "changes": [{"path": "template/predictor.py", "patch": cold_patch}],
                            "smoke": {
                                "tasks": {
                                    "t1": {"score": 0.18, "incumbent_score": 0.0},
                                    "t2": {"score": 0.22, "incumbent_score": 0.0},
                                }
                            },
                            "decision": {
                                "adopted": False,
                                "delta": -0.0015,
                                "reason": "below_practical_delta",
                                "interval": [-0.03, 0.02],
                                "probe_pass_rate": 0.86,
                                "required_probe_pass_rate": 0.78,
                            },
                        },
                        {
                            "name": "b",
                            "digest": "d_frontier",
                            "status": "not_adopted",
                            "summary": "active frontier ancestor",
                            "changes": [{"path": "template/predictor.py", "patch": "+frontier_line = 1\n"}],
                            "decision": {"adopted": False, "delta": -0.01, "reason": "task_veto"},
                        },
                        {
                            "name": "c",
                            "digest": "d_true_dead",
                            "status": "not_adopted",
                            "summary": "genuine dead end",
                            "changes": [{"path": "template/predictor.py", "patch": "+bad_line = 1\n"}],
                            "smoke": {"tasks": {"t1": {"score": 0.01, "incumbent_score": 0.20}}},
                            "decision": {"adopted": False, "delta": -0.02, "reason": "credible_regression"},
                        },
                    ],
                }
            ],
        }
        items = dead_ends([view], 0.005, current="evo:r2_catch22")
        self.assertEqual([d["label"] for d in items], ["g1c"])
        self.assertEqual(items[0]["digest"], "d_true_dead")

        # Explicit exclude_digests also excludes stepping stones
        self.assertEqual(dead_ends([view], 0.005, current="evo:r2_catch22", exclude_digests={"d_true_dead"}), [])

        # 2) dead_end_problems(): stepping-stone exemption, non-template workflow exemption, cold-start incremental diff
        bench = synthetic_bench(frame=synthetic_frame(days=20, seed=7))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared_tpl = {f"template/predictor.py:tpl_line_{i}" for i in range(60)}
            dead_item = {
                "label": "g1a",
                "digest": "d_g1a_dead",
                "same_run": True,
                "delta": -0.008,
                "reason": "below_practical_delta",
                "lines": set(shared_tpl),
                "summary": "shared scaffold",
                "mechanisms": [],
                "families": ["linear_ridge"],
            }
            tools = _make_tools(
                root,
                benches=[bench],
                stagnant_rounds=1,
                dead_ends_list=[dead_item],
            )
            naive_ref = {bench.task.id: {"status": "ok", "score": 0.0, "coverage": 1.0}}
            with patch.object(tools, "incumbent_smoke", return_value=naive_ref):
                # (a) V31 Pillar 2: raw line-overlap dead_end_problems demoted to dead_end_warnings
                #     (functional clones are hard-blocked by _rejected_prediction_twin_problem instead!)
                self.assertEqual(tools.dead_end_problems("a", mine=set(shared_tpl)), [])
                self.assertTrue(tools.dead_end_warnings("a", mine=set(shared_tpl), template_changed=True))
                # (b) New non-template workflow edits on top of shared template scaffold (Run #2 r1c) -> NOT blocked!
                mine_wf = set(shared_tpl) | {
                    "instructions.md:tighten overfit guardrail",
                    "skills/modeling.md:prune stale guidance",
                }
                self.assertEqual(tools.dead_end_problems("a", mine=mine_wf, template_changed=True), [])
                warns_wf = tools.dead_end_warnings("a", mine=mine_wf, is_scalar_only=False, template_changed=True)
                self.assertTrue(any("非模板工作流" in w for w in warns_wf), warns_wf)
                # (c) Cold-start naive incumbent + substantive net-new template diff (>=15 lines) -> NOT blocked!
                mine_inc = set(shared_tpl) | {f"template/predictor.py:new_shrinkage_{i}" for i in range(20)}
                self.assertEqual(tools.dead_end_problems("a", mine=mine_inc, template_changed=True), [])
                # (d) Active stepping-stone ancestor -> NOT blocked even on verbatim template overlap!
                tools_stone = _make_tools(
                    root / "s",
                    benches=[bench],
                    stagnant_rounds=1,
                    dead_ends_list=[dead_item],
                    stepping_stone_labels={"g1a"},
                    stepping_stone_digests={"d_g1a_dead"},
                )
                self.assertEqual(tools_stone.dead_end_problems("a", mine=set(shared_tpl)), [])

            # 3) _edit_sets() auto-infers implicit base when copying archived stepping stone without reset_candidate
            arch_root = root / "arch_g1a"
            copy_tree(seed().root, arch_root)
            extra_arch = "\n".join(f"arch_feat_{i} = {i}" for i in range(30))
            _patch_candidate_summary_and_template(arch_root, "arch g1a", extra_arch)
            arch_h = Harness.load(arch_root)
            tools_inf = _make_tools(
                root / "inf",
                benches=[bench],
                archived={"g1a": arch_h},
                stepping_stone_labels={"g1a"},
                stepping_stone_digests={arch_h.digest},
            )
            cand_dir = tools_inf.work / "candidates" / "a"
            copy_tree(arch_h.root, cand_dir)
            (cand_dir / "template" / "predictor.py").write_text(
                (cand_dir / "template" / "predictor.py").read_text(encoding="utf-8") + "\nnew_only_line = 99\n",
                encoding="utf-8",
            )
            against_inc, against_base = tools_inf._edit_sets("a", cand_dir)
            self.assertGreaterEqual(len(against_inc), 30)
            self.assertIn("template/predictor.py:new_only_line = 99", against_base)
            self.assertNotIn("template/predictor.py:arch_feat_0 = 0", against_base)


class TestP1CheckCandidateAndScreeningHardening(unittest.TestCase):
    def test_probe_gate_incumbent_no_longer_clamps_episode_rate(self) -> None:
        # V31 Pillar 1: naive seed escape returns (None, None) (protocol floor 0.70 only, zero episode ratchet);
        # non-naive incumbents retain full matched-scale non-regression!
        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
        )
        ref_naive = {"t1": {"probe_status": "failed", "probe_pass_rate": 0.0, "probe_passed": False}}
        ref_reports = {"t1": {"status": "ok", "score": 0.0, "coverage": 1.0}}
        eff_p_nft, eff_r_nft = _resolve_probe_gate_incumbent(
            ref_naive, gates, 0.8772, ref_reports=ref_reports, fast_track=False
        )
        self.assertIsNone(eff_p_nft)
        self.assertIsNone(eff_r_nft)

        eff_p, eff_r = _resolve_probe_gate_incumbent(
            ref_naive, gates, 0.8772, ref_reports=ref_reports, fast_track=True
        )
        self.assertIsNone(eff_p)
        self.assertIsNone(eff_r)

        # On naive seed escape, 0.8415 >= 0.70 PASSES outer gate; against a non-naive 0.8772 incumbent, 0.8415 FAILS!
        verdict_naive = evaluate_probe_gate(
            {"t1": {"probe_status": "ok", "probe_pass_rate": 0.8415, "probe_passed": False}},
            gates,
            incumbent_probes={"t1": {"probe_status": "ok", "probe_pass_rate": 0.8772}},
            incumbent_is_naive_template=True,
        )
        self.assertTrue(verdict_naive.passed)
        self.assertAlmostEqual(verdict_naive.required_pass_rate or 0.0, 0.70, places=4)

        verdict_non_naive = evaluate_probe_gate(
            {"t1": {"probe_status": "ok", "probe_pass_rate": 0.8415, "probe_passed": False}},
            gates,
            incumbent_probes={"t1": {"probe_status": "ok", "probe_pass_rate": 0.8772}},
            incumbent_is_naive_template=False,
        )
        self.assertFalse(verdict_non_naive.passed)
        self.assertAlmostEqual(verdict_non_naive.required_pass_rate or 0.0, 0.8572, places=4)

        verdict_ok = evaluate_probe_gate(
            {"t1": {"probe_status": "ok", "probe_pass_rate": 0.8650, "probe_passed": True}},
            gates,
            incumbent_probes={"t1": {"probe_status": "ok", "probe_pass_rate": 0.8772}},
            incumbent_is_naive_template=False,
        )
        self.assertTrue(verdict_ok.passed)

    def test_check_candidate_local_collapse_gate_and_suite_score(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="gh.cuc@1", dataset="gh"), frame=synthetic_frame(days=20, seed=1))
        b2 = synthetic_bench(task=synthetic_task(id="gh.tom@1", dataset="gh"), frame=synthetic_frame(days=20, seed=2))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b1, b2])
            _patch_candidate_summary_and_template(tools.work / "candidates" / "a", "r2a test", "x_r2a = 1")

            def _rep(score: float, cells: list[dict] | None = None) -> dict:
                return {
                    "status": "ok",
                    "score": score,
                    "coverage": 1.0,
                    "fit_seconds": 0.2,
                    "seconds": 0.5,
                    "errors": [],
                    "stderr": "",
                    "cells": cells if cells is not None else [{"cell": "y@1", "skill": score}],
                    "forecast_digest": f"fd_{score:.4f}",
                }

            inc_rep = {b1.task.id: _rep(0.0), b2.task.id: _rep(0.0)}

            # 1) Run #1 r2a cell collapse: gh.tom score=-0.1296, co2@24=-0.7299 (< -0.50) -> BLOCKED!
            r2a_rep = {
                b1.task.id: _rep(0.15),
                b2.task.id: _rep(-0.1296, [{"cell": "air@1", "skill": 0.05}, {"cell": "co2@24", "skill": -0.7299}]),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=r2a_rep),
            ):
                res_cell = tools.check_candidate("a")
            self.assertFalse(res_cell["ok"])
            self.assertTrue(
                any("局部塌陷" in p and "co2@24=-0.7299" in p for p in res_cell["problems"]),
                res_cell["problems"],
            )
            self.assertAlmostEqual(res_cell["smoke"]["score"], 0.15, places=4)
            self.assertAlmostEqual(res_cell["smoke"]["suite_score"], round((0.15 - 0.1296) / 2, 6), places=5)
            self.assertAlmostEqual(res_cell["smoke"]["incumbent_suite_score"], 0.0, places=5)

            # 2) Severe per-task collapse (< min(-0.05, inc - 0.15)) -> BLOCKED!
            inc_strong = {b1.task.id: _rep(0.20), b2.task.id: _rep(0.20)}
            task_drop_rep = {b1.task.id: _rep(0.22), b2.task.id: _rep(-0.08)}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_strong),
                patch.object(tools, "_judge_template", return_value=task_drop_rep),
            ):
                res_task = tools.check_candidate("a")
            self.assertFalse(res_task["ok"])
            self.assertTrue(
                any("局部塌陷" in p and b2.task.id in p for p in res_task["problems"]),
                res_task["problems"],
            )

            # 3) Mild dip (-0.0410 vs 0.0 seed, like Run #2 g1a Digilog) -> PASSES!
            mild_rep = {b1.task.id: _rep(0.18), b2.task.id: _rep(-0.041)}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=mild_rep),
            ):
                res_ok = tools.check_candidate("a")
            self.assertTrue(res_ok["ok"], res_ok.get("problems"))
            self.assertAlmostEqual(res_ok["smoke"]["suite_score"], round((0.18 - 0.041) / 2, 6), places=5)

    def test_check_candidate_blocks_confirmed_severe_quadratic_scaling_and_dedups_warnings(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="mc.b1@2", dataset="mc"), frame=synthetic_frame(days=20, seed=1))
        b2 = synthetic_bench(task=synthetic_task(id="mc.b2@2", dataset="mc"), frame=synthetic_frame(days=20, seed=2))
        b3 = synthetic_bench(task=synthetic_task(id="mc.b3@2", dataset="mc"), frame=synthetic_frame(days=20, seed=3))

        def _rep(score: float, qp: dict | None = None) -> dict:
            out = {
                "status": "ok",
                "score": score,
                "coverage": 1.0,
                "fit_seconds": 0.2,
                "seconds": 2.0,
                "errors": [],
                "stderr": "",
                "cells": [{"cell": "y@1", "skill": score}],
                "forecast_digest": f"fd_{score:.4f}",
            }
            if qp is not None:
                out["quadratic_probe"] = qp
            return out

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b1, b2, b3])
            _patch_candidate_summary_and_template(tools.work / "candidates" / "a", "quad test", "q_val = 1")
            inc_rep = {b.task.id: _rep(0.0) for b in (b1, b2, b3)}

            # 1) 2/3 tasks with severe O(T^2) (ratio >= 4.0 and ms_long >= 20ms) -> BLOCKED!
            severe_qp = {"is_quadratic": True, "ms_short": 4.0, "ms_long": 24.0, "ratio": 6.0}
            cand_2 = {b1.task.id: _rep(0.20, severe_qp), b2.task.id: _rep(0.21, severe_qp), b3.task.id: _rep(0.19)}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_2),
            ):
                res_block = tools.check_candidate("a")
            self.assertFalse(res_block["ok"])
            self.assertTrue(any("O(T²)" in p and "硬拦截" in p for p in res_block["problems"]), res_block["problems"])

            # 2) Only 1/3 task severe O(T^2) -> warning only (NOT blocked)
            cand_1 = {b1.task.id: _rep(0.20, severe_qp), b2.task.id: _rep(0.21), b3.task.id: _rep(0.19)}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_1),
            ):
                res_warn = tools.check_candidate("a")
            self.assertTrue(res_warn["ok"], res_warn.get("problems"))

            # 3) Single-task suite: 1/1 severe O(T^2) -> BLOCKED!
            tools_single = _make_tools(root / "single", benches=[b1])
            _patch_candidate_summary_and_template(tools_single.work / "candidates" / "a", "quad single", "q_s = 1")
            with (
                patch.object(tools_single, "incumbent_smoke", return_value={b1.task.id: _rep(0.0)}),
                patch.object(tools_single, "_judge_template", return_value={b1.task.id: _rep(0.20, severe_qp)}),
            ):
                res_s = tools_single.check_candidate("a")
            self.assertFalse(res_s["ok"])
            self.assertTrue(any("O(T²)" in p for p in res_s["problems"]), res_s["problems"])

            # 4) Mild O(T^2) (ms_long < 20ms) across 3 tasks -> 1 deduplicated task-labelled warning, NOT 3 duplicates
            mild_qp1 = {"is_quadratic": True, "ms_short": 1.0, "ms_long": 5.5, "ratio": 5.5}
            mild_qp2 = {"is_quadratic": True, "ms_short": 1.1, "ms_long": 6.6, "ratio": 6.0}
            mild_qp3 = {"is_quadratic": True, "ms_short": 1.2, "ms_long": 7.8, "ratio": 6.5}
            tw = template_warnings(
                {b1.task.id: _rep(0.2, mild_qp1), b2.task.id: _rep(0.2, mild_qp2), b3.task.id: _rep(0.2, mild_qp3)},
                inc_rep,
                main=b1.task.id,
                predictor_changed=True,
            )
            quad_warns = [w for w in tw if "O(T²)" in w]
            self.assertEqual(len(quad_warns), 1, quad_warns)
            self.assertIn(b1.task.id, quad_warns[0])
            self.assertIn(b3.task.id, quad_warns[0])

    def test_parallel_check_candidate_serialized_and_screen_caps_variant_workers_and_timeout_msg(self) -> None:
        benches = [
            synthetic_bench(
                task=synthetic_task(id=f"s.t{i}@1", dataset=f"d{i}"),
                frame=synthetic_frame(days=20, seed=i + 1),
            )
            for i in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=benches, names=("a", "b", "c"), workers=8)
            for idx, nm in enumerate(("a", "b", "c")):
                _patch_candidate_summary_and_template(
                    tools.work / "candidates" / nm, f"cand {nm}", f"v_{nm} = {idx + 1}"
                )

            # 1) Parallel check_candidate(a, b, c) is serialized by _check_lock (max active == 1)
            active = 0
            max_active = 0
            cnt_lock = threading.Lock()
            inc_rep = {
                b.task.id: {
                    "status": "ok",
                    "score": 0.0,
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": [{"cell": "y@1", "skill": 0.0}],
                    "forecast_digest": "inc_fd",
                }
                for b in benches
            }

            def slow_judge(_tpl, _folder):
                nonlocal active, max_active
                with cnt_lock:
                    active += 1
                    max_active = max(max_active, active)
                time.sleep(0.08)
                with cnt_lock:
                    active -= 1
                return {
                    b.task.id: {
                        "status": "ok",
                        "score": 0.15,
                        "coverage": 1.0,
                        "fit_seconds": 0.1,
                        "seconds": 0.2,
                        "errors": [],
                        "stderr": "",
                        "cells": [{"cell": "y@1", "skill": 0.15}],
                        "forecast_digest": f"fd_{threading.get_ident()}",
                    }
                    for b in benches
                }

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", side_effect=slow_judge),
            ):
                threads = [threading.Thread(target=tools.check_candidate, args=(nm,)) for nm in ("a", "b", "c")]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10.0)
            self.assertEqual(max_active, 1)

            # 2) _screen_templates caps variant_workers=1 when len(active_benches) >= workers // 2 (4 >= 8//2)
            for vname in ("v1", "v2"):
                vdir = tools.work / "variants" / vname
                copy_tree(seed().root / "template", vdir)
                (vdir / "predictor.py").write_text(
                    (vdir / "predictor.py").read_text(encoding="utf-8") + f"\n# {vname}\n",
                    encoding="utf-8",
                )
            v_active = 0
            v_max_active = 0

            def fake_screen_one(vname, reference, **kwargs):
                nonlocal v_active, v_max_active
                with cnt_lock:
                    v_active += 1
                    v_max_active = max(v_max_active, v_active)
                time.sleep(0.05)
                with cnt_lock:
                    v_active -= 1
                return {"name": vname, "status": "ok", "mean": 0.15, "gain": 0.15}, f"dig_{vname}"

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_screen_one", side_effect=fake_screen_one),
            ):
                tools.screen_templates(["v1", "v2"], scope="full")
            self.assertEqual(v_max_active, 1)

            # 3) Budget-expired screening task uses accurate variant-screening error label (not "probe budget")
            expired = threading.Event()
            expired.set()
            rep_map = tools._judge_template_stage(
                tools.work / "variants" / "v1",
                root / "chk_exp",
                stage="calibration_uq",
                benches=[benches[0]],
                cache={},
                prefix="exp",
                budget_event=expired,
                run_probes=False,
            )
            err_msg = rep_map[benches[0].task.id]["errors"][0]
            self.assertIn("variant screening budget expired", err_msg)
            self.assertNotIn("probe budget expired", err_msg)


class TestP1ModeBControlConditioningDryRunSmokeAndDiscovery(unittest.TestCase):
    def test_custom_trainer_control_blind_default_false_and_aligned_masking(self) -> None:
        bench = _dual_future_bench(task_id="v18.cb@1", days=20, seed_val=21)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                    model_max_trains_per_gen=5,
                ),
                run_id="evo:v18_cb",
                generation=1,
                artifacts=art_store,
            )
            tools = _make_tools(root / "w", benches=[bench], model_context=ctx)

            # 1) Default custom trainer on action bench -> eff_control_blind=False & unmasked fit_future action col!
            (tools.work / "train_ctrl.py").write_text(
                "import argparse, json, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "args = ap.parse_args()\n"
                "dd, od = pathlib.Path(args.data_dir), pathlib.Path(args.output_dir)\n"
                "cfg = json.loads(pathlib.Path(args.config).read_text())\n"
                "assert cfg['control_blind'] is False, cfg\n"
                "mf = json.loads((dd / 'manifest.json').read_text())\n"
                "fcols = mf['tasks'][0]['future_columns']\n"
                "act_i = fcols.index('act_dil')\n"
                "d = np.load(dd / mf['tasks'][0]['npz'], allow_pickle=False)\n"
                "ff = d['fit_future']\n"
                "act_col = ff[:, :, act_i]\n"
                "assert float(np.nanmax(np.abs(act_col))) > 0.5, 'action col must be unmasked'\n"
                "np.savez(od / 'weights.npz', w=np.array([1.0], dtype=np.float32))\n"
                "(od / 'model_def.py').write_text(\n"
                "    'import numpy as np\\n'\n"
                "    'def predict(weights_path, arrays, manifest, spec):\\n'\n"
                "    '    v = float(np.nanmean(arrays[\"values\"]))\\n'\n"
                "    '    fcols = list(spec.get(\"known_future_columns\") or [])\\n'\n"
                "    '    ai = fcols.index(\"act_dil\") if \"act_dil\" in fcols else 0\\n'\n"
                "    '    a = float(np.nanmean(arrays[\"future\"][:, ai]))\\n'\n"
                "    '    hs = [v - 1.5 * a + 0.05 * i for i, _ in enumerate(spec[\"horizons\"])]\\n'\n"
                "    '    return {t: hs for t in spec[\"targets\"]}\\n'\n"
                ")\n"
                "(od / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}))\n",
                encoding="utf-8",
            )
            with patch.object(tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.25}):
                res_ctrl = tools.train_standalone_model("ctrl_v1", "custom_ctrl", "train_ctrl.py")
            self.assertTrue(res_ctrl["ok"])
            self.assertFalse(res_ctrl["control_blind"])
            self.assertGreater(res_ctrl["contract_dry_run"]["max_input_diff"], 0.0)
            self.assertGreater(res_ctrl["contract_dry_run"]["max_action_diff"], 0.0)

            # 2) Explicit control_blind=True -> masks finite action values to 0.0 in fit_future (preserving NaNs)!
            (tools.work / "train_blind.py").write_text(
                "import argparse, json, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "args = ap.parse_args()\n"
                "dd, od = pathlib.Path(args.data_dir), pathlib.Path(args.output_dir)\n"
                "cfg = json.loads(pathlib.Path(args.config).read_text())\n"
                "assert cfg['control_blind'] is True, cfg\n"
                "mf = json.loads((dd / 'manifest.json').read_text())\n"
                "fcols = mf['tasks'][0]['future_columns']\n"
                "act_i = fcols.index('act_dil')\n"
                "exog_i = fcols.index('exog_temp')\n"
                "d = np.load(dd / mf['tasks'][0]['npz'], allow_pickle=False)\n"
                "ff = d['fit_future']\n"
                "act_col = ff[:, :, act_i]\n"
                "assert np.isnan(act_col[-1, -1]), 'out-of-bounds NaNs must be preserved'\n"
                "fin = act_col[np.isfinite(act_col)]\n"
                "assert fin.size > 0 and float(np.max(np.abs(fin))) == 0.0, 'finite actions must be zeroed'\n"
                "exog_col = ff[:, :, exog_i]\n"
                "assert float(np.nanmax(np.abs(exog_col))) > 0.1, 'exogenous column must remain intact'\n"
                "np.savez(od / 'weights.npz', w=np.array([1.0], dtype=np.float32))\n"
                "(od / 'model_def.py').write_text(\n"
                "    'import numpy as np\\n'\n"
                "    'def predict(weights_path, arrays, manifest, spec):\\n'\n"
                "    '    v = float(np.nanmean(arrays[\"values\"]))\\n'\n"
                "    '    hs = [v + 0.05 * i for i, _ in enumerate(spec[\"horizons\"])]\\n'\n"
                "    '    return {t: hs for t in spec[\"targets\"]}\\n'\n"
                ")\n"
                "(od / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}))\n",
                encoding="utf-8",
            )
            with patch.object(tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.18}):
                res_blind = tools.train_standalone_model(
                    "blind_v1", "custom_blind", "train_blind.py", control_blind=True
                )
            self.assertTrue(res_blind["ok"])
            self.assertTrue(res_blind["control_blind"])
            self.assertNotIn("max_action_diff", res_blind["contract_dry_run"])

    def test_dry_run_rejects_constant_zero_zero_variance_and_action_invariant_models(self) -> None:
        bench = _dual_future_bench(task_id="v18.dry@1", days=20, seed_val=23)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                    model_max_trains_per_gen=5,
                ),
                run_id="evo:v18_dry",
                generation=1,
                artifacts=art_store,
            )
            tools = _make_tools(root / "w", benches=[bench], model_context=ctx)

            def _write(fname: str, model_def_code: str) -> None:
                (tools.work / fname).write_text(
                    "import argparse, json, pathlib, numpy as np\n"
                    "ap = argparse.ArgumentParser()\n"
                    "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                    "args = ap.parse_args()\n"
                    "od = pathlib.Path(args.output_dir)\n"
                    "np.savez(od / 'weights.npz', w=np.array([1.0], dtype=np.float32))\n"
                    f"(od / 'model_def.py').write_text({model_def_code!r}, encoding='utf-8')\n"
                    "(od / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}))\n",
                    encoding="utf-8",
                )

            before = ctx.train_budget_remaining

            # 1) Constant-zero fallback (Run #4 pooled_mlp_world failure mode)
            _write(
                "t_zero.py",
                "def predict(weights_path, arrays, manifest, spec):\n"
                "    return {t: [0.0 for _ in spec['horizons']] for t in spec['targets']}\n",
            )
            with self.assertRaises(ToolError) as cm_z:
                tools.train_standalone_model("zero_v1", "custom_mlp", "t_zero.py")
            self.assertIn("constant_zero_output", str(cm_z.exception))
            self.assertEqual(ctx.train_budget_remaining, before)

            # 2) Constant non-zero (zero variance across 2 distinct input windows)
            _write(
                "t_const.py",
                "def predict(weights_path, arrays, manifest, spec):\n"
                "    return {t: [7.5 for _ in spec['horizons']] for t in spec['targets']}\n",
            )
            with self.assertRaises(ToolError) as cm_c:
                tools.train_standalone_model("const_v1", "custom_mlp", "t_const.py")
            self.assertIn("zero_input_variance", str(cm_c.exception))
            self.assertEqual(ctx.train_budget_remaining, before)

            # 3) History-sensitive but action-invariant while control_blind=False
            _write(
                "t_noact.py",
                "import numpy as np\n"
                "def predict(weights_path, arrays, manifest, spec):\n"
                "    v = float(np.nanmean(arrays['values']))\n"
                "    return {t: [v for _ in spec['horizons']] for t in spec['targets']}\n",
            )
            with self.assertRaises(ToolError) as cm_a:
                tools.train_standalone_model("noact_v1", "custom_mlp", "t_noact.py")
            self.assertIn("action_invariant_output", str(cm_a.exception))
            self.assertEqual(ctx.train_budget_remaining, before)
            self.assertEqual(len(art_store.list()), 0)

    def test_install_model_package_smoke_45s_status_fail_closed_and_ledger_error(self) -> None:
        self.assertEqual(acquire_mod.IMPORT_SMOKE_TIMEOUT_SECONDS, 45.0)
        self.assertEqual(evolver_mod.IMPORT_SMOKE_TIMEOUT_SECONDS, 45.0)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            py_bin = base / "venv" / "bin" / "python"
            py_bin.parent.mkdir(parents=True)
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py_bin, 0o755)
            acq_root = base / "acquired"

            # 1) Genuine ImportError fails closed and does NOT register broken package in AcquiredResourceRegistry!
            fail_smoke = {
                "checked": 1,
                "status": "failed",
                "passed": False,
                "failed": ["brokenpkg"],
                "error": "brokenpkg: ImportError: libcudart.so missing",
                "results": [
                    {
                        "distribution": "brokenpkg",
                        "module": "brokenpkg",
                        "ok": False,
                        "error": "ImportError: libcudart.so missing",
                    }
                ],
            }
            with (
                patch.object(acquire_mod, "_probe_dist_versions", return_value={"brokenpkg": "1.0.0"}),
                patch.object(
                    acquire_mod,
                    "_run_subprocess_bounded",
                    return_value=(subprocess.CompletedProcess(["pip"], 0, "ok", ""), False, False),
                ),
                patch.object(acquire_mod, "smoke_check_installed_packages", return_value=fail_smoke),
            ):
                res_fail = acquire_mod.install_model_package(
                    ["brokenpkg==1.0.0"], model_python=py_bin, protect_torch=False, root=acq_root
                )
            self.assertFalse(res_fail["ok"])
            self.assertEqual(res_fail["import_smoke"]["status"], "failed")
            self.assertIn("libcudart", res_fail["error"])
            self.assertEqual(acquire_mod.AcquiredResourceRegistry(acq_root).list_packages(), [])

            # 2) Cold-import timeout returns status='timeout' and still registers installed package cleanly
            with patch.object(
                acquire_mod.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(cmd=["python"], timeout=45.0),
            ):
                t_smoke = acquire_mod.smoke_check_installed_packages(py_bin, ["neuralforecast==3.4.1"])
            self.assertEqual(t_smoke["status"], "timeout")
            self.assertFalse(t_smoke["passed"])
            self.assertIn("45s", t_smoke["error"])

            with (
                patch.object(acquire_mod, "_probe_dist_versions", return_value={"neuralforecast": "3.4.1"}),
                patch.object(
                    acquire_mod,
                    "_run_subprocess_bounded",
                    return_value=(subprocess.CompletedProcess(["pip"], 0, "ok", ""), False, False),
                ),
                patch.object(acquire_mod, "smoke_check_installed_packages", return_value=t_smoke),
                patch("ecogym.episodes.models.broker.recycle_global_broker_workers"),
            ):
                res_to = acquire_mod.install_model_package(
                    ["neuralforecast==3.4.1"], model_python=py_bin, protect_torch=False, root=acq_root
                )
            self.assertTrue(res_to["ok"])
            self.assertEqual(res_to["import_smoke"]["status"], "timeout")
            reg_names = [p["name"] for p in acquire_mod.AcquiredResourceRegistry(acq_root).list_packages()]
            self.assertEqual(reg_names, ["neuralforecast"])

            # 3) EvolverTools.install_model_package persists import_smoke_status & import_smoke_error to ledger
            bench = synthetic_bench(frame=synthetic_frame(days=20, seed=5))
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, model_pretrained_enabled=False, model_training_enabled=True),
                run_id="evo:smoke_ev",
                generation=1,
                artifacts=ArtifactStore(base / "arts"),
            )
            events_log: list[tuple[str, dict]] = []
            tools = _make_tools(
                base / "ws", benches=[bench], model_context=ctx, model_acquire_enabled=True, events_log=events_log
            )
            tools.runtime = replace(tools.runtime, model_python=py_bin)
            fake_acq = types.ModuleType("ecogym.episodes.models.acquire")
            fake_acq.install_model_package = lambda pkgs, **kw: copy.deepcopy(res_fail)  # type: ignore[attr-defined]
            fake_acq.AcquiredResourceRegistry = acquire_mod.AcquiredResourceRegistry  # type: ignore[attr-defined]
            with (
                patch.object(evolver_mod, "_import_acquire_module", return_value=fake_acq),
                patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}, clear=False),
            ):
                out_ev = tools.install_model_package(["brokenpkg==1.0.0"], reason="test fail closed")
            self.assertFalse(out_ev["ok"])
            self.assertEqual(events_log[0][0], "evolver_resource_acquired")
            ev_body = events_log[0][1]
            self.assertFalse(ev_body["ok"])
            self.assertFalse(ev_body["import_smoke_passed"])
            self.assertEqual(ev_body["import_smoke_status"], "failed")
            self.assertIn("libcudart", ev_body["import_smoke_error"])

            # Direct _smoke_check_installed_packages returns status='passed' for stdlib json
            s_ok = _smoke_check_installed_packages(Path(sys.executable), ["json"])
            self.assertEqual(s_ok["status"], "passed")
            self.assertTrue(s_ok["passed"])

    def test_discovery_acquired_awareness_bootstrap_cooldown_and_recent_window(self) -> None:
        # 1) _mode_b_training_profile injects already-acquired packages & models from AcquiredResourceRegistry
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_root = root / "acquired_models"
            reg = acquire_mod.AcquiredResourceRegistry(acq_root)
            reg.record_package("open-ts-framework", spec="open-ts-framework==2.1.0", version="2.1.0", reason="test")
            mdir = acq_root / "open-org__tiny-model"
            mdir.mkdir(parents=True)
            reg.record_model("open-org/tiny-model", local_path=mdir, revision="v1", resolved_revision="abc")

            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    model_acquire_enabled=True,
                ),
                allowed_models=("dlinear_revin",),
            )
            with patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}, clear=False):
                prof = _mode_b_training_profile(ctx)
            self.assertIsNotNone(prof)
            dyn = (prof or {})["dynamic_acquisition"]
            self.assertEqual([p["name"] for p in dyn["already_acquired_packages"]], ["open-ts-framework"])
            self.assertEqual(dyn["already_acquired_packages"][0]["version"], "2.1.0")
            self.assertEqual([m["repo_id"] for m in dyn["already_acquired_models"]], ["open-org/tiny-model"])

            # Verify TASK_PROFILE.md surfaces already-acquired resources to stop duplicate installs
            bench = synthetic_bench(frame=synthetic_frame(days=20, seed=3))
            traj = root / "traj"
            traj.mkdir()
            with gzip.open(traj / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write("")
            captured: dict[str, str] = {}

            def fake_agent(**kwargs):
                captured["profile"] = (kwargs["root"] / "work" / "TASK_PROFILE.md").read_text(encoding="utf-8")
                return Session("finished", 0, False, 1, 10, 10, 0, 0, 0, 0, "done", {}, {})

            with patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}, clear=False):
                discover_methods(
                    root=root / "disc",
                    trajectory=traj,
                    runtime=None,
                    settings=EvolverSettings(minutes=4, tokens=400),
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    limits=Limits(),
                    started=clock.now(),
                    cancel=None,
                    observe_search=Mock(),
                    make_gateway_fn=lambda *a, **kw: Mock(),
                    run_agent_fn=fake_agent,
                    model_context=ctx,
                )
            self.assertIn("open-ts-framework", captured["profile"])
            self.assertIn("切勿重复安装", captured["profile"])

        # 2) Bootstrap graduation cooldown in should_discover_methods & method_guidance
        disc_rec = {"status": "complete", "records": [{"method": "TiDE"}]}
        boot_view = {
            "config": {"generations": 6, "model_tools_enabled": True},
            "bootstrap_evolvers": [
                {"bootstrap_step": 1, "method_research": {"discovery": disc_rec}},
                {"bootstrap_step": 2, "method_research": {}},
            ],
            "bootstrap_steps": [
                {"step": 1, "evolver": {"method_research": {"discovery": disc_rec}}},
            ],
            "rounds": [
                {"generation": 1, "finished": True, "outcome": "kept", "bootstrap_graduation": True, "evolver": None},
            ],
            "acquired_resources": [{"kind": "package", "packages": ["open-ts-framework"]}],
            "model_artifacts": [],
        }
        # Gen 2 respects 1-round cooldown after Gen-1 bootstrap discovery!
        self.assertFalse(should_discover_methods("autonomous", 2, boot_view))
        self.assertFalse(should_discover_methods("autonomous", 2, boot_view, collapsed=True))

        # Gen 3 triggers normally after a non-discovery Gen 2
        boot_view_g3 = {
            **boot_view,
            "rounds": [
                *boot_view["rounds"],
                {"generation": 2, "finished": True, "outcome": "kept", "evolver": {"method_research": {}}},
            ],
        }
        self.assertTrue(should_discover_methods("autonomous", 3, boot_view_g3))

        # method_guidance at Gen 2 includes prior bootstrap discovery records
        mg = method_guidance("autonomous", generation=2, registry=None, search=True, view=boot_view, discovery=None)
        self.assertIn("TiDE", mg)

        # 3) recent_competitive window accepts year - 3 (e.g. 2023 TiDE in 2026) while rejecting year - 4 (2022)
        u1 = "https://arxiv.org/abs/2304.08424"
        u2 = "https://example.test/lightweight"
        recs_2023 = [
            {"lane": "competitive", "source": u1, "year": 2023, "family": "TiDE"},
            {"lane": "practical", "source": u2, "year": 2020, "family": "Ridge"},
        ]
        sources = {u1: "TiDE", u2: "Ridge"}
        ho_2026 = discovery_handoff(recs_2023, sources, year=2026, queries=["q1", "q2"])
        self.assertEqual(ho_2026["recent_competitive"], 1)
        self.assertEqual(ho_2026["status"], "complete")
        ho_2027 = discovery_handoff(recs_2023, sources, year=2027, queries=["q1", "q2"])
        self.assertEqual(ho_2027["recent_competitive"], 0)
        self.assertEqual(ho_2027["status"], "partial")


class TestLiveV17LedgerReplays(unittest.TestCase):
    _AUDIT_ROOT: Path | None = (
        Path(os.environ["ECOGYM_V17_AUDIT_ROOT"].strip())
        if os.environ.get("ECOGYM_V17_AUDIT_ROOT", "").strip()
        else None
    )

    def _load_view(self, rel_path: str) -> tuple[str, dict]:
        if self._AUDIT_ROOT is None:
            self.skipTest("set ECOGYM_V17_AUDIT_ROOT to run optional offline V17 audit ledger replays")
        ledger_path = self._AUDIT_ROOT / rel_path
        if not ledger_path.is_file():
            self.skipTest(f"audit ledger not present on this host: {ledger_path}")
        with Ledger(ledger_path) as db:
            runs = db.runs()
            run_id = runs[0]["id"] if isinstance(runs[0], dict) else runs[0]
            return str(run_id), fold(db.events(run_id))

    def test_replay_run2_run3_run4_ledgers(self) -> None:
        # Run #2: g1a -> TRADE_OFF_SPECIALIST, excluded from dead_ends, Gen 2 discovery cooldown honored
        r2_id, v2 = self._load_view("run2_cd_mode_b/drive/ledger.sqlite3")
        r2_recs = build_attribution_records(v2)
        r2_g1a = next(r for r in r2_recs if r["label"] == "g1a")
        self.assertEqual(r2_g1a["verdict"], VERDICT_TRADE_OFF_SPECIALIST)
        self.assertEqual(dead_ends([v2], 0.005, current=r2_id), [])
        self.assertFalse(should_discover_methods("autonomous", 2, v2))
        r2_pb = build_experience_playbook(v2)
        for entry in r2_pb["entries"]:
            self.assertEqual(entry["harmful_count"], 0, msg=entry["mechanism_id"])

        # Run #3: g2a auto-infers base=g1a, g2b -> TRADE_OFF_SPECIALIST, all 6 g1a core tags unpoisoned
        _r3_id, v3 = self._load_view("run3_mc2_mode_a/drive/ledger.sqlite3")
        r3_recs = build_attribution_records(v3)
        r3_by = {r["label"]: r for r in r3_recs}
        self.assertEqual(r3_by["g2a"]["base_label"], "g1a")
        self.assertTrue(r3_by["g2a"].get("base_inferred"))
        self.assertEqual(r3_by["g2b"]["verdict"], VERDICT_TRADE_OFF_SPECIALIST)
        self.assertFalse(should_discover_methods("autonomous", 2, v3))
        r3_pb = build_experience_playbook(v3)
        r3_entries = {e["mechanism_id"]: e for e in r3_pb["entries"]}
        for core in (
            "direct_multi_horizon",
            "mechanistic_dilution",
            "oof_shrinkage",
            "cross_target_coupling",
            "denoising",
            "structural_zero_inoculation",
        ):
            self.assertEqual(r3_entries[core]["category"], "confirmed_mechanism", msg=core)
            self.assertEqual(r3_entries[core]["harmful_count"], 0, msg=core)
            self.assertEqual(r3_entries[core]["helpful_count"], 1, msg=core)

        # Run #4: g2a auto-infers base=g1a and Gen 2 discovery cooldown honored
        _r4_id, v4 = self._load_view("run4_mc2_mode_b/drive/ledger.sqlite3")
        r4_recs = build_attribution_records(v4)
        r4_by = {r["label"]: r for r in r4_recs}
        self.assertEqual(r4_by["g2a"]["base_label"], "g1a")
        self.assertTrue(r4_by["g2a"].get("base_inferred"))
        self.assertFalse(should_discover_methods("autonomous", 2, v4))


if __name__ == "__main__":
    unittest.main()
