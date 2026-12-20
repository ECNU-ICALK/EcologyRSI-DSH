"""Comprehensive regression tests for V21 evolution intelligence root-cause fixes.

Covers all four strictly file-disjoint V21 intelligence requirements (zero band-aids, zero domain hardcoding,
zero raw-data leakage):
1. [P0] Playbook false-refutation protection (``experience.py`` & ``playbook.py``):
   - Never classify ``CONFIRMED_REGRESSION`` when 95% CI crosses zero (unless genuine credible veto AND
     ``template_gain <= 0``) OR when ``|hidden_delta| < 0.005``.
   - Never classify ``LOCAL_TO_HIDDEN_ILLUSION`` or emit ``REFUTE`` when ``template_gain > +0.005``
     (scissors divergence where template improved on hidden while noisy episodes lost).
   - Never emit permanent ``REFUTE`` ops on multi-mechanism (``>= 3`` tags) bundles from a single
     candidate OR when ``local_baseline_mismatch=True``.
2. [P0] First-class Template-Direct hidden attribution & anti-crash crossover
   (``evidence.py``, ``pareto.py``, ``ensemble.py``):
   - All-generation Template-Direct ``Version x Task`` hidden leaderboard alongside Episode table
     in ``archive/README.md`` and ``evidence/archive.md`` (including ``relay_stages`` candidates),
     explicitly surfacing Clean-Rewrite masked template crashes.
   - ``ensemble.version_diversity`` prefers template-direct hidden predictions when available (with
     episode blend alongside) and disqualifies severe per-task template crashes (``tpl_task_delta < -0.03``)
     from ``★`` record-holders and recommended crossover parents.
3. [P0/P1] Productive clade retention & template-crash disqualification (``pareto.py``):
   - Retain productive clades (``positive > 0`` / improving descendants) even when ``children >= 2``,
     evicting only genuinely stagnant or zero-progress exhausted lineages.
   - Disqualify candidates with severe per-task template crashes (``tpl_task_delta < -0.03``) from
     ``i0_leader`` / ``i1_leader`` / ``i2_leader`` and ``select_stepping_stone_parent()``.
4. [P1] GPU-native Mode B discovery guidance (``discovery.py``):
   - Explicitly distinguish ``PRED_VENV`` native CPU GBDTs (``lightgbm``/``xgboost``, zero-IPC) from
     GPU-exclusive operators (``realmlp`` w/ ``pytabkit``, ``tabm``, sequence trainers, and dynamically
     acquired foundation models), warn against IPC-wrapping CPU GBDTs, and teach the Batched GPU +
     Causal-Residual Decomposition pattern while preserving strict zero-brand-bias neutrality.
"""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import numpy as np

from ecogym.episodes.agent import Session
from ecogym.episodes.judge import Limits, save_predictions
from ecogym.episodes.models.acquire import AcquiredResourceRegistry
from ecogym.episodes.models.catalog import ALL_MODEL_TOOLS
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.discovery import _mode_b_training_profile, discover_methods
from ecogym.evolution.ensemble import version_diversity
from ecogym.evolution.evidence import archive, overview
from ecogym.evolution.evolver import EvolverSettings, archive_readme
from ecogym.evolution.experience import (
    VERDICT_CONFIRMED_REGRESSION,
    VERDICT_INCONCLUSIVE_NOISE,
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    _classify_verdict,
    build_attribution_records,
    render_attribution_ledger,
)
from ecogym.evolution.pareto import (
    ArchivePoint,
    build_island_table,
    crossover_pairs,
    detect_template_task_crashes,
    extract_absolute_scores,
    extract_points,
    extract_template_direct_scores,
    select_stepping_stone_parent,
)
from ecogym.evolution.playbook import (
    apply_playbook_deltas,
    build_experience_playbook,
    curate_round_deltas,
    verify_playbook_delta,
)
from ecogym.kernel import clock
from ecogym.solvers.base import Genome

from .helpers import synthetic_bench, synthetic_frame, synthetic_task

FORBIDDEN_BRAND_TOKENS = (
    "chronos",
    "timesfm",
    "tirex",
    "tabpfn",
    "tabicl",
    "moirai",
    "lag-llama",
    "forecast_tsfm",
    "probe_pretrained_model",
)


def _mock_gpu_capabilities(*, missing_ids: tuple[str, ...] = ()) -> dict[str, Any]:
    models_map: dict[str, dict[str, Any]] = {}
    ready_models: list[str] = []
    for mid, spec in ALL_MODEL_TOOLS.items():
        if not spec.supported:
            st = "unsupported"
            dev = None
        elif spec.category == "pretrained" or mid in missing_ids:
            st = "missing_dep"
            dev = "cuda"
        else:
            st = "ready"
            dev = "cpu" if (spec.builtin or "torch" not in spec.requires_packages) else "cuda"
            ready_models.append(mid)
        models_map[mid] = {**spec.to_dict(), "status": st, "device": dev}
    return {
        "model_runtime_ready": True,
        "hardware": {
            "requested_device": "auto",
            "effective_device": "cuda",
            "label": "NVIDIA L4 (24.0 GB VRAM)",
            "cuda_available": True,
        },
        "models": models_map,
        "ready_models": ready_models,
    }


def _make_template_attr(
    inc_digest: str,
    inc_tpl: dict[str, float],
    inc_ep: dict[str, float],
    cands: dict[str, tuple[str, dict[str, float], dict[str, float]]],
) -> dict[str, Any]:
    arms: dict[str, Any] = {
        "incumbent": {
            "harness": inc_digest,
            "tasks": {
                tid: {
                    "template": {"status": "ok", "score": sc},
                    "episode_mean": inc_ep[tid],
                    "episode_over_template": inc_ep[tid] - sc,
                    "episode_count": 2,
                    "scored_start_count": 0,
                }
                for tid, sc in inc_tpl.items()
            },
        }
    }
    comparisons: dict[str, Any] = {}
    for cname, (cdig, ctpl, cep) in cands.items():
        arms[cname] = {
            "harness": cdig,
            "tasks": {
                tid: {
                    "template": {"status": "ok", "score": ctpl[tid]},
                    "episode_mean": cep[tid],
                    "episode_over_template": cep[tid] - ctpl[tid],
                    "episode_count": 2,
                    "scored_start_count": 0,
                }
                for tid in ctpl
            },
        }
        shared = sorted(set(ctpl) & set(inc_tpl))
        task_cmp = {
            tid: {
                "template_gain": ctpl[tid] - inc_tpl[tid],
                "episode_gain": cep[tid] - inc_ep[tid],
                "episode_over_template_gain": (cep[tid] - ctpl[tid]) - (inc_ep[tid] - inc_tpl[tid]),
            }
            for tid in shared
        }
        comparisons[cname] = {
            "matched_tasks": len(shared),
            "expected_tasks": len(shared),
            "tasks": task_cmp,
            "mean_on_matched_tasks": {
                "template_gain": sum(v["template_gain"] for v in task_cmp.values()) / len(shared),
                "episode_gain": sum(v["episode_gain"] for v in task_cmp.values()) / len(shared),
                "episode_over_template_gain": (
                    sum(v["episode_over_template_gain"] for v in task_cmp.values()) / len(shared)
                ),
            },
        }
    return {
        "status": "complete",
        "matched_arm_tasks": len(arms) * len(inc_tpl),
        "expected_arm_tasks": len(arms) * len(inc_tpl),
        "expected_episodes": 2,
        "arms": arms,
        "comparisons": comparisons,
    }


class TestV21PlaybookAttributionFixes(unittest.TestCase):
    """[P0] Requirement 1: Stop Playbook false-refutation poisoning across Runs #1, #2, #3."""

    def test_01_never_confirmed_regression_on_ci_crossing_zero_or_small_delta(self) -> None:
        # (a) Run #1 g1a pattern: |hidden_delta| = 0.0003 < 0.005, CI crosses zero, 1-task veto,
        #     positive template_gain = +0.259, 6 core ML tags, local_baseline_mismatch=True
        v_r1, flags_r1 = _classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=-0.0003,
            win_share=0.5,
            task_deltas=[0.01, 0.02, -0.09, 0.01],
            credible_veto=True,
            horizons={1: 0.001, 6: -0.001},
            groups={"grp_a": 0.0008, "grp_b": -0.0013},
            local_uq_delta=0.22,
            err_corr=0.75,
            local_baseline_mismatch=True,
            local_cand_mean=0.22,
            hidden_cand_mean=0.2785,
            ci_crosses_zero=True,
            template_gain=0.2590,
        )
        self.assertNotEqual(v_r1, VERDICT_CONFIRMED_REGRESSION)
        self.assertNotEqual(v_r1, VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
        self.assertEqual(v_r1, VERDICT_INCONCLUSIVE_NOISE)
        self.assertTrue(flags_r1)

        # (b) Run #2 g1a pattern: hidden_delta=-0.0062, CI [-0.0178, +0.0056] crosses zero, no veto
        v_r2, _ = _classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=-0.0062,
            win_share=0.375,
            task_deltas=[-0.01, -0.01, 0.005, -0.01],
            credible_veto=False,
            horizons={},
            groups={},
            local_uq_delta=0.18,
            err_corr=0.78,
            local_baseline_mismatch=True,
            local_cand_mean=0.18,
            hidden_cand_mean=0.2677,
            ci_crosses_zero=True,
            template_gain=0.2345,
        )
        self.assertEqual(v_r2, VERDICT_INCONCLUSIVE_NOISE)

        # (c) Sub-practical magnitude |hidden_delta| = 0.004 < 0.005 -> NEVER CONFIRMED_REGRESSION
        #     even with strictly negative CI and credible veto and negative template_gain
        v_small, _ = _classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=-0.004,
            win_share=0.25,
            task_deltas=[-0.004, -0.004, -0.004, -0.004],
            credible_veto=True,
            horizons={},
            groups={},
            local_uq_delta=-0.004,
            err_corr=0.95,
            ci_crosses_zero=False,
            template_gain=-0.004,
        )
        self.assertNotEqual(v_small, VERDICT_CONFIRMED_REGRESSION)

        # (d) CI crosses zero WITH credible veto BUT template_gain > 0 -> NOT CONFIRMED_REGRESSION
        v_pos_tpl, _ = _classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=-0.010,
            win_share=0.25,
            task_deltas=[-0.02, -0.02, -0.01, 0.01],
            credible_veto=True,
            horizons={},
            groups={},
            local_uq_delta=-0.001,
            err_corr=0.90,
            ci_crosses_zero=True,
            template_gain=0.002,
        )
        self.assertNotEqual(v_pos_tpl, VERDICT_CONFIRMED_REGRESSION)

        # (e) Genuine regression: CI crosses zero WITH credible veto AND template_gain <= 0 AND |delta| >= 0.005
        v_real_veto, _ = _classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=-0.012,
            win_share=0.25,
            task_deltas=[-0.03, -0.01, -0.01, 0.002],
            credible_veto=True,
            horizons={},
            groups={},
            local_uq_delta=-0.005,
            err_corr=0.90,
            ci_crosses_zero=True,
            template_gain=-0.015,
        )
        self.assertEqual(v_real_veto, VERDICT_CONFIRMED_REGRESSION)

        # (f) Genuine regression: strictly negative CI (ci_crosses_zero=False) AND |delta| >= 0.005
        v_real_ci, _ = _classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=-0.012,
            win_share=0.25,
            task_deltas=[-0.015, -0.012, -0.011, -0.010],
            credible_veto=False,
            horizons={},
            groups={},
            local_uq_delta=-0.010,
            err_corr=0.90,
            ci_crosses_zero=False,
            template_gain=-0.011,
        )
        self.assertEqual(v_real_ci, VERDICT_CONFIRMED_REGRESSION)

    def test_02_run3_scissors_divergence_never_illusion_or_refute(self) -> None:
        # Exact Run #3 replay: g3b (random_forest, TPL +0.0050, EP -0.0070)
        # & g5b (oof_stacking, TPL +0.0154, EP -0.0005)
        inc_tpl = {"t1": 0.124, "t2": 0.247, "t3": 0.255, "t4": 0.288}
        inc_ep = {"t1": 0.165, "t2": 0.250, "t3": 0.265, "t4": 0.295}
        g3b_tpl = {"t1": 0.137, "t2": 0.253, "t3": 0.256, "t4": 0.288}  # mean +0.0050!
        g3b_ep = {"t1": 0.155, "t2": 0.243, "t3": 0.258, "t4": 0.291}   # mean -0.0070
        g5b_tpl = {"t1": 0.137, "t2": 0.265, "t3": 0.273, "t4": 0.300}  # mean +0.01525!
        g5b_ep = {"t1": 0.164, "t2": 0.250, "t3": 0.265, "t4": 0.294}   # mean -0.0005

        def _dec(cep: dict[str, float], *, ci_lo: float, ci_hi: float) -> dict[str, Any]:
            tlist = [
                {"task": tid, "incumbent": inc_ep[tid], "candidate": cep[tid], "delta": cep[tid] - inc_ep[tid]}
                for tid in sorted(inc_ep)
            ]
            return {
                "adopted": False,
                "reason": "interval_crosses_zero",
                "delta": sum(t["delta"] for t in tlist) / len(tlist),
                "interval": [ci_lo, ci_hi],
                "tasks": tlist,
            }

        view = {
            "run_id": "evo:r3_scissors",
            "seed": {"digest": "d_g2a", "name": "g2a"},
            "incumbent": "d_g2a",
            "rounds": [
                {
                    "generation": 3,
                    "finished": True,
                    "incumbent": "d_g2a",
                    "template_attribution": _make_template_attr(
                        "d_g2a", inc_tpl, inc_ep, {"b": ("d_g3b", g3b_tpl, g3b_ep)}
                    ),
                    "candidates": [{
                        "name": "b",
                        "digest": "d_g3b",
                        "parent": "d_g2a",
                        "status": "not_adopted",
                        "summary": "env-free ExtraTrees residual",
                        "proposal": "---\nmechanism_tags: [random_forest]\n---\n# g3b\n",
                        "changes": [{"path": "template/predictor.py", "patch": "+ExtraTreesRegressor()\n"}],
                        "smoke": {"score": 0.2204, "incumbent_score": 0.2175, "status": "ok"},
                        "decision": _dec(g3b_ep, ci_lo=-0.025, ci_hi=0.011),
                    }],
                },
                {
                    "generation": 5,
                    "finished": True,
                    "incumbent": "d_g2a",
                    "template_attribution": _make_template_attr(
                        "d_g2a", inc_tpl, inc_ep, {"b": ("d_g5b", g5b_tpl, g5b_ep)}
                    ),
                    "candidates": [{
                        "name": "b",
                        "digest": "d_g5b",
                        "parent": "d_g2a",
                        "status": "not_adopted",
                        "summary": "OOF level bias + damping",
                        "proposal": "---\nmechanism_tags: [oof_stacking, post_forecast_calibration]\n---\n# g5b\n",
                        "changes": [{"path": "template/predictor.py", "patch": "+oof_bias = 0.1\n"}],
                        "smoke": {"score": 0.2335, "incumbent_score": 0.2175, "status": "ok"},
                        "decision": _dec(g5b_ep, ci_lo=-0.018, ci_hi=0.017),
                    }],
                },
            ],
        }

        recs = build_attribution_records(view)
        by_lbl = {r["label"]: r for r in recs}
        self.assertAlmostEqual(by_lbl["g3b"]["template_gain"], 0.005, places=4)
        self.assertGreater(by_lbl["g5b"]["template_gain"], 0.015)
        self.assertEqual(by_lbl["g3b"]["verdict"], VERDICT_INCONCLUSIVE_NOISE)
        self.assertEqual(by_lbl["g5b"]["verdict"], VERDICT_INCONCLUSIVE_NOISE)
        self.assertEqual(by_lbl["g3b"]["local_hidden_consistency"], "template_episode_scissors")
        self.assertEqual(by_lbl["g5b"]["local_hidden_consistency"], "template_episode_scissors")

        ledger_md = render_attribution_ledger(recs)
        self.assertIn("tpl +0.0050", ledger_md)
        self.assertIn("tpl +0.0152", ledger_md)

        # Zero REFUTE ops emitted for either round!
        for gen in (3, 5):
            delta = curate_round_deltas(view, generation=gen)
            refutes = [op for op in (delta or {}).get("ops", ()) if op.get("op") == "REFUTE"]
            self.assertEqual(refutes, [], f"Gen {gen} unexpectedly emitted REFUTE: {refutes}")

        # Playbook keeps all tags non-refuted, non-overfit_trap
        pb = build_experience_playbook(view, attribution_records=recs)
        by_m = {e["mechanism_id"]: e for e in pb["entries"]}
        for tag in ("random_forest", "oof_stacking", "post_forecast_calibration"):
            self.assertNotEqual(by_m[tag]["status"], "refuted", by_m[tag])
            self.assertNotEqual(by_m[tag]["category"], "overfit_trap", by_m[tag])

        # Manual REFUTE op citing a scissors candidate is rejected by verify_playbook_delta!
        accepted, rejected = verify_playbook_delta(
            [{
                "op": "REFUTE",
                "id": "exp-random_forest",
                "title": "random_forest",
                "mechanism_tags": ["random_forest"],
                "evidence_refs": [{"gen": 3, "cand": "g3b", "delta": round(by_lbl["g3b"]["hidden_delta"], 4)}],
            }],
            recs,
        )
        self.assertEqual(accepted, [])
        self.assertEqual(len(rejected), 1)
        self.assertIn("template_positive_scissors_evidence", rejected[0]["reason"])

        # Even if a synthetic record has LOCAL_TO_HIDDEN_ILLUSION + template_gain=+0.010, apply_playbook_deltas
        # refuses to mark it refuted / overfit_trap
        synth_recs = [{
            **by_lbl["g3b"],
            "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
            "template_gain": 0.010,
        }]
        pb_synth = build_experience_playbook(view, attribution_records=synth_recs)
        by_ms = {e["mechanism_id"]: e for e in pb_synth["entries"]}
        self.assertNotEqual(by_ms["random_forest"]["status"], "refuted")
        self.assertNotEqual(by_ms["random_forest"]["category"], "overfit_trap")

    def test_03_multi_mechanism_bundle_and_local_baseline_mismatch_block_permanent_refute(self) -> None:
        # (a) Multi-mechanism (>=3 tags) cold-start bundle EVEN when confounded=False (via >=2 screens)
        #     and local_baseline_mismatch=False -> ZERO REFUTE ops and stays provisional!
        view_bundle = {
            "run_id": "evo:bundle_guard",
            "seed": {"digest": "d_inc"},
            "incumbent": "d_inc",
            "screens": [{
                "generation": 1,
                "variants": [
                    {"name": "v1", "status": "ok", "gain": 0.01},
                    {"name": "v2", "status": "ok", "gain": 0.01},
                ],
            }],
            "rounds": [{
                "generation": 1,
                "finished": True,
                "incumbent": "d_inc",
                "candidates": [
                    {
                        "name": "a",
                        "digest": "d_g1a_bundle",
                        "parent": "d_inc",
                        "status": "not_adopted",
                        "summary": "6-tag cold-start bundle",
                        "proposal": (
                            "---\nmechanism_tags: [gbdt, linear_ridge, oof_stacking, cross_target]\n"
                            "ablation_variants: [v1, v2]\n---\n# bundle\n"
                        ),
                        "changes": [{"path": "template/predictor.py", "patch": "+x = 1\n"}],
                        "smoke": {"score": 0.19, "incumbent_score": 0.20, "status": "ok"},
                        "decision": {
                            "adopted": False,
                            "reason": "below_incumbent",
                            "delta": -0.015,
                            "interval": [-0.025, -0.005],
                            "tasks": [
                                {"task": "t1", "incumbent": 0.20, "candidate": 0.185, "delta": -0.015},
                                {"task": "t2", "incumbent": 0.20, "candidate": 0.185, "delta": -0.015},
                            ],
                        },
                    },
                    {
                        # Control: single unconfounded tag with non-mismatch severe regression IS refuted
                        "name": "b",
                        "digest": "d_g1b_single",
                        "parent": "d_inc",
                        "status": "not_adopted",
                        "summary": "bad single-factor tail shift",
                        "proposal": "---\nmechanism_tags: [tail_bias_calibration]\n---\n# single\n",
                        "changes": [{"path": "template/predictor.py", "patch": "+tail_bias = -1\n"}],
                        "smoke": {"score": 0.18, "incumbent_score": 0.20, "status": "ok"},
                        "decision": {
                            "adopted": False,
                            "reason": "below_incumbent",
                            "delta": -0.020,
                            "interval": [-0.030, -0.010],
                            "tasks": [
                                {"task": "t1", "incumbent": 0.20, "candidate": 0.180, "delta": -0.020},
                                {"task": "t2", "incumbent": 0.20, "candidate": 0.180, "delta": -0.020},
                            ],
                        },
                    },
                ],
            }],
        }
        recs = build_attribution_records(view_bundle)
        by_lbl = {r["label"]: r for r in recs}
        self.assertFalse(by_lbl["g1a"]["confounded"])  # >=2 verified ablations cleared confounded!
        self.assertEqual(by_lbl["g1a"]["verdict"], VERDICT_CONFIRMED_REGRESSION)
        self.assertEqual(by_lbl["g1b"]["verdict"], VERDICT_CONFIRMED_REGRESSION)

        delta = curate_round_deltas(view_bundle, generation=1)
        self.assertIsNotNone(delta)
        refuted_cands = {
            ref["cand"] for op in (delta or {}).get("ops", ()) if op["op"] == "REFUTE" for ref in op["evidence_refs"]
        }
        self.assertNotIn("g1a", refuted_cands)
        self.assertIn("g1b", refuted_cands)

        pb = build_experience_playbook(view_bundle, attribution_records=recs)
        by_m = {e["mechanism_id"]: e for e in pb["entries"]}
        for tag in ("gbdt", "linear_ridge", "oof_stacking", "cross_target"):
            self.assertEqual(by_m[tag]["status"], "provisional", by_m[tag])
        self.assertEqual(by_m["tail_bias_calibration"]["status"], "refuted")

        # (b) Run #2 g3a pattern: local_baseline_mismatch=True + confounded=False + 2 tags (mode_b_bridge)
        #     -> NEVER emits permanent REFUTE ops and stays provisional!
        view_r2_modeb = {
            "run_id": "evo:r2_modeb",
            "seed": {"digest": "d_seed"},
            "incumbent": "d_seed",
            "screens": [{
                "generation": 3,
                "variants": [{"name": "v1", "status": "ok"}, {"name": "v2", "status": "ok"}],
            }],
            "rounds": [{
                "generation": 3,
                "finished": True,
                "incumbent": "d_seed",
                "candidates": [{
                    "name": "a",
                    "digest": "d_g3a",
                    "parent": "d_seed",
                    "status": "not_adopted",
                    "summary": "Mode B bridge attempt on naive seed",
                    "proposal": (
                        "---\nmechanism_tags: [mode_b_bridge, causal_model_training]\n"
                        "ablation_variants: [v1, v2]\n---\n# g3a\n"
                    ),
                    "changes": [{"path": "template/predictor.py", "patch": "+bridge = True\n"}],
                    "smoke": {"score": 0.21, "incumbent_score": 0.0, "status": "ok"},
                    "decision": {
                        "adopted": False,
                        "reason": "credible_regression",
                        "delta": -0.018,
                        "interval": [-0.030, -0.006],
                        "tasks": [
                            {"task": "t1", "incumbent": 0.274, "candidate": 0.256, "delta": -0.018,
                             "reason": "credible_regression"},
                            {"task": "t2", "incumbent": 0.274, "candidate": 0.256, "delta": -0.018},
                        ],
                    },
                }],
            }],
        }
        recs_r2 = build_attribution_records(view_r2_modeb)
        self.assertTrue(recs_r2[0].get("local_baseline_mismatch"))
        self.assertFalse(recs_r2[0].get("confounded"))
        delta_r2 = curate_round_deltas(view_r2_modeb, generation=3)
        refutes_r2 = [op for op in (delta_r2 or {}).get("ops", ()) if op.get("op") == "REFUTE"]
        self.assertEqual(refutes_r2, [])
        pb_r2 = build_experience_playbook(view_r2_modeb, attribution_records=recs_r2)
        by_m2 = {e["mechanism_id"]: e for e in pb_r2["entries"]}
        self.assertEqual(by_m2["mode_b_bridge"]["status"], "provisional")
        self.assertEqual(by_m2["causal_model_training"]["status"], "provisional")

        # Replaying a manual REFUTE op against local_baseline_mismatch=True via apply_playbook_deltas stays provisional
        replayed, _ = apply_playbook_deltas(
            [],
            [{
                "generation": 3,
                "source": "curated",
                "ops": [{
                    "op": "REFUTE",
                    "id": "exp-mode_b_bridge",
                    "title": "Mode B Bridge",
                    "mechanism_tags": ["mode_b_bridge"],
                    "evidence_refs": [
                        {"gen": 3, "cand": "g3a", "verdict": VERDICT_CONFIRMED_REGRESSION, "delta": -0.018}
                    ],
                }],
            }],
            recs_r2,
        )
        self.assertEqual(replayed[0]["status"], "provisional")


class TestV21TemplateDirectLeaderboardAndCrossoverFixes(unittest.TestCase):
    """[P0] Requirement 2: All-gen Template-Direct leaderboard, relay inclusion, & anti-crash crossover."""

    def test_04_archive_and_readme_render_template_direct_leaderboard_relay_and_masked_crash(self) -> None:
        # Run #3 replay:
        # - g2a (incumbent): b1 TPL=0.124 / EP=0.144, b2 TPL=0.255 / EP=0.258
        # - g3a (masked crash): b1 TPL=0.0401 (-0.0839!) vs EP=0.1993 (+0.1592 Clean Rewrite!), b2 TPL=0.266 / EP=0.270
        # - g3b (healthy): b1 TPL=0.137 / EP=0.140, b2 TPL=0.256 / EP=0.256
        # - g4r1c (relay_stages candidate): b1 TPL=0.130 / EP=0.138, b2 TPL=0.262 / EP=0.264
        # - g5b (healthy #1 TPL): b1 TPL=0.137 / EP=0.145, b2 TPL=0.273 / EP=0.272
        inc_tpl = {"b1": 0.1240, "b2": 0.2550}
        inc_ep = {"b1": 0.1440, "b2": 0.2580}
        g3a_tpl, g3a_ep = {"b1": 0.0401, "b2": 0.2660}, {"b1": 0.1993, "b2": 0.2700}
        g3b_tpl, g3b_ep = {"b1": 0.1370, "b2": 0.2560}, {"b1": 0.1400, "b2": 0.2560}
        g4r1c_tpl, g4r1c_ep = {"b1": 0.1300, "b2": 0.2620}, {"b1": 0.1380, "b2": 0.2640}
        g5b_tpl, g5b_ep = {"b1": 0.1370, "b2": 0.2730}, {"b1": 0.1450, "b2": 0.2720}

        def _dec(ep_m: dict[str, float]) -> dict[str, Any]:
            tlist = [
                {"task": t, "incumbent": inc_ep[t], "candidate": ep_m[t], "delta": ep_m[t] - inc_ep[t]}
                for t in ("b1", "b2")
            ]
            return {
                "adopted": False,
                "reason": "interval_crosses_zero",
                "delta": sum(x["delta"] for x in tlist) / len(tlist),
                "interval": [-0.02, 0.03],
                "tasks": tlist,
            }

        view: dict[str, Any] = {
            "run_id": "evo:r3_tpl_board",
            "seed": {"digest": "d_g2a", "name": "g2a"},
            "incumbent": "d_g2a",
            "rounds": [
                {
                    "generation": 3,
                    "finished": True,
                    "incumbent": "d_g2a",
                    "template_attribution": _make_template_attr(
                        "d_g2a", inc_tpl, inc_ep,
                        {"a": ("d_g3a", g3a_tpl, g3a_ep), "b": ("d_g3b", g3b_tpl, g3b_ep)},
                    ),
                    "candidates": [
                        {"name": "a", "digest": "d_g3a", "parent": "d_g2a", "status": "not_adopted",
                         "summary": "clean_series bug", "decision": _dec(g3a_ep)},
                        {"name": "b", "digest": "d_g3b", "parent": "d_g2a", "status": "not_adopted",
                         "summary": "env-free ExtraTrees", "decision": _dec(g3b_ep)},
                    ],
                    "episodes": [],
                },
                {
                    "generation": 4,
                    "finished": True,
                    "incumbent": "d_g2a",
                    "relay_stages": [{
                        "stage": 1,
                        "candidates": [{
                            "name": "c",
                            "label": "g4r1c",
                            "digest": "d_g4r1c",
                            "parent": "d_g2a",
                            "summary": "relay screened ridge",
                            "template_scores": g4r1c_tpl,
                        }],
                        "ranking": [{"name": "c", "mean_delta": 0.0, "tasks": g4r1c_ep}],
                        "episodes": [],
                    }],
                    "candidates": [],
                    "episodes": [],
                },
                {
                    "generation": 5,
                    "finished": True,
                    "incumbent": "d_g2a",
                    "template_attribution": _make_template_attr(
                        "d_g2a", inc_tpl, inc_ep, {"b": ("d_g5b", g5b_tpl, g5b_ep)}
                    ),
                    "candidates": [
                        {"name": "b", "digest": "d_g5b", "parent": "d_g2a", "status": "not_adopted",
                         "summary": "OOF bias + dy1 damping", "decision": _dec(g5b_ep)},
                    ],
                    "episodes": [],
                },
            ],
        }

        # 1) Canonical extraction & crash detection
        tpl_scores = extract_template_direct_scores(view)
        self.assertAlmostEqual(tpl_scores["d_g3a"]["b1"], 0.0401, places=4)
        self.assertAlmostEqual(tpl_scores["d_g4r1c"]["b2"], 0.2620, places=4)
        crashes = detect_template_task_crashes(view)
        self.assertIn("d_g3a", crashes)
        self.assertIn("b1", crashes["d_g3a"])
        self.assertLess(crashes["d_g3a"]["b1"], -0.08)
        self.assertNotIn("d_g3b", crashes)
        self.assertNotIn("d_g4r1c", crashes)
        self.assertNotIn("d_g5b", crashes)

        # 2) evidence/archive.md renders BOTH Episode AND Template-Direct tables + relay + masked crash!
        arch_md = archive(view)
        self.assertIn("## 版本 × 任务隐藏期绝对成绩榜", arch_md)
        self.assertIn("## 版本 × 任务模板直评隐藏期绝对成绩榜（Template-Direct", arch_md)
        # Relay candidate g4r1c appears in BOTH tables!
        self.assertGreaterEqual(arch_md.count("`g4r1c`"), 2)
        # g3a (EP b1=+0.1993) MUST NOT be crowned ★ record-holder because its template crashed!
        self.assertNotIn("**+0.1993 ★**", arch_md)
        self.assertIn("`g3a` ⚠", arch_md)
        self.assertIn("+0.0401 ⚠", arch_md)
        # Healthy g5b holds ★ records cleanly
        self.assertIn("**+0.1450 ★**", arch_md)
        self.assertIn("**+0.2720 ★**", arch_md)
        self.assertIn("**+0.2730 ★**", arch_md)
        # Masked template crash scissors warning surfaced clearly!
        self.assertIn("剪刀差警告（回合重写掩盖模板崩塌）", arch_md)
        self.assertIn("`g3a` @ `b1`：TPL +0.0401", arch_md)
        self.assertIn("vs EP +0.1993", arch_md)

        # 3) overview.md also flags masked template crash in multi-gen summary
        ov_md = overview(view, {}, ["b1", "b2"], {"d_g2a": "g2a", "d_g3a": "g3a", "d_g3b": "g3b", "d_g5b": "g5b"})
        self.assertIn("模板崩塌被回合掩盖", ov_md)

        # 4) archive/README.md (via pareto.extract_absolute_scores -> archive_readme -> render_pareto_section)
        abs_map = extract_absolute_scores(view)
        self.assertIn("template_tasks", abs_map["d_g3a"])
        self.assertIn("b1", abs_map["d_g3a"]["template_crashes"])
        archived = {
            "g3a": SimpleNamespace(digest="d_g3a", summary="clean_series bug"),
            "g3b": SimpleNamespace(digest="d_g3b", summary="env-free ET"),
            "g5b": SimpleNamespace(digest="d_g5b", summary="OOF bias"),
        }
        readme = archive_readme(
            view, archived, (), incumbent="d_g2a",
            cross_generation=True, incumbent_abs=abs_map["d_g2a"], abs_by_digest=abs_map,
        )
        self.assertIn("## 版本 × 任务模板直评隐藏期绝对成绩榜（Template-Direct", readme)
        self.assertNotIn("**+0.1993 ★**", readme)
        self.assertIn("`g3a` ⚠", readme)
        self.assertIn("+0.0401 ⚠", readme)
        self.assertIn("剪刀差警告（回合重写掩盖模板崩塌）", readme)

    def test_05_ensemble_version_diversity_prefers_template_direct_and_disqualifies_crashed_crossover(self) -> None:
        frame = synthetic_frame(days=20, seed=19)
        t1 = synthetic_task(id="syn.t1@1", dataset="ds1")
        t2 = synthetic_task(id="syn.t2@1", dataset="ds2")
        benches = {t1.id: synthetic_bench(t1, frame=frame), t2.id: synthetic_bench(t2, frame=frame)}

        def _make_eval(bench, err_scale: float, phase_shift: float = 0.0) -> Evaluation:
            stage = bench.stage("model_selection")
            obs = np.asarray(stage.observed, dtype=np.float64)
            base = np.asarray(stage.baseline, dtype=np.float64)
            base_err = base - obs
            n = obs.shape[1]
            t_idx = np.arange(n, dtype=np.float64)
            mod = np.cos(0.3 * t_idx + phase_shift)[None, :]
            pred = obs + err_scale * base_err * (1.0 + 0.35 * mod)
            return Evaluation(Genome("submission", {}), stage, pred, np.zeros(len(stage.cells), dtype=np.int64))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def _save(name: str, tid: str, err_scale: float, phase: float = 0.0) -> tuple[str, float]:
                ev = _make_eval(benches[tid], err_scale, phase)
                p = root / f"{name}_{tid.replace('@', '_')}.npz"
                save_predictions(p, benches[tid], ev)
                return str(p), float(ev.score())

            # Incumbent template: err_scale 0.70 on both t1 & t2
            inc_t1_p, inc_t1_s = _save("inc", t1.id, 0.70, 0.0)
            inc_t2_p, inc_t2_s = _save("inc", t2.id, 0.70, 0.0)

            # Crashed candidate (g3a): template crashes t1 (err_scale 1.05 -> much worse than inc!),
            # while rewritten episode looks strong on t1 (err_scale 0.55)!
            cr_tpl_t1_p, cr_tpl_t1_s = _save("cr_tpl", t1.id, 1.05, 1.2)
            cr_tpl_t2_p, cr_tpl_t2_s = _save("cr_tpl", t2.id, 0.60, 1.2)
            cr_ep_t1_p, cr_ep_t1_s = _save("cr_ep", t1.id, 0.55, 1.2)
            cr_ep_t2_p, cr_ep_t2_s = _save("cr_ep", t2.id, 0.60, 1.2)
            self.assertLess(cr_tpl_t1_s - inc_t1_s, -0.03)

            # Healthy pair (ha, hb): complementary phases on template-direct, plus noisier episode predictions
            ha_tpl_t1_p, ha_tpl_t1_s = _save("ha_tpl", t1.id, 0.62, 0.0)
            ha_tpl_t2_p, ha_tpl_t2_s = _save("ha_tpl", t2.id, 0.64, 0.0)
            ha_ep_t1_p, _ = _save("ha_ep", t1.id, 0.75, 0.0)
            ha_ep_t2_p, _ = _save("ha_ep", t2.id, 0.75, 0.0)

            hb_tpl_t1_p, hb_tpl_t1_s = _save("hb_tpl", t1.id, 0.64, 3.14)
            hb_tpl_t2_p, hb_tpl_t2_s = _save("hb_tpl", t2.id, 0.62, 3.14)
            hb_ep_t1_p, _ = _save("hb_ep", t1.id, 0.76, 3.14)
            hb_ep_t2_p, _ = _save("hb_ep", t2.id, 0.76, 3.14)

            view = {
                "seed": {"digest": "d_inc"},
                "incumbent": "d_inc",
                "rounds": [
                    {
                        "generation": 0,
                        "finished": True,
                        "incumbent": "d_inc",
                        "candidates": [],
                        "episodes": [
                            {"episode": "e0_1", "role": "incumbent", "harness": "d_inc", "task": t1.id,
                             "status": "finished", "score_status": "ok", "score": inc_t1_s,
                             "fast_track": True, "predictions": inc_t1_p},
                            {"episode": "e0_2", "role": "incumbent", "harness": "d_inc", "task": t2.id,
                             "status": "finished", "score_status": "ok", "score": inc_t2_s,
                             "fast_track": True, "predictions": inc_t2_p},
                        ],
                    },
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": "d_inc",
                        "candidates": [
                            {"name": "a", "digest": "d_ha", "parent": "d_inc", "status": "not_adopted"},
                            {"name": "b", "digest": "d_hb", "parent": "d_inc", "status": "not_adopted"},
                            {"name": "c", "digest": "d_cr", "parent": "d_inc", "status": "not_adopted"},
                        ],
                        "episodes": [
                            # Template-direct (scored_start) + noisier rewritten episode for ha and hb
                            {"episode": "e1_ha1_tpl", "role": "candidate", "harness": "d_ha", "task": t1.id,
                             "status": "finished", "score_status": "ok", "score": ha_tpl_t1_s,
                             "scored_start": True, "predictions": ha_tpl_t1_p},
                            {"episode": "e1_ha2_tpl", "role": "candidate", "harness": "d_ha", "task": t2.id,
                             "status": "finished", "score_status": "ok", "score": ha_tpl_t2_s,
                             "scored_start": True, "predictions": ha_tpl_t2_p},
                            {"episode": "e1_ha1_ep", "role": "candidate", "harness": "d_ha", "task": t1.id,
                             "status": "finished", "score_status": "ok",
                             "predictions": ha_ep_t1_p},
                            {"episode": "e1_ha2_ep", "role": "candidate", "harness": "d_ha", "task": t2.id,
                             "status": "finished", "score_status": "ok",
                             "predictions": ha_ep_t2_p},
                            {"episode": "e1_hb1_tpl", "role": "candidate", "harness": "d_hb", "task": t1.id,
                             "status": "finished", "score_status": "ok", "score": hb_tpl_t1_s,
                             "scored_start": True, "predictions": hb_tpl_t1_p},
                            {"episode": "e1_hb2_tpl", "role": "candidate", "harness": "d_hb", "task": t2.id,
                             "status": "finished", "score_status": "ok", "score": hb_tpl_t2_s,
                             "scored_start": True, "predictions": hb_tpl_t2_p},
                            {"episode": "e1_hb1_ep", "role": "candidate", "harness": "d_hb", "task": t1.id,
                             "status": "finished", "score_status": "ok",
                             "predictions": hb_ep_t1_p},
                            {"episode": "e1_hb2_ep", "role": "candidate", "harness": "d_hb", "task": t2.id,
                             "status": "finished", "score_status": "ok",
                             "predictions": hb_ep_t2_p},
                            # Crashed candidate: template_direct crashes t1, rewritten episode masks it!
                            {"episode": "e1_cr1_tpl", "role": "candidate", "harness": "d_cr", "task": t1.id,
                             "status": "finished", "score_status": "ok", "score": cr_tpl_t1_s,
                             "scored_start": True, "predictions": cr_tpl_t1_p},
                            {"episode": "e1_cr2_tpl", "role": "candidate", "harness": "d_cr", "task": t2.id,
                             "status": "finished", "score_status": "ok", "score": cr_tpl_t2_s,
                             "scored_start": True, "predictions": cr_tpl_t2_p},
                            {"episode": "e1_cr1_ep", "role": "candidate", "harness": "d_cr", "task": t1.id,
                             "status": "finished", "score_status": "ok", "score": cr_ep_t1_s,
                             "predictions": cr_ep_t1_p},
                            {"episode": "e1_cr2_ep", "role": "candidate", "harness": "d_cr", "task": t2.id,
                             "status": "finished", "score_status": "ok", "score": cr_ep_t2_s,
                             "predictions": cr_ep_t2_p},
                        ],
                    },
                ],
            }

            div = version_diversity(view, benches.__getitem__, incumbent="d_inc")
            self.assertIn("d_cr", div["template_crashed_digests"])
            self.assertNotIn("d_ha", div["template_crashed_digests"])
            self.assertNotIn("d_hb", div["template_crashed_digests"])

            # Recommended pairwise MUST NOT contain any pair with crashed d_cr!
            for row in div["pairwise"]:
                self.assertNotIn("d_cr", (row["a_digest"], row["b_digest"]), row)

            # Disqualified pairwise transparently records d_cr's excluded pairs
            self.assertTrue(any("d_cr" in row["crashed_digests"] for row in div["disqualified_pairwise"]))

            # Healthy ha x hb pair prefers template_direct AND preserves episode_blend alongside!
            ha_hb = next(
                row for row in div["pairwise"]
                if {row["a_digest"], row["b_digest"]} == {"d_ha", "d_hb"}
            )
            self.assertEqual(ha_hb["eval_basis"], "template_direct")
            self.assertIn("episode_blend", ha_hb)
            # Template-direct blend score reflects stronger template-direct evals, not noisier episode evals
            self.assertGreater(ha_hb["blend_score"], ha_hb["episode_blend"]["blend_score"])
            self.assertTrue(div["template_direct_pairwise"])


class TestV21CladeRetentionAndCrashDisqualificationFixes(unittest.TestCase):
    """[P0/P1] Requirement 3: Retain productive clades & disqualify severe template crashes in pareto.py."""

    def test_06_productive_clade_retained_with_children_ge_2_while_stagnant_evicted(self) -> None:
        productive_pt = ArchivePoint(
            "g2a", "d_prod", 0.008, 0.75, {1: 0.005, 24: 0.020}, {"G1": 0.006, "G2": 0.010},
            "not_adopted", "inc", abs_score=0.258, effective_delta=0.008,
            families=frozenset({"gbdt"}), err_corr=0.78, generation=2,
        )
        stagnant_pt = ArchivePoint(
            "g1b", "d_stag", 0.002, 0.50, {1: 0.001, 24: 0.015}, {"G1": 0.002, "G2": 0.002},
            "not_adopted", "inc", abs_score=0.252, effective_delta=0.002,
            families=frozenset({"mlp_neural"}), err_corr=0.70, generation=1,
        )
        counts = {"d_prod": 4, "d_stag": 3}
        clade_stats = {
            "d_prod": {"children": 4, "positive": 2, "negative": 2, "max_gain": 0.015, "stagnant": False},
            "d_stag": {"children": 3, "positive": 0, "negative": 3, "max_gain": -0.012, "stagnant": True},
        }
        islands = build_island_table(
            [productive_pt, stagnant_pt],
            incumbent_digest="inc",
            incumbent_families=("linear_ridge",),
            incumbent_abs={"score": 0.250, "horizons": {1: 0.28, 24: 0.18}},
            children_counts=counts,
            clade_stats=clade_stats,
        )
        # Productive clade with 4 children is RETAINED as Island 0 / Island 1 / Island 2 leader!
        self.assertEqual(islands["island_0"]["leader"]["label"], "g2a")
        self.assertEqual(islands["island_1"]["leader"]["label"], "g2a")
        self.assertEqual(islands["island_2"]["leader"]["label"], "g2a")
        self.assertNotIn("g2a", islands["island_1"].get("evicted", []))
        self.assertNotIn("g2a", islands["island_2"].get("evicted", []))
        # Genuinely stagnant clade IS evicted!
        self.assertIn("g1b", islands["island_1"]["evicted"])
        self.assertIn("g1b", islands["island_2"]["evicted"])

        # Stepping-stone parent selection also retains productive clade with children=4!
        stone = select_stepping_stone_parent([productive_pt, stagnant_pt], counts, clade_stats=clade_stats)
        self.assertIsNotNone(stone)
        assert stone is not None
        self.assertEqual(stone["label"], "g2a")

    def test_07_template_crashed_candidate_disqualified_from_islands_stepping_stone_and_crossover(self) -> None:
        # Exact Run #3 g4b pattern: b1 TPL=+0.0502 vs incumbent g2a b1 TPL=+0.1240 (-0.0738 < -0.03!),
        # err_corr=0.903 (distinct behavior), strong b2 specialist gain (+0.038), high episode score
        inc_abs = {
            "score": 0.2387,
            "tasks": {"b1": 0.144, "b2": 0.258},
            "horizons": {1: 0.20, 24: 0.15},
            "template_score": 0.1895,
            "template_tasks": {"b1": 0.1240, "b2": 0.2550},
        }
        broken_g4b = ArchivePoint(
            "g4b", "d_g4b", 0.005, 0.75, {1: 0.002, 24: 0.038}, {"b1": -0.010, "b2": 0.038},
            "not_adopted", "d_g2a",
            tasks={"b1": -0.010, "b2": 0.038},
            abs_score=0.244, abs_tasks={"b1": 0.134, "b2": 0.296},
            effective_delta=0.005, families=frozenset({"random_forest"}), err_corr=0.903, generation=4,
            tpl_score=0.1676, tpl_tasks={"b1": 0.0502, "b2": 0.2850},
        )
        healthy_g3b = ArchivePoint(
            "g3b", "d_g3b", 0.001, 0.75, {1: 0.008, 24: 0.006}, {"b1": 0.008, "b2": 0.002},
            "not_adopted", "d_g2a",
            tasks={"b1": 0.008, "b2": 0.002},
            abs_score=0.240, abs_tasks={"b1": 0.152, "b2": 0.260},
            effective_delta=0.001, families=frozenset({"random_forest"}), err_corr=0.955, generation=3,
            tpl_score=0.1965, tpl_tasks={"b1": 0.1370, "b2": 0.2560},
        )

        # (a) When broken_g4b is the ONLY candidate: all island leaders & stepping stone MUST be None!
        islands_only_broken = build_island_table(
            [broken_g4b],
            incumbent_digest="d_g2a",
            incumbent_families=("gbdt",),
            incumbent_abs=inc_abs,
        )
        self.assertIsNone(islands_only_broken["island_0"]["leader"])
        self.assertIsNone(islands_only_broken["island_1"]["leader"])
        self.assertIsNone(islands_only_broken["island_2"]["leader"])
        self.assertIn("g4b", islands_only_broken["island_1"]["disqualified_template_crash"])
        self.assertIn("g4b", islands_only_broken["island_2"]["disqualified_template_crash"])
        self.assertIsNone(select_stepping_stone_parent([broken_g4b], incumbent_abs=inc_abs))

        # (b) With healthy_g3b present: g4b disqualified, g3b cleanly selected as leader & stepping stone!
        islands_both = build_island_table(
            [broken_g4b, healthy_g3b],
            incumbent_digest="d_g2a",
            incumbent_families=("gbdt",),
            incumbent_abs=inc_abs,
        )
        self.assertEqual(islands_both["island_1"]["leader"]["label"], "g3b")
        self.assertEqual(islands_both["island_2"]["leader"]["label"], "g3b")
        self.assertNotIn("g4b", [m["label"] for m in islands_both["island_1"]["members"]])
        self.assertNotIn("g4b", [m["label"] for m in islands_both["island_2"]["members"]])

        stone = select_stepping_stone_parent([broken_g4b, healthy_g3b], incumbent_abs=inc_abs)
        self.assertIsNotNone(stone)
        assert stone is not None
        self.assertEqual(stone["label"], "g3b")

        # (c) Crossover pairs also disqualify broken_g4b!
        self.assertEqual(crossover_pairs([broken_g4b, healthy_g3b], incumbent_abs=inc_abs), [])

        # (d) End-to-end via extract_absolute_scores -> extract_points -> build_island_table
        e2e_view = {
            "incumbent": "d_g2a",
            "rounds": [{
                "generation": 4,
                "finished": True,
                "incumbent": "d_g2a",
                "template_attribution": _make_template_attr(
                    "d_g2a",
                    {"b1": 0.1240, "b2": 0.2550},
                    {"b1": 0.1440, "b2": 0.2580},
                    {"b": ("d_g4b", {"b1": 0.0502, "b2": 0.2850}, {"b1": 0.1340, "b2": 0.2960})},
                ),
                "candidates": [{
                    "name": "b",
                    "digest": "d_g4b",
                    "parent": "d_g2a",
                    "status": "not_adopted",
                    "decision": {
                        "adopted": False,
                        "delta": 0.014,
                        "tasks": [
                            {"task": "b1", "incumbent": 0.144, "candidate": 0.134, "delta": -0.010},
                            {"task": "b2", "incumbent": 0.258, "candidate": 0.296, "delta": 0.038},
                        ],
                        "horizons": {"1": 0.002, "24": 0.038},
                    },
                }],
            }],
        }
        e2e_abs = extract_absolute_scores(e2e_view)
        pts = extract_points(
            {"g4b": e2e_view["rounds"][0]["candidates"][0]},
            {"g4b": "d_g4b"},
            parent="d_g2a",
            incumbent_abs=e2e_abs["d_g2a"],
            abs_by_digest=e2e_abs,
            families_by_digest={"d_g4b": frozenset({"random_forest"})},
            err_corr_by_digest={"d_g4b": 0.903},
        )
        self.assertEqual(len(pts), 1)
        self.assertIn("b1", pts[0].tpl_crashes)
        e2e_isl = build_island_table(
            pts, incumbent_digest="d_g2a", incumbent_families=("gbdt",), incumbent_abs=e2e_abs["d_g2a"]
        )
        self.assertIsNone(e2e_isl["island_1"]["leader"])
        self.assertIsNone(e2e_isl["island_2"]["leader"])
        self.assertIsNone(select_stepping_stone_parent(pts))


class TestV21ModeBGPUDiscoveryGuidanceFixes(unittest.TestCase):
    """[P1] Requirement 4: GPU-native Mode B discovery guidance in discovery.py."""

    def test_08_mode_b_profile_and_task_profile_distinguish_pred_venv_cpu_vs_gpu_exclusive(self) -> None:
        frame = synthetic_frame(days=24, seed=23)
        task = synthetic_task(
            id="synth.gpu_ctrl@1",
            title="Private GPU Benchmark",
            dataset="private_gpu_ds",
            known_future_roles=("action",),
            probes=({"name": "act_pos", "column": "x", "delta": 1.0, "target": "y", "expected_sign": 1},),
        )
        bench = synthetic_bench(task, frame=frame)
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                model_acquire_enabled=True,
                model_device="auto",
            ),
        )
        fake_caps = _mock_gpu_capabilities(missing_ids=())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_root = root / "acq"
            acq_root.mkdir()
            traj = root / "traj"
            traj.mkdir()
            with gzip.open(traj / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write("")

            # 1) Clean state (no acquired models yet): check structured profile & strict zero-brand neutrality
            with (
                patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps),
                patch("ecogym.episodes.models.acquire.acquired_models_root", return_value=acq_root),
            ):
                prof = _mode_b_training_profile(ctx)
                self.assertIsNotNone(prof)
                assert prof is not None
                tier = prof["execution_tier_guidance"]
                self.assertEqual(set(tier["pred_venv_native_cpu_gbdts"]), {"lightgbm", "xgboost"})
                for gpu_op in (
                    "realmlp",
                    "tabm",
                    "dlinear_revin",
                    "timexer_revin",
                    "patchtst_revin",
                    "itransformer_revin",
                    "mirnn_masked",
                    "nsm_ude_pulse",
                ):
                    self.assertIn(gpu_op, tier["gpu_exclusive_trainers"])
                ready_by_id = {t["id"]: t for t in prof["ready_builtin_trainers"]}
                self.assertEqual(ready_by_id["realmlp"]["backend"], "pytabkit")
                self.assertEqual(ready_by_id["realmlp"]["execution_tier"], "gpu_exclusive")
                self.assertEqual(ready_by_id["lightgbm"]["execution_tier"], "pred_venv_native_cpu")
                self.assertIn("PRED_VENV", tier["ipc_warning"])
                self.assertIn("lightgbm", tier["ipc_warning"])
                self.assertIn("batched", tier["batched_gpu_pattern"].lower())
                self.assertIn("g_control_blind", tier["causal_residual_decomposition"])

                captured: dict[str, str] = {}

                def fake_agent(**kwargs: Any) -> Session:
                    captured["profile"] = (kwargs["root"] / "work" / "TASK_PROFILE.md").read_text(encoding="utf-8")
                    return Session("finished", 0, False, 1, 10, 10, 0, 0, 0, 0, "done", {}, {})

                discover_methods(
                    root=root / "disc1",
                    trajectory=traj,
                    runtime=None,
                    settings=EvolverSettings(minutes=4, tokens=400),
                    tasks=[task],
                    benches={task.id: bench},
                    limits=Limits(),
                    started=clock.now(),
                    cancel=None,
                    observe_search=Mock(),
                    make_gateway_fn=lambda *a, **kw: Mock(),
                    run_agent_fn=fake_agent,
                    model_context=ctx,
                )

            md = captured["profile"]
            self.assertIn("PRED_VENV", md)
            self.assertIn("GPU 独占", md)
            self.assertIn("`realmlp`", md)
            self.assertIn("pytabkit", md)
            self.assertIn("`tabm`", md)
            self.assertIn("`dlinear_revin`", md)
            self.assertIn("`timexer_revin`", md)
            self.assertIn("`patchtst_revin`", md)
            self.assertIn("`itransformer_revin`", md)
            self.assertIn("`mirnn_masked`", md)
            self.assertIn("`nsm_ude_pulse`", md)
            self.assertIn("严禁把 CPU", md)
            self.assertIn("Causal-Residual Decomposition", md)
            self.assertIn("g_control_blind(hist, env_fut)", md)
            self.assertIn("predict_tabular_batch", md)
            # Zero hardcoded pretrained brand bias before any dynamic acquisition!
            low_md = md.lower()
            for bad in FORBIDDEN_BRAND_TOKENS:
                self.assertNotIn(bad, low_md, f"Hardcoded brand token {bad!r} leaked into TASK_PROFILE.md")

            # 2) Once an open-weight foundation model IS dynamically acquired, it is dynamically surfaced as
            #    a ready GPU-exclusive model in both profile JSON and TASK_PROFILE.md!
            reg = AcquiredResourceRegistry(acq_root)
            reg.record_model(
                repo_id="amazon/chronos-2",
                revision="main",
                local_path=acq_root / "amazon--chronos-2",
                files_count=4,
                size_bytes=123456,
            )
            with (
                patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps),
                patch("ecogym.episodes.models.acquire.acquired_models_root", return_value=acq_root),
            ):
                prof_acq = _mode_b_training_profile(ctx)
                assert prof_acq is not None
                self.assertIn("amazon/chronos-2", prof_acq["execution_tier_guidance"]["acquired_gpu_models"])

                captured_acq: dict[str, str] = {}

                def fake_agent_acq(**kwargs: Any) -> Session:
                    captured_acq["profile"] = (kwargs["root"] / "work" / "TASK_PROFILE.md").read_text(encoding="utf-8")
                    return Session("finished", 0, False, 1, 10, 10, 0, 0, 0, 0, "done", {}, {})

                discover_methods(
                    root=root / "disc2",
                    trajectory=traj,
                    runtime=None,
                    settings=EvolverSettings(minutes=4, tokens=400),
                    tasks=[task],
                    benches={task.id: bench},
                    limits=Limits(),
                    started=clock.now(),
                    cancel=None,
                    observe_search=Mock(),
                    make_gateway_fn=lambda *a, **kw: Mock(),
                    run_agent_fn=fake_agent_acq,
                    model_context=ctx,
                )
            self.assertIn("已获取 GPU 独占开源预训练基座权重", captured_acq["profile"])
            self.assertIn("`amazon/chronos-2`", captured_acq["profile"])
            # JSON block remains strictly valid
            json_body = captured_acq["profile"].split("\n\n", 2)[1]
            parsed = json.loads(json_body)
            tier_acq = parsed[0]["autonomous_self_training"]["execution_tier_guidance"]
            self.assertIn("amazon/chronos-2", tier_acq["acquired_gpu_models"])


if __name__ == "__main__":
    unittest.main()
