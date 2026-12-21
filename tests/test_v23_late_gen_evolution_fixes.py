"""V23 late-generation evolution fixes: pareto, ensemble, relay, loop, and discovery regressions.

Covers all 8 confirmed bottlenecks from ~18h audits (#244, #245, #246, #247):
1. pareto.crossover_pairs: exclude incumbent/ancestors/tried_pairs & require above-incumbent niche wins.
2. pareto.clade_progress/_clade_exhaustion/build_island_table: stop hole-climbing clades & degraded Island 1 leaders.
3. ensemble.version_diversity: prioritize full-task & incumbent-competitive pairs over stale partial-task relics.
4. pareto.extract_model_families/unused_ml_families/operator_schedule_section:
   artifact_family_map resolution & no standalone_artifact blacklisting.
5. pareto.operator_schedule_section: autonomous Mode B standalone ablation & stagnation GPU/acquired-resource nudge.
6. relay._robust_norm_from_deltas/select_finalists: raw 0.5x tail penalty & single-stage h2h_champion guard.
7. loop._episode_healthy_for_reuse/_pool_incumbent_entries/relay_no_viable_candidate & relay R=1 kept_start variance.
8. discovery.py: align train_standalone_model(trainer_or_script=...) & valid trainers object schema.
"""

from __future__ import annotations

import gzip
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import numpy as np

from ecogym.episodes.agent import Session
from ecogym.episodes.judge import Limits, file_digest, save_predictions
from ecogym.episodes.models import ALL_MODEL_TOOLS, ModelToolsConfig, ModelToolsContext
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.beam import select_top_k_frontier
from ecogym.evolution.discovery import (
    _mode_b_training_profile,
    discover_methods,
    method_guidance,
)
from ecogym.evolution.ensemble import version_diversity
from ecogym.evolution.evolver import EvolverSettings
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    State,
    _episode_healthy_for_reuse,
    _relay_elite_candidates_for_frontier,
)
from ecogym.evolution.pareto import (
    ArchivePoint,
    _clade_exhaustion,
    build_island_table,
    clade_progress,
    crossover_pairs,
    extract_absolute_scores,
    extract_model_families,
    extract_points,
    operator_schedule_section,
    unused_ml_families,
)
from ecogym.evolution.relay import (
    _relay_tail_loss_rejected,
    _robust_norm_from_deltas,
    select_finalists,
)
from ecogym.harness import Harness
from ecogym.kernel import clock
from ecogym.solvers import Genome
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

_RUN3_ENV = os.environ.get("ECOGYM_V23_RUN3_AUDIT", "").strip()
_RUN1_ENV = os.environ.get("ECOGYM_V23_RUN1_AUDIT", "").strip()
RUN3_AUDIT_PATH = Path(_RUN3_ENV) if _RUN3_ENV else None
RUN1_AUDIT_PATH = Path(_RUN1_ENV) if _RUN1_ENV else None


def _eval_with_score(stage: Any, target_score: float, *, noise_seed: int = 0) -> Evaluation:
    """Create a deterministic Evaluation with exact skill ~= ``target_score`` and controlled error correlation."""
    obs = np.asarray(stage.observed, dtype=np.float64)
    baseline = np.asarray(stage.baseline, dtype=np.float64)
    base_err = obs - baseline
    scale = max(0.0, 1.0 - float(target_score))
    if noise_seed == 0:
        pred = obs - scale * base_err
    else:
        rng = np.random.default_rng(noise_seed)
        pert = rng.standard_normal(obs.shape)
        out_err = np.zeros_like(base_err)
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
            err_c = scale * (0.65 * b + np.sqrt(1.0 - 0.65**2) * p)
            out_err[ci, mask] = err_c
        pred = obs - out_err
    return Evaluation(
        Genome(f"v23-test-{noise_seed}", {}),
        stage,
        pred,
        np.zeros(len(stage.cells), dtype=int),
    )


class TestV23LateGenEvolutionFixes(unittest.TestCase):
    """Regression & replay tests for all V23 late-generation evolution/relay/pareto/ensemble/loop/discovery fixes."""

    # ------------------------------------------------------------------
    # 1. #244 P1 #1: crossover_pairs fake cross-gen synergy & stale pair lock-in
    # ------------------------------------------------------------------
    def test_01_crossover_pairs_excludes_incumbent_ancestors_tried_and_fake_hole_synergy(self) -> None:
        inc_abs = {
            "score": 0.2940,
            "tasks": {"b1": 0.2187, "b1_ood": 0.2715, "b2": 0.3197, "b2_ood": 0.3659},
            "horizons": {1: 0.2477, 2: 0.3162, 3: 0.3180},
            "groups": {"B1": 0.2451, "B2": 0.3428},
        }
        # Exact Run #3 scenario: g4a has a -0.0171 hole on b1; g7b is BELOW incumbent on b1 (0.2184 < 0.2187)
        g5b_anc = ArchivePoint(
            label="g5b", digest="d_g5b", generation=5, parent="d_g2a", status="adopted",
            delta=-0.0012, effective_delta=-0.0012, win_share=0.25, abs_score=0.2927,
            horizons={1: -0.0017, 2: -0.0016, 3: -0.0005}, groups={"B1": -0.0018, "B2": -0.0006},
            tasks={"b1": -0.0019, "b1_ood": -0.0017, "b2": -0.0023, "b2_ood": 0.0010},
            abs_horizons={1: 0.2460, 2: 0.3146, 3: 0.3175}, abs_groups={"B1": 0.2433, "B2": 0.3422},
            abs_tasks={"b1": 0.2168, "b1_ood": 0.2698, "b2": 0.3174, "b2_ood": 0.3669},
        )
        g6b_inc = ArchivePoint(
            label="g6b", digest="d_g6b", generation=6, parent="d_g5b", status="adopted",
            delta=0.0, effective_delta=0.0, win_share=0.0, abs_score=0.2940,
            horizons={1: 0.0, 2: 0.0, 3: 0.0}, groups={"B1": 0.0, "B2": 0.0},
            tasks={"b1": 0.0, "b1_ood": 0.0, "b2": 0.0, "b2_ood": 0.0},
            abs_horizons={1: 0.2477, 2: 0.3162, 3: 0.3180}, abs_groups={"B1": 0.2451, "B2": 0.3428},
            abs_tasks={"b1": 0.2187, "b1_ood": 0.2715, "b2": 0.3197, "b2_ood": 0.3659},
        )
        g4a = ArchivePoint(
            label="g4a", digest="d_g4a", generation=4, parent="d_g2a", status="not_adopted",
            delta=-0.0059, effective_delta=-0.0059, win_share=0.25, abs_score=0.2881,
            horizons={1: 0.0029, 2: -0.0064, 3: -0.0142}, groups={"B1": -0.0027, "B2": -0.0090},
            tasks={"b1": -0.0171, "b1_ood": 0.0117, "b2": -0.0069, "b2_ood": -0.0111},
            abs_horizons={1: 0.2506, 2: 0.3098, 3: 0.3038}, abs_groups={"B1": 0.2424, "B2": 0.3338},
            abs_tasks={"b1": 0.2016, "b1_ood": 0.2832, "b2": 0.3128, "b2_ood": 0.3548},
        )
        # g7b beats inc on NOTHING except a tiny +0.0005 noise on b2; on b1 it is 0.2184 < 0.2187!
        g7b_sub_inc = ArchivePoint(
            label="g7b", digest="d_g7b", generation=7, parent="d_g6b", status="not_adopted",
            delta=-0.0009, effective_delta=-0.0009, win_share=0.25, abs_score=0.2931,
            horizons={1: -0.0005, 2: -0.0004, 3: -0.0018}, groups={"B1": -0.0010, "B2": -0.0008},
            tasks={"b1": -0.0003, "b1_ood": -0.0017, "b2": 0.0005, "b2_ood": -0.0021},
            abs_horizons={1: 0.2472, 2: 0.3158, 3: 0.3162}, abs_groups={"B1": 0.2441, "B2": 0.3420},
            abs_tasks={"b1": 0.2184, "b1_ood": 0.2698, "b2": 0.3202, "b2_ood": 0.3638},
        )
        # Genuine complementary top-tier candidates above incumbent on distinct niches:
        g8a = ArchivePoint(
            label="g8a", digest="d_g8a", generation=8, parent="d_g6b", status="not_adopted",
            delta=0.0008, effective_delta=0.0008, win_share=0.75, abs_score=0.2948,
            horizons={1: 0.0004, 2: 0.0009, 3: 0.0011}, groups={"B1": 0.0029, "B2": -0.0013},
            tasks={"b1": 0.0016, "b1_ood": 0.0042, "b2": -0.0033, "b2_ood": 0.0008},
            abs_horizons={1: 0.2481, 2: 0.3171, 3: 0.3191}, abs_groups={"B1": 0.2480, "B2": 0.3415},
            abs_tasks={"b1": 0.2203, "b1_ood": 0.2757, "b2": 0.3164, "b2_ood": 0.3667},
        )
        g9a = ArchivePoint(
            label="g9a", digest="d_g9a", generation=9, parent="d_g6b", status="not_adopted",
            delta=0.0012, effective_delta=0.0012, win_share=0.50, abs_score=0.2951,
            horizons={1: 0.0058, 2: 0.0006, 3: -0.0030}, groups={"B1": 0.0016, "B2": 0.0008},
            tasks={"b1": -0.0014, "b1_ood": 0.0046, "b2": 0.0032, "b2_ood": -0.0017},
            abs_horizons={1: 0.2535, 2: 0.3168, 3: 0.3150}, abs_groups={"B1": 0.2467, "B2": 0.3436},
            abs_tasks={"b1": 0.2173, "b1_ood": 0.2761, "b2": 0.3229, "b2_ood": 0.3642},
        )

        # (a) g4a x g7b_sub_inc alone produces ZERO pairs because g7b fails to beat incumbent on b1 (0.2184 < 0.2187)!
        self.assertEqual(
            crossover_pairs(
                [g4a, g7b_sub_inc],
                incumbent_abs=inc_abs,
                incumbent_digest="d_g6b",
                ancestor_digests={"d_g5b"},
            ),
            [],
        )

        # (b) Incumbent g6b & ancestor g5b are excluded; genuine g8a x g9a wins #1!
        pairs = crossover_pairs(
            [g5b_anc, g6b_inc, g4a, g7b_sub_inc, g8a, g9a],
            incumbent_abs=inc_abs,
            incumbent_digest="d_g6b",
            ancestor_digests={"d_g5b", "d_g2a"},
        )
        self.assertTrue(pairs)
        for p in pairs:
            self.assertNotIn("d_g6b", (p["a_digest"], p["b_digest"]))
            self.assertNotIn("d_g5b", (p["a_digest"], p["b_digest"]))
        self.assertEqual({pairs[0]["a"], pairs[0]["b"]}, {"g8a", "g9a"})

        # (c) tried_pairs excludes already-tried pairs (unordered by digest or label)
        pairs_after_try = crossover_pairs(
            [g5b_anc, g6b_inc, g4a, g7b_sub_inc, g8a, g9a],
            incumbent_abs=inc_abs,
            incumbent_digest="d_g6b",
            ancestor_digests={"d_g5b", "d_g2a"},
            tried_pairs=[("d_g9a", "d_g8a")],
        )
        for p in pairs_after_try:
            self.assertNotEqual({p["a_digest"], p["b_digest"]}, {"d_g8a", "d_g9a"})

        # (d) Direct replay against Run #3 evolution_detail.json (G6-G10) if available on disk
        if RUN3_AUDIT_PATH is not None and RUN3_AUDIT_PATH.is_file():
            r3 = json.loads(RUN3_AUDIT_PATH.read_text(encoding="utf-8"))
            task_groups = {
                "microcosm.b1.control@2": "microcosm_algae_b1_2026_v2_disjoint",
                "microcosm.b1.control@2:B1_OOD_A": "microcosm_algae_b1_2026_v2_disjoint",
                "microcosm.b2.control@2": "microcosm_algae_b2_2026_v2_disjoint",
                "microcosm.b2.control@2:B2_OOD_A": "microcosm_algae_b2_2026_v2_disjoint",
            }
            for upto_gen in (7, 8, 9, 10):
                sub_rounds = [rd for rd in r3["rounds"] if int(rd.get("generation", 0)) <= upto_gen]
                inc = sub_rounds[-1].get("incumbent_after") or sub_rounds[-1].get("incumbent")
                ancestors = {rd.get("incumbent") for rd in sub_rounds if rd.get("incumbent")} - {inc}
                sub_view = {**r3, "incumbent": inc, "rounds": sub_rounds}
                abs_map = extract_absolute_scores(sub_view, task_groups=task_groups)
                inc_abs_r3 = abs_map.get(inc)
                by_label, digests = {}, {}
                for rd in sub_rounds:
                    g = rd.get("generation")
                    for c in rd.get("candidates") or ():
                        lbl = f"g{g}{c['name']}"
                        by_label[lbl] = {**c, "generation": g}
                        digests[lbl] = c["digest"]
                pts = extract_points(
                    by_label, digests, parent=inc, cross_generation=True,
                    incumbent_abs=inc_abs_r3, abs_by_digest=abs_map, task_groups=task_groups,
                )
                tried = [(digests["g4a"], digests["g7b"])] if upto_gen >= 8 else []
                r3_pairs = crossover_pairs(
                    pts,
                    incumbent_abs=inc_abs_r3,
                    incumbent_digest=inc,
                    ancestor_digests=ancestors,
                    tried_pairs=tried,
                )
                if r3_pairs:
                    self.assertNotEqual(
                        {r3_pairs[0]["a"], r3_pairs[0]["b"]},
                        {"g4a", "g7b"},
                        f"G{upto_gen} must not lock #1 onto stale g4a x g7b",
                    )
                    for p in r3_pairs:
                        self.assertNotIn(inc, (p["a_digest"], p["b_digest"]))
                if upto_gen == 9:
                    self.assertEqual({r3_pairs[0]["a"], r3_pairs[0]["b"]}, {"g8a", "g9a"})

    # ------------------------------------------------------------------
    # 2. #244 P1 #2: Hole-Climbing Immortal Clade + Island 1 degraded parents
    # ------------------------------------------------------------------
    def test_02_hole_climbing_immortal_clade_exhaustion_and_island1_suppression(self) -> None:
        # Exact Run #3 g8b (0.2895, -0.0044) -> g9b (0.2922, -0.0017) -> g10b (0.2872, -0.0075)
        # plus 10 more negative children
        rounds: list[dict[str, Any]] = [
            {
                "generation": 8,
                "incumbent": "d_g6b",
                "finished": True,
                "candidates": [{
                    "name": "b", "digest": "d_g8b", "parent": "d_g6b",
                    "base": {"label": "g4a", "digest": "d_g4a"},
                    "status": "not_adopted",
                    "decision": {
                        "adopted": False, "delta": -0.0044,
                        "tasks": [{"task": "t0", "candidate": 0.2895, "incumbent": 0.2940, "delta": -0.0044}],
                    },
                }],
                "episodes": [],
            },
            {
                "generation": 9,
                "incumbent": "d_g6b",
                "finished": True,
                "candidates": [{
                    "name": "b", "digest": "d_g9b", "parent": "d_g6b",
                    "base": {"label": "g8b", "digest": "d_g8b"},
                    "status": "not_adopted",
                    "decision": {
                        "adopted": False, "delta": -0.0017,
                        "tasks": [{"task": "t0", "candidate": 0.2922, "incumbent": 0.2940, "delta": -0.0017}],
                    },
                }],
                "episodes": [],
            },
            {
                "generation": 10,
                "incumbent": "d_g6b",
                "finished": True,
                "candidates": [{
                    "name": "b", "digest": "d_g10b", "parent": "d_g6b",
                    "base": {"label": "g8b", "digest": "d_g8b"},
                    "status": "not_adopted",
                    "decision": {
                        "adopted": False, "delta": -0.0075,
                        "tasks": [{"task": "t0", "candidate": 0.2872, "incumbent": 0.2940, "delta": -0.0075}],
                    },
                }],
                "episodes": [],
            },
        ]
        view_10 = {"incumbent": "d_g6b", "rounds": rounds}
        abs_10 = extract_absolute_scores(view_10)
        cp_10 = clade_progress(view_10, abs_by_digest=abs_10)

        self.assertEqual(cp_10["d_g8b"]["children"], 2)
        self.assertEqual(cp_10["d_g8b"]["incumbent_beating"], 0)
        self.assertTrue(cp_10["d_g8b"]["sub_incumbent"])
        self.assertTrue(cp_10["d_g8b"]["latest_failed_to_improve"])
        self.assertTrue(cp_10["d_g8b"]["stagnant"])
        ch, stag, exh = _clade_exhaustion("d_g8b", {"d_g8b": 2}, cp_10, eff_delta=-0.0044)
        self.assertEqual((ch, stag, exh), (2, True, True))

        # Even after 12 simulated children (1 hole-climbing +0.0027, 11 negative, 0 beating inc) -> STILL exhausted!
        rounds_12 = list(rounds)
        for k in range(11, 21):
            rounds_12.append({
                "generation": k,
                "incumbent": "d_g6b",
                "finished": True,
                "candidates": [{
                    "name": "b", "digest": f"d_g{k}b", "parent": "d_g6b",
                    "base": {"label": "g8b", "digest": "d_g8b"},
                    "status": "not_adopted",
                    "decision": {
                        "adopted": False, "delta": -0.006,
                        "tasks": [{"task": "t0", "candidate": 0.2880, "incumbent": 0.2940, "delta": -0.006}],
                    },
                }],
                "episodes": [],
            })
        view_12 = {"incumbent": "d_g6b", "rounds": rounds_12}
        cp_12 = clade_progress(view_12)
        self.assertEqual(cp_12["d_g8b"]["children"], 12)
        self.assertTrue(cp_12["d_g8b"]["stagnant"])
        self.assertEqual(_clade_exhaustion("d_g8b", {"d_g8b": 12}, cp_12, eff_delta=-0.0044), (12, True, True))

        # Meanwhile, a sub-incumbent parent whose descendant ACTUALLY beat incumbent is NOT hole-climbing exhausted
        view_breakthrough = {
            "incumbent": "d_g6b",
            "rounds": [
                rounds[0],
                {
                    "generation": 9,
                    "incumbent": "d_g6b",
                    "finished": True,
                    "candidates": [{
                        "name": "b", "digest": "d_g9_win", "parent": "d_g6b",
                        "base": {"label": "g8b", "digest": "d_g8b"},
                        "status": "not_adopted",
                        "decision": {
                            "adopted": False, "delta": 0.0020,
                            "tasks": [{"task": "t0", "candidate": 0.2960, "incumbent": 0.2940, "delta": 0.0020}],
                        },
                    }],
                    "episodes": [],
                },
                {
                    "generation": 10,
                    "incumbent": "d_g6b",
                    "finished": True,
                    "candidates": [{
                        "name": "b", "digest": "d_g10_win", "parent": "d_g6b",
                        "base": {"label": "g8b", "digest": "d_g8b"},
                        "status": "not_adopted",
                        "decision": {
                            "adopted": False, "delta": 0.0030,
                            "tasks": [{"task": "t0", "candidate": 0.2970, "incumbent": 0.2940, "delta": 0.0030}],
                        },
                    }],
                    "episodes": [],
                },
            ],
        }
        cp_bt = clade_progress(view_breakthrough)
        self.assertEqual(cp_bt["d_g8b"]["incumbent_beating"], 2)
        self.assertFalse(cp_bt["d_g8b"]["stagnant"])
        self.assertEqual(_clade_exhaustion("d_g8b", {"d_g8b": 2}, cp_bt, eff_delta=-0.0044), (2, False, False))

        # Island 1:
        # (i) parent g8b (0.2895, err_corr=0.979) suppressed by dominating non-crashed descendant g9b (0.2922);
        # (ii) noisy degraded g10b (0.2872, err_corr=0.982) MUST NOT beat higher-scoring g9b (0.2922, err_corr=0.985)!
        pt_g8b = ArchivePoint(
            label="g8b", digest="d_g8b", generation=8, parent="d_g6b", base="d_g4a",
            delta=-0.0044, effective_delta=-0.0044, win_share=0.25, abs_score=0.2895,
            horizons={1: 0.0086, 3: -0.0161}, groups={}, status="not_adopted",
            families=frozenset({"gbdt", "linear_ridge"}), err_corr=0.979,
        )
        pt_g9b = ArchivePoint(
            label="g9b", digest="d_g9b", generation=9, parent="d_g6b", base="d_g8b",
            delta=-0.0017, effective_delta=-0.0017, win_share=0.25, abs_score=0.2922,
            horizons={1: 0.0089, 3: -0.0115}, groups={}, status="not_adopted",
            families=frozenset({"gbdt", "linear_ridge"}), err_corr=0.985,
        )
        pt_g10b = ArchivePoint(
            label="g10b", digest="d_g10b", generation=10, parent="d_g6b", base="d_g8b",
            delta=-0.0075, effective_delta=-0.0075, win_share=0.25, abs_score=0.2872,
            horizons={1: 0.0037, 3: -0.0168}, groups={}, status="not_adopted",
            families=frozenset({"gbdt", "linear_ridge"}), err_corr=0.982,
        )
        # After G9 (even with children_counts={"d_g8b": 1}, clade not yet >=2): g8b is STILL suppressed by g9b!
        isl_g9 = build_island_table(
            [pt_g8b, pt_g9b],
            incumbent_digest="d_g6b",
            incumbent_families=("gbdt", "linear_ridge"),
            incumbent_abs={"score": 0.2940},
            children_counts={"d_g8b": 1},
            clade_stats={
                "d_g8b": {
                    "children": 1, "positive": 1, "max_gain": 0.0027,
                    "descendants": ["d_g9b"], "stagnant": False,
                },
            },
        )
        self.assertEqual(isl_g9["island_1"]["leader"]["label"], "g9b")
        self.assertIn("g8b", isl_g9["island_1"]["evicted"])

        # After G10: g9b (0.2922, err_corr=0.985) beats noisier degraded g10b (0.2872, err_corr=0.982)!
        isl_g10 = build_island_table(
            [pt_g8b, pt_g9b, pt_g10b],
            incumbent_digest="d_g6b",
            incumbent_families=("gbdt", "linear_ridge"),
            incumbent_abs={"score": 0.2940},
            children_counts={"d_g8b": 2},
            clade_stats=cp_10,
        )
        self.assertEqual(isl_g10["island_1"]["leader"]["label"], "g9b")
        self.assertNotIn("g8b", [m["label"] for m in isl_g10["island_1"]["members"]])

        # Direct Run #3 G10 audit replay if available on disk
        if RUN3_AUDIT_PATH is not None and RUN3_AUDIT_PATH.is_file():
            r3 = json.loads(RUN3_AUDIT_PATH.read_text(encoding="utf-8"))
            cp_r3 = clade_progress(r3)
            g8b_dig = next(
                c["digest"]
                for rd in r3["rounds"]
                if rd["generation"] == 8
                for c in rd["candidates"]
                if c["name"] == "b"
            )
            self.assertTrue(cp_r3[g8b_dig]["stagnant"])
            self.assertEqual(cp_r3[g8b_dig]["incumbent_beating"], 0)
            self.assertTrue(_clade_exhaustion(g8b_dig, {g8b_dig: 2}, cp_r3, eff_delta=-0.0044)[2])

    # ------------------------------------------------------------------
    # 3. #244 P2 #3: ensemble.py pairwise ranking vs partial-task low-score relics
    # ------------------------------------------------------------------
    def test_03_ensemble_version_diversity_prioritizes_full_tasks_and_competitive_blend_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            benches: dict[str, Any] = {}
            task_ids = [f"mc.t{i}@2" for i in range(4)]
            for idx, tid in enumerate(task_ids):
                task = synthetic_task(id=tid, dataset="mc")
                benches[tid] = synthetic_bench(task, frame=synthetic_frame(days=24, seed=10 + idx))

            def _save(name: str, tid: str, score: float, noise_seed: int) -> tuple[str, str]:
                ev = _eval_with_score(benches[tid].stage("model_selection"), score, noise_seed=noise_seed)
                p = root / f"{name}_{tid.replace(':', '_')}.npz"
                save_predictions(p, benches[tid], ev)
                return str(p), file_digest(p)

            episodes_g2: list[dict[str, Any]] = []
            episodes_g9: list[dict[str, Any]] = []
            # g2b relic: only 3/4 tasks, low score 0.15 (< inc 0.294 - 0.015), high orthogonal noise -> big blend_gain!
            for idx, tid in enumerate(task_ids[:3]):
                p, d = _save("g2b", tid, 0.15, noise_seed=100 + idx)
                episodes_g2.append({
                    "episode": f"ep:g2b:{idx}", "harness": "d_g2b", "role": "candidate",
                    "candidate": "b", "task": tid, "status": "finished", "score_status": "ok",
                    "score": 0.15, "fast_track": True, "predictions": p, "predictions_digest": d,
                })
            # Top-tier incumbent g6b, g8a, g9a on ALL 4/4 tasks near 0.294-0.295
            for idx, tid in enumerate(task_ids):
                for lbl, dig, sc, seed in (
                    ("g6b", "d_g6b", 0.294, 0),
                    ("g8a", "d_g8a", 0.295, 200 + idx),
                    ("g9a", "d_g9a", 0.295, 300 + idx),
                ):
                    p, d = _save(lbl, tid, sc, noise_seed=seed)
                    episodes_g9.append({
                        "episode": f"ep:{lbl}:{idx}", "harness": dig,
                        "role": "incumbent" if dig == "d_g6b" else "candidate",
                        "candidate": None if dig == "d_g6b" else lbl[-1],
                        "task": tid, "status": "finished", "score_status": "ok",
                        "score": sc, "fast_track": True, "predictions": p, "predictions_digest": d,
                    })
            # Also add two full-task (4/4) stale low-score relics d_low1 & d_low2 (score 0.05, orthogonal to each other
            # so their 50/50 blend has HUGE blend_gain > +0.10 YET blend_score << inc 0.294 - 0.015!)
            for idx, tid in enumerate(task_ids):
                for lbl, dig, sc, seed in (
                    ("low1", "d_low1", 0.05, 400 + idx),
                    ("low2", "d_low2", 0.05, 500 + idx),
                ):
                    p, d = _save(lbl, tid, sc, noise_seed=seed)
                    episodes_g2.append({
                        "episode": f"ep:{lbl}:{idx}", "harness": dig, "role": "candidate",
                        "candidate": "a", "task": tid, "status": "finished", "score_status": "ok",
                        "score": sc, "fast_track": True, "predictions": p, "predictions_digest": d,
                    })

            view = {
                "incumbent": "d_g6b",
                "seed": {"digest": "d_seed"},
                "rounds": [
                    {
                        "generation": 2, "incumbent": "d_seed", "finished": True,
                        "episodes": episodes_g2, "candidates": [],
                    },
                    {
                        "generation": 9, "incumbent": "d_g6b", "finished": True,
                        "episodes": episodes_g9, "candidates": [],
                    },
                ],
            }
            div_explicit = version_diversity(view, benches.__getitem__, incumbent="d_g6b", incumbent_score=0.294)
            div_inferred = version_diversity(view, benches.__getitem__, incumbent="d_g6b")

            for div in (div_explicit, div_inferred):
                pw = div["pairwise"]
                self.assertGreaterEqual(len(pw), 4)
                # Confirm the low-score relic pair actually has a sub-competitive blend_score (< inc - 0.015)
                low_pair = next(r for r in pw if {r["a_digest"], r["b_digest"]} == {"d_low1", "d_low2"})
                self.assertLess(low_pair["blend_score"], 0.294 - 0.015)
                # Top 3 pairs MUST all be full-task (4/4) competitive pairs (>= inc - 0.015),
                # NEVER polluted by 3/4 partial d_g2b or sub-competitive d_low1 x d_low2!
                top3 = pw[:3]
                for row in top3:
                    self.assertEqual(row["tasks"], 4)
                    self.assertGreaterEqual(row["blend_score"], 0.294 - 0.015)
                    self.assertNotIn("d_g2b", (row["a_digest"], row["b_digest"]))
                    self.assertNotEqual({row["a_digest"], row["b_digest"]}, {"d_low1", "d_low2"})
                # Partial-task (3/4) pairs always sort after full-task (4/4) pairs
                task_counts = [row["tasks"] for row in pw]
                self.assertEqual(task_counts, sorted(task_counts, reverse=True))

    # ------------------------------------------------------------------
    # 4. #247 P1 #1: Coarse standalone_artifact collapse & blacklisting
    # ------------------------------------------------------------------
    def test_04_extract_model_families_artifact_family_map_and_no_standalone_blacklist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "template"
            tpl.mkdir()
            art_dig = "bf0c4d62" + "a" * 56
            (tpl / "model_tools.json").write_text(
                json.dumps({
                    "schema": "ecogym.model-tools/1",
                    "artifacts": [{"alias": "timexer_v1", "digest": art_dig, "kind": "sequence_forecaster"}],
                }),
                encoding="utf-8",
            )
            (tpl / "predictor.py").write_text(
                "import ecogym_models as em\n"
                "def predict_step(h):\n"
                "    return em.predict_artifact('timexer_v1', h)\n",
                encoding="utf-8",
            )

            # With artifact_family_map -> resolves to concrete 'deep_ts' and does NOT emit 'standalone_artifact'
            fams_resolved = extract_model_families(
                tpl, require_used=True, artifact_family_map={art_dig: "deep_ts"}
            )
            self.assertIn("deep_ts", fams_resolved)
            self.assertNotIn("standalone_artifact", fams_resolved)

            # Also resolves trainer ID values (e.g. 'tabm' -> 'deep_tabular') and prefix/case-insensitive digests
            fams_trainer_val = extract_model_families(
                tpl, artifact_family_map={art_dig.upper(): "tabm"}
            )
            self.assertIn("deep_tabular", fams_trainer_val)
            self.assertNotIn("standalone_artifact", fams_trainer_val)

            # Backward compatibility: without artifact_family_map, unresolved artifact still reports standalone_artifact
            fams_fallback = extract_model_families(tpl)
            self.assertIn("standalone_artifact", fams_fallback)

        # unused_ml_families: generic 'standalone_artifact' MUST NEVER suppress train_standalone_model hint
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
            ),
        )
        hints_after_art = unused_ml_families(used_families={"standalone_artifact", "deep_ts"}, model_context=ctx)
        self.assertTrue(any("train_standalone_model" in h for h in hints_after_art))
        self.assertTrue(any("tabm" in h or "deep_tabular" in h or "深度表格" in h for h in hints_after_art))

        # operator_schedule_section: 'standalone_artifact' MUST NEVER appear in blacklist or Clean-Slate ban
        op_md = operator_schedule_section(
            ["a", "b"],
            generation=5,
            clean_slate_slots={"b"},
            incumbent_families=("gbdt",),
            used_families=("gbdt", "standalone_artifact"),
            saturated_families=("gbdt", "standalone_artifact"),
            mode_b=True,
            mode_b_pretrained=False,
            mode_b_training=True,
        )
        self.assertNotIn("`standalone_artifact`", op_md)
        self.assertIn("`gbdt`", op_md)

    # ------------------------------------------------------------------
    # 5. #247 P1 #2: Autonomous Mode B operator_schedule_section dead code
    # ------------------------------------------------------------------
    def test_05_operator_schedule_section_autonomous_mode_b_ablation_and_stagnation_nudge(self) -> None:
        # Autonomous Mode B (mode_b_pretrained=False, mode_b_training=True, artifacts==0, gen=2):
        # need_standalone_ablation MUST fire, with ZERO pretrained brand leaks!
        sched_auto_g2 = operator_schedule_section(
            ["a", "b"],
            generation=2,
            is_seed_start=False,
            incumbent_families=("gbdt", "linear_ridge"),
            used_families=("gbdt", "linear_ridge"),
            mode_b=True,
            mode_b_pretrained=False,
            mode_b_training=True,
            model_artifact_count=0,
            stagnant_rounds=0,
        )
        self.assertIn("artifacts == 0", sched_auto_g2)
        self.assertIn("train_standalone_model", sched_auto_g2)
        for brand in ("chronos3_cov", "timesfm25", "tabpfn_v2", "tabicl_v2"):
            self.assertNotIn(brand, sched_auto_g2)

        # Also activates even if legacy caller passes mode_b=False, mode_b_training=True!
        sched_legacy_auto = operator_schedule_section(
            ["a", "b"],
            generation=2,
            mode_b=False,
            mode_b_training=True,
            model_artifact_count=0,
        )
        self.assertIn("artifacts == 0", sched_legacy_auto)

        # Stagnation nudge toward untouched_gpu_families & unused_acquired when stagnant_rounds >= 1
        sched_stag = operator_schedule_section(
            ["a", "b"],
            generation=8,
            incumbent_families=("gbdt", "linear_ridge", "random_forest"),
            used_families=("gbdt", "linear_ridge", "random_forest", "deep_ts"),
            saturated_families=("gbdt", "linear_ridge", "random_forest"),
            mode_b=True,
            mode_b_pretrained=False,
            mode_b_training=True,
            model_artifact_count=1,
            stagnant_rounds=2,
            untouched_gpu_families=["deep_tabular", "sciml_neural"],
            unused_acquired=["NX-AI/TiRex-2", "neuralforecast==3.4.1"],
        )
        self.assertIn("停滞破局 GPU / 已获取资源探索建议", sched_stag)
        self.assertIn("`deep_tabular`", sched_stag)
        self.assertIn("`sciml_neural`", sched_stag)
        self.assertIn("`NX-AI/TiRex-2`", sched_stag)
        self.assertIn("`neuralforecast==3.4.1`", sched_stag)

        # Mode A (mode_b=False, mode_b_training omitted or False): ZERO Mode B text or ablation nudges
        sched_mode_a = operator_schedule_section(
            ["a", "b"],
            generation=2,
            mode_b=False,
            model_artifact_count=0,
            stagnant_rounds=2,
        )
        self.assertNotIn("artifacts == 0", sched_mode_a)
        self.assertNotIn("Mode B", sched_mode_a)
        self.assertNotIn("停滞破局 GPU", sched_mode_a)

    # ------------------------------------------------------------------
    # 6. #245 P1 #1: relay _robust_norm_from_deltas 0.5x raw tail + h2h_champion guard
    # ------------------------------------------------------------------
    def test_06_relay_robust_norm_half_raw_tail_and_h2h_champion_carried_leader_guard(self) -> None:
        # Direct _robust_norm_from_deltas verification: raw 0.5x tail penalty instead of headroom-amplified 1.0x
        per_task = [0.061301, 0.02543, -0.056615, 0.074709]
        inc_vals = [0.299278, 0.190375, 0.40324, 0.152831]
        norm_per_task = [d / max(0.20, 1.0 - max(0.0, iv)) for d, iv in zip(per_task, inc_vals, strict=True)]
        r_g3r1c = _robust_norm_from_deltas(per_task, norm_per_task)
        assert r_g3r1c is not None
        self.assertGreater(r_g3r1c, 0.015)  # Was -0.0489 under buggy 1.0x headroom-amplified penalty!

        per_task_2b = [0.00991, 0.022167, 0.039516, -0.022054]
        norm_2b = [d / max(0.20, 1.0 - max(0.0, iv)) for d, iv in zip(per_task_2b, inc_vals, strict=True)]
        r_g3r2b = _robust_norm_from_deltas(per_task_2b, norm_2b)
        assert r_g3r2b is not None
        self.assertGreater(r_g3r1c, r_g3r2b)

        # Exact Run #1 Gen 3 relay stages replay: 8-task g3r1c MUST beat S2-only g3r2b!
        run1_g3_stages = [
            {
                "stage": 1,
                "tasks": ["MC_b1", "GH_cuc_DG", "MC_b2_OOD", "GH_tom_DG"],
                "candidates": [{"name": "r1c", "label": "g3r1c", "digest": "d_r1c", "behavior": "b_r1c"}],
                "ranking": [{
                    "name": "r1c", "label": "g3r1c", "digest": "d_r1c", "beats_incumbent": False,
                    "paired": 4, "better": 2, "total_tasks": 4, "mean_delta": 0.004421, "hl_delta": 0.004421,
                    "candidate_replicates": 1,
                    "task_deltas": [
                        {
                            "task": "MC_b1", "incumbent": 0.3430, "candidate": 0.3204,
                            "delta": -0.022593, "incumbent_sd": 0.0281, "candidate_replicates": 1,
                        },
                        {
                            "task": "GH_cuc_DG", "incumbent": 0.2220, "candidate": 0.2481,
                            "delta": 0.026086, "incumbent_sd": 0.0431, "candidate_replicates": 1,
                        },
                        {
                            "task": "MC_b2_OOD", "incumbent": 0.4080, "candidate": 0.3845,
                            "delta": -0.023453, "incumbent_sd": 0.0662, "candidate_replicates": 1,
                        },
                        {
                            "task": "GH_tom_DG", "incumbent": 0.1580, "candidate": 0.1957,
                            "delta": 0.037645, "incumbent_sd": 0.0778, "candidate_replicates": 1,
                        },
                    ],
                }],
            },
            {
                "stage": 2,
                "tasks": ["MC_b1_OOD", "GH_cuc", "MC_b2", "GH_tom"],
                "candidates": [
                    {
                        "name": "r2_lead", "label": "g3r1c", "digest": "d_r1c",
                        "behavior": "b_r1c", "carried_leader": True,
                    },
                    {"name": "r2b", "label": "g3r2b", "digest": "d_r2b", "behavior": "b_r2b"},
                ],
                "ranking": [
                    {
                        "name": "r2b", "label": "g3r2b", "digest": "d_r2b", "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.012385, "hl_delta": 0.012974,
                        "candidate_replicates": 1,
                        "task_deltas": [
                            {
                                "task": "MC_b1_OOD", "incumbent": 0.2993, "candidate": 0.3092,
                                "delta": 0.009910, "incumbent_sd": 0.0837, "candidate_replicates": 1,
                            },
                            {
                                "task": "GH_cuc", "incumbent": 0.1904, "candidate": 0.2125,
                                "delta": 0.022167, "incumbent_sd": 0.0211, "candidate_replicates": 1,
                            },
                            {
                                "task": "MC_b2", "incumbent": 0.4032, "candidate": 0.4428,
                                "delta": 0.039516, "incumbent_sd": 0.0608, "candidate_replicates": 1,
                            },
                            {
                                "task": "GH_tom", "incumbent": 0.1528, "candidate": 0.1308,
                                "delta": -0.022054, "incumbent_sd": 0.0469, "candidate_replicates": 1,
                            },
                        ],
                    },
                    {
                        "name": "r2_lead", "label": "g3r1c", "digest": "d_r1c",
                        "behavior": "b_r1c", "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.026206, "hl_delta": 0.034398,
                        "candidate_replicates": 1,
                        "task_deltas": [
                            {
                                "task": "MC_b1_OOD", "incumbent": 0.2993, "candidate": 0.3606,
                                "delta": 0.061301, "incumbent_sd": 0.0837, "candidate_replicates": 1,
                            },
                            {
                                "task": "GH_cuc", "incumbent": 0.1904, "candidate": 0.2158,
                                "delta": 0.025430, "incumbent_sd": 0.0211, "candidate_replicates": 1,
                            },
                            {
                                "task": "MC_b2", "incumbent": 0.4032, "candidate": 0.3466,
                                "delta": -0.056615, "incumbent_sd": 0.0608, "candidate_replicates": 1,
                            },
                            {
                                "task": "GH_tom", "incumbent": 0.1528, "candidate": 0.2275,
                                "delta": 0.074709, "incumbent_sd": 0.0469, "candidate_replicates": 1,
                            },
                        ],
                    },
                ],
            },
        ]
        chosen_g3 = select_finalists(run1_g3_stages, limit=1)
        self.assertEqual([c["digest"] for c in chosen_g3], ["d_r1c"])
        self.assertTrue(chosen_g3[0]["relay_origin"]["h2h_champion"])
        self.assertEqual(chosen_g3[0]["relay_origin"]["paired"], 8)

        # Even if a single-stage candidate has zero tail dip (higher norm robust) than a viable carried leader
        # that beats it on BOTH raw Stage-2 hl_delta AND mean_delta, single-stage candidate CANNOT steal h2h_champion!
        stages_guard = [
            {
                "stage": 1,
                "tasks": ["t0", "t1", "t2", "t3"],
                "candidates": [{"name": "r1", "digest": "d_carried", "behavior": "b_carried"}],
                "ranking": [{
                    "name": "r1", "digest": "d_carried", "beats_incumbent": True,
                    "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.025,
                    "task_deltas": [{"task": f"t{i}", "incumbent": 0.2, "delta": 0.025} for i in range(4)],
                }],
            },
            {
                "stage": 2,
                "tasks": ["t4", "t5", "t6", "t7"],
                "candidates": [
                    {"name": "r2_lead", "digest": "d_carried", "behavior": "b_carried", "carried_leader": True},
                    {"name": "r2_single", "digest": "d_single", "behavior": "b_single"},
                ],
                "ranking": [
                    # Carried leader: raw mean=+0.020, raw hl=+0.0325 (strictly > single's +0.015/+0.015),
                    # with one -0.050 dip on a low-incumbent task so norm robust could trail single's flat +0.015
                    {
                        "name": "r2_lead", "digest": "d_carried", "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.020,
                        "task_deltas": [
                            {"task": "t4", "incumbent": 0.10, "delta": 0.045},
                            {"task": "t5", "incumbent": 0.10, "delta": 0.045},
                            {"task": "t6", "incumbent": 0.10, "delta": 0.040},
                            {"task": "t7", "incumbent": 0.10, "delta": -0.050},
                        ],
                    },
                    {
                        "name": "r2_single", "digest": "d_single", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.015,
                        "task_deltas": [
                            {"task": "t4", "incumbent": 0.10, "delta": 0.015},
                            {"task": "t5", "incumbent": 0.10, "delta": 0.015},
                            {"task": "t6", "incumbent": 0.10, "delta": 0.015},
                            {"task": "t7", "incumbent": 0.10, "delta": 0.015},
                        ],
                    },
                ],
            },
        ]
        chosen_guard = select_finalists(stages_guard, limit=2)
        self.assertEqual(chosen_guard[0]["digest"], "d_carried")
        self.assertTrue(chosen_guard[0]["relay_origin"]["h2h_champion"])
        self.assertFalse(chosen_guard[1]["relay_origin"]["h2h_champion"])

        # Direct replay against Run #1 evolution_detail.json Gen 3 if available on disk
        if RUN1_AUDIT_PATH is not None and RUN1_AUDIT_PATH.is_file():
            r1 = json.loads(RUN1_AUDIT_PATH.read_text(encoding="utf-8"))
            rd3 = next(rd for rd in r1["rounds"] if rd.get("generation") == 3)
            fins3 = select_finalists(rd3["relay_stages"], limit=1)
            self.assertEqual(len(fins3), 1)
            self.assertEqual(fins3[0]["relay_origin"]["label"], "g3r1c")
            self.assertTrue(fins3[0]["relay_origin"]["h2h_champion"])
            self.assertEqual(fins3[0]["relay_origin"]["paired"], 8)

    # ------------------------------------------------------------------
    # 7. #245 P1 #2 & #3: symmetric reuse filter, R=1 kept_start variance, relay_no_viable_candidate
    # ------------------------------------------------------------------
    def test_07_symmetric_reuse_filter_r1_kept_start_variance_and_relay_no_viable_frontier_playbook(self) -> None:
        healthy_peer = {
            "episode": "ep:peer", "task": "GH_cuc", "status": "finished", "exit_code": 0,
            "local_evaluations": 3, "submissions": 2, "score": 0.2142, "scored_start": False,
            "probes": {"probe_status": "passed", "probe_pass_rate": 0.90},
        }
        # (a) Normal finished local-gate-rejection 0.0 episodes (Run #1 ep:93f19f669bc4 & ep:7cd9453c2a04)
        # MUST NOT be censored!
        normal_finished_zero = {
            "episode": "ep:93f19f669bc4", "task": "GH_cuc", "status": "finished", "exit_code": 0,
            "local_evaluations": 2, "submissions": 1, "score": 0.0, "scored_start": True,
            "start_local_score": 0.0, "probes": {"probe_status": "failed", "probe_pass_rate": 0.40},
        }
        self.assertTrue(_episode_healthy_for_reuse(normal_finished_zero, peers=[normal_finished_zero, healthy_peer]))

        # Genuine degenerate zero-eval / timeout / non-zero-exit 0.0 episodes ARE still censored!
        zero_eval_degenerate = {
            "episode": "ep:zero_eval", "task": "GH_cuc", "status": "finished", "exit_code": 0,
            "local_evaluations": 0, "submissions": 0, "score": 0.0, "scored_start": True,
            "start_local_score": 0.0,
        }
        timeout_zero = {
            "episode": "ep:timeout_zero", "task": "GH_cuc", "status": "timeout", "exit_code": 124,
            "local_evaluations": 2, "submissions": 0, "score": 0.0, "scored_start": True,
            "start_local_score": 0.0,
        }
        self.assertFalse(_episode_healthy_for_reuse(zero_eval_degenerate, peers=[zero_eval_degenerate, healthy_peer]))
        self.assertFalse(_episode_healthy_for_reuse(timeout_zero, peers=[timeout_zero, healthy_peer]))

        # (b) _pool_incumbent_entries applies IDENTICAL filtering to current_entries AND prior incumbent entries!
        task = synthetic_task(id="GH_cuc", dataset="gh")
        bench = synthetic_bench(task, frame=synthetic_frame(days=20, seed=5))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc_h = Harness.load(Path("src/ecogym/harness/seed"))
            evo = Evolution.__new__(Evolution)
            evo.suite = SimpleNamespace(id="s", tasks=(task,), gates=SimpleNamespace(task_cap=0.03, min_delta=0.005))
            evo.tasks = [task]
            evo.benches = {task.id: bench}
            evo.config = EvolveConfig(suite="s", generations=2, repeats=2, reuse_incumbent=True)
            evo.limits = Limits()
            evo.ledger_path = root / "ledger.db"
            evo.runtime = None
            evo._evaluations = {}
            evo._model_tools_enabled = lambda: False  # type: ignore[method-assign]
            evo._base_measurement = lambda: "meas_v23"  # type: ignore[method-assign]
            evo._measurement = lambda: "meas_v23"  # type: ignore[method-assign]
            evo._judge_protocol = lambda: "causal_stream/2"  # type: ignore[method-assign]
            evo._evaluation = lambda entry: _eval_with_score(bench.stage("model_selection"), float(entry["score"]))  # type: ignore[method-assign]
            meas = evo._measurement()
            snap = Snapshot(until="2026-01-01", guidance={task.id: None})
            prior_good = {
                "episode": "ep:g0_good", "harness": inc_h.digest, "role": "incumbent", "task": task.id,
                "status": "finished", "exit_code": 0, "score_status": "ok", "score_stage": "model_selection",
                "judge_protocol": evo._judge_protocol(), "local_evaluations": 2, "submissions": 1,
                "score": 0.21, "scored_start": False, "guidance": None, "predictions": "p0.npz",
            }
            cur_zero_eval_bad = {
                "episode": "ep:g1_zero_eval_bad", "harness": inc_h.digest, "role": "incumbent", "task": task.id,
                "status": "finished", "exit_code": 0, "score_status": "ok", "score_stage": "model_selection",
                "judge_protocol": evo._judge_protocol(), "local_evaluations": 0, "submissions": 0,
                "score": 0.0, "scored_start": True, "start_local_score": 0.0, "guidance": None, "predictions": "p1.npz",
            }
            cur_normal_zero = {
                "episode": "ep:g1_normal_zero", "harness": inc_h.digest, "role": "incumbent", "task": task.id,
                "status": "finished", "exit_code": 0, "score_status": "ok", "score_stage": "model_selection",
                "judge_protocol": evo._judge_protocol(), "local_evaluations": 1, "submissions": 1,
                "score": 0.0, "scored_start": True, "start_local_score": 0.0, "guidance": None, "predictions": "p2.npz",
            }
            view_g1 = {
                "incumbent": inc_h.digest,
                "rounds": [{
                    "generation": 0, "finished": True, "incumbent": inc_h.digest,
                    "plan": {"measurement": meas}, "episodes": [prior_good],
                }],
            }
            pool_g1 = evo._pool_incumbent_entries(
                view_g1, inc_h, snap, meas, 1, [cur_zero_eval_bad, cur_normal_zero], allow_pool=True
            )
            g1_ids = {e["episode"] for e in pool_g1[task.id]}
            # Degenerate zero-eval outlier is filtered out EVEN in current_entries; normal finished 0.0 is KEPT!
            self.assertNotIn("ep:g1_zero_eval_bad", g1_ids)
            self.assertIn("ep:g1_normal_zero", g1_ids)
            self.assertIn("ep:g0_good", g1_ids)

        # (c) relay.py R=1 kept_start / paired>=8 variance handling (exact Run #1 Gen 4 g4r1c boundary)
        self.assertFalse(
            _relay_tail_loss_rejected(
                worst_loss=0.094951, hl_delta=0.031579, task_cap=0.03,
                worst_task_sd=0.025304, candidate_replicates=1, better=6, paired=8,
                worst_task_kept_start=True,
            )
        )
        # Catastrophic > 3.5*0.03=0.105 STILL rejected even on paired=8 with kept_start=True!
        self.assertTrue(
            _relay_tail_loss_rejected(
                worst_loss=0.108, hl_delta=0.050, task_cap=0.03,
                worst_task_sd=0.08, candidate_replicates=1, better=7, paired=8,
                worst_task_kept_start=True,
            )
        )
        # paired=4 keeps strict 3.0*0.03=0.090 cap
        self.assertTrue(
            _relay_tail_loss_rejected(
                worst_loss=0.095, hl_delta=0.035, task_cap=0.03,
                worst_task_sd=0.20, candidate_replicates=1, better=3, paired=4,
            )
        )
        # Multi-replicate R=2 or better < 0.75*paired does NOT relax
        self.assertTrue(
            _relay_tail_loss_rejected(
                worst_loss=0.094951, hl_delta=0.031579, task_cap=0.03,
                worst_task_sd=0.025304, candidate_replicates=2, better=6, paired=8,
                worst_task_kept_start=True,
            )
        )
        self.assertTrue(
            _relay_tail_loss_rejected(
                worst_loss=0.094951, hl_delta=0.031579, task_cap=0.03,
                worst_task_sd=0.025304, candidate_replicates=1, better=5, paired=8,
                worst_task_kept_start=True,
            )
        )

        # (d) Full-coverage 8-task relay leader competes for non-incumbent frontier elite slot & playbook runs
        # Construct an 8-task relay where candidate wins 6/8 (0.75) with mean_delta=+0.0185, hl=+0.0316,
        # and worst_loss=-0.102 (still <= 3.5*0.03=0.105, so eligible as frontier elite even if rejected by relay gate!)
        tasks_8 = [synthetic_task(id=f"t{i}", dataset="cd") for i in range(8)]
        relay_stages_g4 = [
            {
                "stage": 1,
                "tasks": [f"t{i}" for i in range(4)],
                "candidates": [{"name": "r1c", "label": "g4r1c", "digest": "d_g4r1c", "behavior": "b_g4r1c"}],
                "episodes": [],
                "ranking": [{
                    "name": "r1c", "label": "g4r1c", "digest": "d_g4r1c", "beats_incumbent": True,
                    "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.0274, "hl_delta": 0.0415,
                    "task_deltas": [
                        {"task": "t0", "incumbent": 0.3115, "candidate": 0.2724, "delta": -0.0391},
                        {"task": "t1", "incumbent": 0.1851, "candidate": 0.2232, "delta": 0.0381},
                        {"task": "t2", "incumbent": 0.4105, "candidate": 0.4622, "delta": 0.0517},
                        {"task": "t3", "incumbent": 0.1489, "candidate": 0.2078, "delta": 0.0590},
                    ],
                }],
            },
            {
                "stage": 2,
                "tasks": [f"t{i}" for i in range(4, 8)],
                "candidates": [
                    {
                        "name": "r2_lead", "label": "g4r1c", "digest": "d_g4r1c",
                        "behavior": "b_g4r1c", "carried_leader": True,
                    },
                    {"name": "r2_crash", "label": "g4r2c", "digest": "d_crash", "behavior": "b_crash"},
                ],
                "episodes": [],
                "ranking": [
                    {
                        "name": "r2_lead", "label": "g4r1c", "digest": "d_g4r1c", "beats_incumbent": False,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.0080, "hl_delta": 0.0213,
                        "task_deltas": [
                            {"task": "t4", "incumbent": 0.3442, "candidate": 0.2422, "delta": -0.1020},
                            {"task": "t5", "incumbent": 0.2142, "candidate": 0.2681, "delta": 0.0540},
                            {"task": "t6", "incumbent": 0.4231, "candidate": 0.4923, "delta": 0.0692},
                            {"task": "t7", "incumbent": 0.1441, "candidate": 0.1545, "delta": 0.0104},
                        ],
                    },
                    # Partial-coverage candidate (only 4/8 tasks) must NOT qualify as full-coverage frontier elite
                    {
                        "name": "r2_crash", "label": "g4r2c", "digest": "d_crash", "beats_incumbent": False,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.030, "hl_delta": 0.030,
                        "task_deltas": [
                            {"task": f"t{i}", "incumbent": 0.20, "candidate": 0.23, "delta": 0.030}
                            for i in range(4, 8)
                        ],
                    },
                ],
            },
        ]
        elites, relay_eps, inc_sc = _relay_elite_candidates_for_frontier(
            relay_stages_g4, total_tasks=8, incumbent_digest="d_seed", task_cap=0.03
        )
        self.assertEqual([e["digest"] for e in elites], ["d_g4r1c"])
        prev_frontier = [
            {
                "digest": "d_seed", "behavior": "b_seed", "label": "seed",
                "score": 0.2727, "delta": 0.0, "generation": 0, "role": "incumbent", "passed": True,
            },
            {
                "digest": "d_g2a", "behavior": "b_g2a", "label": "g2a",
                "score": 0.2743, "delta": 0.0016, "win_rate": 0.625,
                "generation": 2, "role": "elite", "passed": False,
            },
        ]
        new_frontier = select_top_k_frontier(
            prev_frontier,
            incumbent_digest="d_seed",
            incumbent_behavior="b_seed",
            incumbent_label="seed",
            incumbent_score=inc_sc,
            generation=4,
            round_candidates=elites,
            round_episodes=relay_eps,
            beam_width=2,
            seed_digest="d_seed",
        )
        self.assertEqual(new_frontier[0]["digest"], "d_seed")  # Incumbent NEVER replaced!
        self.assertEqual(new_frontier[1]["digest"], "d_g4r1c")  # Full-coverage relay leader wins elite slot!
        self.assertEqual(new_frontier[1]["label"], "g4r1c")

        # End-to-end Evolution._round on relay_no_viable_candidate: verifies frontier update & playbook call!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc_h = Harness.load(Path("src/ecogym/harness/seed"))
            benches_8 = {
                t.id: synthetic_bench(t, frame=synthetic_frame(days=20, seed=i + 1))
                for i, t in enumerate(tasks_8)
            }
            evo = Evolution.__new__(Evolution)
            evo.suite = SimpleNamespace(
                id="cd", tasks=tuple(tasks_8),
                gates=SimpleNamespace(task_cap=0.03, min_delta=0.005, confidence=0.90),
            )
            evo.tasks = tasks_8
            evo.benches = benches_8
            evo.config = EvolveConfig(
                suite="cd", generations=4, repeats=2, relay_stages=2, evolver_minutes=80.0, beam_width=2,
            )
            evo.limits = Limits()
            evo.ledger_path = root / "ledger.db"
            evo.runtime = None
            evo._evaluations = {}
            evo._ensure_model_context = lambda *a, **kw: None  # type: ignore[method-assign]
            evo._model_tools_enabled = lambda: False  # type: ignore[method-assign]
            evo._base_measurement = lambda: "meas_cd"  # type: ignore[method-assign]
            evo._measurement = lambda: "meas_cd"  # type: ignore[method-assign]
            evo._judge_protocol = lambda: "causal_stream/2"  # type: ignore[method-assign]
            evo._fast_track_regime = lambda *a, **kw: False  # type: ignore[method-assign]
            evo._fast_track = lambda *a, **kw: False  # type: ignore[method-assign]
            evo._auto_fast_track_state = lambda *a, **kw: (False, None)  # type: ignore[method-assign]
            evo._plan_incumbent_reuse = lambda *a, **kw: (None, None, {})  # type: ignore[method-assign]
            logged: list[tuple[str, dict[str, Any]]] = []
            playbook_calls: list[tuple[str, int]] = []
            evo._log = lambda run_id, kind, body: logged.append((kind, body))  # type: ignore[method-assign]
            evo._record_round_playbook = lambda run_id, gen: playbook_calls.append((run_id, gen))  # type: ignore[method-assign]
            evo._relay_propose = lambda *a, **kw: []  # type: ignore[method-assign]
            fake_view = {
                "seed": {"digest": inc_h.digest, "name": "seed"},
                "incumbent": inc_h.digest,
                "rounds": [{"generation": 4, "finished": False, "relay_stages": relay_stages_g4}],
            }
            evo.view = lambda run_id: fake_view  # type: ignore[method-assign]
            state = State(
                generation=4,
                incumbent=inc_h.digest,
                tried=set(),
                frontier=[
                    {
                        "digest": inc_h.digest, "behavior": inc_h.digest, "label": "seed",
                        "score": 0.2727, "delta": 0.0, "generation": 0, "role": "incumbent", "passed": True,
                    },
                    {
                        "digest": "d_g2a", "behavior": "b_g2a", "label": "g2a",
                        "score": 0.2743, "delta": 0.0016, "win_rate": 0.625,
                        "generation": 2, "role": "elite", "passed": False,
                    },
                ],
            )
            with patch("ecogym.evolution.loop.resolve", return_value=inc_h):
                evo._round("evo:test_relay_empty", fake_view, state)
            finished_events = [body for kind, body in logged if kind == "round_finished"]
            self.assertEqual(len(finished_events), 1)
            self.assertEqual(finished_events[0]["outcome"], "relay_no_viable_candidate")
            self.assertEqual(finished_events[0]["frontier"][0]["digest"], inc_h.digest)
            self.assertEqual(finished_events[0]["frontier"][1]["digest"], "d_g4r1c")
            self.assertEqual(playbook_calls, [("evo:test_relay_empty", 4)])

        # Direct replay against Run #1 evolution_detail.json Gen 0/1/4 if available on disk
        if RUN1_AUDIT_PATH is not None and RUN1_AUDIT_PATH.is_file():
            r1 = json.loads(RUN1_AUDIT_PATH.read_text(encoding="utf-8"))
            for g_num, ep_target in ((0, "ep:93f19f669bc4"), (1, "ep:7cd9453c2a04")):
                rd = next(r for r in r1["rounds"] if r.get("generation") == g_num)
                ep = next(e for e in rd["episodes"] if e.get("episode") == ep_target)
                peers = [e for e in rd["episodes"] if e.get("task") == ep["task"] and e.get("role") == "incumbent"]
                self.assertTrue(_episode_healthy_for_reuse(ep, peers=peers))
            rd4 = next(r for r in r1["rounds"] if r.get("generation") == 4)
            fins4 = select_finalists(rd4["relay_stages"], limit=1)
            self.assertEqual(len(fins4), 1)
            self.assertEqual(fins4[0]["relay_origin"]["label"], "g4r1c")
            self.assertEqual(fins4[0]["relay_origin"]["paired"], 8)

    # ------------------------------------------------------------------
    # 8. #246 B2: discovery.py stale train_standalone_model & trainers schema
    # ------------------------------------------------------------------
    def test_08_discovery_prompts_use_trainer_or_script_and_valid_trainers_object_schema(self) -> None:
        models_map: dict[str, dict[str, Any]] = {}
        ready_models: list[str] = []
        for mid, spec in ALL_MODEL_TOOLS.items():
            if not spec.supported or spec.category == "pretrained":
                st = "missing_dep"
                dev = None
            else:
                st = "ready"
                dev = "cpu" if (spec.builtin or "torch" not in spec.requires_packages) else "cuda"
                ready_models.append(mid)
            models_map[mid] = {**spec.to_dict(), "status": st, "device": dev}
        fake_caps = {
            "model_runtime_ready": True,
            "hardware": {
                "requested_device": "auto", "effective_device": "cuda",
                "cuda_available": True, "label": "NVIDIA L4",
            },
            "models": models_map,
            "ready_models": ready_models,
        }
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                model_acquire_enabled=True,
                model_device="auto",
            ),
        )
        with patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps):
            prof = _mode_b_training_profile(ctx)
        assert prof is not None
        for tr in prof["ready_builtin_trainers"]:
            self.assertIn("train_standalone_model(trainer_or_script=", tr["invocation"])
            self.assertNotIn("train_standalone_model(trainer=", tr["invocation"])
        tracks_text = "\n".join(prof["training_tracks"])
        self.assertIn("train_standalone_model(trainer_or_script=", tracks_text)
        self.assertNotIn("train_standalone_model(trainer=", tracks_text)

        frame = synthetic_frame(days=20, seed=7)
        task = synthetic_task(id="synth.v23@1", dataset="ds1", known_future_roles=("action",))
        bench = synthetic_bench(task, frame=frame)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traj = root / "traj"
            traj.mkdir()
            with gzip.open(traj / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write("")
            captured: dict[str, str] = {}

            def fake_agent(**kwargs: Any) -> Session:
                captured["profile"] = (kwargs["root"] / "work" / "TASK_PROFILE.md").read_text(encoding="utf-8")
                return Session("finished", 0, False, 1, 10, 10, 0, 0, 0, 0, "done", {}, {})

            with patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps):
                discover_methods(
                    root=root / "disc",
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

            profile_md = captured["profile"]
            self.assertNotIn("train_standalone_model(trainer=", profile_md)
            self.assertNotIn("train_standalone_model(script=", profile_md)
            self.assertNotIn('"trainers": ["<id>"]', profile_md)
            self.assertIn("train_standalone_model(trainer_or_script=", profile_md)
            self.assertIn('"trainers": [{"alias": "<alias>", "model_id": "<id>"}]', profile_md)

        note = method_guidance(
            "auto",
            generation=2,
            registry=None,
            search=False,
            view={"rounds": []},
            discovery={"status": "ok", "records": [], "search_leads": []},
            mode_b_training=True,
            mode_b_acquire=True,
        )
        self.assertIn("train_standalone_model(trainer_or_script=", note)
        self.assertNotIn("train_standalone_model(script=", note)


if __name__ == "__main__":
    unittest.main()
