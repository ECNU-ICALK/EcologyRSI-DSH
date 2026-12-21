"""V24 principled fixes for evidence.py, ensemble.py, and pareto.py.

Reproduces all 4 live audit failures and verifies edge-case invariants:
1. [P1] Non-graduated bootstrap evolver notes preserved & deduplicated in overview() and archive().
2. [P1] Inner-loop discoveries in triage() & write_evidence() prioritize post-seed / incumbent-beating
        breakthroughs instead of permanent Gen-0 seed (tpl=0.0) crowding.
3. [P1] version_diversity() excludes superseded ancestor incumbents, fixes Tier-0 beats-incumbent
        ranking over sub-incumbent self-gain pairs, supports ancestor_digests/tried_pairs, and
        refuses to mix fixed template replays with multi-agent episode stats.
4. [P2] operator_schedule_section() always surfaces unused_acquired even when stagnant_rounds == 0
        and emits an incumbent-lacks-Mode-B reminder for generation >= 3.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from ecogym.episodes.judge import file_digest, save_predictions
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.ensemble import version_diversity
from ecogym.evolution.evidence import (
    _extract_incumbent_seed_tpl_context,
    _extract_verified_inner_discoveries,
    archive,
    overview,
    triage,
)
from ecogym.evolution.fold import fold
from ecogym.evolution.loop import EvolveConfig
from ecogym.evolution.pareto import operator_schedule_section
from ecogym.kernel.ledger import Ledger
from ecogym.solvers import Genome
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _eval_with_score(
    stage: Any,
    target_score: float,
    *,
    noise_seed: int = 0,
    orth_mix: float = 0.75,
) -> Evaluation:
    """Create a deterministic Evaluation with exact skill ~= ``target_score`` and controlled error direction."""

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
        Genome(f"v24-test-{noise_seed}", {}),
        stage,
        pred,
        np.zeros(len(stage.cells), dtype=int),
    )


class TestV24Task1BootstrapNotesPreservation(unittest.TestCase):
    """Task 1 [P1]: Non-graduated bootstrap evolver notes survive into overview.md & archive.md without duplication."""

    def test_non_graduated_bootstrap_notes_preserved_in_fold_overview_and_archive(self) -> None:
        trap_note = (
            "CD1 traps confirmed: (1) w=0 zero-skill collapse when weight grid includes 0; "
            "(2) exact-0 pre_clip_zero_inoculation causes baseline fallback."
        )
        step1_note = "Step 1 baseline check: persistence baseline is strong on h=1."

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite"
            with Ledger(ledger_path) as db:
                db.append(
                    "evo:run1",
                    "evolve_started",
                    {
                        "seed": {"digest": "seed000000000001", "name": "seed"},
                        "suite": {"id": "cd1", "train": ["cd1.t1@1"]},
                        "config": EvolveConfig(suite="cd1").to_dict(),
                    },
                )
                db.append("evo:run1", "round_started", {"generation": 0, "incumbent": "seed000000000001"})
                db.append(
                    "evo:run1",
                    "round_finished",
                    {"generation": 0, "incumbent": "seed000000000001", "outcome": "baseline"},
                )
                # Bootstrap Step 1 & Step 2 fail to graduate (graduated=False, completed=True)
                db.append(
                    "evo:run1",
                    "bootstrap_step_started",
                    {"step": 1, "max_steps": 2, "incumbent": "seed000000000001"},
                )
                db.append(
                    "evo:run1",
                    "evolver_note",
                    {"generation": 1, "kind": "finding", "text": step1_note},
                )
                db.append(
                    "evo:run1",
                    "bootstrap_step_finished",
                    {"step": 1, "graduated": False, "completed": False},
                )
                db.append(
                    "evo:run1",
                    "bootstrap_step_started",
                    {"step": 2, "max_steps": 2, "incumbent": "seed000000000001"},
                )
                db.append(
                    "evo:run1",
                    "evolver_note",
                    {"generation": 1, "kind": "lesson", "text": trap_note},
                )
                db.append(
                    "evo:run1",
                    "bootstrap_step_finished",
                    {"step": 2, "graduated": False, "completed": True, "exit_reason": "max_steps"},
                )

                # Snapshot right as g1r1 starts (only Gen 0 finished, non-graduated bootstrap done)
                view_g1r1 = fold(db.events("evo:run1"))
                self.assertEqual(len(view_g1r1["bootstrap_steps"]), 2)
                self.assertEqual(len(view_g1r1["bootstrap_steps"][0]["notes"]), 1)
                self.assertEqual(len(view_g1r1["bootstrap_steps"][1]["notes"]), 1)

                ov_g1r1 = overview(view_g1r1, {}, ["cd1.t1@1"], {"seed000000000001": "seed"})
                ar_g1r1 = archive(view_g1r1)
                for md in (ov_g1r1, ar_g1r1):
                    self.assertIn("冷启动 Step 1", md)
                    self.assertIn("冷启动 Step 2", md)
                    self.assertIn(step1_note, md)
                    self.assertIn(trap_note, md)

                # Non-graduated Gen 1 and Gen 2 rounds follow (is_boot_grad == False)
                db.append(
                    "evo:run1",
                    "round_started",
                    {"generation": 1, "incumbent": "seed000000000001", "bootstrap_graduation": False},
                )
                db.append(
                    "evo:run1",
                    "evolver_note",
                    {"generation": 1, "kind": "hypothesis", "text": "Gen 1 relay note on Ridge lags."},
                )
                db.append(
                    "evo:run1",
                    "round_finished",
                    {"generation": 1, "incumbent": "seed000000000001", "outcome": "kept"},
                )
                db.append(
                    "evo:run1",
                    "round_started",
                    {"generation": 2, "incumbent": "seed000000000001"},
                )
                db.append(
                    "evo:run1",
                    "round_finished",
                    {"generation": 2, "incumbent": "seed000000000001", "outcome": "kept"},
                )
                view_g2 = fold(db.events("evo:run1"))

        ov_g2 = overview(view_g2, {}, ["cd1.t1@1"], {"seed000000000001": "seed"})
        ar_g2 = archive(view_g2)
        for md in (ov_g2, ar_g2):
            self.assertIn("冷启动 Step 2", md)
            self.assertIn(trap_note, md)
            self.assertEqual(md.count(trap_note), 1)
        self.assertIn("Gen 1 relay note on Ridge lags.", ar_g2)

    def test_graduated_bootstrap_notes_not_duplicated_and_resumed_duplicates_collapsed(self) -> None:
        grad_note = "Graduated bootstrap finding: exogenous radiation lag + Huber loss."
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite"
            with Ledger(ledger_path) as db:
                db.append(
                    "evo:grad",
                    "evolve_started",
                    {
                        "seed": {"digest": "seed000000000002", "name": "seed"},
                        "suite": {"id": "demo", "train": ["demo.t1@1"]},
                        "config": EvolveConfig(suite="demo").to_dict(),
                    },
                )
                db.append("evo:grad", "round_started", {"generation": 0, "incumbent": "seed000000000002"})
                db.append(
                    "evo:grad",
                    "round_finished",
                    {"generation": 0, "incumbent": "seed000000000002", "outcome": "baseline"},
                )
                db.append(
                    "evo:grad",
                    "bootstrap_step_started",
                    {"step": 1, "max_steps": 2, "incumbent": "seed000000000002"},
                )
                db.append(
                    "evo:grad",
                    "evolver_note",
                    {"generation": 1, "kind": "finding", "text": grad_note},
                )
                db.append(
                    "evo:grad",
                    "bootstrap_step_finished",
                    {"step": 1, "graduated": True, "completed": True},
                )
                db.append(
                    "evo:grad",
                    "round_started",
                    {"generation": 1, "incumbent": "seed000000000002", "bootstrap_graduation": True},
                )
                db.append(
                    "evo:grad",
                    "round_finished",
                    {"generation": 1, "incumbent": "cand000000000001", "outcome": "adopted"},
                )
                grad_view = fold(db.events("evo:grad"))

        # Graduated bootstrap note was promoted into Gen 1 round_["notes"]: archive() must print it EXACTLY ONCE
        ar_grad = archive(grad_view)
        self.assertEqual(ar_grad.count(grad_note), 1)
        self.assertNotIn("冷启动阶段评审笔记", ar_grad)
        ov_grad = overview(grad_view, {}, ["demo.t1@1"], {"cand000000000001": "g1a"})
        self.assertNotIn("冷启动阶段评审笔记", ov_grad)

        # Duplicate identical notes across two non-graduated bootstrap steps render once only
        dup_view = {
            "incumbent": "seed000000000002",
            "rounds": [{"generation": 0, "incumbent": "seed000000000002", "finished": True, "episodes": []}],
            "bootstrap_steps": [
                {"step": 1, "notes": [{"kind": "lesson", "text": "Repeated trap note"}]},
                {"step": 2, "notes": [{"kind": "lesson", "text": "Repeated trap note"}]},
            ],
        }
        self.assertEqual(overview(dup_view, {}, ["demo.t1@1"], {}).count("Repeated trap note"), 1)
        self.assertEqual(archive(dup_view).count("Repeated trap note"), 1)


class TestV24Task2InnerDiscoveriesSeedDemotion(unittest.TestCase):
    """Task 2 [P1]: Post-incumbent breakthroughs surface in Top-8 instead of being crowded out by Gen-0 seed."""

    @staticmethod
    def _make_ep(
        ep_id: str,
        harness: str,
        task_id: str,
        hid_score: float,
        note: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        item = {
            "episode": ep_id,
            "task": task_id,
            "role": "candidate",
            "harness": harness,
            "status": "finished",
            "score": hid_score,
            "score_status": "ok",
            "score_rejudged": False,
        }
        rec = {
            "episode": ep_id,
            "task_id": task_id,
            "harness": {"digest": harness},
            "scored": {"score": hid_score, "start": False, "n": 1, "digest": f"dig_{ep_id}", "seconds": 10.0},
            "start": {"local": {"score": 0.0}},
            "submissions": [{"n": 1, "note": note}],
            "evaluations": [],
        }
        return item, rec

    def test_run3_g1a_b1_breakthroughs_surface_over_gen0_seed_crowding(self) -> None:
        d_seed = "seed000000000000"
        d_g1a = "g1a0000000000001"
        d_g5a = "g5a0000000000005"
        names = {d_seed: "seed", d_g1a: "g1a", d_g5a: "g5a"}

        # 8 Gen-0 seed episodes (tpl=0.0 -> raw lift +0.175..+0.315), all below current Gen-5 incumbent g5a
        seed_specs = [
            ("ep:s0", "b1.control@2", 0.180, "Gen0 seed b1 run 0"),
            ("ep:s1", "b1.control@2", 0.175, "Gen0 seed b1 run 1"),
            ("ep:s2", "b2.control@2", 0.290, "Gen0 seed b2 run 0"),
            ("ep:s3", "b2.control@2", 0.285, "Gen0 seed b2 run 1"),
            ("ep:s4", "b3.control@2", 0.250, "Gen0 seed b3 run 0"),
            ("ep:s5", "b3.control@2", 0.245, "Gen0 seed b3 run 1"),
            ("ep:s6", "b4.control@2", 0.315, "Gen0 seed b4 run 0"),
            ("ep:s7", "b4.control@2", 0.310, "Gen0 seed b4 run 1"),
        ]
        # 3 post-incumbent g1a breakthroughs on bottleneck task b1.control@2 (beating g5a 0.2158 by up to +0.0134!)
        g1a_specs = [
            ("ep:g1a_b1_top1", "b1.control@2", 0.2292, "g1a breakthrough 1: causal setpoint delta"),
            ("ep:g1a_b1_top2", "b1.control@2", 0.2285, "g1a breakthrough 2: residual Huber GBDT"),
            ("ep:g1a_b1_top3", "b1.control@2", 0.2202, "g1a breakthrough 3: horizon-split ridge"),
        ]

        scored_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
        records: dict[str, dict[str, Any]] = {}
        ep_entries: list[dict[str, Any]] = []
        for ep_id, tid, sc, note in (*seed_specs,):
            item, rec = self._make_ep(ep_id, d_seed, tid, sc, note)
            scored_items.append((item, rec))
            records[ep_id] = rec
            ep_entries.append(item)
        for ep_id, tid, sc, note in (*g1a_specs,):
            item, rec = self._make_ep(ep_id, d_g1a, tid, sc, note)
            scored_items.append((item, rec))
            records[ep_id] = rec
            ep_entries.append(item)

        tpl_scores = {
            (d_seed, "b1.control@2"): 0.0,
            (d_seed, "b2.control@2"): 0.0,
            (d_seed, "b3.control@2"): 0.0,
            (d_seed, "b4.control@2"): 0.0,
            (d_g1a, "b1.control@2"): 0.1823,
            (d_g5a, "b1.control@2"): 0.2158,
            (d_g5a, "b2.control@2"): 0.3300,
            (d_g5a, "b3.control@2"): 0.3000,
            (d_g5a, "b4.control@2"): 0.3600,
        }

        # Direct call with incumbent_digest + seed_digest + incumbent_template_scores
        inc_tpl = {tid: sc for (h, tid), sc in tpl_scores.items() if h == d_g5a}
        top8 = _extract_verified_inner_discoveries(
            scored_items,
            tpl_scores,
            names,
            incumbent_digest=d_g5a,
            seed_digest=d_seed,
            incumbent_template_scores=inc_tpl,
        )
        top8_eps = [row["episode"] for row in top8]
        self.assertEqual(top8_eps[:3], ["ep:g1a_b1_top1", "ep:g1a_b1_top2", "ep:g1a_b1_top3"])
        self.assertAlmostEqual(top8[0]["lift_vs_incumbent"], 0.2292 - 0.2158, places=4)
        self.assertAlmostEqual(top8[1]["lift_vs_incumbent"], 0.2285 - 0.2158, places=4)
        self.assertAlmostEqual(top8[2]["lift_vs_incumbent"], 0.2202 - 0.2158, places=4)

        # End-to-end triage() wires incumbent/seed/template_scores from view automatically
        view = {
            "seed": {"digest": d_seed, "name": "seed"},
            "incumbent": d_g5a,
            "rounds": [
                {"generation": 0, "incumbent": d_seed, "finished": True, "episodes": ep_entries[:8], "candidates": []},
                {"generation": 1, "incumbent": d_seed, "finished": True, "episodes": ep_entries[8:], "candidates": []},
            ],
        }
        md = triage(view, records, names, template_scores=tpl_scores, generation=6)
        sec0 = md[md.index("## 0. Top Verified Inner-Loop Discoveries") : md.index("## 1.")]
        for ep_id in ("ep:g1a_b1_top1", "ep:g1a_b1_top2", "ep:g1a_b1_top3"):
            self.assertIn(ep_id, sec0)
        self.assertIn("vs在任 +0.0134", sec0)

        # write_evidence() context helper produces the exact same wiring
        ctx_inc, ctx_seed, ctx_inc_tpl = _extract_incumbent_seed_tpl_context(view, tpl_scores)
        self.assertEqual(ctx_inc, d_g5a)
        self.assertEqual(ctx_seed, d_seed)
        self.assertAlmostEqual(ctx_inc_tpl["b1.control@2"], 0.2158, places=4)

    def test_gen0_seed_incumbent_and_legacy_caller_keep_original_behavior(self) -> None:
        d_seed = "seed000000000000"
        names = {d_seed: "seed"}
        scored_items = [
            self._make_ep("ep:s_hi", d_seed, "t1", 0.30, "seed high"),
            self._make_ep("ep:s_lo", d_seed, "t2", 0.15, "seed low"),
            self._make_ep("ep:s_t1_2", d_seed, "t1", 0.25, "seed t1 #2"),
            self._make_ep("ep:s_t1_3", d_seed, "t1", 0.20, "seed t1 #3 capped"),
        ]
        tpl_scores = {(d_seed, "t1"): 0.0, (d_seed, "t2"): 0.0}

        # incumbent == seed (Gen 0 -> Gen 1)
        res_gen0 = _extract_verified_inner_discoveries(
            scored_items, tpl_scores, names, incumbent_digest=d_seed, seed_digest=d_seed
        )
        self.assertEqual([r["episode"] for r in res_gen0], ["ep:s_hi", "ep:s_t1_2", "ep:s_lo"])

        # Legacy call without optional kwargs
        res_legacy = _extract_verified_inner_discoveries(scored_items, tpl_scores, names)
        self.assertEqual([r["episode"] for r in res_legacy], ["ep:s_hi", "ep:s_t1_2", "ep:s_lo"])

    def test_multi_task_post_seed_fairness_and_tier_ordering(self) -> None:
        d_seed = "seed000000000000"
        d_g1a = "g1a0000000000001"
        d_g5a = "g5a0000000000005"
        names = {d_seed: "seed", d_g1a: "g1a", d_g5a: "g5a"}

        # 3 on b1, 2 on b2, 2 on b3, 2 on b4 (9 post-seed breakthroughs total -> Top-8 caps b1 at 2 so b4 isn't starved)
        scored_items = [
            self._make_ep("ep:b1_1", d_g1a, "b1", 0.26, "b1 #1"),
            self._make_ep("ep:b1_2", d_g1a, "b1", 0.25, "b1 #2"),
            self._make_ep("ep:b1_3", d_g1a, "b1", 0.24, "b1 #3"),
            self._make_ep("ep:b2_1", d_g1a, "b2", 0.25, "b2 #1"),
            self._make_ep("ep:b2_2", d_g1a, "b2", 0.24, "b2 #2"),
            self._make_ep("ep:b3_1", d_g1a, "b3", 0.24, "b3 #1"),
            self._make_ep("ep:b3_2", d_g1a, "b3", 0.23, "b3 #2"),
            self._make_ep("ep:b4_1", d_g1a, "b4", 0.23, "b4 #1"),
            self._make_ep("ep:b4_2", d_g1a, "b4", 0.22, "b4 #2"),
        ]
        tpl_scores = {
            **{(d_g1a, t): 0.18 for t in ("b1", "b2", "b3", "b4")},
            **{(d_g5a, t): 0.21 for t in ("b1", "b2", "b3", "b4")},
        }
        selected = _extract_verified_inner_discoveries(
            scored_items, tpl_scores, names, incumbent_digest=d_g5a, seed_digest=d_seed
        )
        self.assertEqual(len(selected), 8)
        selected_tasks = {r["task_id"] for r in selected}
        self.assertEqual(selected_tasks, {"b1", "b2", "b3", "b4"})
        self.assertNotIn("ep:b1_3", [r["episode"] for r in selected])


class TestV24Task3EnsembleAncestorsAndRanking(unittest.TestCase):
    """Task 3 [P1]: Superseded ancestors excluded, Tier-0 beats-incumbent ranking, and no fixed-vs-episode mixing."""

    def test_run3_gen6_excludes_superseded_ancestors_and_ranks_incumbent_beating_pairs_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_ids = [f"r3.t{i}@2" for i in range(4)]
            benches = {
                tid: synthetic_bench(synthetic_task(id=tid, dataset="r3"), frame=synthetic_frame(days=24, seed=30 + i))
                for i, tid in enumerate(task_ids)
            }

            def _save(name: str, tid: str, score: float, noise_seed: int, orth_mix: float = 0.75) -> tuple[str, str]:
                ev = _eval_with_score(
                    benches[tid].stage("model_selection"), score, noise_seed=noise_seed, orth_mix=orth_mix
                )
                p = root / f"{name}_{tid.replace('@', '_')}.npz"
                save_predictions(p, benches[tid], ev)
                return str(p), file_digest(p)

            ep_g1: list[dict[str, Any]] = []
            ep_g3: list[dict[str, Any]] = []
            ep_g5: list[dict[str, Any]] = []
            for idx, tid in enumerate(task_ids):
                # Superseded ancestor b1b (adopted in Gen 1, incumbent in Gen 2..5) + seed
                for lbl, dig, sc, nseed, o_mix, target_list in (
                    ("seed", "d_seed", 0.0500, 10 + idx, 0.80, ep_g1),
                    ("b1b", "d_b1b", 0.2730, 20 + idx, 0.85, ep_g1),
                    ("g2a", "d_g2a", 0.2720, 30 + idx, 0.85, ep_g1),
                    # Sub-incumbent pair g3a x g3b (not crashed, within -0.015 of inc -> old competitive=1):
                    # larger raw blend_gain (~+0.010) than g5a x g5b, YET blend_score (~0.271) < 0.2788!
                    ("g3a", "d_g3a", 0.2610, 100 + idx, 0.23, ep_g3),
                    ("g3b", "d_g3b", 0.2610, 200 + idx, 0.23, ep_g3),
                    ("g4b", "d_g4b", 0.2750, 300 + idx, 0.16, ep_g3),
                    # Current Gen-5 incumbent g5a (+0.2788) and strong peer g5b (+0.2780) with smaller raw blend_gain
                    ("g5a", "d_g5a", 0.2788, 400 + idx, 0.14, ep_g5),
                    ("g5b", "d_g5b", 0.2780, 500 + idx, 0.14, ep_g5),
                ):
                    p, d = _save(lbl, tid, sc, noise_seed=nseed, orth_mix=o_mix)
                    target_list.append({
                        "episode": f"ep:{lbl}:{idx}",
                        "harness": dig,
                        "role": "incumbent" if dig in ("d_seed", "d_b1b", "d_g5a") else "candidate",
                        "task": tid,
                        "status": "finished",
                        "score_status": "ok",
                        "score": sc,
                        "fast_track": True,
                        "predictions": p,
                        "predictions_digest": d,
                    })

            view = {
                "seed": {"digest": "d_seed"},
                "incumbent": "d_g5a",
                "adoptions": [
                    {"generation": 1, "name": "b", "digest": "d_b1b"},
                    {"generation": 5, "name": "a", "digest": "d_g5a"},
                ],
                "rounds": [
                    {
                        "generation": 1,
                        "incumbent": "d_seed",
                        "incumbent_after": "d_b1b",
                        "outcome": "adopted",
                        "adopted": "b",
                        "finished": True,
                        "candidates": [{"name": "b", "digest": "d_b1b", "status": "adopted"}],
                        "episodes": ep_g1,
                    },
                    {
                        "generation": 3,
                        "incumbent": "d_b1b",
                        "incumbent_after": "d_b1b",
                        "outcome": "kept",
                        "finished": True,
                        "candidates": [
                            {"name": "a", "digest": "d_g3a", "status": "not_adopted"},
                            {"name": "b", "digest": "d_g3b", "status": "not_adopted"},
                            {"name": "c", "digest": "d_g4b", "status": "not_adopted"},
                        ],
                        "episodes": ep_g3,
                    },
                    {
                        "generation": 5,
                        "incumbent": "d_b1b",
                        "incumbent_after": "d_g5a",
                        "outcome": "adopted",
                        "adopted": "a",
                        "finished": True,
                        "candidates": [
                            {"name": "a", "digest": "d_g5a", "status": "adopted"},
                            {"name": "b", "digest": "d_g5b", "status": "not_adopted"},
                        ],
                        "episodes": ep_g5,
                    },
                ],
            }

            div = version_diversity(view, benches.__getitem__, incumbent="d_g5a", incumbent_score=0.2788)
            pw = div["pairwise"]
            self.assertTrue(pw)

            # 1) Superseded ancestors (d_seed, d_b1b) MUST NEVER appear in pairwise or template_direct_pairwise
            for row in (*pw, *div["template_direct_pairwise"]):
                self.assertNotIn("d_seed", (row["a_digest"], row["b_digest"]))
                self.assertNotIn("d_b1b", (row["a_digest"], row["b_digest"]))

            # 2) err_corr_vs_incumbent STILL tracks d_b1b for diversity/collapse diagnostics
            self.assertIn("d_b1b", div["err_corr_vs_incumbent"])

            # 3) Verify g3a x g3b is actually sub-incumbent (< 0.2788, yet >= 0.2788 - 0.015) with larger
            #    raw blend_gain than g5a x g5b, YET g5a x g5b MUST rank strictly ABOVE g3a x g3b!
            g3_pair = next(r for r in pw if {r["a_digest"], r["b_digest"]} == {"d_g3a", "d_g3b"})
            g5_pair = next(r for r in pw if {r["a_digest"], r["b_digest"]} == {"d_g5a", "d_g5b"})
            self.assertLess(g3_pair["blend_score"], 0.2788)
            self.assertGreaterEqual(g3_pair["blend_score"], 0.2788 - 0.015)
            self.assertGreater(g5_pair["blend_score"], 0.2788)
            self.assertGreater(g3_pair["blend_gain"], g5_pair["blend_gain"])
            self.assertLess(pw.index(g5_pair), pw.index(g3_pair))

            # Every top pair beating incumbent precedes every sub-incumbent pair
            seen_sub_inc = False
            for row in pw:
                if row["blend_score"] <= 0.2788 + 1e-6:
                    seen_sub_inc = True
                else:
                    self.assertFalse(seen_sub_inc, f"Incumbent-beating pair ranked after sub-incumbent: {row}")

            # 4) Top row includes g5a or g5b
            self.assertTrue(
                bool({"d_g5a", "d_g5b"} & {pw[0]["a_digest"], pw[0]["b_digest"]}),
                f"Expected g5a/g5b in top pair, got {pw[0]}",
            )

            # 5) Optional ancestor_digests & tried_pairs kwargs filter cleanly without excluding inc_digest
            div_filtered = version_diversity(
                view,
                benches.__getitem__,
                incumbent="d_g5a",
                incumbent_score=0.2788,
                ancestor_digests=["d_g2a", "d_g5a"],  # d_g5a is current inc -> must NOT be excluded!
                tried_pairs=[("d_g5b", "d_g5a")],  # reversed order must still match!
            )
            for row in div_filtered["pairwise"]:
                self.assertNotIn("d_g2a", (row["a_digest"], row["b_digest"]))
                self.assertNotEqual({row["a_digest"], row["b_digest"]}, {"d_g5a", "d_g5b"})
            self.assertTrue(
                any("d_g5a" in (row["a_digest"], row["b_digest"]) for row in div_filtered["pairwise"])
            )

    def test_no_silent_mixing_of_fixed_replay_with_inflated_multi_agent_episodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_ids = [f"mix.t{i}@2" for i in range(4)]
            benches = {
                tid: synthetic_bench(synthetic_task(id=tid, dataset="mix"), frame=synthetic_frame(days=24, seed=70 + i))
                for i, tid in enumerate(task_ids)
            }

            def _save(name: str, tid: str, score: float, noise_seed: int) -> tuple[str, str]:
                ev = _eval_with_score(benches[tid].stage("model_selection"), score, noise_seed=noise_seed)
                p = root / f"{name}_{tid.replace('@', '_')}.npz"
                save_predictions(p, benches[tid], ev)
                return str(p), file_digest(p)

            ep_g2: list[dict[str, Any]] = []
            ep_g5: list[dict[str, Any]] = []
            tattr_g2_tasks: dict[str, Any] = {}
            for idx, tid in enumerate(task_ids):
                # g2a: multi-agent rewritten episodes on all 4 tasks (inflated 0.31),
                #      but template_attribution predictions only on 3/4 tasks (missing on task 3)!
                p_ep, d_ep = _save("g2a_ep", tid, 0.31, 100 + idx)
                ep_g2.append({
                    "episode": f"ep:g2a:{idx}",
                    "harness": "d_g2a",
                    "role": "candidate",
                    "task": tid,
                    "status": "finished",
                    "score_status": "ok",
                    "score": 0.31,
                    "predictions": p_ep,
                    "predictions_digest": d_ep,
                })
                if idx < 3:
                    p_tpl, d_tpl = _save("g2a_tpl", tid, 0.25, 120 + idx)
                    tattr_g2_tasks[tid] = {
                        "template": {"status": "ok", "score": 0.25, "predictions": p_tpl, "predictions_digest": d_tpl}
                    }
                else:
                    # Missing predictions on 4th task!
                    tattr_g2_tasks[tid] = {"template": {"status": "ok", "score": 0.25}}

                # g2_ep_only: pure multi-agent episodes on all 4 tasks, ZERO template predictions anywhere
                p_eo, d_eo = _save("g2eo", tid, 0.30, 150 + idx)
                ep_g2.append({
                    "episode": f"ep:g2eo:{idx}",
                    "harness": "d_g2eo",
                    "role": "candidate",
                    "task": tid,
                    "status": "finished",
                    "score_status": "ok",
                    "score": 0.30,
                    "predictions": p_eo,
                    "predictions_digest": d_eo,
                })

                # g5a & g5b: fast-track template-only on all 4 tasks
                for lbl, dig, sc, nseed in (("g5a", "d_g5a", 0.28, 200 + idx), ("g5b", "d_g5b", 0.28, 300 + idx)):
                    p_ft, d_ft = _save(lbl, tid, sc, nseed)
                    ep_g5.append({
                        "episode": f"ep:{lbl}:{idx}",
                        "harness": dig,
                        "role": "incumbent" if dig == "d_g5a" else "candidate",
                        "task": tid,
                        "status": "finished",
                        "score_status": "ok",
                        "score": sc,
                        "fast_track": True,
                        "predictions": p_ft,
                        "predictions_digest": d_ft,
                    })

            view = {
                "seed": {"digest": "d_seed"},
                "incumbent": "d_g5a",
                "rounds": [
                    {
                        "generation": 2,
                        "incumbent": "d_seed",
                        "finished": True,
                        "candidates": [
                            {"name": "a", "digest": "d_g2a", "status": "not_adopted"},
                            {"name": "b", "digest": "d_g2eo", "status": "not_adopted"},
                        ],
                        "episodes": ep_g2,
                        "template_attribution": {
                            "status": "partial",
                            "arms": {"a": {"harness": "d_g2a", "tasks": tattr_g2_tasks}},
                        },
                    },
                    {
                        "generation": 5,
                        "incumbent": "d_g5a",
                        "finished": True,
                        "candidates": [{"name": "b", "digest": "d_g5b", "status": "not_adopted"}],
                        "episodes": ep_g5,
                    },
                ],
            }
            div = version_diversity(view, benches.__getitem__, incumbent="d_g5a", incumbent_score=0.28)
            pw = div["pairwise"]

            # (g5a, g2a) MUST stay on pure 3-task template_direct (NEVER mixed 4-task fast_track x multi-agent!)
            pair_5a_2a = next(r for r in pw if {r["a_digest"], r["b_digest"]} == {"d_g5a", "d_g2a"})
            self.assertEqual(pair_5a_2a["eval_basis"], "template_direct")
            self.assertEqual(pair_5a_2a["tasks"], 3)
            self.assertNotIn("episode_blend", pair_5a_2a)

            # (g5a, g5b) is pure 4-task template_direct -> ranks ahead of 3-task (g5a, g2a)
            pair_5a_5b = next(r for r in pw if {r["a_digest"], r["b_digest"]} == {"d_g5a", "d_g5b"})
            self.assertEqual(pair_5a_5b["eval_basis"], "template_direct")
            self.assertEqual(pair_5a_5b["tasks"], 4)
            self.assertLess(pw.index(pair_5a_5b), pw.index(pair_5a_2a))

            # (g5a, g2eo): fast_track-only vs agent-only with ZERO shared pure eval basis -> NEVER silently mixed!
            self.assertFalse(
                any({r["a_digest"], r["b_digest"]} == {"d_g5a", "d_g2eo"} for r in pw)
            )
            # (g2a, g2eo): both have pure 4-task agent episodes -> clean apples-to-apples episode pair!
            pair_2a_2eo = next(r for r in pw if {r["a_digest"], r["b_digest"]} == {"d_g2a", "d_g2eo"})
            self.assertEqual(pair_2a_2eo["eval_basis"], "episode")
            self.assertEqual(pair_2a_2eo["tasks"], 4)


class TestV24Task4OperatorScheduleUnusedAcquiredAndIncumbentModeB(unittest.TestCase):
    """Task 4 [P2]: Surface unused_acquired even when stagnant_rounds == 0 and incumbent-lacks-Mode-B at gen >= 3."""

    def test_run2_unused_acquired_surfaced_even_when_stagnant_rounds_zero(self) -> None:
        unused_items = ["google/timesfm-2.5-200m-pytorch", "neuralforecast", "GreenLight"]
        sched_zero_stag = operator_schedule_section(
            ["a", "b", "c"],
            generation=4,
            incumbent_families=("gbdt", "linear_ridge"),
            used_families=("gbdt", "linear_ridge", "deep_ts"),
            mode_b=True,
            mode_b_pretrained=False,
            mode_b_training=True,
            model_artifact_count=1,
            stagnant_rounds=0,
            unused_acquired=unused_items,
        )
        self.assertIn("已获取但尚未使用的外部资源提醒", sched_zero_stag)
        for item in unused_items:
            self.assertIn(f"`{item}`", sched_zero_stag)
        self.assertIn("成对消融", sched_zero_stag)
        self.assertIn("停止继续获取", sched_zero_stag)

        # When stagnant_rounds >= 1, stagnation GPU nudge covers unused_acquired without printing it twice
        sched_stag = operator_schedule_section(
            ["a", "b"],
            generation=5,
            incumbent_families=("gbdt",),
            used_families=("gbdt", "deep_ts"),
            mode_b=True,
            mode_b_pretrained=False,
            mode_b_training=True,
            model_artifact_count=1,
            stagnant_rounds=2,
            unused_acquired=unused_items,
        )
        self.assertIn("停滞破局 GPU / 已获取资源探索建议", sched_stag)
        self.assertNotIn("已获取但尚未使用的外部资源提醒", sched_stag)
        for item in unused_items:
            self.assertEqual(sched_stag.count(f"`{item}`"), 1)

    def test_incumbent_lacks_mode_b_reminder_gen3_plus_distinct_from_mode_b_unexplored(self) -> None:
        # Earlier candidate tried deep_ts (so mode_b_unexplored is False), yet incumbent at gen=3 has ZERO Mode B!
        sched_g3 = operator_schedule_section(
            ["a", "b"],
            generation=3,
            incumbent_families=("gbdt", "linear_ridge"),
            used_families=("gbdt", "linear_ridge", "deep_ts"),
            mode_b=True,
            mode_b_pretrained=False,
            mode_b_training=True,
            model_artifact_count=1,
            stagnant_rounds=0,
        )
        self.assertNotIn("Mode B 尚未激活提醒", sched_g3)
        self.assertIn("在任版本尚未集成 Mode B 模型/制品提醒（第 3 代）", sched_g3)
        self.assertNotIn("`standalone_artifact`", sched_g3)
        for brand in ("chronos3_cov", "timesfm25", "tabpfn_v2", "tabicl_v2"):
            self.assertNotIn(brand, sched_g3)

        # Gen 2: too early -> incumbent-lacks-Mode-B reminder must NOT fire
        sched_g2 = operator_schedule_section(
            ["a", "b"],
            generation=2,
            incumbent_families=("gbdt", "linear_ridge"),
            used_families=("gbdt", "linear_ridge", "deep_ts"),
            mode_b=True,
            mode_b_pretrained=False,
            mode_b_training=True,
            model_artifact_count=1,
            stagnant_rounds=0,
        )
        self.assertNotIn("在任版本尚未集成 Mode B 模型/制品提醒", sched_g2)

        # Incumbent already contains a Mode B family -> must NOT fire
        sched_has_mb = operator_schedule_section(
            ["a", "b"],
            generation=4,
            incumbent_families=("gbdt", "deep_ts"),
            used_families=("gbdt", "deep_ts"),
            mode_b=True,
            mode_b_pretrained=False,
            mode_b_training=True,
            model_artifact_count=1,
            stagnant_rounds=0,
        )
        self.assertNotIn("在任版本尚未集成 Mode B 模型/制品提醒", sched_has_mb)

        # Mode A (mode_b=False, mode_b_training=False): ZERO Mode B or unused_acquired reminders
        sched_mode_a = operator_schedule_section(
            ["a", "b"],
            generation=4,
            incumbent_families=("gbdt",),
            used_families=("gbdt",),
            mode_b=False,
            stagnant_rounds=0,
            unused_acquired=["neuralforecast"],
        )
        self.assertNotIn("在任版本尚未集成 Mode B 模型/制品提醒", sched_mode_a)
        self.assertNotIn("已获取但尚未使用的外部资源提醒", sched_mode_a)


if __name__ == "__main__":
    unittest.main()
