"""V25 principled fixes for ensemble.py and evidence.py.

Reproduces all 3 live & adversarial audit findings and verifies edge-case invariants:
1. [P1] version_diversity() cross-scale mismatch: template_direct pairs compare against
        incumbent's template-direct baseline (explicit or auto-derived from tpl_evals /
        template_attribution on matching tasks) and record ``incumbent_ref_score``, while
        episode pairs compare against agent-episode ``incumbent_score``.
2. [P1] contrast_pairs() & write_evidence() widest: excludes degenerate zero-progress
        timeout episodes and tier-sorts post-seed/incumbent contrasts ahead of obsolete
        Gen-0 seed fallback pairs once incumbent != seed (keeping Gen 0 unchanged).
3. [P2] _extract_verified_inner_discoveries(): computes ``lift_vs_inc`` before the +0.02
        own-template pre-filter when incumbent != seed, admitting late-gen verified
        breakthroughs beating both own template (>= +0.005) and incumbent template
        (>= +0.005) while preserving the >= +0.02 bar for non-incumbent-beating/seed runs.
"""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from ecogym.episodes.judge import file_digest, save_predictions
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.ensemble import version_diversity
from ecogym.evolution.evidence import (
    _extract_verified_inner_discoveries,
    contrast_pairs,
    contrasts,
    triage,
    write_evidence,
)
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
        Genome(f"v25-test-{noise_seed}", {}),
        stage,
        pred,
        np.zeros(len(stage.cells), dtype=int),
    )


def _eval_with_exact_err_vector(
    stage: Any,
    target_score: float,
    *,
    sign: float,
    orth_mix: float,
    seed: int = 999,
) -> Evaluation:
    """Create an Evaluation with opposite-sign orthogonal error components so 50/50 blend gain is exact."""

    obs = np.asarray(stage.observed, dtype=np.float64)
    baseline = np.asarray(stage.baseline, dtype=np.float64)
    base_err = obs - baseline
    scale = max(0.0, 1.0 - float(target_score))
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
        out_err[ci, mask] = scale * (base_mix * b + sign * orth_mix * p)
    pred = obs - out_err
    return Evaluation(
        Genome(f"v25-exact-{sign:+.0f}", {}),
        stage,
        pred,
        np.zeros(len(stage.cells), dtype=int),
    )


class TestV25Task1EnsembleCrossScaleAlignment(unittest.TestCase):
    """Task 1 [P1]: template_direct pairs compare on template scale, never against agent incumbent_score."""

    def test_adversarial_template_direct_synergy_outranks_negative_synergy_agent_pair(self) -> None:
        # Reproduce exact adversarial V24 audit scenario:
        # - incumbent agent score = 0.35, incumbent template_direct score = 0.15
        # - template_direct synergy pair: A (0.15) x B (0.16) -> 50/50 blend ~= 0.2096 (blend_gain ~= +0.0496,
        #   excess_over_incumbent = +0.0596 > 0 -> Tier 0!)
        # - negative-synergy agent episode pair: C (0.360) x D (0.354) -> blend ~= 0.357 (blend_gain < 0, Tier 1)
        #   plus a sub-incumbent agent pair: E (0.340) x F (0.340) -> blend ~= 0.349 (Tier 3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_ids = [f"adv.t{i}@2" for i in range(4)]
            benches = {
                tid: synthetic_bench(
                    synthetic_task(id=tid, dataset="adv"),
                    frame=synthetic_frame(days=24, seed=10 + i),
                )
                for i, tid in enumerate(task_ids)
            }

            def _save_ev(name: str, tid: str, ev: Evaluation) -> tuple[str, str]:
                p = root / f"{name}_{tid.replace('@', '_')}.npz"
                save_predictions(p, benches[tid], ev)
                return str(p), file_digest(p)

            # For A (score 0.15, err norm 0.85) and B (score 0.16, err norm 0.84) with opposite orth component:
            # midpoint err norm = sqrt((0.845 * base_mix)^2 + (0.005 * orth_mix)^2) ~= 0.845 * base_mix.
            # Solve 1 - 0.845 * base_mix = 0.2096 -> base_mix = 0.7904 / 0.845 = 0.9353846 -> orth_mix ~= 0.353632.
            orth_exact = float(np.sqrt(1.0 - (0.7904 / 0.845) ** 2))

            episodes: list[dict[str, Any]] = []
            tattr_arms: dict[str, dict[str, Any]] = {
                "inc": {"harness": "d_inc", "tasks": {}},
                "tpl_b": {"harness": "d_tpl_b", "tasks": {}},
            }
            for idx, tid in enumerate(task_ids):
                stage = benches[tid].stage("model_selection")

                # Incumbent agent episode (0.35) + template_attribution fixed_replay (0.15)
                ev_inc_ep = _eval_with_score(stage, 0.35, noise_seed=0)
                p_inc_ep, d_inc_ep = _save_ev("inc_ep", tid, ev_inc_ep)
                episodes.append({
                    "episode": f"ep:inc:{idx}",
                    "harness": "d_inc",
                    "role": "incumbent",
                    "task": tid,
                    "status": "finished",
                    "score_status": "ok",
                    "score": 0.35,
                    "predictions": p_inc_ep,
                    "predictions_digest": d_inc_ep,
                })
                ev_inc_tpl = _eval_with_exact_err_vector(stage, 0.15, sign=+1.0, orth_mix=orth_exact, seed=500 + idx)
                p_inc_tpl, d_inc_tpl = _save_ev("inc_tpl", tid, ev_inc_tpl)
                tattr_arms["inc"]["tasks"][tid] = {
                    "template": {
                        "status": "ok",
                        "score": 0.15,
                        "predictions": p_inc_tpl,
                        "predictions_digest": d_inc_tpl,
                    }
                }

                # Candidate tpl_b: template_attribution fixed_replay (0.16) complementary to inc (0.15)
                # Blend(d_inc, d_tpl_b) ~= 0.2096, blend_gain ~= +0.0496, excess_over_incumbent ~= +0.0596!
                ev_tb_tpl = _eval_with_exact_err_vector(stage, 0.16, sign=-1.0, orth_mix=orth_exact, seed=500 + idx)
                p_tb_tpl, d_tb_tpl = _save_ev("tb_tpl", tid, ev_tb_tpl)
                tattr_arms["tpl_b"]["tasks"][tid] = {
                    "template": {
                        "status": "ok",
                        "score": 0.16,
                        "predictions": p_tb_tpl,
                        "predictions_digest": d_tb_tpl,
                    }
                }

                # Agent-episode-only candidates C (0.360) and D (0.354) with identical error direction ->
                # 50/50 blend = 0.3570 (blend_gain = -0.0030 < 0, negative synergy!)
                for lbl, dig, sc in (("ep_c", "d_ep_c", 0.360), ("ep_d", "d_ep_d", 0.354)):
                    ev_ep = _eval_with_score(stage, sc, noise_seed=0)
                    p_ep, d_ep = _save_ev(lbl, tid, ev_ep)
                    episodes.append({
                        "episode": f"ep:{lbl}:{idx}",
                        "harness": dig,
                        "role": "candidate",
                        "task": tid,
                        "status": "finished",
                        "score_status": "ok",
                        "score": sc,
                        "predictions": p_ep,
                        "predictions_digest": d_ep,
                    })

            view = {
                "seed": {"digest": "d_seed"},
                "incumbent": "d_inc",
                "rounds": [
                    {
                        "generation": 2,
                        "incumbent": "d_inc",
                        "finished": True,
                        "candidates": [
                            {"name": "a", "digest": "d_tpl_b", "status": "not_adopted"},
                            {"name": "b", "digest": "d_ep_c", "status": "not_adopted"},
                            {"name": "c", "digest": "d_ep_d", "status": "not_adopted"},
                        ],
                        "episodes": episodes,
                        "template_attribution": {"status": "ok", "arms": tattr_arms},
                    }
                ],
            }

            # 1) Auto-derived incumbent template baseline (incumbent_template_score=None, incumbent_score=0.35)
            div_auto = version_diversity(
                view,
                benches.__getitem__,
                incumbent="d_inc",
                incumbent_score=0.35,
            )
            # 2) Explicit incumbent_template_score=0.15
            div_explicit = version_diversity(
                view,
                benches.__getitem__,
                incumbent="d_inc",
                incumbent_score=0.35,
                incumbent_template_score=0.15,
            )
            # 3) Both incumbent_score=None and incumbent_template_score=None: auto-derives BOTH
            #    baselines on their own respective scales (0.15 for template_direct, 0.35 for episode!)
            div_both_auto = version_diversity(
                view,
                benches.__getitem__,
                incumbent="d_inc",
            )

            for label, div in (
                ("auto", div_auto),
                ("explicit", div_explicit),
                ("both_auto", div_both_auto),
            ):
                pw = div["pairwise"]
                self.assertTrue(pw, label)
                tpl_pair = next(r for r in pw if {r["a_digest"], r["b_digest"]} == {"d_inc", "d_tpl_b"})
                ep_pair = next(r for r in pw if {r["a_digest"], r["b_digest"]} == {"d_ep_c", "d_ep_d"})

                # Exact same-scale template_direct diagnostics
                self.assertEqual(tpl_pair["eval_basis"], "template_direct", label)
                self.assertAlmostEqual(tpl_pair["blend_score"], 0.2096, places=3)
                self.assertAlmostEqual(tpl_pair["blend_gain"], 0.0496, places=3)
                self.assertAlmostEqual(tpl_pair["incumbent_ref_score"], 0.15, places=5)
                self.assertAlmostEqual(tpl_pair["excess_over_incumbent"], 0.0596, places=3)
                self.assertGreater(tpl_pair["excess_over_incumbent"], 0.0)

                # Episode pair stays on agent-episode scale (ref 0.35) with negative synergy
                self.assertEqual(ep_pair["eval_basis"], "episode", label)
                self.assertAlmostEqual(ep_pair["incumbent_ref_score"], 0.35, places=5)
                self.assertLess(ep_pair["blend_gain"], 0.0)
                self.assertAlmostEqual(ep_pair["excess_over_incumbent"], 0.007, places=3)

                # Template-direct Tier-0 synergy pair MUST rank #1 ahead of negative-synergy agent episode pair!
                self.assertEqual(
                    {pw[0]["a_digest"], pw[0]["b_digest"]},
                    {"d_inc", "d_tpl_b"},
                    f"[{label}] Expected template_direct synergy pair at #1, got {pw}",
                )
                self.assertLess(pw.index(tpl_pair), pw.index(ep_pair), label)

                # template_direct_pairwise carries the exact same same-scale excess & incumbent_ref_score
                self.assertEqual(len(div["template_direct_pairwise"]), 1)
                td_row = div["template_direct_pairwise"][0]
                self.assertAlmostEqual(td_row["incumbent_ref_score"], 0.15, places=5)
                self.assertAlmostEqual(td_row["excess_over_incumbent"], 0.0596, places=3)

    def test_scalar_template_attribution_partial_task_match_and_no_cross_scale_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_ids = [f"part.t{i}@2" for i in range(4)]
            benches = {
                tid: synthetic_bench(
                    synthetic_task(id=tid, dataset="part"),
                    frame=synthetic_frame(days=24, seed=40 + i),
                )
                for i, tid in enumerate(task_ids)
            }

            def _save_ev(name: str, tid: str, ev: Evaluation) -> tuple[str, str]:
                p = root / f"{name}_{tid.replace('@', '_')}.npz"
                save_predictions(p, benches[tid], ev)
                return str(p), file_digest(p)

            # Incumbent has scalar-only template_attribution (NO .npz for incumbent!):
            # t0=0.10, t1=0.10 (easy-to-beat subset mean=0.10), t2=0.30, t3=0.30 (global mean=0.20).
            inc_tpl_scores = {task_ids[0]: 0.10, task_ids[1]: 0.10, task_ids[2]: 0.30, task_ids[3]: 0.30}
            tattr_inc_tasks = {
                tid: {"template": {"status": "ok", "score": sc}}
                for tid, sc in inc_tpl_scores.items()
            }
            tattr_a_tasks: dict[str, Any] = {}
            tattr_b_tasks: dict[str, Any] = {}
            ep_entries: list[dict[str, Any]] = []

            for idx, tid in enumerate(task_ids):
                stage = benches[tid].stage("model_selection")
                ev_inc_ep = _eval_with_score(stage, 0.38, noise_seed=0)
                p_ie, d_ie = _save_ev("inc_ep", tid, ev_inc_ep)
                ep_entries.append({
                    "episode": f"ep:inc:{idx}",
                    "harness": "d_inc",
                    "role": "incumbent",
                    "task": tid,
                    "status": "finished",
                    "score_status": "ok",
                    "score": 0.38,
                    "predictions": p_ie,
                    "predictions_digest": d_ie,
                })
                # Pair (d_a, d_b) has template predictions ONLY on t0 & t1 with score 0.14 -> blend > 0.14
                if idx < 2:
                    ev_a = _eval_with_exact_err_vector(stage, 0.14, sign=+1.0, orth_mix=0.25, seed=800 + idx)
                    ev_b = _eval_with_exact_err_vector(stage, 0.14, sign=-1.0, orth_mix=0.25, seed=800 + idx)
                    pa, da = _save_ev("ta", tid, ev_a)
                    pb, db = _save_ev("tb", tid, ev_b)
                    tattr_a_tasks[tid] = {
                        "template": {"status": "ok", "score": 0.14, "predictions": pa, "predictions_digest": da}
                    }
                    tattr_b_tasks[tid] = {
                        "template": {"status": "ok", "score": 0.14, "predictions": pb, "predictions_digest": db}
                    }

            view = {
                "seed": {"digest": "d_seed"},
                "incumbent": "d_inc",
                "rounds": [
                    {
                        "generation": 2,
                        "incumbent": "d_inc",
                        "finished": True,
                        "candidates": [
                            {"name": "a", "digest": "d_a", "status": "not_adopted"},
                            {"name": "b", "digest": "d_b", "status": "not_adopted"},
                        ],
                        "episodes": ep_entries,
                        "template_attribution": {
                            "status": "partial",
                            "arms": {
                                "inc": {"harness": "d_inc", "tasks": tattr_inc_tasks},
                                "a": {"harness": "d_a", "tasks": tattr_a_tasks},
                                "b": {"harness": "d_b", "tasks": tattr_b_tasks},
                            },
                        },
                    }
                ],
            }

            # 1) Scalar-only template_attribution auto-derives exact common-task baseline
            #    (0.10 on t0,t1 — NOT global 0.20 or agent 0.38!)
            div = version_diversity(view, benches.__getitem__, incumbent="d_inc", incumbent_score=0.38)
            row = next(r for r in div["pairwise"] if {r["a_digest"], r["b_digest"]} == {"d_a", "d_b"})
            self.assertEqual(row["eval_basis"], "template_direct")
            self.assertEqual(row["tasks"], 2)
            self.assertAlmostEqual(row["incumbent_ref_score"], 0.10, places=5)
            self.assertGreater(row["excess_over_incumbent"], 0.04)

            # 2) Even if incumbent_template_score=0.20 (4-task global mean) is passed, partial 2-task pair still
            #    uses exact common-task incumbent template mean 0.10 to prevent subset-difficulty bias!
            div_exp = version_diversity(
                view,
                benches.__getitem__,
                incumbent="d_inc",
                incumbent_score=0.38,
                incumbent_template_score=0.20,
            )
            row_exp = next(r for r in div_exp["pairwise"] if {r["a_digest"], r["b_digest"]} == {"d_a", "d_b"})
            self.assertAlmostEqual(row_exp["incumbent_ref_score"], 0.10, places=5)

            # 3) If incumbent has ZERO template scores anywhere and incumbent_template_score=None,
            #    template_direct pair MUST NOT subtract cross-scale agent incumbent_score (0.38)!
            view_no_inc_tpl = {
                "seed": {"digest": "d_seed"},
                "incumbent": "d_inc",
                "rounds": [
                    {
                        "generation": 2,
                        "incumbent": "d_inc",
                        "finished": True,
                        "candidates": [
                            {"name": "a", "digest": "d_a", "status": "not_adopted"},
                            {"name": "b", "digest": "d_b", "status": "not_adopted"},
                        ],
                        "episodes": ep_entries,
                        "template_attribution": {
                            "status": "partial",
                            "arms": {
                                "a": {"harness": "d_a", "tasks": tattr_a_tasks},
                                "b": {"harness": "d_b", "tasks": tattr_b_tasks},
                            },
                        },
                    }
                ],
            }
            div_no_tpl = version_diversity(
                view_no_inc_tpl, benches.__getitem__, incumbent="d_inc", incumbent_score=0.38
            )
            row_no_tpl = next(
                r for r in div_no_tpl["pairwise"] if {r["a_digest"], r["b_digest"]} == {"d_a", "d_b"}
            )
            self.assertNotIn("excess_over_incumbent", row_no_tpl)
            self.assertNotIn("incumbent_ref_score", row_no_tpl)


class TestV25Task2ContrastPairsFilteringAndTiering(unittest.TestCase):
    """Task 2 [P1]: Exclude degenerate zero-progress timeouts & demote obsolete seed pairs when incumbent != seed."""

    @staticmethod
    def _mk_ep(
        ep_id: str,
        harness: str,
        task: str,
        score: float,
        *,
        status: str = "finished",
        score_status: str = "ok",
        submissions: list[dict[str, Any]] | None = None,
        finished_extra: dict[str, Any] | None = None,
        scored_extra: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        subs = [{"n": 1, "note": "submitted model"}] if submissions is None else submissions
        fin = {"status": status, "seconds": 120.0, "tokens": 12_000, **(finished_extra or {})}
        sc = {"score": score, "status": score_status, "start": False, "n": 1, **(scored_extra or {})}
        item = {
            "episode": ep_id,
            "task": task,
            "harness": harness,
            "status": status,
            "score": score,
            "score_status": score_status,
            "score_rejudged": False,
        }
        rec = {
            "episode": ep_id,
            "task_id": task,
            "status": status,
            "harness": {"digest": harness},
            "scored": sc,
            "finished": fin,
            "submissions": subs,
            "evaluations": [],
            "notes": [],
            "questions": [],
        }
        return item, rec

    def test_run4_gen8_excludes_degenerate_timeout_and_prioritizes_live_contrasts(self) -> None:
        d_seed = "seed000000000001"
        d_g2a = "g2a0000000000002"
        d_g3b = "g3b0000000000003"

        # Exact Run #4 Gen 8 bug: Gen 1 seed finished (0.2951) vs Gen 0 seed timeout (0.0000, stalled=844.9s)
        it_s_good, r_s_good = self._mk_ep("ep:065b20019235", d_seed, "t1", 0.2951)
        it_s_to, r_s_to = self._mk_ep(
            "ep:49bc7968cf33",
            d_seed,
            "t1",
            0.0000,
            status="timeout",
            submissions=[],
            finished_extra={"stalled_seconds": 844.9, "seconds": 900.0},
            scored_extra={"start": True},
        )
        # Live post-seed g2a (incumbent) and g3b contrasts
        it_g2a_hi, r_g2a_hi = self._mk_ep("ep:g2a_hi", d_g2a, "t1", 0.2850)
        it_g2a_lo, r_g2a_lo = self._mk_ep("ep:g2a_lo", d_g2a, "t1", 0.2350)
        it_g3b_hi, r_g3b_hi = self._mk_ep("ep:g3b_hi", d_g3b, "t2", 0.3100)
        it_g3b_lo, r_g3b_lo = self._mk_ep("ep:g3b_lo", d_g3b, "t2", 0.2450)

        view = {
            "seed": {"digest": d_seed},
            "incumbent": d_g2a,
            "rounds": [
                {"generation": 0, "incumbent": d_seed, "finished": True, "episodes": [it_s_to]},
                {"generation": 1, "incumbent": d_seed, "finished": True, "episodes": [it_s_good]},
                {"generation": 2, "incumbent": d_g2a, "finished": True, "episodes": [it_g2a_hi, it_g2a_lo]},
                {"generation": 3, "incumbent": d_g2a, "finished": True, "episodes": [it_g3b_hi, it_g3b_lo]},
            ],
        }
        records = {
            r["episode"]: r
            for r in (r_s_good, r_s_to, r_g2a_hi, r_g2a_lo, r_g3b_hi, r_g3b_lo)
        }

        pairs = contrast_pairs(view, records)
        # Degenerate timeout ep:49bc7968cf33 MUST be excluded -> zero bogus seed gap=0.2951 pair!
        self.assertEqual([(h, t) for _, h, t, _ in pairs], [(d_g3b, "t2"), (d_g2a, "t1")])
        self.assertAlmostEqual(pairs[0][0], 0.0650, places=4)
        self.assertAlmostEqual(pairs[1][0], 0.0500, places=4)

    def test_run3_gen9_post_seed_tier0_outranks_seed_fallback_and_timeout_variants(self) -> None:
        d_seed = "eefbf41f00000000"
        d_g8b = "g8b0000000000008"
        d_g9a = "g9a0000000000009"

        eps: list[tuple[dict[str, Any], dict[str, Any]]] = [
            # 4 genuine finished Gen-0 seed pairs with huge gaps (0.20..0.28)
            self._mk_ep("ep:75d98da5ec85", d_seed, "t1", 0.300),
            self._mk_ep("ep:b252d9558e9f", d_seed, "t1", 0.020),
            self._mk_ep("ep:s_t2_hi", d_seed, "t2", 0.280),
            self._mk_ep("ep:s_t2_lo", d_seed, "t2", 0.040),
            self._mk_ep("ep:s_t3_hi", d_seed, "t3", 0.260),
            self._mk_ep("ep:s_t3_lo", d_seed, "t3", 0.050),
            self._mk_ep("ep:s_t4_hi", d_seed, "t4", 0.250),
            self._mk_ep("ep:s_t4_lo", d_seed, "t4", 0.050),
            # Post-seed live contrasts (smaller gaps than seed, yet MUST outrank all seed pairs!):
            # g8b includes a legitimate submitted timeout (positive score, ok judge status) -> kept!
            self._mk_ep("ep:g8b_hi", d_g8b, "t1", 0.340),
            self._mk_ep("ep:g8b_to_valid", d_g8b, "t1", 0.280, status="timeout", submissions=[{"n": 1}]),
            # Degenerate timeouts on g8b that MUST be filtered out so they don't distort the pair:
            self._mk_ep("ep:g8b_to_nosub", d_g8b, "t1", 0.200, status="timeout", submissions=[]),
            self._mk_ep(
                "ep:g8b_to_zero", d_g8b, "t1", 0.000, status="timeout", submissions=[{"n": 1}]
            ),
            self._mk_ep(
                "ep:g8b_to_crash",
                d_g8b,
                "t1",
                0.150,
                status="timeout",
                submissions=[{"n": 1}],
                score_status="error",
                scored_extra={"rejudged": {"status": "error"}},
            ),
            # Current incumbent g9a live contrast
            self._mk_ep("ep:g9a_hi", d_g9a, "t2", 0.350),
            self._mk_ep("ep:g9a_lo", d_g9a, "t2", 0.310),
        ]
        view = {
            "seed": {"digest": d_seed},
            "incumbent": d_g9a,
            "rounds": [
                {"generation": 0, "incumbent": d_seed, "finished": True, "episodes": [it for it, _ in eps[:8]]},
                {"generation": 9, "incumbent": d_g9a, "finished": True, "episodes": [it for it, _ in eps[8:]]},
            ],
        }
        records = {rec["episode"]: rec for _, rec in eps}

        pairs = contrast_pairs(view, records)
        # Tier 0 (post-seed: g8b gap=0.060, g9a gap=0.040) MUST precede ALL 4 Tier 1 seed fallback pairs!
        self.assertEqual([h for _, h, _, _ in pairs[:2]], [d_g8b, d_g9a])
        self.assertEqual([h for _, h, _, _ in pairs[2:]], [d_seed, d_seed, d_seed, d_seed])
        # Verify degenerate g8b timeouts were excluded, leaving ep:g8b_to_valid (0.280) as worst of g8b
        g8b_eps = [r["episode"] for r in pairs[0][3]]
        self.assertEqual(g8b_eps, ["ep:g8b_to_valid", "ep:g8b_hi"])
        self.assertAlmostEqual(pairs[0][0], 0.060, places=4)

        # Contrasts markdown puts Tier-0 post-seed headings first
        md = contrasts(view, records, {d_seed: "seed", d_g8b: "g8b", d_g9a: "g9a"}, {})
        self.assertLess(md.index("ep:g8b_hi"), md.index("ep:75d98da5ec85"))
        self.assertLess(md.index("ep:g9a_hi"), md.index("ep:75d98da5ec85"))

        # Gen 0 (incumbent == seed) keeps original behavior unchanged: widest seed gap first!
        view_gen0 = {
            "seed": {"digest": d_seed},
            "incumbent": d_seed,
            "rounds": view["rounds"],
        }
        pairs_gen0 = contrast_pairs(view_gen0, records)
        self.assertEqual(pairs_gen0[0][1], d_seed)
        self.assertAlmostEqual(pairs_gen0[0][0], 0.280, places=4)

    def test_write_evidence_widest_skips_obsolete_seed_after_adoption_but_keeps_on_gen0(self) -> None:
        d_seed = "seed000000000010"
        d_g2a = "g2a0000000000020"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = Ledger(root / "ledger.sqlite")
            trajs = root / "trajs"
            trajs.mkdir()

            def _log_ep(ep_id: str, harness: str, task: str, score: float) -> dict[str, Any]:
                tdir = trajs / ep_id.replace(":", "-")
                tdir.mkdir(parents=True, exist_ok=True)
                with gzip.open(tdir / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as gz:
                    gz.write(json.dumps({
                        "seq": 1,
                        "status": 200,
                        "path": "/v1/chat/completions",
                        "request": {"messages": [{"role": "user", "content": f"solve {ep_id}"}]},
                        "reply": {"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}},
                    }) + "\n")
                ledger.append(ep_id, "episode_started", {
                    "task_id": task,
                    "harness": {"digest": harness, "name": harness[:4]},
                    "model": "test-model",
                    "minutes": 5,
                    "tokens": 1000,
                    "start": {"local": {"score": 0.0}},
                })
                ledger.append(ep_id, "episode_submitted", {
                    "n": 1, "accepted": True, "replaces_start": True,
                    "local": {"score": score, "status": "ok"},
                })
                ledger.append(ep_id, "episode_scored", {
                    "score": score, "status": "ok", "start": False, "n": 1, "origins": 5, "coverage": 1.0,
                    "cells": [{"cell": "y@1", "skill": score, "rmse": 1.0, "baseline_rmse": 1.2}],
                })
                ledger.append(ep_id, "episode_finished", {
                    "status": "finished", "seconds": 30.0, "tokens": 500, "metered_tokens": 500,
                    "trajectory": {"dir": str(tdir)},
                })
                return {
                    "episode": ep_id, "task": task, "harness": harness, "role": "incumbent",
                    "status": "finished", "score": score, "score_status": "ok",
                }

            try:
                it_s_hi = _log_ep("ep:seed_hi", d_seed, "t1", 0.29)
                it_s_lo = _log_ep("ep:seed_lo", d_seed, "t1", 0.03)
                it_g_hi = _log_ep("ep:g2a_hi", d_g2a, "t1", 0.34)
                it_g_lo = _log_ep("ep:g2a_lo", d_g2a, "t1", 0.29)

                # Case 1: Gen 0 (incumbent == seed) -> widest returns the seed pair!
                view_gen0 = {
                    "seed": {"digest": d_seed, "name": "seed"},
                    "incumbent": d_seed,
                    "suite": {"id": "demo", "train": ["t1"]},
                    "config": {},
                    "rounds": [
                        {
                            "generation": 0,
                            "incumbent": d_seed,
                            "finished": True,
                            "candidates": [],
                            "episodes": [it_s_hi, it_s_lo],
                        },
                    ],
                }
                res_gen0 = write_evidence(
                    root / "ev_gen0", ledger=ledger, view=view_gen0, tasks=["t1"],
                    names={d_seed: "seed"}, prior=[],
                )
                self.assertEqual(
                    res_gen0["widest"],
                    ["episodes/ep-seed_hi/transcript.md", "episodes/ep-seed_lo/transcript.md"],
                )

                # Case 2: Post-adoption (incumbent == g2a != seed) with ONLY obsolete seed contrast -> widest is None!
                view_only_seed = {
                    "seed": {"digest": d_seed, "name": "seed"},
                    "incumbent": d_g2a,
                    "suite": {"id": "demo", "train": ["t1"]},
                    "config": {},
                    "rounds": [
                        {
                            "generation": 0,
                            "incumbent": d_seed,
                            "finished": True,
                            "candidates": [],
                            "episodes": [it_s_hi, it_s_lo],
                        },
                        {
                            "generation": 2,
                            "incumbent": d_g2a,
                            "finished": True,
                            "candidates": [],
                            "episodes": [it_g_hi],
                        },
                    ],
                }
                res_only_seed = write_evidence(
                    root / "ev_only_seed", ledger=ledger, view=view_only_seed, tasks=["t1"],
                    names={d_seed: "seed", d_g2a: "g2a"}, prior=[],
                )
                self.assertIsNone(res_only_seed["widest"])

                # Case 3: Post-adoption with BOTH post-seed (gap=0.05) and seed (gap=0.26) -> widest picks post-seed!
                view_both = {
                    "seed": {"digest": d_seed, "name": "seed"},
                    "incumbent": d_g2a,
                    "suite": {"id": "demo", "train": ["t1"]},
                    "config": {},
                    "rounds": [
                        {
                            "generation": 0,
                            "incumbent": d_seed,
                            "finished": True,
                            "candidates": [],
                            "episodes": [it_s_hi, it_s_lo],
                        },
                        {
                            "generation": 2,
                            "incumbent": d_g2a,
                            "finished": True,
                            "candidates": [],
                            "episodes": [it_g_hi, it_g_lo],
                        },
                    ],
                }
                res_both = write_evidence(
                    root / "ev_both", ledger=ledger, view=view_both, tasks=["t1"],
                    names={d_seed: "seed", d_g2a: "g2a"}, prior=[],
                )
                self.assertEqual(
                    res_both["widest"],
                    ["episodes/ep-g2a_hi/transcript.md", "episodes/ep-g2a_lo/transcript.md"],
                )
            finally:
                ledger.close()


class TestV25Task3VerifiedInnerDiscoveriesLateGenBreakthroughs(unittest.TestCase):
    """Task 3 [P2]: Admit late-gen incumbent-beating inner discoveries (>= +0.005 own & vs incumbent)."""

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
            "scored": {"score": hid_score, "start": False, "n": 1, "digest": f"dig_{ep_id}", "seconds": 12.0},
            "start": {"local": {"score": 0.0}},
            "submissions": [{"n": 1, "note": note}],
            "evaluations": [],
        }
        return item, rec

    def test_run3_gen10_incumbent_beating_breakthroughs_surface_above_older_sub_incumbent_episodes(self) -> None:
        d_seed = "seed000000000000"
        d_g2a = "g2a0000000000002"
        d_g9b = "g9b0000000000009"
        names = {d_seed: "seed", d_g2a: "g2a", d_g9b: "g9b"}

        # Exact Run #3 Gen 10 live breakthroughs (all < +0.02 own lift, all >= +0.005 over own tpl & g9b!)
        late_gen_specs = [
            ("ep:def04535d24c", d_g9b, "b1.control@2", 0.2472, "late-gen breakthrough +0.0175 over g9b"),
            ("ep:b8fa946417ef", d_g9b, "b1.control@2", 0.2365, "late-gen breakthrough +0.0068 over g9b"),
            ("ep:df9da5e9782f", d_g9b, "b2.control@2", 0.2734, "late-gen breakthrough +0.0070 over g9b"),
        ]
        # 8 older g2a episodes with huge own_tpl_lift (>= +0.04) YET negative vs g9b (vs在任 < 0!)
        older_specs = [
            ("ep:old_b1_1", d_g2a, "b1.control@2", 0.2150, "old g2a b1 #1 (vs inc < 0)"),
            ("ep:old_b1_2", d_g2a, "b1.control@2", 0.2100, "old g2a b1 #2 (vs inc < 0)"),
            ("ep:old_b2_1", d_g2a, "b2.control@2", 0.2500, "old g2a b2 #1 (vs inc < 0)"),
            ("ep:old_b2_2", d_g2a, "b2.control@2", 0.2450, "old g2a b2 #2 (vs inc < 0)"),
            ("ep:old_b3_1", d_g2a, "b3.control@2", 0.2800, "old g2a b3 #1 (vs inc < 0)"),
            ("ep:old_b3_2", d_g2a, "b3.control@2", 0.2750, "old g2a b3 #2 (vs inc < 0)"),
            ("ep:old_b4_1", d_g2a, "b4.control@2", 0.3000, "old g2a b4 #1 (vs inc < 0)"),
            ("ep:old_b4_2", d_g2a, "b4.control@2", 0.2950, "old g2a b4 #2 (vs inc < 0)"),
        ]

        tpl_scores = {
            (d_g9b, "b1.control@2"): 0.2297,
            (d_g9b, "b2.control@2"): 0.2664,
            (d_g9b, "b3.control@2"): 0.3100,
            (d_g9b, "b4.control@2"): 0.3400,
            (d_g2a, "b1.control@2"): 0.1500,
            (d_g2a, "b2.control@2"): 0.1900,
            (d_g2a, "b3.control@2"): 0.2200,
            (d_g2a, "b4.control@2"): 0.2400,
        }

        scored_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
        records: dict[str, dict[str, Any]] = {}
        ep_entries: list[dict[str, Any]] = []
        for ep_id, h_dig, tid, sc, note in (*older_specs, *late_gen_specs):
            item, rec = self._make_ep(ep_id, h_dig, tid, sc, note)
            scored_items.append((item, rec))
            records[ep_id] = rec
            ep_entries.append(item)

        inc_tpl = {tid: sc for (h, tid), sc in tpl_scores.items() if h == d_g9b}
        top8 = _extract_verified_inner_discoveries(
            scored_items,
            tpl_scores,
            names,
            incumbent_digest=d_g9b,
            seed_digest=d_seed,
            incumbent_template_scores=inc_tpl,
        )
        # All 3 late-gen incumbent-beating breakthroughs MUST occupy slots #1-#3 (sorted by lift_vs_inc desc)!
        self.assertEqual(
            [r["episode"] for r in top8[:3]],
            ["ep:def04535d24c", "ep:df9da5e9782f", "ep:b8fa946417ef"],
        )
        self.assertAlmostEqual(top8[0]["lift_vs_incumbent"], 0.0175, places=4)
        self.assertAlmostEqual(top8[1]["lift_vs_incumbent"], 0.0070, places=4)
        self.assertAlmostEqual(top8[2]["lift_vs_incumbent"], 0.0068, places=4)
        self.assertEqual([r["tier"] for r in top8[:3]], [0, 0, 0])

        # End-to-end triage() renders all 3 breakthroughs at the top of Section 0
        view = {
            "seed": {"digest": d_seed, "name": "seed"},
            "incumbent": d_g9b,
            "rounds": [
                {"generation": 2, "incumbent": d_seed, "finished": True, "episodes": ep_entries[:8], "candidates": []},
                {"generation": 9, "incumbent": d_g9b, "finished": True, "episodes": ep_entries[8:], "candidates": []},
            ],
        }
        md = triage(view, records, names, template_scores=tpl_scores, generation=10)
        sec0 = md[md.index("## 0. Top Verified Inner-Loop Discoveries") : md.index("## 1.")]
        for ep_id in ("ep:def04535d24c", "ep:df9da5e9782f", "ep:b8fa946417ef"):
            self.assertIn(ep_id, sec0)
        self.assertIn("vs在任 +0.0175", sec0)
        self.assertIn("vs在任 +0.0070", sec0)
        self.assertIn("vs在任 +0.0068", sec0)
        # b1 already has 2 Tier-0 breakthroughs -> older sub-incumbent b1 episodes are evicted;
        # Tier-0 breakthroughs appear strictly ahead of remaining Tier-1 sub-incumbent rows (e.g. b2/b3).
        self.assertNotIn("ep:old_b1_1", sec0)
        self.assertLess(sec0.index("ep:def04535d24c"), sec0.index("ep:old_b2_1"))

    def test_noisy_micro_jitter_non_incumbent_beating_and_seed_keep_strict_bars(self) -> None:
        d_seed = "seed000000000000"
        d_cand = "cand000000000001"
        d_inc = "inc0000000000009"
        names = {d_seed: "seed", d_cand: "cand", d_inc: "g9b"}

        tpl_scores = {
            (d_inc, "t1"): 0.2300,
            (d_cand, "t1"): 0.2400,  # specialist candidate template already +0.010 above inc
            (d_seed, "t2"): 0.0000,
            (d_inc, "t2"): 0.0050,  # weak incumbent on t2 so seed's 0.015 beats inc by +0.010 yet < 0.02 own lift
            (d_cand, "t3"): 0.2000,
            (d_inc, "t3"): 0.2200,
        }
        scored_items = [
            # Valid breakthrough: +0.0055 own lift AND +0.0055 vs inc -> ADMITTED
            self._make_ep("ep:valid_bt", d_inc, "t1", 0.2355, "valid breakthrough"),
            # Noisy micro-jitter: +0.003 own lift AND +0.003 vs inc -> DROPPED
            self._make_ep("ep:jitter_both", d_inc, "t1", 0.2330, "micro jitter"),
            # Micro-jitter over own template (+0.003 < 0.005) even though +0.013 over inc -> DROPPED
            self._make_ep("ep:jitter_own", d_cand, "t1", 0.2430, "did not beat own template enough"),
            # Non-incumbent-beating with own lift < 0.02 (own +0.015, vs inc -0.005) -> DROPPED
            self._make_ep("ep:sub_inc_small", d_cand, "t3", 0.2150, "own +0.015 but vs inc -0.005"),
            # Seed episode with own lift +0.015 < 0.02 (even though +0.010 over inc) -> DROPPED (seed keeps >= 0.02!)
            self._make_ep("ep:seed_small", d_seed, "t2", 0.0150, "seed sub-0.02"),
        ]

        res = _extract_verified_inner_discoveries(
            scored_items,
            tpl_scores,
            names,
            incumbent_digest=d_inc,
            seed_digest=d_seed,
        )
        self.assertEqual([r["episode"] for r in res], ["ep:valid_bt"])

        # Gen 0 (incumbent == seed): preserves >= 0.02 bar unchanged (drops +0.0175)
        gen0_items = [
            self._make_ep("ep:g0_small", d_seed, "t2", 0.0175, "gen0 below 0.02"),
            self._make_ep("ep:g0_big", d_seed, "t2", 0.0250, "gen0 above 0.02"),
        ]
        res_gen0 = _extract_verified_inner_discoveries(
            gen0_items,
            {(d_seed, "t2"): 0.0},
            names,
            incumbent_digest=d_seed,
            seed_digest=d_seed,
        )
        self.assertEqual([r["episode"] for r in res_gen0], ["ep:g0_big"])


if __name__ == "__main__":
    unittest.main()
