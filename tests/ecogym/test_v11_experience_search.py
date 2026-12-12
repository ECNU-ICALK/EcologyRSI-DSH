"""Comprehensive V11 unit and regression tests for experience, attribution, playbook, evidence,
pareto/beam/relay search integrity, and cross-domain horizon separation."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import TaskPair, compare_suite
from ecogym.evolution.beam import (
    _extract_horizon_deltas,
    render_beam_brief,
    select_top_k_frontier,
)
from ecogym.evolution.ensemble import version_diversity
from ecogym.evolution.evidence import _split_demoted_static_warnings, overview
from ecogym.evolution.experience import (
    VERDICT_CONFIRMED_MICRO_STEP,
    VERDICT_CONFIRMED_REGRESSION,
    VERDICT_CONFIRMED_WIN,
    _match_screen_for_candidate,
    analyze_screen_ablations,
    build_attribution_records,
    build_lineage_chain,
    candidate_judge_timeout_info,
    extract_change_profile,
    render_lineage_chain,
    summarize_screen_batch,
)
from ecogym.evolution.pareto import (
    extract_absolute_scores,
    operator_schedule_section,
)
from ecogym.evolution.playbook import (
    apply_playbook_deltas,
    build_experience_playbook,
)
from ecogym.evolution.relay import (
    pick_stage_elites,
    rank_stage_candidates,
)
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_cand(
    name: str,
    *,
    digest: str,
    parent: str,
    delta: float,
    passed_gate: bool = False,
    status: str = "not_adopted",
    summary: str = "",
    proposal: str = "",
    changes: list[dict] | None = None,
    smoke: dict | None = None,
    tasks: list[dict] | None = None,
    horizons: dict | None = None,
    reason: str = "below_practical_delta",
    extra: dict | None = None,
) -> dict:
    task_rows = (
        tasks
        if tasks is not None
        else [
            {
                "task": f"ecology.dsA.crop@1:t{i}",
                "candidate": 0.20 + delta,
                "incumbent": 0.20,
                "delta": delta,
                "reason": "better" if delta > 0 else "within_uncertainty",
            }
            for i in range(4)
        ]
    )
    dec: dict = {
        "adopted": passed_gate,
        "reason": "improved" if passed_gate else reason,
        "delta": delta,
        "interval": [delta - 0.002, delta + 0.002],
        "tasks": task_rows,
        "cells": {},
    }
    if horizons is not None:
        dec["horizons"] = horizons
    cand = {
        "name": name,
        "digest": digest,
        "parent": parent,
        "status": status,
        "summary": summary,
        "proposal": proposal,
        "changes": changes if changes is not None else [{"path": "template/predictor.py", "patch": "+x = 1\n"}],
        "smoke": smoke or {},
        "decision": dec,
    }
    if extra:
        cand.update(extra)
    return cand


class V11ScreenMatchingAndLineageIdentityTests(unittest.TestCase):
    """Requirement #01: exact template_digest matching, origin_label propagation, and screen_unmatched."""

    def test_nonempty_cand_digest_never_falls_back_to_empty_var_digest(self) -> None:
        screens = [
            {
                "generation": 2,
                "scope": "full",
                "incumbent": "d_inc",
                "variants": [
                    {
                        "name": "a",
                        "status": "ok",
                        "scope": "full",
                        "gain": 0.025,
                        "walk_forward_gain": 0.022,
                        "err_corr": 0.85,
                        "changed_symbols": ["_build_gbr"],
                        "mechanisms": ["nonlinear_model_family"],
                        # Empty / missing template_digest
                    }
                ],
            }
        ]
        # Candidate WITH template_digest must NOT match digest-less screen variant heuristically
        matched = _match_screen_for_candidate(
            screens,
            generation=2,
            candidate_name="a",
            candidate_symbols=["_build_gbr"],
            candidate_mechs=["nonlinear_model_family"],
            template_digest="abcd1234ef567890",
        )
        self.assertIsNone(matched)

        # Legacy candidate WITHOUT template_digest can still match digest-less variant
        legacy_matched = _match_screen_for_candidate(
            screens,
            generation=2,
            candidate_name="a",
            candidate_symbols=["_build_gbr"],
            candidate_mechs=["nonlinear_model_family"],
            template_digest="",
        )
        self.assertIsNotNone(legacy_matched)
        assert legacy_matched is not None
        self.assertEqual(legacy_matched["name"], "a")

        # Provably different non-empty digests remain blocked
        screens_diff = [
            {
                "generation": 2,
                "scope": "full",
                "incumbent": "d_inc",
                "variants": [
                    {
                        "name": "a",
                        "status": "ok",
                        "scope": "full",
                        "gain": 0.025,
                        "template_digest": "1111222233334444",
                        "changed_symbols": ["_build_gbr"],
                    }
                ],
            }
        ]
        self.assertIsNone(
            _match_screen_for_candidate(
                screens_diff,
                generation=2,
                candidate_name="a",
                candidate_symbols=["_build_gbr"],
                candidate_mechs=["nonlinear_model_family"],
                template_digest="abcd1234ef567890",
            )
        )

    def test_origin_label_template_digest_and_screen_unmatched_flags(self) -> None:
        view = {
            "run_id": "evo:v11_01",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_seed",
            "screens": [
                {
                    "generation": 1,
                    "scope": "full",
                    "incumbent": "d_seed",
                    "variants": [
                        {
                            "name": "v_full",
                            "status": "ok",
                            "scope": "full",
                            "gain": 0.015,
                            "template_digest": "aaaa111122223333",
                        },
                    ],
                },
                {
                    "generation": 1,
                    "scope": "fast",
                    "incumbent": "d_seed",
                    "variants": [
                        {
                            "name": "v_fast_only",
                            "status": "ok",
                            "scope": "fast",
                            "gain": 0.010,
                            "template_digest": "bbbb111122223333",
                        },
                    ],
                },
            ],
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "d_seed",
                    "finished": True,
                    "adopted": None,
                    "candidates": [
                        # a: matches full screen via cand["template_digest"] (over smoke) with explicit origin_label
                        _make_cand(
                            "a",
                            digest="d_a",
                            parent="d_seed",
                            delta=0.012,
                            smoke={"template_digest": "stale_smoke_dig00"},
                            extra={"origin_label": "g1r2a", "template_digest": "aaaa111122223333ffff"},
                        ),
                        # b: matches ONLY fast screen -> screen_unmatched=True, relay_origin fallback
                        _make_cand(
                            "b",
                            digest="d_b",
                            parent="d_seed",
                            delta=0.008,
                            smoke={"template_digest": "bbbb111122223333"},
                            extra={"relay_origin": {"label": "g1r1b", "name": "r1b"}},
                        ),
                        # c: template change with NO matched screen -> screen_unmatched=True, fallback to label
                        _make_cand(
                            "c",
                            digest="d_c",
                            parent="d_seed",
                            delta=0.004,
                            smoke={"template_digest": "cccc111122223333"},
                        ),
                        # d: prose-only change -> screen_unmatched=False
                        _make_cand(
                            "d",
                            digest="d_d",
                            parent="d_seed",
                            delta=0.001,
                            changes=[{"path": "instructions.md", "patch": "+clarify rules\n"}],
                        ),
                    ],
                }
            ],
        }
        recs = {r["label"]: r for r in build_attribution_records(view)}
        self.assertEqual(recs["g1a"]["origin_label"], "g1r2a")
        self.assertEqual(recs["g1a"]["template_digest"], "aaaa111122223333")
        self.assertFalse(recs["g1a"]["screen_unmatched"])

        self.assertEqual(recs["g1b"]["origin_label"], "g1r1b")
        self.assertTrue(recs["g1b"]["screen_unmatched"])

        self.assertEqual(recs["g1c"]["origin_label"], "g1c")
        self.assertTrue(recs["g1c"]["screen_unmatched"])

        self.assertTrue(recs["g1d"]["is_prose_only"])
        self.assertFalse(recs["g1d"]["screen_unmatched"])


class V11PassedGateVsAdoptedSplitTests(unittest.TestCase):
    """Requirement #02: split passed_gate vs official adopted across experience, ensemble, evidence."""

    def test_16_official_adoptions_vs_20_passed_gate_and_lineage_passed_alternatives(self) -> None:
        rounds = []
        inc = "d_seed"
        for gen in range(1, 17):
            win_dig = f"d_g{gen}a"
            cands = [
                _make_cand(
                    "a",
                    digest=win_dig,
                    parent=inc,
                    delta=0.015,
                    passed_gate=True,
                    status="adopted",
                    summary=f"winner gen {gen}",
                )
            ]
            if gen <= 4:
                # Gate-passing runner-up (e.g. G1b): decision.adopted=True, status="passed", NOT officially adopted
                cands.append(
                    _make_cand(
                        "b",
                        digest=f"d_g{gen}b",
                        parent=inc,
                        delta=0.012,
                        passed_gate=True,
                        status="passed",
                        summary=f"strong runner-up gen {gen}",
                    )
                )
            else:
                cands.append(
                    _make_cand(
                        "b",
                        digest=f"d_g{gen}b",
                        parent=inc,
                        delta=-0.005,
                        passed_gate=False,
                        status="not_adopted",
                        summary=f"failing branch gen {gen}",
                    )
                )
            rounds.append({
                "generation": gen,
                "incumbent": inc,
                "incumbent_after": win_dig,
                "finished": True,
                "outcome": "adopted",
                "adopted": "a",
                "candidates": cands,
            })
            inc = win_dig

        view = {"run_id": "evo:16v20", "seed": {"digest": "d_seed", "name": "seed"}, "incumbent": inc, "rounds": rounds}
        recs = build_attribution_records(view)
        self.assertEqual(sum(1 for r in recs if r["adopted"]), 16)
        self.assertEqual(sum(1 for r in recs if r["passed_gate"]), 20)

        by_lbl = {r["label"]: r for r in recs}
        self.assertTrue(by_lbl["g1a"]["adopted"])
        self.assertTrue(by_lbl["g1a"]["passed_gate"])
        self.assertFalse(by_lbl["g1b"]["adopted"])
        self.assertTrue(by_lbl["g1b"]["passed_gate"])
        self.assertEqual(by_lbl["g1b"]["verdict"], VERDICT_CONFIRMED_WIN)

        # Lineage chain: g1b MUST NOT be in seed["failed_branches"]; MUST be in seed["passed_alternatives"]
        chain = build_lineage_chain(view, recs)
        seed_failed_labels = [r["label"] for r in chain["seed"]["failed_branches"]]
        seed_passed_labels = [r["label"] for r in chain["seed"]["passed_alternatives"]]
        self.assertNotIn("g1b", seed_failed_labels)
        self.assertIn("g1b", seed_passed_labels)

        # Rendered lineage_chain.md places passed runner-ups under 过门正面备选, never under 历史证伪分支
        lineage_md = render_lineage_chain(view, recs)
        self.assertIn("过门正面备选", lineage_md)
        self.assertIn("`g4b`", lineage_md)
        if "早期祖先节点上的历史证伪分支" in lineage_md:
            falsified_sec = lineage_md.split("早期祖先节点上的历史证伪分支", 1)[1]
            self.assertNotIn("`g1b`", falsified_sec)
            self.assertNotIn("`g2b`", falsified_sec)
            self.assertNotIn("`g3b`", falsified_sec)
            self.assertNotIn("`g4b`", falsified_sec)

        # Focused 2-gen check directly verifying G1b appears under 过门正面备选 and never under 历史证伪分支
        view_g1 = {
            "run_id": "evo:g1b",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_g1a",
            "rounds": [rounds[0]],
        }
        recs_g1 = build_attribution_records(view_g1)
        g1_md = render_lineage_chain(view_g1, recs_g1)
        self.assertIn("过门正面备选", g1_md)
        self.assertIn("`g1b`", g1_md)
        self.assertNotIn("历史证伪分支", g1_md)

    def test_timeout_suppression_evidence_demotion_and_ensemble_r_adopted_use_split(self) -> None:
        # 1) candidate_judge_timeout_info suppresses timeout contamination for passed_gate runner-up
        runner_up = _make_cand(
            "b",
            digest="d_g1b",
            parent="d_seed",
            delta=0.012,
            passed_gate=True,
            status="passed",
            tasks=[
                {"task": "t0", "delta": -0.02},
                {"task": "t1", "delta": 0.03},
            ],
        )
        round_ = {
            "generation": 1,
            "incumbent": "d_seed",
            "finished": True,
            "adopted": "a",
            "candidates": [runner_up],
            "episodes": [
                {"role": "candidate", "candidate": "b", "harness": "d_g1b", "task": "t0", "score_status": "timeout"},
                {"role": "candidate", "candidate": "b", "harness": "d_g1b", "task": "t1", "score_status": "ok"},
            ],
        }
        contaminated, _, _ = candidate_judge_timeout_info(round_, runner_up)
        self.assertFalse(contaminated)

        # 2) evidence._split_demoted_static_warnings excludes passed_gate runner-up from demoting warnings
        warn_view = {
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "adopted": "a",
                    "candidates": [
                        _make_cand(
                            "b",
                            digest="d_1b",
                            parent="d_seed",
                            delta=0.010,
                            passed_gate=True,
                            status="passed",
                            summary="新增跨目标耦合特征 cross_target",
                        )
                    ],
                },
                {
                    "generation": 2,
                    "finished": True,
                    "adopted": "a",
                    "candidates": [
                        _make_cand(
                            "b",
                            digest="d_2b",
                            parent="d_1a",
                            delta=0.009,
                            passed_gate=True,
                            status="passed",
                            summary="跨目标耦合增强 cross_target",
                        )
                    ],
                },
            ]
        }
        active, demoted = _split_demoted_static_warnings(warn_view, ["未利用跨目标信息"])
        self.assertEqual(active, ["未利用跨目标信息"])
        self.assertEqual(demoted, [])

        # 3) ensemble.version_diversity does NOT add a mere gate-passing runner-up to r_adopted
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        rng = np.random.default_rng(7)
        noise = rng.normal(0.0, 0.2, size=stage.observed.shape)
        ev_inc = Evaluation(Genome("inc"), stage, stage.observed + noise, np.zeros(len(stage.cells)))
        ev_c1 = Evaluation(Genome("c1"), stage, stage.observed + noise * 0.99, np.zeros(len(stage.cells)))
        ev_c2 = Evaluation(Genome("c2"), stage, stage.observed + noise * 0.98, np.zeros(len(stage.cells)))
        cache = {"p_inc": ev_inc, "p_c1": ev_c1, "p_c2": ev_c2}
        # Round without explicit r_inc where inc_digest passed gate as runner-up (not officially adopted):
        # if runner-up were falsely added to r_adopted, the loop would prematurely break before counting c1 & c2.
        ens_view = {
            "seed": {"digest": "d_seed"},
            "incumbent": "d_runner",
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "",
                    "finished": True,
                    "adopted": "a",
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_c1",
                            "status": "adopted",
                            "decision": {"adopted": True},
                        },
                        {
                            "name": "b",
                            "digest": "d_runner",
                            "status": "passed",
                            "decision": {"adopted": True},
                        },
                        {
                            "name": "c",
                            "digest": "d_c2",
                            "status": "not_adopted",
                            "decision": {"adopted": False},
                        },
                    ],
                    "episodes": [
                        {"role": "incumbent", "harness": "d_runner", "task": bench.task.id,
                         "status": "finished", "score_status": "ok", "predictions": "p_inc"},
                        {"role": "candidate", "harness": "d_c1", "task": bench.task.id,
                         "status": "finished", "score_status": "ok", "predictions": "p_c1"},
                        {"role": "candidate", "harness": "d_c2", "task": bench.task.id,
                         "status": "finished", "score_status": "ok", "predictions": "p_c2"},
                    ],
                }
            ],
        }
        div = version_diversity(ens_view, lambda _tid: bench, incumbent="d_runner", cache=cache)
        self.assertEqual(div["recent_compared_count"], 2)


class V11EvidenceRigorAndPlaybookTests(unittest.TestCase):
    """Requirement #03: task_ids grouping, executed screen check for confounded, Playbook bug fixes."""

    def test_screen_batch_records_task_ids_and_blocks_cross_task_fake_synergy(self) -> None:
        batch_1 = summarize_screen_batch(
            generation=1,
            scope="fast",
            incumbent_digest="d_inc",
            incumbent_mean=0.20,
            tasks=["t_b", "t_a"],
            results=[
                {"name": "v_only_a", "status": "ok", "gain": 0.010, "walk_forward_gain": 0.010},
                {"name": "v_only_b", "status": "ok", "gain": 0.010, "walk_forward_gain": 0.010},
            ],
            seconds=2.0,
        )
        batch_2 = summarize_screen_batch(
            generation=1,
            scope="fast",
            incumbent_digest="d_inc",
            incumbent_mean=0.20,
            tasks=["t_c", "t_d"],
            results=[
                {"name": "v_a_plus_b", "status": "ok", "gain": 0.080, "walk_forward_gain": 0.080},
            ],
            seconds=2.0,
        )
        self.assertEqual(batch_1["task_ids"], ["t_a", "t_b"])
        self.assertEqual(batch_1["variants"][0]["task_ids"], ["t_a", "t_b"])
        self.assertEqual(batch_2["task_ids"], ["t_c", "t_d"])

        # Different task sets of equal task_count=2 MUST NOT merge into fake synergy!
        recs = [{"generation": 1, "hypothesis": {"ablation_variants": ["v_only_a", "v_only_b", "v_a_plus_b"]}}]
        self.assertEqual(analyze_screen_ablations([batch_1, batch_2], attribution_records=recs), [])

        # Same exact task_ids set DOES produce valid ablation decomposition!
        batch_same = summarize_screen_batch(
            generation=1,
            scope="fast",
            incumbent_digest="d_inc",
            incumbent_mean=0.20,
            tasks=["t_a", "t_b"],
            results=[
                {"name": "v_a_plus_b", "status": "ok", "gain": 0.030, "walk_forward_gain": 0.030},
            ],
            seconds=2.0,
        )
        abl = analyze_screen_ablations([batch_1, batch_same], attribution_records=recs)
        self.assertEqual(len(abl), 1)
        self.assertAlmostEqual(abl[0]["interaction"], 0.010, places=4)

    def test_confounded_cleared_only_when_ablation_variants_executed_in_same_gen(self) -> None:
        proposal = (
            "---\n"
            "mechanism_tags: [nonlinear_model_family, cross_target_coupling]\n"
            "ablation_variants: [v_only_tree, v_only_ct]\n"
            "---\n# 候选 a\n组合树模型与跨目标特征。\n"
        )
        # Direct call without executed screens -> still confounded!
        prof = extract_change_profile(
            [{"path": "template/predictor.py", "patch": "+HistGradientBoostingRegressor()\n+cross_target = 1\n"}],
            proposal=proposal,
        )
        self.assertTrue(prof["confounded"])

        # View with NO executed screens in gen 2 (only in gen 1) -> confounded remains True
        view_unexec = {
            "seed": {"digest": "d_inc"},
            "incumbent": "d_inc",
            "screens": [
                {
                    "generation": 1,
                    "scope": "fast",
                    "variants": [
                        {"name": "v_only_tree", "status": "ok", "gain": 0.01},
                        {"name": "v_only_ct", "status": "ok", "gain": 0.01},
                    ],
                }
            ],
            "rounds": [
                {
                    "generation": 2,
                    "incumbent": "d_inc",
                    "finished": True,
                    "candidates": [_make_cand("a", digest="d_2a", parent="d_inc", delta=-0.015, proposal=proposal)],
                }
            ],
        }
        rec_unexec = build_attribution_records(view_unexec)[0]
        self.assertTrue(rec_unexec["confounded"])

        # Same generation executed BOTH ablation variants with status="ok" -> confounded cleared!
        view_exec = {
            **view_unexec,
            "screens": [
                {
                    "generation": 2,
                    "scope": "fast",
                    "variants": [
                        {"name": "v_only_tree", "status": "ok", "gain": 0.01},
                        {"name": "v_only_ct", "status": "ok", "gain": 0.01},
                    ],
                }
            ],
        }
        rec_exec = build_attribution_records(view_exec)[0]
        self.assertFalse(rec_exec["confounded"])

    def test_playbook_single_confounded_gen2_failure_not_refuted_and_cross_gen_confirmation(self) -> None:
        # 1) Single confounded Gen 2 severe regression with local_baseline_mismatch=False MUST NOT be refuted!
        prop_bundle = (
            "---\nmechanism_tags: [nonlinear_model_family, exog_feature_engineering]\n---\n# 捆绑失败\n"
        )
        prop_single = "---\nmechanism_tags: [tail_bias_calibration]\n---\n# 单因子失败\n"
        view_reg = {
            "run_id": "evo:pb_inv",
            "seed": {"digest": "d_seed"},
            "incumbent": "d_g1a",
            "rounds": [
                {
                    "generation": 2,
                    "incumbent": "d_g1a",
                    "finished": True,
                    "candidates": [
                        _make_cand(
                            "a",
                            digest="d_g2a",
                            parent="d_g1a",
                            delta=-0.020,
                            proposal=prop_bundle,
                            smoke={"score": 0.19, "incumbent_score": 0.20},
                        ),
                        _make_cand(
                            "b",
                            digest="d_g2b",
                            parent="d_g1a",
                            delta=-0.020,
                            proposal=prop_single,
                            smoke={"score": 0.19, "incumbent_score": 0.20},
                        ),
                    ],
                }
            ],
        }
        recs = build_attribution_records(view_reg)
        by_lbl = {r["label"]: r for r in recs}
        self.assertTrue(by_lbl["g2a"]["confounded"])
        self.assertFalse(by_lbl["g2a"].get("local_baseline_mismatch", False))
        self.assertEqual(by_lbl["g2a"]["verdict"], VERDICT_CONFIRMED_REGRESSION)
        self.assertFalse(by_lbl["g2b"]["confounded"])
        self.assertEqual(by_lbl["g2b"]["verdict"], VERDICT_CONFIRMED_REGRESSION)

        pb = build_experience_playbook(view_reg, attribution_records=recs)
        entries = {e["mechanism_id"]: e for e in pb["entries"]}
        # Confounded single failure MUST stay provisional, NOT refuted!
        self.assertEqual(entries["nonlinear_model_family"]["status"], "provisional")
        self.assertEqual(entries["exog_feature_engineering"]["status"], "provisional")
        # Unconfounded single severe failure IS refuted!
        self.assertEqual(entries["tail_bias_calibration"]["status"], "refuted")

        # Same protection holds in apply_playbook_deltas replay!
        replayed, _ = apply_playbook_deltas(
            [],
            [{
                "generation": 2,
                "source": "curated",
                "ops": [{
                    "op": "REFUTE",
                    "id": "exp-nonlinear_model_family",
                    "title": "Tree",
                    "mechanism_tags": ["nonlinear_model_family"],
                    "evidence_refs": [
                        {"gen": 2, "cand": "g2a", "verdict": VERDICT_CONFIRMED_REGRESSION, "delta": -0.02}
                    ],
                }],
            }],
            recs,
        )
        self.assertEqual(replayed[0]["status"], "provisional")

        # 2) Promotion to "confirmed" requires >= 2 DISTINCT generations (same-gen siblings stay provisional)
        prop_ct = "---\nmechanism_tags: [cross_target_coupling]\n---\n# ct\n"
        view_same_gen = {
            "run_id": "evo:pb_gen",
            "seed": {"digest": "d_seed"},
            "incumbent": "d_seed",
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "d_seed",
                    "finished": True,
                    "candidates": [
                        _make_cand("a", digest="d_1a", parent="d_seed", delta=0.003, proposal=prop_ct),
                        _make_cand("b", digest="d_1b", parent="d_seed", delta=0.0035, proposal=prop_ct),
                    ],
                }
            ],
        }
        recs_same = build_attribution_records(view_same_gen)
        self.assertEqual(recs_same[0]["verdict"], VERDICT_CONFIRMED_MICRO_STEP)
        self.assertEqual(recs_same[1]["verdict"], VERDICT_CONFIRMED_MICRO_STEP)
        pb_same = build_experience_playbook(view_same_gen, attribution_records=recs_same)
        ct_same = {e["mechanism_id"]: e for e in pb_same["entries"]}["cross_target_coupling"]
        self.assertEqual(ct_same["helpful_count"], 2)
        self.assertEqual(ct_same["status"], "provisional")

        # Same-gen SUPPORT ops via apply_playbook_deltas also stay provisional
        rep_same, _ = apply_playbook_deltas(
            [],
            [{
                "generation": 1,
                "source": "curated",
                "ops": [{
                    "op": "SUPPORT",
                    "id": "exp-cross_target_coupling",
                    "title": "CT",
                    "mechanism_tags": ["cross_target_coupling"],
                    "evidence_refs": [
                        {"gen": 1, "cand": "g1a", "verdict": VERDICT_CONFIRMED_MICRO_STEP, "delta": 0.003},
                        {"gen": 1, "cand": "g1b", "verdict": VERDICT_CONFIRMED_MICRO_STEP, "delta": 0.0035},
                    ],
                }],
            }],
            recs_same,
        )
        self.assertEqual(rep_same[0]["status"], "provisional")

        # Across 2 distinct generations -> promoted to "confirmed"!
        view_two_gen = {
            "run_id": "evo:pb_2gen",
            "seed": {"digest": "d_seed"},
            "incumbent": "d_seed",
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "d_seed",
                    "finished": True,
                    "candidates": [_make_cand("a", digest="d_1a", parent="d_seed", delta=0.003, proposal=prop_ct)],
                },
                {
                    "generation": 2,
                    "incumbent": "d_seed",
                    "finished": True,
                    "candidates": [_make_cand("a", digest="d_2a", parent="d_seed", delta=0.0035, proposal=prop_ct)],
                },
            ],
        }
        pb_two = build_experience_playbook(view_two_gen)
        ct_two = {e["mechanism_id"]: e for e in pb_two["entries"]}["cross_target_coupling"]
        self.assertEqual(ct_two["status"], "confirmed")


class V11EvidenceScissorsAlertTests(unittest.TestCase):
    """Requirement #10: template-vs-agent scissors alert and multi-round attribution summary."""

    def _attr(
        self,
        *,
        tpl_gain: float,
        ep_gain: float,
        eot_gain: float,
        task_id: str = "t1",
    ) -> dict:
        return {
            "status": "complete",
            "matched_arm_tasks": 2,
            "expected_arm_tasks": 2,
            "expected_episodes": 2,
            "arms": {
                "incumbent": {
                    "harness": "d_inc",
                    "tasks": {
                        task_id: {
                            "template": {"status": "ok", "score": 0.20},
                            "episode_over_template": 0.01,
                            "episode_count": 2,
                            "scored_start_count": 1,
                        }
                    },
                },
                "a": {
                    "harness": "d_a",
                    "tasks": {
                        task_id: {
                            "template": {"status": "ok", "score": 0.20 + tpl_gain},
                            "episode_over_template": 0.01 + eot_gain,
                            "episode_count": 2,
                            "scored_start_count": 0,
                        }
                    },
                },
            },
            "comparisons": {
                "a": {
                    "matched_tasks": 1,
                    "expected_tasks": 1,
                    "mean_on_matched_tasks": {
                        "template_gain": tpl_gain,
                        "episode_gain": ep_gain,
                        "episode_over_template_gain": eot_gain,
                    },
                    "tasks": {
                        task_id: {
                            "template_gain": tpl_gain,
                            "episode_gain": ep_gain,
                            "episode_over_template_gain": eot_gain,
                        }
                    },
                }
            },
        }

    def test_scissors_alert_and_last_three_measured_rounds_summary(self) -> None:
        view = {
            "incumbent": "d_inc",
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "episodes": [],
                    "candidates": [],
                    "template_attribution": self._attr(tpl_gain=0.010, ep_gain=0.012, eot_gain=0.002),
                },
                {
                    "generation": 2,
                    "finished": True,
                    "episodes": [],
                    "candidates": [],
                    "template_attribution": self._attr(tpl_gain=0.015, ep_gain=0.018, eot_gain=0.003),
                },
                {
                    "generation": 3,
                    "finished": True,
                    "episodes": [],
                    "candidates": [],
                    "template_attribution": self._attr(tpl_gain=0.030, ep_gain=0.008, eot_gain=-0.022),
                },
                {
                    "generation": 4,
                    "finished": True,
                    "episodes": [],
                    "candidates": [],
                    "template_attribution": self._attr(
                        tpl_gain=0.024, ep_gain=-0.006, eot_gain=-0.030, task_id="task_sc"
                    ),
                },
            ],
        }
        md = overview(view, {}, ["t1", "task_sc"], {})
        self.assertIn("剪刀差告警", md)
        self.assertIn("`task_sc`", md)
        self.assertIn("近 3 代模板与回合归因摘要", md)
        # Last 3 rounds (g2, g3, g4) appear in the summary table, while g1 is trimmed
        summary_part = md.split("近 3 代模板与回合归因摘要", 1)[1]
        self.assertIn("| g2 |", summary_part)
        self.assertIn("| g3 |", summary_part)
        self.assertIn("| g4 |", summary_part)
        self.assertNotIn("| g1 |", summary_part)

        # Healthy single measured round does NOT emit scissors alert or multi-round table
        view_ok = {
            "incumbent": "d_inc",
            "rounds": [view["rounds"][0]],
        }
        md_ok = overview(view_ok, {}, ["t1"], {})
        self.assertNotIn("剪刀差告警", md_ok)
        self.assertNotIn("模板与回合归因摘要", md_ok)


class V11RelayAndParetoIntegrityTests(unittest.TestCase):
    """Requirements #22 & #27: relay coverage ranking, fallback horizon_deltas, pareto dedup, single-slot directives."""

    def test_relay_coverage_prevents_partial_candidate_outranking_full_candidate(self) -> None:
        base_task = synthetic_bench().task
        tasks = [replace(base_task, id=f"t{i}", dataset="dsA") for i in range(4)]
        baseline = {f"t{i}": 0.10 for i in range(4)}
        cands = [
            {"name": "r1_partial1", "label": "g1r1p1", "digest": "dp1", "behavior": "bp1"},
            {"name": "r1_partial3", "label": "g1r1p3", "digest": "dp3", "behavior": "bp3"},
            {"name": "r1_full4", "label": "g1r1f4", "digest": "df4", "behavior": "bf4"},
        ]
        entries = [
            # 1/4 partial with huge +0.10 delta -> insufficient coverage, beats_incumbent=False!
            {"role": "candidate", "candidate": "r1_partial1", "task": "t0", "status": "finished", "score": 0.20},
            # 3/4 partial with +0.05 delta -> meets min coverage (3/4), beats_incumbent=True
            {"role": "candidate", "candidate": "r1_partial3", "task": "t0", "status": "finished", "score": 0.15},
            {"role": "candidate", "candidate": "r1_partial3", "task": "t1", "status": "finished", "score": 0.15},
            {"role": "candidate", "candidate": "r1_partial3", "task": "t2", "status": "finished", "score": 0.15},
            # 4/4 full coverage with +0.02 delta -> full coverage wins over 3/4 and 1/4!
            {"role": "candidate", "candidate": "r1_full4", "task": "t0", "status": "finished", "score": 0.12},
            {"role": "candidate", "candidate": "r1_full4", "task": "t1", "status": "finished", "score": 0.12},
            {"role": "candidate", "candidate": "r1_full4", "task": "t2", "status": "finished", "score": 0.12},
            {"role": "candidate", "candidate": "r1_full4", "task": "t3", "status": "finished", "score": 0.12},
        ]
        ranked = rank_stage_candidates(cands, entries, tasks, incumbent_baseline=baseline)
        self.assertEqual([r["name"] for r in ranked], ["r1_full4", "r1_partial3", "r1_partial1"])
        self.assertTrue(ranked[0]["beats_incumbent"])
        self.assertTrue(ranked[1]["beats_incumbent"])
        self.assertFalse(ranked[2]["beats_incumbent"])

    def test_pick_stage_elites_preserves_horizon_deltas_for_fallback_elites(self) -> None:
        ranked = [
            {
                "name": "r1a",
                "label": "g2r1a",
                "digest": "d_win",
                "behavior": "b_win",
                "beats_incumbent": True,
                "mean_delta": 0.015,
                "better": 4,
                "paired": 4,
                "total_tasks": 4,
            }
        ]
        fallback = [
            {"digest": "d_inc", "behavior": "b_inc", "label": "g1a", "role": "incumbent", "score": 0.20, "delta": 0.0},
            {
                "digest": "d_branch2",
                "behavior": "b_branch2",
                "label": "g1b",
                "role": "elite",
                "score": 0.199,
                "delta": -0.001,
                "horizon_deltas": {"1": -0.003, "6": 0.005, "24": 0.002},
            },
        ]
        elites = pick_stage_elites(ranked, k=3, fallback_elites=fallback)
        branch2 = next(e for e in elites if e["digest"] == "d_branch2")
        self.assertEqual(branch2["horizon_deltas"], {"1": -0.003, "6": 0.005, "24": 0.002})

        # Ensure Stage 2 Branch 2 brief still emits cross-horizon crossover alert
        brief = render_beam_brief(
            generation=2,
            branch_index=2,
            total_branches=3,
            parent=branch2,
            frontier=elites,
            branch_quota=1,
            beam_width=3,
            incumbent_digest="d_inc",
        )
        self.assertIn("跨分支分时距互补杂交", brief)
        self.assertIn("`h=6`（+0.0050）", brief)
        self.assertIn("`h=1`（-0.0030）", brief)

    def test_pareto_extract_absolute_scores_deduplicates_episodes_and_reused_incumbent_rounds(self) -> None:
        view = {
            "incumbent": "d_inc",
            "rounds": [
                {
                    "generation": 0,
                    "incumbent": "d_inc",
                    "finished": True,
                    "episodes": [
                        {"episode": "ep_0", "harness": "d_inc", "task": "t1", "status": "finished",
                         "score_status": "ok", "score": 0.10, "horizons": {"1": 0.10}},
                    ],
                    "candidates": [],
                },
                {
                    "generation": 1,
                    "incumbent": "d_inc",
                    "finished": True,
                    "episodes": [
                        {"episode": "ep_1", "harness": "d_inc", "task": "t1", "status": "finished",
                         "score_status": "ok", "score": 0.30, "horizons": {"1": 0.30}},
                        {"episode": "ep_c1", "harness": "d_c1", "task": "t1", "status": "finished",
                         "score_status": "ok", "score": 0.25},
                    ],
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_c1",
                            "parent": "d_inc",
                            "decision": {"tasks": [{"task": "t1", "candidate": 0.25, "incumbent": 0.30}]},
                        }
                    ],
                },
                # Gen 2 & Gen 3 reuse Gen 1's incumbent episode (0.30) — MUST NOT inflate incumbent mean above 0.20!
                {
                    "generation": 2,
                    "incumbent": "d_inc",
                    "incumbent_reused": True,
                    "finished": True,
                    "episodes": [
                        {"episode": "ep_1", "harness": "d_inc", "task": "t1", "status": "finished",
                         "score_status": "ok", "score": 0.30, "reused": True, "horizons": {"1": 0.30}},
                        {"episode": "ep_c2", "harness": "d_c2", "task": "t1", "status": "finished",
                         "score_status": "ok", "score": 0.22},
                    ],
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_c2",
                            "parent": "d_inc",
                            "decision": {"tasks": [{"task": "t1", "candidate": 0.22, "incumbent": 0.30}]},
                        }
                    ],
                },
                {
                    "generation": 3,
                    "incumbent": "d_inc",
                    "incumbent_reused": True,
                    "finished": True,
                    "episodes": [
                        # Even if reused flag omitted, same episode ID "ep_1" is deduplicated
                        {"episode": "ep_1", "harness": "d_inc", "task": "t1", "status": "finished",
                         "score_status": "ok", "score": 0.30, "horizons": {"1": 0.30}},
                    ],
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_c3",
                            "parent": "d_inc",
                            "decision": {"tasks": [{"task": "t1", "candidate": 0.21, "incumbent": 0.30}]},
                        }
                    ],
                },
            ],
        }
        abs_scores = extract_absolute_scores(view)
        # Only Gen 0 (0.10) and Gen 1 (0.30) count -> exact unweighted mean 0.20 (NOT inflated toward 0.25+)
        self.assertAlmostEqual(abs_scores["d_inc"]["tasks"]["t1"], 0.20, places=6)
        self.assertAlmostEqual(abs_scores["d_inc"]["horizons"][1], 0.20, places=6)
        self.assertAlmostEqual(abs_scores["d_c1"]["tasks"]["t1"], 0.25, places=6)
        self.assertAlmostEqual(abs_scores["d_c2"]["tasks"]["t1"], 0.22, places=6)
        self.assertAlmostEqual(abs_scores["d_c3"]["tasks"]["t1"], 0.21, places=6)

    def test_single_slot_operator_schedule_emits_structural_directives(self) -> None:
        directives = ["**跨目标联合状态建模**：构造跨目标差值与比值特征。"]
        out_single = operator_schedule_section(
            ["a"],
            structural_directives=directives,
            incumbent_families=["linear_ridge"],
            saturated_families=["linear_ridge"],
        )
        self.assertIn("结构化算子指令", out_single)
        self.assertIn("跨目标联合状态建模", out_single)
        self.assertIn("当前槽位（`a`）", out_single)
        self.assertNotIn("本代多候选正交分工建议", out_single)

        # Single slot with no directives and no family inventory still returns empty string
        self.assertEqual(operator_schedule_section(["a"]), "")
        self.assertEqual(operator_schedule_section([], structural_directives=directives), "")


class V11BeamAndCrossDomainHorizonTests(unittest.TestCase):
    """Requirement #26: positive-int horizon filter, anchor-less reset, and multi-unit suite horizon separation."""

    def test_beam_horizon_filter_and_anchor_reset_on_incumbent_change(self) -> None:
        # Non-horizon keys (confidence, 0, -1, float, bool) are ignored; positive ints & qualified keys kept
        cleaned = _extract_horizon_deltas({
            "confidence": 0.95,
            "task_confidence": 0.95,
            "0": 0.1,
            "-1": 0.2,
            "1.5": 0.3,
            "adopted": True,
            "1": 0.012,
            6: -0.004,
            "1h:24": 0.008,
            "1d:2": -0.002,
        })
        self.assertEqual(cleaned, {"1": 0.012, "6": -0.004, "1h:24": 0.008, "1d:2": -0.002})

        # Decision with empty horizons must NOT scan top-level "confidence"
        self.assertEqual(_extract_horizon_deltas({"confidence": 0.95, "horizons": {}}), {})

        # When incumbent changes and new incumbent lacks horizon anchor, stale horizon_deltas are cleared
        prev = [
            {
                "digest": "inc_old", "behavior": "b_old", "label": "g1a", "score": 0.20,
                "delta": 0.0, "generation": 1, "role": "incumbent", "passed": True,
            },
            {
                "digest": "elite_1", "behavior": "b_e1", "label": "g1b", "score": 0.199,
                "delta": -0.001, "generation": 1, "role": "elite", "passed": False,
                "horizon_deltas": {"1": 0.010, "6": -0.008, "24": 0.004},
            },
        ]
        cands = [
            {
                "name": "a", "digest": "inc_new", "behavior": "b_new", "status": "adopted",
                "decision": {
                    "adopted": True, "delta": 0.005, "confidence": 0.95, "horizons": {},
                    "tasks": [{"candidate": 0.205, "delta": 0.005}],
                },
            },
            {
                "name": "b", "digest": "cand_b", "behavior": "b_cb", "status": "not_adopted",
                "decision": {
                    "adopted": False, "delta": 0.002, "confidence": 0.95,
                    "horizons": {"1": 0.004, "6": 0.001},
                    "tasks": [{"candidate": 0.202, "delta": 0.002}],
                },
            },
        ]
        frontier = select_top_k_frontier(
            prev,
            incumbent_digest="inc_new",
            incumbent_behavior="b_new",
            incumbent_label="g2a",
            incumbent_score=0.205,
            generation=2,
            round_candidates=cands,
            beam_width=4,
            seed_digest="seed",
        )
        by_dig = {item["digest"]: item for item in frontier}
        self.assertIn("elite_1", by_dig)
        self.assertIn("cand_b", by_dig)
        self.assertNotIn("horizon_deltas", by_dig["elite_1"])
        self.assertNotIn("horizon_deltas", by_dig["cand_b"])
        self.assertNotIn("horizon_deltas", by_dig["inc_old"])

    def test_compare_suite_keeps_int_keys_single_unit_and_separates_multi_unit_horizons(self) -> None:
        # Hourly bench (step="1h", horizons=(1, 6))
        hourly_bench = synthetic_bench(
            task=synthetic_task(id="greenhouse.syn@1", horizons=(1, 6)),
            frame=synthetic_frame(days=40),
        )
        # Daily bench (step="1d", horizons=(1, 2)) — build daily frame using same synthetic generator with step="1d"
        raw_daily = synthetic_frame(days=40)
        daily_frame = replace(raw_daily, dataset_id="syn_daily", step="1d")
        daily_task = synthetic_task(
            id="microcosm.syn@1",
            dataset="syn_daily",
            horizons=(1, 2),
        )
        daily_bench = synthetic_bench(task=daily_task, frame=daily_frame)

        h_stage = hourly_bench.stage("model_selection")
        d_stage = daily_bench.stage("model_selection")
        genome = Genome("test@1")

        # On hourly: h=1 gain = +1.0, h=6 gain = +0.5
        h_inc = Evaluation(genome, h_stage, h_stage.baseline, np.zeros(len(h_stage.cells)))
        h_pred = h_stage.observed.copy()
        h_pred[1] = h_stage.observed[1] + 0.5 * (h_stage.baseline[1] - h_stage.observed[1])
        h_cand = Evaluation(genome, h_stage, h_pred, np.zeros(len(h_stage.cells)))

        # On daily: h=1 gain = -0.2, h=2 gain = +1.0
        d_inc = Evaluation(genome, d_stage, d_stage.baseline, np.zeros(len(d_stage.cells)))
        d_pred = d_stage.observed.copy()
        d_pred[0] = d_stage.observed[0] + 1.25 * (d_stage.baseline[0] - d_stage.observed[0])
        d_cand = Evaluation(genome, d_stage, d_pred, np.zeros(len(d_stage.cells)))

        # 1) Single-unit comparison keeps integer keys {1, 6}
        single = compare_suite(
            [TaskPair(f"h-{i}", (h_cand,), (h_inc,), group="gh") for i in range(4)],
            SuiteGates(),
            "seed-single",
            deterministic=True,
        )
        self.assertEqual(set(single.horizons), {1, 6})
        self.assertAlmostEqual(single.horizons[1], 1.0, places=5)
        self.assertAlmostEqual(single.horizons[6], 0.5, places=5)

        # 2) Multi-unit comparison separates "1h:1" (+1.0) vs "1d:1" (-0.2) instead of merging them under int 1!
        mixed_pairs = [
            *[TaskPair(f"h-{i}", (h_cand,), (h_inc,), group="gh") for i in range(4)],
            *[TaskPair(f"d-{i}", (d_cand,), (d_inc,), group="mc") for i in range(4)],
        ]
        mixed = compare_suite(mixed_pairs, SuiteGates(), "seed-mixed", deterministic=True)
        self.assertNotIn(1, mixed.horizons)
        self.assertEqual(set(mixed.horizons), {"1d:1", "1d:2", "1h:1", "1h:6"})
        self.assertAlmostEqual(mixed.horizons["1h:1"], 1.0, places=5)
        self.assertAlmostEqual(mixed.horizons["1h:6"], 0.5, places=5)
        self.assertAlmostEqual(mixed.horizons["1d:1"], -0.2, places=5)
        self.assertAlmostEqual(mixed.horizons["1d:2"], 1.0, places=5)

        # 3) max_horizon_loss still detects degradation on daily horizon 1 even though hourly horizon 1 is +1.0!
        guarded = compare_suite(
            mixed_pairs,
            SuiteGates(max_horizon_loss=((1, 0.1),)),
            "seed-mixed-guard",
            deterministic=True,
        )
        self.assertFalse(guarded.adopted)
        self.assertEqual(guarded.reason, "horizon_regression:1")


if __name__ == "__main__":
    unittest.main()
