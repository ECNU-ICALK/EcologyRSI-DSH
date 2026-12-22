"""Comprehensive unit and replay tests for V25 experience & playbook attribution/lineage fixes.

Covers both confirmed P1 bugs reproduced from Run #3 Gen 9 & Gen 10:
1. [P1] Non-incumbent ``base`` ceteris paribus attribution (``experience.py`` & ``playbook.py``):
   - Computes scale-matched ``base_hidden_mean`` / ``base_hidden_delta`` (template or episode scale)
     against the candidate's actual ``base_digest`` when ``base_digest != round_incumbent``.
   - Never emits ``LOCAL_TO_HIDDEN_ILLUSION``, ``CONFIRMED_REGRESSION``, or ``REFUTE`` when a
     non-incumbent-base candidate improved over its own base (``base_hidden_delta > 0``) or stayed
     within noise (``>= -0.0005``) while only trailing incumbent due to pre-existing base deficit
     (``base_hidden_mean < inc_hidden_mean``).
   - Preserves full refutation power when a candidate truly degrades against its own base
     (including when ``base == incumbent`` or when scale-matched template regresses despite LLM rescue).
2. [P1] Adopted ``parent`` lineage preservation on crossover children (``experience.py`` & ``playbook.py``):
   - Prevents ``_infer_prior_base_candidate`` and ``build_lineage_chain`` from letting an inferred or
     older pre-parent crossover donor (e.g. ``g6a`` merged into ``g9b`` built on adopted ``g8a``)
     replace or sever the adopted ``parent`` edge.
   - Keeps adopted ancestors (e.g. ``g8a``) in ``hops`` and ``trunk_digests`` so their adopted
     mechanisms remain ``absorbed_in_incumbent`` rather than reverting to ``provisional``, while
     recording crossover links as secondary ``crossover_donors`` and preserving post-parent stepping
     stones and explicit beam branches.
"""

from __future__ import annotations

import unittest
from typing import Any

from ecogym.evolution.experience import (
    VERDICT_CONFIRMED_MICRO_STEP,
    VERDICT_CONFIRMED_REGRESSION,
    VERDICT_CONFIRMED_WIN,
    VERDICT_INCONCLUSIVE_NOISE,
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    _classify_verdict,
    build_attribution_records,
    build_lineage_chain,
    render_lineage_chain,
)
from ecogym.evolution.playbook import (
    apply_playbook_deltas,
    build_experience_playbook,
    curate_round_deltas,
    verify_playbook_delta,
)

TASK_GROUPS = {
    "microcosm.b1.control@2": "microcosm_algae_b1_2026_v2_disjoint",
    "microcosm.b1.control@2:B1_OOD_A": "microcosm_algae_b1_2026_v2_disjoint",
    "microcosm.b2.control@2": "microcosm_algae_b2_2026_v2_disjoint",
    "microcosm.b2.control@2:B2_OOD_A": "microcosm_algae_b2_2026_v2_disjoint",
}


def _make_tattr(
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
                }
                for tid in ctpl
            },
        }
        shared = sorted(set(ctpl) & set(inc_tpl))
        task_cmp = {
            tid: {
                "template_gain": ctpl[tid] - inc_tpl[tid],
                "episode_gain": cep[tid] - inc_ep[tid],
            }
            for tid in shared
        }
        comparisons[cname] = {
            "status": "complete",
            "matched_tasks": len(shared),
            "expected_tasks": len(shared),
            "tasks": task_cmp,
            "mean_on_matched_tasks": {
                "template_gain": sum(v["template_gain"] for v in task_cmp.values()) / len(shared),
                "episode_gain": sum(v["episode_gain"] for v in task_cmp.values()) / len(shared),
            },
        }
    return {"status": "complete", "arms": arms, "comparisons": comparisons}


def _decision_from_tasks(
    inc_scores: dict[str, float],
    cand_scores: dict[str, float],
    *,
    adopted: bool = False,
    reason: str = "below_practical_delta",
    interval: list[float] | None = None,
    horizons: dict[int, float] | None = None,
) -> dict[str, Any]:
    tlist = [
        {
            "task": tid,
            "incumbent": inc_scores[tid],
            "candidate": cand_scores[tid],
            "delta": cand_scores[tid] - inc_scores[tid],
        }
        for tid in sorted(inc_scores)
    ]
    mean_delta = sum(t["delta"] for t in tlist) / len(tlist)
    dec: dict[str, Any] = {
        "adopted": adopted,
        "reason": "improved" if adopted else reason,
        "delta": mean_delta,
        "interval": interval if interval is not None else [mean_delta - 0.005, mean_delta + 0.005],
        "tasks": tlist,
    }
    if horizons is not None:
        dec["horizons"] = horizons
    return dec


def _fast_track_eps(arm_scores: dict[str, tuple[str, str | None, dict[str, float]]]) -> list[dict[str, Any]]:
    eps: list[dict[str, Any]] = []
    for role_lbl, (dig, cname, scores) in arm_scores.items():
        role = "incumbent" if role_lbl == "incumbent" else "candidate"
        for tid, sc in scores.items():
            eps.append({
                "harness": dig,
                "role": role,
                "candidate": cname,
                "task": tid,
                "status": "finished",
                "score_status": "ok",
                "score": sc,
                "fast_track": True,
                "scored_start": True,
            })
    return eps


def _llm_eps(arm_scores: dict[str, tuple[str, str | None, dict[str, float]]]) -> list[dict[str, Any]]:
    eps: list[dict[str, Any]] = []
    for role_lbl, (dig, cname, scores) in arm_scores.items():
        role = "incumbent" if role_lbl == "incumbent" else "candidate"
        for tid, sc in scores.items():
            eps.append({
                "harness": dig,
                "role": role,
                "candidate": cname,
                "task": tid,
                "status": "finished",
                "score_status": "ok",
                "score": sc,
                "fast_track": False,
                "scored_start": False,
            })
    return eps


class TestV25NonIncumbentBaseAttribution(unittest.TestCase):
    """Task 1 [P1]: Ceteris paribus attribution for non-incumbent-base candidates (Run #3 Gen 10 g10b)."""

    def _run3_g9_g10_view(self, *, include_g10a: bool = True, include_tattr: bool = True) -> dict[str, Any]:
        g8a_scores = {
            "microcosm.b1.control@2": 0.2206,
            "microcosm.b1.control@2:B1_OOD_A": 0.2621,
            "microcosm.b2.control@2": 0.3067,
            "microcosm.b2.control@2:B2_OOD_A": 0.3341,
        }
        g9a_scores = {
            "microcosm.b1.control@2": 0.2274,
            "microcosm.b1.control@2:B1_OOD_A": 0.2618,
            "microcosm.b2.control@2": 0.3062,
            "microcosm.b2.control@2:B2_OOD_A": 0.3354,
        }
        g9b_tpl = {
            "microcosm.b1.control@2": 0.2297,
            "microcosm.b1.control@2:B1_OOD_A": 0.2664,
            "microcosm.b2.control@2": 0.3175,
            "microcosm.b2.control@2:B2_OOD_A": 0.3411,
        }
        g9b_ep = {
            "microcosm.b1.control@2": 0.2331,
            "microcosm.b1.control@2:B1_OOD_A": 0.2664,
            "microcosm.b2.control@2": 0.3175,
            "microcosm.b2.control@2:B2_OOD_A": 0.3411,
        }
        g10a_tpl = {
            "microcosm.b1.control@2": 0.2351,
            "microcosm.b1.control@2:B1_OOD_A": 0.2681,
            "microcosm.b2.control@2": 0.3151,
            "microcosm.b2.control@2:B2_OOD_A": 0.3420,
        }
        g10a_ep = {
            "microcosm.b1.control@2": 0.2351,
            "microcosm.b1.control@2:B1_OOD_A": 0.2708,
            "microcosm.b2.control@2": 0.3151,
            "microcosm.b2.control@2:B2_OOD_A": 0.3420,
        }
        g10b_tpl = {
            "microcosm.b1.control@2": 0.2342,
            "microcosm.b1.control@2:B1_OOD_A": 0.2636,
            "microcosm.b2.control@2": 0.3033,
            "microcosm.b2.control@2:B2_OOD_A": 0.3360,
        }
        g10b_ep = {
            "microcosm.b1.control@2": 0.2407,
            "microcosm.b1.control@2:B1_OOD_A": 0.2631,
            "microcosm.b2.control@2": 0.3112,
            "microcosm.b2.control@2:B2_OOD_A": 0.3310,
        }

        g10_cands: list[dict[str, Any]] = []
        g10_tattr_cands: dict[str, tuple[str, dict[str, float], dict[str, float]]] = {}
        g10_eps_arms: dict[str, tuple[str, str | None, dict[str, float]]] = {
            "incumbent": ("d_g9b", None, g9b_ep),
        }
        if include_g10a:
            g10_cands.append({
                "name": "a",
                "digest": "d_g10a",
                "parent": "d_g9b",
                "status": "not_adopted",
                "summary": "regime dispatch on g9b",
                "proposal": (
                    "---\nbase: incumbent\n"
                    "mechanism_tags: [regime_dispatch, event_regime_model]\n"
                    "expected_direction: {overall: '+'}\n---\n# g10a\n"
                ),
                "changes": [{"path": "template/predictor.py", "patch": "+event_regime_dispatch = True\n"}],
                "smoke": {"score": 0.2816, "incumbent_score": 0.2766, "status": "ok"},
                "decision": _decision_from_tasks(
                    g9b_ep,
                    g10a_ep,
                    interval=[-0.0023, 0.0053],
                    horizons={1: 0.0020, 2: 0.0008, 3: 0.0008},
                ),
            })
            g10_tattr_cands["a"] = ("d_g10a", g10a_tpl, g10a_ep)
            g10_eps_arms["a"] = ("d_g10a", "a", g10a_ep)

        g10_cands.append({
            "name": "b",
            "digest": "d_g10b",
            "parent": "d_g9b",
            "base": {"label": "g9a", "digest": "d_g9a"},
            "status": "not_adopted",
            "summary": "regime dispatch on g9a",
            "proposal": (
                "---\nbase: g9a\n"
                "mechanism_tags: [regime_dispatch, event_regime_model]\n"
                "expected_direction: {overall: '+'}\n---\n# g10b\n"
            ),
            "changes": [{"path": "template/predictor.py", "patch": "+event_regime_dispatch = True\n"}],
            "smoke": {"score": 0.2814, "incumbent_score": 0.2766, "status": "ok"},
            "decision": _decision_from_tasks(
                g9b_ep,
                g10b_ep,
                interval=[-0.0096, 0.0043],
                horizons={1: -0.0050, 2: -0.0009, 3: -0.0033},
            ),
        })
        g10_tattr_cands["b"] = ("d_g10b", g10b_tpl, g10b_ep)
        g10_eps_arms["b"] = ("d_g10b", "b", g10b_ep)

        g10_round: dict[str, Any] = {
            "generation": 10,
            "finished": True,
            "incumbent": "d_g9b",
            "candidates": g10_cands,
            "episodes": _llm_eps(g10_eps_arms),
        }
        if include_tattr:
            g10_round["template_attribution"] = _make_tattr("d_g9b", g9b_tpl, g9b_ep, g10_tattr_cands)

        return {
            "run_id": "evo:v25_run3_g10",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_g9b",
            "rounds": [
                {
                    "generation": 9,
                    "finished": True,
                    "incumbent": "d_g8a",
                    "incumbent_after": "d_g9b",
                    "adopted": "b",
                    "episodes": _fast_track_eps({
                        "incumbent": ("d_g8a", None, g8a_scores),
                        "a": ("d_g9a", "a", g9a_scores),
                        "b": ("d_g9b", "b", g9b_tpl),
                    }),
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g9a",
                            "parent": "d_g8a",
                            "status": "passed",
                            "summary": "rolling dilution residual on g8a",
                            "proposal": "---\nmechanism_tags: [rolling_window_shrinkage]\n---\n# g9a\n",
                            "changes": [{"path": "template/predictor.py", "patch": "+roll_resid = 1\n"}],
                            "decision": _decision_from_tasks(g8a_scores, g9a_scores, adopted=True),
                        },
                        {
                            "name": "b",
                            "digest": "d_g9b",
                            "parent": "d_g8a",
                            "status": "adopted",
                            "summary": "g9a rolling residual x g6a MLP",
                            "proposal": "---\nmechanism_tags: [mlp_neural]\n---\n# g9b\n",
                            "changes": [{"path": "template/predictor.py", "patch": "+mlp_member = 1\n"}],
                            "decision": _decision_from_tasks(g8a_scores, g9b_tpl, adopted=True),
                        },
                    ],
                },
                g10_round,
            ],
        }

    def test_01_run3_g10b_on_g9a_never_illusion_or_refuted_on_matching_template_scale(self) -> None:
        view = self._run3_g9_g10_view(include_g10a=True, include_tattr=True)
        recs = build_attribution_records(view, task_groups=TASK_GROUPS)
        by_lbl = {r["label"]: r for r in recs}

        g10a = by_lbl["g10a"]
        g10b = by_lbl["g10b"]
        self.assertEqual(g10a["verdict"], VERDICT_CONFIRMED_MICRO_STEP)

        # g10b improved +0.0016 tpl over its actual base g9a (0.2843 vs 0.2827) despite trailing g9b by -0.0030 ep
        self.assertEqual(g10b["base_label"], "g9a")
        self.assertEqual(g10b["base_digest"], "d_g9a")
        self.assertEqual(g10b["base_hidden_scale"], "template")
        self.assertAlmostEqual(g10b["base_hidden_mean"], 0.2827, places=4)
        self.assertAlmostEqual(g10b["base_hidden_delta"], 0.001575, places=4)
        self.assertAlmostEqual(g10b["base_deficit"], -0.005975, places=4)
        self.assertEqual(g10b["verdict"], VERDICT_INCONCLUSIVE_NOISE)
        self.assertNotEqual(g10b["verdict"], VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
        self.assertNotEqual(g10b["verdict"], VERDICT_CONFIRMED_REGRESSION)
        self.assertEqual(g10b["local_hidden_consistency"], "base_improved_below_incumbent")
        self.assertFalse(
            any("符号反转" in s for s in g10b["expectation_check"]["surprises"]),
            g10b["expectation_check"],
        )
        # Overall expectation '+' matches positive base_hidden_delta (+0.0016)
        self.assertEqual(g10b["expectation_check"]["checked"], 1)
        self.assertEqual(g10b["expectation_check"]["matched"], 1)

        # Round 10 curation emits SUPPORT (from g10a) and ZERO REFUTE ops!
        delta10 = curate_round_deltas(view, generation=10, task_groups=TASK_GROUPS)
        self.assertIsNotNone(delta10)
        ops = (delta10 or {}).get("ops", ())
        refutes = [op for op in ops if op.get("op") == "REFUTE"]
        supports = {op["id"] for op in ops if op.get("op") == "SUPPORT"}
        self.assertEqual(refutes, [], f"g10b must NOT emit REFUTE: {refutes}")
        self.assertIn("exp-regime_dispatch", supports)
        self.assertIn("exp-event_regime_model", supports)

        # Playbook keeps both mechanisms provisional/confirmed_mechanism (+1/-0), never contested or overfit_trap!
        pb = build_experience_playbook(view, task_groups=TASK_GROUPS, attribution_records=recs)
        by_m = {e["mechanism_id"]: e for e in pb["entries"]}
        for mech in ("regime_dispatch", "event_regime_model"):
            self.assertEqual(by_m[mech]["status"], "provisional", by_m[mech])
            self.assertEqual(by_m[mech]["category"], "confirmed_mechanism", by_m[mech])
            self.assertEqual(by_m[mech]["helpful_count"], 1, by_m[mech])
            self.assertEqual(by_m[mech]["harmful_count"], 0, by_m[mech])

        # Even if g10b ran ALONE (without g10a confirming in the same round), NEVER refuted / overfit_trap!
        view_solo = self._run3_g9_g10_view(include_g10a=False, include_tattr=True)
        delta_solo = curate_round_deltas(view_solo, generation=10, task_groups=TASK_GROUPS)
        refutes_solo = [op for op in (delta_solo or {}).get("ops", ()) if op.get("op") == "REFUTE"]
        self.assertEqual(refutes_solo, [])
        pb_solo = build_experience_playbook(view_solo, task_groups=TASK_GROUPS)
        by_ms = {e["mechanism_id"]: e for e in pb_solo["entries"]}
        for mech in ("regime_dispatch", "event_regime_model"):
            self.assertNotEqual(by_ms[mech]["status"], "refuted", by_ms[mech])
            self.assertNotEqual(by_ms[mech]["category"], "overfit_trap", by_ms[mech])
            self.assertEqual(by_ms[mech]["harmful_count"], 0, by_ms[mech])

        # Anti-hallucination gate rejects any curated REFUTE / DEPRECATE citing base-improved g10b
        for op_kind in ("REFUTE", "DEPRECATE"):
            accepted, rejected = verify_playbook_delta(
                [{
                    "op": op_kind,
                    "id": "exp-regime_dispatch",
                    "title": "regime_dispatch",
                    "mechanism_tags": ["regime_dispatch"],
                    "evidence_refs": [{"gen": 10, "cand": "g10b", "delta": round(g10b["hidden_delta"], 4)}],
                }],
                recs,
            )
            self.assertEqual(accepted, [])
            self.assertEqual(len(rejected), 1)
            self.assertIn("non_incumbent_base_improved_evidence", rejected[0]["reason"])

        # Defense-in-depth: even if a synthetic record has verdict=LOCAL_TO_HIDDEN_ILLUSION with base_hidden_delta > 0,
        # playbook folding & apply_playbook_deltas still refuse to mark it refuted / overfit_trap.
        legacy_recs = [{**g10b, "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION}]
        pb_leg = build_experience_playbook(view_solo, attribution_records=legacy_recs)
        by_ml = {e["mechanism_id"]: e for e in pb_leg["entries"]}
        self.assertNotEqual(by_ml["regime_dispatch"]["status"], "refuted")
        self.assertNotEqual(by_ml["regime_dispatch"]["category"], "overfit_trap")
        applied, rej_n = apply_playbook_deltas(
            [],
            [{
                "generation": 10,
                "source": "curated",
                "ops": [{
                    "op": "REFUTE",
                    "id": "exp-regime_dispatch",
                    "title": "regime_dispatch",
                    "category": "overfit_trap",
                    "mechanism_tags": ["regime_dispatch"],
                    "evidence_refs": [{"gen": 10, "cand": "g10b", "delta": round(g10b["hidden_delta"], 4)}],
                }],
            }],
            legacy_recs,
        )
        self.assertEqual(applied, [])
        self.assertEqual(rej_n, 1)

    def test_02_episode_scale_fallback_and_within_noise_base_deficit_protection(self) -> None:
        # (a) Without template_attribution, g10b compares on episode/decision scale (+0.0038 over g9a)
        view_no_tattr = self._run3_g9_g10_view(include_g10a=False, include_tattr=False)
        recs = build_attribution_records(view_no_tattr, task_groups=TASK_GROUPS)
        g10b = next(r for r in recs if r["label"] == "g10b")
        self.assertEqual(g10b["base_hidden_scale"], "episode")
        self.assertAlmostEqual(g10b["base_hidden_delta"], 0.0038, places=4)
        self.assertEqual(g10b["verdict"], VERDICT_INCONCLUSIVE_NOISE)

        # (b) Within-noise (-0.0003 >= -0.0005) against own base while losing -0.0063 to incumbent
        #     solely because base trailed incumbent by -0.0060: NEVER illusion or confirmed regression!
        verdict, flags = _classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=-0.0063,
            win_share=0.25,
            task_deltas=[-0.006, -0.007, -0.006, -0.006],
            credible_veto=True,
            horizons={1: -0.006, 2: -0.006, 3: -0.007},
            groups={"b1": -0.006, "b2": -0.0065},
            local_uq_delta=0.0060,
            err_corr=0.92,
            ci_crosses_zero=False,
            template_gain=-0.0063,
            base_hidden_delta=-0.0003,
            base_deficit=-0.0060,
            base_label="g9a",
        )
        self.assertEqual(verdict, VERDICT_INCONCLUSIVE_NOISE)
        self.assertTrue(any("g9a" in f for f in flags), flags)

    def test_03_scale_matching_catches_real_degradation_and_preserves_refutation(self) -> None:
        # (a) Scale-matching prevents false cross-scale escape:
        #     g1b ran fast-track (tpl=0.200). g2b (base=g1b) ran LLM where template REGRESSED (-0.010 -> 0.190)
        #     while inner-loop LLM agents rescued episodes to 0.255 (still below inc ep 0.270).
        #     Comparing template-vs-template yields base_hidden_delta = -0.010 -> LOCAL_TO_HIDDEN_ILLUSION + REFUTE!
        g1b_tpl = {"t1": 0.200, "t2": 0.200}
        inc_tpl = {"t1": 0.250, "t2": 0.250}
        inc_ep = {"t1": 0.270, "t2": 0.270}
        g2b_tpl = {"t1": 0.190, "t2": 0.190}
        g2b_ep = {"t1": 0.255, "t2": 0.255}
        view_scale = {
            "run_id": "evo:v25_scale_match",
            "seed": {"digest": "d_seed"},
            "incumbent": "d_inc",
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": "d_seed",
                    "incumbent_after": "d_inc",
                    "adopted": "a",
                    "episodes": _fast_track_eps({
                        "incumbent": ("d_seed", None, {"t1": 0.150, "t2": 0.150}),
                        "a": ("d_inc", "a", inc_tpl),
                        "b": ("d_g1b", "b", g1b_tpl),
                    }),
                    "candidates": [
                        {
                            "name": "a", "digest": "d_inc", "parent": "d_seed", "status": "adopted",
                            "changes": [{"path": "template/predictor.py", "patch": "+gbdt = 1\n"}],
                            "decision": _decision_from_tasks({"t1": 0.150, "t2": 0.150}, inc_tpl, adopted=True),
                        },
                        {
                            "name": "b", "digest": "d_g1b", "parent": "d_seed", "status": "not_adopted",
                            "changes": [{"path": "template/predictor.py", "patch": "+ridge = 1\n"}],
                            "decision": _decision_from_tasks({"t1": 0.150, "t2": 0.150}, g1b_tpl),
                        },
                    ],
                },
                {
                    "generation": 2,
                    "finished": True,
                    "incumbent": "d_inc",
                    "episodes": _llm_eps({"incumbent": ("d_inc", None, inc_ep), "b": ("d_g2b", "b", g2b_ep)}),
                    "template_attribution": _make_tattr("d_inc", inc_tpl, inc_ep, {"b": ("d_g2b", g2b_tpl, g2b_ep)}),
                    "candidates": [{
                        "name": "b",
                        "digest": "d_g2b",
                        "parent": "d_inc",
                        "base": {"label": "g1b", "digest": "d_g1b"},
                        "status": "not_adopted",
                        "proposal": "---\nbase: g1b\nmechanism_tags: [broken_non_inc_edit]\n---\n# g2b\n",
                        "changes": [{"path": "template/predictor.py", "patch": "+broken_knob = 99\n"}],
                        "smoke": {"score": 0.212, "incumbent_score": 0.200, "status": "ok"},
                        "decision": _decision_from_tasks(inc_ep, g2b_ep, interval=[-0.020, -0.010]),
                    }],
                },
            ],
        }
        recs_scale = build_attribution_records(view_scale)
        g2b = next(r for r in recs_scale if r["label"] == "g2b")
        self.assertEqual(g2b["base_hidden_scale"], "template")
        self.assertAlmostEqual(g2b["base_hidden_delta"], -0.010, places=4)
        self.assertEqual(g2b["verdict"], VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
        delta2 = curate_round_deltas(view_scale, generation=2)
        self.assertTrue(any(op["op"] == "REFUTE" and op["id"] == "exp-broken_non_inc_edit" for op in delta2["ops"]))
        pb_scale = build_experience_playbook(view_scale, attribution_records=recs_scale)
        e_broken = next(e for e in pb_scale["entries"] if e["mechanism_id"] == "broken_non_inc_edit")
        self.assertEqual(e_broken["status"], "refuted")
        self.assertEqual(e_broken["category"], "overfit_trap")

        # (b) True severe regression vs non-incumbent base (no local illusion) -> CONFIRMED_REGRESSION
        v_reg, _ = _classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=-0.016,
            win_share=0.0,
            task_deltas=[-0.016, -0.016],
            credible_veto=False,
            horizons={},
            groups={},
            local_uq_delta=-0.008,
            err_corr=0.90,
            ci_crosses_zero=False,
            template_gain=-0.016,
            base_hidden_delta=-0.010,
            base_deficit=-0.006,
            base_label="g9a",
        )
        self.assertEqual(v_reg, VERDICT_CONFIRMED_REGRESSION)

        # (c) Sub-practical noise (-0.002) vs base amplified to -0.008 vs incumbent by -0.006 base deficit -> not reg
        v_small_vs_base, _ = _classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=-0.008,
            win_share=0.25,
            task_deltas=[-0.008, -0.008],
            credible_veto=False,
            horizons={},
            groups={},
            local_uq_delta=-0.001,
            err_corr=0.92,
            ci_crosses_zero=False,
            template_gain=-0.008,
            base_hidden_delta=-0.002,
            base_deficit=-0.006,
            base_label="g9a",
        )
        self.assertNotEqual(v_small_vs_base, VERDICT_CONFIRMED_REGRESSION)

        # (d) Full refutation power preserved when base == incumbent (base_hidden_delta is None)
        v_inc_ill, _ = _classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=-0.003,
            win_share=0.25,
            task_deltas=[-0.003, -0.003],
            credible_veto=False,
            horizons={},
            groups={},
            local_uq_delta=0.005,
            err_corr=0.95,
            ci_crosses_zero=True,
            template_gain=-0.003,
        )
        self.assertEqual(v_inc_ill, VERDICT_LOCAL_TO_HIDDEN_ILLUSION)


class TestV25LineageCrossoverPreservation(unittest.TestCase):
    """Task 2 [P1]: Preserve adopted ``parent`` chain in ``build_lineage_chain`` on crossover children."""

    def test_04_run3_g9b_crossover_with_g6a_preserves_g8a_trunk_and_absorbed_status(self) -> None:
        g6a_mlp_patch = "\n".join(f"+mlp_sibling_layer_{i} = {i} * 0.01" for i in range(25))
        g9b_patch = g6a_mlp_patch + "\n+rolling_resid_window = 120\n"
        base_tasks = {"t1": 0.265, "t2": 0.268}
        g5a_tasks = {"t1": 0.278, "t2": 0.280}
        g6a_tasks = {"t1": 0.280, "t2": 0.282}
        g8a_tasks = {"t1": 0.281, "t2": 0.283}
        g9b_tasks = {"t1": 0.288, "t2": 0.290}

        view = {
            "run_id": "evo:v25_run3_g9_crossover",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_g9b",
            "rounds": [
                {
                    "generation": 5,
                    "finished": True,
                    "incumbent": "d_seed",
                    "incumbent_after": "d_g5a",
                    "adopted": "a",
                    "candidates": [{
                        "name": "a",
                        "digest": "d_g5a",
                        "parent": "d_seed",
                        "status": "adopted",
                        "summary": "linear sibling ensemble",
                        "proposal": "---\nbase: incumbent\nmechanism_tags: [linear_ridge]\n---\n# g5a\n",
                        "changes": [{"path": "template/predictor.py", "patch": "+ridge_alpha = 1.0\n"}],
                        "decision": _decision_from_tasks(base_tasks, g5a_tasks, adopted=True),
                    }],
                },
                {
                    "generation": 6,
                    "finished": True,
                    "incumbent": "d_g5a",
                    "candidates": [{
                        "name": "a",
                        "digest": "d_g6a",
                        "parent": "d_g5a",
                        "status": "not_adopted",
                        "summary": "MLP sibling on g5a",
                        "proposal": "---\nbase: incumbent\nmechanism_tags: [mlp_neural]\n---\n# g6a\n",
                        "changes": [{"path": "template/predictor.py", "patch": g6a_mlp_patch}],
                        "decision": _decision_from_tasks(g5a_tasks, g6a_tasks),
                    }],
                },
                {
                    "generation": 8,
                    "finished": True,
                    "incumbent": "d_g5a",
                    "incumbent_after": "d_g8a",
                    "adopted": "a",
                    "candidates": [{
                        "name": "a",
                        "digest": "d_g8a",
                        "parent": "d_g5a",
                        "status": "adopted",
                        "summary": "LOO cross-target momentum & community pressure",
                        "proposal": (
                            "---\nbase: incumbent\n"
                            "mechanism_tags: [cross_target_coupling, community_state_features, residual_dynamics]\n"
                            "---\n# g8a\n"
                        ),
                        "changes": [{"path": "template/predictor.py", "patch": "+loo_cross_target = True\n"}],
                        "decision": _decision_from_tasks(g5a_tasks, g8a_tasks, adopted=True),
                    }],
                },
                {
                    "generation": 9,
                    "finished": True,
                    "incumbent": "d_g8a",
                    "incumbent_after": "d_g9b",
                    "adopted": "b",
                    "candidates": [{
                        "name": "b",
                        "digest": "d_g9b",
                        "parent": "d_g8a",
                        "status": "adopted",
                        "summary": "g8a + rolling residual + g6a MLP crossover",
                        "proposal": (
                            "---\nbase: incumbent\n"
                            "mechanism_tags: [complementary_crossover, mlp_neural]\n"
                            "---\n# g9b\n"
                        ),
                        "changes": [{"path": "template/predictor.py", "patch": g9b_patch}],
                        "decision": _decision_from_tasks(g8a_tasks, g9b_tasks, adopted=True),
                    }],
                },
            ],
        }

        recs = build_attribution_records(view)
        by_lbl = {r["label"]: r for r in recs}

        # g9b keeps adopted incumbent g8a as base (NOT overwritten by older g6a!), recording g6a as crossover_donor
        self.assertEqual(by_lbl["g9b"]["base_label"], "incumbent")
        self.assertEqual(by_lbl["g9b"]["base_digest"], "d_g8a")
        self.assertFalse(by_lbl["g9b"].get("base_inferred"))
        self.assertIn("d_g6a", by_lbl["g9b"].get("crossover_donors", ()))

        # Lineage chain keeps g8a on trunk & hops, with g6a recorded as secondary crossover donor
        chain = build_lineage_chain(view, recs)
        self.assertEqual([h["digest"] for h in chain["hops"]], ["d_g5a", "d_g8a", "d_g9b"])
        self.assertIn("d_g8a", chain["trunk_digests"])
        self.assertIn("d_g5a", chain["trunk_digests"])
        self.assertIn("d_g9b", chain["trunk_digests"])
        self.assertIn("d_g6a", chain["hops"][-1].get("crossover_donors", ()))
        lineage_md = render_lineage_chain(view, recs)
        self.assertIn("g8a", lineage_md)
        self.assertIn("[交叉←g6a]", lineage_md)

        # All 3 of g8a's adopted mechanisms stay absorbed_in_incumbent (NEVER reverted to provisional!)
        pb = build_experience_playbook(view, attribution_records=recs)
        by_m = {e["mechanism_id"]: e for e in pb["entries"]}
        for mech in ("cross_target_coupling", "community_state_features", "residual_dynamics"):
            self.assertEqual(by_m[mech]["status"], "absorbed_in_incumbent", by_m[mech])
        self.assertEqual(by_m["linear_ridge"]["status"], "absorbed_in_incumbent")
        self.assertEqual(by_m["complementary_crossover"]["status"], "absorbed_in_incumbent")

    def test_05_build_lineage_chain_preserves_adopted_parent_on_inferred_or_older_base_records(self) -> None:
        base_recs = [
            {
                "generation": 5, "name": "a", "label": "g5a", "digest": "d_g5a",
                "parent": "d_seed", "base_label": "incumbent", "base_digest": "d_seed",
                "adopted": True, "verdict": VERDICT_CONFIRMED_WIN, "hidden_delta": 0.013,
                "better": 4, "tasks": 4, "horizons": {}, "groups": {},
                "mechanism_tags": ["linear_ridge"], "changed_symbols": [], "summary": "g5a",
            },
            {
                "generation": 6, "name": "a", "label": "g6a", "digest": "d_g6a",
                "parent": "d_g5a", "base_label": "incumbent", "base_digest": "d_g5a",
                "adopted": False, "verdict": VERDICT_INCONCLUSIVE_NOISE, "hidden_delta": 0.002,
                "better": 3, "tasks": 4, "horizons": {}, "groups": {},
                "mechanism_tags": ["mlp_neural"], "changed_symbols": [], "summary": "g6a",
            },
            {
                "generation": 8, "name": "a", "label": "g8a", "digest": "d_g8a",
                "parent": "d_g5a", "base_label": "incumbent", "base_digest": "d_g5a",
                "adopted": True, "verdict": VERDICT_CONFIRMED_WIN, "hidden_delta": 0.0021,
                "better": 3, "tasks": 4, "horizons": {}, "groups": {},
                "mechanism_tags": ["cross_target_coupling", "community_state_features", "residual_dynamics"],
                "changed_symbols": [], "summary": "g8a",
            },
            {
                "generation": 8, "name": "b", "label": "g8b", "digest": "d_g8b",
                "parent": "d_g5a", "base_label": "incumbent", "base_digest": "d_g5a",
                "adopted": False, "verdict": VERDICT_INCONCLUSIVE_NOISE, "hidden_delta": -0.002,
                "better": 1, "tasks": 4, "horizons": {}, "groups": {},
                "mechanism_tags": ["kernel_svm"], "changed_symbols": [], "summary": "g8b",
            },
        ]
        view_min = {"run_id": "evo:legacy_lineage", "seed": {"digest": "d_seed", "name": "seed"}, "incumbent": "d_g9b"}

        for label, g9b_extra, expected_donor in (
            (
                "legacy_base_inferred_older",
                {"base_label": "g6a", "base_digest": "d_g6a", "base_inferred": True},
                "d_g6a",
            ),
            ("explicit_older_crossover_donor", {"base_label": "g6a", "base_digest": "d_g6a"}, "d_g6a"),
            (
                "inferred_same_gen_sibling",
                {"base_label": "g8b", "base_digest": "d_g8b", "base_inferred": True},
                "d_g8b",
            ),
        ):
            with self.subTest(case=label):
                recs = [
                    *base_recs,
                    {
                        "generation": 9, "name": "b", "label": "g9b", "digest": "d_g9b",
                        "parent": "d_g8a", "adopted": True, "verdict": VERDICT_CONFIRMED_WIN,
                        "hidden_delta": 0.0078, "better": 4, "tasks": 4, "horizons": {}, "groups": {},
                        "mechanism_tags": ["complementary_crossover"], "changed_symbols": [], "summary": "g9b",
                        **g9b_extra,
                    },
                ]
                chain = build_lineage_chain(view_min, recs)
                self.assertEqual([h["digest"] for h in chain["hops"]], ["d_g5a", "d_g8a", "d_g9b"])
                self.assertIn("d_g8a", chain["trunk_digests"])
                self.assertIn(expected_donor, chain["hops"][-1].get("crossover_donors", ()))

                pb = build_experience_playbook(view_min, attribution_records=recs)
                by_m = {e["mechanism_id"]: e for e in pb["entries"]}
                for mech in ("cross_target_coupling", "community_state_features", "residual_dynamics"):
                    self.assertEqual(by_m[mech]["status"], "absorbed_in_incumbent", by_m[mech])

    def test_06_post_parent_stepping_stones_and_explicit_beam_branches_preserved(self) -> None:
        # (a) Post-parent stepping stone chain (g1a adopted -> g3a step -> g4a step -> g5a copied g4a without reset)
        g3a_lines = "\n".join(f"+g3a_shared_step_{i} = {i}" for i in range(20))
        g4a_lines = g3a_lines + "\n" + "\n".join(f"+g4a_extra_step_{i} = {i}" for i in range(10))
        g5a_lines = g4a_lines + "\n+g5a_polish = True\n"
        t0 = {"t1": 0.220, "t2": 0.240}
        t1 = {"t1": 0.255, "t2": 0.265}
        t3 = {"t1": 0.260, "t2": 0.270}
        t4 = {"t1": 0.268, "t2": 0.276}
        t5 = {"t1": 0.278, "t2": 0.285}

        view_step = {
            "run_id": "evo:v25_stepping_stone",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_g5a",
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": "d_seed",
                    "incumbent_after": "d_g1a",
                    "adopted": "a",
                    "candidates": [{
                        "name": "a", "digest": "d_g1a", "parent": "d_seed", "status": "adopted",
                        "proposal": "---\nmechanism_tags: [gbdt]\n---\n# g1a\n",
                        "changes": [{"path": "template/predictor.py", "patch": "+gbdt = 1\n"}],
                        "decision": _decision_from_tasks(t0, t1, adopted=True),
                    }],
                },
                {
                    "generation": 3, "finished": True, "incumbent": "d_g1a",
                    "candidates": [{
                        "name": "a", "digest": "d_g3a", "parent": "d_g1a", "status": "not_adopted",
                        "changes": [{"path": "template/predictor.py", "patch": g3a_lines}],
                        "decision": _decision_from_tasks(t1, t3),
                    }],
                },
                {
                    "generation": 4, "finished": True, "incumbent": "d_g1a",
                    "candidates": [{
                        "name": "a", "digest": "d_g4a", "parent": "d_g1a", "status": "not_adopted",
                        "changes": [{"path": "template/predictor.py", "patch": g4a_lines}],
                        "decision": _decision_from_tasks(t1, t4),
                    }],
                },
                {
                    "generation": 5, "finished": True, "incumbent": "d_g1a", "incumbent_after": "d_g5a", "adopted": "a",
                    "candidates": [{
                        "name": "a", "digest": "d_g5a", "parent": "d_g1a", "status": "adopted",
                        "proposal": "---\nbase: incumbent\nmechanism_tags: [linear_ridge]\n---\n# g5a\n",
                        "changes": [{"path": "template/predictor.py", "patch": g5a_lines}],
                        "decision": _decision_from_tasks(t1, t5, adopted=True),
                    }],
                },
            ],
        }
        recs_step = build_attribution_records(view_step)
        by_step = {r["label"]: r for r in recs_step}
        # g4a (gen=4 > 1) IS a post-parent stepping stone -> still inferred on g5a!
        self.assertEqual(by_step["g5a"]["base_digest"], "d_g4a")
        self.assertTrue(by_step["g5a"].get("base_inferred"))
        chain_step = build_lineage_chain(view_step, recs_step)
        self.assertEqual(
            [(h["label"], h["is_stepping_stone"]) for h in chain_step["hops"]],
            [("g1a", False), ("g3a", True), ("g4a", True), ("g5a", False)],
        )
        self.assertIn("d_g1a", chain_step["trunk_digests"])

        # (b) Explicit beam branch replacement (d2b on beam_parent=d1b replacing d1a) still traces [d1b, d2b]
        view_beam = {
            "run_id": "evo:v25_beam",
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "d2b",
            "rounds": [
                {
                    "generation": 1, "finished": True, "incumbent": "s0", "incumbent_after": "d1a", "adopted": "a",
                    "candidates": [
                        {
                            "name": "a", "digest": "d1a", "parent": "s0", "status": "adopted",
                            "decision": _decision_from_tasks(t0, t1, adopted=True),
                        },
                        {
                            "name": "b", "digest": "d1b", "parent": "s0", "status": "not_adopted",
                            "decision": _decision_from_tasks(t0, t3),
                        },
                    ],
                },
                {
                    "generation": 2, "finished": True, "incumbent": "d1a", "incumbent_after": "d2b", "adopted": "b",
                    "candidates": [{
                        "name": "b", "digest": "d2b", "parent": "d1a", "status": "adopted",
                        "beam_branch": 2, "beam_parent": "d1b", "beam_parent_label": "g1b",
                        "decision": _decision_from_tasks(t1, t5, adopted=True),
                    }],
                },
            ],
        }
        recs_beam = build_attribution_records(view_beam)
        chain_beam = build_lineage_chain(view_beam, recs_beam)
        self.assertEqual([h["digest"] for h in chain_beam["hops"]], ["d1b", "d2b"])

    def test_07_combined_run3_gen5_to_gen10_lineage_and_non_incumbent_attribution(self) -> None:
        """End-to-end replay combining Run #3 Gen 9 crossover (g9b x g6a) and Gen 10 g10b on g9a."""

        g6a_mlp_patch = "\n".join(f"+mlp_sibling_weight_{i} = {i} * 0.02" for i in range(24))
        g9b_patch = g6a_mlp_patch + "\n+rolling_resid_decay = 0.9\n"

        t_seed = {
            "microcosm.b1.control@2": 0.2000,
            "microcosm.b1.control@2:B1_OOD_A": 0.2500,
            "microcosm.b2.control@2": 0.2900,
            "microcosm.b2.control@2:B2_OOD_A": 0.3200,
        }
        t_g5a = {
            "microcosm.b1.control@2": 0.2158,
            "microcosm.b1.control@2:B1_OOD_A": 0.2622,
            "microcosm.b2.control@2": 0.3045,
            "microcosm.b2.control@2:B2_OOD_A": 0.3327,
        }
        t_g6a = {
            "microcosm.b1.control@2": 0.2191,
            "microcosm.b1.control@2:B1_OOD_A": 0.2532,
            "microcosm.b2.control@2": 0.3086,
            "microcosm.b2.control@2:B2_OOD_A": 0.3436,
        }
        t_g8a = {
            "microcosm.b1.control@2": 0.2206,
            "microcosm.b1.control@2:B1_OOD_A": 0.2621,
            "microcosm.b2.control@2": 0.3067,
            "microcosm.b2.control@2:B2_OOD_A": 0.3341,
        }
        t_g9a = {
            "microcosm.b1.control@2": 0.2274,
            "microcosm.b1.control@2:B1_OOD_A": 0.2618,
            "microcosm.b2.control@2": 0.3062,
            "microcosm.b2.control@2:B2_OOD_A": 0.3354,
        }
        t_g9b_tpl = {
            "microcosm.b1.control@2": 0.2297,
            "microcosm.b1.control@2:B1_OOD_A": 0.2664,
            "microcosm.b2.control@2": 0.3175,
            "microcosm.b2.control@2:B2_OOD_A": 0.3411,
        }
        t_g9b_ep = {
            "microcosm.b1.control@2": 0.2331,
            "microcosm.b1.control@2:B1_OOD_A": 0.2664,
            "microcosm.b2.control@2": 0.3175,
            "microcosm.b2.control@2:B2_OOD_A": 0.3411,
        }
        t_g10a_tpl = {
            "microcosm.b1.control@2": 0.2351,
            "microcosm.b1.control@2:B1_OOD_A": 0.2681,
            "microcosm.b2.control@2": 0.3151,
            "microcosm.b2.control@2:B2_OOD_A": 0.3420,
        }
        t_g10a_ep = {
            "microcosm.b1.control@2": 0.2351,
            "microcosm.b1.control@2:B1_OOD_A": 0.2708,
            "microcosm.b2.control@2": 0.3151,
            "microcosm.b2.control@2:B2_OOD_A": 0.3420,
        }
        t_g10b_tpl = {
            "microcosm.b1.control@2": 0.2342,
            "microcosm.b1.control@2:B1_OOD_A": 0.2636,
            "microcosm.b2.control@2": 0.3033,
            "microcosm.b2.control@2:B2_OOD_A": 0.3360,
        }
        t_g10b_ep = {
            "microcosm.b1.control@2": 0.2407,
            "microcosm.b1.control@2:B1_OOD_A": 0.2631,
            "microcosm.b2.control@2": 0.3112,
            "microcosm.b2.control@2:B2_OOD_A": 0.3310,
        }

        view = {
            "run_id": "evo:v25_run3_full_g5_g10",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_g9b",
            "rounds": [
                {
                    "generation": 5,
                    "finished": True,
                    "incumbent": "d_seed",
                    "incumbent_after": "d_g5a",
                    "adopted": "a",
                    "episodes": _fast_track_eps({
                        "incumbent": ("d_seed", None, t_seed),
                        "a": ("d_g5a", "a", t_g5a),
                    }),
                    "candidates": [{
                        "name": "a", "digest": "d_g5a", "parent": "d_seed", "status": "adopted",
                        "proposal": "---\nbase: incumbent\nmechanism_tags: [linear_ridge]\n---\n# g5a\n",
                        "changes": [{"path": "template/predictor.py", "patch": "+ridge = 1\n"}],
                        "decision": _decision_from_tasks(t_seed, t_g5a, adopted=True),
                    }],
                },
                {
                    "generation": 6,
                    "finished": True,
                    "incumbent": "d_g5a",
                    "episodes": _fast_track_eps({
                        "incumbent": ("d_g5a", None, t_g5a),
                        "a": ("d_g6a", "a", t_g6a),
                    }),
                    "candidates": [{
                        "name": "a", "digest": "d_g6a", "parent": "d_g5a", "status": "not_adopted",
                        "proposal": "---\nbase: incumbent\nmechanism_tags: [mlp_neural]\n---\n# g6a\n",
                        "changes": [{"path": "template/predictor.py", "patch": g6a_mlp_patch}],
                        "decision": _decision_from_tasks(t_g5a, t_g6a),
                    }],
                },
                {
                    "generation": 8,
                    "finished": True,
                    "incumbent": "d_g5a",
                    "incumbent_after": "d_g8a",
                    "adopted": "a",
                    "episodes": _fast_track_eps({
                        "incumbent": ("d_g5a", None, t_g5a),
                        "a": ("d_g8a", "a", t_g8a),
                    }),
                    "candidates": [{
                        "name": "a", "digest": "d_g8a", "parent": "d_g5a", "status": "adopted",
                        "proposal": (
                            "---\nbase: incumbent\n"
                            "mechanism_tags: [cross_target_coupling, community_state_features, residual_dynamics]\n"
                            "---\n# g8a\n"
                        ),
                        "changes": [{"path": "template/predictor.py", "patch": "+loo_cross_target = True\n"}],
                        "decision": _decision_from_tasks(t_g5a, t_g8a, adopted=True),
                    }],
                },
                {
                    "generation": 9,
                    "finished": True,
                    "incumbent": "d_g8a",
                    "incumbent_after": "d_g9b",
                    "adopted": "b",
                    "episodes": _fast_track_eps({
                        "incumbent": ("d_g8a", None, t_g8a),
                        "a": ("d_g9a", "a", t_g9a),
                        "b": ("d_g9b", "b", t_g9b_tpl),
                    }),
                    "candidates": [
                        {
                            "name": "a", "digest": "d_g9a", "parent": "d_g8a", "status": "passed",
                            "proposal": (
                                "---\nbase: incumbent\nmechanism_tags: [rolling_window_shrinkage]\n---\n# g9a\n"
                            ),
                            "changes": [{"path": "template/predictor.py", "patch": "+roll_window = 120\n"}],
                            "decision": _decision_from_tasks(t_g8a, t_g9a, adopted=True),
                        },
                        {
                            "name": "b", "digest": "d_g9b", "parent": "d_g8a", "status": "adopted",
                            "proposal": "---\nbase: incumbent\nmechanism_tags: [complementary_crossover]\n---\n# g9b\n",
                            "changes": [{"path": "template/predictor.py", "patch": g9b_patch}],
                            "decision": _decision_from_tasks(t_g8a, t_g9b_tpl, adopted=True),
                        },
                    ],
                },
                {
                    "generation": 10,
                    "finished": True,
                    "incumbent": "d_g9b",
                    "episodes": _llm_eps({
                        "incumbent": ("d_g9b", None, t_g9b_ep),
                        "a": ("d_g10a", "a", t_g10a_ep),
                        "b": ("d_g10b", "b", t_g10b_ep),
                    }),
                    "template_attribution": _make_tattr(
                        "d_g9b",
                        t_g9b_tpl,
                        t_g9b_ep,
                        {
                            "a": ("d_g10a", t_g10a_tpl, t_g10a_ep),
                            "b": ("d_g10b", t_g10b_tpl, t_g10b_ep),
                        },
                    ),
                    "candidates": [
                        {
                            "name": "a", "digest": "d_g10a", "parent": "d_g9b", "status": "not_adopted",
                            "proposal": (
                                "---\nbase: incumbent\n"
                                "mechanism_tags: [regime_dispatch, event_regime_model]\n---\n# g10a\n"
                            ),
                            "changes": [{"path": "template/predictor.py", "patch": "+event_dispatch = True\n"}],
                            "smoke": {"score": 0.2816, "incumbent_score": 0.2766, "status": "ok"},
                            "decision": _decision_from_tasks(
                                t_g9b_ep, t_g10a_ep, interval=[-0.0023, 0.0053],
                                horizons={1: 0.0020, 2: 0.0008, 3: 0.0008},
                            ),
                        },
                        {
                            "name": "b", "digest": "d_g10b", "parent": "d_g9b",
                            "base": {"label": "g9a", "digest": "d_g9a"},
                            "status": "not_adopted",
                            "proposal": (
                                "---\nbase: g9a\n"
                                "mechanism_tags: [regime_dispatch, event_regime_model]\n---\n# g10b\n"
                            ),
                            "changes": [{"path": "template/predictor.py", "patch": "+event_dispatch = True\n"}],
                            "smoke": {"score": 0.2814, "incumbent_score": 0.2766, "status": "ok"},
                            "decision": _decision_from_tasks(
                                t_g9b_ep, t_g10b_ep, interval=[-0.0096, 0.0043],
                                horizons={1: -0.0050, 2: -0.0009, 3: -0.0033},
                            ),
                        },
                    ],
                },
            ],
        }

        recs = build_attribution_records(view, task_groups=TASK_GROUPS)
        chain = build_lineage_chain(view, recs)
        pb = build_experience_playbook(view, task_groups=TASK_GROUPS, attribution_records=recs)
        by_m = {e["mechanism_id"]: e for e in pb["entries"]}

        # Gen 9 invariant: g8a remains on trunk & all 3 adopted mechanisms remain absorbed_in_incumbent
        self.assertEqual([h["digest"] for h in chain["hops"]], ["d_g5a", "d_g8a", "d_g9b"])
        self.assertIn("d_g8a", chain["trunk_digests"])
        for mech in ("cross_target_coupling", "community_state_features", "residual_dynamics"):
            self.assertEqual(by_m[mech]["status"], "absorbed_in_incumbent", by_m[mech])

        # Gen 10 invariant: g10b on g9a is NOT illusion / NOT refuted; both mechanisms stay positive provisional
        by_lbl = {r["label"]: r for r in recs}
        self.assertEqual(by_lbl["g10b"]["verdict"], VERDICT_INCONCLUSIVE_NOISE)
        self.assertGreater(by_lbl["g10b"]["base_hidden_delta"], 0.001)
        for mech in ("regime_dispatch", "event_regime_model"):
            self.assertEqual(by_m[mech]["status"], "provisional", by_m[mech])
            self.assertEqual(by_m[mech]["category"], "confirmed_mechanism", by_m[mech])
            self.assertEqual(by_m[mech]["helpful_count"], 1, by_m[mech])
            self.assertEqual(by_m[mech]["harmful_count"], 0, by_m[mech])
        d10 = curate_round_deltas(view, generation=10, task_groups=TASK_GROUPS)
        self.assertFalse(any(op["op"] == "REFUTE" for op in (d10 or {}).get("ops", ())))


if __name__ == "__main__":
    unittest.main()
