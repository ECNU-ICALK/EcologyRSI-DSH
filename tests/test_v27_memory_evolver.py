"""Comprehensive unit & offline replay tests for V27 Wave-1 Memory, Playbook, and Evolver fixes.

Covers all 4 workstreams:
1. [P0-2] Ceteris-paribus Playbook sign-flip elimination (cd1_b Gen 8 deterministic tpl_pair over R=1
   relay noise, R>=2 reliability floor, explicit baseline labels & attr_delta/incumbent_delta refs).
2. [P1-2a] CONFIRMED_MICRO_STEP noise echo chamber shutdown (delta >= max(0.002, 0.4*min_delta) +
   statistical support + 2-round unadopted mechanism cooldown), trunk-absorbed diffing, MARK_ABSORBED >
   SUPPORT same-round collapse, and engineering_ops exemption from accuracy blame.
3. [P0-1 + P1-1] Effective pretrained unlock (timesfm25 in list_model_tools & prompts), pretrained
   probe template (future=future + active segment_id slice + zero-well preservation), blend_w L2
   shrinkage / starvation guard / full weight curve / per-horizon breakdown / sign-inversion step-down,
   and cross-branch train_standalone_model canonical dedup (sequential + concurrent).
4. [P0-3 + P1-2b + P2-6a] Active-measurement-scoped incumbent probe reference (preserving local-vs-hidden
   tolerance), scope="fast" probe-hardest task representativeness, local-to-holdout shrinkage guard,
   evolver timeout salvage into run-scoped draft, and universal template/**/*.py complexity caps.
"""

from __future__ import annotations

import io
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.judge import PRE_LOCAL_STAGE, Limits, calibration_pre_stage
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.evolver import (
    _STANDALONE_TRAIN_CACHE,
    _STANDALONE_TRAIN_DEDUP_LOCK,
    BLEND_STARVED_PRE_MAX_W,
    TEMPLATE_MODULE_WARN_LINES,
    EvolverTools,
    _canonical_standalone_train_config,
    _compute_local_to_holdout_shrinkage,
    _effective_pretrained_enabled,
    _observed_incumbent_episode_probe_rate,
    _template_monolith_check,
    brief,
    copy_tree,
)
from ecogym.evolution.experience import (
    VERDICT_CONFIRMED_MICRO_STEP,
    VERDICT_INCONCLUSIVE_NOISE,
    VERDICT_TRADE_OFF_SPECIALIST,
    _classify_verdict,
    build_attribution_records,
)
from ecogym.evolution.fold import fold
from ecogym.evolution.playbook import (
    _collapse_same_round_ops,
    build_experience_playbook,
    curate_round_deltas,
    is_engineering_ops_tag,
    verify_playbook_delta,
)
from ecogym.harness import Harness, seed
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers import Genome
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_task

_V26_AUDIT_ROOT = Path(
    "/Users/jiezhou/.gemini/antigravity/brain/2b60f15a-9d35-4472-a6ff-293f2f96dd74/scratch/v26_audit"
)


def _decision(
    inc_scores: dict[str, float],
    cand_scores: dict[str, float],
    *,
    adopted: bool = False,
    reason: str = "below_practical_delta",
    interval: list[float] | None = None,
    horizons: dict[int | str, float] | None = None,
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
        "interval": interval if interval is not None else [mean_d - 0.005, mean_d + 0.005],
        "tasks": tasks,
        "horizons": dict(horizons or {}),
        "groups": {},
    }


def _make_harness(root: Path, *, name: str = "inc", predictor_code: str | None = None) -> Harness:
    copy_tree(seed().root, root)
    if predictor_code is not None:
        (root / "template" / "predictor.py").write_text(predictor_code, encoding="utf-8")
    return Harness.load(root)


def _make_bench(
    task_id: str,
    dataset: str,
    *,
    days: int = 35,
    with_probes: bool = True,
    seed_val: int = 7,
) -> Any:
    n = days * 24
    rng = np.random.default_rng(seed_val)
    hours = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
    x_act = rng.uniform(0.0, 2.0, size=n).astype(np.float64)
    y_main = (
        10.0 + 0.5 * np.sin(np.arange(n) * 2.0 * np.pi / 24.0) - 0.8 * x_act + rng.normal(0.0, 0.2, size=n)
    ).astype(np.float64)
    frame = Frame.build(
        dataset,
        "1h",
        [("A", hours, {"y_main": y_main, "x_act": x_act})],
        {"y_main": ColumnSpec("y_main", "state", "u"), "x_act": ColumnSpec("x_act", "action", "u")},
    )
    probes = (
        (
            {
                "name": "act_lowers_y",
                "column": "x_act",
                "target": "y_main",
                "delta": 1.0,
                "expected_sign": -1,
                "horizons": (1,),
                "min_compliance": 0.75,
            },
        )
        if with_probes
        else ()
    )
    task = synthetic_task(
        id=task_id,
        dataset=dataset,
        targets=(Target("y_main", 1.0, lo=0.0, hi=30.0),),
        horizons=(1, 6),
        exogenous_roles=("action",),
        known_future_roles=("action",),
        probes=probes,
    )
    return synthetic_bench(task=task, frame=frame)


def _eval_from_target_skills(stage: Any, target_skill_by_horizon: dict[int, float]) -> Evaluation:
    """Build an aligned Evaluation whose skill at each cell horizon equals ``target_skill_by_horizon[h]``."""

    obs = np.asarray(stage.observed, dtype=np.float64)
    base = np.asarray(stage.baseline, dtype=np.float64)
    err = obs - base
    pred = np.empty_like(obs, dtype=np.float64)
    for ci, cell in enumerate(stage.cells):
        sk = float(target_skill_by_horizon.get(int(cell.horizon), 0.0))
        scale = 1.0 - sk
        pred[ci] = obs[ci] - scale * err[ci]
    return Evaluation(Genome("v27", {}), stage, pred, np.zeros(len(stage.cells), dtype=np.int64))


def _make_tools(
    root: Path,
    *,
    benches: list[Any],
    incumbent: Harness | None = None,
    model_context: Any | None = None,
    suite_gates: SuiteGates | None = None,
    names: tuple[str, ...] = ("a",),
    generation: int = 2,
    run_id: str = "evo:v27test",
) -> EvolverTools:
    inc = incumbent if incumbent is not None else _make_harness(root / "inc_harness")
    ev_root = root / "evo_work"
    (ev_root / "work" / "candidates").mkdir(parents=True, exist_ok=True)
    (ev_root / "work" / "proposals").mkdir(parents=True, exist_ok=True)
    (ev_root / "work" / "variants").mkdir(parents=True, exist_ok=True)
    for cname in names:
        copy_tree(inc.root, ev_root / "work" / "candidates" / cname)
    events: list[tuple[str, dict[str, Any]]] = []
    return EvolverTools(
        root=ev_root,
        incumbent=inc,
        names=names,
        tag="v27",
        smoke=benches[0],
        others=benches[1:],
        runtime=None,
        limits=Limits(),
        forbidden=frozenset(),
        deadline=clock.now() + 3600.0,
        usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0, calls=0),
        event=lambda k, b: events.append((k, dict(b))),
        generation=generation,
        model_context=model_context,
        suite_gates=suite_gates,
        drafts_dir=root / "drafts" / "evo_v27test",
        run_id=run_id,
    )


class TestV27Workstream1CeterisParibusSignFlip(unittest.TestCase):
    """[P0-2] Deterministic tpl_pair over noisy R=1 relay episodes + R>=2 floor + explicit baseline labels."""

    def test_cd1_g8_synthetic_prefers_tpl_pair_and_never_flips_microcosm_sign(self) -> None:
        task_groups = {
            "greenhouse.agc2018.cucumber@1": "agc_cucumber_2018_v2",
            "greenhouse.agc2019.tomato@1": "agc_tomato_2019_v2",
            "microcosm.b1@1": "microcosm_algae_b1_2026_v2",
            "microcosm.b2@1": "microcosm_algae_b2_2026_v2",
        }
        inc_ep = {
            "greenhouse.agc2018.cucumber@1": 0.180,
            "greenhouse.agc2019.tomato@1": 0.160,
            "microcosm.b1@1": 0.385,
            "microcosm.b2@1": 0.455,
        }
        # g8r1b only had R=1 relay episodes with noisy flop on tomato (0.083) & lucky sub on b2 (0.507)
        g8r1b_tpl = {
            "greenhouse.agc2018.cucumber@1": 0.178,
            "greenhouse.agc2019.tomato@1": 0.155,
            "microcosm.b1@1": 0.385,
            "microcosm.b2@1": 0.460,
        }
        g8r1b_ep_r1 = {
            "greenhouse.agc2018.cucumber@1": 0.178,
            "greenhouse.agc2019.tomato@1": 0.083,  # R=1 flop!
            "microcosm.b1@1": 0.385,
            "microcosm.b2@1": 0.507,  # R=1 lucky sub!
        }
        # g8a only edited greenhouse (+0.007 on cucumber/tomato); microcosm 100% identical to g8r1b!
        g8a_tpl = {
            "greenhouse.agc2018.cucumber@1": 0.185,
            "greenhouse.agc2019.tomato@1": 0.162,
            "microcosm.b1@1": 0.385,
            "microcosm.b2@1": 0.460,
        }
        g8a_ep_r2 = {
            "greenhouse.agc2018.cucumber@1": 0.183,
            "greenhouse.agc2019.tomato@1": 0.154,  # -0.006 vs inc
            "microcosm.b1@1": 0.386,
            "microcosm.b2@1": 0.472,  # +0.017 vs inc (but -0.035 vs noisy R=1 g8r1b!)
        }

        # Build R=1 relay episodes for g8r1b (with scored_start template scores) and R=2 final episodes for g8a
        relay_eps = [
            {
                "harness": "d_g8r1b",
                "role": "candidate",
                "candidate": "b",
                "task": tid,
                "status": "finished",
                "score_status": "ok",
                "score": g8r1b_ep_r1[tid],
                "fast_track": False,
                "scored_start": tid in ("greenhouse.agc2018.cucumber@1", "microcosm.b1@1"),
            }
            for tid in sorted(g8r1b_ep_r1)
        ]
        final_eps = []
        for rep in range(2):
            for tid in sorted(g8a_ep_r2):
                final_eps.append({
                    "harness": "d_g8a",
                    "role": "candidate",
                    "candidate": "a",
                    "episode": f"ep-g8a-{tid}-{rep}",
                    "task": tid,
                    "status": "finished",
                    "score_status": "ok",
                    "score": g8a_ep_r2[tid],
                    "fast_track": False,
                })
        view = {
            "run_id": "evo:cd1_b_v27_test",
            "seed": {"digest": "d_inc", "name": "inc"},
            "incumbent": "d_inc",
            "rounds": [
                {
                    "generation": 8,
                    "finished": True,
                    "incumbent": "d_inc",
                    "relay_stages": [
                        {
                            "stage": 1,
                            "finished": True,
                            "episodes": relay_eps,
                            "candidates": [
                                {
                                    "name": "b",
                                    "digest": "d_g8r1b",
                                    "template_scores": g8r1b_tpl,
                                }
                            ],
                        }
                    ],
                    "episodes": final_eps,
                    "template_attribution": {
                        "arms": {
                            "incumbent": {
                                "harness": "d_inc",
                                "tasks": {
                                    tid: {
                                        "template": {"status": "ok", "score": inc_ep[tid]},
                                        "episode_mean": inc_ep[tid],
                                        "episode_count": 2,
                                    }
                                    for tid in inc_ep
                                },
                            },
                            "a": {
                                "harness": "d_g8a",
                                "tasks": {
                                    tid: {
                                        "template": {"status": "ok", "score": g8a_tpl[tid]},
                                        "episode_mean": g8a_ep_r2[tid],
                                        "episode_count": 2,
                                    }
                                    for tid in g8a_tpl
                                },
                            },
                        }
                    },
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g8a",
                            "parent": "d_inc",
                            "base": {"label": "g8r1b", "digest": "d_g8r1b"},
                            "status": "not_adopted",
                            "summary": "two-fold greenhouse alpha gate",
                            "proposal": (
                                "---\nbase: g8r1b\n"
                                "mechanism_tags: [residual_skill_gate, causal_oof_shrinkage]\n"
                                "expected_direction: {overall: '+'}\n---\n# g8a\n"
                            ),
                            "changes": [{"path": "template/predictor.py", "patch": "+alpha_gate = 0.55\n"}],
                            "decision": _decision(
                                inc_ep,
                                g8a_ep_r2,
                                interval=[-0.0034, 0.0110],
                                horizons={"1h:1": -0.014, "1d:3": 0.011},
                            ),
                        }
                    ],
                }
            ],
        }
        recs = build_attribution_records(view, task_groups=task_groups)
        rec = recs[0]
        # Must select deterministic zero-variance tpl_pair, NOT noisy R=1 relay episodes!
        self.assertEqual(rec["base_hidden_scale"], "template")
        self.assertEqual(rec["base_groups"]["microcosm_algae_b1_2026_v2"], 0.0)
        self.assertEqual(rec["base_groups"]["microcosm_algae_b2_2026_v2"], 0.0)
        self.assertGreater(rec["base_groups"]["agc_tomato_2019_v2"], 0.0)
        self.assertGreater(rec["base_groups"]["agc_cucumber_2018_v2"], 0.0)
        self.assertFalse(any("microcosm_algae_b2_2026_v2 -" in f for f in rec["verdict_flags"]))

        delta8 = curate_round_deltas(view, generation=8, task_groups=task_groups)
        self.assertIsNotNone(delta8)
        for op in (delta8 or {})["ops"]:
            # Condition explicitly tags baseline reference
            cond = str(op.get("condition") or "")
            self.assertTrue("相对在任" in cond or "相对起点" in cond, cond)
            # evidence_refs carries BOTH incumbent_delta and attr_delta + ref_baseline
            ref0 = op["evidence_refs"][0]
            self.assertIn("incumbent_delta", ref0)
            self.assertIn("attr_delta", ref0)
            self.assertEqual(ref0["ref_baseline"], "base:g8r1b(template)")
            self.assertNotAlmostEqual(ref0["incumbent_delta"], ref0["attr_delta"], places=4)

    def test_r1_episode_only_without_tpl_pair_cannot_trigger_tradeoff_or_refine_condition(self) -> None:
        # When base only has R=1 episodes AND NO tpl_pair exists, base_groups_reliable is False
        # so R=1 noise cannot trigger TRADE_OFF_SPECIALIST or Playbook REFINE_CONDITION.
        verdict, flags = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=0.001,
            win_share=0.5,
            task_deltas=[0.002, 0.002, 0.0, 0.0],
            credible_veto=False,
            horizons={},
            groups={"g1": 0.002, "g2": 0.0},
            local_uq_delta=0.002,
            err_corr=0.96,
            ci_crosses_zero=True,
            base_hidden_delta=0.005,
            base_groups={"g1": 0.035, "g2": -0.013},
            base_hidden_scale="episode",
            base_groups_reliable=False,
            base_label="g8r1b",
        )
        self.assertNotEqual(verdict, VERDICT_TRADE_OFF_SPECIALIST, flags)

    def test_cd1_mode_b_real_v26_ledger_replay_eliminates_sign_flip(self) -> None:
        ledger_p = _V26_AUDIT_ROOT / "cd1_mode_b" / "ledger.sqlite3"
        if not ledger_p.is_file():
            self.skipTest("V26 audit ledger not present")
        with Ledger(ledger_p) as led:
            view = fold(led.events())
        recs = build_attribution_records(view)
        g8a = next(r for r in recs if r["generation"] == 8 and r["label"] == "g8a")
        self.assertEqual(g8a["base_hidden_scale"], "template")
        self.assertEqual(g8a["base_groups"].get("b2.control@1"), 0.0)
        self.assertGreater(g8a["base_groups"].get("agc2019.tomato", 0.0), 0.0)
        d8 = curate_round_deltas(view, 8)
        self.assertIsNotNone(d8)
        for op in (d8 or {})["ops"]:
            self.assertNotIn("b2.control@1 -0.0132", str(op.get("condition") or ""))
            self.assertIn("attr_delta", op["evidence_refs"][0])
            self.assertIn("incumbent_delta", op["evidence_refs"][0])


class TestV27Workstream2MicroStepAndPlaybookHygiene(unittest.TestCase):
    """[P1-2a] CONFIRMED_MICRO_STEP noise shutdown, cooldown, trunk diffing, collapse priority & engineering_ops."""

    def test_micro_step_rejects_ci_crossing_zero_noise_and_accepts_statistically_supported(self) -> None:
        # GH1 Gen 5a (+0.0014) and Gen 6a (+0.0012): < 0.002 and CI crossing zero -> INCONCLUSIVE_NOISE
        for delta, ci_lo, ci_hi, t_deltas in (
            (0.0014, -0.0013, 0.0043, [0.002, 0.002, 0.002, 0.002, 0.001, 0.001, -0.001, -0.001]),
            (0.0012, -0.0045, 0.0052, [0.003, 0.002, 0.002, 0.001, 0.001, -0.001, -0.001, -0.002]),
            # GH1 Gen 4b (+0.0045, 5/8 coin-flip win_share=0.625, CI crosses zero) -> INCONCLUSIVE_NOISE
            (0.0045, -0.0020, 0.0131, [0.012, 0.010, 0.008, 0.006, 0.005, -0.002, -0.001, -0.002]),
        ):
            v, _ = _classify_verdict(
                adopted=False,
                passed_gate=False,
                status="not_adopted",
                hidden_delta=delta,
                win_share=sum(1 for d in t_deltas if d > 0) / len(t_deltas),
                task_deltas=t_deltas,
                credible_veto=False,
                horizons={},
                groups={},
                local_uq_delta=0.007,
                err_corr=0.98,
                ci_crosses_zero=(ci_lo <= 0.0 <= ci_hi),
                ci_lo=ci_lo,
                min_delta=0.005,
            )
            self.assertEqual(v, VERDICT_INCONCLUSIVE_NOISE, f"delta={delta} should not confirm micro-step")

        # Genuine statistically supported micro-step (+0.0035, CI strictly > 0, 6/8 wins) -> CONFIRMED_MICRO_STEP
        v_ok, _ = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=0.0035,
            win_share=0.75,
            task_deltas=[0.005, 0.004, 0.004, 0.004, 0.004, 0.004, 0.002, 0.001],
            credible_veto=False,
            horizons={},
            groups={},
            local_uq_delta=0.005,
            err_corr=0.95,
            ci_crosses_zero=False,
            ci_lo=0.0008,
            min_delta=0.005,
        )
        self.assertEqual(v_ok, VERDICT_CONFIRMED_MICRO_STEP)

    def test_mechanism_cooldown_after_two_consecutive_unadopted_rounds(self) -> None:
        inc_t = {"t1": 0.20, "t2": 0.20, "t3": 0.20, "t4": 0.20}
        cand_t = {"t1": 0.2035, "t2": 0.2035, "t3": 0.2035, "t4": 0.2035}
        rounds = []
        for g in (1, 2, 3):
            rounds.append({
                "generation": g,
                "finished": True,
                "incumbent": "d_seed",
                "candidates": [
                    {
                        "name": "a",
                        "digest": f"d_g{g}a",
                        "parent": "d_seed",
                        "status": "not_adopted",
                        "proposal": "---\nmechanism_tags: [val_window_tweak]\n---\n# micro\n",
                        "changes": [{"path": "template/predictor.py", "patch": f"+w = {g}\n"}],
                        "decision": _decision(inc_t, cand_t, interval=[0.001, 0.006]),
                    }
                ],
                "episodes": [],
            })
        view = {
            "run_id": "evo:cool",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_seed",
            "rounds": rounds,
        }
        d1 = curate_round_deltas(view, 1)
        d2 = curate_round_deltas(view, 2)
        d3 = curate_round_deltas(view, 3)

        def _has_support(delta_obj: dict[str, Any] | None) -> bool:
            return any(
                o["op"] == "SUPPORT" and o["id"] == "exp-val_window_tweak"
                for o in (delta_obj or {}).get("ops", ())
            )

        self.assertTrue(_has_support(d1))
        self.assertTrue(_has_support(d2))
        # Round 3 hits cooldown after 2 consecutive unadopted rounds -> ZERO SUPPORT!
        self.assertFalse(_has_support(d3))

    def test_collapse_prioritizes_mark_absorbed_over_support_and_isolates_engineering_ops(self) -> None:
        # 1) Same-round MARK_ABSORBED + SUPPORT collapses to single MARK_ABSORBED
        collapsed = _collapse_same_round_ops([
            {
                "op": "MARK_ABSORBED",
                "id": "exp-oof_stacking",
                "title": "oof_stacking",
                "category": "confirmed_mechanism",
                "mechanism_tags": ["oof_stacking"],
                "evidence_refs": [{"gen": 4, "cand": "g4a", "verdict": "CONFIRMED_WIN", "delta": 0.0057}],
            },
            {
                "op": "SUPPORT",
                "id": "exp-oof_stacking",
                "title": "oof_stacking",
                "category": "confirmed_mechanism",
                "mechanism_tags": ["oof_stacking"],
                "evidence_refs": [{"gen": 4, "cand": "g4b", "verdict": "CONFIRMED_MICRO_STEP", "delta": 0.0035}],
            },
        ])
        self.assertEqual(len(collapsed), 1)
        self.assertEqual(collapsed[0]["op"], "MARK_ABSORBED")
        self.assertEqual([r["cand"] for r in collapsed[0]["evidence_refs"]], ["g4a"])

        # 2) Pure engineering/speedup tags are recognized and exempt from REFUTE / regime_boundary blame
        for tag in ("vectorized_feature_cache", "o1_future_tail_slice", "runtime_opt_cache"):
            self.assertTrue(is_engineering_ops_tag(tag), tag)
        for model_tag in ("oof_stacking", "climatological_pull", "bounded_nonnegative_action_channel"):
            self.assertFalse(is_engineering_ops_tag(model_tag), model_tag)

        inc_t = {"greenhouse.c@1": 0.20, "greenhouse.t@1": 0.20}
        cand_t = {"greenhouse.c@1": 0.21, "greenhouse.t@1": 0.19}
        view_eng = {
            "run_id": "evo:eng",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_seed",
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": "d_seed",
                    "candidates": [
                        {
                            "name": "b",
                            "digest": "d_g1b",
                            "parent": "d_seed",
                            "status": "not_adopted",
                            "proposal": (
                                "---\nmechanism_tags: "
                                "[horizon_gated_regime_dispatch, vectorized_feature_cache, "
                                "o1_future_tail_slice]\n---\n# g1b\n"
                            ),
                            "changes": [{"path": "template/predictor.py", "patch": "+cache = {}\n"}],
                            "decision": _decision(inc_t, cand_t, horizons={6: 0.010, 24: -0.010}),
                        }
                    ],
                    "episodes": [],
                }
            ],
        }
        d1 = curate_round_deltas(view_eng, 1)
        op_ids = {op["id"] for op in (d1 or {}).get("ops", ())}
        self.assertIn("exp-horizon_gated_regime_dispatch", op_ids)
        self.assertNotIn("exp-vectorized_feature_cache", op_ids)
        self.assertNotIn("exp-o1_future_tail_slice", op_ids)
        pb = build_experience_playbook(view_eng)
        by_m = {e["mechanism_id"]: e for e in pb["entries"]}
        self.assertEqual(by_m["vectorized_feature_cache"]["category"], "engineering_ops")
        self.assertNotEqual(by_m["vectorized_feature_cache"]["status"], "contested")
        self.assertEqual(by_m["o1_future_tail_slice"]["category"], "engineering_ops")
        # verify_playbook_delta rejects any curated REFUTE / regime_boundary op on engineering tags
        recs_eng = build_attribution_records(view_eng)
        acc, rej = verify_playbook_delta(
            [
                {
                    "op": "REFINE_CONDITION",
                    "id": "exp-vectorized_feature_cache",
                    "category": "regime_boundary",
                    "condition": "blamed",
                    "mechanism_tags": ["vectorized_feature_cache"],
                    "evidence_refs": [{"gen": 1, "cand": "g1b", "delta": 0.0}],
                }
            ],
            recs_eng,
        )
        self.assertEqual(acc, [])
        self.assertEqual(len(rej), 1)
        self.assertIn("engineering_ops_exempt_from_accuracy_blame", rej[0]["reason"])

    def test_gh1_mode_b_real_v26_ledger_replay_stops_echo_chamber_and_redundant_absorbed(self) -> None:
        ledger_p = _V26_AUDIT_ROOT / "gh1_mode_b" / "ledger.sqlite3"
        if not ledger_p.is_file():
            self.skipTest("V26 audit ledger not present")
        with Ledger(ledger_p) as led:
            view = fold(led.events())
        recs = build_attribution_records(view)
        by_lbl = {r["label"]: r for r in recs}
        # g4b, g5a, g6a no longer trigger CONFIRMED_MICRO_STEP noise echo chamber
        for lbl in ("g4b", "g5a", "g6a"):
            self.assertEqual(by_lbl[lbl]["verdict"], VERDICT_INCONCLUSIVE_NOISE, by_lbl[lbl])
        # G4 no longer re-emits MARK_ABSORBED on exp-oof_stacking or simultaneous MARK_ABSORBED+SUPPORT
        d4 = curate_round_deltas(view, 4)
        ops4 = (d4 or {}).get("ops", ())
        self.assertFalse(any(o["id"] == "exp-oof_stacking" for o in ops4), ops4)
        ids4 = [o["id"] for o in ops4]
        self.assertEqual(len(ids4), len(set(ids4)), f"duplicate ops on same id in G4: {ops4}")
        # G5 emits zero SUPPORT noise and never blames vectorized_feature_cache / o1_future_tail_slice
        d5 = curate_round_deltas(view, 5)
        ops5 = (d5 or {}).get("ops", ())
        self.assertFalse(any(o["op"] == "SUPPORT" for o in ops5), ops5)
        self.assertFalse(any("vectorized_feature_cache" in o["id"] for o in ops5), ops5)
        self.assertFalse(any("o1_future_tail_slice" in o["id"] for o in ops5), ops5)


class TestV27Workstream3ModeBPretrainedBlendAndDedup(unittest.TestCase):
    """[P0-1 + P1-1] Effective pretrained unlock, TSFM probe template, blend_w shrinkage, and cross-branch dedup."""

    def test_effective_pretrained_enabled_unlocks_timesfm25_in_list_model_tools_and_brief(self) -> None:
        bench = _make_bench("v27.mb@1", "g_mb", days=45, with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts")
            # Config has model_pretrained_enabled=False, but timesfm25 is dynamically acquired!
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_pretrained_enabled=False,
                    model_acquire_enabled=True,
                    model_device="cpu",
                ),
                artifacts=arts,
            )
            # Before acquisition: effective_pretrained_enabled is False
            with patch.object(ctx, "is_model_allowed", side_effect=lambda mid, category="": category == "trainer"):
                self.assertFalse(_effective_pretrained_enabled(ctx))
                tools = _make_tools(root / "t0", benches=[bench], model_context=ctx)
                mt0 = tools.list_model_tools()
                self.assertFalse(mt0["pretrained_enabled"])
                self.assertEqual(mt0["unlocked_pretrained_models"], [])

            # After acquiring timesfm25: is_model_allowed("timesfm25", category="pretrained") == True
            def _allow_timesfm(mid: str, *, category: str = "") -> bool:
                if category == "pretrained":
                    return mid == "timesfm25"
                return True

            caps_ok = {
                "hardware": {"effective_device": "cuda", "label": "NVIDIA L4"},
                "model_runtime_ready": True,
                "models": {"timesfm25": {"status": "ready", "device": "cuda"}},
            }
            with (
                patch.object(ctx, "is_model_allowed", side_effect=_allow_timesfm),
                patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=caps_ok),
            ):
                self.assertTrue(_effective_pretrained_enabled(ctx))
                tools2 = _make_tools(root / "t1", benches=[bench], model_context=ctx)
                mt1 = tools2.list_model_tools()
                self.assertTrue(mt1["pretrained_enabled"])
                self.assertFalse(mt1["config_pretrained_enabled"])
                self.assertIn("timesfm25", mt1["unlocked_pretrained_models"])
                # Brief also reflects unlocked pretrained channel (not misleadingly disabled!)
                suite = SuiteSpec(
                    id="v27.s", title="s", train=(bench.task.id,), holdout=(),
                    gates=SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.05),
                )
                md = brief(
                    generation=2, suite=suite, tasks=[bench.task], benches={bench.task.id: bench},
                    names=("a",), repeats=1, episode_minutes=30.0, episode_tokens=100_000, model=None,
                    incumbent=tools2.incumbent, limits=Limits(), forbidden=frozenset(), minutes=30.0,
                    tokens=100_000, deadline=time.monotonic() + 1800.0, archived={},
                    model_context=ctx,
                )
                self.assertIn("预训练：开启", md)
                self.assertIn("timesfm25", md)

    def test_render_pretrained_probe_template_passes_future_slices_segment_and_preserves_zero_wells(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = Path(tmp) / "tpl_tsfm"
            EvolverTools._render_pretrained_probe_template(tpl_dir, "timesfm25", {"context_length": 128})
            src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
            self.assertIn("future=future", src)
            self.assertIn("_slice_active_segment", src)
            self.assertIn("_preserve_zero_wells_and_bounds", src)

            captured: dict[str, Any] = {}
            fake_mod = types.ModuleType("ecogym_models")

            def _fake_forecast_tsfm(model_id: str, history: Any, spec: Any, *, future: Any = None, **kw: Any) -> dict:
                captured["model_id"] = model_id
                captured["history"] = history
                captured["future"] = future
                captured["kw"] = kw
                # Emit non-zero prediction on zero well AND out-of-bounds negative value on active well!
                return {"well_active": [-2.5, 4.0], "well_zero": [0.35, 0.42]}

            fake_mod.forecast_tsfm = _fake_forecast_tsfm  # type: ignore[attr-defined]
            ns: dict[str, Any] = {"__file__": str(tpl_dir / "predictor.py")}
            with patch.dict(sys.modules, {"ecogym_models": fake_mod}):
                exec(compile(src, str(tpl_dir / "predictor.py"), "exec"), ns)
            spec = {
                "columns": [
                    {"name": "well_active", "role": "target"},
                    {"name": "well_zero", "role": "target"},
                    {"name": "u_ctrl", "role": "action"},
                ],
                "targets": ["well_active", "well_zero"],
                "known_future_columns": ["u_ctrl"],
                "horizons": [1, 6],
                "bounds": {"well_active": [0.0, 10.0], "well_zero": [0.0, 10.0]},
            }
            # Segment 0 had nonzero well_zero=5.0; active Segment 1 has all-zero uninoculated well_zero=0.0!
            history = {
                "columns": ["well_active", "well_zero", "u_ctrl"],
                "values": np.array(
                    [
                        [1.0, 5.0, 0.1],
                        [2.0, 6.0, 0.2],
                        [3.0, 0.0, 0.3],
                        [3.5, 0.0, 0.4],
                    ],
                    dtype=np.float64,
                ),
                "segment_id": np.array([0, 0, 1, 1], dtype=np.int64),
            }
            future = {"u_ctrl": [0.5, 0.6]}
            pred = ns["Predictor"](spec).forecast(history, future=future)
            # 1) future=future passed through cleanly
            self.assertEqual(captured["future"], future)
            self.assertTrue(captured["kw"].get("use_known_future"))
            # 2) history sliced cleanly to active segment_id == 1 (2 rows, not 4!)
            self.assertEqual(captured["history"]["values"].shape, (2, 3))
            # 3) All-zero uninoculated well forced strictly to 0.0 (zero violations!) and active well clipped >= 0
            self.assertEqual(pred["well_zero"], [0.0, 0.0])
            self.assertEqual(pred["well_active"], [0.0, 4.0])

    def test_causal_blend_shrinkage_starvation_guard_weight_curve_and_sign_inversion_stepdown(self) -> None:
        bench = _make_bench("v27.gh@1", "g_gh", days=60, with_probes=False, seed_val=11)
        pre_pair = calibration_pre_stage(bench)
        assert pre_pair is not None
        _, pre_stage = pre_pair
        uq_stage = bench.stage(LOCAL_STAGE)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[bench])
            inc_dig = tools._incumbent_template_digest()
            assert inc_dig is not None
            cand_dig = "cand_tabm_cb_true"

            # Reconstruct GH1 G5 cb=T starvation trap:
            # - On truncated calibration_pre: incumbent collapses (-0.12), pooled TabM stays near 0.0 ->
            #   unpenalized argmax on pre would choose w=0.50!
            # - On full calibration_uq: incumbent is strong (+0.20), TabM is complementary on h=6
            #   so small w=0.15-0.20 helps h=6 while w=0.50 hurts overall uq!
            inc_pre_ev = _eval_from_target_skills(pre_stage, {1: -0.12, 6: -0.12})
            cand_pre_ev = _eval_from_target_skills(pre_stage, {1: 0.00, 6: 0.00})

            # Construct orthogonal-ish uq predictions where small w wins on h=6 and w=0.50 degrades overall uq
            obs_u = np.asarray(uq_stage.observed, dtype=np.float64)
            base_u = np.asarray(uq_stage.baseline, dtype=np.float64)
            err_u = obs_u - base_u
            rng = np.random.default_rng(42)
            inc_pred = np.empty_like(obs_u)
            cand_pred = np.empty_like(obs_u)
            for ci, cell in enumerate(uq_stage.cells):
                e = err_u[ci]
                noise = rng.normal(0.0, np.std(e) * 0.55, size=e.shape)
                if int(cell.horizon) == 1:
                    # Incumbent is strong on h=1; cand is weaker + noisy -> w=0.50 hurts h=1 badly
                    inc_pred[ci] = obs_u[ci] - 0.80 * e
                    cand_pred[ci] = obs_u[ci] - 1.10 * e + noise
                else:
                    # On h=6: cand has opposite bias to incumbent so small w=0.15-0.20 improves h=6!
                    inc_pred[ci] = obs_u[ci] - 0.85 * e + 0.25 * noise
                    cand_pred[ci] = obs_u[ci] - 0.85 * e - 1.20 * noise
            zeros_c = np.zeros(len(uq_stage.cells), dtype=np.int64)
            inc_uq_ev = Evaluation(Genome("inc", {}), uq_stage, inc_pred, zeros_c)
            cand_uq_ev = Evaluation(Genome("cnd", {}), uq_stage, cand_pred, zeros_c)

            def _fake_cached_evals(stage_name: str, dig: str | None, _benches: Any, **_kw: Any) -> dict[str, Any]:
                if stage_name == PRE_LOCAL_STAGE:
                    return {bench.task.id: inc_pre_ev if dig == inc_dig else cand_pre_ev}
                return {bench.task.id: inc_uq_ev if dig == inc_dig else cand_uq_ev}

            with patch.object(tools, "_get_cached_evals", side_effect=_fake_cached_evals):
                out = tools._compute_causal_blend(
                    cand_dig,
                    active_benches=[bench],
                    pre_benches=[bench],
                )

            # 1) Starvation guard triggers and caps blend_w <= 0.20 instead of catastrophic 0.50!
            self.assertTrue(out.get("blend_pre_starvation_guarded"), out)
            self.assertGreater(out.get("inc_pre_starvation_gap", 0.0), 0.15)
            self.assertLessEqual(out["blend_w"], BLEND_STARVED_PRE_MAX_W + 1e-9, out)
            # 2) Full weight curve & per-horizon breakdown are ALWAYS surfaced!
            self.assertIn("blend_weight_curve", out)
            self.assertEqual(len(out["blend_weight_curve"]), 6)
            self.assertIn("blend_uq_horizons", out)
            self.assertIn("6", out["blend_uq_horizons"])
            self.assertGreater(out["blend_uq_horizons"]["6"], 0.0, out["blend_uq_horizons"])
            # Confirm w=0.50 on curve is strictly worse than capped w
            row_050 = next(r for r in out["blend_weight_curve"] if abs(r["w"] - 0.50) < 1e-6)
            self.assertGreater(out["blend_uq_gain"], row_050["uq_gain"])

    def test_evaluate_probe_template_steps_down_on_pre_uq_sign_inversion_even_when_probes_pass(self) -> None:
        bench = _make_bench("v27.si@1", "g_si", days=80, with_probes=True, seed_val=19)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(
                root,
                benches=[bench],
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02),
            )
            art_dir = root / "art_tpl"
            copy_tree(tools.incumbent.root / "template", art_dir)
            ok_rep = {
                bench.task.id: {
                    "status": "ok",
                    "score": 0.20,
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "probes": {"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed"},
                }
            }
            full_curve = [
                {"w": 0.05, "pre_gain": 0.02, "uq_gain": 0.005},
                {"w": 0.10, "pre_gain": 0.04, "uq_gain": 0.011},
                {"w": 0.15, "pre_gain": 0.06, "uq_gain": 0.015},
                {"w": 0.20, "pre_gain": 0.07, "uq_gain": 0.012},
                {"w": 0.35, "pre_gain": 0.08, "uq_gain": -0.004},
                {"w": 0.50, "pre_gain": 0.09, "uq_gain": -0.014},
            ]

            def _fake_blend(_dig: str, *, fixed_weight: float | None = None, **_kw: Any) -> dict[str, Any]:
                w_use = 0.50 if fixed_weight is None else float(fixed_weight)
                row = next(r for r in full_curve if abs(r["w"] - w_use) < 1e-6)
                return {
                    "blend_w": w_use,
                    "blend_pre_gain": row["pre_gain"],
                    "blend_uq_gain": row["uq_gain"],
                    "blend_uq_score": round(0.20 + row["uq_gain"], 4),
                    "blend_wf_gain": row["uq_gain"],
                    "blend_weight_curve": full_curve,
                    "blend_uq_horizons": {"1": round(row["uq_gain"] - 0.005, 4), "6": round(row["uq_gain"] + 0.010, 4)},
                }

            with (
                patch.object(tools, "incumbent_smoke", return_value=ok_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value=ok_rep),
                patch.object(tools, "_judge_template", return_value=ok_rep),
                patch.object(tools, "_judge_template_pre", return_value=ok_rep),
                patch.object(tools, "_compute_causal_blend", side_effect=_fake_blend),
                patch(
                    "ecogym.evolution.evolver.run_program_counterfactual_probes",
                    return_value={"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed"},
                ),
            ):
                res = tools._evaluate_probe_template(
                    art_dir,
                    label="artifact:tabm_cb_true",
                    scope="full",
                    run_probes=True,
                    evaluate_blend_gates=True,
                )

            # Even though w=0.50 passed probes (1.0 >= bar), sign inversion (+0.09 pre / -0.014 uq) triggered
            # safe step-down on V31 BLEND_WEIGHT_GRID (0.10, 0.20, 0.35, 0.50, 0.65, 0.80) to w=0.20 (+0.012 uq_gain)!
            self.assertEqual(res.get("unconstrained_blend_w"), 0.50, res)
            self.assertEqual(res.get("blend_stepdown_reason"), "pre_uq_sign_inversion", res)
            self.assertAlmostEqual(float(res.get("blend_w", 0.0)), 0.20, places=4)
            self.assertAlmostEqual(float(res.get("blend_uq_gain", 0.0)), 0.012, places=4)
            self.assertTrue(res.get("blend_probe_safe"), res)

    def test_train_standalone_model_cross_branch_dedup_catches_omitted_defaults_and_concurrent_calls(self) -> None:
        # 1) Canonical config equivalence catches omitted defaults & n_epochs/epochs alias
        c1 = _canonical_standalone_train_config(
            "tabm", {"n_epochs": 120, "seed": 0, "control_blind": True}, seed=0, control_blind=True
        )
        c2 = _canonical_standalone_train_config(
            "tabm", {"control_blind": True}, seed=0, control_blind=True
        )
        self.assertEqual(c1, c2)
        c3 = _canonical_standalone_train_config(
            "tabm", {"epochs": 60, "action_policy": None}, seed=0, control_blind=True
        )
        c4 = _canonical_standalone_train_config(
            "tabm", {"n_epochs": 60}, seed=0, control_blind=True
        )
        self.assertEqual(c3, c4)

        # 2) Live cross-branch dedup on two concurrent EvolverTools sharing the same ArtifactStore!
        bench = _make_bench("v27.dedup@1", "g_dd", days=60, with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "shared_arts")
            train_calls = 0
            train_lock = threading.Lock()

            class _FakeBroker:
                def train_standalone(self, **kwargs: Any) -> dict[str, Any]:
                    nonlocal train_calls
                    time.sleep(0.15)  # hold briefly so thread 2 hits in-flight dedup lock!
                    with train_lock:
                        train_calls += 1
                    buf = io.BytesIO()
                    np.savez(buf, w=np.ones((2,), dtype=np.float32))
                    manifest = arts.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights=buf.getvalue(),
                        weights_filename="weights.npz",
                        config=kwargs["config"],
                        train_tasks=list(kwargs["train_tasks"]),
                        max_stage=kwargs["max_stage"],
                        feature_schema=kwargs["feature_schema"],
                        code_digest="a" * 64,
                        metrics={"val_loss": 0.31126},
                        device_used="cuda",
                    )
                    return {"artifact_digest": manifest["digest"], "manifest": manifest, "device_used": "cuda"}

            fake_broker = _FakeBroker()
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_training_enabled=True,
                model_pretrained_enabled=False,
                model_max_trains_per_gen=2,
                model_device="cuda",
            )
            ctx_a = ModelToolsContext(config=cfg, artifacts=arts, broker=fake_broker, train_budget_remaining=2)
            ctx_b = ModelToolsContext(config=cfg, artifacts=arts, broker=fake_broker, train_budget_remaining=2)
            tools_a = _make_tools(root / "br_a", benches=[bench], model_context=ctx_a)
            tools_b = _make_tools(root / "br_b", benches=[bench], model_context=ctx_b)

            with _STANDALONE_TRAIN_DEDUP_LOCK:
                _STANDALONE_TRAIN_CACHE.clear()

            results: dict[str, Any] = {}
            errors: list[BaseException] = []

            def _run_branch(tag: str, t_obj: EvolverTools, art_name: str, cfg_arg: dict[str, Any]) -> None:
                try:
                    fake_prep = (
                        {"X_train": np.zeros((4, 2)), "y_train": np.zeros((4, 1))},
                        False,
                        {"control_blind": True},
                    )
                    fake_eval = {"status": "ok", "mean": 0.25, "gain": 0.05}
                    with (
                        patch.object(t_obj, "_prepare_standalone_train_data", return_value=fake_prep),
                        patch.object(t_obj, "_evaluate_probe_template", return_value=fake_eval),
                    ):
                        results[tag] = t_obj.train_standalone_model(
                            name=art_name,
                            kind="tabular_regressor",
                            trainer_or_script="tabm",
                            config=cfg_arg,
                            control_blind=True,
                        )
                except BaseException as exc:
                    errors.append(exc)

            # Branch A explicitly passes n_epochs=120, seed=0; Branch B omits them AND uses a different artifact name!
            th_a = threading.Thread(
                target=_run_branch,
                args=("a", tools_a, "resid_tabm_cb1", {"n_epochs": 120, "seed": 0}),
            )
            th_b = threading.Thread(target=_run_branch, args=("b", tools_b, "tabm_env_residual_v2", {}))
            th_a.start()
            th_b.start()
            th_a.join(timeout=10.0)
            th_b.join(timeout=10.0)

            self.assertEqual(errors, [], f"unexpected thread errors: {errors}")
            # Broker trained EXACTLY ONCE instead of twice!
            self.assertEqual(train_calls, 1)
            self.assertEqual(results["a"]["artifact_digest"], results["b"]["artifact_digest"])
            self.assertTrue(results["a"].get("dedup_hit") or results["b"].get("dedup_hit"))
            # Dedup-hit branch got its train budget refunded (still has 2 left!)
            budgets = sorted([ctx_a.train_budget_remaining, ctx_b.train_budget_remaining])
            self.assertEqual(budgets, [1, 2])


class TestV27Workstream4ProbeScopeFastScreenShrinkageSalvageComplexity(unittest.TestCase):
    """[P0-3 + P1-2b + P2-6a] Measurement-scoped probe ref, fast-screen representativeness,
    shrinkage guard, timeout salvage, and universal template/**/*.py complexity caps."""

    def test_observed_incumbent_probe_rate_scopes_to_active_measurement_and_preserves_local_tolerance(self) -> None:
        # V25 rounds (meas_v25) had 0.80 probes; V26 rounds (meas_v26) have 0.92 probes!
        def _inc_ep(ep_id: str, tid: str, pr: float) -> dict[str, Any]:
            return {
                "role": "incumbent",
                "harness": "d_seed",
                "episode": ep_id,
                "task": tid,
                "probes": {"probe_pass_rate": pr},
            }

        view = {
            "rounds": [
                {
                    "generation": 0,
                    "finished": True,
                    "plan": {"measurement": "meas_v25"},
                    "episodes": [_inc_ep("ep0", "t1", 0.80), _inc_ep("ep1", "t2", 0.80)],
                },
                {
                    "generation": 6,
                    "finished": True,
                    "plan": {"measurement": "meas_v26"},
                    "episodes": [_inc_ep("ep6", "t1", 0.94), _inc_ep("ep7", "t2", 0.90)],
                },
            ]
        }
        # Auto-infers newest active measurement (meas_v26) -> 0.92, ignoring V25 0.80!
        self.assertAlmostEqual(_observed_incumbent_episode_probe_rate(view, "d_seed") or 0.0, 0.92, places=4)
        # Explicit old measurement returns 0.80 cleanly
        self.assertAlmostEqual(
            _observed_incumbent_episode_probe_rate(view, "d_seed", measurement="meas_v25") or 0.0,
            0.80,
            places=4,
        )

        # V31 Pillar 1: local screen subtracts SCREEN_PROBE_JITTER_TOL (0.10) below outer target for non-naive
        # incumbents (never flattened to 0.90!) and does NOT inflate via episode probe rate when ref_probes is None.
        from ecogym.evaluation.gates import GatePolicy
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        policy = GatePolicy.from_suite_gates(gates)
        target_local = policy.effective_probe_target(
            incumbent_pass_rate=0.922,
            incumbent_is_naive_template=False,
            mode="screen",
            screen_jitter_tol=0.10,
        )
        self.assertIsNotNone(target_local)
        assert target_local is not None
        self.assertAlmostEqual(target_local, 0.80, places=4)
        self.assertLess(target_local, 0.90)

        # Real cd1_mode_a V26 ledger replay
        ledger_a = _V26_AUDIT_ROOT / "cd1_mode_a" / "ledger.sqlite3"
        if ledger_a.is_file():
            with Ledger(ledger_a) as led:
                va = fold(led.events())
            seed_dig = str(va["seed"]["digest"])
            rate_v26 = _observed_incumbent_episode_probe_rate(va, seed_dig)
            self.assertIsNotNone(rate_v26)
            assert rate_v26 is not None
            self.assertGreater(rate_v26, 0.90)  # V26 active measurement (~0.9201), NOT V25-mixed 0.8597!

    def test_fast_benches_selects_probe_hardest_representative_task(self) -> None:
        # 8-task 4-group suite mirroring cross_domain@1 where base task agc2019@1 has 0.60 probes
        # while OOD slice agc2019@1:Digilog has 1.00 probes!
        benches = [
            _make_bench("greenhouse.cuc@1", "g_cuc", days=40, with_probes=True, seed_val=1),
            _make_bench("greenhouse.cuc@1:DeepGreens", "g_cuc", days=40, with_probes=True, seed_val=2),
            _make_bench("greenhouse.tom@1", "g_tom", days=40, with_probes=True, seed_val=3),
            _make_bench("greenhouse.tom@1:Digilog", "g_tom", days=40, with_probes=True, seed_val=4),
            _make_bench("microcosm.b1@1", "g_b1", days=40, with_probes=True, seed_val=5),
            _make_bench("microcosm.b1@1:OOD", "g_b1", days=40, with_probes=True, seed_val=6),
            _make_bench("microcosm.b2@1", "g_b2", days=40, with_probes=True, seed_val=7),
            _make_bench("microcosm.b2@1:OOD", "g_b2", days=40, with_probes=True, seed_val=8),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(
                Path(tmp),
                benches=benches,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
            )
            tools._incumbent_smoke = {
                b.task.id: {"status": "ok", "score": 0.25, "probes": {"probe_pass_rate": 1.0}}
                for b in benches
            }
            # Make base tomato task probe-hardest (0.60 vs Digilog 1.00)!
            tools._incumbent_smoke["greenhouse.tom@1"]["probes"] = {"probe_pass_rate": 0.60}
            fast = tools._fast_benches()
            fast_ids = [b.task.id for b in fast]
            self.assertEqual(len(fast_ids), 4)  # Still 1 representative per group (1 parallel wave)
            self.assertIn("greenhouse.tom@1", fast_ids)  # Probe-hardest tomato selected over easy Digilog!
            self.assertNotIn("greenhouse.tom@1:Digilog", fast_ids)

    def test_local_to_holdout_shrinkage_guard(self) -> None:
        # Trailing 3 rounds with 70-85% shrinkage triggers alert
        recs_bad = [
            {"generation": 5, "label": "g5a", "local_uq_delta": 0.0070, "hidden_delta": 0.0014},
            {"generation": 6, "label": "g6a", "local_uq_delta": 0.0073, "hidden_delta": 0.0012},
            {"generation": 6, "label": "g6b", "local_uq_delta": 0.0084, "hidden_delta": 0.0026},
        ]
        info_bad = _compute_local_to_holdout_shrinkage(recs_bad)
        self.assertIsNotNone(info_bad)
        assert info_bad is not None
        self.assertTrue(info_bad["alert"])
        self.assertGreater(info_bad["shrinkage_ratio"], 0.70)

        # Healthy retention (80% retained -> 20% shrinkage) does NOT alert
        recs_ok = [
            {"generation": 1, "label": "g1a", "local_uq_delta": 0.010, "hidden_delta": 0.008},
            {"generation": 2, "label": "g2a", "local_uq_delta": 0.010, "hidden_delta": 0.0085},
        ]
        info_ok = _compute_local_to_holdout_shrinkage(recs_ok)
        self.assertIsNotNone(info_ok)
        assert info_ok is not None
        self.assertFalse(info_ok["alert"])

    def test_timeout_salvage_persists_best_screened_variant_when_candidates_empty(self) -> None:
        bench = _make_bench("v27.salv@1", "g_salv", days=50, with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[bench], run_id="evo:salv_test")
            # Create two variants under work/variants/: v_weak (0.18) and v_strong (0.31)
            for vname, tag in (("v_weak", "WEAK = 1\n"), ("v_strong", "STRONG = 2\n")):
                vdir = tools.work / "variants" / vname
                copy_tree(tools.incumbent.root / "template", vdir)
                (vdir / "predictor.py").write_text(
                    (vdir / "predictor.py").read_text(encoding="utf-8") + "\n" + tag,
                    encoding="utf-8",
                )

            def _mk_rep(sc: float) -> dict[str, Any]:
                return {
                    bench.task.id: {
                        "status": "ok",
                        "score": sc,
                        "coverage": 1.0,
                        "fit_seconds": 0.1,
                        "seconds": 0.2,
                        "errors": [],
                        "stderr": "",
                        "cells": [{"cell": "y@1", "skill": sc}],
                    }
                }

            inc_rep = _mk_rep(0.10)

            def _fake_judge(tpl_dir: Path, *_a: Any, **_kw: Any) -> dict[str, Any]:
                txt = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                return _mk_rep(0.31 if "STRONG = 2" in txt else 0.18)

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", side_effect=_fake_judge),
                patch.object(tools, "_attach_pre_screen", return_value=None),
            ):
                tools.screen_templates(["v_weak", "v_strong"], scope="full")

            # Simulate session timeout BEFORE copying variant to candidates/ (collect finds 0 ok candidates!)
            self.assertIsNone(tools.best_draft())
            salvaged = tools.salvage_best_draft(session_status="timeout")
            self.assertIsNotNone(salvaged)
            assert salvaged is not None
            self.assertTrue(salvaged["timeout_salvaged"])
            self.assertEqual(salvaged["salvage_reason"], "session_timeout_no_candidates")
            self.assertEqual(salvaged["candidate_name"], "v_strong")
            self.assertAlmostEqual(salvaged["local_score"], 0.31, places=4)
            self.assertTrue(salvaged["quarantined"])
            self.assertFalse(salvaged["adoptable"])
            # Persisted outside root (in run-scoped drafts_dir) so shutil.rmtree(root) cannot destroy it!
            saved_pred = Path(salvaged["template_dir"]) / "predictor.py"
            self.assertTrue(saved_pred.is_file())
            self.assertIn("STRONG = 2", saved_pred.read_text(encoding="utf-8"))
            self.assertEqual(tools.best_draft()["draft_id"], salvaged["draft_id"])

    def test_universal_template_complexity_cap_blocks_worldmodel_bypass_and_small_helper_loophole(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) V31 Pillar 2: 1,201L ecotk/worldmodel.py -> non-blocking warning (> 1200L/file), NOT hard block!
            t_cd1 = root / "t_cd1"
            (t_cd1 / "ecotk").mkdir(parents=True)
            (t_cd1 / "predictor.py").write_text("\n".join(f"a_{i} = {i}" for i in range(119)), encoding="utf-8")
            (t_cd1 / "ecotk" / "worldmodel.py").write_text(
                "\n".join(f"w_{i} = {i}" for i in range(1201)), encoding="utf-8"
            )
            blk_cd1, warn_cd1 = _template_monolith_check(t_cd1)
            self.assertIsNone(blk_cd1)
            self.assertIsNotNone(warn_cd1)
            assert warn_cd1 is not None
            self.assertIn("ecotk/worldmodel.py", warn_cd1)
            self.assertIn("1201", warn_cd1)

            # 2) gh1_b loophole: 651L predictor.py + tiny 44L ecotk/ridge.py -> HARD BLOCK (smooth cap ~558L <= 600L)!
            # V31 Pillar 2: 651L predictor.py & 610L+500L modular templates are NOT hard-blocked;
            # single anti-DoS hard ceiling is TEMPLATE_TOTAL_HARD_MAX_LINES (3500L), and _BUILTIN_ECOTK_FILES
            # loophole is closed (ONLY byte-identical stock seed ecotk/*.py is exempt).
            t_gh1 = root / "t_gh1"
            (t_gh1 / "ecotk").mkdir(parents=True)
            (t_gh1 / "predictor.py").write_text("\n".join(f"p_{i} = {i}" for i in range(651)), encoding="utf-8")
            (t_gh1 / "ecotk" / "ridge.py").write_text("\n".join(f"r_{i} = {i}" for i in range(44)), encoding="utf-8")
            self.assertEqual(_template_monolith_check(t_gh1), (None, None))

            # 3) Total non-stock lines > TEMPLATE_TOTAL_HARD_MAX_LINES (3500L) -> HARD BLOCK!
            t_ceil = root / "t_ceil"
            (t_ceil / "ecotk").mkdir(parents=True)
            (t_ceil / "predictor.py").write_text(
                "\n".join(f"p_{i} = {i}" for i in range(3100)), encoding="utf-8"
            )
            (t_ceil / "ecotk" / "mod_a.py").write_text("\n".join(f"m_{i} = {i}" for i in range(500)), encoding="utf-8")
            blk_ceil, _ = _template_monolith_check(t_ceil)
            self.assertIsNotNone(blk_ceil)

            # 4) Clean modular template + byte-identical stock ecotk/backtest.py -> PASS (stock exempt);
            #    edited huge ecotk/backtest.py (> 3500L) -> HARD BLOCK (loophole closed)!
            t_clean = root / "t_clean"
            (t_clean / "ecotk").mkdir(parents=True)
            (t_clean / "predictor.py").write_text("\n".join(f"p_{i} = {i}" for i in range(467)), encoding="utf-8")
            (t_clean / "ecotk" / "gbm.py").write_text("\n".join(f"g_{i} = {i}" for i in range(200)), encoding="utf-8")
            (t_clean / "ecotk" / "ridge.py").write_text("\n".join(f"r_{i} = {i}" for i in range(174)), encoding="utf-8")
            stock_bt = Path("src/ecogym/harness/seed/template/ecotk/backtest.py").read_bytes()
            (t_clean / "ecotk" / "backtest.py").write_bytes(stock_bt)
            self.assertEqual(_template_monolith_check(t_clean), (None, None))

            # 5) Helper module > TEMPLATE_MODULE_WARN_LINES (1200L) -> non-blocking warning
            t_hwarn = root / "t_hwarn"
            (t_hwarn / "ecotk").mkdir(parents=True)
            (t_hwarn / "predictor.py").write_text("\n".join(f"p_{i} = {i}" for i in range(200)), encoding="utf-8")
            (t_hwarn / "ecotk" / "worldmodel.py").write_text(
                "\n".join(f"w_{i} = {i}" for i in range(TEMPLATE_MODULE_WARN_LINES + 50)), encoding="utf-8"
            )
            blk_hw, warn_hw = _template_monolith_check(t_hwarn)
            self.assertIsNone(blk_hw)
            self.assertIsNotNone(warn_hw)
            assert warn_hw is not None
            self.assertIn("ecotk/worldmodel.py", warn_hw)


if __name__ == "__main__":
    unittest.main()
