"""V42 Playbook Unblinding, Charter/Monolith/Clone Hygiene, Short-Panel Steering, and Pareto Probe Repair tests.

Covers all 5 V42 playbook/search root causes without regressing INV-1..INV-10 or V40/V41:
1. [P0] Playbook unblinding & unadopted poison-pill refutation (`experience.py`, `playbook.py`),
   including live SQLite verification on V40 MC2 Mode B (`evo:149d0663af20`).
2. [P0] V41-GAP-1 Mode B `candidates=2` charter starvation fix (`beam.py`).
3. [P1] V41-GAP-3 `>1000L` monolith gate stock `ecotk/` escape hatch closure, stock `ecotk/` diff noise
   exclusion (`removed=2421`), and same-family near-duplicate sibling clone rejection (`evolver.py`, `experience.py`).
4. [P1] Short-panel Mode B sequence saturation steering toward tabular trainers (`evolver.py`),
   keeping Mode B `brief()` <= 10,000 chars and INV-2 core purity intact.
5. [P1] Statistically rigorous `pareto_probe_repair` adoption path (`suite.py`), verifying V39 GH1 G9
   (`+0.000322`, 100%/100%) adopts while INV-8 null FWER <= 0.05, score-inferior rejection, scale
   invariance, Bonferroni monotonicity, and V37 `+0.0008` non-repair rejection remain 100% intact.
"""

from __future__ import annotations

import importlib
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import Limits
from ecogym.episodes.models import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.evaluation.gates import (
    ADOPTION_REASON_RANKS,
    _effective_adoption_rank,
    adoption_reason_rank,
    select_winning_adoption,
)
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import (
    TaskPair,
    adjusted_confidence,
    compare_suite,
    evaluate_pareto_probe_repair,
)
from ecogym.evolution.beam import assign_beam_branch_charters
from ecogym.evolution.evolver import (
    NEAR_DUPLICATE_SIBLING_ERR_CORR,
    NEAR_DUPLICATE_SIBLING_OVERLAP,
    NEAR_DUPLICATE_SIBLING_SCORE_GAP,
    SHORT_PANEL_MAX_P90_SEGMENT_LEN,
    EvolverTools,
    ToolError,
    _detect_short_panel_sequence_steering,
    _monolith_maintainability_problem,
    _variant_diff_meta,
    brief,
)
from ecogym.evolution.experience import (
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    build_attribution_records,
    summarize_screen_batch,
)
from ecogym.evolution.playbook import (
    apply_playbook_deltas,
    build_experience_playbook,
    curate_round_deltas,
)
from ecogym.harness import fork, resolve
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

_LIVE_V40_MC2_MODE_B_DB = Path(
    "/Users/jiezhou/.gemini/antigravity/brain/1691a3dd-218c-482b-bc1f-4e011d417001"
    "/scratch/v40_audit_20261231/runs/jiezhou_v40_868a1f9_mc2_mode_b_gpu_c8/ledger.sqlite3"
)


def _decision_from_tasks(
    inc: dict[str, float],
    cand: dict[str, float],
    *,
    adopted: bool = False,
    reason: str = "below_practical_delta",
    interval: list[float] | None = None,
) -> dict[str, object]:
    tasks = [
        {"task": tid, "incumbent": inc[tid], "candidate": cand[tid], "delta": cand[tid] - inc[tid]}
        for tid in sorted(inc)
    ]
    mean_d = sum(float(t["delta"]) for t in tasks) / max(1, len(tasks))
    iv = interval if interval is not None else [mean_d - 0.008, mean_d + 0.008]
    return {"adopted": adopted, "reason": reason, "delta": mean_d, "interval": iv, "tasks": tasks}


def _fast_eps(arm_scores: dict[str, tuple[str, str | None, dict[str, float]]]) -> list[dict[str, object]]:
    eps: list[dict[str, object]] = []
    for _arm, (dig, cand_name, tmap) in arm_scores.items():
        for tid, sc in sorted(tmap.items()):
            eps.append({
                "task": tid,
                "harness": dig,
                "candidate": cand_name,
                "role": "incumbent" if cand_name is None else "candidate",
                "status": "finished",
                "score_status": "ok",
                "score": sc,
                "fast_track": True,
            })
    return eps


def _make_min_predictor(extra_lines: int = 0, bias: float = 0.0) -> str:
    body = [
        "import numpy as np",
        "",
        "class Predictor:",
        "    def fit(self, frame, spec):",
        f"        self.bias = {bias!r}",
        "        return self",
        "",
        "    def forecast(self, history, spec, future=None):",
        "        targets = list(spec.get('targets') or ())",
        "        horizons = list(spec.get('horizons') or (1,))",
        "        return {t: [self.bias for _ in horizons] for t in targets}",
    ]
    for idx in range(extra_lines):
        body.append(f"_PAD_{idx} = {idx}")
    return "\n".join(body) + "\n"


def _dummy_runtime(root: Path) -> SimpleNamespace:
    py = root / "fake_python"
    if not py.exists():
        py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return SimpleNamespace(python=py, platform="darwin", sandbox="none")


def _make_stage_eval(
    stage,
    target_skill: float,
    *,
    block_sd: float = 0.0,
    seed: int = 0,
    name: str = "ev",
) -> Evaluation:
    """Create a synthetic Evaluation on ``stage`` whose exact objective is ``target_skill``."""

    rng = np.random.default_rng(seed)
    obs = stage.observed
    base = stage.baseline
    err_base = base - obs
    uniq = np.unique(stage.blocks)
    mult = np.ones(stage.size, dtype=float)
    raw_target = max(0.05, 1.0 - float(target_skill))
    if block_sd > 0.0 and uniq.size >= 2:
        jit = rng.normal(0.0, block_sd, size=uniq.size)
        jit -= float(np.mean(jit))
        for b_id, dj in zip(uniq, jit, strict=True):
            mult[stage.blocks == b_id] = max(0.05, raw_target + float(dj))
    else:
        mult[:] = raw_target
    pred = obs + err_base * mult[None, :]
    ev = Evaluation(Genome(name, {}), stage, pred, np.zeros(len(stage.cells), dtype=int))
    cur = ev.score()
    if np.isfinite(cur) and abs(cur - target_skill) > 1e-6:
        scale = raw_target / max(1e-6, 1.0 - cur)
        ev = Evaluation(Genome(name, {}), stage, obs + (pred - obs) * scale, np.zeros(len(stage.cells), dtype=int))
    return ev


# ---------------------------------------------------------------------------
# 1. [P0] Playbook Unblinding & Unadopted Poison-Pill Refutation
# ---------------------------------------------------------------------------


class TestV42PlaybookUnblindingAndPoisonPill(unittest.TestCase):
    def _build_poison_pill_view(self) -> dict[str, object]:
        inc = {"b1": 0.250, "B1_OOD": 0.290, "b2": 0.350, "B2_OOD": 0.365}
        # g1b: unadopted, loses to incumbent on G2 template scale (-0.0030)
        g1b_g1 = {"b1": 0.2475, "B1_OOD": 0.3000, "b2": 0.3482, "B2_OOD": 0.3651}
        g1b_tpl = {"b1": 0.2440, "B1_OOD": 0.2940, "b2": 0.3460, "B2_OOD": 0.3591}
        # g2a: auto-inferred g1b base via line overlap; beats g1b_tpl by +0.0002 while losing -0.0028 vs incumbent!
        g2a_tpl = {"b1": 0.2364, "B1_OOD": 0.2966, "b2": 0.3496, "B2_OOD": 0.3612}
        # g2b: explicit base g1b; tags subset of g1b; loses -0.0043 vs incumbent
        g2b_tpl = {"b1": 0.2372, "B1_OOD": 0.2956, "b2": 0.3469, "B2_OOD": 0.3580}
        # g3b: 6-tag bundle carrying recurring cross_target_coupling + innocent online_bias_adaptation; loses -0.0077
        g3b_tpl = {"b1": 0.2325, "B1_OOD": 0.2860, "b2": 0.3572, "B2_OOD": 0.3485}

        shared_poison_lines = "\n".join(f"+oth_comp_feat_{i} = x[:, {i}] * 0.5" for i in range(20)) + "\n"
        return {
            "run_id": "evo:v42_poison_pill_test",
            "seed": {"digest": "d_inc", "name": "inc"},
            "incumbent": "d_inc",
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": "d_inc",
                    "episodes": _fast_eps({"inc": ("d_inc", None, inc), "b": ("d_g1b", "b", g1b_tpl)}),
                    "candidates": [{
                        "name": "b",
                        "digest": "d_g1b",
                        "parent": "d_inc",
                        "status": "not_adopted",
                        "summary": "competitor density + total recon",
                        "proposal": (
                            "---\nbase: incumbent\n"
                            "mechanism_tags: [cross_target_coupling, pooled_horizon_residual, structural_invariance]\n"
                            "---\n# g1b\n"
                        ),
                        "changes": [{"path": "template/predictor.py", "patch": shared_poison_lines}],
                        "smoke": {"score": 0.332, "incumbent_score": 0.319, "status": "ok"},
                        "decision": _decision_from_tasks(inc, g1b_g1),
                    }],
                },
                {
                    "generation": 2,
                    "finished": True,
                    "incumbent": "d_inc",
                    "episodes": _fast_eps({
                        "inc": ("d_inc", None, inc),
                        "a": ("d_g2a", "a", g2a_tpl),
                        "b": ("d_g2b", "b", g2b_tpl),
                    }),
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g2a",
                            "parent": "d_inc",
                            "status": "not_adopted",
                            "summary": "carried poison pill + timing",
                            "proposal": (
                                "---\nbase: incumbent\n"
                                "mechanism_tags: [cross_target_coupling, dilution_timing_path, "
                                "pooled_horizon_residual]\n"
                                "---\n# g2a\n"
                            ),
                            "changes": [{
                                "path": "template/predictor.py",
                                "patch": shared_poison_lines + "+timing_step = 1\n",
                            }],
                            "smoke": {"score": 0.333, "incumbent_score": 0.319, "status": "ok"},
                            "decision": _decision_from_tasks(inc, g2a_tpl),
                        },
                        {
                            "name": "b",
                            "digest": "d_g2b",
                            "parent": "d_inc",
                            "base": {"label": "g1b", "digest": "d_g1b"},
                            "status": "not_adopted",
                            "summary": "subset of g1b tags",
                            "proposal": (
                                "---\nbase: g1b\n"
                                "mechanism_tags: [cross_target_coupling, pooled_horizon_residual]\n"
                                "---\n# g2b\n"
                            ),
                            "changes": [{
                                "path": "template/predictor.py",
                                "patch": shared_poison_lines + "+alpha_recon = 0.25\n",
                            }],
                            "smoke": {"score": 0.327, "incumbent_score": 0.319, "status": "ok"},
                            "decision": _decision_from_tasks(inc, g2b_tpl),
                        },
                    ],
                },
                {
                    "generation": 3,
                    "finished": True,
                    "incumbent": "d_inc",
                    "episodes": _fast_eps({"inc": ("d_inc", None, inc), "b": ("d_g3b", "b", g3b_tpl)}),
                    "candidates": [{
                        "name": "b",
                        "digest": "d_g3b",
                        "parent": "d_inc",
                        "status": "not_adopted",
                        "summary": "6-tag bundle repeating poison pill",
                        "proposal": (
                            "---\nbase: incumbent\n"
                            "mechanism_tags: [cross_target_coupling, total_reconciliation, drift_deconfound, "
                            "mode_b_residual_ramp, online_bias_adaptation, standalone_model_artifact]\n"
                            "---\n# g3b\n"
                        ),
                        "changes": [{
                            "path": "template/predictor.py",
                            "patch": shared_poison_lines + "+ewma_bias = 0.07\n",
                        }],
                        "smoke": {"score": 0.335, "incumbent_score": 0.319, "status": "ok"},
                        "decision": _decision_from_tasks(inc, g3b_tpl),
                    }],
                },
            ],
        }

    def test_unblinding_all_three_bugs_and_protecting_innocent_tags(self) -> None:
        view = self._build_poison_pill_view()
        recs = build_attribution_records(view)
        by_lbl = {r["label"]: r for r in recs}

        # Bug 1(a): g2a edged out unadopted failed inferred base g1b (+0.0002) while losing -0.0028 vs incumbent
        self.assertTrue(by_lbl["g2a"].get("base_inferred"))
        self.assertTrue(by_lbl["g2a"].get("base_unadopted_failed"))
        self.assertEqual(by_lbl["g2a"]["verdict"], VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
        self.assertEqual(by_lbl["g2b"]["verdict"], VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
        self.assertEqual(by_lbl["g3b"]["verdict"], VERDICT_LOCAL_TO_HIDDEN_ILLUSION)

        # Bug 1(b): g2b diffs against adopted incumbent (not unadopted failed g1b -> []), emitting REFUTE ops!
        d2 = curate_round_deltas(view, 2)
        self.assertIsNotNone(d2)
        assert d2 is not None
        g2_refutes = {op["id"]: op for op in d2["ops"] if op["op"] == "REFUTE"}
        self.assertIn("exp-cross_target_coupling", g2_refutes)
        self.assertIn("exp-pooled_horizon_residual", g2_refutes)
        self.assertEqual(g2_refutes["exp-cross_target_coupling"]["category"], "overfit_trap")
        # Single-appearance tag bundled on g2a is NOT falsely refuted
        self.assertNotIn("exp-dilution_timing_path", g2_refutes)

        # Bug 1(c): g3b (6 tags >= 3) refutes recurring cross_target_coupling without blaming online_bias_adaptation!
        d3 = curate_round_deltas(view, 3)
        self.assertIsNotNone(d3)
        assert d3 is not None
        g3_refutes = {op["id"]: op for op in d3["ops"] if op["op"] == "REFUTE"}
        self.assertIn("exp-cross_target_coupling", g3_refutes)
        self.assertNotIn("exp-online_bias_adaptation", g3_refutes)

        # Playbook synthesis & curated delta replay both mark recurring poison pills refuted/overfit_trap
        pb = build_experience_playbook(view, attribution_records=recs)
        by_id = {e["id"]: e for e in pb["entries"]}
        self.assertEqual(by_id["exp-cross_target_coupling"]["status"], "refuted")
        self.assertEqual(by_id["exp-cross_target_coupling"]["category"], "overfit_trap")
        self.assertEqual(by_id["exp-pooled_horizon_residual"]["status"], "refuted")
        self.assertEqual(by_id["exp-pooled_horizon_residual"]["category"], "overfit_trap")
        self.assertNotEqual(by_id["exp-online_bias_adaptation"]["status"], "refuted")

        replayed, rej_n = apply_playbook_deltas([], [d2, d3], recs)
        self.assertEqual(rej_n, 0)
        rep_by_id = {e["id"]: e for e in replayed}
        self.assertEqual(rep_by_id["exp-cross_target_coupling"]["status"], "refuted")
        self.assertEqual(rep_by_id["exp-cross_target_coupling"]["category"], "overfit_trap")

    def test_catastrophic_single_round_illusion_collapse_refutable_while_v21_bundle_protected(self) -> None:
        inc = {"t1": 0.30, "t2": 0.30}
        # Severe local-to-hidden illusion collapse (l_uq=+0.020, hd=-0.025) with 3 tags -> refutable
        view_severe = {
            "run_id": "evo:v42_severe_collapse",
            "seed": {"digest": "d_inc"},
            "incumbent": "d_inc",
            "rounds": [{
                "generation": 1,
                "finished": True,
                "incumbent": "d_inc",
                "candidates": [{
                    "name": "a",
                    "digest": "d_g1a",
                    "parent": "d_inc",
                    "status": "not_adopted",
                    "proposal": "---\nmechanism_tags: [tag_a, tag_b, tag_c]\n---\n# collapse\n",
                    "changes": [{"path": "template/predictor.py", "patch": "+bad = 1\n"}],
                    "smoke": {"score": 0.320, "incumbent_score": 0.300, "status": "ok"},
                    "decision": _decision_from_tasks(
                        inc, {"t1": 0.275, "t2": 0.275}, interval=[-0.035, -0.015]
                    ),
                }],
            }],
        }
        d1 = curate_round_deltas(view_severe, 1)
        self.assertIsNotNone(d1)
        assert d1 is not None
        ref_ids = {op["id"] for op in d1["ops"] if op["op"] == "REFUTE"}
        self.assertEqual(ref_ids, {"exp-tag_a", "exp-tag_b", "exp-tag_c"})

    @unittest.skipUnless(_LIVE_V40_MC2_MODE_B_DB.is_file(), "Live V40 MC2 Mode B SQLite ledger not present")
    def test_live_v40_mc2_mode_b_sqlite_emits_real_refute_ops(self) -> None:
        fold_mod = importlib.import_module("ecogym.evolution.fold")
        ledger = Ledger(_LIVE_V40_MC2_MODE_B_DB)
        view = fold_mod.fold(ledger.events("evo:149d0663af20"))
        recs = build_attribution_records(view)
        by_lbl = {r["label"]: r for r in recs}

        self.assertEqual(by_lbl["g2a"]["verdict"], VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
        self.assertEqual(by_lbl["g2b"]["verdict"], VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
        self.assertEqual(by_lbl["g3b"]["verdict"], VERDICT_LOCAL_TO_HIDDEN_ILLUSION)

        d2 = curate_round_deltas(view, 2)
        d3 = curate_round_deltas(view, 3)
        self.assertIsNotNone(d2)
        self.assertIsNotNone(d3)
        assert d2 is not None and d3 is not None

        g2_refutes = {op["id"] for op in d2["ops"] if op["op"] == "REFUTE"}
        g3_refutes = {op["id"] for op in d3["ops"] if op["op"] == "REFUTE"}
        self.assertIn("exp-cross_target_coupling", g2_refutes)
        self.assertIn("exp-pooled_horizon_residual", g2_refutes)
        self.assertIn("exp-cross_target_coupling", g3_refutes)
        self.assertNotIn("exp-online_bias_adaptation", g3_refutes)

        pb = build_experience_playbook(view, attribution_records=recs)
        by_id = {e["id"]: e for e in pb["entries"]}
        self.assertEqual(by_id["exp-cross_target_coupling"]["status"], "refuted")
        self.assertEqual(by_id["exp-cross_target_coupling"]["category"], "overfit_trap")
        self.assertEqual(by_id["exp-pooled_horizon_residual"]["status"], "refuted")
        self.assertEqual(by_id["exp-pooled_horizon_residual"]["category"], "overfit_trap")

        replayed, rej_n = apply_playbook_deltas([], [d2, d3], recs)
        self.assertEqual(rej_n, 0)
        rep_by_id = {e["id"]: e for e in replayed}
        self.assertEqual(rep_by_id["exp-cross_target_coupling"]["status"], "refuted")
        self.assertEqual(rep_by_id["exp-cross_target_coupling"]["category"], "overfit_trap")


# ---------------------------------------------------------------------------
# 2. [P0] V41-GAP-1 Mode B candidates=2 Charter Starvation Fix
# ---------------------------------------------------------------------------


class TestV42ModeBCharterStarvationFix(unittest.TestCase):
    def test_mode_b_candidates_2_preserves_domain_exploration_and_rotates_modular(self) -> None:
        # Case A: Mode B 500..799L, mod_cnt=0, non-stagnant, non-growing (like GH1 Mode B 769L):
        # MUST NOT lock ["nonlinear_model", "modular_capability"]; keeps [domain_axis, nonlinear_model] + tip!
        c_769 = assign_beam_branch_charters(
            2,
            model_tools_enabled=True,
            incumbent_predictor_lines=769,
            incumbent_module_count=0,
            stagnant_rounds=0,
            monolith_growing=False,
        )
        dims_769 = [c["dimension"] for c in c_769]
        self.assertNotIn("modular_capability", dims_769)
        self.assertIn("model_family", dims_769)
        self.assertTrue(any(d not in ("model_family", "nonlinear_model", "modular_capability") for d in dims_769))
        self.assertIn("scaffold_module", c_769[0]["markdown"])

        # Case B: Mode B >=800L, mod_cnt=0 (like MC2 Mode B 806L): rotates across rounds
        # so domain/feature exploration, nonlinear_model, and modular_capability all get real slots!
        domain_rounds = 0
        model_rounds = 0
        modular_rounds = 0
        for gen in (1, 2, 3, 4):
            cs = assign_beam_branch_charters(
                2,
                model_tools_enabled=True,
                incumbent_predictor_lines=806,
                incumbent_module_count=0,
                generation=gen,
            )
            dims = [c["dimension"] for c in cs]
            self.assertNotEqual(dims[0], dims[1])
            if any(d not in ("model_family", "nonlinear_model", "modular_capability") for d in dims):
                domain_rounds += 1
            if any(d in ("model_family", "nonlinear_model") for d in dims):
                model_rounds += 1
            if "modular_capability" in dims:
                modular_rounds += 1
        self.assertGreaterEqual(domain_rounds, 3)
        self.assertGreaterEqual(model_rounds, 3)
        self.assertGreaterEqual(modular_rounds, 2)

        # Case C: Even without generation arg, stagnant_rounds=0..3 rotates cleanly (no starvation!)
        domain_stag = 0
        modular_stag = 0
        for stag in (0, 1, 2, 3):
            cs = assign_beam_branch_charters(
                2,
                model_tools_enabled=True,
                incumbent_predictor_lines=820,
                incumbent_module_count=0,
                stagnant_rounds=stag,
            )
            dims = [c["dimension"] for c in cs]
            if any(d not in ("model_family", "nonlinear_model", "modular_capability") for d in dims):
                domain_stag += 1
            if "modular_capability" in dims:
                modular_stag += 1
        self.assertGreaterEqual(domain_stag, 3)
        self.assertGreaterEqual(modular_stag, 2)

        # Case D: Above 1000L monolith gate (mod_cnt=0), keeps modular_capability active while alternating domain/model
        c_1050_even = assign_beam_branch_charters(
            2, model_tools_enabled=True, incumbent_predictor_lines=1050, incumbent_module_count=0, generation=2
        )
        c_1050_odd = assign_beam_branch_charters(
            2, model_tools_enabled=True, incumbent_predictor_lines=1050, incumbent_module_count=0, generation=3
        )
        self.assertEqual(c_1050_even[1]["dimension"], "modular_capability")
        self.assertNotIn(c_1050_even[0]["dimension"], ("model_family", "nonlinear_model", "modular_capability"))
        self.assertEqual(c_1050_odd[1]["dimension"], "modular_capability")
        self.assertIn(c_1050_odd[0]["dimension"], ("model_family", "nonlinear_model"))

        # Case E: Mode B count=3 gives all 3 axes simultaneously
        c_3 = assign_beam_branch_charters(
            3, model_tools_enabled=True, incumbent_predictor_lines=820, incumbent_module_count=0
        )
        self.assertEqual(c_3[2]["dimension"], "modular_capability")
        self.assertIn(c_3[1]["dimension"], ("model_family", "nonlinear_model"))
        self.assertNotIn(c_3[0]["dimension"], ("model_family", "nonlinear_model", "modular_capability"))

        # Case F: Mode A (model_tools_enabled=False) V41 activation 100% preserved!
        c_mode_a = assign_beam_branch_charters(
            2, model_tools_enabled=False, incumbent_predictor_lines=560, incumbent_module_count=0
        )
        self.assertEqual(c_mode_a[1]["dimension"], "modular_capability")
        self.assertNotIn(c_mode_a[0]["dimension"], ("modular_capability",))

    def test_mode_b_charter_rotation_no_parity_lock_and_loop_forwards_generation(self) -> None:
        """V42 Bug #1 regression: no stag + audit_cands parity lock and loop._run_beam_branches forwards generation."""
        from ecogym.evolution.loop import Evolution, EvolveConfig, Snapshot

        for pred_l, mono_grow in ((850, False), (1050, False), (1050, True)):
            for pass_gen in (True, False):
                with self.subTest(pred_l=pred_l, mono_grow=mono_grow, pass_gen=pass_gen):
                    domain_hits = 0
                    model_hits = 0
                    modular_hits = 0
                    for r in range(1, 7):
                        # Stagnant run: stag increments 0..5 AND audit_cands increments 0,2,4,6,8,10 simultaneously
                        cov = {
                            "rows": [
                                {
                                    "dimension": "feature_engineering",
                                    "candidates": r - 1,
                                    "screen_variants": 0,
                                    "wins": 0,
                                },
                                {
                                    "dimension": "model_family",
                                    "candidates": r - 1,
                                    "screen_variants": 0,
                                    "wins": 0,
                                },
                            ],
                            "blind_spots": [],
                            "under_explored": [],
                        }
                        cs = assign_beam_branch_charters(
                            2,
                            coverage_audit=cov,
                            model_tools_enabled=True,
                            incumbent_predictor_lines=pred_l,
                            incumbent_module_count=0,
                            stagnant_rounds=r - 1,
                            monolith_growing=mono_grow,
                            generation=r if pass_gen else None,
                        )
                        dims = [c["dimension"] for c in cs]
                        self.assertEqual(len(dims), 2)
                        self.assertNotEqual(dims[0], dims[1])
                        if any(d not in ("model_family", "nonlinear_model", "modular_capability") for d in dims):
                            domain_hits += 1
                        if any(d in ("model_family", "nonlinear_model") for d in dims):
                            model_hits += 1
                        if "modular_capability" in dims:
                            modular_hits += 1
                    self.assertGreaterEqual(domain_hits, 3, f"Domain exploration starved ({domain_hits}/6)")
                    self.assertGreaterEqual(model_hits, 3, f"Model exploration starved ({model_hits}/6)")
                    self.assertGreaterEqual(modular_hits, 3, f"Modular exploration starved ({modular_hits}/6)")

        # End-to-end seam check: Evolution._run_beam_branches MUST forward generation=generation into beam.py
        tasks = [synthetic_task(id="syn.b0", dataset="g0"), synthetic_task(id="syn.b1", dataset="g0")]
        suite = SimpleNamespace(
            id="syn.beam_gen",
            title="syn.beam_gen",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_bg",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite=suite.id,
                generations=6,
                candidates=2,
                beam_width=2,
                concurrency=2,
                model_tools_enabled=True,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            inc = resolve("seed")
            seen_gens: list[int | None] = []
            orig_assign = assign_beam_branch_charters

            def _spy_assign(*args, **kwargs):
                seen_gens.append(kwargs.get("generation"))
                return orig_assign(*args, **kwargs)

            def _fake_session(*_a, **_kw):
                return {"session": {"status": "finished", "seconds": 1.0, "tokens": 10}, "candidates": []}

            view = {"run_id": "evo:bg", "seed": {"digest": inc.digest}, "rounds": [], "screens": []}
            resolved_parents = [
                ({"digest": inc.digest, "label": "inc", "role": "incumbent"}, inc),
                ({"digest": inc.digest, "label": "inc#fork", "role": "incumbent_fork"}, inc),
            ]
            with (
                patch("ecogym.evolution.loop.assign_beam_branch_charters", side_effect=_spy_assign),
                patch.object(evo, "_run_evolver_session", side_effect=_fake_session),
            ):
                for gen in (1, 2, 3):
                    evo._run_beam_branches(
                        "evo:bg",
                        gen,
                        inc,
                        view,
                        Snapshot(0, {}),
                        resolved_parents,
                        total_candidates=2,
                        total_minutes=10.0,
                        total_tokens=1000,
                        chosen_model="deepseek-v4-pro",
                    )
            self.assertEqual(seen_gens, [1, 2, 3])


# ---------------------------------------------------------------------------
# 3. [P1] Monolith Gate ecotk/ Escape Hatch + Diff Noise + Near-Duplicate Clones
# ---------------------------------------------------------------------------


class TestV42MonolithEcotkDiffAndSiblingClones(unittest.TestCase):
    def test_stock_ecotk_edit_cannot_bypass_monolith_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = resolve("seed")
            inc_dir = root / "inc"
            shutil.copytree(seed.root, inc_dir)
            (inc_dir / "template" / "predictor.py").write_text(_make_min_predictor(extra_lines=1040), encoding="utf-8")

            # Candidate grows predictor.py by +30L AND edits stock template/ecotk/models.py -> MUST BE BLOCKED!
            cand_stock_edit = root / "cand_stock_edit"
            shutil.copytree(inc_dir, cand_stock_edit)
            (cand_stock_edit / "template" / "predictor.py").write_text(
                _make_min_predictor(extra_lines=1070), encoding="utf-8"
            )
            models_p = cand_stock_edit / "template" / "ecotk" / "models.py"
            models_p.write_text(models_p.read_text(encoding="utf-8") + "\n_EXTRA_HACK = 1\n", encoding="utf-8")
            prob = _monolith_maintainability_problem(cand_stock_edit, inc_dir)
            self.assertIsNotNone(prob)
            assert prob is not None
            self.assertIn("monolith_maintainability_gate", prob)

            # Comment-only new file under template/ecotk/ -> MUST ALSO BE BLOCKED!
            cand_comment_only = root / "cand_comment_only"
            shutil.copytree(inc_dir, cand_comment_only)
            (cand_comment_only / "template" / "predictor.py").write_text(
                _make_min_predictor(extra_lines=1070), encoding="utf-8"
            )
            (cand_comment_only / "template" / "ecotk" / "empty_helper.py").write_text(
                "# just a comment\n\n", encoding="utf-8"
            )
            self.assertIsNotNone(_monolith_maintainability_problem(cand_comment_only, inc_dir))

            # Genuine non-builtin helper module with real code -> ALLOWED!
            cand_real_helper = root / "cand_real_helper"
            shutil.copytree(inc_dir, cand_real_helper)
            (cand_real_helper / "template" / "predictor.py").write_text(
                _make_min_predictor(extra_lines=1070), encoding="utf-8"
            )
            (cand_real_helper / "template" / "ecotk" / "custom_ops.py").write_text(
                "def transform(x):\n    return x * 2.0\n", encoding="utf-8"
            )
            self.assertIsNone(_monolith_maintainability_problem(cand_real_helper, inc_dir))

    def test_variant_diff_meta_excludes_stock_ecotk_removed_2421_noise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = resolve("seed")
            inc_tpl = root / "inc_tpl"
            shutil.copytree(seed.root / "template", inc_tpl)
            (inc_tpl / "predictor.py").write_text(_make_min_predictor(bias=0.0), encoding="utf-8")

            # Variant directory omits stock ecotk/ completely (the exact V40 Mode A G5 #545..#550 pattern!)
            var_tpl = root / "var_tpl"
            var_tpl.mkdir(parents=True)
            (var_tpl / "predictor.py").write_text(_make_min_predictor(bias=0.5, extra_lines=3), encoding="utf-8")

            meta = _variant_diff_meta(inc_tpl, var_tpl, "abc123def456")
            self.assertLessEqual(meta["removed"], 2, f"Stock ecotk/ leaked into removed count: {meta}")
            self.assertGreaterEqual(meta["added"], 3)

            batch = summarize_screen_batch(
                generation=5,
                scope="full",
                incumbent_digest="inc_dig",
                incumbent_mean=0.29,
                tasks=["t1"],
                results=[{"name": "v1", "status": "ok", "mean": 0.30, "gain": 0.01}],
                seconds=1.2,
                variant_diffs={"v1": meta},
            )
            self.assertLessEqual(batch["variants"][0]["diff_lines"]["removed"], 2)

    def test_near_duplicate_same_family_sibling_clone_blocked_while_orthogonal_allowed(self) -> None:
        self.assertAlmostEqual(NEAR_DUPLICATE_SIBLING_OVERLAP, 0.90)
        self.assertAlmostEqual(NEAR_DUPLICATE_SIBLING_ERR_CORR, 0.95)
        self.assertAlmostEqual(NEAR_DUPLICATE_SIBLING_SCORE_GAP, 0.005)

        bench = synthetic_bench(frame=synthetic_frame(days=30, seed=42))
        stage = bench.stage("calibration_uq")
        rng = np.random.default_rng(77)
        obs = stage.observed
        shared_err = rng.normal(0.0, 1.0, size=obs.shape)
        tiny_err = rng.normal(0.0, 1.0, size=obs.shape)
        orth_err = rng.normal(0.0, 1.0, size=obs.shape)
        pred_inc = obs + 0.55 * rng.normal(0.0, 1.0, size=obs.shape)
        # Construct pred_clone with exact err_corr ~ 0.989 & score gap ~ 0.001 (<0.005) per cell
        pred_a = obs + 0.45 * shared_err
        raw_clone_err = 0.445 * shared_err + 0.065 * tiny_err
        cell_rms_a = np.sqrt(np.mean((pred_a - obs) ** 2, axis=1, keepdims=True))
        cell_rms_c = np.sqrt(np.mean(raw_clone_err ** 2, axis=1, keepdims=True))
        pred_clone = obs + raw_clone_err * (cell_rms_a / np.maximum(1e-12, cell_rms_c)) * 1.003
        pred_orth = obs + 0.35 * shared_err + 0.35 * orth_err  # err_corr ~ 0.70 (<0.95)

        def _mock_eval(b, pred_arr, fd):
            ev = Evaluation(Genome(fd), b.stage("calibration_uq"), pred_arr, np.zeros(len(stage.cells), dtype=int))
            sc = float(ev.score())
            rep = {
                "status": "ok", "score": sc, "coverage": 1.0, "origins": int(stage.size),
                "interval": [sc, sc], "fit_seconds": 0.05, "seconds": 0.1,
                "errors": [], "stderr": "", "cells": ev.cells(), "forecast_digest": fd,
            }
            return rep, ev

        shared_body = "\n".join(f"        v_{i} = float({i}) * 0.01" for i in range(40))
        tpl_a = (
            "from sklearn.linear_model import Ridge\n"
            "class Predictor:\n"
            "    def fit(self, frame, spec):\n"
            f"{shared_body}\n"
            "        self.m = Ridge(alpha=1.0)\n"
            "        return self\n"
            "    def forecast(self, history, spec, future=None):\n"
            "        return {t: [0.0 for _ in spec['horizons']] for t in spec['targets']}\n"
        )
        # 97% line overlap, SAME family (Ridge), tiny alpha tweak
        tpl_b_clone = tpl_a.replace("alpha=1.0", "alpha=1.05")
        # 97% line overlap, DIFFERENT family (HistGradientBoostingRegressor)
        tpl_b_diff_fam = (
            "from sklearn.ensemble import HistGradientBoostingRegressor\n"
            + tpl_a.replace("Ridge(alpha=1.0)", "HistGradientBoostingRegressor(max_depth=3)")
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_root = root / "state"
            work_dir = state_root / "work"
            seed_h = resolve("seed")
            for n in ("a", "b"):
                fork(seed_h, work_dir / "candidates" / n)
            (work_dir / "proposals").mkdir(parents=True, exist_ok=True)
            for n in ("a", "b"):
                (work_dir / "proposals" / f"{n}.md").write_text(
                    "## 改了什么\n摘要：测试候选机制改动与误差相关性检查\n\n## 为什么\n验证近似克隆检测。\n",
                    encoding="utf-8",
                )
            (work_dir / "candidates" / "a" / "template" / "predictor.py").write_text(tpl_a, encoding="utf-8")
            (work_dir / "candidates" / "b" / "template" / "predictor.py").write_text(tpl_b_clone, encoding="utf-8")

            tools = EvolverTools(
                root=state_root,
                incumbent=seed_h,
                names=("a", "b"),
                tag="v42",
                known={},
                smoke=bench,
                runtime=_dummy_runtime(root),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _p: None,
                generation=2,
            )

            def judge_clone(b, tpl_dir, stg, runtime, limits=None, cancel=None):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "HistGradientBoostingRegressor" in src or "alpha=1.05" in src:
                    return _mock_eval(b, pred_clone, "fd-clone")
                if "alpha=1.0" in src:
                    return _mock_eval(b, pred_a, "fd-a")
                return _mock_eval(b, pred_inc, "fd-inc")

            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=judge_clone),
                patch(
                    "ecogym.evolution.evolver.run_schema_renaming_invariance_probe",
                    return_value={"checked": True, "passed": True, "max_abs_diff": 0.0},
                ),
            ):
                res_a = tools.check_candidate("a")
                self.assertTrue(res_a["ok"], res_a)
                res_b = tools.check_candidate("b")
                self.assertFalse(res_b["ok"], f"97% same-family clone (corr~0.988) must be rejected: {res_b}")
                self.assertEqual(res_b["status"], "duplicate")
                self.assertTrue(any("近似重复兄弟克隆硬拦截" in p for p in res_b["problems"]), res_b["problems"])
                self.assertTrue(any("err_corr=" in w for w in res_b["warnings"]), res_b["warnings"])

            # Orthogonal predictions (err_corr ~ 0.70 < 0.95) -> ALLOWED!
            def judge_orth(b, tpl_dir, stg, runtime, limits=None, cancel=None):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "alpha=1.05" in src:
                    return _mock_eval(b, pred_orth, "fd-orth")
                if "alpha=1.0" in src:
                    return _mock_eval(b, pred_a, "fd-a")
                return _mock_eval(b, pred_inc, "fd-inc")

            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=judge_orth),
                patch(
                    "ecogym.evolution.evolver.run_schema_renaming_invariance_probe",
                    return_value={"checked": True, "passed": True, "max_abs_diff": 0.0},
                ),
            ):
                tools._judged.clear()
                tools._evals_store().clear()
                self.assertTrue(tools.check_candidate("a")["ok"])
                res_b_orth = tools.check_candidate("b")
                self.assertTrue(res_b_orth["ok"], res_b_orth)

            # Distinct model family (HistGradientBoostingRegressor vs Ridge) -> ALLOWED even at high corr!
            (work_dir / "candidates" / "b" / "template" / "predictor.py").write_text(
                tpl_b_diff_fam, encoding="utf-8"
            )
            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=judge_clone),
                patch(
                    "ecogym.evolution.evolver.run_schema_renaming_invariance_probe",
                    return_value={"checked": True, "passed": True, "max_abs_diff": 0.0},
                ),
            ):
                tools._judged.clear()
                tools._evals_store().clear()
                self.assertTrue(tools.check_candidate("a")["ok"])
                res_b_fam = tools.check_candidate("b")
                self.assertTrue(res_b_fam["ok"], res_b_fam)


# ---------------------------------------------------------------------------
# 4. [P1] Short-Panel Mode B Sequence Saturation Steering & <=10k brief()
# ---------------------------------------------------------------------------


class TestV42ShortPanelSequenceSteering(unittest.TestCase):
    def _short_prefix_item(self, b, seg_len: int = 12) -> dict[str, object]:
        n_rows = len(b.frame.time)
        return {
            "task_id": b.task.id,
            "stage": "calibration_fit_prefix",
            "step": "1d",
            "columns": ["y"],
            "future_columns": [],
            "values": np.ones((n_rows, 1), dtype=np.float64),
            "time": np.arange(n_rows, dtype=np.int64),
            "segment_id": np.arange(n_rows, dtype=np.int64) // seg_len,
            "rows": n_rows,
            "spec": {"columns": [{"name": "y", "role": "target"}], "targets": ["y"], "horizons": [1, 2]},
        }

    def test_short_panel_steering_activates_and_blocks_3rd_sequence_model_while_brief_stays_under_10k(self) -> None:
        b1 = synthetic_bench(frame=synthetic_frame(days=30, seed=11))
        short_item = self._short_prefix_item(b1, seg_len=12)
        long_item = self._short_prefix_item(b1, seg_len=60)

        falsified_arts = [
            {
                "digest": "a" * 64,
                "name": "seq_forecaster_g1",
                "kind": "sequence",
                "trainer": "dlinear_revin",
                "safe_for_inference": False,
                "metrics": {"blend_uq_gain": -0.0119},
            },
            {
                "digest": "b" * 64,
                "name": "custom_ude_g2",
                "kind": "custom",
                "trainer": "custom:train_dynamics_ude.py",
                "safe_for_inference": False,
                "metrics": {"blend_uq_gain": -0.0153},
            },
        ]

        # 1) Short panel (p90=12 <= 16) + 2 falsified sequence families -> ACTIVE!
        with patch("ecogym.evolution.evolver.calibration_fit_prefix_data", return_value=short_item):
            st = _detect_short_panel_sequence_steering(
                benches=[b1],
                artifacts=falsified_arts,
                enabled_tabular_trainers=["builtin_ridge_mlp", "tabm"],
            )
        self.assertTrue(st["active"])
        self.assertLessEqual(st["max_p90_segment_len"], SHORT_PANEL_MAX_P90_SEGMENT_LEN)
        self.assertEqual(st["falsified_sequence_count"], 2)
        self.assertEqual(st["recommended_trainer_interfaces"], ["tabular"])
        self.assertIn("tabm", st["recommended_trainers"])
        self.assertTrue(st["advisory"])

        # 2) Long panel (p90=60 > 16) -> INACTIVE!
        with patch("ecogym.evolution.evolver.calibration_fit_prefix_data", return_value=long_item):
            st_long = _detect_short_panel_sequence_steering(benches=[b1], artifacts=falsified_arts)
        self.assertFalse(st_long["active"])

        # 3) Only 1 falsified sequence family -> INACTIVE!
        with patch("ecogym.evolution.evolver.calibration_fit_prefix_data", return_value=short_item):
            st_one = _detect_short_panel_sequence_steering(benches=[b1], artifacts=falsified_arts[:1])
        self.assertFalse(st_one["active"])

        # 4) Live EvolverTools.list_model_tools() & train_standalone_model() pre-flight steering + brief() <= 10k!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            # Seed 2 falsified sequence artifacts into ArtifactStore
            for idx, (nm, tr, knd) in enumerate([
                ("seq_dlinear", "dlinear_revin", "sequence"),
                ("custom_ude", "custom:train_glv_ude.py", "sequence"),
            ]):
                w_p = root / f"w{idx}.npz"
                np.savez(w_p, w=np.zeros((2,), dtype=np.float32))
                art_store.save(
                    name=nm,
                    kind=knd,
                    trainer=tr,
                    weights=w_p,
                    config={"lookback": 7},
                    feature_schema={"lookback": 7},
                    train_tasks=[b1.task.id],
                    metrics={"blend_uq_gain": -0.015, "safe_for_inference": False},
                    created_by_run="evo:test",
                    created_by_gen=idx + 1,
                )
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=True,
                    model_acquire_enabled=True,
                ),
                run_id="evo:v42_sp",
                generation=3,
                artifacts=art_store,
            )
            seed_h = resolve("seed")
            state_root = root / "state"
            fork(seed_h, state_root / "work" / "candidates" / "a")
            tools = EvolverTools(
                root=state_root,
                incumbent=seed_h,
                names=("a",),
                tag="v42",
                known={},
                smoke=b1,
                runtime=_dummy_runtime(root),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _p: None,
                generation=3,
                model_context=ctx,
            )
            with patch("ecogym.evolution.evolver.calibration_fit_prefix_data", return_value=short_item):
                listed = tools.list_model_tools()
                self.assertTrue(listed.get("short_panel_sequence_steering", {}).get("active"))
                self.assertTrue(listed.get("short_panel_steering_advisory"))
                seq_rows = [t for t in listed["trainers"] if t.get("interface") == "sequence"]
                tab_rows = [t for t in listed["trainers"] if t.get("interface") == "tabular"]
                if seq_rows:
                    self.assertTrue(all(t.get("short_panel_discouraged") for t in seq_rows))
                if tab_rows:
                    self.assertTrue(all(t.get("short_panel_recommended") for t in tab_rows))

                budget_before = ctx.train_budget_remaining
                with self.assertRaises(ToolError) as err_cm:
                    tools.train_standalone_model(
                        name="third_seq",
                        kind="sequence",
                        trainer_or_script="patchtst_revin",
                        config={"lookback": 7},
                    )
                self.assertIn("short-panel sequence saturation", str(err_cm.exception))
                self.assertIn("tabular", str(err_cm.exception).lower())
                # Pre-flight refused BEFORE consuming GPU train budget!
                self.assertEqual(ctx.train_budget_remaining, budget_before)

                # Full Mode B brief() includes short-panel steering bullet AND stays <= 10,000 chars!
                all_b = [synthetic_bench(frame=synthetic_frame(days=30, seed=20 + i)) for i in range(6)]
                suite = SuiteSpec(
                    id="v42.sp@1",
                    title="V42 SP",
                    train=tuple(b.task.id for b in all_b),
                    holdout=(),
                    gates=SuiteGates(
                        min_delta=0.005,
                        require_probes=True,
                        min_probe_pass_rate=0.70,
                        max_diagnostic_violation_rate=0.05,
                    ),
                )
                md = brief(
                    generation=3,
                    suite=suite,
                    tasks=[b.task for b in all_b],
                    benches={b.task.id: b for b in all_b},
                    names=("a", "b"),
                    repeats=2,
                    episode_minutes=35.0,
                    episode_tokens=1_000_000,
                    model=None,
                    incumbent=seed_h,
                    limits=Limits(),
                    forbidden=("tok_z",),
                    minutes=60.0,
                    tokens=6_000_000,
                    deadline=clock.now() + 3600.0,
                    model_context=ctx,
                    has_model_artifacts=True,
                    has_acquired_resources=True,
                )
                self.assertIn("短面板转向", md)
                self.assertLessEqual(len(md), 10_000, f"Mode B brief exceeded 10k chars: {len(md)}")


# ---------------------------------------------------------------------------
# 5. [P1] Statistically Rigorous pareto_probe_repair Adoption Path
# ---------------------------------------------------------------------------


class TestV42ParetoProbeRepairAndINV8(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = synthetic_frame(days=40, seed=99)
        self.bench = synthetic_bench(frame=self.frame)
        self.stage = self.bench.stage("model_selection")

    def _make_probe_pairs(
        self,
        deltas: list[float],
        *,
        inc_pr: float = 0.825,
        cand_pr: float = 1.0,
        inc_ac: float = 0.781,
        cand_ac: float = 1.0,
        diag_viol: float = 0.0,
        block_sd: float = 0.0,
        reps: int = 1,
        seed: int = 100,
    ) -> list[TaskPair]:
        pairs: list[TaskPair] = []
        for idx, dv in enumerate(deltas):
            inc_evs = tuple(
                _make_stage_eval(self.stage, 0.25, block_sd=block_sd, seed=seed + idx * 31 + r, name=f"i{idx}_{r}")
                for r in range(reps)
            )
            cand_evs = tuple(
                _make_stage_eval(
                    self.stage, 0.25 + dv, block_sd=block_sd, seed=seed + 5000 + idx * 31 + r, name=f"c{idx}_{r}"
                )
                for r in range(reps)
            )
            pairs.append(
                TaskPair(
                    f"t{idx}",
                    cand_evs,
                    inc_evs,
                    group=f"g{idx}",
                    probe_passed=(cand_pr >= 1.0 - 1e-9),
                    probe_pass_rate=cand_pr,
                    incumbent_probe_pass_rate=inc_pr,
                    active_control_pass_rate=cand_ac,
                    active_control_total=4,
                    incumbent_active_control_pass_rate=inc_ac,
                    probe_status="passed" if cand_pr >= 1.0 - 1e-9 else "failed",
                    diagnostic_violation_rate=diag_viol,
                    diagnostic_status="ok",
                    incumbent_diagnostic_violation_rate=0.0,
                    incumbent_diagnostic_status="ok",
                )
            )
        return pairs

    def test_v39_gh1_g9_100pct_probe_repair_adopts_and_ranks_below_improved(self) -> None:
        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            require_probes=True,
            min_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
            resamples=1000,
        )
        # Exact V39 GH1 Mode A G9 replay: 8 tasks, mean delta = +0.000322, 82.5%/78.1% -> 100%/100%, 0% diag viol!
        g9_deltas = [0.0004, 0.0006, 0.0002, 0.0005, 0.0003, 0.0001, 0.0005, -0.000024]
        pairs = self._make_probe_pairs(
            g9_deltas, inc_pr=0.825, cand_pr=1.0, inc_ac=0.781, cand_ac=1.0, diag_viol=0.0, reps=1
        )
        dec = compare_suite(pairs, gates, "v39-gh1-g9-repair", deterministic=True, allow_pareto=True)
        self.assertTrue(dec.adopted, dec)
        self.assertEqual(dec.reason, "pareto_probe_repair")
        self.assertTrue(dec.pareto_probe_repair_adopted)
        self.assertAlmostEqual(dec.delta, sum(g9_deltas) / len(g9_deltas), places=4)

        # Rank precedence: improved (4) > pareto_improvement (3) > pareto_probe_repair (2) > pareto_speedup (1)
        self.assertEqual(adoption_reason_rank("pareto_probe_repair"), 2)
        self.assertEqual(ADOPTION_REASON_RANKS["pareto_probe_repair"], 2)
        self.assertEqual(_effective_adoption_rank({"adopted": True, "reason": "pareto_probe_repair"}), 2)
        self.assertGreater(ADOPTION_REASON_RANKS["improved"], 2)
        _, win = select_winning_adoption([
            ({"adopted": True, "reason": "pareto_probe_repair", "delta": 0.0003}, {"name": "repair"}),
            ({"adopted": True, "reason": "improved", "delta": 0.006}, {"name": "score_win"}),
        ])
        self.assertEqual(win["name"], "score_win")

    def test_pareto_probe_repair_strict_rejections_and_v37_intact(self) -> None:
        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            require_probes=True,
            min_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
            resamples=1000,
        )
        good_deltas = [0.0004, 0.0003, 0.0002, 0.0004]

        # 1) Holdout (allow_pareto=False) MUST NEVER adopt via pareto_probe_repair!
        dec_ho = compare_suite(
            self._make_probe_pairs(good_deltas), gates, "holdout-no-pareto", deterministic=True, allow_pareto=False
        )
        self.assertFalse(dec_ho.adopted)
        self.assertEqual(dec_ho.reason, "below_practical_delta")

        # 2) Negative suite delta (-0.0001) even with 100%/100% repair -> REJECTED!
        dec_neg = compare_suite(
            self._make_probe_pairs([-0.0001, -0.0001, -0.0001, -0.0001]),
            gates,
            "neg-delta-reject",
            deterministic=True,
            allow_pareto=True,
        )
        self.assertFalse(dec_neg.adopted)

        # 3) Single task regresses below -eff_pareto_tie (-0.001 < -0.0005) despite positive mean -> REJECTED!
        dec_task_loss = compare_suite(
            self._make_probe_pairs([0.001, 0.001, 0.001, -0.001]),
            gates,
            "task-loss-reject",
            deterministic=True,
            allow_pareto=True,
        )
        self.assertFalse(dec_task_loss.adopted)

        # 4) Non-zero diagnostic violation (1% > 0%) -> REJECTED!
        dec_diag = compare_suite(
            self._make_probe_pairs(good_deltas, diag_viol=0.01),
            gates,
            "diag-viol-reject",
            deterministic=True,
            allow_pareto=True,
        )
        self.assertFalse(dec_diag.adopted)

        # 5) Incumbent already passes 100% probes -> REJECTED!
        dec_already_100 = compare_suite(
            self._make_probe_pairs(good_deltas, inc_pr=1.0, cand_pr=1.0, inc_ac=1.0, cand_ac=1.0),
            gates,
            "inc-100-reject",
            deterministic=True,
            allow_pareto=True,
        )
        self.assertFalse(dec_already_100.adopted)

        # 6) V37 +0.0008 split (+0.0424 vs -0.0407) non-repair -> REJECTED under BOTH allow_pareto=False & True!
        for allow_p in (False, True):
            dec_v37 = compare_suite(
                self._make_probe_pairs(
                    [0.0424, -0.0407], inc_pr=0.875, cand_pr=0.875, inc_ac=0.833, cand_ac=0.833, reps=2
                ),
                gates,
                f"v37-reject-{allow_p}",
                deterministic=False,
                allow_pareto=allow_p,
            )
            self.assertFalse(dec_v37.adopted, f"V37 +0.0008 must be rejected (allow_pareto={allow_p}): {dec_v37}")

        # 7) Wide noisy CI (ci_lo = -0.012 < -0.002) -> REJECTED by non-inferiority floor!
        self.assertFalse(
            evaluate_pareto_probe_repair(
                require_probes=True,
                allow_pareto=True,
                mean_delta=0.0005,
                ci_lo=-0.012,
                min_delta=0.005,
                all_non_regressing_tie=True,
                hard_gates_passed=True,
                score_reason="below_practical_delta",
                probe_pass_rate=1.0,
                incumbent_probe_pass_rate=0.80,
                active_control_pass_rate=1.0,
                incumbent_active_control_pass_rate=0.75,
                zero_diagnostic_violations=True,
            )
        )

    def test_inv8_null_fwer_scale_invariance_and_bonferroni_monotonicity(self) -> None:
        # 1) Scale invariance (INV-3): 0.01x and 100x rescaling of min_delta, delta, and ci_lo preserves decision!
        for scale in (0.01, 1.0, 100.0):
            self.assertTrue(
                evaluate_pareto_probe_repair(
                    require_probes=True,
                    allow_pareto=True,
                    mean_delta=0.0003 * scale,
                    ci_lo=-0.001 * scale,
                    min_delta=0.005 * scale,
                    all_non_regressing_tie=True,
                    hard_gates_passed=True,
                    score_reason="below_practical_delta",
                    probe_pass_rate=1.0,
                    incumbent_probe_pass_rate=0.825,
                    active_control_pass_rate=1.0,
                    incumbent_active_control_pass_rate=0.781,
                    zero_diagnostic_violations=True,
                )
            )
            self.assertFalse(
                evaluate_pareto_probe_repair(
                    require_probes=True,
                    allow_pareto=True,
                    mean_delta=0.0003 * scale,
                    ci_lo=-0.003 * scale,
                    min_delta=0.005 * scale,
                    all_non_regressing_tie=True,
                    hard_gates_passed=True,
                    score_reason="below_practical_delta",
                    probe_pass_rate=1.0,
                    incumbent_probe_pass_rate=0.825,
                    active_control_pass_rate=1.0,
                    incumbent_active_control_pass_rate=0.781,
                    zero_diagnostic_violations=True,
                )
            )

        # 2) INV-8 null FWER simulation (200 trials, K=4, R=2, require_probes=True, no probe repair): FWER <= 0.05!
        #    AND score-inferior probe-repair alternative (delta_true = -0.005, inc_pr=0.80 -> cand_pr=1.00):
        #    false adoption rate <= 0.05!
        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            require_probes=True,
            min_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
            resamples=400,
        )
        rng = np.random.default_rng(4242)
        null_adopts = 0
        inferior_repair_adopts = 0
        n_trials = 200

        def _make_mc_pairs(
            *,
            delta_true: float,
            rep_sd: float,
            inc_pr: float,
            cand_pr: float,
            inc_ac: float,
            cand_ac: float,
            trial_seed: int,
        ) -> list[TaskPair]:
            pairs_mc: list[TaskPair] = []
            for idx in range(4):
                inc_evs = tuple(
                    _make_stage_eval(
                        self.stage,
                        0.25 + float(rng.normal(0.0, rep_sd)),
                        block_sd=0.008,
                        seed=trial_seed + idx * 13 + r,
                        name=f"ni{idx}_{r}",
                    )
                    for r in range(2)
                )
                cand_evs = tuple(
                    _make_stage_eval(
                        self.stage,
                        0.25 + delta_true + float(rng.normal(0.0, rep_sd)),
                        block_sd=0.008,
                        seed=trial_seed + 500 + idx * 13 + r,
                        name=f"nc{idx}_{r}",
                    )
                    for r in range(2)
                )
                pairs_mc.append(
                    TaskPair(
                        f"t{idx}",
                        cand_evs,
                        inc_evs,
                        group=f"g{idx}",
                        probe_passed=(cand_pr >= 1.0 - 1e-9),
                        probe_pass_rate=cand_pr,
                        incumbent_probe_pass_rate=inc_pr,
                        active_control_pass_rate=cand_ac,
                        active_control_total=4,
                        incumbent_active_control_pass_rate=inc_ac,
                        probe_status="passed" if cand_pr >= 1.0 - 1e-9 else "failed",
                        diagnostic_violation_rate=0.0,
                        diagnostic_status="ok",
                        incumbent_diagnostic_violation_rate=0.0,
                        incumbent_diagnostic_status="ok",
                    )
                )
            return pairs_mc

        for t in range(n_trials):
            p_null = _make_mc_pairs(
                delta_true=0.0,
                rep_sd=0.008,
                inc_pr=0.825,
                cand_pr=0.825,
                inc_ac=0.781,
                cand_ac=0.781,
                trial_seed=10_000 + t * 97,
            )
            if compare_suite(p_null, gates, f"null-{t}", allow_pareto=True).adopted:
                null_adopts += 1

            p_inf = _make_mc_pairs(
                delta_true=-0.005,
                rep_sd=0.004,
                inc_pr=0.80,
                cand_pr=1.0,
                inc_ac=0.75,
                cand_ac=1.0,
                trial_seed=50_000 + t * 97,
            )
            if compare_suite(p_inf, gates, f"inf-{t}", allow_pareto=True).adopted:
                inferior_repair_adopts += 1

        self.assertLessEqual(null_adopts / n_trials, 0.05, f"Null FWER exceeded 0.05: {null_adopts}/{n_trials}")
        self.assertLessEqual(
            inferior_repair_adopts / n_trials,
            0.05,
            f"Score-inferior probe-repair false adoption exceeded 0.05: {inferior_repair_adopts}/{n_trials}",
        )

        # 3) Bonferroni monotonicity: increasing candidate count strictly tightens ci_lo (never turns reject -> adopt!)
        borderline = self._make_probe_pairs(
            [0.0012, 0.0004, -0.0004, 0.0002], inc_pr=0.825, cand_pr=1.0, inc_ac=0.781, cand_ac=1.0, reps=1, seed=7
        )
        d_k1 = compare_suite(
            borderline, gates, "mono-k1", confidence=adjusted_confidence(0.95, 1), deterministic=True, allow_pareto=True
        )
        d_k4 = compare_suite(
            borderline, gates, "mono-k4", confidence=adjusted_confidence(0.95, 4), deterministic=True, allow_pareto=True
        )
        self.assertLessEqual(d_k4.interval[0], d_k1.interval[0] + 1e-9)
        if not d_k1.adopted:
            self.assertFalse(d_k4.adopted)


if __name__ == "__main__":
    unittest.main()
