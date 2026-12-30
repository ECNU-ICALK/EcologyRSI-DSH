"""Comprehensive V41 regression suite covering:
- V41-P0-2: Mode A ``modules/`` activation (15% / >=100L ``pareto_modularize``, near-tie ``improved``
  preference, 2-candidate ``modular_capability`` charters in ``beam.py`` & ``pareto.py``, honest
  ``force_template_only`` copy, and ``>1000L`` zero-module monolith maintainability gate);
- V41-P1-1: Relay split-lane empirical-SE uncertainty shrinkage, zero ``voi_shift`` bonus for pure
  prose/memory-only edits, deterministic ``fast_track`` companion protection under ``limit=1`` without
  inflating agent episodes, and ``check_candidate`` rejection of pure ``memory/lessons.md``-only edits;
- V41-P1-2: ``run_schema_renaming_invariance_probe`` timeout scaling (45s..60s proportional to
  ``limits.fit_seconds``) and structured runtime-overhead timeout diagnostics;
- V41-P2-1: Cross-task recurring failed-probe root-cause triage (>=50% tasks) in ``evidence.py``
  and bounded statistical small-n collapse cushion for sparse tasks in ``gates.py`` / ``evolver.py``.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import Limits
from ecogym.episodes.module_runner import (
    INVARIANCE_PROBE_DEFAULT_TIMEOUT_SECONDS,
    INVARIANCE_PROBE_MAX_TIMEOUT_SECONDS,
    resolve_invariance_probe_timeout,
    run_schema_renaming_invariance_probe,
)
from ecogym.episodes.sandbox import discover_runtime
from ecogym.evaluation.gates import (
    ADOPTION_REASON_RANKS,
    GatePolicy,
    check_local_collapse,
    evaluate_pareto_modularize,
    select_winning_adoption,
)
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.beam import assign_beam_branch_charters
from ecogym.evolution.evidence import collect_recurring_failed_probes, triage
from ecogym.evolution.evolver import (
    LOCAL_TASK_COLLAPSE_FLOOR,
    PREDICTOR_MONOLITH_MAINTAINABILITY_LINES,
    EvolverTools,
    _monolith_maintainability_problem,
    _run_local_collapse_check,
    brief,
)
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    State,
    _merge_split_lane_rankings,
)
from ecogym.evolution.pareto import operator_schedule_section
from ecogym.evolution.relay import (
    is_prose_or_memory_only_candidate,
    select_finalists,
    shrink_stochastic_lane_delta,
)
from ecogym.harness import Harness, resolve
from ecogym.kernel import clock
from ecogym.kernel.canonical import digest
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_eval(stage, skill: float, *, seed_num: int = 1) -> Evaluation:
    rng = np.random.default_rng(seed_num)
    obs = stage.observed
    err_base = stage.baseline - obs
    raw_target = max(0.05, 1.0 - float(skill))
    jitter = rng.normal(0.0, 0.002, size=stage.size)
    mult = np.clip(raw_target + jitter, 0.05, 2.0)
    pred = obs + err_base * mult[None, :]
    ev = Evaluation(Genome(f"s{skill:.3f}", {}), stage, pred, np.zeros(len(stage.cells), dtype=int))
    cur = ev.score()
    if np.isfinite(cur) and abs(cur - skill) > 1e-6:
        cur_ratio = max(1e-6, 1.0 - cur)
        scale = raw_target / cur_ratio
        pred2 = obs + (pred - obs) * scale
        ev = Evaluation(Genome(f"s{skill:.3f}", {}), stage, pred2, np.zeros(len(stage.cells), dtype=int))
    return ev


def _write_valid_predictor_module(root: Path, mod_id: str = "clean_prim") -> None:
    mod_dir = root / "modules" / mod_id
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / "module.toml").write_text(
        'schema = "ecogym.module/1"\n'
        f'id = "{mod_id}"\n'
        "version = 1\n"
        'kind = "transform"\n'
        'scope = "predictor"\n'
        'summary = "Generalizable deterministic affine stabilizer"\n'
        'entrypoint = "impl:run"\n'
        "timeout_ms = 2000\n"
        "[contract]\n"
        'inputs = "values: list[float]"\n'
        'outputs = "values: list[float]"\n'
        "deterministic = true\n"
        "causal = true\n"
        "domain_agnostic = true\n"
        "[attribution]\n"
        'root_cause_class = "scale_heterogeneity"\n'
        'mechanism = "Dimensionless robust scaling stabilizer"\n'
        'generalization_scope = "Any continuous multivariate target"\n'
        'why_not_patch = "Pure numeric transform invariant to column names"\n',
        encoding="utf-8",
    )
    (mod_dir / "impl.py").write_text(
        "def run(vals):\n"
        "    return [float(v) for v in vals]\n",
        encoding="utf-8",
    )
    (mod_dir / "contract_test.py").write_text(
        "from impl import run\n"
        "assert run([1, 2]) == [1.0, 2.0]\n",
        encoding="utf-8",
    )


def _dummy_runtime(root: Path) -> SimpleNamespace:
    py = root / "fake_python"
    py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return SimpleNamespace(python=py, platform="darwin", sandbox="none")


def _make_min_predictor_src(*, extra_lines: int = 0, import_mod: str | None = None, bias: float = 0.0) -> str:
    pad = "\n".join(f"_HELPER_CONST_{i} = {i}" for i in range(max(0, extra_lines)))
    imp = "from harness_modules import invoke\n" if import_mod else ""
    call = (
        f"        _ = invoke('{import_mod}', [0.0])\n"
        if import_mod
        else ""
    )
    return (
        f"{imp}{pad}\n"
        "class Predictor:\n"
        "    def __init__(self, spec):\n"
        "        self.spec = spec\n"
        "    def fit(self, history, future=None):\n"
        "        pass\n"
        "    def forecast(self, history, future=None):\n"
        f"{call}"
        f"        return {{t: [{bias!r} for _ in self.spec['horizons']] for t in self.spec['targets']}}\n"
    )


def _build_evolver_tools(
    root: Path,
    *,
    incumbent: Harness | None = None,
    names: tuple[str, ...] = ("a", "b"),
    fast_track_active: bool = False,
    force_template_only: bool = False,
    limits: Limits | None = None,
    runtime: object | None = None,
) -> tuple[EvolverTools, object]:
    b1 = synthetic_bench(synthetic_task(id="syn:t0", dataset="g0"), frame=synthetic_frame(days=25, seed=11))
    inc = incumbent or resolve("seed")
    state_root = root / "state"
    work = state_root / "work"
    work.mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copytree(inc.root, work / "candidates" / n)
    (work / "proposals").mkdir(parents=True, exist_ok=True)
    (work / "variants").mkdir(parents=True, exist_ok=True)
    tools = EvolverTools(
        root=state_root,
        incumbent=inc,
        names=names,
        tag="v41",
        known={},
        smoke=b1,
        runtime=runtime if runtime is not None else _dummy_runtime(root),
        limits=limits or Limits(),
        forbidden=(),
        deadline=clock.now() + 600.0,
        usage=lambda: {},
        event=lambda _k, _p: None,
        generation=2,
        fast_track_active=fast_track_active,
        force_template_only=force_template_only,
    )
    return tools, b1


class TestV41P02ModeAModulesActivation(unittest.TestCase):
    """V41-P0-2: pareto_modularize (15% / >=100L), near-tie module preference, 2-slot charters,
    honest force_template_only copy, and >1000L monolith maintainability gate."""

    def test_pareto_modularize_15pct_and_100lines_and_active_import_check(self) -> None:
        policy = GatePolicy.from_suite_gates(SuiteGates(min_delta=0.01))
        self.assertAlmostEqual(policy.pareto_modularize_min_reduction_ratio, 0.15)
        self.assertEqual(policy.pareto_modularize_min_extracted_lines, 100)
        self.assertEqual(ADOPTION_REASON_RANKS["pareto_modularize"], 1)

        # 500L -> 425L (exact 15% reduction, 75L) passes!
        self.assertTrue(
            evaluate_pareto_modularize(
                policy,
                mean_delta=0.0,
                ci_lo=-0.001,
                incumbent_predictor_lines=500,
                candidate_predictor_lines=425,
                verified_predictor_modules_added=1,
                active_predictor_modules_imported=True,
                hard_gates_passed=True,
                score_reason="below_practical_delta",
            )
        )
        # 1200L -> 1090L (9.2% < 15%, but 110L >= 100L extracted!) passes!
        self.assertTrue(
            evaluate_pareto_modularize(
                policy,
                mean_delta=-0.0005,
                ci_lo=-0.0015,
                incumbent_predictor_lines=1200,
                candidate_predictor_lines=1090,
                verified_predictor_modules_added=1,
                active_predictor_modules_imported=True,
                hard_gates_passed=True,
                score_reason="interval_crosses_zero",
            )
        )
        # 500L -> 450L (10% < 15% AND 50L < 100L) rejected!
        self.assertFalse(
            evaluate_pareto_modularize(
                policy,
                mean_delta=0.0,
                ci_lo=-0.001,
                incumbent_predictor_lines=500,
                candidate_predictor_lines=450,
                verified_predictor_modules_added=1,
                active_predictor_modules_imported=True,
                hard_gates_passed=True,
                score_reason="below_practical_delta",
            )
        )
        # Unimported dead module explicitly rejected even on 40% line drop!
        self.assertFalse(
            evaluate_pareto_modularize(
                policy,
                mean_delta=0.0,
                ci_lo=-0.001,
                incumbent_predictor_lines=600,
                candidate_predictor_lines=360,
                verified_predictor_modules_added=1,
                active_predictor_modules_imported=False,
                hard_gates_passed=True,
                score_reason="below_practical_delta",
            )
        )

        # Verify loop._estimate_modularize_metrics counts ONLY actively imported modules!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = resolve("seed")
            inc_dir = root / "inc"
            shutil.copytree(seed.root, inc_dir)
            (inc_dir / "template" / "predictor.py").write_text(
                _make_min_predictor_src(extra_lines=550), encoding="utf-8"
            )
            inc_h = Harness.load(inc_dir)

            dead_dir = root / "dead_mod"
            shutil.copytree(inc_dir, dead_dir)
            _write_valid_predictor_module(dead_dir, "unused_prim")
            (dead_dir / "template" / "predictor.py").write_text(
                _make_min_predictor_src(extra_lines=400), encoding="utf-8"
            )
            dead_h = Harness.load(dead_dir)

            active_dir = root / "active_mod"
            shutil.copytree(inc_dir, active_dir)
            _write_valid_predictor_module(active_dir, "active_prim")
            (active_dir / "template" / "predictor.py").write_text(
                _make_min_predictor_src(extra_lines=400, import_mod="active_prim"), encoding="utf-8"
            )
            active_h = Harness.load(active_dir)

            _, _, dead_added = Evolution._estimate_modularize_metrics(inc_h, dead_h, pair_det=True)
            inc_l, cand_l, active_added = Evolution._estimate_modularize_metrics(inc_h, active_h, pair_det=True)
            self.assertEqual(dead_added, 0)
            self.assertEqual(active_added, 1)
            self.assertGreater(inc_l or 0, 500)
            self.assertLess(cand_l or 9999, inc_l or 0)

    def test_select_winning_adoption_near_tie_prefers_verified_active_modules(self) -> None:
        # Within tight near-tie (|0.0205 - 0.0200| = 0.0005 <= 0.001): prefer active modules!
        cand_plain = ({"adopted": True, "reason": "improved", "delta": 0.0205}, {"name": "a"})
        cand_mod = (
            {"adopted": True, "reason": "improved", "delta": 0.0200, "verified_predictor_modules_added": 1},
            {"name": "b"},
        )
        _, winner = select_winning_adoption([cand_plain, cand_mod])
        self.assertEqual(winner["name"], "b")
        _, winner_rev = select_winning_adoption([cand_mod, cand_plain])
        self.assertEqual(winner_rev["name"], "b")

        # Outside tight near-tie (0.0220 vs 0.0200 -> diff 0.002 > 0.001): higher score wins!
        cand_clear = ({"adopted": True, "reason": "improved", "delta": 0.0220}, {"name": "a"})
        _, winner_clear = select_winning_adoption([cand_clear, cand_mod])
        self.assertEqual(winner_clear["name"], "a")

        # Rank precedence preserved: improved (rank 4) ALWAYS beats pareto_modularize (rank 1)
        cand_pm = (
            {"adopted": True, "reason": "pareto_modularize", "delta": 0.0, "verified_predictor_modules_added": 2},
            {"name": "c"},
        )
        _, winner_rank = select_winning_adoption([cand_pm, cand_plain])
        self.assertEqual(winner_rank["name"], "a")

    def test_beam_and_pareto_2_candidate_modular_capability_charter_preserves_fast_track(self) -> None:
        # Beam charters for candidates=2, fast_track_active=True, predictor>=500L & modules==0
        charters = assign_beam_branch_charters(
            2,
            fast_track_active=True,
            incumbent_predictor_lines=560,
            incumbent_module_count=0,
        )
        self.assertEqual(len(charters), 2)
        self.assertEqual(charters[1]["dimension"], "modular_capability")
        self.assertTrue(charters[1]["modular_capability"])
        self.assertTrue(charters[1]["preserves_fast_track"])
        self.assertIn("scaffold_module", charters[1]["markdown"])
        self.assertIn('scope="predictor"', charters[1]["markdown"])
        self.assertIn("contract_test.py", charters[1]["markdown"])

        # Also triggers at >=800L with plateau / growing monolith even if modules>=1
        charters_plat = assign_beam_branch_charters(
            2,
            fast_track_active=True,
            incumbent_predictor_lines=850,
            incumbent_module_count=1,
            stagnant_rounds=1,
        )
        self.assertEqual(charters_plat[1]["dimension"], "modular_capability")

        # Does NOT trigger for small predictor.py (< 500L)
        charters_small = assign_beam_branch_charters(
            2,
            fast_track_active=True,
            incumbent_predictor_lines=220,
            incumbent_module_count=0,
        )
        self.assertNotEqual(charters_small[1]["dimension"], "modular_capability")

        # Pareto operator_schedule_section fixes dead names[2:] bug for candidates=2!
        sched_2 = operator_schedule_section(
            ["a", "b"],
            generation=3,
            is_seed_start=False,
            fast_track_active=True,
            incumbent_predictor_lines=620,
            incumbent_module_count=0,
        )
        self.assertIn("modular_capability", sched_2)
        self.assertIn("候选 `b`", sched_2)
        self.assertIn("scaffold_module", sched_2)
        self.assertIn('scope="predictor"', sched_2)
        self.assertIn("contract_test.py", sched_2)

    def test_force_template_only_copy_and_brief_explicitly_allow_predictor_modules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, b1 = _build_evolver_tools(root, names=("a",), force_template_only=True)
            # Disallowed shell edit in skills/ -> error message explicitly mentions scope="predictor" modules/<id>/
            cand_a = tools.work / "candidates" / "a"
            (cand_a / "template" / "predictor.py").write_text(
                _make_min_predictor_src(bias=0.123), encoding="utf-8"
            )
            (cand_a / "skills" / "bad_skill").mkdir(parents=True, exist_ok=True)
            (cand_a / "skills" / "bad_skill" / "SKILL.md").write_text("# Extra skill\n", encoding="utf-8")
            ok_rep = {
                b1.task.id: {
                    "status": "ok", "score": 0.25, "coverage": 1.0,
                    "fit_seconds": 0.05, "seconds": 0.1, "errors": [], "cells": [], "origins": 20,
                }
            }
            with (
                patch.object(tools, "_judge_template", return_value=ok_rep),
                patch.object(tools, "incumbent_smoke", return_value=ok_rep),
                patch(
                    "ecogym.evolution.evolver.run_schema_renaming_invariance_probe",
                    return_value={"checked": True, "passed": True, "max_abs_diff": 0.0},
                ),
            ):
                res = tools.check_candidate("a")
            self.assertFalse(res["ok"])
            joined = "\n".join(res.get("problems") or ())
            self.assertIn("template/", joined)
            self.assertIn('scope="predictor"', joined)
            self.assertIn("modules/<id>/", joined)

            # brief() under force_template_only=True explicitly names scope="predictor" modules/<id>/
            suite = SuiteSpec(
                id="v41.ft@1",
                title="V41 FT",
                train=(b1.task.id,),
                holdout=(),
                gates=SuiteGates(min_delta=0.005),
            )
            md = brief(
                generation=1,
                suite=suite,
                tasks=[b1.task],
                benches={b1.task.id: b1},
                names=("a", "b"),
                repeats=2,
                episode_minutes=20.0,
                episode_tokens=500_000,
                model=None,
                incumbent=resolve("seed"),
                limits=Limits(),
                forbidden=(),
                minutes=30.0,
                tokens=2_000_000,
                deadline=clock.now() + 1800.0,
                force_template_only=True,
            )
            self.assertIn('scope="predictor"', md)
            self.assertIn("modules/<id>/", md)
            self.assertIn("15%", md)
            self.assertLessEqual(len(md), 10_000)

    def test_single_file_maintainability_gate_blocks_monolith_inflation_and_allows_extraction(self) -> None:
        self.assertEqual(PREDICTOR_MONOLITH_MAINTAINABILITY_LINES, 1000)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = resolve("seed")
            inc_dir = root / "inc_big"
            shutil.copytree(seed.root, inc_dir)
            (inc_dir / "template" / "predictor.py").write_text(
                _make_min_predictor_src(extra_lines=1040), encoding="utf-8"
            )
            # Case 1: +25L net growth with 0 modules and 0 ecotk extraction -> BLOCKED!
            cand_grow = root / "cand_grow"
            shutil.copytree(inc_dir, cand_grow)
            (cand_grow / "template" / "predictor.py").write_text(
                _make_min_predictor_src(extra_lines=1065), encoding="utf-8"
            )
            prob_grow = _monolith_maintainability_problem(cand_grow, inc_dir)
            self.assertIsNotNone(prob_grow)
            assert prob_grow is not None
            self.assertIn("monolith_maintainability_gate", prob_grow)
            self.assertIn("scaffold_module", prob_grow)

            # Case 2: Shrink or in-place fix (<= inc_lines) -> ALLOWED!
            cand_shrink = root / "cand_shrink"
            shutil.copytree(inc_dir, cand_shrink)
            (cand_shrink / "template" / "predictor.py").write_text(
                _make_min_predictor_src(extra_lines=1020), encoding="utf-8"
            )
            self.assertIsNone(_monolith_maintainability_problem(cand_shrink, inc_dir))

            # Case 3: Adds +LOC AND introduces a verified modules/<id>/ -> ALLOWED!
            cand_mod = root / "cand_mod"
            shutil.copytree(cand_grow, cand_mod)
            _write_valid_predictor_module(cand_mod, "drift_guard")
            self.assertIsNone(_monolith_maintainability_problem(cand_mod, inc_dir))

            # Case 4: Adds +LOC AND extracts helper to template/ecotk/ -> ALLOWED!
            cand_ecotk = root / "cand_ecotk"
            shutil.copytree(cand_grow, cand_ecotk)
            (cand_ecotk / "template" / "ecotk").mkdir(parents=True, exist_ok=True)
            (cand_ecotk / "template" / "ecotk" / "custom_ops.py").write_text(
                "def helper(x):\n    return x\n", encoding="utf-8"
            )
            self.assertIsNone(_monolith_maintainability_problem(cand_ecotk, inc_dir))

            # Case 5: Incumbent already has >=1 modules/ -> ALLOWED!
            inc_has_mod = root / "inc_has_mod"
            shutil.copytree(inc_dir, inc_has_mod)
            _write_valid_predictor_module(inc_has_mod, "existing_mod")
            self.assertIsNone(_monolith_maintainability_problem(cand_grow, inc_has_mod))


class TestV41P11RelayShrinkageAndFastTrackProtection(unittest.TestCase):
    """V41-P1-1: Empirical SE uncertainty shrinkage, zero voi_shift bonus for prose/memory-only edits,
    fast_track protection under limit=1 without inflating agent budget, and pure memory-only rejection."""

    def test_merge_split_lane_se_shrinkage_and_no_voi_shift_for_prose_only(self) -> None:
        # Exact R6 Lake1 G4 S2 replay: deterministic zero-loss FT (+0.0066) vs noisy 1-rep 5-line
        # memory/lessons.md agent edit (+0.0104, deltas=[+0.018, +0.017, +0.0164, -0.0098]).
        ft_row = {
            "name": "g4r2c",
            "eval_lane": "fast_track",
            "paired": 4,
            "total_tasks": 4,
            "beats_incumbent": True,
            "feasible": True,
            "robust_delta": 0.0066,
            "mean_delta": 0.0066,
            "min_delta": 0.0,
            "mean_score": 0.085,
            "win_rate": 0.5,
        }
        noisy_prose_agent = {
            "name": "g4r2a",
            "eval_lane": "agent",
            "paired": 4,
            "total_tasks": 4,
            "beats_incumbent": True,
            "feasible": True,
            "robust_delta": 0.0104,
            "mean_delta": 0.0104,
            "min_delta": -0.0098,
            "mean_score": 0.081,
            "win_rate": 0.75,
            "candidate_replicates": 1,
            "changes": [{"path": "memory/lessons.md", "status": "modified", "added": 5, "removed": 0}],
            "task_deltas": [
                {"task": "t0", "delta": 0.0180},
                {"task": "t1", "delta": 0.0170},
                {"task": "t2", "delta": 0.0164},
                {"task": "t3", "delta": -0.0098},
            ],
        }
        self.assertTrue(is_prose_or_memory_only_candidate(noisy_prose_agent))
        shrunk, se = shrink_stochastic_lane_delta(
            0.0104, task_deltas=noisy_prose_agent["task_deltas"], replicates=1
        )
        self.assertGreater(se, 0.006)
        self.assertLess(shrunk or 1.0, 0.0066)

        merged = _merge_split_lane_rankings(
            [ft_row],
            [noisy_prose_agent],
            constraints_active=True,
            incumbent_voi_offset=0.02,  # Must NOT boost pure prose/memory-only edit!
            protected_workflow_slot=True,
        )
        self.assertEqual(merged[0]["name"], "g4r2c")

        # Also test explicit template_delta == 0.0 suppresses voi_shift bonus
        zero_tpl_agent = {
            **noisy_prose_agent,
            "name": "zero_tpl_ag",
            "changes": [{"path": "instructions.md", "status": "modified"}],
            "template_delta": 0.0,
            "agent_voi_lift": 0.02,
        }
        self.assertTrue(is_prose_or_memory_only_candidate(zero_tpl_agent))
        merged_z = _merge_split_lane_rankings(
            [ft_row],
            [zero_tpl_agent],
            constraints_active=True,
            incumbent_voi_offset=0.03,
        )
        self.assertEqual(merged_z[0]["name"], "g4r2c")

        # Genuine consistent low-variance structural agent win (+0.030 across all 4 tasks) beats +0.0066 FT!
        strong_agent = {
            "name": "strong_ag",
            "eval_lane": "agent",
            "paired": 4,
            "total_tasks": 4,
            "beats_incumbent": True,
            "feasible": True,
            "robust_delta": 0.030,
            "mean_delta": 0.030,
            "min_delta": 0.028,
            "mean_score": 0.110,
            "win_rate": 1.0,
            "candidate_replicates": 1,
            "changes": [
                {"path": "template/predictor.py", "status": "modified"},
                {"path": "skills/diag/SKILL.md", "status": "added"},
            ],
            "task_deltas": [
                {"task": "t0", "delta": 0.031},
                {"task": "t1", "delta": 0.029},
                {"task": "t2", "delta": 0.032},
                {"task": "t3", "delta": 0.028},
            ],
        }
        self.assertFalse(is_prose_or_memory_only_candidate(strong_agent))
        merged_s = _merge_split_lane_rankings(
            [ft_row],
            [strong_agent],
            constraints_active=True,
            incumbent_voi_offset=0.01,
        )
        self.assertEqual(merged_s[0]["name"], "strong_ag")

    def test_select_finalists_se_shrinkage_and_limit1_fast_track_protection(self) -> None:
        # 1) Noisy 1-rep agent vs clean zero-regression FT under limit=1 -> FT wins slot #1 directly!
        stage_noisy = [
            {
                "stage": 1,
                "tasks": ["t0", "t1", "t2", "t3"],
                "candidates": [
                    {
                        "name": "g4r2a",
                        "digest": "dig_prose",
                        "behavior": "beh_prose",
                        "template_only": False,
                        "changes": [{"path": "memory/lessons.md", "status": "modified"}],
                    },
                    {
                        "name": "g4r2c",
                        "digest": "dig_ft",
                        "behavior": "beh_ft",
                        "template_only": True,
                        "changes": [{"path": "template/predictor.py", "status": "modified"}],
                    },
                ],
                "ranking": [
                    {
                        "name": "g4r2a",
                        "eval_lane": "agent",
                        "paired": 4,
                        "total_tasks": 4,
                        "better": 3,
                        "mean_delta": 0.0104,
                        "hl_delta": 0.0104,
                        "robust_delta": 0.0104,
                        "min_delta": -0.0098,
                        "beats_incumbent": True,
                        "feasible": True,
                        "candidate_replicates": 1,
                        "task_deltas": [
                            {"task": "t0", "candidate": 0.098, "incumbent": 0.080, "delta": 0.0180},
                            {"task": "t1", "candidate": 0.097, "incumbent": 0.080, "delta": 0.0170},
                            {"task": "t2", "candidate": 0.0964, "incumbent": 0.080, "delta": 0.0164},
                            {"task": "t3", "candidate": 0.0702, "incumbent": 0.080, "delta": -0.0098},
                        ],
                    },
                    {
                        "name": "g4r2c",
                        "eval_lane": "fast_track",
                        "paired": 4,
                        "total_tasks": 4,
                        "better": 2,
                        "mean_delta": 0.0066,
                        "hl_delta": 0.0066,
                        "robust_delta": 0.0066,
                        "min_delta": 0.0,
                        "beats_incumbent": True,
                        "feasible": True,
                        "task_deltas": [
                            {"task": "t0", "candidate": 0.0932, "incumbent": 0.080, "delta": 0.0132},
                            {"task": "t1", "candidate": 0.0932, "incumbent": 0.080, "delta": 0.0132},
                            {"task": "t2", "candidate": 0.0800, "incumbent": 0.080, "delta": 0.0},
                            {"task": "t3", "candidate": 0.0800, "incumbent": 0.080, "delta": 0.0},
                        ],
                    },
                ],
                "episodes": [],
            }
        ]
        sel_noisy = select_finalists(stage_noisy, limit=1)
        self.assertEqual(len(sel_noisy), 1)
        self.assertEqual(sel_noisy[0]["digest"], "dig_ft")

        # 2) Strong consistent agent (+0.030) wins slot #1 under limit=1, while feasible zero-regression
        #    FT winner (+0.0066) is preserved via protected_fast_track_finalists (zero agent budget)!
        stage_strong = [
            {
                "stage": 1,
                "tasks": ["t0", "t1", "t2", "t3"],
                "candidates": [
                    {
                        "name": "ag_win",
                        "digest": "dig_ag",
                        "behavior": "beh_ag",
                        "template_only": False,
                        "changes": [{"path": "template/predictor.py"}, {"path": "skills/s/SKILL.md"}],
                    },
                    {
                        "name": "ft_win",
                        "digest": "dig_ft",
                        "behavior": "beh_ft",
                        "template_only": True,
                        "changes": [{"path": "template/predictor.py"}],
                    },
                ],
                "ranking": [
                    {
                        "name": "ag_win",
                        "eval_lane": "agent",
                        "paired": 4,
                        "total_tasks": 4,
                        "better": 4,
                        "mean_delta": 0.030,
                        "hl_delta": 0.030,
                        "robust_delta": 0.030,
                        "min_delta": 0.028,
                        "beats_incumbent": True,
                        "feasible": True,
                        "candidate_replicates": 1,
                        "task_deltas": [
                            {"task": "t0", "candidate": 0.111, "incumbent": 0.080, "delta": 0.031},
                            {"task": "t1", "candidate": 0.109, "incumbent": 0.080, "delta": 0.029},
                            {"task": "t2", "candidate": 0.112, "incumbent": 0.080, "delta": 0.032},
                            {"task": "t3", "candidate": 0.108, "incumbent": 0.080, "delta": 0.028},
                        ],
                    },
                    {
                        "name": "ft_win",
                        "eval_lane": "fast_track",
                        "paired": 4,
                        "total_tasks": 4,
                        "better": 4,
                        "mean_delta": 0.008,
                        "hl_delta": 0.008,
                        "robust_delta": 0.008,
                        "min_delta": 0.005,
                        "beats_incumbent": True,
                        "feasible": True,
                        "task_deltas": [
                            {"task": "t0", "candidate": 0.088, "incumbent": 0.080, "delta": 0.008},
                            {"task": "t1", "candidate": 0.088, "incumbent": 0.080, "delta": 0.008},
                            {"task": "t2", "candidate": 0.091, "incumbent": 0.080, "delta": 0.011},
                            {"task": "t3", "candidate": 0.085, "incumbent": 0.080, "delta": 0.005},
                        ],
                    },
                ],
                "episodes": [],
            }
        ]
        sel_prot = select_finalists(stage_strong, limit=1)
        self.assertEqual(len(sel_prot), 1)
        self.assertEqual(sel_prot[0]["digest"], "dig_ag")
        self.assertEqual(len(sel_prot.protected_fast_track_finalists), 1)
        ft_comp = sel_prot.protected_fast_track_finalists[0]
        self.assertEqual(ft_comp["digest"], "dig_ft")
        self.assertTrue(ft_comp["fast_track_only_gate"])

        sel_both = select_finalists(stage_strong, limit=1, include_protected_fast_track=True)
        self.assertEqual([c["digest"] for c in sel_both], ["dig_ag", "dig_ft"])

    def test_round_evaluates_protected_fast_track_companion_without_extra_agent_episodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            benches = [
                synthetic_bench(
                    synthetic_task(id=f"syn:t{i}", dataset="g0"),
                    frame=synthetic_frame(days=25, seed=20 + i),
                )
                for i in range(4)
            ]
            tasks = [b.task for b in benches]
            suite = SimpleNamespace(
                id="syn_ft_comp",
                title="syn_ft_comp",
                train=[t.id for t in tasks],
                holdout=[],
                digest="sd_ft_comp",
                gates=SuiteGates(min_delta=0.005, confidence=0.90, task_cap=0.03),
                tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            seed = resolve("seed")
            ag_dir = root / "ag_cand"
            shutil.copytree(seed.root, ag_dir)
            (ag_dir / "instructions.md").write_text("# Workflow update\n", encoding="utf-8")
            ag_h = Harness.load(ag_dir)

            ft_dir = root / "ft_cand"
            shutil.copytree(seed.root, ft_dir)
            (ft_dir / "template" / "predictor.py").write_text(
                _make_min_predictor_src(bias=0.5), encoding="utf-8"
            )
            ft_h = Harness.load(ft_dir)

            cfg = EvolveConfig(suite="syn_ft_comp", generations=2, repeats=1, candidates=1, relay_stages=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.benches = {b.task.id: b for b in benches}

            agent_jobs_seen: list[tuple[str, str | None]] = []
            ft_jobs_seen: list[tuple[str, str | None]] = []

            def _fake_episodes(_run_id, _gen, jobs, _snap, _pid, **_kw):
                out = []
                for h, role, cname in jobs:
                    agent_jobs_seen.append((role, cname))
                    for b in benches:
                        st = b.stage("model_selection")
                        # Incumbent 0.20, agent candidate regresses slightly to 0.195 (does NOT adopt)
                        sc = 0.20 if role == "incumbent" else 0.195
                        ev = _make_eval(st, sc, seed_num=100 if role == "incumbent" else 101)
                        ep_id = f"ep:{role}:{cname or 'inc'}:{b.task.id}"
                        evo._evaluations[ep_id] = ev
                        out.append({
                            "episode": ep_id, "task": b.task.id, "harness": h.digest, "role": role,
                            "candidate": cname, "replicate": 0, "status": "finished", "score": float(ev.score()),
                            "score_status": "ok", "predictions": str(root / f"{ep_id}.npz"),
                            "predictions_digest": digest({"ep": ep_id}),
                        })
                return out

            def _fake_ft(_run_id, _gen, jobs, _snap, _pid, **_kw):
                out = []
                for h, role, cname in jobs:
                    ft_jobs_seen.append((role, cname))
                    for b in benches:
                        st = b.stage("model_selection")
                        # Deterministic FT candidate clearly beats incumbent: 0.20 -> 0.26!
                        sc = 0.20 if role == "incumbent" else 0.26
                        ev = _make_eval(st, sc, seed_num=200 if role == "incumbent" else 201)
                        ep_id = f"fast:{role}:{cname or 'inc'}:{b.task.id}"
                        evo._evaluations[ep_id] = ev
                        out.append({
                            "episode": ep_id, "task": b.task.id, "harness": h.digest, "role": role,
                            "candidate": cname, "replicate": 0, "status": "finished", "score": float(ev.score()),
                            "score_status": "ok", "fast_track": True, "predictions": str(root / f"{ep_id}.npz"),
                            "predictions_digest": digest({"ep": ep_id}),
                        })
                return out

            promoted_mixed = [
                {"name": "a", "digest": ag_h.digest, "harness": ag_h, "template_only": False},
                {
                    "name": "b",
                    "digest": ft_h.digest,
                    "harness": ft_h,
                    "template_only": True,
                    "fast_track_only_gate": True,
                },
            ]
            run_id = "evo:test_ft_comp"
            evo._log(run_id, "evolve_started", {
                "schema": "ecogym.run/1", "suite": suite.id, "seed": {"digest": seed.digest, "name": "seed"},
                "config": {"generations": 2, "repeats": 1, "candidates": 1},
            })
            state = State(
                generation=1,
                incumbent=seed.digest,
                tried={seed.digest},
                frontier=({"digest": seed.digest, "label": "seed", "generation": 0, "role": "incumbent"},),
            )
            with (
                patch.object(evo, "_measurement", return_value="meas1"),
                patch.object(evo, "_relay_propose", return_value=promoted_mixed),
                patch.object(evo, "_episodes", side_effect=_fake_episodes),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                patch.object(evo, "_record_template_attribution"),
                patch.object(evo, "_record_round_playbook"),
                patch.object(evo, "_check_adoptions"),
            ):
                evo._round(run_id, evo.view(run_id), state)

            # Agent episodes NEVER ran candidate "b" (zero agent-budget inflation!)
            self.assertEqual(agent_jobs_seen, [("incumbent", None), ("candidate", "a")])
            # Fast-track companion "b" ran deterministically and got adopted cleanly!
            self.assertEqual(ft_jobs_seen, [("incumbent", None), ("candidate", "b")])
            final_view = evo.view(run_id)
            self.assertEqual(final_view["incumbent"], ft_h.digest)

    def test_check_candidate_rejects_pure_memory_lessons_only_when_weak_or_ft_sibling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, b1 = _build_evolver_tools(root, names=("a", "b"), fast_track_active=False)
            cand_a = tools.work / "candidates" / "a"
            (cand_a / "memory").mkdir(parents=True, exist_ok=True)
            (cand_a / "memory" / "lessons.md").write_text("- 5-line prose note only.\n", encoding="utf-8")

            weak_inc_rep = {
                b1.task.id: {
                    "status": "ok", "score": 0.08, "coverage": 1.0,
                    "fit_seconds": 0.05, "seconds": 0.1, "errors": [], "cells": [], "origins": 20,
                }
            }
            with patch.object(tools, "incumbent_smoke", return_value=weak_inc_rep):
                res_weak = tools.check_candidate("a")
            self.assertFalse(res_weak["ok"])
            self.assertTrue(
                any("pure_memory_only_rejected" in p for p in res_weak.get("problems") or ()),
                res_weak,
            )

            # Strong incumbent (>= 0.15), BUT sibling b edited template/ -> REJECTED!
            cand_b = tools.work / "candidates" / "b"
            (cand_b / "template" / "predictor.py").write_text(
                _make_min_predictor_src(bias=0.321), encoding="utf-8"
            )
            strong_inc_rep = {
                b1.task.id: {
                    "status": "ok", "score": 0.25, "coverage": 1.0,
                    "fit_seconds": 0.05, "seconds": 0.1, "errors": [], "cells": [], "origins": 20,
                }
            }
            with patch.object(tools, "incumbent_smoke", return_value=strong_inc_rep):
                res_sib = tools.check_candidate("a")
            self.assertFalse(res_sib["ok"])
            self.assertTrue(
                any("pure_memory_only_rejected" in p for p in res_sib.get("problems") or ()),
                res_sib,
            )

            # Editing template/predictor.py + bounded memory/lessons.md is STILL allowed (trivial_doc_edit parity)!
            (cand_a / "template" / "predictor.py").write_text(
                _make_min_predictor_src(bias=0.654), encoding="utf-8"
            )
            cand_rep = {
                b1.task.id: {
                    "status": "ok", "score": 0.27, "coverage": 1.0, "forecast_digest": "fc_a",
                    "fit_seconds": 0.05, "seconds": 0.1, "errors": [], "cells": [], "origins": 20,
                }
            }
            with (
                patch.object(tools, "_judge_template", return_value=cand_rep),
                patch.object(tools, "incumbent_smoke", return_value=strong_inc_rep),
                patch(
                    "ecogym.evolution.evolver.run_schema_renaming_invariance_probe",
                    return_value={"checked": True, "passed": True, "max_abs_diff": 0.0},
                ),
            ):
                res_both = tools.check_candidate("a")
            self.assertTrue(res_both["ok"], res_both)


class TestV41P12SchemaRenamingInvarianceTimeoutScaling(unittest.TestCase):
    """V41-P1-2: Invariance probe timeout defaults to 45s, scales with limits.fit_seconds up to 60s,
    and distinguishes runtime overhead timeout from schema-hardcoding divergence."""

    def test_resolve_invariance_probe_timeout_scales_with_limits(self) -> None:
        self.assertEqual(INVARIANCE_PROBE_DEFAULT_TIMEOUT_SECONDS, 45.0)
        self.assertEqual(INVARIANCE_PROBE_MAX_TIMEOUT_SECONDS, 60.0)
        self.assertEqual(resolve_invariance_probe_timeout(None), 45.0)
        self.assertEqual(resolve_invariance_probe_timeout(Limits(fit_seconds=30.0)), 45.0)
        self.assertEqual(resolve_invariance_probe_timeout(Limits(fit_seconds=100.0)), 50.0)
        self.assertEqual(resolve_invariance_probe_timeout(Limits(fit_seconds=180.0)), 60.0)
        self.assertEqual(resolve_invariance_probe_timeout({"fit_seconds": 110.0}), 55.0)
        self.assertEqual(resolve_invariance_probe_timeout(Limits(fit_seconds=120.0), timeout_seconds=3.5), 3.5)

    def test_invariance_probe_timeout_returns_structured_runtime_overhead_payload(self) -> None:
        rt = discover_runtime()
        if rt is None or not getattr(rt, "python", None):
            self.skipTest("sandbox runtime unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            prog_dir = Path(tmp) / "prog"
            prog_dir.mkdir()
            (prog_dir / "predictor.py").write_text(
                "import time\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        time.sleep(4.0)\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            res = run_schema_renaming_invariance_probe(prog_dir, rt, timeout_seconds=1.0)
        self.assertTrue(res["checked"])
        self.assertFalse(res["passed"])
        self.assertEqual(res["reason"], "timeout")
        self.assertEqual(res["timeout_category"], "runtime_overhead_not_schema_divergence")
        self.assertEqual(res["timeout_seconds"], 1.0)
        self.assertIn("predict()", str(res["error"]))
        self.assertIn("n_estimators", str(res["error"]))
        self.assertIn("NOT a schema-hardcoding", str(res["error"]))
        self.assertIn("n_estimators", str(res.get("remediation_hint") or ""))

    def test_evolver_threads_scaled_timeout_and_distinguishes_timeout_message(self) -> None:
        rt = discover_runtime()
        if rt is None or not getattr(rt, "python", None):
            self.skipTest("sandbox runtime unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, b1 = _build_evolver_tools(
                root,
                names=("a",),
                limits=Limits(fit_seconds=110.0, forecast_seconds=15.0, total_seconds=300.0),
                runtime=rt,
            )
            cand_a = tools.work / "candidates" / "a"
            (cand_a / "template" / "predictor.py").write_text(
                _make_min_predictor_src(bias=0.77), encoding="utf-8"
            )
            seen_kwargs: dict[str, object] = {}

            def _fake_inv_probe(_dir, _rt, **kw):
                seen_kwargs.update(kw)
                return {
                    "checked": True,
                    "passed": False,
                    "max_abs_diff": None,
                    "reason": "timeout",
                    "timeout_seconds": kw.get("timeout_seconds"),
                    "timeout_category": "runtime_overhead_not_schema_divergence",
                    "error": "timed out",
                }

            ok_rep = {
                b1.task.id: {
                    "status": "ok", "score": 0.25, "coverage": 1.0, "forecast_digest": "fc_to",
                    "fit_seconds": 0.05, "seconds": 0.1, "errors": [], "cells": [], "origins": 20,
                }
            }
            with (
                patch.object(tools, "_judge_template", return_value=ok_rep),
                patch.object(tools, "incumbent_smoke", return_value=ok_rep),
                patch("ecogym.evolution.evolver.run_schema_renaming_invariance_probe", side_effect=_fake_inv_probe),
            ):
                res = tools.check_candidate("a")
            self.assertEqual(seen_kwargs.get("timeout_seconds"), 55.0)
            self.assertFalse(res["ok"])
            joined = "\n".join(res.get("problems") or ())
            self.assertIn("timeout=55s", joined)
            self.assertIn("并非列名硬编码偏移", joined)
            self.assertIn("n_estimators", joined)


class TestV41P21RecurringProbeTriageAndSparseCollapseCushion(unittest.TestCase):
    """V41-P2-1: Cross-task recurring failed-probe root-cause triage (>=50%) and bounded small-n
    sparse-site collapse cushion with strict hard blocks on explosive (< -0.15) or large-n collapse."""

    def test_triage_surfaces_recurring_failed_probes_at_50pct_in_fast_track_and_agent_modes(self) -> None:
        inc_dig = "dig_inc_p21"
        ft_eps = []
        for i in range(8):
            failed = []
            if i < 7:
                failed.append("probe_dir_coupling")
            if i < 4:
                failed.append("probe_monotonic_step")
            if i < 3:
                failed.append("probe_rare_edge")
            ft_eps.append({
                "episode": f"fast:g4:t{i}",
                "task": f"site:t{i}",
                "harness": inc_dig,
                "role": "candidate",
                "status": "finished",
                "score": 0.25,
                "score_status": "ok",
                "fast_track": True,
                "probes": {
                    "probe_status": "failed" if failed else "passed",
                    "probe_pass_rate": 0.75 if failed else 1.0,
                    "failed_probes": failed,
                },
            })
        view = {
            "incumbent": inc_dig,
            "seed": {"digest": "dig_seed"},
            "rounds": [
                {
                    "generation": 4,
                    "finished": True,
                    "fast_track": True,
                    "episodes": ft_eps,
                    "candidates": [],
                }
            ],
        }
        summary = collect_recurring_failed_probes(view, {})
        self.assertEqual(summary["total_tasks"], 8)
        probes_found = [row["probe"] for row in summary["recurring"]]
        self.assertEqual(probes_found, ["probe_dir_coupling", "probe_monotonic_step"])
        self.assertEqual(summary["recurring"][0]["failed_tasks"], 7)
        self.assertEqual(summary["recurring"][1]["failed_tasks"], 4)

        # Fast-track-only triage (scored_items empty!) STILL surfaces the recurring failed-probe section!
        md_ft = triage(view, {}, {inc_dig: "g4a"})
        self.assertIn("Recurring Failed Probes", md_ft)
        self.assertIn("probe_dir_coupling", md_ft)
        self.assertIn("probe_monotonic_step", md_ft)
        self.assertNotIn("probe_rare_edge", md_ft)

        # Agent-scored mode also surfaces it cleanly!
        view_ag = {
            "incumbent": inc_dig,
            "seed": {"digest": "dig_seed"},
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "episodes": [
                        {
                            "episode": f"ep:g1:t{i}",
                            "task": f"site:t{i}",
                            "harness": inc_dig,
                            "status": "finished",
                            "score": 0.20,
                            "score_status": "ok",
                            "probes": {
                                "probe_status": "failed" if i < 3 else "passed",
                                "probe_pass_rate": 0.75 if i < 3 else 1.0,
                                "failed_probes": ["probe_sys_bias"] if i < 3 else [],
                            },
                        }
                        for i in range(4)
                    ],
                    "candidates": [],
                }
            ],
        }
        records_ag = {
            f"ep:g1:t{i}": {
                "episode": f"ep:g1:t{i}",
                "task_id": f"site:t{i}",
                "scored": {"score": 0.20, "cells": []},
                "finished": {},
                "submissions": [{"id": 1}],
                "start": {"local": {"score": 0.15}},
            }
            for i in range(4)
        }
        md_ag = triage(view_ag, records_ag, {inc_dig: "g1a"})
        self.assertIn("Recurring Failed Probes", md_ag)
        self.assertIn("probe_sys_bias", md_ag)
        self.assertIn("3 / 4", md_ag)

    def test_sparse_site_small_n_collapse_cushion_and_strict_hard_blocks(self) -> None:
        self.assertEqual(LOCAL_TASK_COLLAPSE_FLOOR, -0.05)
        ref = {
            "t_dense": {"status": "ok", "score": 0.02},
            "t_sparse": {"status": "ok", "score": 0.0},
            "t_good": {"status": "ok", "score": 0.02},
        }
        # 1) Sparse task (n=30 < 60, score=-0.055) with strictly positive suite mean delta (+0.045) -> CUSHIONED!
        reps_cush = {
            "t_dense": {"status": "ok", "score": 0.10, "origins": 200, "cells": []},
            "t_sparse": {"status": "ok", "score": -0.055, "origins": 30, "cells": []},
            "t_good": {"status": "ok", "score": 0.13, "origins": 200, "cells": []},
        }
        v_cush = _run_local_collapse_check(reps_cush, ref)
        self.assertFalse(v_cush.has_blocking_collapse)
        self.assertEqual(len(v_cush.sparse_cushioned_tasks), 1)
        self.assertEqual(v_cush.sparse_cushioned_tasks[0]["task"], "t_sparse")

        # 2) Sparse task where calendar origins=100 but cell eligible=25 -> recognized as sparse and CUSHIONED!
        reps_cell_sparse = {
            "t_dense": {"status": "ok", "score": 0.10, "origins": 200, "cells": []},
            "t_sparse": {
                "status": "ok",
                "score": -0.060,
                "origins": 100,
                "cells": [{"cell": "y@1", "skill": -0.060, "n": 25, "eligible": 25}],
            },
            "t_good": {"status": "ok", "score": 0.13, "origins": 200, "cells": []},
        }
        v_cell_sparse = check_local_collapse(reps_cell_sparse, ref)
        self.assertFalse(v_cell_sparse.has_blocking_collapse)
        self.assertEqual(len(v_cell_sparse.sparse_cushioned_tasks), 1)

        # 3) Large-n standard task (origins=120 >= 60, score=-0.055) -> HARD BLOCKED even with positive suite!
        reps_large_n = {
            "t_dense": {"status": "ok", "score": -0.055, "origins": 120, "cells": []},
            "t_sparse": {"status": "ok", "score": 0.10, "origins": 30, "cells": []},
            "t_good": {"status": "ok", "score": 0.20, "origins": 200, "cells": []},
        }
        v_large = _run_local_collapse_check(reps_large_n, ref)
        self.assertTrue(v_large.has_blocking_collapse)
        self.assertEqual([t["task"] for t in v_large.collapsed_tasks], ["t_dense"])

        # 4) Sparse task when suite mean delta <= 0 -> HARD BLOCKED!
        reps_neg_suite = {
            "t_dense": {"status": "ok", "score": 0.01, "origins": 200, "cells": []},
            "t_sparse": {"status": "ok", "score": -0.055, "origins": 30, "cells": []},
            "t_good": {"status": "ok", "score": 0.01, "origins": 200, "cells": []},
        }
        v_neg_suite = _run_local_collapse_check(reps_neg_suite, ref)
        self.assertTrue(v_neg_suite.has_blocking_collapse)
        self.assertEqual([t["task"] for t in v_neg_suite.collapsed_tasks], ["t_sparse"])

        # 5) Explosive/severe collapse < -0.15 on sparse task -> ALWAYS HARD BLOCKED!
        reps_explosive = {
            "t_dense": {"status": "ok", "score": 0.25, "origins": 200, "cells": []},
            "t_sparse": {"status": "ok", "score": -0.16, "origins": 15, "cells": []},
            "t_good": {"status": "ok", "score": 0.25, "origins": 200, "cells": []},
        }
        v_expl = _run_local_collapse_check(reps_explosive, ref)
        self.assertTrue(v_expl.has_blocking_collapse)
        self.assertEqual([t["task"] for t in v_expl.collapsed_tasks], ["t_sparse"])

    def test_v41_hardening_modules_only_not_prose_and_audit_rule_does_not_bypass_monolith_gate(self) -> None:
        # 1) A candidate that edits modules/<id>/ without touching template/ must NEVER be branded prose_only.
        row_mod = {
            "template_unchanged": True,
            "changes": [{"path": "modules/my_tool/impl.py", "added": 20, "removed": 0}],
        }
        self.assertFalse(is_prose_or_memory_only_candidate(row_mod))
        row_prose = {
            "template_unchanged": True,
            "changes": [{"path": "memory/lessons.md", "added": 5, "removed": 0}],
        }
        self.assertTrue(is_prose_or_memory_only_candidate(row_prose))

        # 2) Adding a non-predictor audit_rule module must NOT bypass the >1000L predictor.py maintainability gate.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = root / "inc"
            cand = root / "cand"
            (inc / "template").mkdir(parents=True)
            (cand / "template").mkdir(parents=True)
            (inc / "template" / "predictor.py").write_text("\n".join(["x = 1"] * 1050) + "\n", encoding="utf-8")
            (cand / "template" / "predictor.py").write_text("\n".join(["x = 1"] * 1100) + "\n", encoding="utf-8")
            _write_valid_predictor_module(cand, "dummy_audit")
            mt = cand / "modules" / "dummy_audit" / "module.toml"
            mt.write_text(
                mt.read_text(encoding="utf-8")
                .replace('scope = "predictor"', 'scope = "audit_rule"')
                .replace('kind = "transform"', 'kind = "audit_rule"'),
                encoding="utf-8",
            )
            prob = _monolith_maintainability_problem(cand, inc)
            self.assertIsNotNone(prob)
            assert prob is not None
            self.assertIn("monolith_maintainability_gate", prob)

        # 3) Evolution._candidate_record preserves modules_changed so relay never mislabels modules/-only edits.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            benches = [
                synthetic_bench(
                    synthetic_task(id=f"syn:m{i}", dataset="g0"),
                    frame=synthetic_frame(days=25, seed=30 + i),
                )
                for i in range(2)
            ]
            tasks = [b.task for b in benches]
            suite = SimpleNamespace(
                id="syn_mod_rec",
                title="syn_mod_rec",
                train=[t.id for t in tasks],
                holdout=[],
                digest="sd_mod_rec",
                gates=SuiteGates(min_delta=0.005, confidence=0.90, task_cap=0.03),
                tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            seed = resolve("seed")
            cand_dir = root / "mod_cand"
            shutil.copytree(seed.root, cand_dir)
            _write_valid_predictor_module(cand_dir, "helper_mod")
            cand_h = Harness.load(cand_dir)
            cfg = EvolveConfig(suite="syn_mod_rec", generations=2, repeats=1, candidates=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            body, _tpl_only = evo._candidate_record(
                1,
                seed,
                {
                    "name": "a",
                    "status": "proposed",
                    "digest": cand_h.digest,
                    "harness": cand_h,
                    "agent": {},
                    "changes": [{"path": "modules/helper_mod/impl.py", "patch": "+def f(): pass"}],
                    "modules_changed": True,
                    "problems": [],
                    "warnings": [],
                },
                seen=set(),
            )
            self.assertTrue(body.get("modules_changed"))


if __name__ == "__main__":
    unittest.main()
