"""Regression tests for the V16 deliverable audit fixes (CPU review + Batch A + Batch B)."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.catalog import dataset_spec, load_frame
from ecogym.domains import load_domains
from ecogym.domains.microcosm.control_loader import (
    B1_OOD_A_SEEN,
    B1_OOD_A_UNSEEN,
    B1_SEALED_COMMUNITIES,
    B2_OOD_A_SEEN,
    B2_OOD_A_UNSEEN,
    B2_SEALED_COMMUNITIES,
    check_microcosm_suite_physical_isolation,
    microcosm_dev_physical_wells,
    microcosm_episode_stage_wells,
    microcosm_sealed_physical_wells,
)
from ecogym.episodes import judge as judge_mod
from ecogym.episodes import search as search_mod
from ecogym.episodes.judge import (
    PRE_LOCAL_STAGE,
    Evaluation,
    Limits,
    calibration_pre_stage,
    extract_future_tensor,
)
from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.models import worker_main
from ecogym.episodes.tools import (
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    _healthy,
    apply_probe_non_regression_guard,
)
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Bench
from ecogym.evaluation.suite import (
    PARETO_TIE,
    PLATEAU_TASK_TOLERANCE,
    TaskPair,
    compare_suite,
    summarize_diagnostics,
)
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution import loop as loop_mod
from ecogym.evolution import relay as relay_mod
from ecogym.evolution import verify as verify_mod
from ecogym.evolution.evolver import EvolverTools
from ecogym.evolution.loop import (
    SCORED_STAGE,
    Evolution,
    EvolveConfig,
    _fast_track_eligible_candidates,
    _filter_degenerate_arm_entries,
    _is_trivial_doc_only_shell_edit,
    _should_retry_degenerate_episode,
)
from ecogym.evolution.pareto import clade_progress
from ecogym.harness import resolve as resolve_harness
from ecogym.kernel import clock
from ecogym.kernel.config import ConfigError
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.spec import task_spec
from ecogym.task.suite import SuiteGates, SuiteSpec, check_suite, suite_spec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_eval_scale(bench: Bench, stage: str, scale: float) -> Evaluation:
    st = bench.stage(stage)
    pred = st.baseline + scale * (st.observed - st.baseline)
    return Evaluation(Genome(f"s_{scale}"), st, pred, np.zeros(len(st.cells), dtype=int))


def _ok_rep(bench: Bench, ev: Evaluation) -> dict:
    cov = float(np.isfinite(ev.predicted).mean()) if ev.predicted.size else 0.0
    return {
        "status": "ok",
        "score": float(ev.score()),
        "interval": [float(ev.score()), float(ev.score())],
        "coverage": cov,
        "origins": int(ev.stage.time.size),
        "cells": [],
        "fit_seconds": 0.01,
        "seconds": 0.02,
        "errors": [],
        "stderr": "",
        "horizons": {int(h): float(ev.score()) for h in bench.task.horizons},
    }


class TestCPUReviewFixes(unittest.TestCase):
    """Items 1-6 from the CPU evolution review."""

    def test_item1_plateau_pareto_unlocks_eight_task_ties_with_credible_gain(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=90))
        gates = SuiteGates(min_delta=0.005, confidence=0.95, test="signed_rank", task_cap=0.03)
        # 8 tasks: 3 exact ties (0.0) + 5 gains including 1 credible gain >= min_delta, mean = 0.0021 <= 0.005
        deltas = [0.0, 0.0, 0.0, 0.006, 0.004, 0.003, 0.002, 0.002]
        inc = _make_eval_scale(bench, SCORED_STAGE, 0.20)
        pairs = [
            TaskPair(f"t{i}", (_make_eval_scale(bench, SCORED_STAGE, 0.20 + d),), (inc,))
            for i, d in enumerate(deltas)
        ]
        dec = compare_suite(pairs, gates, "item1", deterministic=True)
        self.assertEqual(dec.interval[0], 0.0)  # signed-rank CI lower bound is mathematically 0.0 with 3 ties
        self.assertTrue(dec.adopted, dec)
        self.assertEqual(dec.reason, "pareto_improvement")

        # Non-deterministic must NOT adopt
        dec_nd = compare_suite(pairs, gates, "item1_nd", deterministic=False)
        self.assertFalse(dec_nd.adopted)

        # Any task regressing beyond PARETO_TIE (-0.002) blocks strict_tie_pareto when interval[0] == 0.0
        deltas_reg = [-0.003, 0.0, 0.0, 0.008, 0.005, 0.003, 0.003, 0.003]
        pairs_reg = [
            TaskPair(f"t{i}", (_make_eval_scale(bench, SCORED_STAGE, 0.20 + d),), (inc,))
            for i, d in enumerate(deltas_reg)
        ]
        dec_reg = compare_suite(pairs_reg, gates, "item1_reg", deterministic=True)
        self.assertFalse(dec_reg.adopted, dec_reg)

        # Tiny dips inside PARETO_TIE (-0.0004 > -0.0005) making interval[0] < 0 with no task >= min_delta
        # must stay below_practical_delta deterministically across float/BLAS builds.
        deltas_tiny = [-0.0004, -0.0004, -0.0004, 0.003, 0.003, 0.003, 0.003, 0.003]
        pairs_tiny = [
            TaskPair(f"t{i}", (_make_eval_scale(bench, SCORED_STAGE, 0.20 + d),), (inc,))
            for i, d in enumerate(deltas_tiny)
        ]
        dec_tiny = compare_suite(pairs_tiny, gates, "item1_tiny", deterministic=True)
        self.assertLess(dec_tiny.interval[0], 0.0)
        self.assertFalse(dec_tiny.adopted, dec_tiny)
        self.assertEqual(dec_tiny.reason, "below_practical_delta")

    def test_item2_dead_ends_excludes_clean_positive_below_practical_delta_microstep(self) -> None:
        view = {
            "run_id": "inc",
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "da",
                            "status": "proposed",
                            "summary": "clean positive microstep",
                            "changes": [{"path": "template/predictor.py", "patch": "+alpha = 0.25\n+beta = 0.5\n"}],
                            "decision": {
                                "adopted": False,
                                "reason": "below_practical_delta",
                                "delta": 0.003,
                                "tasks": [
                                    {"task": "t1", "delta": 0.006, "passed": True},
                                    {"task": "t2", "delta": -0.001, "passed": True},
                                ],
                                "probe_failures": {},
                                "required_probe_pass_rate": 0.70,
                                "probe_pass_rate": 0.85,
                            },
                        },
                        {
                            "name": "b",
                            "digest": "db",
                            "status": "proposed",
                            "summary": "regressing microstep",
                            "changes": [{"path": "template/predictor.py", "patch": "+alpha = 0.99\n+gamma = 1.2\n"}],
                            "decision": {
                                "adopted": False,
                                "reason": "below_practical_delta",
                                "delta": 0.003,
                                "tasks": [
                                    {"task": "t1", "delta": 0.015, "passed": True},
                                    {"task": "t2", "delta": -(PLATEAU_TASK_TOLERANCE + 0.003), "passed": True},
                                ],
                                "probe_failures": {},
                                "required_probe_pass_rate": 0.70,
                                "probe_pass_rate": 0.85,
                            },
                        },
                        {
                            "name": "c",
                            "digest": "dc",
                            "status": "proposed",
                            "summary": "probe-failing microstep",
                            "changes": [{"path": "template/predictor.py", "patch": "+alpha = 0.01\n+theta = 2.0\n"}],
                            "decision": {
                                "adopted": False,
                                "reason": "below_practical_delta",
                                "delta": 0.003,
                                "tasks": [{"task": "t1", "delta": 0.003, "passed": True}],
                                "probe_failures": {"t1": ["p1"]},
                                "required_probe_pass_rate": 0.70,
                                "probe_pass_rate": 0.40,
                            },
                        },
                    ],
                }
            ],
        }
        items = evolver_mod.dead_ends([view], 0.005, current="inc")
        labels = [item["label"] for item in items]
        self.assertEqual(labels, ["g1b", "g1c"])

    def test_item3_fast_track_note_accuracy_and_trivial_doc_edit_no_hijack(self) -> None:
        self.assertTrue(
            _is_trivial_doc_only_shell_edit(
                [
                    {"path": "template/predictor.py", "added": 12, "removed": 4},
                    {"path": "memory/lessons.md", "added": 3, "removed": 1},
                ],
                agent_changed=False,
            )
        )
        # V31 Pillar 2: instructions.md <= 15L rides fast-track; > 15L (16L) routes to inner-agent evaluation!
        self.assertTrue(
            _is_trivial_doc_only_shell_edit(
                [
                    {"path": "template/predictor.py", "added": 12, "removed": 4},
                    {"path": "instructions.md", "added": 15, "removed": 0},
                ],
                agent_changed=False,
            )
        )
        self.assertFalse(
            _is_trivial_doc_only_shell_edit(
                [
                    {"path": "template/predictor.py", "added": 12, "removed": 4},
                    {"path": "instructions.md", "added": 16, "removed": 0},
                ],
                agent_changed=False,
            )
        )
        self.assertFalse(
            _is_trivial_doc_only_shell_edit(
                [
                    {"path": "template/predictor.py", "added": 12, "removed": 4},
                    {"path": "skills/foo.md", "added": 2, "removed": 0},
                ],
                agent_changed=False,
            )
        )
        # Candidate a (template_only) + candidate b (trivial_doc_edit) stays fast-track eligible
        self.assertTrue(
            _fast_track_eligible_candidates([
                {"name": "a", "template_only": True},
                {"name": "b", "template_only": False, "trivial_doc_edit": True},
            ])
        )
        # Substantive non-template candidate exits fast-track
        self.assertFalse(
            _fast_track_eligible_candidates([
                {"name": "a", "template_only": True},
                {"name": "b", "template_only": False, "trivial_doc_edit": False},
            ])
        )
        # Single candidate (or all candidates) with trivial_doc_edit stays fast-track eligible in V21
        self.assertTrue(
            _fast_track_eligible_candidates([
                {"name": "a", "template_only": False, "trivial_doc_edit": True},
            ])
        )
        # Empty candidate list is never fast-track eligible
        self.assertFalse(_fast_track_eligible_candidates([]))

        # Verify _fast_track_note states task_cap, PARETO_TIE, PLATEAU_TASK_TOLERANCE, and "不论区间是否跨 0"
        evo = object.__new__(Evolution)
        evo.config = EvolveConfig(suite="s", generations=4, template_fast_track=True)
        evo.suite = SimpleNamespace(gates=SuiteGates(min_delta=0.005, task_cap=0.03))
        note = evo._fast_track_note(1, {"rounds": []})
        self.assertIn("0.03", note)
        self.assertIn(str(PARETO_TIE), note)
        self.assertIn(str(PLATEAU_TASK_TOLERANCE), note)
        self.assertIn("不论区间是否跨 0", note)

    def test_item4_fast_track_regime_final_gen_symmetry_and_early_prune_single_wave(self) -> None:
        view_high_keep = {
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "episodes": [
                        {"role": "candidate", "status": "finished", "scored_start": True, "predictions": "p",
                         "score_status": "ok"}
                        for _ in range(10)
                    ],
                }
            ]
        }
        evo = object.__new__(Evolution)
        evo.config = EvolveConfig(suite="s", generations=4, auto_fast_track=True, template_fast_track=False)
        evo.suite = SimpleNamespace(gates=SuiteGates(min_delta=0.005))
        self.assertTrue(evo._fast_track_regime(3, view_high_keep))
        self.assertFalse(evo._fast_track_regime(4, view_high_keep))
        evo.config = EvolveConfig(suite="s", generations=4, template_fast_track=True)
        self.assertTrue(evo._fast_track_regime(4, view_high_keep))

    def test_item5_cold_start_instructions_only_guardrail_in_prompt_and_check_candidate(self) -> None:
        md_text = (Path(evolver_mod.__file__).resolve().parent / "evolver.md").read_text(encoding="utf-8")
        self.assertIn("冷启动", md_text)
        self.assertIn("template/", md_text)

        bench = synthetic_bench(frame=synthetic_frame(days=90))
        ev_low = _make_eval_scale(bench, LOCAL_STAGE, 0.01)
        rep_low = _ok_rep(bench, ev_low)
        ev_strong = _make_eval_scale(bench, LOCAL_STAGE, 0.35)
        rep_strong = _ok_rep(bench, ev_strong)

        with tempfile.TemporaryDirectory() as tmp:
            inc = resolve_harness("seed")
            tools = EvolverTools(
                root=Path(tmp) / "ws",
                incumbent=inc,
                names=("a",),
                tag="coldstart",
                smoke=bench,
                others=[],
                runtime=SimpleNamespace(),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 3600,
                usage=dict,
                event=lambda *_: None,
                generation=1,
            )
            cand_dir = tools.work / "candidates" / "a"
            cand_dir.mkdir(parents=True, exist_ok=True)
            import shutil

            shutil.copytree(inc.root, cand_dir, dirs_exist_ok=True)
            (cand_dir / "instructions.md").write_text(
                (cand_dir / "instructions.md").read_text(encoding="utf-8") + "\n# Pure prose edit\n",
                encoding="utf-8",
            )
            (cand_dir / "proposal.md").write_text("# Proposal\nOnly edited instructions.\n", encoding="utf-8")

            # On cold-start naive incumbent (score 0.01 <= 0.05), pure prose candidate is blocked!
            with patch.object(tools, "_judge_template", return_value={bench.task.id: rep_low}):
                out_cold = tools.check_candidate("a")
            self.assertFalse(out_cold["ok"])
            self.assertTrue(any("冷启动" in p for p in out_cold["problems"]), out_cold["problems"])

            # On strong incumbent (score 0.35 > 0.05), pure instructions evolution is permitted!
            tools._incumbent_smoke = None
            with patch.object(tools, "_judge_template", return_value={bench.task.id: rep_strong}):
                out_warm = tools.check_candidate("a")
            self.assertTrue(out_warm["ok"], out_warm["problems"])

    def test_item6_local_probe_secondary_ratchet_cap_on_weak_start(self) -> None:
        sel = {"policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed"}
        start_p = {"status": "passed", "evaluated": 16, "passed": 16, "pass_rate": 1.0, "all_passed": True}
        # V28: min_probe_pass_rate=0.70 is a cold-start survival floor, NEVER an upper cap clamping a 100%
        # template's non-regression bar downward! A 100% -> 75% (-25pp) regression is blocked at required=0.85.
        cand_75 = {"status": "failed", "evaluated": 16, "passed": 12, "pass_rate": 0.75, "all_passed": False}
        res_75, warn_75 = apply_probe_non_regression_guard(
            sel, cand_75, start_p, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertFalse(res_75["passed"], res_75)
        self.assertEqual(res_75["reason"], "probe_regression_above_cap")
        self.assertAlmostEqual(res_75["required_probe_pass_rate"], 0.85, places=4)
        self.assertIsNotNone(warn_75)

        # Within drop_cap=0.15 (100% -> 87.5%) still passes with soft drop warning
        cand_875 = {"status": "failed", "evaluated": 16, "passed": 14, "pass_rate": 0.875, "all_passed": False}
        res_875, warn_875 = apply_probe_non_regression_guard(
            sel, cand_875, start_p, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertTrue(res_875["passed"], res_875)
        self.assertAlmostEqual(res_875["required_probe_pass_rate"], 0.85, places=4)
        self.assertIsNotNone(warn_875)

        # Strict improvement from weak start (20% -> 40% below 70% floor) avoids floor inversion and passes
        start_weak = {"status": "failed", "evaluated": 5, "passed": 1, "pass_rate": 0.20, "all_passed": False}
        cand_imp = {"status": "failed", "evaluated": 5, "passed": 2, "pass_rate": 0.40, "all_passed": False}
        res_imp, _ = apply_probe_non_regression_guard(
            sel, cand_imp, start_weak, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertTrue(res_imp["passed"], res_imp)

        # V35 strict mode (min_probe_pass_rate=None): aligns with outer evaluate_probe_gate (required=1.0)
        res_strict, _ = apply_probe_non_regression_guard(
            sel, cand_75, start_p, require_probes=True, min_probe_pass_rate=None
        )
        self.assertFalse(res_strict["passed"])
        self.assertAlmostEqual(res_strict["required_probe_pass_rate"], 1.0, places=4)


class TestBatchAGatesLoopAndModeBFixes(unittest.TestCase):
    """Items 7-14 from Batch A external audit."""

    def test_item7_and_10_smoke_entries_coverage_and_diagnostic_cache_three_way(self) -> None:
        a = synthetic_bench(
            task=replace(synthetic_task(id="s.a@1"), probes=("p",), diagnostics=("d",)),
            frame=synthetic_frame(days=180),
        )
        b = synthetic_bench(
            task=replace(synthetic_task(id="s.b@1"), probes=("p",), diagnostics=("d",)),
            frame=synthetic_frame(days=180),
        )
        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            require_probes=True,
            min_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
        )
        ev_a = _make_eval_scale(a, LOCAL_STAGE, 0.30)
        ev_b = _make_eval_scale(b, LOCAL_STAGE, 0.30)
        ok_d = {"count": 1, "passed": True, "diagnostic_status": "ok", "violation_rate": 0.0}
        rep_a = {**_ok_rep(a, ev_a), "diagnostics": ok_d}
        rep_b = {**_ok_rep(b, ev_b), "diagnostics": ok_d}
        err_diag = {"count": 0, "passed": False, "diagnostic_status": "error", "violation_rate": None, "error": "boom"}

        with tempfile.TemporaryDirectory() as tmp:
            inc = resolve_harness("seed")
            tools = EvolverTools(
                root=Path(tmp) / "ws",
                incumbent=inc,
                names=("a",),
                tag="diagcache",
                smoke=a,
                others=[b],
                runtime=SimpleNamespace(),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 3600,
                usage=dict,
                event=lambda *_: None,
                generation=1,
                suite_gates=gates,
            )
            # _smoke_entries keeps coverage/origins/diagnostics; _cacheable_stage_reports strips transient error diag
            entries = tools._smoke_entries({
                a.task.id: rep_a,
                b.task.id: {**rep_b, "diagnostics": err_diag},
            })
            self.assertEqual(entries[a.task.id]["coverage"], 1.0)
            self.assertIn("origins", entries[a.task.id])
            self.assertIn("diagnostics", entries[a.task.id])
            self.assertIn("diagnostics", entries[b.task.id])
            cached = evolver_mod._cacheable_stage_reports({
                a.task.id: rep_a,
                b.task.id: {**rep_b, "diagnostics": err_diag},
            })
            self.assertIn("diagnostics", cached[a.task.id])
            self.assertNotIn("diagnostics", cached[b.task.id])

            # Transient diagnostic error is NOT cached; 2nd call re-evaluates and succeeds
            ok_diag = {"count": 1, "passed": True, "diagnostic_status": "ok", "violation_rate": 0.0}
            with (
                patch.object(evolver_mod, "judge_program", return_value=(_ok_rep(a, ev_a), ev_a)),
                patch.object(
                    evolver_mod,
                    "run_program_counterfactual_probes",
                    return_value={"probe_status": "passed", "probe_pass_rate": 1.0, "probe_passed": True},
                ),
                patch.object(
                    evolver_mod,
                    "evaluate_program_diagnostics",
                    side_effect=[err_diag, ok_diag],
                ) as diag_mock,
            ):
                r1 = tools._judge_template(inc.root / "template", Path(tmp) / "f1", benches=[a])
                r2 = tools._judge_template(inc.root / "template", Path(tmp) / "f2", benches=[a])
            self.assertEqual(r1[a.task.id]["diagnostics"]["diagnostic_status"], "error")
            self.assertEqual(r2[a.task.id]["diagnostics"]["diagnostic_status"], "ok")
            self.assertEqual(diag_mock.call_count, 2)

    def test_item8_recover_invalid_start_independent_self_check(self) -> None:
        bench = synthetic_bench(
            task=replace(synthetic_task(id="s.rec@1"), probes=("p",)),
            frame=synthetic_frame(days=180),
        )
        ev_bad_start = _make_eval_scale(bench, LOCAL_STAGE, 0.40)
        ev_bad_start.predicted.flat[0] = np.nan
        rep_bad_start = _ok_rep(bench, ev_bad_start)
        self.assertFalse(_healthy(rep_bad_start))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "work" / "submission").mkdir(parents=True)
            (root / "work" / "submission" / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            ep = EpisodeTools(
                root=root,
                bench=bench,
                runtime=SimpleNamespace(),
                limits=Limits(),
                deadline=clock.now() + 3600,
                usage=dict,
                event=lambda *_: None,
                start={"healthy": False, "local": rep_bad_start, "program": root / "start", "digest": "s0"},
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
                min_probe_pass_rate=0.70,
            )
            # 1) Catastrophic score (-0.30) rejected by recovery floor
            ev_neg = _make_eval_scale(bench, LOCAL_STAGE, -0.30)
            with (
                patch.object(ep, "_judge_stage", return_value=(_ok_rep(bench, ev_neg), ev_neg, False)),
                patch.object(
                    ep,
                    "_run_local_probes",
                    return_value={"status": "passed", "evaluated": 8, "passed": 8, "pass_rate": 1.0},
                ),
            ):
                out_neg = ep.submit("bad score")
            self.assertFalse(out_neg["replaces_start"])
            self.assertEqual(out_neg["local_selection"]["reason"], "recovery_score_below_floor")

            # 2) Good score + good pre-fold, but probe error / 0% / skipped_low_budget -> all blocked!
            ev_pos = _make_eval_scale(bench, LOCAL_STAGE, 0.25)
            pre_pair = calibration_pre_stage(bench)
            assert pre_pair is not None
            st_pre = pre_pair[1]
            ev_pre = Evaluation(
                Genome("s_pre"),
                st_pre,
                st_pre.baseline + 0.25 * (st_pre.observed - st_pre.baseline),
                np.zeros(len(st_pre.cells), dtype=int),
            )

            def _stage_judge(_prog, _dig, stage, **_kw):
                if stage == PRE_LOCAL_STAGE:
                    return (_ok_rep(bench, ev_pre), ev_pre, False)
                return (_ok_rep(bench, ev_pos), ev_pos, False)

            for bad_probe, expected_reason in (
                ({"status": "error", "error": "boom"}, "probe_eval_error"),
                ({"status": "skipped_low_budget"}, "probe_unverified_low_budget"),
                ({"status": "failed", "evaluated": 10, "passed": 0, "pass_rate": 0.0}, "probe_below_recovery_floor"),
            ):
                with (
                    patch.object(ep, "_judge_stage", side_effect=_stage_judge),
                    patch.object(ep, "_run_local_probes", return_value=bad_probe),
                ):
                    out = ep.submit("bad probe")
                self.assertFalse(out["replaces_start"], bad_probe)
                self.assertEqual(out["local_selection"]["reason"], expected_reason)

            # 3) Good score + good pre-fold + valid probes >= 0.50 -> accepted!
            with (
                patch.object(ep, "_judge_stage", side_effect=_stage_judge),
                patch.object(
                    ep,
                    "_run_local_probes",
                    return_value={"status": "passed", "evaluated": 10, "passed": 8, "pass_rate": 0.8},
                ),
            ):
                out_ok = ep.submit("clean recovery")
            self.assertTrue(out_ok["replaces_start"], out_ok["local_selection"])
            self.assertAlmostEqual(out_ok["local_selection"]["walk_forward_score"], 0.25, places=3)

    def test_item9_pooling_rejects_missing_measurement_and_symmetric_degenerate_filter(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=90))
        evo = object.__new__(Evolution)
        evo.config = EvolveConfig(suite="s", reuse_incumbent=True)
        evo._evaluations = {}
        ev = _make_eval_scale(bench, SCORED_STAGE, 0.25)
        evo._evaluations["ep_cur"] = ev
        evo._evaluations["ep_hist"] = ev

        cur_entry = {
            "role": "incumbent", "harness": "inc", "task": "t0", "episode": "ep_cur",
            "status": "finished", "predictions": "p", "score": 0.25, "score_status": "ok",
            "score_limits_match": True, "score_stage": SCORED_STAGE, "judge_protocol": evo._judge_protocol(),
            "guidance": None, "exit_code": 0, "submissions": 1, "local_evaluations": 1,
        }
        hist_entry = {**cur_entry, "episode": "ep_hist", "scored_start": False}
        snap = SimpleNamespace(guidance={"t0": None})

        # Missing plan.measurement MUST be rejected!
        view_missing = {"rounds": [{"generation": 1, "finished": True, "plan": {}, "episodes": [hist_entry]}]}
        pooled_missing = evo._pool_incumbent_entries(
            view_missing, SimpleNamespace(digest="inc"), snap, "M1", 2, [cur_entry], allow_pool=True
        )
        self.assertEqual(len(pooled_missing["t0"]), 1)

        # Matching plan.measurement is included!
        view_match = {
            "rounds": [{"generation": 1, "finished": True, "plan": {"measurement": "M1"}, "episodes": [hist_entry]}]
        }
        pooled_match = evo._pool_incumbent_entries(
            view_match, SimpleNamespace(digest="inc"), snap, "M1", 2, [cur_entry], allow_pool=True
        )
        self.assertEqual(len(pooled_match["t0"]), 2)

        # Symmetric degenerate filter drops zero-progress crash, NEVER drops productive timeout with accepted sub!
        healthy_timeout = {
            "status": "timeout",
            "exit_code": 124,
            "local_evaluations": 3,
            "submissions": 1,
            "accepted_submissions": 1,
            "scored_start": False,
        }
        zero_crash = {"status": "timeout", "exit_code": 124, "local_evaluations": 0, "submissions": 0}
        kept = _filter_degenerate_arm_entries([healthy_timeout, zero_crash])
        self.assertEqual(kept, [healthy_timeout])
        # Fallback if ALL entries are degenerate
        self.assertEqual(len(_filter_degenerate_arm_entries([zero_crash, zero_crash])), 2)

    def test_item11_relay_full_coverage_h2h_and_calibrated_robust(self) -> None:
        tasks1 = [SimpleNamespace(id=f"t1_{j}") for j in range(4)]
        tasks2 = [SimpleNamespace(id=f"t2_{j}") for j in range(4)]

        def _mk_stage(s: int, tasks: list, deltas: dict, carry: str | None = None) -> dict:
            cands = [{"name": c, "digest": c, "carried_leader": c == carry} for c in deltas]
            eps = [
                {
                    "task": t.id, "candidate": c, "harness": c, "role": "candidate",
                    "status": "finished" if v is not None else "infra_failed",
                    "score": (0.2 + v) if v is not None else None, "score_status": "ok",
                }
                for c, vals in deltas.items() for t, v in zip(tasks, vals, strict=True)
            ]
            ranking = relay_mod.rank_stage_candidates(
                cands, eps, tasks, incumbent_baseline={t.id: 0.2 for t in tasks}
            )
            return {
                "stage": s,
                "tasks": [t.id for t in tasks],
                "candidates": cands,
                "ranking": ranking,
                "episodes": eps,
            }

        # Case C: partial (3/4, +0.09) MUST NOT beat complete (4/4, +0.03)
        s1 = _mk_stage(1, tasks1, {"anchor": [0.015] * 4})
        s2 = _mk_stage(
            2,
            tasks2,
            {"anchor": [0.015] * 4, "partial": [0.09, 0.09, 0.09, None], "complete": [0.03] * 4},
            carry="anchor",
        )
        chosen = relay_mod.select_finalists([s1, s2], limit=1)
        self.assertEqual(chosen[0]["name"], "complete")
        self.assertIn("calibrated_robust", chosen[0]["relay_origin"])

        # Case D: negative calibrated_robust runner-up filtered out in multi-slot selection
        # Under V30 EB shrinkage (0.25x for single carried anchor), use larger negative shift so calibrated_robust <= 0.
        s1_d = _mk_stage(1, tasks1, {"anchor": [0.15] * 4, "runner": [0.065, 0.065, 0.065, -0.065]})
        s2_d = _mk_stage(2, tasks2, {"anchor": [0.03] * 4, "winner": [0.055] * 4}, carry="anchor")
        chosen_d = relay_mod.select_finalists([s1_d, s2_d], limit=3)
        self.assertNotIn("runner", [c["name"] for c in chosen_d])

    def test_item12_recover_episodes_latest_attempt_kept_start_and_pareto_disjoint(self) -> None:
        # 1) V26 closed TLA retry/reuse partition: kept_start=True WITHOUT tool_loop_aborted (or TLA with
        #    auto_workspace_ratchet=True) does NOT trigger degenerate retry; TLA with submissions=0 & kept_start=True
        #    is unusable and IS eligible for retry.
        self.assertFalse(
            _should_retry_degenerate_episode(
                {"status": "finished", "seconds": 763, "submissions": 0, "local_evaluations": 1,
                 "tool_loop_aborted": False, "kept_start": True},
                {"start": True},
                budget_seconds=2700.0,
                score=0.0,
            )
        )
        self.assertTrue(
            _should_retry_degenerate_episode(
                {"status": "finished", "seconds": 763, "submissions": 0, "local_evaluations": 1,
                 "tool_loop_aborted": True, "kept_start": True},
                {"start": True},
                budget_seconds=2700.0,
                score=0.0,
            )
        )
        # 2) _recover_episodes only recovers max latest attempt and ignores abandoned degenerate attempt 0
        bench = synthetic_bench(frame=synthetic_frame(days=90))
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            suite = SimpleNamespace(
                id="s", name="s", train=(bench.task.id,), holdout=(),
                tasks=lambda _split="train": [bench.task],
                gates=SuiteGates(min_delta=0.005, confidence=0.95),
            )
            with patch.object(loop_mod, "suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="s", minutes=45.0, retries=1), tpath / "ledger.db")
            evo.benches = {bench.task.id: bench}
            h = resolve_harness("seed")
            snap = SimpleNamespace(until=None, guidance={bench.task.id: None})
            for a, sc in ((0, 0.28), (1, 0.35)):
                ev = _make_eval_scale(bench, SCORED_STAGE, sc)
                pred = loop_mod.save_predictions(tpath / f"p{a}.npz", bench, ev)
                ctx = {"evolution": "evo:r", "generation": 1, "role": "candidate", "candidate": "a",
                       "replicate": 0, "attempt": a, "round_plan": "plan"}
                with Ledger(tpath / "ledger.db") as led:
                    led.append(f"ep:t{a}", "episode_started", {
                        "task_id": bench.task.id, "harness": {"digest": h.digest},
                        "context": ctx, "minutes": 45.0, "limits": asdict(evo.config.limits),
                    })
                    led.append(f"ep:t{a}", "episode_scored", {
                        "status": "ok", "score": sc, "start": not a, "digest": f"p{a}",
                        "predictions": pred.name, "predictions_digest": loop_mod.file_digest(pred),
                    })
                    led.append(f"ep:t{a}", "episode_finished", {
                        "status": "finished", "seconds": 763, "tokens": 100, "metered_tokens": 100,
                        "submissions": a, "local_evaluations": 1, "tool_loop_aborted": not a,
                        "score": sc, "trajectory": {"dir": str(tpath)},
                    })
            rec, att = evo._recover_episodes("evo:r", 1, "plan", snap)
            resumed = next(iter(rec.values()))
            self.assertEqual(resumed["attempt"], 1)
            self.assertAlmostEqual(resumed["score"], 0.35, places=3)
            self.assertEqual(next(iter(att.values())), 2)

        # 3) pareto._incremental_gain returns None for zero common tasks (no pseudo-gain edge)
        view_disjoint = {
            "incumbent": "d_child",
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "candidates": [
                        {
                            "digest": "d_child",
                            "parent": "d_parent",
                            "decision": {"delta": 0.50},
                            "missing": [],
                        }
                    ],
                }
            ],
        }
        abs_map = {
            "d_parent": {"score": 0.10, "tasks": {"t1": 0.10}},
            "d_child": {"score": 0.90, "tasks": {"t2": 0.90}},
        }
        sat = clade_progress(view_disjoint, abs_by_digest=abs_map)
        self.assertEqual(sat, {})

    def test_item13_and_14_mode_b_action_slots_builtin_seq_segment_guards_acquire_search_verify(self) -> None:
        # 1) Action-slot order preservation when u0 is constant at n=18 and active at n=24
        seg = np.zeros(24, dtype=int)
        ff = np.arange(24 * 3 * 3, dtype=float).reshape(24, 3, 3)
        ff[:18, :, 0] = 0.0
        item18 = {
            "stage": "calibration_fit_prefix",
            "task_id": "role_t",
            "columns": ["y", "x"],
            "segment_id": seg[:18],
            "values": np.column_stack([np.arange(18.0), np.arange(18.0)]),
            "future_columns": ["u0", "u1", "u2"],
            "fit_future": ff[:18],
            "spec": {
                "task": "role_t", "targets": ["y"], "horizons": [3], "step": "1h", "season_steps": 1,
                "columns": [{"name": "x", "role": "action"}],
                "known_future_columns": ["u0", "u1", "u2"],
                "known_future_specs": [{"name": c, "role": "action"} for c in ("u0", "u1", "u2")],
            },
        }
        for seq in (True, False):
            _, _, fs = EvolverTools._prepare_standalone_train_data([item18], is_sequence=seq, feature_schema={})
            self.assertEqual(fs["action_future_slots"], 3)

        # 2) BuiltinSequenceModel heterogeneous length fit + partitioned save/load/predict
        h_long = np.arange(50.0)[:, None]
        h_short = np.arange(12.0)[:, None]
        m = worker_main.BuiltinSequenceModel(["y"], [1, 3], lookback=24, seed=1)
        metrics = m.fit(h_long, extra_histories=[h_short])
        self.assertGreater(metrics["n_windows"], 0)

        wells = np.repeat(np.arange(10), 15)
        wells.reshape(-1, 15)[:, 12:] = -1
        y_daily = np.arange(150.0)[:, None]
        y_daily[wells < 0] = np.nan
        y_hourly = np.arange(192.0)[:, None]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "art"
            saved = worker_main._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_nn",
                {
                    "history_0": y_hourly,
                    "history_1": y_daily,
                    "segment_id_1": wells,
                },
                out_dir,
                device="cpu",
                config={"lookback": 24},
                seed=1,
                spec={
                    "targets": ["y"],
                    "horizons": [1, 2, 3, 6, 24],
                    "series_partitions": [
                        {"step": "1h", "horizons": [1, 6, 24], "season_steps": 24},
                        {"step": "1d", "horizons": [1, 2, 3], "season_steps": 1},
                    ],
                },
            )
            self.assertEqual(saved["metrics"]["n_partitions"], 2.0)
            self.assertGreater(saved["metrics"]["n_windows"], 0.0)
            manifest = {"trainer": "builtin_ridge_mlp", "config": saved["config"]}
            pred_d, meta_d = worker_main._predict_from_artifact(
                Path(saved["weights_path"]),
                manifest,
                {"history_tail": y_daily[:12]},
                device="cpu",
                spec={"targets": ["y"], "step": "1d", "horizons": [1, 2, 3]},
            )
            self.assertEqual(meta_d["horizons"], [1, 2, 3])
            self.assertEqual(pred_d["forecasts"].shape, (1, 3))

        # 3) extract_future_tensor masks cross-segment futures
        seg2 = np.repeat([0, 1], 12)
        fake_bench = SimpleNamespace(
            frame=SimpleNamespace(
                time=np.arange(24),
                segment_id=seg2,
                episode_rows=lambda _ep: slice(None),
                columns={"u": seg2 * 100.0},
                vintages={},
            ),
            task=SimpleNamespace(max_horizon=3),
        )
        fut = extract_future_tensor(fake_bench, "t", np.arange(24) == 10, 24, ["u"]).ravel()
        self.assertEqual(fut[0], 0.0)
        self.assertTrue(np.isnan(fut[1]) and np.isnan(fut[2]))

        # 4) judge.reference_scores delegates to bench.reference_scores
        mock_bench = SimpleNamespace(reference_scores=lambda st: {"naive": 0.0, "expert_equal_history": 0.42})
        self.assertEqual(judge_mod.reference_scores(mock_bench, SCORED_STAGE)["expert_equal_history"], 0.42)

        # 5) acquire: stale branch cache rejected & installer=0 with 0 verified versions returns ok=False
        with tempfile.TemporaryDirectory() as tmp:
            repo = "org/example"
            local = Path(tmp) / acquire_mod._target_dir_name(repo, "main")
            local.mkdir()
            (local / "dummy").write_text("A", encoding="utf-8")
            (local / acquire_mod._DOWNLOAD_META_FILENAME).write_text(
                json.dumps({"repo_id": repo, "revision": "main", "resolved_revision": "a" * 40}),
                encoding="utf-8",
            )
            with (
                patch.object(acquire_mod, "_fetch_hf_model_info", return_value={"sha": "b" * 40}),
                patch.object(
                    acquire_mod, "_download_hf_snapshot", return_value=(False, "redownload_attempted")
                ) as dl_m,
            ):
                res = acquire_mod.download_model_weights(repo, root=tmp, revision="main")
            self.assertEqual(dl_m.call_count, 1)
            self.assertFalse(res["ok"])

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(acquire_mod, "_safe_chmod_venv_prefix", return_value=None))
            stack.enter_context(patch.object(acquire_mod, "_probe_dist_versions", return_value={"examplepkg": None}))
            stack.enter_context(
                patch.object(
                    acquire_mod,
                    "_run_subprocess_bounded",
                    return_value=(SimpleNamespace(returncode=0), False, False),
                )
            )
            res_pkg = acquire_mod.install_model_package(["examplepkg"], model_python=sys.executable, root=tmp)
            self.assertFalse(res_pkg["ok"])

        # 6) search: SearchDisabledError when raise_if_disabled=True & all-failed PyPI multi-probe raises
        with patch.dict(os.environ, {"ECOGYM_DISABLE_WEB_SEARCH": "1"}, clear=False):
            self.assertEqual(search_mod.search_hf_hub("chronos"), [])
            with self.assertRaises(search_mod.SearchDisabledError):
                search_mod.search_hf_hub("chronos", raise_if_disabled=True)
            with self.assertRaises(search_mod.SearchDisabledError):
                search_mod.search_pypi("lightgbm", raise_if_disabled=True)
        with (
            patch.dict(os.environ, {"ECOGYM_DISABLE_WEB_SEARCH": "0"}, clear=False),
            patch.object(search_mod, "_fetch_pypi_package", side_effect=RuntimeError("pypi HTTP 503")),
            self.assertRaises(RuntimeError),
        ):
            search_mod.search_pypi(query="alpha beta")

    def test_verify_holdout_prefers_intact_and_never_reruns_when_all_corrupt(self) -> None:
        bench = synthetic_bench(task=synthetic_task(id="hold_t@1"), frame=synthetic_frame(days=90))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            ev_seed = _make_eval_scale(bench, SCORED_STAGE, 0.15)
            ev_fin = _make_eval_scale(bench, SCORED_STAGE, 0.30)
            seed_npz = loop_mod.save_predictions(root / "seed.npz", bench, ev_seed)
            fin_bad_npz = root / "fin_bad.npz"
            fin_bad_npz.write_bytes(b"corrupted-not-a-valid-npz")
            fin_good_npz = loop_mod.save_predictions(root / "fin_good.npz", bench, ev_fin)

            cfg = EvolveConfig(suite="s_hold@1", generations=1, minutes=5.0)
            suite = SimpleNamespace(
                id="s_hold@1",
                digest="suite_dig",
                train=(),
                holdout=(bench.task.id,),
                tasks=lambda kind="train": [bench.task] if kind == "holdout" else [],
                gates=SuiteGates(min_delta=0.005, confidence=0.95),
            )
            cond = verify_mod.holdout_conditions(cfg, require_probes=False)
            key_seed = verify_mod.exposure_key(bench, "d_seed", SCORED_STAGE, verify_mod.HOLDOUT, conditions=cond)
            key_fin = verify_mod.exposure_key(bench, "d_fin", SCORED_STAGE, verify_mod.HOLDOUT, conditions=cond)

            def _seed_ledger(fin_records: list[tuple[str, Path, str]]) -> None:
                if lp.exists():
                    lp.unlink()
                with Ledger(lp) as led:
                    led.append("evo:vh", "evolve_started", {
                        "seed": {"digest": "d_seed"},
                        "suite": {"id": "s_hold@1", "digest": "suite_dig", "train": [], "holdout": [bench.task.id]},
                        "config": cfg.to_dict(),
                    })
                    led.append("evo:vh", "evolve_finished", {"final": "d_fin"})
                    # Intact seed episode
                    led.append("ep:seed_ok", "episode_started", {
                        "task_id": bench.task.id,
                        "harness": {"digest": "d_seed"},
                        "model": cond["model"],
                        "minutes": cond["minutes"],
                        "tokens": cond["tokens"],
                        "local_selection": cond.get("local_selection"),
                        "require_probes": cond["require_probes"],
                        "context": {"verification": True, "stage": verify_mod.HOLDOUT, "exposure": key_seed,
                                    "require_probes": cond["require_probes"]},
                    })
                    led.append("ep:seed_ok", "episode_scored", {
                        "status": "ok", "score": 0.15, "predictions": seed_npz.name,
                        "predictions_digest": loop_mod.file_digest(seed_npz),
                    })
                    led.append("ep:seed_ok", "episode_finished", {
                        "status": "finished", "score": 0.15, "trajectory": {"dir": str(root)},
                    })
                    for ep_id, ppath, pdig in fin_records:
                        led.append(ep_id, "episode_started", {
                            "task_id": bench.task.id,
                            "harness": {"digest": "d_fin"},
                            "model": cond["model"],
                            "minutes": cond["minutes"],
                            "tokens": cond["tokens"],
                            "local_selection": cond.get("local_selection"),
                            "require_probes": cond["require_probes"],
                            "context": {"verification": True, "stage": verify_mod.HOLDOUT, "exposure": key_fin,
                                        "require_probes": cond["require_probes"]},
                        })
                        led.append(ep_id, "episode_scored", {
                            "status": "ok", "score": 0.30, "predictions": ppath.name,
                            "predictions_digest": pdig,
                        })
                        led.append(ep_id, "episode_finished", {
                            "status": "finished", "score": 0.30, "trajectory": {"dir": str(root)},
                        })

            # Case 1: One intact attempt + one later corrupt attempt -> selects intact attempt without re-running!
            _seed_ledger([
                ("ep:fin_good", fin_good_npz, loop_mod.file_digest(fin_good_npz)),
                ("ep:fin_bad", fin_bad_npz, "0" * 64),
            ])
            with (
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "task_spec", return_value=bench.task),
                patch.object(verify_mod, "_open", side_effect=lambda tid, cache: cache.setdefault(tid, bench)),
                patch.object(verify_mod, "run_episode") as mock_run_ep,
            ):
                out1 = verify_mod.verify_holdout(lp, "evo:vh")
            mock_run_ep.assert_not_called()
            self.assertEqual(out1["versions"]["final"]["episodes"][bench.task.id]["episode"], "ep:fin_good")
            self.assertTrue(out1["complete"], out1)

            # Case 2: ALL existing attempts have corrupt .npz -> MUST NOT re-run run_episode (no second-bite leak!)
            _seed_ledger([
                ("ep:fin_bad_only", fin_bad_npz, "0" * 64),
            ])
            with (
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "task_spec", return_value=bench.task),
                patch.object(verify_mod, "_open", side_effect=lambda tid, cache: cache.setdefault(tid, bench)),
                patch.object(verify_mod, "run_episode") as mock_run_ep2,
            ):
                out2 = verify_mod.verify_holdout(lp, "evo:vh")
                # Second call MUST remain idempotent and STILL never trigger run_episode!
                out2_repeat = verify_mod.verify_holdout(lp, "evo:vh")
            mock_run_ep2.assert_not_called()
            self.assertEqual(out2["versions"]["final"]["episodes"][bench.task.id]["episode"], "ep:fin_bad_only")
            self.assertFalse(out2["complete"])
            self.assertEqual(out2_repeat["versions"]["final"]["episodes"][bench.task.id]["episode"], "ep:fin_bad_only")
            self.assertFalse(out2_repeat["complete"])

    def test_review_hardening_probes_diag_refresh_segments_trivial_doc_and_mixed_partitions(self) -> None:
        # 1) Partial ref_probes in check_candidate fetches missing full-sample tasks instead of skipping
        a = synthetic_bench(
            task=replace(synthetic_task(id="s.pa@1"), probes=("p",), diagnostics=("d",)),
            frame=synthetic_frame(days=180),
        )
        b = synthetic_bench(
            task=replace(synthetic_task(id="s.pb@1"), probes=("p",), diagnostics=("d",)),
            frame=synthetic_frame(days=180),
        )
        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            require_probes=True,
            min_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
        )
        ev_a = _make_eval_scale(a, LOCAL_STAGE, 0.30)
        ev_b = _make_eval_scale(b, LOCAL_STAGE, 0.30)
        ok_d = {"count": 1, "passed": True, "diagnostic_status": "ok", "violation_rate": 0.0}
        err_d = {"count": 0, "passed": False, "diagnostic_status": "error", "violation_rate": None}

        with tempfile.TemporaryDirectory() as tmp:
            import shutil

            inc = resolve_harness("seed")
            tools = EvolverTools(
                root=Path(tmp) / "ws",
                incumbent=inc,
                names=("a",),
                tag="partialref",
                smoke=a,
                others=[b],
                runtime=SimpleNamespace(),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 3600,
                usage=dict,
                event=lambda *_: None,
                generation=1,
                suite_gates=gates,
            )
            tools._incumbent_smoke = {
                a.task.id: {
                    **_ok_rep(a, ev_a),
                    "diagnostics": ok_d,
                    "probes": {
                        "probe_status": "passed",
                        "probe_pass_rate": 1.0,
                        "probe_passed": True,
                        "sample_size": 32,
                    },
                },
                b.task.id: {
                    **_ok_rep(b, ev_b),
                    "diagnostics": ok_d,
                    "probes": {
                        "probe_status": "failed",
                        "probe_pass_rate": 0.4,
                        "probe_passed": False,
                        "sample_size": 16,
                    },
                },
            }
            cdir = tools.work / "candidates" / "a"
            shutil.copytree(inc.root, cdir)
            (cdir / "template" / "predictor.py").write_text(
                (cdir / "template" / "predictor.py").read_text(encoding="utf-8") + "\n# partial ref probe edit\n",
                encoding="utf-8",
            )
            (cdir / "proposal.md").write_text(
                "# Proposal\nSufficient proposal description for test.\n", encoding="utf-8"
            )
            cand_p80 = {"probe_status": "failed", "probe_pass_rate": 0.8, "probe_passed": False, "sample_size": 32}
            cand_reps = {
                a.task.id: {**_ok_rep(a, ev_a), "probes": dict(cand_p80), "diagnostics": ok_d},
                b.task.id: {**_ok_rep(b, ev_b), "probes": dict(cand_p80), "diagnostics": ok_d},
            }
            with (
                patch.object(tools, "_judge_template", return_value=cand_reps),
                patch.object(
                    tools,
                    "_incumbent_probe_summaries",
                    return_value={
                        b.task.id: {
                            "probe_status": "failed",
                            "probe_pass_rate": 0.6,
                            "probe_passed": False,
                            "sample_size": 32,
                        }
                    },
                ) as mock_inc_p,
            ):
                out = tools.check_candidate("a")
            self.assertEqual(mock_inc_p.call_count, 1)
            self.assertAlmostEqual(out["smoke"]["probe_gate"]["incumbent_pass_rate"], 0.8, places=4)
            self.assertTrue(out["ok"], out["problems"])

        # 2) incumbent_smoke() refreshes transient diagnostic errors on subsequent calls
        with tempfile.TemporaryDirectory() as tmp:
            inc = resolve_harness("seed")
            tools = EvolverTools(
                root=Path(tmp) / "ws",
                incumbent=inc,
                names=("a",),
                tag="incdiagref",
                smoke=a,
                others=[b],
                runtime=SimpleNamespace(),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 3600,
                usage=dict,
                event=lambda *_: None,
                generation=1,
                suite_gates=gates,
            )
            b_calls = [0]

            def _diag_fn(bn, _ev):
                if bn.task.id == b.task.id:
                    b_calls[0] += 1
                    return err_d if b_calls[0] == 1 else ok_d
                return ok_d

            def _judge_fn(bn, *_a, **_kw):
                ev_use = ev_a if bn is a else ev_b
                return _ok_rep(bn, ev_use), ev_use

            with (
                patch.object(evolver_mod, "judge_program", side_effect=_judge_fn),
                patch.object(evolver_mod, "evaluate_program_diagnostics", side_effect=_diag_fn),
            ):
                st1 = tools.incumbent_smoke()[b.task.id]["diagnostics"]["diagnostic_status"]
                st2 = tools.incumbent_smoke()[b.task.id]["diagnostics"]["diagnostic_status"]
            self.assertEqual(st1, "error")
            self.assertEqual(st2, "ok")
            self.assertEqual(b_calls[0], 2)

        # 3) Generated probe template _extract_segment_id converts repeated labels into contiguous run IDs
        with tempfile.TemporaryDirectory() as tmp:
            EvolverTools._render_artifact_probe_template(
                Path(tmp), "a" * 64, "tabular", "test", is_sequence=False, feature_schema={}
            )
            ns: dict = {}
            with patch.dict(sys.modules, {"ecogym_models": SimpleNamespace()}):
                exec((Path(tmp) / "predictor.py").read_text(encoding="utf-8"), ns)
            seg = np.array([0, 0, 1, 1, 0, 0, -1, 0])

            class _FakeHist:
                def __init__(self, seg_arr: np.ndarray) -> None:
                    self.attrs = {"segment_id": seg_arr}
                    self._len = len(seg_arr)

                def __len__(self) -> int:
                    return self._len

            self.assertEqual(ns["_extract_segment_id"](_FakeHist(seg)).tolist(), [0, 0, 1, 1, 2, 2, -1, 4])

        # 4) recover_invalid_start fails closed on missing/unverified probes (except inactive/not_declared);
        #    explicit min_probe_pass_rate=0.0 does NOT zero out non-regression threshold!
        sel_rec = {"policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "recover_invalid_start"}
        r_miss, _ = apply_probe_non_regression_guard(
            sel_rec, {"status": "missing"}, None, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertFalse(r_miss["passed"])
        self.assertEqual(r_miss["reason"], "probe_eval_error")
        r_inact, _ = apply_probe_non_regression_guard(
            sel_rec, {"status": "skipped_inactive"}, None, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertTrue(r_inact["passed"])

        sel_ok = {"policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed"}
        r_zero_floor, _ = apply_probe_non_regression_guard(
            sel_ok,
            {"status": "failed", "evaluated": 16, "passed": 0, "pass_rate": 0.0},
            {"status": "passed", "evaluated": 16, "passed": 16, "pass_rate": 1.0},
            require_probes=True,
            min_probe_pass_rate=0.0,
        )
        self.assertFalse(r_zero_floor["passed"])
        self.assertAlmostEqual(r_zero_floor["required_probe_pass_rate"], 0.85, places=4)

        # 5) _is_trivial_doc_only_shell_edit rejects bool counts and empty unpatched doc edits
        self.assertFalse(
            _is_trivial_doc_only_shell_edit(
                [{"path": "template/predictor.py"}, {"path": "instructions.md", "patch": ""}],
                agent_changed=False,
            )
        )
        self.assertFalse(
            _is_trivial_doc_only_shell_edit(
                [{"path": "template/predictor.py"}, {"path": "instructions.md", "added": True, "removed": False}],
                agent_changed=False,
            )
        )

        # 6) Mixed-kind partitioned artifact (builtin_seq partition inside torch_seq_partitioned) loads & predicts
        with tempfile.TemporaryDirectory() as tmp:
            bmodel = worker_main.BuiltinSequenceModel(["y"], [1, 2], lookback=6, seed=1)
            hist_s = np.arange(30.0)[:, None]
            bmodel.fit(hist_s)
            wpath = Path(tmp) / "weights.safetensors"
            tensors = {f"part.0.{k}": v for k, v in bmodel.to_tensors().items()}
            worker_main._save_safetensors(
                wpath, tensors, metadata={"trainer": "dlinear", "kind": "torch_seq_partitioned"}
            )
            manifest = {
                "trainer": "dlinear",
                "config": {
                    "partitioned": True,
                    "partitions": [
                        {
                            "index": 0,
                            "key": "1d|1,2",
                            "kind": "builtin_seq",
                            "step": "1d",
                            "horizons": [1, 2],
                            "season_steps": 1,
                            "lookback": bmodel.lookback,
                            "targets": ["y"],
                            "future_columns": [],
                        }
                    ],
                },
            }
            fake_torch = SimpleNamespace(device=lambda d: d)
            with patch.dict(sys.modules, {"torch": fake_torch}):
                pred_m, meta_m = worker_main._predict_from_artifact(
                    wpath,
                    manifest,
                    {"history_tail": hist_s[:10]},
                    device="cpu",
                    spec={"targets": ["y"], "step": "1d", "horizons": [1, 2]},
                )
            self.assertEqual(meta_m["horizons"], [1, 2])
            self.assertEqual(pred_m["forecasts"].shape, (1, 2))


class TestBatchBMicrocosmV2DisjointProtocol(unittest.TestCase):
    """Batch B: Microcosm @2 physical well zero-intersection protocol and leakage checks."""

    @classmethod
    def setUpClass(cls) -> None:
        load_domains()

    def test_v2_suites_and_tasks_zero_physical_overlap_and_pure_ood(self) -> None:
        # @1 remains intact and loadable
        s1 = suite_spec("microcosm.control.world_model@1")
        check_suite(s1)

        for sid in ("microcosm.control.world_model@2", "ecology.control.cross_domain@2"):
            s = suite_spec(sid)
            check_suite(s)
            self.assertEqual(check_microcosm_suite_physical_isolation(s.train, s.holdout, suite_id=sid), [])
            tr_dev = {w for ref in s.train for w in microcosm_dev_physical_wells(ref)}
            ho_dev = {w for ref in s.holdout for w in microcosm_dev_physical_wells(ref)}
            sealed = {w for ref in (*s.train, *s.holdout) for w in microcosm_sealed_physical_wells(ref)}
            self.assertTrue(tr_dev and ho_dev and sealed)
            self.assertEqual(tr_dev & ho_dev, set())
            self.assertEqual((tr_dev | ho_dev) & sealed, set())

        # Verify OOD calibration_fit + calibration_uq strictly excludes model_selection unseen treatments
        for ds, ep, expected_seen, expected_unseen in (
            ("microcosm_algae_b1_2026_v2_disjoint", "B1_OOD_A", set(B1_OOD_A_SEEN), set(B1_OOD_A_UNSEEN)),
            ("microcosm_algae_b1_2026_v2_disjoint", "B1_OOD_B", set(B1_OOD_A_UNSEEN), set(B1_OOD_A_SEEN)),
            ("microcosm_algae_b2_2026_v2_disjoint", "B2_OOD_A", set(B2_OOD_A_SEEN), set(B2_OOD_A_UNSEEN)),
            ("microcosm_algae_b2_2026_v2_disjoint", "B2_OOD_B", set(B2_OOD_A_UNSEEN), set(B2_OOD_A_SEEN)),
        ):
            stages = microcosm_episode_stage_wells(ds, ep)
            self.assertIsNotNone(stages)
            cal_envs = {e for (_b, e, _c) in (stages["calibration_fit"] | stages["calibration_uq"])}
            ms_envs = {e for (_b, e, _c) in stages["model_selection"]}
            self.assertEqual(cal_envs, expected_seen)
            self.assertEqual(ms_envs, expected_unseen)
            self.assertEqual(cal_envs & ms_envs, set())

        # Sealed communities preserved verbatim
        b1_st = microcosm_episode_stage_wells("microcosm_algae_b1_2026_v2_disjoint", "B1_POOLED")
        self.assertEqual({c for (_b, _e, c) in (b1_st["validation"] | b1_st["final_test"])}, set(B1_SEALED_COMMUNITIES))
        b2_st = microcosm_episode_stage_wells("microcosm_algae_b2_2026_v2_disjoint", "B2_POOLED")
        self.assertEqual({c for (_b, _e, c) in (b2_st["validation"] | b2_st["final_test"])}, set(B2_SEALED_COMMUNITIES))

    def test_v2_real_data_zero_split_wells_pre_stage_and_probes(self) -> None:
        s2 = suite_spec("microcosm.control.world_model@2")
        for ref in (*s2.train, *s2.holdout):
            t = task_spec(ref)
            frame = load_frame(dataset_spec(t.dataset))
            bench = Bench(t, frame, optimization=list(t.episodes))
            self.assertIsNotNone(calibration_pre_stage(bench))
            ev_exp = bench.evaluate(bench.preset("expert"), "model_selection")
            ev_past = bench.evaluate(bench.preset("past_only_expert"), "model_selection")
            self.assertGreater(ev_exp.score(), ev_past.score())
            diag = summarize_diagnostics(bench.evaluate_diagnostics(ev_exp))
            self.assertTrue(diag["passed"])
            probes = bench.run_counterfactual_probe(bench.preset("expert"), "model_selection", sample_size=64)
            self.assertEqual(probes["summary"]["skipped"], 0)
            self.assertTrue(probes["summary"]["all_passed"])

    def test_check_suite_and_holdout_leakage_block_physical_well_smuggling(self) -> None:
        # 1) Mixed custom suite (@1 train + @2 holdout) rejected by check_suite!
        bad_suite = SuiteSpec(
            id="custom.bad_mix@2",
            title="bad mix",
            train=("microcosm.b1.control@1",),
            holdout=("microcosm.b1.control@2:B1_OOD_B",),
            gates=SuiteGates(),
        )
        with self.assertRaises(ConfigError):
            check_suite(bad_suite)

        # 2) verify.holdout_leakage catches @1 -> @2 cross-run physical well smuggling!
        with tempfile.TemporaryDirectory() as tmp:
            lpath = Path(tmp) / "ledger.sqlite3"
            with Ledger(lpath) as led:
                led.append("evo:prior_v1", "evolve_started", {
                    "suite": {
                        "id": "microcosm.control.world_model@1",
                        "train": ["microcosm.b1.control@1"],
                    }
                })
                led.append("evo:prior_v1", "candidate_proposed", {"digest": "h_smuggled"})
                view_v2 = {
                    "run_id": "evo:curr_v2",
                    "seed": {"digest": "h_smuggled", "from_run": "evo:prior_v1"},
                    "incumbent": "h_smuggled",
                    "suite": {
                        "id": "microcosm.control.world_model@2",
                        "train": ["microcosm.b1.control@2", "microcosm.b1.control@2:B1_OOD_A"],
                    },
                    "rounds": [],
                }
                leaks = verify_mod.holdout_leakage(led, view_v2, ["microcosm.b1.control@2:B1_OOD_B"])
            self.assertTrue(leaks)
            self.assertEqual(leaks[0]["leakage_kind"], "physical_well_overlap")
            self.assertEqual(leaks[0]["shared_wells"], 40)
            self.assertEqual(leaks[0]["tasks"], ["microcosm.b1.control@2:B1_OOD_B"])

        # 3) Multi-hop @1 -> greenhouse -> @2 smuggling through proposed-only ancestor is ALSO caught!
        with tempfile.TemporaryDirectory() as tmp:
            lpath2 = Path(tmp) / "ledger_multihop.sqlite3"
            with Ledger(lpath2) as led:
                led.append("evo:r1_v1", "evolve_started", {
                    "suite": {"id": "microcosm.control.world_model@1", "train": ["microcosm.b1.control@1"]},
                })
                led.append("evo:r1_v1", "candidate_proposed", {"digest": "h_hop1"})
                led.append("evo:r2_mid", "evolve_started", {
                    "seed": {"digest": "h_hop1", "from_run": "evo:r1_v1"},
                    "suite": {
                        "id": "greenhouse.control@1",
                        "train": ["greenhouse.agc2018.cucumber.control_climate@1"],
                    },
                })
                led.append("evo:r2_mid", "harness_adopted", {
                    "generation": 1, "name": "a", "digest": "h_hop2", "parent": "h_hop1",
                })
                led.append("evo:r2_mid", "round_finished", {
                    "generation": 1, "incumbent": "h_hop2", "adopted": "a", "outcome": "adopted",
                })
                led.append("evo:r2_mid", "evolve_finished", {"final": "h_hop2"})
                view_hop3 = {
                    "run_id": "evo:r3_v2",
                    "seed": {"digest": "h_hop2", "from_run": "evo:r2_mid"},
                    "incumbent": "h_hop2",
                    "suite": {
                        "id": "microcosm.control.world_model@2",
                        "train": ["microcosm.b1.control@2", "microcosm.b1.control@2:B1_OOD_A"],
                    },
                    "rounds": [],
                }
                leaks_mh = verify_mod.holdout_leakage(led, view_hop3, ["microcosm.b1.control@2:B1_OOD_B"])
            self.assertTrue(
                any(
                    item["source_run"] == "evo:r1_v1" and item.get("leakage_kind") == "physical_well_overlap"
                    for item in leaks_mh
                ),
                leaks_mh,
            )

        # 4) v1 community microcosm_episode_stage_wells matches actual per-episode env counts and rejects invalid ep
        v1_w1 = microcosm_episode_stage_wells("microcosm_algae_b1_2026", "B1_T25_L0")
        v1_w2 = microcosm_episode_stage_wells("microcosm_algae_b1_2026", "B1_T35_L9")
        self.assertIsNotNone(v1_w1)
        self.assertIsNotNone(v1_w2)
        assert v1_w1 is not None and v1_w2 is not None
        stage_order = ("calibration_fit", "calibration_uq", "model_selection", "validation", "final_test")
        self.assertEqual(tuple(len(v1_w1[k]) for k in stage_order), (10, 6, 12, 8, 6))
        self.assertEqual(v1_w1["calibration_fit"] & v1_w2["calibration_fit"], set())
        self.assertIsNone(microcosm_episode_stage_wells("microcosm_algae_b1_2026", "INVALID_EPISODE"))

        # 5) Mode B artifact referencing mixed @1/@2 tasks is blocked by _audit_version_artifacts physical overlap!
        with (
            patch.object(verify_mod, "resolve_harness", return_value=SimpleNamespace(root=Path("."))),
            patch.object(
                verify_mod,
                "scan_harness_model_tools",
                return_value={"artifact_digests": ["art_mix_123456"]},
            ),
            patch.object(verify_mod, "verify_artifact", return_value=None),
            patch.object(
                verify_mod,
                "get_artifact",
                return_value={"train_tasks": ["microcosm.b1.control@1", "microcosm.b1.control@2"]},
            ),
        ):
            art_issues = verify_mod._audit_version_artifacts(
                [("final", "h_art_final")],
                forbidden_tasks={"microcosm.b1.control@2:B1_OOD_B"},
            )
        self.assertEqual(len(art_issues), 1, art_issues)
        self.assertEqual(art_issues[0]["leakage_kind"], "physical_well_overlap")
        self.assertEqual(art_issues[0]["shared_wells"], 40)


class TestV16ColabDeliverableFixes(unittest.TestCase):
    """Verify the 6 Colab hardening fixes, @2 suite configs, and non-self-referential archive SHA sync."""

    REPO_ROOT = Path(__file__).resolve().parents[2]
    MODE_A_NB = REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb"
    MODE_B_NB = REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb"
    SLIM_TAR = REPO_ROOT / "dist" / "ecogym-src-v16-final.tar.gz"

    @staticmethod
    def _cell_src(nb_path: Path, idx: int) -> str:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        return "".join(nb["cells"][idx].get("source", []))

    def test_colab_six_hardening_fixes_and_v2_suite_configs(self) -> None:
        # Docs catalog parity (14 datasets / 19 suites including @2 well-disjoint protocol)
        docs_catalog = (self.REPO_ROOT / "docs" / "datasets-and-suites.md").read_text(encoding="utf-8")
        for expected_doc in (
            "14 份内置数据集",
            "19 个任务套件",
            "microcosm_algae_b1_2026_v2_disjoint",
            "microcosm_algae_b2_2026_v2_disjoint",
            "ecology.control.cross_domain@2",
            "ecology.world_model.4domain@2",
            "ecology.world_model.5domain@2",
            "microcosm.control.world_model@2",
        ):
            self.assertIn(expected_doc, docs_catalog)

        if not (self.REPO_ROOT / ".git").exists() and not (self.MODE_A_NB.is_file() and self.MODE_B_NB.is_file()):
            self.skipTest("V16 notebooks absent in extracted slim archive")

        shas: set[str] = set()
        for label, nb_path, expected_home, expected_snap in (
            ("mode_a", self.MODE_A_NB, "/content/ecogym_home_mode_a", "/tmp/ecogym_backup_mode_a"),
            ("mode_b", self.MODE_B_NB, "/content/ecogym_home_mode_b", "/tmp/ecogym_backup_mode_b"),
        ):
            c0 = self._cell_src(nb_path, 0)
            c1 = self._cell_src(nb_path, 1)
            c2 = self._cell_src(nb_path, 2)
            c3 = self._cell_src(nb_path, 3)
            c4 = self._cell_src(nb_path, 4)

            # Fix 1: Cell 1 & Cell 2 both check local_sha == EXPECTED_SRC_SHA before overwriting Drive
            m1 = re.search(r'EXPECTED_SRC_SHA\s*=\s*"([0-9a-f]{64})"', c1)
            m2 = re.search(r'EXPECTED_SRC_SHA\s*=\s*"([0-9a-f]{64})"', c2)
            self.assertIsNotNone(m1, f"{label} Cell 1 missing EXPECTED_SRC_SHA")
            self.assertIsNotNone(m2, f"{label} Cell 2 missing EXPECTED_SRC_SHA")
            assert m1 is not None and m2 is not None
            self.assertEqual(m1.group(1), m2.group(1), f"{label} Cell 1/2 SHA mismatch")
            self.assertIn(m2.group(1)[:12], c0, f"{label} Cell 0 short SHA out of sync")
            self.assertIn("local_sha == EXPECTED_SRC_SHA", c1)
            self.assertIn("local_sha != EXPECTED_SRC_SHA", c2)
            shas.add(m2.group(1))

            # Fix 2: Cell 2 stops stale services BEFORE rmtree(REPO_DIR)
            idx_pkill = c2.find("ecogym.episodes.models.worker_main")
            idx_rmtree = c2.find("shutil.rmtree(REPO_DIR)")
            self.assertGreater(idx_pkill, 0, f"{label} Cell 2 missing service stop before rmtree")
            self.assertGreater(idx_rmtree, idx_pkill, f"{label} Cell 2 must stop services BEFORE rmtree(REPO_DIR)")

            # Fix 3: Cell 3 restores harnesses/trajectories/verifications BEFORE atomic ledger.sqlite3.tmp -> os.replace
            idx_har = c3.find("drv_harnesses.is_file()")
            idx_ver = c3.find("drv_verif.is_file()")
            idx_led_rep = c3.find('os.replace(ledger_tmp, ECOGYM_HOME / "ledger.sqlite3")')
            self.assertGreater(idx_har, 0)
            self.assertGreater(idx_ver, idx_har)
            self.assertGreater(idx_led_rep, idx_ver, f"{label} Cell 3 must write ledger.sqlite3 LAST")

            # Fix 4: Mode A/B isolated local ECOGYM_HOME and SNAP_DIR (no shared /content/ecogym_home)
            self.assertIn(f'ECOGYM_HOME = Path("{expected_home}")', c3)
            self.assertIn(f'SNAP_DIR = Path("{expected_snap}")', c3)
            self.assertNotIn('Path("/content/ecogym_home")', c3)
            self.assertNotIn("'/content/ecogym_home'", c3)
            self.assertNotIn('Path("/tmp/ecogym_backup")', c3)

            # @2 microcosm disjoint suites wired into Cell 4 DOMAIN_EVOLVE_CFGS and verified in Cell 3
            self.assertIn('"ecology.control.cross_domain@2"', c4)
            self.assertIn('"ecology.world_model.4domain@2"', c4)
            self.assertIn('"ecology.world_model.5domain@2"', c4)
            self.assertIn('"microcosm.control.world_model@2"', c4)
            self.assertIn('"ecology.control.cross_domain@2" in suites_local', c3)
            self.assertIn('"ecology.world_model.4domain@2" in suites_local', c3)
            self.assertIn('"ecology.world_model.5domain@2" in suites_local', c3)
            self.assertIn('"microcosm.control.world_model@2" in suites_local', c3)
            self.assertIn("ecogym.episodes.models.worker_main", c3)
            # All-5-domain readiness check requires all 19 suites (zero stale 15/17-suite check)
            if label == "mode_a":
                self.assertIn('int(_rdy_info.get("total", 0)) >= 19', c2)
                self.assertNotIn('int(_rdy_info.get("total", 0)) >= 15', c2)
                self.assertNotIn('int(_rdy_info.get("total", 0)) >= 17', c2)
                self.assertNotIn("15/15", c2)
                self.assertNotIn("17/17", c2)
            else:
                self.assertIn('int(rdy_j.get("total", 0)) >= 19', c3)
                self.assertNotIn('int(rdy_j.get("total", 0)) >= 15', c3)
                self.assertNotIn('int(rdy_j.get("total", 0)) >= 17', c3)

            # V19 P0 #1: DSH_WEB_LOG created race-free with os.open(..., 0o600) + os.fchmod and probed in canary
            self.assertNotIn("DSH_WEB_LOG.write_text(", c3)
            self.assertIn("os.open(str(DSH_WEB_LOG), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)", c3)
            self.assertIn("'/tmp/dsh_web.log'", c3)
            self.assertIn("('/tmp/dsh_web.log', 'BLOCKED')", c3)

            # V19 P0 #2: SNAP_DIR locked 0o700 on creation and inside _sync_backup(), plus probed in canary
            self.assertGreaterEqual(c3.count("os.chmod(SNAP_DIR, 0o700)"), 2)
            self.assertIn(f"'{expected_snap}'", c3)
            self.assertIn(f"({expected_snap!r}, 'BLOCKED')", c3)

            # V19 P1 #3: /content/ecogym-*.tar.gz locked 0o600, temp packing in 0o700 dir with try/finally,
            # and race-free os.open(..., 0o600) + os.fchmod for TOKEN_FILE & WEB_URL_FILE
            self.assertIn('glob("ecogym-*.tar.gz")', c1)
            self.assertIn('glob("ecogym-*.tar.gz")', c2)
            self.assertIn("0o600", c1)
            self.assertNotIn('Path("/tmp/ecogym-data-all5.tar.gz")', c2 if label == "mode_a" else c3)
            self.assertIn("tempfile.mkdtemp(", c2 if label == "mode_a" else c3)
            self.assertIn("os.chmod(tmp_pack_dir, 0o700)", c2 if label == "mode_a" else c3)
            self.assertIn("finally:", c2 if label == "mode_a" else c3)
            self.assertNotIn("TOKEN_FILE.write_text(", c3)
            self.assertNotIn("WEB_URL_FILE.write_text(", c3)
            self.assertIn("_write_secret_file(TOKEN_FILE,", c3)
            self.assertIn("_write_secret_file(WEB_URL_FILE,", c3)
            self.assertIn("os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)", c3)
            self.assertIn("os.fchmod(fh.fileno(), 0o600)", c3)

            # V19 P2 #17: Cell 4 keepalive invokes sync_fn() before break on ecogym serve exit
            idx_exit = c4.find("if srv is None or srv.poll() is not None:")
            idx_break = c4.find("break", idx_exit)
            self.assertGreater(idx_exit, 0, f"{label} Cell 4 missing serve exit check")
            self.assertGreater(idx_break, idx_exit)
            self.assertIn("sync_fn()", c4[idx_exit:idx_break], f"{label} Cell 4 must call sync_fn() before break")

        self.assertEqual(len(shas), 1, f"Mode A and Mode B EXPECTED_SRC_SHA diverged: {shas}")
        expected_sha = next(iter(shas))

        # Fix 5: Execute Mode B Cell 3 replay_code verifying resolved_revision pinning and .metadata-only re-download
        c3b = self._cell_src(self.MODE_B_NB, 3)
        tree = ast.parse(c3b)
        replay_src = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if "replay_code" in targets and isinstance(node.value, ast.Constant):
                    replay_src = str(node.value.value)
                    break
        self.assertIsNotNone(replay_src)

        with tempfile.TemporaryDirectory() as tmp:
            acq_dir = Path(tmp) / "acquired_models"
            acq_dir.mkdir()
            # Dir 1: ONLY .metadata/ + .ecogym_download.json -> MUST NOT skip!
            meta_only = acq_dir / "org__meta_only"
            (meta_only / ".metadata").mkdir(parents=True)
            (meta_only / ".metadata" / "blob.meta").write_text("meta", encoding="utf-8")
            (meta_only / acquire_mod._DOWNLOAD_META_FILENAME).write_text("{}", encoding="utf-8")
            # Dir 2: real weight file with matching resolved_revision -> MUST skip!
            real_ok = acq_dir / "org__real_ok@1111111111111111111111111111111111111111"
            real_ok.mkdir(parents=True)
            (real_ok / "model.safetensors").write_bytes(b"weights")
            (real_ok / acquire_mod._DOWNLOAD_META_FILENAME).write_text(
                json.dumps({"resolved_revision": "1" * 40}), encoding="utf-8"
            )
            # Dir 3: real weight file WITHOUT download meta while resolved_revision is pinned -> MUST NOT skip!
            unverified = acq_dir / "org__unverified"
            unverified.mkdir(parents=True)
            (unverified / "model.safetensors").write_bytes(b"unverified")
            # Dir 4: ONLY config.json + matching download meta -> MUST NOT skip (aligned with V25 _dir_has_model_files)!
            cfg_only = acq_dir / "org__cfg_only"
            cfg_only.mkdir(parents=True)
            (cfg_only / "config.json").write_text('{"arch": "demo"}', encoding="utf-8")
            (cfg_only / acquire_mod._DOWNLOAD_META_FILENAME).write_text(
                json.dumps({"resolved_revision": "3" * 40}), encoding="utf-8"
            )
            # Dir 5: 0-byte weight file + matching download meta -> MUST NOT skip!
            zero_wt = acq_dir / "org__zero_wt"
            zero_wt.mkdir(parents=True)
            (zero_wt / "model.safetensors").write_bytes(b"")
            (zero_wt / acquire_mod._DOWNLOAD_META_FILENAME).write_text(
                json.dumps({"resolved_revision": "4" * 40}), encoding="utf-8"
            )
            (acq_dir / "registry.json").write_text(
                json.dumps({
                    "schema": "ecogym.acquired-resources/1",
                    "packages": {},
                    "models": {
                        "org/meta_only": {
                            "repo_id": "org/meta_only",
                            "requested_revision": "",
                            "revision": "main",
                            "resolved_revision": "a" * 40,
                            "local_path": str(meta_only),
                            "reason": "test",
                        },
                        "org/real_ok": {
                            "repo_id": "org/real_ok",
                            "requested_revision": "",
                            "revision": "main",
                            "resolved_revision": "1" * 40,
                            "local_path": str(real_ok),
                            "reason": "test",
                        },
                        "org/unverified": {
                            "repo_id": "org/unverified",
                            "requested_revision": "",
                            "revision": "main",
                            "resolved_revision": "2" * 40,
                            "local_path": str(unverified),
                            "reason": "test",
                        },
                        "org/cfg_only": {
                            "repo_id": "org/cfg_only",
                            "requested_revision": "",
                            "revision": "main",
                            "resolved_revision": "3" * 40,
                            "local_path": str(cfg_only),
                            "reason": "test",
                        },
                        "org/zero_wt": {
                            "repo_id": "org/zero_wt",
                            "requested_revision": "",
                            "revision": "main",
                            "resolved_revision": "4" * 40,
                            "local_path": str(zero_wt),
                            "reason": "test",
                        },
                    },
                }),
                encoding="utf-8",
            )
            dl_calls: list[dict] = []
            buf = io.StringIO()
            with (
                patch.dict(
                    os.environ,
                    {
                        "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir),
                        "ECOGYM_MODEL_RUNTIME_PYTHON": str(sys.executable),
                    },
                    clear=False,
                ),
                patch.object(
                    acquire_mod,
                    "download_model_weights",
                    side_effect=lambda rid, **kw: (dl_calls.append({"repo_id": rid, **kw}) or {"ok": True}),
                ),
                redirect_stdout(buf),
            ):
                exec(compile(replay_src or "", "mode_b_replay_v16", "exec"), {})
            self.assertEqual(len(dl_calls), 4, dl_calls)
            replayed_map = {item["repo_id"]: item["revision"] for item in dl_calls}
            # V27 vm-restore preserves requested_revision (None when "") so unpinned entries
            # never fork duplicate repo@sha keys on VM restore.
            self.assertEqual(
                replayed_map,
                {
                    "org/meta_only": None,
                    "org/unverified": None,
                    "org/cfg_only": None,
                    "org/zero_wt": None,
                },
            )
            self.assertIn("models(replayed=4,skipped=1,failed=0)", buf.getvalue())

        # Fix 6: Slim archive excludes colab/*.ipynb (zero self-reference) and matches EXPECTED_SRC_SHA
        if self.SLIM_TAR.is_file():
            actual_sha = hashlib.sha256(self.SLIM_TAR.read_bytes()).hexdigest()
            self.assertEqual(
                actual_sha, expected_sha, "dist/ecogym-src-v16-final.tar.gz SHA out of sync with notebooks"
            )
            with tarfile.open(self.SLIM_TAR, "r:gz") as tf:
                names = tf.getnames()
            self.assertFalse(
                any(n.startswith("colab/") and n.endswith(".ipynb") for n in names),
                "colab/*.ipynb MUST be excluded from slim archive to avoid self-reference",
            )
            self.assertIn("src/ecogym/task/isolation.py", names)
            self.assertIn("src/ecogym/episodes/models/sequence_features.py", names)
            self.assertIn("src/ecogym/domains/microcosm/suites/control_world_model_v2.toml", names)
            self.assertIn("src/ecogym/domains/microcosm/suites/cross_domain_control_v2.toml", names)
            self.assertIn("src/ecogym/domains/hydrology/suites/world_model_4domain_v2.toml", names)
            self.assertIn("src/ecogym/domains/hydrology/suites/world_model_5domain_v2.toml", names)


if __name__ == "__main__":
    unittest.main()
