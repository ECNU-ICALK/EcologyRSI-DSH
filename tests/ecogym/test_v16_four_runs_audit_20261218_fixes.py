"""Regression tests for all fixes derived from the 4-run live V16 forensic audit (2026-12-18).

Covers:
1. ``check_candidate`` hard blocking of non-smoke task coverage/status failures and diagnostic
   violation caps (plus ``screen_templates`` ``diagnostic_warning``), without deadlocking when
   the incumbent already violates the same constraint.
2. ``_resolve_probe_gate_incumbent`` alignment of local template probe gating with observed
   incumbent episode probe rates on naive/seed incumbents while preserving non-naive & strong
   template incumbents untouched.
3. ``relay.select_finalists`` tail-crash-aware ``calibrated_robust`` ranking (preventing a
   single-task tail crash from beating an undefeated candidate) and unverified earlier-stage
   guard when a candidate's direct final-stage child failed (including at ``limit=1``).
4. ``EpisodeTools._select_candidate`` deadlock breaking on deterministic or repeated
   ``start_pre`` failures while preserving 1st-attempt transient timeout retry and strict
   ``cand_pre`` health/floor validation.
5. Mode B autonomous discovery structured HF/PyPI URL & query propagation into
   ``discovery_handoff`` and ``search_leads``, plus prompt guidance for ``search_hf_hub`` /
   ``search_pypi``.
6. Mode B standalone sequence 3D horizon-indexed future conditioning (``futures``,
   ``known_future_columns``, ``known_future_specs``, ``future_tensor_mode="horizon_3d"``,
   end-to-end training/inference via ``worker_main`` and rendered probe template, plus legacy
   backward compatibility) and tabular unpooled ``action_future_slots`` (plus legacy compat).
7. ``Evolution._run_episode`` early ``tool_loop_aborted`` zero-submission retry when
   ``local_evaluations >= 1`` and ``elapsed < 50%`` budget (and no retry after 50% or after
   a real submission).
8. Seed ``instructions.md`` domain-agnostic time-budget and immediate-submit discipline.
"""

from __future__ import annotations

import ast
import shutil
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ecogym.episodes.agent import Session
from ecogym.episodes.judge import Evaluation, Limits, Run, calibration_pre_stage, report_of
from ecogym.episodes.models import worker_main
from ecogym.episodes.tools import LOCAL_STAGE, PRE_LOCAL_STAGE, WALK_FORWARD_SELECTION, EpisodeTools, StartCache
from ecogym.evaluation.harness import Bench
from ecogym.evaluation.suite import SuiteGates, evaluate_probe_gate
from ecogym.evolution.discovery import (
    AUTONOMOUS_MODE_B_DISCOVERY_PROMPT,
    AUTONOMOUS_MODE_B_NO_ACQUIRE_DISCOVERY_PROMPT,
)
from ecogym.evolution.evolver import (
    EvolverSettings,
    EvolverTools,
    _discover_methods,
    _resolve_probe_gate_incumbent,
    _role_future_tensor_3d,
    _role_future_tensor_specs,
    _role_future_vector,
)
from ecogym.evolution.loop import Evolution, EvolveConfig
from ecogym.evolution.relay import select_finalists
from ecogym.harness import resolve
from ecogym.kernel import clock
from ecogym.solvers.base import Genome

from .helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_eval_for_scale(bench: Bench, stage_name: str, scale: float) -> Evaluation:
    if stage_name == PRE_LOCAL_STAGE:
        pre = calibration_pre_stage(bench)
        assert pre is not None
        stg = pre[1]
    else:
        stg = bench.stage(stage_name)
    pred = stg.baseline + scale * (stg.observed - stg.baseline)
    return Evaluation(Genome(f"g{scale:.3f}"), stg, pred, np.zeros(len(stg.cells), dtype=int))


def _ok_report(bench: Bench, ev: Evaluation) -> dict:
    return report_of(bench, ev, Run(np.empty(0), "ok", [], 0.01, 0.02, ""))


def _make_col_frame(data: dict[str, np.ndarray], index: list[int] | None = None) -> object:
    class _Col:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float64)
            self.iloc = self._arr

        def to_numpy(self, dtype=np.float64, copy: bool = False) -> np.ndarray:
            return np.array(self._arr, dtype=dtype, copy=copy)

    class _MiniFrame:
        def __init__(self, mapping: dict[str, np.ndarray], idx: list[int]) -> None:
            self._data = {k: _Col(v) for k, v in mapping.items()}
            self.columns = list(mapping.keys())
            self.index = list(idx)
            self.attrs: dict[str, object] = {}

        def __len__(self) -> int:
            return len(self.index)

        def __getitem__(self, key: str) -> _Col:
            return self._data[key]

    n_rows = len(next(iter(data.values())))
    return _MiniFrame(data, index if index is not None else list(range(n_rows)))


def _relay_stage_entry(
    stage_num: int,
    entries: list[tuple[str, str, str, dict[str, float], dict | None]],
) -> dict:
    """Build a ``select_finalists`` stage dict matching ``relay.py`` contract."""

    candidates = []
    ranking = []
    for name, label, digest, per_task, base in entries:
        cand = {"name": name, "label": label, "digest": digest, "behavior": f"b_{digest}"}
        if base is not None:
            cand["base"] = dict(base)
        candidates.append(cand)
        vals = list(per_task.values())
        better = sum(1 for v in vals if v > 0.0)
        mean_delta = float(sum(vals) / len(vals))
        ranking.append({
            "name": name,
            "label": label,
            "digest": digest,
            "beats_incumbent": mean_delta > 0.0,
            "paired": len(vals),
            "better": better,
            "total_tasks": len(vals),
            "mean_delta": mean_delta,
            "win_rate": better / len(vals) if vals else 0.0,
            "mean_score": 0.25 + mean_delta,
            "task_deltas": [{"task": tid, "delta": d} for tid, d in per_task.items()],
        })
    return {"stage": stage_num, "candidates": candidates, "ranking": ranking}


def _seed_candidate(tools: EvolverTools, inc_root: Path, name: str, comment: str) -> None:
    cand_dir = tools.work / "candidates" / name
    shutil.copytree(inc_root, cand_dir, dirs_exist_ok=True)
    pred_file = cand_dir / "template" / "predictor.py"
    pred_file.write_text(pred_file.read_text(encoding="utf-8") + f"\n# {comment}\n", encoding="utf-8")
    (cand_dir / "proposal.md").write_text(
        "# Hypothesis\n"
        f"{comment}. Structured candidate change verified across all tasks with full coverage, "
        "calibrated counterfactual probes, and pre-clip physical diagnostics.\n",
        encoding="utf-8",
    )


class TestCheckCandidateCoverageAndDiagnosticsGate(unittest.TestCase):
    def _build_two_task_tools(
        self,
        tmp: str,
        *,
        max_diag_vr: float | None = 0.05,
        incumbent_episode_probe_rate: float | None = None,
    ) -> tuple[EvolverTools, str, str]:
        ws = Path(tmp) / "ws"
        inc = resolve("seed")
        bench_a = synthetic_bench(
            task=replace(synthetic_task(id="suite.smoke@1"), probes=("ctrl_sign",)),
            frame=synthetic_frame(days=90),
        )
        bench_b = synthetic_bench(
            task=replace(synthetic_task(id="suite.other@1"), probes=("ctrl_sign",)),
            frame=synthetic_frame(days=90, seed=7),
        )
        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            test="signed_rank",
            require_probes=True,
            min_probe_pass_rate=0.80,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=max_diag_vr,
        )
        tools = EvolverTools(
            root=ws,
            incumbent=inc,
            names=("a",),
            tag="audit1218",
            smoke=bench_a,
            others=[bench_b],
            runtime=SimpleNamespace(),
            limits=Limits(),
            forbidden=(),
            deadline=clock.now() + 3600.0,
            usage=dict,
            event=lambda *_: None,
            generation=1,
            suite_gates=gates,
            incumbent_episode_probe_rate=incumbent_episode_probe_rate,
        )
        _seed_candidate(tools, inc.root, "a", "audit coverage and diagnostics edit")
        return tools, bench_a.task.id, bench_b.task.id

    def test_non_smoke_low_coverage_and_error_blocked_while_preexisting_not_deadlocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools, tid_a, tid_b = self._build_two_task_tools(tmp, max_diag_vr=0.05)

            def _rep(
                score: float,
                *,
                status: str = "ok",
                cov: float = 1.0,
                pr: float = 0.90,
                diag_vr: float = 0.0,
                errors: list[str] | None = None,
            ) -> dict:
                return {
                    "status": status,
                    "score": score,
                    "coverage": cov,
                    "fit_seconds": 0.1,
                    "seconds": 0.5,
                    "errors": list(errors or []),
                    "stderr": "",
                    "cells": [],
                    "probes": {"probe_status": "ok", "probe_pass_rate": pr, "probe_passed": pr >= 0.8},
                    "diagnostics": {"count": 1, "passed": diag_vr <= 0.05, "violation_rate": diag_vr},
                }

            inc_ok = {tid_a: _rep(0.10), tid_b: _rep(0.10)}
            # 1) Run 3 g1r1c replay: smoke task 100% coverage, non-smoke task 83% coverage -> BLOCKED!
            cand_low_cov = {tid_a: _rep(0.15, cov=1.0), tid_b: _rep(0.12, cov=0.83)}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_ok),
                patch.object(tools, "_judge_template", return_value=cand_low_cov),
            ):
                res_low = tools.check_candidate("a")
            self.assertFalse(res_low["ok"])
            self.assertAlmostEqual(res_low["smoke"]["min_coverage"], 0.83, places=4)
            self.assertTrue(
                any("非 smoke 任务" in p and tid_b in p for p in res_low["problems"]),
                res_low["problems"],
            )

            # 2) Non-smoke task crashes (status="error", cov=0.0) -> BLOCKED!
            cand_err = {tid_a: _rep(0.15, cov=1.0), tid_b: _rep(0.0, status="error", cov=0.0, errors=["ValueError"])}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_ok),
                patch.object(tools, "_judge_template", return_value=cand_err),
            ):
                res_err = tools.check_candidate("a")
            self.assertFalse(res_err["ok"])
            self.assertTrue(
                any("非 smoke 任务" in p and tid_b in p for p in res_err["problems"]),
                res_err["problems"],
            )

            # 3) Pre-existing broken incumbent non-smoke task (inc cov=0.80):
            #    candidate improves to 0.85 -> NOT deadlocked (warning only);
            #    candidate worsens to 0.60 -> BLOCKED!
            inc_broken = {tid_a: _rep(0.10), tid_b: _rep(0.05, cov=0.80)}
            cand_improved = {tid_a: _rep(0.15), tid_b: _rep(0.08, cov=0.85)}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_broken),
                patch.object(tools, "_judge_template", return_value=cand_improved),
            ):
                res_imp = tools.check_candidate("a")
            self.assertFalse(any("非 smoke 任务" in p for p in res_imp["problems"]), res_imp["problems"])
            self.assertTrue(any("已有" in w and tid_b in w for w in res_imp["warnings"]), res_imp["warnings"])

            cand_worse = {tid_a: _rep(0.15), tid_b: _rep(0.08, cov=0.60)}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_broken),
                patch.object(tools, "_judge_template", return_value=cand_worse),
            ):
                res_worse = tools.check_candidate("a")
            self.assertFalse(res_worse["ok"])
            self.assertTrue(
                any("非 smoke 任务" in p and tid_b in p for p in res_worse["problems"]),
                res_worse["problems"],
            )

    def test_diagnostic_violation_above_cap_blocked_in_check_candidate_and_warned_in_screen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools, tid_a, tid_b = self._build_two_task_tools(tmp, max_diag_vr=0.05)

            def _rep(score: float, *, diag_vr: float) -> dict:
                return {
                    "status": "ok",
                    "score": score,
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.5,
                    "errors": [],
                    "stderr": "",
                    "cells": [],
                    "probes": {"probe_status": "ok", "probe_pass_rate": 0.90, "probe_passed": True},
                    "diagnostics": {"count": 1, "passed": diag_vr <= 0.05, "violation_rate": diag_vr},
                }

            inc_clean = {tid_a: _rep(0.10, diag_vr=0.0), tid_b: _rep(0.10, diag_vr=0.0)}
            # Run 4 g1r2b replay: 99.48% diagnostic violation > 5% cap -> BLOCKED!
            cand_viol = {tid_a: _rep(0.20, diag_vr=0.0), tid_b: _rep(0.20, diag_vr=0.9948)}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_clean),
                patch.object(tools, "_judge_template", return_value=cand_viol),
            ):
                res_viol = tools.check_candidate("a")
            self.assertFalse(res_viol["ok"])
            self.assertTrue(
                any("诊断门控未通过" in p and "99.48%" in p and tid_b in p for p in res_viol["problems"]),
                res_viol["problems"],
            )

            # V26 strict diagnostic gate (no silent preexisting_diag warning downgrade):
            # Even when incumbent already violated cap (0.20), a candidate still above cap (0.10 > 0.05) is
            # HARD-BLOCKED so it cannot waste a full outer round; fixing violation below cap (0.03 <= 0.05) passes!
            inc_viol = {tid_a: _rep(0.10, diag_vr=0.0), tid_b: _rep(0.10, diag_vr=0.20)}
            cand_still_above_vr = {tid_a: _rep(0.15, diag_vr=0.0), tid_b: _rep(0.15, diag_vr=0.10)}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_viol),
                patch.object(tools, "_judge_template", return_value=cand_still_above_vr),
            ):
                res_above = tools.check_candidate("a")
            self.assertFalse(res_above["ok"])
            self.assertTrue(any("诊断门控未通过" in p for p in res_above["problems"]), res_above["problems"])

            cand_fixed_vr = {tid_a: _rep(0.15, diag_vr=0.0), tid_b: _rep(0.15, diag_vr=0.03)}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_viol),
                patch.object(tools, "_judge_template", return_value=cand_fixed_vr),
            ):
                res_fixed = tools.check_candidate("a")
            self.assertFalse(any("诊断门控" in p for p in res_fixed["problems"]), res_fixed["problems"])

            cand_worse_vr = {tid_a: _rep(0.15, diag_vr=0.0), tid_b: _rep(0.15, diag_vr=0.35)}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_viol),
                patch.object(tools, "_judge_template", return_value=cand_worse_vr),
            ):
                res_worse = tools.check_candidate("a")
            self.assertFalse(res_worse["ok"])
            self.assertTrue(any("诊断门控未通过" in p for p in res_worse["problems"]), res_worse["problems"])

            # screen_templates also surfaces diagnostic_warning + note early
            vdir = tools.work / "variants" / "v_diag"
            vdir.mkdir(parents=True)
            (vdir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_clean),
                patch.object(tools, "_judge_template", return_value=cand_viol),
                patch.object(tools, "_judge_template_pre", return_value={}),
            ):
                scr = tools.screen_templates(["v_diag"], scope="full")
            v_item = scr["variants"][0]
            self.assertIn("diagnostic_warning", v_item)
            self.assertIn("99.48%", v_item["diagnostic_warning"])
            self.assertIn("诊断违例预警", scr["note"])

    def test_check_candidate_status_regression_simultaneous_timeout_nan_cov_and_none_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            inc = resolve("seed")
            bench_a = synthetic_bench(task=synthetic_task(id="suite.smoke@1"), frame=synthetic_frame(days=90))
            bench_b = synthetic_bench(task=synthetic_task(id="suite.timeout@1"), frame=synthetic_frame(days=90, seed=7))
            bench_c = synthetic_bench(task=synthetic_task(id="suite.lowcov@1"), frame=synthetic_frame(days=90, seed=11))
            tools = EvolverTools(
                root=ws,
                incumbent=inc,
                names=("a",),
                tag="edge1218",
                smoke=bench_a,
                others=[bench_b, bench_c],
                runtime=SimpleNamespace(),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 3600.0,
                usage=dict,
                event=lambda *_: None,
                generation=1,
                suite_gates=None,
            )
            _seed_candidate(tools, inc.root, "a", "edge coverage and status regression test")
            tid_a, tid_b, tid_c = bench_a.task.id, bench_b.task.id, bench_c.task.id

            def _rep(score: float, *, status: str = "ok", cov: float = 1.0, errors: list[str] | None = None) -> dict:
                return {
                    "status": status,
                    "score": score,
                    "coverage": cov,
                    "fit_seconds": 0.1,
                    "seconds": 0.5,
                    "errors": list(errors or []),
                    "stderr": "",
                    "cells": [],
                }

            # 1) Status regression: incumbent had status="ok", cov=0.85; candidate crashes at same cov -> BLOCKED!
            inc_low_ok = {tid_a: _rep(0.10), tid_b: _rep(0.10), tid_c: _rep(0.05, status="ok", cov=0.85)}
            cand_err_same_cov = {
                tid_a: _rep(0.15),
                tid_b: _rep(0.15),
                tid_c: _rep(0.05, status="error", cov=0.85, errors=["RuntimeError"]),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_low_ok),
                patch.object(tools, "_judge_template", return_value=cand_err_same_cov),
            ):
                res_sreg = tools.check_candidate("a")
            self.assertFalse(res_sreg["ok"])
            self.assertTrue(
                any("非 smoke 任务" in p and tid_c in p for p in res_sreg["problems"]),
                res_sreg["problems"],
            )

            # 2) Simultaneous non-smoke timeout (tid_b) AND low coverage (tid_c) -> both reported, no dup tid_b
            inc_ok = {tid_a: _rep(0.10), tid_b: _rep(0.10), tid_c: _rep(0.10)}
            cand_both = {
                tid_a: _rep(0.15),
                tid_b: _rep(0.0, status="timeout", cov=0.0, errors=["timeout"]),
                tid_c: _rep(0.12, status="ok", cov=0.80),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_ok),
                patch.object(tools, "_judge_template", return_value=cand_both),
            ):
                res_both = tools.check_candidate("a")
            self.assertFalse(res_both["ok"])
            timeout_msgs = [p for p in res_both["problems"] if "裁判超时" in p]
            cov_msgs = [p for p in res_both["problems"] if "非 smoke 任务" in p]
            self.assertEqual(len(timeout_msgs), 1)
            self.assertIn(tid_b, timeout_msgs[0])
            self.assertEqual(len(cov_msgs), 1)
            self.assertIn(tid_c, cov_msgs[0])
            self.assertNotIn(tid_b, cov_msgs[0])

            # 3) NaN coverage on non-smoke task -> min_coverage is finite 0.0 and blocked (suite_gates=None safe)
            cand_nan = {tid_a: _rep(0.15), tid_b: _rep(0.15), tid_c: _rep(0.10, status="ok", cov=float("nan"))}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_ok),
                patch.object(tools, "_judge_template", return_value=cand_nan),
            ):
                res_nan = tools.check_candidate("a")
            self.assertFalse(res_nan["ok"])
            self.assertEqual(res_nan["smoke"]["min_coverage"], 0.0)
            self.assertTrue(any("非 smoke 任务" in p and tid_c in p for p in res_nan["problems"]))


class TestNaiveIncumbentProbeFloorAlignment(unittest.TestCase):
    def test_naive_seed_incumbent_aligns_with_episode_probe_rate_while_preserving_strong_incumbent(self) -> None:
        self.assertFalse(hasattr(EvolverTools, "_naive_incumbent_probe_floor"))
        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            require_probes=True,
            min_probe_pass_rate=0.80,
            probe_regression_tol=0.02,
        )
        # 1) Run 3 / Run 4 naive seed incumbent (score=0.0, ref_probes=0.0%, episode probe=77.25%)
        ref_naive = {"t1": {"probe_status": "failed", "probe_pass_rate": 0.0, "probe_passed": False}}
        ref_reports_naive = {"t1": {"status": "ok", "score": 0.0, "coverage": 1.0}}
        eff_p, eff_r = _resolve_probe_gate_incumbent(
            ref_naive, gates, 0.7725, ref_reports=ref_reports_naive
        )
        self.assertIsNone(eff_p)
        self.assertAlmostEqual(eff_r or 0.0, 0.7725, places=4)

        # 2) Naive seed incumbent with high episode probe (0.92 > min_rate 0.80):
        #    - non-fast-track caps hard floor at min_rate=0.80 (decoupling Run #1 deadlock)
        #    - fast_track=True preserves full uncapped 0.92!
        eff_p_nft, eff_r_nft = _resolve_probe_gate_incumbent(
            ref_naive, gates, 0.92, ref_reports=ref_reports_naive, fast_track=False
        )
        self.assertIsNone(eff_p_nft)
        self.assertAlmostEqual(eff_r_nft or 0.0, 0.80, places=4)

        eff_p_cap, eff_r_cap = _resolve_probe_gate_incumbent(
            ref_naive, gates, 0.92, ref_reports=ref_reports_naive, fast_track=True
        )
        self.assertIsNone(eff_p_cap)
        self.assertAlmostEqual(eff_r_cap or 0.0, 0.92, places=4)

        # 3) Non-naive tuned incumbent (score=0.25 > 0.05, ref_probes=0.55): keep ref_probes unchanged!
        ref_tuned = {"t1": {"probe_status": "ok", "probe_pass_rate": 0.55, "probe_passed": False}}
        ref_reports_tuned = {"t1": {"status": "ok", "score": 0.25, "coverage": 1.0}}
        eff_p_t, eff_r_t = _resolve_probe_gate_incumbent(
            ref_tuned, gates, 0.85, ref_reports=ref_reports_tuned
        )
        self.assertIs(eff_p_t, ref_tuned)
        self.assertIsNone(eff_r_t)

        # 4) Strong template incumbent (ref_probes=0.85 >= 0.80): keep ref_probes even if score=0.0!
        ref_strong = {"t1": {"probe_status": "ok", "probe_pass_rate": 0.85, "probe_passed": False}}
        eff_p_s, eff_r_s = _resolve_probe_gate_incumbent(
            ref_strong, gates, 0.95, ref_reports=ref_reports_naive
        )
        self.assertIs(eff_p_s, ref_strong)
        self.assertIsNone(eff_r_s)

        # 4b) Real cross_domain@1 suite min_probe_pass_rate=0.70:
        #     Run 3 G0 (ep=0.7725) -> eff=0.7725 -> required=max(0.70, 0.7725 - 0.02)=75.25%;
        #     Run 4 G0 (ep=0.6672) -> eff=0.6672 -> required=64.72%
        gates_70 = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
        )
        eff_p70_r3_nft, eff_r70_r3_nft = _resolve_probe_gate_incumbent(
            ref_naive, gates_70, 0.7725, ref_reports=ref_reports_naive, fast_track=False
        )
        self.assertIsNone(eff_p70_r3_nft)
        self.assertAlmostEqual(eff_r70_r3_nft or 0.0, 0.70, places=4)

        eff_p70_r3, eff_r70_r3 = _resolve_probe_gate_incumbent(
            ref_naive, gates_70, 0.7725, ref_reports=ref_reports_naive, fast_track=True
        )
        self.assertIsNone(eff_p70_r3)
        self.assertAlmostEqual(eff_r70_r3 or 0.0, 0.7725, places=4)
        v_r3 = evaluate_probe_gate(
            {"t1": {"probe_status": "ok", "probe_pass_rate": 0.65, "probe_passed": False}},
            gates_70,
            incumbent_probes=eff_p70_r3,
            incumbent_pass_rate=eff_r70_r3,
        )
        self.assertFalse(v_r3.passed)
        self.assertAlmostEqual(v_r3.required_pass_rate or 0.0, 0.7525, places=4)

        eff_p70_r4, eff_r70_r4 = _resolve_probe_gate_incumbent(
            ref_naive, gates_70, 0.6672, ref_reports=ref_reports_naive
        )
        self.assertIsNone(eff_p70_r4)
        self.assertAlmostEqual(eff_r70_r4 or 0.0, 0.6672, places=4)
        v_r4 = evaluate_probe_gate(
            {"t1": {"probe_status": "ok", "probe_pass_rate": 0.60, "probe_passed": False}},
            gates_70,
            incumbent_probes=eff_p70_r4,
            incumbent_pass_rate=eff_r70_r4,
        )
        self.assertFalse(v_r4.passed)
        self.assertAlmostEqual(v_r4.required_pass_rate or 0.0, 0.6472, places=4)

        # 5) End-to-end check_candidate on Run 3 scenario: 60% candidate BLOCKED (floor 75.25%), 76% PASSES!
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            inc = resolve("seed")
            bench = synthetic_bench(
                task=replace(synthetic_task(id="suite.t1@1"), probes=("ctrl_sign",)),
                frame=synthetic_frame(days=90),
            )
            tools = EvolverTools(
                root=ws,
                incumbent=inc,
                names=("a",),
                tag="probe_align",
                smoke=bench,
                runtime=SimpleNamespace(),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 3600.0,
                usage=dict,
                event=lambda *_: None,
                generation=1,
                suite_gates=gates,
                incumbent_episode_probe_rate=0.7725,
            )
            _seed_candidate(tools, inc.root, "a", "probe align edit")
            tid = bench.task.id
            inc_rep = {
                tid: {
                    "status": "ok",
                    "score": 0.0,
                    "coverage": 1.0,
                    "seconds": 0.5,
                    "cells": [],
                    "probes": {"probe_status": "failed", "probe_pass_rate": 0.0, "probe_passed": False},
                }
            }

            def _cand_rep(pr: float) -> dict:
                return {
                    tid: {
                        "status": "ok",
                        "score": 0.15,
                        "coverage": 1.0,
                        "fit_seconds": 0.1,
                        "seconds": 0.5,
                        "errors": [],
                        "stderr": "",
                        "cells": [],
                        "probes": {"probe_status": "ok", "probe_pass_rate": pr, "probe_passed": pr >= 0.8},
                    }
                }

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=_cand_rep(0.60)),
            ):
                res_60 = tools.check_candidate("a")
            self.assertFalse(res_60["ok"])
            self.assertAlmostEqual(res_60["smoke"]["probe_gate"]["required_pass_rate"], 0.7525, places=4)

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=_cand_rep(0.76)),
            ):
                res_76 = tools.check_candidate("a")
            self.assertFalse(any("探针门控" in p for p in res_76["problems"]), res_76["problems"])


class TestRelayTailCrashAndUnverifiedStageGuard(unittest.TestCase):
    def test_run1_g2_undefeated_beats_tail_crashing_candidate(self) -> None:
        # Run 1 G2 replay: g2r2b (4/4 wins, +0.0911) vs g2r2a (3/4 wins, mean +0.099, 1 task crashes -0.095)
        s1 = _relay_stage_entry(1, [
            ("r1a", "g2r1a", "d_r1a", {"t1": 0.04, "t2": 0.03, "t3": 0.02, "t4": 0.01}, None),
        ])
        s2 = _relay_stage_entry(2, [
            (
                "r2a", "g2r2a", "d_r2a",
                {"t1": 0.18, "t2": 0.17, "t3": 0.14, "t4": -0.095},
                {"digest": "d_r1a", "label": "g2r1a"},
            ),
            (
                "r2b", "g2r2b", "d_r2b",
                {"t1": 0.12, "t2": 0.11, "t3": 0.09, "t4": 0.0444},
                {"digest": "d_r1a", "label": "g2r1a"},
            ),
        ])
        chosen = select_finalists([s1, s2], limit=1)
        self.assertEqual(len(chosen), 1)
        self.assertEqual(chosen[0]["digest"], "d_r2b")
        self.assertGreater(chosen[0]["relay_origin"]["calibrated_delta"], 0.0)

    def test_run3_g1_unverified_runnerup_with_failed_child_filtered_at_limit_one(self) -> None:
        # Run 3 G1 replay: S1 g1r1c had a tail crash (-0.0829) AND its direct S2 child g1r2b went 0/4 (-0.0682).
        # At limit=1, g1r1c must NOT be promoted when no S2 candidate succeeded!
        s1 = _relay_stage_entry(1, [
            ("r1c", "g1r1c", "d_r1c", {"t1": 0.09, "t2": 0.06, "t3": 0.053, "t4": -0.0829}, None),
        ])
        s2_fail = _relay_stage_entry(2, [
            (
                "r2b", "g1r2b", "d_r2b",
                {"t1": -0.05, "t2": -0.07, "t3": -0.08, "t4": -0.0728},
                {"digest": "d_r1c", "label": "g1r1c"},
            ),
        ])
        chosen = select_finalists([s1, s2_fail], limit=1)
        self.assertEqual(chosen, [])

        # Also if an S2 winner exists alongside g1r1c, g1r1c is still filtered out even at limit=2.
        s2_with_winner = _relay_stage_entry(2, [
            (
                "r2b", "g1r2b", "d_r2b",
                {"t1": -0.05, "t2": -0.07, "t3": -0.08, "t4": -0.0728},
                {"digest": "d_r1c", "label": "g1r1c"},
            ),
            (
                "r2a", "g1r2a", "d_r2a",
                {"t1": 0.05, "t2": 0.04, "t3": 0.03, "t4": 0.02},
                {"digest": "d_r1a", "label": "g1r1a"},
            ),
        ])
        chosen2 = select_finalists([s1, s2_with_winner], limit=2)
        self.assertEqual([c["digest"] for c in chosen2], ["d_r2a"])


class TestPreFoldUnavailableDeadlockBreaker(unittest.TestCase):
    def _make_episode_tools(self, tmp: str) -> tuple[EpisodeTools, Bench]:
        bench = synthetic_bench(frame=synthetic_frame(days=120))
        root = Path(tmp) / "ep"
        (root / "submission").mkdir(parents=True)
        start_dir = root / "start"
        start_dir.mkdir(parents=True)
        (root / "submission" / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
        (start_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
        start_ev = _make_eval_for_scale(bench, LOCAL_STAGE, 0.20)
        start_rep = _ok_report(bench, start_ev)
        tools = EpisodeTools(
            root=root,
            bench=bench,
            runtime=SimpleNamespace(),
            limits=Limits(),
            deadline=clock.now() + 3600.0,
            usage=dict,
            event=lambda *_: None,
            start={
                "status": "ok",
                "healthy": True,
                "local": start_rep,
                "program": start_dir,
                "evaluation": start_ev,
                "digest": "start_dig",
            },
            selection_policy=WALK_FORWARD_SELECTION,
        )
        return tools, bench

    def test_persistent_start_pre_timeout_breaks_deadlock_while_preserving_first_retry_and_cand_pre_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools, bench = self._make_episode_tools(tmp)
            cand_uq = _make_eval_for_scale(bench, LOCAL_STAGE, 0.55)
            cand_uq_rep = _ok_report(bench, cand_uq)
            cand_pre_good = _make_eval_for_scale(bench, PRE_LOCAL_STAGE, 0.45)
            cand_pre_collapse = _make_eval_for_scale(bench, PRE_LOCAL_STAGE, -0.50)

            timeout_rep = {"status": "fit_timeout", "score": None, "coverage": 0.0, "errors": ["fit_timeout"]}
            err_rep = {"status": "error", "score": None, "coverage": 0.0, "errors": ["ZeroDivisionError"]}
            ok_pre_rep = _ok_report(bench, cand_pre_good)
            collapse_pre_rep = _ok_report(bench, cand_pre_collapse)

            # 1) First start_pre timeout -> retryable pre_fold_unavailable (preserves transient timeout behavior)
            with patch("ecogym.episodes.tools.judge_program", return_value=(timeout_rep, None)):
                _acc1, sel1 = tools._selection(
                    cand_uq_rep, cand_uq, cand_uq_rep, program=tools.root / "submission", digest="cand_d1"
                )
            self.assertFalse(sel1["passed"])
            self.assertEqual(sel1["reason"], "pre_fold_unavailable")
            self.assertTrue(sel1["pre_retryable"])

            # 2) Second consecutive start_pre timeout (Run 3 ep:cae93d01bcc0 deadlock) -> checks cand_pre & accepts!
            start_prog = Path(tools.start["program"])

            def _fake_judge(_bench, prog, _stage, *_a, **_kw):
                if Path(prog) == start_prog:
                    return timeout_rep, None
                return ok_pre_rep, cand_pre_good

            with patch("ecogym.episodes.tools.judge_program", side_effect=_fake_judge):
                _acc2, sel2 = tools._selection(
                    cand_uq_rep, cand_uq, cand_uq_rep, program=tools.root / "submission", digest="cand_d2"
                )
            self.assertTrue(sel2["passed"], sel2)
            self.assertTrue(sel2.get("start_pre_unhealthy"))
            self.assertAlmostEqual(sel2["pre_score"], ok_pre_rep["score"], places=4)

            # 3) Once start_pre_unhealthy is set, a candidate that ITSELF fails pre-fold is rejected!
            with patch("ecogym.episodes.tools.judge_program", return_value=(err_rep, None)):
                _acc3, sel_bad_cand = tools._selection(
                    cand_uq_rep, cand_uq, cand_uq_rep, program=tools.root / "submission", digest="cand_bad"
                )
            self.assertFalse(sel_bad_cand["passed"])
            self.assertEqual(sel_bad_cand["reason"], "pre_fold_invalid")

            # 4) Once start_pre_unhealthy is set, a candidate that collapses on pre-fold (< pre_floor) is rejected!
            with patch("ecogym.episodes.tools.judge_program", return_value=(collapse_pre_rep, cand_pre_collapse)):
                _acc4, sel_collapse = tools._selection(
                    cand_uq_rep, cand_uq, cand_uq_rep, program=tools.root / "submission", digest="cand_collapse"
                )
            self.assertFalse(sel_collapse["passed"])
            self.assertEqual(sel_collapse["reason"], "pre_fold_regression")

    def test_deterministic_non_timeout_start_pre_error_immediately_enters_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools, bench = self._make_episode_tools(tmp)
            cand_uq = _make_eval_for_scale(bench, LOCAL_STAGE, 0.55)
            cand_uq_rep = _ok_report(bench, cand_uq)
            cand_pre_good = _make_eval_for_scale(bench, PRE_LOCAL_STAGE, 0.45)
            err_rep = {"status": "error", "score": None, "coverage": 0.0, "errors": ["KeyError('x')"]}
            ok_pre_rep = _ok_report(bench, cand_pre_good)
            start_prog = Path(tools.start["program"])

            def _fake_judge(_bench, prog, _stage, *_a, **_kw):
                if Path(prog) == start_prog:
                    return err_rep, None
                return ok_pre_rep, cand_pre_good

            with patch("ecogym.episodes.tools.judge_program", side_effect=_fake_judge):
                _acc, sel = tools._selection(
                    cand_uq_rep, cand_uq, cand_uq_rep, program=tools.root / "submission", digest="cand_det"
                )
            self.assertTrue(sel["passed"], sel)
            self.assertTrue(sel.get("start_pre_unhealthy"))

    def test_cancelled_start_pre_never_marks_unhealthy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools, bench = self._make_episode_tools(tmp)
            cand_uq = _make_eval_for_scale(bench, LOCAL_STAGE, 0.55)
            cand_uq_rep = _ok_report(bench, cand_uq)
            cancel_rep = {"status": "cancelled", "score": None, "coverage": 0.0, "errors": ["cancelled"]}
            with patch("ecogym.episodes.tools.judge_program", return_value=(cancel_rep, None)):
                _acc, sel = tools._selection(
                    cand_uq_rep, cand_uq, cand_uq_rep, program=tools.root / "submission", digest="cand_cancel"
                )
            self.assertFalse(sel["passed"])
            self.assertEqual(sel["reason"], "pre_fold_unavailable")
            self.assertFalse(getattr(tools, "_start_pre_unhealthy", False))
            self.assertFalse(bool(tools.start.get("pre_unhealthy")))

    def test_start_pre_unhealthy_submit_verdict_start_cache_isolation_and_transient_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bench = synthetic_bench(frame=synthetic_frame(days=120))
            shared_cache = StartCache()
            cand_uq = _make_eval_for_scale(bench, LOCAL_STAGE, 0.55)
            cand_uq_rep = _ok_report(bench, cand_uq)
            start_ev = _make_eval_for_scale(bench, LOCAL_STAGE, 0.20)
            start_rep = _ok_report(bench, start_ev)
            cand_pre_good = _make_eval_for_scale(bench, PRE_LOCAL_STAGE, 0.45)
            cand_pre_collapse = _make_eval_for_scale(bench, PRE_LOCAL_STAGE, -0.50)
            ok_pre_rep = _ok_report(bench, cand_pre_good)
            collapse_pre_rep = _ok_report(bench, cand_pre_collapse)
            timeout_rep = {"status": "fit_timeout", "score": None, "coverage": 0.0, "errors": ["fit_timeout"]}

            def _mk_ep(sub_name: str, start_digest: str) -> EpisodeTools:
                ep_root = Path(tmp) / sub_name
                (ep_root / "submission").mkdir(parents=True)
                (ep_root / "work" / "submission").mkdir(parents=True)
                start_dir = ep_root / "start"
                start_dir.mkdir(parents=True)
                for p in (
                    ep_root / "submission" / "predictor.py",
                    ep_root / "work" / "submission" / "predictor.py",
                    start_dir / "predictor.py",
                ):
                    p.write_text("class Predictor:\n    pass\n", encoding="utf-8")
                return EpisodeTools(
                    root=ep_root,
                    bench=bench,
                    runtime=SimpleNamespace(),
                    limits=Limits(),
                    deadline=clock.now() + 3600.0,
                    usage=dict,
                    event=lambda *_: None,
                    start={
                        "status": "ok",
                        "healthy": True,
                        "local": start_rep,
                        "program": start_dir,
                        "evaluation": start_ev,
                        "digest": start_digest,
                    },
                    start_cache=shared_cache,
                    selection_policy=WALK_FORWARD_SELECTION,
                )

            # 1) Transient timeout then healthy start_pre resets _start_pre_failures to 0 & populates StartCache
            ep_healthy = _mk_ep("ep_healthy", "healthy_start_dig")
            shared_cache.get_or_judge(
                bench, "healthy_start_dig", ep_healthy.limits, lambda: (start_rep, start_ev)
            )
            start_pre_ok = _make_eval_for_scale(bench, PRE_LOCAL_STAGE, 0.20)
            start_pre_ok_rep = _ok_report(bench, start_pre_ok)
            start_prog_h = Path(ep_healthy.start["program"])
            start_calls_h = [0]

            def _transient_then_ok(_bench, prog, _stage, *_a, **_kw):
                if Path(prog) == start_prog_h:
                    start_calls_h[0] += 1
                    # _start_pre_evaluation invokes judge_program once per _selection, so fail 1st call
                    if start_calls_h[0] <= 1:
                        return timeout_rep, None
                    return start_pre_ok_rep, start_pre_ok
                return ok_pre_rep, cand_pre_good

            with patch("ecogym.episodes.tools.judge_program", side_effect=_transient_then_ok):
                _a1, s1 = ep_healthy._selection(
                    cand_uq_rep, cand_uq, cand_uq_rep, program=ep_healthy.root / "submission", digest="d_h1"
                )
                self.assertEqual(s1["reason"], "pre_fold_unavailable")
                self.assertEqual(ep_healthy._start_pre_failures, 1)
                _a2, s2 = ep_healthy._selection(
                    cand_uq_rep, cand_uq, cand_uq_rep, program=ep_healthy.root / "submission", digest="d_h2"
                )
            self.assertTrue(s2["passed"], s2)
            self.assertEqual(ep_healthy._start_pre_failures, 0)
            self.assertFalse(ep_healthy._start_pre_unhealthy)
            found_h, cached_h = shared_cache.get_pre(bench, "healthy_start_dig", ep_healthy.limits)
            self.assertTrue(found_h)
            self.assertIs(cached_h, start_pre_ok)

            # 2) Unhealthy start in another episode does NOT poison StartCache for healthy_start_dig,
            #    and submit() formats an explicit Chinese verdict when cand_pre collapses (< pre_floor).
            ep_broken = _mk_ep("ep_broken", "broken_start_dig")
            ep_broken._start_pre_unhealthy = True
            ep_broken.start["pre_unhealthy"] = True
            with (
                patch.object(
                    ep_broken,
                    "_run_local",
                    return_value=(
                        1,
                        "cand_col",
                        ep_broken.root / "submission",
                        cand_uq_rep,
                        True,
                        {
                            "policy": WALK_FORWARD_SELECTION,
                            "passed": False,
                            "reason": "pre_fold_regression",
                            "start_pre_unhealthy": True,
                            "pre_score": round(cand_pre_collapse.score(), 4),
                            "pre_floor": -0.05,
                            "candidate_score": cand_uq_rep["score"],
                        },
                    ),
                ),
                patch.object(ep_broken, "_audit_submission", return_value=([], None)),
            ):
                sub_res = ep_broken.submit("collapse check")
            self.assertFalse(sub_res["replaces_start"])
            self.assertIn("更早拟合折得分", sub_res["verdict"])
            self.assertIn("-0.0500", sub_res["verdict"])
            # Healthy template remains cached and unaffected in shared StartCache
            found_after, cached_after = shared_cache.get_pre(bench, "healthy_start_dig", ep_healthy.limits)
            self.assertTrue(found_after)
            self.assertIs(cached_after, start_pre_ok)
            # And collapse path in _selection includes pre_floor
            with patch("ecogym.episodes.tools.judge_program", return_value=(collapse_pre_rep, cand_pre_collapse)):
                _ac, sel_c = ep_broken._selection(
                    cand_uq_rep, cand_uq, cand_uq_rep, program=ep_broken.root / "submission", digest="d_col2"
                )
            self.assertEqual(sel_c["reason"], "pre_fold_regression")
            self.assertIn("pre_floor", sel_c)


class TestModeBRegistryDiscoveryHandoff(unittest.TestCase):
    def test_hf_and_pypi_tool_urls_and_queries_match_in_discovery_handoff(self) -> None:
        self.assertIn("search_hf_hub", AUTONOMOUS_MODE_B_DISCOVERY_PROMPT)
        self.assertIn("search_pypi", AUTONOMOUS_MODE_B_DISCOVERY_PROMPT)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traj = root / "traj"
            traj.mkdir()
            bench = synthetic_bench(frame=synthetic_frame(days=90))
            mctx = SimpleNamespace(
                enabled=True,
                config=SimpleNamespace(
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    model_acquire_enabled=True,
                ),
            )

            hf_hit = [{"url": "https://huggingface.co/acme/ts-foundation-r2", "title": "acme/ts-foundation-r2"}]
            pypi_hit = [{"url": "https://pypi.org/project/neural-ts-kit/", "title": "neural-ts-kit 0.4.2"}]

            def _fake_agent(*, tools, **_kw):
                tmap = {t.name: t for t in tools}
                hf_res = tmap["search_hf_hub"].handler(query="time series foundation")
                pypi_res = tmap["search_pypi"].handler(package_name="neural-ts-kit")
                self.assertEqual(hf_res["count"], 1)
                self.assertEqual(pypi_res["count"], 1)
                tmap["record_discovery"].handler(
                    lane="competitive",
                    method="Foundational TS Adapter",
                    family="pretrained_adapter",
                    source="https://huggingface.co/acme/ts-foundation-r2",
                    year=2026,
                    evidence="Supports exogenous known-future covariates on multi-horizon benchmarks.",
                    idea="Acquire weights via download_model_weights and attach causal control head.",
                    applicability="Suitable for multi-horizon known-future forecasting under GPU budget.",
                )
                tmap["record_discovery"].handler(
                    lane="practical",
                    method="Lightweight Exogenous Ridge Package",
                    family="linear_exog_pkg",
                    source="https://pypi.org/project/neural-ts-kit/",
                    year=2025,
                    evidence="Fast CPU/GPU package verified on PyPI.",
                    idea="Install via install_model_package for low-variance baseline member.",
                    applicability="Works across short and long series with zero extra overhead.",
                )
                return Session(
                    status="finished",
                    exit_code=0,
                    killed=False,
                    seconds=1.0,
                    tokens=100,
                    metered_tokens=100,
                    llm_calls=1,
                    answered_calls=1,
                    failed_calls=0,
                    refused_calls=0,
                    final_text="done",
                    trajectory={},
                    activity={},
                )

            with (
                patch("ecogym.evolution.evolver.make_gateway", return_value=Mock()),
                patch("ecogym.evolution.evolver.run_agent", side_effect=_fake_agent),
                patch("ecogym.evolution.evolver._call_search_hf_hub", return_value=hf_hit),
                patch("ecogym.evolution.evolver._call_search_pypi", return_value=pypi_hit),
            ):
                handoff, _session = _discover_methods(
                    root=root / "disc",
                    trajectory=traj,
                    runtime=None,  # type: ignore[arg-type]
                    settings=EvolverSettings(minutes=4, tokens=400),
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    limits=Limits(),
                    started=clock.now(),
                    cancel=None,
                    observe_search=Mock(),
                    model_context=mctx,
                )

            self.assertEqual(handoff["status"], "complete", handoff)
            self.assertEqual(handoff["unmatched_records"], 0)
            self.assertEqual(len(handoff["records"]), 2)
            self.assertGreaterEqual(handoff["distinct_queries"], 2)
            self.assertGreaterEqual(handoff["sources_returned"], 2)
            self.assertTrue(handoff.get("search_leads"))

    def test_mode_b_no_acquire_prompt_omits_unregistered_registry_tools(self) -> None:
        self.assertNotIn("search_hf_hub", AUTONOMOUS_MODE_B_NO_ACQUIRE_DISCOVERY_PROMPT)
        self.assertNotIn("search_pypi", AUTONOMOUS_MODE_B_NO_ACQUIRE_DISCOVERY_PROMPT)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traj = root / "traj"
            traj.mkdir()
            bench = synthetic_bench(frame=synthetic_frame(days=90))
            mctx_no_acq = SimpleNamespace(
                enabled=True,
                config=SimpleNamespace(
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    model_acquire_enabled=False,
                ),
            )
            seen: dict[str, object] = {}

            def _capture_agent(*, prompt, tools, **_kw):
                seen["prompt"] = prompt
                seen["tool_names"] = [t.name for t in tools]
                return Session("finished", 0, False, 0.5, 50, 50, 1, 1, 0, 0, "done", {}, {})

            with (
                patch("ecogym.evolution.evolver.make_gateway", return_value=Mock()),
                patch("ecogym.evolution.evolver.run_agent", side_effect=_capture_agent),
            ):
                _discover_methods(
                    root=root / "disc_no_acq",
                    trajectory=traj,
                    runtime=None,  # type: ignore[arg-type]
                    settings=EvolverSettings(minutes=4, tokens=400),
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    limits=Limits(),
                    started=clock.now(),
                    cancel=None,
                    observe_search=Mock(),
                    model_context=mctx_no_acq,
                )
            self.assertEqual(seen["prompt"], AUTONOMOUS_MODE_B_NO_ACQUIRE_DISCOVERY_PROMPT)
            self.assertNotIn("search_hf_hub", seen["tool_names"])  # type: ignore[arg-type]
            self.assertNotIn("search_pypi", seen["tool_names"])  # type: ignore[arg-type]


class TestModeBSequence3DFutureAndTabularActionSlots(unittest.TestCase):
    def _make_multi_action_prefix_items(self) -> list[dict]:
        rng = np.random.default_rng(123)
        n = 96
        t = np.arange(n, dtype=np.float64)
        u_pos = 0.5 + 0.3 * np.sin(t / 5.0) + rng.normal(0.0, 0.05, n)
        u_neg = 0.5 + 0.3 * np.cos(t / 7.0) + rng.normal(0.0, 0.05, n)
        env = np.sin(t * 2.0 * np.pi / 24.0) + rng.normal(0.0, 0.1, n)
        y = np.zeros(n, dtype=np.float64)
        for i in range(1, n):
            y[i] = 0.7 * y[i - 1] + 1.5 * (u_pos[i] - u_pos[i - 1]) - 1.5 * (u_neg[i] - u_neg[i - 1]) + 0.2 * env[i]
        horizons = [1, 3, 6]
        max_h = max(horizons)
        fit_future = np.zeros((n, max_h, 3), dtype=np.float64)
        for i in range(n):
            for h in range(1, max_h + 1):
                pos = min(n - 1, i + h)
                fit_future[i, h - 1, 0] = u_pos[pos]
                fit_future[i, h - 1, 1] = u_neg[pos]
                fit_future[i, h - 1, 2] = env[pos]
        item_with_fut = {
            "task_id": "multi.ctrl@1",
            "stage": "calibration_fit_prefix",
            "columns": ["y_a", "u_pos", "u_neg", "env_a"],
            "values": np.column_stack([y, u_pos, u_neg, env]),
            "future_columns": ["u_pos", "u_neg", "env_a"],
            "fit_future": fit_future,
            "spec": {
                "task": "multi.ctrl@1",
                "targets": ["y_a"],
                "horizons": horizons,
                "step": "1h",
                "season_steps": 24,
                "columns": [
                    {"name": "y_a", "role": "target"},
                    {"name": "u_pos", "role": "action"},
                    {"name": "u_neg", "role": "action"},
                    {"name": "env_a", "role": "environment"},
                ],
                "known_future_columns": ["u_pos", "u_neg", "env_a"],
                "known_future_specs": [
                    {"name": "u_pos", "role": "action"},
                    {"name": "u_neg", "role": "action"},
                    {"name": "env_a", "role": "environment"},
                ],
                "future_pairings": {"u_pos": "u_pos", "u_neg": "u_neg", "env_a": "env_a"},
            },
        }
        # Second heterogeneous task with different columns and NO fit_future (tests mixed suite!)
        y2 = 2.0 + 0.4 * np.sin(t / 4.0) + rng.normal(0.0, 0.05, n)
        x2 = rng.normal(0.0, 1.0, n)
        item_no_fut = {
            "task_id": "other.nofut@1",
            "stage": "calibration_fit_prefix",
            "columns": ["z_b", "env_b"],
            "values": np.column_stack([y2, x2]),
            "spec": {
                "task": "other.nofut@1",
                "targets": ["z_b"],
                "horizons": [1, 3],
                "step": "1d",
                "season_steps": 1,
                "columns": [
                    {"name": "z_b", "role": "target"},
                    {"name": "env_b", "role": "environment"},
                ],
            },
        }
        return [item_with_fut, item_no_fut]

    def test_sequence_horizon_3d_futures_end_to_end_and_legacy_compat(self) -> None:
        prefix_items = self._make_multi_action_prefix_items()
        payload, ch_ind, schema = EvolverTools._prepare_standalone_train_data(
            prefix_items, is_sequence=True, feature_schema={}
        )
        self.assertTrue(ch_ind)
        self.assertEqual(schema.get("future_tensor_mode"), "horizon_3d")
        self.assertEqual(schema.get("action_future_slots"), 2)
        self.assertIn("futures", payload)
        self.assertEqual(len(payload["futures"]), 2)
        self.assertIsNotNone(payload["futures"][0])
        self.assertIsNone(payload["futures"][1])
        # (2 action slots + 3 remaining role buckets) * 2 ([step_dz, path_dz]) = 10 future channels
        self.assertEqual(payload["futures"][0].shape, (96, 6, 10))
        fut_cols = payload["spec"]["known_future_columns"]
        fut_specs = payload["spec"]["known_future_specs"]
        self.assertEqual(len(fut_cols), 10)
        self.assertEqual(len(fut_specs), 10)
        self.assertEqual(
            worker_main._action_future_col_indices(fut_cols, len(fut_cols), future_specs=fut_specs),
            [0, 1, 2, 3],
        )

        # Verify opposite-sign controls stay separated in _role_future_tensor_3d
        t_len = 8
        vals_syn = np.zeros((t_len, 3), dtype=np.float64)
        fut_syn = np.zeros((t_len, 3, 2), dtype=np.float64)
        fut_syn[:, :, 0] = 2.5
        fut_syn[:, :, 1] = -2.5
        fb_syn = {"action": [(0, 1, 0.0, 1.0), (1, 2, 0.0, 1.0)], "environment": [], "state": [], "other": []}
        ten = _role_future_tensor_3d(vals_syn, fut_syn, fb_syn, action_slots=2, min_horizons=3)
        assert ten is not None
        self.assertEqual(ten.shape, (t_len, 3, 10))
        self.assertTrue(np.allclose(ten[:, :, 0:2], 2.5))
        self.assertTrue(np.allclose(ten[:, :, 2:4], -2.5))

        # Train a real standalone sequence artifact via worker_main (builtin_ridge_mlp always available)
        with tempfile.TemporaryDirectory() as tmp:
            art_dir = Path(tmp) / "art"
            arrays: dict[str, np.ndarray] = {}
            for idx, h_arr in enumerate(payload["histories"]):
                arrays[f"history_{idx}"] = h_arr
            for idx, f_arr in enumerate(payload["futures"]):
                if f_arr is not None:
                    arrays[f"future_{idx}"] = f_arr
            saved = worker_main._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_nn",
                arrays,
                art_dir,
                device="cpu",
                config={"lookback": 12},
                seed=0,
                spec=payload["spec"],
            )
            self.assertEqual(saved["config"].get("future_columns"), fut_cols)

            # Render probe template and run real inference through worker_main._predict_from_artifact!
            wpath = art_dir / saved["weights_filename"]
            art_manifest = {"kind": "sequence_nn", "trainer": "builtin_ridge_mlp", "config": saved["config"]}
            tpl_dir = Path(tmp) / "tpl"
            EvolverTools._render_artifact_probe_template(
                tpl_dir,
                "d" * 64,
                "sequence_nn",
                "seq_h3d",
                is_sequence=True,
                channel_independent=True,
                feature_schema=schema,
            )
            src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
            ast.parse(src)
            seen_payloads: list[dict] = []

            def _real_predict(_dig: str, body: dict, *, spec: dict | None = None, **_kw):
                if not isinstance(body, dict):
                    raise TypeError("worker-level mock expects prebuilt dict body")
                seen_payloads.append({"body": body, "spec": spec})
                pred_arrays, pred_meta = worker_main._predict_from_artifact(
                    wpath, art_manifest, body, device="cpu", spec=spec
                )
                fc = pred_arrays["forecasts"]
                return {tname: fc[i].tolist() for i, tname in enumerate(pred_meta["targets"])}

            stub_mod = types.ModuleType("ecogym_models")
            stub_mod.predict_artifact = _real_predict  # type: ignore[attr-defined]
            ns: dict[str, object] = {}
            with patch.dict(sys.modules, {"ecogym_models": stub_mod}):
                exec(compile(src, "predictor.py", "exec"), ns)
                p = ns["Predictor"](prefix_items[0]["spec"])  # type: ignore[operator]
                v0 = prefix_items[0]["values"]
                hf0 = _make_col_frame({"y_a": v0[:, 0], "u_pos": v0[:, 1], "u_neg": v0[:, 2], "env_a": v0[:, 3]})
                ff0 = prefix_items[0]["fit_future"]
                p.fit(hf0, future={"u_pos": ff0[:, :, 0], "u_neg": ff0[:, :, 1], "env_a": ff0[:, :, 2]})
                fut_lo = _make_col_frame({
                    "u_pos": np.full(6, -1.0),
                    "u_neg": np.full(6, 0.5),
                    "env_a": np.zeros(6),
                })
                fut_hi = _make_col_frame({
                    "u_pos": np.full(6, 2.5),
                    "u_neg": np.full(6, 0.5),
                    "env_a": np.zeros(6),
                })
                out_lo = p.forecast(hf0, future=fut_lo)
                out_hi = p.forecast(hf0, future=fut_hi)
            self.assertEqual(len(seen_payloads), 2)
            self.assertIn("future", seen_payloads[0]["body"])
            self.assertEqual(seen_payloads[0]["body"]["future"].shape, (6, 10))
            self.assertEqual(seen_payloads[0]["spec"]["known_future_columns"], fut_cols)
            self.assertEqual(seen_payloads[0]["spec"]["known_future_specs"], fut_specs)
            self.assertTrue(np.all(np.isfinite(out_lo["y_a"])))
            self.assertTrue(np.all(np.isfinite(out_hi["y_a"])))
            self.assertFalse(np.allclose(out_lo["y_a"], out_hi["y_a"]))

            # Train/inference exact numerical parity at the final prefix origin t = n - 1:
            with patch.dict(sys.modules, {"ecogym_models": stub_mod}):
                p.forecast(
                    hf0,
                    future=_make_col_frame({
                        "u_pos": ff0[-1, :, 0],
                        "u_neg": ff0[-1, :, 1],
                        "env_a": ff0[-1, :, 2],
                    }),
                )
            self.assertTrue(
                np.allclose(seen_payloads[-1]["body"]["future"], payload["futures"][0][-1], atol=1e-10),
                "inference _step_fut_matrix must match training _role_future_tensor_3d bit-for-bit",
            )

            # Legacy sequence artifact without future_tensor_mode="horizon_3d" omits payload["future"]
            legacy_dir = Path(tmp) / "tpl_legacy"
            legacy_schema = {
                k: v for k, v in schema.items() if k not in ("future_tensor_mode", "future_columns", "future_specs")
            }
            EvolverTools._render_artifact_probe_template(
                legacy_dir,
                "e" * 64,
                "sequence_nn",
                "seq_legacy",
                is_sequence=True,
                channel_independent=True,
                feature_schema=legacy_schema,
            )
            legacy_src = (legacy_dir / "predictor.py").read_text(encoding="utf-8")
            legacy_bodies: list[dict] = []
            stub_leg = types.ModuleType("ecogym_models")
            stub_leg.predict_artifact = lambda _d, body, spec=None: (  # type: ignore[attr-defined]
                legacy_bodies.append(dict(body)) or {"y": [0.0, 0.0, 0.0]}
            )
            ns_leg: dict[str, object] = {}
            with patch.dict(sys.modules, {"ecogym_models": stub_leg}):
                exec(compile(legacy_src, "predictor.py", "exec"), ns_leg)
                pl = ns_leg["Predictor"](prefix_items[0]["spec"])  # type: ignore[operator]
                pl.fit(hf0, future={"u_pos": ff0[:, :, 0], "u_neg": ff0[:, :, 1], "env_a": ff0[:, :, 2]})
                pl.forecast(hf0, future=fut_hi)
            self.assertNotIn("future", legacy_bodies[0])

    def test_tabular_unpooled_action_future_slots_and_legacy_compat(self) -> None:
        prefix_items = self._make_multi_action_prefix_items()
        payload, ch_ind, schema = EvolverTools._prepare_standalone_train_data(
            prefix_items, is_sequence=False, feature_schema={}
        )
        self.assertTrue(ch_ind)
        self.assertEqual(schema.get("action_future_slots"), 2)
        self.assertEqual(schema.get("role_future_slots"), {"action": 2, "environment": 1, "state": 0, "other": 0})
        # V2 tabular_features: 9 lag + 4 season + 16 role exog + (2 action + 1 env + 0 empty)*3 = 38 features
        self.assertEqual(payload["X_train"].shape[1], 38)
        self.assertTrue(np.all(np.isfinite(payload["X_train"])))

        # Opposite-sign controls stay unpooled in _role_future_vector(action_slots=2)
        vals = np.zeros((4, 3), dtype=np.float64)
        fut = np.zeros((4, 2, 2), dtype=np.float64)
        fut[:, :, 0] = 3.0
        fut[:, :, 1] = -3.0
        fb = {"action": [(0, 1, 0.0, 1.0), (1, 2, 0.0, 1.0)], "environment": [], "state": [], "other": []}
        vec2 = _role_future_vector(vals, 0, 1, fut, fb, action_slots=2)
        self.assertEqual(vec2.shape, (15,))
        self.assertTrue(np.allclose(vec2[0:3], 3.0))
        self.assertTrue(np.allclose(vec2[3:6], -3.0))
        # Default action_slots=1 remains 12-wide backward compatible
        vec1 = _role_future_vector(vals, 0, 1, fut, fb)
        self.assertEqual(vec1.shape, (12,))

        # Rendered tabular probe template matches exact width (44) & preserves opposite-sign action slots
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "tab_tpl"
            EvolverTools._render_artifact_probe_template(
                tdir,
                "f" * 64,
                "gbdt",
                "tab_multi_act",
                is_sequence=False,
                channel_independent=True,
                feature_schema=schema,
            )
            src = (tdir / "predictor.py").read_text(encoding="utf-8")
            ast.parse(src)
            seen_X: list[np.ndarray] = []
            stub_mod = types.ModuleType("ecogym_models")
            stub_mod.predict_artifact = lambda _d, body, **_kw: (  # type: ignore[attr-defined]
                seen_X.append(np.asarray(body["X_test"], dtype=np.float64).copy())
                or np.zeros(len(body["X_test"]), dtype=np.float64)
            )
            ns: dict[str, object] = {}
            with patch.dict(sys.modules, {"ecogym_models": stub_mod}):
                exec(compile(src, "predictor.py", "exec"), ns)
                p = ns["Predictor"](prefix_items[0]["spec"])  # type: ignore[operator]
                v0 = prefix_items[0]["values"]
                hf0 = _make_col_frame({"y_a": v0[:, 0], "u_pos": v0[:, 1], "u_neg": v0[:, 2], "env_a": v0[:, 3]})
                ff0 = prefix_items[0]["fit_future"]
                p.fit(hf0, future={"u_pos": ff0[:, :, 0], "u_neg": ff0[:, :, 1], "env_a": ff0[:, :, 2]})
                p.forecast(
                    hf0,
                    future=_make_col_frame({
                        "u_pos": np.full(6, 3.0),
                        "u_neg": np.full(6, -3.0),
                        "env_a": np.zeros(6),
                    }),
                )
            self.assertEqual(seen_X[0].shape, (3, 38))
            # Slot 0 (u_pos) positive at col 29..31; Slot 1 (u_neg) negative at col 32..34
            self.assertGreater(float(seen_X[0][0, 29]), 1.0)
            self.assertLess(float(seen_X[0][0, 32]), -1.0)

            # Legacy V1 tabular artifact (without V2 role/version keys) stays 41-wide!
            leg_dir = Path(tmp) / "tab_leg"
            leg_schema = {
                k: v
                for k, v in schema.items()
                if k not in ("action_future_slots", "role_future_slots", "tabular_feature_version")
            }
            EvolverTools._render_artifact_probe_template(
                leg_dir,
                "1" * 64,
                "gbdt",
                "tab_leg",
                is_sequence=False,
                channel_independent=True,
                feature_schema=leg_schema,
            )
            leg_src = (leg_dir / "predictor.py").read_text(encoding="utf-8")
            leg_X: list[np.ndarray] = []
            stub_leg = types.ModuleType("ecogym_models")
            stub_leg.predict_artifact = lambda _d, body, **_kw: (  # type: ignore[attr-defined]
                leg_X.append(np.asarray(body["X_test"], dtype=np.float64).copy())
                or np.zeros(len(body["X_test"]), dtype=np.float64)
            )
            ns_leg: dict[str, object] = {}
            with patch.dict(sys.modules, {"ecogym_models": stub_leg}):
                exec(compile(leg_src, "predictor.py", "exec"), ns_leg)
                pl = ns_leg["Predictor"](prefix_items[0]["spec"])  # type: ignore[operator]
                pl.fit(hf0, future={"u_pos": ff0[:, :, 0], "u_neg": ff0[:, :, 1], "env_a": ff0[:, :, 2]})
                pl.forecast(
                    hf0,
                    future=_make_col_frame({
                        "u_pos": np.full(6, 1.0),
                        "u_neg": np.full(6, 1.0),
                        "env_a": np.zeros(6),
                    }),
                )
            self.assertEqual(leg_X[0].shape, (3, 41))

    def test_role_future_tensor_specs_tags_action_channels(self) -> None:
        cols, specs = _role_future_tensor_specs(action_slots=3)
        self.assertEqual(len(cols), 12)
        self.assertEqual(len(specs), 12)
        self.assertEqual([s["role"] for s in specs[:6]], ["action"] * 6)
        self.assertNotIn("action", [s["role"] for s in specs[6:]])

    def test_sequence_horizon_3d_mixed_horizons_never_misaligns_step_indices(self) -> None:
        # Regression for h_fut == len(trained_horizons) < max(trained_horizons) corruption:
        # Task 1 horizons=[1, 2, 4] (max=4) + Task 2 horizons=[1, 4, 8] -> union [1, 2, 4, 8] (n_h=4).
        # Both training and inference must emit H_fut >= 8 so h=4 indexes lead step 4 (index 3), NOT step 3 (index 2)!
        rng = np.random.default_rng(77)
        n = 48

        def _mk(tid: str, hs: list[int], step_vals: list[float]) -> dict:
            vals = np.column_stack([rng.normal(0.0, 1.0, n), rng.normal(0.0, 1.0, n)])
            vals[-1, 1] = 0.0
            ff = np.zeros((n, max(hs), 1), dtype=np.float64)
            for k, sv in enumerate(step_vals):
                ff[:, k, 0] = sv
            return {
                "task_id": tid,
                "stage": "calibration_fit_prefix",
                "columns": ["y", "u"],
                "values": vals,
                "future_columns": ["u"],
                "fit_future": ff,
                "spec": {
                    "task": tid,
                    "targets": ["y"],
                    "horizons": hs,
                    "step": "1h",
                    "season_steps": 1,
                    "columns": [{"name": "y", "role": "target"}, {"name": "u", "role": "action"}],
                    "known_future_columns": ["u"],
                    "known_future_specs": [{"name": "u", "role": "action"}],
                    "future_pairings": {"u": "u"},
                },
            }

        it1 = _mk("halign.t1@1", [1, 2, 4], [1.0, 2.0, 3.0, 4.0])
        it2 = _mk("halign.t2@1", [1, 4, 8], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        payload, ch_ind, schema = EvolverTools._prepare_standalone_train_data(
            [it1, it2], is_sequence=True, feature_schema={}
        )
        self.assertTrue(ch_ind)
        self.assertEqual(payload["spec"]["horizons"], [1, 2, 4, 8])
        self.assertEqual(schema.get("trained_max_horizon"), 8)
        self.assertEqual(payload["futures"][0].shape, (n, 8, 8))
        # Training window extraction: index 2 (h=4) must equal step 4 (row[3]), NOT step 3 (row[2])!
        win = worker_main._extract_future_window(payload["futures"][0], n - 1, [1, 2, 4, 8])
        self.assertAlmostEqual(float(win[2, 0]), float(payload["futures"][0][-1, 3, 0]), places=10)
        self.assertGreater(abs(float(win[2, 0]) - float(payload["futures"][0][-1, 2, 0])), 0.2)

        # Inference rendered template must also emit shape (8, 8) and map h=4 -> exact step 4!
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "tpl_halign"
            EvolverTools._render_artifact_probe_template(
                tdir,
                "a" * 64,
                "sequence_nn",
                "seq_halign",
                is_sequence=True,
                channel_independent=True,
                feature_schema=schema,
            )
            src = (tdir / "predictor.py").read_text(encoding="utf-8")
            seen_futs: list[np.ndarray] = []
            stub_mod = types.ModuleType("ecogym_models")
            stub_mod.predict_artifact = lambda _d, body, spec=None: (  # type: ignore[attr-defined]
                seen_futs.append(np.asarray(body["future"], dtype=np.float64).copy()) or {"y": [0.0, 0.0, 0.0]}
            )
            ns: dict[str, object] = {}
            with patch.dict(sys.modules, {"ecogym_models": stub_mod}):
                exec(compile(src, "predictor.py", "exec"), ns)
                p = ns["Predictor"](it1["spec"])  # type: ignore[operator]
                hf1 = _make_col_frame({"y": it1["values"][:, 0], "u": it1["values"][:, 1]})
                p.fit(hf1, future={"u": it1["fit_future"][:, :, 0]})
                p.forecast(hf1, future=_make_col_frame({"u": np.array([1.0, 2.0, 3.0, 4.0])}))
            self.assertEqual(seen_futs[0].shape, (8, 8))
            np.testing.assert_allclose(seen_futs[0], payload["futures"][0][-1], atol=1e-10)
            norm_inf = worker_main._normalize_predict_future(
                seen_futs[0],
                [1, 2, 4, 8],
                8,
                np.zeros(8),
                np.zeros(8),
                np.ones(8),
            )
            self.assertAlmostEqual(float(norm_inf[2, 0]), float(seen_futs[0][3, 0]), places=10)

    def test_sequence_cross_domain_partitioned_torch_dataset_pure_numpy(self) -> None:
        # Exercise worker_main._prepare_torch_sequence_dataset (pure NumPy) on a cross-domain suite mirroring
        # 1h 4-action continuous tasks ([1, 6, 24]) + 1d 1-action segmented tasks ([1, 2, 3], NaN barriers).
        rng = np.random.default_rng(42)
        t_a = 120
        vals_a = rng.normal(10.0, 2.0, (t_a, 11))
        fut_a = rng.normal(10.0, 2.0, (t_a, 24, 8))
        item_a = {
            "task_id": "domA.ctrl@1",
            "stage": "calibration_fit_prefix",
            "columns": ["t1", "t2", "t3", "a1", "a2", "a3", "a4", "w1", "w2", "w3", "w4"],
            "values": vals_a,
            "future_columns": ["a1", "a2", "a3", "a4", "fw1", "fw2", "fw3", "fw4"],
            "fit_future": fut_a,
            "spec": {
                "task": "domA.ctrl@1",
                "targets": ["t1", "t2", "t3"],
                "horizons": [1, 6, 24],
                "step": "1h",
                "season_steps": 24,
                "columns": [
                    {"name": "t1", "role": "state"}, {"name": "t2", "role": "state"}, {"name": "t3", "role": "state"},
                    {"name": "a1", "role": "action"}, {"name": "a2", "role": "action"},
                    {"name": "a3", "role": "action"}, {"name": "a4", "role": "action"},
                    {"name": "w1", "role": "environment"}, {"name": "w2", "role": "environment"},
                    {"name": "w3", "role": "environment"}, {"name": "w4", "role": "environment"},
                    {"name": "fw1", "role": "forecast"}, {"name": "fw2", "role": "forecast"},
                    {"name": "fw3", "role": "forecast"}, {"name": "fw4", "role": "forecast"},
                ],
                "known_future_columns": ["a1", "a2", "a3", "a4", "fw1", "fw2", "fw3", "fw4"],
                "known_future_specs": [
                    {"name": "a1", "role": "action"}, {"name": "a2", "role": "action"},
                    {"name": "a3", "role": "action"}, {"name": "a4", "role": "action"},
                    {"name": "fw1", "role": "forecast"}, {"name": "fw2", "role": "forecast"},
                    {"name": "fw3", "role": "forecast"}, {"name": "fw4", "role": "forecast"},
                ],
                "future_pairings": {"fw1": "w1", "fw2": "w2", "fw3": "w3", "fw4": "w4"},
            },
        }
        segs: list[int] = []
        rows_b: list[np.ndarray] = []
        for w in range(5):
            blk = rng.normal(3.0, 0.5, (18, 5))
            blk[:, 2] = (rng.random(18) < 0.2).astype(float)
            rows_b.append(blk)
            segs.extend([w] * 18)
            if w < 4:
                rows_b.append(np.full((3, 5), np.nan))
                segs.extend([-1] * 3)
        vals_b = np.vstack(rows_b)
        seg_b = np.asarray(segs, dtype=np.int64)
        t_b = vals_b.shape[0]
        fut_b = np.full((t_b, 3, 3), np.nan)
        for i in range(t_b):
            for h in range(1, 4):
                if i + h < t_b and seg_b[i] >= 0 and seg_b[i + h] == seg_b[i]:
                    fut_b[i, h - 1, :] = vals_b[i + h, 2:5]
        item_b = {
            "task_id": "domB.ctrl@1",
            "stage": "calibration_fit_prefix",
            "columns": ["p1", "p2", "act0", "env1", "env2"],
            "values": vals_b,
            "segment_id": seg_b,
            "future_columns": ["act0", "env1", "env2"],
            "fit_future": fut_b,
            "spec": {
                "task": "domB.ctrl@1",
                "targets": ["p1", "p2"],
                "horizons": [1, 2, 3],
                "step": "1d",
                "season_steps": 1,
                "columns": [
                    {"name": "p1", "role": "state"}, {"name": "p2", "role": "state"},
                    {"name": "act0", "role": "action"},
                    {"name": "env1", "role": "environment"}, {"name": "env2", "role": "environment"},
                ],
                "known_future_columns": ["act0", "env1", "env2"],
                "known_future_specs": [
                    {"name": "act0", "role": "action"},
                    {"name": "env1", "role": "environment"}, {"name": "env2", "role": "environment"},
                ],
                "future_pairings": {},
            },
        }
        payload, ch_ind, schema = EvolverTools._prepare_standalone_train_data(
            [item_a, item_b], is_sequence=True, feature_schema={}
        )
        self.assertTrue(ch_ind)
        self.assertEqual(schema["action_future_slots"], 4)
        self.assertEqual(schema["env_future_slots"], 4)
        self.assertEqual(schema["trained_max_horizon"], 24)
        for f_arr in payload["futures"]:
            # V29 preserves per-column environment future slots (4 action + 4 env + 2 other = 10 slots × 2 = 20)
            self.assertEqual(f_arr.shape[1:], (24, 20))

        # Partition A (1h, horizons=[1, 6, 24]) and Partition B (1d, horizons=[1, 2, 3])
        ds_a = worker_main._prepare_torch_sequence_dataset(
            payload["histories"][0],
            1,
            [1, 6, 24],
            {"lookback": 24},
            extra_histories=payload["histories"][1:3],
            future=payload["futures"][0],
            extra_futures=payload["futures"][1:3],
            future_columns=payload["spec"]["known_future_columns"],
            future_specs=payload["spec"]["known_future_specs"],
            season_steps=24,
            targets=["y"],
            segment_id=payload["segment_ids"][0],
            extra_segment_ids=payload["segment_ids"][1:3],
        )
        ds_b = worker_main._prepare_torch_sequence_dataset(
            payload["histories"][3],
            1,
            [1, 2, 3],
            {"lookback": 12},
            extra_histories=payload["histories"][4:5],
            future=payload["futures"][3],
            extra_futures=payload["futures"][4:5],
            future_columns=payload["spec"]["known_future_columns"],
            future_specs=payload["spec"]["known_future_specs"],
            season_steps=1,
            targets=["y"],
            segment_id=payload["segment_ids"][3],
            extra_segment_ids=payload["segment_ids"][4:5],
        )
        for ds in (ds_a, ds_b):
            self.assertEqual(ds["n_fut"], 20)
            self.assertEqual(ds["action_future_indices"], [0, 1, 2, 3, 4, 5, 6, 7])
            self.assertEqual(ds["fw"].shape[1:], (3, 20))
            self.assertTrue(np.all(np.isfinite(ds["fw"])))
            self.assertTrue(np.all(np.isfinite(ds["yw"])))

    def test_sequence_multivariate_channel_independent_false_propagates_shared_futures_and_legacy_compat(self) -> None:
        rng = np.random.default_rng(99)
        n = 64
        t = np.arange(n, dtype=np.float64)
        u0 = np.sin(t / 4.0) + rng.normal(0.0, 0.05, n)
        e0 = np.cos(t / 6.0)
        y1 = 0.6 * np.roll(u0, 1) + 1.8 * u0 + rng.normal(0.0, 0.05, n)
        y2 = -1.4 * u0 + 0.3 * e0 + rng.normal(0.0, 0.05, n)
        ff = np.zeros((n, 4, 2), dtype=np.float64)
        for i in range(n):
            for h in range(1, 5):
                pos = min(n - 1, i + h)
                ff[i, h - 1, 0] = u0[pos]
                ff[i, h - 1, 1] = e0[pos]
        items = [
            {
                "task_id": f"homog.t{k}@1",
                "stage": "calibration_fit_prefix",
                "columns": ["y1", "y2", "u0", "e0"],
                "values": np.column_stack([y1 + k * 0.1, y2 - k * 0.1, u0, e0]),
                "future_columns": ["u0", "e0"],
                "fit_future": ff,
                "spec": {
                    "task": f"homog.t{k}@1",
                    "targets": ["y1", "y2"],
                    "horizons": [1, 2, 4],
                    "step": "1h",
                    "season_steps": 1,
                    "columns": [
                        {"name": "y1", "role": "target"},
                        {"name": "y2", "role": "target"},
                        {"name": "u0", "role": "action"},
                        {"name": "e0", "role": "environment"},
                    ],
                    "known_future_columns": ["u0", "e0"],
                    "known_future_specs": [
                        {"name": "u0", "role": "action"},
                        {"name": "e0", "role": "environment"},
                    ],
                },
            }
            for k in (1, 2)
        ]
        payload, ch_ind, schema = EvolverTools._prepare_standalone_train_data(
            items, is_sequence=True, feature_schema={"channel_independent": False}
        )
        self.assertFalse(ch_ind)
        self.assertEqual(schema.get("shared_future_columns"), ["u0", "e0"])
        self.assertEqual(schema.get("trained_max_horizon"), 4)
        self.assertEqual(payload["spec"].get("known_future_columns"), ["u0", "e0"])
        self.assertEqual(
            worker_main._action_future_col_indices(
                payload["spec"]["known_future_columns"],
                2,
                future_specs=payload["spec"]["known_future_specs"],
            ),
            [0],
        )
        self.assertIn("fit_future", payload["tasks"]["homog.t1@1"])
        self.assertEqual(payload["tasks"]["homog.t1@1"]["fit_future"].shape, (n, 4, 2))

        with tempfile.TemporaryDirectory() as tmp:
            art_dir = Path(tmp) / "art_mv"
            arrays = {}
            for idx, (_tid, tdata) in enumerate(sorted(payload["tasks"].items())):
                arrays[f"history_{idx}"] = tdata["values"]
                arrays[f"future_{idx}"] = tdata["fit_future"]
            saved = worker_main._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_nn",
                arrays,
                art_dir,
                device="cpu",
                config={"lookback": 8},
                seed=0,
                spec=payload["spec"],
            )
            self.assertEqual(saved["config"].get("future_columns"), ["u0", "e0"])
            wpath = art_dir / saved["weights_filename"]
            art_manifest = {"kind": "sequence_nn", "trainer": "builtin_ridge_mlp", "config": saved["config"]}

            tdir = Path(tmp) / "tpl_mv"
            EvolverTools._render_artifact_probe_template(
                tdir,
                "b" * 64,
                "sequence_nn",
                "mv_fut",
                is_sequence=True,
                channel_independent=False,
                feature_schema=schema,
            )
            src = (tdir / "predictor.py").read_text(encoding="utf-8")
            ast.parse(src)
            seen_mv: list[dict] = []

            def _pred_mv(_d: str, body: dict, *, spec: dict | None = None):
                seen_mv.append({"body": body, "spec": spec})
                pa, pm = worker_main._predict_from_artifact(wpath, art_manifest, body, device="cpu", spec=spec)
                fc = pa["forecasts"]
                return {tn: fc[i].tolist() for i, tn in enumerate(pm["targets"])}

            stub_mv = types.ModuleType("ecogym_models")
            stub_mv.predict_artifact = _pred_mv  # type: ignore[attr-defined]
            ns_mv: dict[str, object] = {}
            hf = _make_col_frame({"y1": y1, "y2": y2, "u0": u0, "e0": e0})
            with patch.dict(sys.modules, {"ecogym_models": stub_mv}):
                exec(compile(src, "predictor.py", "exec"), ns_mv)
                pmv = ns_mv["Predictor"](items[0]["spec"])  # type: ignore[operator]
                out_lo = pmv.forecast(hf, future=_make_col_frame({"u0": np.full(4, -2.0), "e0": np.zeros(4)}))
                out_hi = pmv.forecast(hf, future=_make_col_frame({"u0": np.full(4, 2.0), "e0": np.zeros(4)}))
            self.assertIn("future", seen_mv[0]["body"])
            self.assertEqual(seen_mv[0]["body"]["future"].shape, (4, 2))
            self.assertEqual(seen_mv[0]["spec"]["known_future_columns"], ["u0", "e0"])
            self.assertFalse(np.allclose(out_lo["y1"], out_hi["y1"]))

            # Legacy multivariate schema (no shared_future_columns) omits payload["future"]
            leg_dir = Path(tmp) / "tpl_mv_leg"
            EvolverTools._render_artifact_probe_template(
                leg_dir,
                "c" * 64,
                "sequence_nn",
                "mv_leg",
                is_sequence=True,
                channel_independent=False,
                feature_schema={"shared_targets": ["y1", "y2"], "shared_exog": ["u0", "e0"]},
            )
            leg_bodies: list[dict] = []
            stub_leg = types.ModuleType("ecogym_models")
            stub_leg.predict_artifact = lambda _d, body, spec=None: (  # type: ignore[attr-defined]
                leg_bodies.append(dict(body)) or {"y1": [0.0], "y2": [0.0]}
            )
            ns_leg: dict[str, object] = {}
            with patch.dict(sys.modules, {"ecogym_models": stub_leg}):
                exec(compile((leg_dir / "predictor.py").read_text(encoding="utf-8"), "predictor.py", "exec"), ns_leg)
                pl = ns_leg["Predictor"](items[0]["spec"])  # type: ignore[operator]
                pl.forecast(hf, future=_make_col_frame({"u0": np.full(4, 2.0), "e0": np.zeros(4)}))
            self.assertNotIn("future", leg_bodies[0])


class TestEarlyToolLoopAbortedRetry(unittest.TestCase):
    def test_early_tool_loop_aborted_with_local_eval_retries_once_and_late_abort_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench(frame=synthetic_frame(days=90))
            suite = SimpleNamespace(
                id="s",
                name="s",
                train=(bench.task.id,),
                tasks=lambda _split="train": [bench.task],
                gates=SuiteGates(min_delta=0.005, confidence=0.95, test="bootstrap"),
            )
            cfg = EvolveConfig(suite="s", minutes=45.0, retries=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.db")
            evo.benches = {bench.task.id: bench}
            harness = resolve("seed")
            snap = SimpleNamespace(until=None, guidance={bench.task.id: None})

            # Case 1: Run 4 ep:2858ac98f0d9 replay — tool_loop_aborted at 763s (<50% of 2700s),
            # local_evaluations=1, submissions=0, positive starting score -> MUST retry once!
            calls_early = [0]

            def _run_early(*_a, **_kw):
                calls_early[0] += 1
                if calls_early[0] == 1:
                    return {
                        "episode": "ep:early1",
                        "status": "finished",
                        "score": 0.28,
                        "predictions": None,
                        "seconds": 763.4,
                        "tokens": 1000,
                        "metered_tokens": 1000,
                        "submissions": 0,
                        "local_evaluations": 1,
                        "tool_loop_aborted": True,
                        "scored": {"status": "ok", "score": 0.28},
                    }
                return {
                    "episode": "ep:early2",
                    "status": "finished",
                    "score": 0.35,
                    "predictions": None,
                    "seconds": 900.0,
                    "tokens": 1200,
                    "metered_tokens": 1200,
                    "submissions": 1,
                    "local_evaluations": 2,
                    "tool_loop_aborted": False,
                    "scored": {"status": "ok", "score": 0.35},
                }

            with patch("ecogym.evolution.loop.run_episode", side_effect=_run_early):
                entry = evo._episode(
                    "evo:test", 1, harness, "candidate", "a", bench.task, 0, snap, "plan:1", 1
                )
            self.assertEqual(calls_early[0], 2)
            self.assertEqual(entry.get("degenerate_reruns"), 1)
            self.assertAlmostEqual(entry["score"], 0.35, places=4)

            # Case 2: V26 closed TLA retry/reuse partition (Dead Zone 2):
            # tool_loop_aborted with submissions=0 and no valid workspace ratchet IS unusable and retried once,
            # whereas a valid auto_workspace_ratchet recovery is healthy and NOT retried!
            calls_late = [0]

            def _run_late(*_a, **_kw):
                calls_late[0] += 1
                return {
                    "episode": f"ep:late{calls_late[0]}",
                    "status": "finished",
                    "score": 0.28,
                    "predictions": None,
                    "seconds": 2100.0,
                    "tokens": 1000,
                    "metered_tokens": 1000,
                    "submissions": 0,
                    "local_evaluations": 1,
                    "tool_loop_aborted": True,
                    "scored": {"status": "ok", "score": 0.28},
                }

            with patch("ecogym.evolution.loop.run_episode", side_effect=_run_late):
                entry_late = evo._episode(
                    "evo:test", 1, harness, "candidate", "b", bench.task, 0, snap, "plan:1", 1
                )
            self.assertEqual(calls_late[0], 2)
            self.assertEqual(entry_late.get("degenerate_reruns"), 1)

            calls_ratchet = [0]

            def _run_ratchet(*_a, **_kw):
                calls_ratchet[0] += 1
                return {
                    "episode": "ep:ratchet1",
                    "status": "finished",
                    "score": 0.28,
                    "predictions": None,
                    "seconds": 2100.0,
                    "tokens": 1000,
                    "metered_tokens": 1000,
                    "submissions": 0,
                    "local_evaluations": 1,
                    "tool_loop_aborted": True,
                    "scored": {"status": "ok", "score": 0.28, "auto_workspace_ratchet": True},
                }

            with patch("ecogym.evolution.loop.run_episode", side_effect=_run_ratchet):
                entry_ratchet = evo._episode(
                    "evo:test", 1, harness, "candidate", "b", bench.task, 1, snap, "plan:1", 1
                )
            self.assertEqual(calls_ratchet[0], 1)
            self.assertNotIn("degenerate_reruns", entry_ratchet)

            # Case 3: Early tool_loop_aborted AFTER a real submission (submissions=1) -> NO retry (never discard win)!
            calls_sub = [0]

            def _run_sub(*_a, **_kw):
                calls_sub[0] += 1
                return {
                    "episode": "ep:sub1",
                    "status": "finished",
                    "score": 0.42,
                    "predictions": None,
                    "seconds": 500.0,
                    "tokens": 1000,
                    "metered_tokens": 1000,
                    "submissions": 1,
                    "accepted_submissions": 1,
                    "local_evaluations": 2,
                    "tool_loop_aborted": True,
                    "scored": {"status": "ok", "score": 0.42, "start": False},
                }

            with patch("ecogym.evolution.loop.run_episode", side_effect=_run_sub):
                entry_sub = evo._episode(
                    "evo:test", 1, harness, "candidate", "c", bench.task, 0, snap, "plan:1", 1
                )
            self.assertEqual(calls_sub[0], 1)
            self.assertNotIn("degenerate_reruns", entry_sub)

            # Case 4: Deliberate keep_start=True WITHOUT tool_loop_aborted -> NO retry;
            # V26 Dead Zone 2: tool_loop_aborted=True with submissions=0 and kept_start=True IS retried once!
            calls_keep_clean = [0]

            def _run_keep_clean(*_a, **_kw):
                calls_keep_clean[0] += 1
                return {
                    "episode": "ep:keep_clean1",
                    "status": "finished",
                    "score": 0.30,
                    "predictions": None,
                    "seconds": 400.0,
                    "tokens": 1000,
                    "metered_tokens": 1000,
                    "submissions": 0,
                    "local_evaluations": 1,
                    "kept_start": True,
                    "tool_loop_aborted": False,
                    "scored": {"status": "ok", "score": 0.30},
                }

            with patch("ecogym.evolution.loop.run_episode", side_effect=_run_keep_clean):
                entry_keep_clean = evo._episode(
                    "evo:test", 1, harness, "candidate", "d", bench.task, 0, snap, "plan:1", 1
                )
            self.assertEqual(calls_keep_clean[0], 1)
            self.assertNotIn("degenerate_reruns", entry_keep_clean)

            calls_keep_tla = [0]

            def _run_keep_tla(*_a, **_kw):
                calls_keep_tla[0] += 1
                return {
                    "episode": f"ep:keep_tla{calls_keep_tla[0]}",
                    "status": "finished",
                    "score": 0.30,
                    "predictions": None,
                    "seconds": 400.0,
                    "tokens": 1000,
                    "metered_tokens": 1000,
                    "submissions": 0,
                    "local_evaluations": 1,
                    "kept_start": True,
                    "tool_loop_aborted": True,
                    "scored": {"status": "ok", "score": 0.30},
                }

            with patch("ecogym.evolution.loop.run_episode", side_effect=_run_keep_tla):
                entry_keep_tla = evo._episode(
                    "evo:test", 1, harness, "candidate", "d", bench.task, 1, snap, "plan:1", 1
                )
            self.assertEqual(calls_keep_tla[0], 2)
            self.assertEqual(entry_keep_tla.get("degenerate_reruns"), 1)


class TestSeedInstructionsTimeDiscipline(unittest.TestCase):
    def test_seed_instructions_include_budget_guard_and_immediate_submit(self) -> None:
        seed = resolve("seed")
        text = (seed.root / "instructions.md").read_text(encoding="utf-8")
        self.assertIn("minutes_left", text)
        self.assertIn("20%", text)
        self.assertIn("submit", text)


if __name__ == "__main__":
    unittest.main()
