"""V31 WS-7 End-to-End Cross-Workstream Integration Suite (WS-1..WS-6).

Verifies that all six V31 pillars interoperate seamlessly across module boundaries:
1. Naive-seed escape end-to-end (``loop`` -> ``evolver`` ``seed_digest`` -> ``gates`` -> ``suite`` -> ``relay``):
   - V25 MC2 A ``307e9ec9`` scenario (``84.7%`` probes vs ``seed`` ``95.3%``) passes pre-eval,
     relay, and outer ``compare_suite`` adoption;
   - Single-group ``20%`` active-control / ``100%`` invariance model stays HARD-BLOCKED across
     all layers (``evolver``, ``gates``, ``suite``, ``relay``);
   - Post-adoption non-naive incumbent re-engages calibrated non-regression ratchet cleanly.
2. Zero-piggybacking dual-loop co-evolution end-to-end (``evolver`` + ``loop`` + ``relay.select_local_finalists``):
   - ``template/`` + bounded linted ``memory/lessons.md`` (<=40L) passes ``check_candidate``,
     receives ``trivial_doc_edit=True``, and rides deterministic fast-track;
   - Substantive ``instructions.md`` (>15L) passes ``check_candidate`` on Gen 1+ (zero sticky
     ``force_template_only`` block), receives ``trivial_doc_edit=False``, routes cleanly to paired
     stochastic inner-agent evaluation, and is protected from eviction by materially weaker fast-track peers.
3. Cross-generation persistent rejected-twin dedup (``loop`` persists ``template_sig`` / ``smoke`` ->
   ``fold`` -> fresh ``EvolverTools`` initialized with ``dead_ends(view)``):
   - Blocks exact ``template_sig`` clone and near-exact functional clone across generations/restarts;
   - Allows workflow co-evolution (``non_template_changed=True``) and verified runtime speedup refactors.
4. Inner-loop two-tier inline probe upgrade (``evaluate_local(10)`` -> ``submit(24)`` fail-closed ->
   ``evaluate_local(10)`` superset hit) + Mode B ``ecotk.models.apply_sign_preserving_blend`` +
   unified modular Mode B ``brief()`` (<= 10,000c across all 2^3 combos, zero dropped acquire tools).
5. Wave-max holdout wind-down reserve (``loop`` -> ``status == "finished"`` -> ``_maybe_auto_verify_holdout``
   with zero holdout leakage in ``evidence/``).
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import Limits, ProbeScenario, Run
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import (
    LOCAL_EVAL_PROBE_SAMPLE_SIZE,
    LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
    EpisodeTools,
)
from ecogym.evaluation.gates import GatePolicy, evaluate_candidate_gates
from ecogym.evaluation.harness import Cell, Evaluation, StageData
from ecogym.evaluation.suite import TaskPair, compare_suite
from ecogym.evolution.evidence import write_evidence
from ecogym.evolution.evolver import (
    LOCAL_STAGE,
    EvolverTools,
    brief,
    copy_tree,
    dead_ends,
    smoke_cache_key,
    template_digest,
)
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    _fast_track_eligible_candidates,
    _is_trivial_doc_only_shell_edit,
    fold,
)
from ecogym.evolution.relay import _evaluate_relay_constraints, select_local_finalists
from ecogym.harness import Harness, seed
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

_ECOTK_MODELS_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "ecogym"
    / "harness"
    / "seed"
    / "template"
    / "ecotk"
    / "models.py"
)


def _load_ecotk_models():
    spec = importlib.util.spec_from_file_location("_v31_int_ecotk_models", _ECOTK_MODELS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


apply_sign_preserving_blend = _load_ecotk_models().apply_sign_preserving_blend


def _eval_with_score(stage: StageData, target_score: float, *, label: str = "e") -> Evaluation:
    alpha = 1.0 - float(target_score)
    predicted = stage.observed + alpha * (stage.baseline - stage.observed)
    unscored = np.zeros(len(stage.cells), dtype=np.int64)
    return Evaluation(Genome(f"{label}_{target_score:.4f}"), stage, predicted, unscored)


def _make_custom_eval(
    *,
    observed: np.ndarray,
    predicted: np.ndarray,
    baseline: np.ndarray,
    horizons: tuple[int, ...] = (1, 3),
    targets: tuple[str, ...] = ("y0",),
) -> Evaluation:
    obs = np.asarray(observed, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    base = np.asarray(baseline, dtype=np.float64)
    n_cells, n_obs = obs.shape
    cells = tuple(Cell(target=t, horizon=h) for t in targets for h in horizons)
    origins = SimpleNamespace(
        size=n_obs,
        rows=np.arange(n_obs, dtype=np.int64),
        time=np.arange(n_obs, dtype=np.int64),
        stage=LOCAL_STAGE,
        target_names=targets,
    )
    stage = StageData(
        name=LOCAL_STAGE,
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=obs,
        baseline=base,
        blocks=np.arange(n_obs, dtype=np.int64) // 5,
        scales=np.ones(n_cells, dtype=np.float64),
        weights=np.full(n_cells, 1.0 / n_cells, dtype=np.float64),
    )
    return Evaluation(
        genome=Genome(solver="v31-int"),
        stage=stage,
        predicted=pred,
        clipped=np.zeros(n_cells, dtype=np.int64),
        raw_predicted=pred.copy(),
    )


def _ok_report(
    score: float,
    *,
    probes: dict | None = None,
    diagnostics: dict | None = None,
    forecast_digest: str = "fd_default",
    seconds: float = 1.0,
) -> dict:
    rep: dict = {
        "status": "ok",
        "score": float(score),
        "coverage": 1.0,
        "origins": 40,
        "seconds": float(seconds),
        "fit_seconds": float(seconds * 0.5),
        "errors": [],
        "stderr": "",
        "cells": {},
        "forecast_digest": forecast_digest,
    }
    if probes is not None:
        rep["probes"] = probes
    if diagnostics is not None:
        rep["diagnostics"] = diagnostics
    return rep


def _make_action_bench(task_id: str, dataset: str, *, seed_val: int = 17) -> object:
    frame = synthetic_frame(days=40, seed=seed_val)
    probe = {"name": "act_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1}
    task = synthetic_task(
        id=task_id,
        dataset=dataset,
        known_future_roles=("action",),
        probes=(probe,),
        diagnostics=({"kind": "non_negative", "target": "y"},),
    )
    return synthetic_bench(task=task, frame=frame)


def _make_ep(
    eid: str,
    task_id: str,
    score: float,
    *,
    harness: str,
    role: str = "incumbent",
    candidate: str | None = None,
    rep: int = 0,
    fast_track: bool = False,
    probes: dict | None = None,
    diagnostics: dict | None = None,
) -> dict:
    ep: dict = {
        "episode": eid,
        "task": task_id,
        "harness": harness,
        "role": role,
        "candidate": candidate,
        "replicate": rep,
        "guidance": None,
        "status": "finished",
        "score": float(score),
        "score_status": "ok",
        "score_rejudged": False,
        "score_limits_match": True,
        "score_stage": "model_selection",
        "scored_start": False,
        "fast_track": fast_track,
        "seconds": 25.0,
        "tokens": 500,
        "predictions": f"/tmp/{eid.replace(':', '_')}.npz",
        "predictions_digest": f"pd_{eid}",
    }
    if probes is not None:
        ep["probes"] = probes
    if diagnostics is not None:
        ep["diagnostics"] = diagnostics
    return ep


def _materialize_harness(root: Path, name: str, *, extra_pred_code: str = "") -> Harness:
    h_dir = root / name
    copy_tree(seed().root, h_dir)
    if extra_pred_code:
        pred = h_dir / "template" / "predictor.py"
        pred.write_text(pred.read_text(encoding="utf-8") + "\n" + extra_pred_code + "\n", encoding="utf-8")
    return Harness.load(h_dir)


class TestV31CrossWorkstreamIntegration(unittest.TestCase):
    """End-to-end integration tests wiring WS-1 through WS-6 together."""

    # ------------------------------------------------------------------
    # 1. Naive-seed escape end-to-end + single-group active-control wall
    # ------------------------------------------------------------------
    def test_01_naive_seed_escape_and_single_group_active_control_wall_end_to_end(self) -> None:
        b1 = _make_action_bench("syn_mc_a@1", "grp_single", seed_val=101)
        b2 = _make_action_bench("syn_mc_b@1", "grp_single", seed_val=102)
        tasks = [b1.task, b2.task]
        suite_gates = SuiteGates(
            test="t",
            confidence=0.95,
            min_delta=0.005,
            task_cap=0.03,
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )
        suite = SimpleNamespace(
            id="v31.single_group@1",
            title="V31 Single Group",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_v31_1",
            gates=suite_gates,
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        policy = GatePolicy.from_suite_gates(suite_gates)
        task_groups = {t.id: t.dataset for t in tasks}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lp = tmp_path / "ledger.sqlite3"
            h_seed = _materialize_harness(tmp_path, "seed_h")
            h_adopted = _materialize_harness(tmp_path, "adopted_h", extra_pred_code="V31_ADOPTED = True")

            cfg = EvolveConfig(suite=suite.id, generations=3, candidates=2, repeats=1, concurrency=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {b1.task.id: b1, b2.task.id: b2}

            # View at Gen 1: incumbent == seed (naive template), with Gen-0 episode probes at 95.3%!
            view_seed = {
                "seed": {"digest": h_seed.digest, "name": "seed"},
                "incumbent": h_seed.digest,
                "rounds": [
                    {
                        "generation": 0,
                        "finished": True,
                        "incumbent": h_seed.digest,
                        "incumbent_after": h_seed.digest,
                        "episodes": [
                            _make_ep(
                                f"ep:g0:{t.id}",
                                t.id,
                                0.25,
                                harness=h_seed.digest,
                                probes={
                                    "probe_status": "passed",
                                    "probe_pass_rate": 0.953,
                                    "probe_passed": True,
                                    "active_control_pass_rate": 0.95,
                                    "active_control_total": 10,
                                },
                                diagnostics={
                                    "count": 2,
                                    "passed": True,
                                    "violation_rate": 0.0,
                                    "diagnostic_status": "ok",
                                },
                            )
                            for t in tasks
                        ],
                    }
                ],
            }

            # Layer A: loop._incumbent_is_naive_template identifies naive seed from visible digest only
            inc_is_naive = evo._incumbent_is_naive_template(view_seed, incumbent_digest=h_seed.digest)
            self.assertTrue(inc_is_naive)

            # Layer B: Evolver receives seed_digest from loop and evaluates screen probe gate
            evo_ws = tmp_path / "evo_ws"
            copy_tree(h_seed.root, evo_ws / "work" / "candidates" / "a")
            (evo_ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            (evo_ws / "work" / "proposals" / "a.md").write_text(
                "---\nbase: incumbent\n---\nEscape seed.\n", encoding="utf-8"
            )
            ev_tools = EvolverTools(
                root=evo_ws,
                incumbent=h_seed,
                names=("a",),
                tag="g1",
                runtime=None,
                smoke=b1,
                others=[b2],
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=1,
                suite_gates=suite_gates,
                incumbent_episode_probe_rate=0.953,
                seed_digest=h_seed.digest,
            )
            self.assertTrue(ev_tools._incumbent_is_naive_template())

            inc_seed_probes = {
                t.id: {
                    "probe_status": "passed",
                    "probe_pass_rate": 0.953,
                    "probe_passed": True,
                    "active_control_pass_rate": 0.95,
                    "active_control_total": 10,
                }
                for t in tasks
            }
            # Scenario 1: V25 MC2 A 307e9ec9 (84.7% probes, healthy active control 80%) vs seed 95.3%
            cand_307e_probes = {
                t.id: {
                    "probe_status": "failed",
                    "probe_pass_rate": 0.847,
                    "probe_passed": False,
                    "active_control_pass_rate": 0.80,
                    "active_control_total": 10,
                }
                for t in tasks
            }
            cand_ok_diags = {
                t.id: {"count": 2, "passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"}
                for t in tasks
            }
            # Scenario 2: Single-group active-control collapse (100% invariance, 20% active control -> overall 0.80)
            cand_bad_ac_probes = {
                t.id: {
                    "probe_status": "failed",
                    "probe_pass_rate": 0.80,
                    "probe_passed": False,
                    "active_control_pass_rate": 0.20,
                    "active_control_total": 5,
                }
                for t in tasks
            }

            # Evolver screen probe gate
            v_screen_307e = ev_tools._evaluate_screen_probe_gate(
                cand_307e_probes,
                ref_probes=inc_seed_probes,
                ref_reports={t.id: _ok_report(0.0, probes=inc_seed_probes[t.id]) for t in tasks},
                task_groups=task_groups,
            )
            self.assertTrue(v_screen_307e.passed, v_screen_307e)

            v_screen_bad_ac = ev_tools._evaluate_screen_probe_gate(
                cand_bad_ac_probes,
                ref_probes=inc_seed_probes,
                ref_reports={t.id: _ok_report(0.0, probes=inc_seed_probes[t.id]) for t in tasks},
                task_groups=task_groups,
            )
            self.assertFalse(v_screen_bad_ac.passed, v_screen_bad_ac)

            # Layer C: gates.evaluate_candidate_gates (mode="outer")
            cv_307e = evaluate_candidate_gates(
                cand_307e_probes,
                cand_ok_diags,
                policy,
                task_groups=task_groups,
                incumbent_probes=inc_seed_probes,
                incumbent_diagnostics=cand_ok_diags,
                incumbent_is_naive_template=inc_is_naive,
                mode="outer",
            )
            self.assertTrue(cv_307e.ok, cv_307e.blockers)
            self.assertAlmostEqual(cv_307e.required_probe_pass_rate or 0.0, 0.70, places=4)

            cv_bad_ac = evaluate_candidate_gates(
                cand_bad_ac_probes,
                cand_ok_diags,
                policy,
                task_groups=task_groups,
                incumbent_probes=inc_seed_probes,
                incumbent_diagnostics=cand_ok_diags,
                incumbent_is_naive_template=inc_is_naive,
                mode="outer",
            )
            self.assertFalse(cv_bad_ac.ok)
            self.assertTrue(any("active_control" in b for b in cv_bad_ac.blockers), cv_bad_ac.blockers)

            # Layer D: suite.compare_suite end-to-end adoption vs hard-block
            pairs_307e = [
                TaskPair(
                    task=b.task.id,
                    group=b.task.dataset,
                    incumbent=(_eval_with_score(b.stage("model_selection"), 0.25, label=f"inc_{b.task.id}"),),
                    candidate=(_eval_with_score(b.stage("model_selection"), 0.2957, label=f"cand_{b.task.id}"),),
                    probe_passed=False,
                    probe_pass_rate=0.847,
                    probe_status="failed",
                    incumbent_probe_pass_rate=0.953,
                    active_control_pass_rate=0.80,
                    active_control_total=10,
                    diagnostic_violation_rate=0.0,
                    diagnostic_status="ok",
                )
                for b in (b1, b2)
            ]
            dec_307e = compare_suite(
                pairs_307e,
                suite_gates,
                seed=7,
                incumbent_is_naive_template=inc_is_naive,
            )
            self.assertTrue(dec_307e.adopted, dec_307e)

            pairs_bad_ac = [
                TaskPair(
                    task=b.task.id,
                    group=b.task.dataset,
                    incumbent=(_eval_with_score(b.stage("model_selection"), 0.25, label=f"inc_{b.task.id}"),),
                    candidate=(_eval_with_score(b.stage("model_selection"), 0.2957, label=f"cand_{b.task.id}"),),
                    probe_passed=False,
                    probe_pass_rate=0.80,
                    probe_status="failed",
                    incumbent_probe_pass_rate=0.953,
                    active_control_pass_rate=0.20,
                    active_control_total=5,
                    diagnostic_violation_rate=0.0,
                    diagnostic_status="ok",
                )
                for b in (b1, b2)
            ]
            dec_bad_ac = compare_suite(
                pairs_bad_ac,
                suite_gates,
                seed=7,
                incumbent_is_naive_template=inc_is_naive,
            )
            self.assertFalse(dec_bad_ac.adopted)

            # Layer E: relay._evaluate_relay_constraints (mode="relay", strict 0.70 + active-control floor)
            rel_307e = _evaluate_relay_constraints(
                task_probes=cand_307e_probes,
                agg_probe={"probe_pass_rate": 0.847, "probe_passed": False, "probe_status": "failed"},
                task_diags=cand_ok_diags,
                agg_diag={"max_violation_rate": 0.0, "passed": True},
                required_probe_pass_rate=0.70,
                max_diagnostic_violation_rate=0.05,
                task_groups=task_groups,
                min_group_probe_rate=policy.min_group_probe_rate,
                incumbent_probes=inc_seed_probes,
                incumbent_diagnostics=cand_ok_diags,
                incumbent_is_naive_template=inc_is_naive,
            )
            self.assertTrue(rel_307e["feasible"], rel_307e)

            rel_bad_ac = _evaluate_relay_constraints(
                task_probes=cand_bad_ac_probes,
                agg_probe={"probe_pass_rate": 0.80, "probe_passed": False, "probe_status": "failed"},
                task_diags=cand_ok_diags,
                agg_diag={"max_violation_rate": 0.0, "passed": True},
                required_probe_pass_rate=0.70,
                max_diagnostic_violation_rate=0.05,
                task_groups=task_groups,
                min_group_probe_rate=policy.min_group_probe_rate,
                incumbent_probes=inc_seed_probes,
                incumbent_diagnostics=cand_ok_diags,
                incumbent_is_naive_template=inc_is_naive,
            )
            self.assertFalse(rel_bad_ac["feasible"], rel_bad_ac)

            # Post-adoption non-naive incumbent re-engages matched-scale non-regression ratchet!
            view_post = {
                "seed": {"digest": h_seed.digest, "name": "seed"},
                "incumbent": h_adopted.digest,
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": h_seed.digest,
                        "incumbent_after": h_adopted.digest,
                        "candidates": [
                            {
                                "name": "a",
                                "digest": h_adopted.digest,
                                "smoke": {"tasks": {t.id: {"status": "ok", "score": 0.295} for t in tasks}},
                            }
                        ],
                    }
                ],
            }
            self.assertFalse(evo._incumbent_is_naive_template(view_post, incumbent_digest=h_adopted.digest))
            # Against a non-naive 95.3% incumbent (capped at 0.90), 84.7% is now blocked by non-regression!
            dec_non_naive = compare_suite(
                pairs_307e,
                suite_gates,
                seed=7,
                incumbent_is_naive_template=False,
            )
            self.assertFalse(dec_non_naive.adopted)

    # ------------------------------------------------------------------
    # 2. Zero-piggybacking co-evolution end-to-end
    # ------------------------------------------------------------------
    def test_02_zero_piggybacking_coevolution_evolver_loop_and_relay_finalists(self) -> None:
        b1 = _make_action_bench("coev_t1@1", "grp_a", seed_val=201)
        b2 = _make_action_bench("coev_t2@1", "grp_b", seed_val=202)
        tasks = [b1.task, b2.task]
        suite = SimpleNamespace(
            id="v31.coev@1",
            title="V31 CoEvo",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_coev",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lp = tmp_path / "ledger.sqlite3"
            h_inc = _materialize_harness(tmp_path, "inc_h", extra_pred_code="INC_BASELINE = 1")

            cfg = EvolveConfig(suite=suite.id, generations=4, candidates=2, repeats=2, auto_fast_track=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            # Gen 1+ NEVER forces sticky force_template_only=True
            force_tpl = evo._auto_fast_track_force_template_only(generation=2, view={"rounds": []})
            self.assertFalse(force_tpl)

            evo_ws = tmp_path / "evo_coev"
            ev_tools = EvolverTools(
                root=evo_ws,
                incumbent=h_inc,
                names=("a", "b"),
                tag="g2",
                runtime=None,
                smoke=b1,
                others=[b2],
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                fast_track_active=True,
                force_template_only=force_tpl,
                seed_digest="other_seed_digest",
            )
            # Candidate a: template/ edit + bounded linted memory/lessons.md (12 lines <= 40L) -> rides fast-track!
            cand_a = evo_ws / "work" / "candidates" / "a"
            cand_b = evo_ws / "work" / "candidates" / "b"
            copy_tree(h_inc.root, cand_a)
            copy_tree(h_inc.root, cand_b)
            (evo_ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            (evo_ws / "work" / "proposals" / "a.md").write_text("---\nbase: incumbent\n---\nA.\n", encoding="utf-8")
            (evo_ws / "work" / "proposals" / "b.md").write_text("---\nbase: incumbent\n---\nB.\n", encoding="utf-8")

            pred_a = cand_a / "template" / "predictor.py"
            pred_a.write_text(pred_a.read_text(encoding="utf-8") + "\n# cand a edit\nA_GAIN = 1.0\n", encoding="utf-8")
            (cand_a / "memory").mkdir(exist_ok=True)
            (cand_a / "memory" / "lessons.md").write_text(
                "\n".join(f"- [有效] 通用经验条目 {i}" for i in range(1, 13)) + "\n",
                encoding="utf-8",
            )

            # Candidate b: template/ edit + substantive instructions.md (> 15 lines) -> passes, routes to agent eval!
            pred_b = cand_b / "template" / "predictor.py"
            pred_b.write_text(pred_b.read_text(encoding="utf-8") + "\n# cand b edit\nB_GAIN = 2.0\n", encoding="utf-8")
            inst_b = cand_b / "instructions.md"
            inst_b.write_text(
                inst_b.read_text(encoding="utf-8")
                + "\n"
                + "\n".join(f"- 额外科学诊断原则 {i}：按时距分块核验残差方差与因果响应。" for i in range(1, 22))
                + "\n",
                encoding="utf-8",
            )

            inc_rep = {
                b1.task.id: _ok_report(0.20, forecast_digest="fd_i1"),
                b2.task.id: _ok_report(0.20, forecast_digest="fd_i2"),
            }
            rep_a = {
                b1.task.id: _ok_report(0.22, forecast_digest="fd_a1"),
                b2.task.id: _ok_report(0.22, forecast_digest="fd_a2"),
            }
            rep_b = {
                b1.task.id: _ok_report(0.25, forecast_digest="fd_b1"),
                b2.task.id: _ok_report(0.25, forecast_digest="fd_b2"),
            }

            def _fake_judge(tpl_dir: Path, *_a, **_kw):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "B_GAIN" in src:
                    return rep_b
                if "A_GAIN" in src:
                    return rep_a
                return inc_rep

            with (
                patch.object(ev_tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(ev_tools, "_judge_template", side_effect=_fake_judge),
            ):
                chk_a = ev_tools.check_candidate("a")
                chk_b = ev_tools.check_candidate("b")

            self.assertTrue(chk_a["ok"], chk_a.get("problems"))
            self.assertTrue(chk_b["ok"], chk_b.get("problems"))
            self.assertTrue(any("协同进化路由提示" in w for w in chk_b.get("warnings", ())), chk_b.get("warnings"))

            # Verify loop-side routing via _is_trivial_doc_only_shell_edit & _fast_track_eligible_candidates
            h_a = Harness.load(cand_a)
            h_b = Harness.load(cand_b)
            is_triv_a = _is_trivial_doc_only_shell_edit(chk_a["changes"], False, harness=h_a)
            is_triv_b = _is_trivial_doc_only_shell_edit(chk_b["changes"], False, harness=h_b)
            self.assertTrue(is_triv_a)
            self.assertFalse(is_triv_b)

            rec_a = {
                "name": "a",
                "digest": h_a.digest,
                "template_only": False,
                "trivial_doc_edit": is_triv_a,
                "smoke": {
                    "tasks": {
                        b1.task.id: {"status": "ok", "score": 0.22, "incumbent_score": 0.20},
                        b2.task.id: {"status": "ok", "score": 0.22, "incumbent_score": 0.20},
                    }
                },
            }
            rec_b = {
                "name": "b",
                "digest": h_b.digest,
                "template_only": False,
                "trivial_doc_edit": is_triv_b,
                "smoke": {
                    "tasks": {
                        b1.task.id: {"status": "ok", "score": 0.25, "incumbent_score": 0.20},
                        b2.task.id: {"status": "ok", "score": 0.25, "incumbent_score": 0.20},
                    }
                },
            }
            # Candidate A alone rides fast-track; Candidate B forces paired stochastic inner-agent eval!
            self.assertTrue(_fast_track_eligible_candidates([rec_a]))
            self.assertFalse(_fast_track_eligible_candidates([rec_b]))
            self.assertFalse(_fast_track_eligible_candidates([rec_a, rec_b]))

            # In relay.select_local_finalists(limit=1), materially stronger full-harness B (+0.05 vs +0.02, gap > 0.015)
            # is NOT evicted by weaker fast-track-eligible A!
            kept, _ = select_local_finalists([rec_a, rec_b], limit=1, total_tasks=2, prefer_template_only=True)
            self.assertEqual([c["name"] for c in kept], ["b"])

    # ------------------------------------------------------------------
    # 3. Cross-generation persistent rejected-twin dedup
    # ------------------------------------------------------------------
    def test_03_cross_gen_persistent_rejected_twin_dedup_loop_to_fresh_evolver(self) -> None:
        b1 = _make_action_bench("dedup_t1@1", "grp_d", seed_val=301)
        b2 = _make_action_bench("dedup_t2@1", "grp_d", seed_val=302)
        tasks = [b1.task, b2.task]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lp = tmp_path / "ledger.sqlite3"
            h_inc = _materialize_harness(tmp_path, "inc_h", extra_pred_code="BASE = 1")
            h_rej = _materialize_harness(tmp_path, "rej_h", extra_pred_code="REJ_V1 = 1")
            rej_tpl_dig = template_digest(h_rej.root / "template")
            rej_sig = ["sig_t1_rej", "sig_t2_rej"]

            rng = np.random.default_rng(77)
            obs = rng.normal(0.0, 1.0, size=(2, 40))
            base = np.zeros_like(obs)
            rej_pred = obs * 0.21 + rng.normal(0.0, 0.05, size=obs.shape)
            near_pred = rej_pred + 1e-4  # near-exact functional clone (corr ~1.0, rms ~1e-4)
            rej_ev = _make_custom_eval(observed=obs, predicted=rej_pred, baseline=base)
            near_ev = _make_custom_eval(observed=obs, predicted=near_pred, baseline=base)
            rej_score = float(rej_ev.score())

            # Persist a Gen-1 rejected candidate in the real SQLite Ledger with template_sig, template_digest & smoke
            run_id = "evo:v31:dedup"
            with Ledger(lp) as ledger:
                ledger.append(
                    run_id,
                    "evolve_started",
                    {
                        "config": {"suite": "v31.dedup@1"},
                        "suite": {"id": "v31.dedup@1", "train": [t.id for t in tasks], "digest": "sd_dedup"},
                        "seed": {"digest": "seed_orig", "behavior": "b_seed", "name": "seed"},
                    },
                )
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": h_inc.digest})
                ledger.append(
                    run_id,
                    "candidate_proposed",
                    {
                        "generation": 1,
                        "name": "a",
                        "status": "proposed",
                        "digest": h_rej.digest,
                        "behavior": "b_rej",
                        "parent": h_inc.digest,
                        "summary": "Rejected G1 candidate",
                        "changes": [{"path": "template/predictor.py", "kind": "modified", "patch": "+REJ_V1 = 1\n"}],
                        "template_digest": rej_tpl_dig,
                        "template_sig": rej_sig,
                        "smoke": {
                            "tasks": {
                                b1.task.id: {
                                    "status": "ok", "score": rej_score, "incumbent_score": 0.20, "seconds": 10.0,
                                },
                                b2.task.id: {
                                    "status": "ok", "score": rej_score, "incumbent_score": 0.20, "seconds": 10.0,
                                },
                            }
                        },
                    },
                )
                ledger.append(
                    run_id,
                    "candidate_compared",
                    {
                        "generation": 1,
                        "name": "a",
                        "digest": h_rej.digest,
                        "decision": {"adopted": False, "delta": -0.012, "reason": "negative_delta"},
                    },
                )
                ledger.append(
                    run_id,
                    "round_finished",
                    {"generation": 1, "incumbent": h_inc.digest, "outcome": "rejected"},
                )
                view = fold(ledger.events(run_id))

            # dead_ends(view) extracts persisted template_sig, template_digest, local_mean, smoke_tasks
            de_list = dead_ends([view], 0.005, current=run_id)
            self.assertEqual(len(de_list), 1)
            self.assertEqual(de_list[0]["template_sig"], tuple(rej_sig))
            self.assertEqual(de_list[0]["template_digest"], rej_tpl_dig)
            self.assertAlmostEqual(de_list[0]["local_mean"], rej_score, places=4)
            self.assertIn(b1.task.id, de_list[0]["smoke_tasks"])

            # Fresh Gen-2 EvolverTools (simulating cross-gen / crash-resume) with shared_evals cache
            lim_obj = Limits()
            shared_evals: dict = {}
            cache_k = smoke_cache_key(LOCAL_STAGE, rej_tpl_dig, (b1.digest, b2.digest), lim_obj)
            shared_evals[cache_k] = {b1.task.id: rej_ev, b2.task.id: rej_ev}

            ev_tools = EvolverTools(
                root=tmp_path / "evo_g2",
                incumbent=h_inc,
                names=("a",),
                tag="g2",
                runtime=None,
                smoke=b1,
                others=[b2],
                limits=lim_obj,
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                dead_ends=de_list,
                shared_evals=shared_evals,
                seed_digest="seed_orig",
            )
            tids = [b1.task.id, b2.task.id]
            same_speed_rep = {
                b1.task.id: _ok_report(0.21, forecast_digest="sig_t1_rej", seconds=9.5),
                b2.task.id: _ok_report(0.21, forecast_digest="sig_t2_rej", seconds=9.5),
            }
            fast_speed_rep = {
                b1.task.id: _ok_report(0.21, forecast_digest="sig_t1_rej", seconds=2.0),
                b2.task.id: _ok_report(0.21, forecast_digest="sig_t2_rej", seconds=2.0),
            }

            # (a) Exact template_sig clone -> HARD-BLOCKED!
            blk_exact = ev_tools._rejected_prediction_twin_problem(
                "a",
                sig=tuple(rej_sig),
                cand_evals=None,
                cand_mean=0.21,
                reports=same_speed_rep,
                task_ids=tids,
                non_template_changed=False,
            )
            self.assertIsNotNone(blk_exact)
            self.assertIn("跨代失败克隆硬拦截", blk_exact or "")

            # (b) Near-exact functional clone (different sig, cached evals corr>=0.9995 & rms<=0.01) -> HARD-BLOCKED!
            blk_near = ev_tools._rejected_prediction_twin_problem(
                "a",
                sig=("sig_diff_1", "sig_diff_2"),
                cand_evals={b1.task.id: near_ev, b2.task.id: near_ev},
                cand_mean=float(near_ev.score()),
                reports=same_speed_rep,
                task_ids=tids,
                non_template_changed=False,
            )
            self.assertIsNotNone(blk_near)
            self.assertIn("跨代失败近同质克隆硬拦截", blk_near or "")

            # (c) Workflow co-evolution (non_template_changed=True) -> ALLOWED!
            self.assertIsNone(
                ev_tools._rejected_prediction_twin_problem(
                    "a",
                    sig=tuple(rej_sig),
                    cand_evals=None,
                    cand_mean=0.21,
                    reports=same_speed_rep,
                    task_ids=tids,
                    non_template_changed=True,
                )
            )

            # (d) Verified runtime speedup refactor (10s -> 2s, >=2x faster) -> ALLOWED!
            self.assertIsNone(
                ev_tools._rejected_prediction_twin_problem(
                    "a",
                    sig=tuple(rej_sig),
                    cand_evals=None,
                    cand_mean=0.21,
                    reports=fast_speed_rep,
                    task_ids=tids,
                    non_template_changed=False,
                )
            )

    # ------------------------------------------------------------------
    # 4. Two-tier inline probes + apply_sign_preserving_blend + Mode B brief
    # ------------------------------------------------------------------
    def test_04_two_tier_inline_probes_sign_preserving_blend_and_unified_mode_b_brief(self) -> None:
        # Part A: Inner-loop two-tier inline probes (evaluate_local(10) -> submit(24) fail-closed -> superset hit)
        bench = _make_action_bench("v31_probe_int@1", "grp_p", seed_val=401)
        stage_uq = bench.stage(LOCAL_STAGE)
        ev_start = _eval_with_score(stage_uq, 0.15, label="start")
        ev_cand = _eval_with_score(stage_uq, 0.25, label="cand")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")

            et = EpisodeTools(
                bench=bench,
                root=root,
                runtime=Runtime(python=Path(sys.executable), python_roots=(), node_root=None, dsh=None, links=()),
                limits=Limits(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                selection_policy="single_window/1",
                require_probes=True,
                min_probe_pass_rate=0.70,
            )
            et._start = {
                "healthy": True,
                "digest": "start_dig",
                "local": {"score": float(ev_start.score())},
                "report": {"status": "ok", "origins": stage_uq.size, "coverage": 1.0, "score": float(ev_start.score())},
                "evaluation": ev_start,
                "probes": {
                    "status": "passed",
                    "evaluated": 2,
                    "passed": 2,
                    "failed": 0,
                    "total": 2,
                    "pass_rate": 1.0,
                    "all_passed": True,
                },
            }

            called_probe_sizes: list[tuple[int, bool]] = []
            plan_sizes: list[int] = []
            probe_24_outcome = {"pass_rate": 0.25, "passed": 1, "failed": 3, "status": "failed", "all_passed": False}

            def _fake_plan(_bench, _stage=LOCAL_STAGE, *, sample_size=24):
                n = int(sample_size)
                plan_sizes.append(n)
                return [ProbeScenario(ask=np.arange(n, dtype=np.int64), stage_future=None)]

            def _fake_judge_program(*_a, probe_scenarios=None, **_kw):
                rep = {
                    "status": "ok",
                    "score": float(ev_cand.score()),
                    "origins": int(stage_uq.size),
                    "coverage": 1.0,
                    "interval": [0.0, 0.0],
                    "seconds": 0.2,
                    "fit_seconds": 0.1,
                    "errors": [],
                    "stderr": "",
                    "cells": ev_cand.cells(),
                }
                if probe_scenarios:
                    runs = [
                        Run(
                            status="ok",
                            predicted=np.zeros((1, 1, int(sc.ask.size)), dtype=np.float64),
                            fit_seconds=0.1,
                            seconds=0.1,
                            errors=[],
                            stderr="",
                        )
                        for sc in probe_scenarios
                    ]
                    return rep, ev_cand, runs
                return rep, ev_cand

            def _fake_standalone_probes(*_a, sample_size=24, precomputed_runs=None, **_kw):
                n = int(sample_size)
                called_probe_sizes.append((n, precomputed_runs is not None))
                if n <= LOCAL_EVAL_PROBE_SAMPLE_SIZE:
                    return {
                        "passed": 2,
                        "failed": 0,
                        "skipped": 0,
                        "evaluated": 2,
                        "total": 2,
                        "pass_rate": 1.0,
                        "all_passed": True,
                        "status": "passed",
                        "sample_size": n,
                    }
                return {
                    "skipped": 0,
                    "evaluated": 4,
                    "total": 4,
                    "sample_size": n,
                    **probe_24_outcome,
                }

            with (
                patch("ecogym.episodes.tools.calibration_pre_stage", return_value=None),
                patch("ecogym.episodes.tools.plan_local_probe_scenarios", side_effect=_fake_plan),
                patch("ecogym.episodes.tools.judge_program", side_effect=_fake_judge_program),
                patch("ecogym.episodes.tools.run_local_counterfactual_probes", side_effect=_fake_standalone_probes),
            ):
                # Step 1: evaluate_local uses fast 10-sample inline probes
                r_eval1 = et.evaluate_local()
                self.assertEqual(r_eval1["probe_sample_size"], LOCAL_EVAL_PROBE_SAMPLE_SIZE)
                self.assertEqual(r_eval1["probe_tier"], "fast_eval")
                self.assertEqual(plan_sizes, [10])
                self.assertEqual(called_probe_sizes, [(10, True)])

                # Step 2: submit MUST NOT trust 10-sample cache; upgrades to 24 and fails closed on 50% < 70%!
                r_sub_fail = et.submit("try_fail_24")
                self.assertEqual(r_sub_fail["probe_sample_size"], LOCAL_SUBMIT_PROBE_SAMPLE_SIZE)
                self.assertEqual(r_sub_fail["probe_tier"], "submit_full")
                self.assertFalse(r_sub_fail.get("replaces_start", True), r_sub_fail)
                self.assertEqual(called_probe_sizes, [(10, True), (24, False)])

                # Step 3: Edit code so 24-sample now passes -> submit(24) succeeds -> subsequent evaluate_local(10)
                # hits (digest, 24) superset cache with ZERO extra probe calls!
                (sub / "predictor.py").write_text("class Predictor:\n    FIXED = 1\n", encoding="utf-8")
                probe_24_outcome.update(
                    {"pass_rate": 1.0, "passed": 4, "failed": 0, "status": "passed", "all_passed": True}
                )
                r_sub_ok = et.submit("try_pass_24")
                self.assertTrue(r_sub_ok["replaces_start"], r_sub_ok)
                self.assertEqual(called_probe_sizes, [(10, True), (24, False), (24, True)])

                r_eval2 = et.evaluate_local()
                self.assertEqual(r_eval2["probe_sample_size"], LOCAL_EVAL_PROBE_SAMPLE_SIZE)
                self.assertEqual(called_probe_sizes, [(10, True), (24, False), (24, True)])  # Superset cache hit!

        # Part B: ecotk.models.apply_sign_preserving_blend Case A, Case B & non-finite ref fallback
        ref = np.array([10.0, 10.0, 10.0, np.nan])
        base = np.array([12.0, 8.0, 10.0, 12.0])  # +2 on idx 0 & 3, -2 on idx 1, neutral on idx 2
        aux = np.array([9.0, 11.0, 11.0, 9.0])    # pulls against expected sign on active indices!
        exp_sign = np.array([1.0, -1.0, 0.0, 1.0])
        blended = apply_sign_preserving_blend(
            base, aux, 0.8, expected_sign=exp_sign, reference_pred=ref, min_response_ratio=0.5
        )
        self.assertTrue(np.all(np.isfinite(blended)), blended)
        # idx 0 (+1, ref=10, base_resp=2): floor = 10 + 0.5*2 = 11.0 (not diluted to 9.6!)
        self.assertAlmostEqual(float(blended[0]), 11.0, places=6)
        # idx 1 (-1, ref=10, base_resp=2): floor = 10 - 0.5*2 = 9.0 (not inverted to 10.4!)
        self.assertAlmostEqual(float(blended[1]), 9.0, places=6)
        # idx 2 (neutral s=0): unconstrained blend 0.2*10 + 0.8*11 = 10.8
        self.assertAlmostEqual(float(blended[2]), 10.8, places=6)
        # idx 3 (ref=NaN): falls back to Case A (clamped to base=12.0, zero NaN!)
        self.assertAlmostEqual(float(blended[3]), 12.0, places=6)

        # Part C: Unified modular Mode B brief() <= 10,000c across ALL valid 2^3 combos + Mode A + zero dropped tools
        suite = SuiteSpec(
            id="v31.modeb@1",
            title="Mode B Unified",
            train=(bench.task.id,),
            holdout=(),
            gates=SuiteGates(min_delta=0.005, require_probes=True, min_probe_pass_rate=0.70),
        )
        with tempfile.TemporaryDirectory() as tmp:
            arts = ArtifactStore(Path(tmp) / "arts")
            for pre_on, trn_on, acq_on in itertools.product((False, True), repeat=3):
                with self.subTest(pretrained=pre_on, training=trn_on, acquire=acq_on):
                    mode_b_enabled = bool(pre_on or trn_on)
                    ctx = ModelToolsContext.from_config(
                        ModelToolsConfig(
                            model_tools_enabled=mode_b_enabled,
                            model_pretrained_enabled=pre_on,
                            model_training_enabled=trn_on,
                            model_acquire_enabled=acq_on if mode_b_enabled else False,
                        ),
                        run_id="evo:v31:brief",
                        generation=2,
                        artifacts=arts,
                    )
                    md = brief(
                        generation=2,
                        suite=suite,
                        tasks=[bench.task],
                        benches={bench.task.id: bench},
                        names=("a", "b"),
                        repeats=2,
                        episode_minutes=35.0,
                        episode_tokens=1_000_000,
                        model=None,
                        incumbent=seed(),
                        limits=Limits(),
                        forbidden=(),
                        minutes=65.0,
                        tokens=6_000_000,
                        deadline=clock.now() + 3900.0,
                        model_context=ctx,
                    )
                    self.assertLessEqual(len(md), 10_000, f"Mode B brief too long ({len(md)}c)")
                    if mode_b_enabled:
                        self.assertIn("apply_sign_preserving_blend", md)
                    if pre_on:
                        self.assertIn("probe_pretrained_model", md)
                    if trn_on:
                        self.assertIn("train_standalone_model", md)
                    if mode_b_enabled and acq_on:
                        for tool_name in (
                            "search_hf_hub",
                            "search_pypi",
                            "install_model_package",
                            "download_model_weights",
                        ):
                            self.assertIn(tool_name, md)

    # ------------------------------------------------------------------
    # 5. Wave-max holdout wind-down reserve & zero-leakage firewall
    # ------------------------------------------------------------------
    def test_05_wave_max_holdout_wind_down_and_zero_leakage_evidence(self) -> None:
        b_tr = _make_action_bench("tr_task@1", "grp_tr", seed_val=501)
        b_ho1 = _make_action_bench("secret_holdout_alpha@1", "grp_ho", seed_val=502)
        b_ho2 = _make_action_bench("secret_holdout_beta@1", "grp_ho", seed_val=503)
        train_tasks = [b_tr.task]
        holdout_tasks = [b_ho1.task, b_ho2.task]

        suite = SimpleNamespace(
            id="v31.holdout@1",
            title="V31 Holdout Firewall",
            train=[t.id for t in train_tasks],
            holdout=[t.id for t in holdout_tasks],
            digest="sd_ho",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03),
            tasks=lambda kind="train": train_tasks if kind == "train" else holdout_tasks,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lp = tmp_path / "ledger.sqlite3"
            now = time.time()
            # Deadline 45 min from now: wave-max reserve is 1 wave * 35m + 15m = 50m (3000s > 2700s remaining)
            cfg = EvolveConfig(
                suite=suite.id,
                generations=5,
                candidates=1,
                repeats=1,
                concurrency=8,
                minutes=35.0,
                deadline_unix=now + 45.0 * 60.0,
                auto_verify_on_finish=True,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)

            run_id = "evo:v31:holdout"
            with Ledger(lp) as ledger:
                ledger.append(
                    run_id,
                    "evolve_started",
                    {
                        "config": cfg.to_dict(),
                        "suite": {
                            "id": suite.id,
                            "train": list(suite.train),
                            "holdout": list(suite.holdout),
                            "digest": suite.digest,
                        },
                        "seed": {"digest": "seed_h", "behavior": "b_seed", "name": "seed"},
                    },
                )
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed_h"})
                ledger.append(run_id, "round_finished", {"generation": 1, "incumbent": "win_h", "outcome": "adopted"})
                view_active = fold(ledger.events(run_id))

            # 1) Wave-max reserve >= 2400s (specifically 3000s for 2 arms * 2 holdout tasks / C=8 = 1 wave)
            reserve = evo._holdout_verify_reserve_seconds(view_active)
            self.assertGreaterEqual(reserve, 2400.0)
            self.assertAlmostEqual(reserve, 3000.0, places=1)

            # 2) Wind-down triggers BEFORE deadline_unix with reserve still available
            wind_down = evo._deadline_wind_down_needed(view_active, 2)
            self.assertIsNotNone(wind_down)

            # 3) Transition to status == "finished", then _maybe_auto_verify_holdout executes (ignores deadline!)
            with Ledger(lp) as ledger:
                ledger.append(
                    run_id,
                    "evolve_finished",
                    {"status": "finished", "final": "win_h", "reason": "deadline_wind_down"},
                )
                view_done = fold(ledger.events(run_id))
            self.assertEqual(view_done.get("status"), "finished")

            fake_verify_result = {
                "run_id": run_id,
                "suite": suite.id,
                "holdout_tasks": [t.id for t in holdout_tasks],
                "delta": 0.0412,
                "tasks": {
                    "secret_holdout_alpha@1": {"delta": 0.045, "score": 0.3123},
                    "secret_holdout_beta@1": {"delta": 0.037, "score": 0.2987},
                },
            }
            verify_called: list[dict] = []

            def _fake_verify_holdout(ledger_path, rid, **_kw):
                verify_called.append({"run_id": rid, "ledger_path": ledger_path, **_kw})
                out_json = tmp_path / "holdout_verification.json"
                out_json.write_text(json.dumps(fake_verify_result), encoding="utf-8")
                with Ledger(ledger_path) as led:
                    led.append(rid, "holdout_verified", fake_verify_result)
                return fake_verify_result

            with patch("ecogym.evolution.verify.verify_holdout", side_effect=_fake_verify_holdout):
                res = evo._maybe_auto_verify_holdout(run_id, {"status": "finished", "final": "win_h"})
            self.assertEqual(len(verify_called), 1)
            self.assertTrue(res.get("holdout_verified"), res)
            self.assertEqual(res.get("holdout_verification"), fake_verify_result)

            # 4) Zero-leakage firewall: write_evidence() on post-holdout folded view emits ZERO holdout IDs/scores!
            with Ledger(lp) as ledger:
                view_after_ho = fold(ledger.events(run_id))
                ev_dir = tmp_path / "evidence"
                write_evidence(
                    ev_dir,
                    ledger=ledger,
                    view=view_after_ho,
                    tasks=[t.id for t in train_tasks],
                    names={"seed_h": "seed", "win_h": "g1a"},
                )
            all_ev_text = "\n".join(
                p.read_text(encoding="utf-8", errors="replace")
                for p in sorted(ev_dir.rglob("*"))
                if p.is_file()
            )
            for forbidden_token in (
                "secret_holdout_alpha",
                "secret_holdout_beta",
                "0.3123",
                "0.2987",
                "0.0412",
            ):
                self.assertNotIn(forbidden_token, all_ev_text, f"Holdout token leaked into evidence: {forbidden_token}")

    # ------------------------------------------------------------------
    # 6. Post-audit regressions (v31-critic Findings #1..#4)
    # ------------------------------------------------------------------
    def test_06_critic_regressions_warm_start_pinned_fast_track_outer_warn_and_two_arm_reserve(self) -> None:
        b1 = _make_action_bench("crit_t1@1", "grp_c", seed_val=601)
        suite_gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        suite = SimpleNamespace(
            id="v31.crit@1",
            title="V31 Critic",
            train=[b1.task.id],
            holdout=["ho_1@1", "ho_2@1", "ho_3@1", "ho_4@1"],
            digest="sd_crit",
            gates=suite_gates,
            tasks=lambda kind="train": (
                [b1.task]
                if kind == "train"
                else [SimpleNamespace(id=h) for h in ("ho_1@1", "ho_2@1", "ho_3@1", "ho_4@1")]
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lp = tmp_path / "ledger.sqlite3"
            h_warm = _materialize_harness(tmp_path, "warm_champ", extra_pred_code="WARM_CHAMP = 1")
            cfg = EvolveConfig(
                suite=suite.id,
                generations=3,
                candidates=1,
                repeats=1,
                concurrency=4,
                minutes=35.0,
                model="pinned/model-a",
                auto_verify_on_finish=True,
                deadline_unix=time.time() + 70.0 * 60.0,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)

            # Finding #1: Warm-started strong champion (seed_digest == incumbent.digest, local mean = 0.28 > 0.05)
            # MUST NOT be classified as naive template in either EvolverTools or Evolution!
            view_warm = {
                "seed": {"digest": h_warm.digest, "smoke": {"score": 0.28}},
                "incumbent": h_warm.digest,
                "rounds": [],
            }
            self.assertFalse(evo._incumbent_is_naive_template(view_warm, incumbent_digest=h_warm.digest))

            evo_ws = tmp_path / "evo_warm"
            copy_tree(h_warm.root, evo_ws / "work" / "candidates" / "a")
            (evo_ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            (evo_ws / "work" / "proposals" / "a.md").write_text("---\nbase: incumbent\n---\nTweak.\n", encoding="utf-8")
            pred_a = evo_ws / "work" / "candidates" / "a" / "template" / "predictor.py"
            pred_a.write_text(pred_a.read_text(encoding="utf-8") + "\nTWEAK = 1\n", encoding="utf-8")
            # Also change [agent].model on candidate while pinned=True (Finding #2)
            toml_a = evo_ws / "work" / "candidates" / "a" / "harness.toml"
            toml_a.write_text(
                toml_a.read_text(encoding="utf-8").replace(h_warm.agent.model, "other/model-b"),
                encoding="utf-8",
            )

            ev_tools = EvolverTools(
                root=evo_ws,
                incumbent=h_warm,
                names=("a",),
                tag="g1",
                runtime=None,
                smoke=b1,
                others=[],
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=1,
                suite_gates=suite_gates,
                seed_digest=h_warm.digest,
                pinned=True,
                fast_track_active=True,
                force_template_only=True,
            )
            inc_strong_rep = {
                b1.task.id: _ok_report(
                    0.28,
                    probes={"probe_status": "passed", "probe_pass_rate": 0.90, "probe_passed": True},
                    forecast_digest="fd_warm_inc",
                )
            }
            # Finding #3: cand at 0.82 clears screen (0.78) & min_rate (0.70), below outer target (0.88) -> MUST warn!
            cand_below_outer_rep = {
                b1.task.id: _ok_report(
                    0.30,
                    probes={"probe_status": "failed", "probe_pass_rate": 0.82, "probe_passed": False},
                    forecast_digest="fd_warm_cand",
                )
            }
            self.assertFalse(ev_tools._incumbent_is_naive_template(ref_reports=inc_strong_rep))

            with (
                patch.object(ev_tools, "incumbent_smoke", return_value=inc_strong_rep),
                patch.object(ev_tools, "_judge_template", return_value=cand_below_outer_rep),
            ):
                chk = ev_tools.check_candidate("a")
            # Finding #2: pinned=True ignores [agent].model diff -> template_only=True & passes force_template_only!
            self.assertTrue(chk["ok"], chk.get("problems"))
            self.assertTrue(chk["template_only"], chk)
            # Finding #3: non-naive screen_probe_below_outer_target advisory surfaced in warnings!
            self.assertTrue(
                any("外循环严格采纳门槛 88.0%" in w for w in chk.get("warnings", ())),
                chk.get("warnings"),
            )

            # Finding #2 on loop side: _candidate_record respects self.config.model pinning!
            h_cand = Harness.load(evo_ws / "work" / "candidates" / "a")
            body, tpl_only = evo._candidate_record(
                1,
                h_warm,
                {
                    "name": "a",
                    "status": "proposed",
                    "ok": True,
                    "digest": h_cand.digest,
                    "harness": h_cand,
                    "agent": {**chk["agent"], "model": "other/model-b"},
                    "changes": [{"path": c["path"], "patch": c.get("patch", "")} for c in chk["changes"]],
                    "summary": chk["summary"],
                    "proposal": chk.get("proposal", ""),
                    "problems": [],
                    "warnings": [],
                },
                seen=set(),
            )
            self.assertTrue(tpl_only, body)

            # Finding #4: Before Gen 1 starts on seed (C=4, 4 holdout tasks, 35m):
            # 1 arm -> 1 wave (50m = 3000s), but assume_two_arms=True -> 2 waves (85m = 5100s)!
            view_seed_only = {"seed": {"digest": "s0"}, "incumbent": "s0", "rounds": []}
            res_1arm = evo._holdout_verify_reserve_seconds(view_seed_only, assume_two_arms=False)
            res_2arm = evo._holdout_verify_reserve_seconds(view_seed_only, assume_two_arms=True)
            self.assertAlmostEqual(res_1arm, 3000.0, places=1)
            self.assertAlmostEqual(res_2arm, 5100.0, places=1)
            # With 70m remaining (< 85m two-arm reserve), Gen 1 MUST wind down!
            self.assertIsNotNone(evo._deadline_wind_down_needed(view_seed_only, 1))


if __name__ == "__main__":
    unittest.main()
