"""V26 WS-6 end-to-end cross-workstream integration and V25 4-run offline replay gate tests.

Covers all 4 cross-workstream integration seams:
1. WS-2 ``loop.py`` <-> WS-3 ``evolver.py`` run-scoped quarantined ``cold_start_draft`` handoff
   (``evolver_note["cold_start_draft"]`` -> ``reset_candidate(base="draft:...")``
   -> untouched rejection -> fixed acceptance).
2. 5-layer probe alignment across WS-1 ``GatePolicy``, WS-2 ``loop.py``, WS-3 ``evolver.py``,
   WS-1 ``relay.py``, WS-5a ``EpisodeConfig``/``workspace.py``/``tools.py``, and WS-1 ``suite.py``.
3. Mode B autonomous acquired-model unlock across WS-5b ``config.py``/``acquire.py``/``broker.py``/``artifacts.py``,
   WS-3 ``evolver.py`` (``probe_pretrained_model``), and WS-1 ``verify.py``.
4. Offline read-only replay gate over the 4 live V25 snapshots (read from ``ECOGYM_V25_SNAPSHOT_DIR``;
   skips cleanly when unset so CI stays portable and zero personal paths are hardcoded).
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.domains import load_domains
from ecogym.episodes.judge import Limits
from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import config as model_config_mod
from ecogym.episodes.runner import EpisodeConfig
from ecogym.episodes.tools import (
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    walk_forward_selection,
)
from ecogym.episodes.workspace import LOCAL_STAGE, SCORED_STAGE, export_visible
from ecogym.evaluation.gates import GatePolicy, evaluate_candidate_gates
from ecogym.evaluation.harness import Bench, Evaluation, Genome
from ecogym.evaluation.suite import TaskPair, compare_suite
from ecogym.evolution import (
    evidence,
    experience,
    pareto,
    playbook,
    relay,
    verify,
)
from ecogym.evolution.evolver import (
    DRAFT_BASE_PREFIX,
    EvolverSettings,
    EvolverTools,
    ToolError,
    _load_drafts_from_inputs,
    _project_hidden_runtime,
    _template_monolith_check,
    copy_tree,
)
from ecogym.evolution.fold import (
    EVAL_SCALE_EPISODE,
    EVAL_SCALE_TEMPLATE,
    finished_rounds,
    fold,
)
from ecogym.evolution.loop import Evolution, EvolveConfig, Snapshot
from ecogym.harness import Harness, normalize, seed, store
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.suite import SuiteGates, suite_spec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

V25_SNAPSHOT_ENV = "ECOGYM_V25_SNAPSHOT_DIR"


def _v25_runs_root() -> Path | None:
    raw = os.environ.get(V25_SNAPSHOT_ENV, "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.is_dir() else None


def _make_harness(folder: Path, *, name: str, predictor_extra: str = "") -> Harness:
    folder.mkdir(parents=True, exist_ok=True)
    copy_tree(seed().root, folder)
    pred = folder / "template" / "predictor.py"
    pred.write_text(
        pred.read_text(encoding="utf-8") + f"\n# variant {name}\n{predictor_extra}\n",
        encoding="utf-8",
    )
    normalize(folder, name=name, parent="", author="test")
    h = Harness.load(folder)
    store(h)
    return h


def _make_probe_bench(
    task_id: str,
    *,
    dataset: str,
    seed_val: int = 11,
    days: int = 40,
    with_probes: bool = True,
) -> Bench:
    probes = (
        ({"name": "act_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},)
        if with_probes
        else ()
    )
    task = synthetic_task(
        id=task_id,
        dataset=dataset,
        known_future_roles=("action",),
        probes=probes,
    )
    return synthetic_bench(task=task, frame=synthetic_frame(days=days, seed=seed_val))


def _ok_report(
    score: float,
    *,
    probes: dict[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
    fit_seconds: float = 0.1,
    seconds: float = 0.4,
    origins: int = 48,
    forecast_digest: str = "fd_ok",
) -> dict[str, Any]:
    rep: dict[str, Any] = {
        "status": "ok",
        "score": float(score),
        "coverage": 1.0,
        "origins": int(origins),
        "interval": [float(score), float(score)],
        "fit_seconds": float(fit_seconds),
        "seconds": float(seconds),
        "errors": [],
        "stderr": "",
        "cells": [{"cell": "y@1", "skill": float(score)}, {"cell": "y@6", "skill": float(score)}],
        "forecast_digest": forecast_digest,
    }
    if probes is not None:
        rep["probes"] = dict(probes)
    if diagnostics is not None:
        rep["diagnostics"] = dict(diagnostics)
    return rep


def _eval_with_skill(bench: Bench, stage_name: str, skill: float, *, solver: str = "s") -> Evaluation:
    stg = bench.stage(stage_name)
    base_err = np.asarray(stg.baseline, dtype=np.float64) - np.asarray(stg.observed, dtype=np.float64)
    pred = np.asarray(stg.observed, dtype=np.float64) + (1.0 - float(skill)) * base_err
    return Evaluation(Genome(solver, {}), stg, pred, np.zeros(len(stg.cells), dtype=int))


def _block_eval(scales: list[float], *, stage_name: str = LOCAL_STAGE) -> Evaluation:
    """Create a deterministic block-structured Evaluation matching a target skill (1 - scale)."""
    bench = synthetic_bench(frame=synthetic_frame(days=45, seed=77))
    stg = bench.stage(stage_name)
    obs = np.asarray(stg.observed, dtype=np.float64)
    base = np.asarray(stg.baseline, dtype=np.float64)
    n_orig = obs.shape[1]
    scale_vec = np.empty(n_orig, dtype=np.float64)
    per = max(1, n_orig // len(scales))
    for i in range(n_orig):
        scale_vec[i] = scales[min(len(scales) - 1, i // per)]
    pred = obs + (base - obs) * scale_vec[None, :]
    return Evaluation(Genome("blk", {}), stg, pred, np.zeros(len(stg.cells), dtype=int))


# ============================================================================
# 1. WS-2 loop.py <-> WS-3 evolver.py Run-Scoped Cold-Start Draft Handoff
# ============================================================================


class TestV26ColdStartDraftHandoffEndToEnd(unittest.TestCase):
    """End-to-end WS-2 <-> WS-3 run-scoped quarantined cold_start_draft lifecycle."""

    def test_loop_persists_draft_note_and_evolver_resets_rejects_untouched_and_accepts_fixed(self) -> None:
        bench = _make_probe_bench("e2e.draft@1", dataset="dom_a", with_probes=True)
        gates = SuiteGates(
            min_delta=0.005,
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )
        suite = SimpleNamespace(
            id="e2e.draft",
            title="draft",
            train=(bench.task.id,),
            holdout=(),
            digest="sd_draft",
            gates=gates,
            tasks=lambda _split="train": [bench.task],
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_seed = seed()
                store(h_seed)
                h_draft = _make_harness(
                    root / "draft_src",
                    name="g1_near_miss",
                    predictor_extra="DRAFT_MARKER = 'from_ws2_relay_near_miss'\n",
                )
                ledger_path = root / "ledger.sqlite3"
                cfg = EvolveConfig(suite=suite.id, generations=3, candidates=2, repeats=1, concurrency=1)
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(cfg, ledger_path)
                evo.benches = {bench.task.id: bench}
                evo.tasks = [bench.task]

                run_a = "evo:v26_e2e_run_A"
                run_b = "evo:v26_e2e_run_B"
                with Ledger(ledger_path) as ledger:
                    for rid in (run_a, run_b):
                        ledger.append(
                            rid,
                            "evolve_started",
                            {
                                "config": cfg.to_dict(),
                                "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                                "seed": {"digest": h_seed.digest, "name": "seed"},
                            },
                        )

                # Step 1 (WS-2): persist quarantined cold-start draft for run_a -> writes draft.json + evolver_note
                rec = evo._persist_cold_start_draft(
                    run_a,
                    1,
                    h_seed,
                    {
                        "name": "g1a",
                        "digest": h_draft.digest,
                        "harness": h_draft,
                        "local_score": 0.24,
                        "probe_pass_rate": 0.55,
                        "blockers": ["probe_gate_failed:e2e.draft@1"],
                    },
                    source="relay",
                )
                self.assertTrue(rec["quarantined"])
                self.assertFalse(rec["adoptable"])
                self.assertEqual(rec["run_id"], run_a)
                self.assertTrue(Path(rec["template_dir"], "predictor.py").is_file())

                view_a = evo.view(run_a)
                view_b = evo.view(run_b)
                draft_notes_a = [n for n in (view_a.get("notes") or ()) if n.get("kind") == "cold_start_draft"]
                self.assertEqual(len(draft_notes_a), 1)
                self.assertIn("cold_start_draft", draft_notes_a[0])

                # Step 2 (Cross-run isolation): run_b NEVER sees run_a's draft via loop OR evolver loader!
                self.assertEqual(evo._collect_cold_start_drafts(view_b, h_seed, run_id=run_b), [])
                self.assertEqual(
                    _load_drafts_from_inputs(
                        view=view_a,
                        drafts_dir=evo._drafts_dir(run_a),
                        run_id=run_b,
                    ),
                    {},
                )

                # Step 3 (WS-2 -> WS-3 handoff): _run_evolver_session passes drafts + drafts_dir + run_id
                captured_kw: dict[str, Any] = {}

                def _capture_run_evolver(**kwargs: Any) -> dict[str, Any]:
                    captured_kw.update(kwargs)
                    return {
                        "session": {"status": "finished", "seconds": 1.0, "tokens": 10, "final_text": ""},
                        "candidates": [],
                    }

                with (
                    patch("ecogym.evolution.loop.run_evolver", side_effect=_capture_run_evolver),
                    patch("ecogym.episodes.expert.guidance", return_value=[]),
                    patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
                ):
                    evo._run_evolver_session(
                        run_a,
                        2,
                        h_seed,
                        view_a,
                        Snapshot(0, {bench.task.id: "g0"}),
                        settings=EvolverSettings(minutes=10.0, tokens=5000, model="test/m", candidates=1),
                    )
                self.assertEqual(captured_kw["drafts_dir"], evo._drafts_dir(run_a))
                self.assertEqual(len(captured_kw["cold_start_drafts"]), 1)
                self.assertEqual(captured_kw["cold_start_drafts"][0]["digest"], h_draft.digest)

                # Step 4 (WS-3): EvolverTools loads the draft directly from WS-2's view/drafts_dir
                loaded_drafts = _load_drafts_from_inputs(
                    view=view_a,
                    cold_start_drafts=captured_kw["cold_start_drafts"],
                    drafts_dir=captured_kw["drafts_dir"],
                    run_id=run_a,
                )
                self.assertEqual(len(loaded_drafts), 1)
                draft_label = next(iter(loaded_drafts))
                self.assertTrue(draft_label.startswith(DRAFT_BASE_PREFIX))

                evo_ws = root / "evolver_gen2"
                copy_tree(h_seed.root, evo_ws / "work" / "candidates" / "a")
                tools = EvolverTools(
                    root=evo_ws,
                    incumbent=h_seed,
                    names=("a",),
                    tag="g2",
                    runtime=None,
                    smoke=bench,
                    others=[],
                    limits=Limits(),
                    forbidden=(),
                    deadline=clock.now() + 600.0,
                    usage=dict,
                    event=lambda *_: None,
                    generation=2,
                    suite_gates=gates,
                    drafts=loaded_drafts,
                    drafts_dir=captured_kw["drafts_dir"],
                    run_id=run_a,
                )

                # Step 5: reset_candidate(base="draft:...") copies draft template into candidates/a
                rst = tools.reset_candidate("a", draft_label, scope="template")
                self.assertTrue(rst.get("reset"))
                self.assertTrue(rst.get("quarantined_draft"))
                cand_pred = evo_ws / "work" / "candidates" / "a" / "template" / "predictor.py"
                self.assertIn("DRAFT_MARKER", cand_pred.read_text(encoding="utf-8"))

                # Step 6: Untouched quarantined draft MUST be rejected by check_candidate!
                (evo_ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
                (evo_ws / "work" / "proposals" / "a.md").write_text(
                    "---\nbase: incumbent\n---\nAttempt untouched draft.\n", encoding="utf-8"
                )
                inc_rep = {
                    bench.task.id: _ok_report(
                        0.0,
                        probes={"probe_status": "failed", "probe_pass_rate": 0.0, "probe_passed": False},
                        forecast_digest="fd_seed",
                    )
                }
                fixed_rep = {
                    bench.task.id: _ok_report(
                        0.26,
                        probes={"probe_status": "passed", "probe_pass_rate": 1.0, "probe_passed": True},
                        forecast_digest="fd_fixed",
                    )
                }
                with (
                    patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                    patch.object(tools, "_judge_template", return_value=fixed_rep),
                ):
                    chk_untouched = tools.check_candidate("a")
                self.assertFalse(chk_untouched["ok"], chk_untouched)

                # Step 7: Edit candidate to fix the blocker -> check_candidate ACCEPTS cleanly!
                cand_pred.write_text(
                    cand_pred.read_text(encoding="utf-8") + "\n# repaired action monotonicity\nREPAIRED = True\n",
                    encoding="utf-8",
                )
                with (
                    patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                    patch.object(tools, "_judge_template", return_value=fixed_rep),
                ):
                    chk_fixed = tools.check_candidate("a")
                self.assertTrue(chk_fixed["ok"], chk_fixed.get("problems"))


# ============================================================================
# 2. 5-Layer Probe Alignment End-to-End
# ============================================================================


class TestV26FiveLayerProbeAlignmentEndToEnd(unittest.TestCase):
    """End-to-end probe policy consistency across GatePolicy -> loop -> evolver -> relay -> episodes -> suite."""

    def test_five_layer_calibrated_probe_and_group_floor_alignment(self) -> None:
        b_gh = _make_probe_bench("gh.t1@1", dataset="greenhouse", seed_val=101, with_probes=True)
        b_mc = _make_probe_bench("mc.t1@1", dataset="microcosm", seed_val=202, with_probes=True)
        benches = [b_gh, b_mc]
        tasks = [b.task for b in benches]
        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            resamples=200,
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )
        suite = SimpleNamespace(
            id="e2e.cross5",
            title="5-layer probe test",
            train=(b_gh.task.id, b_mc.task.id),
            holdout=(),
            digest="sd_cross5",
            gates=gates,
            tasks=lambda _split="train": tasks,
        )
        inc_ep_pr = 0.859

        # Layer 1: GatePolicy canonical targets
        policy = GatePolicy.from_suite_gates(gates)
        outer_target = policy.effective_probe_target(incumbent_pass_rate=inc_ep_pr, mode="outer")
        relay_target = policy.effective_probe_target(incumbent_pass_rate=inc_ep_pr, mode="relay")
        screen_target = policy.effective_probe_target(
            incumbent_pass_rate=inc_ep_pr, mode="screen", screen_jitter_tol=0.02
        )
        self.assertAlmostEqual(outer_target, 0.839, places=4)
        self.assertAlmostEqual(relay_target, 0.839, places=4)
        self.assertAlmostEqual(screen_target, 0.819, places=4)
        self.assertAlmostEqual(policy.min_probe_pass_rate or 0.0, 0.70, places=4)
        self.assertFalse(policy.allow_preexisting_diag_exemption)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_seed = seed()
                store(h_seed)
                ledger_path = root / "ledger.sqlite3"
                cfg = EvolveConfig(suite=suite.id, generations=2, candidates=2, repeats=1, concurrency=1)
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(cfg, ledger_path)
                evo.benches = {b.task.id: b for b in benches}
                evo.tasks = tasks

                # Layer 2: loop._calibrated_target_probe_bar + _episode -> EpisodeConfig.target_probe_bar
                view_hist = {
                    "seed": {"digest": h_seed.digest},
                    "incumbent": h_seed.digest,
                    "rounds": [
                        {
                            "generation": 0,
                            "finished": True,
                            "incumbent": h_seed.digest,
                            "episodes": [
                                {
                                    "role": "incumbent",
                                    "harness": h_seed.digest,
                                    "task": b_gh.task.id,
                                    "status": "finished",
                                    "score": 0.25,
                                    "score_status": "ok",
                                    "predictions": "pred_gh",
                                    "probes": {"probe_status": "failed", "probe_pass_rate": 0.80},
                                },
                                {
                                    "role": "incumbent",
                                    "harness": h_seed.digest,
                                    "task": b_mc.task.id,
                                    "status": "finished",
                                    "score": 0.26,
                                    "score_status": "ok",
                                    "predictions": "pred_mc",
                                    "probes": {"probe_status": "failed", "probe_pass_rate": 0.918},
                                },
                            ],
                        }
                    ],
                }
                # V31 Pillar 1: naive seed escape enforces protocol floor (0.70 outer / 0.60 screen) rather than
                # seed's ephemeral episode ratchet (0.839), while still blocking below-floor (< 0.60) & group collapse!
                loop_outer_bar = evo._calibrated_target_probe_bar(view_hist, h_seed.digest, mode="outer")
                self.assertAlmostEqual(loop_outer_bar, 0.70, places=3)

                seen_ep_cfg: list[EpisodeConfig] = []

                def _spy_run_episode(ep_cfg: EpisodeConfig, *_a: Any, **_kw: Any) -> dict[str, Any]:
                    seen_ep_cfg.append(ep_cfg)
                    return {
                        "episode": "ep:spy1",
                        "status": "finished",
                        "score": 0.28,
                        "predictions": None,
                        "seconds": 10.0,
                        "tokens": 100,
                        "metered_tokens": 100,
                        "submissions": 1,
                        "local_evaluations": 1,
                        "scored": {"status": "ok", "score": 0.28},
                    }

                with patch("ecogym.evolution.loop.run_episode", side_effect=_spy_run_episode):
                    evo._episode(
                        "evo:l5",
                        1,
                        h_seed,
                        "candidate",
                        "a",
                        b_gh.task,
                        0,
                        Snapshot(0, {b_gh.task.id: "g0"}),
                        "plan:1",
                        1,
                        target_probe_bar=loop_outer_bar,
                    )
                self.assertEqual(len(seen_ep_cfg), 1)
                self.assertAlmostEqual(seen_ep_cfg[0].target_probe_bar or 0.0, 0.70, places=3)

                # Layer 3: evolver.check_candidate rejects strong template at 0.718 (< 0.819) & group collapse (0.55)
                evo_ws = root / "evo_l3"
                copy_tree(h_seed.root, evo_ws / "work" / "candidates" / "a")
                (evo_ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
                (evo_ws / "work" / "proposals" / "a.md").write_text(
                    "---\nbase: incumbent\n---\nTest strong template.\n", encoding="utf-8"
                )
                pred_p = evo_ws / "work" / "candidates" / "a" / "template" / "predictor.py"
                pred_p.write_text(
                    pred_p.read_text(encoding="utf-8") + "\n# strong edit\nALPHA = 1.5\n",
                    encoding="utf-8",
                )

                tools = EvolverTools(
                    root=evo_ws,
                    incumbent=h_seed,
                    names=("a",),
                    tag="l3",
                    runtime=None,
                    smoke=b_gh,
                    others=[b_mc],
                    limits=Limits(),
                    forbidden=(),
                    deadline=clock.now() + 600.0,
                    usage=dict,
                    event=lambda *_: None,
                    generation=3,
                    suite_gates=gates,
                    incumbent_episode_probe_rate=inc_ep_pr,
                )
                inc_naive_rep = {
                    b_gh.task.id: _ok_report(
                        0.0, probes={"probe_status": "failed", "probe_pass_rate": 0.34}, forecast_digest="fi1"
                    ),
                    b_mc.task.id: _ok_report(
                        0.0, probes={"probe_status": "failed", "probe_pass_rate": 0.34}, forecast_digest="fi2"
                    ),
                }
                strong_below_floor = {
                    b_gh.task.id: _ok_report(
                        0.25, probes={"probe_status": "failed", "probe_pass_rate": 0.55}, forecast_digest="fc1"
                    ),
                    b_mc.task.id: _ok_report(
                        0.25, probes={"probe_status": "failed", "probe_pass_rate": 0.55}, forecast_digest="fc2"
                    ),
                }
                strong_group_collapse = {
                    b_gh.task.id: _ok_report(
                        0.25, probes={"probe_status": "failed", "probe_pass_rate": 0.45}, forecast_digest="fg1"
                    ),
                    b_mc.task.id: _ok_report(
                        0.25, probes={"probe_status": "passed", "probe_pass_rate": 1.00}, forecast_digest="fg2"
                    ),
                }
                strong_compliant = {
                    b_gh.task.id: _ok_report(
                        0.25, probes={"probe_status": "failed", "probe_pass_rate": 0.718}, forecast_digest="fp1"
                    ),
                    b_mc.task.id: _ok_report(
                        0.25, probes={"probe_status": "failed", "probe_pass_rate": 0.718}, forecast_digest="fp2"
                    ),
                }
                with patch.object(tools, "incumbent_smoke", return_value=inc_naive_rep):
                    with patch.object(tools, "_judge_template", return_value=strong_below_floor):
                        chk_low = tools.check_candidate("a")
                    self.assertFalse(chk_low["ok"], chk_low)
                    with patch.object(tools, "_judge_template", return_value=strong_group_collapse):
                        chk_grp = tools.check_candidate("a")
                    self.assertFalse(chk_grp["ok"], chk_grp)
                    with patch.object(tools, "_judge_template", return_value=strong_compliant):
                        chk_ok = tools.check_candidate("a")
                    self.assertTrue(chk_ok["ok"], chk_ok.get("problems"))

                # Layer 4: relay ranks feasible compliant candidate ahead of infeasible & group-collapsed peers,
                # and pick_stage_elites/select_finalists preserve task_groups even if caller omits task_groups!
                relay_cands = [
                    {"name": "infeas_high", "digest": "d_infeas", "smoke": {"probes": {"pass_rate": 0.718}}},
                    {"name": "grp_collapse", "digest": "d_grpcol"},
                    {"name": "compliant", "digest": "d_comp"},
                ]
                relay_eps = [
                    {"role": "incumbent", "task": b_gh.task.id, "status": "finished", "score": 0.20},
                    {"role": "incumbent", "task": b_mc.task.id, "status": "finished", "score": 0.20},
                    {
                        "role": "candidate", "candidate": "infeas_high", "task": b_gh.task.id,
                        "status": "finished", "score": 0.30, "probes": {"probe_pass_rate": 0.718},
                    },
                    {
                        "role": "candidate", "candidate": "infeas_high", "task": b_mc.task.id,
                        "status": "finished", "score": 0.30, "probes": {"probe_pass_rate": 0.718},
                    },
                    {
                        "role": "candidate", "candidate": "grp_collapse", "task": b_gh.task.id,
                        "status": "finished", "score": 0.29, "probes": {"probe_pass_rate": 0.60},
                    },
                    {
                        "role": "candidate", "candidate": "grp_collapse", "task": b_mc.task.id,
                        "status": "finished", "score": 0.29, "probes": {"probe_pass_rate": 1.00},
                    },
                    {
                        "role": "candidate", "candidate": "compliant", "task": b_gh.task.id,
                        "status": "finished", "score": 0.215, "probes": {"probe_pass_rate": 0.85},
                    },
                    {
                        "role": "candidate", "candidate": "compliant", "task": b_mc.task.id,
                        "status": "finished", "score": 0.215, "probes": {"probe_pass_rate": 0.86},
                    },
                ]
                ranked = relay.rank_stage_candidates(
                    relay_cands,
                    relay_eps,
                    tasks,
                    required_probe_pass_rate=relay_target,
                    min_group_probe_rate=policy.min_group_probe_rate,
                )
                self.assertEqual(ranked[0]["name"], "compliant")
                self.assertTrue(ranked[0]["feasible"])
                by_rname = {r["name"]: r for r in ranked}
                self.assertFalse(by_rname["infeas_high"]["feasible"])
                self.assertFalse(by_rname["grp_collapse"]["feasible"])
                # Omitting task_groups in pick_stage_elites / select_finalists MUST still honor task_groups!
                elites = relay.pick_stage_elites(
                    ranked,
                    beam_width=2,
                    required_probe_pass_rate=relay_target,
                    min_group_probe_rate=policy.min_group_probe_rate,
                )
                self.assertEqual(elites[0]["name"], "compliant")
                self.assertTrue(elites[0]["feasible"])
                if len(elites) > 1:
                    self.assertFalse(elites[1]["feasible"])
                stage_rec = {
                    "stage": 1,
                    "tasks": [t.id for t in tasks],
                    "candidates": relay_cands,
                    "ranking": ranked,
                    "episodes": relay_eps,
                }
                finalists = relay.select_finalists(
                    [stage_rec],
                    limit=2,
                    required_probe_pass_rate=relay_target,
                    min_group_probe_rate=policy.min_group_probe_rate,
                )
                self.assertEqual([f["digest"] for f in finalists], ["d_comp"])

                # Layer 5a: workspace.export_visible renders start probe status, failing probe names & calibrated bar
                data_dir = root / "ep_ws" / "data"
                export_visible(
                    b_gh,
                    data_dir,
                    start_probes={
                        "status": "failed",
                        "evaluated": 5,
                        "passed": 3,
                        "pass_rate": 0.60,
                        "failed_probes": [
                            {
                                "name": "act_pos",
                                "relation": "x -> y",
                                "expected_sign": 1,
                                "observed_sign": -1,
                            }
                        ],
                    },
                    target_probe_bar=outer_target,
                    min_probe_pass_rate=policy.min_probe_pass_rate,
                )
                profile_txt = (data_dir / "profile.md").read_text(encoding="utf-8")
                self.assertIn("act_pos", profile_txt)
                self.assertIn("60.0%", profile_txt)
                self.assertIn("83.9%", profile_txt)

                # Layer 5b: episodes.tools.walk_forward_selection honors calibrated target_probe_bar=0.839
                s_uq = _block_eval([0.75] * 10, stage_name=LOCAL_STAGE)
                s_pre = _block_eval([0.75] * 10, stage_name=LOCAL_STAGE)
                c_uq_same = _block_eval([0.75] * 10, stage_name=LOCAL_STAGE)
                c_pre_same = _block_eval([0.75] * 10, stage_name=LOCAL_STAGE)
                start_p80 = {"status": "failed", "evaluated": 10, "passed": 8, "pass_rate": 0.80, "all_passed": False}
                start_p85 = {"status": "failed", "evaluated": 20, "passed": 17, "pass_rate": 0.85, "all_passed": False}
                cand_p100 = {"status": "passed", "evaluated": 10, "passed": 10, "pass_rate": 1.00, "all_passed": True}
                wf_repair = walk_forward_selection(
                    c_uq_same,
                    s_uq,
                    candidate_pre=c_pre_same,
                    start_pre=s_pre,
                    candidate_probes=cand_p100,
                    start_probes=start_p80,
                    require_probes=True,
                    min_probe_pass_rate=0.70,
                    target_probe_bar=outer_target,
                )
                self.assertTrue(wf_repair["passed"], wf_repair)
                wf_already_met = walk_forward_selection(
                    c_uq_same,
                    s_uq,
                    candidate_pre=c_pre_same,
                    start_pre=s_pre,
                    candidate_probes=cand_p100,
                    start_probes=start_p85,
                    require_probes=True,
                    min_probe_pass_rate=0.70,
                    target_probe_bar=outer_target,
                )
                self.assertFalse(wf_already_met["passed"], wf_already_met)

                # Layer 5c: evaluation.suite.compare_suite enforces the exact same GatePolicy
                ev_inc_gh = _eval_with_skill(b_gh, SCORED_STAGE, 0.20, solver="inc")
                ev_inc_mc = _eval_with_skill(b_mc, SCORED_STAGE, 0.20, solver="inc")
                ev_cand_gh = _eval_with_skill(b_gh, SCORED_STAGE, 0.32, solver="cand")
                ev_cand_mc = _eval_with_skill(b_mc, SCORED_STAGE, 0.32, solver="cand")
                pairs_fail_bar = [
                    TaskPair(
                        b_gh.task.id, (ev_cand_gh,), (ev_inc_gh,), group="greenhouse",
                        probe_passed=False, probe_pass_rate=0.718, probe_status="failed",
                        incumbent_probe_pass_rate=0.80,
                        diagnostic_violation_rate=0.0, diagnostic_status="ok",
                    ),
                    TaskPair(
                        b_mc.task.id, (ev_cand_mc,), (ev_inc_mc,), group="microcosm",
                        probe_passed=False, probe_pass_rate=0.718, probe_status="failed",
                        incumbent_probe_pass_rate=0.918,
                        diagnostic_violation_rate=0.0, diagnostic_status="ok",
                    ),
                ]
                dec_fail = compare_suite(pairs_fail_bar, gates, "l5-seed", deterministic=True)
                self.assertFalse(dec_fail.adopted, dec_fail)
                self.assertAlmostEqual(dec_fail.required_probe_pass_rate or 0.0, outer_target, places=3)

                pairs_pass = [
                    TaskPair(
                        b_gh.task.id, (ev_cand_gh,), (ev_inc_gh,), group="greenhouse",
                        probe_passed=False, probe_pass_rate=0.85, probe_status="failed",
                        incumbent_probe_pass_rate=0.80,
                        diagnostic_violation_rate=0.0, diagnostic_status="ok",
                    ),
                    TaskPair(
                        b_mc.task.id, (ev_cand_mc,), (ev_inc_mc,), group="microcosm",
                        probe_passed=False, probe_pass_rate=0.86, probe_status="failed",
                        incumbent_probe_pass_rate=0.918,
                        diagnostic_violation_rate=0.0, diagnostic_status="ok",
                    ),
                ]
                dec_pass = compare_suite(pairs_pass, gates, "l5-seed", deterministic=True)
                self.assertTrue(dec_pass.adopted, dec_pass)
                # Confirm EpisodeTools.final() selects higher-probe compliant submission on tie
                ep_tools = EpisodeTools(
                    bench=b_gh,
                    root=root / "ep_tools_l5",
                    runtime=None,
                    limits=Limits(),
                    deadline=clock.now() + 600.0,
                    usage=dict,
                    event=lambda *_: None,
                    start={"healthy": True, "local": {"score": 0.20}},
                    selection_policy=WALK_FORWARD_SELECTION,
                    require_probes=True,
                    min_probe_pass_rate=0.70,
                    target_probe_bar=outer_target,
                )
                picked = ep_tools._select_best_passing([
                    {
                        "n": 1,
                        "digest": "c1",
                        "local": {"score": 0.25},
                        "local_selection": {
                            "passed": True,
                            "candidate_score": 0.25,
                            "walk_forward_score": 0.25,
                        },
                        "probes": {"pass_rate": 0.75},
                    },
                    {
                        "n": 2,
                        "digest": "c2",
                        "local": {"score": 0.25},
                        "local_selection": {
                            "passed": True,
                            "candidate_score": 0.25,
                            "walk_forward_score": 0.25,
                        },
                        "probes": {"pass_rate": 0.90},
                    },
                ])
                self.assertIsNotNone(picked)
                assert picked is not None
                self.assertEqual(picked["digest"], "c2")


# ============================================================================
# 3. Mode B Autonomous Acquired-Model Unlock End-to-End
# ============================================================================


class TestV26ModeBAutonomousAcquiredModelUnlockEndToEnd(unittest.TestCase):
    """End-to-end config.py -> evolver.probe_pretrained_model -> broker.py -> artifacts.py -> verify.py."""

    def test_autonomous_acquired_model_unlocks_across_config_broker_artifacts_evolver_and_verify(self) -> None:
        bench = _make_probe_bench("e2e.modeb@1", dataset="mb_dom", with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_root = root / "acquired_models"
            acq_root.mkdir(parents=True)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(device="cpu", cache=cache, artifacts=arts)
            try:
                with patch.dict(os.environ, {acquire_mod.ACQUIRED_MODELS_DIR_ENV: str(acq_root)}, clear=False):
                    # Mode B autonomous defaults: pretrained=False, acquire=True, training=True
                    mt_cfg = model_config_mod.ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=False,
                        model_training_enabled=True,
                        model_acquire_enabled=True,
                    )
                    ctx = model_config_mod.ModelToolsContext.from_config(
                        mt_cfg, cache=cache, artifacts=arts, broker=broker
                    )
                    assert ctx is not None
                    pre_allowed = ctx.allowed_models

                    manifest_doc = {
                        "schema": artifacts_mod.MODEL_TOOLS_MANIFEST_SCHEMA,
                        "pretrained": [{"alias": "c2", "model_id": "chronos2_cov"}],
                        "trainers": [],
                        "artifacts": [],
                    }
                    h_seed = seed()
                    evo_ws = root / "evo_mb"
                    copy_tree(h_seed.root, evo_ws / "work" / "candidates" / "a")
                    tools = EvolverTools(
                        root=evo_ws,
                        incumbent=h_seed,
                        names=("a",),
                        tag="mb_e2e",
                        runtime=None,
                        smoke=bench,
                        others=[],
                        limits=Limits(),
                        forbidden=(),
                        deadline=clock.now() + 600.0,
                        usage=dict,
                        event=lambda *_: None,
                        generation=1,
                        model_context=ctx,
                    )
                    v_cfg = EvolveConfig(
                        suite="demo",
                        model_tools_enabled=True,
                        model_pretrained_enabled=False,
                        model_training_enabled=True,
                        model_acquire_enabled=True,
                    )

                    # BEFORE acquisition: blocked uniformly across all 5 layers!
                    self.assertFalse(ctx.is_model_allowed("chronos2_cov"))
                    self.assertNotIn("chronos2_cov", broker._list_available_payload(ctx, arts)["pretrained"])
                    self.assertTrue(
                        artifacts_mod.validate_model_tools_manifest(
                            manifest_doc, allowed_models=pre_allowed, store=arts, model_context=ctx
                        )
                    )
                    with self.assertRaises(ToolError):
                        tools.probe_pretrained_model("chronos2_cov")
                    v_ctx_before = verify._build_verify_model_context(
                        v_cfg, run_id="evo:mb-before", allowed_train_tasks=("t1",), forbidden_tasks=("h1",)
                    )
                    assert v_ctx_before is not None
                    self.assertFalse(v_ctx_before.is_model_allowed("chronos2_cov"))

                    # Autonomous acquisition of amazon/chronos-2 (writes weights + registry.json)
                    model_dir = acq_root / "amazon__chronos-2"
                    model_dir.mkdir(parents=True)
                    (model_dir / "config.json").write_text('{"model_type":"chronos2"}\n', encoding="utf-8")
                    (model_dir / "model.safetensors").write_bytes(b"weights-payload")
                    reg = acquire_mod.AcquiredResourceRegistry(acq_root)
                    reg.record_model(
                        "amazon/chronos-2",
                        local_path=model_dir,
                        resolved_revision="rev_e2e",
                        files_count=2,
                        size_bytes=42,
                    )

                    # AFTER acquisition: dynamically unlocked on the SAME live context across all 5 layers!
                    self.assertTrue(ctx.is_model_allowed("chronos2_cov"))
                    self.assertTrue(ctx.is_model_allowed("chronos2_univar"))
                    self.assertFalse(ctx.is_model_allowed("timesfm25"))

                    avail_after = broker._list_available_payload(ctx, arts)
                    self.assertIn("chronos2_cov", avail_after["pretrained"])
                    self.assertNotIn("timesfm25", avail_after["pretrained"])

                    self.assertEqual(
                        artifacts_mod.validate_model_tools_manifest(
                            manifest_doc, allowed_models=pre_allowed, store=arts, model_context=ctx
                        ),
                        [],
                    )

                    # evolver.probe_pretrained_model now clears ModelToolsContext gating and evaluates!
                    inc_mb_rep = {bench.task.id: _ok_report(0.05, forecast_digest="mb_inc")}
                    cand_mb_rep = {bench.task.id: _ok_report(0.22, forecast_digest="mb_c2")}
                    with (
                        patch.object(tools, "incumbent_smoke", return_value=inc_mb_rep),
                        patch.object(tools, "_judge_template", return_value=cand_mb_rep),
                    ):
                        probe_res = tools.probe_pretrained_model("chronos2_cov")
                    self.assertEqual(probe_res.get("model_id"), "chronos2_cov")
                    self.assertIn("tasks", probe_res)
                    self.assertIn(bench.task.id, probe_res["tasks"])

                    # verify._build_verify_model_context allows acquired chronos2, still blocks unacquired timesfm25!
                    v_ctx_after = verify._build_verify_model_context(
                        v_cfg, run_id="evo:mb-after", allowed_train_tasks=("t1",), forbidden_tasks=("h1",)
                    )
                    assert v_ctx_after is not None
                    self.assertTrue(v_ctx_after.is_model_allowed("chronos2_cov"))
                    self.assertTrue(v_ctx_after.is_model_allowed("chronos2_univar"))
                    self.assertFalse(v_ctx_after.is_model_allowed("timesfm25"))

                    # Guardrail: disabling model_acquire_enabled keeps pretrained strictly blocked
                    v_cfg_off = replace(v_cfg, model_acquire_enabled=False)
                    v_ctx_off = verify._build_verify_model_context(
                        v_cfg_off, run_id="evo:mb-off", allowed_train_tasks=("t1",), forbidden_tasks=("h1",)
                    )
                    assert v_ctx_off is not None
                    self.assertFalse(v_ctx_off.is_model_allowed("chronos2_cov"))
            finally:
                broker.close()


# ============================================================================
# 4. V25 4-Run Offline Ledger Replay Gate (ECOGYM_V25_SNAPSHOT_DIR)
# ============================================================================


class TestV26V25FourRunOfflineReplayGate(unittest.TestCase):
    """Offline read-only replay gate against the 4 live V25 snapshots (skips cleanly when env unset)."""

    @classmethod
    def setUpClass(cls) -> None:
        load_domains()

    def _require_snapshots(self) -> Path:
        root = _v25_runs_root()
        if root is None:
            self.skipTest(f"{V25_SNAPSHOT_ENV} not set or directory unavailable")
        for rname in ("run1", "run2", "run3", "run4"):
            if not (root / rname / "ledger.sqlite3").is_file():
                self.skipTest(f"Missing V25 snapshot ledger: {root / rname / 'ledger.sqlite3'}")
        return root

    def _load_view(self, snap_root: Path, run_name: str, td: Path) -> tuple[int, str, dict[str, Any]]:
        dst = td / f"{run_name}_ledger.sqlite3"
        shutil.copy2(snap_root / run_name / "ledger.sqlite3", dst)
        with Ledger(dst) as lg:
            verified = lg.verify()
            rid = lg.runs()[0]
            view = fold(lg.events(rid))
        return verified, rid, view

    def test_01_all_four_ledgers_verify_fold_eval_scale_and_zero_opposing_playbook_ops(self) -> None:
        snap_root = self._require_snapshots()
        expected_gens = {
            "run1": ([0, 1, 2, 3], []),
            "run2": ([0, 1, 2, 3, 4, 5], []),
            "run3": ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [7, 8, 9]),
            "run4": ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [6, 7, 8, 9]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            total_ops_all = 0
            for rname, (want_fin, want_tpl) in expected_gens.items():
                verified, _rid, view = self._load_view(snap_root, rname, td)
                self.assertGreater(verified, 100, rname)
                fin = finished_rounds(view)
                self.assertEqual([r["generation"] for r in fin], want_fin, rname)
                for rd in fin:
                    want_scale = EVAL_SCALE_TEMPLATE if rd["generation"] in want_tpl else EVAL_SCALE_EPISODE
                    self.assertEqual(rd["eval_scale"], want_scale, f"{rname} gen {rd['generation']}")

                # Zero same-round opposing Playbook ops across every finished round of all 4 runs!
                for rd in finished_rounds(view, include_gen0=False):
                    g = int(rd["generation"])
                    delta_obj = playbook.curate_round_deltas(view, g)
                    ops = (delta_obj or {}).get("ops") or []
                    total_ops_all += len(ops)
                    by_id: dict[str, set[str]] = {}
                    for op in ops:
                        eid = str(op.get("entry_id") or op.get("id") or "")
                        if eid:
                            by_id.setdefault(eid, set()).add(str(op.get("op") or ""))
                    for eid, kinds in by_id.items():
                        has_pos = bool(kinds & {"SUPPORT", "MARK_ABSORBED"})
                        has_neg = bool(kinds & {"REFUTE"})
                        self.assertFalse(
                            has_pos and has_neg,
                            f"{rname} gen {g} emitted opposing Playbook ops on {eid}: {kinds}",
                        )
            self.assertGreater(total_ops_all, 50)

    def test_02_run1_g3_dacf6171_rejected_and_g4_ccbe3efa_preserved_in_beam2_relay(self) -> None:
        snap_root = self._require_snapshots()
        suite = suite_spec("ecology.control.cross_domain@1")
        policy = GatePolicy.from_suite_gates(suite.gates)
        tasks_by_id = {t.id: t for t in suite.tasks("train")}
        task_groups = {t.id: t.dataset for t in suite.tasks("train")}

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            _n, _rid, view = self._load_view(snap_root, "run1", td)

            # Part A — Run 1 G3: dacf6171 (smoke pr=0.7176, actual incumbent episode pr=0.8304) fails calibrated gate!
            g3 = next(r for r in view["rounds"] if r["generation"] == 3)
            g3a = next(c for c in (g3.get("candidates") or ()) if str(c.get("digest") or "").startswith("dacf6171"))
            smoke_g3a = g3a["smoke"]
            dacf_pr = float(smoke_g3a["probes"]["pass_rate"])
            inc_ep_pr = float(smoke_g3a["probe_gate"]["actual_incumbent_episode_pass_rate"])
            self.assertAlmostEqual(dacf_pr, 0.7176, places=3)
            self.assertGreater(inc_ep_pr, 0.82)

            screen_req = policy.effective_probe_target(incumbent_pass_rate=inc_ep_pr, mode="screen")
            self.assertGreater(screen_req, dacf_pr)
            cand_task_probes = {
                tid: tb["probes"]
                for tid, tb in (smoke_g3a.get("tasks") or {}).items()
                if isinstance(tb, dict) and isinstance(tb.get("probes"), dict)
            }
            verdict_g3a = evaluate_candidate_gates(
                cand_task_probes,
                None,
                policy,
                task_groups=task_groups,
                required_probe_override=screen_req,
                min_required_probe_rate=policy.min_probe_pass_rate,
            )
            self.assertFalse(verdict_g3a.probe_passed, verdict_g3a)

            # Part B — Run 1 G4 Stage 1: ccbe3efa (0.8531) ranked #1 & preserved at slot #1 in beam_width=2 Relay!
            g4 = next(r for r in view["rounds"] if r["generation"] == 4)
            s1 = g4["relay_stages"][0]
            stage_tasks = [tasks_by_id[tid] for tid in s1["tasks"]]
            prior_scores: dict[str, list[float]] = {}
            for rd in view["rounds"]:
                if int(rd["generation"]) < 4:
                    for ep in rd.get("episodes") or ():
                        if (
                            ep.get("role") == "incumbent"
                            and ep.get("status") == "finished"
                            and ep.get("score") is not None
                        ):
                            prior_scores.setdefault(str(ep["task"]), []).append(float(ep["score"]))
            baseline = {tid: sum(vs) / len(vs) for tid, vs in prior_scores.items()}
            relay_req = policy.effective_probe_target(incumbent_pass_rate=0.859, mode="relay")

            ranked = relay.rank_stage_candidates(
                s1["candidates"],
                s1["episodes"],
                stage_tasks,
                incumbent_baseline=baseline,
                incumbent_prior_scores=prior_scores,
                min_delta=suite.gates.min_delta,
                task_cap=suite.gates.task_cap,
                required_probe_pass_rate=relay_req,
                min_group_probe_rate=policy.min_group_probe_rate,
                max_diagnostic_violation_rate=policy.max_diagnostic_violation_rate,
            )
            self.assertTrue(str(ranked[0]["digest"]).startswith("ccbe3efa"), ranked)
            self.assertTrue(ranked[0]["feasible"])
            for other in ranked[1:]:
                self.assertFalse(other["feasible"], other)

            elites = relay.pick_stage_elites(
                ranked,
                beam_width=2,
                min_delta=suite.gates.min_delta,
                task_cap=suite.gates.task_cap,
                required_probe_pass_rate=relay_req,
                min_group_probe_rate=policy.min_group_probe_rate,
                max_diagnostic_violation_rate=policy.max_diagnostic_violation_rate,
            )
            self.assertGreaterEqual(len(elites), 1)
            self.assertTrue(str(elites[0]["digest"]).startswith("ccbe3efa"), elites)
            self.assertTrue(elites[0]["feasible"])
            self.assertTrue(elites[0].get("feasible_preserved"))

    def test_03_run3_g7_to_g9_clade_exhaustion_stepping_stone_none_and_zero_clone_micro_steps(self) -> None:
        snap_root = self._require_snapshots()
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            _n, _rid, view = self._load_view(snap_root, "run3", td)

            abs_m = pareto.extract_absolute_scores(view)
            cp = pareto.clade_progress(view, abs_by_digest=abs_m)
            target_prefixes = ("16633e5e", "4896dd84", "5023cb94", "3f1859d2")  # g7a, g8a, g8b, g9b
            matched: list[str] = []
            for pref in target_prefixes:
                dig = next((d for d in cp if d.startswith(pref)), None)
                self.assertIsNotNone(dig, f"Missing Run 3 candidate {pref} in clade_progress")
                assert dig is not None
                matched.append(dig)
                self.assertTrue(cp[dig]["stagnant"], f"{pref} must be stagnant=True: {cp[dig]}")
                self.assertTrue(cp[dig]["exhausted"], f"{pref} must be exhausted=True: {cp[dig]}")
            self.assertEqual(len(matched), 4)

            by_label: dict[str, dict[str, Any]] = {}
            digests_map: dict[str, str] = {}
            for rd in finished_rounds(view, include_gen0=False):
                gen = int(rd["generation"])
                r_inc = str(rd.get("incumbent") or "")
                for cand in rd.get("candidates") or ():
                    dig = str(cand.get("digest") or "")
                    cname = str(cand.get("name") or "")
                    if not dig or not cname:
                        continue
                    lbl = f"g{gen}{cname}"
                    by_label[lbl] = {**cand, "generation": gen, "parent": cand.get("parent") or r_inc}
                    digests_map[lbl] = dig
            inc_dig = str(view["incumbent"])
            pts = pareto.extract_points(
                by_label,
                digests_map,
                parent=inc_dig,
                incumbent_abs=abs_m.get(inc_dig),
                abs_by_digest=abs_m,
            )
            child_counts = {d: int(info.get("children") or 0) for d, info in cp.items()}
            self.assertIsNone(pareto.select_stepping_stone_parent(pts, child_counts, clade_stats=cp))

            # Zero CONFIRMED_MICRO_STEP verdicts on the zero-gain clones g8a, g8b, g9a, g9b!
            recs = experience.build_attribution_records(view)
            clone_recs = [r for r in recs if r.get("label") in ("g8a", "g8b", "g9a", "g9b")]
            self.assertEqual(len(clone_recs), 4)
            for rec in clone_recs:
                self.assertNotEqual(
                    rec.get("verdict"),
                    experience.VERDICT_CONFIRMED_MICRO_STEP,
                    f"Zero-gain clone {rec.get('label')} must not receive CONFIRMED_MICRO_STEP",
                )

    def test_04_run4_dual_scale_archive_preserves_gen9_and_g9a_rejected_by_complexity_and_runtime(self) -> None:
        snap_root = self._require_snapshots()
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            _n, _rid, view = self._load_view(snap_root, "run4", td)
            inc_dig = str(view["incumbent"])
            self.assertTrue(inc_dig.startswith("3341fa3a"))

            # 1) Dual-scale archive intelligence resolves template_direct and keeps Gen-9 incumbent!
            intel = evidence._collect_archive_task_cell_intel(view, {})
            self.assertEqual(intel["eval_scale"], EVAL_SCALE_TEMPLATE)
            self.assertIsNotNone(intel["inc_row"])
            assert intel["inc_row"] is not None
            self.assertEqual(intel["inc_row"]["digest"], inc_dig)
            arch_md = evidence.archive(view, records={}, intel=intel)
            self.assertIn("g9a", arch_md)

            # 2) Run 4 G9a real template on disk (1,087L predictor.py) rejected by unconditional complexity cap!
            tpl_candidates = list((snap_root / "run4" / "harnesses").rglob(f"{inc_dig}/template"))
            self.assertTrue(tpl_candidates, f"Expected Run 4 incumbent template dir for {inc_dig[:12]}")
            tpl_dir = tpl_candidates[0]
            loc = len((tpl_dir / "predictor.py").read_text(encoding="utf-8").splitlines())
            self.assertGreaterEqual(loc, 1000)
            blk_mono, _warn_mono = _template_monolith_check(tpl_dir)
            self.assertIsNotNone(blk_mono)
            self.assertIn("1087", str(blk_mono))

            # 3) Run 4 G9a runtime profile (53s local on ~65-70 origins -> ~252s hidden) rejected by runtime gate!
            suite4 = suite_spec("microcosm.control.world_model@2")
            benches4 = [Bench.open(t) for t in suite4.tasks("train")]
            g9 = next(r for r in finished_rounds(view) if r["generation"] == 9)
            g9a_smoke = next(c["smoke"] for c in (g9.get("candidates") or ()) if c.get("name") == "a")
            g9a_b2_ep = next(
                ep for ep in (g9.get("episodes") or ())
                if ep.get("harness") == inc_dig and ep.get("task") == "microcosm.b2.control@2"
            )
            hidden_s = float(g9a_b2_ep["seconds"])  # ~249.4s observed hidden runtime
            self.assertGreater(hidden_s, 200.0)
            fit_s = float(g9a_smoke.get("fit_seconds") or 3.75)
            # Local report reflecting G9a's true per-origin cost on microcosm.b2.control@2 (140 local -> 330 hidden)
            b2_bench = next(b for b in benches4 if b.task.id == "microcosm.b2.control@2")
            n_loc = int(b2_bench.stage(LOCAL_STAGE).size)
            n_hid = int(b2_bench.stage(SCORED_STAGE).size)
            local_equiv_s = fit_s + (hidden_s - fit_s) * (float(n_loc) / float(n_hid))
            proj = _project_hidden_runtime(
                {
                    b2_bench.task.id: {
                        "status": "ok",
                        "fit_seconds": fit_s,
                        "seconds": local_equiv_s,
                        "origins": n_loc,
                        "model_cache_hits": int(g9a_b2_ep.get("model_cache_hits") or 0),
                        "model_cache_misses": int(g9a_b2_ep.get("model_cache_misses") or 0),
                    }
                },
                [b2_bench],
                limits=Limits(total_seconds=180.0),
                mode_b=True,
            )
            self.assertTrue(proj["blockers"], proj)
            self.assertGreater(proj["worst_projected_hidden_seconds"], 240.0)


if __name__ == "__main__":
    unittest.main()
