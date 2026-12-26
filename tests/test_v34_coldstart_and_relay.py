"""V34 Cluster 3 tests: Cold-start draft epistemic schema, stepping-stone graduation,
cold-start auto_fast_track escape, wave-aligned repeats, Colab bootstrap_max_steps,
and probe-asymmetric Relay ranking.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.evaluation.gates import is_probe_record_feasible
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import SuiteGates
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    _auto_fast_track_status,
    _bootstrap_cold_start_stepping_stone_eligible,
    _extract_draft_score_provenance,
    _recent_template_attribution_voi,
    _select_cold_start_draft,
    _select_cold_start_drafts,
)
from ecogym.evolution.relay import (
    pick_stage_leader,
    rank_stage_candidates,
    select_finalists,
)
from ecogym.harness import AgentOptions, Harness
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from tests.ecogym.helpers import synthetic_bench, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_SCRIPT_PATH = REPO_ROOT / "scripts" / "build_colab_release.py"


def _load_release_module():
    spec = importlib.util.spec_from_file_location("_v34_build_colab_release", RELEASE_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _eval_with_score(stage, target_score: float, *, label: str = "ev") -> Evaluation:
    alpha = 1.0 - float(target_score)
    predicted = stage.observed + alpha * (stage.baseline - stage.observed)
    unscored = np.zeros(len(stage.cells), dtype=int)
    return Evaluation(Genome(f"{label}_{target_score:.6f}"), stage, predicted, unscored)


def _make_template_harness(root: Path, digest_id: str, code: str = "def predict(x): return 0.0\n") -> Harness:
    hdir = root / f"h_{digest_id}"
    (hdir / "template").mkdir(parents=True, exist_ok=True)
    (hdir / "template" / "predictor.py").write_text(code, encoding="utf-8")
    (hdir / "instructions.md").write_text("base\n", encoding="utf-8")
    (hdir / "harness.toml").write_text(f'name = "{digest_id}"\n', encoding="utf-8")
    return Harness(
        root=hdir,
        name=digest_id,
        parent="",
        author="test",
        summary=digest_id,
        agent=AgentOptions(model="m", reasoning_effort="low"),
        digest=digest_id,
    )


def _make_ep(
    ep_id: str,
    task_id: str,
    score: float,
    *,
    harness: str = "seed",
    role: str = "incumbent",
    candidate: str | None = None,
    rep: int = 0,
    fast_track: bool = False,
    scored_start: bool = False,
    probes: dict | None = None,
    diagnostics: dict | None = None,
) -> dict:
    rec: dict = {
        "episode": ep_id,
        "task": task_id,
        "harness": harness,
        "role": role,
        "candidate": candidate,
        "replicate": rep,
        "guidance": "g0",
        "status": "finished",
        "score": float(score),
        "fast_track": fast_track,
        "scored_start": scored_start,
        "predictions": f"{ep_id}.npz",
        "predictions_digest": f"pd_{ep_id}",
        "score_stage": "model_selection",
        "score_status": "ok",
        "score_limits_match": True,
        "submissions": 0 if scored_start else 1,
        "exit_code": 0,
    }
    if probes is not None:
        rec["probes"] = probes
    if diagnostics is not None:
        rec["diagnostics"] = diagnostics
    return rec


class TestV34ColdStartDraftEpistemicSchema(unittest.TestCase):
    """Fix 1: Strictly separate calibration_uq local smoke scores from hidden model_selection outer scores."""

    def test_bootstrap_draft_separates_local_smoke_and_outer_model_selection_with_collapse_gap(self) -> None:
        # Exact evo:94ce5d006d16 b1b replay: local smoke +0.1918 on b2 vs hidden model_selection -0.003857!
        raw_b1b = {
            "name": "b",
            "label": "b1b",
            "digest": "5abead011eed",
            "template_digest": "tpl_b1b",
            "det_score": 0.184934,
            "task_scores": {
                "t_b1": 0.1852,
                "t_b1_ood": 0.2441,
                "t_b2": -0.003857,
                "t_b2_ood": 0.3142,
            },
            "smoke": {
                "tasks": {
                    "t_b1": {"score": 0.2490},
                    "t_b1_ood": {"score": 0.0919},
                    "t_b2": {"score": 0.1918},
                    "t_b2_ood": {"score": 0.1813},
                }
            },
            "probe_pass_rate": 1.0,
            "probe_passed": True,
            "diag_passed": True,
            "hard_gates_passed": True,
        }

        picked = _select_cold_start_draft([raw_b1b], target_probe_bar=0.70, max_diagnostic_violation_rate=0.05)
        self.assertIsNotNone(picked)
        assert picked is not None

        expected_local = (0.2490 + 0.0919 + 0.1918 + 0.1813) / 4.0
        # NEVER mislabels det_score (0.184934) as local_score!
        self.assertAlmostEqual(picked["local_smoke_score"], expected_local, places=5)
        self.assertAlmostEqual(picked["local_score"], expected_local, places=5)
        self.assertNotAlmostEqual(picked["local_score"], 0.184934, places=3)
        self.assertAlmostEqual(picked["outer_score"], 0.184934, places=6)
        self.assertEqual(picked["outer_stage"], "model_selection")
        self.assertEqual(picked["score_source"], "calibration_uq_and_model_selection")
        self.assertAlmostEqual(picked["local_task_scores"]["t_b2"], 0.1918, places=4)
        self.assertAlmostEqual(picked["outer_task_scores"]["t_b2"], -0.003857, places=6)
        self.assertAlmostEqual(picked["local_to_outer_gap"], 0.184934 - expected_local, places=5)
        self.assertAlmostEqual(picked["local_to_outer_task_gaps"]["t_b2"], -0.003857 - 0.1918, places=5)

        # Persist to draft.json and verify disk record + note rendering + roundtrip idempotency
        tasks = [SimpleNamespace(id=tid, dataset="mc") for tid in ("t_b1", "t_b1_ood", "t_b2", "t_b2_ood")]
        suite = SimpleNamespace(
            id="s_epistemic", title="s_epistemic", train=[t.id for t in tasks], holdout=[], digest="sd_ep",
            gates=SuiteGates(min_delta=0.005, require_probes=True, min_probe_pass_rate=0.70),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            lp = troot / "ledger.sqlite3"
            cfg = EvolveConfig(suite="s_epistemic", generations=2, candidates=2, repeats=2, concurrency=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            seed_h = _make_template_harness(troot, "seed", "def predict(x): return 0.0\n")
            cand_h = _make_template_harness(troot, "5abead011eed", "def predict(x): return 0.2\n")
            run_id = "evo:epistemic_test"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })
            rec = evo._persist_cold_start_draft(
                run_id, 1, seed_h, {**picked, "harness": cand_h}, source="bootstrap", bootstrap_step=1
            )
            disk_rec = json.loads((Path(rec["draft_dir"]) / "draft.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(disk_rec["local_smoke_score"], expected_local, places=5)
            self.assertAlmostEqual(disk_rec["local_score"], expected_local, places=5)
            self.assertAlmostEqual(disk_rec["outer_score"], 0.184934, places=6)
            self.assertEqual(disk_rec["outer_stage"], "model_selection")
            self.assertAlmostEqual(disk_rec["local_to_outer_task_gaps"]["t_b2"], -0.195657, places=5)
            self.assertEqual(disk_rec["task_diagnostics"]["t_b2"]["outer_stage"], "model_selection")
            self.assertAlmostEqual(disk_rec["task_diagnostics"]["t_b2"]["local_smoke_score"], 0.1918, places=4)
            self.assertAlmostEqual(disk_rec["task_diagnostics"]["t_b2"]["outer_score"], -0.003857, places=6)

            note = evo._render_cold_start_draft_note([disk_rec])
            self.assertIn("local(calibration_uq)", note)
            self.assertIn("outer(model_selection)", note)
            self.assertIn("ALERT_COLLAPSE", note)
            self.assertIn("t_b2", note)

            # Round-trip idempotency through _collect_cold_start_drafts -> _select_cold_start_drafts
            collected = evo._collect_cold_start_drafts(evo.view(run_id), seed_h, run_id=run_id)
            re_picked = _select_cold_start_drafts(collected, max_drafts=1)
            self.assertEqual(len(re_picked), 1)
            self.assertAlmostEqual(re_picked[0]["local_smoke_score"], expected_local, places=5)
            self.assertAlmostEqual(re_picked[0]["outer_score"], 0.184934, places=6)
            self.assertEqual(re_picked[0]["outer_stage"], "model_selection")
            self.assertAlmostEqual(re_picked[0]["local_to_outer_task_gaps"]["t_b2"], -0.195657, places=5)

    def test_outer_only_draft_without_smoke_leaves_local_score_none(self) -> None:
        # Outer model_selection record with NO smoke must NEVER populate local_score!
        raw_outer_only = {
            "name": "a",
            "digest": "dig_outer_only",
            "det_score": 0.21,
            "task_scores": {"t0": 0.20, "t1": 0.22},
            "probe_pass_rate": 1.0,
            "probe_passed": True,
            "diag_passed": True,
        }
        picked = _select_cold_start_draft([raw_outer_only], target_probe_bar=0.70)
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertIsNone(picked["local_score"])
        self.assertIsNone(picked["local_smoke_score"])
        self.assertEqual(picked["local_task_scores"], {})
        self.assertAlmostEqual(picked["outer_score"], 0.21, places=6)
        self.assertEqual(picked["outer_stage"], "model_selection")
        self.assertEqual(picked["score_source"], "model_selection")
        self.assertIsNone(picked["local_to_outer_gap"])
        self.assertEqual(picked["local_to_outer_task_gaps"], {})

        # Relay stage candidate extraction ALSO keeps local_score=None when smoke absent
        relay_cands = Evolution._relay_stage_draft_candidates([
            {
                "stage": 1,
                "tasks": ["t0", "t1"],
                "candidates": [{"name": "r1a", "digest": "dig_r1a"}],
                "ranking": [
                    {
                        "name": "r1a",
                        "digest": "dig_r1a",
                        "feasible": True,
                        "probe_pass_rate": 0.95,
                        "task_deltas": [
                            {"task": "t0", "candidate": 0.18, "incumbent": 0.20, "delta": -0.02},
                            {"task": "t1", "candidate": 0.22, "incumbent": 0.20, "delta": 0.02},
                        ],
                    }
                ],
            }
        ])
        picked_relay = _select_cold_start_draft(relay_cands, target_probe_bar=0.70)
        assert picked_relay is not None
        self.assertIsNone(picked_relay["local_score"])
        self.assertIsNone(picked_relay["local_smoke_score"])
        self.assertAlmostEqual(picked_relay["outer_score"], 0.20, places=6)
        self.assertEqual(picked_relay["outer_stage"], "model_selection")

    def test_pure_local_draft_preserves_backward_compatible_local_score(self) -> None:
        prov = _extract_draft_score_provenance({
            "name": "d_local",
            "digest": "dig_local",
            "local_score": 0.24,
            "task_diagnostics": {"t0": {"score": 0.26}, "t1": {"score": 0.22}},
        })
        self.assertAlmostEqual(prov["local_smoke_score"], 0.24, places=6)
        self.assertEqual(prov["local_task_scores"], {"t0": 0.26, "t1": 0.22})
        self.assertIsNone(prov["outer_score"])
        self.assertIsNone(prov["outer_stage"])
        self.assertEqual(prov["score_source"], "calibration_uq")


class TestV34ColdStartSteppingStoneFastTrackAndWaves(unittest.TestCase):
    """Fix 2: Stepping-stone graduation, cold-start auto_fast_track escape, wave alignment & Colab defaults."""

    def test_stepping_stone_graduation_helper_positive_and_all_negative_guards(self) -> None:
        healthy = {
            "det_score": 0.185,
            "hard_gates_passed": True,
            "probe_passed": True,
            "probe_pass_rate": 1.0,
            "diag_passed": True,
            "diagnostic_violations": {},
            "diagnostic_errors": {},
            "task_scores": {"t0": 0.16, "t1": 0.20, "t2": 0.17, "t3": 0.21},
            "group_scores": {"g0": 0.18, "g1": 0.19},
        }
        grp_inc = {"g0": 0.20, "g1": 0.22}
        # Positive: naive seed (0.0), det_score 0.185 >= 0.85 * 0.2087 (0.1774) and >= 0.10, all tasks > 0, full probes
        self.assertTrue(
            _bootstrap_cold_start_stepping_stone_eligible(
                healthy, inc_tpl_score=0.0, inc_agent_score=0.2087, group_inc_agent=grp_inc
            )
        )
        # Positive: suite with no probes (probe_pass_rate=None, probe_passed=True)
        self.assertTrue(
            _bootstrap_cold_start_stepping_stone_eligible(
                {**healthy, "probe_pass_rate": None}, inc_tpl_score=0.0, inc_agent_score=0.2087, group_inc_agent=grp_inc
            )
        )

        # Negative 1: evo:94ce5d006d16 b1b negative task (t2 = -0.003857 <= 0) -> NEVER graduates!
        self.assertFalse(
            _bootstrap_cold_start_stepping_stone_eligible(
                {**healthy, "task_scores": {"t0": 0.185, "t1": 0.244, "t2": -0.003857, "t3": 0.314}},
                inc_tpl_score=0.0, inc_agent_score=0.2087, group_inc_agent=grp_inc,
            )
        )
        # Negative 2: zero task score (<= 0.0) -> NEVER graduates!
        self.assertFalse(
            _bootstrap_cold_start_stepping_stone_eligible(
                {**healthy, "task_scores": {"t0": 0.20, "t1": 0.20, "t2": 0.0, "t3": 0.34}},
                inc_tpl_score=0.0, inc_agent_score=0.2087, group_inc_agent=grp_inc,
            )
        )
        # Negative 3: imperfect probes (0.90 < 1.0) or probe_passed=False -> NEVER graduates!
        self.assertFalse(
            _bootstrap_cold_start_stepping_stone_eligible(
                {**healthy, "probe_pass_rate": 0.90}, inc_tpl_score=0.0, inc_agent_score=0.2087, group_inc_agent=grp_inc
            )
        )
        self.assertFalse(
            _bootstrap_cold_start_stepping_stone_eligible(
                {**healthy, "probe_passed": False}, inc_tpl_score=0.0, inc_agent_score=0.2087, group_inc_agent=grp_inc
            )
        )
        # Negative 4: diagnostic violation / diag_passed=False -> NEVER graduates!
        self.assertFalse(
            _bootstrap_cold_start_stepping_stone_eligible(
                {**healthy, "diag_passed": False}, inc_tpl_score=0.0, inc_agent_score=0.2087, group_inc_agent=grp_inc
            )
        )
        self.assertFalse(
            _bootstrap_cold_start_stepping_stone_eligible(
                {**healthy, "diagnostic_violations": {"t0": 0.08}},
                inc_tpl_score=0.0, inc_agent_score=0.2087, group_inc_agent=grp_inc,
            )
        )
        # Negative 5: below 0.85 * inc_agent_score -> NEVER graduates!
        self.assertFalse(
            _bootstrap_cold_start_stepping_stone_eligible(
                {**healthy, "det_score": 0.17}, inc_tpl_score=0.0, inc_agent_score=0.2087, group_inc_agent=grp_inc
            )
        )
        # Negative 6: below 0.10 absolute lift over naive seed -> NEVER graduates!
        self.assertFalse(
            _bootstrap_cold_start_stepping_stone_eligible(
                {**healthy, "det_score": 0.085},
                inc_tpl_score=0.0,
                inc_agent_score=0.09,
                group_inc_agent={"g0": 0.09, "g1": 0.09},
            )
        )
        # Negative 7: non-naive incumbent (inc_tpl_score > 0.05) -> NEVER graduates via naive stepping-stone!
        self.assertFalse(
            _bootstrap_cold_start_stepping_stone_eligible(
                healthy, inc_tpl_score=0.12, inc_agent_score=0.2087, group_inc_agent=grp_inc
            )
        )
        # Negative 8: severe domain-group deficit (> 0.12) -> NEVER graduates!
        self.assertFalse(
            _bootstrap_cold_start_stepping_stone_eligible(
                {**healthy, "group_scores": {"g0": 0.05, "g1": 0.32}},
                inc_tpl_score=0.0, inc_agent_score=0.2087, group_inc_agent=grp_inc,
            )
        )

    def test_run_bootstrap_single_step_stepping_stone_graduates_clean_and_blocks_negative_task(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [
            SimpleNamespace(id="g1:t0", dataset="g1", probes=("p1",), diagnostics=("d1",)),
            SimpleNamespace(id="g1:t1", dataset="g1", probes=("p1",), diagnostics=("d1",)),
            SimpleNamespace(id="g2:t0", dataset="g2", probes=("p1",), diagnostics=("d1",)),
            SimpleNamespace(id="g2:t1", dataset="g2", probes=("p1",), diagnostics=("d1",)),
        ]
        suite = SimpleNamespace(
            id="s_boot_ss", title="s_boot_ss", train=[t.id for t in tasks], holdout=[], digest="sd_bss",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03, require_probes=True, min_probe_pass_rate=0.70),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )

        def _run_case(task_score_map: dict[str, float], probe_rate: float) -> tuple[dict | None, dict]:
            with tempfile.TemporaryDirectory() as tmp:
                troot = Path(tmp)
                lp = troot / "ledger.sqlite3"
                cfg = EvolveConfig(
                    suite="s_boot_ss", generations=3, candidates=2, repeats=2,
                    auto_fast_track=True, bootstrap_max_steps=1,
                )
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(cfg, lp)
                evo.benches = {t.id: bench for t in tasks}
                seed_h = _make_template_harness(troot, "seed_d")
                cand_h = _make_template_harness(troot, "cand_s1", "def predict(x): return 0.2\n")
                all_h = {"seed_d": seed_h, "cand_s1": cand_h}
                run_id = "evo:boot_ss"
                with Ledger(lp) as ledger:
                    ledger.append(run_id, "evolve_started", {
                        "config": cfg.to_dict(),
                        "suite": {"id": suite.id, "train": suite.train, "digest": suite.digest},
                        "seed": {"digest": "seed_d", "behavior": "b_seed_d", "name": "seed"},
                    })
                    ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed_d"})
                    ledger.append(run_id, "round_planned", {"id": "p0", "generation": 0, "measurement": "m0"})
                    ledger.append(run_id, "episodes_finished", {
                        "generation": 0,
                        "episodes": [_make_ep(f"ep:0:{t.id}", t.id, 0.21, harness="seed_d") for t in tasks],
                    })
                    ledger.append(run_id, "round_finished", {
                        "generation": 0, "incumbent": "seed_d", "adopted": None, "outcome": "baseline",
                    })
                    ledger.append(run_id, "template_attribution_checked", {
                        "generation": 0, "round_plan": "p0",
                        "arms": {
                            "incumbent": {
                                "harness": "seed_d",
                                "tasks": {
                                    t.id: {
                                        "episode_count": 3, "episode_mean": 0.21,
                                        "template": {"status": "ok", "score": 0.0},
                                    }
                                    for t in tasks
                                },
                            }
                        },
                    })

                def _fake_session(*_a, **_kw):
                    return {
                        "session": {"status": "finished", "seconds": 5.0, "tokens": 50, "metered_tokens": 50},
                        "candidates": [{
                            "name": "a", "status": "proposed", "ok": True,
                            "digest": "cand_s1", "harness": cand_h,
                            "agent": asdict(cand_h.agent),
                            "changes": [{"path": "template/predictor.py", "patch": "+x\n", "added": 1, "removed": 0}],
                            "smoke": {"tasks": {t.id: {"score": 0.20} for t in tasks}},
                            "summary": "step1", "proposal": "step1", "problems": [], "warnings": [],
                        }],
                    }

                def _fake_ft(_rid, _gen, jobs, _snap, _pid, **_kw):
                    out = []
                    for h_obj, role, cname in jobs:
                        for t in tasks:
                            eid = f"fast:b1:{role}:{t.id}"
                            sc = 0.0 if role == "incumbent" else task_score_map[t.id]
                            evo._evaluations[eid] = _eval_with_score(stage, sc, label=eid)
                            out.append(_make_ep(
                                eid, t.id, sc, harness=h_obj.digest, role=role, candidate=cname,
                                fast_track=True, scored_start=True,
                                probes={
                                    "probe_pass_rate": probe_rate,
                                    "probe_passed": probe_rate >= 0.70,
                                    "probe_status": "passed" if probe_rate >= 0.70 else "failed",
                                    "active_control_pass_rate": probe_rate,
                                    "active_control_total": 4,
                                },
                                diagnostics={
                                    "count": 1,
                                    "passed": True,
                                    "violation_rate": 0.0,
                                    "diagnostic_status": "ok",
                                },
                            ))
                    return out

                with (
                    patch("ecogym.evolution.loop.resolve", side_effect=all_h.get),
                    patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"b_{h.digest}"),
                    patch("ecogym.episodes.expert.guidance", return_value=[]),
                    patch.object(evo, "_measurement", return_value="m0"),
                    patch.object(evo, "_base_measurement", return_value=None),
                    patch.object(evo, "_orchestration_digest", return_value="o0"),
                    patch.object(evo, "_run_evolver_session", side_effect=_fake_session),
                    patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                ):
                    v0 = evo.view(run_id)
                    grad = evo._run_bootstrap(run_id, v0, evo.state(v0))
                return grad, evo.view(run_id)

        # Clean full-probe all-positive candidate (mean 0.19 >= 0.85 * 0.21 = 0.1785) graduates!
        grad_ok, view_ok = _run_case({"g1:t0": 0.18, "g1:t1": 0.20, "g2:t0": 0.18, "g2:t1": 0.20}, probe_rate=1.0)
        self.assertIsNotNone(grad_ok)
        assert grad_ok is not None
        self.assertEqual(grad_ok["digest"], "cand_s1")
        self.assertNotIn("cold_start_stepping_stone", grad_ok)
        self.assertTrue(view_ok["bootstrap_graduated"])
        self.assertEqual(view_ok["bootstrap_exit_reason"], "cold_start_stepping_stone")

        # Imperfect probes (0.90 < 1.0) with sub-agent det_score (0.19 < 0.21) MUST NOT stepping-stone graduate!
        grad_p90, view_p90 = _run_case({"g1:t0": 0.18, "g1:t1": 0.20, "g2:t0": 0.18, "g2:t1": 0.20}, probe_rate=0.90)
        self.assertIsNone(grad_p90)
        self.assertFalse(view_p90["bootstrap_graduated"])
        self.assertEqual(view_p90["bootstrap_exit_reason"], "single_step_stepping_stone")

        # Broken b2 (-0.004) with mean 0.185 and full probes 1.0 MUST NOT graduate (quarantined instead)!
        grad_neg, view_neg = _run_case({"g1:t0": 0.19, "g1:t1": 0.24, "g2:t0": -0.004, "g2:t1": 0.314}, probe_rate=1.0)
        self.assertIsNone(grad_neg)
        self.assertFalse(view_neg["bootstrap_graduated"])
        self.assertEqual(view_neg["bootstrap_exit_reason"], "single_step_stepping_stone")
        draft_notes = [n for n in view_neg.get("notes") or () if n.get("kind") == "cold_start_draft"]
        self.assertEqual(len(draft_notes), 1)
        drec = draft_notes[0]["cold_start_draft"]
        self.assertAlmostEqual(drec["local_smoke_score"], 0.20, places=4)
        self.assertAlmostEqual(drec["outer_task_scores"]["g2:t0"], -0.004, places=4)
        self.assertAlmostEqual(drec["local_to_outer_task_gaps"]["g2:t0"], -0.204, places=4)

    def test_auto_fast_track_breaks_naive_seed_catch22_via_candidate_arm_saturation(self) -> None:
        def _build_naive_seed_view(
            *,
            cand_tpls: list[float],
            cand_overs: list[float],
            cand_kept: int = 6,
            cand_total: int = 8,
            inc_agent: float = 0.21,
            extra_cand_arm: dict | None = None,
        ) -> dict:
            tids = [f"d{i // 2}:t{i}" for i in range(len(cand_tpls))]
            inc_tasks = {
                tid: {
                    "template": {"status": "ok", "score": 0.0},
                    "episode_mean": inc_agent,
                    "episode_over_template": inc_agent,
                    "episode_count": 3,
                    "scored_start_count": 0,
                }
                for tid in tids
            }
            cand_tasks = {
                tid: {
                    "template": {"status": "ok", "score": tpl},
                    "episode_mean": tpl + ov,
                    "episode_over_template": ov,
                    "episode_count": 2,
                    "scored_start_count": 2 if idx * 2 < cand_kept else 0,
                }
                for idx, (tid, tpl, ov) in enumerate(zip(tids, cand_tpls, cand_overs, strict=True))
            }
            eps = [
                _make_ep(
                    f"ep:inc:{i}", tids[i % len(tids)], inc_agent,
                    harness="seed", role="incumbent", scored_start=False,
                )
                for i in range(12)
            ] + [
                _make_ep(
                    f"ep:cand:{i}", tids[i % len(tids)], cand_tpls[i % len(tids)] + cand_overs[i % len(tids)],
                    harness="cand_a", role="candidate", candidate="a", scored_start=(i < cand_kept),
                )
                for i in range(cand_total)
            ]
            arms = {
                "incumbent": {"harness": "seed", "tasks": inc_tasks},
                "a": {"harness": "cand_a", "tasks": cand_tasks},
            }
            cands = [{"name": "a", "digest": "cand_a", "template_only": True}]
            if extra_cand_arm is not None:
                arms["b"] = extra_cand_arm["arm"]
                cands.append(extra_cand_arm["cand"])
                eps.extend(extra_cand_arm["eps"])
            return {
                "incumbent": "seed",
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent_after": "seed",
                        "plan": {"candidates": cands},
                        "candidates": cands,
                        "episodes": eps,
                        "template_attribution": {"arms": arms},
                    }
                ],
            }

        # 1) Positive: naive seed (tpl=0.0, agent=0.21) + strong all-positive candidate arm (mean_tpl=0.20 >= 0.85*0.21)
        #    with near-zero candidate_over_template -> BREAKS CATCH-22 and activates auto_fast_track!
        v_escape = _build_naive_seed_view(
            cand_tpls=[0.18, 0.20, 0.19, 0.23],
            cand_overs=[0.001, -0.001, 0.000, 0.001],
            cand_kept=6,
            cand_total=8,
        )
        ok, why = _auto_fast_track_status(v_escape, min_delta=0.005, task_cap=0.03)
        self.assertTrue(ok, f"Expected cold-start candidate-arm fast-track unlock, got: {why!r}")

        # 2) Negative: candidate arm has negative task collapse (min_tpl=-0.02) -> MUST NOT trigger!
        v_neg_tpl = _build_naive_seed_view(
            cand_tpls=[0.24, 0.28, -0.02, 0.32],
            cand_overs=[0.000, 0.000, 0.001, 0.000],
        )
        self.assertFalse(_auto_fast_track_status(v_neg_tpl, min_delta=0.005, task_cap=0.03)[0])

        # 3) Negative: candidate arm has real agent upside (+0.012) -> MUST NOT trigger!
        v_upside = _build_naive_seed_view(
            cand_tpls=[0.18, 0.20, 0.19, 0.23],
            cand_overs=[0.012, 0.010, 0.008, 0.014],
        )
        self.assertFalse(_auto_fast_track_status(v_upside, min_delta=0.005, task_cap=0.03)[0])

        # 4) Negative: candidate template too weak (< 0.85 * inc_agent_score) -> MUST NOT trigger!
        v_weak_tpl = _build_naive_seed_view(
            cand_tpls=[0.12, 0.12, 0.12, 0.12],
            cand_overs=[0.0, 0.0, 0.0, 0.0],
            inc_agent=0.21,
        )
        self.assertFalse(_auto_fast_track_status(v_weak_tpl, min_delta=0.005, task_cap=0.03)[0])

        # 5) Negative: catastrophic negative episode on 1 task masking +0.012 upside on 3 tasks -> MUST NOT trigger!
        v_cat_neg = _build_naive_seed_view(
            cand_tpls=[0.19, 0.20, 0.20, 0.21],
            cand_overs=[-0.20, 0.012, 0.010, 0.014],
        )
        self.assertFalse(_auto_fast_track_status(v_cat_neg, min_delta=0.005, task_cap=0.03)[0])

        # 6) Multi-candidate: saturated arm `a` is not shadowed by higher-tpl unsaturated arm `b`!
        tids4 = [f"d{i // 2}:t{i}" for i in range(4)]
        unsat_b = {
            "cand": {"name": "b", "digest": "cand_b", "template_only": True},
            "arm": {
                "harness": "cand_b",
                "tasks": {
                    tid: {
                        "template": {"status": "ok", "score": 0.22},
                        "episode_mean": 0.24,
                        "episode_over_template": 0.02,
                        "episode_count": 2,
                        "scored_start_count": 0,
                    }
                    for tid in tids4
                },
            },
            "eps": [
                _make_ep(f"ep:cb:{i}", tids4[i % 4], 0.24, harness="cand_b", role="candidate", candidate="b")
                for i in range(8)
            ],
        }
        v_multi = _build_naive_seed_view(
            cand_tpls=[0.19, 0.20, 0.19, 0.22],
            cand_overs=[0.000, -0.001, 0.001, 0.000],
            extra_cand_arm=unsat_b,
        )
        voi_m = _recent_template_attribution_voi(v_multi)
        assert voi_m is not None
        self.assertEqual(voi_m["candidate_saturation"]["label"], "a")
        self.assertTrue(_auto_fast_track_status(v_multi, min_delta=0.005, task_cap=0.03)[0])

    def test_wave_aligned_gen0_repeats_and_incumbent_min_pool_reps(self) -> None:
        def _evo(n_tasks: int, *, concurrency: int, repeats: int = 2, gen0_auto: bool = True) -> Evolution:
            tasks = [SimpleNamespace(id=f"t{i}", dataset=f"g{i % 2}") for i in range(n_tasks)]
            suite = SimpleNamespace(
                id=f"s{n_tasks}", title=f"s{n_tasks}", train=[t.id for t in tasks], holdout=[], digest="sd",
                gates=SuiteGates(), tasks=lambda _, _t=tasks: _t,
            )
            with tempfile.TemporaryDirectory() as tmp:
                cfg = EvolveConfig(
                    suite=suite.id, repeats=repeats, concurrency=concurrency, gen0_auto_repeats=gen0_auto
                )
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    return Evolution(cfg, Path(tmp) / "ledger.sqlite3")

        # 4 tasks x concurrency=12 -> 3 repeats = 12 eps = 1 FULL WAVE (0 idle slots!) instead of 16 eps (2 waves)!
        e4_12 = _evo(4, concurrency=12, repeats=2)
        self.assertEqual(e4_12._gen0_repeats(), 3)
        self.assertEqual(e4_12._effective_incumbent_min_pool_reps(), 3)

        # 8 tasks x concurrency=24 -> 3 repeats = 24 eps = 1 FULL WAVE!
        e8_24 = _evo(8, concurrency=24, repeats=2)
        self.assertEqual(e8_24._gen0_repeats(), 3)
        self.assertEqual(e8_24._effective_incumbent_min_pool_reps(), 3)

        # 6 tasks x concurrency=18 -> 3 repeats = 18 eps = 1 FULL WAVE!
        self.assertEqual(_evo(6, concurrency=18, repeats=2)._gen0_repeats(), 3)

        # Exact 1-wave R=4 & 2-full-wave R=4 (0 idle slots) preserved
        self.assertEqual(_evo(4, concurrency=16, repeats=2)._gen0_repeats(), 4)
        self.assertEqual(_evo(8, concurrency=32, repeats=2)._gen0_repeats(), 4)
        self.assertEqual(_evo(4, concurrency=8, repeats=2)._gen0_repeats(), 4)
        self.assertEqual(_evo(8, concurrency=16, repeats=2)._gen0_repeats(), 4)

        # Partial-wave avoided while preserving minimum statistical power >= 2 repeats/task
        self.assertEqual(_evo(4, concurrency=10, repeats=2)._gen0_repeats(), 2)
        self.assertEqual(_evo(8, concurrency=12, repeats=2)._gen0_repeats(), 2)

        # Explicit user repeats > wave size and gen0_auto_repeats=False strictly respected
        self.assertEqual(_evo(4, concurrency=12, repeats=5)._gen0_repeats(), 5)
        self.assertEqual(_evo(4, concurrency=12, repeats=2, gen0_auto=False)._gen0_repeats(), 2)

    def test_colab_release_script_enforces_and_upgrades_bootstrap_max_steps_to_3_and_core_purity(self) -> None:
        rel = _load_release_module()
        self.assertEqual(rel.DEFAULT_COLAB_BOOTSTRAP_MAX_STEPS, 3)
        self.assertEqual(rel.MIN_COLAB_BOOTSTRAP_MAX_STEPS, 2)
        # Core purity across loop.py & relay.py must remain 0 violations!
        self.assertEqual(rel.validate_core_purity(REPO_ROOT), [])

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            (troot / "colab").mkdir(parents=True)
            for tpl_rel in (rel.MODE_A_TEMPLATE, rel.MODE_B_TEMPLATE):
                shutil.copy2(REPO_ROOT / tpl_rel, troot / tpl_rel)
            for top_file in rel.TARBALL_TOP_FILES:
                shutil.copy2(REPO_ROOT / top_file, troot / top_file)
            for rel_dir in rel.CORE_PURITY_DOMAIN_DIRS:
                d = troot / rel_dir
                d.mkdir(parents=True, exist_ok=True)
                (d / "__init__.py").write_text('"""Clean core."""\nX = 1\n', encoding="utf-8")
            for extra_rel in rel.CORE_PURITY_EXTRA_FILES:
                dst = troot / extra_rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO_ROOT / extra_rel, dst)

            # build_release upgrades legacy bootstrap_max_steps=1 -> 3 across templates & all 6 variants
            info = rel.build_release(troot, release_tag="v31", git_sha="v34test")
            self.assertEqual(rel.check_release(troot, release_tag="v31", require_dist=True), [])
            for tpl_rel in (rel.MODE_A_TEMPLATE, rel.MODE_B_TEMPLATE):
                nb = json.loads((troot / tpl_rel).read_text(encoding="utf-8"))
                base_cfg, domain_cfgs = rel._extract_cell4_static_configs("".join(nb["cells"][4]["source"]))
                self.assertEqual(base_cfg["bootstrap_max_steps"], 3)
                self.assertTrue(all(c["bootstrap_max_steps"] == 3 for c in domain_cfgs.values()))

            # Re-running build_release is byte-for-byte idempotent
            snap_a = (troot / rel.MODE_A_TEMPLATE).read_text(encoding="utf-8")
            info2 = rel.build_release(troot, release_tag="v31", git_sha="v34test")
            self.assertEqual(info["src_sha256"], info2["src_sha256"])
            self.assertEqual((troot / rel.MODE_A_TEMPLATE).read_text(encoding="utf-8"), snap_a)

            # Contract validator rejects bootstrap_max_steps == 1 and accepts 2
            nb_a = json.loads((troot / rel.MODE_A_TEMPLATE).read_text(encoding="utf-8"))
            nb_bad1 = copy.deepcopy(nb_a)
            nb_bad1["cells"][4]["source"] = (
                "".join(nb_bad1["cells"][4]["source"]).replace('"bootstrap_max_steps": 3', '"bootstrap_max_steps": 1')
            ).splitlines(keepends=True)
            p_bad1 = troot / "bad_boot1.ipynb"
            p_bad1.write_text(json.dumps(nb_bad1), encoding="utf-8")
            errs_bad1 = rel.validate_v31_colab_contracts(p_bad1, is_mode_b=False)
            self.assertTrue(any("bootstrap_max_steps" in e for e in errs_bad1), errs_bad1)

            nb_ok2 = copy.deepcopy(nb_a)
            nb_ok2["cells"][4]["source"] = (
                "".join(nb_ok2["cells"][4]["source"]).replace('"bootstrap_max_steps": 3', '"bootstrap_max_steps": 2')
            ).splitlines(keepends=True)
            p_ok2 = troot / "ok_boot2.ipynb"
            p_ok2.write_text(json.dumps(nb_ok2), encoding="utf-8")
            self.assertEqual(rel.validate_v31_colab_contracts(p_ok2, is_mode_b=False), [])


class TestV34ProbeAsymmetricRelayRanking(unittest.TestCase):
    """Fix 3 (upgraded in V35 Spec C): Symmetric calibrated lexicographic feasibility in Relay ranking."""

    def test_incumbent_episode_probe_feasible_helper(self) -> None:
        self.assertTrue(is_probe_record_feasible(None, required_probe_pass_rate=0.70))
        self.assertTrue(
            is_probe_record_feasible(
                {"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed"},
                required_probe_pass_rate=0.70,
            )
        )
        # Calibrated mode: 0.80 >= 0.70 is FEASIBLE even though summarize_probes() sets probe_passed=False!
        self.assertTrue(
            is_probe_record_feasible(
                {"probe_pass_rate": 0.80, "probe_passed": False, "probe_status": "failed"},
                required_probe_pass_rate=0.70,
            )
        )
        # Strict mode (None or 1.0): 0.80 < 1.0 is INFEASIBLE
        self.assertFalse(
            is_probe_record_feasible(
                {"probe_pass_rate": 0.80, "probe_passed": False, "probe_status": "failed"},
                required_probe_pass_rate=None,
            )
        )
        self.assertFalse(
            is_probe_record_feasible(
                {"probe_pass_rate": 0.60, "probe_passed": True, "probe_status": "passed"},
                required_probe_pass_rate=0.70,
            )
        )
        self.assertFalse(
            is_probe_record_feasible(
                {
                    "probe_pass_rate": 0.80,
                    "probe_passed": True,
                    "active_control_total": 2,
                    "active_control_pass_rate": 0.0,
                },
                required_probe_pass_rate=0.70,
            )
        )

    def test_gh1_replay_excludes_probe_failing_seed_draws_for_compliant_candidate(self) -> None:
        # Calibrated 0.70 protocol bar: incumbent mean probe rate across the 4 tasks is 0.925 >= 0.70,
        # so BOTH incumbent and candidate are protocol-feasible and compared on RAW undiscounted scores
        # (restoring Relay<->Outer alignment and eliminating asymmetric episode cherry-picking).
        tasks = [synthetic_task(id=tid, dataset="g0") for tid in ("t_dg", "t_ig", "t_dig", "t_iu")]
        cands = [{"name": "r1b", "label": "g1r1b", "digest": "d_r1b", "behavior": "b_r1b"}]

        p_ok = {"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed"}
        p_80 = {"probe_pass_rate": 0.80, "probe_passed": False, "probe_status": "failed"}
        p_60 = {"probe_pass_rate": 0.60, "probe_passed": False, "probe_status": "failed"}
        d_ok = {"violation_rate": 0.0, "diagnostic_status": "ok"}

        inc_eps = [
            _make_ep("inc:dg:0", "t_dg", 0.1684, role="incumbent", rep=0, probes=p_ok, diagnostics=d_ok),
            _make_ep("inc:dg:1", "t_dg", 0.2281, role="incumbent", rep=1, probes=p_80, diagnostics=d_ok),
            _make_ep("inc:ig:0", "t_ig", 0.0589, role="incumbent", rep=0, probes=p_ok, diagnostics=d_ok),
            _make_ep("inc:ig:1", "t_ig", 0.1542, role="incumbent", rep=1, probes=p_ok, diagnostics=d_ok),
            _make_ep("inc:dig:0", "t_dig", 0.2311, role="incumbent", rep=0, probes=p_60, diagnostics=d_ok),
            _make_ep("inc:dig:1", "t_dig", 0.2403, role="incumbent", rep=1, probes=p_ok, diagnostics=d_ok),
            _make_ep("inc:iu:0", "t_iu", 0.0827, role="incumbent", rep=0, probes=p_ok, diagnostics=d_ok),
            _make_ep("inc:iu:1", "t_iu", 0.2066, role="incumbent", rep=1, probes=p_ok, diagnostics=d_ok),
        ]
        cand_eps = [
            _make_ep(
                "c:dg", "t_dg", 0.1731, harness="d_r1b", role="candidate",
                candidate="r1b", probes=p_ok, diagnostics=d_ok,
            ),
            _make_ep(
                "c:ig", "t_ig", 0.1213, harness="d_r1b", role="candidate",
                candidate="r1b", probes=p_ok, diagnostics=d_ok,
            ),
            _make_ep(
                "c:dig", "t_dig", 0.2410, harness="d_r1b", role="candidate",
                candidate="r1b", probes=p_ok, diagnostics=d_ok,
            ),
            _make_ep(
                "c:iu", "t_iu", 0.1550, harness="d_r1b", role="candidate",
                candidate="r1b", probes=p_ok, diagnostics=d_ok,
            ),
        ]

        # (A) Contemporary entries path: raw undiscounted incumbent baseline preserved symmetrically
        ranked_contemp = rank_stage_candidates(
            cands, [*inc_eps, *cand_eps], tasks,
            required_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05, incumbent_is_naive_template=True,
        )
        row = ranked_contemp[0]
        self.assertTrue(row["feasible"])
        self.assertTrue(row["incumbent_probe_feasible"])
        td_by_task = {td["task"]: td for td in row["task_deltas"]}
        self.assertAlmostEqual(td_by_task["t_dg"]["incumbent"], 0.19825, places=4)
        self.assertNotIn("incumbent_probe_excluded_episodes", td_by_task["t_dg"])
        self.assertNotIn("incumbent_probe_discounted", td_by_task["t_dg"])

        # (B) Prior-entries path matches contemporary raw baseline identically!
        prior_by_task: dict[str, list[dict]] = {}
        for ep in inc_eps:
            prior_by_task.setdefault(ep["task"], []).append(ep)
        baseline = {tid: sum(e["score"] for e in eps) / len(eps) for tid, eps in prior_by_task.items()}
        ranked_prior = rank_stage_candidates(
            cands, cand_eps, tasks,
            incumbent_baseline=baseline,
            incumbent_prior_entries=prior_by_task,
            required_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05, incumbent_is_naive_template=True,
        )
        td_prior = {td["task"]: td for td in ranked_prior[0]["task_deltas"]}
        self.assertAlmostEqual(td_prior["t_dg"]["incumbent"], 0.19825, places=4)
        self.assertAlmostEqual(ranked_prior[0]["mean_delta"], row["mean_delta"], places=6)

    def test_all_infeasible_incumbent_task_discounts_positive_and_blocks_bad_cands(self) -> None:
        # Symmetric lexicographic (feasibility-first) dominance WITHOUT multiplicative score discounting:
        # Incumbent violates calibrated 0.70 bar (0.60 < 0.70) while scoring 0.23.
        # Compliant non-collapsing c_clean (0.18) strictly dominates infeasible incumbent on RAW scores;
        # c_dirty (0.60, infeasible) and c_collapsed (0.02, catastrophic drop -0.21) both lose!
        tasks = [synthetic_task(id=f"t{i}", dataset="g0") for i in range(4)]
        cands = [
            {"name": "c_clean", "label": "clean", "digest": "d_clean", "behavior": "b_clean"},
            {"name": "c_dirty", "label": "dirty", "digest": "d_dirty", "behavior": "b_dirty"},
            {"name": "c_collapsed", "label": "collapsed", "digest": "d_coll", "behavior": "b_coll"},
        ]
        p_ok = {"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed"}
        p_60 = {"probe_pass_rate": 0.60, "probe_passed": False, "probe_status": "failed"}
        d_ok = {"violation_rate": 0.0, "diagnostic_status": "ok"}

        entries = [
            *[_make_ep(f"inc:{t.id}", t.id, 0.23, role="incumbent", probes=p_60, diagnostics=d_ok) for t in tasks],
            *[
                _make_ep(
                    f"cl:{t.id}", t.id, 0.18, harness="d_clean", role="candidate",
                    candidate="c_clean", probes=p_ok, diagnostics=d_ok,
                )
                for t in tasks
            ],
            *[
                _make_ep(
                    f"dt:{t.id}", t.id, 0.26, harness="d_dirty", role="candidate",
                    candidate="c_dirty", probes=p_60, diagnostics=d_ok,
                )
                for t in tasks
            ],
            *[
                _make_ep(
                    f"co:{t.id}", t.id, 0.02, harness="d_coll", role="candidate",
                    candidate="c_collapsed", probes=p_ok, diagnostics=d_ok,
                )
                for t in tasks
            ],
        ]
        ranked = rank_stage_candidates(
            cands, entries, tasks,
            required_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05, incumbent_is_naive_template=True,
        )
        by_name = {r["name"]: r for r in ranked}
        # Lexicographic dominance ranks c_clean #1 while preserving RAW undiscounted incumbent_mean=0.23!
        self.assertEqual(ranked[0]["name"], "c_clean")
        self.assertTrue(by_name["c_clean"]["feasible"])
        self.assertTrue(by_name["c_clean"]["beats_incumbent"])
        self.assertTrue(by_name["c_clean"].get("feasibility_dominates_incumbent"))
        self.assertAlmostEqual(by_name["c_clean"]["incumbent_mean"], 0.23, places=6)
        self.assertAlmostEqual(by_name["c_clean"]["mean_delta"], -0.05, places=6)
        self.assertNotIn("incumbent_probe_discounted", by_name["c_clean"]["task_deltas"][0])

        # c_dirty is infeasible and ranked below feasible candidates
        self.assertFalse(by_name["c_dirty"]["feasible"])
        self.assertAlmostEqual(by_name["c_dirty"]["incumbent_mean"], 0.23, places=6)

        # c_collapsed fails non-collapsing check (-0.21 catastrophic drop) -> does NOT beat incumbent!
        self.assertTrue(by_name["c_collapsed"]["feasible"])
        self.assertFalse(by_name["c_collapsed"]["beats_incumbent"])
        self.assertLess(by_name["c_collapsed"]["mean_delta"], 0.0)

        # Leader & finalist selection advance c_clean cleanly
        leader = pick_stage_leader(
            ranked, fallback_digest="seed", fallback_label="seed",
            required_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05, incumbent_is_naive_template=True,
        )
        self.assertTrue(leader["advanced"])
        self.assertEqual(leader["digest"], "d_clean")

        fins = select_finalists(
            [{"stage": 1, "tasks": [t.id for t in tasks], "candidates": cands, "ranking": ranked, "episodes": entries}],
            limit=1,
            required_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
            incumbent_is_naive_template=True,
        )
        self.assertEqual(len(fins), 1)
        self.assertEqual(fins[0]["digest"], "d_clean")

    def test_symmetric_guard_no_discount_when_both_pass_or_equal_fail(self) -> None:
        tasks = [synthetic_task(id=f"t{i}", dataset="g0") for i in range(4)]
        cands = [{"name": "c_same", "label": "same", "digest": "d_same", "behavior": "b_same"}]
        p_ok = {"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed"}
        p_80 = {"probe_pass_rate": 0.80, "probe_passed": False, "probe_status": "failed"}

        # 1) Incumbent 1.00-compliant everywhere -> zero exclusion/discount, exact raw comparison
        entries_ok = [
            *[_make_ep(f"inc:{t.id}", t.id, 0.20, role="incumbent", probes=p_ok) for t in tasks],
            *[
                _make_ep(f"c:{t.id}", t.id, 0.18, harness="d_same", role="candidate", candidate="c_same", probes=p_ok)
                for t in tasks
            ],
        ]
        r_ok = rank_stage_candidates(cands, entries_ok, tasks, required_probe_pass_rate=0.70)[0]
        self.assertTrue(r_ok["incumbent_probe_feasible"])
        self.assertAlmostEqual(r_ok["incumbent_mean"], 0.20, places=6)
        self.assertAlmostEqual(r_ok["mean_delta"], -0.02, places=6)
        self.assertFalse(r_ok["beats_incumbent"])

        # 2) Candidate ALSO fails probes at 0.80 (same as incumbent) -> NO discount!
        entries_eq = [
            *[_make_ep(f"inc:{t.id}", t.id, 0.22, role="incumbent", probes=p_80) for t in tasks],
            *[
                _make_ep(f"c:{t.id}", t.id, 0.19, harness="d_same", role="candidate", candidate="c_same", probes=p_80)
                for t in tasks
            ],
        ]
        r_eq = rank_stage_candidates(
            cands, entries_eq, tasks, required_probe_pass_rate=0.70, incumbent_is_naive_template=True
        )[0]
        self.assertAlmostEqual(r_eq["incumbent_mean"], 0.22, places=6)
        self.assertAlmostEqual(r_eq["mean_delta"], -0.03, places=6)
        self.assertFalse(r_eq["beats_incumbent"])

    def test_loop_incumbent_prior_entries_preserves_episode_probes(self) -> None:
        tasks = [synthetic_task(id="t0", dataset="g0")]
        suite = SimpleNamespace(
            id="s_pe", title="s_pe", train=["t0"], holdout=[], digest="sd_pe",
            gates=SuiteGates(), tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            lp = troot / "ledger.sqlite3"
            cfg = EvolveConfig(suite="s_pe", generations=2, candidates=1, repeats=2, concurrency=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            seed_h = _make_template_harness(troot, "seed")
            ep0 = _make_ep(
                "ep:g0:0", "t0", 0.17, harness="seed", role="incumbent", rep=0,
                probes={"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed"},
            )
            ep1 = _make_ep(
                "ep:g0:1", "t0", 0.23, harness="seed", role="incumbent", rep=1,
                probes={"probe_pass_rate": 0.60, "probe_passed": False, "probe_status": "failed"},
            )
            view = {
                "incumbent": "seed",
                "rounds": [{"generation": 0, "finished": True, "plan": {"measurement": "m0"}, "episodes": [ep0, ep1]}],
            }
            snap = Snapshot(until=0, guidance={"t0": "g0"})
            with patch.object(evo, "_judge_protocol", return_value=None):
                entries_map = evo._incumbent_prior_entries(view, seed_h, snap, generation=1, measurement="m0")
                scores_map = evo._incumbent_prior_scores(view, seed_h, snap, generation=1, measurement="m0")
            self.assertEqual(len(entries_map["t0"]), 2)
            self.assertEqual(scores_map["t0"], [0.17, 0.23])
            self.assertEqual(entries_map["t0"][1]["probes"]["probe_pass_rate"], 0.60)
            self.assertFalse(entries_map["t0"][1]["probes"]["probe_passed"])


if __name__ == "__main__":
    unittest.main()
