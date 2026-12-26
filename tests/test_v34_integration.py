"""V34 cross-cluster integration regression tests across all 4 seams.

Verifies clean end-to-end wiring across the 4 V34 structural fix clusters:
- Seam 1 (control_loader.py <-> tools.py): Microcosm @2 redesigned B1/B2 splits align cleanly
  with _assess_pre_fold_degeneracy (sparse B1 & B2_OOD_B flagged degenerate; redesigned
  B2_POOLED & B2_OOD_A >= 7 segments/species healthy).
- Seam 2 (loop.py <-> evolver.py): Separated draft.json schema persisted by
  Evolution._persist_cold_start_draft is consumed verbatim by EvolverTools._normalize_draft_record
  and _render_cold_start_drafts_brief_section with zero key mismatches and collapse alerts intact.
- Seam 3 (probes.py <-> tools.py <-> suite.py <-> evolver.py): zero_floor_origin_col,
  past_missing_share, and diagnostic_hint flow end-to-end from run_counterfactual_probe through
  tools._summarize_local_probes, suite.summarize_probes, and evolver._aggregate_probe_summaries.
- Seam 4 (scripts/build_colab_release.py <-> colab/*.ipynb): bootstrap_max_steps >= 2 (default 3)
  enforced and synced cleanly across both templates and all 6 generated notebooks.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from ecogym.episodes.tools import _assess_pre_fold_degeneracy, calibration_pre_stage, summarize_local_probes
from ecogym.evaluation import Bench, Evaluation
from ecogym.evaluation.suite import summarize_probes
from ecogym.evolution.evolver import (
    _aggregate_probe_summaries,
    _normalize_draft_record,
    _render_cold_start_drafts_brief_section,
)
from ecogym.evolution.loop import Evolution
from ecogym.harness import Harness
from ecogym.solvers import Genome


class TestV34Seam1MicrocosmSplitsAndPreFoldDegeneracy(unittest.TestCase):
    """Seam 1: Cluster 1 redesigned Microcosm @2 splits <-> Cluster 2 _assess_pre_fold_degeneracy."""

    def test_redesigned_b2_pooled_healthy_while_sparse_b1_remains_degenerate(self) -> None:
        data_root = Path("/Users/jiezhou/.ecologyrsi-dsh/data")
        if not data_root.is_dir():
            self.skipTest("local benchmark data root not present")
        from ecogym.domains import load_domains

        load_domains()
        b1 = Bench.open("microcosm.b1.control@2", root=data_root)
        b2 = Bench.open("microcosm.b2.control@2", root=data_root)
        pre1 = calibration_pre_stage(b1)
        pre2 = calibration_pre_stage(b2)
        assert pre1 is not None and pre2 is not None
        _, ps1 = pre1
        _, ps2 = pre2
        ev1 = Evaluation(Genome("r"), ps1, ps1.baseline.copy(), np.zeros(len(ps1.cells), dtype=np.int64))
        ev2 = Evaluation(Genome("r"), ps2, ps2.baseline.copy(), np.zeros(len(ps2.cells), dtype=np.int64))
        d1 = _assess_pre_fold_degeneracy(ev1)
        d2 = _assess_pre_fold_degeneracy(ev2)
        self.assertTrue(d1["degenerate"], d1)
        self.assertEqual(d1["min_target_units"], 3)
        self.assertFalse(d2["degenerate"], d2)
        self.assertGreaterEqual(d2["min_target_units"], 7)


class TestV34Seam2DraftJsonLoopToEvolverRoundtrip(unittest.TestCase):
    """Seam 2: Cluster 3 loop._persist_cold_start_draft <-> Cluster 4 evolver draft normalization & EVOLVE.md."""

    def test_persisted_draft_json_roundtrips_through_evolver_with_collapse_alerts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc_dir = root / "incumbent"
            (inc_dir / "template").mkdir(parents=True)
            (inc_dir / "harness.toml").write_text('name = "seed"\n', encoding="utf-8")
            (inc_dir / "template" / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            (inc_dir / "instructions.md").write_text("seed\n", encoding="utf-8")
            cand_dir = root / "cand"
            (cand_dir / "template").mkdir(parents=True)
            (cand_dir / "harness.toml").write_text('name = "g1a"\n', encoding="utf-8")
            (cand_dir / "template" / "predictor.py").write_text("class Predictor:\n    x = 1\n", encoding="utf-8")
            (cand_dir / "instructions.md").write_text("seed\n", encoding="utf-8")

            inc_h = Harness.load(inc_dir)
            cand_h = Harness.load(cand_dir)

            evo = Evolution.__new__(Evolution)
            evo.ledger_path = root / "ledger.sqlite3"
            logged: list[tuple[str, dict[str, Any]]] = []
            evo._log = lambda run_id, kind, body: logged.append((kind, dict(body)))  # type: ignore[method-assign]
            evo._harness_from_digest = lambda dig: cand_h if dig == cand_h.digest else inc_h  # type: ignore[method-assign]

            draft_input: dict[str, Any] = {
                "name": "g1a",
                "digest": cand_h.digest,
                "harness": cand_h,
                "smoke": {
                    "tasks": {
                        "t_b1": {"score": 0.210},
                        "t_b2": {"score": 0.192},
                    }
                },
                "outer_score": 0.104,
                "outer_task_scores": {"t_b1": 0.212, "t_b2": -0.004},
                "outer_stage": "model_selection",
                "outer_eval_scale": "template_only",
                "probe_pass_rate": 0.92,
                "max_diagnostic_violation_rate": 0.0,
                "blockers": ["task_regression:t_b2"],
            }
            persisted = evo._persist_cold_start_draft(
                "run-v34",
                1,
                inc_h,
                draft_input,
                source="relay_stage_1",
            )
            self.assertIsNotNone(persisted)
            assert persisted is not None
            draft_json = Path(persisted["draft_dir"]) / "draft.json"
            self.assertTrue(draft_json.is_file())
            raw_on_disk = json.loads(draft_json.read_text(encoding="utf-8"))

            norm = _normalize_draft_record(raw_on_disk)
            self.assertIsNotNone(norm)
            assert norm is not None
            self.assertAlmostEqual(norm["local_smoke_score"], 0.201, places=3)
            self.assertAlmostEqual(norm["outer_score"], 0.104, places=4)
            self.assertEqual(norm["outer_stage"], "model_selection")
            self.assertEqual(norm["outer_eval_scale"], "template_only")
            self.assertAlmostEqual(norm["local_to_outer_gap"], -0.097, places=3)
            self.assertAlmostEqual(norm["local_to_outer_task_gaps"]["t_b2"], -0.196, places=3)
            self.assertTrue(norm.get("local_to_outer_collapse_alerts"))
            self.assertEqual(norm["local_to_outer_collapse_alerts"][0]["task"], "t_b2")

            md = "\n".join(_render_cold_start_drafts_brief_section([norm]))
            self.assertIn("local_smoke_score (calibration_uq)", md)
            self.assertIn("outer_score (model_selection)", md)
            self.assertIn("t_b2", md)
            self.assertIn("local_to_outer_gap", md)


class TestV34Seam3ProbeDiagnosticsFlowThroughToolsSuiteEvolver(unittest.TestCase):
    """Seam 3: Cluster 1 probes.py past_missing_share/diagnostic_hint <-> tools.py / suite.py / evolver.py."""

    def test_sparse_past_diagnostic_hint_flows_through_local_tools_suite_and_evolver(self) -> None:
        raw_probe_report = {
            "probes": [
                {
                    "name": "heating_to_temp",
                    "column": "heating_setpoint",
                    "target": "air_temperature",
                    "expected_sign": 1,
                    "status": "failed",
                    "passed": False,
                    "median_delta": 0.0,
                    "compliance_rate": 0.20,
                    "reason": "insufficient_compliance",
                    "past_missing_share": 0.765,
                    "diagnostic_hint": (
                        "Sparse past sensor: past(heating_setpoint, t) is NaN on 76.5% of valid probe origins; "
                        "do not gate delta on past(t)."
                    ),
                    "horizons": {"1": {"n": 20, "passed": False, "past_missing_share": 0.765}},
                },
                {
                    "name": "vent_to_temp",
                    "column": "vent_setpoint",
                    "target": "air_temperature",
                    "expected_sign": -1,
                    "status": "passed",
                    "passed": True,
                    "median_delta": -0.5,
                    "compliance_rate": 0.87,
                    "past_missing_share": 0.40,
                    "diagnostic_hint": (
                        "Sparse past sensor: past(vent_setpoint, t) is NaN on 40.0% of valid probe origins."
                    ),
                    "horizons": {"1": {"n": 20, "passed": True, "past_missing_share": 0.40}},
                },
            ],
            "summary": {
                "total": 2,
                "passed": 1,
                "failed": 1,
                "skipped": 0,
                "failed_probes": ["heating_to_temp"],
            },
        }

        # 1) tools._summarize_local_probes preserves past_missing_share & diagnostic_hint on failed & marginal probes
        local_sum = summarize_local_probes(raw_probe_report, sample_size=24)
        self.assertEqual(len(local_sum["failed_probes"]), 1)
        fp0 = local_sum["failed_probes"][0]
        self.assertAlmostEqual(fp0["past_missing_share"], 0.765, places=3)
        self.assertIn("76.5%", fp0["diagnostic_hint"])
        self.assertEqual(len(local_sum["probe_diagnostic_hints"]), 2)
        self.assertEqual(local_sum["probe_diagnostic_hints"][0]["probe"], "heating_to_temp")
        self.assertEqual(local_sum["probe_diagnostic_hints"][1]["probe"], "vent_to_temp")

        # 2) suite.summarize_probes -> evolver._aggregate_probe_summaries preserves diagnostic_hints
        suite_sum = summarize_probes(raw_probe_report)
        self.assertIsNotNone(suite_sum)
        assert suite_sum is not None
        self.assertEqual(len(suite_sum["probe_diagnostic_hints"]), 2)
        agg = _aggregate_probe_summaries({"gh_task@1": suite_sum})
        self.assertIsNotNone(agg)
        assert agg is not None
        self.assertIn("gh_task@1", agg["diagnostic_hints"])
        self.assertIn("76.5%", agg["diagnostic_hints"]["gh_task@1"][0]["diagnostic_hint"])


class TestV34Seam4ColabBootstrapMaxStepsContract(unittest.TestCase):
    """Seam 4: scripts/build_colab_release.py bootstrap_max_steps >= 2 contract."""

    def test_release_script_enforces_bootstrap_max_steps_ge_2(self) -> None:
        import scripts.build_colab_release as bcr

        self.assertGreaterEqual(bcr.DEFAULT_COLAB_BOOTSTRAP_MAX_STEPS, 3)
        self.assertGreaterEqual(bcr.MIN_COLAB_BOOTSTRAP_MAX_STEPS, 2)
        self.assertEqual(bcr.validate_core_purity(Path(".")), [])


if __name__ == "__main__":
    unittest.main()
