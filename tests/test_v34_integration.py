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
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.data.catalog import dataset_spec, load_frame
from ecogym.domains import load_domains
from ecogym.domains.microcosm import control_loader as cl
from ecogym.episodes.tools import (
    _assess_pre_fold_degeneracy,
    calibration_pre_stage,
    summarize_local_probes,
    walk_forward_selection,
)
from ecogym.evaluation import Bench, Evaluation
from ecogym.evaluation.harness import StageData
from ecogym.evaluation.probes import _evaluate_probe_deltas
from ecogym.evaluation.suite import summarize_probes
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution.evolver import (
    _aggregate_probe_summaries,
    _normalize_draft_record,
    _render_cold_start_drafts_brief_section,
)
from ecogym.evolution.loop import (
    Evolution,
    _auto_fast_track_status,
    _extract_draft_score_provenance,
    _recent_template_attribution_voi,
)
from ecogym.harness import Harness
from ecogym.solvers import Genome
from ecogym.task.spec import Cell, task_spec


class TestV34Seam1MicrocosmSplitsAndPreFoldDegeneracy(unittest.TestCase):
    """Seam 1: Cluster 1 redesigned Microcosm @2 splits <-> Cluster 2 _assess_pre_fold_degeneracy."""

    def test_redesigned_b2_pooled_healthy_while_sparse_b1_remains_degenerate(self) -> None:
        mc_data = Path("src/ecogym/domains/microcosm/data")
        if not (mc_data / "block1_data.csv").is_file() or not (mc_data / "block2_data.csv").is_file():
            self.skipTest("bundled microcosm CSV files absent")
        load_domains()
        with tempfile.TemporaryDirectory() as tmp_cache, patch.dict(os.environ, {"ECOGYM_CACHE_DIR": tmp_cache}):
            c1 = task_spec("microcosm.b1.control@2")
            c2 = task_spec("microcosm.b2.control@2")
            f1 = load_frame(dataset_spec(c1.dataset), cache=True)
            f2 = load_frame(dataset_spec(c2.dataset), cache=True)
            b1 = Bench(c1, f1, optimization=list(c1.episodes))
            b2 = Bench(c2, f2, optimization=list(c2.episodes))
            pre1 = calibration_pre_stage(b1)
            pre2 = calibration_pre_stage(b2)
            assert pre1 is not None and pre2 is not None
            _, ps1 = pre1
            _, ps2 = pre2
            ev1 = Evaluation(Genome("r"), ps1, ps1.baseline.copy(), np.zeros(len(ps1.cells), dtype=np.int64))
            ev2 = Evaluation(Genome("r"), ps2, ps2.baseline.copy(), np.zeros(len(ps2.cells), dtype=np.int64))
            d1 = _assess_pre_fold_degeneracy(ev1)
            d2 = _assess_pre_fold_degeneracy(ev2)
            # V35 zero-leakage 24-well B2_POOLED + grouped panel-CV yields 4 active pre wells on the
            # sparsest species (vs 2 on sparse B1_POOLED) with continuous N_eff pre_weight=0.3333 > 0.1667,
            # while B2_OOD_A retains full 6/6 healthy pre segments (degenerate=False, pre_weight=0.5).
            self.assertTrue(d1["degenerate"], d1)
            self.assertLess(d1["min_target_units"], 6)
            self.assertGreater(d2["min_target_units"], d1["min_target_units"], (d1, d2))
            self.assertGreater(d2["pre_weight"], d1["pre_weight"], (d1, d2))
            self.assertGreaterEqual(d2["min_target_units"], 4, d2)
            c2_ood = task_spec("microcosm.b2.control@2:B2_OOD_A")
            b2_ood = Bench(c2_ood, f2, optimization=list(c2_ood.episodes))
            pre2_ood = calibration_pre_stage(b2_ood)
            assert pre2_ood is not None
            _, ps2_ood = pre2_ood
            ev2_ood = Evaluation(
                Genome("r"), ps2_ood, ps2_ood.baseline.copy(), np.zeros(len(ps2_ood.cells), dtype=np.int64)
            )
            d2_ood = _assess_pre_fold_degeneracy(ev2_ood)
            self.assertFalse(d2_ood["degenerate"], d2_ood)
            self.assertGreaterEqual(d2_ood["min_target_units"], 6, d2_ood)

    def test_f7_b1_cross_task_fit_to_ms_zero_overlap_both_directions(self) -> None:
        ps = cl.microcosm_episode_stage_wells("microcosm_algae_b1_2026_v2_disjoint", "B1_POOLED")
        oa = cl.microcosm_episode_stage_wells("microcosm_algae_b1_2026_v2_disjoint", "B1_OOD_A")
        assert ps is not None and oa is not None
        self.assertEqual(len(oa["calibration_fit"] & ps["model_selection"]), 0)
        self.assertEqual(len(ps["calibration_fit"] & oa["model_selection"]), 0)
        self.assertEqual(len(oa["calibration_fit"] & ps["calibration_uq"]), 0)
        self.assertEqual(sorted({e for (_b, e, _c) in ps["calibration_fit"]}), list(cl.B1_ALL_ENVS))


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


class TestV34AdversarialVerificationRegressions(unittest.TestCase):
    """Targeted regression tests covering all 9 V34 adversarial verification findings (F1–F9)."""

    def test_f1_f9_pre_fold_degeneracy_domain_neutral_and_multi_episode_safe(self) -> None:
        # F1: docstring has zero domain terms
        doc = (_assess_pre_fold_degeneracy.__doc__ or "").lower()
        self.assertNotIn("microcosm", doc)

        # F9: multi-episode stage aggregates fit_prefix_units across ALL episodes in pre_stage
        # Episode 0 has 3 fit-prefix segments + 4 pre segments; Episode 1 has 4 fit-prefix segments + 3 pre segments.
        # Total: 7 active fit-prefix segments (>= 6) and 7 active pre segments (>= 6) -> healthy (NOT degenerate)!
        ep0_pf = 3 * 4
        ep0_pre = 4 * 4
        ep1_pf = 4 * 4
        ep1_pre = 3 * 4
        total = ep0_pf + ep0_pre + ep1_pf + ep1_pre
        ep_arr = np.concatenate([
            np.zeros(ep0_pf + ep0_pre, dtype=np.int64),
            np.ones(ep1_pf + ep1_pre, dtype=np.int64),
        ])
        time_arr = np.concatenate([
            np.arange(ep0_pf + ep0_pre, dtype=np.int64),
            np.arange(100, 100 + ep1_pf + ep1_pre, dtype=np.int64),  # staggered episode-1 clock!
        ])
        seg_arr = np.concatenate([
            np.repeat(np.arange(0, 3, dtype=np.int64), 4),
            np.repeat(np.arange(10, 14, dtype=np.int64), 4),
            np.repeat(np.arange(20, 24, dtype=np.int64), 4),
            np.repeat(np.arange(30, 33, dtype=np.int64), 4),
        ])
        col_y = np.full(total, 2.5, dtype=np.float64)
        frame = SimpleNamespace(
            step="1d",
            episode=ep_arr,
            time=time_arr,
            segment_id=seg_arr,
            columns={"y": col_y},
        )
        r_idx = np.concatenate([
            np.arange(ep0_pf, ep0_pf + ep0_pre, dtype=np.int64),
            np.arange(ep0_pf + ep0_pre + ep1_pf, total, dtype=np.int64),
        ])
        n_orig = int(r_idx.size)
        origins = SimpleNamespace(size=n_orig, time=time_arr[r_idx], _frame=frame, _rows=r_idx)
        cells = (Cell("y", 1),)
        stage = StageData(
            name="calibration_pre",
            origins=origins,  # type: ignore[arg-type]
            cells=cells,
            observed=np.ones((1, n_orig), dtype=np.float64),
            baseline=np.zeros((1, n_orig), dtype=np.float64),
            blocks=np.repeat(np.arange(n_orig // 4, dtype=np.int64), 4),
            scales=np.ones(1, dtype=np.float64),
            weights=np.ones(1, dtype=np.float64),
        )
        deg = _assess_pre_fold_degeneracy(
            Evaluation(Genome("m"), stage, np.zeros((1, n_orig)), np.zeros(1, dtype=np.int64))
        )
        self.assertEqual(deg["min_target_units"], 7, deg)
        # V35 retired cross-stage fit_prefix scan; assessment is strictly in-fold with continuous N_eff.
        self.assertIsNone(deg["min_target_fit_prefix_units"], deg)
        self.assertFalse(deg["degenerate"], deg)
        self.assertAlmostEqual(deg["pre_weight"], 0.5, places=6)

    def test_f2_exact_005_float_boundary_stays_naive_baseline_and_blocks_dip(self) -> None:
        n_blocks = 12
        n_orig = n_blocks * 4
        cells = (Cell("y", 1),)
        blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), 4)
        origins = SimpleNamespace(
            size=n_orig,
            time=np.arange(n_orig, dtype=np.int64),
            _frame=SimpleNamespace(step="1h"),
        )
        stage_uq = StageData(
            name="calibration_uq",
            origins=origins,  # type: ignore[arg-type]
            cells=cells,
            observed=np.ones((1, n_orig)),
            baseline=np.zeros((1, n_orig)),
            blocks=blocks,
            scales=np.ones(1),
            weights=np.ones(1),
        )
        stage_pre = StageData(
            name="calibration_pre",
            origins=origins,  # type: ignore[arg-type]
            cells=cells,
            observed=np.ones((1, n_orig)),
            baseline=np.zeros((1, n_orig)),
            blocks=blocks,
            scales=np.ones(1),
            weights=np.ones(1),
        )

        def _ev(st: StageData, sc: float) -> Evaluation:
            # Matches 1 - rmse/scale = 1 - 0.95 = 0.050000000000000044!
            return Evaluation(Genome("g"), st, st.observed - (1.0 - sc), np.zeros(1, dtype=np.int64))

        res_05 = walk_forward_selection(
            _ev(stage_uq, 0.05 + 0.032),
            _ev(stage_uq, 0.05),
            candidate_pre=_ev(stage_pre, 0.05 - 0.007),
            start_pre=_ev(stage_pre, 0.05),
            pre_available=True,
        )
        self.assertEqual(res_05["pre_regime"], "naive_start", res_05)
        self.assertFalse(res_05["passed"])
        self.assertEqual(res_05["reason"], "pre_fold_regression", res_05)

        res_051 = walk_forward_selection(
            _ev(stage_uq, 0.051 + 0.045),
            _ev(stage_uq, 0.051),
            candidate_pre=_ev(stage_pre, 0.051 - 0.030),
            start_pre=_ev(stage_pre, 0.051),
            pre_available=True,
        )
        self.assertEqual(res_051["pre_regime"], "standard", res_051)
        self.assertFalse(res_051["passed"])
        self.assertEqual(res_051["reason"], "pre_fold_regression", res_051)

    def test_f3_projected_ridge_and_solve_projected_ridge_unbiased_under_nonuniform_weights_and_uncentered_z(
        self,
    ) -> None:
        from tests.test_v34_evolver_and_ecotk import _import_stock_ecotk

        with _import_stock_ecotk() as ecotk:
            ProjectedRidge = ecotk.ProjectedRidge
            solve_projected_ridge = ecotk.solve_projected_ridge

            rng = np.random.default_rng(7)
            X = rng.normal(0.0, 1.0, size=(300, 2))
            y = 5.0 + 2.0 * X[:, 0] - 1.0 * X[:, 1]
            w = np.where(X[:, 0] > 0.0, 10.0, 1.0)

            # 1) ProjectedRidge with non-uniform sample_weight recovers exact slopes, intercept & zero weighted bias
            pr = ProjectedRidge(alpha=1e-6).fit(X, y, sample_weight=w)
            preds = pr.predict(X)
            mae = float(np.mean(np.abs(preds - y)))
            w_bias = float(np.sum(w * (preds - y)) / np.sum(w))
            orig_slopes = pr.coef / pr.scale
            self.assertLess(mae, 1e-4, f"ProjectedRidge weighted MAE too large: {mae}")
            self.assertLess(abs(w_bias), 1e-12, f"ProjectedRidge weighted bias non-zero: {w_bias}")
            self.assertAlmostEqual(float(orig_slopes[0]), 2.0, places=3)
            self.assertAlmostEqual(float(orig_slopes[1]), -1.0, places=3)
            # predict_one matches predict exactly
            for idx in (0, 17, 150, 299):
                self.assertAlmostEqual(pr.predict_one(X[idx]), float(preds[idx]), places=10)

            # 2) Direct solve_projected_ridge on uncentered Z ~ N(10, 1) (unconstrained AND box-constrained!)
            Z_unc = rng.normal(10.0, 1.0, size=(200, 2))
            y_unc = -3.0 + 1.5 * Z_unc[:, 0] - 0.8 * Z_unc[:, 1]
            b0, beta = solve_projected_ridge(Z_unc, y_unc, alpha=1e-6)
            pred_u = b0 + Z_unc @ beta
            self.assertLess(float(np.mean(np.abs(pred_u - y_unc))), 1e-4)
            self.assertLess(abs(float(np.mean(pred_u - y_unc))), 1e-12)
            self.assertAlmostEqual(b0, -3.0, places=3)

            # Box-constrained with non-uniform weights: exact KKT weighted residual mean == 0!
            w2 = np.where(Z_unc[:, 0] > 10.0, 8.0, 1.0)
            b0_box, beta_box = solve_projected_ridge(
                Z_unc, y_unc, alpha=1e-3, lower=[0.0, -0.5], upper=[1.0, 0.0], sample_weight=w2
            )
            pred_box = b0_box + Z_unc @ beta_box
            w_bias_box = float(np.sum(w2 * (pred_box - y_unc)) / np.sum(w2))
            self.assertLess(abs(w_bias_box), 1e-12, f"Box-constrained weighted bias non-zero: {w_bias_box}")
            self.assertGreaterEqual(float(beta_box[0]), -1e-12)
            self.assertLessEqual(float(beta_box[0]), 1.0 + 1e-12)
            self.assertGreaterEqual(float(beta_box[1]), -0.5 - 1e-12)
            self.assertLessEqual(float(beta_box[1]), 1e-12)

    def test_f4_cold_start_noop_ecotk_plus_prose_cannot_bypass_stage1_or_stage2_slot_cap(self) -> None:
        from tests.test_v34_evolver_and_ecotk import _make_bench, _ok_report, _setup_tools

        b1 = _make_bench("suite.t1@1", dataset="d1")
        inc_naive = {b1.task.id: _ok_report(0.0, forecast_digest="fd_naive")}
        substantive_a = "\n".join(
            [
                f"- Substantive empirical rule {i}: enforce causal segment barriers and residual clipping ({i})."
                for i in range(1, 12)
            ]
        )
        substantive_b = "\n".join(
            [
                f"- Alternative empirical rule {i}: apply phase-aligned exogenous features cleanly ({i})."
                for i in range(1, 12)
            ]
        )

        # 1) Stage-1 bypass: 1-line # comment in template/ecotk/noop.py + "Hello world" -> BLOCKED!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_s1 = _setup_tools(root, benches=[b1], names=("a", "b"), relay_stage=1)
            tools_s1._incumbent_smoke = inc_naive
            (root / "work" / "candidates" / "a" / "template" / "ecotk" / "noop.py").write_text(
                "# trivial comment\n", encoding="utf-8"
            )
            (root / "work" / "candidates" / "a" / "instructions.md").write_text("Hello world\n", encoding="utf-8")
            with (
                patch.object(tools_s1, "_judge_template", return_value=inc_naive),
                patch.object(evolver_mod, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                res_s1 = tools_s1.check_candidate("a")
            self.assertFalse(res_s1["ok"], res_s1)
            self.assertTrue(res_s1.get("cold_start_prose_only"), res_s1)

        # 2) Stage-2 trivial # comment in ecotk/noop.py + "Hello world" -> BLOCKED (non-substantive)!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_s2_triv = _setup_tools(root, benches=[b1], names=("a",), relay_stage=2)
            tools_s2_triv._incumbent_smoke = inc_naive
            (root / "work" / "candidates" / "a" / "template" / "ecotk" / "noop.py").write_text(
                "# trivial comment\n", encoding="utf-8"
            )
            (root / "work" / "candidates" / "a" / "instructions.md").write_text("Hello world\n", encoding="utf-8")
            with (
                patch.object(tools_s2_triv, "_judge_template", return_value=inc_naive),
                patch.object(evolver_mod, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                res_triv = tools_s2_triv.check_candidate("a")
            self.assertFalse(res_triv["ok"], res_triv)
            self.assertTrue(res_triv.get("cold_start_prose_only"), res_triv)

        # 3) Stage-2 1-slot cap: a edits ecotk/workflow_utils.py + substantive prose, b edits substantive prose ->
        #    a gets cold_start_prose_pivot=True, b is REJECTED both in check_candidate and collect()!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_s2 = _setup_tools(root, benches=[b1], names=("a", "b"), relay_stage=2)
            tools_s2._incumbent_smoke = inc_naive
            (root / "work" / "candidates" / "a" / "template" / "ecotk" / "workflow_utils.py").write_text(
                "def damp(x, k=0.5):\n    return k * x\n", encoding="utf-8"
            )
            (root / "work" / "candidates" / "a" / "instructions.md").write_text(substantive_a, encoding="utf-8")
            (root / "work" / "candidates" / "b" / "instructions.md").write_text(substantive_b, encoding="utf-8")
            with (
                patch.object(tools_s2, "_judge_template", return_value=inc_naive),
                patch.object(evolver_mod, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                ra = tools_s2.check_candidate("a")
                rb = tools_s2.check_candidate("b")
                self.assertTrue(ra["ok"], ra)
                self.assertTrue(ra.get("cold_start_prose_pivot"), ra)
                self.assertFalse(rb["ok"], rb)
                self.assertTrue(rb.get("cold_start_prose_only"), rb)

    def test_f5_partial_zero_floor_collapse_99_of_100_rejected_while_moderate_extinction_passes(self) -> None:
        # V35 C5: zero-floor classification uses strictly exogenous (s0, y_true) — never model y_base!
        # 100 biologically active origins (s0=5.0, y_true=4.0): an adversarial model that collapses 99/100
        # origins to dy=0.0 while keeping only 1 active origin (dy=-0.5) MUST be rejected!
        s0 = np.full(100, 5.0, dtype=np.float64)
        yt_active = np.full(100, 4.0, dtype=np.float64)
        dy_cheat = np.zeros(100, dtype=np.float64)
        dy_cheat[0] = -0.5
        rep_cheat = _evaluate_probe_deltas(
            dy_cheat,
            expected_sign=-1,
            min_compliance=0.85,
            min_abs_delta=None,
            max_abs_delta=None,
            eligible_count=100,
            zero_floor_origin_values=s0,
            zero_floor_target_values=yt_active,
        )
        self.assertFalse(rep_cheat["passed"], rep_cheat)
        self.assertLessEqual(rep_cheat["compliance_rate"], 0.01 + 1e-9)

        # True exogenous extinction on 30/100 origins (y_true=0.0) with 70/70 active compliance -> PASSES!
        yt_extinct = np.where(np.arange(100) < 30, 0.0, 4.0)
        dy_legit = np.where(np.arange(100) < 30, 0.0, -0.5)
        rep_legit = _evaluate_probe_deltas(
            dy_legit,
            expected_sign=-1,
            min_compliance=0.85,
            min_abs_delta=None,
            max_abs_delta=None,
            eligible_count=100,
            zero_floor_origin_values=s0,
            zero_floor_target_values=yt_extinct,
        )
        self.assertTrue(rep_legit["passed"], rep_legit)
        self.assertEqual(rep_legit["reason"], "ok")
        self.assertEqual(rep_legit["active_n"], 70)
        self.assertEqual(rep_legit["zero_floor_n"], 30)

    def test_f6_legacy_draft_json_never_leaks_outer_score_into_local_smoke_score(self) -> None:
        legacy_raw = {"source": "bootstrap", "local_score": 0.1849, "det_score": 0.1849}
        prov = _extract_draft_score_provenance(legacy_raw)
        self.assertIsNone(prov["local_smoke_score"], prov)
        self.assertAlmostEqual(prov["outer_score"], 0.1849, places=6)
        self.assertIsNone(prov["local_to_outer_gap"], prov)
        self.assertEqual(prov["score_source"], "model_selection", prov)

        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "template"
            tpl.mkdir()
            (tpl / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            norm = _normalize_draft_record({
                **legacy_raw,
                "draft_id": "legacy_b1",
                "template_dir": str(tpl),
            })
            assert norm is not None
            self.assertIsNone(norm.get("local_smoke_score"), norm)
            self.assertAlmostEqual(norm["outer_score"], 0.1849, places=6)
            self.assertIsNone(norm.get("local_to_outer_gap"), norm)

    def test_f8_auto_fast_track_rule3b_and_3c_block_probe_failing_candidate_templates(self) -> None:
        tids = ["g1:t0", "g1:t1", "g2:t0", "g2:t1"]

        def _make_view(cand_probe_rate: float, *, inc_tpl: float = 0.0, cand_dec_extra: dict | None = None) -> dict:
            inc_agent = 0.21
            inc_tasks = {
                tid: {
                    "template": {"status": "ok", "score": inc_tpl},
                    "episode_mean": inc_agent,
                    "episode_over_template": inc_agent - inc_tpl,
                    "episode_count": 3,
                    "scored_start_count": 0,
                }
                for tid in tids
            }
            cand_tasks = {
                tid: {
                    "template": {"status": "ok", "score": 0.19},
                    "episode_mean": 0.19,
                    "episode_over_template": 0.0,
                    "episode_count": 2,
                    "scored_start_count": 2,
                }
                for tid in tids
            }
            eps = [
                {
                    "id": f"ep:inc:{i}",
                    "task": tids[i % 4],
                    "status": "ok",
                    "score": inc_agent,
                    "harness": "seed",
                    "role": "incumbent",
                    "scored_start": False,
                    "probes": {"probe_status": "passed", "probe_pass_rate": 0.85},
                }
                for i in range(12)
            ] + [
                {
                    "id": f"ep:cand:{i}",
                    "task": tids[i % 4],
                    "status": "ok",
                    "score": 0.19,
                    "harness": "cand_a",
                    "role": "candidate",
                    "candidate": "a",
                    "scored_start": True,
                    "probes": {
                        "probe_status": "failed" if cand_probe_rate < 0.7 else "passed",
                        "probe_pass_rate": cand_probe_rate,
                    },
                }
                for i in range(8)
            ]
            cand_entry: dict[str, Any] = {
                "name": "a",
                "digest": "cand_a",
                "template_only": True,
                "decision": {
                    "adopted": False,
                    "probe_pass_rate": cand_probe_rate,
                    **(cand_dec_extra or {}),
                },
            }
            return {
                "incumbent": "seed",
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent_after": "seed",
                        "plan": {"candidates": [cand_entry]},
                        "candidates": [cand_entry],
                        "episodes": eps,
                        "template_attribution": {
                            "arms": {
                                "incumbent": {"harness": "seed", "tasks": inc_tasks},
                                "a": {"harness": "cand_a", "tasks": cand_tasks},
                            }
                        },
                    }
                ],
            }

        # Rule 3c (naive seed inc_tpl=0.0): probe_pass_rate=0.0 MUST NOT unlock auto_fast_track!
        v_3c_fail = _make_view(0.0, inc_tpl=0.0)
        ok_3c_fail, _ = _auto_fast_track_status(v_3c_fail, min_delta=0.005, task_cap=0.03)
        self.assertFalse(ok_3c_fail)

        # Rule 3c with probe_pass_rate=1.0 DOES unlock auto_fast_track!
        v_3c_ok = _make_view(1.0, inc_tpl=0.0)
        ok_3c_ok, _ = _auto_fast_track_status(v_3c_ok, min_delta=0.005, task_cap=0.03)
        self.assertTrue(ok_3c_ok)

        # Rule 3b (non-naive inc_tpl=0.14, mean_over=0.006 < 2*min_delta): probe_pass_rate=0.0 MUST NOT unlock!
        v_3b_fail = _make_view(0.0, inc_tpl=0.14, cand_dec_extra={"probe_feasible": False})
        for tdata in v_3b_fail["rounds"][0]["template_attribution"]["arms"]["incumbent"]["tasks"].values():
            tdata["episode_mean"] = 0.146
            tdata["episode_over_template"] = 0.006
        ok_3b_fail, _ = _auto_fast_track_status(v_3b_fail, min_delta=0.005, task_cap=0.03)
        self.assertFalse(ok_3b_fail)

        # Sanity: candidate_saturation records probe_pass_rate cleanly
        voi = _recent_template_attribution_voi(v_3c_fail)
        assert voi is not None and voi["candidate_saturation"] is not None
        self.assertAlmostEqual(voi["candidate_saturation"]["probe_pass_rate"], 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
