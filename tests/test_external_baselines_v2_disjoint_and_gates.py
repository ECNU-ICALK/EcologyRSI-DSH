"""Regression tests for @2 disjoint protocol (`v2_disjoint`), `active_control_*` & Gate-Feasible
aggregation, and TabFM GPU `verify_batch_independence` guards.

Runs cleanly in BOTH:
- minimal repo `.venv` (numpy-only, `make test`): runs pure-Python / data_fetch / runner checks
  and cleanly skips pandas/sklearn-dependent tests.
- science runtime (`~/.ecogym/runtime/python/bin/python`): executes every end-to-end test.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None

from benchmarks.external_baselines import colab_dispatch, data_fetch, runner  # noqa: E402

if HAS_PANDAS:
    from benchmarks.external_baselines import aggregate, core

if HAS_PANDAS and HAS_SKLEARN:
    from benchmarks.external_baselines import greenhouse_cpu, greenhouse_gpu, microcosm_cpu, microcosm_gpu


class _CleanTabFMRegressor:
    """Row-independent stub regressor (zero cross-row leakage)."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> _CleanTabFMRegressor:
        del y
        self._n_feat = int(x.shape[1])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        self.last_batch_sizes = getattr(self, "last_batch_sizes", [])
        self.last_batch_sizes.append(int(arr.shape[0]))
        clean = np.nan_to_num(arr, nan=0.0)
        return 0.5 + 0.05 * np.mean(clean, axis=1)


class _LeakyTransductiveTabFMRegressor:
    """Adversarial stub whose row-0 output depends on test-batch mean (simulates cross-row leakage)."""

    def __init__(self) -> None:
        self.batch_sizes_seen: list[int] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> _LeakyTransductiveTabFMRegressor:
        del x, y
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        self.batch_sizes_seen.append(int(arr.shape[0]))
        clean = np.nan_to_num(arr, nan=0.0)
        row_base = 0.5 + 0.05 * np.mean(clean, axis=1)
        # Cross-row leakage: depends on batch mean when batch_size > 1!
        batch_mean = float(np.mean(clean)) if arr.shape[0] > 1 else 0.0
        return row_base + (0.25 * batch_mean if arr.shape[0] > 1 else 0.0)


class TestDataFetchAndRunnerV2Disjoint(unittest.TestCase):
    """Pure-Python / numpy-only tests that always run under `make test`."""

    def test_verify_microcosm_data_supports_v2_disjoint(self) -> None:
        info = data_fetch.verify_microcosm_data(protocol="v2_disjoint")
        self.assertTrue(info["ok"], info)
        self.assertEqual(info["protocol"], "v2_disjoint")
        self.assertEqual(
            set(info["datasets"].keys()),
            {"microcosm_algae_b1_2026_v2_disjoint", "microcosm_algae_b2_2026_v2_disjoint"},
        )
        for ds_info in info["datasets"].values():
            self.assertTrue(ds_info["ok"])
            self.assertGreaterEqual(ds_info["file_count"], 3)

    def test_runner_supports_v2_disjoint_protocol_and_protects_canonical_dir(self) -> None:
        parser = runner.build_arg_parser()
        ns = parser.parse_args(["--protocol", "v2_disjoint", "--mode", "standard", "--domain", "microcosm"])
        self.assertEqual(ns.protocol, "v2_disjoint")

        mc_methods = runner.resolve_suite_mode_methods("microcosm_cpu", mode="standard", protocol="v2_disjoint")
        mc_v2_methods = runner.resolve_suite_mode_methods("microcosm_cpu", mode="standard", protocol="v2")
        self.assertEqual(mc_methods, mc_v2_methods)
        self.assertIn("past_only_expert_equal_history", mc_methods)
        self.assertIn("expert_equal_history", mc_methods)

        # Smoke guard must refuse writing into canonical results_v2_control_disjoint/
        smoke_ns = parser.parse_args(
            [
                "--protocol",
                "v2_disjoint",
                "--mode",
                "smoke",
                "--domain",
                "microcosm",
                "--results-dir",
                str(runner.DEFAULT_V2_DISJOINT_RESULTS_DIR),
            ]
        )
        with self.assertRaises(ValueError):
            runner.run_benchmark(smoke_ns)

    def test_runner_greenhouse_data_prep_uses_v2_datasets_and_colab_tarball_excludes_disjoint(self) -> None:
        parser = runner.build_arg_parser()
        ns = parser.parse_args(
            [
                "--protocol",
                "v2_disjoint",
                "--mode",
                "smoke",
                "--domain",
                "greenhouse",
                "--dry-run",
            ]
        )
        captured: dict[str, Any] = {}

        def _fake_prep(**kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {
                "tier": "tier2_real_agc_staged",
                "ok": True,
                "data_root": "/tmp/fake_agc",
                "synthetic_smoke": False,
                "datasets": {},
            }

        with (
            mock.patch.object(runner, "prepare_greenhouse_data", side_effect=_fake_prep),
            mock.patch.object(
                runner, "_detect_gpu_available", return_value={"cuda": False, "mps": False, "device": "cpu"}
            ),
        ):
            runner.run_benchmark(ns)
        self.assertEqual(tuple(captured["datasets"]), data_fetch.GREENHOUSE_DATASETS_V2)

        # Verify colab_dispatch.build_code_tarball excludes results_v2_control_disjoint & smoke_results_v2_disjoint
        import tarfile

        with tempfile.TemporaryDirectory() as tmp:
            tgz = Path(tmp) / "code.tar.gz"
            colab_dispatch.build_code_tarball(tgz)
            with tarfile.open(tgz, "r:gz") as tf:
                names = tf.getnames()
            self.assertFalse(any("results_v2_control_disjoint" in n for n in names))
            self.assertFalse(any("smoke_results_v2_disjoint" in n for n in names))
            self.assertFalse(any("results_v2_control/" in n for n in names))


@unittest.skipUnless(HAS_PANDAS, "pandas required for core & aggregate tests")
class TestCoreV2DisjointAndGateFeasibility(unittest.TestCase):
    def test_protocol_metadata_and_legacy_annotations(self) -> None:
        self.assertIn("v2_disjoint", core.VALID_PROTOCOLS)
        self.assertTrue(core.is_v2_protocol("v2"))
        self.assertTrue(core.is_v2_protocol("v2_disjoint"))
        self.assertFalse(core.is_v2_protocol("v1"))

        self.assertEqual(core.schema_version_for("v2_disjoint"), core.RESULT_SCHEMA_VERSION_V3)
        self.assertEqual(core.default_results_dir("v2_disjoint"), core.DEFAULT_RESULTS_DIR_V2_DISJOINT)
        self.assertEqual(
            core.datasets_for_protocol("v2_disjoint", domain="microcosm"),
            ("microcosm_algae_b1_2026_v2_disjoint", "microcosm_algae_b2_2026_v2_disjoint"),
        )
        self.assertEqual(
            core.datasets_for_protocol("v2_disjoint", domain="all"),
            (
                "agc_cucumber_2018_v2",
                "agc_tomato_2019_v2",
                "microcosm_algae_b1_2026_v2_disjoint",
                "microcosm_algae_b2_2026_v2_disjoint",
            ),
        )
        disjoint_suites = core.suites_for_protocol("v2_disjoint")
        self.assertIn("microcosm.control.world_model@2", disjoint_suites)
        self.assertIn("ecology.control.cross_domain@2", disjoint_suites)
        self.assertEqual(
            disjoint_suites["microcosm.control.world_model@2"]["isolation_status"],
            "physically_well_disjoint",
        )

        # Legacy @1 microcosm v2 datasets & suites are explicitly marked legacy_leaked_ood
        self.assertEqual(
            core.DATASET_TASKS_V2["microcosm_algae_b1_2026_v2"]["isolation_status"],
            "legacy_leaked_ood",
        )
        self.assertEqual(
            core.DATASET_TASKS_V2["microcosm_algae_b2_2026_v2"]["isolation_status"],
            "legacy_leaked_ood",
        )
        self.assertEqual(
            core.SUITES_V2["microcosm.control.world_model@1"]["isolation_status"],
            "legacy_leaked_ood",
        )
        self.assertTrue(core.is_v2_dataset("microcosm_algae_b1_2026_v2_disjoint"))
        self.assertEqual(
            core.suite_info("microcosm.control.world_model@2")["datasets"],
            core.MICROCOSM_DATASETS_V2_DISJOINT,
        )

    def test_evaluate_gate_feasibility_boundaries(self) -> None:
        # Exact boundary pass: 0.70 probes, 0.70 active_control, 0.05 violation -> Gate-Feasible
        ok = core.evaluate_gate_feasibility(
            {"pass_rate": 0.70, "active_control_total": 10, "active_control_pass_rate": 0.70},
            {"mean_violation_rate": 0.02, "max_violation_rate": 0.05},
        )
        self.assertTrue(ok["gate_feasible"])
        self.assertEqual(ok["gate_status"], "Gate-Feasible")
        self.assertEqual(ok["gate_reasons"], [])

        # High total probes (0.80) but low active_control (0.50) -> Infeasible (invariance inflation blocked!)
        invar_inflated = core.evaluate_gate_feasibility(
            {"pass_rate": 0.80, "active_control_total": 10, "active_control_pass_rate": 0.50},
            {"mean_violation_rate": 0.0, "max_violation_rate": 0.0},
        )
        self.assertFalse(invar_inflated["gate_feasible"])
        self.assertEqual(invar_inflated["gate_status"], "Infeasible")
        self.assertTrue(any("active_control_pass_rate" in r for r in invar_inflated["gate_reasons"]))

        # Per-task active_control zero-collapse -> Infeasible even if aggregate >= 0.70
        zero_collapse = core.evaluate_gate_feasibility(
            {
                "pass_rate": 0.85,
                "active_control_total": 20,
                "active_control_pass_rate": 0.75,
                "active_control_zero_collapse_tasks": 1,
            },
            {"mean_violation_rate": 0.0, "max_violation_rate": 0.0},
        )
        self.assertFalse(zero_collapse["gate_feasible"])
        self.assertTrue(any("zero_collapse" in r for r in zero_collapse["gate_reasons"]))

        # Pre-clip diagnostic violation > 0.05 -> Infeasible
        bad_viol = core.evaluate_gate_feasibility(
            {"pass_rate": 0.95, "active_control_total": 10, "active_control_pass_rate": 0.90},
            {"mean_violation_rate": 0.03, "max_violation_rate": 0.06},
        )
        self.assertFalse(bad_viol["gate_feasible"])
        self.assertTrue(any("pre_clip_violation_rate" in r for r in bad_viol["gate_reasons"]))

        # Missing probes -> Infeasible
        no_probes = core.evaluate_gate_feasibility(None, {"mean_violation_rate": 0.0})
        self.assertFalse(no_probes["gate_feasible"])
        self.assertIn("probes_missing", no_probes["gate_reasons"])

    def test_aggregate_probe_summary_propagates_and_recovers_active_control(self) -> None:
        # Case 1: New summarize_probes() output with explicit active_control_* fields
        t_new = {
            "probes": {
                "summary": {
                    "evaluated": 16,
                    "passed_count": 14,
                    "failed_count": 2,
                    "skipped_count": 0,
                    "probe_passed": False,
                    "probe_pass_rate": 0.875,
                    "active_control_passed": 9,
                    "active_control_total": 11,
                    "active_control_pass_rate": 0.8182,
                    "failed_probes": ["temp_to_synwsp", "temp_to_chlre"],
                },
                "probes": [],
            }
        }
        # Case 2: Legacy Dec 16 JSON lacking summary.active_control_* but having expected_sign in probes[]
        t_legacy = {
            "probes": {
                "summary": {
                    "evaluated": 4,
                    "passed_count": 3,
                    "failed_count": 1,
                    "skipped_count": 0,
                    "probe_passed": False,
                    "probe_pass_rate": 0.75,
                    "failed_probes": ["dilution_to_synwsp"],
                },
                "probes": [
                    {"name": "p_invar_1", "expected_sign": 0, "status": "passed", "passed": True},
                    {"name": "p_invar_2", "expected_sign": 0, "status": "passed", "passed": True},
                    {"name": "p_ctrl_1", "expected_sign": -1, "status": "passed", "passed": True},
                    {"name": "p_ctrl_2", "expected_sign": -1, "status": "failed", "passed": False},
                    {"name": "p_skip", "expected_sign": 1, "status": "skipped_empty", "passed": None},
                ],
            }
        }
        agg_core = core._aggregate_probe_summary([t_new, t_legacy])
        assert agg_core is not None
        self.assertEqual(agg_core["evaluated"], 20)
        self.assertEqual(agg_core["passed"], 17)
        self.assertEqual(agg_core["active_control_passed"], 10)  # 9 + 1
        self.assertEqual(agg_core["active_control_total"], 13)  # 11 + 2
        self.assertAlmostEqual(agg_core["active_control_pass_rate"], round(10 / 13, 4), places=4)

        agg_mod = aggregate._aggregate_probes_from_tasks([t_new, t_legacy])
        assert agg_mod is not None
        self.assertEqual(agg_mod["active_control_passed"], 10)
        self.assertEqual(agg_mod["active_control_total"], 13)
        self.assertAlmostEqual(agg_mod["active_control_pass_rate"], round(10 / 13, 4), places=4)

    def test_end_to_end_v2_disjoint_builtin_and_gate_feasible_leaderboard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "results_v2_control_disjoint"
            for ds in core.MICROCOSM_DATASETS_V2_DISJOINT:
                p_exp = core.evaluate_dataset(
                    ds,
                    "expert_equal_history",
                    method="expert_equal_history",
                    regime="R2_static",
                    hardware="cpu",
                    results_dir=res_dir,
                    protocol="v2_disjoint",
                    probe_sample_size=16,
                    checkpoint_tasks=False,
                )
                self.assertEqual(p_exp["status"], "ok")
                self.assertEqual(p_exp["schema"], core.RESULT_SCHEMA_VERSION_V3)
                self.assertEqual(p_exp["protocol"], "v2_disjoint")
                self.assertEqual(p_exp["isolation_status"], "physically_well_disjoint")
                pr_all = p_exp["probe_summary"]["all"]
                self.assertGreater(pr_all["active_control_total"], 0)
                self.assertAlmostEqual(pr_all["active_control_pass_rate"], 1.0, places=4)
                self.assertTrue(p_exp["gate_feasibility"]["all"]["gate_feasible"])

                p_naive = core.evaluate_dataset(
                    ds,
                    "naive",
                    method="naive",
                    regime="R1_cal_fit",
                    hardware="cpu",
                    results_dir=res_dir,
                    protocol="v2_disjoint",
                    probe_sample_size=16,
                    checkpoint_tasks=False,
                )
                self.assertEqual(p_naive["status"], "ok")
                self.assertEqual(p_naive["probe_summary"]["all"]["active_control_passed"], 0)
                self.assertFalse(p_naive["gate_feasibility"]["all"]["gate_feasible"])

                # Also create a synthetic R3_online feasible entry to verify TTA tagging in markdown
                fake_online = json.loads(json.dumps(p_exp))
                fake_online["method"] = "Fake_Online_Feasible"
                fake_online["regime"] = "R3_online"
                fake_online["track"] = core.TRACK_R3_ONLINE
                core.save_result_json(core.result_path(ds, "Fake_Online_Feasible", res_dir), fake_online)

            # Auto-detect must resolve v2_disjoint
            self.assertEqual(aggregate.detect_protocol(res_dir, "auto"), "v2_disjoint")
            summary = aggregate.build_summary(res_dir, protocol="auto")
            self.assertEqual(summary["protocol"], "v2_disjoint")
            self.assertEqual(summary["isolation_status"], "physically_well_disjoint")

            mc_suite = summary["suites"]["microcosm.control.world_model@2"]
            self.assertEqual(mc_suite["isolation_status"], "physically_well_disjoint")
            gf_names = [r["method"] for r in mc_suite["gate_feasible_methods"]]
            self.assertIn("expert_equal_history", gf_names)
            self.assertIn("Fake_Online_Feasible", gf_names)
            self.assertNotIn("naive", gf_names)

            md = aggregate.render_markdown(summary)
            self.assertIn("microcosm.control.world_model@2", md)
            self.assertIn("Gate-Feasible Leaderboard", md)
            self.assertIn("Active Ctrl", md)
            self.assertIn("Gate Status", md)
            self.assertIn("`R3_online` *(TTA)*", md)
            self.assertNotIn("LEGACY `@1` MICROCOSM SPLIT", md)

            # Verify legacy @1 v2 markdown emits legacy_leaked_ood warning banner
            legacy_summary = {
                **summary,
                "protocol": "v2",
                "isolation_status": "legacy_leaked_ood",
            }
            legacy_md = aggregate.render_markdown(legacy_summary)
            self.assertIn("LEGACY `@1` MICROCOSM SPLIT", legacy_md)
            self.assertIn("legacy_leaked_ood", legacy_md)

    def test_multiseed_probe_and_active_control_aggregation_preserves_exact_mean(self) -> None:
        # Seeds (7/10, 7/10, 6/10) -> true mean 0.6667 < 0.70 must stay Infeasible (not rounded to 7/10 = 0.70!)
        def _mk_seed(ac_passed: int, ac_total: int, total_passed: int, total_eval: int) -> dict[str, Any]:
            return {
                "status": "ok",
                "score": 0.30,
                "coverage": 1.0,
                "clipped": 0,
                "fit_seconds": 0.1,
                "wall_seconds": 0.2,
                "horizons": {"1": 0.30},
                "targets": {"y": 0.30},
                "rmse": {"y": {"1": 0.5}},
                "baseline_rmse": {"y": {"1": 0.7}},
                "cells": [
                    {
                        "target": "y",
                        "horizon": 1,
                        "rmse": 0.5,
                        "baseline_rmse": 0.7,
                        "skill": 0.3,
                        "objective": 0.3,
                        "coverage": 1.0,
                    }
                ],
                "probes": {
                    "summary": {
                        "evaluated": total_eval,
                        "passed_count": total_passed,
                        "failed_count": total_eval - total_passed,
                        "skipped_count": 0,
                        "probe_passed": total_passed == total_eval,
                        "probe_pass_rate": round(total_passed / total_eval, 4),
                        "active_control_passed": ac_passed,
                        "active_control_total": ac_total,
                        "active_control_pass_rate": round(ac_passed / ac_total, 4),
                        "failed_probes": [],
                    },
                    "probes": [],
                },
            }

        merged_borderline = core._merge_multiseed_task_results(
            {0: _mk_seed(7, 10, 11, 14), 1: _mk_seed(7, 10, 11, 14), 2: _mk_seed(6, 10, 10, 14)}
        )
        self.assertAlmostEqual(merged_borderline["probes"]["summary"]["active_control_pass_rate"], 0.6667, places=4)
        agg = core._aggregate_probe_summary([merged_borderline])
        assert agg is not None
        self.assertAlmostEqual(agg["active_control_pass_rate"], 0.6667, places=4)
        self.assertEqual(agg["active_control_zero_collapse_tasks"], 0)
        gate = core.evaluate_gate_feasibility(agg, {"mean_violation_rate": 0.0, "max_violation_rate": 0.0})
        self.assertFalse(gate["gate_feasible"])
        self.assertTrue(any("active_control_pass_rate" in r for r in gate["gate_reasons"]))

        # Seeds (0/4, 3/4, 3/4) -> mean 0.50 must NOT trigger false zero-collapse from seed 0 alone
        merged_non_collapse = core._merge_multiseed_task_results(
            {0: _mk_seed(0, 4, 1, 5), 1: _mk_seed(3, 4, 4, 5), 2: _mk_seed(3, 4, 4, 5)}
        )
        agg_nc = aggregate._aggregate_probes_from_tasks([merged_non_collapse])
        assert agg_nc is not None
        self.assertAlmostEqual(agg_nc["active_control_pass_rate"], 0.5, places=4)
        self.assertEqual(agg_nc["active_control_zero_collapse_tasks"], 0)

        # Rate-only summary without counts still propagates and renders cleanly
        rate_only = {
            "probes": {
                "summary": {
                    "evaluated": 5,
                    "passed_count": 4,
                    "failed_count": 1,
                    "skipped_count": 0,
                    "probe_pass_rate": 0.80,
                    "active_control_pass_rate": 0.55,
                }
            }
        }
        agg_ro = core._aggregate_probe_summary([rate_only])
        assert agg_ro is not None
        self.assertAlmostEqual(agg_ro["active_control_pass_rate"], 0.55, places=4)
        self.assertEqual(aggregate._fmt_active_control_cell(agg_ro), "55%")

        # _fmt_viol_cell surfaces max violation when mean <= 5% but max > 5%
        self.assertEqual(
            aggregate._fmt_viol_cell({"mean_violation_rate": 0.012, "max_violation_rate": 0.085}),
            "1.20% (max 8.50%)",
        )
        self.assertEqual(
            aggregate._fmt_viol_cell({"mean_violation_rate": 0.0005, "max_violation_rate": 0.0024}),
            "0.05%",
        )

    def test_cross_protocol_contamination_blocked_and_dynamic_suite_v2_disjoint(self) -> None:
        # Legacy @1 microcosm dataset must NOT run under v2_disjoint
        with self.assertRaises(ValueError):
            core.assert_dataset_protocol_compatible("microcosm_algae_b1_2026_v2", "v2_disjoint")
        # @2 disjoint dataset must NOT silently downgrade to v1 or legacy v2
        with self.assertRaises(ValueError):
            core.assert_dataset_protocol_compatible("microcosm_algae_b1_2026_v2_disjoint", "v1")
        with self.assertRaises(ValueError):
            core.assert_dataset_protocol_compatible("microcosm_algae_b1_2026_v2_disjoint", "v2")
        # Greenhouse v2 dataset works for v2 & v2_disjoint, rejected for v1
        self.assertEqual(core.assert_dataset_protocol_compatible("agc_cucumber_2018_v2", "v2_disjoint"), "v2_disjoint")
        with self.assertRaises(ValueError):
            core.assert_dataset_protocol_compatible("agc_cucumber_2018_v2", "v1")

        # Dynamic suite_info resolves @2 5-domain suite to protocol='v2_disjoint'
        s5 = core.suite_info("ecology.world_model.5domain@2")
        self.assertEqual(s5["protocol"], "v2_disjoint")

        # detect_protocol resolves greenhouse-only v2_disjoint dir cleanly
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "custom_dir"
            core.save_result_json(
                d / "agc_cucumber_2018_v2" / "naive.json",
                {"protocol": "v2_disjoint", "schema": core.RESULT_SCHEMA_VERSION_V3, "status": "ok"},
            )
            self.assertEqual(aggregate.detect_protocol(d, "auto"), "v2_disjoint")

        # plot_benchmarks resolves @2 suite and propagates active_control & gate_feasible
        import importlib

        if importlib.util.find_spec("matplotlib") is None:
            import types

            fake_mpl = types.ModuleType("matplotlib")
            fake_mpl.use = lambda *a, **k: None
            fake_mpl.rcParams = {}
            fake_fm = types.ModuleType("matplotlib.font_manager")
            fake_fm.fontManager = types.SimpleNamespace(ttflist=[])
            fake_lines = types.ModuleType("matplotlib.lines")
            fake_patches = types.ModuleType("matplotlib.patches")
            fake_pyplot = types.ModuleType("matplotlib.pyplot")
            fake_pyplot.Axes = object
            stubs = {
                "matplotlib": fake_mpl,
                "matplotlib.font_manager": fake_fm,
                "matplotlib.lines": fake_lines,
                "matplotlib.patches": fake_patches,
                "matplotlib.pyplot": fake_pyplot,
            }
            with mock.patch.dict(sys.modules, stubs):
                spec = importlib.util.spec_from_file_location(
                    "_plot_bench_disjoint_test",
                    REPO_ROOT / "benchmarks" / "external_baselines" / "plot_benchmarks.py",
                )
                assert spec and spec.loader
                pb = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(pb)
        else:
            from benchmarks.external_baselines import plot_benchmarks as pb

        mock_summary = {
            "protocol": "v2_disjoint",
            "suites": {
                "microcosm.control.world_model@2": {
                    "datasets": ["microcosm_algae_b1_2026_v2_disjoint", "microcosm_algae_b2_2026_v2_disjoint"],
                    "methods": [
                        {
                            "method": "Pooled_Ridge",
                            "regime": "R2_static",
                            "track": core.TRACK_R2_SCRATCH,
                            "all_mean": 0.2833,
                            "probe_pass_rate": 0.9444,
                            "active_control_pass_rate": 0.9206,
                            "gate_feasible": True,
                            "diagnostic_violation_rate": 0.0,
                        }
                    ],
                }
            },
        }
        self.assertEqual(pb._resolve_microcosm_v2_suite_id(mock_summary), "microcosm.control.world_model@2")
        rows, _, _, _ = pb._collect_v2_domain_rows(mock_summary, "microcosm.control.world_model@2", split="all")
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["active_control_pass_rate"], 0.9206, places=4)
        self.assertTrue(rows[0]["gate_feasible"])

    def test_multiseed_probe_count_aggregation_has_no_rounding_drift(self) -> None:
        """Multi-seed probe count totals must derive from exact weighted_passed, not sum of per-task rounded ints."""
        # 6 tasks each with 10 evaluated / 10 active probes where 3-seed average is 3.6667/10 (rounds per-task to 4).
        # Sum of per-task rounded ints = 24/60 (40%), whereas exact sum = 22.0/60 (36.67%) -> must emit 22/60!
        tasks = [
            {
                "probes": {
                    "summary": {
                        "evaluated": 10,
                        "passed_count": 4,
                        "failed_count": 6,
                        "skipped_count": 0,
                        "probe_pass_rate": 0.3667,
                        "probe_passed": False,
                        "active_control_total": 10,
                        "active_control_passed": 4,
                        "active_control_pass_rate": 0.3667,
                    }
                }
            }
            for _ in range(6)
        ]
        agg = core._aggregate_probe_summary(tasks)
        assert agg is not None
        self.assertEqual(agg["evaluated"], 60)
        self.assertEqual(agg["passed"], 22)
        self.assertEqual(agg["failed"], 38)
        self.assertAlmostEqual(agg["pass_rate"], 22.0 / 60.0, places=3)
        self.assertEqual(agg["active_control_total"], 60)
        self.assertEqual(agg["active_control_passed"], 22)
        self.assertAlmostEqual(agg["active_control_pass_rate"], 22.0 / 60.0, places=3)
        self.assertFalse(agg["all_passed"])

        # Fractional near-perfect multi-seed average (9.6667/10 -> rounds to 10) must NOT flip all_passed=True.
        near_all = [
            {
                "probes": {
                    "summary": {
                        "evaluated": 10,
                        "passed_count": 10,
                        "failed_count": 0,
                        "skipped_count": 0,
                        "probe_pass_rate": 0.9667,
                        "probe_passed": False,
                        "active_control_total": 10,
                        "active_control_passed": 10,
                        "active_control_pass_rate": 0.9667,
                    }
                }
            }
        ]
        agg_near = core._aggregate_probe_summary(near_all)
        assert agg_near is not None
        self.assertEqual(agg_near["passed"], 10)
        self.assertFalse(agg_near["all_passed"])


@unittest.skipUnless(HAS_PANDAS and HAS_SKLEARN, "pandas + scikit-learn required for TabFM guard tests")
class TestTabFMBatchIndependenceGuards(unittest.TestCase):
    """Verify P2-1: verify_batch_independence wired into TabPFNv2, TabICLv2 (microcosm & greenhouse)."""

    def _make_microcosm_fit_and_batch(self) -> tuple[Any, Any, dict[str, Any]]:
        bench = core.open_bench("microcosm.b1.control@2")
        from ecogym.episodes.judge import predictor_spec, stage_stream

        stream, data = stage_stream(bench, core.ALLOWED_STAGE)
        spec = predictor_spec(bench)
        batch = core.CausalBatch(bench, stream, data, spec, regime="R2_static")
        fit_df = batch.fit_frame()
        return fit_df, batch, spec

    def test_microcosm_tabpfn_v2_and_tabicl_v2_clean_vs_leaky_fallback(self) -> None:
        fit_df, batch, spec = self._make_microcosm_fit_and_batch()
        sub_batch = batch.select_origins(list(range(min(12, batch.n_origins))))
        fit_future = batch.fit_future_dict()

        # 1) TabPFNv2_Pooled — clean independent model keeps batched execution & records passed=True
        clean_models: list[_CleanTabFMRegressor] = []

        def _make_clean_pfn(_dev: str, seed: int = 42) -> tuple[Any, str]:
            del seed
            m = _CleanTabFMRegressor()
            clean_models.append(m)
            return m, "cpu"

        with mock.patch.object(microcosm_gpu, "_make_tabpfn_v2_regressor", side_effect=_make_clean_pfn):
            pred_clean = microcosm_gpu.TabPFNv2PooledPredictor(spec, device="cpu", seed=0)
            pred_clean.fit(fit_df, future=fit_future)
            out_clean = pred_clean.predict_causal(sub_batch)
            self.assertTrue(pred_clean.runtime_meta["batch_independence_passed"])
            self.assertAlmostEqual(pred_clean.runtime_meta["batch_independence_max_diff"], 0.0, places=9)
            self.assertGreater(pred_clean.runtime_meta["effective_batch_size"], 1)
            for t in spec["targets"]:
                self.assertEqual(out_clean[t].shape, (sub_batch.n_origins, len(spec["horizons"])))

        # 2) TabPFNv2_Pooled — leaky transductive model triggers guard, forces batch_size=1, matches single-row oracle!
        leaky_models: list[_LeakyTransductiveTabFMRegressor] = []

        def _make_leaky_pfn(_dev: str, seed: int = 42) -> tuple[Any, str]:
            del seed
            m = _LeakyTransductiveTabFMRegressor()
            leaky_models.append(m)
            return m, "cpu"

        with mock.patch.object(microcosm_gpu, "_make_tabpfn_v2_regressor", side_effect=_make_leaky_pfn):
            pred_leaky = microcosm_gpu.TabPFNv2PooledPredictor(spec, device="cpu", seed=0)
            pred_leaky.fit(fit_df, future=fit_future)
            out_leaky = pred_leaky.predict_causal(sub_batch)
            self.assertFalse(pred_leaky.runtime_meta["batch_independence_passed"])
            self.assertGreater(pred_leaky.runtime_meta["batch_independence_max_diff"], 1e-5)
            self.assertEqual(pred_leaky.runtime_meta["effective_batch_size"], 1)
            # Every post-guard inference call must have batch_size == 1 -> identical to clean single-row oracle!
            for t in spec["targets"]:
                np.testing.assert_allclose(out_leaky[t], out_clean[t], atol=1e-9)

        # 3) TabICLv2_Pooled — leaky transductive model triggers guard and forces batch_size=1
        with mock.patch.object(
            microcosm_gpu.TabICLv2PooledPredictor,
            "_make_model",
            side_effect=lambda seed_offset=0: (_LeakyTransductiveTabFMRegressor(), "cpu"),
        ):
            pred_icl = microcosm_gpu.TabICLv2PooledPredictor(spec, device="cpu", seed=0)
            pred_icl.fit(fit_df, future=fit_future)
            out_icl = pred_icl.predict_causal(sub_batch)
            self.assertFalse(pred_icl.runtime_meta["batch_independence_passed"])
            self.assertEqual(pred_icl.runtime_meta["effective_batch_size"], 1)
            for t in spec["targets"]:
                np.testing.assert_allclose(out_icl[t], out_clean[t], atol=1e-9)

        # 4) TabICLv2_Pooled — clean model passes batch guard
        with mock.patch.object(
            microcosm_gpu.TabICLv2PooledPredictor,
            "_make_model",
            side_effect=lambda seed_offset=0: (_CleanTabFMRegressor(), "cpu"),
        ):
            pred_icl_ok = microcosm_gpu.TabICLv2PooledPredictor(spec, device="cpu", seed=0)
            pred_icl_ok.fit(fit_df, future=fit_future)
            pred_icl_ok.predict_causal(sub_batch)
            self.assertTrue(pred_icl_ok.runtime_meta["batch_independence_passed"])
            self.assertAlmostEqual(pred_icl_ok.runtime_meta["batch_independence_max_diff"], 0.0, places=9)

    def test_greenhouse_tabicl_v2_anomaly_and_control_clean_vs_leaky_fallback(self) -> None:
        from ecogym.data.frame import Frame
        from ecogym.data.spec import ColumnSpec
        from ecogym.episodes.judge import predictor_spec, stage_stream
        from ecogym.evaluation.harness import Bench
        from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec

        n_hours = 480
        rng = np.random.default_rng(17)
        t = np.arange(n_hours, dtype=np.int64)
        diurnal = np.sin(2.0 * np.pi * t / 24.0)
        heat = 20.0 + 2.0 * diurnal + rng.normal(0.0, 0.3, n_hours)
        tair = 21.0 + 2.2 * diurnal + 0.5 * (heat - 20.0) + rng.normal(0.0, 0.1, n_hours)
        frame = Frame.build(
            "syn_gh_tabfm",
            "1h",
            [("EP0", t, {"air_temperature": tair, "heating_setpoint": heat})],
            {
                "air_temperature": ColumnSpec("air_temperature", "state", "C"),
                "heating_setpoint": ColumnSpec("heating_setpoint", "action", "C"),
            },
        )
        task = TaskSpec(
            id="syn.gh.tabfm@1",
            title="Synthetic GH TabFM batch guard test",
            dataset="syn_gh_tabfm",
            episodes=("EP0",),
            targets=(Target("air_temperature", weight=1.0, lo=0.0, hi=50.0),),
            horizons=(1, 6),
            history_steps=24,
            history_scope="causal",
            exogenous_roles=("action",),
            fill_age={"action": 0},
            min_coverage=0.2,
            block_steps=24,
            season_steps=24,
            periods=(),
            baselines=("persistence", "seasonal"),
            tie_tolerance=1e-12,
            known_future_roles=("action",),
            protocol=ProtocolSpec(
                kind="four_stage",
                train_fraction=0.5,
                feedback_fraction=0.2,
                development_fraction=0.3,
                feedback_gap=0,
                embargo=0,
                calibration_percent=60,
                min_fit_origins=24,
                min_fit_blocks=2,
                min_uq_rows=24,
                min_uq_blocks=2,
            ),
            gates=GateSpec(min_blocks=2, min_starts=2),
        )
        bench = Bench(task, frame, optimization=["EP0"])
        stream, data = stage_stream(bench, core.ALLOWED_STAGE)
        spec = predictor_spec(bench)
        batch = core.CausalBatch(bench, stream, data, spec, regime="R2_static")
        sub_batch = batch.select_origins(list(range(min(10, batch.n_origins))))
        fit_df = batch.fit_frame()
        fit_future = batch.fit_future_dict()

        for use_kf in (False, True):
            with self.subTest(use_known_future=use_kf):
                with mock.patch.object(
                    greenhouse_gpu.TabICLv2AnomalyPredictor,
                    "_make_regressor",
                    side_effect=lambda seed_offset=0: _CleanTabFMRegressor(),
                ):
                    pred_ok = greenhouse_gpu.TabICLv2AnomalyPredictor(
                        spec, device="cpu", seed=0, use_known_future=use_kf
                    )
                    pred_ok.fit(fit_df, future=fit_future if use_kf else None)
                    out_ok = pred_ok.predict_causal(sub_batch)
                    self.assertTrue(pred_ok.runtime_meta["batch_independence_passed"])
                    self.assertAlmostEqual(pred_ok.runtime_meta["batch_independence_max_diff"], 0.0, places=9)
                    self.assertGreater(pred_ok.runtime_meta["effective_batch_size"], 1)

                with mock.patch.object(
                    greenhouse_gpu.TabICLv2AnomalyPredictor,
                    "_make_regressor",
                    side_effect=lambda seed_offset=0: _LeakyTransductiveTabFMRegressor(),
                ):
                    pred_bad = greenhouse_gpu.TabICLv2AnomalyPredictor(
                        spec, device="cpu", seed=0, use_known_future=use_kf
                    )
                    pred_bad.fit(fit_df, future=fit_future if use_kf else None)
                    out_bad = pred_bad.predict_causal(sub_batch)
                    self.assertFalse(pred_bad.runtime_meta["batch_independence_passed"])
                    self.assertGreater(pred_bad.runtime_meta["batch_independence_max_diff"], 1e-5)
                    self.assertEqual(pred_bad.runtime_meta["effective_batch_size"], 1)
                    np.testing.assert_allclose(
                        out_bad["air_temperature"], out_ok["air_temperature"], atol=1e-9
                    )
                    # Calling predict_causal again (e.g. counterfactual probe) reuses cached guard verdict
                    # without re-running batch-size-2 verification forward passes.
                    first_model = next(iter(pred_bad.models_.values()))
                    n_calls_before = len(first_model.batch_sizes_seen)
                    _ = pred_bad.predict_causal(sub_batch)
                    new_batch_sizes = first_model.batch_sizes_seen[n_calls_before:]
                    self.assertTrue(all(bs == 1 for bs in new_batch_sizes), new_batch_sizes)

    def test_tabfm_guard_all_nan_row0_online_step_and_microcosm_cli_protocol_lock(self) -> None:
        # 1) All-NaN row 0 must be skipped by _select_tabfm_guard_pair
        x_nan0 = np.array(
            [
                [np.nan, np.nan, np.nan],
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
            ],
            dtype=np.float32,
        )
        pair = microcosm_gpu._select_tabfm_guard_pair(x_nan0, metas=[(0, 0), (1, 0), (2, 0)])
        self.assertEqual(len(pair), 2)
        self.assertTrue(np.all(np.isfinite(pair[0])))
        self.assertTrue(np.all(np.isfinite(pair[1])))

        # 2) TabICLv2OnlinePredictor guards forecast_step AND caches guard across repeated predict_probe_causal calls
        fit_df, batch, spec = self._make_microcosm_fit_and_batch()
        sub_batch = batch.select_origins(list(range(min(4, batch.n_origins))))
        fit_future = batch.fit_future_dict()

        leaky_online_models: list[_LeakyTransductiveTabFMRegressor] = []

        def _make_leaky_online(seed_offset: int = 0) -> tuple[Any, str]:
            del seed_offset
            m = _LeakyTransductiveTabFMRegressor()
            leaky_online_models.append(m)
            return m, "cpu"

        with mock.patch.object(
            microcosm_gpu.TabICLv2OnlinePredictor,
            "_make_model",
            side_effect=_make_leaky_online,
        ):
            pred_onl = microcosm_gpu.TabICLv2OnlinePredictor(spec, device="cpu", seed=0)
            pred_onl.fit(fit_df, future=fit_future)
            # Trigger forecast_step on the first real model_selection well row (non-barrier, multi-species)
            _, first_ts, h0 = next(batch.iter_origins(lookback=1))
            first_row = {col: float(h0.iloc[-1][col]) for col in h0.columns}
            first_fut = batch.future_frame(0)
            _ = pred_onl.forecast_step(first_ts, first_row, future=first_fut)
            self.assertFalse(pred_onl.runtime_meta["batch_independence_passed"])
            self.assertEqual(pred_onl.runtime_meta["effective_batch_size"], 1)

            # Subsequent predict_probe_causal calls MUST reuse cached guard (only bs==1 calls, zero bs==2 re-checks!)
            m_h1 = pred_onl.models[spec["horizons"][0]]
            calls_before = len(m_h1.batch_sizes_seen)
            _ = pred_onl.predict_probe_causal(sub_batch)
            _ = pred_onl.predict_probe_causal(sub_batch)
            probe_bs = m_h1.batch_sizes_seen[calls_before:]
            self.assertGreater(len(probe_bs), 0)
            self.assertTrue(all(bs == 1 for bs in probe_bs), probe_bs)

            # Online well refit (_fit_from_buffer) creates fresh model instances but MUST reuse the
            # verified guard verdict for the same backend config (zero extra bs==2 checks on refit!).
            import pandas as pd

            pred_onl._fit_from_buffer()
            m_h1_refit = pred_onl.models[spec["horizons"][0]]
            self.assertIsNot(m_h1_refit, m_h1)
            _ = pred_onl.forecast_step(first_ts + pd.Timedelta(days=1), first_row, future=first_fut)
            self.assertGreater(len(m_h1_refit.batch_sizes_seen), 0)
            self.assertTrue(all(bs == 1 for bs in m_h1_refit.batch_sizes_seen), m_h1_refit.batch_sizes_seen)

        # 3) CLI rejects incompatible dataset vs protocol (blocks @1 dataset under --protocol v2_disjoint)
        rc_bad = microcosm_cpu.main(["--protocol", "v2_disjoint", "--datasets", "microcosm_algae_b1_2026_v2"])
        self.assertEqual(rc_bad, 2)
        rc_bad_gpu = microcosm_gpu.main(["--protocol", "v2_disjoint", "--datasets", "microcosm_algae_b1_2026_v2"])
        self.assertEqual(rc_bad_gpu, 2)

    def test_online_catboost_single_row_thread_count_and_fallback(self) -> None:
        """OnlineCatBoostRefitPredictor.forecast_step passes thread_count=1 and falls back cleanly on TypeError."""
        import pandas as pd

        class _ThreadCountStub:
            def __init__(self) -> None:
                self.seen_thread_counts: list[int] = []

            def predict(self, x: np.ndarray, *, thread_count: int = -1) -> np.ndarray:
                self.seen_thread_counts.append(int(thread_count))
                return np.full((np.asarray(x).shape[0],), 0.25, dtype=np.float64)

        class _NoThreadCountStub:
            def __init__(self) -> None:
                self.calls = 0

            def predict(self, x: np.ndarray) -> np.ndarray:
                self.calls += 1
                return np.full((np.asarray(x).shape[0],), -0.5, dtype=np.float64)

        spec = {
            "targets": ["air_temperature"],
            "horizons": [1, 6],
            "exog": ["heating_setpoint"],
            "known_future": ["heating_setpoint"],
            "future_pairings": {"heating_setpoint": "heating_setpoint"},
        }
        pred = greenhouse_cpu.OnlineCatBoostRefitPredictor(spec, use_known_future=True, refit_every=9999)
        idx = pd.date_range("2025-01-01", periods=10, freq="h", tz="UTC")
        fit_df = pd.DataFrame(
            {
                "air_temperature": np.linspace(18.0, 22.0, 10),
                "heating_setpoint": np.linspace(19.0, 21.0, 10),
            },
            index=idx,
        )
        pred.live_exog_ = ["heating_setpoint"]
        pred.known_future_cols_ = []
        pred.target_medians_ = {"air_temperature": 20.0}
        pred.buffer_ = greenhouse_cpu._OnlineCausalHistoryBuffer(
            fit_df,
            ewma_targets=pred.targets,
            ewma_horizons=pred.horizons,
            alpha=greenhouse_cpu.EWMA_DIURNAL_ALPHA,
            future_dict=None,
            future_pairings=pred.future_pairings,
            max_h=max(pred.horizons),
        )
        stub_tc = _ThreadCountStub()
        stub_plain = _NoThreadCountStub()
        pred.models_ = {
            ("air_temperature", 1): stub_tc,
            ("air_temperature", 6): stub_plain,
        }

        out = pred.forecast_step(
            idx[-1] + pd.Timedelta(hours=1),
            {"air_temperature": 21.0, "heating_setpoint": 20.5},
            future=None,
        )
        self.assertEqual(stub_tc.seen_thread_counts, [1])
        self.assertEqual(stub_plain.calls, 1)
        self.assertEqual(len(out["air_temperature"]), 2)
        self.assertTrue(all(np.isfinite(v) for v in out["air_temperature"]))

        # Also verify OnlineCatBoostRefitPredictor.predict_probe_causal passes thread_count=1 for 1-origin batch
        # and microcosm _TargetCenteredRegressor.predict uses thread_count=1 for small batches.
        stub_tc_probe = _ThreadCountStub()
        stub_plain_probe = _NoThreadCountStub()
        pred.models_ = {
            ("air_temperature", 1): stub_tc_probe,
            ("air_temperature", 6): stub_plain_probe,
        }
        cur_src = pred.buffer_.source(np.array([pred.buffer_.size - 1], dtype=np.int64))
        cur_src.n_origins = 1  # type: ignore[attr-defined]
        p_out = pred.predict_probe_causal(cur_src)
        self.assertEqual(stub_tc_probe.seen_thread_counts, [1])
        self.assertEqual(stub_plain_probe.calls, 1)
        self.assertEqual(p_out["air_temperature"].shape, (1, 2))

        tcr_tc = microcosm_cpu._TargetCenteredRegressor(_ThreadCountStub())
        tcr_tc._y_mean = 1.5
        tcr_res = tcr_tc.predict(np.zeros((4, 3), dtype=np.float64))
        self.assertEqual(tcr_tc.estimator.seen_thread_counts, [1])
        self.assertTrue(np.allclose(tcr_res, 1.75))

        tcr_plain = microcosm_cpu._TargetCenteredRegressor(_NoThreadCountStub())
        tcr_plain._y_mean = 1.5
        tcr_plain_res = tcr_plain.predict(np.zeros((4, 3), dtype=np.float64))
        self.assertEqual(tcr_plain.estimator.calls, 1)
        self.assertTrue(np.allclose(tcr_plain_res, 1.0))

        # Verify OnlineExtraTreesRefitPredictor.predict_probe_causal uses the fast path for 1-origin batches.
        et_pred = greenhouse_cpu.OnlineExtraTreesRefitPredictor(spec, use_known_future=True, refit_every=9999)
        et_pred.live_exog_ = ["heating_setpoint"]
        et_pred.known_future_cols_ = []
        et_pred.target_medians_ = {"air_temperature": 20.0}
        et_pred.buffer_ = pred.buffer_
        class _PassThroughPrep:
            def transform(self, x: np.ndarray) -> np.ndarray:
                return np.asarray(x, dtype=np.float64)

        class _NoBatchPredictET:
            def predict(self, _x: np.ndarray) -> np.ndarray:
                raise AssertionError("single-origin probe should use _fast_extratrees_predict_one, not .predict()")

        et_pred.preprocessors_ = {("air_temperature", 1): _PassThroughPrep()}
        et_pred.models_ = {("air_temperature", 1): _NoBatchPredictET()}
        with unittest.mock.patch.object(greenhouse_cpu, "_fast_extratrees_predict_one", return_value=0.75) as fast_et:
            et_out = et_pred.predict_probe_causal(cur_src)
        self.assertEqual(fast_et.call_count, 1)
        self.assertEqual(et_out["air_temperature"].shape, (1, 2))
        self.assertTrue(np.all(np.isfinite(et_out["air_temperature"])))

    def test_tabicl_online_segment_batched_parity_and_leaky_guard(self) -> None:
        """TabICLv2OnlinePredictor.predict_online_with_probes matches step-by-step bit-for-bit with >25x fewer calls."""

        class _FeatureLinearTabICL:
            fit_calls = 0
            predict_calls = 0

            def fit(self, x: np.ndarray, y: np.ndarray) -> _FeatureLinearTabICL:
                _FeatureLinearTabICL.fit_calls += 1
                xa = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0)
                ya = np.asarray(y, dtype=np.float64)
                d = xa.shape[1]
                self.w_ = np.linalg.solve(xa.T @ xa + 10.0 * np.eye(d), xa.T @ ya)
                self.b_ = float(np.mean(ya - xa @ self.w_))
                return self

            def predict(self, x: np.ndarray) -> np.ndarray:
                xa = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0)
                _FeatureLinearTabICL.predict_calls += 1
                return (self.b_ + xa @ self.w_).astype(np.float32)

        class _UnbatchedTabICLOnline(microcosm_gpu.TabICLv2OnlinePredictor):
            predict_online_with_probes = None  # type: ignore[assignment]

        def _make_clean(self_obj: Any, seed_offset: int = 0) -> tuple[Any, str]:
            return _FeatureLinearTabICL(), "cpu"

        for task_ref, max_batched_calls in (
            ("microcosm.b1.control@2", 75),
            ("microcosm.b2.control@2", 25),
        ):
            _FeatureLinearTabICL.fit_calls = 0
            _FeatureLinearTabICL.predict_calls = 0
            with unittest.mock.patch.object(microcosm_gpu.TabICLv2OnlinePredictor, "_make_model", _make_clean):
                res_batched = core.evaluate_method(
                    task_ref,
                    lambda spec, seed=0: microcosm_gpu.TabICLv2OnlinePredictor(spec, device="cpu", seed=seed),
                    method="TabICLv2_Online",
                    regime="R3_online",
                    seed=0,
                    probe_sample_size=32,
                )
            batched_calls = _FeatureLinearTabICL.predict_calls

            _FeatureLinearTabICL.fit_calls = 0
            _FeatureLinearTabICL.predict_calls = 0
            with unittest.mock.patch.object(_UnbatchedTabICLOnline, "_make_model", _make_clean):
                res_step = core.evaluate_method(
                    task_ref,
                    lambda spec, seed=0: _UnbatchedTabICLOnline(spec, device="cpu", seed=seed),
                    method="TabICLv2_Online",
                    regime="R3_online",
                    seed=0,
                    probe_sample_size=32,
                )
            step_calls = _FeatureLinearTabICL.predict_calls

            self.assertLessEqual(batched_calls, max_batched_calls)
            self.assertGreater(step_calls / max(1, batched_calls), 20.0)
            self.assertAlmostEqual(float(res_batched.score), float(res_step.score), places=11)
            for t in res_step.rmse:
                for h in res_step.rmse[t]:
                    self.assertAlmostEqual(float(res_batched.rmse[t][h]), float(res_step.rmse[t][h]), places=11)
            p_b = {p["name"]: p for p in res_batched.probes["probes"]}
            p_s = {p["name"]: p for p in res_step.probes["probes"]}
            for pname in p_s:
                self.assertEqual(p_b[pname]["passed"], p_s[pname]["passed"], pname)
                self.assertAlmostEqual(
                    float(p_b[pname]["mean_delta"] or 0.0),
                    float(p_s[pname]["mean_delta"] or 0.0),
                    places=11,
                )

        # Leaky batch-coupled TabFM must STILL be caught inside predict_online_with_probes and forced to bs=1.
        def _make_leaky(self_obj: Any, seed_offset: int = 0) -> tuple[Any, str]:
            return _LeakyTransductiveTabFMRegressor(), "cpu"

        with unittest.mock.patch.object(microcosm_gpu.TabICLv2OnlinePredictor, "_make_model", _make_leaky):
            res_leaky = core.evaluate_method(
                "microcosm.b2.control@2",
                lambda spec, seed=0: microcosm_gpu.TabICLv2OnlinePredictor(spec, device="cpu", seed=seed),
                method="TabICLv2_Online",
                regime="R3_online",
                seed=0,
                probe_sample_size=16,
            )
        self.assertFalse(bool(res_leaky.extra.get("batch_independence_passed")))
        self.assertEqual(int(res_leaky.extra.get("effective_batch_size", 0)), 1)


if __name__ == "__main__":
    unittest.main()
