"""Unit and integration tests for Track A external baseline aggregation & plotting parity.

Verifies:
1. Exact ``ecogym.evaluation.gates.evaluate_candidate_gates`` (``GatePolicy.from_suite_gates``,
   ``incumbent_is_naive_template=True``, unweighted task-avg + ``AUTO_MIN_GROUP_PROBE_FLOOR=0.50``)
   evaluated separately on Train, Holdout, and All splits.
2. Holdout-2 gate failures on ``results_v2_control_disjoint/`` for ``Online_CatBoost``,
   ``TabM_Control``, ``Control_Ridge``, and ``TiRex2_Multivar`` (and ``XGBoost_Pooled`` on Microcosm ``@2``).
3. ``TabICLv2_Online`` flagged as ``R3_online`` (Tier 2 TTA), ``AC=61.9%`` FAIL, and
   ``within_judge_wall_limit=False`` (``1888.1s > 1800.0s``).
4. Causal action-masked FM classification (``Chronos3_Small_WeatherOnly``,
   ``Chronos3_Small_ActionMasked``, ``Chronos2_ActionMasked``) in ``aggregate.py`` and
   ``plot_benchmarks.py``.
5. Split-matched metrics & ``v2_disjoint`` defaults in ``plot_benchmarks.py`` + end-to-end dry-run.
"""

from __future__ import annotations

import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_V2_DISJOINT = REPO_ROOT / "benchmarks" / "external_baselines" / "results_v2_control_disjoint"

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


def _row_by_method(rows: list[dict], method: str) -> dict:
    for row in rows:
        if row.get("method") == method:
            return row
    raise KeyError(f"Method {method!r} not found in rows")


@unittest.skipUnless(HAS_PANDAS, "pandas required for external baselines aggregate tests")
@unittest.skipUnless(RESULTS_V2_DISJOINT.is_dir(), "results_v2_control_disjoint fixture directory required")
class TestExternalBaselinesAggregateParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from benchmarks.external_baselines import aggregate

        cls.aggregate = aggregate
        cls.summary = aggregate.build_summary(RESULTS_V2_DISJOINT, protocol="auto")
        cls.md = aggregate.render_markdown(cls.summary)

    def test_greenhouse_exact_ecogym_gate_catches_holdout_failures(self) -> None:
        gh = self.summary["suites"]["greenhouse.control.climate@1"]
        rows = gh["methods"]

        # Online_CatBoost, TabM_Control, Control_Ridge pass All-10 & Train-8 yet FAIL Holdout-2
        for method in ("Online_CatBoost", "TabM_Control", "Control_Ridge"):
            row = _row_by_method(rows, method)
            self.assertTrue(row["gate_feasible"], f"{method} should pass All-10")
            self.assertTrue(row["gate_feasible_train"], f"{method} should pass Train-8")
            self.assertFalse(row["gate_feasible_holdout"], f"{method} MUST fail Holdout-2 under ecogym GatePolicy")
            self.assertFalse(row["gate_feasible_both_splits"])
            self.assertTrue(
                any("probe_group_floor_failed:agc_cucumber_2018_v2" in r for r in row["gate_reasons_holdout"]),
                f"{method} Holdout must cite agc_cucumber_2018_v2 < 0.50: {row['gate_reasons_holdout']}",
            )

        # Online_CatBoost is Tier 2 (R3_online TTA), NEVER in Tier 1 R2_static Gate-Feasible
        t1_names = {r["method"] for r in gh["tier1_r2_static_gate_feasible"]}
        t2_names = {r["method"] for r in gh["tier2_r3_online_tta"]}
        self.assertNotIn("Online_CatBoost", t1_names)
        self.assertIn("Online_CatBoost", t2_names)

        # Only 4 methods pass BOTH Train-8 and Holdout-2 at ps=32:
        # 2 new causal Action-Masked FMs + DLinear_RevIN_Exog + expert_equal_history
        both_ok = {r["method"] for r in rows if r["gate_feasible_both_splits"]}
        self.assertEqual(
            both_ok,
            {
                "Chronos3_Small_ActionMasked",
                "Chronos2_ActionMasked",
                "DLinear_RevIN_Exog",
                "expert_equal_history",
            },
        )
        self.assertEqual(_row_by_method(rows, "TabM_Control")["probe_sample_size"], 32)
        self.assertEqual(_row_by_method(rows, "TabM_Control")["probe_sample_size_source"], "explicit")

        # Verify 3 new causal Action-Masked / WeatherOnly FMs & honest unamortized wall time
        c3_am = _row_by_method(rows, "Chronos3_Small_ActionMasked")
        self.assertEqual(c3_am["tier"], "tier1_r2_static_feasible")
        self.assertEqual(c3_am["track_label"], "Track I (Foundation Model — Causal Action-Masked)")
        self.assertAlmostEqual(float(c3_am["probe_pass_rate"]), 1.0, places=4)
        self.assertAlmostEqual(float(c3_am["active_control_pass_rate"]), 1.0, places=4)
        self.assertTrue(c3_am["used_cached_base"])
        self.assertGreater(float(c3_am["max_single_seed_wall_seconds"]), 300.0)
        self.assertTrue(c3_am["within_judge_wall_limit"])

        c2_am = _row_by_method(rows, "Chronos2_ActionMasked")
        self.assertEqual(c2_am["tier"], "tier1_r2_static_feasible")
        self.assertAlmostEqual(float(c2_am["probe_pass_rate"]), 1.0, places=4)
        self.assertTrue(c2_am["within_judge_wall_limit"])

        c3_wo = _row_by_method(rows, "Chronos3_Small_WeatherOnly")
        self.assertEqual(c3_wo["tier"], "tier3_gate_infeasible")
        self.assertAlmostEqual(float(c3_wo["active_control_pass_rate"]), 0.0, places=4)

        # Passive unmasked Chronos FMs remain Tier 3 Gate-Infeasible; TiRex2 fails Train-8 at ps=32
        t3_names = {r["method"] for r in gh["tier3_gate_infeasible"]}
        self.assertIn("Chronos3_Small_FutureCov", t3_names)
        self.assertIn("Chronos2_FutureCov", t3_names)
        self.assertIn("Chronos3_Small_WeatherOnly", t3_names)
        tirex = _row_by_method(rows, "TiRex2_Multivar")
        self.assertFalse(tirex["gate_feasible_train"], "TiRex2_Multivar fails Train-8 task-avg (69.2% < 70%)")
        self.assertTrue(tirex["gate_feasible_holdout"], "TiRex2_Multivar passes Holdout-2 at ps=32 (77.8%)")

    def test_greenhouse_compact_holdout_gate_parity(self) -> None:
        compact = self.summary["suites"]["greenhouse.control.compact@1"]
        rows = compact["methods"]
        # Online_CatBoost drops below 70% All-6 on compact@1 at ps=32 and still fails Holdout-2
        ocb = _row_by_method(rows, "Online_CatBoost")
        self.assertFalse(ocb["gate_feasible"])
        self.assertFalse(ocb["gate_feasible_holdout"])
        # TabM_Control & Control_Ridge still fail Holdout-2 on compact@1
        ho_t1_names = {r["method"] for r in compact["tier1_r2_static_holdout_gate_feasible"]}
        self.assertIn("Chronos3_Small_ActionMasked", ho_t1_names)
        self.assertIn("Chronos2_ActionMasked", ho_t1_names)
        self.assertNotIn("TabM_Control", ho_t1_names)
        self.assertNotIn("Control_Ridge", ho_t1_names)
        # TiRex2_Multivar fails Train-4 task-avg on compact@1 at ps=32 while passing Holdout-2
        tirex = _row_by_method(rows, "TiRex2_Multivar")
        self.assertFalse(tirex["gate_feasible_train"])
        self.assertTrue(tirex["gate_feasible_holdout"])

    def test_microcosm_tabiclv2_online_flagged_tta_ac_fail_and_wall_limit(self) -> None:
        mc = self.summary["suites"]["microcosm.control.world_model@2"]
        rows = mc["methods"]

        tabicl = _row_by_method(rows, "TabICLv2_Online")
        self.assertEqual(tabicl["regime"], "R3_online")
        self.assertTrue(tabicl["is_online_tta"])
        self.assertEqual(tabicl["tier"], "tier2_r3_online_tta")
        self.assertFalse(tabicl["gate_feasible"])
        self.assertFalse(tabicl["gate_feasible_train"])
        self.assertFalse(tabicl["gate_feasible_holdout"])
        self.assertAlmostEqual(float(tabicl["active_control_pass_rate"]), 0.619, places=2)
        self.assertLess(float(tabicl["task_avg_active_control_pass_rate"]), 0.70)
        self.assertTrue(
            any("active_control_floor_failed" in r for r in tabicl["gate_reasons"]),
            f"Expected active_control_floor_failed in {tabicl['gate_reasons']}",
        )
        self.assertFalse(tabicl["within_judge_wall_limit"])
        self.assertGreater(float(tabicl["max_single_seed_wall_seconds"]), 1800.0)
        self.assertAlmostEqual(float(tabicl["max_single_seed_wall_seconds"]), 1888.1, delta=5.0)
        self.assertEqual(tabicl["probe_sample_size"], 64)
        self.assertEqual(tabicl["probe_sample_size_source"], "inferred_legacy")

        # R2_static Tier 1 feasible methods pass both splits & wall limit
        t1_names = {r["method"] for r in mc["tier1_r2_static_gate_feasible"]}
        self.assertIn("TabM_Pooled", t1_names)
        self.assertIn("Huber_a10", t1_names)
        self.assertIn("Pooled_Ridge", t1_names)
        self.assertNotIn("TabICLv2_Online", t1_names)

        # XGBoost_Pooled passes All-6 yet fails Holdout due to B2_OOD_B active-control group floor
        xgb = _row_by_method(rows, "XGBoost_Pooled")
        self.assertTrue(xgb["gate_feasible"])
        self.assertFalse(xgb["gate_feasible_holdout"])

    def test_markdown_holdout_tables_never_mislabel_infeasible_methods(self) -> None:
        # Locate Table 2.1.D (Greenhouse Unseen Holdout Ranking)
        m_gh = re.search(r"#### 2\.1\.D Unseen Holdout Ranking.*?(?=\n#### 2\.1\.E)", self.md, flags=re.S)
        self.assertIsNotNone(m_gh, "Missing Table 2.1.D Unseen Holdout Ranking")
        gh_ho_section = m_gh.group(0)
        for method in ("Online_CatBoost", "Online_Control_Ridge", "TabM_Control", "Control_Ridge"):
            line = next((ln for ln in gh_ho_section.splitlines() if f"| `{method}` |" in ln), "")
            self.assertTrue(line, f"Missing {method} in Table 2.1.D")
            self.assertIn("`Infeasible`", line, f"{method} must be Infeasible in Table 2.1.D: {line}")
            self.assertNotIn("**Gate-Feasible**", line)

        # Action-masked causal FMs MUST be Gate-Feasible in Table 2.1.D
        for method in ("Chronos3_Small_ActionMasked", "Chronos2_ActionMasked"):
            line = next((ln for ln in gh_ho_section.splitlines() if f"| `{method}` |" in ln), "")
            self.assertIn("**Gate-Feasible**", line)

        # Locate Table 2.2.D (Compact Holdout Ranking) — Online_CatBoost/TabM/Control_Ridge must be Infeasible
        m_cp = re.search(r"#### 2\.2\.D Unseen Holdout Ranking.*?(?=\n#### 2\.2\.E)", self.md, flags=re.S)
        self.assertIsNotNone(m_cp, "Missing Table 2.2.D Unseen Holdout Ranking")
        for method in ("Online_CatBoost", "TabM_Control", "Control_Ridge"):
            ln_cp = next((ln for ln in m_cp.group(0).splitlines() if f"| `{method}` |" in ln), "")
            self.assertIn("`Infeasible`", ln_cp)
            self.assertNotIn("**Gate-Feasible**", ln_cp)

        # Microcosm @2 Tier 2 section must disclose 80% OOD well-ordering & >1800s wall limit
        self.assertIn("80% of OOD test wells into in-distribution", self.md)
        self.assertIn("(>1800s)", self.md)

    def test_causal_action_masked_fm_classification_and_compliance_fields(self) -> None:
        agg = self.aggregate
        for m in ("Chronos3_Small_WeatherOnly", "Chronos3_Small_ActionMasked", "Chronos2_ActionMasked"):
            tr = agg.infer_track(m, "R2_static", {"extra": {"family": "tsfm"}})
            self.assertEqual(tr, agg.TRACK_FOUNDATION)
            self.assertEqual(
                agg.resolve_track_label(m, tr, {"extra": {"family": "tsfm"}}),
                "Track I (Foundation Model — Causal Action-Masked)",
            )
            self.assertTrue(agg.is_causal_action_masked_fm(m))

        # Explicit probe_sample_size=32, uses_non_judge_online_probe_hook=True, per_seed_wall_seconds > 1800
        mock_payload = {
            "dataset": "microcosm_algae_b2_2026_v2_disjoint",
            "probe_sample_size": 32,
            "uses_non_judge_online_probe_hook": True,
            "seeds": [0, 1],
            "tasks": {
                "microcosm.b2.control@2": {
                    "wall_seconds": 3000.0,
                    "extra": {"per_seed_wall_seconds": {"0": 1150.0, "1": 1850.0}},
                }
            },
        }
        meta = agg._extract_compliance_metadata([mock_payload], ["microcosm.b2.control@2"])
        self.assertEqual(meta["probe_sample_size"], 32)
        self.assertEqual(meta["probe_sample_size_source"], "explicit")
        self.assertTrue(meta["uses_non_judge_online_probe_hook"])
        self.assertAlmostEqual(meta["max_single_seed_wall_seconds"], 1850.0, places=2)
        self.assertFalse(meta["within_judge_wall_limit"])

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib required for plot_benchmarks verification")
    def test_plot_benchmarks_defaults_split_matching_and_dry_run(self) -> None:
        from benchmarks.external_baselines import plot_benchmarks as pb

        # Default summary points to results_v2_control_disjoint
        self.assertEqual(pb.DEFAULT_SUMMARY_JSON.parent.name, "results_v2_control_disjoint")

        # Causal FM paradigm classification
        for m in ("Chronos3_Small_WeatherOnly", "Chronos3_Small_ActionMasked", "Chronos2_ActionMasked"):
            cat = pb.classify_paradigm(m, {"regime": "R2_static", "track": "track1_foundation"})
            self.assertEqual(cat, "tsfm_causal")

        # Holdout rows MUST use strictly Holdout-matched gate_feasible_holdout (never All-10 gate_feasible)
        gh_ho_rows, _, _, _ = pb._collect_v2_domain_rows(
            self.summary, "greenhouse.control.climate@1", split="holdout"
        )
        for m in ("Online_CatBoost", "Online_Control_Ridge", "TabM_Control", "Control_Ridge"):
            r = _row_by_method(gh_ho_rows, m)
            self.assertFalse(r["gate_feasible"], f"plot_benchmarks holdout row for {m} must be gate_feasible=False")
        for m in ("Chronos3_Small_ActionMasked", "Chronos2_ActionMasked", "DLinear_RevIN_Exog", "expert_equal_history"):
            self.assertTrue(_row_by_method(gh_ho_rows, m)["gate_feasible"])

        mc_ho_rows, _, _, _ = pb._collect_v2_domain_rows(
            self.summary, "microcosm.control.world_model@2", split="holdout"
        )
        tabicl_row = _row_by_method(mc_ho_rows, "TabICLv2_Online")
        self.assertFalse(tabicl_row["gate_feasible"])
        self.assertTrue(tabicl_row["is_online_tta"])
        self.assertFalse(tabicl_row["within_judge_wall_limit"])
        self.assertFalse(_row_by_method(mc_ho_rows, "XGBoost_Pooled")["gate_feasible"])

        # End-to-end dry-run of aggregate_and_write + generate_all_plots + readme v2 scatter into temp dir
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            md_path = out_root / "BENCHMARK_SUMMARY.md"
            json_path = out_root / "benchmark_summary.json"
            plots_dir = out_root / "plots"

            self.aggregate.aggregate_and_write(
                RESULTS_V2_DISJOINT,
                protocol="v2_disjoint",
                output_md=md_path,
                output_json=json_path,
            )
            self.assertTrue(md_path.is_file() and md_path.stat().st_size > 5000)
            self.assertTrue(json_path.is_file())
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["protocol"], "v2_disjoint")

            info = pb.generate_all_plots(json_path, plots_dir, lang="en")
            self.assertEqual(len(info["plots"]), 4)
            for p_str in info["plots"]:
                pf = Path(p_str)
                self.assertTrue(pf.is_file() and pf.stat().st_size > 10000, f"Invalid plot {pf}")

            scatter_path = plots_dir / "readme-v2-accuracy-vs-causality.png"
            res_scatter = pb.plot_readme_v2_accuracy_vs_causality(parsed, scatter_path, split="holdout")
            self.assertIsNotNone(res_scatter)
            self.assertTrue(scatter_path.is_file() and scatter_path.stat().st_size > 10000)


if __name__ == "__main__":
    unittest.main()
