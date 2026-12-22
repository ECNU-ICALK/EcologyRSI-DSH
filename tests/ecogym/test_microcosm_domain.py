"""End-to-end tests for the freshwater microalgae microcosm domain pack and suites."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ecogym.data.catalog import dataset_dir, dataset_spec, load_frame
from ecogym.data.loaders import source_files
from ecogym.domains import load_domains
from ecogym.domains.microcosm.loader import ACTIVE_DAYS, BASE_DAY, SLOT_DAYS
from ecogym.episodes.judge import Limits, calibration_pre_stage, judge_program
from ecogym.episodes.sandbox import discover_runtime
from ecogym.episodes.workspace import export_visible, task_brief
from ecogym.evaluation.harness import Bench
from ecogym.evaluation.suite import TaskPair, compare_suite
from ecogym.evolution.atlas import build_data_atlas
from ecogym.evolution.evolver import forbidden_terms
from ecogym.protocol.partitions import DEVELOPMENT_STAGES
from ecogym.protocol.views import SealedAccess
from ecogym.service import Service
from ecogym.task.spec import check_task, task_spec
from ecogym.task.suite import check_suite, signed_rank_reachable, suite_spec

load_domains()

NAIVE = {"solver": "recipe_ridge@1", "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0}}
SEED_TEMPLATE = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "harness" / "seed" / "template"


class MicrocosmDomainTests(unittest.TestCase):
    def test_bundled_fallback_and_explicit_root_isolation(self):
        spec_b1 = dataset_spec("microcosm_algae_b1_2026")
        spec_b2 = dataset_spec("microcosm_algae_b2_2026")
        self.assertIsNotNone(spec_b1.bundled_dir)
        self.assertIsNotNone(spec_b2.bundled_dir)
        with (
            tempfile.TemporaryDirectory() as empty_root,
            mock.patch.dict(os.environ, {"ECOGYM_DATA_ROOT": empty_root}),
        ):
            # Without explicit root, falls back cleanly to bundled domain pack data
            resolved = dataset_dir(spec_b1)
            self.assertEqual(resolved, spec_b1.bundled_dir)
            self.assertTrue(resolved.is_dir())
            self.assertEqual(len(source_files(spec_b1, resolved)), 3)
            # With explicit root, never silently falls back (preserves missing-data semantics)
            explicit = dataset_dir(spec_b1, root=Path(empty_root))
            self.assertFalse(explicit.is_dir())
            with self.assertRaises(FileNotFoundError):
                load_frame(spec_b1, root=Path(empty_root), cache=False)

    def test_block1_and_block2_frame_invariants_and_barrier_isolation(self):
        frame_b1 = load_frame("microcosm_algae_b1_2026")
        frame_b2 = load_frame("microcosm_algae_b2_2026")

        self.assertEqual(frame_b1.step, "1d")
        self.assertEqual(frame_b2.step, "1d")
        self.assertEqual(frame_b1.episode_ids, ("B1_T25_L0", "B1_T25_L9", "B1_T35_L0", "B1_T35_L9"))
        self.assertEqual(
            frame_b2.episode_ids,
            (
                "B2_RD_N001",
                "B2_RD_N100",
                "B2_BU_N001",
                "B2_BU_N100",
                "B2_RB_N001",
                "B2_RB_N100",
                "B2_WT_L0_L3",
                "B2_WT_L6_L9",
            ),
        )

        # Block 1 has all 5 species; Block 2 excludes non-growing S3 (gollo)
        self.assertIn("log_gollo", frame_b1.columns)
        self.assertNotIn("log_gollo", frame_b2.columns)

        # Verify 3-day NaN barrier between every 12-day trajectory slot (15-day slots aligned to BASE_DAY)
        rows = frame_b1.episode_rows("B1_T25_L0")
        times = frame_b1.time[rows]
        present = frame_b1.present[rows]
        self.assertEqual(int(times[0]), BASE_DAY)
        self.assertEqual(int(times[0]) % SLOT_DAYS, 0)
        slot_pos = (times - BASE_DAY) % SLOT_DAYS
        self.assertTrue(np.all(present[slot_pos < ACTIVE_DAYS]))
        self.assertTrue(np.all(~present[slot_pos >= ACTIVE_DAYS]))
        # Dilution flags align strictly to culture_day (Day 6 -> next_1d, Days 5-6 -> within_2d, Days 4-6 -> within_3d)
        cday = frame_b1.columns["culture_day"][rows]
        dil1 = frame_b1.columns["dilution_next_1d"][rows]
        dil2 = frame_b1.columns["dilution_within_2d"][rows]
        dil3 = frame_b1.columns["dilution_within_3d"][rows]
        self.assertTrue(np.array_equal(dil1[present] == 1.0, cday[present] == 6.0))
        self.assertTrue(np.array_equal(dil2[present] == 1.0, (cday[present] == 5.0) | (cday[present] == 6.0)))
        self.assertTrue(np.array_equal(dil3[present] == 1.0, (cday[present] >= 4.0) & (cday[present] <= 6.0)))

        # Block 2 failed microscope captures become NaN on population columns rather than false zeros
        b2_rows = frame_b2.episode_rows("B2_WT_L0_L3")
        b2_present = frame_b2.present[b2_rows]
        b2_syn = frame_b2.columns["log_synwsp"][b2_rows][b2_present]
        self.assertGreater(int(np.isnan(b2_syn).sum()), 0)

    def test_all_twelve_microcosm_episodes_and_presets(self):
        standalone = suite_spec("microcosm.community@1")
        all_refs = (*standalone.train, *standalone.holdout)
        self.assertEqual(len(all_refs), 12)

        for ref in all_refs:
            with self.subTest(task=ref):
                task = task_spec(ref)
                check_task(task, dataset_spec(task.dataset))
                # Variant titles cleanly substitute the episode ID without contradictory labels
                self.assertIn(task.episodes[0], task.title)
                bench = Bench.open(task)

                for stage in DEVELOPMENT_STAGES:
                    sd = bench.stage(stage)
                    self.assertGreater(sd.size, 0, stage)
                    self.assertGreaterEqual(len(np.unique(sd.blocks)), 6, stage)
                for stage in ("validation", "final_test"):
                    sd = bench.stage(stage, sealed=SealedAccess(stage, "test"))
                    self.assertGreater(sd.size, 0, stage)
                    self.assertGreaterEqual(len(np.unique(sd.blocks)), 8, stage)

                pre = calibration_pre_stage(bench)
                self.assertIsNotNone(pre, "calibration_pre_stage should be available for walk-forward checks")
                self.assertGreaterEqual(len(np.unique(pre[1].blocks)), 4)

                naive_eval = bench.evaluate(bench.genome(NAIVE), "model_selection")
                self.assertEqual(naive_eval.score(), 0.0)

                recipe_eval = bench.evaluate(bench.preset("recipe_seed"), "model_selection")
                expert_eval = bench.evaluate(bench.preset("expert"), "model_selection")
                self.assertTrue(np.all(np.isfinite(recipe_eval.predicted)))
                self.assertTrue(np.all(np.isfinite(expert_eval.predicted)))
                self.assertGreater(recipe_eval.score(), 0.0)
                self.assertGreater(expert_eval.score(), recipe_eval.score())

    def test_standalone_and_combined_suites_and_signed_rank_comparison(self):
        standalone = suite_spec("microcosm.community@1")
        cross = suite_spec("ecology.cross_domain@1")
        combined = suite_spec("ecology.all@1")

        for spec in (standalone, cross, combined):
            check_suite(spec)
            self.assertEqual(spec.gates.test, "signed_rank")
            self.assertTrue(signed_rank_reachable(len(spec.train), spec.gates.confidence, candidates=2))

        # Standalone suite contains exclusively microcosm datasets
        mc_datasets = {t.dataset for t in standalone.tasks("train") + standalone.tasks("holdout")}
        self.assertEqual(mc_datasets, {"microcosm_algae_b1_2026", "microcosm_algae_b2_2026"})
        self.assertEqual(len(standalone.train), 8)
        self.assertEqual(len(standalone.holdout), 4)

        # Cross-domain and all-domain suites combine both greenhouse and microcosm datasets
        for spec, expected_train in ((cross, 8), (combined, 16)):
            self.assertEqual(len(spec.train), expected_train)
            train_ds = {t.dataset for t in spec.tasks("train")}
            holdout_ds = {t.dataset for t in spec.tasks("holdout")}
            self.assertEqual(
                train_ds,
                {"agc_cucumber_2018", "agc_tomato_2019", "microcosm_algae_b1_2026", "microcosm_algae_b2_2026"},
            )
            self.assertTrue({"microcosm_algae_b1_2026", "microcosm_algae_b2_2026"} <= holdout_ds)

        # Verify expert credibly beats recipe_seed across the standalone microcosm suite via signed_rank
        pairs = []
        for task in standalone.tasks("train"):
            bench = Bench.open(task)
            cand = bench.evaluate(bench.preset("expert"), "model_selection")
            inc = bench.evaluate(bench.preset("recipe_seed"), "model_selection")
            pairs.append(TaskPair(task.id, (cand,), (inc,), group=task.dataset))
        decision = compare_suite(pairs, standalone.gates, seed="test-microcosm-suite", deterministic=True)
        self.assertTrue(decision.adopted, f"expected expert to adopt over recipe_seed: {decision}")
        self.assertEqual(decision.basis, "tasks_signed_rank")
        self.assertGreater(decision.delta, 0.10)
        self.assertEqual(set(decision.groups), {"microcosm_algae_b1_2026", "microcosm_algae_b2_2026"})

    def test_forbidden_terms_do_not_collide_with_domain_columns(self):
        standalone = suite_spec("microcosm.community@1")
        tasks = standalone.tasks("train")
        forb = {term.lower() for term in forbidden_terms(tasks)}
        for task in tasks:
            ds = dataset_spec(task.dataset)
            for col in ds.columns:
                self.assertNotIn(col.name.lower(), forb, f"column {col.name} collided with forbidden_terms")

    def test_workspace_export_atlas_and_service_catalog(self):
        standalone = suite_spec("microcosm.community@1")
        train_tasks = standalone.tasks("train")
        benches = {t.id: Bench.open(t) for t in train_tasks}

        with tempfile.TemporaryDirectory() as tmp:
            # Workspace export + brief
            b1 = benches["microcosm.b1.community@1"]
            info = export_visible(b1, Path(tmp) / "data")
            self.assertGreater(info["rows"], 100)
            self.assertTrue((Path(tmp) / "data" / "history.csv").is_file())
            self.assertTrue((Path(tmp) / "data" / "background.md").is_file())
            self.assertTrue((Path(tmp) / "data" / "profile.md").is_file())
            brief = task_brief(
                b1, info["boundaries"], minutes=10.0, tokens=100_000, deadline=1e12, limits=Limits(30, 5, 60)
            )
            self.assertIn("log_synwsp", brief)
            self.assertIn("1d", brief)

            # DataAtlas builds cleanly on microcosm tasks
            atlas = build_data_atlas(train_tasks, benches, incumbent_template=SEED_TEMPLATE)
            self.assertEqual(set(atlas.groups), {"microcosm_algae_b1_2026", "microcosm_algae_b2_2026"})
            self.assertIn("microcosm_algae_b1_2026", atlas.markdown)
            self.assertIn("microcosm_algae_b2_2026", atlas.markdown)

            # Service catalog exposes standalone and combined suites for the Web UI selector
            svc = Service(Path(tmp) / "ledger.sqlite3")
            try:
                catalog = svc.catalog()
                suite_ids = {item["id"] for item in catalog["suites"]}
                self.assertTrue({"microcosm.community@1", "ecology.cross_domain@1", "ecology.all@1"} <= suite_ids)
                task_ids = {item["id"] for item in catalog["tasks"]}
                self.assertTrue({"microcosm.b1.community@1", "microcosm.b2.community@1"} <= task_ids)
                stages = svc.task_stages("microcosm.b2.community@1:B2_WT_L6_L9")
                self.assertEqual(len(stages["stages"]), 5)
            finally:
                svc.close()

    def test_seed_predictor_judges_cleanly_if_runtime_available(self):
        runtime_py = os.environ.get("ECOGYM_RUNTIME_PYTHON") or str(
            Path.home() / ".ecogym" / "runtime" / "python" / "bin" / "python"
        )
        try:
            has_runtime = Path(runtime_py).is_file()
        except OSError:
            has_runtime = False
        if not has_runtime:
            self.skipTest("agent runtime python not installed")
        with mock.patch.dict(os.environ, {"ECOGYM_RUNTIME_PYTHON": runtime_py}):
            runtime = discover_runtime()
        for ref in ("microcosm.b1.community@1", "microcosm.b2.community@1"):
            bench = Bench.open(task_spec(ref))
            report, _ = judge_program(bench, SEED_TEMPLATE, "calibration_uq", runtime, limits=Limits(60, 10, 120))
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["coverage"], 1.0)
            self.assertEqual(report["score"], 0.0)

    def test_zero_split_wells_and_block2_balanced_richness_and_species_across_stages(self):
        from ecogym.domains.microcosm.loader import BALANCED_COMMUNITIES, BALANCED_COMMUNITIES_B2
        from ecogym.protocol.partitions import STAGES

        self.assertEqual(len(BALANCED_COMMUNITIES), 21)
        self.assertEqual(set(BALANCED_COMMUNITIES), set(range(1, 22)))
        self.assertEqual(len(BALANCED_COMMUNITIES_B2), 20)
        self.assertEqual(set(BALANCED_COMMUNITIES_B2), set(range(1, 22)) - {3})

        standalone = suite_spec("microcosm.community@1")
        for ref in (*standalone.train, *standalone.holdout):
            with self.subTest(task=ref):
                bench = Bench.open(task_spec(ref))
                frame = bench.frame
                # Every stage must align strictly to complete 12-day wells (zero split wells across boundaries)
                total_present = 0
                for stage in STAGES:
                    rows = int(bench.partitions.rows[stage][bench.task.episodes[0]])
                    self.assertEqual(rows % ACTIVE_DAYS, 0, f"{ref} {stage} split a 12-day well ({rows} rows)")
                    total_present += rows
                expected_wells = 42 if bench.task.dataset == "microcosm_algae_b1_2026" else 40
                self.assertEqual(total_present, expected_wells * ACTIVE_DAYS)

                # Block 2: calibration_fit covers all 4 richness strata {1,2,3,4}; uq & ms have exact 50% inoculation
                # presence across all 4 active species (eliminates the old {1,4}-only uq optimism bias).
                if bench.task.dataset == "microcosm_algae_b2_2026":
                    fit_mask = bench.partitions.mask(frame, "calibration_fit") & frame.present
                    fit_rich = {int(v) for v in frame.columns["richness"][fit_mask]}
                    self.assertEqual(fit_rich, {1, 2, 3, 4})
                    for st in STAGES:
                        st_mask = bench.partitions.mask(frame, st) & frame.present
                        inoc_cols = ("inoc_synwsp_frac", "inoc_chlre_frac", "inoc_scesp_frac", "inoc_chlvu_frac")
                        rates = [float(np.mean(frame.columns[col][st_mask] > 0.0)) for col in inoc_cols]
                        for col, rate in zip(inoc_cols, rates, strict=True):
                            self.assertGreater(rate, 0.20, f"{ref} {st} {col} under-represented ({rate:.2f})")
                        if st in ("calibration_uq", "model_selection"):
                            for col, rate in zip(inoc_cols, rates, strict=True):
                                self.assertAlmostEqual(rate, 0.5, places=6, msg=f"{ref} {st} {col}={rate}")


if __name__ == "__main__":
    unittest.main()
