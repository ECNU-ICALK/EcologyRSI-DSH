"""Comprehensive verification suite for the Microcosm v2 Control World Model.

Covers:
1. Framework generic extensions (``strata_mode="interval_any"``, ``condition_*`` probe filtering,
   ``perturb_mode="step_1"``, ``evaluate_future_ablation``) with zero regression on v1 & Greenhouse v2.
2. Microcosm v2 schema & zero-leakage guarantees: atomic daily ``dilution_event`` (no horizon-hardcoded
   lookaheads), ``known_future`` ``action`` + ``environment`` isolation, ``audit`` ``dilution_shock_flag``
   exclusion, and 3-day ``NaN`` inter-well barrier boundary masking on ``future_known`` & ``Stream``.
3. Structural zero-well-split & OOD factorial invariants across all 6 episodes (``B1_POOLED``,
   ``B1_OOD_A``, ``B1_OOD_B``, ``B2_POOLED``, ``B2_OOD_A``, ``B2_OOD_B``): exact well counts, exact v1
   dev/sealed community isolation, ``S1`` (``log_synwsp``) inoculation coverage in Block 1 ``final_test``,
   100% unseen-treatment ``model_selection`` on OOD folds, and full ``E_seen`` coverage in
   ``calibration_pre_stage``.
4. ``microcosm.control_growth@1``, ``microcosm.ecology@1``, all B1 (16) & B2 (14) counterfactual probes
   (plus adversarial wrong-signed & uninoculated-leaking dummies), Unannounced-Dilution ablation,
   standalone & cross-domain suites (``microcosm.control.world_model@1`` and
   ``ecology.control.cross_domain@1``), workspace export, and ``Service`` catalog integration.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ecogym.data.catalog import dataset_spec, load_frame
from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.domains import load_domains
from ecogym.domains.microcosm.control_loader import (
    B1_ALL_ENVS,
    B1_DEV_COMMUNITIES,
    B1_OOD_A_SEEN,
    B1_OOD_A_UNSEEN,
    B1_SEALED_COMMUNITIES,
    B2_ALL_ENVS,
    B2_DEV_COMMUNITIES,
    B2_OOD_A_SEEN,
    B2_OOD_A_UNSEEN,
    B2_SEALED_COMMUNITIES,
    BALANCED_COMMUNITIES_B1_V2,
    BALANCED_COMMUNITIES_B2_V2,
)
from ecogym.domains.microcosm.loader import (
    ACTIVE_DAYS,
    BALANCED_COMMUNITIES,
    BALANCED_COMMUNITIES_B2,
    BASE_DAY,
    SLOT_DAYS,
)
from ecogym.episodes.judge import (
    PRE_LOCAL_STAGE,
    calibration_fit_prefix_data,
    calibration_pre_stage,
    future_columns,
    stage_stream,
    visible_columns,
)
from ecogym.episodes.workspace import export_visible
from ecogym.evaluation.harness import Bench, Evaluation
from ecogym.evaluation.probes import (
    evaluate_diagnostics,
    run_counterfactual_probe,
)
from ecogym.evaluation.suite import TaskPair, compare_suite, summarize_diagnostics, summarize_probes
from ecogym.evolution.evolver import forbidden_terms
from ecogym.protocol.partitions import DEVELOPMENT_STAGES, STAGES
from ecogym.protocol.views import LeakageError, open_stage
from ecogym.service import Service
from ecogym.solvers.base import SolverSpec
from ecogym.task.spec import STRATA_MODES, check_task, task_spec
from ecogym.task.suite import check_suite, signed_rank_reachable, suite_spec

from .helpers import synthetic_task

load_domains()

NAIVE = {"solver": "recipe_ridge@1", "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0}}
MICROCOSM_LABELS = {0: "growth", 1: "dilution_shock"}


class FrameworkMicrocosmExtensionsTests(unittest.TestCase):
    def test_strata_mode_identity_zero_regression_and_interval_any_semantics(self) -> None:
        self.assertEqual(STRATA_MODES, ("target", "origin", "interval_any"))

        # Default strata_mode="target" MUST be omitted from identity() so v1 & greenhouse-v2 digests don't change!
        base_task = synthetic_task()
        self.assertEqual(base_task.strata_mode, "target")
        self.assertNotIn("strata_mode", base_task.identity())

        gh_card = task_spec("greenhouse.agc2018.cucumber.control_climate@1")
        self.assertEqual(gh_card.strata_mode, "target")
        self.assertNotIn("strata_mode", gh_card.identity())

        mc_card = task_spec("microcosm.b1.control@1")
        self.assertEqual(mc_card.strata_mode, "interval_any")
        self.assertEqual(mc_card.identity()["strata_mode"], "interval_any")

        # Verify 3-valued Kleene OR semantics of Origins.audit(..., mode="interval_any")
        # Construct a 15-day slot: days 1..12 active (dilution on day 7 = index 6), days 13..15 NaN barrier
        times = np.arange(100, 112, dtype=np.int64)
        flag = np.zeros(12, dtype=np.float64)
        flag[6] = 1.0  # Day 7 (idx 6) is dilution shock
        y = np.arange(12, dtype=np.float64)
        specs = {
            "y": ColumnSpec("y", "population", "u"),
            "shock": ColumnSpec("shock", "audit", "flag"),
        }
        frame = Frame.build("tiny_audit", "1d", [("A", times, {"y": y, "shock": flag})], specs)
        mask = np.ones(len(frame), dtype=bool)
        from ecogym.protocol.views import Origins

        origins = Origins(
            frame,
            np.arange(len(frame), dtype=np.int64),
            stage="s",
            history=mask,
            labels=mask,
            strata_column="shock",
        )
        # mode="origin": only idx 6 is 1.0
        np.testing.assert_array_equal(origins.audit("shock", h=3, mode="origin"), flag)
        # mode="target" at h=3: only idx 3 (3+3=6) is 1.0; tail idx 9,10,11 are NaN
        tgt_h3 = origins.audit("shock", h=3, mode="target")
        self.assertEqual(float(tgt_h3[3]), 1.0)
        self.assertEqual(float(tgt_h3[4]), 0.0)
        self.assertTrue(np.all(np.isnan(tgt_h3[9:])))

        # mode="interval_any" at h=1 -> idx 5 (Day 6); h=2 -> idx 4,5 (Days 5,6); h=3 -> idx 3,4,5 (Days 4,5,6)
        ia_h1 = origins.audit("shock", h=1, mode="interval_any")
        ia_h2 = origins.audit("shock", h=2, mode="interval_any")
        ia_h3 = origins.audit("shock", h=3, mode="interval_any")
        self.assertEqual(np.flatnonzero(ia_h1 == 1.0).tolist(), [5])
        self.assertEqual(np.flatnonzero(ia_h2 == 1.0).tolist(), [4, 5])
        self.assertEqual(np.flatnonzero(ia_h3 == 1.0).tolist(), [3, 4, 5])
        # Tail origins where a future step leaves the stage/slot (and no earlier step saw >0) -> NaN
        self.assertTrue(np.all(np.isnan(ia_h3[9:])))
        self.assertEqual(float(ia_h3[0]), 0.0)

        # Unlabeled origins reject audit() across all modes
        no_lbl = origins.without_labels()
        for mode in STRATA_MODES:
            with self.assertRaises(LeakageError):
                no_lbl.audit("shock", h=1, mode=mode)

    def test_v2_microcosm_cards_and_suites_register_validate_and_avoid_forbidden_collisions(self) -> None:
        for ds_id, expected_species in (
            ("microcosm_algae_b1_2026_v2", ("log_synwsp", "log_chlre", "log_gollo", "log_scesp", "log_chlvu")),
            ("microcosm_algae_b2_2026_v2", ("log_synwsp", "log_chlre", "log_scesp", "log_chlvu")),
        ):
            ds = dataset_spec(ds_id)
            self.assertEqual(ds.loader, "microcosm_control_panel")
            # ONE atomic daily action column: dilution_event (no horizon-hardcoded lookaheads!)
            action_cols = {c.name for c in ds.columns if c.role == "action"}
            self.assertEqual(action_cols, {"dilution_event"})
            for banned in ("dilution_next_1d", "dilution_within_2d", "dilution_within_3d", "post_dilution"):
                self.assertNotIn(banned, {c.name for c in ds.columns})
            self.assertEqual(ds.column("dilution_shock_flag").role, "audit")
            self.assertEqual(ds.column("culture_day").role, "community_state")
            self.assertEqual(ds.column("log_total_density").role, "community_state")
            pop_cols = tuple(c.name for c in ds.columns if c.role == "population")
            self.assertEqual(pop_cols, expected_species)

        b1_task = task_spec("microcosm.b1.control@1")
        b2_task = task_spec("microcosm.b2.control@1")
        for card, expected_probes in ((b1_task, 16), (b2_task, 14)):
            check_task(card, dataset_spec(card.dataset))
            self.assertEqual(card.known_future_roles, ("action", "environment"))
            self.assertEqual(card.strata_column, "dilution_shock_flag")
            self.assertEqual(card.strata_mode, "interval_any")
            self.assertEqual(len(card.probes), expected_probes)
            self.assertIn("expert", card.presets)
            self.assertIn("past_only_expert", card.presets)
            self.assertIn("recipe_seed", card.presets)

        # Standalone microcosm v2 control suite
        mc_suite = suite_spec("microcosm.control.world_model@1")
        check_suite(mc_suite)
        self.assertEqual(len(mc_suite.train), 4)
        self.assertEqual(len(mc_suite.holdout), 2)
        self.assertEqual(mc_suite.gates.test, "t")

        # Cross-domain Control World Model v2 suite (4 Greenhouse v2 + 4 Microcosm v2 train, 4 holdouts)
        cross = suite_spec("ecology.control.cross_domain@1")
        check_suite(cross)
        self.assertEqual(len(cross.train), 8)
        self.assertEqual(len(cross.holdout), 4)
        self.assertEqual(cross.gates.test, "signed_rank")
        self.assertTrue(signed_rank_reachable(len(cross.train), cross.gates.confidence, candidates=2))
        train_ds = {t.dataset for t in cross.tasks("train")}
        self.assertEqual(
            train_ds,
            {
                "agc_cucumber_2018_v2",
                "agc_tomato_2019_v2",
                "microcosm_algae_b1_2026_v2",
                "microcosm_algae_b2_2026_v2",
            },
        )

        # Forbidden terms never collide with v2 microcosm column names
        tasks = mc_suite.tasks("train")
        forb = {term.lower() for term in forbidden_terms(tasks)}
        for task in tasks:
            ds = dataset_spec(task.dataset)
            for col in ds.columns:
                self.assertNotIn(col.name.lower(), forb, f"column {col.name} collided with forbidden_terms")


class MicrocosmV2DataAndSplitInvariantsTests(unittest.TestCase):
    def test_zero_split_wells_community_isolation_s1_coverage_and_ood_disjointness(self) -> None:
        # 1. Exact v1 dev/sealed community set preservation (zero leakage between dev and sealed!)
        self.assertEqual(set(B1_DEV_COMMUNITIES), set(BALANCED_COMMUNITIES[:14]))
        self.assertEqual(set(B1_SEALED_COMMUNITIES), set(BALANCED_COMMUNITIES[14:]))
        self.assertEqual(len(BALANCED_COMMUNITIES_B1_V2), 21)
        self.assertEqual(set(BALANCED_COMMUNITIES_B1_V2), set(range(1, 22)))

        self.assertEqual(set(B2_DEV_COMMUNITIES), set(BALANCED_COMMUNITIES_B2[:13]))
        self.assertEqual(set(B2_SEALED_COMMUNITIES), set(BALANCED_COMMUNITIES_B2[13:]))
        self.assertEqual(BALANCED_COMMUNITIES_B2_V2, BALANCED_COMMUNITIES_B2)

        # 2. Equal-length episodes & 3-day NaN barriers across all 6 episodes
        f_b1 = load_frame("microcosm_algae_b1_2026_v2")
        f_b2 = load_frame("microcosm_algae_b2_2026_v2")
        self.assertEqual(f_b1.episode_ids, ("B1_POOLED", "B1_OOD_A", "B1_OOD_B"))
        self.assertEqual(f_b2.episode_ids, ("B2_POOLED", "B2_OOD_A", "B2_OOD_B"))

        expected_stage_wells = {
            "microcosm_algae_b1_2026_v2": {
                "calibration_fit": 48,
                "calibration_uq": 32,
                "model_selection": 32,
                "validation": 32,
                "final_test": 24,
            },
            "microcosm_algae_b2_2026_v2": {
                "calibration_fit": 96,
                "calibration_uq": 64,
                "model_selection": 48,
                "validation": 64,
                "final_test": 48,
            },
        }

        suite = suite_spec("microcosm.control.world_model@1")
        for ref in (*suite.train, *suite.holdout):
            with self.subTest(task=ref):
                card = task_spec(ref)
                bench = Bench.open(card)
                frame = bench.frame
                ep = card.episodes[0]
                exp_wells = expected_stage_wells[card.dataset]

                # 3-day NaN barrier alignment & dilution_event == 1 iff culture_day == 7
                rows = frame.episode_rows(ep)
                times = frame.time[rows]
                present = frame.present[rows]
                self.assertEqual(int(times[0]), BASE_DAY)
                slot_pos = (times - BASE_DAY) % SLOT_DAYS
                self.assertTrue(np.all(present[slot_pos < ACTIVE_DAYS]))
                self.assertTrue(np.all(~present[slot_pos >= ACTIVE_DAYS]))
                cday = frame.columns["culture_day"][rows]
                dil = frame.columns["dilution_event"][rows]
                self.assertTrue(np.array_equal(dil[present] == 1.0, cday[present] == 7.0))
                self.assertTrue(np.all(np.isnan(dil[~present])))

                # Zero split wells across ALL 5 stages (metadata-only partition check, zero sealed scoring!)
                total_present = 0
                for st in STAGES:
                    n_rows = int(bench.partitions.rows[st][ep])
                    self.assertEqual(n_rows % ACTIVE_DAYS, 0, f"{ref} {st} split a 12-day well ({n_rows} rows)")
                    self.assertEqual(n_rows // ACTIVE_DAYS, exp_wells[st], f"{ref} {st} well count mismatch")
                    total_present += n_rows
                self.assertEqual(total_present, sum(exp_wells.values()) * ACTIVE_DAYS)

                # Every species (including S1 log_synwsp in B1 final_test!) is inoculated in EVERY stage
                inoc_cols = [c for c in frame.columns if c.startswith("inoc_")]
                for st in STAGES:
                    st_mask = bench.partitions.mask(frame, st) & frame.present
                    for icol in inoc_cols:
                        n_inoc = int(np.count_nonzero(frame.columns[icol][st_mask] > 0.0))
                        self.assertGreater(n_inoc, 0, f"{ref} {st} has 0 inoculated rows for {icol}")

                # Helper to extract treatment tuples present in a stage
                env_cols = (
                    ("temperature_c", "nd_filter_level", "phosphorus_wc_pct")
                    if card.dataset == "microcosm_algae_b1_2026_v2"
                    else (
                        "nd_filter_level",
                        "light_white",
                        "light_red",
                        "light_blue",
                        "light_red_blue",
                        "nitrogen_wc_pct",
                        "phosphorus_wc_pct",
                    )
                )

                def _env_set(
                    mask_arr: np.ndarray,
                    *,
                    _frame: Frame = frame,
                    _cols: tuple[str, ...] = env_cols,
                ) -> set[tuple[float, ...]]:
                    idx = np.flatnonzero(mask_arr)
                    return {tuple(float(_frame.columns[c][i]) for c in _cols) for i in idx}

                fit_mask = bench.partitions.mask(frame, "calibration_fit") & frame.present
                ms_mask = bench.partitions.mask(frame, "model_selection") & frame.present
                fit_envs = _env_set(fit_mask)
                ms_envs = _env_set(ms_mask)

                if "POOLED" in ep:
                    exp_n_envs = len(B1_ALL_ENVS) if "B1" in ep else len(B2_ALL_ENVS)
                    self.assertEqual(len(fit_envs), exp_n_envs)
                    self.assertEqual(len(ms_envs), exp_n_envs)
                else:
                    # OOD folds: model_selection is 100% unseen treatments (ZERO overlap with calibration_fit!)
                    exp_half = len(B1_OOD_A_SEEN) if "B1" in ep else len(B2_OOD_A_SEEN)
                    self.assertEqual(len(fit_envs), exp_half)
                    self.assertEqual(len(ms_envs), exp_half)
                    self.assertEqual(fit_envs & ms_envs, set(), f"{ref} OOD treatment overlap between fit and ms!")
                    self.assertEqual(len(fit_envs | ms_envs), 2 * exp_half)

                # Grouped stratified panel-CV ensures both fit_prefix and calibration_pre see ALL training envs!
                pre = calibration_pre_stage(bench)
                self.assertIsNotNone(pre)
                assert pre is not None
                (_pre_start, _pre_end), pre_data = pre
                self.assertGreater(pre_data.size, 0)
                pre_stream, _ = stage_stream(bench, PRE_LOCAL_STAGE)
                pf_data = calibration_fit_prefix_data(bench)
                prefix_mask = fit_mask & np.isin(frame.time, pf_data["time"])
                pre_fold_mask = fit_mask & np.isin(frame.time, pre_stream.time)
                self.assertEqual(_env_set(prefix_mask), fit_envs, f"{ref} calibration_fit prefix missed training envs")
                self.assertEqual(_env_set(pre_fold_mask), fit_envs, f"{ref} calibration_pre fold missed training envs")

                # Verify Block 1 & Block 2 OOD env sets are exact complements and well uniqueness holds
                self.assertEqual(set(B1_OOD_A_SEEN) & set(B1_OOD_A_UNSEEN), set())
                self.assertEqual(set(B2_OOD_A_SEEN) & set(B2_OOD_A_UNSEEN), set())

        # Verify every (env, community) well appears exactly once in every episode of B1 & B2
        from ecogym.domains.microcosm.control_loader import CONTROL_BLOCK_CONFIG

        for table_name, expected_n in (("block1_data.csv", 168), ("block2_data.csv", 320)):
            for ep_name, pairs in CONTROL_BLOCK_CONFIG[table_name]["episodes"]:
                self.assertEqual(len(pairs), expected_n, ep_name)
                self.assertEqual(len(set(pairs)), expected_n, f"{ep_name} has duplicate (env, comm) wells")

    def test_zero_leakage_barrier_masking_and_workspace_export(self) -> None:
        bench = Bench.open("microcosm.b1.control@1")
        frame = bench.frame
        vcols = visible_columns(bench)
        fcols = future_columns(bench)

        # Audit column NEVER exposed as visible or known_future
        self.assertNotIn("dilution_shock_flag", vcols)
        self.assertNotIn("dilution_shock_flag", fcols)
        self.assertIn("dilution_event", fcols)
        self.assertIn("temperature_c", fcols)
        self.assertNotIn("culture_day", fcols)
        self.assertNotIn("log_total_density", fcols)
        for target in bench.task.target_names:
            self.assertNotIn(target, fcols)

        # Origins.future_known strictly respects 3-day NaN barriers (Days 10/11/12 never cross into next well!)
        ms_open = open_stage(frame, bench.partitions, bench.task, "model_selection")
        ms_fc = ms_open.without_labels()
        with self.assertRaises(LeakageError):
            ms_fc.future_known("culture_day", 1)
        with self.assertRaises(LeakageError):
            ms_fc.future_known("dilution_shock_flag", 1)
        with self.assertRaises(LeakageError):
            ms_fc.future_known("log_synwsp", 1)
        with self.assertRaises(LeakageError):
            ms_fc.past("dilution_shock_flag", 0)

        cday = ms_fc.past("culture_day", 0)
        d1 = ms_fc.future_known("dilution_event", 1)
        d2 = ms_fc.future_known("dilution_event", 2)
        d3 = ms_fc.future_known("dilution_event", 3)

        # Day 10: h=1,2 inside well (0.0), h=3 hits 3-day barrier -> NaN
        m10 = cday == 10.0
        self.assertTrue(np.any(m10))
        self.assertTrue(np.all(d1[m10] == 0.0))
        self.assertTrue(np.all(d2[m10] == 0.0))
        self.assertTrue(np.all(np.isnan(d3[m10])))
        # Day 11: h=1 inside well, h=2,3 hit barrier -> NaN
        m11 = cday == 11.0
        self.assertTrue(np.all(d1[m11] == 0.0))
        self.assertTrue(np.all(np.isnan(d2[m11])))
        self.assertTrue(np.all(np.isnan(d3[m11])))
        # Day 12: h=1,2,3 ALL hit barrier -> NaN (zero cross-well peek!)
        m12 = cday == 12.0
        self.assertTrue(np.all(np.isnan(d1[m12])))
        self.assertTrue(np.all(np.isnan(d2[m12])))
        self.assertTrue(np.all(np.isnan(d3[m12])))
        # Day 6: h=1 is Day 7 dilution_event == 1.0!
        m6 = cday == 6.0
        self.assertTrue(np.all(d1[m6] == 1.0))

        # Stream fit_future / stage_future and workspace future_known.npz strictly mask stage boundaries
        stream, _data = stage_stream(bench, "model_selection")
        assert stream.fit_future is not None and stream.stage_future is not None
        st_start, st_end = bench.partitions.intervals["model_selection"][bench.task.episodes[0]]
        for h in range(1, bench.task.max_horizon + 1):
            self.assertTrue(np.all(np.isnan(stream.fit_future[(stream.fit_time + h) >= st_start, h - 1, :])))
            self.assertTrue(np.all(np.isnan(stream.stage_future[(stream.time + h) >= st_end, h - 1, :])))

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            info = export_visible(bench, data_dir)
            self.assertNotIn("dilution_shock_flag", info["columns"])
            self.assertTrue((data_dir / "future_known.npz").is_file())
            vis_end = int(info["boundaries"]["visible_end_step"])
            with np.load(data_dir / "future_known.npz", allow_pickle=False) as stored:
                st_t = stored["step_time"]
                vals = stored["values"]
                for hi, h in enumerate(stored["horizons"].tolist()):
                    self.assertTrue(np.all(np.isnan(vals[(st_t + int(h)) >= vis_end, hi, :])))
            spec_json = json.loads((data_dir / "spec.json").read_text(encoding="utf-8"))
            self.assertEqual(spec_json["known_future_columns"], list(fcols))
            self.assertNotIn("dilution_shock_flag", spec_json["known_future_columns"])

            # Service catalog exposes standalone + cross-domain v2 control suites
            svc = Service(Path(tmp) / "ledger.sqlite3")
            try:
                cat = svc.catalog()
                suite_ids = {s["id"] for s in cat["suites"]}
                self.assertTrue(
                    {"microcosm.control.world_model@1", "ecology.control.cross_domain@1"} <= suite_ids
                )
                task_ids = {t["id"] for t in cat["tasks"]}
                self.assertTrue({"microcosm.b1.control@1", "microcosm.b2.control@1"} <= task_ids)
            finally:
                svc.close()


class MicrocosmV2ControlSolverProbesAndEcologyTests(unittest.TestCase):
    def test_all_six_episodes_expert_strata_ablation_probes_ecology_and_suite_adoption(self) -> None:
        suite = suite_spec("microcosm.control.world_model@1")
        train_pairs_vs_past: list[TaskPair] = []
        train_pairs_vs_seed: list[TaskPair] = []

        for ref in (*suite.train, *suite.holdout):
            with self.subTest(task=ref):
                card = task_spec(ref)
                bench = Bench.open(card)

                # Development stages all have eligible origins
                for st in DEVELOPMENT_STAGES:
                    self.assertGreater(bench.stage(st).size, 0, st)

                # Naive baseline scores exact 0.0
                ev_naive = bench.evaluate(bench.genome(NAIVE), "model_selection")
                self.assertEqual(ev_naive.score(), 0.0)

                # Conditioned expert strictly beats past_only_expert & recipe_seed on model_selection
                ev_exp = bench.evaluate(bench.preset("expert"), "model_selection")
                ev_past = bench.evaluate(bench.preset("past_only_expert"), "model_selection")
                ev_seed = bench.evaluate(bench.preset("recipe_seed"), "model_selection")
                self.assertTrue(np.all(np.isfinite(ev_exp.predicted)))
                self.assertIsNotNone(ev_exp.raw_predicted)
                self.assertGreater(ev_exp.score(), ev_past.score() + 0.05)
                self.assertGreater(ev_exp.score(), ev_seed.score() + 0.05)

                # 1. Exact interval_any dilution-crossing strata: h=1 (Day 6), h=2 (Days 5,6), h=3 (Days 4,5,6)
                stage = bench.stage("model_selection")
                self.assertIsNotNone(stage.strata)
                assert stage.strata is not None
                cday = stage.origins.past("culture_day", 0)
                for pos, cell in enumerate(stage.cells):
                    expected_shock = (cday >= float(7 - cell.horizon)) & (cday <= 6.0)
                    np.testing.assert_array_equal(
                        stage.strata[pos] == 1.0,
                        expected_shock,
                        err_msg=f"{ref} {cell.key} interval_any shock mask mismatch",
                    )

                strata_rep = bench.evaluate_strata(ev_exp, labels=MICROCOSM_LABELS)
                self.assertTrue(strata_rep["has_strata"])
                self.assertGreater(strata_rep["strata"]["dilution_shock"]["score"], 0.35)
                self.assertGreater(strata_rep["strata"]["growth"]["n"], 0)

                # 2. Unannounced-Dilution ablation: large shock drop, exact 0.0 drop on growth!
                ablation = bench.evaluate_future_ablation(
                    bench.preset("expert"),
                    "model_selection",
                    {"dilution_event": lambda v, _h: np.zeros_like(v)},
                    full_evaluation=ev_exp,
                    baseline_evaluation=ev_past,
                    labels=MICROCOSM_LABELS,
                    ablation_name="unannounced_dilution",
                )
                self.assertTrue(ablation["has_strata"])
                self.assertGreater(ablation["strata"]["dilution_shock"]["score_drop"], 0.25)
                self.assertAlmostEqual(ablation["strata"]["growth"]["score_drop"], 0.0, places=9)

                # 3. Counterfactual ecological probes: ALL 16 (B1) / 14 (B2) pass!
                probes = bench.run_counterfactual_probe(bench.preset("expert"), "model_selection", sample_size=64)
                expected_n = 16 if card.dataset == "microcosm_algae_b1_2026_v2" else 14
                self.assertEqual(probes["summary"]["total"], expected_n)
                self.assertEqual(probes["summary"]["passed"], expected_n, probes)
                self.assertEqual(probes["summary"]["failed"], 0, probes)
                self.assertTrue(probes["summary"]["all_passed"])

                # 4. Ecological diagnostics (microcosm.ecology@1): 0 pre-clip bounds/zero-inoc violations & +total skill
                diag_rep = bench.evaluate_diagnostics(ev_exp)
                diag = diag_rep["diagnostics"]["microcosm.ecology@1"]
                self.assertTrue(diag["passed"], diag)
                self.assertEqual(diag["pre_clip_bounds"]["violation_count"], 0)
                self.assertEqual(diag["pre_clip_zero_inoculation"]["violation_count"], 0)
                self.assertGreater(diag["log_total_density"]["skill"], 0.15)

                if ref in suite.train:
                    ps = summarize_probes(probes)
                    ds = summarize_diagnostics(diag_rep)
                    assert ps is not None and ds is not None
                    pair_kw = {
                        "group": card.dataset,
                        "probe_passed": ps["probe_passed"],
                        "probe_pass_rate": ps["probe_pass_rate"],
                        "probe_status": ps["probe_status"],
                        "diagnostic_violation_rate": ds["violation_rate"],
                        "diagnostic_status": "ok",
                        "failed_probes": tuple(ps["failed_probes"]),
                    }
                    train_pairs_vs_past.append(TaskPair(ref, (ev_exp,), (ev_past,), **pair_kw))
                    train_pairs_vs_seed.append(TaskPair(ref, (ev_exp,), (ev_seed,), **pair_kw))

        # 5. Suite-level adoption: expert credibly beats past_only_expert & recipe_seed
        dec_past = compare_suite(train_pairs_vs_past, suite.gates, seed="mc-v2-verify", deterministic=True)
        dec_seed = compare_suite(train_pairs_vs_seed, suite.gates, seed="mc-v2-verify", deterministic=True)
        self.assertTrue(dec_past.adopted, dec_past)
        self.assertGreater(dec_past.delta, 0.08)
        self.assertTrue(dec_seed.adopted, dec_seed)
        self.assertGreater(dec_seed.delta, 0.10)

    def test_adversarial_wrong_signed_and_uninoculated_leaking_models_caught(self) -> None:
        bench = Bench.open("microcosm.b1.control@1")
        stage = bench.stage("model_selection")

        # Adversarial dummy: positive dilution response (WRONG sign!), negative P response (WRONG!),
        # positive temp/ND response (WRONG!), AND leaks non-zero response on UNINOCULATED wells!
        def _bad_predict(_state, origins, ctx):
            out = {}
            for cell in ctx.task.cells:
                base = ctx.baseline(origins, cell.key).copy()
                h = cell.horizon
                cum_dil = np.zeros(origins.size, dtype=np.float64)
                for k in range(1, h + 1):
                    cum_dil += np.nan_to_num(origins.future_known("dilution_event", k), nan=0.0)
                p_fut = np.nan_to_num(origins.future_known("phosphorus_wc_pct", h), nan=1.0)
                t_fut = np.nan_to_num(origins.future_known("temperature_c", h), nan=25.0)
                nd_fut = np.nan_to_num(origins.future_known("nd_filter_level", h), nan=0.0)
                # Deliberately opposite ecological signs + leaks on uninoculated wells!
                out[cell.key] = (
                    base
                    + 0.8 * cum_dil
                    - 0.005 * (p_fut - 1.0)
                    + 0.05 * (t_fut - 25.0)
                    + 0.05 * nd_fut
                )
            return out

        bad_solver = SolverSpec(
            id="test.bad_microcosm",
            version=1,
            title="bad",
            doc="bad",
            params=(),
            fit=lambda _o, _c, _p: {},
            predict=_bad_predict,
        )
        rep = run_counterfactual_probe(
            (bad_solver, {}),
            stage.origins.without_labels(),
            bench.context,
            fit_origins=bench.fit_data,
            sample_size=32,
        )
        self.assertFalse(rep["summary"]["all_passed"])
        # EVERY single one of the 16 Block 1 probes MUST fail on this adversarial dummy!
        self.assertEqual(rep["summary"]["failed"], 16, rep["summary"])
        self.assertEqual(rep["summary"]["passed"], 0)

        # Also verify microcosm.ecology@1 catches pre-clip negative density AND zero-inoculation leak!
        ev_exp = bench.evaluate(bench.preset("expert"), "model_selection")
        raw_bad = ev_exp.predicted.copy()
        clipped_bad = ev_exp.predicted.copy()
        # Inject negative raw prediction (-0.4 -> clipped to 0.0) AND non-zero prediction on uninoculated well!
        inoc_syn = stage.origins.past("inoc_synwsp_frac", 0)
        un_idx = int(np.flatnonzero(inoc_syn == 0.0)[0])
        in_idx = int(np.flatnonzero(inoc_syn > 0.0)[0])
        raw_bad[0, in_idx] = -0.4
        clipped_bad[0, in_idx] = 0.0
        raw_bad[0, un_idx] = 0.25
        clipped_bad[0, un_idx] = 0.25

        bad_eval = Evaluation(
            ev_exp.genome,
            stage,
            clipped_bad,
            np.zeros(len(stage.cells), dtype=np.int64),
            raw_predicted=raw_bad,
        )
        diag = evaluate_diagnostics(bad_eval, bench.task.diagnostics)["diagnostics"]["microcosm.ecology@1"]
        self.assertFalse(diag["passed"])
        self.assertGreater(diag["pre_clip_bounds"]["below_lo_count"], 0)
        self.assertEqual(diag["post_clip_bounds"]["below_lo_count"], 0)
        self.assertGreater(diag["pre_clip_zero_inoculation"]["violation_count"], 0)
        self.assertGreater(diag["post_clip_zero_inoculation"]["violation_count"], 0)

    def test_step1_probe_perturbs_only_h1_and_condition_filters_strictly(self) -> None:
        bench = Bench.open("microcosm.b1.control@1")
        stage = bench.stage("model_selection")
        observed_h_deltas: dict[int, list[float]] = {1: [], 2: [], 3: []}
        observed_inocs: list[np.ndarray] = []

        def _spy_predict(_state, origins, ctx):
            observed_inocs.append(origins.past("inoc_synwsp_frac", 0).copy())
            out = {}
            for cell in ctx.task.cells:
                h = cell.horizon
                d1 = origins.future_known("dilution_event", 1)
                if cell.target == "log_synwsp":
                    observed_h_deltas[h].append(float(np.nanmean(origins.future_known("dilution_event", h))))
                out[cell.key] = ctx.baseline(origins, cell.key) - 0.5 * np.nan_to_num(d1, nan=0.0)
            return out

        spy_solver = SolverSpec(
            id="test.spy_step1",
            version=1,
            title="spy",
            doc="spy",
            params=(),
            fit=lambda _o, _c, _p: {},
            predict=_spy_predict,
        )
        single_probe = [
            {
                "name": "spy_dil",
                "column": "dilution_event",
                "delta": 1.0,
                "target": "log_synwsp",
                "expected_sign": -1,
                "perturb_mode": "step_1",
                "condition_column": "inoc_synwsp_frac",
                "condition_gt": 0.0,
                "min_compliance": 1.0,
                "clip": [0.0, 1.0],
            }
        ]
        rep = run_counterfactual_probe(
            (spy_solver, {}),
            stage.origins.without_labels(),
            bench.context,
            probes=single_probe,
            fit_origins=bench.fit_data,
            sample_size=24,
        )
        self.assertTrue(rep["summary"]["all_passed"], rep)
        # Every sampled origin strictly satisfied condition_gt=0.0!
        for inoc_vec in observed_inocs:
            self.assertTrue(np.all(inoc_vec > 0.0))
        # Base vs perturbed: h=1 mean dilution increased (+1.0), while h=2 and h=3 stayed IDENTICAL (no 3x dilution!)
        self.assertGreater(observed_h_deltas[1][1] - observed_h_deltas[1][0], 0.9)
        self.assertAlmostEqual(observed_h_deltas[2][1], observed_h_deltas[2][0], places=12)
        self.assertAlmostEqual(observed_h_deltas[3][1], observed_h_deltas[3][0], places=12)


if __name__ == "__main__":
    unittest.main()
