"""V28 cross-workstream integration tests and 4-run offline ledger replay verification.

Covers every cross-workstream seam and contract across all 4 V28 Wave-1 branches:
1. Contract #1 (`skipped_empty`) end-to-end:
   NEON sparse-sonde (`min_history_finite=4`) + elementwise GEFS backfill (`backfill_vintage_nans`) +
   `aquatics/expert.py` (`diagnostic_status="skipped_empty"`, `n_checked=0`) ->
   `evolver.py` (`evaluate_program_diagnostics` / `_inspect`) ->
   `relay.py` (`_merge_task_diag_records`) ->
   `gates.py` (`evaluate_candidate_gates`) & `loop.py` (`_evaluate_outer_v2_gates`):
   non-deadlock when both candidate & incumbent have `stage_origins == 0`, strict fail-closed whenever
   `stage_origins > 0` or incumbent is non-empty.
2. Contract #2 + Resume Model Override end-to-end:
   `service.py` `POST /api/evolutions` (`deadline_unix`, `holdout_verify_reserve_seconds`,
   `auto_verify_on_finish`) and `POST /api/evolutions/{run}/resume` (`model`, `evolver_model`,
   `deadline_unix`, `holdout_verify_reserve_seconds`, `auto_verify_on_finish`, `concurrency`, `force`) ->
   `lifecycle.py` `claim_resume` -> `fold.py` (`view["config"]`, `EVENT_KINDS`, `voi_reprobe_checked`) ->
   `loop.py` (`EvolveConfig`, `_measurement_config`, `run_models`). Includes resuming real interrupted
   `gh1_mode_a` (`evo:e1fb55ed1b1c`) and `lake1_mode_b` (`evo:495e58290d96`) ledgers onto
   `token-plan/Sage-S2.1-Flash-Data` without corrupting prior rounds or ledger hash chains.
3. Contract #3 (`sibling_screens_path`) end-to-end:
   `loop.py` parallel beam -> `run_evolver` -> `EvolverTools.screen_templates` thread-safe JSONL sharing
   and cross-branch duplicate detection.
4. Contract #4 + Telemetry end-to-end:
   `runner.py` (`explicit_keep_start`, `scored_start`, split slow-stream telemetry) ->
   `loop.py` (`_is_provider_starved`, `_episode_health_fields`, `_run_incumbent_voi_probe`,
   `_evaluate_outer_v2_gates`) ->
   `tools.py` (`summarize_local_probes`, `apply_probe_non_regression_guard`) ->
   `gates.py` (`incumbent_active_control_pass_rate`, per-group floors) ->
   `experience.py` deterministic `template_task_deltas` tradeoff attribution.
5. Offline replays against `v28_audit/` (`gh1_mode_b`, `cd1_mode_a`, `gh1_mode_a`, `lake1_mode_b`).
6. `client.js` & both Colab V16 notebooks default to `token-plan/Sage-S2.1-Flash-Data` and match
   `service.py` launch/resume API schemas 100%.
"""

from __future__ import annotations

import ast
import json
import math
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.domains import load_domains
from ecogym.domains.aquatics import expert as aq_expert
from ecogym.domains.aquatics import loader as aq_loader
from ecogym.episodes import gateway as gw_mod
from ecogym.episodes.gateway import Gateway
from ecogym.episodes.history import fold_episode
from ecogym.episodes.judge import Limits
from ecogym.episodes.models import ArtifactStore, ModelBroker, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.runner import _is_slow_stream_provider_starved, _make_budget_hint_callback
from ecogym.episodes.tools import (
    WALK_FORWARD_SELECTION,
    apply_probe_non_regression_guard,
    summarize_local_probes,
)
from ecogym.evaluation.gates import (
    GatePolicy,
    evaluate_candidate_gates,
)
from ecogym.evaluation.harness import Evaluation, Genome
from ecogym.evaluation.suite import TaskPair, compare_suite
from ecogym.evolution import beam as beam_mod
from ecogym.evolution import experience as experience_mod
from ecogym.evolution import loop as loop_mod
from ecogym.evolution import relay as relay_mod
from ecogym.evolution.evolver import (
    EvolverTools,
    evaluate_program_diagnostics,
    run_evolver,
)
from ecogym.evolution.fold import EVENT_KINDS, fold
from ecogym.evolution.lifecycle import claim_resume, run_models
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    _episode_health_fields,
    _is_provider_starved,
)
from ecogym.harness import resolve, seed
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.protocol.partitions import four_stage as partition_split
from ecogym.service import EVOLVE_FIELDS, LIMIT_FIELDS, TIMEOUT_FIELDS, ApiError, Service
from ecogym.task.spec import Target, task_spec
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CLIENT_JS = _REPO_ROOT / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
_V16_MODE_A_NB = _REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb"
_V16_MODE_B_NB = _REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb"
_DEFAULT_V28_AUDIT_ROOT = Path(
    "/Users/jiezhou/.gemini/antigravity/brain/2b60f15a-9d35-4472-a6ff-293f2f96dd74/scratch/v28_audit"
)


def _v28_audit_root() -> Path | None:
    override = os.environ.get("ECOGYM_V28_AUDIT_DIR", "").strip()
    cand = Path(override).expanduser() if override else _DEFAULT_V28_AUDIT_ROOT
    return cand if cand.is_dir() else None


def _load_event_body(ledger_path: Path, seq: int) -> dict[str, Any]:
    con = sqlite3.connect(str(ledger_path))
    try:
        row = con.execute("SELECT body FROM events WHERE seq = ?", (int(seq),)).fetchone()
        assert row is not None, f"missing seq {seq} in {ledger_path}"
        return json.loads(row[0])
    finally:
        con.close()


def _seed_stopped_run(
    ledger_path: Path,
    run_id: str = "evo:v28resume01",
    *,
    model: str = "token-plan/Sage-S2.1-Flash",
    evolver_model: str = "token-plan/Sage-S2.1-Flash",
    concurrency: int = 16,
) -> None:
    cfg = EvolveConfig(
        suite="greenhouse.wide.climate@2",
        concurrency=concurrency,
        model=model,
        evolver_model=evolver_model,
    )
    with Ledger(ledger_path) as ledger:
        ledger.append(
            run_id,
            "evolve_started",
            {
                "label": "v28-resume-test",
                "config": cfg.to_dict(),
                "suite": {"id": cfg.suite, "title": "test", "digest": "abc", "train": [], "holdout_tasks": 0},
                "seed": {"digest": "deadbeef1234", "name": "seed", "summary": "seed"},
            },
        )
        ledger.append(
            run_id,
            "evolve_failed",
            {
                "error": "ServiceDown: token-plan/Sage-S2.1-Flash refuses requests (404)",
                "stopped": False,
                "reason": "service_down",
            },
        )


# ---------------------------------------------------------------------------
# 1. Contract #1 End-to-End: Aquatics Sparse-Sonde + GEFS Backfill + skipped_empty
# ---------------------------------------------------------------------------


class TestV28Contract1AquaticsAndSkippedEmptyEndToEnd(unittest.TestCase):
    def test_neon_sparse_sonde_gefs_backfill_and_skipped_empty_chain_end_to_end(self) -> None:
        load_domains()
        # 1a) Verify neon_lakes.toml wires min_history_finite=4 and elementwise GEFS backfill preserves real values
        lake_task = task_spec("aquatics.neon.lakes@1:BARC")
        self.assertEqual(lake_task.protocol.min_history_finite, 4)

        # Elementwise GEFS backfill preserves finite real GEFS bit-for-bit while filling pre-GEFS NaNs from weather
        steps_w = np.arange(10_000, 10_005, dtype=np.int64)
        real_nwp = np.array([[np.nan], [np.nan], [19.5], [np.nan], [21.25]], dtype=np.float64)
        vspec = {"nwp_air_temperature": ColumnSpec("nwp_air_temperature", "known_future", "C")}
        merged = aq_loader.backfill_vintage_nans(
            {"nwp_air_temperature": real_nwp.copy()},
            dataset_id="aquatics.neon_lakes",
            episode="BARC",
            steps=steps_w,
            weather={"air_temperature": np.array([15.0, 16.0, 18.0, 20.0, 22.0], dtype=np.float64)},
            vintage_specs=vspec,
            max_horizon=1,
            steps_per_day=1,
        )
        self.assertEqual(float(merged["nwp_air_temperature"][2, 0]), 19.5)
        self.assertEqual(float(merged["nwp_air_temperature"][4, 0]), 21.25)
        self.assertTrue(bool(np.all(np.isfinite(merged["nwp_air_temperature"][:4, 0]))))

        # 1b) Sparse-sonde origins + partition calibration guard recover eligible calibration_uq origins
        n_days = 400
        times = np.arange(10_000, 10_000 + n_days, dtype=np.int64)
        temp = np.full(n_days, np.nan, dtype=np.float64)
        do_val = np.full(n_days, np.nan, dtype=np.float64)
        # Sparse sonde with intermittent missing days inside every 14-day window (breaks contiguous history=14,
        # succeeds cleanly under min_history_finite=4)
        for i in range(n_days):
            if i % 3 != 1:
                temp[i] = 16.0 + 4.0 * math.sin(i / 20.0)
                do_val[i] = 8.5 + 0.5 * math.cos(i / 20.0)
        specs = {
            "water_temperature": ColumnSpec("water_temperature", "state", "C"),
            "dissolved_oxygen": ColumnSpec("dissolved_oxygen", "state", "mg/L"),
        }
        frame = Frame.build("aquatics.sparse_syn", "1d", [("BARC", times, {"water_temperature": temp,
                                                                           "dissolved_oxygen": do_val})], specs)
        base_syn = synthetic_task(
            id="aquatics.sparse_syn@1",
            dataset="aquatics.sparse_syn",
            episodes=("BARC",),
            targets=(Target("water_temperature", 0.5), Target("dissolved_oxygen", 0.5)),
            horizons=(1,),
            history_steps=14,
            block_steps=7,
            season_steps=7,
        )
        daily_proto = replace(base_syn.protocol, embargo=1, feedback_gap=1, min_uq_rows=7, min_uq_blocks=1)
        sparse_task = replace(
            base_syn,
            protocol=replace(daily_proto, min_history_finite=4),
            diagnostics=({"name": "water_physics", "id": "aquatics.water_physics@1"},),
        )
        parts = partition_split(frame, sparse_task, sparse_task.episodes)
        self.assertIn("calibration_uq", parts.intervals)
        sparse_bench = synthetic_bench(task=sparse_task, frame=frame)
        self.assertGreater(sparse_bench.stage("calibration_uq").size, 0)

        # 1c) Empty stage (stage_origins == 0): aquatics/expert.py -> evolver.py -> relay.py -> gates.py -> loop.py
        empty_task = replace(
            sparse_task,
            id="aquatics.empty_stage@1",
            protocol=replace(daily_proto, min_history_finite=None),
        )
        # All-NaN sonde produces 0 eligible origins on every stage
        nan_frame = Frame.build(
            "aquatics.sparse_syn",
            "1d",
            [("BARC", times, {"water_temperature": np.full(n_days, np.nan),
                              "dissolved_oxygen": np.full(n_days, np.nan)})],
            specs,
        )
        empty_bench = synthetic_bench(task=empty_task, frame=nan_frame)
        empty_stage = empty_bench.stage("model_selection")
        self.assertEqual(empty_stage.size, 0)
        empty_eval = Evaluation(
            Genome("cand", {}),
            empty_stage,
            np.empty((len(empty_stage.cells), 0), dtype=np.float64),
            np.zeros(len(empty_stage.cells), dtype=np.int64),
            raw_predicted=np.empty((len(empty_stage.cells), 0), dtype=np.float64),
        )

        # Producer: aquatics/expert.py emits diagnostic_status="skipped_empty", n_checked=0
        raw_diag = aq_expert._compute_water_physics_diagnostic(empty_eval, {}, None)
        self.assertEqual(raw_diag["diagnostic_status"], "skipped_empty")
        self.assertEqual(raw_diag["n_checked"], 0)
        self.assertTrue(math.isnan(raw_diag["violation_rate"]))

        # Consumer 1: evolver.py evaluate_program_diagnostics normalizes NaN -> None with stage_origins=0
        ev_diag = evaluate_program_diagnostics(empty_bench, empty_eval)
        assert ev_diag is not None
        self.assertEqual(ev_diag["diagnostic_status"], "skipped_empty")
        self.assertEqual(ev_diag["stage_origins"], 0)
        self.assertEqual(ev_diag["n_checked"], 0)
        self.assertIsNone(ev_diag["violation_rate"])

        # Consumer 2: relay.py _merge_task_diag_records preserves skipped_empty & stage_origins=0
        merged_diag = relay_mod._merge_task_diag_records([ev_diag])
        assert merged_diag is not None
        self.assertEqual(merged_diag["diagnostic_status"], "skipped_empty")
        self.assertEqual(merged_diag["stage_origins"], 0)
        self.assertIsNone(merged_diag["violation_rate"])

        # Consumer 3: gates.py evaluate_candidate_gates skips when BOTH candidate & incumbent have stage_origins==0
        policy = GatePolicy(max_diagnostic_violation_rate=0.05)
        ok_pair = TaskPair(
            task="aquatics.empty_stage@1",
            candidate=0.10,
            incumbent=0.05,
            diagnostic_violation_rate=None,
            diagnostic_status="skipped_empty",
        )
        verdict_empty_both = evaluate_candidate_gates(
            [ok_pair],
            {"aquatics.empty_stage@1": merged_diag},
            policy,
            incumbent_diagnostics={"aquatics.empty_stage@1": dict(merged_diag)},
        )
        self.assertTrue(verdict_empty_both.ok, verdict_empty_both)
        self.assertTrue(
            any("diagnostic_skipped_empty:aquatics.empty_stage@1" in w for w in verdict_empty_both.warnings)
        )

        # Fail-closed check A: stage_origins > 0 with skipped_empty MUST FAIL CLOSED!
        verdict_nonempty_stage = evaluate_candidate_gates(
            [ok_pair],
            {"aquatics.empty_stage@1": {"diagnostic_status": "skipped_empty", "violation_rate": None,
                                        "stage_origins": 24}},
            policy,
            incumbent_diagnostics={"aquatics.empty_stage@1": dict(merged_diag)},
        )
        self.assertFalse(verdict_nonempty_stage.ok)
        self.assertEqual(
            verdict_nonempty_stage.diagnostic_errors.get("aquatics.empty_stage@1"),
            "skipped_empty_nonempty_stage",
        )

        # Fail-closed check B: incumbent had non-empty diagnostics while candidate emitted skipped_empty -> FAIL CLOSED!
        verdict_inc_nonempty = evaluate_candidate_gates(
            [ok_pair],
            {"aquatics.empty_stage@1": dict(merged_diag)},
            policy,
            incumbent_diagnostics={
                "aquatics.empty_stage@1": {"diagnostic_status": "ok", "violation_rate": 0.0, "stage_origins": 24}
            },
        )
        self.assertFalse(verdict_inc_nonempty.ok)
        self.assertEqual(
            verdict_inc_nonempty.diagnostic_errors.get("aquatics.empty_stage@1"),
            "skipped_empty_incumbent_nonempty",
        )

        # Consumer 4: loop.py _evaluate_outer_v2_gates integrates end-to-end cleanly
        fake_evo = object.__new__(Evolution)
        fake_evo.suite = SimpleNamespace(gates=SuiteGates(max_diagnostic_violation_rate=0.05))
        fake_evo.benches = {"aquatics.empty_stage@1": empty_bench}
        loop_verdict = fake_evo._evaluate_outer_v2_gates(
            [ok_pair],
            {"aquatics.empty_stage@1": [{"diagnostics": dict(ev_diag)}]},
        )
        self.assertTrue(loop_verdict.ok, loop_verdict)


# ---------------------------------------------------------------------------
# 2. Contract #2 + Resume Model Override End-to-End (service/lifecycle/fold/loop)
# ---------------------------------------------------------------------------


class TestV28Contract2DeadlineAndResumeModelOverrideEndToEnd(unittest.TestCase):
    def test_service_start_and_resume_overrides_validate_persist_and_fold(self) -> None:
        load_domains()
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            svc = Service(lp)

            # 1) EVOLVE_FIELDS and catalog defaults expose deadline_unix, holdout_verify_reserve_seconds,
            #    and auto_verify_on_finish for POST /api/evolutions
            for key in ("deadline_unix", "holdout_verify_reserve_seconds", "auto_verify_on_finish"):
                self.assertIn(key, EVOLVE_FIELDS)
            defaults = svc.catalog()["evolve_defaults"]
            self.assertIsNone(defaults["deadline_unix"])
            self.assertAlmostEqual(defaults["holdout_verify_reserve_seconds"], 2400.0)
            self.assertIs(defaults["auto_verify_on_finish"], False)

            # 2) POST /api/evolutions accepts deadline_unix + holdout_verify_reserve_seconds + auto_verify_on_finish
            bench = synthetic_bench()
            fake_suite = SimpleNamespace(
                id="synthetic",
                title="Synthetic",
                train=[bench.task.id],
                holdout=[],
                repeats=1,
                digest="sd",
                gates=SuiteGates(test="t", confidence=0.95),
                tasks=lambda _: [bench.task],
            )
            fake_seed = SimpleNamespace(
                digest="seed12345678",
                name="seed",
                summary="seed",
                agent=SimpleNamespace(model="token-plan/Sage-S2.1-Flash-Data", reasoning_effort="high"),
                root=Path(tmp),
            )
            launched_cfgs: list[EvolveConfig] = []

            def _capture_launch(_run_id: str, evo: Any) -> None:
                launched_cfgs.append(evo.config)

            dl = round(time.time() + 23.2 * 3600.0, 2)
            with (
                mock.patch("ecogym.service.suite_spec", return_value=fake_suite, create=True),
                mock.patch("ecogym.task.suite.suite_spec", return_value=fake_suite),
                mock.patch("ecogym.evolution.loop.suite_spec", return_value=fake_suite),
                mock.patch("ecogym.evolution.loop.resolve", return_value=fake_seed),
                mock.patch("ecogym.service._suite_readiness", return_value={"train_data_ready": True,
                                                                            "train_missing_datasets": []}),
                mock.patch("ecogym.evolution.loop.behavior_digest", return_value="beh123"),
                mock.patch.object(svc, "_launch", side_effect=_capture_launch),
            ):
                started = svc.start_evolution({
                    "suite": "synthetic",
                    "model": "token-plan/Sage-S2.1-Flash-Data",
                    "evolver_model": "token-plan/Sage-S2.1-Flash-Data",
                    "deadline_unix": dl,
                    "holdout_verify_reserve_seconds": 1800.0,
                    "auto_verify_on_finish": True,
                })
            self.assertEqual(len(launched_cfgs), 1)
            self.assertEqual(launched_cfgs[0].model, "token-plan/Sage-S2.1-Flash-Data")
            self.assertEqual(launched_cfgs[0].evolver_model, "token-plan/Sage-S2.1-Flash-Data")
            self.assertAlmostEqual(launched_cfgs[0].deadline_unix or 0.0, dl, places=2)
            self.assertAlmostEqual(launched_cfgs[0].holdout_verify_reserve_seconds, 1800.0, places=2)
            self.assertTrue(launched_cfgs[0].auto_verify_on_finish)
            with Ledger(lp) as ledger:
                view_started = fold(ledger.events(started["run_id"]))
            self.assertAlmostEqual(view_started["config"]["deadline_unix"], dl, places=2)
            self.assertTrue(view_started["config"]["auto_verify_on_finish"])

            # 3) POST /api/evolutions/{run}/resume rejects invalid overrides BEFORE calling claim_resume
            _seed_stopped_run(lp, "evo:v28bad")
            with Ledger(lp) as ledger:
                seq_before = ledger.last_seq()
            for bad_body in (
                {"model": "   "},
                {"model": 123},
                {"evolver_model": "invalid-bare-model"},
                {"deadline_unix": -10.0},
                {"holdout_verify_reserve_seconds": -1.0},
                {"concurrency": 0},
            ):
                with (
                    mock.patch.object(svc, "_launch", side_effect=AssertionError("must not launch")),
                    self.assertRaises(ApiError) as ctx_err,
                ):
                    svc.resume_evolution("evo:v28bad", bad_body)
                self.assertEqual(ctx_err.exception.status.value, 400, (bad_body, ctx_err.exception))
            with Ledger(lp) as ledger:
                self.assertEqual(ledger.last_seq(), seq_before)

            # 4) Valid resume overrides persist ONLY provided keys on evolve_resumed and fold into view["config"]
            _seed_stopped_run(lp, "evo:v28good")
            resumed_cfgs: list[EvolveConfig] = []

            def _capture_resume(_run_id: str, evo: Any) -> None:
                resumed_cfgs.append(evo.config)

            dl_resume = round(time.time() + 20.0 * 3600.0, 2)
            with mock.patch.object(svc, "_launch", side_effect=_capture_resume):
                resp = svc.resume_evolution(
                    "evo:v28good",
                    {
                        "model": "token-plan/Sage-S2.1-Flash-Data",
                        "evolver_model": "token-plan/Sage-S2.1-Flash-Data",
                        "deadline_unix": dl_resume,
                        "holdout_verify_reserve_seconds": 2100.0,
                        "auto_verify_on_finish": True,
                    },
                )
            self.assertEqual(resp["run_id"], "evo:v28good")
            self.assertTrue(resp["resumed"])
            self.assertEqual(resp["model"], "token-plan/Sage-S2.1-Flash-Data")
            self.assertEqual(resp["evolver_model"], "token-plan/Sage-S2.1-Flash-Data")
            self.assertAlmostEqual(resp["deadline_unix"], dl_resume, places=2)
            self.assertAlmostEqual(resp["holdout_verify_reserve_seconds"], 2100.0, places=2)
            self.assertTrue(resp["auto_verify_on_finish"])
            self.assertNotIn("concurrency", resp)  # unprovided keys are omitted!

            self.assertEqual(len(resumed_cfgs), 1)
            self.assertEqual(resumed_cfgs[0].model, "token-plan/Sage-S2.1-Flash-Data")
            self.assertEqual(resumed_cfgs[0].evolver_model, "token-plan/Sage-S2.1-Flash-Data")
            self.assertAlmostEqual(resumed_cfgs[0].deadline_unix or 0.0, dl_resume, places=2)
            self.assertAlmostEqual(resumed_cfgs[0].holdout_verify_reserve_seconds, 2100.0, places=2)
            self.assertTrue(resumed_cfgs[0].auto_verify_on_finish)

            with Ledger(lp) as ledger:
                ledger.verify()
                evs = ledger.events("evo:v28good")
                resumed_ev = next(e for e in reversed(evs) if e.kind == "evolve_resumed")
                self.assertNotIn("concurrency", resumed_ev.body)
                self.assertEqual(resumed_ev.body["model"], "token-plan/Sage-S2.1-Flash-Data")
                self.assertEqual(resumed_ev.body["evolver_model"], "token-plan/Sage-S2.1-Flash-Data")
                self.assertTrue(resumed_ev.body["auto_verify_on_finish"])
                folded = fold(evs)
            cfg_folded = EvolveConfig.from_dict(folded["config"])
            self.assertEqual(cfg_folded.model, "token-plan/Sage-S2.1-Flash-Data")
            self.assertEqual(cfg_folded.evolver_model, "token-plan/Sage-S2.1-Flash-Data")
            self.assertAlmostEqual(cfg_folded.deadline_unix or 0.0, dl_resume, places=2)
            self.assertAlmostEqual(cfg_folded.holdout_verify_reserve_seconds, 2100.0, places=2)
            self.assertTrue(cfg_folded.auto_verify_on_finish)
            self.assertEqual(
                run_models(cfg_folded, "deadbeef1234"),
                ["token-plan/Sage-S2.1-Flash-Data"],
            )

            # 5) voi_reprobe_checked is natively in fold.EVENT_KINDS and folded by fold() & Service.evolution()
            self.assertIn("voi_reprobe_checked", EVENT_KINDS)
            with Ledger(lp) as ledger:
                ledger.append(
                    "evo:v28good",
                    "voi_reprobe_checked",
                    {"generation": 3, "incumbent": "deadbeef1234", "positive_voi": False, "decision": "fast_track"},
                )
            evo_view = svc.evolution("evo:v28good")
            self.assertEqual(len(evo_view.get("voi_reprobes") or []), 1)
            self.assertEqual(evo_view["voi_reprobes"][0]["decision"], "fast_track")

            # 6) Direct claim_resume validation rejects bad types/values
            with self.assertRaises(ValueError):
                claim_resume(lp, "evo:v28good", by="user", force=True, deadline_unix=0.0)
            with self.assertRaises(ValueError):
                claim_resume(lp, "evo:v28good", by="user", force=True, auto_verify_on_finish="yes")  # type: ignore[arg-type]

    def test_real_interrupted_gh1_mode_a_and_lake1_mode_b_resume_onto_sage_data(self) -> None:
        audit_root = _v28_audit_root()
        if audit_root is None:
            self.skipTest("v28_audit directory not available")
        cases = [
            (audit_root / "latest_pull" / "gh1_mode_a" / "ledger.sqlite3", "evo:e1fb55ed1b1c", 4),
            (audit_root / "latest_pull" / "lake1_mode_b" / "ledger.sqlite3", "evo:495e58290d96", 3),
        ]
        load_domains()
        for src_lp, run_id, expected_fin_rounds in cases:
            if not src_lp.is_file():
                continue
            with self.subTest(run_id=run_id), tempfile.TemporaryDirectory() as tmp:
                dst_lp = Path(tmp) / "ledger.sqlite3"
                shutil.copy2(src_lp, dst_lp)
                with Ledger(dst_lp) as ledger:
                    before = fold(ledger.events(run_id))
                self.assertEqual(before["status"], "failed")
                self.assertEqual(before["config"]["model"], "token-plan/Sage-S2.1-Flash")
                prior_fin = [r for r in before["rounds"] if r.get("finished")]
                self.assertEqual(len(prior_fin), expected_fin_rounds)
                prior_incumbent = before["incumbent"]

                svc = Service(dst_lp)
                launched: list[EvolveConfig] = []
                dl = round(time.time() + 23.2 * 3600.0, 2)
                with (
                    mock.patch("ecogym.evolution.loop._preflight_model_tools"),
                    mock.patch.object(
                        svc,
                        "_launch",
                        side_effect=lambda _rid, ev, bucket=launched: bucket.append(ev.config),
                    ),
                ):
                    res = svc.resume_evolution(
                        run_id,
                        {
                            "model": "token-plan/Sage-S2.1-Flash-Data",
                            "evolver_model": "token-plan/Sage-S2.1-Flash-Data",
                            "deadline_unix": dl,
                            "auto_verify_on_finish": True,
                        },
                    )
                self.assertTrue(res["resumed"])
                self.assertEqual(len(launched), 1)
                self.assertEqual(launched[0].model, "token-plan/Sage-S2.1-Flash-Data")
                self.assertEqual(launched[0].evolver_model, "token-plan/Sage-S2.1-Flash-Data")
                self.assertTrue(launched[0].auto_verify_on_finish)

                with Ledger(dst_lp) as ledger:
                    ledger.verify()
                    after = fold(ledger.events(run_id))
                self.assertEqual(after["status"], "running")
                self.assertEqual(after["incumbent"], prior_incumbent)
                self.assertEqual(len([r for r in after["rounds"] if r.get("finished")]), expected_fin_rounds)
                self.assertEqual(after["config"]["model"], "token-plan/Sage-S2.1-Flash-Data")
                self.assertEqual(after["config"]["evolver_model"], "token-plan/Sage-S2.1-Flash-Data")
                self.assertAlmostEqual(after["config"]["deadline_unix"], dl, places=2)
                self.assertTrue(after["config"]["auto_verify_on_finish"])
                models_after = run_models(EvolveConfig.from_dict(after["config"]), after["incumbent"])
                self.assertEqual(models_after, ["token-plan/Sage-S2.1-Flash-Data"])
                self.assertNotIn("token-plan/Sage-S2.1-Flash", models_after)


# ---------------------------------------------------------------------------
# 3. Contract #3 End-to-End: loop.py -> run_evolver -> EvolverTools sibling_screens_path
# ---------------------------------------------------------------------------


class TestV28Contract3SiblingScreensEndToEnd(unittest.TestCase):
    def test_parallel_beam_sibling_screens_jsonl_handoff_end_to_end(self) -> None:
        bench = synthetic_bench(task=synthetic_task(id="sib.t1@1", dataset="g_sib"), frame=synthetic_frame(days=20))
        inc = resolve("seed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            sib_jsonl = root / "drafts" / "g1_sibling_screens.jsonl"
            sib_jsonl.parent.mkdir(parents=True, exist_ok=True)

            # Verify loop.py _run_evolver_session forwards sibling_screens_path into run_evolver
            evo = object.__new__(Evolution)
            evo.ledger_path = lp
            evo.config = EvolveConfig(suite="greenhouse.wide.climate@2", beam_width=2, candidates=2)
            evo.tasks = [bench.task]
            evo.benches = {bench.task.id: bench}
            evo.suite = SimpleNamespace(
                id="syn", train=[bench.task.id], holdout=[], gates=SuiteGates(), tasks=lambda _: [bench.task]
            )
            evo._drafts_dir = lambda _rid: root / "drafts"  # type: ignore[method-assign]

            seen_sib_paths: list[Path | None] = []

            def _fake_run_evolver(*_args: Any, **kwargs: Any) -> dict[str, Any]:
                seen_sib_paths.append(kwargs.get("sibling_screens_path"))
                return {
                    "candidates": [],
                    "rejected": [],
                    "evolver": {"status": "finished", "model": "token-plan/Sage-S2.1-Flash-Data"},
                }

            # Verify _filter_optional_kwargs keeps sibling_screens_path on real run_evolver
            filtered = loop_mod._filter_optional_kwargs(run_evolver, {"sibling_screens_path": sib_jsonl})
            self.assertEqual(filtered.get("sibling_screens_path"), sib_jsonl)

            # Now test real concurrent thread-safe JSONL sharing across 2 EvolverTools branches
            inc_rep = {bench.task.id: {"status": "ok", "score": 0.20, "coverage": 1.0, "origins": 40,
                                       "cells": [{"cell": "y@1", "skill": 0.20}], "errors": [], "stderr": ""}}
            cand_rep = {bench.task.id: {"status": "ok", "score": 0.215, "coverage": 1.0, "origins": 40,
                                        "cells": [{"cell": "y@1", "skill": 0.215}], "errors": [], "stderr": ""}}

            def _mk_tools(sub: str, bid: str) -> EvolverTools:
                t_root = root / sub
                (t_root / "work" / "evidence").mkdir(parents=True, exist_ok=True)
                return EvolverTools(
                    root=t_root,
                    incumbent=inc,
                    names=("a",),
                    tag=bid,
                    smoke=bench,
                    others=[],
                    runtime=SimpleNamespace(),
                    limits=Limits(),
                    forbidden=(),
                    deadline=clock.now() + 600.0,
                    usage=dict,
                    event=lambda *_: None,
                    generation=1,
                    sibling_screens_path=sib_jsonl,
                    branch_id=bid,
                )

            t1 = _mk_tools("branch1", "beam-b1")
            t2 = _mk_tools("branch2", "beam-b2")
            base_code = (seed().root / "template" / "predictor.py").read_text(encoding="utf-8") + "\n# shared_v28\n"
            for ti, vname in ((t1, "v_alpha"), (t2, "v_beta")):
                vdir = ti.work / "variants" / vname
                vdir.mkdir(parents=True, exist_ok=True)
                (vdir / "predictor.py").write_text(base_code, encoding="utf-8")

            b1_done = threading.Event()
            outs: dict[str, dict[str, Any]] = {}

            def _worker(ti: EvolverTools, vname: str, is_first: bool) -> None:
                if not is_first:
                    b1_done.wait(timeout=5.0)
                with (
                    mock.patch.object(ti, "incumbent_smoke", return_value=inc_rep),
                    mock.patch.object(ti, "incumbent_pre_smoke", return_value={}),
                    mock.patch.object(ti, "_judge_template", return_value=cand_rep),
                    mock.patch.object(ti, "_attach_pre_screen", return_value=None),
                ):
                    outs[vname] = ti.screen_templates([vname], scope="full")
                if is_first:
                    b1_done.set()

            th1 = threading.Thread(target=_worker, args=(t1, "v_alpha", True))
            th2 = threading.Thread(target=_worker, args=(t2, "v_beta", False))
            th1.start()
            th2.start()
            th1.join(timeout=15.0)
            th2.join(timeout=15.0)
            self.assertFalse(th1.is_alive())
            self.assertFalse(th2.is_alive())

            # Branch 2 sees Branch 1's screened variant and receives sibling_duplicate_warning
            self.assertIn("sibling_screens", outs["v_beta"])
            self.assertTrue(any(s.get("branch_id") == "beam-b1" for s in outs["v_beta"]["sibling_screens"]))
            self.assertTrue(outs["v_beta"]["variants"][0].get("sibling_duplicate_warning"))
            self.assertTrue((t2.work / "evidence" / "sibling_screens.md").is_file())
            rows = [json.loads(ln) for ln in sib_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["branch_id"] for r in rows}, {"beam-b1", "beam-b2"})


# ---------------------------------------------------------------------------
# 4. Contract #4 + Telemetry Seam End-to-End (runner -> tools -> loop -> gates -> experience)
# ---------------------------------------------------------------------------


class TestV28Contract4TelemetryAndGatesEndToEnd(unittest.TestCase):
    def test_runner_to_loop_split_starvation_and_explicit_keep_start_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(
                key="sk-test",
                token="tok",
                log_path=Path(tmp) / "gw.jsonl",
                token_budget=200_000,
                deadline=clock.now() + 1800.0,
            )
            try:
                # Healthy long thinking stream (lake1_mode_b profile): high excess_slow_wait, 0 stall, >= 12 tok/s
                gw.slow_call_count = 9
                gw.excess_slow_wait_seconds = 803.4
                gw.llm_wait_seconds = 1777.5
                gw.ttfb_excess_seconds = 0.0
                gw.stream_pause_seconds = 19.9
                gw.output_tokens = 45_000
                sess = SimpleNamespace(
                    status="timeout",
                    exit_code=1,
                    seconds=1824.0,
                    tokens=1_472_892,
                    llm_calls=12,
                    answered_calls=12,
                )
                tools = SimpleNamespace(
                    evaluations=0,
                    submissions=[],
                    kept_start=None,
                    final=lambda: None,
                    best_passing_eval=lambda: None,
                )
                starved, telem = _is_slow_stream_provider_starved(sess, tools, budget=1800.0, gateway=gw)
                self.assertFalse(starved)
                self.assertGreaterEqual(telem["streaming_tokens_per_sec"], 12.0)

                # Runner -> loop seam: loop._is_provider_starved AND _episode_health_fields MUST stay False!
                ep_finished = {
                    "status": "timeout",
                    "exit_code": 1,
                    "local_evaluations": 0,
                    "submissions": 0,
                    "kept_start": False,
                    "explicit_keep_start": False,
                    "scored_start": True,
                    "provider_starved": starved,
                    **telem,
                    "stats": {
                        "provider_starved": starved,
                        "explicit_keep_start": False,
                        "scored_start": True,
                        **telem,
                    },
                }
                self.assertFalse(_is_provider_starved(ep_finished))
                health = _episode_health_fields(ep_finished, budget_seconds=1800.0)
                self.assertIs(health.get("explicit_keep_start"), False)
                self.assertIs(health.get("provider_starved"), False)
                self.assertFalse(_is_provider_starved(health))
                self.assertAlmostEqual(health["excess_slow_wait_seconds"], 803.4, places=1)
            finally:
                gw.close()

    def test_tools_probes_to_loop_and_gates_active_control_non_regression_and_experience(self) -> None:
        # 1) tools.py: summarize_local_probes + apply_probe_non_regression_guard blocks 100% -> 80% AND invariance drop
        active_9 = [
            {"name": f"act_{i}->temp", "column": f"u{i}", "target": "temp", "expected_sign": 1, "status": "passed"}
            for i in range(9)
        ]
        inv_ok = {"name": "co2->temp_neutral", "column": "co2", "target": "temp", "expected_sign": 0,
                  "status": "passed"}
        inv_bad = {**inv_ok, "status": "failed"}
        start_raw = {"summary": {"total": 10, "passed": 10, "failed": 0, "skipped": 0}, "probes": [*active_9, inv_ok]}
        cand_inv_bad_raw = {
            "summary": {"total": 10, "passed": 9, "failed": 1, "skipped": 0},
            "probes": [*active_9, inv_bad],
        }
        cand_drop20_raw = {
            "summary": {"total": 10, "passed": 8, "failed": 2, "skipped": 0},
            "probes": [*active_9[:7], {**active_9[7], "status": "failed"}, {**active_9[8], "status": "failed"}, inv_ok],
        }
        s_sum = summarize_local_probes(start_raw, sample_size=8)
        c_sum = summarize_local_probes(cand_inv_bad_raw, sample_size=8)
        c_drop = summarize_local_probes(cand_drop20_raw, sample_size=8)
        assert s_sum is not None and c_sum is not None and c_drop is not None
        self.assertEqual(s_sum["active_control_pass_rate"], 1.0)
        self.assertEqual(s_sum["invariance_pass_rate"], 1.0)
        self.assertEqual(c_sum["invariance_pass_rate"], 0.0)
        sel_ok = {"policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed"}
        # 100% -> 90% (within 15% overall drop cap) STILL blocked on zero-tolerance invariance regression!
        res_inv, _ = apply_probe_non_regression_guard(
            sel_ok, c_sum, s_sum, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertFalse(res_inv["passed"])
        self.assertEqual(res_inv["reason"], "probe_invariance_regression")
        # 100% -> 80% blocked cleanly (never clamped downward to 0.70!)
        res_drop, _ = apply_probe_non_regression_guard(
            sel_ok, c_drop, s_sum, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertFalse(res_drop["passed"])
        self.assertEqual(res_drop["reason"], "probe_regression_above_cap")

        # 2) loop.py _evaluate_outer_v2_gates -> gates.py blocks active_control drop (-10pp) even if overall passes
        fake_evo = object.__new__(Evolution)
        fake_evo.suite = SimpleNamespace(
            gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.05)
        )
        fake_evo.benches = {}
        pairs = [
            TaskPair(
                task="mc.b1@1",
                candidate=0.35,
                incumbent=0.33,
                probe_passed=False,
                probe_pass_rate=0.90,
                probe_status="failed",
                active_control_pass_rate=0.75,
                active_control_total=12,
                incumbent_probe_pass_rate=0.95,
            ),
            TaskPair(
                task="mc.b2@1",
                candidate=0.45,
                incumbent=0.43,
                probe_passed=False,
                probe_pass_rate=0.90,
                probe_status="failed",
                active_control_pass_rate=0.75,
                active_control_total=12,
                incumbent_probe_pass_rate=0.95,
            ),
        ]
        inc_entries = {
            "mc.b1@1": [{"probes": {"probe_status": "failed", "probe_pass_rate": 0.95,
                                    "active_control_pass_rate": 0.85, "active_control_total": 12}}],
            "mc.b2@1": [{"probes": {"probe_status": "failed", "probe_pass_rate": 0.95,
                                    "active_control_pass_rate": 0.85, "active_control_total": 12}}],
        }
        verdict = fake_evo._evaluate_outer_v2_gates(
            pairs, inc_entries, task_groups={"mc.b1@1": "microcosm", "mc.b2@1": "microcosm"}
        )
        self.assertFalse(verdict.ok)
        self.assertAlmostEqual(verdict.incumbent_active_control_pass_rate or 0.0, 0.85, places=4)
        self.assertAlmostEqual(verdict.active_control_pass_rate or 0.0, 0.75, places=4)
        self.assertTrue(
            any("active_control" in b for b in verdict.blockers),
            verdict.blockers,
        )

        # 3) experience.py: deterministic template_task_deltas prevent false TRADE_OFF_SPECIALIST on incumbent crash
        v_false_spec, _ = experience_mod._classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=0.002,
            win_share=0.50,
            task_deltas=[-0.001, 0.001, 0.002, 0.075],
            credible_veto=False,
            horizons={},
            groups={"g1": 0.019},
            local_uq_delta=0.002,
            err_corr=0.98,
            template_task_deltas=[-0.001, 0.001, 0.002, -0.004],
            template_groups={"g1": -0.0005},
            incumbent_stochastic_crash=True,
        )
        self.assertEqual(v_false_spec, "INCONCLUSIVE_NOISE")

        # True deterministic specialist STILL classifies as TRADE_OFF_SPECIALIST
        v_true_spec, _ = experience_mod._classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=0.001,
            win_share=0.50,
            task_deltas=[0.040, -0.035],
            credible_veto=False,
            horizons={},
            groups={"g1": 0.040, "g2": -0.035},
            local_uq_delta=0.004,
            err_corr=0.95,
            template_task_deltas=[0.040, -0.035],
            template_groups={"g1": 0.040, "g2": -0.035},
            template_only=True,
        )
        self.assertEqual(v_true_spec, "TRADE_OFF_SPECIALIST")


# ---------------------------------------------------------------------------
# 5. Combined 4-Ledger Offline Replay Verification (v28_audit)
# ---------------------------------------------------------------------------


class TestV28FourRunOfflineLedgerReplays(unittest.TestCase):
    def test_combined_four_ledger_replays(self) -> None:
        audit_root = _v28_audit_root()
        if audit_root is None:
            self.skipTest("v28_audit directory not available")

        # 1) gh1_mode_b: Bug A (#1284) + experience.py Gen 7 g7a verdict
        gh1_b = audit_root / "gh1_mode_b" / "ledger.sqlite3"
        if gh1_b.is_file():
            b1284 = _load_event_body(gh1_b, 1284)
            elites = relay_mod.pick_stage_elites(
                b1284["ranking"],
                beam_width=2,
                allow_stepping_stone=True,
                required_probe_pass_rate=0.90,
                max_diagnostic_violation_rate=0.05,
            )
            self.assertFalse(any(e.get("feasible_preserved") for e in elites))
            with Ledger(gh1_b) as ledger:
                rid = ledger.runs(first="evolve_started")[0]
                v_b = fold(ledger.events(rid))
            records = experience_mod.build_attribution_records(v_b)
            g7a = next((r for r in records if r.get("generation") == 7 and r.get("candidate") == "g7a"), None)
            if g7a is not None:
                self.assertEqual(g7a.get("verdict"), "INCONCLUSIVE_NOISE")

        # 2) cd1_mode_a: Bug C (#2893) r1c ranks #1 ahead of no-op r1b
        cd1_a = audit_root / "cd1_mode_a" / "ledger.sqlite3"
        if cd1_a.is_file():
            b2893 = _load_event_body(cd1_a, 2893)
            tasks_2893 = [SimpleNamespace(id=tid, dataset=tid.partition(":")[0]) for tid in b2893["tasks"]]
            cands_2893 = [
                {"name": r["name"], "label": r.get("label") or r["name"], "digest": r["digest"],
                 "behavior": r["behavior"]}
                for r in b2893["ranking"]
            ]
            ranked = relay_mod.rank_stage_candidates(
                cands_2893, b2893["episodes"], tasks_2893, min_delta=0.005, task_cap=0.03
            )
            self.assertEqual(ranked[0]["name"], "r1c")

        # 3) gh1_mode_a: Gen 4 #1567 prunes horizon-dominated stale g2a
        gh1_a = audit_root / "gh1_mode_a" / "ledger.sqlite3"
        if gh1_a.is_file():
            with Ledger(gh1_a) as ledger:
                rid = ledger.runs(first="evolve_started")[0]
                v_a = fold(ledger.events(rid))
            r4 = next((r for r in v_a["rounds"] if r.get("generation") == 4 and r.get("finished")), None)
            if r4 is not None and r4.get("frontier"):
                pruned = beam_mod.select_top_k_frontier(
                    r4["frontier"],
                    incumbent_digest=str(r4.get("incumbent_after") or v_a["incumbent"]),
                    k=2,
                )
                self.assertNotIn("g2a", [e.get("label") for e in pruned])

        # 4) lake1_mode_b: ep:c5247fc71e25 & ep:f193d7b48205 healthy thinking streams stay provider_starved=False
        lake1_b = audit_root / "lake1_mode_b" / "ledger.sqlite3"
        if lake1_b.is_file():
            with Ledger(lake1_b) as ledger:
                for eid in ("ep:c5247fc71e25", "ep:f193d7b48205"):
                    evs = ledger.events(eid)
                    if not evs:
                        continue
                    rec = fold_episode(evs)
                    fin = rec.get("finished") or {}
                    sess = SimpleNamespace(
                        status=fin.get("status"),
                        tokens=fin.get("tokens"),
                        llm_calls=fin.get("llm_calls") or 10,
                        answered_calls=fin.get("answered_calls") or 10,
                        slow_call_count=fin.get("slow_call_count") or 0,
                        excess_slow_wait_seconds=fin.get("excess_slow_wait_seconds") or 0.0,
                        llm_wait_seconds=fin.get("llm_wait_seconds") or 0.0,
                        ttfb_excess_seconds=fin.get("ttfb_excess_seconds") or 0.0,
                        stream_pause_seconds=fin.get("stream_pause_seconds") or 0.0,
                        output_tokens=45_000,
                    )
                    tools = SimpleNamespace(
                        evaluations=int(fin.get("local_evaluations") or 0),
                        submissions=[],
                        final=lambda: None,
                        best_passing_eval=lambda: None,
                    )
                    starved, telem = _is_slow_stream_provider_starved(sess, tools, budget=1800.0)
                    self.assertFalse(starved, (eid, telem))
                    v28_ep = {
                        **fin,
                        "provider_starved": starved,
                        **telem,
                        "stats": {**(fin.get("stats") or {}), "provider_starved": starved, **telem},
                    }
                    self.assertFalse(_is_provider_starved(v28_ep), eid)


# ---------------------------------------------------------------------------
# 6. client.js & V16 Colab Notebooks Sage-S2.1-Flash-Data + Schema Parity
# ---------------------------------------------------------------------------


class TestV28ClientJsAndColabV16DefaultsAndSchemaParity(unittest.TestCase):
    def test_client_js_prefers_sage_s21_flash_data_and_valid_syntax(self) -> None:
        src = _CLIENT_JS.read_text(encoding="utf-8")
        expected_list = (
            '["token-plan/Sage-S2.1-Flash-Data", "token-plan/sage-s2.1-flash-data", '
            '"token-plan/Sage-S2.1-Flash", "token-plan/sage-s2.1-flash"]'
        )
        self.assertEqual(src.count(expected_list), 2)
        node = shutil.which("node")
        if node:
            proc = subprocess.run([node, "--check", str(_CLIENT_JS)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_both_v16_notebooks_default_to_sage_data_and_match_service_api_fields(self) -> None:
        allowed_launch_keys = (
            set(EVOLVE_FIELDS.keys())
            | set(LIMIT_FIELDS.keys())
            | set(TIMEOUT_FIELDS.keys())
            | {"suite", "label", "limits", "timeouts"}
        )
        allowed_resume_keys = {
            "model",
            "evolver_model",
            "deadline_unix",
            "holdout_verify_reserve_seconds",
            "auto_verify_on_finish",
            "concurrency",
            "force",
        }
        for nb_path in (_V16_MODE_A_NB, _V16_MODE_B_NB):
            with self.subTest(notebook=nb_path.name):
                nb = json.loads(nb_path.read_text(encoding="utf-8"))
                cells_src = ["".join(c.get("source") or ()) for c in nb.get("cells") or ()]
                cell3 = next(s for s in cells_src if "providers.probe(" in s)
                cell4 = next(s for s in cells_src if "_BASE_EVOLVE_CFG" in s)

                # Cell 3: Sage-S2.1-Flash-Data listed above legacy Sage-S2.1-Flash & default model + probe updated
                idx_data = cell3.find("- id: Sage-S2.1-Flash-Data")
                idx_old = cell3.find("- id: Sage-S2.1-Flash\n")
                self.assertGreater(idx_data, -1)
                self.assertGreater(idx_old, idx_data)
                self.assertIn("model: Sage-S2.1-Flash-Data", cell3)
                self.assertIn('providers.probe("token-plan/Sage-S2.1-Flash-Data", timeout=25.0)', cell3)

                # Cell 4: AST-verify _BASE_EVOLVE_CFG keys and resume_body keys match service.py schemas 100%!
                tree = ast.parse(cell4)
                base_cfg: dict[str, Any] = {}
                resume_keys: set[str] = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assign):
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Name) and tgt.id == "_BASE_EVOLVE_CFG":
                                base_cfg = ast.literal_eval(node.value)
                            elif (
                                isinstance(tgt, ast.Name)
                                and tgt.id == "resume_body"
                                and isinstance(node.value, ast.Dict)
                            ):
                                for k in node.value.keys:
                                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                        resume_keys.add(k.value)
                            elif (
                                isinstance(tgt, ast.Subscript)
                                and isinstance(tgt.value, ast.Name)
                                and tgt.value.id == "resume_body"
                                and isinstance(tgt.slice, ast.Constant)
                                and isinstance(tgt.slice.value, str)
                            ):
                                resume_keys.add(tgt.slice.value)
                self.assertEqual(base_cfg.get("model"), "token-plan/Sage-S2.1-Flash-Data")
                self.assertEqual(base_cfg.get("evolver_model"), "token-plan/Sage-S2.1-Flash-Data")
                self.assertIs(base_cfg.get("auto_verify_on_finish"), True)
                self.assertTrue(
                    set(base_cfg.keys()).issubset(allowed_launch_keys),
                    f"Unknown _BASE_EVOLVE_CFG keys: {set(base_cfg.keys()) - allowed_launch_keys}",
                )
                self.assertIn("deadline_unix", cell4)
                self.assertIn("auto_verify_on_finish", cell4)
                self.assertTrue(resume_keys, "resume_body not found in Cell 4")
                self.assertTrue(
                    resume_keys.issubset(allowed_resume_keys),
                    f"Unknown resume_body keys: {resume_keys - allowed_resume_keys}",
                )
                self.assertIn("model", resume_keys)
                self.assertIn("evolver_model", resume_keys)
                self.assertIn("deadline_unix", resume_keys)
                self.assertIn("auto_verify_on_finish", resume_keys)


# ---------------------------------------------------------------------------
# 7. Adversarial Critic Review Regression Tests (Findings #1-#5)
# ---------------------------------------------------------------------------


class TestV28CriticFindingsRegressions(unittest.TestCase):
    def test_finding1_compare_suite_skipped_empty_and_all_nan_nonempty_fail_closed(self) -> None:
        load_domains()
        n_days = 400
        times = np.arange(10_000, 10_000 + n_days, dtype=np.int64)
        valid_t = 15.0 + 3.0 * np.sin(np.arange(n_days) / 20.0)
        valid_do = 8.5 + 0.4 * np.cos(np.arange(n_days) / 20.0)
        specs = {
            "water_temperature": ColumnSpec("water_temperature", "state", "C"),
            "dissolved_oxygen": ColumnSpec("dissolved_oxygen", "state", "mg/L"),
        }
        base_syn = synthetic_task(
            id="aq.nonempty@1",
            dataset="aq.syn",
            episodes=("BARC",),
            targets=(Target("water_temperature", 0.5), Target("dissolved_oxygen", 0.5)),
            horizons=(1,),
            history_steps=14,
            block_steps=7,
            season_steps=7,
        )
        daily_proto = replace(base_syn.protocol, embargo=1, feedback_gap=1, min_uq_rows=7, min_uq_blocks=1)
        nonempty_task = replace(
            base_syn,
            protocol=daily_proto,
            diagnostics=({"name": "water_physics", "id": "aquatics.water_physics@1"},),
        )
        valid_frame = Frame.build(
            "aq.syn", "1d", [("BARC", times, {"water_temperature": valid_t, "dissolved_oxygen": valid_do})], specs
        )
        ne_bench = synthetic_bench(task=nonempty_task, frame=valid_frame)
        ne_stage = ne_bench.stage("model_selection")
        self.assertGreater(ne_stage.size, 0)

        # 1a) Broken all-NaN candidate on NON-EMPTY stage MUST fail closed (never "skipped_empty")!
        nan_pred = np.full((len(ne_stage.cells), ne_stage.size), np.nan, dtype=np.float64)
        nan_eval = Evaluation(
            Genome("nan_cand", {}),
            ne_stage,
            nan_pred,
            np.zeros(len(ne_stage.cells), dtype=np.int64),
            raw_predicted=nan_pred.copy(),
        )
        raw_d = aq_expert._compute_water_physics_diagnostic(nan_eval, {}, None)
        self.assertEqual(raw_d["stage_origins"], ne_stage.size)
        self.assertEqual(raw_d["n_checked"], 0)
        self.assertEqual(raw_d["diagnostic_status"], "missing")
        self.assertFalse(raw_d["passed"])

        ev_d = evaluate_program_diagnostics(ne_bench, nan_eval)
        assert ev_d is not None
        self.assertEqual(ev_d["diagnostic_status"], "missing")
        self.assertFalse(ev_d["passed"])

        # 1b) compare_suite() allows genuine skipped_empty ONLY when BOTH candidate & incumbent have stage.size == 0
        nan_frame = Frame.build(
            "aq.syn",
            "1d",
            [("BARC", times, {"water_temperature": np.full(n_days, np.nan),
                              "dissolved_oxygen": np.full(n_days, np.nan)})],
            specs,
        )
        empty_task = replace(nonempty_task, id="aq.empty@1")
        empty_bench = synthetic_bench(task=empty_task, frame=nan_frame)
        empty_stage = empty_bench.stage("model_selection")
        self.assertEqual(empty_stage.size, 0)
        empty_ev = Evaluation(
            Genome("e", {}),
            empty_stage,
            np.empty((len(empty_stage.cells), 0), dtype=np.float64),
            np.zeros(len(empty_stage.cells), dtype=np.int64),
        )
        good_cand = Evaluation(
            Genome("c", {}),
            ne_stage,
            ne_stage.observed.copy(),
            np.zeros(len(ne_stage.cells), dtype=np.int64),
        )
        good_inc = Evaluation(
            Genome("i", {}),
            ne_stage,
            ne_stage.baseline.copy(),
            np.zeros(len(ne_stage.cells), dtype=np.int64),
        )
        gates = SuiteGates(test="t", confidence=0.90, min_delta=0.001, max_diagnostic_violation_rate=0.05)

        dec_genuine = compare_suite(
            [
                TaskPair(
                    task="aq.nonempty@1",
                    candidate=(good_cand,),
                    incumbent=(good_inc,),
                    diagnostic_violation_rate=0.0,
                    diagnostic_status="ok",
                ),
                TaskPair(
                    task="aq.empty@1",
                    candidate=(empty_ev,),
                    incumbent=(empty_ev,),
                    diagnostic_violation_rate=None,
                    diagnostic_status="skipped_empty",
                ),
            ],
            gates,
            {"test": "genuine_empty"},
            deterministic=True,
        ).to_dict()
        self.assertNotIn("aq.empty@1", dec_genuine.get("diagnostic_errors") or {})

        # Spoofed skipped_empty on non-empty stage MUST fail closed in compare_suite!
        dec_spoof = compare_suite(
            [
                TaskPair(
                    task="aq.nonempty@1",
                    candidate=(good_cand,),
                    incumbent=(good_inc,),
                    diagnostic_violation_rate=None,
                    diagnostic_status="skipped_empty",
                ),
            ],
            gates,
            {"test": "spoof_nonempty"},
            deterministic=True,
        ).to_dict()
        self.assertFalse(dec_spoof["adopted"])
        self.assertEqual(
            (dec_spoof.get("diagnostic_errors") or {}).get("aq.nonempty@1"),
            "skipped_empty_nonempty_stage",
        )

        # 1c) loop.py _task_pair_v2_metadata rejects spoofed {skipped_empty, n_checked: 0} when bench_stage_size > 0
        fake_evo = object.__new__(Evolution)
        fake_evo.suite = SimpleNamespace(gates=gates)
        fake_evo.benches = {"aq.nonempty@1": ne_bench}
        fake_evo.config = EvolveConfig(suite="greenhouse.wide.climate@2")
        meta = fake_evo._task_pair_v2_metadata(
            nonempty_task,
            [{"role": "candidate", "task": "aq.nonempty@1", "status": "finished", "score": 0.5,
              "predictions": "p.npz", "diagnostics": {"diagnostic_status": "skipped_empty", "n_checked": 0}}],
            [good_cand],
            None,
            run_id="evo:test",
            generation=1,
        )
        self.assertEqual(meta["diagnostic_status"], "error")

        # 1d) relay.py rank_stage_candidates threads incumbent_diagnostics so candidate spoofing skipped_empty
        #     against non-empty incumbent is marked infeasible!
        ranked = relay_mod.rank_stage_candidates(
            [{"name": "c1", "label": "c1", "digest": "d1", "behavior": "b1"}],
            [
                {"role": "incumbent", "task": "aq.nonempty@1", "status": "finished", "score": 0.1,
                 "diagnostics": {"diagnostic_status": "ok", "violation_rate": 0.0, "stage_origins": 24}},
                {"role": "candidate", "candidate": "c1", "task": "aq.nonempty@1", "status": "finished", "score": 0.3,
                 "diagnostics": {"diagnostic_status": "skipped_empty", "violation_rate": None, "n_checked": 0}},
            ],
            [nonempty_task],
            max_diagnostic_violation_rate=0.05,
        )
        self.assertFalse(ranked[0]["diag_feasible"])
        self.assertFalse(ranked[0]["feasible"])

    def test_finding2_sandbox_py_stage_dense_control_blind_mask_and_parity(self) -> None:
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            model_def_src = (
                "import numpy as np\n"
                "def predict(weights_path, arrays, manifest, spec):\n"
                "    # Verify values, history_len, time parity & return sum of future col 0 + last hist col 0\n"
                "    assert 'values' in arrays and 'history_len' in arrays and 'time' in arrays\n"
                "    vals = np.asarray(arrays['values'], dtype=float)\n"
                "    assert vals.shape[0] <= 4, f'ctx_len not enforced: {vals.shape}'\n"
                "    fut = np.asarray(arrays.get('future', np.zeros((1, 2))), dtype=float)\n"
                "    # Return [last_val + fut[0,0] (action), fut[0,1] (env)]\n"
                "    y0 = float(vals[-1, 0]) + float(fut[0, 0]) + 10.0 * float(fut[0, 1])\n"
                "    return {'y': [y0]}\n"
            )
            w_path = root / "w.npz"
            np.savez(w_path, w=np.ones((1,), dtype=np.float32))
            md_path = root / "model_def.py"
            md_path.write_text(model_def_src, encoding="utf-8")

            # Register a control_blind=True sandbox_py artifact with context_length=4
            cb_man = store.save(
                name="cb_sandbox_v28",
                kind="sequence_forecaster",
                trainer="custom_sandbox",
                weights=w_path,
                model_def=model_def_src,
                inference_track="sandbox_py",
                train_tasks=("syn@1",),
                max_stage="calibration_fit_prefix",
                config={"context_length": 4, "control_blind": True},
                feature_schema={"context_length": 4, "control_blind": True},
                metrics={"status": "ok"},
            )
            # Also register a non-control-blind sandbox_py artifact for explicit mask_future_columns test
            open_man = store.save(
                name="open_sandbox_v28",
                kind="sequence_forecaster",
                trainer="custom_sandbox",
                weights=w_path,
                model_def=model_def_src,
                inference_track="sandbox_py",
                train_tasks=("syn@1",),
                max_stage="calibration_fit_prefix",
                config={"context_length": 4, "control_blind": False},
                feature_schema={"context_length": 4, "control_blind": False},
                metrics={"status": "ok"},
            )
            from ecogym.episodes.models.cache import ModelCache

            venv_py = Path(__file__).resolve().parents[1] / ".venv" / "bin" / "python"
            sb_py = venv_py if venv_py.is_file() else Path(sys.executable)
            broker = ModelBroker(
                python_executable=sb_py,
                device="cpu",
                artifacts=store,
                cache=ModelCache(root / "cache"),
            )
            try:
                spec = {
                    "targets": ["y"],
                    "horizons": [1],
                    "columns": ["y", "x"],
                    "known_future_columns": ["heat_act", "outside_temp"],
                    "known_future_specs": [
                        {"name": "heat_act", "role": "action"},
                        {"name": "outside_temp", "role": "environment"},
                    ],
                }
                fit_vals = np.column_stack([np.arange(1.0, 9.0), np.zeros(8)])
                stg_vals = np.column_stack([np.array([10.0, 20.0]), np.zeros(2)])
                fit_t = np.arange(100, 108, dtype=np.int64)
                stg_t = np.arange(108, 110, dtype=np.int64)
                # heat_act=999.0 (action), outside_temp=2.0 (environment)
                stg_fut = np.array([[[999.0, 2.0]], [[777.0, 3.0]]], dtype=np.float64)

                # 2a) control_blind=True MUST zero heat_act (999/777 -> 0.0) while keeping outside_temp (2/3)!
                w_cb = broker.warmup_artifact_stage(
                    cb_man["digest"],
                    stage="calibration_uq",
                    columns=["y", "x"],
                    fit_values=fit_vals,
                    stage_values=stg_vals,
                    spec=spec,
                    stage_future=stg_fut,
                    future_columns=["heat_act", "outside_temp"],
                    fit_time=fit_t,
                    stage_time=stg_t,
                )
                np.testing.assert_allclose(w_cb["forecasts"][:, 0, 0], np.array([10.0 + 20.0, 20.0 + 30.0]))
                # Verify bit-for-bit parity against single-origin predict_artifact()
                single_cb, _ = broker.predict_artifact(
                    cb_man["digest"],
                    {
                        "history_tail": np.vstack([fit_vals, stg_vals[:1]]),
                        "future": stg_fut[0],
                        "time": np.concatenate([fit_t, stg_t[:1]]),
                    },
                    spec=spec,
                    columns=["y", "x"],
                    future_columns=["heat_act", "outside_temp"],
                    artifacts=store,
                )
                np.testing.assert_allclose(single_cb["y"], w_cb["forecasts"][0, 0])

                # 2b) Non-control-blind with mask_future_columns=["heat_act"] MUST zero heat_act,
                #     while unmasked includes heat_act (exact counterfactual parity)!
                w_open = broker.warmup_artifact_stage(
                    open_man["digest"],
                    stage="calibration_uq",
                    columns=["y", "x"],
                    fit_values=fit_vals,
                    stage_values=stg_vals,
                    spec=spec,
                    stage_future=stg_fut,
                    future_columns=["heat_act", "outside_temp"],
                    fit_time=fit_t,
                    stage_time=stg_t,
                )
                np.testing.assert_allclose(
                    w_open["forecasts"][:, 0, 0],
                    np.array([10.0 + 999.0 + 20.0, 20.0 + 777.0 + 30.0]),
                )
                w_masked = broker.warmup_artifact_stage(
                    open_man["digest"],
                    stage="calibration_uq",
                    columns=["y", "x"],
                    fit_values=fit_vals,
                    stage_values=stg_vals,
                    spec=spec,
                    stage_future=stg_fut,
                    future_columns=["heat_act", "outside_temp"],
                    fit_time=fit_t,
                    stage_time=stg_t,
                    mask_future_columns=["heat_act"],
                )
                np.testing.assert_allclose(w_masked["forecasts"][:, 0, 0], np.array([10.0 + 20.0, 20.0 + 30.0]))

                # 2c) _try_stage_batched_judge_artifact rejects extra custom arrays cleanly!
                hit, miss = broker._try_stage_batched_judge_artifact(
                    {"digest": open_man["digest"]},
                    {"history_tail": np.vstack([fit_vals, stg_vals[:1]]), "custom_aux": np.ones(3)},
                    stage="calibration_uq",
                    columns=["y", "x"],
                    fit_values=fit_vals,
                    stage_values=stg_vals,
                    spec=spec,
                    position=0,
                    stage_future=stg_fut,
                    future_columns=["heat_act", "outside_temp"],
                    fit_segment_id=None,
                    stage_segment_id=None,
                    probe_positions=None,
                    ipc_path=root / "ipc",
                    context=ModelToolsContext(
                        config=ModelToolsConfig(model_tools_enabled=True, model_training_enabled=True),
                        artifacts=store,
                    ),
                    timeout=30.0,
                    cancel=None,
                    fit_time=fit_t,
                    stage_time=stg_t,
                )
                self.assertIsNone(hit)
                self.assertEqual(miss, "extra_custom_arrays")
            finally:
                broker.close()

    def test_finding3_finished_and_short_stream_never_flip_provider_starved_in_loop(self) -> None:
        # 3a) Finished episode with low tok/s or high ttfb_excess stays False after _episode_health_fields!
        fin_ep = {
            "status": "finished",
            "exit_code": 0,
            "local_evaluations": 3,
            "submissions": 1,
            "provider_starved": False,
            "ttfb_excess_seconds": 250.0,
            "stream_pause_seconds": 0.0,
            "streaming_tokens_per_sec": 10.5,
            "stats": {
                "provider_starved": False,
                "ttfb_excess_seconds": 250.0,
                "stream_pause_seconds": 0.0,
                "streaming_tokens_per_sec": 10.5,
            },
        }
        self.assertFalse(_is_provider_starved(fin_ep))
        fin_health = _episode_health_fields(fin_ep, budget_seconds=1800.0)
        self.assertIs(fin_health.get("provider_starved"), False)
        self.assertFalse(_is_provider_starved(fin_health))

        # 3b) Non-starved timeout with excess_wait==0 and low tok/s over short 30s stream stays False!
        short_to = {
            "status": "timeout",
            "exit_code": 1,
            "local_evaluations": 2,
            "submissions": 1,
            "provider_starved": False,
            "excess_slow_wait_seconds": 0.0,
            "llm_wait_seconds": 30.0,
            "ttfb_excess_seconds": 0.0,
            "stream_pause_seconds": 0.0,
            "streaming_tokens_per_sec": 8.0,
            "stats": {"provider_starved": False, "streaming_tokens_per_sec": 8.0},
        }
        self.assertFalse(_is_provider_starved(short_to))
        short_health = _episode_health_fields(short_to, budget_seconds=1800.0)
        self.assertIs(short_health.get("provider_starved"), False)
        self.assertFalse(_is_provider_starved(short_health))
        # Even if provider_starved key is stripped, split-telemetry fallback aligns with runner.py (<180s -> False)
        stripped = {k: v for k, v in short_health.items() if k != "provider_starved"}
        self.assertFalse(_is_provider_starved(stripped))

    def test_finding4_gateway_pacing_hint_no_double_count_and_failed_inject_retry(self) -> None:
        import urllib.request

        with tempfile.TemporaryDirectory() as tmp:
            # Tiny upstream stub echoing HTTP 200 JSON
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            seen_bodies: list[dict[str, Any]] = []

            class _Upstream(BaseHTTPRequestHandler):
                def log_message(self, *_a: Any) -> None:
                    return None

                def do_POST(self) -> None:
                    raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                    seen_bodies.append(json.loads(raw))
                    resp = json.dumps({
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                        "usage": {"total_tokens": 10, "completion_tokens": 5},
                    }).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)

            upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
            up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
            up_thread.start()
            t0 = 100_000.0
            try:
                # 4a) With budget_hint_callback returning early pacing hint -> pacing_hints_emitted==1,
                #     budget_hints_emitted==0 (no double-counting!)
                tools_stub = SimpleNamespace(
                    final=lambda: None, evaluations=0, deadline=t0 + 1800.0, scored_text=lambda: "start"
                )
                gw = Gateway(
                    key="sk-test",
                    token="tok1",
                    log_path=Path(tmp) / "gw1.jsonl",
                    upstream=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
                    deadline=t0 + 1800.0,
                ).start()
                gw._started_at = t0
                gw.answered = 5
                gw.llm_wait_seconds = 1000.0
                gw.budget_hint_callback = _make_budget_hint_callback(
                    tools_stub,  # type: ignore[arg-type]
                    base_budget=1800.0,
                    deadline_fn=lambda: t0 + 1800.0,
                    gateway=gw,
                )
                try:
                    payload = {
                        "model": "fake",
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "bash"}}]},
                            {"role": "tool", "tool_call_id": "c1", "content": "done"},
                        ],
                    }
                    req = urllib.request.Request(
                        f"{gw.base_url}/chat/completions",
                        data=json.dumps(payload).encode(),
                        headers={"Authorization": "Bearer tok1", "Content-Type": "application/json"},
                    )
                    with (
                        mock.patch.object(clock, "now", return_value=t0 + 1100.0),
                        urllib.request.urlopen(req, timeout=5) as resp,
                    ):
                        resp.read()
                    self.assertEqual(gw.pacing_hints_emitted, 1)
                    self.assertEqual(gw.budget_hints_emitted, 0)
                    self.assertIn("节奏提示", json.dumps(seen_bodies[-1], ensure_ascii=False))
                finally:
                    gw.close()

                # 4b) Without budget_hint_callback (evolver): failed _inject_tool_hint on assistant-ending turn
                #     MUST NOT burn the one-shot hint; next turn with trailing tool message injects it cleanly!
                gw2 = Gateway(
                    key="sk-test",
                    token="tok2",
                    log_path=Path(tmp) / "gw2.jsonl",
                    upstream=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
                    deadline=t0 + 1800.0,
                ).start()
                gw2._started_at = t0
                gw2.answered = 5
                gw2.llm_wait_seconds = 1000.0
                try:
                    no_tool_req = urllib.request.Request(
                        f"{gw2.base_url}/chat/completions",
                        data=json.dumps({
                            "model": "fake",
                            "messages": [
                                {"role": "user", "content": "hi"},
                                {"role": "assistant", "content": "prefill"},
                            ],
                        }).encode(),
                        headers={"Authorization": "Bearer tok2", "Content-Type": "application/json"},
                    )
                    with (
                        mock.patch.object(clock, "now", return_value=t0 + 1100.0),
                        urllib.request.urlopen(no_tool_req, timeout=5) as resp,
                    ):
                        resp.read()
                    self.assertEqual(gw2.pacing_hints_emitted, 0)  # not lost!

                    tool_req = urllib.request.Request(
                        f"{gw2.base_url}/chat/completions",
                        data=json.dumps({
                            "model": "fake",
                            "messages": [
                                {"role": "user", "content": "hi"},
                                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                            ],
                        }).encode(),
                        headers={"Authorization": "Bearer tok2", "Content-Type": "application/json"},
                    )
                    with (
                        mock.patch.object(clock, "now", return_value=t0 + 1110.0),
                        urllib.request.urlopen(tool_req, timeout=5) as resp,
                    ):
                        resp.read()
                    self.assertEqual(gw2.pacing_hints_emitted, 1)
                    self.assertEqual(gw2.budget_hints_emitted, 0)

                    # 4c) Rolling outage prunes stale timestamps against clock.now()
                    gw2._hard_failure_timestamps.extend([t0, t0 + 10.0, t0 + 20.0, t0 + 30.0])
                    with mock.patch.object(clock, "now", return_value=t0 + gw_mod.OUTAGE_ROLLING_WINDOW_SECONDS + 50.0):
                        self.assertFalse(gw2._should_report_outage_failure())
                        self.assertEqual(len(gw2._hard_failure_timestamps), 0)
                finally:
                    gw2.close()
            finally:
                upstream.shutdown()
                upstream.server_close()

    def test_finding5_backfill_vintage_nans_mismatched_row_counts_safe(self) -> None:
        steps_w = np.arange(10_000, 10_006, dtype=np.int64)
        # Mismatched row count (4 vs 6) and mismatched horizon width (1 vs 2) must not raise ValueError
        real_short = np.array([[np.nan], [18.5], [np.nan], [21.0]], dtype=np.float64)
        vspec = {"nwp_air_temperature": ColumnSpec("nwp_air_temperature", "known_future", "C")}
        merged = aq_loader.backfill_vintage_nans(
            {"nwp_air_temperature": real_short},
            dataset_id="aquatics.neon_lakes",
            episode="BARC",
            steps=steps_w,
            weather={"air_temperature": np.array([15.0, 16.0, 17.0, 18.0, 19.0, 20.0], dtype=np.float64)},
            vintage_specs=vspec,
            max_horizon=2,
            steps_per_day=1,
        )
        out = merged["nwp_air_temperature"]
        self.assertEqual(out.shape, (6, 2))
        self.assertEqual(float(out[1, 0]), 18.5)
        self.assertEqual(float(out[3, 0]), 21.0)
        self.assertTrue(bool(np.all(np.isfinite(out[:4, 0]))))


if __name__ == "__main__":
    unittest.main()
