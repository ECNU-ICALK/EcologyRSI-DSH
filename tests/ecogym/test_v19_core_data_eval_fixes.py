"""Regression tests for V19 core/data/evaluation whole-repo audit fixes (11 bugs + ledger WAL 0o600)."""

from __future__ import annotations

import errno
import math
import os
import stat
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from ecogym.arena.genome import Axis, apply_edit, edit_from_dict
from ecogym.arena.proposers import ProposalContext, RandomProposer, SweepProposer
from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.evaluation.harness import SCALE_FLOOR, Bench
from ecogym.evaluation.probes import (
    _clip_prediction_map,
    _predict_streaming_predictor,
    run_counterfactual_probe,
)
from ecogym.evaluation.scoring import MISSING_PENALTY
from ecogym.evaluation.suite import TaskPair, evaluate_probe_gate
from ecogym.kernel.config import ConfigError
from ecogym.kernel.fs import CopyError, copy_regular_tree, hash_regular_tree
from ecogym.kernel.ledger import _INITIALIZED, Ledger
from ecogym.protocol.baselines import BaselineProfile
from ecogym.protocol.views import LeakageError, Origins, open_stage
from ecogym.solvers.base import (
    _SOLVERS,
    Genome,
    Param,
    SolverContext,
    SolverError,
    SolverSpec,
    register_solver,
)
from ecogym.task.isolation import _PROVIDERS, check_suite_physical_isolation, register_physical_unit_provider
from ecogym.task.spec import _TASKS, Target
from ecogym.task.suite import SuiteGates, load_suite_spec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_simple_frame(
    *,
    n_steps: int = 120,
    episodes: tuple[str, ...] = ("E0",),
    with_weather: bool = True,
) -> Frame:
    ep_rows = []
    for ei, ep in enumerate(episodes):
        times = np.arange(10_000, 10_000 + n_steps, dtype=np.int64)
        y = 20.0 + ei * 5.0 + np.linspace(0.0, 10.0, n_steps)
        x = np.linspace(1.0, 12.0, n_steps)
        cols = {"y": y, "x": x}
        if with_weather:
            cols["weather"] = 100.0 + np.arange(n_steps, dtype=np.float64)
        ep_rows.append((ep, times, cols))
    specs = {
        "y": ColumnSpec("y", "state", "u"),
        "x": ColumnSpec("x", "action", "u"),
    }
    if with_weather:
        specs["weather"] = ColumnSpec("weather", "weather", "u")
    return Frame.build("v19_test_ds", "1h", ep_rows, specs)


class V19CoreDataEvalFixesTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. [P0] protocol/views.py: Origins.future_known allowed_roles bypass
    # ------------------------------------------------------------------
    def test_future_known_allowed_roles_strictly_narrows_never_expands(self) -> None:
        frame = _make_simple_frame(n_steps=40, with_weather=True)
        rows = np.arange(10, 20, dtype=np.int64)
        mask = np.ones(len(frame), dtype=bool)

        # Empty known_future_roles: allowed_roles must NOT bypass and leak future data.
        denied_origins = Origins(
            frame,
            rows,
            stage="model_selection",
            history=mask,
            labels=None,
            future_region=mask,
            known_future_roles=(),
            target_names=("y",),
        )
        with self.assertRaises(LeakageError):
            denied_origins.future_known("weather", 2)
        with self.assertRaises(LeakageError):
            denied_origins.future_known("weather", 2, allowed_roles=("weather",))
        with self.assertRaises(LeakageError):
            denied_origins.future_known("x", 1, allowed_roles=("action",))

        # Also verify through open_stage(...).without_labels() on a task with known_future_roles=().
        bench = synthetic_bench()
        stage_origins = open_stage(bench.frame, bench.partitions, bench.task, "model_selection").without_labels()
        self.assertEqual(stage_origins.known_future_roles, ())
        with self.assertRaises(LeakageError):
            stage_origins.future_known("x", 1, allowed_roles=("action",))

        # Non-empty known_future_roles: allowed_roles strictly narrows, never expands.
        allowed_origins = Origins(
            frame,
            rows,
            stage="model_selection",
            history=mask,
            labels=None,
            future_region=mask,
            known_future_roles=("action", "weather"),
            target_names=("y",),
        )
        w_vals = allowed_origins.future_known("weather", 2)
        np.testing.assert_allclose(w_vals, frame.columns["weather"][rows + 2])
        w_narrow = allowed_origins.future_known("weather", 2, allowed_roles=("weather",))
        np.testing.assert_allclose(w_narrow, frame.columns["weather"][rows + 2])
        with self.assertRaises(LeakageError):
            allowed_origins.future_known("weather", 2, allowed_roles=("action",))
        with self.assertRaises(LeakageError):
            allowed_origins.future_known("weather", 2, allowed_roles=())
        with self.assertRaises(LeakageError):
            allowed_origins.future_known("weather", 2, allowed_roles=("environment",))

    # ------------------------------------------------------------------
    # 2. [P0-support] kernel/ledger.py: DB + WAL + SHM 0o600 hardening
    # ------------------------------------------------------------------
    @unittest.skipIf(os.name != "posix", "POSIX permissions check")
    def test_ledger_hardens_db_wal_shm_to_0600_on_open_init_checkpoint_close(self) -> None:
        old_umask = os.umask(0o022)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                db_path = Path(tmp) / "ledger.sqlite3"
                wal_path = Path(f"{db_path}-wal")
                shm_path = Path(f"{db_path}-shm")

                # Brand-new ledger created under permissive 0o022 umask stays 0o600 everywhere.
                with Ledger(db_path) as ledger:
                    self.assertEqual(stat.S_IMODE(os.lstat(db_path).st_mode), 0o600)
                    ledger.append("run:1", "step", {"v": 1})
                    for p in (db_path, wal_path, shm_path):
                        if p.exists():
                            self.assertEqual(stat.S_IMODE(os.lstat(p).st_mode), 0o600, f"{p} was not 0o600")

                    # Simulate external loosening of DB/WAL/SHM to 0o644; checkpoint & second open re-harden.
                    for p in (db_path, wal_path, shm_path):
                        if p.exists():
                            os.chmod(p, 0o644)

                    ledger.checkpoint("PASSIVE")
                    for p in (db_path, wal_path, shm_path):
                        if p.exists():
                            self.assertEqual(stat.S_IMODE(os.lstat(p).st_mode), 0o600, f"{p} after checkpoint")

                    # Loosen again and verify an already-initialized open re-hardens them.
                    for p in (db_path, wal_path, shm_path):
                        if p.exists():
                            os.chmod(p, 0o644)
                    with Ledger(db_path) as second:
                        for p in (db_path, wal_path, shm_path):
                            if p.exists():
                                self.assertEqual(stat.S_IMODE(os.lstat(p).st_mode), 0o600, f"{p} on reopen")
                        second.checkpoint("TRUNCATE")
                        for p in (db_path, wal_path, shm_path):
                            if p.exists():
                                self.assertEqual(stat.S_IMODE(os.lstat(p).st_mode), 0o600)

                    with self.assertRaises(ValueError):
                        ledger.checkpoint("INVALID")

                    # Loosen again before close and verify close() re-hardens.
                    os.chmod(db_path, 0o644)

                self.assertEqual(stat.S_IMODE(os.lstat(db_path).st_mode), 0o600)
                for p in (wal_path, shm_path):
                    if p.exists():
                        self.assertEqual(stat.S_IMODE(os.lstat(p).st_mode), 0o600)

                # Pre-existing 0o644 DB (not in _INITIALIZED cache) is hardened before WAL init.
                db_path2 = Path(tmp) / "preexisting.sqlite3"
                db_path2.write_bytes(b"")
                os.chmod(db_path2, 0o644)
                key2_before = (str(db_path2.resolve()), os.stat(db_path2).st_dev, os.stat(db_path2).st_ino)
                _INITIALIZED.discard(key2_before)
                with Ledger(db_path2) as ledger2:
                    ledger2.append("run:2", "step", {"v": 2})
                    for p in (db_path2, Path(f"{db_path2}-wal"), Path(f"{db_path2}-shm")):
                        if p.exists():
                            self.assertEqual(stat.S_IMODE(os.lstat(p).st_mode), 0o600)

                # Files owned by a different euid must NOT be chmodded.
                other_stat = os.stat_result((stat.S_IFREG | 0o644, 0, 0, 1, os.geteuid() + 9999, 0, 0, 0, 0, 0))
                with (
                    mock.patch("ecogym.kernel.ledger.os.lstat", return_value=other_stat),
                    mock.patch("ecogym.kernel.ledger.os.chmod") as mock_chmod,
                ):
                    from ecogym.kernel.ledger import _harden_sqlite_files

                    _harden_sqlite_files(db_path)
                    mock_chmod.assert_not_called()
        finally:
            os.umask(old_umask)

    # ------------------------------------------------------------------
    # 3. [P1] arena/genome.py: Axis.from_unit returns int for kind=="int"
    # ------------------------------------------------------------------
    def test_axis_from_unit_returns_clamped_int_for_linear_and_log_int_params(self) -> None:
        task = synthetic_task()
        p_lin = Param("k_lin", "int", 10, lo=2, hi=50)
        p_log = Param("k_log", "int", 10, lo=1, hi=1000)
        p_flt = Param("alpha", "float", 1.0, lo=0.01, hi=100.0)
        self.assertFalse(p_lin.log_scale)
        self.assertTrue(p_log.log_scale)
        self.assertTrue(p_flt.log_scale)

        ax_lin = Axis("k_lin", p_lin, 10.0)
        ax_log = Axis("k_log", p_log, 10.0)
        ax_flt = Axis("alpha", p_flt, 1.0)

        for u in (-0.5, 0.0, 0.17, 0.5, 0.83, 1.0, 1.5):
            v_lin = ax_lin.from_unit(u)
            self.assertIs(type(v_lin), int)
            self.assertGreaterEqual(v_lin, 2)
            self.assertLessEqual(v_lin, 50)
            self.assertEqual(p_lin.normalize(v_lin, task), v_lin)

            v_log = ax_log.from_unit(u)
            self.assertIs(type(v_log), int)
            self.assertGreaterEqual(v_log, 1)
            self.assertLessEqual(v_log, 1000)
            self.assertEqual(p_log.normalize(v_log, task), v_log)

            v_flt = ax_flt.from_unit(u)
            self.assertIsInstance(v_flt, float)

        # Describe reachable endpoints are ints for int params
        self.assertTrue(all(type(v) is int for v in ax_lin.describe(0.25)["reachable"]))
        self.assertTrue(all(type(v) is int for v in ax_log.describe(0.25)["reachable"]))

        # End-to-end with SweepProposer and RandomProposer + apply_edit
        solver_ref = "v19_int_test_solver@1"
        spec = SolverSpec(
            id="v19_int_test_solver",
            version=1,
            title="V19 Int Test",
            doc="test",
            params=(p_lin, p_log),
            fit=lambda data, ctx, params: params,
            predict=lambda state, origins, ctx: {c.key: np.zeros(origins.size) for c in ctx.task.cells},
        )
        register_solver(spec)
        try:
            incumbent = Genome.build(solver_ref, {}, task)
            ctx = ProposalContext(task=task, incumbent=incumbent, generation=0, seed=7, max_step=0.25, max_changes=2)
            sweep_edits = SweepProposer().propose(ctx, 4)
            rand_edits = RandomProposer().propose(ctx, 6)
            self.assertTrue(sweep_edits)
            self.assertTrue(rand_edits)
            for edit in (*sweep_edits, *rand_edits):
                child = apply_edit(incumbent, edit, task)
                self.assertIs(type(child.params["k_lin"]), int)
                self.assertIs(type(child.params["k_log"]), int)
        finally:
            _SOLVERS.pop(solver_ref, None)

    # ------------------------------------------------------------------
    # 4. [P1] ecotk/features.py: time_of_day resolution-independent
    # ------------------------------------------------------------------
    def test_ecotk_time_of_day_resolution_independent_across_ns_us_ms_s(self) -> None:
        import importlib.util

        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas not installed")

        feat_path = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "ecogym"
            / "harness"
            / "seed"
            / "template"
            / "ecotk"
            / "features.py"
        )
        spec = importlib.util.spec_from_file_location("v19_ecotk_features", feat_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        stamps = ["2024-01-01 00:00:00", "2024-04-01 12:00:00", "2024-07-02 00:00:00", "2024-10-01 12:00:00"]
        idx_ns = pd.DatetimeIndex(pd.to_datetime(stamps)).as_unit("ns")
        idx_us = idx_ns.as_unit("us")
        idx_ms = idx_ns.as_unit("ms")
        idx_s = idx_ns.as_unit("s")

        for period in (24.0, 48.0, 168.0, 720.0, 8760.0):
            ref = mod.time_of_day(idx_ns, period_hours=period)
            for other in (idx_us, idx_ms, idx_s):
                got = mod.time_of_day(other, period_hours=period)
                np.testing.assert_allclose(got["tod_sin"].to_numpy(), ref["tod_sin"].to_numpy(), atol=1e-12)
                np.testing.assert_allclose(got["tod_cos"].to_numpy(), ref["tod_cos"].to_numpy(), atol=1e-12)

        # Annual seasonality on datetime64[us] & [s] actually traverses full sine cycle (not flat ~0.333)
        annual_us = mod.time_of_day(idx_us, period_hours=8760.0)
        self.assertGreater(float(annual_us["tod_sin"].max() - annual_us["tod_sin"].min()), 1.8)

        # Timezone-aware and empty DatetimeIndex
        idx_utc_us = idx_us.tz_localize("UTC")
        tz_out = mod.time_of_day(idx_utc_us, period_hours=8760.0)
        np.testing.assert_allclose(tz_out["tod_sin"].to_numpy(), annual_us["tod_sin"].to_numpy(), atol=1e-12)
        empty_out = mod.time_of_day(pd.DatetimeIndex([], dtype="datetime64[us]"), period_hours=8760.0)
        self.assertEqual(len(empty_out), 0)
        self.assertEqual(list(empty_out.columns), ["tod_sin", "tod_cos"])

    # ------------------------------------------------------------------
    # 5. [P1] evaluation/harness.py & probes.py: +/-inf -> np.nan before clip
    # ------------------------------------------------------------------
    def test_nonfinite_inf_forecasts_become_nan_and_incur_missing_penalty(self) -> None:
        task = replace(synthetic_task(), targets=(Target("y", 1.0, lo=0.0, hi=100.0),))
        bench = synthetic_bench(task=task)

        # Register solver outputting mixed +inf, -inf, finite out-of-bounds, finite in-bounds, and NaN
        mixed_ref = "v19_inf_mixed@1"
        all_inf_ref = "v19_all_inf@1"

        def _predict_mixed(_state, origins, ctx):
            out = {}
            for cell in ctx.task.cells:
                arr = np.full(origins.size, 25.0, dtype=np.float64)
                arr[0] = np.inf
                arr[1] = -np.inf
                arr[2] = 150.0
                arr[3] = -5.0
                arr[4] = np.nan
                out[cell.key] = arr
            return out

        def _predict_all_inf(_state, origins, ctx):
            return {cell.key: np.full(origins.size, np.inf, dtype=np.float64) for cell in ctx.task.cells}

        register_solver(
            SolverSpec(
                id="v19_inf_mixed",
                version=1,
                title="Mixed Inf",
                doc="test",
                params=(),
                fit=lambda d, c, p: None,
                predict=_predict_mixed,
            )
        )
        register_solver(
            SolverSpec(
                id="v19_all_inf",
                version=1,
                title="All Inf",
                doc="test",
                params=(),
                fit=lambda d, c, p: None,
                predict=_predict_all_inf,
            )
        )
        try:
            ev_mixed = bench.evaluate(Genome.build(mixed_ref, {}, task), "model_selection")
            pred0 = ev_mixed.predicted[0]
            raw0 = ev_mixed.raw_predicted[0]
            self.assertTrue(np.isnan(pred0[0]))
            self.assertTrue(np.isnan(pred0[1]))
            self.assertEqual(pred0[2], 100.0)
            self.assertEqual(pred0[3], 0.0)
            self.assertTrue(np.isnan(pred0[4]))
            self.assertEqual(pred0[5], 25.0)
            self.assertTrue(np.isposinf(raw0[0]))
            self.assertTrue(np.isneginf(raw0[1]))
            # Clipped counts ONLY finite out-of-bounds values (150.0 and -5.0), not +/-inf.
            self.assertEqual(int(ev_mixed.clipped[0]), 2)

            ev_inf = bench.evaluate(Genome.build(all_inf_ref, {}, task), "model_selection")
            self.assertTrue(np.all(np.isnan(ev_inf.predicted)))
            self.assertEqual(ev_inf.score(), MISSING_PENALTY)

            # Direct check of probes._clip_prediction_map
            raw_map = {
                cell.key: np.array([np.inf, -np.inf, 150.0, -5.0, 25.0, np.nan], dtype=np.float64)
                for cell in task.cells
            }
            clipped_map, raw_out = _clip_prediction_map(raw_map, 6, bench.context, clip=True)
            k0 = task.cells[0].key
            self.assertTrue(np.isnan(clipped_map[k0][0]))
            self.assertTrue(np.isnan(clipped_map[k0][1]))
            self.assertEqual(clipped_map[k0][2], 100.0)
            self.assertEqual(clipped_map[k0][3], 0.0)
            self.assertEqual(clipped_map[k0][4], 25.0)
            self.assertTrue(np.isnan(clipped_map[k0][5]))
            self.assertTrue(np.isposinf(raw_out[k0][0]))
            self.assertTrue(np.isneginf(raw_out[k0][1]))
        finally:
            _SOLVERS.pop(mixed_ref, None)
            _SOLVERS.pop(all_inf_ref, None)

    # ------------------------------------------------------------------
    # 6. [P1] evaluation/suite.py: evaluate_probe_gate strict fail-closed
    # ------------------------------------------------------------------
    def test_evaluate_probe_gate_strict_fails_closed_on_rate_counts_and_failed_names(self) -> None:
        strict_gates = SuiteGates(require_probes=True, min_probe_pass_rate=None)

        # Mapping with only evaluated/passed_count < 100%
        v_counts = evaluate_probe_gate({"t1": {"evaluated": 4, "passed_count": 2}}, strict_gates)
        self.assertFalse(v_counts.passed)
        self.assertEqual(v_counts.mode, "strict")
        self.assertIn("t1", v_counts.probe_failures)
        self.assertIn("probe_pass_rate=0.50<1.00", v_counts.probe_failures["t1"][0])

        # Mapping with only probe_pass_rate < 1.0
        v_rate = evaluate_probe_gate({"t1": {"probe_pass_rate": 0.75}}, strict_gates)
        self.assertFalse(v_rate.passed)
        self.assertIn("t1", v_rate.probe_failures)

        # TaskPair with probe_pass_rate < 1.0 and failed_probes, but probe_passed=None, probe_status=None
        pair_partial = TaskPair(
            task="t1",
            candidate=(),
            incumbent=(),
            probe_passed=None,
            probe_pass_rate=0.5,
            probe_status=None,
            failed_probes=("mono_temp",),
        )
        v_pair = evaluate_probe_gate([pair_partial], strict_gates)
        self.assertFalse(v_pair.passed)
        self.assertEqual(v_pair.probe_failures["t1"], ["mono_temp"])

        # Even if probe_passed=True and probe_pass_rate=1.0, non-empty failed_probes must fail strict mode
        pair_named_fail = replace(pair_partial, probe_passed=True, probe_pass_rate=1.0, failed_probes=("bad_probe",))
        v_named = evaluate_probe_gate([pair_named_fail], strict_gates)
        self.assertFalse(v_named.passed)
        self.assertEqual(v_named.probe_failures["t1"], ["bad_probe"])

        # 100% pass via counts-only passes strict mode
        v_ok = evaluate_probe_gate({"t1": {"evaluated": 4, "passed_count": 4}}, strict_gates)
        self.assertTrue(v_ok.passed)
        self.assertEqual(v_ok.probe_failures, {})

        # Calibrated mode still passes 3/4 = 0.75 when min_probe_pass_rate=0.5
        cal_gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.5)
        v_cal = evaluate_probe_gate({"t1": {"evaluated": 4, "passed_count": 3}}, cal_gates)
        self.assertTrue(v_cal.passed)

    # ------------------------------------------------------------------
    # 7. [P1] task/isolation.py: fail-closed strict, skip non-strict, namespaced units
    # ------------------------------------------------------------------
    def test_physical_isolation_fail_closed_nonstrict_skip_and_dataset_namespacing(self) -> None:
        base_task = synthetic_task()
        ds_strict_a = "v19_iso_strict_a"
        ds_strict_b = "v19_iso_strict_b"
        ds_nonstrict = "v19_iso_nonstrict"

        tasks_to_register = {
            "v19.iso.strict_a_train@1": replace(
                base_task, id="v19.iso.strict_a_train@1", dataset=ds_strict_a, episodes=("ep_train",)
            ),
            "v19.iso.strict_a_holdout@1": replace(
                base_task, id="v19.iso.strict_a_holdout@1", dataset=ds_strict_a, episodes=("ep_holdout",)
            ),
            "v19.iso.strict_a_missing@1": replace(
                base_task, id="v19.iso.strict_a_missing@1", dataset=ds_strict_a, episodes=("ep_unknown",)
            ),
            "v19.iso.strict_a_multi@1": replace(
                base_task, id="v19.iso.strict_a_multi@1", dataset=ds_strict_a, episodes=("ep_train", "ep_holdout")
            ),
            "v19.iso.strict_b_holdout@1": replace(
                base_task, id="v19.iso.strict_b_holdout@1", dataset=ds_strict_b, episodes=("ep_b_holdout",)
            ),
            "v19.iso.nonstrict_train@1": replace(
                base_task, id="v19.iso.nonstrict_train@1", dataset=ds_nonstrict, episodes=("ns_train",)
            ),
            "v19.iso.nonstrict_holdout@1": replace(
                base_task, id="v19.iso.nonstrict_holdout@1", dataset=ds_nonstrict, episodes=("ns_holdout",)
            ),
        }

        def _prov_a(_ds: str, ep: str):
            if ep == "ep_train":
                return {
                    "calibration_fit": {("plate1", "A1")},
                    "calibration_uq": set(),
                    "model_selection": set(),
                    "validation": {("plate1", "S1")},
                    "final_test": set(),
                }
            if ep == "ep_holdout":
                return {
                    "calibration_fit": {("plate1", "A2")},
                    "calibration_uq": set(),
                    "model_selection": set(),
                    "validation": {("plate1", "S2")},
                    "final_test": set(),
                }
            return None

        def _prov_b(_ds: str, ep: str):
            if ep == "ep_b_holdout":
                # Same raw tuple ("plate1", "A1") as ds_strict_a train, but independent dataset!
                return {
                    "calibration_fit": {("plate1", "A1")},
                    "calibration_uq": set(),
                    "model_selection": set(),
                    "validation": {("plate1", "S1")},
                    "final_test": set(),
                }
            return None

        def _prov_nonstrict(_ds: str, _ep: str):
            # Overlapping units across train/holdout (allowed because strict_disjoint=False)
            return {
                "calibration_fit": {("shared", "W1")},
                "calibration_uq": set(),
                "model_selection": set(),
                "validation": {("shared", "W1")},
                "final_test": set(),
            }

        for tid, tspec in tasks_to_register.items():
            _TASKS[tid] = tspec
        register_physical_unit_provider(ds_strict_a, _prov_a, strict_disjoint=True)
        register_physical_unit_provider(ds_strict_b, _prov_b, strict_disjoint=True)
        register_physical_unit_provider(ds_nonstrict, _prov_nonstrict, strict_disjoint=False)

        try:
            # 1) Fail-closed when strict_disjoint=True and unit provider returns None
            v_missing = check_suite_physical_isolation(
                ["v19.iso.strict_a_missing@1"], ["v19.iso.strict_a_holdout@1"], suite_id="s1"
            )
            self.assertTrue(v_missing)
            self.assertTrue(any("could not be resolved" in msg for msg in v_missing))

            # 2) Fail-closed when strict_disjoint=True and task has != 1 episode
            v_multi = check_suite_physical_isolation(
                ["v19.iso.strict_a_multi@1"], ["v19.iso.strict_a_holdout@1"], suite_id="s2"
            )
            self.assertTrue(v_multi)
            self.assertTrue(any("expected 1" in msg for msg in v_multi))

            # 3) Mixed suite: strict_disjoint=False tasks must be skipped even when strict task is present
            v_mixed = check_suite_physical_isolation(
                ["v19.iso.strict_a_train@1", "v19.iso.nonstrict_train@1"],
                ["v19.iso.strict_a_holdout@1", "v19.iso.nonstrict_holdout@1"],
                suite_id="s3",
            )
            self.assertEqual(v_mixed, [])

            # 4) Cross-dataset unit namespacing: identical raw tuples across different datasets do NOT collide
            v_cross_ds = check_suite_physical_isolation(
                ["v19.iso.strict_a_train@1"], ["v19.iso.strict_b_holdout@1"], suite_id="s4"
            )
            self.assertEqual(v_cross_ds, [])

            # 5) Same strict dataset sharing a unit between train and holdout STILL triggers a violation
            v_same_ds = check_suite_physical_isolation(
                ["v19.iso.strict_a_train@1"], ["v19.iso.strict_a_train@1"], suite_id="s5"
            )
            self.assertTrue(v_same_ds)
            self.assertTrue(any("train and holdout share 1 physical development units" in msg for msg in v_same_ds))

            # 6) Non-strict dataset sharing the SAME physical provider/pool as a strict dataset
            # STILL blocks smuggling physical units into the strict holdout!
            ds_smuggle = "v19_iso_smuggle_v1"
            _TASKS["v19.iso.smuggle_v1@1"] = replace(
                base_task, id="v19.iso.smuggle_v1@1", dataset=ds_smuggle, episodes=("ep_holdout",)
            )
            register_physical_unit_provider(ds_smuggle, _prov_a, strict_disjoint=False)
            try:
                v_smuggle = check_suite_physical_isolation(
                    ["v19.iso.smuggle_v1@1"], ["v19.iso.strict_a_holdout@1"], suite_id="s6"
                )
                self.assertTrue(v_smuggle)
                self.assertTrue(any("train and holdout share 1 physical development units" in msg for msg in v_smuggle))
            finally:
                _TASKS.pop("v19.iso.smuggle_v1@1", None)
                _PROVIDERS.pop(ds_smuggle, None)
        finally:
            for tid in tasks_to_register:
                _TASKS.pop(tid, None)
            for ds_id in (ds_strict_a, ds_strict_b, ds_nonstrict):
                _PROVIDERS.pop(ds_id, None)

    # ------------------------------------------------------------------
    # 8. [P1] evaluation/probes.py: _predict_streaming_predictor forecast_step
    # ------------------------------------------------------------------
    def test_streaming_forecast_step_steps_sequentially_isolates_overrides_and_rejects_non_deepcopy(self) -> None:
        frame = _make_simple_frame(n_steps=40, episodes=("E0", "E1"), with_weather=False)
        task = replace(
            synthetic_task(),
            dataset="v19_test_ds",
            episodes=("E0", "E1"),
            horizons=(1, 2),
            known_future_roles=("action",),
            exogenous_roles=("action",),
            fill_age={"action": 6},
            probes=(),
        )
        mask = np.ones(len(frame), dtype=bool)
        # Sample sparse origins across BOTH episodes (skipping rows in between)
        sampled_rows = np.array([5, 12, 20, 40 + 6, 40 + 15], dtype=np.int64)
        origins = Origins(
            frame,
            sampled_rows,
            stage="model_selection",
            history=mask,
            labels=None,
            future_region=mask,
            known_future_roles=("action",),
            target_names=("y",),
        )
        ctx = SolverContext(
            task=task,
            baselines=BaselineProfile(
                kinds={cell.key: "persistence" for cell in task.cells},
                evidence={},
                digest="v19-base",
            ),
        )

        class _StatefulStepPredictor:
            def __init__(self) -> None:
                self.seen_rows: int = 0
                self.sum_y: float = 0.0
                self.future_poison: float = 0.0

            def forecast_step(self, ts, row, future=None):
                self.seen_rows += 1
                self.sum_y += float(row["y"])
                fx = 0.0
                if future is not None:
                    arr = future["x"].to_numpy() if hasattr(future, "to_numpy") else np.asarray(future["x"])
                    if np.isfinite(arr[0]):
                        fx = float(arr[0])
                # Predict uses rolling mean (requires all prior rows!) + future_x + poison accumulator
                pred = (self.sum_y / self.seen_rows) + 2.0 * fx + self.future_poison
                # Intentionally mutate internal state based on future input to verify override cloning
                # prevents counterfactual future perturbations from leaking to subsequent origins!
                self.future_poison += fx
                return {"y": [pred, pred]}

        pred = _StatefulStepPredictor()
        base_out = _predict_streaming_predictor(pred, origins, ctx)

        # Original caller predictor must NEVER be mutated
        self.assertEqual(pred.seen_rows, 0)
        self.assertEqual(pred.sum_y, 0.0)
        self.assertEqual(pred.future_poison, 0.0)

        # Verify each sampled origin saw exact sequential history of its own episode (0..local_pos)
        for idx, row_idx in enumerate(sampled_rows):
            ep_code = int(frame.episode[row_idx])
            ep_rows = np.flatnonzero(frame.episode == ep_code)
            local_pos = int(np.flatnonzero(ep_rows == row_idx)[0])
            expected_mean_y = float(np.mean(frame.columns["y"][ep_rows[: local_pos + 1]]))
            # Base future_x at each step k in 0..local_pos is x[ep_rows[k] + 1]
            expected_poison = sum(float(frame.columns["x"][ep_rows[k] + 1]) for k in range(local_pos))
            expected_fx = float(frame.columns["x"][row_idx + 1])
            expected_pred = expected_mean_y + 2.0 * expected_fx + expected_poison
            self.assertAlmostEqual(float(base_out["y@1"][idx]), expected_pred, places=9)

        # Now apply a +10.0 future override on "x": because override clones runner before perturbed step
        # and advances runner with UNPERTURBED base future, the delta at EVERY sampled origin must be
        # EXACTLY 2.0 * 10.0 = 20.0 (zero accumulated future_poison leakage across origins!).
        pert_origins = origins.with_future_override(lambda col, h, vals: vals + 10.0 if col == "x" else vals)
        pert_out = _predict_streaming_predictor(pred, pert_origins, ctx)
        np.testing.assert_allclose(pert_out["y@1"] - base_out["y@1"], 20.0, atol=1e-9)
        self.assertEqual(pred.seen_rows, 0)

        # End-to-end run_counterfactual_probe with stateful forecast_step predictor
        probe_spec = [
            {
                "name": "x_pos_mono",
                "column": "x",
                "target": "y",
                "delta": 10.0,
                "expected_sign": 1,
                "min_fraction": 0.9,
            }
        ]
        rep = run_counterfactual_probe(pred, origins, ctx, probes=probe_spec, sample_size=None)
        self.assertTrue(rep["summary"]["all_passed"], rep)
        self.assertEqual(pred.seen_rows, 0)

        # Non-deepcopyable forecast_step predictor must raise RuntimeError and NOT mutate predictor
        class _UncloneableStepPredictor:
            def __init__(self) -> None:
                self.lock = threading.Lock()
                self.calls = 0

            def forecast_step(self, ts, row, future=None):
                self.calls += 1
                return {"y": [float(row["y"]), float(row["y"])]}

        uncloneable = _UncloneableStepPredictor()
        with self.assertRaises(RuntimeError):
            _predict_streaming_predictor(uncloneable, origins, ctx)
        self.assertEqual(uncloneable.calls, 0)

    # ------------------------------------------------------------------
    # 9. [P2] arena/genome.py & solvers/base.py: edit_from_dict / Genome.from_dict
    # ------------------------------------------------------------------
    def test_edit_from_dict_and_genome_from_dict_handle_none_and_raise_solver_error(self) -> None:
        import ecogym.solvers  # noqa: F401

        task = synthetic_task()

        e_none = edit_from_dict({"changes": {"alpha": 0.2}, "meta": None, "rationale": None})
        self.assertEqual(e_none.changes, {"alpha": 0.2})
        self.assertEqual(e_none.meta, {})
        self.assertEqual(e_none.rationale, "")

        for bad_meta in ("note", [1, 2], 42, [("a", 1)]):
            with self.assertRaises(SolverError):
                edit_from_dict({"changes": {"alpha": 0.2}, "meta": bad_meta})

        g_none = Genome.from_dict({"solver": "recipe_ridge@1", "params": None}, task)
        self.assertEqual(g_none.solver, "recipe_ridge@1")

        for bad_params in ("bad", ["a"], 123, [("alpha", 1.0)]):
            with self.assertRaises(SolverError):
                Genome.from_dict({"solver": "recipe_ridge@1", "params": bad_params}, task)

        with self.assertRaises(SolverError):
            Genome.from_dict("not-a-mapping", task)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # 10. [P2] evaluation/harness.py: Bench.__init__ NaN target scale guard
    # ------------------------------------------------------------------
    def test_bench_scales_fall_back_to_scale_floor_on_empty_or_nonfinite_target(self) -> None:
        base_frame = synthetic_frame(days=60, seed=1)
        ep_rows = []
        for ep in base_frame.episode_ids:
            ep_mask = base_frame.episode == base_frame.episode_code(ep)
            times = base_frame.time[ep_mask]
            y = base_frame.columns["y"][ep_mask].copy()
            x = base_frame.columns["x"][ep_mask].copy()
            # Target y_empty is NaN in the first half (calibration_fit) and finite later
            y_empty = np.full_like(y, np.nan)
            y_empty[y.size // 2 :] = 10.0 + np.linspace(0.0, 2.0, y.size - y.size // 2)
            # Target y_overflow overflows squared std to +inf
            y_overflow = np.where(np.arange(y.size) % 2 == 0, 1e200, -1e200)
            ep_rows.append((ep, times, {"y": y, "y_empty": y_empty, "y_overflow": y_overflow, "x": x}))
        specs = {
            "y": ColumnSpec("y", "environment", "u"),
            "y_empty": ColumnSpec("y_empty", "environment", "u"),
            "y_overflow": ColumnSpec("y_overflow", "environment", "u"),
            "x": ColumnSpec("x", "action", "u"),
        }
        frame = Frame.build("v19_scale_ds", "1h", ep_rows, specs)
        task = replace(
            synthetic_task(),
            dataset="v19_scale_ds",
            targets=(Target("y", 1.0), Target("y_empty", 1.0), Target("y_overflow", 1.0)),
        )
        bench = Bench(task, frame, optimization=list(frame.episode_ids))
        self.assertTrue(math.isfinite(bench.scales["y"]))
        self.assertGreater(bench.scales["y"], SCALE_FLOOR)
        self.assertEqual(bench.scales["y_empty"], SCALE_FLOOR)
        self.assertEqual(bench.scales["y_overflow"], SCALE_FLOOR)

    # ------------------------------------------------------------------
    # 11. [P2] kernel/fs.py: O_NONBLOCK + OSError wrapped as CopyError
    # ------------------------------------------------------------------
    def test_kernel_fs_uses_nonblock_and_wraps_oserror_as_copy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "dst"
            src.mkdir()
            good = src / "ok.txt"
            good.write_text("hello", encoding="utf-8")

            # Verify O_NONBLOCK is passed to os.open when available
            seen_flags: list[int] = []
            real_open = os.open

            def _spy_open(path, flags, *args, **kwargs):
                seen_flags.append(flags)
                return real_open(path, flags, *args, **kwargs)

            with mock.patch("ecogym.kernel.fs.os.open", side_effect=_spy_open):
                digest_hex = copy_regular_tree(src, dst, max_files=10, max_bytes=1024, hash_header=b"h\n")
            self.assertTrue(digest_hex)
            self.assertEqual((dst / "ok.txt").read_text(encoding="utf-8"), "hello")
            if hasattr(os, "O_NONBLOCK"):
                self.assertTrue(seen_flags and all(f & os.O_NONBLOCK for f in seen_flags))

            # ELOOP / ENOENT / EACCES from os.open or os.lstat must raise CopyError, not raw OSError
            with (
                mock.patch("ecogym.kernel.fs.os.open", side_effect=OSError(errno.ELOOP, "too many links")),
                self.assertRaises(CopyError),
            ):
                hash_regular_tree(src, max_files=10, max_bytes=1024, hash_header=b"h\n")

            with (
                mock.patch("ecogym.kernel.fs.os.lstat", side_effect=FileNotFoundError("vanished")),
                self.assertRaises(CopyError),
            ):
                hash_regular_tree(src, max_files=10, max_bytes=1024, hash_header=b"h\n")

            # Unreadable file (chmod 000) raises CopyError (skipped when running as root)
            if os.name == "posix" and os.geteuid() != 0:
                unreadable = src / "secret.txt"
                unreadable.write_text("nope", encoding="utf-8")
                os.chmod(unreadable, 0o000)
                try:
                    with self.assertRaises(CopyError):
                        hash_regular_tree(src, max_files=10, max_bytes=1024, hash_header=b"h\n")
                finally:
                    os.chmod(unreadable, 0o600)
                    unreadable.unlink()

            # FIFO swapped in between lstat and os.open must NOT block (O_NONBLOCK) and raises CopyError
            if hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"):
                fifo_dir = Path(tmp) / "fifo_src"
                fifo_dir.mkdir()
                fifo = fifo_dir / "pipe"
                os.mkfifo(fifo)
                # Direct FIFO caught by lstat
                with self.assertRaises(CopyError):
                    hash_regular_tree(fifo_dir, max_files=10, max_bytes=1024, hash_header=b"h\n")
                # Simulated TOCTOU: lstat returns S_IFREG, os.open opens real FIFO with O_NONBLOCK -> fstat rejects
                fake_reg = os.stat_result((stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, 0, 0, 0, 0))
                with (
                    mock.patch("ecogym.kernel.fs.os.lstat", return_value=fake_reg),
                    self.assertRaises(CopyError),
                ):
                    hash_regular_tree(fifo_dir, max_files=10, max_bytes=1024, hash_header=b"h\n")

    # ------------------------------------------------------------------
    # 12. [P2] task/suite.py: one-sided signed_rank ConfigError message
    # ------------------------------------------------------------------
    def test_suite_signed_rank_error_message_uses_one_sided_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_suite = Path(tmp) / "too_few.toml"
            bad_suite.write_text(
                'id = "v19.sr.bad@1"\n'
                'title = "Too Few"\n'
                'train = ["t1", "t2", "t3", "t4"]\n'
                'holdout = []\n'
                "[gates]\n"
                'test = "signed_rank"\n'
                "confidence = 0.95\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError) as ctx:
                load_suite_spec(bad_suite)
            msg = str(ctx.exception)
            self.assertIn("0.5^N <= 0.05", msg)
            self.assertNotIn("0.025", msg)

            ok_suite = Path(tmp) / "five_ok.toml"
            ok_suite.write_text(
                'id = "v19.sr.ok@1"\n'
                'title = "Five OK"\n'
                'train = ["t1", "t2", "t3", "t4", "t5"]\n'
                'holdout = []\n'
                "[gates]\n"
                'test = "signed_rank"\n'
                "confidence = 0.95\n",
                encoding="utf-8",
            )
            spec = load_suite_spec(ok_suite)
            self.assertEqual(len(spec.train), 5)


if __name__ == "__main__":
    unittest.main()
