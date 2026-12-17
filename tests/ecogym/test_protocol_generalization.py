"""Tests for protocol generalization: arbitrary steps, canonical roles, segment IDs, probes, suite gates, and relay."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np

from ecogym.data.catalog import load_frame
from ecogym.data.frame import Frame
from ecogym.data.loaders import load_csv_tables
from ecogym.data.spec import (
    CANONICAL_ROLES,
    STEPS,
    ColumnSpec,
    canonical_role,
    load_dataset_spec,
    parse_step_seconds,
    step_numpy_timedelta,
    step_timedelta_str,
    steps_per_day,
)
from ecogym.domains import load_domains
from ecogym.domains.microcosm.loader import ACTIVE_DAYS, SLOT_DAYS
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.probes import (
    _steps_to_datetimes,
    probe_history_overrides,
    probe_stage_values,
    run_counterfactual_probe,
)
from ecogym.evaluation.suite import (
    TaskPair,
    compare_suite,
    evaluate_probe_gate,
    extract_diagnostic_violation_rate,
    signed_rank_critical,
    t_quantile,
)
from ecogym.evolution.relay import (
    _relay_beats_incumbent,
    effective_relay_finalists,
    rank_stage_candidates,
    select_finalists,
)
from ecogym.kernel.config import ConfigError
from ecogym.protocol.baselines import BaselineProfile
from ecogym.protocol.views import Origins
from ecogym.service import Service
from ecogym.solvers.base import Genome, SolverContext
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench, synthetic_task

load_domains()


class StepAndRoleContractTests(unittest.TestCase):
    def test_parse_step_helpers_and_legacy_steps_map(self) -> None:
        self.assertEqual(STEPS, {"1h": 24, "1d": 1})
        expected = [
            ("30s", 30, 2880.0, "30s"),
            ("30S", 30, 2880.0, "30s"),
            ("5min", 300, 288.0, "5min"),
            ("15m", 900, 96.0, "15min"),
            ("15MIN", 900, 96.0, "15min"),
            ("1h", 3600, 24.0, "1h"),
            ("1H", 3600, 24.0, "1h"),
            ("6h", 21600, 4.0, "6h"),
            ("1d", 86400, 1.0, "1D"),
            ("1D", 86400, 1.0, "1D"),
            ("1W", 604800, 1.0 / 7.0, "1W"),
            ("2w", 1209600, 1.0 / 14.0, "2W"),
        ]
        for raw, secs, per_day, norm in expected:
            with self.subTest(step=raw):
                self.assertEqual(parse_step_seconds(raw), secs)
                self.assertAlmostEqual(steps_per_day(raw), per_day, places=12)
                self.assertEqual(step_timedelta_str(raw), norm)
                self.assertEqual(step_numpy_timedelta(raw), np.timedelta64(secs, "s"))

        for bad in ("", "   ", "0s", "0h", "-1h", "-5min", "1.5h", "1month", "1y", "12", "h", "abc"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_step_seconds(bad)
        with self.assertRaises(ValueError):
            parse_step_seconds(None)  # type: ignore[arg-type]

    def test_canonical_role_mapping_and_domain_neutrality(self) -> None:
        self.assertEqual(
            CANONICAL_ROLES,
            ("target", "action", "forecast", "environment", "state", "calendar", "audit", "other"),
        )
        cases = {
            "target": "target",
            "action": "action",
            "control": "action",
            "actuator": "action",
            "reactive_action": "action",
            "controller_vip": "action",
            "weather_forecast": "forecast",
            "forecast": "forecast",
            "nwp": "forecast",
            "environment": "environment",
            "outside_weather": "environment",
            "weather": "environment",
            "forcing": "environment",
            "driver": "environment",
            "exogenous": "environment",
            "resource": "environment",
            "state": "state",
            "community_state": "state",
            "population": "state",
            "calendar": "calendar",
            "audit": "audit",
            "outcome": "audit",
            "unknown_custom_tag": "other",
            "": "other",
        }
        for raw, expected in cases.items():
            with self.subTest(role=raw):
                self.assertEqual(canonical_role(raw), expected)
                self.assertIn(canonical_role(raw), CANONICAL_ROLES)
        self.assertEqual(canonical_role(None), "other")

        spec_src = (Path(__file__).resolve().parents[2] / "src" / "ecogym" / "data" / "spec.py").read_text(
            encoding="utf-8"
        ).lower()
        for forbidden in ("crop", "species", "greenhouse", "microcosm", "cucumber", "tomato", "algae", "root_zone"):
            self.assertNotIn(forbidden, spec_src)

    def test_dataset_spec_and_csv_loader_accept_arbitrary_steps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step, timestamps, expected_per_day in (
                ("30s", ["2026-01-01 00:00:00", "2026-01-01 00:00:30", "2026-01-01 00:01:00"], 2880),
                ("5min", ["2026-01-01 00:00:00", "2026-01-01 00:05:00", "2026-01-01 00:10:00"], 288),
                ("15m", ["2026-01-01 00:00:00", "2026-01-01 00:15:00", "2026-01-01 00:30:00"], 96),
                ("6h", ["2026-01-01 00:00:00", "2026-01-01 06:00:00", "2026-01-01 12:00:00"], 4),
                ("1W", ["2026-01-05 00:00:00", "2026-01-12 00:00:00", "2026-01-19 00:00:00"], 1.0 / 7.0),
            ):
                with self.subTest(step=step):
                    ds_dir = root / f"ds_{step}"
                    (ds_dir / "ep1").mkdir(parents=True)
                    rows = ["time,y"] + [f"{ts},{idx + 1.0}" for idx, ts in enumerate(timestamps)]
                    (ds_dir / "ep1" / "series.csv").write_text("\n".join(rows), encoding="utf-8")
                    toml_path = root / f"ds_{step}.toml"
                    toml_path.write_text(
                        textwrap.dedent(
                            f"""
                            id = "ds_{step}"
                            title = "Synthetic {step}"
                            path = "ds_{step}"
                            loader = "csv_tables"
                            step = "{step}"
                            episodes = "*/series.csv"

                            [[columns]]
                            name = "y"
                            role = "state"
                            unit = "u"
                            aliases = ["y"]
                            required = true

                            [[tables]]
                            file = "series.csv"
                            time = ["time"]
                            columns = ["y"]
                            """
                        ).lstrip(),
                        encoding="utf-8",
                    )
                    spec = load_dataset_spec(toml_path)
                    self.assertAlmostEqual(float(spec.steps_per_day), float(expected_per_day), places=12)
                    frame = load_csv_tables(spec, ds_dir)
                    self.assertEqual(frame.step, step)
                    self.assertEqual(len(frame), 3)
                    self.assertEqual(np.diff(frame.time).tolist(), [1, 1])
                    np.testing.assert_allclose(frame.columns["y"], [1.0, 2.0, 3.0])

            bad_toml = root / "bad_step.toml"
            bad_toml.write_text(
                textwrap.dedent(
                    """
                    id = "bad"
                    title = "Bad"
                    path = "bad"
                    loader = "csv_tables"
                    step = "0h"
                    episodes = "*/series.csv"
                    """
                ).lstrip(),
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                load_dataset_spec(bad_toml)


class SegmentIdContractTests(unittest.TestCase):
    def test_frame_segment_id_optional_backward_compatible_and_select_preserving(self) -> None:
        specs = {"y": ColumnSpec("y", "state", "u")}
        t_a = np.array([10, 11, 12, 15, 16, 17], dtype=np.int64)
        t_b = np.array([20, 21, 22], dtype=np.int64)
        base = Frame.build(
            "seg_test",
            "15min",
            [("A", t_a, {"y": np.ones(6)}), ("B", t_b, {"y": np.full(3, 2.0)})],
            specs,
        )
        self.assertIsNone(base.segment_id)

        seg_a = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        seg_b = np.array([2, 2, 2], dtype=np.int64)
        framed = Frame.build(
            "seg_test",
            "15min",
            [("A", t_a, {"y": np.ones(6)}), ("B", t_b, {"y": np.full(3, 2.0)})],
            specs,
            segment_ids={"A": seg_a, "B": seg_b},
        )
        assert framed.segment_id is not None
        self.assertEqual(framed.segment_id.dtype, np.int64)
        self.assertEqual(framed.segment_id.shape, framed.time.shape)
        self.assertFalse(framed.segment_id.flags.writeable)
        self.assertNotEqual(framed.digest, base.digest)
        # Rows 10..17 in A: 10,11,12 -> seg 0; absent gap 13,14 -> -1; 15,16,17 -> seg 1
        rows_a = framed.episode_rows("A")
        self.assertEqual(framed.segment_id[rows_a].tolist(), [0, 0, 0, -1, -1, 1, 1, 1])

        sub = framed.select(["B"])
        assert sub.segment_id is not None
        self.assertEqual(sub.segment_id.tolist(), [2, 2, 2])

        with self.assertRaises(ValueError):
            Frame.build("bad", "15min", [("A", t_a, {"y": np.ones(6)})], specs, segment_ids={"A": np.zeros(3)})
        with self.assertRaises(ValueError):
            Frame.build("bad", "badstep", [("A", t_a, {"y": np.ones(6)})], specs)

    def test_microcosm_loaders_populate_real_well_segment_ids_including_cache(self) -> None:
        for ds_id in ("microcosm_algae_b1_2026", "microcosm_algae_b2_2026", "microcosm_algae_b1_2026_v2"):
            with self.subTest(dataset=ds_id):
                frame = load_frame(ds_id, cache=True)
                self.assertIsNotNone(frame.segment_id)
                assert frame.segment_id is not None
                self.assertEqual(frame.segment_id.dtype, np.int64)
                self.assertEqual(frame.segment_id.shape, frame.time.shape)
                self.assertTrue(np.all(frame.segment_id[frame.present] >= 0))
                self.assertTrue(np.all(frame.segment_id[~frame.present] == -1))

                # Within each episode, every 12-day well has one unique constant segment_id,
                # even when internal failed captures yield NaN density values.
                ep0 = frame.episode_ids[0]
                rows = frame.episode_rows(ep0)
                segs = frame.segment_id[rows]
                pres = frame.present[rows]
                n_wells = int(np.count_nonzero(pres)) // ACTIVE_DAYS
                seen_well_ids: set[int] = set()
                for w in range(n_wells):
                    start = w * SLOT_DAYS
                    well_segs = segs[start : start + ACTIVE_DAYS]
                    self.assertEqual(np.unique(well_segs).size, 1)
                    wid = int(well_segs[0])
                    self.assertGreaterEqual(wid, 0)
                    self.assertNotIn(wid, seen_well_ids)
                    seen_well_ids.add(wid)
                    if start + SLOT_DAYS <= segs.size:
                        barrier = segs[start + ACTIVE_DAYS : start + SLOT_DAYS]
                        self.assertTrue(np.all(barrier == -1))


class ProbesGeneralizationTests(unittest.TestCase):
    def test_steps_to_datetimes_handles_arbitrary_steps(self) -> None:
        steps = np.array([0, 1, 2], dtype=np.int64)
        dt_5m = _steps_to_datetimes(steps, "5min")
        self.assertEqual(int((dt_5m[1] - dt_5m[0]) / np.timedelta64(1, "s")), 300)
        dt_6h = _steps_to_datetimes(steps, "6h")
        self.assertEqual(int((dt_6h[1] - dt_6h[0]) / np.timedelta64(1, "s")), 21600)
        dt_1w = _steps_to_datetimes(steps, "1W")
        self.assertEqual(int((dt_1w[1] - dt_1w[0]) / np.timedelta64(1, "s")), 604800)

    def test_constant_treatment_probe_exposes_perturbed_stage_values_with_segment_id(self) -> None:
        # Adjacent segments without NaN barriers, separated ONLY by explicit segment_id,
        # where treatment column `u` is constant within each segment and varies across segments.
        n_segs = 8
        seg_len = 10
        n_total = n_segs * seg_len
        times = np.arange(1000, 1000 + n_total, dtype=np.int64)
        seg_ids = np.repeat(np.arange(n_segs, dtype=np.int64), seg_len)
        u_vals = np.repeat(np.linspace(10.0, 24.0, n_segs), seg_len)
        y_vals = 0.5 * u_vals + np.sin(np.arange(n_total) * 0.2)
        specs = {
            "y": ColumnSpec("y", "state", "u"),
            "u": ColumnSpec("u", "environment", "u"),
        }
        frame = Frame.build(
            "seg_probe",
            "15min",
            [("A", times, {"y": y_vals, "u": u_vals})],
            specs,
            segment_ids={"A": seg_ids},
        )
        task = synthetic_task(
            id="seg_probe_task@1",
            dataset="seg_probe",
            episodes=("A",),
            horizons=(1, 2),
            season_steps=4,
            history_steps=4,
            block_steps=4,
            exogenous_roles=("environment",),
            known_future_roles=("environment",),
            probes=(
                {
                    "name": "u_raises_y",
                    "column": "u",
                    "delta": 5.0,
                    "target": "y",
                    "expected_sign": 1,
                    "min_compliance": 0.9,
                },
            ),
        )
        mask = np.ones(len(frame), dtype=bool)
        origins = Origins(
            frame,
            np.arange(len(frame), dtype=np.int64),
            stage="calibration_uq",
            history=mask,
            labels=mask,
            future_region=mask,
            known_future_roles=("environment",),
            target_names=("y",),
        )
        base_values = np.column_stack([frame.columns["y"], frame.columns["u"]])
        captured: list[tuple[dict[str, np.ndarray], np.ndarray | None, np.ndarray | None]] = []

        class _HistReadingPredictor:
            def predict_many(self, origins_list, ctx):
                outs = []
                for orig in origins_list:
                    ov = probe_history_overrides(orig, frame)
                    sv = probe_stage_values(orig, times, ("y", "u"), base_values=base_values)
                    captured.append((ov, sv, orig._frame.segment_id))
                    # Predict purely from historical u(t) to verify perturb_history propagated!
                    u0 = orig.past("u", 0)
                    outs.append({f"y@{h}": 0.5 * u0 for h in ctx.task.horizons})
                return outs

        ctx = SolverContext(
            task=task,
            baselines=BaselineProfile(
                kinds={cell.key: "persistence" for cell in task.cells},
                evidence={},
                digest="test-baseline",
            ),
        )
        report = run_counterfactual_probe(_HistReadingPredictor(), origins, ctx, sample_size=32)
        self.assertTrue(report["summary"]["all_passed"], report)
        self.assertTrue(report["probes"][0]["perturb_history"])
        self.assertEqual(len(captured), 2)
        # First call is base origins -> empty history overrides, None stage_values
        self.assertEqual(captured[0][0], {})
        self.assertIsNone(captured[0][1])
        # Second call is perturbed constant-treatment origins -> u perturbed by +5.0 and segment_id preserved!
        self.assertIn("u", captured[1][0])
        self.assertIsNotNone(captured[1][1])
        assert captured[1][1] is not None
        np.testing.assert_allclose(captured[1][1][:, 1] - base_values[:, 1], 5.0)
        np.testing.assert_array_equal(captured[1][2], frame.segment_id)


class SuiteStatisticalGateTests(unittest.TestCase):
    def test_diagnostic_empty_block_check_is_domain_neutral(self) -> None:
        suite_src = (Path(__file__).resolve().parents[2] / "src" / "ecogym" / "evaluation" / "suite.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("n_uninoculated", suite_src)

        rep = {
            "diagnostics": {
                "d1": {
                    "passed": True,
                    "empty_n": {"n": 0, "violation_rate": 1.0},
                    "empty_subset": {"n_samples": 0, "violation_rate": 1.0},
                    "active": {"n": 50, "n_violations": 0, "violation_rate": 0.04},
                    "post_clip": {"n": 50, "violation_rate": 0.99},
                }
            }
        }
        self.assertAlmostEqual(extract_diagnostic_violation_rate(rep), 0.04)

    def test_unified_one_sided_tail_across_signed_rank_t_and_bootstrap(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        obs = stage.baseline + 1.0
        unit_stage = type(stage)(
            stage.name,
            stage.origins,
            stage.cells,
            obs,
            stage.baseline,
            stage.blocks,
            np.ones(len(stage.cells), dtype=float),
            stage.weights,
        )

        def make_pair(tid: str, gain: float) -> TaskPair:
            zeros = np.zeros(len(unit_stage.cells), int)
            inc = Evaluation(Genome("inc"), unit_stage, obs - np.ones_like(obs), zeros)
            err = 1.0 - gain if gain >= 0 else 1.0 / (1.0 + gain)
            cand = Evaluation(Genome("cand"), unit_stage, obs - np.full_like(obs, err), zeros)
            return TaskPair(tid, (cand,), (inc,))

        # N=4 with signed_rank falls back to tasks_t because 2^-4 = 0.0625 > 0.05.
        # Choose gains whose t-stat lies strictly between one-sided t_{0.95,3}=2.353 and two-sided t_{0.975,3}=3.182.
        gains_4 = [0.008, 0.012, 0.030, 0.046]
        arr4 = np.asarray(gains_4)
        mean4 = float(arr4.mean())
        se4 = float(arr4.std(ddof=1)) / math.sqrt(4)
        t_stat = mean4 / se4
        self.assertGreater(t_stat, t_quantile(0.95, 3))
        self.assertLess(t_stat, t_quantile(0.975, 3))

        pairs_4 = [make_pair(f"t{i}", g) for i, g in enumerate(gains_4)]
        dec_4 = compare_suite(pairs_4, SuiteGates(test="signed_rank", confidence=0.95, min_delta=0.005), "seed-4")
        self.assertEqual(dec_4.basis, "tasks_t")
        self.assertTrue(dec_4.adopted, dec_4)
        expected_lo = mean4 - t_quantile(0.95, 3) * se4
        self.assertAlmostEqual(dec_4.interval[0], expected_lo, places=10)
        self.assertGreater(dec_4.interval[0], 0.0)

        # N=2 uses bootstrap with one-sided tail = 1 - level (0.05 at 0.95), strictly tighter than 0.025.
        rng = np.random.default_rng(123)
        base_err = stage.baseline - stage.observed
        # Per-block varying gain so bootstrap distribution has nonzero spread
        n_orig = stage.size
        block_ids = stage.blocks
        uniq_b = np.unique(block_ids)
        b_mult = np.linspace(0.65, 1.08, uniq_b.size)
        rng.shuffle(b_mult)
        mult_arr = np.ones(n_orig, dtype=np.float64)
        for bid, mult in zip(uniq_b, b_mult, strict=True):
            mult_arr[block_ids == bid] = mult
        cand_pred = stage.observed + base_err * mult_arr[None, :]
        inc_ev = Evaluation(Genome("inc"), stage, stage.baseline.copy(), np.zeros(len(stage.cells), int))
        cand_ev = Evaluation(Genome("cand"), stage, cand_pred, np.zeros(len(stage.cells), int))
        pairs_2 = [TaskPair("t0", (cand_ev,), (inc_ev,)), TaskPair("t1", (cand_ev,), (inc_ev,))]
        dec_95 = compare_suite(pairs_2, SuiteGates(test="signed_rank", confidence=0.95, min_delta=0.0), "seed-2")
        dec_975 = compare_suite(pairs_2, SuiteGates(test="signed_rank", confidence=0.975, min_delta=0.0), "seed-2")
        self.assertEqual(dec_95.basis, "bootstrap")
        # One-sided 0.95 (tail=0.05) lower bound is strictly higher than one-sided 0.975 (tail=0.025)
        self.assertGreater(dec_95.interval[0], dec_975.interval[0])

    def test_deterministic_pareto_rejects_pure_single_task_day_block_noise(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        genome = Genome("p")
        same = Evaluation(genome, stage, stage.baseline.copy(), np.zeros(len(stage.cells), int))

        # Construct noisy single-task predictions: huge improvement on ~half the blocks, regression on the rest
        # so overall task delta > 8 * min_delta (0.04) -> suite delta > 0.005, yet day-block CI crosses 0!
        uniq_b = np.unique(stage.blocks)
        noisy_pred = stage.baseline.copy()
        for idx_b, bid in enumerate(uniq_b):
            sel = stage.blocks == bid
            if idx_b % 2 == 0:
                noisy_pred[:, sel] = stage.observed[:, sel]
            else:
                noisy_pred[:, sel] = stage.observed[:, sel] + 1.30 * (stage.baseline[:, sel] - stage.observed[:, sel])
        noisy_ev = Evaluation(genome, stage, noisy_pred, np.zeros(len(stage.cells), int))

        pairs = [TaskPair("t0", (noisy_ev,), (same,))] + [TaskPair(f"t{i}", (same,), (same,)) for i in range(1, 8)]
        gates = SuiteGates(test="signed_rank", confidence=0.95, min_delta=0.005)
        dec = compare_suite(pairs, gates, "noise-seed", deterministic=True)
        self.assertGreater(dec.delta, gates.min_delta)
        self.assertLessEqual(dec.interval[0], 0.0)
        self.assertLessEqual(dec.tasks[0].interval[0], 0.0)
        self.assertFalse(dec.adopted)
        self.assertEqual(dec.reason, "interval_crosses_zero")

        # Contrast: genuine single-task improvement across all day blocks -> verdict.interval[0] > 0 -> adopts!
        good_ev = Evaluation(genome, stage, stage.observed.copy(), np.zeros(len(stage.cells), int))
        good_pairs = [TaskPair("t0", (good_ev,), (same,))] + [TaskPair(f"t{i}", (same,), (same,)) for i in range(1, 8)]
        dec_good = compare_suite(good_pairs, gates, "noise-seed", deterministic=True)
        self.assertTrue(dec_good.adopted)
        self.assertEqual(dec_good.reason, "pareto_improvement")
        self.assertGreater(dec_good.tasks[0].interval[0], 0.0)

    def test_evaluate_probe_gate_single_source_of_truth(self) -> None:
        gates_cal = SuiteGates(require_probes=True, min_probe_pass_rate=0.75, probe_regression_tol=0.02)
        verdict = evaluate_probe_gate(
            {"t0": {"probe_passed": True, "probe_pass_rate": 0.80, "probe_status": "passed"}},
            gates_cal,
            incumbent_pass_rate=0.80,
        )
        self.assertTrue(verdict.passed)
        self.assertEqual(verdict.mode, "calibrated")
        self.assertAlmostEqual(float(verdict.required_pass_rate or 0.0), 0.78, places=4)


class RelayGeneralizationTests(unittest.TestCase):
    def test_continuous_rank_sum_power_criterion_across_sizes_and_confidences(self) -> None:
        for conf in (0.90, 0.95):
            for n in range(5, 16):
                thresh = math.ceil(n / 2)
                for req in range(1, 7):
                    got = effective_relay_finalists(req, tasks=n, test="signed_rank", confidence=conf)
                    c1 = signed_rank_critical(n, 1.0 - conf)
                    if c1 < 0:
                        self.assertEqual(got, req)
                    else:
                        expected = 1
                        for k in range(req, 0, -1):
                            if signed_rank_critical(n, (1.0 - conf) / k) >= thresh:
                                expected = k
                                break
                        self.assertEqual(got, expected, f"N={n} conf={conf} req={req}")

    def test_relay_structured_runtime_without_chinese_regex(self) -> None:
        relay_src = (Path(__file__).resolve().parents[2] / "src" / "ecogym" / "evolution" / "relay.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("_SLOW_TASK_SEC_RE", relay_src)
        self.assertNotIn("单任务最高耗时", relay_src)

        stages = [
            {
                "stage": 1,
                "candidates": [
                    # Fast structured runtime (12s) with noisy Chinese warning text MUST NOT be falsely pruned!
                    {
                        "name": "r1_fast_warn",
                        "label": "g1r1a",
                        "digest": "d_fast_warn",
                        "behavior": "b_fw",
                        "warnings": ["单任务最高耗时 999.0s"],
                        "smoke": {"status": "ok", "seconds": 12.0},
                    },
                    # Structured per-task slow runtime (95s) MUST be pruned as runner-up!
                    {
                        "name": "r1_slow_task",
                        "label": "g1r1b",
                        "digest": "d_slow_task",
                        "behavior": "b_st",
                        "warnings": [],
                        "smoke": {"status": "ok", "seconds": 20.0, "tasks": {"t0": {"seconds": 95.0}}},
                    },
                ],
                "ranking": [
                    {
                        "name": "r1_fast_warn",
                        "beats_incumbent": True,
                        "paired": 2,
                        "better": 2,
                        "total_tasks": 2,
                        "mean_delta": 0.020,
                        "task_deltas": [{"task": "t0", "delta": 0.020}, {"task": "t1", "delta": 0.020}],
                    },
                    {
                        "name": "r1_slow_task",
                        "beats_incumbent": True,
                        "paired": 2,
                        "better": 2,
                        "total_tasks": 2,
                        "mean_delta": 0.018,
                        "task_deltas": [{"task": "t0", "delta": 0.018}, {"task": "t1", "delta": 0.018}],
                    },
                ],
            },
            {
                "stage": 2,
                "candidates": [
                    {"name": "r2_win", "label": "g1r2a", "digest": "d_win", "behavior": "b_win",
                     "smoke": {"status": "ok", "seconds": 4.0}},
                ],
                "ranking": [
                    {
                        "name": "r2_win",
                        "beats_incumbent": True,
                        "paired": 2,
                        "better": 2,
                        "total_tasks": 2,
                        "mean_delta": 0.030,
                        "task_deltas": [{"task": "t2", "delta": 0.030}, {"task": "t3", "delta": 0.030}],
                    },
                ],
            },
        ]
        chosen = select_finalists(stages, limit=3)
        self.assertEqual([c["digest"] for c in chosen], ["d_win", "d_fast_warn"])

    def test_dimensionless_relay_beats_and_task_cap_scaling(self) -> None:
        # Scaling all deltas, practical_delta, and task_cap by 0.2 preserves identical pass/fail decisions!
        for scale in (1.0, 0.2, 5.0):
            with self.subTest(scale=scale):
                self.assertTrue(
                    _relay_beats_incumbent(
                        paired=4,
                        better=2,
                        mean_delta=0.020 * scale,
                        hl_delta=0.015 * scale,
                        robust_delta=-0.015 * scale,
                        total_tasks=4,
                        min_delta=-0.030 * scale,
                        practical_delta=0.005 * scale,
                        task_cap=0.03 * scale,
                    )
                )
                self.assertFalse(
                    _relay_beats_incumbent(
                        paired=4,
                        better=2,
                        mean_delta=0.020 * scale,
                        hl_delta=0.015 * scale,
                        robust_delta=-0.045 * scale,
                        total_tasks=4,
                        min_delta=-0.060 * scale,
                        practical_delta=0.005 * scale,
                        task_cap=0.03 * scale,
                    )
                )

        # Verify rank_stage_candidates propagates custom min_delta & task_cap cleanly
        tasks = [synthetic_task(id=f"t{i}") for i in range(4)]
        baseline = {f"t{i}": 0.10 for i in range(4)}
        cands = [{"name": "c1", "label": "c1", "digest": "d1", "behavior": "b1"}]
        entries = [
            {"role": "candidate", "candidate": "c1", "task": "t0", "status": "finished", "score": 0.104},
            {"role": "candidate", "candidate": "c1", "task": "t1", "status": "finished", "score": 0.104},
            {"role": "candidate", "candidate": "c1", "task": "t2", "status": "finished", "score": 0.094},
            {"role": "candidate", "candidate": "c1", "task": "t3", "status": "finished", "score": 0.101},
        ]
        # Mean delta = +0.00075, min = -0.006, robust < 0 -> blocked under default min_delta=0.005, passes under 0.0005
        ranked_default = rank_stage_candidates(cands, entries, tasks, incumbent_baseline=baseline)
        self.assertFalse(ranked_default[0]["beats_incumbent"])
        ranked_scaled = rank_stage_candidates(
            cands, entries, tasks, incumbent_baseline=baseline, min_delta=0.0005, task_cap=0.006
        )
        self.assertTrue(ranked_scaled[0]["beats_incumbent"])


class ServiceAndClientStepGeneralizationTests(unittest.TestCase):
    def test_service_task_stages_handles_non_1h_1d_steps(self) -> None:
        # 120 days at 6h step = 480 steps (4 steps/day)
        n_steps = 120 * 4
        times = np.arange(10000, 10000 + n_steps, dtype=np.int64)
        y = np.sin(np.arange(n_steps) * 0.1) + 10.0
        specs = {"y": ColumnSpec("y", "state", "u")}
        frame = Frame.build("syn_6h", "6h", [("A", times, {"y": y})], specs)
        task = synthetic_task(
            id="syn_6h@1",
            dataset=frame.dataset_id,
            episodes=("A",),
            horizons=(1, 2),
            season_steps=4,
            history_steps=4,
            block_steps=4,
        )
        bench = synthetic_bench(task=task, frame=frame)
        with tempfile.TemporaryDirectory() as tmp:
            svc = Service(Path(tmp) / "ledger.sqlite3")
            svc._benches[task.id] = bench
            from unittest.mock import patch

            with patch("ecogym.episodes.judge.iso", side_effect=lambda arr, s: [str(int(x)) for x in arr]):
                info = svc.task_stages(task.id)
            self.assertEqual(info["step"], "6h")
            self.assertAlmostEqual(info["days"], 120.0, places=2)
            self.assertGreater(len(info["stages"]), 0)
            total_stage_days = sum(st["days"] for st in info["stages"])
            self.assertGreater(total_stage_days, 80.0)
            self.assertLessEqual(total_stage_days, 120.01)

    def test_client_js_step_parsing_and_relay_finalists_parity(self) -> None:
        client_path = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
        source = client_path.read_text(encoding="utf-8")
        # Extract the pure helper definitions for node execution without DOM dependencies
        re_sr = (
            r"/function signedRankCritical\([\s\S]*?\n    \}\n\n"
            r"    \/\*\*[\s\S]*?function effectiveRelayFinalists[\s\S]*?\n    \}/"
        )
        re_step = r"/function parseStepSeconds\([\s\S]*?function formatStepsHorizons\([\s\S]*?\n    \}/"
        script = f"""
const fs = require("fs");
const src = fs.readFileSync({json.dumps(str(client_path))}, "utf8");
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const m1 = src.match({re_sr});
const m2 = src.match({re_step});
if (!m1 || !m2) throw new Error("helpers not found");
const taskInfo = (catalog, ref) => (catalog.tasks || []).find((t) => t.id === ref);
eval(m1[0] + "\\n" + m2[0]);
const suite = {{ train: ["t_w", "t_5m", "t_6h", "t_1d", "t_1h"] }};
const catalog = {{
  tasks: [
    {{ id: "t_w", step: "1W", horizons: [1, 2] }},
    {{ id: "t_5m", step: "5min", horizons: [1, 12] }},
    {{ id: "t_6h", step: "6h", horizons: [1, 4] }},
    {{ id: "t_1d", step: "1d", horizons: [1, 3] }},
    {{ id: "t_1h", step: "1h", horizons: [1, 6, 24] }},
  ],
}};
const formatted = formatStepsHorizons(suite, catalog);
const n9_95 = [1, 2, 3, 4].map((k) =>
  effectiveRelayFinalists(k, {{ tasks: 9, test: "signed_rank", confidence: 0.95 }})
);
const n8_90 = [1, 2, 3, 4].map((k) =>
  effectiveRelayFinalists(k, {{ tasks: 8, test: "signed_rank", confidence: 0.90 }})
);
console.log(JSON.stringify({{
  secs: ["30s", "5min", "15m", "6h", "1W"].map(parseStepSeconds),
  formatted,
  n9_95,
  n8_90,
}}));
"""
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)
        self.assertEqual(out["secs"], [30, 300, 900, 21600, 604800])
        self.assertEqual(
            out["formatted"],
            "5min（1 / 12 步） + 1h（1 / 6 / 24h） + 6h（1 / 4 步） + 1d（1 / 3 天） + 1W（1 / 2 周）",
        )
        self.assertEqual(out["n9_95"], [1, 2, 2, 2])
        self.assertEqual(out["n8_90"], [1, 2, 3, 3])
        self.assertNotIn('const order = ["1h", "1d"]', source)


if __name__ == "__main__":
    unittest.main()
