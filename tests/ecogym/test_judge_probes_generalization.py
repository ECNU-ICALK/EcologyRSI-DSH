from __future__ import annotations

import datetime
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes import judge as judge_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.judge import (
    Limits,
    ProbeScenario,
    Run,
    calibration_fit_prefix_data,
    calibration_pre_stage,
    iso,
    judge_program,
    parse_step_seconds,
    predictor_spec,
    probe_quadratic_scaling,
    report_of,
    run_predictor_scenarios,
    stage_stream,
    step_numpy_timedelta,
    step_timedelta_str,
    steps_per_day,
    timestamps,
)
from ecogym.episodes.tools import (
    LADDER_FREE_EVALS,
    SE_PRE_Z,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    apply_probe_non_regression_guard,
    build_probe_scenario,
    builtin_submission_audit,
    effective_replace_margin,
    paired_block_se,
    paired_block_se_stats,
    plan_local_probe_scenarios,
    runtime_blackbox_warnings,
    starting_program,
    template_structure_warnings,
    walk_forward_selection,
)
from ecogym.episodes.workspace import LOCAL_STAGE, boundaries, task_brief
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.probes import _make_perturbed_frame
from ecogym.kernel import clock
from ecogym.solvers import Genome

from .helpers import synthetic_bench, synthetic_frame, synthetic_task


def _try_runtime() -> sbx.Runtime | None:
    try:
        return sbx.discover_runtime()
    except (sbx.SandboxUnavailable, PermissionError):
        return None


def _load_predictor_runner_module():
    path = Path(__file__).resolve().parents[2] / "src/ecogym/episodes/predictor_runner.py"
    # Load only the parsing helper via exec (avoiding module-level fd dup2 and hard pandas dependency).
    src = path.read_text(encoding="utf-8")

    def _fake_td(val=0, *, seconds=None, hours=None, unit=None):
        if seconds is not None:
            return datetime.timedelta(seconds=seconds)
        if hours is not None:
            return datetime.timedelta(hours=hours)
        if isinstance(val, str):
            return datetime.timedelta(seconds=parse_step_seconds(val))
        return datetime.timedelta(seconds=val / 1e9 if unit == "ns" else float(val))

    fake_pd = SimpleNamespace(Timedelta=_fake_td, notna=lambda x: x is not None)
    ns: dict[str, object] = {"pd": fake_pd}
    marker = "def _step_delta("
    idx_start = src.index(marker)
    idx_end = src.index("\ndef _load_fit_future(")
    snippet = "import contextlib\nimport numpy as np\n" + src[idx_start:idx_end]
    exec(compile(snippet, str(path), "exec"), ns)
    assert marker in snippet
    return ns


def _make_noisy_block_eval(
    stage,
    *,
    block_gains: np.ndarray,
    name: str,
) -> Evaluation:
    """Create an ``Evaluation`` whose per-block skill equals ``block_gains`` (giving controlled block SE)."""

    uniq = np.unique(stage.blocks)
    assert uniq.size == block_gains.size
    errors = np.ones((len(stage.cells), stage.size), dtype=np.float64)
    for b_id, g in zip(uniq, block_gains, strict=True):
        mask = stage.blocks == b_id
        # baseline error = 1.0 -> skill = (1 - err) / max(1, err)
        err_val = (1.0 - float(g)) if float(g) >= 0.0 else (1.0 / max(1e-3, 1.0 + float(g)))
        errors[:, mask] = err_val
    return Evaluation(
        Genome(name),
        stage,
        stage.observed - errors,
        np.zeros(len(stage.cells), dtype=int),
    )


class StepParsingAndSegmentIdTests(unittest.TestCase):
    def test_general_step_parsing_across_arbitrary_steps(self) -> None:
        cases = [
            ("30s", 30, 2880.0, "30s"),
            ("5min", 300, 288.0, "5min"),
            ("15m", 900, 96.0, "15min"),
            ("1h", 3600, 24.0, "1h"),
            ("6h", 21600, 4.0, "6h"),
            ("1d", 86400, 1.0, "1D"),
            ("1D", 86400, 1.0, "1D"),
            ("1W", 604800, 1.0 / 7.0, "1W"),
        ]
        for raw, exp_sec, exp_per_day, exp_td_str in cases:
            with self.subTest(step=raw):
                self.assertEqual(parse_step_seconds(raw), exp_sec)
                self.assertAlmostEqual(steps_per_day(raw), exp_per_day, places=6)
                self.assertEqual(step_timedelta_str(raw), exp_td_str)
                self.assertEqual(step_numpy_timedelta(raw), np.timedelta64(exp_sec, "s"))
                ts = timestamps(np.array([0, 1, 2], dtype=np.int64), raw)
                self.assertEqual(ts[1] - ts[0], np.timedelta64(exp_sec, "s"))
        # Sub-minute preserves seconds; minute-aligned keeps YYYY-MM-DDTHH:MM
        self.assertEqual(iso(np.array([0, 1], dtype=np.int64), "30s"), ["1899-12-30T00:00:00", "1899-12-30T00:00:30"])
        self.assertEqual(iso(np.array([0, 1], dtype=np.int64), "15m"), ["1899-12-30T00:00", "1899-12-30T00:15"])
        self.assertEqual(iso(np.array([0, 1], dtype=np.int64), "1W"), ["1899-12-30T00:00", "1900-01-06T00:00"])
        for bad in ("", "0h", "-5min", "10q"):
            with self.assertRaises(ValueError):
                parse_step_seconds(bad)

    def test_predictor_runner_step_delta_and_workspace_boundaries_arbitrary_steps(self) -> None:
        ns = _load_predictor_runner_module()
        step_delta = ns["_step_delta"]
        self.assertEqual(step_delta({"step": "30s"}, None), datetime.timedelta(seconds=30))
        self.assertEqual(step_delta({"step": "5min"}, None), datetime.timedelta(minutes=5))
        self.assertEqual(step_delta({"step": "15m"}, None), datetime.timedelta(minutes=15))
        self.assertEqual(step_delta({"step": "6h"}, None), datetime.timedelta(hours=6))
        self.assertEqual(step_delta({"step": "1d"}, None), datetime.timedelta(days=1))
        self.assertEqual(step_delta({"step": "1W"}, None), datetime.timedelta(weeks=1))

        # workspace.boundaries uses steps_per_day(step) instead of 1h/1d hardcoding
        bench = synthetic_bench(frame=synthetic_frame(days=40))
        # Patch step to 6h (4 steps/day) and check scored_days scales cleanly
        ep = bench.task.episodes[0]
        scored_start, scored_end = bench.partitions.intervals["model_selection"][ep]
        fake_frame = SimpleNamespace(
            step="6h",
            time=bench.frame.time,
            episode_rows=bench.frame.episode_rows,
        )
        fake_bench = SimpleNamespace(task=bench.task, frame=fake_frame, partitions=bench.partitions)
        bounds_6h = boundaries(fake_bench)  # type: ignore[arg-type]
        self.assertAlmostEqual(bounds_6h["scored_days"], round((scored_end - scored_start) / 4.0, 1), places=4)

    def test_segment_id_forwarded_in_calibration_fit_prefix_data_and_pre_split(self) -> None:
        base_bench = synthetic_bench(frame=synthetic_frame(days=60))
        n = len(base_bench.frame)
        # Assign 10 clean segments of equal length across the frame
        seg_id = np.repeat(np.arange(10, dtype=np.int64), math.ceil(n / 10))[:n]
        # Attach segment_id via lightweight frame wrapper (works both before and after Frame.segment_id merges)
        class _FrameWithSegmentId:
            def __init__(self, inner, segment_id: np.ndarray) -> None:
                self._inner = inner
                self.segment_id = segment_id

            def __len__(self) -> int:
                return len(self._inner)

            def __getattr__(self, name: str):
                return getattr(self._inner, name)

        wrapped_frame = _FrameWithSegmentId(base_bench.frame, seg_id)
        fake_bench = SimpleNamespace(
            task=base_bench.task,
            frame=wrapped_frame,
            partitions=base_bench.partitions,
            baselines=base_bench.baselines,
            scales=base_bench.scales,
            _stages={},
        )
        prefix = calibration_fit_prefix_data(fake_bench)  # type: ignore[arg-type]
        self.assertIn("segment_id", prefix)
        self.assertEqual(prefix["segment_id"].shape, (prefix["rows"],))
        self.assertEqual(prefix["segment_id"].dtype, np.int64)


class InlineSingleFitProbesAndStageValuesTests(unittest.TestCase):
    def test_build_probe_scenario_populates_stage_values_on_perturbed_frame(self) -> None:
        frame = synthetic_frame(days=30, seed=11)
        task = synthetic_task(
            id="syn_stage_vals@1",
            known_future_roles=("action",),
            probes=({"name": "x_pos", "column": "x", "delta": 3.0, "target": "y", "expected_sign": 1},),
        )
        bench = synthetic_bench(task=task, frame=frame)
        base_stream, data = stage_stream(bench, LOCAL_STAGE)
        origins = data.origins.without_labels().take(np.arange(4, dtype=np.int64))

        # 1) Future-only perturbation -> stage_values stays None
        fut_only = origins.with_future_override(lambda col, h, vals: vals + 3.0 if col == "x" else vals)
        sc_fut = build_probe_scenario(fut_only, base_stream, stage=LOCAL_STAGE, max_h=task.max_horizon)
        self.assertIsNone(sc_fut.stage_values)
        self.assertIsNotNone(sc_fut.stage_future)

        # 2) Perturbed frame (constant-treatment probe) -> stage_values populated and shifted by +3.0 on 'x'!
        pert_frame = _make_perturbed_frame(frame, "x", 3.0, None)
        pert_origins = origins.__class__(
            pert_frame,
            origins._rows,
            stage=origins.stage,
            history=origins._history,
            labels=None,
            future_region=origins._future_region,
            known_future_roles=origins._known_future_roles,
            target_names=origins._target_names,
            strata_column=origins._strata_column,
            _future_override=lambda _o, _c, _h, v: v,
        )
        sc_hist = build_probe_scenario(pert_origins, base_stream, stage=LOCAL_STAGE, max_h=task.max_horizon)
        self.assertIsNotNone(sc_hist.stage_values)
        assert sc_hist.stage_values is not None
        x_col_idx = base_stream.columns.index("x")
        np.testing.assert_allclose(
            sc_hist.stage_values[:, x_col_idx] - base_stream.values[:, x_col_idx],
            3.0,
            atol=1e-9,
        )

        # 3) Tiny-scale affine perturbation (1e-14 << 1e-12) is STILL detected via exact array_equal!
        tiny_frame = _make_perturbed_frame(frame, "x", 1e-14, None)
        tiny_origins = origins.__class__(
            tiny_frame,
            origins._rows,
            stage=origins.stage,
            history=origins._history,
            labels=None,
            future_region=origins._future_region,
            known_future_roles=origins._known_future_roles,
            target_names=origins._target_names,
            strata_column=origins._strata_column,
            _future_override=lambda _o, _c, _h, v: v,
        )
        sc_tiny = build_probe_scenario(tiny_origins, base_stream, stage=LOCAL_STAGE, max_h=task.max_horizon)
        self.assertIsNotNone(sc_tiny.stage_values)

    def test_inline_single_fit_probes_and_stage_values_real_sandbox(self) -> None:
        rt = _try_runtime()
        if rt is None:
            self.skipTest("sandbox runtime unavailable")

        frame = synthetic_frame(days=30, seed=19)
        task = synthetic_task(
            id="syn_inline_fit@1",
            known_future_roles=("action",),
            probes=(
                {"name": "x_pos_1", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},
                {"name": "x_pos_2", "column": "x", "delta": 4.0, "target": "y", "expected_sign": 1},
            ),
        )
        bench = synthetic_bench(task=task, frame=frame)
        base_stream, _ = stage_stream(bench, LOCAL_STAGE)
        spec = predictor_spec(bench)
        scenarios = plan_local_probe_scenarios(bench, LOCAL_STAGE, sample_size=4)
        self.assertEqual(len(scenarios), 2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_dir = root / "work" / "submission"
            sub_dir.mkdir(parents=True)
            (sub_dir / "predictor.py").write_text(
                "import sys\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.bias = 0.0\n"
                "    def fit(self, history, future=None):\n"
                "        print('SINGLE_FIT_MARKER', file=sys.stderr)\n"
                "        self.bias = float(history['y'].iloc[-1])\n"
                "    def forecast(self, history, future=None):\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        x0 = float(history['x'].iloc[-1])\n"
                "        out = []\n"
                "        for h in self.spec['horizons']:\n"
                "            fx = float(future['x'].iloc[h - 1]) if future is not None else 0.0\n"
                "            out.append(0.5 * y0 + 0.5 * self.bias + 0.1 * x0 + 0.4 * fx)\n"
                "        return {'y': out}\n",
                encoding="utf-8",
            )

            # 1) Backward-compatible 2-tuple when probe_scenarios=None
            rep2, ev2 = judge_program(bench, sub_dir, LOCAL_STAGE, rt, limits=Limits(total_seconds=60.0))
            self.assertEqual(rep2["status"], "ok")
            self.assertEqual(rep2["stderr"].count("SINGLE_FIT_MARKER"), 1)
            self.assertFalse(rep2["future_sensitivity"]["future_ignored"])
            self.assertGreater(rep2["future_sensitivity"]["max_abs_delta"], 0.0)
            self.assertEqual(ev2.stage.name, LOCAL_STAGE)

            # 2) Inline single-fit 3-tuple when probe_scenarios provided -> STILL ONLY 1 fit()!
            rep3, _ev3, probe_runs = judge_program(
                bench, sub_dir, LOCAL_STAGE, rt, limits=Limits(total_seconds=60.0), probe_scenarios=scenarios
            )
            self.assertEqual(rep3["status"], "ok")
            self.assertEqual(len(probe_runs), 2)
            self.assertTrue(all(r.status == "ok" for r in probe_runs))
            self.assertEqual(rep3["stderr"].count("SINGLE_FIT_MARKER"), 1)

            # 3) Sealed stage strictly rejected for probe_scenarios
            with self.assertRaises(PermissionError):
                judge_program(bench, sub_dir, "validation", rt, probe_scenarios=scenarios)

            # 4) Stage-values historical override reaches predictor in both stateless & stateful modes!
            x_idx = base_stream.columns.index("x")
            ask = base_stream.ask[:3].copy()
            pert_vals = base_stream.values.copy()
            pert_vals[:, x_idx] += 10.0
            runs_hv = run_predictor_scenarios(
                sub_dir,
                base_stream,
                [
                    ProbeScenario(ask=ask, stage_future=base_stream.stage_future),
                    ProbeScenario(ask=ask, stage_future=base_stream.stage_future, stage_values=pert_vals),
                ],
                spec,
                rt,
                limits=Limits(total_seconds=60.0),
                step=bench.frame.step,
            )
            self.assertEqual(runs_hv[0].status, "ok")
            self.assertEqual(runs_hv[1].status, "ok")
            # 0.1 * (+10.0) = +1.0 difference purely from stage_values!
            np.testing.assert_allclose(runs_hv[1].predicted - runs_hv[0].predicted, 1.0, atol=1e-6)

            # 5) End-to-end EpisodeTools.evaluate_local() runs ONE fit() total (no run_predictor_scenarios fallback!)
            start = starting_program(bench, root, rt, Limits(total_seconds=60.0), programs=root / "progs")
            self.assertIsNotNone(start)
            assert start is not None
            self.assertEqual(start["probes"]["status"], "passed")
            self.assertAlmostEqual(start["probes"]["pass_rate"], 1.0)
            self.assertEqual(start["report"]["stderr"].count("SINGLE_FIT_MARKER"), 1)

            # Modify predictor slightly so digest differs from start
            (sub_dir / "predictor.py").write_text(
                (sub_dir / "predictor.py").read_text(encoding="utf-8").replace("0.4 * fx", "0.45 * fx"),
                encoding="utf-8",
            )
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=rt,
                limits=Limits(total_seconds=60.0),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                start=start,
                programs=root / "progs2",
                selection_policy="single_window/1",
                require_probes=True,
            )
            with patch("ecogym.episodes.tools.run_predictor_scenarios") as no_second_fit:
                ev_res = tools.evaluate_local()
            no_second_fit.assert_not_called()
            self.assertEqual(ev_res["probes"]["status"], "passed")
            self.assertAlmostEqual(ev_res["probes"]["pass_rate"], 1.0)
            self.assertEqual(ev_res["stderr_tail"].count("SINGLE_FIT_MARKER"), 1)

    def test_apply_probe_non_regression_guard_aligns_with_evaluate_probe_gate(self) -> None:
        sel = {"passed": True, "reason": "passed"}
        start_p = {"status": "passed", "evaluated": 10, "passed": 10, "pass_rate": 1.0, "total": 10}
        cand_drop = {"status": "failed", "evaluated": 10, "passed": 7, "pass_rate": 0.7, "total": 10}
        cand_ok = {"status": "passed", "evaluated": 10, "passed": 9, "pass_rate": 0.9, "total": 10}
        cand_err = {"status": "error", "error": "probe_run_timeout", "evaluated": 0, "pass_rate": None, "total": 10}

        # Calibrated mode (explicit min_probe_pass_rate=0.70): drop_cap=0.15 yields required=0.85
        blocked, warn = apply_probe_non_regression_guard(
            sel, cand_drop, start_p, require_probes=True, min_probe_pass_rate=0.70, drop_cap=0.15
        )
        self.assertFalse(blocked["passed"])
        self.assertEqual(blocked["reason"], "probe_regression_above_cap")
        self.assertAlmostEqual(blocked["required_probe_pass_rate"], 0.85, places=4)
        self.assertIsNotNone(warn)

        passed, warn_soft = apply_probe_non_regression_guard(
            sel, cand_ok, start_p, require_probes=True, min_probe_pass_rate=0.70, drop_cap=0.15
        )
        self.assertTrue(passed["passed"])
        self.assertIsNotNone(warn_soft)  # drop 0.10 > 0.05 soft warn

        # Strict mode (min_probe_pass_rate=None): aligns with outer evaluate_probe_gate (required=1.0)
        strict_blocked, _ = apply_probe_non_regression_guard(
            sel, cand_ok, start_p, require_probes=True, min_probe_pass_rate=None, drop_cap=0.15
        )
        self.assertFalse(strict_blocked["passed"])
        self.assertAlmostEqual(strict_blocked["required_probe_pass_rate"], 1.0, places=4)

        errored, _ = apply_probe_non_regression_guard(sel, cand_err, start_p, require_probes=True)
        self.assertFalse(errored["passed"])
        self.assertEqual(errored["reason"], "probe_eval_error")


class PairedSEWalkForwardAndEarlyStopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = synthetic_bench(frame=synthetic_frame(days=120))
        uq_raw = self.bench.stage(LOCAL_STAGE)
        self.uq_stage = replace(uq_raw, observed=uq_raw.baseline + 1.0)
        pre_built = calibration_pre_stage(self.bench)
        assert pre_built is not None
        _, pre_raw = pre_built
        self.pre_stage = replace(pre_raw, observed=pre_raw.baseline + 1.0)

    def test_paired_se_adapts_to_snr_and_avoids_hard_cliffs(self) -> None:
        n_uq = np.unique(self.uq_stage.blocks).size
        n_pre = np.unique(self.pre_stage.blocks).size
        start_uq = _make_noisy_block_eval(self.uq_stage, block_gains=np.full(n_uq, 0.03), name="s_low")
        start_pre = _make_noisy_block_eval(self.pre_stage, block_gains=np.full(n_pre, 0.03), name="sp_low")

        # 1) High-SNR, low theoretical ceiling (~0.06): small real gain +0.012 with tiny block SE (~0.002) PASSES!
        rng = np.random.default_rng(7)
        hi_snr_uq = _make_noisy_block_eval(
            self.uq_stage, block_gains=0.03 + 0.012 + rng.normal(0.0, 0.004, size=n_uq), name="c_hisnr_uq"
        )
        hi_snr_pre = _make_noisy_block_eval(
            self.pre_stage, block_gains=0.03 + 0.012 + rng.normal(0.0, 0.004, size=n_pre), name="c_hisnr_pre"
        )
        se_hi = paired_block_se(hi_snr_uq, start_uq)
        assert se_hi is not None
        self.assertLess(se_hi, 0.004)
        res_hi = walk_forward_selection(
            hi_snr_uq, start_uq, candidate_pre=hi_snr_pre, start_pre=start_pre, unique_evals=1
        )
        self.assertTrue(res_hi["passed"], res_hi)
        self.assertIn("se_wf_paired", res_hi)

        # 1b) High-SNR, high skill ceiling (~0.85): small real +0.007 gain (above MIN_PRACTICAL_GAIN=0.005,
        #     well below static REPLACE_MARGIN=0.02) with tiny block SE (~0.001) PASSES too!
        start_hi_uq = _make_noisy_block_eval(self.uq_stage, block_gains=np.full(n_uq, 0.84), name="s_hi")
        start_hi_pre = _make_noisy_block_eval(self.pre_stage, block_gains=np.full(n_pre, 0.84), name="sp_hi")
        n_hi_uq = rng.normal(0.0, 0.002, size=n_uq)
        n_hi_uq -= n_hi_uq.mean()
        n_hi_pre = rng.normal(0.0, 0.002, size=n_pre)
        n_hi_pre -= n_hi_pre.mean()
        cand_hi_uq = _make_noisy_block_eval(self.uq_stage, block_gains=0.84 + 0.007 + n_hi_uq, name="c_hi_uq")
        cand_hi_pre = _make_noisy_block_eval(self.pre_stage, block_gains=0.84 + 0.007 + n_hi_pre, name="c_hi_pre")
        res_hi_ceil = walk_forward_selection(
            cand_hi_uq, start_hi_uq, candidate_pre=cand_hi_pre, start_pre=start_hi_pre, unique_evals=1
        )
        self.assertTrue(res_hi_ceil["passed"], res_hi_ceil)

        # 2) Low-SNR noisy candidate (correlated swings): large block SE (~0.06+), small mean gain -> REJECTED!
        alt_uq = np.where((np.arange(n_uq) // 3) % 2 == 0, 0.20, -0.17)
        alt_pre = np.where((np.arange(n_pre) // 3) % 2 == 0, 0.19, -0.16)
        lo_snr_uq = _make_noisy_block_eval(self.uq_stage, block_gains=0.03 + alt_uq, name="c_losnr_uq")
        lo_snr_pre = _make_noisy_block_eval(self.pre_stage, block_gains=0.03 + alt_pre, name="c_losnr_pre")
        se_lo = paired_block_se(lo_snr_uq, start_uq)
        assert se_lo is not None
        self.assertGreater(se_lo, 0.03)
        res_lo = walk_forward_selection(
            lo_snr_uq, start_uq, candidate_pre=lo_snr_pre, start_pre=start_pre, unique_evals=1
        )
        self.assertFalse(res_lo["passed"], res_lo)

        # 3) Strong template on moderate SE with q=8 queries still clears gentle Ladder (no harsh sqrt(2*log(1+q)))
        strong_uq = _make_noisy_block_eval(self.uq_stage, block_gains=np.full(n_uq, 0.30), name="ss_uq")
        strong_pre = _make_noisy_block_eval(self.pre_stage, block_gains=np.full(n_pre, 0.30), name="ss_pre")
        n_s_uq = rng.normal(0.0, 0.015, size=n_uq)
        n_s_uq -= n_s_uq.mean()
        n_s_pre = rng.normal(0.0, 0.015, size=n_pre)
        n_s_pre -= n_s_pre.mean()
        cand_strong_uq = _make_noisy_block_eval(
            self.uq_stage, block_gains=0.30 + 0.016 + n_s_uq, name="cs_uq"
        )
        cand_strong_pre = _make_noisy_block_eval(
            self.pre_stage, block_gains=0.30 + 0.014 + n_s_pre, name="cs_pre"
        )
        res_strong = walk_forward_selection(
            cand_strong_uq, strong_uq, candidate_pre=cand_strong_pre, start_pre=strong_pre, unique_evals=8
        )
        self.assertTrue(res_strong["passed"], res_strong)

        # 4) Pre-fold non-regression uses -z_pre * SE_pre_paired cleanly on moderate starts (< 0.15);
        #    on strong templates (start=0.30 >= 0.20), V28 enforces strict pre_delta >= 0.0!
        mod_uq = _make_noisy_block_eval(self.uq_stage, block_gains=np.full(n_uq, 0.10), name="sm_uq")
        mod_pre = _make_noisy_block_eval(self.pre_stage, block_gains=np.full(n_pre, 0.10), name="sm_pre")
        dip_wave = np.where((np.arange(n_pre) // 2) % 2 == 0, 0.08, -0.08)
        dip_wave = dip_wave - dip_wave.mean()
        pre_noisy_dip_mod = _make_noisy_block_eval(
            self.pre_stage, block_gains=0.10 + 0.001 + dip_wave, name="p_dip_mod"
        )
        se_pre_dip = paired_block_se(pre_noisy_dip_mod, mod_pre)
        assert se_pre_dip is not None
        self.assertGreater(SE_PRE_Z * se_pre_dip, 0.005)
        cand_big_uq_mod = _make_noisy_block_eval(
            self.uq_stage, block_gains=0.10 + 0.05 + rng.normal(0.0, 0.01, size=n_uq), name="cb_uq_mod"
        )
        res_pre_tol = walk_forward_selection(
            cand_big_uq_mod, mod_uq, candidate_pre=pre_noisy_dip_mod, start_pre=mod_pre, unique_evals=1
        )
        self.assertTrue(res_pre_tol["passed"], res_pre_tol)
        self.assertTrue(res_pre_tol.get("pre_noise_tolerated"))

        # V34: calibrated one-sided pre_floor = -min(0.05, max(0.015, 1.65 * se_pre)) when wf_delta >= 0.
        # A noisy z ~= -0.75 dip passes cleanly, whereas a genuine -0.045 regression (< -1.65 * se_pre) blocks!
        pre_noisy_dip_strong = _make_noisy_block_eval(
            self.pre_stage, block_gains=0.30 + 0.001 + dip_wave, name="p_dip"
        )
        cand_big_uq = _make_noisy_block_eval(
            self.uq_stage, block_gains=0.30 + 0.05 + rng.normal(0.0, 0.01, size=n_uq), name="cb_uq"
        )
        res_strong_tol = walk_forward_selection(
            cand_big_uq, strong_uq, candidate_pre=pre_noisy_dip_strong, start_pre=strong_pre, unique_evals=1
        )
        self.assertTrue(res_strong_tol["passed"], res_strong_tol)
        self.assertGreaterEqual(res_strong_tol["effective_pre_floor"], -0.05)
        self.assertLessEqual(res_strong_tol["effective_pre_floor"], -0.015)

        pre_real_drop_strong = _make_noisy_block_eval(
            self.pre_stage, block_gains=0.30 - 0.035 + dip_wave, name="p_drop"
        )
        res_strong_strict = walk_forward_selection(
            cand_big_uq, strong_uq, candidate_pre=pre_real_drop_strong, start_pre=strong_pre, unique_evals=1
        )
        self.assertFalse(res_strong_strict["passed"], res_strong_strict)
        self.assertEqual(res_strong_strict["reason"], "pre_fold_regression")
        self.assertGreaterEqual(res_strong_strict["effective_pre_floor"], -0.05)
        self.assertLessEqual(res_strong_strict["effective_pre_floor"], -0.015)

        # 5) Scalar fallback effective_replace_margin has NO cliff at start=0.15
        m_below = effective_replace_margin(0.149, 6)
        m_above = effective_replace_margin(0.151, 6)
        self.assertLess(abs(m_below - m_above), 0.001)
        stats = paired_block_se_stats(cand_strong_uq, strong_uq)
        self.assertEqual(len(stats["windows"]), 3)
        self.assertTrue(bool(stats["horizons"]))

    def test_follow_up_diminishing_return_uses_paired_se_and_prompt_matches_ladder(self) -> None:
        now = clock.now()

        def _tools(scores: list[float], se_uq: float | None):
            sel = {"walk_forward_score": scores[-1], **({"se_uq_paired": se_uq} if se_uq is not None else {})}
            sub = {"n": 1, "local": {"score": scores[-1]}, "local_selection": sel}
            return SimpleNamespace(
                start={"healthy": True, "local": {"score": 0.05}},
                evaluations=len(scores),
                fresh_evaluations=len(scores),
                submissions=[sub],
                notes=[],
                selection_policy=WALK_FORWARD_SELECTION,
                _unique_eval_scores=[(f"d{i}", s) for i, s in enumerate(scores)],
                last_se_uq_paired=se_uq,
                best_local=lambda: sub,
                final=lambda: sub,
                scored_text=lambda: "第 1 次提交",
            )

        # High-SNR (se_uq=0.003 -> noise band ~0.002): gain +0.004 CONTINUES!
        ask_hi = runner_mod._follow_up(_tools([0.10, 0.104], se_uq=0.003), deadline=now + 1800, minutes=30.0)
        self.assertIsNotNone(ask_hi(1, "progress"))

        # Low-SNR (se_uq=0.04 -> noise band ~0.014): gain +0.008 STOPS early!
        ask_lo = runner_mod._follow_up(_tools([0.10, 0.108], se_uq=0.04), deadline=now + 1800, minutes=30.0)
        self.assertIsNone(ask_lo(1, "progress"))

        # Scalar fallback (se_uq=None -> 0.005): gain +0.003 STOPS, +0.008 CONTINUES
        ask_fb_stop = runner_mod._follow_up(_tools([0.10, 0.103], se_uq=None), deadline=now + 1800, minutes=30.0)
        self.assertIsNone(ask_fb_stop(1, "progress"))
        ask_fb_go = runner_mod._follow_up(_tools([0.10, 0.108], se_uq=None), deadline=now + 1800, minutes=30.0)
        self.assertIsNotNone(ask_fb_go(1, "progress"))

        # Dynamic Ladder prompt sync (no hardcoded drift)
        p_default = runner_mod._episode_prompt(None)
        self.assertIn(f"前 {LADDER_FREE_EVALS} 次不同代码检验", p_default)
        p_custom = runner_mod._episode_prompt(None, free_evals=5)
        self.assertIn("前 5 次不同代码检验", p_custom)
        self.assertNotIn("前 3 次", p_custom)


class StructuredKeepStartTests(unittest.TestCase):
    def test_keep_start_tool_and_runner_structured_state_replace_regex(self) -> None:
        self.assertFalse(hasattr(runner_mod, "_KEEP_START_RE"))
        bench = synthetic_bench(frame=synthetic_frame(days=40))
        events: list[tuple[str, dict]] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start = {"digest": "s0", "healthy": True, "local": {"score": 0.12}}
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=None,
                limits=Limits(),
                deadline=clock.now() + 1800,
                usage=dict,
                event=lambda k, b: events.append((k, b)),
                start=start,
            )
            tool_names = {t.name for t in tools.catalog()}
            self.assertIn("keep_start", tool_names)

            # Without calling keep_start, even verbose Chinese prose does NOT stop _follow_up
            now = clock.now()
            tools.notes.append({"kind": "finding", "text": "tested 3 variants"})
            ask_before = runner_mod._follow_up(tools, deadline=now + 1500, minutes=45.0)
            self.assertIsNotNone(ask_before(1, "经多窗验证，我决定保留起始模板。" * 10))

            # Calling keep_start(reason) sets structured state and stops _follow_up cleanly!
            res = tools.keep_start("3-fold rolling checks showed all 3 candidate changes degraded long horizons.")
            self.assertTrue(res["recorded"])
            self.assertTrue(res["kept_start"])
            self.assertEqual(res["scored_now"], "start")
            self.assertTrue(tools.task_info()["kept_start"])
            self.assertTrue(any(b.get("keep_start") for _k, b in events))

            ask_after = runner_mod._follow_up(tools, deadline=now + 1500, minutes=45.0)
            self.assertIsNone(ask_after(1, "Done."))

            # Lazy keep_start with zero work (0 evals, 0 notes, early elapsed) still nudges to investigate
            tools_lazy = EpisodeTools(
                bench=bench,
                root=root,
                runtime=None,
                limits=Limits(),
                deadline=now + 2500,
                usage=dict,
                event=lambda *_: None,
                start=start,
            )
            tools_lazy.keep_start("quitting immediately")
            ask_lazy = runner_mod._follow_up(tools_lazy, deadline=now + 2500, minutes=45.0)
            self.assertIsNotNone(ask_lazy(1, "done"))


class RuntimeBlackBoxChecksAndObfuscationInvarianceTests(unittest.TestCase):
    def test_runtime_telemetry_warnings_tabular_and_tsfm_dropoff(self) -> None:
        # Unbatched tabular inference: tabular_calls / stage_steps > target_count
        bad_tab = runtime_blackbox_warnings({
            "tabular_calls": 200,
            "stage_steps": 50,
            "target_count": 2,
        })
        self.assertTrue(any("未批量" in w for w in bad_tab), bad_tab)
        ok_tab = runtime_blackbox_warnings({
            "tabular_calls": 100,
            "stage_steps": 50,
            "target_count": 2,
        })
        self.assertEqual(ok_tab, [])

        # Runtime TSFM drop-off on uncached warmup
        bad_tsfm = runtime_blackbox_warnings({
            "tsfm_dropoff": True,
            "tsfm_first_step_calls": 1,
            "tsfm_subsequent_calls": 0,
            "tsfm_first_step_uncached": True,
        })
        self.assertTrue(any("TSFM" in w for w in bad_tsfm), bad_tsfm)
        ok_tsfm = runtime_blackbox_warnings({
            "tsfm_dropoff": False,
            "tsfm_first_step_calls": 1,
            "tsfm_subsequent_calls": 49,
            "tsfm_first_step_uncached": True,
        })
        self.assertEqual(ok_tsfm, [])

        # Report_of computes tsfm_dropoff accurately
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        stage = bench.stage(LOCAL_STAGE)
        ev = Evaluation(Genome("g"), stage, stage.baseline, np.zeros(len(stage.cells), dtype=int))
        run_drop = Run(
            np.zeros((1, 2, stage.size)),
            "ok",
            [],
            0.1,
            1.0,
            "",
            stage_steps=10,
            tsfm_first_step_calls=1,
            tsfm_subsequent_calls=0,
            tsfm_first_step_uncached=True,
        )
        rep = report_of(bench, ev, run_drop)
        self.assertTrue(rep["tsfm_dropoff"])

    def test_quadratic_length_probe_and_future_sensitivity_and_obfuscation_invariance_real_sandbox(self) -> None:
        rt = _try_runtime()
        if rt is None:
            self.skipTest("sandbox runtime unavailable")

        frame = synthetic_frame(days=30, seed=29)
        task = synthetic_task(id="syn_rt_checks@1", known_future_roles=("action",))
        bench = synthetic_bench(task=task, frame=frame)
        stream, _ = stage_stream(bench, LOCAL_STAGE)
        spec = predictor_spec(bench)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Real O(T) per-step (O(T^2) total) predictor -> probe_quadratic_scaling ratio >= 4.0!
            p_quad = root / "quad"
            p_quad.mkdir()
            (p_quad / "predictor.py").write_text(
                "import time\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        pass\n"
                "    def forecast(self, history, future=None):\n"
                "        time.sleep(0.00012 * len(history))\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        return {'y': [y0 for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            q_res = probe_quadratic_scaling(p_quad, stream, spec, rt, step=bench.frame.step)
            self.assertEqual(q_res["status"], "ok", q_res)
            self.assertTrue(q_res["is_quadratic"], q_res)
            self.assertGreaterEqual(q_res["ratio"], 4.0)

            # 2) Constant-time O(1) predictor (even with 20ms constant sleep) -> ratio ~1.0, is_quadratic=False!
            p_const = root / "const"
            p_const.mkdir()
            (p_const / "predictor.py").write_text(
                "import time\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        pass\n"
                "    def forecast(self, history, future=None):\n"
                "        time.sleep(0.020)\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        return {'y': [y0 for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            c_res = probe_quadratic_scaling(p_const, stream, spec, rt, step=bench.frame.step)
            self.assertEqual(c_res["status"], "ok", c_res)
            self.assertFalse(c_res["is_quadratic"], c_res)
            self.assertLess(c_res["ratio"], 4.0)

            # 3) Joint all-future-column perturbation + identifier obfuscation invariance!
            p_ign_a = root / "ign_a"
            p_ign_b = root / "ign_b"
            p_ign_a.mkdir()
            p_ign_b.mkdir()
            (p_ign_a / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        pass\n"
                "    def forecast(self, history, future=None):\n"
                "        last_val = float(history['y'].iloc[-1])\n"
                "        return {'y': [last_val for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            # Identical behavior, completely obfuscated internal names
            (p_ign_b / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, _z9):\n"
                "        self._k7 = _z9\n"
                "    def fit(self, _h2, future=None):\n"
                "        pass\n"
                "    def _q4(self, _m1):\n"
                "        return float(_m1['y'].iloc[-1])\n"
                "    def forecast(self, _h2, future=None):\n"
                "        _v = self._q4(_h2)\n"
                "        return {'y': [_v for _ in self._k7['horizons']]}\n",
                encoding="utf-8",
            )
            rep_a, _ = judge_program(bench, p_ign_a, LOCAL_STAGE, rt, limits=Limits(total_seconds=60.0))
            rep_b, _ = judge_program(bench, p_ign_b, LOCAL_STAGE, rt, limits=Limits(total_seconds=60.0))
            self.assertTrue(rep_a["future_sensitivity"]["future_ignored"])
            self.assertTrue(rep_b["future_sensitivity"]["future_ignored"])
            self.assertEqual(rep_a["future_sensitivity"], rep_b["future_sensitivity"])
            w_a = builtin_submission_audit(rep_a, {}, program=p_ign_a)
            w_b = builtin_submission_audit(rep_b, {}, program=p_ign_b)
            self.assertEqual(w_a, w_b)
            self.assertTrue(any("known_future_columns" in w for w in w_a), w_a)
            # Static AST shim returns empty regardless of identifier names
            self.assertEqual(template_structure_warnings(p_ign_a, target_count=2), [])
            self.assertEqual(template_structure_warnings(p_ign_b, target_count=2), [])

    def test_advisory_joint_future_failure_never_poisons_user_probe_runs(self) -> None:
        rt = _try_runtime()
        if rt is None:
            self.skipTest("sandbox runtime unavailable")

        frame = synthetic_frame(days=30, seed=31)
        task = synthetic_task(
            id="syn_iso_probe@1",
            known_future_roles=("action",),
            probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
        )
        bench = synthetic_bench(task=task, frame=frame)
        scenarios = plan_local_probe_scenarios(bench, LOCAL_STAGE, sample_size=3)
        self.assertEqual(len(scenarios), 1)

        orig_exec = judge_mod._execute_scenarios_on_session
        calls: list[dict[str, object]] = []

        def _wrapped_exec(session, base_stream, scens, **kwargs):
            calls.append({
                "count": len(scens),
                "release_snapshot_on_last": kwargs.get("release_snapshot_on_last"),
                "need_initial_reset": kwargs.get("need_initial_reset"),
            })
            if len(calls) == 1:
                return orig_exec(session, base_stream, scens, **kwargs)
            # Simulate advisory joint_future_scen timing out + triggering watchdog AFTER user_scenarios succeeded
            session.stopped.append("timeout")
            empty = [
                np.full(
                    (len(kwargs["targets"]), len(kwargs["horizons"]), int(sc.ask.size)),
                    np.nan,
                    dtype=np.float64,
                )
                for sc in scens
            ]
            return empty, "timeout", ["advisory timeout"]

        with tempfile.TemporaryDirectory() as tmp:
            sub_dir = Path(tmp) / "sub"
            sub_dir.mkdir()
            (sub_dir / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        pass\n"
                "    def forecast(self, history, future=None):\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        out = []\n"
                "        for h in self.spec['horizons']:\n"
                "            fx = float(future['x'].iloc[h - 1]) if future is not None else 0.0\n"
                "            out.append(y0 + 0.2 * fx)\n"
                "        return {'y': out}\n",
                encoding="utf-8",
            )
            with patch.object(judge_mod, "_execute_scenarios_on_session", side_effect=_wrapped_exec):
                rep, _ev, probe_runs = judge_program(
                    bench,
                    sub_dir,
                    LOCAL_STAGE,
                    rt,
                    limits=Limits(total_seconds=60.0),
                    probe_scenarios=scenarios,
                )
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[0]["release_snapshot_on_last"], False)
        self.assertIs(calls[1]["release_snapshot_on_last"], True)
        self.assertIs(calls[1]["need_initial_reset"], True)
        self.assertEqual(rep["status"], "ok")
        self.assertNotIn("future_sensitivity", rep)
        self.assertEqual(len(probe_runs), 1)
        self.assertEqual(probe_runs[0].status, "ok")
        self.assertTrue(np.all(np.isfinite(probe_runs[0].predicted)))

    def test_tsfm_dropoff_detects_non_zero_first_position_and_ignores_final_step(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        stage = bench.stage(LOCAL_STAGE)
        ev = Evaluation(
            Genome("submission@1", {"label": "tsfm_pos"}),
            stage,
            stage.baseline.copy(),
            np.zeros(len(stage.cells), dtype=np.int64),
        )
        # Drive _await_predictor_reply directly: step 0 skips TSFM, step 2 makes 1 uncached call, steps 3..5 none.
        replies = [
            {"op": "tool_call", "call_id": "c1", "method": "forecast_tsfm", "payload": {"source": "raw_history"}},
            {"op": "forecast", "values": {"y": [1.0, 1.0]}},
        ]

        class _FakeProg:
            def __init__(self) -> None:
                self._idx = 0

            def reply(self, _timeout, _cancel):
                msg = replies[self._idx]
                self._idx += 1
                return msg

            def send(self, _msg) -> bool:
                return True

        fake_session = SimpleNamespace(
            stop_if_cancelled=lambda: None,
            deadline=judge_mod.time.monotonic() + 60.0,
            program=_FakeProg(),
            cancel=None,
            models_active=True,
            ipc_dir=Path("/tmp"),
            session_id="s1",
            warmup_call_limit=60.0,
            tool_call_limit=60.0,
            max_tool_extension=60.0,
            tool_extension_used=0.0,
            limit=[judge_mod.time.monotonic() + 65.0],
            broker=None,
            model_context=None,
            stream=None,
            step="1h",
            spec={},
            model_tool_seconds=0.0,
            model_cache_hits=0,
            model_cache_misses=0,
            collect_stage_telemetry=True,
            tabular_calls=0,
            tsfm_first_step_calls=0,
            tsfm_subsequent_calls=0,
            tsfm_first_step_uncached=False,
            tsfm_first_step_pos=None,
            status="ok",
        )
        with patch.object(
            judge_mod,
            "_execute_judge_tool_call",
            return_value={"ok": True, "cache_hit": False, "result": {"y": [1.0, 1.0]}},
        ):
            rep_msg = judge_mod._await_predictor_reply(fake_session, 10.0, position=2)  # type: ignore[arg-type]
        self.assertIsNotNone(rep_msg)
        self.assertEqual(fake_session.tsfm_first_step_pos, 2)
        self.assertEqual(fake_session.tsfm_first_step_calls, 1)
        self.assertEqual(fake_session.tsfm_subsequent_calls, 0)
        self.assertTrue(fake_session.tsfm_first_step_uncached)

        # Subsequent steps (last_stage_step_pos=5 > 2) with 0 TSFM calls -> tsfm_dropoff=True!
        run_drop = Run(
            predicted=np.zeros((1, 2, stage.size)),
            status="ok",
            errors=[],
            fit_seconds=0.2,
            seconds=1.0,
            stderr="",
            stage_steps=6,
            tsfm_first_step_calls=fake_session.tsfm_first_step_calls,
            tsfm_subsequent_calls=fake_session.tsfm_subsequent_calls,
            tsfm_first_step_uncached=fake_session.tsfm_first_step_uncached,
            tsfm_first_step_pos=fake_session.tsfm_first_step_pos,
            last_stage_step_pos=5,
        )
        rep_drop = report_of(bench, ev, run_drop)
        self.assertTrue(rep_drop["tsfm_dropoff"])
        self.assertTrue(any("TSFM" in w for w in runtime_blackbox_warnings(rep_drop)))

        # If the first call occurred on the VERY LAST step (last_stage_step_pos == 2), NOT a drop-off!
        run_last = replace(run_drop, last_stage_step_pos=2)
        self.assertFalse(report_of(bench, ev, run_last)["tsfm_dropoff"])


class PromptDeMicromanagementTests(unittest.TestCase):
    def test_prompts_document_keep_start_and_contain_no_legacy_leaks(self) -> None:
        root = Path(__file__).resolve().parents[2]
        inst = (root / "src/ecogym/harness/seed/instructions.md").read_text(encoding="utf-8")
        skill = (root / "src/ecogym/harness/seed/skills/forecast-experiments/SKILL.md").read_text(encoding="utf-8")
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        brief = task_brief(
            bench,
            {"scored_days": 5.0},
            minutes=10.0,
            tokens=100_000,
            deadline=clock.now() + 600,
            limits=Limits(),
            start_local=0.10,
        )
        for text in (inst, skill, brief):
            self.assertIn("keep_start", text)
            for forbidden in ("PROFILE_SHRINK", "_pick_exog", "EXOG_HINTS", "vpd", "dewpoint", "vapor_pressure"):
                self.assertNotIn(forbidden, text.lower())
                self.assertNotIn(forbidden, text)
        # V31 Pillar 4: seed instructions restored with clean-slate & causal-probe guidance (<= 40 lines, <= 2600c)
        self.assertLessEqual(len(inst.splitlines()), 40)
        self.assertLessEqual(len(inst), 2600)
        self.assertLessEqual(len(skill.splitlines()), 30)


if __name__ == "__main__":
    unittest.main()
