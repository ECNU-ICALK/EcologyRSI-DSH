"""V29 regression tests for inner-loop tools, gateway AIMD 429 & pacing, runner starvation, and agent telemetry.

Covers every V29 inner-gateway-tools root-cause fix:
1. Empty-local ``submit()`` non-deadlock when ``stage_origins == 0`` (vs strict fail-closed on non-empty stages).
2. Independent gate failure accumulation in ``apply_probe_non_regression_guard`` / ``walk_forward_selection``
   (replaying ``gh1_mode_b #444`` where ``pre_fold_regression`` previously masked probe failures).
3. Strong-template per-horizon ``pre`` floor ``-max(0.03, 1.5 * task_cap)`` (replaying ``gh1_mode_b #523``
   ``pre_horizons[6] = -0.0905`` while preserving naive/weak-start relaxations) + ``LOCAL_PROBE_SAMPLE_SIZE == 24``.
4. ``_UpstreamLimiter`` smooth AIMD HTTP ``429`` multiplicative decrease (down to floor ``1``), ``Retry-After``
   and jittered backoff honoring, and gradual additive recovery on sustained 200 streaks.
5. Early pacing hint gating on genuine budget pressure (silent at 20%/40% elapsed, fires once at 60% elapsed
   with ``remaining < 0.45 * budget`` and ``llm_wait / elapsed > 0.85``).
6. ``uncompensated_excess_slow_wait_seconds`` telemetry + slow-throttle starvation vs healthy ``>= 20 tok/s`` streams.
7. ``tool_loop_aborted: bool`` separation from wall-clock timeout & provider starvation immunity.
"""

from __future__ import annotations

import http.client
import http.server
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock
from urllib.parse import urlparse

import numpy as np

from ecogym.episodes import agent as agent_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.agent import SESSION_TELEMETRY_KEYS, Session, run_agent, session_telemetry_dict
from ecogym.episodes.gateway import (
    EARLY_PACING_LLM_WAIT_SHARE,
    EARLY_PACING_MAX_REMAINING_SHARE,
    UPSTREAM_RATE_LIMIT_MIN_INFLIGHT,
    Gateway,
    _limiter_for,
    _UpstreamLimiter,
)
from ecogym.episodes.judge import Limits
from ecogym.episodes.outcome import PROVIDER_STARVED_FALLBACK_MIN_TPS
from ecogym.episodes.runner import (
    SLOW_STARVE_UNCOMP_EXCESS_SHARE,
    EpisodeConfig,
    _gateway_telemetry,
    _is_slow_stream_provider_starved,
    _make_budget_hint_callback,
    _provider_starved,
    run_episode,
)
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import (
    LOCAL_PROBE_SAMPLE_SIZE,
    PRE_HORIZON_CATASTROPHIC_CAP,
    STRONG_TEMPLATE_HORIZON_CAP,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    apply_probe_non_regression_guard,
    builtin_submission_audit,
    walk_forward_selection,
)
from ecogym.evaluation.harness import Evaluation, StageData
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell
from tests.ecogym.helpers import synthetic_bench, synthetic_frame


def _make_block_eval(
    block_errors: list[float],
    *,
    stage_name: str = "calibration_uq",
    origins_per_block: int = 8,
    horizons: tuple[int, ...] = (1,),
    horizon_errors: dict[int, list[float]] | None = None,
) -> Evaluation:
    """Build a synthetic Evaluation whose per-horizon RMSE skill equals ``1.0 - err``."""

    n_blocks = len(block_errors)
    n_orig = n_blocks * origins_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), origins_per_block)
    times = np.arange(n_orig, dtype=np.int64)
    cells = tuple(Cell("air_temperature", h) for h in horizons)
    n_cells = len(cells)
    baseline = np.zeros((n_cells, n_orig), dtype=np.float64)
    observed = np.ones((n_cells, n_orig), dtype=np.float64)
    rows: list[np.ndarray] = []
    for h in horizons:
        errs = horizon_errors[h] if (horizon_errors is not None and h in horizon_errors) else block_errors
        err_arr = np.repeat(np.asarray(errs, dtype=np.float64), origins_per_block)
        rows.append(observed[0] - err_arr)
    predicted = np.vstack(rows)
    origins = SimpleNamespace(size=n_orig, time=times, _frame=SimpleNamespace(step="1h"))
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=observed,
        baseline=baseline,
        blocks=blocks,
        scales=np.ones(n_cells, dtype=np.float64),
        weights=np.ones(n_cells, dtype=np.float64),
    )
    return Evaluation(Genome("v29-synth"), stage, predicted, np.zeros(n_cells, dtype=np.int64))


def _make_empty_eval(stage_name: str = "calibration_uq") -> Evaluation:
    cells = (Cell("air_temperature", 1),)
    origins = SimpleNamespace(size=0, time=np.empty(0, dtype=np.int64), _frame=SimpleNamespace(step="1h"))
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=np.empty((1, 0), dtype=np.float64),
        baseline=np.empty((1, 0), dtype=np.float64),
        blocks=np.empty(0, dtype=np.int64),
        scales=np.ones(1, dtype=np.float64),
        weights=np.ones(1, dtype=np.float64),
    )
    return Evaluation(
        Genome("v29-empty"),
        stage,
        np.empty((1, 0), dtype=np.float64),
        np.zeros(1, dtype=np.int64),
    )


def _post_gateway(
    port: int, path: str, token: str, body: bytes = b"{}", timeout: float = 5.0
) -> tuple[int, dict, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. [P0-1 Lake seam] Empty-local submit() non-deadlock vs non-empty fail-closed
# ---------------------------------------------------------------------------


class TestV29EmptyLocalStageSubmit(unittest.TestCase):
    def _make_tools(
        self,
        tmp: Path,
        *,
        bench: Any | None = None,
        runtime: Runtime | None = None,
        start: dict[str, Any] | None = None,
    ) -> tuple[EpisodeTools, list[tuple[str, dict[str, Any]]]]:
        bench = bench or synthetic_bench(frame=synthetic_frame(days=40))
        root = tmp / "ep"
        sub_dir = root / "work" / "submission"
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "predictor.py").write_text(
            "class Predictor:\n"
            "    def __init__(self, spec): self.spec = spec\n"
            "    def fit(self, history): pass\n"
            "    def forecast(self, history):\n"
            "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
            encoding="utf-8",
        )
        events: list[tuple[str, dict[str, Any]]] = []
        tools = EpisodeTools(
            bench=bench,
            root=root,
            runtime=runtime,
            limits=Limits(fit_seconds=10.0, forecast_seconds=5.0, total_seconds=30.0),
            deadline=clock.now() + 600.0,
            usage=lambda: {"tokens": 0},
            event=lambda kind, body: events.append((kind, body)),
            start=start,
            programs=tmp / "programs",
            selection_policy=WALK_FORWARD_SELECTION,
            reuse_local=True,
        )
        return tools, events

    def test_empty_local_stage_submit_accepts_clean_code_and_emits_audit_note(self) -> None:
        """When local_check legitimately has stage_origins == 0 (NEON_CRAM/LIRO), submit() must not deadlock."""

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            empty_eval = _make_empty_eval()
            empty_report = {
                "stage": "calibration_uq",
                "status": "ok",
                "origins": 0,
                "score": -1.0,
                "interval": [-1.0, -1.0],
                "coverage": 0.0,
                "cells": [{"cell": "y@1", "skill": -1.0, "rmse": 0.0, "baseline_rmse": 0.0, "n": 0}],
                "fit_seconds": 0.05,
                "seconds": 0.12,
                "errors": [],
                "stderr": "",
            }
            start_rec = {
                "n": None,
                "digest": "start_dig",
                "program": str(tmp_path / "start_prog"),
                "start": True,
                "local": {"status": "ok", "score": -1.0, "coverage": 0.0},
                "report": dict(empty_report),
                "evaluation": empty_eval,
                "healthy": False,
            }
            tools, _ = self._make_tools(tmp_path, start=start_rec)

            with (
                mock.patch.object(tools_mod, "judge_program", return_value=(dict(empty_report), empty_eval)),
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=None),
            ):
                res = tools.submit("clean NEON CRAM model")

            self.assertTrue(res["accepted"], res)
            self.assertTrue(res["replaces_start"], res)
            self.assertEqual(res["submission_status"], "accepted_replaces_start")
            sel = res["local_selection"]
            self.assertTrue(sel["passed"], sel)
            self.assertEqual(sel["reason"], "local_stage_empty")
            self.assertTrue(sel["local_stage_empty"])
            self.assertEqual(sel["stage_origins"], 0)
            self.assertIsNotNone(tools.final())
            self.assertEqual(tools.final()["n"], res["n"])
            warnings = res.get("audit_warnings") or []
            self.assertTrue(any("local_stage_empty" in w for w in warnings), warnings)

            # Updating predictor.py and submitting again cleanly advances final() to submission #2
            (tools.root / "work" / "submission" / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history): self.v = 1.0\n"
                "    def forecast(self, history):\n"
                "        return {t: [self.v for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            with (
                mock.patch.object(tools_mod, "judge_program", return_value=(dict(empty_report), empty_eval)),
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=None),
            ):
                res2 = tools.submit("improved NEON CRAM model")
            self.assertTrue(res2["accepted"] and res2["replaces_start"], res2)
            self.assertEqual(tools.final()["n"], res2["n"])

    def test_empty_local_stage_still_rejects_syntax_or_runtime_errors_and_non_empty_stays_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            empty_eval = _make_empty_eval()
            tools, _ = self._make_tools(tmp_path)

            # 1) Syntax error in submission -> MUST fail closed even when stage_origins == 0
            (tools.root / "work" / "submission" / "predictor.py").write_text("def broken(:\n", encoding="utf-8")
            empty_ok_report = {
                "stage": "calibration_uq", "status": "ok", "origins": 0, "score": -1.0,
                "interval": [-1.0, -1.0], "coverage": 0.0, "cells": [], "fit_seconds": 0.0,
                "seconds": 0.05, "errors": [], "stderr": "",
            }
            with (
                mock.patch.object(tools_mod, "judge_program", return_value=(dict(empty_ok_report), empty_eval)),
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=None),
            ):
                res_syn = tools.submit("syntax broken")
            self.assertFalse(res_syn["accepted"], res_syn)
            self.assertFalse(res_syn["replaces_start"], res_syn)
            self.assertEqual(res_syn["local_selection"]["reason"], "invalid_submission")
            self.assertIn("syntax error", res_syn["local_selection"].get("empty_local_sanity_error", ""))

            # 2) Fit/runtime error on empty local stage -> MUST fail closed
            (tools.root / "work" / "submission" / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): pass\n"
                "    def fit(self, history): raise RuntimeError('boom')\n"
                "    def forecast(self, history): return {}\n",
                encoding="utf-8",
            )
            empty_err_report = {**empty_ok_report, "status": "fit_failed", "errors": ["RuntimeError: boom"]}
            with (
                mock.patch.object(tools_mod, "judge_program", return_value=(dict(empty_err_report), empty_eval)),
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=None),
            ):
                res_err = tools.submit("fit failed")
            self.assertFalse(res_err["accepted"], res_err)
            self.assertEqual(res_err["local_selection"]["reason"], "invalid_submission")

            # 3) Non-empty local stage (stage_origins > 0) with partial coverage -> STRICTLY fail-closed!
            non_empty_eval = _make_block_eval([0.8] * 6)
            partial_report = {
                "stage": "calibration_uq", "status": "ok", "origins": 48, "score": 0.2,
                "interval": [0.1, 0.3], "coverage": 0.75, "cells": [], "fit_seconds": 0.1,
                "seconds": 0.2, "errors": [], "stderr": "",
            }
            with mock.patch.object(tools_mod, "judge_program", return_value=(dict(partial_report), non_empty_eval)):
                res_partial = tools.submit("partial coverage non-empty")
            self.assertFalse(res_partial["accepted"], res_partial)
            self.assertFalse(res_partial["replaces_start"], res_partial)
            self.assertEqual(res_partial["local_selection"]["reason"], "invalid_submission")
            self.assertNotIn("local_stage_empty", res_partial["local_selection"])

        # 4) Empty-local stage with non-finite visible-tail sanity run -> fail-closed; finite -> accepted!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rt = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=tmp_path / "node",
                dsh=tmp_path / "dsh",
            )
            tools_rt, _ = self._make_tools(tmp_path, runtime=rt)
            empty_eval = _make_empty_eval()
            empty_ok_report = {
                "stage": "calibration_uq", "status": "ok", "origins": 0, "score": -1.0,
                "interval": [-1.0, -1.0], "coverage": 0.0, "cells": [], "fit_seconds": 0.05,
                "seconds": 0.1, "errors": [], "stderr": "",
            }
            nan_run = SimpleNamespace(status="ok", errors=[], predicted=np.array([[[np.nan, 1.0]]]))
            fin_run = SimpleNamespace(status="ok", errors=[], predicted=np.array([[[0.5, 1.0]]]))
            prog = tools_rt.root / "work" / "submission"
            with mock.patch.object(tools_mod, "run_predictor", return_value=nan_run):
                ok_nan, err_nan = tools_rt._verify_empty_local_finite_sanity(prog, empty_ok_report, empty_eval)
            self.assertFalse(ok_nan)
            self.assertIn("non-finite", err_nan or "")
            with mock.patch.object(tools_mod, "run_predictor", return_value=fin_run):
                ok_fin, err_fin = tools_rt._verify_empty_local_finite_sanity(prog, empty_ok_report, empty_eval)
            self.assertTrue(ok_fin, err_fin)
            self.assertIsNone(err_fin)

        # Direct audit note check
        audit_warns = builtin_submission_audit(
            {"status": "ok", "cells": {}},
            {"local_stage_empty": True, "stage_origins": 0, "passed": True},
        )
        self.assertTrue(any("local_stage_empty" in w for w in audit_warns), audit_warns)


# ---------------------------------------------------------------------------
# 2. [P1-4 GH + #149] Independent Gate Failure Accumulation & Probe Sample Size
# ---------------------------------------------------------------------------


class TestV29IndependentGateAccumulationAndProbeSampleSize(unittest.TestCase):
    def test_local_probe_sample_size_bumped_to_24(self) -> None:
        self.assertEqual(LOCAL_PROBE_SAMPLE_SIZE, 24)

    def test_gh1_mode_b_444_simultaneous_pre_fold_and_probe_failures_reported_together(self) -> None:
        """gh1_mode_b #444 replay: pre_fold_regression must NOT hide probe/invariance/active_control failures!"""

        start_p = {
            "status": "passed",
            "evaluated": 5,
            "passed": 5,
            "failed": 0,
            "pass_rate": 1.0,
            "all_passed": True,
            "active_control_passed": 4,
            "active_control_total": 4,
            "active_control_pass_rate": 1.0,
            "invariance_passed": 1,
            "invariance_total": 1,
            "invariance_pass_rate": 1.0,
            "passed_invariance_probes": ["co2_to_temp_neutral"],
            "failed_invariance_probes": [],
            "failed_probes": [],
        }
        cand_p_444 = {
            "status": "failed",
            "evaluated": 5,
            "passed": 4,
            "failed": 1,
            "pass_rate": 0.80,
            "all_passed": False,
            "active_control_passed": 3,
            "active_control_total": 4,
            "active_control_pass_rate": 0.75,
            "invariance_passed": 1,
            "invariance_total": 1,
            "invariance_pass_rate": 1.0,
            "passed_invariance_probes": ["co2_to_temp_neutral"],
            "failed_invariance_probes": [],
            "failed_probes": [{"name": "heating_to_vpd", "expected_sign": 1}],
        }
        # 1) Direct guard call with pre_fold_regression already failed (passed=False)
        sel_pre_fail = {
            "policy": WALK_FORWARD_SELECTION,
            "passed": False,
            "reason": "pre_fold_regression",
            "pre_delta": -0.0207,
        }
        updated, warn = apply_probe_non_regression_guard(
            sel_pre_fail,
            cand_p_444,
            start_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(updated["passed"])
        self.assertEqual(updated["reason"], "pre_fold_regression")
        self.assertIn("pre_fold_regression", updated["failed_gates"])
        self.assertIn("probe_regression_above_cap", updated["failed_gates"])
        self.assertIn("probe_active_control_regression", updated["failed_gates"])
        self.assertEqual(
            updated["probe_failed_gates"],
            ["probe_regression_above_cap", "probe_active_control_regression"],
        )
        self.assertFalse(updated["probe_passed"])
        self.assertIsNotNone(warn)
        self.assertIn("active_control", warn or "")

        # 2) Full walk_forward_selection call with BOTH pre_fold_regression AND invariance + active_control failures!
        s_uq = _make_block_eval([0.82] * 8, stage_name="calibration_uq")
        c_uq = _make_block_eval([0.80] * 8, stage_name="calibration_uq")
        s_pre = _make_block_eval([0.90] * 8, stage_name="calibration_pre")
        c_pre = _make_block_eval([0.925] * 8, stage_name="calibration_pre")  # pre_delta = -0.025 < -0.005
        cand_p_all3 = {
            "status": "failed",
            "evaluated": 5,
            "passed": 3,
            "failed": 2,
            "pass_rate": 0.60,
            "all_passed": False,
            "active_control_passed": 3,
            "active_control_total": 4,
            "active_control_pass_rate": 0.75,
            "invariance_passed": 0,
            "invariance_total": 1,
            "invariance_pass_rate": 0.0,
            "passed_invariance_probes": [],
            "failed_invariance_probes": ["co2_to_temp_neutral"],
            "failed_probes": [
                {"name": "heating_to_vpd", "expected_sign": 1},
                {"name": "co2_to_temp_neutral", "expected_sign": 0},
            ],
        }
        wf = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre,
            start_pre=s_pre,
            candidate_probes=cand_p_all3,
            start_probes=start_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(wf["passed"], wf)
        self.assertEqual(wf["reason"], "pre_fold_regression")
        for expected_gate in (
            "pre_fold_regression",
            "probe_regression_above_cap",
            "probe_invariance_regression",
            "probe_active_control_regression",
        ):
            self.assertIn(expected_gate, wf["failed_gates"], wf)
        self.assertEqual(wf["regressed_invariance_probes"], ["co2_to_temp_neutral"])
        self.assertIn("probe_warning", wf)


# ---------------------------------------------------------------------------
# 3. [P1-4 GH] Strong-Template Per-Horizon Pre-Fold Floor
# ---------------------------------------------------------------------------


class TestV29StrongTemplatePreHorizonFloor(unittest.TestCase):
    def test_gh1_mode_b_523_strong_template_blocks_single_horizon_pre_collapse_and_preserves_naive(self) -> None:
        """V30 deleted redundant STRONG_TEMPLATE_PRE_HORIZON_MULT; catastrophic pre_h < -0.10 still hard-blocks."""

        horizons = (1, 6, 24)
        # Strong template start: uq start = 0.1921 (err = 0.8079), pre start = 0.0945 (err = 0.9055)
        s_uq = _make_block_eval([0.8079] * 8, stage_name="calibration_uq", horizons=horizons)
        s_pre = _make_block_eval([0.9055] * 8, stage_name="calibration_pre", horizons=horizons)
        c_uq = _make_block_eval(
            [0.8079] * 8,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={
                1: [0.8079 - 0.0866] * 8,
                6: [0.8079 - 0.0323] * 8,
                24: [0.8079 - 0.0400] * 8,
            },
        )
        # Catastrophic single-horizon pre collapse (-0.12 < -PRE_HORIZON_CATASTROPHIC_CAP=-0.10) is blocked!
        c_pre_cat = _make_block_eval(
            [0.9055] * 8,
            stage_name="calibration_pre",
            horizons=horizons,
            horizon_errors={
                1: [0.9055 - 0.010] * 8,
                6: [0.9055 + 0.120] * 8,
                24: [0.9055 - 0.120] * 8,
            },
        )
        probes_100 = {"status": "passed", "evaluated": 5, "passed": 5, "pass_rate": 1.0, "all_passed": True}

        self.assertAlmostEqual(PRE_HORIZON_CATASTROPHIC_CAP, 0.10, places=4)
        self.assertAlmostEqual(STRONG_TEMPLATE_HORIZON_CAP, 0.03, places=4)

        blocked = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre_cat,
            start_pre=s_pre,
            candidate_probes=probes_100,
            start_probes=probes_100,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(blocked["passed"], blocked)
        self.assertEqual(blocked["reason"], "horizon_loss_above_cap")
        self.assertEqual(blocked["tripped_horizon"], 6)
        self.assertLess(blocked["tripped_horizon_delta"], -0.03)

        # Mild pre_h[6] = -0.030 (within -0.045 floor) on the exact same strong template PASSES cleanly!
        c_pre_mild = _make_block_eval(
            [0.9055] * 8,
            stage_name="calibration_pre",
            horizons=horizons,
            horizon_errors={
                1: [0.9055 - 0.005] * 8,
                6: [0.9055 + 0.030] * 8,
                24: [0.9055 - 0.050] * 8,
            },
        )
        ok_strong = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre_mild,
            start_pre=s_pre,
            candidate_probes=probes_100,
            start_probes=probes_100,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(ok_strong["passed"], ok_strong)

        # Naive start (start = 0.0): preserves naive-start relaxation even when pre_h[6] = -0.075 (>-0.10 catastrophic)!
        s_uq_naive = _make_block_eval([1.0] * 8, stage_name="calibration_uq", horizons=horizons)
        s_pre_naive = _make_block_eval([1.0] * 8, stage_name="calibration_pre", horizons=horizons)
        c_uq_naive = _make_block_eval(
            [1.0] * 8,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: [0.85] * 8, 6: [0.85] * 8, 24: [0.85] * 8},
        )
        c_pre_naive = _make_block_eval(
            [1.0] * 8,
            stage_name="calibration_pre",
            horizons=horizons,
            horizon_errors={1: [0.92] * 8, 6: [1.075] * 8, 24: [0.90] * 8},
        )
        ok_naive = walk_forward_selection(c_uq_naive, s_uq_naive, candidate_pre=c_pre_naive, start_pre=s_pre_naive)
        self.assertTrue(ok_naive["passed"], ok_naive)
        self.assertFalse(ok_naive["strong_template_guard"])


# ---------------------------------------------------------------------------
# 4. [P1-2 Lake & GH] _UpstreamLimiter AIMD 429 Throttling & Additive Recovery
# ---------------------------------------------------------------------------


class TestV29UpstreamLimiterAimd429(unittest.TestCase):
    def test_aimd_429_multiplicative_decrease_to_floor_1_and_additive_recovery(self) -> None:
        self.assertEqual(UPSTREAM_RATE_LIMIT_MIN_INFLIGHT, 1)
        now = [100.0]
        lim = _UpstreamLimiter(
            max_inflight=16,
            min_inflight=4,
            window=20,
            backoff_rate=0.15,
            backoff_cooldown=10.0,
            recover_cooldown=15.0,
            rate_limit_cooldown=2.0,
            clock_fn=lambda: now[0],
        )
        self.assertEqual(lim.limit, 16)

        # Wave-1 cold start (n < 8!): very first HTTP 429 immediately halves 16 -> 8
        self.assertTrue(lim.acquire(lambda: False))
        lim.release(ok=False, now=100.0, status_code=429, retry_after=1.5)
        self.assertEqual(lim.limit, 8)
        self.assertAlmostEqual(lim.next_dispatch_at, 101.5, places=3)
        self.assertEqual(lim.consecutive_429, 1)

        # Another 429 within rate_limit_cooldown (0.5s later) does NOT double-halve in the same burst
        lim.inflight = 1
        lim.release(ok=False, now=100.5, status_code=429, retry_after=1.5)
        self.assertEqual(lim.limit, 8)
        self.assertEqual(lim.consecutive_429, 2)

        # Sustained 429s past cooldown smoothly halve 8 -> 4 -> 2 -> 1 and NEVER drop below floor 1
        for t_val, expected_limit in ((103.0, 4), (106.0, 2), (109.0, 1), (112.0, 1), (115.0, 1)):
            lim.inflight = 1
            lim.release(ok=False, now=t_val, status_code=429)
            self.assertEqual(lim.limit, expected_limit)
            self.assertGreater(lim.next_dispatch_at, t_val)  # fallback backoff pacing applied when retry_after omitted

        # V30 TCP slow-start recovery below min_inflight (4): 2 consecutive 200s per +1 step after 10s cooldown
        t_rec = 130.0  # 130 - 109 = 21 >= min(15, 10)
        lim.inflight = 1
        lim.release(ok=True, now=t_rec)
        self.assertEqual(lim.limit, 1)  # 1 ok not yet 2
        self.assertEqual(lim.consecutive_429, 0)
        lim.inflight = 1
        lim.release(ok=True, now=t_rec + 1.0)
        self.assertEqual(lim.limit, 2)  # +1 slow-start step on 2nd consecutive 200!

        # Next +1 below min_inflight requires slow-start cooldown (10s) + 2 consecutive 200s
        t_rec2 = t_rec + 1.0 + 11.0
        for i in range(2):
            lim.inflight = 1
            lim.release(ok=True, now=t_rec2 + i)
        self.assertEqual(lim.limit, 3)

        # Once limit reaches min_inflight (4), normal AIMD requires 6 consecutive 200s + 15s recover_cooldown!
        t_rec3 = t_rec2 + 1.0 + 11.0
        for i in range(2):
            lim.inflight = 1
            lim.release(ok=True, now=t_rec3 + i)
        self.assertEqual(lim.limit, 4)
        t_rec4 = t_rec3 + 1.0 + 16.0
        for i in range(5):
            lim.inflight = 1
            lim.release(ok=True, now=t_rec4 + i)
        self.assertEqual(lim.limit, 4)
        lim.inflight = 1
        lim.release(ok=True, now=t_rec4 + 5.0)
        self.assertEqual(lim.limit, 5)

    def test_real_loopback_429_without_retry_after_shrinks_limit_and_sets_jittered_backoff(self) -> None:
        class NoHeader429(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                body = b'{"error":{"message":"Channel rate limit reached for model"}}'
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), NoHeader429)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key="k", token="tok", log_path=Path(tmp) / "aimd429.jsonl", upstream=url).start()
            try:
                limiter = _limiter_for(gw.pool_key(urlparse(url)))
                orig_limit = limiter.limit
                before = time.monotonic()
                status, headers, _ = _post_gateway(gw.port, "/deepseek/v1/chat/completions", "tok")
                self.assertEqual(status, 429)
                self.assertIn("retry-after", headers)
                self.assertEqual(limiter.limit, max(1, orig_limit // 2))
                self.assertGreaterEqual(limiter.next_dispatch_at - before, 1.3)
            finally:
                gw.close()


# ---------------------------------------------------------------------------
# 5. [P1-2 Lake & GH] Early Pacing Hint Strict Budget-Pressure Gating
# ---------------------------------------------------------------------------


class TestV29EarlyPacingHintGating(unittest.TestCase):
    def test_pacing_hint_silent_at_20pct_and_40pct_elapsed_and_fires_once_at_60pct(self) -> None:
        self.assertAlmostEqual(EARLY_PACING_LLM_WAIT_SHARE, 0.85, places=4)
        self.assertAlmostEqual(EARLY_PACING_MAX_REMAINING_SHARE, 0.45, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            t0 = 60_000.0
            budget = 1800.0
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "pace_v29.jsonl", deadline=t0 + budget)
            gw._started_at = t0
            gw.answered = 6
            try:
                # 1) 20% elapsed (360s, remaining 1440s = 80%) with 95% LLM wait -> MUST stay silent!
                gw.llm_wait_seconds = 342.0
                self.assertIsNone(gw.consume_early_pacing_hint(now=t0 + 360.0, base_budget=budget))
                self.assertEqual(gw.pacing_hints_emitted, 0)

                # 2) 40% elapsed (720s >= 35%, remaining 1080s = 60% >= 45%) with 95% LLM wait -> MUST stay silent!
                gw.llm_wait_seconds = 684.0
                self.assertIsNone(gw.consume_early_pacing_hint(now=t0 + 720.0, base_budget=budget))
                self.assertEqual(gw.pacing_hints_emitted, 0)

                # 3) Zero budget -> MUST stay silent!
                gw_nobudget = Gateway(key=None, token="tok", log_path=Path(tmp) / "pace_nb.jsonl", deadline=None)
                gw_nobudget._started_at = t0
                gw_nobudget.answered = 6
                gw_nobudget.llm_wait_seconds = 1000.0
                try:
                    self.assertIsNone(gw_nobudget.consume_early_pacing_hint(now=t0 + 1080.0, base_budget=0.0))
                finally:
                    gw_nobudget.close()

                # 4) 60% elapsed (1080s, remaining 720s = 40% < 45%) with 80% wait (<= 85%) -> MUST stay silent!
                gw.llm_wait_seconds = 864.0
                self.assertIsNone(gw.consume_early_pacing_hint(now=t0 + 1080.0, base_budget=budget))

                # 5) 60% elapsed (1080s, remaining 40% < 45%) with 90% wait (> 85%) -> FIRES ONCE!
                gw.llm_wait_seconds = 972.0
                tools_stub = SimpleNamespace(
                    final=lambda: None,
                    evaluations=1,
                    deadline=t0 + budget,
                    scored_text=lambda: "起始模板",
                )
                cb = _make_budget_hint_callback(
                    tools_stub,  # type: ignore[arg-type]
                    base_budget=budget,
                    deadline_fn=lambda: t0 + budget,
                    gateway=gw,
                )
                with mock.patch.object(clock, "now", return_value=t0 + 1080.0):
                    h1 = cb()
                    h2 = cb()
                self.assertIsNotNone(h1)
                self.assertIn("85%", h1 or "")
                self.assertIsNone(h2)
                self.assertEqual(gw.pacing_hints_emitted, 1)
            finally:
                gw.close()


# ---------------------------------------------------------------------------
# 6 & 7. [P1-2 + Contract #4] Uncompensated Slow-Throttle Starvation & tool_loop_aborted
# ---------------------------------------------------------------------------


class TestV29SlowThrottleStarvationAndToolLoopAborted(unittest.TestCase):
    def test_uncompensated_slow_throttle_starvation_vs_healthy_40_tps_stream(self) -> None:
        self.assertAlmostEqual(SLOW_STARVE_UNCOMP_EXCESS_SHARE, 0.30, places=4)
        self.assertAlmostEqual(PROVIDER_STARVED_FALLBACK_MIN_TPS, 12.0, places=4)

        empty_tools = SimpleNamespace(
            evaluations=0, submissions=[], kept_start=None, final=lambda: None, best_passing_eval=lambda: None,
        )
        progressed_tools = SimpleNamespace(
            evaluations=2, submissions=[], kept_start=None, final=lambda: None, best_passing_eval=lambda: None,
        )

        # 1) Gateway.to_dict() and _gateway_telemetry() export uncompensated_excess_slow_wait_seconds cleanly
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "uncomp.jsonl", stall_compensation_cap=600.0)
            gw.slow_wait_compensation_cap = 240.0
            try:
                gw.answered = 2
                gw.excess_slow_wait_seconds = 700.0
                gw._compensated_slow_wait_seconds = 160.0  # weight 0.75 -> slow_comp = 120.0
                gw._compensated_slow_wait_events.append((clock.now() - 10.0, 160.0))
                gdict = gw.to_dict()
                self.assertAlmostEqual(gdict["slow_wait_compensated_seconds"], 120.0, places=1)
                self.assertAlmostEqual(gdict["uncompensated_excess_slow_wait_seconds"], 580.0, places=1)
                self.assertAlmostEqual(
                    gw.uncompensated_excess_slow_wait_seconds(include_ongoing=False), 580.0, places=1
                )
                telem = _gateway_telemetry(SimpleNamespace(), gw)
                self.assertAlmostEqual(telem["uncompensated_excess_slow_wait_seconds"], 580.0, places=1)
            finally:
                gw.close()

        # 2) Healthy 40 tok/s thinking stream with high uncompensated slow wait -> provider_starved=False!
        healthy_40tps = SimpleNamespace(
            status="timeout",
            exit_code=-9,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            extended_seconds=20.0,
            queued_seconds=0.0,
            answered_calls=24,
            slow_call_count=8,
            excess_slow_wait_seconds=780.0,
            slow_wait_compensated_seconds=20.0,
            llm_wait_seconds=1500.0,
            ttfb_excess_seconds=0.0,
            stream_pause_seconds=0.0,
            output_tokens=60_000,  # 60_000 / 1500 = 40.0 tok/s >= 20.0
        )
        starved_h, telem_h = _is_slow_stream_provider_starved(healthy_40tps, empty_tools, 1800.0)
        self.assertFalse(starved_h, telem_h)
        self.assertAlmostEqual(telem_h["streaming_tokens_per_sec"], 40.0, places=2)
        self.assertAlmostEqual(telem_h["uncompensated_excess_slow_wait_seconds"], 760.0, places=1)

        # 3) Throttled 15 tok/s stream relative to calibrated 40 tok/s baseline (< 0.65 * 40 = 26 tok/s)
        #    with uncompensated_excess_slow_wait = 600s >= 0.30*1800 (540s) -> STARVED!
        throttled_15tps = SimpleNamespace(
            status="timeout",
            exit_code=-9,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            extended_seconds=60.0,
            queued_seconds=0.0,
            answered_calls=12,
            slow_call_count=6,
            excess_slow_wait_seconds=660.0,
            slow_wait_compensated_seconds=0.0,
            llm_wait_seconds=1200.0,
            ttfb_excess_seconds=0.0,
            stream_pause_seconds=0.0,
            output_tokens=18_000,  # 18_000 / 1200 = 15.0 tok/s (< 0.65 * 40.0 = 26.0!)
            baseline_stream_tps=40.0,
            throttle_excess_seconds=660.0,
            throttle_compensated_seconds=60.0,  # uncompensated = 600.0 >= 540.0
        )
        starved_t, telem_t = _is_slow_stream_provider_starved(throttled_15tps, progressed_tools, 1800.0)
        self.assertTrue(starved_t, telem_t)
        self.assertAlmostEqual(telem_t["streaming_tokens_per_sec"], 15.0, places=2)
        self.assertAlmostEqual(telem_t["uncompensated_excess_slow_wait_seconds"], 600.0, places=1)
        diag_t = _provider_starved(throttled_15tps, empty_tools, 1800.0, workspace_edited=False)
        self.assertIsNotNone(diag_t)
        self.assertIn("uncompensated_slow=600s", diag_t or "")

        # 4) Same 15 tok/s stream when throttle compensation brings uncompensated below 0.15*budget -> NOT starved!
        compensated_15tps = SimpleNamespace(**{
            **throttled_15tps.__dict__,
            "slow_wait_compensated_seconds": 0.0,
            "throttle_compensated_seconds": 500.0,  # uncompensated = 160 < 270 (0.15 * 1800)
        })
        starved_c, telem_c = _is_slow_stream_provider_starved(compensated_15tps, progressed_tools, 1800.0)
        self.assertFalse(starved_c, telem_c)
        self.assertAlmostEqual(telem_c["uncompensated_excess_slow_wait_seconds"], 160.0, places=1)

        # 5) Unknown tps (no output_tokens) + low_progress + uncompensated >= 0.30*budget -> STARVED!
        low_prog_uncomp = SimpleNamespace(
            status="timeout",
            exit_code=-9,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            extended_seconds=40.0,
            queued_seconds=0.0,
            answered_calls=6,
            slow_call_count=4,
            excess_slow_wait_seconds=620.0,
            slow_wait_compensated_seconds=40.0,  # uncompensated = 580 >= 540
            llm_wait_seconds=1000.0,
            ttfb_excess_seconds=0.0,
            stream_pause_seconds=0.0,
        )
        starved_lp, _ = _is_slow_stream_provider_starved(low_prog_uncomp, empty_tools, 1800.0)
        self.assertTrue(starved_lp)

        # 6) tool_loop_aborted=True NEVER gets blamed on provider slow-stream starvation!
        tla_session = SimpleNamespace(
            **throttled_15tps.__dict__,
            tool_loop_aborted=True,
            termination_reason="tool_loop_aborted",
        )
        self.assertFalse(_is_slow_stream_provider_starved(tla_session, empty_tools, 1800.0)[0])

    def test_tool_loop_aborted_cleanly_exported_in_agent_and_runner_telemetry(self) -> None:
        """Agent + runner export tool_loop_aborted, termination_reason, and uncompensated slow wait cleanly."""

        # 1) agent.run_agent exports tool_loop_aborted=True + termination_reason="tool_loop_aborted"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root, traj = base / "ep", base / "traj"
            traj.mkdir(parents=True)
            fake_dsh = base / "dsh"
            fake_dsh.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            fake_dsh.chmod(0o755)
            fake_node = base / "node"
            (fake_node / "bin").mkdir(parents=True)
            rt = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=fake_node,
                dsh=fake_dsh,
            )
            now = clock.now()
            gw = Gateway(key="k", token="tok", log_path=traj / "llm_calls.jsonl", deadline=now + 600.0)
            gw.record({"status": 200, "reply": {"message": {"content": "ok"}}}, started=now - 5.0, ended=now - 4.0)
            gw._calls_started = 1
            gw.tool_loop_aborted = True
            gw.tool_loop_reason = "degenerate no-op tool-call loop (3 consecutive no-op shell turns)"

            with (
                mock.patch.object(agent_mod, "confine_agent", side_effect=lambda _r, _p, _rt, _sb, cmd, **_k: cmd),
                mock.patch.object(agent_mod, "agent_profile", return_value=""),
                mock.patch.object(agent_mod, "store", return_value={"files": {}, "summary": {}}),
            ):
                sess = run_agent(
                    root=root,
                    prompt="prompt",
                    agent=agent_mod.AgentSpec(model="deepseek-v4-flash", web_search=False),
                    tools=[],
                    gateway=gw,
                    deadline=now + 600.0,
                    trajectory=traj,
                    runtime=rt,
                )
            self.assertEqual(sess.status, "tool_loop_aborted")
            self.assertEqual(sess.termination_reason, "tool_loop_aborted")
            self.assertTrue(sess.tool_loop_aborted)
            self.assertIn("no-op", sess.tool_loop_reason)
            proj = session_telemetry_dict(sess)
            self.assertTrue(proj["tool_loop_aborted"])
            self.assertEqual(proj["termination_reason"], "tool_loop_aborted")
            self.assertEqual(tuple(proj.keys()), SESSION_TELEMETRY_KEYS)

        # 2) runner.run_episode exports tool_loop_aborted + uncompensated_excess_slow_wait_seconds in finished & stats
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ledger_path = tmp_path / "ledger.sqlite"
            fake_runtime = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=tmp_path / "node",
                dsh=tmp_path / "dsh",
            )
            fake_runtime.dsh.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_gw = Gateway(key="k", token="tok", log_path=tmp_path / "gw_tla.jsonl", stall_compensation_cap=600.0)
            fake_gw.slow_wait_compensation_cap = 240.0
            fake_gw.tool_loop_aborted = True
            fake_gw.tool_loop_reason = "3 consecutive no-op shell turns"
            fake_gw.answered = 23
            fake_gw.slow_call_count = 4
            fake_gw.excess_slow_wait_seconds = 650.0
            fake_gw._compensated_slow_wait_seconds = 80.0
            fake_gw._compensated_slow_wait_events.append((clock.now() - 5.0, 80.0))

            def _fake_starting_program(
                _bench: Any, root: Path, _rt: Any, _lim: Any, *, programs: Path, **_kw: Any
            ) -> dict[str, Any]:
                sdir = programs / "start"
                sdir.mkdir(parents=True, exist_ok=True)
                dig = tools_mod.snapshot(root / "work" / "submission", sdir)
                return {
                    "digest": dig,
                    "healthy": True,
                    "program": str(sdir),
                    "local": {"score": 0.15, "status": "ok"},
                    "report": {"stage": "calibration_uq", "score": 0.15, "status": "ok"},
                    "start": True,
                }

            def _fake_run_agent(*, on_start: Any, on_close: Any, **_kw: Any) -> Session:
                on_start({"dsh": "0.1", "profile": "test"})
                on_close()
                return Session(
                    status="timeout",
                    exit_code=1,
                    killed=False,
                    seconds=729.1,
                    tokens=5000,
                    metered_tokens=2000,
                    llm_calls=23,
                    answered_calls=23,
                    failed_calls=0,
                    refused_calls=0,
                    final_text="",
                    trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                    activity={},
                    termination_reason="tool_loop_aborted",
                    tool_loop_aborted=True,
                    tool_loop_reason="3 consecutive no-op shell turns",
                    slow_call_count=4,
                    excess_slow_wait_seconds=650.0,
                    slow_wait_compensated_seconds=60.0,
                )

            fake_rep = {
                "stage": "model_selection",
                "judge_protocol": "causal_stream/2",
                "status": "ok",
                "origins": 10,
                "score": 0.15,
                "interval": [0.1, 0.2],
                "coverage": 1.0,
                "cells": {},
                "fit_seconds": 0.1,
                "seconds": 0.2,
                "errors": [],
            }
            with (
                mock.patch.dict(os.environ, {"ECOGYM_HOME": str(tmp_path / "home")}, clear=False),
                mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                mock.patch.object(runner_mod, "starting_program", side_effect=_fake_starting_program),
                mock.patch.object(runner_mod, "run_agent", side_effect=_fake_run_agent),
                mock.patch.object(runner_mod, "judge_steady", return_value=(dict(fake_rep), object())),
                mock.patch.object(runner_mod, "reference_scores", return_value={}),
                mock.patch.object(runner_mod, "save_predictions", return_value=tmp_path / "scored.npz"),
                mock.patch.object(runner_mod, "file_digest", return_value="pd"),
            ):
                (tmp_path / "scored.npz").write_bytes(b"npz")
                res = run_episode(EpisodeConfig(task="synthetic", minutes=30.0), ledger_path, bench=bench)
            fake_gw.close()

            self.assertEqual(res["status"], "tool_loop_aborted")
            self.assertEqual(res["termination_reason"], "tool_loop_aborted")
            self.assertTrue(res["tool_loop_aborted"])
            self.assertFalse(res["provider_starved"])
            self.assertAlmostEqual(res["uncompensated_excess_slow_wait_seconds"], 590.0, places=1)
            self.assertTrue(res["stats"]["tool_loop_aborted"])
            self.assertEqual(res["stats"]["termination_reason"], "tool_loop_aborted")
            self.assertAlmostEqual(res["stats"]["uncompensated_excess_slow_wait_seconds"], 590.0, places=1)


if __name__ == "__main__":
    unittest.main()
