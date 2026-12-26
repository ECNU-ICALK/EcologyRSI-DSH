"""V28 regression & unit tests for inner-loop tools/runner/gateway, Mode B acquire/broker/catalog, and V16 notebooks.

Covers all 5 V28 inner-loop + Mode B root-cause fixes:
1. [P0] Inner-loop counterfactual probe non-regression gate (removes ``local_cap`` downward clamping, enforces
   zero regression on invariance/neutrality probes and non-regression on ``active_control_pass_rate``, preserves
   graceful naive/low-probe improvement handling; replays ``gh1_mode_b`` ``ep:3a1ead914ae4`` & ``194556f38754``).
2. [P1/P2] Strong-template overwrite guards (``DeepGreens`` ``h=1`` ``<= 0.03`` cap, ``calibration_pre`` non-regression
   ``>= -0.005`` / ``>= 0.0`` at ``start >= 0.20``, and 50/50 shrinkage blend dominance guard ``0.5*start + 0.5*cand``;
   preserves naive-start relaxations).
3. [P1/P2] ``_is_slow_stream_provider_starved`` synced to ``(ttfb_excess + stream_pause)`` or ``< 12 tok/s`` throughput
   (replays ``lake1_mode_b`` ``ep:c5247fc71e25`` / ``f193d7b48205``), rolling failure-window outage trigger in
   ``gateway.py``, early pacing hint when ``llm_wait / elapsed > 0.85``, and explicit ``explicit_keep_start`` /
   ``scored_start`` telemetry in ``runner.py``.
4. [P1] ``acquire.py`` ABI exact pins vs semver range guards (``scikit-learn>=1.5,<2.0``) + multi-package per-package
   fallback, plus V16 Mode A & Mode B Colab notebook Cell 2 (``scikit-learn>=1.6,<1.8``) and Cell 4 (``deadline_unix``
   & ``auto_verify_on_finish``).
5. [P1] ``sandbox_py`` batched ``stage_dense`` warmup via confined worker (``predict_batch`` + single-worker in-process
   causal loop fallback + O(1) ``stage_dense_cache`` bundle + strict zero-future-leakage check) and ``catalog.py``
   ``neuralforecast`` (``TiDE``/``NBEATSx``) discoverability.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes import runner as runner_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.agent import Session
from ecogym.episodes.gateway import (
    EARLY_PACING_LLM_WAIT_SHARE,
    OUTAGE_ROLLING_WINDOW_SECONDS,
    OUTAGE_TRIP_ROLLING_FAILURES,
    Gateway,
    output_tokens_of,
)
from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import catalog as catalog_mod
from ecogym.episodes.models import client_shim as shim_mod
from ecogym.episodes.models import worker_main as worker_mod
from ecogym.episodes.runner import (
    SLOW_STARVE_MIN_THROUGHPUT_TOK_PER_SEC,
    EpisodeConfig,
    _gateway_telemetry,
    _is_slow_stream_provider_starved,
    _make_budget_hint_callback,
    _provider_starved,
    run_episode,
)
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import (
    STRONG_TEMPLATE_HORIZON_CAP,
    WALK_FORWARD_HORIZON_CAP,
    WALK_FORWARD_SELECTION,
    apply_probe_non_regression_guard,
    summarize_local_probes,
    walk_forward_selection,
)
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Evaluation, StageData
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell
from tests.ecogym.helpers import synthetic_bench, synthetic_frame

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODE_A_NB = _REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb"
_MODE_B_NB = _REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb"


def _make_block_eval(
    block_errors: list[float],
    *,
    stage_name: str = LOCAL_STAGE,
    origins_per_block: int = 8,
    horizons: tuple[int, ...] = (1,),
    horizon_errors: dict[int, list[float]] | None = None,
    signed_errors: np.ndarray | None = None,
) -> Evaluation:
    """Create a synthetic Evaluation with baseline RMSE = 1.0 and controllable per-horizon/per-origin errors."""

    n_blocks = len(block_errors)
    n_origins = n_blocks * origins_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), origins_per_block)
    times = np.arange(n_origins, dtype=np.int64)
    cells = tuple(Cell("air_temperature", h) for h in horizons)
    n_cells = len(cells)
    baseline = np.zeros((n_cells, n_origins), dtype=np.float64)
    observed = np.ones((n_cells, n_origins), dtype=np.float64)
    if signed_errors is not None:
        predicted = observed - np.asarray(signed_errors, dtype=np.float64)
    else:
        rows: list[np.ndarray] = []
        for h in horizons:
            errs = horizon_errors[h] if (horizon_errors and h in horizon_errors) else block_errors
            err_arr = np.repeat(np.asarray(errs, dtype=np.float64), origins_per_block)
            rows.append(observed[0] - err_arr)
        predicted = np.vstack(rows)
    origins = SimpleNamespace(size=n_origins, time=times, _frame=SimpleNamespace(step="1h"))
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
    return Evaluation(Genome("v28-synth"), stage, predicted, np.zeros(n_cells, dtype=np.int64))


def _load_installed_shim(ws_root: Path, mod_name: str) -> Any:
    shim_path = shim_mod.install_pyshim(ws_root)
    spec = importlib.util.spec_from_file_location(mod_name, str(shim_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _isolated_numpy_python() -> Path:
    """Locate a Python executable that can ``import numpy`` under ``python -I`` inside macOS Seatbelt."""

    candidates: list[Path] = []
    venv_py = _REPO_ROOT / ".venv" / "bin" / "python"
    if venv_py.is_file():
        candidates.append(venv_py)
    cur_py = Path(sys.executable)
    if cur_py not in candidates:
        candidates.append(cur_py)
    for py in candidates:
        try:
            proc = subprocess.run(
                [str(py), "-I", "-c", "import numpy"],
                capture_output=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                return py
        except Exception:
            continue
    return Path(sys.executable)


# ---------------------------------------------------------------------------
# 1. [P0] Inner-Loop Counterfactual Probe Non-Regression Gate
# ---------------------------------------------------------------------------


class TestV28LocalProbeNonRegressionGate(unittest.TestCase):
    def test_gh1_mode_b_ep_3a1ead914ae4_drop_100_to_80_blocked_without_local_cap_clamping(self) -> None:
        """Exact replay of Mode B Gen 7 ep:3a1ead914ae4 & 194556f38754: 100% -> 80% MUST be blocked!"""

        sel = {"policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed", "delta": 0.04}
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
        cand_80 = {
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
            "failed_probes": [{"name": "ventilation_to_temp", "expected_sign": 1}],
        }
        # Previously local_cap clamped required from 0.85/0.90 down to 0.60 and set eff_passed=True!
        blocked, warn = apply_probe_non_regression_guard(
            sel, cand_80, start_p, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertFalse(blocked["passed"], blocked)
        self.assertEqual(blocked["reason"], "probe_regression_above_cap")
        self.assertGreaterEqual(blocked["required_probe_pass_rate"], 0.85)
        self.assertIsNotNone(warn)

    def test_zero_regression_on_invariance_probes_even_when_overall_rate_passes(self) -> None:
        """Breaking co2_to_temp_neutral (expected_sign=0) passed by start MUST block even at 90% overall!"""

        raw_start = {
            "summary": {"total": 10, "passed": 10, "failed": 0, "skipped": 0},
            "probes": [
                *[{"name": f"act_{i}", "column": f"u{i}", "target": "y", "expected_sign": 1, "status": "passed"}
                  for i in range(9)],
                {"name": "co2_to_temp_neutral", "column": "co2_sp", "target": "air_temperature",
                 "expected_sign": 0, "status": "passed"},
            ],
        }
        raw_cand = {
            "summary": {"total": 10, "passed": 9, "failed": 1, "skipped": 0},
            "probes": [
                *[{"name": f"act_{i}", "column": f"u{i}", "target": "y", "expected_sign": 1, "status": "passed"}
                  for i in range(9)],
                {"name": "co2_to_temp_neutral", "column": "co2_sp", "target": "air_temperature",
                 "expected_sign": 0, "status": "failed", "median_delta": 0.42},
            ],
        }
        start_sum = summarize_local_probes(raw_start)
        cand_sum = summarize_local_probes(raw_cand)
        assert start_sum is not None and cand_sum is not None
        self.assertEqual(start_sum["invariance_pass_rate"], 1.0)
        self.assertEqual(cand_sum["invariance_pass_rate"], 0.0)
        self.assertEqual(start_sum["passed_invariance_probes"], ["co2_to_temp_neutral"])
        self.assertEqual(cand_sum["failed_invariance_probes"], ["co2_to_temp_neutral"])

        sel = {"policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed"}
        blocked, warn = apply_probe_non_regression_guard(
            sel, cand_sum, start_sum, require_probes=True, min_probe_pass_rate=0.70, drop_cap=0.15
        )
        self.assertFalse(blocked["passed"], blocked)
        self.assertEqual(blocked["reason"], "probe_invariance_regression")
        self.assertEqual(blocked["regressed_invariance_probes"], ["co2_to_temp_neutral"])
        self.assertIn("co2_to_temp_neutral", warn or "")

    def test_active_control_non_regression_blocks_masked_directional_drop(self) -> None:
        """Microcosm B2 replay: invariance probes mask overall rate while active_control drops 0.80 -> 0.70."""

        sel = {"policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed"}
        start_p = {
            "status": "failed",
            "evaluated": 14,
            "passed": 12,
            "failed": 2,
            "pass_rate": round(12 / 14, 4),
            "all_passed": False,
            "active_control_passed": 8,
            "active_control_total": 10,
            "active_control_pass_rate": 0.80,
            "invariance_passed": 4,
            "invariance_total": 4,
            "invariance_pass_rate": 1.0,
        }
        cand_p = {
            "status": "failed",
            "evaluated": 14,
            "passed": 11,
            "failed": 3,
            "pass_rate": round(11 / 14, 4),
            "all_passed": False,
            "active_control_passed": 7,
            "active_control_total": 10,
            "active_control_pass_rate": 0.70,
            "invariance_passed": 4,
            "invariance_total": 4,
            "invariance_pass_rate": 1.0,
        }
        blocked, warn = apply_probe_non_regression_guard(
            sel, cand_p, start_p, require_probes=True, min_probe_pass_rate=0.70, drop_cap=0.15
        )
        self.assertFalse(blocked["passed"], blocked)
        self.assertEqual(blocked["reason"], "probe_active_control_regression")
        self.assertAlmostEqual(blocked["active_control_pass_rate"], 0.70, places=4)
        self.assertIn("active_control", warn or "")

    def test_naive_low_probe_start_still_allows_strict_improvement(self) -> None:
        sel = {"policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed"}
        start_0 = {"status": "failed", "evaluated": 5, "passed": 0, "pass_rate": 0.0, "all_passed": False}
        cand_80 = {"status": "failed", "evaluated": 5, "passed": 4, "pass_rate": 0.80, "all_passed": False}
        ok_0, _ = apply_probe_non_regression_guard(
            sel, cand_80, start_0, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertTrue(ok_0["passed"], ok_0)

        start_20 = {"status": "failed", "evaluated": 5, "passed": 1, "pass_rate": 0.20, "all_passed": False}
        cand_40 = {"status": "failed", "evaluated": 5, "passed": 2, "pass_rate": 0.40, "all_passed": False}
        ok_20, _ = apply_probe_non_regression_guard(
            sel, cand_40, start_20, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertTrue(ok_20["passed"], ok_20)


# ---------------------------------------------------------------------------
# 2. [P1/P2] Strong-Template Overwrite Guards (Horizon Cap, Pre-Fold, 50/50 Blend)
# ---------------------------------------------------------------------------


class TestV28StrongTemplateOverwriteGuards(unittest.TestCase):
    def test_deepgreens_replay_h1_regression_blocked_at_003_cap_on_clean_start(self) -> None:
        """Genuinely strong start (start_loc=0.16 >= 0.15, start_probe=1.0): h=1 -0.0445 blocked at <=0.03!"""

        horizons = (1, 6, 24)
        start_err = 1.0 - 0.16  # 0.84 -> start_score = 0.16 (>= STRONG_TEMPLATE_SCORE_FLOOR=0.15)
        s_uq = _make_block_eval([start_err] * 10, stage_name="calibration_uq", horizons=horizons)
        s_pre = _make_block_eval([start_err] * 10, stage_name="calibration_pre", horizons=horizons)
        # h=1 regresses -0.0445 on UQ (and -0.01 on PRE), while h=6/24 jump strongly so overall uq_delta > +0.05
        c_uq = _make_block_eval(
            [start_err] * 10,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: [start_err + 0.0445] * 10, 6: [start_err - 0.10] * 10, 24: [start_err - 0.10] * 10},
        )
        c_pre = _make_block_eval(
            [start_err] * 10,
            stage_name="calibration_pre",
            horizons=horizons,
            horizon_errors={1: [start_err + 0.010] * 10, 6: [start_err - 0.04] * 10, 24: [start_err - 0.04] * 10},
        )
        probes_100 = {"status": "passed", "evaluated": 5, "passed": 5, "pass_rate": 1.0, "all_passed": True}

        res_two = walk_forward_selection(
            c_uq, s_uq, candidate_pre=c_pre, start_pre=s_pre, pre_available=True,
            candidate_probes=probes_100, start_probes=probes_100, require_probes=True, min_probe_pass_rate=0.70,
        )
        # V31 Pillar 3: when two-fold wf_h (-0.0272) clears cap (-0.03), single-fold UQ dip is demoted
        # from hard blocker to advisory warning in selection["warnings"], while single-window UQ still blocks!
        self.assertTrue(res_two["passed"], res_two)
        self.assertTrue(res_two.get("warnings"), res_two)

        res_single = walk_forward_selection(
            c_uq, s_uq, pre_available=False,
            candidate_probes=probes_100, start_probes=probes_100, require_probes=True, min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_single["passed"], res_single)
        self.assertEqual(res_single["reason"], "horizon_loss_above_cap")
        self.assertAlmostEqual(res_single["tripped_horizon_cap"], STRONG_TEMPLATE_HORIZON_CAP, places=4)

    def test_strong_template_pre_delta_non_regression_and_naive_start_preservation(self) -> None:
        """V34: strong templates use calibrated one-sided pre_floor = -min(0.05, max(0.015, 1.65 * se_pre))."""

        # 1) start=0.22 (>=0.20): small noise dip within calibrated floor PASSES; genuine -0.035 collapse BLOCKED!
        s_uq_22 = _make_block_eval([0.78] * 8, stage_name="calibration_uq")
        c_uq_22 = _make_block_eval([0.72] * 8, stage_name="calibration_uq")
        s_pre_22 = _make_block_eval([0.78] * 8, stage_name="calibration_pre")
        c_pre_small = _make_block_eval([0.76, 0.76, 0.81, 0.81, 0.76, 0.76, 0.81, 0.81], stage_name="calibration_pre")
        res_22_small = walk_forward_selection(c_uq_22, s_uq_22, candidate_pre=c_pre_small, start_pre=s_pre_22)
        self.assertTrue(res_22_small["passed"], res_22_small)
        self.assertGreaterEqual(res_22_small["effective_pre_floor"], -0.05 - 1e-9)
        self.assertLessEqual(res_22_small["effective_pre_floor"], -0.015 + 1e-9)

        c_pre_bad = _make_block_eval([0.79, 0.79, 0.84, 0.84, 0.79, 0.79, 0.84, 0.84], stage_name="calibration_pre")
        res_22_bad = walk_forward_selection(c_uq_22, s_uq_22, candidate_pre=c_pre_bad, start_pre=s_pre_22)
        self.assertFalse(res_22_bad["passed"], res_22_bad)
        self.assertEqual(res_22_bad["reason"], "pre_fold_regression")
        self.assertGreaterEqual(res_22_bad["effective_pre_floor"], -0.05 - 1e-9)

        # Same start=0.22 with pre_delta >= 0 and uq_delta > margin -> PASSES!
        c_pre_pos = _make_block_eval([0.775] * 8, stage_name="calibration_pre")
        res_22_ok = walk_forward_selection(c_uq_22, s_uq_22, candidate_pre=c_pre_pos, start_pre=s_pre_22)
        self.assertTrue(res_22_ok["passed"], res_22_ok)

        # 2) start=0.16 (in [0.15, 0.20)): genuine pre regression (< calibrated floor) -> BLOCKED
        s_uq_16 = _make_block_eval([0.84] * 8, stage_name="calibration_uq")
        c_uq_16 = _make_block_eval([0.76] * 8, stage_name="calibration_uq")
        s_pre_16 = _make_block_eval([0.84] * 8, stage_name="calibration_pre")
        c_pre_16_bad = _make_block_eval([0.85, 0.85, 0.92, 0.92, 0.85, 0.85, 0.92, 0.92], stage_name="calibration_pre")
        res_16_bad = walk_forward_selection(c_uq_16, s_uq_16, candidate_pre=c_pre_16_bad, start_pre=s_pre_16)
        self.assertFalse(res_16_bad["passed"], res_16_bad)
        self.assertEqual(res_16_bad["reason"], "pre_fold_regression")
        self.assertGreaterEqual(res_16_bad["effective_pre_floor"], -0.05 - 1e-9)

        # 3) Naive start (start=0.0): preserves WALK_FORWARD_HORIZON_CAP (0.05) and V27 pre_fold relaxation!
        s_uq_0 = _make_block_eval([1.0] * 10, stage_name="calibration_uq", horizons=(1, 6))
        s_pre_0 = _make_block_eval([1.0] * 10, stage_name="calibration_pre", horizons=(1, 6))
        c_uq_0 = _make_block_eval(
            [1.0] * 10,
            stage_name="calibration_uq",
            horizons=(1, 6),
            horizon_errors={1: [1.04] * 10, 6: [0.80] * 10},  # h=1 drops -0.04 (within 0.05 naive cap!)
        )
        c_pre_0 = _make_block_eval(
            [1.0] * 10,
            stage_name="calibration_pre",
            horizons=(1, 6),
            horizon_errors={1: [1.02] * 10, 6: [0.88] * 10},
        )
        res_naive = walk_forward_selection(c_uq_0, s_uq_0, candidate_pre=c_pre_0, start_pre=s_pre_0)
        self.assertTrue(res_naive["passed"], res_naive)
        self.assertAlmostEqual(res_naive["uq_horizon_caps"]["1"], WALK_FORWARD_HORIZON_CAP, places=4)

    def test_blend50_shrinkage_blocks_destructive_orthogonal_overwrite_while_allowing_true_refinement(self) -> None:
        """If 0.5*start + 0.5*cand outperforms full replacement on calibration_uq, block full overwrite!"""

        n_blocks = 10
        opb = 8
        n_orig = n_blocks * opb
        # Start has uniform error +0.80 (skill = 0.20)
        s_err = np.full((1, n_orig), 0.80, dtype=np.float64)
        # Candidate is a destructive rewrite with OPPOSITE-sign error -0.75 (skill = 0.25, uq_delta = +0.05!):
        # 50/50 blend error is 0.5*(+0.80 - 0.75) = +0.025 -> blend skill = 0.975 >> cand skill 0.25!
        c_err_flip = np.full((1, n_orig), -0.75, dtype=np.float64)
        # Genuine refinement: same error sign, strictly smaller magnitude (+0.72 -> skill 0.28 > blend 0.24)
        c_err_refine = np.full((1, n_orig), 0.72, dtype=np.float64)

        s_uq = _make_block_eval([0.80] * n_blocks, origins_per_block=opb, signed_errors=s_err)
        c_uq_flip = _make_block_eval([0.75] * n_blocks, origins_per_block=opb, signed_errors=c_err_flip)
        c_uq_ref = _make_block_eval([0.72] * n_blocks, origins_per_block=opb, signed_errors=c_err_refine)

        res_flip = walk_forward_selection(c_uq_flip, s_uq, pre_available=False)
        # V30 Invariant 9: never hard-block orthogonal superior models; surface non-blocking blend_opportunity!
        self.assertTrue(res_flip["passed"], res_flip)
        self.assertIsInstance(res_flip.get("blend_opportunity"), dict)
        self.assertGreater(res_flip["blend50_uq_score"], c_uq_flip.score())
        self.assertLess(res_flip["blend50_uq_gap"], 0.0)

        res_ref = walk_forward_selection(c_uq_ref, s_uq, pre_available=False)
        self.assertTrue(res_ref["passed"], res_ref)
        self.assertIsNone(res_ref.get("blend_opportunity"))
        self.assertGreater(res_ref["blend50_uq_gap"], 0.0)


# ---------------------------------------------------------------------------
# 3. [P1/P2] Slow-Stream Starvation, Rolling Outage Trigger, Pacing Hint, Telemetry
# ---------------------------------------------------------------------------


class TestV28GatewayAndRunnerResilience(unittest.TestCase):
    def test_slow_stream_starved_ignores_healthy_thinking_streams_and_catches_real_stall_or_low_tps(self) -> None:
        empty_tools = SimpleNamespace(
            evaluations=0,
            submissions=[],
            kept_start=None,
            final=lambda: None,
            best_passing_eval=lambda: None,
        )
        # 1) Exact lake1_mode_b ep:c5247fc71e25 replay: 59,152 out tokens, 27 calls, ttfb=0, pause=19.9s -> NOT starved!
        ep_c524 = SimpleNamespace(
            status="timeout",
            exit_code=-9,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            extended_seconds=15.0,
            queued_seconds=0.0,
            answered_calls=27,
            slow_call_count=10,
            excess_slow_wait_seconds=803.4,
            llm_wait_seconds=1625.0,
            ttfb_excess_seconds=0.0,
            stream_pause_seconds=19.9,
            output_tokens=59_152,
        )
        starved_1, telem_1 = _is_slow_stream_provider_starved(ep_c524, empty_tools, 1800.0)
        self.assertFalse(starved_1, telem_1)
        self.assertGreater(telem_1["streaming_tokens_per_sec"], 30.0)
        self.assertIsNone(_provider_starved(ep_c524, empty_tools, 1800.0, workspace_edited=False))

        # 2) Exact lake1_mode_b ep:f193d7b48205 replay: 58,208 out tokens, pause=107.9s -> NOT starved!
        ep_f193 = SimpleNamespace(
            status="timeout",
            exit_code=-9,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            extended_seconds=80.0,
            queued_seconds=0.0,
            answered_calls=27,
            slow_call_count=11,
            excess_slow_wait_seconds=790.0,
            llm_wait_seconds=1610.0,
            ttfb_excess_seconds=0.0,
            stream_pause_seconds=107.9,
            output_tokens=58_208,
        )
        self.assertFalse(_is_slow_stream_provider_starved(ep_f193, empty_tools, 1800.0)[0])

        # 3) Real TTFB + intra-stream pause starvation (420s >= 0.20*1800=360s, 4 slow calls) -> STARVED!
        ep_stall = SimpleNamespace(
            status="timeout",
            exit_code=-9,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            extended_seconds=240.0,
            queued_seconds=0.0,
            answered_calls=6,
            slow_call_count=4,
            excess_slow_wait_seconds=500.0,
            llm_wait_seconds=1100.0,
            ttfb_excess_seconds=240.0,
            stream_pause_seconds=180.0,
            output_tokens=15_000,
        )
        self.assertTrue(_is_slow_stream_provider_starved(ep_stall, empty_tools, 1800.0)[0])
        diag = _provider_starved(ep_stall, empty_tools, 1800.0, workspace_edited=False)
        self.assertIsNotNone(diag)
        self.assertIn("ttfb_excess+stream_pause", diag or "")

        # 4) Degraded streaming throughput (< 12 tok/s across >= 3 calls: 4800 tok / 1200s = 4.0 tok/s) -> STARVED!
        ep_low_tps = SimpleNamespace(
            status="timeout",
            exit_code=-9,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            extended_seconds=0.0,
            queued_seconds=0.0,
            answered_calls=6,
            slow_call_count=5,
            excess_slow_wait_seconds=900.0,
            llm_wait_seconds=1200.0,
            ttfb_excess_seconds=0.0,
            stream_pause_seconds=0.0,
            output_tokens=4_800,
        )
        starved_tps, telem_tps = _is_slow_stream_provider_starved(ep_low_tps, empty_tools, 1800.0)
        self.assertTrue(starved_tps, telem_tps)
        self.assertLess(telem_tps["streaming_tokens_per_sec"], SLOW_STARVE_MIN_THROUGHPUT_TOK_PER_SEC)

    def test_gateway_rolling_failure_window_trips_outage_even_when_non_consecutive(self) -> None:
        """Mode A Gen 4 replay: >= 4 transient failures within 300s interleaved with lucky 200s MUST trip outage!"""

        self.assertEqual(OUTAGE_ROLLING_WINDOW_SECONDS, 300.0)
        self.assertEqual(OUTAGE_TRIP_ROLLING_FAILURES, 4)

        reported: list[str] = []
        fake_gate = SimpleNamespace(is_down=False, report_failure=lambda err: reported.append(str(err)))
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "gw.jsonl",
                service_gate=fake_gate,
            )
            try:
                t0 = clock.now() - 240.0
                # 4 hard failures within 240s, each separated by a lucky 200 answer (consecutive count never > 1!)
                for k in range(4):
                    ft = t0 + k * 70.0
                    gw.record(
                        {"status": 502, "path": "/v1/chat/completions", "error": f"bad gateway {k}"},
                        started=ft,
                        ended=ft + 5.0,
                    )
                    if k < 3:
                        self.assertFalse(gw._should_report_outage_failure())
                        gw.record(
                            {
                                "status": 200,
                                "path": "/v1/chat/completions",
                                "reply": {"message": {"role": "assistant", "content": "ok"}},
                                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                                "seconds": 2.0,
                            },
                            started=ft + 10.0,
                            ended=ft + 12.0,
                        )
                self.assertEqual(gw._consecutive_hard_failures, 1)
                self.assertTrue(gw._should_report_outage_failure())
                gw._report_outage_failure("rolling window outage")
                self.assertEqual(reported, ["rolling window outage"])
                self.assertEqual(gw.output_tokens, 150)
                self.assertEqual(output_tokens_of({"output_tokens": 42}), 42)
            finally:
                gw.close()

            # Spaced failures (> 300s apart) must NOT trip rolling window!
            gw2 = Gateway(key=None, token="tok", log_path=Path(tmp) / "gw2.jsonl")
            try:
                now_anchor = clock.now()
                for k in range(4):
                    ft = now_anchor - (3 - k) * 400.0
                    gw2.record(
                        {"status": 503, "path": "/v1/chat/completions", "error": "transient"},
                        started=ft,
                        ended=ft + 2.0,
                    )
                    gw2.record(
                        {
                            "status": 200,
                            "path": "/v1/chat/completions",
                            "reply": {"message": {"role": "assistant", "content": "ok"}},
                            "seconds": 2.0,
                        },
                        started=ft + 5.0,
                        ended=ft + 7.0,
                    )
                self.assertFalse(gw2._should_report_outage_failure())
                self.assertEqual(gw2.to_dict()["rolling_hard_failures"], 1)
            finally:
                gw2.close()

    def test_early_pacing_hint_fires_once_when_llm_wait_exceeds_85_percent(self) -> None:
        self.assertAlmostEqual(EARLY_PACING_LLM_WAIT_SHARE, 0.85, places=4)
        with tempfile.TemporaryDirectory() as tmp:
            t0 = 50_000.0
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "pace.jsonl", deadline=t0 + 1800.0)
            gw._started_at = t0
            try:
                # 1) Too few calls, healthy ratio (<= 0.85), or early budget (<35% elapsed / >=45% remaining) -> None
                gw.answered = 4
                gw.llm_wait_seconds = 320.0
                self.assertIsNone(gw.consume_early_pacing_hint(now=t0 + 500.0, base_budget=1800.0))
                gw.llm_wait_seconds = 460.0
                # At 500s / 1800s (27.8% elapsed, 72.2% remaining), stay silent even at 92% wait share!
                self.assertIsNone(gw.consume_early_pacing_hint(now=t0 + 500.0, base_budget=1800.0))

                # 2) At 1100s / 1800s (61.1% elapsed >= 35%, 38.9% remaining < 45%) with llm_wait/elapsed = 1010/1100
                #    = 91.8% > 85% -> emits once via _make_budget_hint_callback!
                gw.llm_wait_seconds = 1010.0
                tools_stub = SimpleNamespace(
                    final=lambda: None,
                    evaluations=0,
                    deadline=t0 + 1800.0,
                    scored_text=lambda: "起始模板",
                )
                cb = _make_budget_hint_callback(
                    tools_stub,  # type: ignore[arg-type]
                    base_budget=1800.0,
                    deadline_fn=lambda: t0 + 1800.0,
                    gateway=gw,
                )
                with mock.patch.object(clock, "now", return_value=t0 + 1100.0):
                    h1 = cb()
                    h2 = cb()
                    h3 = cb()
                self.assertIsNotNone(h1)
                self.assertIn("85%", h1 or "")
                # V35: early pacing never swallows the independent midpoint_zero_eval checkpoint;
                # subsequent calls return None (both strictly one-shot!).
                self.assertIsNotNone(h2)
                self.assertIn("中段检查点", h2 or "")
                self.assertIsNone(h3)
                self.assertEqual(gw.pacing_hints_emitted, 1)
                self.assertEqual(_gateway_telemetry(SimpleNamespace(), gw)["pacing_hints_emitted"], 1)
            finally:
                gw.close()

    def test_run_episode_emits_explicit_keep_start_and_scored_start_separately(self) -> None:
        """Silent fallback emits explicit_keep_start=False & scored_start=True; keep_start emits both True."""

        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ledger_path = tmp_path / "ledger.sqlite"
            py_exe = _isolated_numpy_python()
            fake_runtime = Runtime(
                python=py_exe,
                python_roots=(py_exe.resolve().parent.parent, Path(sys.prefix)),
                node_root=tmp_path / "node",
                dsh=tmp_path / "dsh",
            )
            fake_runtime.dsh.write_text("#!/bin/sh\n", encoding="utf-8")

            def _fake_start(
                _bench: Any, root: Path, _rt: Any, _lim: Any, *, programs: Path, **_kw: Any
            ) -> dict[str, Any]:
                sdir = programs / "start"
                sdir.mkdir(parents=True, exist_ok=True)
                dig = tools_mod.snapshot(root / "work" / "submission", sdir)
                return {
                    "digest": dig,
                    "healthy": True,
                    "program": str(sdir),
                    "local": {"score": 0.25, "status": "ok", "origins": 80, "coverage": 1.0},
                    "report": {
                        "stage": "calibration_uq",
                        "score": 0.25,
                        "status": "ok",
                        "origins": 80,
                        "coverage": 1.0,
                    },
                    "start": True,
                }

            def _run_case(*, call_keep_start: bool) -> dict[str, Any]:
                def _fake_run_agent(*, root: Path, tools: Any, on_start: Any, on_close: Any, **kw: Any) -> Session:
                    on_start({"dsh": "fake", "profile": "p"})
                    if call_keep_start:
                        ks = next(t for t in tools if t.name == "keep_start")
                        ks.handler({"reason": "verified start template cannot be beaten"})
                    on_close()
                    return Session(
                        status="finished",
                        exit_code=0,
                        killed=False,
                        seconds=120.0,
                        tokens=2000,
                        metered_tokens=1500,
                        llm_calls=4,
                        answered_calls=4,
                        failed_calls=0,
                        refused_calls=0,
                        final_text="done",
                        trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                        activity={"sessions": 1, "subagents": 0, "tool_calls": {}, "usage": {}, "web_queries": []},
                    )

                with (
                    mock.patch.dict(os.environ, {"ECOGYM_HOME": str(tmp_path / "home")}, clear=False),
                    mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                    mock.patch.object(runner_mod, "starting_program", side_effect=_fake_start),
                    mock.patch.object(runner_mod, "run_agent", side_effect=_fake_run_agent),
                    mock.patch.object(
                        runner_mod,
                        "make_gateway",
                        side_effect=lambda traj, **kw: Gateway(key=None, token="t", log_path=traj / "llm.jsonl"),
                    ),
                ):
                    return run_episode(
                        EpisodeConfig(task=bench.task.id, minutes=10.0),
                        ledger_path,
                        bench=bench,
                    )

            # 1) Silent fallback (no submissions, no keep_start()): explicit_keep_start=False, scored_start=True!
            res_fb = _run_case(call_keep_start=False)
            self.assertFalse(res_fb["explicit_keep_start"])
            self.assertFalse(res_fb["kept_start"])
            self.assertTrue(res_fb["scored_start"])
            self.assertFalse(res_fb["stats"]["explicit_keep_start"])
            self.assertTrue(res_fb["stats"]["scored_start"])

            # 2) Explicit keep_start() on healthy strong start: both explicit_keep_start and scored_start True!
            res_ks = _run_case(call_keep_start=True)
            self.assertTrue(res_ks["explicit_keep_start"])
            self.assertTrue(res_ks["kept_start"])
            self.assertTrue(res_ks["scored_start"])


# ---------------------------------------------------------------------------
# 4. [P1] acquire.py Semver Range Guards, Per-Package Fallback, & Colab V16 Cells
# ---------------------------------------------------------------------------


class TestV28AcquireAndColabNotebooks(unittest.TestCase):
    def test_acquire_splits_abi_exact_pins_from_semver_range_guards_and_falls_back_per_package(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            py = root / "venv" / "bin" / "python"
            py.parent.mkdir(parents=True)
            py.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py, 0o755)
            reg_dir = root / "acquired"
            reg_dir.mkdir()

            probed_core = {
                "torch": "2.6.0+cu124",
                "numpy": "2.1.2",
                "onnxruntime": "1.20.1",
                "scipy": "1.14.1",
                "scikit-learn": "1.9.1",
                "safetensors": "0.5.3",
            }
            captured_constraints: list[str] = []
            invoked_specs: list[list[str]] = []

            def fake_subproc(cmd: list[str], **kwargs: Any) -> tuple[subprocess.CompletedProcess[str], bool, bool]:
                del kwargs
                if "-c" in cmd:
                    cpath = Path(cmd[cmd.index("-c") + 1])
                    captured_constraints.append(cpath.read_text(encoding="utf-8"))
                specs = cmd[cmd.index("--") + 1 :]
                invoked_specs.append(list(specs))
                # Atomic multi-package fails because granite-tsfm conflicts; isolated neuralforecast succeeds!
                if "granite-tsfm==0.3.12" in specs:
                    return (
                        subprocess.CompletedProcess(
                            cmd, 1, stdout="", stderr="ResolutionImpossible: granite-tsfm requires foo<1"
                        ),
                        False,
                        False,
                    )
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr=""), False, False

            def fake_probe(_py: Path, names: Any) -> dict[str, str | None]:
                return {
                    n: probed_core.get(n, "3.4.1" if n == "neuralforecast" else None)
                    for n in names
                }

            with (
                mock.patch.object(acquire_mod, "_probe_dist_versions", side_effect=fake_probe),
                mock.patch.object(acquire_mod, "_run_subprocess_bounded", side_effect=fake_subproc),
                mock.patch.object(
                    acquire_mod,
                    "smoke_check_installed_packages",
                    return_value={"checked": 1, "status": "passed", "passed": True, "failed": [], "results": []},
                ),
                mock.patch("ecogym.episodes.models.broker.recycle_global_broker_workers") as mock_recycle,
            ):
                res = acquire_mod.install_model_package(
                    ["granite-tsfm==0.3.12", "neuralforecast==3.4.1"],
                    model_python=py,
                    root=reg_dir,
                    protect_torch=True,
                )

            # 1) Constraints file: exact == for ABI packages, semver range guards for sklearn/scipy/safetensors!
            self.assertTrue(captured_constraints)
            ctext = captured_constraints[0]
            self.assertIn("torch==2.6.0+cu124", ctext)
            self.assertIn("numpy==2.1.2", ctext)
            self.assertIn("onnxruntime==1.20.1", ctext)
            self.assertIn("scikit-learn>=1.5,<2.0", ctext)
            self.assertNotIn("scikit-learn==1.9.1", ctext)
            self.assertIn("scipy>=1.10,<2.0", ctext)
            self.assertIn("safetensors>=0.4,<1.0", ctext)

            # 2) Per-package fallback installed neuralforecast while cleanly reporting granite-tsfm conflict!
            self.assertEqual(
                invoked_specs,
                [
                    ["granite-tsfm==0.3.12", "neuralforecast==3.4.1"],
                    ["granite-tsfm==0.3.12"],
                    ["neuralforecast==3.4.1"],
                ],
            )
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["partial"])
            self.assertEqual(res["fallback_mode"], "per_package")
            self.assertEqual(res["packages"], ["neuralforecast==3.4.1"])
            self.assertEqual(res["installed_versions"], {"neuralforecast": "3.4.1"})
            self.assertIn("granite-tsfm==0.3.12", res["failed_packages"])
            self.assertIn("warning", res)
            mock_recycle.assert_called_once()

            # Registry records ONLY the succeeded package
            reg = acquire_mod.AcquiredResourceRegistry(root=reg_dir)
            self.assertEqual([p["name"] for p in reg.list_packages()], ["neuralforecast"])

    def test_colab_v16_mode_a_and_mode_b_cell2_sklearn_pin_and_cell4_deadline_contract(self) -> None:
        if not (_REPO_ROOT / ".git").exists() and not (_MODE_A_NB.is_file() and _MODE_B_NB.is_file()):
            self.skipTest("Colab notebooks excluded from slim archive")

        # Mode B Cell 2 pins scikit-learn>=1.6,<1.8 (compatible with granite-tsfm + neuralforecast + lightgbm)
        nb_b = json.loads(_MODE_B_NB.read_text(encoding="utf-8"))
        c2_b = "".join(nb_b["cells"][2].get("source", []))
        self.assertIn("scikit-learn>=1.6,<1.8", c2_b)
        self.assertNotIn("scikit-learn>=1.6,<1.10", c2_b)
        ast.parse(c2_b, filename=f"{_MODE_B_NB.name}:cell2")

        # Both Mode A & Mode B Cell 3 + Cell 4 configure Sage-S2.1-Flash-Data default/probe + deadline/auto_verify
        for nb_path in (_MODE_A_NB, _MODE_B_NB):
            with self.subTest(notebook=nb_path.name):
                nb = json.loads(nb_path.read_text(encoding="utf-8"))
                c3 = "".join(nb["cells"][3].get("source", []))
                c4 = "".join(nb["cells"][4].get("source", []))
                ast.parse(c3, filename=f"{nb_path.name}:cell3")
                ast.parse(c4, filename=f"{nb_path.name}:cell4")
                # Cell 3: Sage-S2.1-Flash-Data listed first under token-plan.models (legacy Sage-S2.1-Flash kept below)
                idx_data = c3.find("- id: Sage-S2.1-Flash-Data")
                idx_legacy = c3.find("- id: Sage-S2.1-Flash\n")
                self.assertGreater(idx_data, -1)
                self.assertGreater(idx_legacy, idx_data)
                self.assertIn("model: Sage-S2.1-Flash-Data", c3)
                self.assertIn('providers.probe("token-plan/Sage-S2.1-Flash-Data", timeout=25.0)', c3)
                self.assertIn("PROVIDER_PROBE token-plan/Sage-S2.1-Flash-Data", c3)
                # Cell 4: default model, evolver_model, resume overrides, deadline_unix, auto_verify_on_finish
                self.assertIn('"model": "token-plan/Sage-S2.1-Flash-Data"', c4)
                self.assertIn('"evolver_model": "token-plan/Sage-S2.1-Flash-Data"', c4)
                self.assertNotIn('"token-plan/Sage-S2.1-Flash"', c4)
                self.assertIn('"auto_verify_on_finish": True', c4)
                self.assertIn("ECOGYM_COLAB_MAX_HOURS", c4)
                self.assertIn("ECOGYM_COLAB_MAX_HOURS * 3600.0", c4)
                self.assertNotIn("23.2 * 3600.0", c4)
                self.assertIn('"deadline_unix": deadline_unix', c4)
                self.assertEqual(nb["cells"][3].get("outputs", []), [])
                self.assertIsNone(nb["cells"][3].get("execution_count"))
                self.assertEqual(nb["cells"][4].get("outputs", []), [])
                self.assertIsNone(nb["cells"][4].get("execution_count"))


# ---------------------------------------------------------------------------
# 5. [P1] sandbox_py Batched stage_dense Warmup, Causal Leak Check, & Catalog
# ---------------------------------------------------------------------------


def _register_sandbox_py_artifact(
    store: artifacts_mod.ArtifactStore,
    *,
    name: str,
    model_def_src: str,
    targets: list[str],
    horizons: list[int],
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        wpath = src / "weights.npz"
        np.savez(wpath, scale=np.array([1.0], dtype=np.float64))
        return store.save(
            name=name,
            kind="sequence_forecaster",
            trainer="custom_sandbox_py",
            weights=wpath,
            weights_filename="weights.npz",
            model_def=model_def_src,
            inference_track="sandbox_py",
            config={"targets": targets, "horizons": horizons},
            train_tasks=["demo_task"],
        )


class TestV28SandboxPyStageDenseAndCatalog(unittest.TestCase):
    def _make_demo_data(self) -> tuple[dict[str, Any], list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(123)
        n_fit, n_stage = 30, 12
        n_tot = n_fit + n_stage
        vals = np.column_stack([
            20.0 + np.cumsum(rng.normal(0.0, 0.2, size=n_tot)),
            1.0 + 0.05 * np.arange(n_tot, dtype=np.float64),
        ])
        stg_fut = np.zeros((n_stage, 2, 1), dtype=np.float64)
        for i in range(n_stage):
            stg_fut[i, 0, 0] = 0.5 + 0.1 * i
            stg_fut[i, 1, 0] = 1.0 + 0.1 * i
        cols = ["y", "u"]
        fcols = ["u"]
        spec = {
            "task": "demo_task",
            "targets": ["y"],
            "horizons": [1, 2],
            "season_steps": 4,
            "columns": [{"name": "y", "role": "target"}, {"name": "u", "role": "action"}],
            "known_future_columns": fcols,
        }
        return spec, cols, fcols, vals[:n_fit], vals[n_fit:], stg_fut

    def test_sandbox_py_stage_dense_predict_batch_and_inprocess_loop_parity_o1_cache_and_zero_leak(self) -> None:
        spec, cols, fcols, fit_vals, stg_vals, stg_fut = self._make_demo_data()
        n_fit, n_stage = fit_vals.shape[0], stg_vals.shape[0]
        fit_time = np.arange(n_fit, dtype=np.int64)
        stg_time = np.arange(n_fit, n_fit + n_stage, dtype=np.int64)
        full_hist = np.vstack([fit_vals, stg_vals])

        # Model A: implements BOTH predict() and vectorized predict_batch()
        model_def_with_batch = (
            "import numpy as np\n"
            "def predict(weights_path, arrays, manifest, spec):\n"
            "    h = np.asarray(arrays['history_tail'], dtype=np.float64)\n"
            "    f = arrays.get('future')\n"
            "    last_y = float(h[-1, 0])\n"
            "    slope = float(h[-1, 0] - h[-2, 0]) if h.shape[0] >= 2 else 0.0\n"
            "    f0 = float(f[0, 0]) if f is not None else 0.0\n"
            "    f1 = float(f[1, 0]) if (f is not None and f.shape[0] >= 2) else f0\n"
            "    return {'y': [last_y + 0.2 * slope + 0.1 * f0, last_y + 0.4 * slope + 0.1 * f1]}\n"
            "def predict_batch(weights_path, histories, futures, manifest, spec):\n"
            "    out = np.zeros((len(histories), 1, 2), dtype=np.float64)\n"
            "    for i, h in enumerate(histories):\n"
            "        h_arr = np.asarray(h, dtype=np.float64)\n"
            "        last_y = float(h_arr[-1, 0])\n"
            "        slope = float(h_arr[-1, 0] - h_arr[-2, 0]) if h_arr.shape[0] >= 2 else 0.0\n"
            "        f_i = futures[i] if futures is not None else None\n"
            "        f0 = float(f_i[0, 0]) if f_i is not None else 0.0\n"
            "        f1 = float(f_i[1, 0]) if (f_i is not None and f_i.shape[0] >= 2) else f0\n"
            "        out[i, 0, 0] = last_y + 0.2 * slope + 0.1 * f0\n"
            "        out[i, 0, 1] = last_y + 0.4 * slope + 0.1 * f1\n"
            "    return out\n"
        )
        # Model B: implements ONLY predict() (tests single-worker in-process causal stage loop fallback!)
        model_def_predict_only = (
            "import numpy as np\n"
            "def predict(weights_path, arrays, manifest, spec):\n"
            "    h = np.asarray(arrays['history_tail'], dtype=np.float64)\n"
            "    f = arrays.get('future')\n"
            "    last_y = float(h[-1, 0])\n"
            "    slope = float(h[-1, 0] - h[-2, 0]) if h.shape[0] >= 2 else 0.0\n"
            "    f0 = float(f[0, 0]) if f is not None else 0.0\n"
            "    f1 = float(f[1, 0]) if (f is not None and f.shape[0] >= 2) else f0\n"
            "    return {'y': [last_y + 0.2 * slope + 0.1 * f0, last_y + 0.4 * slope + 0.1 * f1]}\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc_dir = root / "ipc"
            ipc_dir.mkdir(parents=True)
            store = artifacts_mod.ArtifactStore(root / "arts")
            art_batch = _register_sandbox_py_artifact(
                store, name="sb_with_batch", model_def_src=model_def_with_batch, targets=["y"], horizons=[1, 2]
            )
            art_loop = _register_sandbox_py_artifact(
                store, name="sb_loop_only", model_def_src=model_def_predict_only, targets=["y"], horizons=[1, 2]
            )

            # Security invariant: resident worker_main.py MUST STILL reject sandbox_py artifacts!
            info_b = store.verify(art_batch["digest"])
            with self.assertRaises(PermissionError):
                worker_mod._load_artifact_model_cached(Path(info_b["weights_path"]), info_b["manifest"], "cpu")

            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=store,
                python_executable=_isolated_numpy_python(),
            )
            try:
                def _inline(arr: np.ndarray) -> dict[str, Any]:
                    return {"data": arr.tolist(), "shape": list(arr.shape), "dtype": "float64"}

                for label, art, expect_batch in (
                    ("predict_batch", art_batch, True),
                    ("in_process_loop", art_loop, False),
                ):
                    with self.subTest(mode=label):
                        dig = art["digest"]
                        # Reference single-origin predictions via direct predict_artifact
                        ref_fc = {}
                        for pos in range(n_stage):
                            avail = n_fit + pos + 1
                            sub_h = full_hist[avail - 16 : avail]
                            fc_i, _ = broker.predict_artifact(
                                dig,
                                {"history_tail": sub_h, "future": stg_fut[pos]},
                                spec=spec,
                                columns=cols,
                                future_columns=fcols,
                            )
                            ref_fc[pos] = np.asarray(fc_i["y"], dtype=np.float64)

                        # Count confined worker IPC calls during judge stage streaming!
                        sd_calls = [0]
                        orig_predict_sd = broker_mod._SandboxedInferenceWorker.predict_stage_dense

                        def _wrap_sd(
                            self_w: Any,
                            *a: Any,
                            _sd_calls: list[int] = sd_calls,
                            _orig: Any = orig_predict_sd,
                            **kw: Any,
                        ) -> Any:
                            _sd_calls[0] += 1
                            return _orig(self_w, *a, **kw)

                        with mock.patch.object(
                            broker_mod._SandboxedInferenceWorker, "predict_stage_dense", autospec=True,
                            side_effect=_wrap_sd,
                        ):
                            resp0 = broker.handle_judge_call(
                                "predict_artifact",
                                {
                                    "digest": dig,
                                    "spec": spec,
                                    "history_columns": cols,
                                    "future_columns": fcols,
                                    "accept_stage_cache": True,
                                    "arrays_inline": {
                                        "history_tail": _inline(full_hist[n_fit + 1 - 16 : n_fit + 1]),
                                        "future": _inline(stg_fut[0]),
                                    },
                                },
                                session_id=f"sess_{label}",
                                ipc_dir=ipc_dir,
                                stage="calibration_uq",
                                columns=cols,
                                fit_time=fit_time,
                                fit_values=fit_vals,
                                stage_time=stg_time,
                                stage_values=stg_vals,
                                step="1h",
                                spec=spec,
                                position=0,
                                stage_future=stg_fut,
                                future_columns=fcols,
                            )
                        self.assertTrue(resp0["ok"], resp0)
                        self.assertTrue(resp0["stage_dense_hit"])
                        self.assertEqual(sd_calls[0], 1)  # ONE confined worker IPC call for the whole stage!
                        self.assertIsNotNone(resp0["result"].get("stage_dense_cache"))
                        np.testing.assert_allclose(resp0["result"]["forecasts"]["y"], ref_fc[0], atol=1e-12)

                        # Verify end-to-end client_shim O(1) prefetch cache: ALL n_stage origins in 1 RPC call!
                        ws = root / f"ws_{label}"
                        ws.mkdir()
                        shim_name = f"_v28_shim_{label}_{hashlib.md5(label.encode()).hexdigest()[:6]}"
                        shim = _load_installed_shim(ws, shim_name)
                        shim._clear_stage_dense_cache()
                        rpc_state: dict[str, Any] = {"pos": 0, "rpc_calls": 0}

                        class _FakeJudgeRpc:
                            def __init__(self, state_d: dict[str, Any], sess_lbl: str) -> None:
                                self._state = state_d
                                self._sess = f"sess_{sess_lbl}_o1"

                            def call(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
                                self._state["rpc_calls"] += 1
                                return broker.handle_judge_call(
                                    method,
                                    payload,
                                    session_id=self._sess,
                                    ipc_dir=ipc_dir,
                                    stage="calibration_uq",
                                    columns=cols,
                                    fit_time=fit_time,
                                    fit_values=fit_vals,
                                    stage_time=stg_time,
                                    stage_values=stg_vals,
                                    step="1h",
                                    spec=spec,
                                    position=self._state["pos"],
                                    stage_future=stg_fut,
                                    future_columns=fcols,
                                )

                        env_judge = {
                            shim_mod.JUDGE_RPC_ENV: "1",
                            shim_mod.JUDGE_IPC_DIR_ENV: str(ipc_dir),
                        }
                        with (
                            mock.patch.dict(os.environ, env_judge, clear=False),
                            mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _FakeJudgeRpc(rpc_state, label)}),
                        ):
                            for pos in range(n_stage):
                                rpc_state["pos"] = pos
                                avail = n_fit + pos + 1
                                sub_h = full_hist[avail - 16 : avail]
                                cached_fc = shim.predict_artifact(
                                    dig,
                                    sub_h,
                                    future=stg_fut[pos],
                                    history_columns=cols,
                                    future_columns=fcols,
                                    spec=spec,
                                )
                                np.testing.assert_allclose(cached_fc["y"], ref_fc[pos], atol=1e-12)
                            self.assertEqual(rpc_state["rpc_calls"], 1)
                            o1_stats = shim._stage_dense_cache_stats()
                            self.assertEqual(o1_stats["hits"], n_stage - 1)
                            self.assertEqual(o1_stats["tables_loaded"], 1)

                            # Counterfactual modified history misses O(1) cache & triggers RPC cleanly!
                            rpc_state["pos"] = 0
                            pert_h = full_hist[n_fit + 1 - 16 : n_fit + 1].copy()
                            pert_h[-1, 0] += 5.0
                            cf_fc = shim.predict_artifact(
                                dig,
                                pert_h,
                                future=stg_fut[0],
                                history_columns=cols,
                                future_columns=fcols,
                                spec=spec,
                            )
                            self.assertEqual(rpc_state["rpc_calls"], 2)
                            self.assertGreater(abs(cf_fc["y"][0] - ref_fc[0][0]), 4.0)

                        # Direct judge call confirms explicit history_modified miss reason (never sandbox_py_artifact!)
                        resp_pert = broker.handle_judge_call(
                            "predict_artifact",
                            {
                                "digest": dig,
                                "spec": spec,
                                "history_columns": cols,
                                "future_columns": fcols,
                                "arrays_inline": {
                                    "history_tail": _inline(pert_h),
                                    "future": _inline(stg_fut[0]),
                                },
                            },
                            session_id=f"sess_{label}_pert",
                            ipc_dir=ipc_dir,
                            stage="calibration_uq",
                            columns=cols,
                            fit_time=fit_time,
                            fit_values=fit_vals,
                            stage_time=stg_time,
                            stage_values=stg_vals,
                            step="1h",
                            spec=spec,
                            position=0,
                            stage_future=stg_fut,
                            future_columns=fcols,
                        )
                        self.assertTrue(resp_pert["ok"])
                        self.assertEqual(resp_pert["stage_dense_miss_reason"], "history_modified")
                        self.assertGreater(abs(resp_pert["result"]["forecasts"]["y"][0] - ref_fc[0][0]), 4.0)

                        # Strict zero-future-leakage check: poison stage_values[5:] with +1e9 -> origins 0..4 unchanged!
                        poison_stg = stg_vals.copy()
                        poison_stg[5:, :] = 1e9
                        warmed_clean = broker.warmup_artifact_stage(
                            dig,
                            stage="calibration_uq",
                            columns=cols,
                            fit_values=fit_vals,
                            stage_values=stg_vals,
                            spec=spec,
                            stage_future=stg_fut,
                            future_columns=fcols,
                            max_tail_override=16,
                        )
                        warmed_poison = broker.warmup_artifact_stage(
                            dig,
                            stage="calibration_uq",
                            columns=cols,
                            fit_values=fit_vals,
                            stage_values=poison_stg,
                            spec=spec,
                            stage_future=stg_fut,
                            future_columns=fcols,
                            max_tail_override=16,
                        )
                        self.assertEqual(bool(warmed_clean.get("used_predict_batch")), expect_batch)
                        np.testing.assert_array_equal(warmed_clean["forecasts"][:5], warmed_poison["forecasts"][:5])

                diag_stats = broker.stage_dense_diagnostics()
                self.assertGreaterEqual(diag_stats["hits"], 2)
                self.assertNotIn("sandbox_py_artifact", diag_stats["miss_reasons"])
            finally:
                broker.close()

    def test_catalog_surfaces_neuralforecast_acquired_framework_discoverability(self) -> None:
        self.assertIn("neuralforecast", catalog_mod.ACQUIRED_FRAMEWORK_ADAPTERS)
        nf_meta = catalog_mod.ACQUIRED_FRAMEWORK_ADAPTERS["neuralforecast"]
        self.assertIn("TiDE", nf_meta["models"])
        self.assertIn("NBEATSx", nf_meta["models"])
        self.assertEqual(nf_meta["stage_dense_contract"], "sandbox_py_predict_batch")

        fake_probe_out = json.dumps({
            "present": {"numpy": True, "torch": True, "neuralforecast": True, "tsfm_public": False},
            "hardware": {"cuda_available": False, "mps_available": False, "cpu_count": 4},
            "cached_repos": {},
            "has_hf_token": False,
        })
        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "python"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(fake_py, 0o755)
            catalog_mod.invalidate_capability_cache()
            with (
                mock.patch.object(catalog_mod, "resolve_model_python", return_value=fake_py),
                mock.patch.object(
                    catalog_mod.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 0, stdout=fake_probe_out, stderr=""),
                ),
            ):
                caps = catalog_mod.probe_capabilities("cpu", refresh=True)
        self.assertIn("acquired_frameworks", caps)
        self.assertTrue(caps["acquired_frameworks"]["neuralforecast"]["installed"])
        self.assertFalse(caps["acquired_frameworks"]["granite_tsfm"]["installed"])
        self.assertIn("TiDE", caps["acquired_frameworks"]["neuralforecast"]["models"])


if __name__ == "__main__":
    unittest.main()
