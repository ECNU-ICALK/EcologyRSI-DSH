"""V35 WS-3 regression tests for inner-loop gate parity, walk_forward/cache integrity,
post-ratchet outcome.py SSoT, gateway isolation, telemetry parity, workspace & export fixes.

Covers every WS-3 finding (H3, H4, H6, H7, H8, M11, L2, M1-M5):
1. Inner<->Outer probe parity (`episodes/tools.py` vs `evaluation/gates.py`):
   - Strict mode (`min_probe_pass_rate=None`) preserved (never coerced to `0.0`);
   - Calibrated active-control ratchet cap (`CALIBRATED_PROBE_RATCHET_CAP = 0.90`);
   - `cand_ac_zero_collapse` enforced before `recovering_start` / `start_pr is None` / `start_pr == 0` early returns;
   - `_observed_sign_from_probe` reads `active_median_delta` before `median_delta`.
2. Clean `walk_forward_selection` & `_local_cache` probe integrity (`episodes/tools.py`):
   - `_assess_pre_fold_degeneracy`: continuous N_eff / finite non-degenerate target-variance fold weighting
     strictly inside current fold boundaries, respecting legitimate zero-valued targets, retiring `abs(obs)>1e-12`,
     cross-stage `time < ep_min_t` scan, and `-0.25` escape hatch;
   - `_selection()` `need_probe_check` uses actual continuous fold weights (not hardcoded `0.5/0.5`);
   - `submit(n=24)` after `evaluate_local(n=10)` on the same digest never leaves `candidate_probes=None`
     or unlocks `probes_ok_for_relax=True` without verified `n=24` probes;
   - `active_control_probe_fix` enforces `start_below_target_bar` and bounded `wf_delta >= -0.005`.
3. Post-ratchet `outcome.py` SSoT (`episodes/outcome.py`, `episodes/runner.py`, `episodes/tools.py`):
   - `0.45*B` combined hard-stall + slow-stream rule lives in `outcome.py:is_provider_starved` SSoT;
   - `runner.py` evaluates starvation & `classify_episode_outcome()` strictly AFTER `auto_workspace_ratchet`
     and `upgrade_ratchet_eval` (winning workspace ratchets are never poisoned; failed n=24 downgrades recompute);
   - SSE graceful-stop abort caught after >=1 exploratory non-passing `evaluate_local` with starvation;
   - Unified `keep_start` zero-eval thresholds across `tools.py` and `runner.py` + midpoint checkpoint rollback.
4. Gateway SSE / loop-breaker / subagent isolation & telemetry/workspace/export parity:
   - SSE graceful stop never calls `t_breaker.observe()` or wipes `_ToolLoopBreaker` streaks;
   - Subagent SSE aborts isolated from main `failed`/`failing`/`stalled_seconds` and main SSE retry allowance;
   - Compaction-resilient thread identification preserves main identity when `first_user` changes;
   - `_ToolLoopBreaker` Turn-2 poll streak has no off-by-one reset;
   - All 8 V33 telemetry fields present in `agent.Session`, `SESSION_TELEMETRY_KEYS`, and `runner.py` `stats_payload`;
   - `workspace.py` wires `past_missing_share` / `diagnostic_hint` into `data/profile.md` & fixes 4-key README;
   - `export.py:_episode_meta` `accepted_submissions` counts `local_selection.passed == True`.
"""

from __future__ import annotations

import contextlib
import http.client
import http.server
import itertools
import json
import os
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes import agent as agent_mod
from ecogym.episodes import gateway as gateway_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.agent import SESSION_TELEMETRY_KEYS, Session, run_agent, session_telemetry_dict
from ecogym.episodes.export import _episode_meta
from ecogym.episodes.gateway import (
    MAX_SSE_DEGENERATE_RECOVERY_RETRIES,
    Gateway,
    _ToolLoopBreaker,
)
from ecogym.episodes.judge import PRE_LOCAL_STAGE, Limits, ProbeScenario, Run
from ecogym.episodes.outcome import (
    PROVIDER_STARVED_COMBINED_LOSS_SHARE,
    classify_episode_outcome,
    combined_provider_loss,
    is_provider_starved,
)
from ecogym.episodes.runner import (
    EpisodeConfig,
    _make_budget_hint_callback,
    _provider_starved,
    run_episode,
)
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import (
    KEEP_START_ZERO_EVAL_FLOOR,
    LOCAL_EVAL_PROBE_SAMPLE_SIZE,
    PRE_NEFF_FLOOR_CAP,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    _assess_pre_fold_degeneracy,
    _observed_sign_from_probe,
    apply_probe_non_regression_guard,
    keep_start_zero_eval_floor,
    summarize_local_probes,
    walk_forward_selection,
)
from ecogym.episodes.workspace import LOCAL_STAGE, export_visible
from ecogym.evaluation.gates import CALIBRATED_PROBE_RATCHET_CAP
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evaluation.suite import evaluate_probe_gate
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_block_eval(
    block_errors: list[float],
    *,
    stage_name: str = LOCAL_STAGE,
    origins_per_block: int = 8,
    horizons: tuple[int, ...] = (1,),
    targets: tuple[str, ...] = ("signal_a",),
) -> Evaluation:
    n_blocks = len(block_errors)
    n_orig = n_blocks * origins_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), origins_per_block)
    times = np.arange(n_orig, dtype=np.int64)
    cells = tuple(Cell(t, h) for t in targets for h in horizons)
    n_cells = len(cells)
    baseline = np.zeros((n_cells, n_orig), dtype=np.float64)
    observed = np.ones((n_cells, n_orig), dtype=np.float64)
    err_arr = np.repeat(np.asarray(block_errors, dtype=np.float64), origins_per_block)
    predicted = np.vstack([observed[0] - err_arr for _ in range(n_cells)])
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
    return Evaluation(Genome("v35-synth"), stage, predicted, np.zeros(n_cells, dtype=np.int64))


def _make_segmented_eval(
    *,
    n_active_segs: int,
    n_dead_segs: int = 0,
    err: float = 0.80,
    origins_per_seg: int = 6,
    stage_name: str = PRE_LOCAL_STAGE,
    obs_val: float = 1.0,
    base_val: float = 0.0,
    prior_frame_segs: int = 0,
) -> Evaluation:
    total_segs = n_active_segs + n_dead_segs
    n_orig = total_segs * origins_per_seg
    cells = (Cell("target_y", 1),)
    blocks = np.repeat(np.arange(total_segs, dtype=np.int64), origins_per_seg)
    pre_seg_ids = np.repeat(np.arange(100, 100 + total_segs, dtype=np.int64), origins_per_seg)
    pf_rows = prior_frame_segs * origins_per_seg
    pf_seg_ids = (
        np.repeat(np.arange(prior_frame_segs, dtype=np.int64), origins_per_seg)
        if prior_frame_segs > 0
        else np.empty(0, dtype=np.int64)
    )
    frame_seg = np.concatenate([pf_seg_ids, pre_seg_ids])
    total_rows = pf_rows + n_orig
    frame_ep = np.zeros(total_rows, dtype=np.int64)
    frame_time = np.arange(total_rows, dtype=np.int64)
    frame_y = np.full(total_rows, obs_val, dtype=np.float64)

    observed = np.zeros((1, n_orig), dtype=np.float64)
    baseline = np.zeros((1, n_orig), dtype=np.float64)
    predicted = np.zeros((1, n_orig), dtype=np.float64)
    for s in range(total_segs):
        sl = slice(s * origins_per_seg, (s + 1) * origins_per_seg)
        if s < n_active_segs:
            observed[0, sl] = obs_val
            baseline[0, sl] = base_val
            predicted[0, sl] = obs_val - err
        else:
            observed[0, sl] = 5.0
            baseline[0, sl] = 5.0
            predicted[0, sl] = 5.0

    frame = SimpleNamespace(
        step="1d",
        episode=frame_ep,
        time=frame_time,
        segment_id=frame_seg,
        columns={"target_y": frame_y},
    )
    rows = np.arange(pf_rows, total_rows, dtype=np.int64)
    origins = SimpleNamespace(size=n_orig, time=frame_time[rows], _frame=frame, _rows=rows)
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=observed,
        baseline=baseline,
        blocks=blocks,
        scales=np.ones(1, dtype=np.float64),
        weights=np.ones(1, dtype=np.float64),
    )
    return Evaluation(Genome("v35-seg"), stage, predicted, np.zeros(1, dtype=np.int64))


def _make_probe_summary(
    *,
    passed: int,
    total: int,
    ac_passed: int | None = None,
    ac_total: int | None = None,
    inv_passed: int | None = None,
    inv_total: int | None = None,
    sample_size: int = 24,
    status: str | None = None,
) -> dict[str, Any]:
    failed = max(0, total - passed)
    eff_status = status or ("passed" if failed == 0 else "failed")
    pr = None if eff_status in ("error", "skipped_low_budget") else round(float(passed) / float(total), 4)
    out: dict[str, Any] = {
        "status": eff_status,
        "evaluated": total if eff_status != "skipped_low_budget" else 0,
        "passed": passed,
        "failed": failed,
        "total": total,
        "pass_rate": pr,
        "all_passed": (failed == 0) if pr is not None else False,
        "sample_size": sample_size,
        "failed_probes": [],
    }
    if ac_total is not None and ac_passed is not None:
        out["active_control_passed"] = ac_passed
        out["active_control_total"] = ac_total
        out["active_control_pass_rate"] = round(float(ac_passed) / float(ac_total), 4) if ac_total > 0 else None
    if inv_total is not None and inv_passed is not None:
        out["invariance_passed"] = inv_passed
        out["invariance_total"] = inv_total
        out["invariance_pass_rate"] = round(float(inv_passed) / float(inv_total), 4) if inv_total > 0 else None
    return out


def _post_raw(port: int, path: str, payload: dict[str, Any], token: str) -> tuple[int, bytes]:
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            },
        )
        resp = conn.getresponse()
        raw = b""
        with contextlib.suppress(http.client.IncompleteRead, OSError):
            raw = resp.read()
        return resp.status, raw
    finally:
        conn.close()


def _bash_reply(cmd: str, call_id: str = "tc1") -> dict[str, Any]:
    return {
        "message": {
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
                }
            ]
        }
    }


def _poll_req(cmd: str, output: str, call_id: str = "tc1") -> dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": "run"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": output},
        ]
    }


# ---------------------------------------------------------------------------
# 1. Inner <-> Outer Probe Parity (H3 & C5 consumer seam)
# ---------------------------------------------------------------------------


class TestV35InnerOuterProbeParity(unittest.TestCase):
    def test_strict_mode_min_probe_pass_rate_none_never_coerced_to_zero(self) -> None:
        sel = {"policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed"}
        start_p = _make_probe_summary(passed=10, total=10, ac_passed=10, ac_total=10)
        cand_90 = _make_probe_summary(passed=9, total=10, ac_passed=9, ac_total=10)

        # Strict mode (min_probe_pass_rate=None): 1.0 -> 0.9 MUST fail with required=1.0, matching outer gates.py!
        outer_strict = evaluate_probe_gate(
            {"local": {"probe_status": "failed", "probe_pass_rate": 0.9, "probe_passed": False}},
            SimpleNamespace(require_probes=True, min_probe_pass_rate=None, probe_regression_tol=0.15),
            incumbent_pass_rate=1.0,
        )
        self.assertFalse(outer_strict.passed)
        self.assertEqual(outer_strict.mode, "strict")
        self.assertAlmostEqual(outer_strict.required_pass_rate or 0.0, 1.0, places=4)

        inner_strict, warn = apply_probe_non_regression_guard(
            sel, cand_90, start_p, require_probes=True, min_probe_pass_rate=None
        )
        self.assertFalse(inner_strict["passed"], inner_strict)
        self.assertAlmostEqual(inner_strict["required_probe_pass_rate"], 1.0, places=4)
        self.assertIsNotNone(warn)

        # Strict mode Site A: start_pr=0.0 -> cand_pr=0.50 (ac=2/5) MUST fail with required=1.0!
        start_0 = _make_probe_summary(passed=0, total=10, ac_passed=0, ac_total=5)
        cand_50 = _make_probe_summary(passed=5, total=10, ac_passed=2, ac_total=5)
        outer_0_to_50 = evaluate_probe_gate(
            {
                "local": {
                    "probe_status": "failed",
                    "probe_pass_rate": 0.50,
                    "probe_passed": False,
                    "active_control_total": 5,
                    "active_control_passed": 2,
                    "active_control_pass_rate": 0.40,
                }
            },
            SimpleNamespace(require_probes=True, min_probe_pass_rate=None, probe_regression_tol=0.15),
            incumbent_pass_rate=0.0,
        )
        self.assertFalse(outer_0_to_50.passed)
        self.assertEqual(outer_0_to_50.mode, "strict")
        self.assertAlmostEqual(outer_0_to_50.required_pass_rate or 0.0, 1.0, places=4)

        inner_0_to_50, warn_0 = apply_probe_non_regression_guard(
            sel, cand_50, start_0, require_probes=True, min_probe_pass_rate=None
        )
        self.assertFalse(inner_0_to_50["passed"], inner_0_to_50)
        self.assertAlmostEqual(inner_0_to_50["required_probe_pass_rate"], 1.0, places=4)
        self.assertIsNotNone(warn_0)

        # Strict mode Site B: start_pr=0.50 -> cand_pr=0.70 (ac=4/5) MUST NOT downgrade strict mode to required=0.5!
        start_50 = _make_probe_summary(passed=5, total=10, ac_passed=2, ac_total=5)
        cand_70 = _make_probe_summary(passed=7, total=10, ac_passed=4, ac_total=5)
        outer_50_to_70 = evaluate_probe_gate(
            {
                "local": {
                    "probe_status": "failed",
                    "probe_pass_rate": 0.70,
                    "probe_passed": False,
                    "active_control_total": 5,
                    "active_control_passed": 4,
                    "active_control_pass_rate": 0.80,
                }
            },
            SimpleNamespace(require_probes=True, min_probe_pass_rate=None, probe_regression_tol=0.15),
            incumbent_pass_rate=0.50,
        )
        self.assertFalse(outer_50_to_70.passed)
        self.assertEqual(outer_50_to_70.mode, "strict")
        self.assertAlmostEqual(outer_50_to_70.required_pass_rate or 0.0, 1.0, places=4)

        inner_50_to_70, warn_50 = apply_probe_non_regression_guard(
            sel, cand_70, start_50, require_probes=True, min_probe_pass_rate=None
        )
        self.assertFalse(inner_50_to_70["passed"], inner_50_to_70)
        self.assertAlmostEqual(inner_50_to_70["required_probe_pass_rate"], 1.0, places=4)
        self.assertIsNotNone(warn_50)

        # Strict mode: start_pr=0.0 + skipped_low_budget candidate MUST fail closed!
        cand_low_b = _make_probe_summary(passed=0, total=10, status="skipped_low_budget")
        inner_low_b, warn_lb = apply_probe_non_regression_guard(
            sel, cand_low_b, start_0, require_probes=True, min_probe_pass_rate=None
        )
        self.assertFalse(inner_low_b["passed"], inner_low_b)
        self.assertEqual(inner_low_b["reason"], "probe_unverified_low_budget")
        self.assertIsNotNone(warn_lb)

        # Contrast: strict mode accepts 0.0 -> 1.0, and calibrated mode (0.70) accepts 1.0 -> 0.90 & 0.40 -> 0.45!
        cand_100 = _make_probe_summary(passed=10, total=10, ac_passed=5, ac_total=5)
        inner_0_to_100, _ = apply_probe_non_regression_guard(
            sel, cand_100, start_0, require_probes=True, min_probe_pass_rate=None
        )
        self.assertTrue(inner_0_to_100["passed"], inner_0_to_100)

        inner_cal, _ = apply_probe_non_regression_guard(
            sel, cand_90, start_p, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertTrue(inner_cal["passed"], inner_cal)

        start_40 = _make_probe_summary(passed=4, total=10, ac_passed=2, ac_total=5)
        cand_45 = _make_probe_summary(passed=9, total=20, ac_passed=3, ac_total=5)
        inner_cal_imp, _ = apply_probe_non_regression_guard(
            sel, cand_45, start_40, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertTrue(inner_cal_imp["passed"], inner_cal_imp)

    def test_calibrated_active_control_ratchet_cap_matches_outer_gate(self) -> None:
        self.assertAlmostEqual(CALIBRATED_PROBE_RATCHET_CAP, 0.90, places=4)
        sel = {"policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed"}
        start_p = _make_probe_summary(passed=10, total=10, ac_passed=10, ac_total=10)
        cand_90 = _make_probe_summary(passed=9, total=10, ac_passed=9, ac_total=10)
        cand_85 = _make_probe_summary(passed=17, total=20, ac_passed=17, ac_total=20)

        # Outer accepts 1.0 -> 0.90 at min_probe_pass_rate=0.70 (cap=0.90)
        outer = evaluate_probe_gate(
            {
                "local": {
                    "probe_status": "failed",
                    "probe_pass_rate": 0.90,
                    "probe_passed": False,
                    "active_control_total": 10,
                    "active_control_passed": 9,
                    "active_control_pass_rate": 0.90,
                }
            },
            SimpleNamespace(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02),
            incumbent_probes={
                "local": {
                    "probe_status": "passed",
                    "probe_pass_rate": 1.0,
                    "probe_passed": True,
                    "active_control_total": 10,
                    "active_control_passed": 10,
                    "active_control_pass_rate": 1.0,
                }
            },
        )
        self.assertTrue(outer.passed, outer)

        # Inner MUST also accept 1.0 -> 0.90 (required AC = min(1.0, 0.90) - 0.02 = 0.88)
        inner_90, _ = apply_probe_non_regression_guard(
            sel, cand_90, start_p, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertTrue(inner_90["passed"], inner_90)

        # 1.0 -> 0.85 (< 0.88) MUST still fail inner AC regression
        inner_85, _ = apply_probe_non_regression_guard(
            sel, cand_85, start_p, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertFalse(inner_85["passed"], inner_85)
        self.assertIn("probe_active_control_regression", inner_85["failed_gates"])
        self.assertAlmostEqual(inner_85["required_active_control_pass_rate"], 0.88, places=4)

        # Below cap (0.80 -> 0.75 < 0.78) still blocks
        start_80 = _make_probe_summary(passed=8, total=10, ac_passed=8, ac_total=10)
        cand_75 = _make_probe_summary(passed=15, total=20, ac_passed=15, ac_total=20)
        inner_75, _ = apply_probe_non_regression_guard(
            sel, cand_75, start_80, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertFalse(inner_75["passed"], inner_75)
        self.assertIn("probe_active_control_regression", inner_75["failed_gates"])
        self.assertAlmostEqual(inner_75["required_active_control_pass_rate"], 0.78, places=4)

    def test_zero_active_control_collapse_blocked_before_early_returns(self) -> None:
        # 5/5 invariance + 0/5 active control -> pass_rate=0.50, ac=0.00!
        cand_zero_ac = _make_probe_summary(
            passed=5, total=10, ac_passed=0, ac_total=5, inv_passed=5, inv_total=5
        )
        for label, sel, start_p, min_rate in (
            ("recover_invalid_start_cal", {"passed": True, "reason": "recover_invalid_start"}, None, 0.70),
            ("no_start_cal", {"passed": True, "reason": "no_start"}, None, 0.70),
            ("recover_invalid_start_strict", {"passed": True, "reason": "recover_invalid_start"}, None, None),
            ("start_none_cal", {"passed": True, "reason": "passed"}, None, 0.70),
            ("start_none_zero_floor", {"passed": True, "reason": "passed"}, None, 0.0),
            ("start_none_strict", {"passed": True, "reason": "passed"}, None, None),
            (
                "start_zero_strict",
                {"passed": True, "reason": "passed"},
                _make_probe_summary(passed=0, total=10, ac_passed=0, ac_total=5),
                None,
            ),
        ):
            with self.subTest(case=label):
                out, warn = apply_probe_non_regression_guard(
                    sel, cand_zero_ac, start_p, require_probes=True, min_probe_pass_rate=min_rate
                )
                self.assertFalse(out["passed"], (label, out))
                self.assertIn("probe_zero_task_collapse", out["failed_gates"], (label, out))
                if label == "start_zero_strict":
                    self.assertIn("probe_below_required_floor", out["failed_gates"], (label, out))
                    self.assertAlmostEqual(out["required_probe_pass_rate"], 1.0, places=4)
                else:
                    self.assertEqual(out["reason"], "probe_zero_task_collapse", (label, out))
                self.assertIsNotNone(warn)

    def test_observed_sign_from_probe_prefers_active_median_delta(self) -> None:
        # >50% zero-floor origins makes overall median_delta == 0.0 while active_median_delta == -0.35
        self.assertEqual(_observed_sign_from_probe({"median_delta": 0.0, "active_median_delta": -0.35}), -1)
        self.assertEqual(_observed_sign_from_probe({"median_delta": 0.0, "active_median_delta": 0.12}), 1)
        # Fallback to median_delta when active_median_delta is absent or NaN
        self.assertEqual(_observed_sign_from_probe({"median_delta": -0.25, "active_median_delta": float("nan")}), -1)
        self.assertEqual(_observed_sign_from_probe({"median_delta": 0.0}), 0)
        self.assertEqual(_observed_sign_from_probe({"mean_delta": 0.4}), 1)

        raw = {
            "summary": {"total": 1, "passed": 0, "failed": 1, "skipped": 0},
            "probes": [
                {
                    "name": "ctrl_to_y",
                    "column": "ctrl",
                    "target": "y",
                    "expected_sign": -1,
                    "status": "failed",
                    "passed": False,
                    "median_delta": 0.0,
                    "active_median_delta": 0.25,
                    "compliance_rate": 0.10,
                }
            ],
        }
        summ = summarize_local_probes(raw, sample_size=24)
        assert summ is not None
        self.assertEqual(summ["failed_probes"][0]["observed_sign"], 1)
        self.assertAlmostEqual(summ["failed_probes"][0]["active_median_delta"], 0.25, places=4)


# ---------------------------------------------------------------------------
# 2. Clean walk_forward_selection & _local_cache Probe Integrity (H4)
# ---------------------------------------------------------------------------


class TestV35WalkForwardAndLocalCacheIntegrity(unittest.TestCase):
    def test_pre_fold_neff_respects_zero_valued_targets_and_stays_strictly_in_fold(self) -> None:
        # 1) Legitimate zero-valued target (obs == 0.0 everywhere, base == 0.5 -> real innovation!)
        #    MUST be counted as 6 active units (not dropped by any abs(obs) > 1e-12 hack!)
        ev_zero_target = _make_segmented_eval(
            n_active_segs=6, n_dead_segs=0, obs_val=0.0, base_val=0.5, err=0.2, prior_frame_segs=1
        )
        info_zero = _assess_pre_fold_degeneracy(ev_zero_target)
        self.assertFalse(info_zero["degenerate"], info_zero)
        self.assertEqual(info_zero["min_target_units"], 6)
        self.assertIsNone(info_zero["min_target_fit_prefix_units"])  # no cross-stage time < ep_min_t scan!
        self.assertAlmostEqual(info_zero["pre_weight"], 0.5, places=4)
        self.assertAlmostEqual(info_zero["uq_weight"], 0.5, places=4)

        # 2) Flatlined non-zero dead segments (obs == base == 5.0) are excluded; continuous weights
        #    scale smoothly with N_eff without a binary cliff at 0.25 -> 0.50!
        weights: list[float] = []
        for k in range(1, 7):
            ev_k = _make_segmented_eval(n_active_segs=k, n_dead_segs=2, obs_val=1.0, base_val=0.0)
            inf_k = _assess_pre_fold_degeneracy(ev_k)
            self.assertEqual(inf_k["min_target_units"], k)
            weights.append(float(inf_k["pre_weight"]))
        # Strictly increasing smooth ramp: 1/12, 2/12, 3/12, 4/12, 5/12, 6/12
        for a, b in itertools.pairwise(weights):
            self.assertLess(a, b)
        self.assertAlmostEqual(weights[3], round(0.5 * 4 / 6, 4), places=4)  # 0.3333 (no 0.25 cliff!)
        self.assertAlmostEqual(weights[4], round(0.5 * 5 / 6, 4), places=4)  # 0.4167
        self.assertAlmostEqual(weights[5], 0.5000, places=4)

        # 3) -0.25 escape hatch is RETIRED: a -0.12 pre_fold collapse on 1-unit sparse pre is BLOCKED!
        s_uq = _make_block_eval([0.80] * 12, stage_name="calibration_uq")
        c_uq = _make_block_eval([0.74] * 12, stage_name="calibration_uq")
        s_pre = _make_segmented_eval(n_active_segs=1, n_dead_segs=4, err=0.80, origins_per_seg=12)
        c_pre = _make_segmented_eval(n_active_segs=1, n_dead_segs=4, err=0.92, origins_per_seg=12)  # pre_delta = -0.12
        p_ok = _make_probe_summary(passed=10, total=10, ac_passed=8, ac_total=8, inv_passed=2, inv_total=2)
        res = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre,
            start_pre=s_pre,
            candidate_probes=p_ok,
            start_probes=p_ok,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res["passed"], res)
        self.assertIn("pre_fold_regression", res["failed_gates"])
        self.assertGreaterEqual(res["effective_pre_floor"], -PRE_NEFF_FLOOR_CAP - 1e-9)

    def test_selection_need_probe_check_uses_actual_fold_weights_and_submit_24_never_relaxes_unverified(self) -> None:
        # Build EpisodeTools with a probed task and a sparse pre_fold (1 active segment -> uq_w=0.9167, pre_w=0.0833)
        base_bench = synthetic_bench(frame=synthetic_frame(days=40))
        probed_task = replace(
            synthetic_task(id="syn.v35_cache@1"),
            probes=(SimpleNamespace(name="u_to_y", column="u", target="y", delta=1.0, expected_sign=1),),
        )
        bench = Bench(probed_task, base_bench.frame, optimization=list(base_bench.frame.episode_ids))

        s_uq = _make_block_eval([0.80] * 12, stage_name=LOCAL_STAGE)
        c_uq = _make_block_eval([0.77] * 12, stage_name=LOCAL_STAGE)  # +0.03 uq_delta
        s_pre = _make_segmented_eval(n_active_segs=1, n_dead_segs=4, err=0.80, origins_per_seg=12)
        c_pre = _make_segmented_eval(n_active_segs=1, n_dead_segs=4, err=0.86, origins_per_seg=12)  # -0.06 pre_delta

        # Start probes weak (25%), n=10 optimistic (60% >= 50%), n=24 FAILS relaxation floor (40% < 50%)!
        # Note: 25% -> 40% is a strict improvement over start, so apply_probe_non_regression_guard alone would
        # pass via floor-inversion escape; ONLY verifying n=24 BEFORE walk_forward_selection prevents
        # probes_ok_for_relax=True from relaxing pre_fold!
        start_p = _make_probe_summary(passed=2, total=8, ac_passed=2, ac_total=8, sample_size=24)
        cand_p10 = _make_probe_summary(passed=6, total=10, ac_passed=6, ac_total=10, sample_size=10)
        cand_p24_bad = _make_probe_summary(passed=4, total=10, ac_passed=4, ac_total=10, sample_size=24)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ep"
            sub_dir = root / "work" / "submission"
            sub_dir.mkdir(parents=True)
            (sub_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            start_dir = Path(tmp) / "start"
            start_dir.mkdir(parents=True)
            (start_dir / "predictor.py").write_text("# start\n", encoding="utf-8")
            rt = Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=None, dsh=None)
            s_rep = {
                "stage": LOCAL_STAGE,
                "status": "ok",
                "origins": s_uq.stage.size,
                "score": s_uq.score(),
                "interval": [s_uq.score() - 0.01, s_uq.score() + 0.01],
                "coverage": 1.0,
                "cells": [],
                "fit_seconds": 0.1,
                "seconds": 0.2,
                "errors": [],
                "stderr": "",
            }
            c_uq_rep = {**s_rep, "score": c_uq.score()}
            c_pre_rep = {**s_rep, "stage": PRE_LOCAL_STAGE, "score": c_pre.score(), "origins": c_pre.stage.size}
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=rt,
                limits=Limits(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                start={
                    "digest": "s_dig",
                    "program": str(start_dir),
                    "healthy": True,
                    "local": tools_mod._summary(s_rep),
                    "report": s_rep,
                    "evaluation": s_uq,
                    "pre_evaluation": s_pre,
                    "probes": start_p,
                },
                programs=Path(tmp) / "progs",
                selection_policy=WALK_FORWARD_SELECTION,
                reuse_local=True,
                require_probes=True,
                min_probe_pass_rate=0.70,
            )

            probe_calls: list[int] = []

            def fake_plan(_b: Any, _s: str = LOCAL_STAGE, *, sample_size: int = 24) -> list[ProbeScenario]:
                return [ProbeScenario(ask=np.arange(int(sample_size), dtype=np.int64), stage_future=None)]

            def fake_judge(_b: Any, _p: Path, stage: str, _rt: Any, *, probe_scenarios: Any = None, **_kw: Any) -> Any:
                if stage == PRE_LOCAL_STAGE:
                    return c_pre_rep, c_pre
                if probe_scenarios:
                    runs = [
                        Run(
                            status="ok",
                            predicted=np.zeros((1, 1, int(sc.ask.size)), dtype=np.float64),
                            fit_seconds=0.1,
                            seconds=0.1,
                            errors=[],
                            stderr="",
                        )
                        for sc in probe_scenarios
                    ]
                    return c_uq_rep, c_uq, runs
                return c_uq_rep, c_uq

            def fake_run_probes(_b: Any, _p: Path, _rt: Any, *, sample_size: int = 24, **_kw: Any) -> dict[str, Any]:
                n = int(sample_size)
                probe_calls.append(n)
                return cand_p10 if n <= LOCAL_EVAL_PROBE_SAMPLE_SIZE else cand_p24_bad

            with (
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=((0, 10), s_pre.stage)),
                mock.patch.object(tools_mod, "plan_local_probe_scenarios", side_effect=fake_plan),
                mock.patch.object(tools_mod, "judge_program", side_effect=fake_judge),
                mock.patch.object(tools_mod, "run_local_counterfactual_probes", side_effect=fake_run_probes),
            ):
                # 1) evaluate_local(10) passes with optimistic 60% probes
                ev = tools.evaluate_local()
                self.assertEqual(probe_calls, [10])
                self.assertTrue(ev["local_selection"]["passed"], ev)

                # 2) submit(24) on SAME digest hits _local_cache, MUST verify n=24 probes BEFORE
                #    walk_forward_selection, denying probes_ok_for_relax (40% < 50%) -> BLOCKED!
                sub = tools.submit("same digest n=24 check")
                self.assertEqual(probe_calls, [10, 24])
                self.assertFalse(sub["replaces_start"], sub)
                self.assertIn("pre_fold_regression", sub["local_selection"]["failed_gates"])
                self.assertFalse(sub["local_selection"].get("pre_fold_degenerate_relaxed", False))

        # Direct walk_forward_selection(candidate_probes=None, require_probes=True) NEVER sets probes_ok_for_relax!
        res_unverified = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre,
            start_pre=s_pre,
            candidate_probes=None,
            start_probes=start_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_unverified["passed"], res_unverified)
        self.assertIn("pre_fold_regression", res_unverified["failed_gates"])

    def test_active_control_probe_fix_enforces_target_bar_and_bounded_wf_delta(self) -> None:
        s_uq = _make_block_eval([0.80] * 12, stage_name="calibration_uq")
        c_uq = _make_block_eval([0.797] * 12, stage_name="calibration_uq")  # +0.003 borderline
        s_pre = _make_segmented_eval(n_active_segs=2, n_dead_segs=4, err=0.80, origins_per_seg=12)
        c_pre_bad = _make_segmented_eval(n_active_segs=2, n_dead_segs=4, err=0.88, origins_per_seg=12)  # -0.08 pre

        # 1) Start already >= target bar (0.9286 >= 0.85) -> active_control_probe_fix MUST NOT fire!
        sp_high = _make_probe_summary(passed=13, total=14, ac_passed=13, ac_total=14)
        cp_100 = _make_probe_summary(passed=14, total=14, ac_passed=14, ac_total=14)
        c_uq_small = _make_block_eval([0.798] * 12, stage_name="calibration_uq")  # +0.002 < margin
        res_high = walk_forward_selection(
            c_uq_small,
            s_uq,
            candidate_pre=s_pre,
            start_pre=s_pre,
            candidate_probes=cp_100,
            start_probes=sp_high,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_high["passed"], res_high)
        self.assertNotIn("active_control_probe_fix", res_high)

        # 2) Even below target bar (11/14 -> 14/14), unchecked degradation on sparse pre
        #    (wf_delta = 0.8333*(0.003) + 0.1667*(-0.08) = -0.0108 < -0.005) MUST be blocked!
        sp_low = _make_probe_summary(passed=11, total=14, ac_passed=11, ac_total=14)
        res_unbounded = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre_bad,
            start_pre=s_pre,
            candidate_probes=cp_100,
            start_probes=sp_low,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_unbounded["passed"], res_unbounded)

    def test_selection_start_pre_broken_branch_forwards_has_task_probes(self) -> None:
        base_bench = synthetic_bench(frame=synthetic_frame(days=40))
        probed_task = replace(
            synthetic_task(id="syn.v35_start_pre_broken@1"),
            probes=(SimpleNamespace(name="u_to_y", column="u", target="y", delta=1.0, expected_sign=1),),
        )
        bench = Bench(probed_task, base_bench.frame, optimization=list(base_bench.frame.episode_ids))
        s_uq = _make_block_eval([0.80] * 12, stage_name=LOCAL_STAGE)
        c_uq = _make_block_eval([0.70] * 12, stage_name=LOCAL_STAGE)
        c_pre = _make_block_eval([0.70] * 12, stage_name=PRE_LOCAL_STAGE)
        s_rep = {
            "stage": LOCAL_STAGE,
            "status": "ok",
            "origins": s_uq.stage.size,
            "score": s_uq.score(),
            "interval": [s_uq.score() - 0.01, s_uq.score() + 0.01],
            "coverage": 1.0,
            "cells": [],
            "fit_seconds": 0.1,
            "seconds": 0.2,
            "errors": [],
            "stderr": "",
        }
        c_pre_rep = {**s_rep, "stage": PRE_LOCAL_STAGE, "score": c_pre.score(), "origins": c_pre.stage.size}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ep"
            prog = Path(tmp) / "cand"
            prog.mkdir(parents=True)
            (prog / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=None,
                limits=Limits(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                start={
                    "digest": "s_dig",
                    "program": str(prog),
                    "healthy": True,
                    "pre_unhealthy": True,
                    "local": tools_mod._summary(s_rep),
                    "report": s_rep,
                    "evaluation": s_uq,
                },
                programs=Path(tmp) / "progs",
                selection_policy=WALK_FORWARD_SELECTION,
            )
            seen_has_task_probes: list[bool] = []
            orig_wf = tools_mod.walk_forward_selection

            def spy_wf(*args: Any, **kwargs: Any) -> dict[str, Any]:
                if not kwargs.get("_two_fold_prelim"):
                    seen_has_task_probes.append(bool(kwargs.get("has_task_probes", False)))
                return orig_wf(*args, **kwargs)

            with (
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=((0, 10), c_pre.stage)),
                mock.patch.object(tools_mod.EpisodeTools, "_start_pre_evaluation", return_value=None),
                mock.patch.object(tools_mod.EpisodeTools, "_judge_stage", return_value=(c_pre_rep, c_pre, None)),
                mock.patch.object(tools_mod, "walk_forward_selection", side_effect=spy_wf),
            ):
                ok, sel = tools._selection(
                    s_rep, c_uq, tools_mod._summary(s_rep), program=prog, digest="c_dig"
                )
            self.assertTrue(ok)
            self.assertTrue(sel["start_pre_unhealthy"])
            self.assertEqual(seen_has_task_probes, [True])


# ---------------------------------------------------------------------------
# 3. Post-Ratchet outcome.py SSoT, SSE M5 & Unified Checkpoints (H6, M1, M5)
# ---------------------------------------------------------------------------


class TestV35PostRatchetOutcomeAndCheckpoints(unittest.TestCase):
    def test_outcome_ssot_045_combined_loss_and_passing_exemption(self) -> None:
        self.assertAlmostEqual(PROVIDER_STARVED_COMBINED_LOSS_SHARE, 0.45, places=4)
        base_payload = {
            "status": "timeout",
            "stalled_seconds": 450.0,
            "lost_seconds": 450.0,
            "extended_seconds": 0.0,
            "ttfb_excess_seconds": 250.0,
            "stream_pause_seconds": 150.0,
            "slow_wait_compensated_seconds": 0.0,
            "throttle_excess_seconds": 0.0,
            "throttle_compensated_seconds": 0.0,
            "slow_call_count": 2,
            "answered_calls": 12,
            "llm_wait_seconds": 1100.0,
            "output_tokens": 20_000,
            "local_evaluations": 1,
            "submissions": 0,
            "accepted_submissions": 0,
            "budget_seconds": 1800.0,
        }
        # Without provider_starved pre-stamped, outcome.py SSoT catches 450+400=850 >= 0.45*1800!
        comb, uh, us, tot = combined_provider_loss(base_payload, budget_seconds=1800.0)
        self.assertTrue(comb)
        self.assertAlmostEqual(uh, 450.0)
        self.assertAlmostEqual(us, 400.0)
        self.assertAlmostEqual(tot, 850.0)
        self.assertTrue(is_provider_starved(base_payload, budget_seconds=1800.0))
        out_fail = classify_episode_outcome(base_payload, budget_seconds=1800.0)
        self.assertTrue(out_fail.provider_starved)
        self.assertFalse(out_fail.infra_valid)
        self.assertEqual(out_fail.invalid_reason, "provider_starved")

        # When a winning workspace ratchet exists (auto_workspace_ratchet=True), NOT combined starved!
        won_payload = {**base_payload, "auto_workspace_ratchet": True}
        self.assertFalse(combined_provider_loss(won_payload, budget_seconds=1800.0)[0])
        self.assertFalse(is_provider_starved(won_payload, budget_seconds=1800.0))
        out_won = classify_episode_outcome(won_payload, budget_seconds=1800.0)
        self.assertFalse(out_won.provider_starved)
        self.assertTrue(out_won.infra_valid)
        self.assertTrue(out_won.has_accepted_submission)

    def test_runner_post_ratchet_winning_workspace_ratchet_is_not_poisoned(self) -> None:
        """End-to-end: 47.2% combined loss + winning auto_workspace_ratchet -> provider_starved=False & infra_valid!"""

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
            fake_gw = Gateway(key="k", token="tok", log_path=tmp_path / "gw_ws_win.jsonl")
            fake_gw.answered = 12
            fake_gw.slow_call_count = 2
            fake_gw.ttfb_excess_seconds = 250.0
            fake_gw.stream_pause_seconds = 150.0
            fake_gw.excess_slow_wait_seconds = 400.0
            fake_gw.llm_wait_seconds = 1100.0
            fake_gw.output_tokens = 20_000

            ws_prog = tmp_path / "ws_win_prog"
            ws_prog.mkdir()
            (ws_prog / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")

            def _fake_start(_b: Any, root: Path, _rt: Any, _lim: Any, *, programs: Path, **_kw: Any) -> dict[str, Any]:
                sdir = programs / "start"
                sdir.mkdir(parents=True, exist_ok=True)
                dig = tools_mod.snapshot(root / "work" / "submission", sdir)
                return {
                    "digest": dig,
                    "healthy": True,
                    "program": str(sdir),
                    "local": {"score": 0.0, "status": "ok"},
                    "report": {"stage": LOCAL_STAGE, "score": 0.0, "status": "ok"},
                    "start": True,
                }

            def _fake_agent(*, root: Path, on_start: Any, on_close: Any, **_kw: Any) -> Session:
                on_start({"dsh": "0.1", "profile": "test"})
                (root / "work" / "submission" / "predictor.py").write_text(
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history): self.w = 2.0\n"
                    "    def forecast(self, history): return {}\n",
                    encoding="utf-8",
                )
                on_close()
                return Session(
                    status="timeout",
                    exit_code=-9,
                    killed=True,
                    seconds=1800.0,
                    tokens=50_000,
                    metered_tokens=10_000,
                    llm_calls=14,
                    answered_calls=12,
                    failed_calls=2,
                    refused_calls=1,
                    final_text="",
                    trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                    activity={},
                    stalled_seconds=450.0,
                    lost_seconds=450.0,
                    extended_seconds=0.0,
                    termination_reason="wall_timeout",
                )

            ws_win_cand = {
                "n": 2,
                "digest": "ws_win_dig",
                "program": str(ws_prog),
                "auto_ratchet": True,
                "auto_workspace_ratchet": True,
                "local": {"score": 0.25, "status": "ok"},
                "local_selection": {"passed": True, "candidate_score": 0.25, "walk_forward_score": 0.25},
            }
            scored_rep = {
                "stage": "model_selection",
                "judge_protocol": "causal_stream/2",
                "status": "ok",
                "origins": 10,
                "score": 0.24,
                "interval": [0.20, 0.28],
                "coverage": 1.0,
                "cells": {},
                "fit_seconds": 0.1,
                "seconds": 0.2,
                "errors": [],
            }
            orig_init = tools_mod.EpisodeTools.__init__

            def _init_with_eval(self_t: Any, *args: Any, **kwargs: Any) -> None:
                orig_init(self_t, *args, **kwargs)
                self_t.evaluations = 1

            with (
                mock.patch.dict(os.environ, {"ECOGYM_HOME": str(tmp_path / "home")}, clear=False),
                mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                mock.patch.object(runner_mod, "starting_program", side_effect=_fake_start),
                mock.patch.object(tools_mod.EpisodeTools, "__init__", _init_with_eval),
                mock.patch.object(runner_mod, "run_agent", side_effect=_fake_agent),
                mock.patch.object(tools_mod.EpisodeTools, "evaluate_ratchet_snapshot", return_value=ws_win_cand),
                mock.patch.object(runner_mod, "judge_steady", return_value=(dict(scored_rep), object())),
                mock.patch.object(runner_mod, "reference_scores", return_value={}),
                mock.patch.object(runner_mod, "save_predictions", return_value=tmp_path / "scored.npz"),
                mock.patch.object(runner_mod, "file_digest", return_value="pd"),
            ):
                (tmp_path / "scored.npz").write_bytes(b"npz")
                res = run_episode(EpisodeConfig(task="synthetic", minutes=30.0), ledger_path, bench=bench)
            fake_gw.close()

            self.assertEqual(res["status"], "timeout")
            self.assertFalse(res["provider_starved"], res)
            self.assertTrue(res["scored"]["auto_workspace_ratchet"])
            self.assertAlmostEqual(res["score"], 0.24, places=3)
            # Verify all 8 V33 telemetry fields are present in runner.py stats_payload!
            for v33_k in (
                "sse_degenerate_aborts",
                "main_sse_degenerate_aborts",
                "sse_degenerate_retries",
                "sse_degenerate_graceful_stops",
                "last_chat_was_sse_degenerate",
                "zero_eval_checkpoints_emitted",
                "token_budget_hints_emitted",
                "pacing_hints_emitted",
            ):
                self.assertIn(v33_k, res["stats"], v33_k)
            outcome = classify_episode_outcome(res, scored=res["scored"], budget_seconds=1800.0)
            self.assertTrue(outcome.infra_valid, outcome)
            self.assertFalse(outcome.provider_starved)

    def test_runner_post_ratchet_failed_n24_upgrade_recomputes_starvation(self) -> None:
        """Inverse H6: failed n=24 upgrade_ratchet_eval recomputes starvation -> infra_failed."""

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
            fake_gw = Gateway(key="k", token="tok", log_path=tmp_path / "gw_fail_upg.jsonl")
            fake_gw.answered = 6

            cand_prog = tmp_path / "cand_n10"
            cand_prog.mkdir()
            (cand_prog / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")

            def _fake_start(_b: Any, root: Path, _rt: Any, _lim: Any, *, programs: Path, **_kw: Any) -> dict[str, Any]:
                sdir = programs / "start"
                sdir.mkdir(parents=True, exist_ok=True)
                dig = tools_mod.snapshot(root / "work" / "submission", sdir)
                return {
                    "digest": dig,
                    "healthy": True,
                    "program": str(sdir),
                    "local": {"score": 0.0, "status": "ok"},
                    "report": {"stage": LOCAL_STAGE, "score": 0.0, "status": "ok"},
                    "start": True,
                }

            orig_init = tools_mod.EpisodeTools.__init__

            def _init_with_n10_eval(self_t: Any, *args: Any, **kwargs: Any) -> None:
                orig_init(self_t, *args, **kwargs)
                self_t.evaluations = 1
                self_t.require_probes = True
                fast_cand = {
                    "n": 1,
                    "digest": "fast10_dig",
                    "program": str(cand_prog),
                    "auto_ratchet": True,
                    "local": {"score": 0.22, "status": "ok"},
                    "local_selection": {"passed": True, "candidate_score": 0.22, "walk_forward_score": 0.22},
                    "probe_sample_size": LOCAL_EVAL_PROBE_SAMPLE_SIZE,
                    "probe_tier": "fast_eval",
                }
                self_t._passing_evals = [fast_cand]
                self_t._best_passing_eval = fast_cand

            def _fake_agent(*, on_start: Any, on_close: Any, **_kw: Any) -> Session:
                on_start({"dsh": "0.1", "profile": "test"})
                on_close()
                # 700s uncompensated hard stall = 38.9% (> 35% NO_SUBMISSION_HARD_STALL_SHARE, < 50% STALL_SHARE)
                return Session(
                    status="timeout",
                    exit_code=-9,
                    killed=True,
                    seconds=1800.0,
                    tokens=20_000,
                    metered_tokens=5_000,
                    llm_calls=10,
                    answered_calls=6,
                    failed_calls=4,
                    refused_calls=1,
                    final_text="",
                    trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                    activity={},
                    stalled_seconds=700.0,
                    lost_seconds=700.0,
                    extended_seconds=0.0,
                    termination_reason="wall_timeout",
                )

            jmock = mock.MagicMock()
            with (
                mock.patch.dict(os.environ, {"ECOGYM_HOME": str(tmp_path / "home")}, clear=False),
                mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                mock.patch.object(runner_mod, "starting_program", side_effect=_fake_start),
                mock.patch.object(tools_mod.EpisodeTools, "__init__", _init_with_n10_eval),
                mock.patch.object(runner_mod, "run_agent", side_effect=_fake_agent),
                mock.patch.object(tools_mod.EpisodeTools, "upgrade_ratchet_eval", return_value=None),
                mock.patch.object(runner_mod, "judge_steady", jmock),
            ):
                res = run_episode(EpisodeConfig(task="synthetic", minutes=30.0), ledger_path, bench=bench)
            fake_gw.close()

            jmock.assert_not_called()  # hidden judge CPU NOT burned!
            self.assertEqual(res["status"], "infra_failed")
            self.assertTrue(res["provider_starved"])
            self.assertIsNone(res["score"])

    def test_sse_graceful_stop_caught_after_exploratory_evaluate_local_with_starvation(self) -> None:
        progressed_tools = SimpleNamespace(
            evaluations=1,
            submissions=[],
            kept_start=None,
            final=lambda: None,
            best_passing_eval=lambda: None,
        )
        # M5 repro: 1 non-passing exploratory eval, exited cleanly via SSE graceful stop with <35% left
        # (1300s of 1800s) and repeated SSE aborts -> caught as provider SSE repetition abort!
        sess_m5 = SimpleNamespace(
            status="finished",
            exit_code=0,
            seconds=1300.0,
            stalled_seconds=60.0,
            lost_seconds=60.0,
            extended_seconds=0.0,
            queued_seconds=0.0,
            failed_calls=2,
            answered_calls=8,
            degenerate_aborts=2,
            sse_degenerate_aborts=2,
            main_sse_degenerate_aborts=2,
            sse_degenerate_graceful_stops=1,
            last_chat_was_sse_degenerate=True,
            tool_loop_aborted=False,
            termination_reason="finished",
        )
        diag = _provider_starved(sess_m5, progressed_tools, 1800.0, workspace_edited=True)
        self.assertIsNotNone(diag)
        self.assertIn("provider SSE repetition abort", diag or "")

        # Safety: if the last call was NOT SSE degenerate (agent recovered after an earlier SSE abort), stay None!
        sess_rec = SimpleNamespace(**{**sess_m5.__dict__, "last_chat_was_sse_degenerate": False})
        self.assertIsNone(_provider_starved(sess_rec, progressed_tools, 1800.0, workspace_edited=True))

    def test_unified_keep_start_thresholds_and_midpoint_checkpoint_rollback(self) -> None:
        self.assertAlmostEqual(keep_start_zero_eval_floor(None), KEEP_START_ZERO_EVAL_FLOOR)
        self.assertAlmostEqual(keep_start_zero_eval_floor(0.22), 0.22)

        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            t0 = 30_000.0
            budget = 1800.0
            dl = t0 + budget
            # start_score = 0.07 (> 0.01 and > 0.05, BUT < 0.10 KEEP_START_ZERO_EVAL_FLOOR!)
            tools_mid = EpisodeTools(
                bench=bench,
                root=Path(tmp),
                runtime=None,
                limits=Limits(),
                deadline=dl,
                usage=lambda: {"tokens_used": 100, "tokens_left": 900_000},
                event=lambda *_: None,
                start={"digest": "s", "healthy": True, "local": {"score": 0.07}},
                budget_minutes=30.0,
                max_ref_local=0.04,
            )
            self.assertFalse(tools_mid.can_zero_eval_keep_start())
            refused = tools_mid.keep_start("try early keep")
            self.assertFalse(refused["kept_start"])
            self.assertEqual(refused["refused_reason"], "zero_eval_below_strong_floor")

            # Neither tools._zero_eval_checkpoint_notice nor runner._make_budget_hint_callback recommends keep_start!
            with (
                mock.patch.object(tools_mod.clock, "now", return_value=t0 + 1080.0),
                mock.patch.object(runner_mod.clock, "now", return_value=t0 + 1080.0),
            ):
                notice = tools_mid._zero_eval_checkpoint_notice()
                self.assertIsNotNone(notice)
                self.assertNotIn("可直接调用 keep_start", notice or "")

                cb = _make_budget_hint_callback(tools_mid, base_budget=budget, deadline_fn=lambda: dl)
                hint = cb()
                self.assertIsNotNone(hint)
                self.assertNotIn("可直接调用 mcp__ecogym__keep_start", hint or "")

                # Same-turn rollback restores state["midpoint_zero_eval"] when injection fails!
                cb.rollback()  # type: ignore[attr-defined]
                hint_retry = cb()
                self.assertIsNotNone(hint_retry)
                self.assertIn("[ecogym 中段检查点", hint_retry or "")

                # Once Turn 2 runs (returning None or early_pacing), stale rollback state MUST be cleared
                # so a subsequent rollback NEVER re-arms Turn 1's already-delivered midpoint hint!
                self.assertIsNone(cb())
                cb.rollback()  # type: ignore[attr-defined]
                self.assertIsNone(cb())

            # Early pacing hint firing BEFORE midpoint MUST NOT suppress the 50% zero-eval checkpoint!
            fake_gw = SimpleNamespace(
                consume_early_pacing_hint=mock.MagicMock(side_effect=["[ecogym 节奏提示] slow", None])
            )
            cb_pace = _make_budget_hint_callback(
                tools_mid, base_budget=budget, deadline_fn=lambda: dl, gateway=fake_gw
            )
            with mock.patch.object(runner_mod.clock, "now", return_value=dl - 1100.0):  # >50% left
                h_early = cb_pace()
            self.assertIn("[ecogym 节奏提示]", h_early or "")
            with mock.patch.object(runner_mod.clock, "now", return_value=dl - 800.0):  # <50% left
                h_mid = cb_pace()
            self.assertIsNotNone(h_mid)
            self.assertIn("[ecogym 中段检查点", h_mid or "")

            # End-to-end Gateway rollback: when _inject_tool_hint fails on turn 1, midpoint rolls back & fires turn 2!
            received_gw: list[dict[str, Any]] = []

            class OkUp(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, *_args: object) -> None:
                    return

                def do_POST(self) -> None:
                    raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                    received_gw.append(json.loads(raw.decode("utf-8")))
                    data = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), OkUp)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
            gw_rb = Gateway(
                key="k",
                token="tok",
                log_path=Path(tmp) / "gw_rb.jsonl",
                upstream=f"http://127.0.0.1:{srv.server_address[1]}",
                deadline=dl,
            ).start()
            self.addCleanup(gw_rb.close)
            gw_rb.budget_hint_callback = _make_budget_hint_callback(
                tools_mid, base_budget=budget, deadline_fn=lambda: dl, gateway=gw_rb
            )
            bash_turn = {
                "model": "m",
                "messages": [
                    {"role": "user", "content": "go"},
                    {
                        "role": "assistant",
                        "tool_calls": [{"id": "b1", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}],
                    },
                    {"role": "tool", "tool_call_id": "b1", "content": "out"},
                ],
            }
            orig_inject = gateway_mod._inject_tool_hint
            calls_inject = [0]

            def _fail_first_inject(req: Any, hint_txt: str) -> Any:
                calls_inject[0] += 1
                if calls_inject[0] == 1:
                    return None
                return orig_inject(req, hint_txt)

            with (
                mock.patch.object(gateway_mod, "_inject_tool_hint", side_effect=_fail_first_inject),
                mock.patch.object(gateway_mod.clock, "now", return_value=dl - 800.0),
                mock.patch.object(runner_mod.clock, "now", return_value=dl - 800.0),
            ):
                _post_raw(gw_rb.port, "/deepseek/v1/chat/completions", bash_turn, "tok")
                self.assertEqual(gw_rb.zero_eval_checkpoints_emitted, 0)
                _post_raw(gw_rb.port, "/deepseek/v1/chat/completions", bash_turn, "tok")
                self.assertEqual(gw_rb.zero_eval_checkpoints_emitted, 1)
                self.assertIn("[ecogym 中段检查点", received_gw[1]["messages"][-1]["content"])

            # End-to-end Gateway regression: Turn 1 midpoint succeeds -> Turn 2 early_pacing fails injection ->
            # rollback MUST roll back ONLY early_pacing, NEVER re-arming Turn 1's already-delivered midpoint!
            received_ep: list[dict[str, Any]] = []

            class OkUpEp(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, *_args: object) -> None:
                    return

                def do_POST(self) -> None:
                    raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                    received_ep.append(json.loads(raw.decode("utf-8")))
                    data = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            srv_ep = http.server.ThreadingHTTPServer(("127.0.0.1", 0), OkUpEp)
            threading.Thread(target=srv_ep.serve_forever, daemon=True).start()
            self.addCleanup(srv_ep.server_close)
            self.addCleanup(srv_ep.shutdown)
            gw_ep = Gateway(
                key="k",
                token="tok",
                log_path=Path(tmp) / "gw_ep_rb.jsonl",
                upstream=f"http://127.0.0.1:{srv_ep.server_address[1]}",
                deadline=dl,
            ).start()
            self.addCleanup(gw_ep.close)
            gw_ep.budget_hint_callback = _make_budget_hint_callback(
                tools_mid, base_budget=budget, deadline_fn=lambda: dl, gateway=gw_ep
            )
            ep_calls = [0]

            def _fail_second_inject(req: Any, hint_txt: str) -> Any:
                ep_calls[0] += 1
                if ep_calls[0] == 2:
                    return None
                return orig_inject(req, hint_txt)

            # Turn 1: early pacing not yet active -> midpoint fires and succeeds
            with (
                mock.patch.object(gateway_mod, "_inject_tool_hint", side_effect=_fail_second_inject),
                mock.patch.object(gateway_mod.clock, "now", return_value=dl - 800.0),
                mock.patch.object(runner_mod.clock, "now", return_value=dl - 800.0),
            ):
                _post_raw(gw_ep.port, "/deepseek/v1/chat/completions", bash_turn, "tok")
                self.assertEqual(gw_ep.zero_eval_checkpoints_emitted, 1)
                self.assertIn("[ecogym 中段检查点", received_ep[0]["messages"][-1]["content"])

                # Turn 2: simulate high LLM-wait so early_pacing fires, but _inject_tool_hint fails (returns None)
                gw_ep._started_at = dl - 800.0 - 400.0
                gw_ep.llm_wait_seconds = 380.0
                gw_ep.answered = 3
                _post_raw(gw_ep.port, "/deepseek/v1/chat/completions", bash_turn, "tok")
                self.assertEqual(gw_ep.pacing_hints_emitted, 0)
                self.assertEqual(gw_ep.zero_eval_checkpoints_emitted, 1)

                # Turn 3: early_pacing retries and succeeds; midpoint MUST NOT fire a second time!
                _post_raw(gw_ep.port, "/deepseek/v1/chat/completions", bash_turn, "tok")
                self.assertEqual(gw_ep.pacing_hints_emitted, 1)
                self.assertEqual(gw_ep.zero_eval_checkpoints_emitted, 1)
                self.assertIn("[ecogym 节奏提示", received_ep[2]["messages"][-1]["content"])

                # Turn 4: nothing else fires (midpoint stays delivered!)
                _post_raw(gw_ep.port, "/deepseek/v1/chat/completions", bash_turn, "tok")
                self.assertEqual(gw_ep.zero_eval_checkpoints_emitted, 1)
                self.assertNotIn("[ecogym 中段检查点", received_ep[3]["messages"][-1]["content"])


# ---------------------------------------------------------------------------
# 4. Gateway Isolation, Telemetry Parity, Workspace & Export (H7, H8, M2-M4, L2)
# ---------------------------------------------------------------------------


class TestV35GatewayIsolationTelemetryWorkspaceExport(unittest.TestCase):
    def test_sse_graceful_stop_does_not_wipe_tool_loop_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "gw_graceful.jsonl")
            try:
                main_req = {
                    "model": "m",
                    "messages": [{"role": "system", "content": "main"}, {"role": "user", "content": "work"}],
                }
                # Build up 2 no-op turns so _history has 2 items and a noop pending_hint is scheduled
                gw.record({"status": 200, "request": main_req, "reply": _bash_reply("echo a")}, started=1.0, ended=2.0)
                gw.record({"status": 200, "request": main_req, "reply": _bash_reply("true")}, started=3.0, ended=4.0)
                self.assertEqual(len(gw._tool_loop_breaker._history), 2)
                self.assertIsNotNone(gw._tool_loop_breaker.pending_hint)

                # Now record a synthetic SSE graceful stop (finish_reason="length", empty tool_calls)
                gw.record(
                    {
                        "status": 200,
                        "request": main_req,
                        "degenerate_loop": True,
                        "degenerate_graceful_stop": True,
                        "reply": {
                            "message": {"role": "assistant", "content": "repeat " * 30},
                            "finish_reason": "length",
                        },
                    },
                    started=5.0,
                    ended=6.0,
                )
                # _ToolLoopBreaker history & pending hint MUST remain intact!
                self.assertEqual(len(gw._tool_loop_breaker._history), 2)
                self.assertIsNotNone(gw._tool_loop_breaker.pending_hint)
            finally:
                gw.close()

    def test_subagent_sse_abort_isolated_from_main_failed_stalled_and_retry_allowance(self) -> None:
        repeat_phrase = "subloop" * 6
        main_loop_phrase = "mainloop" * 6
        received: list[dict[str, Any]] = []
        mode = ["main_ok"]

        class SubThenMainSseUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: object) -> None:
                return

            def do_POST(self) -> None:
                self.close_connection = True
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                req = json.loads(raw.decode("utf-8"))
                received.append(req)
                sys_txt = str(req["messages"][0].get("content") or "")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send_chunk(data: bytes) -> None:
                    self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                try:
                    if "subagent" in sys_txt:
                        for _ in range(15):
                            evt = json.dumps({"choices": [{"index": 0, "delta": {"content": repeat_phrase}}]})
                            send_chunk(f"data: {evt}\n\n".encode())
                    elif mode[0] == "main_loop":
                        for _ in range(15):
                            evt = json.dumps({"choices": [{"index": 0, "delta": {"content": main_loop_phrase}}]})
                            send_chunk(f"data: {evt}\n\n".encode())
                    else:
                        ok_evt = json.dumps(
                            {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}
                        )
                        send_chunk(f"data: {ok_evt}\n\n".encode())
                        send_chunk(b"data: [DONE]\n\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SubThenMainSseUpstream)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"

        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key="k", token="tok", log_path=Path(tmp) / "gw_sub_sse.jsonl", upstream=url).start()
            try:
                main_req = {
                    "model": "m",
                    "stream": True,
                    "messages": [{"role": "system", "content": "main"}, {"role": "user", "content": "go"}],
                }
                sub_t1 = {
                    "model": "m",
                    "stream": True,
                    "messages": [{"role": "system", "content": "subagent"}, {"role": "user", "content": "s1"}],
                }
                sub_t2 = {
                    "model": "m",
                    "stream": True,
                    "messages": [
                        {"role": "system", "content": "subagent"},
                        {"role": "user", "content": "s1"},
                        {"role": "user", "content": "s2"},
                    ],
                }
                # Establish main thread
                _post_raw(gw.port, "/deepseek/v1/chat/completions", main_req, "tok")
                # Subagent exhausts BOTH of its own SSE retries (2 turns x 2 calls)
                _post_raw(gw.port, "/deepseek/v1/chat/completions", sub_t1, "tok")
                _post_raw(gw.port, "/deepseek/v1/chat/completions", sub_t1, "tok")
                _post_raw(gw.port, "/deepseek/v1/chat/completions", sub_t2, "tok")
                _post_raw(gw.port, "/deepseek/v1/chat/completions", sub_t2, "tok")

                # Main failure/stall telemetry MUST be 100% clean!
                self.assertEqual(gw.failed, 0)
                self.assertFalse(gw.failing)
                self.assertEqual(gw.stalled_seconds(clock.now() + 100.0), 0.0)
                self.assertEqual(gw.main_sse_degenerate_aborts, 0)
                self.assertFalse(gw.last_chat_was_sse_degenerate)
                self.assertEqual(gw.sse_degenerate_retries, MAX_SSE_DEGENERATE_RECOVERY_RETRIES)

                # Now main thread hits an SSE abort: MUST STILL get its OWN per-thread recovery retry!
                mode[0] = "main_loop"
                _post_raw(gw.port, "/deepseek/v1/chat/completions", main_req, "tok")
                mode[0] = "main_ok"
                st_rec, _ = _post_raw(gw.port, "/deepseek/v1/chat/completions", main_req, "tok")
                self.assertEqual(st_rec, 200)
                self.assertIn("[ecogym stream-recovery]", received[-1]["messages"][-1]["content"])
                self.assertEqual(gw.main_sse_degenerate_aborts, 1)
            finally:
                gw.close()

    def test_compaction_resilient_thread_key_preserves_main_after_first_user_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "gw_compact.jsonl")
            try:
                main_tools = [
                    {"type": "function", "function": {"name": "bash"}},
                    {"type": "function", "function": {"name": "spawn"}},
                ]
                sub_fork_tools = [{"type": "function", "function": {"name": "bash"}}]

                req_before = {
                    "model": "m",
                    "tools": main_tools,
                    "messages": [
                        {"role": "system", "content": "main sys"},
                        {"role": "user", "content": "Original task"},
                    ],
                }
                req_after_compact = {
                    "model": "m",
                    "tools": main_tools,
                    "messages": [
                        {"role": "system", "content": "main sys"},
                        {"role": "user", "content": "[Compacted conversation summary replacing first_user]"},
                    ],
                }
                req_fork_sub = {
                    "model": "m",
                    "tools": sub_fork_tools,
                    "messages": [{"role": "system", "content": "main sys"}, {"role": "user", "content": "Forked task"}],
                }

                # Turn 1 establishes main thread; Turn 2 (compacted) and Turn 3 (compacted) trigger main loop abort!
                gw.record(
                    {"status": 200, "request": req_before, "reply": _bash_reply("echo 1")}, started=1.0, ended=2.0
                )
                gw.record(
                    {"status": 200, "request": req_after_compact, "reply": _bash_reply("true")}, started=3.0, ended=4.0
                )
                self.assertFalse(gw.tool_loop_aborted)
                gw.record(
                    {"status": 200, "request": req_after_compact, "reply": _bash_reply(":")}, started=5.0, ended=6.0
                )
                self.assertTrue(gw.tool_loop_aborted)
                self.assertEqual(gw._aborted_thread_reasons, {})  # NOT misclassified as subagent!

                # SSE abort on compacted main request increments main_sse_degenerate_aborts
                gw.record(
                    {"status": 200, "request": req_after_compact, "degenerate_loop": True, "error": "repeat"},
                    started=7.0,
                    ended=8.0,
                )
                self.assertEqual(gw.main_sse_degenerate_aborts, 1)
                self.assertTrue(gw.last_chat_was_sse_degenerate)

                # Forked depth-1 subagent inheriting IDENTICAL system AND first_user while stripping spawn
                # MUST stay cleanly isolated (is_main=False, distinct breaker != gw._tool_loop_breaker)!
                req_fork_same_user = {
                    "model": "m",
                    "tools": sub_fork_tools,
                    "messages": [
                        {"role": "system", "content": "main sys"},
                        {"role": "user", "content": "Original task"},
                    ],
                }
                with gw._lock:
                    _tk, br_fork, is_main_fork = gw._thread_breaker_for_locked(req_fork_sub, register_main=False)
                    _tk2, br_fork_same, is_main_fork_same = gw._thread_breaker_for_locked(
                        req_fork_same_user, register_main=False
                    )
                self.assertFalse(is_main_fork)
                self.assertIsNot(br_fork, gw._tool_loop_breaker)
                self.assertFalse(is_main_fork_same)
                self.assertIsNot(br_fork_same, gw._tool_loop_breaker)
            finally:
                gw.close()

            # Tool-less same-system subagent isolation: without declared tools, _conversation_system_key is None
            # so two conversations sharing system with different first_user stay cleanly isolated!
            gw_notools = Gateway(key=None, token="tok", log_path=Path(tmp) / "gw_notools.jsonl")
            try:
                req_main_nt = {
                    "model": "m",
                    "messages": [{"role": "system", "content": "shared sys"}, {"role": "user", "content": "main task"}],
                }
                req_sub_nt = {
                    "model": "m",
                    "messages": [
                        {"role": "system", "content": "shared sys"},
                        {"role": "user", "content": "subagent task"},
                    ],
                }
                with gw_notools._lock:
                    tk_m, br_m, is_m = gw_notools._thread_breaker_for_locked(req_main_nt, register_main=True)
                    tk_s, br_s, is_s = gw_notools._thread_breaker_for_locked(req_sub_nt, register_main=False)
                self.assertTrue(is_m)
                self.assertIs(br_m, gw_notools._tool_loop_breaker)
                self.assertFalse(is_s)
                self.assertNotEqual(tk_m, tk_s)
                self.assertIsNot(br_s, gw_notools._tool_loop_breaker)
            finally:
                gw_notools.close()

    def test_tool_loop_breaker_turn2_poll_no_off_by_one_reset(self) -> None:
        breaker = _ToolLoopBreaker(poll_wall_seconds=180.0, poll_turn_threshold=8)
        cmd = "sleep 30 && ps aux"
        # Turn 1: request carries Turn 0's NON-poll tool output ("Started PID 1234")
        req_t0 = _poll_req("python3 run.py &", "Started PID 1234")
        self.assertIsNone(breaker.observe(_bash_reply(cmd), request=req_t0, now=0.0))
        self.assertEqual(breaker._poll_streak_count, 1)
        self.assertEqual(breaker._poll_streak_start, 0.0)
        self.assertIsNone(breaker._last_poll_output_hash)

        # Turn 2: request carries Poll 1's output ("PID 1234 running") -> MUST increment to 2 and keep start=0.0!
        req_poll1_out = _poll_req(cmd, "PID 1234 running")
        self.assertIsNone(breaker.observe(_bash_reply(cmd), request=req_poll1_out, now=30.0))
        self.assertEqual(breaker._poll_streak_count, 2)
        self.assertEqual(breaker._poll_streak_start, 0.0)
        self.assertIsNotNone(breaker._last_poll_output_hash)

        # Subsequent stagnant turns trip at exact 180s (NOT delayed by a full turn!)
        self.assertIsNone(breaker.observe(_bash_reply(cmd), request=req_poll1_out, now=150.0))
        hit = breaker.observe(_bash_reply(cmd), request=req_poll1_out, now=180.0)
        self.assertIsNotNone(hit)
        self.assertIn("180s", hit or "")

        # Contrast: genuine output change on Turn 3 resets cleanly
        b2 = _ToolLoopBreaker(poll_wall_seconds=180.0, poll_turn_threshold=8)
        self.assertIsNone(b2.observe(_bash_reply(cmd), request=_poll_req("train.py &", "Started"), now=0.0))
        self.assertIsNone(b2.observe(_bash_reply(cmd), request=_poll_req(cmd, "step=10"), now=30.0))
        self.assertEqual(b2._poll_streak_count, 2)
        self.assertIsNone(b2.observe(_bash_reply(cmd), request=_poll_req(cmd, "step=20"), now=60.0))
        self.assertEqual(b2._poll_streak_count, 1)
        self.assertEqual(b2._poll_streak_start, 60.0)

    def test_agent_session_and_runner_stats_include_all_8_v33_telemetry_fields(self) -> None:
        v33_keys = (
            "sse_degenerate_aborts",
            "main_sse_degenerate_aborts",
            "sse_degenerate_retries",
            "sse_degenerate_graceful_stops",
            "last_chat_was_sse_degenerate",
            "zero_eval_checkpoints_emitted",
            "token_budget_hints_emitted",
            "pacing_hints_emitted",
        )
        for key in v33_keys:
            self.assertIn(key, SESSION_TELEMETRY_KEYS)

        # Verify run_agent propagates all 8 from Gateway into Session
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root, traj = base / "ep", base / "traj"
            traj.mkdir(parents=True)
            fake_dsh = base / "dsh"
            fake_dsh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_dsh.chmod(0o755)
            fake_node = base / "node"
            (fake_node / "bin").mkdir(parents=True)
            rt = Runtime(
                python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=fake_node, dsh=fake_dsh
            )
            gw = Gateway(key=None, token="tok", log_path=traj / "llm_calls.jsonl", deadline=clock.now() + 600.0)
            gw.answered = 2
            gw._calls_started = 2
            gw.sse_degenerate_aborts = 3
            gw.main_sse_degenerate_aborts = 2
            gw.sse_degenerate_retries = 2
            gw.sse_degenerate_graceful_stops = 1
            gw.last_chat_was_sse_degenerate = True
            gw.zero_eval_checkpoints_emitted = 1
            gw.token_budget_hints_emitted = 1
            gw.pacing_hints_emitted = 1
            with (
                mock.patch.object(agent_mod, "confine_agent", side_effect=lambda _r, _p, _rt, _sb, cmd, **_k: cmd),
                mock.patch.object(agent_mod, "agent_profile", return_value=""),
                mock.patch.object(agent_mod, "store", return_value={"files": {}, "summary": {}}),
            ):
                sess = run_agent(
                    root=root,
                    prompt="hi",
                    agent=agent_mod.AgentSpec(model="deepseek-chat"),
                    tools=[],
                    gateway=gw,
                    deadline=clock.now() + 600.0,
                    trajectory=traj,
                    runtime=rt,
                )
            telem = session_telemetry_dict(sess)
            self.assertEqual(telem["sse_degenerate_aborts"], 3)
            self.assertEqual(telem["main_sse_degenerate_aborts"], 2)
            self.assertEqual(telem["sse_degenerate_retries"], 2)
            self.assertEqual(telem["sse_degenerate_graceful_stops"], 1)
            self.assertTrue(telem["last_chat_was_sse_degenerate"])
            self.assertEqual(telem["zero_eval_checkpoints_emitted"], 1)
            self.assertEqual(telem["token_budget_hints_emitted"], 1)
            self.assertEqual(telem["pacing_hints_emitted"], 1)

    def test_workspace_profile_wires_past_missing_share_hint_and_4_spec_keys_readme(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        start_probes = {
            "status": "failed",
            "evaluated": 2,
            "passed": 1,
            "failed": 1,
            "pass_rate": 0.50,
            "failed_probes": [
                {
                    "name": "ctrl_a_to_y",
                    "relation": "ctrl_a -> y",
                    "expected_sign": 1,
                    "observed_sign": 0,
                    "compliance_rate": 0.15,
                    "median_delta": 0.0,
                    "past_missing_share": 0.72,
                    "diagnostic_hint": "past(ctrl_a, t) is NaN on 72.0% of valid probe origins.",
                    "reason": "insufficient_compliance",
                }
            ],
            "probe_diagnostic_hints": [
                {
                    "probe": "ctrl_a_to_y",
                    "past_missing_share": 0.72,
                    "diagnostic_hint": "past(ctrl_a, t) is NaN on 72.0% of valid probe origins.",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            export_visible(bench, data_dir, start_probes=start_probes)
            profile_md = (data_dir / "profile.md").read_text(encoding="utf-8")
            readme_md = (data_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn("past缺失 72%", profile_md)
            self.assertIn("past(ctrl_a, t) is NaN on 72.0%", profile_md)
            self.assertIn("min_history_finite", readme_md)
            self.assertNotIn("3 个仅限工作区", readme_md)
            self.assertIn("4 个仅限工作区", readme_md)

    def test_export_episode_meta_accepted_submissions_uses_local_selection_passed(self) -> None:
        record = {
            "episode": "ep:v35_export",
            "task_id": "syn@1",
            "status": "finished",
            "submissions": [
                {"n": 1, "accepted": True, "local_selection": {"passed": False}},
                {"n": 2, "accepted": True, "local_selection": {"passed": True}},
                {"n": 3, "accepted": False, "local_selection": {"passed": False}},
            ],
            "scored": {"status": "ok", "score": 0.30, "n": 2},
            "finished": {"tokens": 1000, "seconds": 60.0},
        }
        meta = _episode_meta(record)
        self.assertEqual(meta["submissions"], 3)
        self.assertEqual(meta["accepted_submissions"], 1)  # NOT 2!

        # Legacy record without local_selection still falls back cleanly to accepted
        legacy_record = {
            **record,
            "submissions": [{"n": 1, "accepted": True}, {"n": 2, "accepted": False}],
        }
        self.assertEqual(_episode_meta(legacy_record)["accepted_submissions"], 1)


if __name__ == "__main__":
    unittest.main()
