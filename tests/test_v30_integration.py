"""V30 end-to-end cross-workstream integration test suite (WS-1 through WS-5 + Critic seam fixes).

Verifies all three cross-workstream pipelines end-to-end:
1. WS-1 -> WS-2 -> WS-5: Sparse per-cell protocol (`origins.py`/`partitions.py`/`judge.py`)
   -> sparse-safe `paired_block_se_stats` & non-short-circuiting `walk_forward_selection` (`tools.py`)
   -> canonical `gates.check_local_collapse` (`evolver.py` `screen_templates` == `check_candidate`).
2. WS-2 -> WS-3 -> WS-5: `gateway.py` lifetime throughput + sibling `throttle_compensated_seconds`
   -> `runner.py` -> `episodes.outcome.classify_episode_outcome` -> `loop.py` closed retry<->reuse
   partition + stale-TPS guard + `relay.py` fairness (incl. Critic #2 & #3) + stage-local probe bars
   + sign-honest `auto_fast_track`.
3. WS-4 -> WS-5: Sparse multivariate masked training (`worker_main.py`) -> honest
   `_compute_tabular_policy_enforced` (Critic #6) -> safe `_list_compliant_artifacts` (Critic #4)
   -> exact skill-aligned `ecotk.models` blend/calibration -> `evolver.py` docs/AST check &
   `sandbox_py_contract_snippet` (Critic #1) + scoped `experience.py` notes.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes import gateway as gw_mod
from ecogym.episodes import judge as judge_mod
from ecogym.episodes import outcome as outcome_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.models import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import worker_main as wm
from ecogym.evaluation import gates as gates_mod
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evaluation.scoring import skill as scoring_skill
from ecogym.evolution import beam as beam_mod
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution import experience as exp_mod
from ecogym.evolution import loop as loop_mod
from ecogym.evolution import relay as relay_mod
from ecogym.evolution.fold import SCORED_STATUSES
from ecogym.harness import seed as load_seed
from ecogym.kernel import clock
from ecogym.protocol.origins import eligible, eligible_cells, eligible_per_target
from ecogym.protocol.partitions import four_stage
from ecogym.protocol.views import open_stage
from ecogym.solvers.base import Genome
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame

_ECOTK_MODELS_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "ecogym"
    / "harness"
    / "seed"
    / "template"
    / "ecotk"
    / "models.py"
)


def _load_ecotk_models():
    spec = importlib.util.spec_from_file_location("_v30_integ_ecotk_models", _ECOTK_MODELS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_sparse_3target_bench(
    *,
    days: int = 1200,
    min_fit_origins: int = 60,
    offline_target2: bool = True,
    short_burst_target1: bool = False,
    seed: int = 17,
) -> Bench:
    rng = np.random.default_rng(seed)
    steps = np.arange(10_000, 10_000 + days, dtype=np.int64)
    t = np.arange(days, dtype=np.float64)
    y0 = 15.0 + 4.0 * np.sin(2.0 * math.pi * t / 365.0) + rng.normal(0.0, 0.3, size=days)
    y1 = 8.0 + 1.5 * np.cos(2.0 * math.pi * t / 365.0) + rng.normal(0.0, 0.2, size=days)
    y2 = 20.0 + 3.0 * np.sin(2.0 * math.pi * t / 180.0) + rng.normal(0.0, 0.4, size=days)
    if offline_target2:
        # Completely offline on the visible calibration_uq window (and partial gaps in fit)
        vis_end = int(days * 0.30)
        y2[int(vis_end * 0.60) : vis_end] = np.nan
    if short_burst_target1:
        # 5-day bursts separated by 10-day gaps: h=1 and h=3 valid, h=7 always NaN!
        y1[:] = np.nan
        for s in range(0, days, 15):
            y1[s : min(days, s + 5)] = 8.0 + 0.5 * np.sin(np.arange(min(5, days - s)))

    specs = {
        "y0": ColumnSpec("y0", "state", "u0", required=True),
        "y1": ColumnSpec("y1", "state", "u1", required=True),
        "y2": ColumnSpec("y2", "state", "u2", required=True),
    }
    frame = Frame.build("syn_v30_integ", "1d", [("S0", steps, {"y0": y0, "y1": y1, "y2": y2})], specs)
    task = TaskSpec(
        id="syn.v30.integ@1",
        title="Synthetic V30 Integration Sparse",
        dataset="syn_v30_integ",
        episodes=("S0",),
        targets=(Target("y0", 1.0 / 3.0), Target("y1", 1.0 / 3.0), Target("y2", 1.0 / 3.0)),
        horizons=(1, 3, 7),
        history_steps=14,
        history_scope="partition",
        exogenous_roles=(),
        fill_age={},
        min_coverage=0.2,
        block_steps=7,
        season_steps=1,
        periods=(),
        baselines=("persistence",),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(
            train_fraction=0.6,
            feedback_fraction=0.5,
            development_fraction=0.2,
            feedback_gap=1,
            embargo=7,
            calibration_percent=70,
            min_fit_origins=min_fit_origins,
            min_fit_blocks=4,
            min_uq_rows=30,
            min_uq_blocks=2,
            min_history_finite=4,
        ),
        gates=GateSpec(),
    )
    return Bench(task, frame, optimization=["S0"])


def _eval_scaled(stage: StageData, err_scale: float, *, sign: float = 1.0, name: str = "m") -> Evaluation:
    err = stage.baseline - stage.observed
    pred = np.where(np.isfinite(stage.observed), stage.observed + sign * err_scale * err, np.nan)
    return Evaluation(Genome(name, {}), stage, pred, np.zeros(len(stage.cells), dtype=int))


# ---------------------------------------------------------------------------
# Seam 1: WS-1 (Sparse Protocol) -> WS-2 (Inner Gates) -> WS-5 (Collapse Parity)
# ---------------------------------------------------------------------------


class TestV30Seam1SparseProtocolInnerGatesAndEvolverCollapse(unittest.TestCase):
    def test_sparse_protocol_feeds_finite_se_non_short_circuit_wf_and_canonical_collapse(self) -> None:
        bench = _make_sparse_3target_bench(days=1400, offline_target2=True, short_burst_target1=True, seed=21)
        uq_stage = bench.stage("calibration_uq")
        self.assertGreater(uq_stage.size, 20)
        assert uq_stage.cell_eligible is not None
        self.assertEqual(uq_stage.cell_eligible.shape, (len(bench.task.cells), uq_stage.size))

        # Verify WS-1 per-cell sparse eligibility: y1@1 and y1@3 recover origins even though y1@7 is 0!
        cell_idx = {c.key: i for i, c in enumerate(uq_stage.cells)}
        self.assertGreater(int(np.count_nonzero(uq_stage.cell_eligible[cell_idx["y1@1"]])), 0)
        self.assertGreater(int(np.count_nonzero(uq_stage.cell_eligible[cell_idx["y1@3"]])), 0)
        self.assertEqual(int(np.count_nonzero(uq_stage.cell_eligible[cell_idx["y1@7"]])), 0)

        # Verify WS-1 sparse calibration_pre_stage carves a leak-free pre fold
        pre_res = judge_mod.calibration_pre_stage(bench)
        self.assertIsNotNone(pre_res)
        assert pre_res is not None
        _pre_interval, pre_stage = pre_res
        self.assertGreater(pre_stage.size, 10)

        # Feed sparse StageData (with 0-eligible y1@7 cell!) directly into WS-2 paired_block_se_stats & WF gate:
        # 1) Start has skill ~0.20 (strong template); candidate has opposite-sign smaller error (-0.72) ->
        #    beats start on UQ & pre, AND 50/50 blend is even better -> passes with non-blocking blend_opportunity!
        s_uq = _eval_scaled(uq_stage, 0.80, sign=1.0, name="start_uq")
        c_uq = _eval_scaled(uq_stage, 0.72, sign=-1.0, name="cand_uq")
        s_pre = _eval_scaled(pre_stage, 0.80, sign=1.0, name="start_pre")
        c_pre = _eval_scaled(pre_stage, 0.72, sign=-1.0, name="cand_pre")

        se_stats = tools_mod.paired_block_se_stats(c_uq, s_uq)
        self.assertIsNotNone(se_stats["se"])
        self.assertTrue(math.isfinite(float(se_stats["se"])))

        wf_ok = tools_mod.walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre, start_pre=s_pre)
        self.assertTrue(wf_ok["passed"], wf_ok)
        self.assertEqual(wf_ok["failed_gates"], [])
        self.assertIsInstance(wf_ok.get("blend_opportunity"), dict)

        # 2) Non-short-circuiting Phase 2 accumulates multiple simultaneous failures + pre_fold_invalid diagnostics!
        c_uq_bad = _eval_scaled(uq_stage, 0.90, sign=1.0, name="cand_bad")
        bad_probes = {"status": "failed", "evaluated": 6, "passed": 1, "pass_rate": 1.0 / 6.0, "all_passed": False}
        wf_multi = tools_mod.walk_forward_selection(
            c_uq_bad,
            s_uq,
            pre_invalid=True,
            pre_report={"status": "error", "errors": ["singular matrix"], "coverage": 0.0, "origins": 24},
            candidate_probes=bad_probes,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(wf_multi["passed"])
        self.assertIn("overall_gain_below_margin", wf_multi["failed_gates"])
        self.assertIn("pre_fold_invalid", wf_multi["failed_gates"])
        self.assertEqual(wf_multi["pre_status"], "error")
        self.assertEqual(wf_multi["pre_origins"], 24)
        self.assertIn("singular matrix", wf_multi["pre_error"])

        # 3) WS-2 <-> WS-5 single source of truth: evolver._run_local_collapse_check == gates.check_local_collapse
        self.assertEqual(evolver_mod.CALIBRATED_PROBE_FLOOR, gates_mod.CALIBRATED_PROBE_FLOOR)
        self.assertEqual(evolver_mod.CALIBRATED_PROBE_FLOOR, 0.50)
        reports = {
            "t_offline_cell": {
                "status": "ok",
                "score": 0.12,
                "origins": 40,
                "cells": [
                    {"cell": "y0@1", "skill": 0.12, "n": 40, "eligible": 40},
                    {"cell": "y1@7", "skill": None, "n": 0, "eligible": 0},  # offline cell -> skip!
                ],
            },
            "t_tiny_n": {
                "status": "ok",
                "score": -0.09,
                "origins": 3,
                "cells": [{"cell": "y0@1", "skill": -0.75, "n": 3, "eligible": 3}],
            },
            "t_online_nan": {
                "status": "ok",
                "score": 0.05,
                "origins": 40,
                "cells": [{"cell": "y0@1", "skill": None, "n": 0, "eligible": 40}],  # online all-NaN -> hard block!
            },
        }
        ref = {"t_offline_cell": {"score": 0.10}, "t_tiny_n": {"score": 0.0}, "t_online_nan": {"score": 0.05}}
        v_ev = evolver_mod._run_local_collapse_check(reports, ref)
        v_gt = gates_mod.check_local_collapse(reports, ref)
        self.assertEqual(v_ev, v_gt)
        self.assertTrue(v_ev.has_blocking_collapse)
        self.assertEqual([c["cell"] for c in v_ev.collapsed_cells], ["y0@1"])
        self.assertEqual(v_ev.collapsed_cells[0]["task"], "t_online_nan")
        self.assertEqual(len(v_ev.tiny_n_tasks), 1)
        self.assertEqual(len(v_ev.tiny_n_cells), 1)

    def test_short_sparse_series_calibration_pre_split_does_not_abort_when_default_below_min_origins(self) -> None:
        """Critic Finding #5 regression: when default_cut < min_origins_cut on a short sparse series,
        leftward search still runs down to min_fit_rows (subject to min_healthy_fit)."""

        # days=550 -> visible=165d -> calibration_fit ~ 115 rows, default_cut = int(115*0.55) = 63 < min_origins_cut(80)
        days = 550
        t = np.arange(days, dtype=np.float64)
        y0 = 12.0 + 2.0 * np.sin(t * 0.1)
        # Wipe the default pre tail [80, 115) so default pre_split has 0 origins, while [40, 80) is healthy!
        y0[80:115] = np.nan
        specs = {"y0": ColumnSpec("y0", "state", "u0", required=True)}
        frame = Frame.build(
            "syn_short_pre", "1d", [("S0", np.arange(days, dtype=np.int64), {"y0": y0})], specs
        )
        task = TaskSpec(
            id="syn.short_pre@1",
            title="Short Sparse Pre",
            dataset="syn_short_pre",
            episodes=("S0",),
            targets=(Target("y0", 1.0),),
            horizons=(1, 3, 7),
            history_steps=14,
            history_scope="partition",
            exogenous_roles=(),
            fill_age={},
            min_coverage=0.2,
            block_steps=7,
            season_steps=1,
            periods=(),
            baselines=("persistence",),
            tie_tolerance=1e-12,
            protocol=ProtocolSpec(
                train_fraction=0.6,
                feedback_fraction=0.5,
                development_fraction=0.2,
                feedback_gap=1,
                embargo=7,
                calibration_percent=70,
                min_fit_origins=60,
                min_fit_blocks=2,
                min_uq_rows=20,
                min_uq_blocks=2,
                min_history_finite=4,
            ),
            gates=GateSpec(),
        )
        bench = Bench(task, frame, optimization=["S0"])
        parts = four_stage(frame, task, ["S0"])
        raw_fit = open_stage(frame, parts, task, "calibration_fit")
        self.assertGreater(int(np.count_nonzero(eligible(raw_fit, task))), 0)
        self.assertTrue(bool(np.any(eligible_cells(raw_fit, task))))
        self.assertIn("y0", eligible_per_target(raw_fit, task))

        pre_res = judge_mod.calibration_pre_stage(bench)
        self.assertIsNotNone(pre_res, "Short sparse series must carve leftward when default_cut < min_origins_cut!")
        assert pre_res is not None
        pre_interval, pre_stage = pre_res
        self.assertGreaterEqual(pre_stage.size, 10)
        prefix = judge_mod.calibration_fit_prefix_data(bench)
        self.assertTrue(prefix["has_calibration_pre"])
        assert prefix["fit_last"] is not None
        self.assertLessEqual(prefix["fit_last"] + task.protocol.embargo, pre_interval[0])


# ---------------------------------------------------------------------------
# Seam 2: WS-2 (Gateway/Runner/Outcome) -> WS-3 (Loop/Relay/FastTrack) -> WS-5
# ---------------------------------------------------------------------------


class TestV30Seam2GatewayOutcomeRunnerLoopRelayAndFastTrack(unittest.TestCase):
    def test_gateway_lifetime_tps_runner_outcome_loop_starvation_and_partition_parity(self) -> None:
        # 1) Gateway lifetime _ThroughputTracker retains ~44 tok/s across 150 slow 22 tok/s calls (cap <= 900s)
        tracker = gw_mod._ThroughputTracker()
        for _ in range(200):
            tracker.observe(44.0)
        for _ in range(150):
            tracker.observe(22.0)
        ref = tracker.reference_tps()
        self.assertIsNotNone(ref)
        assert ref is not None
        self.assertGreater(ref, 40.0)

        with tempfile.TemporaryDirectory() as tmp:
            gw = gw_mod.Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "gw_integ.jsonl",
                model_ref="v30-integ-model",
                stall_compensation_cap=1200.0,
            )
            gw.slow_wait_compensation_cap = 240.0
            gw.throttle_compensation_cap = 900.0
            tkey = (gw._default_pool_key(), "v30-integ-model")
            with gw_mod._THROUGHPUT_LOCK:
                gw_mod._THROUGHPUT_TRACKERS[tkey] = tracker
            try:
                gw.throttle_excess_seconds = 750.0
                gw.excess_slow_wait_seconds = 500.0
                gw._compensated_slow_wait_seconds = 400.0  # capped at 240s!
                gdict = gw.to_dict()
                self.assertLessEqual(gdict["slow_wait_compensated_seconds"], 240.0)
                self.assertAlmostEqual(gdict["throttle_compensated_seconds"], 750.0, places=1)
                self.assertAlmostEqual(gdict["baseline_stream_tps"], round(ref, 2), places=1)
                self.assertFalse(gdict["throttle_cap_saturated"])
            finally:
                with gw_mod._THROUGHPUT_LOCK:
                    gw_mod._THROUGHPUT_TRACKERS.pop(tkey, None)
                gw.close()

        # 2) Exact runner._is_slow_stream_provider_starved <-> loop._is_provider_starved parity
        #    (specifically including unknown_tps_low_prog when _gateway_telemetry emits throttle_excess_seconds=0.0!)
        empty_tools = SimpleNamespace(
            evaluations=0, submissions=[], kept_start=None, final=lambda: None, best_passing_eval=lambda: None
        )
        sess_unknown = SimpleNamespace(
            status="timeout",
            exit_code=1,
            tool_loop_aborted=False,
            termination_reason="wall_timeout",
            answered_calls=6,
            slow_call_count=4,
            excess_slow_wait_seconds=620.0,
            slow_wait_compensated_seconds=40.0,
            llm_wait_seconds=1000.0,
            ttfb_excess_seconds=0.0,
            stream_pause_seconds=0.0,
        )
        r_starved, r_telem = runner_mod._is_slow_stream_provider_starved(sess_unknown, empty_tools, 1800.0)
        self.assertTrue(r_starved)
        ep_derived = {
            "status": "timeout",
            "exit_code": 1,
            "local_evaluations": 0,
            "submissions": 0,
            "budget_seconds": 1800.0,
            **r_telem,
        }
        self.assertTrue(loop_mod._is_provider_starved(ep_derived))
        self.assertTrue(outcome_mod.classify_episode_outcome(ep_derived).provider_starved)

        # 3) Closed retry <-> reuse partition across archived rejected submit, negative finished, and TLA+accepted_sub
        cases = [
            # GH1 Mode B archived rejected submit timeout -> invalid, retried, NOT reusable
            (
                {
                    "status": "timeout",
                    "exit_code": 1,
                    "local_evaluations": 2,
                    "submissions": 1,
                    "accepted_submissions": 0,
                    "scored_start": True,
                    "score": 0.0,
                },
                {"start": True},
                False,
            ),
            # Lake1 Mode A negative finished episode -> valid, NOT retried, reusable
            (
                {
                    "status": "finished",
                    "exit_code": 0,
                    "local_evaluations": 3,
                    "submissions": 1,
                    "accepted_submissions": 1,
                    "scored_start": False,
                    "score": -0.3452,
                },
                {"start": False},
                True,
            ),
            # Unrecovered tool_loop_aborted -> invalid, retried, NOT reusable
            (
                {
                    "status": "tool_loop_aborted",
                    "exit_code": 1,
                    "local_evaluations": 2,
                    "submissions": 0,
                    "accepted_submissions": 0,
                    "tool_loop_aborted": True,
                    "scored_start": True,
                },
                {"start": True},
                False,
            ),
            # tool_loop_aborted AFTER an accepted submission -> valid, NOT retried, reusable!
            (
                {
                    "status": "tool_loop_aborted",
                    "exit_code": 1,
                    "local_evaluations": 2,
                    "submissions": 1,
                    "accepted_submissions": 1,
                    "tool_loop_aborted": True,
                    "scored_start": False,
                },
                {"start": False},
                True,
            ),
        ]
        for ep, scored, exp_valid in cases:
            out = outcome_mod.classify_episode_outcome(ep, scored=scored, budget_seconds=1800.0)
            self.assertEqual(out.infra_valid, exp_valid, (ep, out))
            self.assertEqual(loop_mod._episode_healthy_for_reuse(ep), exp_valid, ep)
            self.assertEqual(
                loop_mod._should_retry_degenerate_episode(ep, scored, budget_seconds=1800.0, score=ep.get("score")),
                not exp_valid,
                ep,
            )

    def test_critic_fixes_relay_all_stages_feasible_order_and_tool_loop_aborted_consumers(self) -> None:
        # Critic #2: S2-verified carried h2h_champion (+0.05, S2 1.0 feasible, pooled 0.975 feasible, S1 0.95 minor dip)
        # MUST beat an unverified S1-only runner-up (+0.01, all_stages_feasible=True, never tested on S2)!
        s1_tasks = [f"s1_{i}" for i in range(4)]
        s2_tasks = [f"s2_{i}" for i in range(4)]
        stages = [
            {
                "stage": 1,
                "tasks": s1_tasks,
                "candidates": [
                    {"name": "r1_lead", "label": "lead", "digest": "d_lead", "behavior": "b_lead"},
                    {"name": "r1_unv", "label": "unv", "digest": "d_unv", "behavior": "b_unv"},
                ],
                "ranking": [
                    {
                        "name": "r1_lead", "label": "lead", "digest": "d_lead", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.050, "hl_delta": 0.050,
                        "probe_pass_rate": 0.95, "probe_feasible": False, "diag_feasible": True, "feasible": False,
                        "probe_deficit": 0.01,
                        "task_probes": {t: {"probe_pass_rate": 0.95, "probe_passed": False} for t in s1_tasks},
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.050} for t in s1_tasks],
                    },
                    {
                        "name": "r1_unv", "label": "unv", "digest": "d_unv", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.010, "hl_delta": 0.010,
                        "probe_pass_rate": 1.0, "probe_feasible": True, "diag_feasible": True, "feasible": True,
                        "probe_deficit": 0.0,
                        "task_probes": {t: {"probe_pass_rate": 1.0, "probe_passed": True} for t in s1_tasks},
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.010} for t in s1_tasks],
                    },
                ],
            },
            {
                "stage": 2,
                "tasks": s2_tasks,
                "candidates": [
                    {"name": "r2_lead", "label": "lead", "digest": "d_lead", "behavior": "b_lead",
                     "carried_leader": True},
                    {"name": "r2_lose", "label": "lose", "digest": "d_lose", "behavior": "b_lose"},
                ],
                "ranking": [
                    {
                        "name": "r2_lead", "label": "lead", "digest": "d_lead", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.050, "hl_delta": 0.050,
                        "probe_pass_rate": 1.0, "probe_feasible": True, "diag_feasible": True, "feasible": True,
                        "probe_deficit": 0.0,
                        "task_probes": {t: {"probe_pass_rate": 1.0, "probe_passed": True} for t in s2_tasks},
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.050} for t in s2_tasks],
                    },
                    {
                        "name": "r2_lose", "label": "lose", "digest": "d_lose", "beats_incumbent": False,
                        "paired": 4, "better": 0, "total_tasks": 4, "mean_delta": -0.005, "hl_delta": -0.005,
                        "probe_pass_rate": 1.0, "probe_feasible": True, "diag_feasible": True, "feasible": True,
                        "probe_deficit": 0.0,
                        "task_probes": {t: {"probe_pass_rate": 1.0, "probe_passed": True} for t in s2_tasks},
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": -0.005} for t in s2_tasks],
                    },
                ],
            },
        ]
        chosen = relay_mod.select_finalists(
            stages, limit=1, min_delta=0.005, task_cap=0.03, required_probe_pass_rate=0.96
        )
        self.assertEqual([c["digest"] for c in chosen], ["d_lead"])
        self.assertTrue(chosen[0]["relay_origin"]["h2h_champion"])
        self.assertTrue(chosen[0]["relay_origin"]["feasible"])

        # Critic #3: first-class status == "tool_loop_aborted" accepted by fold.SCORED_STATUSES and beam_mod!
        self.assertIn("tool_loop_aborted", SCORED_STATUSES)
        inc_score = beam_mod._incumbent_score_from_episodes(
            [
                {
                    "harness": "h_inc",
                    "task": "t0",
                    "status": "tool_loop_aborted",
                    "score": 0.28,
                    "score_status": "ok",
                }
            ],
            "h_inc",
        )
        self.assertAlmostEqual(inc_score or 0.0, 0.28, places=6)

        # Sign-honest auto_fast_track: fires on negative & near-zero lift, stays off on positive lift
        def _mk_view(overs: list[float], *, tpl: float = 0.22) -> dict:
            return {
                "incumbent": "h1",
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": "h1",
                        "incumbent_after": "h1",
                        "plan": {"fast_track": False},
                        "episodes": [
                            {
                                "episode": f"ep:{i}",
                                "harness": "h1",
                                "role": "incumbent",
                                "task": f"t{i}",
                                "status": "finished",
                                "score": tpl + v,
                                "predictions": f"p{i}.npz",
                                "score_status": "ok",
                                "scored_start": False,
                                "fast_track": False,
                            }
                            for i, v in enumerate(overs)
                        ],
                        "template_attribution": {
                            "arms": {
                                "incumbent": {
                                    "harness": "h1",
                                    "tasks": {
                                        f"t{i}": {
                                            "episode_count": 2,
                                            "episode_mean": tpl + v,
                                            "episode_over_template": v,
                                            "template": {"status": "ok", "score": tpl},
                                        }
                                        for i, v in enumerate(overs)
                                    },
                                }
                            }
                        },
                    }
                ],
            }

        self.assertTrue(loop_mod._auto_fast_track_status(_mk_view([-0.0165] * 8, tpl=0.0596), min_delta=0.005)[0])
        self.assertFalse(
            loop_mod._auto_fast_track_status(
                _mk_view([0.008, 0.009, 0.007, 0.006, 0.009, 0.011, -0.002, -0.002], tpl=0.2065),
                min_delta=0.005,
            )[0]
        )


# ---------------------------------------------------------------------------
# Seam 3: WS-4 (Mode B Training/Broker/ecotk) -> WS-5 (Evolver Docs & Notes)
# ---------------------------------------------------------------------------


class TestV30Seam3ModeBSparseTrainingSafeDiscoveryBlendAndEvolverDocs(unittest.TestCase):
    def test_sparse_multivariate_masked_training_honest_policy_safe_discovery_ecotk_and_evolver_docs(self) -> None:
        # 1) WS-4 sparse 3-target sequence dataset + BuiltinSequenceModel handles 80%-NaN target 2 without blackout
        rng = np.random.default_rng(309)
        n_rows = 120
        hist = np.column_stack([
            15.0 + np.sin(np.arange(n_rows) * 0.15) + rng.normal(0.0, 0.1, n_rows),
            8.0 + np.cos(np.arange(n_rows) * 0.15) + rng.normal(0.0, 0.1, n_rows),
            np.where(np.arange(n_rows) % 5 == 0, 20.0 + rng.normal(0.0, 0.2, n_rows), np.nan),
        ])
        spec_seq = {"targets": ["t0", "t1", "t2"], "horizons": [1, 3], "lookback": 8}
        ds = wm._prepare_torch_sequence_dataset(
            hist,
            3,
            [1, 3],
            {"lookback": 8, "predict_residuals": True},
            targets=["t0", "t1", "t2"],
        )
        self.assertIsNotNone(ds)
        assert ds is not None
        self.assertGreater(ds["ym"].shape[0], 70)
        self.assertGreater(float(ds["ym"][:, :, 0].mean()), 0.9)
        self.assertLess(float(ds["ym"][:, :, 2].mean()), 0.25)

        seq_mdl = wm.BuiltinSequenceModel(lookback=8, targets=["t0", "t1", "t2"], horizons=[1, 3])
        seq_mdl.fit(hist)
        pred_seq = seq_mdl.predict(hist)
        self.assertEqual(pred_seq.shape, (3, 2))
        self.assertTrue(bool(np.all(np.isfinite(pred_seq))))

        # 2) Critic #6: _compute_tabular_policy_enforced ignores uncompiled caller-only per_target_masked_indices
        pol = {"t0": {"u0": "masked"}}
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                {"action_policy": pol, "per_target_masked_indices": {"t0": [1]}},
                {},
                {},
                n_input_features=4,
            )
        )
        self.assertTrue(
            wm._compute_tabular_policy_enforced(
                {"action_policy": pol},
                {"arch_cfg": {"input_mask": [1.0, 0.0, 1.0, 1.0]}},
                {},
                n_input_features=4,
            )
        )

        # 3) WS-4 + Critic #4: _list_compliant_artifacts excludes unsafe probe_passed=False & unenforced policies,
        #    while admitting legitimate control_blind=True + standalone_action_probes_na=True + blend_probe_safe=True!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(device="cpu", cache=cache, artifacts=arts)
            try:
                weights = {"w": np.array([1.0], dtype=np.float64)}
                # Unsafe: probe_passed=False (not control_blind blend-safe)
                arts.save(
                    name="unsafe_probe",
                    kind="sequence_forecaster",
                    trainer="dlinear_revin",
                    weights=weights,
                    weights_filename="weights.safetensors",
                    config=spec_seq,
                    metrics={"probe_passed": False, "probe_pass_rate": 0.40, "control_blind": False},
                    train_tasks=["t_demo"],
                    feature_schema={},
                )
                # Unsafe: control_blind=True WITHOUT blend_probe_safe=True
                arts.save(
                    name="unsafe_cb_noblend",
                    kind="sequence_forecaster",
                    trainer="dlinear_revin",
                    weights=weights,
                    weights_filename="weights.safetensors",
                    config=spec_seq,
                    metrics={
                        "probe_passed": False,
                        "probe_pass_rate": 0.0,
                        "control_blind": True,
                        "standalone_action_probes_na": True,
                        "blend_probe_safe": False,
                    },
                    train_tasks=["t_demo"],
                    feature_schema={},
                )
                # SAFE (Critic #4): control_blind=True + standalone_action_probes_na=True + blend_probe_safe=True!
                arts.save(
                    name="safe_cb_blend",
                    kind="sequence_forecaster",
                    trainer="dlinear_revin",
                    weights=weights,
                    weights_filename="weights.safetensors",
                    config=spec_seq,
                    metrics={
                        "probe_passed": False,
                        "probe_pass_rate": 0.0,
                        "control_blind": True,
                        "standalone_action_probes_na": True,
                        "blend_probe_safe": True,
                        "blend_w_hint": 0.25,
                    },
                    train_tasks=["t_demo"],
                    feature_schema={},
                )
                # SAFE: normal probe_passed=True
                arts.save(
                    name="safe_normal",
                    kind="sequence_forecaster",
                    trainer="timexer_revin",
                    weights=weights,
                    weights_filename="weights.safetensors",
                    config=spec_seq,
                    metrics={"probe_passed": True, "probe_pass_rate": 0.90, "standalone_uq_mean": 0.14},
                    train_tasks=["t_demo"],
                    feature_schema={},
                )

                safe_list = broker._list_compliant_artifacts(arts, None, include_unsafe=False)
                safe_names = {a["name"] for a in safe_list}
                self.assertEqual(safe_names, {"safe_cb_blend", "safe_normal"})
                cb_row = next(a for a in safe_list if a["name"] == "safe_cb_blend")
                self.assertTrue(cb_row["control_blind"])
                self.assertTrue(cb_row["blend_probe_safe"])
                self.assertTrue(cb_row["safe_for_inference"])

                all_list = broker._list_compliant_artifacts(arts, None, include_unsafe=True)
                self.assertEqual(len(all_list), 4)
            finally:
                broker.close()

        # 4) WS-4 ecotk.models exact EcoGym scoring.skill parity, scale invariance & positive-scale probe invariance
        ecotk_models = _load_ecotk_models()
        n = 60
        bl_big = np.full(n, 600.0)
        y_big = bl_big + rng.normal(0.0, 50.0, size=n)
        base_big = bl_big + 0.65 * (y_big - bl_big) + rng.normal(0.0, 10.0, size=n)
        art_big = bl_big + 0.85 * (y_big - bl_big) + rng.normal(0.0, 8.0, size=n)

        scale_small = 1e-3
        y_small = y_big * scale_small
        bl_small = bl_big * scale_small
        base_small = base_big * scale_small
        art_small = art_big * scale_small

        w_map = ecotk_models.select_skill_blend_weights(
            {("big", 1): y_big, ("small", 1): y_small},
            {("big", 1): base_big, ("small", 1): base_small},
            {("big", 1): art_big, ("small", 1): art_small},
            {("big", 1): bl_big, ("small", 1): bl_small},
        )
        self.assertAlmostEqual(w_map[("big", 1)], w_map[("small", 1)], places=12)
        w_opt = w_map[("big", 1)]
        blend_pred = (1.0 - w_opt) * base_big + w_opt * art_big
        rmse_base = float(np.sqrt(np.mean((bl_big - y_big) ** 2)))
        rmse_blend = float(np.sqrt(np.mean((blend_pred - y_big) ** 2)))
        self.assertGreater(scoring_skill(rmse_blend, rmse_base), 0.0)

        # Adversarial negative-correlation residuals still clamp scale >= scale_min > 0 (preserving probe sign!)
        cal = ecotk_models.calibrate_artifact_residuals(
            {("t", 1): y_big},
            {("t", 1): bl_big - (y_big - bl_big)},
            {("t", 1): bl_big},
            scale_min=0.25,
        )
        sc_val, _sh_val = cal[("t", 1)]
        self.assertGreaterEqual(sc_val, 0.25)

        # 5) WS-5 evolver docs, Critic #1 snippet anti-spoof fix, and scoped experience notes
        bench = synthetic_bench(frame=synthetic_frame(days=40))
        preview = evolver_mod._build_train_prefix_schema_preview([bench])
        snippet = preview["sandbox_py_contract_snippet"]
        ast.parse(snippet, filename="sandbox_py_contract_snippet.py")
        # Critic #1: snippet MUST NOT teach tautological `bool(cfg.get('action_policy'))` spoofing!
        self.assertNotIn("bool(cfg.get('action_policy'))", snippet)
        self.assertIn("'action_policy_enforced': False", snippet)

        suite_stub = SimpleNamespace(
            id="demo", title="Demo", train=(bench.task.id,), holdout=(), gates=SuiteGates()
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                model_acquire_enabled=True,
                enabled_models=("dlinear_revin", "timexer_revin", "tabm"),
            )
            ctx_stub = ModelToolsContext(
                cfg,
                run_id="evo:v30_integ_brief",
                generation=2,
                artifacts=artifacts_mod.ArtifactStore(Path(tmp) / "arts"),
            )
            md = evolver_mod.brief(
                generation=2,
                suite=suite_stub,
                tasks=[bench.task],
                benches={bench.task.id: bench},
                names=("a", "b"),
                repeats=1,
                episode_minutes=15,
                episode_tokens=100_000,
                model=None,
                incumbent=load_seed(),
                limits=judge_mod.Limits(),
                forbidden=(),
                minutes=20,
                tokens=100_000,
                deadline=clock.now() + 1200.0,
                model_context=ctx_stub,
                has_model_artifacts=True,
                has_model_trainers=True,
                model_artifact_count=1,
                model_acquire_enabled=True,
            )
            self.assertIn("predict_artifact_batch", md)
            self.assertIn("select_skill_blend_weights", md)
            self.assertIn("calibrate_artifact_residuals", md)

        scoped = exp_mod.scope_mode_b_note(
            "Mode B train_standalone_model(dlinear_revin) 证伪：反事实探针 0%",
            trainer="dlinear_revin",
            feature_schema_version="seq_v1",
            action_policy_enforced=False,
        )
        self.assertTrue(
            exp_mod.mode_b_falsification_applies(
                scoped["mode_b_scope"],
                {
                    "trainer": "dlinear_revin",
                    "feature_schema_version": "seq_v1",
                    "action_policy_enforced": False,
                },
            )
        )
        self.assertFalse(
            exp_mod.mode_b_falsification_applies(
                scoped["mode_b_scope"],
                {
                    "trainer": "dlinear_revin",
                    "feature_schema_version": "seq_v2",
                    "action_policy_enforced": True,
                },
            )
        )


if __name__ == "__main__":
    unittest.main()
