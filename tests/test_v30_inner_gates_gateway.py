"""V30 regression and invariant tests for WS-2 (inner loop, canonical outcome, gateway budget, gates).

Covers every V30 Pillar 1.1, Pillar 2, and Pillar 3 invariant:
1. Canonical outcome (``episodes.outcome``): ``EpisodeOutcome``, ``episode_has_accepted_submission``
   (immune to archived rejected submits), ``is_provider_starved`` (relative throughput + uncompensated
   stall/throttle delay + ``tool_loop_aborted`` immunity), and ``classify_episode_outcome`` (all 6
   strictly ex-ante ``infra_valid=False`` conditions, legacy/new ``tool_loop_aborted`` normalization,
   zero conditioning on hidden score ``Y`` or hidden probes).
2. First-class ``status == "tool_loop_aborted"`` and ``accepted_submissions`` count in ``agent.py``
   and ``runner.py``, plus runner starvation delegation to ``episodes.outcome``.
3. Run-lifetime calibrated stream budget & sibling throttle channel (``gateway.py``):
   - 200 fast calls (44 tok/s) + 150 slow calls (22 tok/s) keeps ``ref_tps ~ 44 tok/s`` (never flushes!);
   - ``throttle_compensated_seconds()`` extends up to ``min(0.50 * base_budget, 900s)`` while
     ``slow_wait_compensated_seconds()`` stays ``<= 240s`` and joint cap stays ``<= stall_compensation_cap``;
   - Verbosity (50k tokens at nominal speed) and natively slow (18 tok/s) models receive ``0.0s``;
   - ``ECOGYM_BASELINE_STREAM_TPS`` override & ``to_dict()`` throttle exports;
   - ``_UpstreamLimiter`` TCP slow-start recovery below ``min_inflight`` (2 OKs / <=10s cooldown)
     and standard additive recovery (6 OKs) above ``min_inflight``;
   - Dead ``EARLY_PACING_MIN_BUDGET_ELAPSED_SHARE`` deleted.
4. Inner gate engine & canonical collapse guard (``tools.py``, ``evaluation/gates.py``):
   - Sparse ``paired_block_se_stats`` with offline ``eligible == 0`` cells never produces NaN SEs;
   - Non-short-circuiting ``walk_forward_selection`` in BOTH Phase 1 (``_two_fold_prelim=True``)
     and Phase 2 (accumulating all failing fold + probe gates in ``failed_gates``), 3 disjoint
     ``pre_regime`` values, and deletion of the 5 redundant override flags;
   - Non-blocking ``blend_opportunity`` advisory replacing ``blend_shrinkage_beats_replacement``;
   - ``_pre_invalid_diagnostics`` surfaced on all 4+ ``pre_fold_invalid`` return paths;
   - ``_empty_local_selection`` comparing against healthy ``start_pre`` (``start_pre - PRE_MAX_LOSS_CAP``);
   - ``gates.check_local_collapse`` & single canonical ``CALIBRATED_PROBE_FLOOR == 0.50``.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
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
from ecogym.episodes.gateway import (
    BASELINE_STREAM_TPS_ENV,
    EARLY_PACING_LLM_WAIT_SHARE,
    EARLY_PACING_MAX_REMAINING_SHARE,
    SLOW_WAIT_COMPENSATION_MAX_SECONDS,
    THROTTLE_COMPENSATION_MAX_SECONDS,
    Gateway,
    GatewayTimeouts,
    _throughput_tracker_for,
    _ThroughputTracker,
    _UpstreamLimiter,
)
from ecogym.episodes.judge import Limits
from ecogym.episodes.outcome import (
    EpisodeOutcome,
    classify_episode_outcome,
    episode_has_accepted_submission,
    is_provider_starved,
)
from ecogym.episodes.runner import (
    EpisodeConfig,
    _gateway_telemetry,
    _is_slow_stream_provider_starved,
    run_episode,
)
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import (
    PRE_MAX_LOSS_CAP,
    RECOVERY_SCORE_FLOOR,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    _pre_invalid_diagnostics,
    paired_block_se_stats,
    walk_forward_selection,
)
from ecogym.evaluation.gates import (
    CALIBRATED_PROBE_FLOOR,
    LocalCollapseVerdict,
    check_local_collapse,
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
    targets: tuple[str, ...] = ("signal_a",),
    horizon_errors: dict[int, list[float]] | None = None,
    signed_errors: np.ndarray | None = None,
    cell_eligible: np.ndarray | None = None,
) -> Evaluation:
    """Build a synthetic Evaluation whose per-cell RMSE skill equals ``1.0 - |err|``."""

    n_blocks = len(block_errors)
    n_orig = n_blocks * origins_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), origins_per_block)
    times = np.arange(n_orig, dtype=np.int64)
    cells = tuple(Cell(t, h) for t in targets for h in horizons)
    n_cells = len(cells)
    baseline = np.zeros((n_cells, n_orig), dtype=np.float64)
    observed = np.ones((n_cells, n_orig), dtype=np.float64)
    if signed_errors is not None:
        predicted = observed - np.asarray(signed_errors, dtype=np.float64)
    else:
        rows: list[np.ndarray] = []
        for _t in targets:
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
        cell_eligible=cell_eligible,
    )
    return Evaluation(Genome("v30-synth"), stage, predicted, np.zeros(n_cells, dtype=np.int64))


def _make_empty_eval(stage_name: str = "calibration_uq") -> Evaluation:
    cells = (Cell("signal_a", 1),)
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
        Genome("v30-empty"),
        stage,
        np.empty((1, 0), dtype=np.float64),
        np.zeros(1, dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# 1. Pillar 1.1: Canonical Outcome, Accepted Submissions & Starvation
# ---------------------------------------------------------------------------


class TestV30CanonicalOutcome(unittest.TestCase):
    def test_episode_has_accepted_submission_not_fooled_by_rejected_submits(self) -> None:
        # Archived rejected submissions (submissions > 0, accepted_submissions == 0, scored.start is True) -> False!
        self.assertFalse(
            episode_has_accepted_submission(
                {"status": "timeout", "submissions": 2, "accepted_submissions": 0, "scored_start": True},
                scored={"start": True, "digest": "start_dig", "n": None},
            )
        )
        self.assertFalse(
            episode_has_accepted_submission(
                {"status": "timeout", "submissions": 1},
                scored={"start": True},
            )
        )
        # Missing-program scored record (start=False, digest=None, n=None) -> False!
        self.assertFalse(
            episode_has_accepted_submission(
                {"status": "finished", "submissions": 0, "accepted_submissions": 0},
                scored={"start": False, "digest": None, "n": None},
            )
        )
        # True cases: accepted_submissions > 0, scored.start is False, auto_ratchet, auto_workspace_ratchet
        self.assertTrue(
            episode_has_accepted_submission({"status": "finished", "submissions": 2, "accepted_submissions": 1})
        )
        self.assertTrue(
            episode_has_accepted_submission(
                {"status": "finished", "submissions": 1},
                scored={"start": False, "digest": "cand_dig", "n": 1},
            )
        )
        self.assertTrue(episode_has_accepted_submission({"status": "timeout"}, scored={"start": False}))
        self.assertTrue(
            episode_has_accepted_submission(
                {"status": "timeout", "submissions": 0, "accepted_submissions": 0},
                scored={"start": True, "auto_ratchet": True},
            )
        )
        self.assertTrue(
            episode_has_accepted_submission({"status": "tool_loop_aborted", "auto_workspace_ratchet": True})
        )

    def test_classify_episode_outcome_all_six_ex_ante_conditions(self) -> None:
        # Healthy cleanly finished episode
        ok_ep = {
            "status": "finished",
            "exit_code": 0,
            "local_evaluations": 3,
            "submissions": 1,
            "accepted_submissions": 1,
            "uncompensated_lost_seconds": 10.0,
            "budget_seconds": 1800.0,
        }
        res_ok = classify_episode_outcome(ok_ep, scored={"start": False})
        self.assertIsInstance(res_ok, EpisodeOutcome)
        self.assertTrue(res_ok.infra_valid)
        self.assertEqual(res_ok.invalid_reason, "")
        self.assertTrue(res_ok.has_accepted_submission)

        # Condition 1: infra_failed / error / crashed / interrupted
        for bad_status in ("infra_failed", "error", "crashed", "interrupted"):
            out = classify_episode_outcome({"status": bad_status, "local_evaluations": 5})
            self.assertFalse(out.infra_valid, bad_status)
            self.assertIn(bad_status, out.invalid_reason)

        # Condition 2: provider_starved (relative degradation + uncompensated throttle delay, zero accepted submission)
        starved_ep = {
            "status": "timeout",
            "exit_code": -9,
            "local_evaluations": 2,
            "submissions": 0,
            "accepted_submissions": 0,
            "ttfb_excess_seconds": 0.0,
            "stream_pause_seconds": 0.0,
            "throttle_excess_seconds": 720.0,
            "throttle_compensated_seconds": 120.0,  # uncomp = 600 >= 0.30 * 1800 = 540
            "streaming_tokens_per_sec": 23.0,  # < 0.65 * 46.0 = 29.9
            "baseline_stream_tps": 46.0,
            "budget_seconds": 1800.0,
        }
        out_starved = classify_episode_outcome(starved_ep, scored={"start": True})
        self.assertTrue(out_starved.provider_starved)
        self.assertFalse(out_starved.infra_valid)
        self.assertEqual(out_starved.invalid_reason, "provider_starved")

        # Condition 3: uncompensated_lost_seconds > 0.25 * budget_seconds
        out_lost = classify_episode_outcome(
            {
                "status": "finished",
                "exit_code": 0,
                "local_evaluations": 2,
                "uncompensated_lost_seconds": 451.0,
                "budget_seconds": 1800.0,
            }
        )
        self.assertFalse(out_lost.infra_valid)
        self.assertEqual(out_lost.invalid_reason, "uncompensated_lost_seconds")
        out_lost_ok = classify_episode_outcome(
            {
                "status": "finished",
                "exit_code": 0,
                "local_evaluations": 2,
                "uncompensated_lost_seconds": 450.0,
                "budget_seconds": 1800.0,
            }
        )
        self.assertTrue(out_lost_ok.infra_valid)

        # Condition 4: tool_loop_aborted (both new status and legacy timeout+termination_reason)
        new_tla = classify_episode_outcome(
            {
                "status": "tool_loop_aborted",
                "termination_reason": "tool_loop_aborted",
                "tool_loop_aborted": True,
                "throttle_excess_seconds": 900.0,
                "streaming_tokens_per_sec": 8.0,
                "budget_seconds": 1800.0,
            }
        )
        legacy_tla = classify_episode_outcome(
            {
                "status": "timeout",
                "termination_reason": "tool_loop_aborted",
                "throttle_excess_seconds": 900.0,
                "streaming_tokens_per_sec": 8.0,
                "budget_seconds": 1800.0,
            }
        )
        self.assertEqual(new_tla, legacy_tla)
        self.assertEqual(new_tla.status, "tool_loop_aborted")
        self.assertTrue(new_tla.tool_loop_aborted)
        self.assertFalse(new_tla.provider_starved)
        self.assertFalse(new_tla.infra_valid)
        self.assertEqual(new_tla.invalid_reason, "tool_loop_aborted")

        # Condition 4 exception: tool_loop_aborted WITH auto_workspace_ratchet=True stays infra_valid=True!
        recovered_tla = classify_episode_outcome(
            {
                "status": "tool_loop_aborted",
                "exit_code": 1,
                "tool_loop_aborted": True,
                "termination_reason": "tool_loop_aborted",
                "auto_workspace_ratchet": True,
            },
            scored={"start": False, "auto_workspace_ratchet": True},
        )
        self.assertTrue(recovered_tla.infra_valid)
        self.assertTrue(recovered_tla.has_accepted_submission)

        # Condition 5: timeout without accepted submission or kept_start (even with archived rejected submits!)
        timeout_rejected_sub = classify_episode_outcome(
            {
                "status": "timeout",
                "exit_code": -9,
                "local_evaluations": 3,
                "submissions": 1,
                "accepted_submissions": 0,
                "kept_start": False,
                "budget_seconds": 1800.0,
            },
            scored={"start": True},
        )
        self.assertFalse(timeout_rejected_sub.has_accepted_submission)
        self.assertFalse(timeout_rejected_sub.infra_valid)
        self.assertEqual(timeout_rejected_sub.invalid_reason, "timeout_without_accepted_submission")

        # Timeout WITH accepted submission OR WITH kept_start=True -> infra_valid=True!
        self.assertTrue(
            classify_episode_outcome(
                {"status": "timeout", "exit_code": -9, "submissions": 1, "accepted_submissions": 1},
                scored={"start": False},
            ).infra_valid
        )
        self.assertTrue(
            classify_episode_outcome(
                {"status": "timeout", "exit_code": -9, "submissions": 0, "kept_start": True},
                scored={"start": True},
            ).infra_valid
        )

        # Condition 6: finished + not fast_track + explicitly recorded local_evaluations==0 + subs==0 + not kept_start
        premature = classify_episode_outcome(
            {
                "status": "finished",
                "exit_code": 0,
                "local_evaluations": 0,
                "submissions": 0,
                "accepted_submissions": 0,
                "kept_start": False,
            }
        )
        self.assertFalse(premature.infra_valid)
        self.assertEqual(premature.invalid_reason, "zero_work_premature_exit")

        # Condition 6 exemptions: fast_track=True, local_evaluations>=1, kept_start=True, or legacy omitted evals
        self.assertTrue(
            classify_episode_outcome(
                {"status": "finished", "exit_code": 0, "fast_track": True, "local_evaluations": 0, "submissions": 0}
            ).infra_valid
        )
        self.assertTrue(
            classify_episode_outcome(
                {"status": "finished", "exit_code": 0, "local_evaluations": 1, "submissions": 0}
            ).infra_valid
        )
        self.assertTrue(
            classify_episode_outcome(
                {"status": "finished", "exit_code": 0, "local_evaluations": 0, "submissions": 0, "kept_start": True}
            ).infra_valid
        )
        self.assertTrue(classify_episode_outcome({"status": "finished", "exit_code": 0}).infra_valid)

    def test_strict_ex_ante_validity_never_conditions_on_hidden_score_or_probes(self) -> None:
        # Cleanly finished episode with terrible hidden score (-0.3452) and low hidden probe pass rate (0.10)
        # MUST remain infra_valid=True (zero selection bias!).
        bad_y_ep = {
            "status": "finished",
            "exit_code": 0,
            "local_evaluations": 4,
            "submissions": 1,
            "accepted_submissions": 1,
            "score": -0.3452,
            "probes": {"pass_rate": 0.10, "passed": False},
            "uncompensated_lost_seconds": 0.0,
            "budget_seconds": 1800.0,
        }
        out = classify_episode_outcome(bad_y_ep, scored={"start": False, "score": -0.3452})
        self.assertTrue(out.infra_valid)
        self.assertEqual(out.invalid_reason, "")

    def test_is_provider_starved_relative_vs_fallback_and_compensated(self) -> None:
        # 1) Calibrated diurnal throttling: 46 -> 23 tok/s with 600s uncompensated throttle delay -> STARVED!
        self.assertTrue(
            is_provider_starved(
                {
                    "status": "timeout",
                    "throttle_excess_seconds": 750.0,
                    "throttle_compensated_seconds": 150.0,
                    "streaming_tokens_per_sec": 23.0,
                    "baseline_stream_tps": 46.0,
                    "slow_call_count": 6,
                },
                budget_seconds=1800.0,
            )
        )
        # 2) Same 23 tok/s stream when throttle compensation recovers enough time (uncomp=150s < 540s) -> NOT starved!
        self.assertFalse(
            is_provider_starved(
                {
                    "status": "timeout",
                    "throttle_excess_seconds": 750.0,
                    "throttle_compensated_seconds": 600.0,
                    "streaming_tokens_per_sec": 23.0,
                    "baseline_stream_tps": 46.0,
                    "llm_wait_seconds": 900.0,
                    "slow_call_count": 6,
                },
                budget_seconds=1800.0,
            )
        )
        # 3) Natively slow 18 tok/s model at nominal 18 tok/s -> NOT starved (no hardcoded 20 tok/s blind spot)!
        self.assertFalse(
            is_provider_starved(
                {
                    "status": "timeout",
                    "throttle_excess_seconds": 0.0,
                    "throttle_compensated_seconds": 0.0,
                    "streaming_tokens_per_sec": 18.0,
                    "baseline_stream_tps": 18.0,
                    "llm_wait_seconds": 1200.0,
                    "slow_call_count": 8,
                    "local_evaluations": 2,
                },
                budget_seconds=1800.0,
            )
        )
        # 4) Uncalibrated fallback (< 12 tok/s) -> STARVED; (>= 12 tok/s without stall/throttle) -> NOT starved!
        self.assertTrue(
            is_provider_starved(
                {
                    "status": "timeout",
                    "streaming_tokens_per_sec": 9.5,
                    "llm_wait_seconds": 900.0,
                    "answered_calls": 6,
                    "ttfb_excess_seconds": 0.0,
                    "stream_pause_seconds": 0.0,
                },
                budget_seconds=1800.0,
            )
        )
        self.assertFalse(
            is_provider_starved(
                {
                    "status": "timeout",
                    "streaming_tokens_per_sec": 18.0,
                    "llm_wait_seconds": 900.0,
                    "answered_calls": 6,
                    "ttfb_excess_seconds": 0.0,
                    "stream_pause_seconds": 0.0,
                    "throttle_excess_seconds": 0.0,
                    "local_evaluations": 2,
                },
                budget_seconds=1800.0,
            )
        )
        # 5) tool_loop_aborted NEVER starved, even under extreme throttle/stall metrics!
        self.assertFalse(
            is_provider_starved(
                {
                    "status": "tool_loop_aborted",
                    "tool_loop_aborted": True,
                    "ttfb_excess_seconds": 800.0,
                    "throttle_excess_seconds": 900.0,
                    "streaming_tokens_per_sec": 5.0,
                },
                budget_seconds=1800.0,
                baseline_stream_tps=46.0,
            )
        )

    def test_agent_and_runner_emit_first_class_tool_loop_aborted_and_accepted_submissions(self) -> None:
        # 1) agent.run_agent emits status="tool_loop_aborted" + throttle fields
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
            gw.tool_loop_reason = "3 consecutive no-op shell turns"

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
            proj = session_telemetry_dict(sess)
            self.assertEqual(proj["status"], "tool_loop_aborted")
            self.assertEqual(tuple(proj.keys()), SESSION_TELEMETRY_KEYS)

        # 2) runner.run_episode emits status="tool_loop_aborted" & accurate accepted_submissions count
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
            fake_gw = Gateway(
                key="k", token="tok", log_path=tmp_path / "gw_tla.jsonl", stall_compensation_cap=900.0
            )
            fake_gw.tool_loop_aborted = True
            fake_gw.tool_loop_reason = "3 consecutive no-op shell turns"
            fake_gw.answered = 10
            fake_gw.throttle_excess_seconds = 120.0
            fake_gw._throttle_events.append((clock.now() - 2.0, 120.0))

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

            orig_init = tools_mod.EpisodeTools.__init__

            def _patched_tools_init(self_t: Any, *args: Any, **kwargs: Any) -> None:
                orig_init(self_t, *args, **kwargs)
                # 2 archived submissions: 1 rejected (passed=False) + 1 accepted (passed=True)
                self_t.submissions = [
                    {
                        "n": 1,
                        "digest": "rej1",
                        "program": str(self_t.start["program"]),
                        "accepted": True,
                        "local": {"score": 0.15},
                        "local_selection": {"passed": False, "reason": "overall_gain_below_margin"},
                    },
                    {
                        "n": 2,
                        "digest": "acc2",
                        "program": str(self_t.start["program"]),
                        "accepted": True,
                        "local": {"score": 0.25},
                        "local_selection": {"passed": True, "reason": "passed", "candidate_score": 0.25},
                    },
                ]

            def _fake_run_agent(*, on_start: Any, on_close: Any, **_kw: Any) -> Session:
                on_start({"dsh": "0.1", "profile": "test"})
                on_close()
                return Session(
                    status="tool_loop_aborted",
                    exit_code=1,
                    killed=False,
                    seconds=500.0,
                    tokens=4000,
                    metered_tokens=1500,
                    llm_calls=10,
                    answered_calls=10,
                    failed_calls=0,
                    refused_calls=0,
                    final_text="",
                    trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                    activity={},
                    termination_reason="tool_loop_aborted",
                    tool_loop_aborted=True,
                    tool_loop_reason="3 consecutive no-op shell turns",
                )

            fake_rep = {
                "stage": "model_selection",
                "judge_protocol": "causal_stream/2",
                "status": "ok",
                "origins": 10,
                "score": 0.25,
                "interval": [0.2, 0.3],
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
                mock.patch.object(tools_mod.EpisodeTools, "__init__", _patched_tools_init),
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
            self.assertEqual(res["submissions"], 2)
            self.assertEqual(res["accepted_submissions"], 1)
            self.assertEqual(res["stats"]["accepted_submissions"], 1)
            self.assertAlmostEqual(res["throttle_excess_seconds"], 120.0, places=1)
            self.assertAlmostEqual(res["throttle_compensated_seconds"], 120.0, places=1)

        # Verify runner deleted hardcoded 20.0 tok/s blind-spot constant & delegates to episodes.outcome
        self.assertFalse(hasattr(runner_mod, "SLOW_STARVE_HEALTHY_THROUGHPUT_TOK_PER_SEC"))
        empty_tools = SimpleNamespace(
            evaluations=0, submissions=[], kept_start=None, final=lambda: None, best_passing_eval=lambda: None
        )
        throttled_sess = SimpleNamespace(
            status="timeout",
            answered_calls=10,
            slow_call_count=6,
            llm_wait_seconds=1200.0,
            ttfb_excess_seconds=0.0,
            stream_pause_seconds=0.0,
            throttle_excess_seconds=720.0,
            throttle_compensated_seconds=120.0,
            baseline_stream_tps=46.0,
            output_tokens=27_600,  # 23.0 tok/s < 0.65 * 46.0
        )
        starved_del, telem_del = _is_slow_stream_provider_starved(throttled_sess, empty_tools, 1800.0)
        self.assertTrue(starved_del, telem_del)
        self.assertAlmostEqual(telem_del["streaming_tokens_per_sec"], 23.0, places=1)


# ---------------------------------------------------------------------------
# 2. Pillar 2: Run-Lifetime Stream Budget Calibration & Fast-Recovery AIMD
# ---------------------------------------------------------------------------


class TestV30LifetimeThroughputBudgetAndAimd(unittest.TestCase):
    def test_lifetime_throughput_persistence_200_fast_then_150_slow(self) -> None:
        # 1) Direct _ThroughputTracker check: 200 fast (44 tok/s) + 150 slow (22 tok/s)
        tracker = _ThroughputTracker()
        for _ in range(7):
            tracker.observe(44.0)
        self.assertIsNone(tracker.reference_tps())  # n < 8 not yet calibrated
        tracker.observe(44.0)
        self.assertAlmostEqual(tracker.reference_tps() or 0.0, 44.0, places=2)
        for _ in range(192):
            tracker.observe(44.0)
        # 150 slow calls flush the 60-call recent deque completely, yet reservoir retains P80 = 44.0!
        for _ in range(150):
            tracker.observe(22.0)
        self.assertAlmostEqual(tracker.reference_tps() or 0.0, 44.0, places=2)

        # Deterministic reservoir retention beyond maxlen=2,000 (1,000 fast + 1,500 slow = 2,500)
        t_a = _ThroughputTracker()
        t_b = _ThroughputTracker()
        for t in (t_a, t_b):
            for _ in range(1000):
                t.observe(44.0)
            for _ in range(1500):
                t.observe(22.0)
        self.assertEqual(t_a.reference_tps(), t_b.reference_tps())
        self.assertAlmostEqual(t_a.reference_tps() or 0.0, 44.0, places=2)

        # 2) Full Gateway integration: sibling throttle_compensated_seconds reaches up to 900s
        #    while slow_wait_compensated_seconds stays <= 240s and joint cap <= stall_compensation_cap!
        unique_pool = ("https", f"v30-throttle-persist-{id(self)}.local", 443, "")
        unique_model = "test-model-persist"
        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 100.0
            base_budget = 1800.0
            gw = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "throttle_persist.jsonl",
                deadline=t0 + base_budget,
                model_ref=unique_model,
            )
            GatewayTimeouts().apply(gw, base_budget=base_budget)
            self.assertAlmostEqual(gw.stall_compensation_cap, 900.0, places=1)
            self.assertAlmostEqual(gw.slow_wait_compensation_cap, SLOW_WAIT_COMPENSATION_MAX_SECONDS, places=1)
            self.assertAlmostEqual(gw.throttle_compensation_cap, THROTTLE_COMPENSATION_MAX_SECONDS, places=1)
            try:
                # 200 fast calls at 44 tok/s (2200 tokens in 50s)
                for i in range(200):
                    gw.record(
                        {
                            "status": 200,
                            "model": unique_model,
                            "reply": {"message": {"content": "fast"}},
                            "usage": {"completion_tokens": 2200, "total_tokens": 2500},
                            "seconds": 50.0,
                            "first_byte_seconds": 0.0,
                        },
                        started=t0 + i * 0.01,
                        ended=t0 + i * 0.01 + 0.005,
                        pool_key=unique_pool,
                    )
                self.assertAlmostEqual(gw.throttle_excess_seconds, 0.0, places=2)
                self.assertAlmostEqual(gw.throttle_compensated_seconds(include_ongoing=False), 0.0, places=2)
                self.assertAlmostEqual(gw.baseline_stream_tps or 0.0, 44.0, places=1)

                # 150 slow calls at 22 tok/s (2200 tokens in 100s -> throttle_delta ~41.18s each!)
                for j in range(150):
                    gw.record(
                        {
                            "status": 200,
                            "model": unique_model,
                            "reply": {"message": {"content": "slow"}},
                            "usage": {"completion_tokens": 2200, "total_tokens": 2500},
                            "seconds": 100.0,
                            "first_byte_seconds": 0.0,
                        },
                        started=t0 + 10.0 + j * 0.01,
                        ended=t0 + 10.0 + j * 0.01 + 0.005,
                        pool_key=unique_pool,
                    )
                # ref_tps stays ~44 tok/s after 150 slow calls!
                self.assertAlmostEqual(gw.baseline_stream_tps or 0.0, 44.0, places=1)
                self.assertGreater(gw.throttle_excess_seconds, 5000.0)
                # Sibling throttle channel extends past 240s all the way to 900s (not choked at 240s!)
                self.assertAlmostEqual(gw.slow_wait_compensated_seconds(include_ongoing=False), 0.0, places=1)
                self.assertAlmostEqual(gw.throttle_compensated_seconds(include_ongoing=False), 900.0, places=1)
                self.assertAlmostEqual(gw.compensated_seconds(include_ongoing=False), 900.0, places=1)

                gdict = gw.to_dict()
                self.assertAlmostEqual(gdict["baseline_stream_tps"], 44.0, places=1)
                self.assertGreater(gdict["throttle_excess_seconds"], 5000.0)
                self.assertAlmostEqual(gdict["throttle_compensated_seconds"], 900.0, places=1)
                self.assertTrue(gdict["throttle_cap_saturated"])

                # Joint cap invariant: adding TTFB slow_wait never pushes compensated_seconds > stall_compensation_cap!
                gw._compensated_slow_wait_seconds = 400.0
                gw._compensated_slow_wait_events.append((t0 + 20.0, 400.0))
                self.assertAlmostEqual(gw.slow_wait_compensated_seconds(include_ongoing=False), 240.0, places=1)
                self.assertAlmostEqual(gw.throttle_compensated_seconds(include_ongoing=False), 660.0, places=1)
                self.assertAlmostEqual(gw.compensated_seconds(include_ongoing=False), 900.0, places=1)

                telem = _gateway_telemetry(SimpleNamespace(), gw)
                self.assertAlmostEqual(telem["baseline_stream_tps"], 44.0, places=1)
                self.assertAlmostEqual(telem["throttle_compensated_seconds"], 660.0, places=1)
                self.assertTrue(telem["throttle_cap_saturated"])
            finally:
                gw.close()

    def test_verbosity_at_nominal_speed_and_natively_slow_model_get_zero_throttle_comp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 100.0
            # 1) Verbose agent: 50,000 output tokens at nominal 44 tok/s -> 0.0s throttle compensation!
            pool_fast = ("https", f"v30-verbose-{id(self)}.local", 443, "")
            model_fast = "fast-nominal-model"
            gw_fast = Gateway(
                key=None, token="tok", log_path=Path(tmp) / "verbose.jsonl", stall_compensation_cap=900.0
            )
            try:
                for i in range(10):
                    gw_fast.record(
                        {
                            "status": 200,
                            "model": model_fast,
                            "reply": {"message": {"content": "ok"}},
                            "usage": {"completion_tokens": 2200},
                            "seconds": 50.0,
                        },
                        started=t0 + i,
                        ended=t0 + i + 0.1,
                        pool_key=pool_fast,
                    )
                # Huge 50k-token ramble at nominal 44 tok/s (50000 / 44 = 1136.36s)
                gw_fast.record(
                    {
                        "status": 200,
                        "model": model_fast,
                        "reply": {"message": {"content": "ramble"}},
                        "usage": {"completion_tokens": 50_000},
                        "seconds": 50_000.0 / 44.0,
                    },
                    started=t0 + 20.0,
                    ended=t0 + 20.1,
                    pool_key=pool_fast,
                )
                self.assertAlmostEqual(gw_fast.throttle_excess_seconds, 0.0, places=3)
                self.assertAlmostEqual(gw_fast.throttle_compensated_seconds(include_ongoing=False), 0.0, places=3)
            finally:
                gw_fast.close()

            # 2) Natively slow 18 tok/s model all day -> ref_tps ≈ 18.0 -> 0.0s throttle compensation!
            pool_slow = ("https", f"v30-native-slow-{id(self)}.local", 443, "")
            model_slow = "native-slow-model"
            gw_slow = Gateway(
                key=None, token="tok", log_path=Path(tmp) / "native_slow.jsonl", stall_compensation_cap=900.0
            )
            try:
                for i in range(20):
                    gw_slow.record(
                        {
                            "status": 200,
                            "model": model_slow,
                            "reply": {"message": {"content": "slow-ok"}},
                            "usage": {"completion_tokens": 1800},
                            "seconds": 100.0,
                        },
                        started=t0 + i,
                        ended=t0 + i + 0.1,
                        pool_key=pool_slow,
                    )
                self.assertAlmostEqual(gw_slow.baseline_stream_tps or 0.0, 18.0, places=1)
                self.assertAlmostEqual(gw_slow.throttle_excess_seconds, 0.0, places=3)
                self.assertAlmostEqual(gw_slow.throttle_compensated_seconds(include_ongoing=False), 0.0, places=3)
            finally:
                gw_slow.close()

            # 3) Env override ECOGYM_BASELINE_STREAM_TPS
            with mock.patch.dict(os.environ, {BASELINE_STREAM_TPS_ENV: "55.0"}, clear=False):
                tr = _throughput_tracker_for(("https", f"v30-env-{id(self)}.local", 443, ""), "env-model")
                self.assertAlmostEqual(tr.reference_tps() or 0.0, 55.0, places=2)

    def test_aimd_tcp_slow_start_below_min_inflight_and_additive_above(self) -> None:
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
        # Drop 16 -> 8 -> 4 -> 2 -> 1 via 429 burst
        for t_val, expected in ((100.0, 8), (103.0, 4), (106.0, 2), (109.0, 1)):
            lim.inflight = 1
            lim.release(ok=False, now=t_val, status_code=429)
            self.assertEqual(lim.limit, expected)

        # Below min_inflight=4: TCP slow-start recovers 1 -> 2 -> 3 -> 4 in 6 calls (2 OKs each, <=10s cooldown)!
        t = 120.0  # 120 - 109 = 11 >= min(15, 10) = 10s
        for expected_limit in (2, 3, 4):
            lim.inflight = 1
            lim.release(ok=True, now=t)
            self.assertEqual(lim.limit, expected_limit - 1)  # 1st OK not yet 2
            lim.inflight = 1
            lim.release(ok=True, now=t + 0.5)
            self.assertEqual(lim.limit, expected_limit)  # 2nd OK steps +1!
            t += 11.0  # 10.5s since last_adjust >= 10s slow-start cooldown!

        # At min_inflight=4: back to standard additive recovery (6 OKs & 15s recover_cooldown)!
        # Clear window so rate-based fallback doesn't shortcut before 6 consecutive OKs
        lim._window.clear()
        t_above = t + 16.0  # >= 15s recover_cooldown
        for i in range(5):
            lim.inflight = 1
            lim.release(ok=True, now=t_above + i * 0.2)
            self.assertEqual(lim.limit, 4)  # 5 OKs not yet 6!
        lim.inflight = 1
        lim.release(ok=True, now=t_above + 1.0)
        self.assertEqual(lim.limit, 5)  # 6th OK steps 4 -> 5!

    def test_dead_early_pacing_constant_deleted_and_remaining_share_gates_cleanly(self) -> None:
        self.assertFalse(hasattr(gateway_mod, "EARLY_PACING_MIN_BUDGET_ELAPSED_SHARE"))
        self.assertAlmostEqual(EARLY_PACING_LLM_WAIT_SHARE, 0.85, places=4)
        self.assertAlmostEqual(EARLY_PACING_MAX_REMAINING_SHARE, 0.45, places=4)
        with tempfile.TemporaryDirectory() as tmp:
            t0 = 70_000.0
            budget = 1800.0
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "pace.jsonl", deadline=t0 + budget)
            gw._started_at = t0
            gw.answered = 6
            try:
                # 40% elapsed (60% remaining >= 45%) -> silent
                gw.llm_wait_seconds = 684.0
                self.assertIsNone(gw.consume_early_pacing_hint(now=t0 + 720.0, base_budget=budget))
                # 60% elapsed (40% remaining < 45%) with 90% wait -> fires once
                gw.llm_wait_seconds = 972.0
                self.assertIsNotNone(gw.consume_early_pacing_hint(now=t0 + 1080.0, base_budget=budget))
                self.assertIsNone(gw.consume_early_pacing_hint(now=t0 + 1090.0, base_budget=budget))
            finally:
                gw.close()


# ---------------------------------------------------------------------------
# 3. Pillar 3: Non-Short-Circuiting Inner Gates, Sparse SE & Local Collapse
# ---------------------------------------------------------------------------


class TestV30InnerGatesAndCollapse(unittest.TestCase):
    def test_paired_block_se_stats_sparse_offline_cell_never_nan(self) -> None:
        # 3 targets x 2 horizons; target 2 ("signal_c") is completely offline (eligible == 0)!
        n_blocks = 8
        opb = 6
        n_orig = n_blocks * opb
        targets = ("signal_a", "signal_b", "signal_c")
        horizons = (1, 6)
        n_cells = len(targets) * len(horizons)  # 6 cells
        cell_elig = np.ones((n_cells, n_orig), dtype=bool)
        cell_elig[4:, :] = False  # signal_c (cells 4, 5) has eligible == 0 everywhere!

        s_errs = np.full((n_cells, n_orig), 0.90, dtype=np.float64)
        c_errs = np.full((n_cells, n_orig), 0.80, dtype=np.float64)
        # Add block-to-block variation on active targets so SE > 0
        for b in range(n_blocks):
            delta = 0.04 if (b % 2 == 0) else -0.02
            c_errs[:4, b * opb : (b + 1) * opb] = 0.80 + delta
        # Offline target has NaN predictions in both start & candidate
        s_errs[4:, :] = np.nan
        c_errs[4:, :] = np.nan

        start_ev = _make_block_eval(
            [0.90] * n_blocks,
            origins_per_block=opb,
            targets=targets,
            horizons=horizons,
            signed_errors=s_errs,
            cell_eligible=cell_elig,
        )
        cand_ev = _make_block_eval(
            [0.80] * n_blocks,
            origins_per_block=opb,
            targets=targets,
            horizons=horizons,
            signed_errors=c_errs,
            cell_eligible=cell_elig,
        )
        stats = paired_block_se_stats(cand_ev, start_ev)
        self.assertIsNotNone(stats["se"])
        self.assertTrue(math.isfinite(stats["se"]))
        self.assertGreater(stats["se"], 0.0)
        for h in horizons:
            self.assertIn(h, stats["horizons"])
            self.assertTrue(math.isfinite(stats["horizons"][h]))
            self.assertGreater(stats["horizons"][h], 0.0)
        self.assertEqual(len(stats["windows"]), 3)
        for w_se in stats["windows"]:
            self.assertIsNotNone(w_se)
            self.assertTrue(math.isfinite(w_se))

    def test_walk_forward_selection_non_short_circuiting_phase1_and_phase2_and_three_regimes(self) -> None:
        # Verify deleted override constants/flags are gone
        self.assertFalse(hasattr(tools_mod, "STRONG_TEMPLATE_PRE_HORIZON_MULT"))
        self.assertFalse(hasattr(tools_mod, "NEGATIVE_START_PRE_SOFT_FLOOR"))
        self.assertFalse(hasattr(tools_mod, "PRE_ASYMMETRY_SOFT_FLOOR"))
        self.assertFalse(hasattr(tools_mod, "NEGATIVE_PRE_PROBE_SOFT_FLOOR"))

        horizons = (1, 6)
        s_uq = _make_block_eval([0.80] * 9, stage_name="calibration_uq", horizons=horizons)
        s_pre = _make_block_eval([0.80] * 9, stage_name="calibration_pre", horizons=horizons)
        # Candidate fails EVERY gate simultaneously:
        # - overall UQ gain below margin (worse than start)
        # - sub-window 0 severe loss (> 0.025)
        # - catastrophic UQ horizon loss on h=6 (> 2 * 0.03 = 0.06)
        # - pre-fold regression (pre_delta < 0)
        # - walk-forward mean gain below margin
        # - probe regression above cap (1.0 -> 0.50)
        c_uq_bad = _make_block_eval(
            [0.80] * 9,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={
                1: [0.92, 0.92, 0.92, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78],
                6: [0.95] * 9,
            },
        )
        c_pre_bad = _make_block_eval(
            [0.92] * 9,
            stage_name="calibration_pre",
            horizons=horizons,
        )
        probes_start = {"status": "passed", "evaluated": 4, "passed": 4, "pass_rate": 1.0, "all_passed": True}
        probes_bad = {"status": "failed", "evaluated": 4, "passed": 2, "pass_rate": 0.5, "all_passed": False}

        # Phase 1 (_two_fold_prelim=True): accumulates ALL failing UQ gates without short-circuiting!
        p1 = walk_forward_selection(
            c_uq_bad,
            s_uq,
            pre_available=False,
            _two_fold_prelim=True,
        )
        self.assertFalse(p1["passed"])
        self.assertIn("overall_gain_below_margin", p1["failed_gates"])
        self.assertIn("window_loss_above_cap", p1["failed_gates"])
        self.assertIn("horizon_loss_above_cap", p1["failed_gates"])
        self.assertEqual(p1["reason"], p1["failed_gates"][0])

        # Phase 2 (full): accumulates ALL failing UQ + pre_fold + WF + probe gates without short-circuiting!
        p2 = walk_forward_selection(
            c_uq_bad,
            s_uq,
            candidate_pre=c_pre_bad,
            start_pre=s_pre,
            candidate_probes=probes_bad,
            start_probes=probes_start,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(p2["passed"])
        self.assertEqual(p2["pre_regime"], "standard")
        for expected_gate in (
            "overall_gain_below_margin",
            "window_loss_above_cap",
            "horizon_loss_above_cap",
            "pre_fold_regression",
            "walk_forward_gain_below_margin",
            "probe_regression_above_cap",
        ):
            self.assertIn(expected_gate, p2["failed_gates"], p2["failed_gates"])
        self.assertEqual(p2["reason"], p2["failed_gates"][0])
        for deleted_flag in (
            "negative_start_pre_relaxed",
            "pre_asymmetry_relaxed",
            "negative_pre_probe_relaxed",
            "strong_template_pre_horizon_floor",
        ):
            self.assertNotIn(deleted_flag, p2)

        # Verify the other two disjoint regimes: "naive_start" and "probe_repair"
        s_naive_uq = _make_block_eval([1.0] * 9, stage_name="calibration_uq")
        s_naive_pre = _make_block_eval([1.0] * 9, stage_name="calibration_pre")
        c_naive_uq = _make_block_eval([0.88] * 9, stage_name="calibration_uq")
        c_naive_pre = _make_block_eval([0.92] * 9, stage_name="calibration_pre")
        res_naive = walk_forward_selection(c_naive_uq, s_naive_uq, candidate_pre=c_naive_pre, start_pre=s_naive_pre)
        self.assertTrue(res_naive["passed"])
        self.assertEqual(res_naive["pre_regime"], "naive_start")
        self.assertEqual(res_naive["failed_gates"], [])

        s_rep_uq = _make_block_eval([0.80] * 9, stage_name="calibration_uq")
        s_rep_pre = _make_block_eval([0.80] * 9, stage_name="calibration_pre")
        c_rep_uq = _make_block_eval([0.805] * 9, stage_name="calibration_uq")
        c_rep_pre = _make_block_eval([0.805] * 9, stage_name="calibration_pre")
        res_repair = walk_forward_selection(
            c_rep_uq,
            s_rep_uq,
            candidate_pre=c_rep_pre,
            start_pre=s_rep_pre,
            candidate_probes={"status": "passed", "evaluated": 5, "passed": 5, "pass_rate": 1.0, "all_passed": True},
            start_probes={"status": "failed", "evaluated": 5, "passed": 2, "pass_rate": 0.4, "all_passed": False},
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res_repair["passed"], res_repair)
        self.assertEqual(res_repair["pre_regime"], "probe_repair")

    def test_blend_opportunity_is_non_blocking_advisory_for_orthogonal_models(self) -> None:
        # Orthogonal opposite-sign superior model: 0.5*start (+0.80) + 0.5*cand (-0.75) has blend error +0.025
        # (blend skill = 0.975 >> cand skill 0.25 > start 0.20). V30 MUST PASS with non-blocking blend_opportunity!
        n_blocks = 10
        opb = 8
        n_orig = n_blocks * opb
        s_err = np.full((1, n_orig), 0.80, dtype=np.float64)
        c_err = np.full((1, n_orig), -0.75, dtype=np.float64)
        s_uq = _make_block_eval([0.80] * n_blocks, origins_per_block=opb, signed_errors=s_err)
        c_uq = _make_block_eval([0.75] * n_blocks, origins_per_block=opb, signed_errors=c_err)

        res = walk_forward_selection(c_uq, s_uq, pre_available=False)
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["failed_gates"], [])
        self.assertNotEqual(res["reason"], "blend_shrinkage_beats_replacement")
        self.assertIn("blend_opportunity", res)
        bo = res["blend_opportunity"]
        self.assertAlmostEqual(bo["blend50_uq_score"], 0.975, places=3)
        self.assertLess(bo["blend50_uq_gap"], 0.0)
        self.assertTrue(isinstance(bo["tip"], str) and len(bo["tip"]) > 10)

    def test_pre_fold_invalid_diagnostics_on_all_four_paths(self) -> None:
        bad_pre_report = {
            "status": "timeout",
            "errors": ["fit exceeded 60s limit"],
            "coverage": 0.0,
            "origins": 40,
            "score": None,
        }
        diag = _pre_invalid_diagnostics(bad_pre_report)
        self.assertEqual(diag["pre_status"], "timeout")
        self.assertIn("fit exceeded 60s limit", diag["pre_error"])
        self.assertEqual(diag["pre_coverage"], 0.0)
        self.assertEqual(diag["pre_origins"], 40)
        self.assertIsNone(diag["pre_score"])

        # Path 1: walk_forward_selection direct pre_invalid=True
        s_uq = _make_block_eval([0.90] * 8, stage_name="calibration_uq")
        c_uq = _make_block_eval([0.80] * 8, stage_name="calibration_uq")
        res_p1 = walk_forward_selection(
            c_uq, s_uq, pre_available=True, pre_invalid=True, pre_report=bad_pre_report
        )
        self.assertFalse(res_p1["passed"])
        self.assertEqual(res_p1["reason"], "pre_fold_invalid")
        self.assertEqual(res_p1["pre_status"], "timeout")
        self.assertIn("fit exceeded 60s limit", res_p1["pre_error"])
        self.assertEqual(res_p1["pre_coverage"], 0.0)
        self.assertEqual(res_p1["pre_origins"], 40)

        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prog = root / "work" / "submission"
            prog.mkdir(parents=True)
            (prog / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            rt = Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=None, dsh=None)
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=rt,
                limits=Limits(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _b: None,
                start={"digest": "s", "healthy": True, "evaluation": s_uq, "local": {"score": s_uq.score()}},
                programs=root / "programs",
                selection_policy=WALK_FORWARD_SELECTION,
            )
            empty_ev = _make_empty_eval()
            empty_rep = {"status": "ok", "origins": 0, "coverage": 0.0, "score": None, "errors": []}
            ok_rep = {"status": "ok", "origins": 64, "coverage": 1.0, "score": c_uq.score(), "errors": []}
            ok_sum = {"status": "ok", "coverage": 1.0, "score": c_uq.score()}
            fake_pre_stage = SimpleNamespace(size=40)

            with (
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=fake_pre_stage),
                mock.patch.object(tools, "_judge_stage", return_value=(bad_pre_report, empty_ev, {})),
            ):
                # Path 2: _empty_local_selection pre_fold_invalid
                acc_p2, res_p2 = tools._empty_local_selection(
                    WALK_FORWARD_SELECTION, empty_rep, empty_ev, program=prog, digest="d2"
                )
                self.assertFalse(acc_p2)
                self.assertEqual(res_p2["reason"], "pre_fold_invalid")
                self.assertEqual(res_p2["pre_status"], "timeout")
                self.assertIn("fit exceeded 60s limit", res_p2["pre_error"])
                self.assertEqual(res_p2["pre_origins"], 40)

                # Path 3: _selection when start_pre_unhealthy=True
                tools._start_pre_unhealthy = True
                with mock.patch.object(tools, "_start_pre_evaluation", return_value=None):
                    _, res_p3 = tools._selection(ok_rep, c_uq, ok_sum, program=prog, digest="d3")
                self.assertFalse(res_p3["passed"])
                self.assertEqual(res_p3["reason"], "pre_fold_invalid")
                self.assertTrue(res_p3["start_pre_unhealthy"])
                self.assertEqual(res_p3["pre_status"], "timeout")
                self.assertIn("fit exceeded 60s limit", res_p3["pre_error"])
                self.assertEqual(res_p3["pre_origins"], 40)

                # Path 4: _selection normal path with healthy start_pre + unhealthy cand pre_report
                tools._start_pre_unhealthy = False
                start_pre_ev = _make_block_eval([0.90] * 8, stage_name="calibration_pre")
                with mock.patch.object(tools, "_start_pre_evaluation", return_value=start_pre_ev):
                    _, res_p4 = tools._selection(ok_rep, c_uq, ok_sum, program=prog, digest="d4")
                self.assertFalse(res_p4["passed"])
                self.assertEqual(res_p4["reason"], "pre_fold_invalid")
                self.assertEqual(res_p4["pre_status"], "timeout")
                self.assertIn("fit exceeded 60s limit", res_p4["pre_error"])
                self.assertEqual(res_p4["pre_coverage"], 0.0)
                self.assertEqual(res_p4["pre_origins"], 40)

    def test_empty_local_selection_compares_against_healthy_start_pre(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prog = root / "work" / "submission"
            prog.mkdir(parents=True)
            (prog / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            rt = Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=None, dsh=None)
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=rt,
                limits=Limits(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _b: None,
                start={"digest": "s", "healthy": True, "local": {"score": 0.25}},
                programs=root / "programs",
                selection_policy=WALK_FORWARD_SELECTION,
            )
            empty_ev = _make_empty_eval()
            empty_rep = {"status": "ok", "origins": 0, "coverage": 0.0, "score": None, "errors": []}
            start_pre = _make_block_eval([0.75] * 8, stage_name="calibration_pre")  # score = 0.25
            cand_pre_reg = _make_block_eval([0.90] * 8, stage_name="calibration_pre")  # score = 0.10 (< 0.225!)
            cand_pre_ok = _make_block_eval([0.76] * 8, stage_name="calibration_pre")  # score = 0.24 (>= 0.225!)
            pre_rep_ok = {"status": "ok", "origins": 64, "coverage": 1.0, "score": 0.10, "errors": []}
            fake_pre_stage = SimpleNamespace(size=64)

            with (
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=fake_pre_stage),
                mock.patch.object(tools, "_start_pre_evaluation", return_value=start_pre),
            ):
                # Candidate scoring 0.10 vs healthy start_pre 0.25 -> BLOCKED (0.10 < 0.25 - 0.025 = 0.225)!
                with mock.patch.object(tools, "_judge_stage", return_value=(pre_rep_ok, cand_pre_reg, {})):
                    acc_reg, res_reg = tools._empty_local_selection(
                        WALK_FORWARD_SELECTION, empty_rep, empty_ev, program=prog, digest="reg"
                    )
                self.assertTrue(acc_reg)
                self.assertFalse(res_reg["passed"], res_reg)
                self.assertEqual(res_reg["reason"], "pre_fold_regression")
                self.assertAlmostEqual(res_reg["pre_start"], 0.25, places=4)
                self.assertAlmostEqual(res_reg["pre_floor"], 0.25 - PRE_MAX_LOSS_CAP, places=4)

                # Candidate scoring 0.24 vs healthy start_pre 0.25 -> PASSES (>= 0.225)!
                with mock.patch.object(tools, "_judge_stage", return_value=(pre_rep_ok, cand_pre_ok, {})):
                    acc_ok, res_ok = tools._empty_local_selection(
                        WALK_FORWARD_SELECTION, empty_rep, empty_ev, program=prog, digest="ok"
                    )
                self.assertTrue(acc_ok)
                self.assertTrue(res_ok["passed"], res_ok)
                self.assertEqual(res_ok["reason"], "local_stage_empty")

            # Fallback to RECOVERY_SCORE_FLOOR when start_pre is unavailable
            with (
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=fake_pre_stage),
                mock.patch.object(tools, "_start_pre_evaluation", return_value=None),
                mock.patch.object(tools, "_judge_stage", return_value=(pre_rep_ok, cand_pre_reg, {})),
            ):
                _, res_fb = tools._empty_local_selection(
                    WALK_FORWARD_SELECTION, empty_rep, empty_ev, program=prog, digest="fb"
                )
            self.assertTrue(res_fb["passed"], res_fb)
            self.assertAlmostEqual(res_fb["pre_floor"], RECOVERY_SCORE_FLOOR, places=4)

    def test_gates_check_local_collapse_canonical_semantics(self) -> None:
        self.assertAlmostEqual(CALIBRATED_PROBE_FLOOR, 0.50, places=4)

        # 1) Offline sparse cell (eligible==0, n==0) skipped cleanly; online all-NaN (eligible>0, n==0) HARD-BLOCKED!
        v_offline = check_local_collapse(
            {
                "task_a": {
                    "status": "ok",
                    "score": 0.12,
                    "origins": 40,
                    "cells": [
                        {"cell": "sig_a:h1", "eligible": 40, "n": 40, "skill": 0.12},
                        {"cell": "sig_b:h1", "eligible": 0, "n": 0, "skill": None},
                    ],
                }
            }
        )
        self.assertIsInstance(v_offline, LocalCollapseVerdict)
        self.assertFalse(v_offline.has_blocking_collapse)

        v_online_nan = check_local_collapse(
            {
                "task_a": {
                    "status": "ok",
                    "score": 0.12,
                    "origins": 40,
                    "cells": [
                        {"cell": "sig_a:h1", "eligible": 40, "n": 40, "skill": 0.12},
                        {"cell": "sig_b:h1", "eligible": 25, "n": 0, "skill": None},
                    ],
                }
            }
        )
        self.assertTrue(v_online_nan.has_blocking_collapse)
        self.assertEqual(len(v_online_nan.collapsed_cells), 1)
        self.assertEqual(v_online_nan.collapsed_cells[0]["reason"], "all_nonfinite_online_cell")

        # 2) Small-n (0 < n < 10) finite drawdown -> non-blocking tiny_n warning; explosive/NaN -> ALWAYS hard-blocked!
        v_tiny = check_local_collapse(
            {
                "task_small": {
                    "score": -0.25,  # screen_templates style (no "status" key!)
                    "origins": 5,
                    "cells": [{"cell": "sig_a:h1", "eligible": 5, "n": 5, "skill": -0.65}],
                }
            }
        )
        self.assertFalse(v_tiny.has_blocking_collapse)
        self.assertEqual(len(v_tiny.tiny_n_tasks), 1)
        self.assertEqual(len(v_tiny.tiny_n_cells), 1)

        v_explosive = check_local_collapse(
            {
                "task_boom": {
                    "status": "ok",
                    "score": 0.05,
                    "origins": 4,  # even with tiny n < 10, explosive/non-finite MUST hard-block!
                    "cells": [
                        {"cell": "sig_a:h1", "eligible": 4, "n": 4, "skill": -8.5},
                        {
                            "cell": "sig_b:h1",
                            "eligible": 4,
                            "n": 4,
                            "skill": -0.2,
                            "rmse": 250.0,
                            "baseline_rmse": 10.0,
                        },
                        {"cell": "sig_c:h1", "eligible": 4, "n": 4, "skill": float("nan")},
                    ],
                }
            }
        )
        self.assertTrue(v_explosive.has_blocking_collapse)
        self.assertEqual(len(v_explosive.collapsed_cells), 3)

        # 3) Reference-relative task floor: inc=+0.30 -> floor = max(-0.05, 0.30 - 0.15) = +0.15
        v_ref = check_local_collapse(
            {"task_a": {"status": "ok", "score": 0.10, "origins": 30}},
            reference={"task_a": {"status": "ok", "score": 0.30}},
        )
        self.assertTrue(v_ref.has_blocking_collapse)
        self.assertEqual(v_ref.collapsed_tasks[0]["task"], "task_a")
        self.assertAlmostEqual(v_ref.collapsed_tasks[0]["floor"], 0.15, places=4)

        # Reference cell exemption: if incumbent cell was already <= cand + 0.05, do not block
        v_exempt = check_local_collapse(
            {
                "task_a": {
                    "status": "ok",
                    "score": 0.05,
                    "origins": 30,
                    "cells": [{"cell": "sig_a:h1", "eligible": 30, "n": 30, "skill": -0.60}],
                }
            },
            reference={
                "task_a": {
                    "status": "ok",
                    "score": 0.05,
                    "cells": [{"cell": "sig_a:h1", "eligible": 30, "n": 30, "skill": -0.62}],
                }
            },
        )
        self.assertFalse(v_exempt.has_blocking_collapse)


if __name__ == "__main__":
    unittest.main()
