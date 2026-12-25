"""V30 Pillar 1 tests: ex-ante validity & retry/reuse closure, fair relay calibration & stage-local probes,
sign-honest auto_fast_track VOI, and stale-TPS stochastic reuse guard.

Replays all key V28 live-run scenarios cleanly with zero domain/site coupling in core logic.
"""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.outcome import classify_episode_outcome
from ecogym.evaluation.suite import SuiteGates
from ecogym.evolution import loop, relay
from ecogym.evolution.fold import SCORED_STATUSES
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    State,
    _auto_fast_track_status,
    _episode_health_fields,
    _episode_healthy_for_reuse,
    _filter_degenerate_arm_entries,
    _paired_bootstrap_ucb95,
    _recent_template_attribution_saturated,
    _recent_template_attribution_voi,
    _should_retry_degenerate_episode,
    _stale_tps_stochastic_reuse_triggered,
    usable,
)
from ecogym.harness import seed
from ecogym.kernel.ledger import Ledger
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_ep(
    ep_id: str,
    task_id: str,
    score: float,
    *,
    harness: str = "h_inc",
    role: str = "incumbent",
    candidate: str | None = None,
    status: str = "finished",
    exit_code: int = 0,
    local_evaluations: int = 2,
    submissions: int = 1,
    accepted_submissions: int | None = 1,
    scored_start: bool = False,
    kept_start: bool = False,
    auto_ratchet: bool = False,
    auto_workspace_ratchet: bool = False,
    tool_loop_aborted: bool = False,
    fast_track: bool = False,
    reused: bool = False,
    rep: int = 0,
    probes: dict | None = None,
    streaming_tokens_per_sec: float | None = None,
    throttle_cap_saturated: bool | None = None,
    budget_seconds: float = 1800.0,
) -> dict:
    entry: dict = {
        "episode": ep_id,
        "task": task_id,
        "harness": harness,
        "role": role,
        "candidate": candidate,
        "replicate": rep,
        "status": status,
        "exit_code": exit_code,
        "score": score,
        "score_status": "ok",
        "score_rejudged": False,
        "score_limits_match": True,
        "predictions": f"/tmp/{ep_id}.npz",
        "predictions_digest": f"dig_{ep_id}",
        "local_evaluations": local_evaluations,
        "submissions": submissions,
        "scored_start": scored_start,
        "kept_start": kept_start,
        "auto_ratchet": auto_ratchet,
        "auto_workspace_ratchet": auto_workspace_ratchet,
        "tool_loop_aborted": tool_loop_aborted,
        "fast_track": fast_track,
        "reused": reused,
        "guidance": None,
        "budget_seconds": budget_seconds,
        "uncompensated_lost_seconds": 0.0,
    }
    if accepted_submissions is not None:
        entry["accepted_submissions"] = accepted_submissions
    if probes is not None:
        entry["probes"] = probes
    if streaming_tokens_per_sec is not None:
        entry["streaming_tokens_per_sec"] = streaming_tokens_per_sec
    if throttle_cap_saturated is not None:
        entry["throttle_cap_saturated"] = throttle_cap_saturated
    return entry


def _make_voi_view(
    overs: list[float],
    *,
    kept: int,
    total: int,
    tpl_score: float,
    incumbent: str = "h_inc",
    cand_arm: dict | None = None,
) -> dict:
    tasks_map = {
        f"t{i}": {
            "template": {"status": "ok", "score": tpl_score},
            "episode_mean": tpl_score + ov,
            "episode_over_template": ov,
            "episode_count": 2,
            "scored_start_count": 2 if i < round(len(overs) * kept / max(1, total)) else 0,
        }
        for i, ov in enumerate(overs)
    }
    episodes = [
        _make_ep(
            f"ep:g1:{i}",
            f"t{i % len(overs)}",
            tpl_score + overs[i % len(overs)],
            harness=incumbent,
            role="incumbent",
            scored_start=(i < kept),
            rep=(i // len(overs)),
        )
        for i in range(total)
    ]
    arms: dict = {"incumbent": {"harness": incumbent, "tasks": tasks_map}}
    cands: list[dict] = []
    if cand_arm is not None:
        arms[cand_arm["cand"]["name"]] = cand_arm["arm"]
        cands.append(cand_arm["cand"])
        episodes.extend(cand_arm["eps"])
    return {
        "incumbent": incumbent,
        "seed": {"digest": "h_seed"},
        "rounds": [
            {
                "generation": 1,
                "finished": True,
                "incumbent": "h_seed",
                "incumbent_after": incumbent,
                "candidates": cands,
                "plan": {"candidates": cands},
                "episodes": episodes,
                "template_attribution": {"status": "complete", "arms": arms},
            }
        ],
    }


# ---------------------------------------------------------------------------
# 1. Strict Ex-Ante Validity & Closed Retry <-> Reuse Partition
# ---------------------------------------------------------------------------


class TestV30ExAnteValidityAndRetryReuseClosure(unittest.TestCase):
    def test_outcome_conditioned_band_aids_are_deleted(self) -> None:
        deleted_loop_symbols = (
            "REUSE_CRASH_SCORE_THRESHOLD",
            "REUSE_CRASH_PROBE_RATE_THRESHOLD",
            "REUSE_PEER_CRASH_SCORE_THRESHOLD",
            "REUSE_PEER_CRASH_SPREAD_THRESHOLD",
            "REUSE_RATCHET_PEER_DROP_THRESHOLD",
            "REUSE_NAIVE_ZERO_EPS",
            "REUSE_PEER_CRASH_MIN_PEER_SCORE",
            "_has_healthy_positive_crash_peer",
            "AUTO_FAST_TRACK_NONPOSITIVE_TPL_FLOOR",
        )
        for name in deleted_loop_symbols:
            self.assertFalse(hasattr(loop, name), f"Deleted symbol still exists on loop: {name}")

        for name in ("INCUMBENT_R1_OUTLIER_THRESHOLD", "INCUMBENT_R1_OUTLIER_ANCHOR_BAND"):
            self.assertFalse(hasattr(relay, name), f"Deleted symbol still exists on relay: {name}")

        self.assertIn("tool_loop_aborted", SCORED_STATUSES)

    def test_lake1_mode_a_tomb_left_tail_retained_symmetrically_no_pruning(self) -> None:
        """Replay Lake1 Mode A Gen 0/1: cleanly finished local-evaluated left-tail episodes (-0.3452, -0.2290)
        MUST remain infra_valid=True on BOTH arms even alongside positive peers or low hidden probe pass rates."""
        ep_a = _make_ep(
            "ep:23329197dbab",
            "task_a",
            -0.3452,
            status="finished",
            exit_code=0,
            local_evaluations=2,
            submissions=1,
            accepted_submissions=1,
            probes={"probe_status": "failed", "probe_pass_rate": 0.25},
        )
        ep_b = _make_ep(
            "ep:d985900670fd",
            "task_a",
            -0.2290,
            status="finished",
            exit_code=0,
            local_evaluations=3,
            submissions=1,
            accepted_submissions=1,
            probes={"probe_status": "failed", "probe_pass_rate": 0.40},
        )
        ep_pos1 = _make_ep("ep:pos1", "task_a", 0.0850, status="finished", exit_code=0, local_evaluations=2)
        ep_pos2 = _make_ep("ep:pos2", "task_a", 0.0524, status="finished", exit_code=0, local_evaluations=2)
        inc_arm = [ep_a, ep_b, ep_pos1, ep_pos2]

        for ep in inc_arm:
            self.assertTrue(classify_episode_outcome(ep, budget_seconds=1800.0).infra_valid)
            self.assertTrue(_episode_healthy_for_reuse(ep, peers=inc_arm, check_crash_outlier=True))
            self.assertFalse(
                _should_retry_degenerate_episode(ep, {"start": False, "score": ep["score"]},
                                                 budget_seconds=1800.0, score=ep["score"])
            )

        filtered_inc = _filter_degenerate_arm_entries(inc_arm, check_crash_outlier=True, peers=inc_arm)
        self.assertEqual(len(filtered_inc), 4)
        self.assertAlmostEqual(sum(e["score"] for e in filtered_inc) / 4.0, -0.1092, places=4)

        # Identical episodes on the candidate arm are retained identically (100% symmetric!).
        cand_arm = [{**e, "role": "candidate", "candidate": "a"} for e in inc_arm]
        filtered_cand = _filter_degenerate_arm_entries(cand_arm, check_crash_outlier=True, peers=cand_arm)
        self.assertEqual(len(filtered_cand), 4)
        self.assertAlmostEqual(sum(e["score"] for e in filtered_cand) / 4.0, -0.1092, places=4)

    def test_lake1_mode_b_gen2_stage2_no_incumbent_winsorization(self) -> None:
        """Replay Lake1 Mode B Gen 2 Stage 2: observed incumbent 0.1066 stays at 0.1066 (no winsorization to 0.0553)."""
        tasks = [SimpleNamespace(id=f"s{i}", dataset="g0") for i in range(4)]
        cands = [{"name": "r2a", "label": "g2r2a", "digest": "d_r2a", "behavior": "b_r2a"}]
        entries = [
            {"role": "incumbent", "task": "s0", "status": "finished", "score": 0.1066},
            {"role": "incumbent", "task": "s1", "status": "finished", "score": 0.0800},
            {"role": "incumbent", "task": "s2", "status": "finished", "score": 0.0900},
            {"role": "incumbent", "task": "s3", "status": "finished", "score": 0.1200},
            {"role": "candidate", "candidate": "r2a", "task": "s0", "status": "finished", "score": 0.0950},
            {"role": "candidate", "candidate": "r2a", "task": "s1", "status": "finished", "score": 0.0850},
            {"role": "candidate", "candidate": "r2a", "task": "s2", "status": "finished", "score": 0.0950},
            {"role": "candidate", "candidate": "r2a", "task": "s3", "status": "finished", "score": 0.1250},
        ]
        ranked = relay.rank_stage_candidates(
            cands,
            entries,
            tasks,
            incumbent_template_scores={"s0": 0.0403, "s1": 0.0800, "s2": 0.0900, "s3": 0.1200},
            min_delta=0.005,
            task_cap=0.03,
        )
        s0_td = next(td for td in ranked[0]["task_deltas"] if td["task"] == "s0")
        self.assertNotIn("incumbent_outlier_anchored", s0_td)
        self.assertAlmostEqual(s0_td["incumbent"], 0.1066, places=6)
        self.assertAlmostEqual(s0_td["delta"], 0.0950 - 0.1066, places=6)

    def test_gh1_mode_b_archived_rejected_submit_timeout_retried_immediately_zero_dead_zone(self) -> None:
        """Replay GH1 Mode B ep:3cd2cd0167e7 & ep:5eb59217b420: wall_timeout with archived rejected submit
        (submissions=1, accepted_submissions=0, scored['start']=True, score=0.0) -> infra_valid=False ->
        retried immediately AND excluded from reuse (zero dead zone!)."""
        for ep_id in ("ep:3cd2cd0167e7", "ep:5eb59217b420"):
            finished = {
                "episode": ep_id,
                "status": "timeout",
                "exit_code": 1,
                "termination_reason": "wall_timeout",
                "local_evaluations": 3,
                "submissions": 1,  # archived rejected submit (replaces_start=False)
                "accepted_submissions": 0,
                "kept_start": False,
                "seconds": 1800.0,
            }
            scored = {
                "start": True,
                "score": 0.0,
                "status": "ok",
                "auto_ratchet": False,
                "auto_workspace_ratchet": False,
            }
            outcome = classify_episode_outcome(finished, scored=scored, budget_seconds=1800.0)
            self.assertFalse(outcome.has_accepted_submission)
            self.assertFalse(outcome.infra_valid)
            self.assertEqual(outcome.invalid_reason, "timeout_without_accepted_submission")

            # Closed partition: retry=True AND reuse=False!
            self.assertTrue(
                _should_retry_degenerate_episode(finished, scored, budget_seconds=1800.0, score=0.0)
            )
            health = _episode_health_fields(finished, budget_seconds=1800.0, scored=scored)
            self.assertEqual(health["accepted_submissions"], 0)
            round_entry = {
                "episode": ep_id,
                "status": "timeout",
                "score": 0.0,
                "scored_start": True,
                **health,
            }
            self.assertFalse(_episode_healthy_for_reuse(round_entry))

            # Also verified via legacy ledger lookup lacking accepted_submissions on the round entry!
            with tempfile.TemporaryDirectory() as tmp:
                lp = Path(tmp) / "ledger.sqlite3"
                with Ledger(lp) as ledger:
                    ledger.append(ep_id, "episode_started", {"minutes": 30.0})
                    ledger.append(ep_id, "episode_scored", scored)
                    ledger.append(
                        ep_id,
                        "episode_finished",
                        {k: v for k, v in finished.items() if k != "accepted_submissions"},
                    )
                    self.assertFalse(_episode_healthy_for_reuse({"episode": ep_id}, ledger=ledger))

    def test_closed_retry_reuse_partition_matrix_and_tool_loop_aborted_scoring(self) -> None:
        """Every completed non-infra_failed episode satisfies: retry == (not reuse) == (not infra_valid)."""
        cases = [
            # (label, finished, scored, expected_infra_valid)
            (
                "clean_finished_negative",
                {"status": "finished", "exit_code": 0, "local_evaluations": 2, "submissions": 1,
                 "accepted_submissions": 1},
                {"start": False, "score": -0.35},
                True,
            ),
            (
                "clean_finished_kept_start",
                {"status": "finished", "exit_code": 0, "local_evaluations": 0, "submissions": 0,
                 "accepted_submissions": 0, "kept_start": True},
                {"start": True, "score": 0.25},
                True,
            ),
            (
                "zero_work_premature_exit",
                {"status": "finished", "exit_code": 0, "local_evaluations": 0, "submissions": 0,
                 "accepted_submissions": 0, "kept_start": False},
                {"start": True, "score": 0.0},
                False,
            ),
            (
                "timeout_archived_rejected_submit",
                {"status": "timeout", "exit_code": 1, "local_evaluations": 2, "submissions": 1,
                 "accepted_submissions": 0, "kept_start": False},
                {"start": True, "score": 0.0},
                False,
            ),
            (
                "timeout_with_accepted_submit",
                {"status": "timeout", "exit_code": 1, "local_evaluations": 2, "submissions": 1,
                 "accepted_submissions": 1, "kept_start": False},
                {"start": False, "score": 0.22},
                True,
            ),
            (
                "timeout_with_kept_start",
                {"status": "timeout", "exit_code": 1, "local_evaluations": 2, "submissions": 0,
                 "accepted_submissions": 0, "kept_start": True},
                {"start": True, "score": 0.22},
                True,
            ),
            (
                "v30_tool_loop_aborted_unrecovered",
                {"status": "tool_loop_aborted", "exit_code": 1, "tool_loop_aborted": True,
                 "termination_reason": "tool_loop_aborted", "local_evaluations": 2, "submissions": 0,
                 "accepted_submissions": 0},
                {"start": True, "score": 0.20, "auto_workspace_ratchet": False},
                False,
            ),
            (
                "legacy_tool_loop_aborted_unrecovered",
                {"status": "timeout", "exit_code": 1, "termination_reason": "tool_loop_aborted",
                 "local_evaluations": 2, "submissions": 0, "accepted_submissions": 0},
                {"start": True, "score": 0.20, "auto_workspace_ratchet": False},
                False,
            ),
            (
                "v30_tool_loop_aborted_ws_ratchet_recovered",
                {"status": "tool_loop_aborted", "exit_code": 1, "tool_loop_aborted": True,
                 "termination_reason": "tool_loop_aborted", "local_evaluations": 2, "submissions": 0,
                 "accepted_submissions": 0},
                {"start": False, "score": 0.21, "auto_workspace_ratchet": True},
                True,
            ),
            (
                "provider_starved_timeout",
                {"status": "timeout", "exit_code": 1, "provider_starved": True, "local_evaluations": 1,
                 "submissions": 1, "accepted_submissions": 1},
                {"start": False, "score": 0.15},
                False,
            ),
            (
                "uncompensated_lost_over_25pct",
                {"status": "finished", "exit_code": 0, "local_evaluations": 2, "submissions": 1,
                 "accepted_submissions": 1, "lost_seconds": 600.0, "extended_seconds": 100.0},
                {"start": False, "score": 0.25},
                False,
            ),
        ]
        for label, fin, sc, expected_valid in cases:
            with self.subTest(case=label):
                out = classify_episode_outcome(fin, scored=sc, budget_seconds=1800.0)
                self.assertEqual(out.infra_valid, expected_valid, f"{label}: {out}")
                retry = _should_retry_degenerate_episode(fin, sc, budget_seconds=1800.0, score=sc["score"])
                health = _episode_health_fields(fin, budget_seconds=1800.0, scored=sc)
                reuse_entry = {
                    "episode": f"ep:{label}",
                    "status": fin["status"],
                    "score": sc["score"],
                    "scored_start": sc["start"],
                    "predictions": "/tmp/p.npz",
                    "score_status": "ok",
                    **health,
                }
                reuse = _episode_healthy_for_reuse(reuse_entry)
                self.assertEqual(reuse, expected_valid, f"{label}: reuse mismatch")
                self.assertEqual(retry, not expected_valid, f"{label}: dead-zone violation")
                if fin["status"] == "tool_loop_aborted":
                    self.assertTrue(usable(reuse_entry), "tool_loop_aborted must be in fold.SCORED_STATUSES")

    def test_run_one_retries_archived_rejected_submit_timeout_immediately(self) -> None:
        """End-to-end _run_one retries GH1 Mode B archived-rejected-submit wall_timeout immediately."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = synthetic_task(id="t0", dataset="g0")
            bench = synthetic_bench(task=task, frame=synthetic_frame(days=40))
            inc = seed()
            evo = Evolution.__new__(Evolution)
            evo.config = EvolveConfig(suite="s_retry", generations=2, minutes=30.0, retries=1)
            evo.ledger_path = root / "ledger.sqlite3"
            evo.root = root
            evo.benches = {task.id: bench}
            evo.cancel = threading.Event()
            evo._start_cache = None
            evo._model_context = None
            evo.suite = SimpleNamespace(gates=SuiteGates())
            evo._gate = lambda _model: None
            evo._notify = lambda *_a, **_k: None
            evo._episode_start_local_score = lambda _ep: 0.0

            calls: list[int] = []

            def _fake_run_episode(_cfg, _lp, **_kw):
                idx = len(calls)
                calls.append(idx)
                if idx == 0:
                    return {
                        "episode": "ep:3cd2cd0167e7",
                        "status": "timeout",
                        "exit_code": 1,
                        "termination_reason": "wall_timeout",
                        "local_evaluations": 3,
                        "submissions": 1,
                        "accepted_submissions": 0,
                        "kept_start": False,
                        "score": 0.0,
                        "predictions": "/tmp/p0.npz",
                        "tokens": 1000,
                        "metered_tokens": 1000,
                        "seconds": 1800.0,
                        "scored": {"start": True, "score": 0.0, "status": "ok", "predictions_digest": "d0"},
                    }
                return {
                    "episode": "ep:retry_ok",
                    "status": "finished",
                    "exit_code": 0,
                    "local_evaluations": 3,
                    "submissions": 1,
                    "accepted_submissions": 1,
                    "kept_start": False,
                    "score": 0.24,
                    "predictions": "/tmp/p1.npz",
                    "tokens": 1200,
                    "metered_tokens": 1200,
                    "seconds": 900.0,
                    "scored": {"start": False, "score": 0.24, "status": "ok", "predictions_digest": "d1"},
                }

            snap = Snapshot(until=0, guidance={task.id: None})
            with patch.object(loop, "run_episode", side_effect=_fake_run_episode):
                entry = evo._episode(
                    "evo:test",
                    0,
                    inc,
                    "incumbent",
                    None,
                    task,
                    0,
                    snap,
                    "plan0",
                    0,
                )
            self.assertEqual(len(calls), 2)
            self.assertEqual(entry["episode"], "ep:retry_ok")
            self.assertEqual(entry["status"], "finished")
            self.assertEqual(entry.get("degenerate_reruns"), 1)
            self.assertEqual(entry.get("accepted_submissions"), 1)


# ---------------------------------------------------------------------------
# 2. Relay Fairness, Feasibility-First Ordering & Stage-Scoped Probe Bars
# ---------------------------------------------------------------------------


class TestV30RelayFairnessFeasibilityAndStageProbes(unittest.TestCase):
    def test_gh1_mode_a_gen2_relay_no_self_cancellation_and_feasibility_first_h2h(self) -> None:
        """Replay GH1 Mode A Gen 2 Relay:
        - g2r1b (carried): Stage 1 +0.0060 (feasible), Stage 2 +0.0616 (INFEASIBLE on Stage 2).
        - g2r2a (Stage 2): Stage 2 +0.0410 (FEASIBLE on Stage 2).
        - g2r1a (untested Stage 1): Stage 1 +0.0050 (feasible).
        Asserts:
        1. g2r2a wins #1 with feasible=True, all_stages_feasible=True, h2h_champion=True (NOT blocked by
           infeasible g2r1b!).
        2. g2r1b's calibrated_delta is unshifted pooled ~+0.0338 (NOT self-cancelled +0.0616!),
           all_stages_feasible=False, h2h_champion=False!
        3. Untested g2r1a uses EB-shrunk positive offset (+0.0189), never falsely jumping above g2r2a!
        """
        s1_tasks = [f"s1_{i}" for i in range(4)]
        s2_tasks = [f"s2_{i}" for i in range(4)]
        stages = [
            {
                "stage": 1,
                "tasks": s1_tasks,
                "candidates": [
                    {"name": "r1b", "label": "g2r1b", "digest": "d_r1b", "behavior": "b_r1b"},
                    {"name": "r1a", "label": "g2r1a", "digest": "d_r1a", "behavior": "b_r1a"},
                ],
                "ranking": [
                    {
                        "name": "r1b", "label": "g2r1b", "digest": "d_r1b", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.0060, "hl_delta": 0.0060,
                        "probe_pass_rate": 1.0, "probe_feasible": True, "diag_feasible": True, "feasible": True,
                        "probe_deficit": 0.0,
                        "task_probes": {t: {"probe_pass_rate": 1.0, "probe_passed": True} for t in s1_tasks},
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.0060} for t in s1_tasks],
                    },
                    {
                        "name": "r1a", "label": "g2r1a", "digest": "d_r1a", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.0050, "hl_delta": 0.0050,
                        "probe_pass_rate": 1.0, "probe_feasible": True, "diag_feasible": True, "feasible": True,
                        "probe_deficit": 0.0,
                        "task_probes": {t: {"probe_pass_rate": 1.0, "probe_passed": True} for t in s1_tasks},
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.0050} for t in s1_tasks],
                    },
                ],
            },
            {
                "stage": 2,
                "tasks": s2_tasks,
                "candidates": [
                    {"name": "r2_lead", "label": "g2r1b", "digest": "d_r1b", "behavior": "b_r1b",
                     "carried_leader": True},
                    {"name": "r2a", "label": "g2r2a", "digest": "d_r2a", "behavior": "b_r2a"},
                ],
                "ranking": [
                    {
                        "name": "r2_lead", "label": "g2r1b", "digest": "d_r1b", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.0616, "hl_delta": 0.0616,
                        "probe_pass_rate": 0.75, "probe_feasible": False, "diag_feasible": True, "feasible": False,
                        "probe_deficit": 0.15,
                        "task_probes": {t: {"probe_pass_rate": 0.75, "probe_passed": False} for t in s2_tasks},
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.0616} for t in s2_tasks],
                    },
                    {
                        "name": "r2a", "label": "g2r2a", "digest": "d_r2a", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.0410, "hl_delta": 0.0410,
                        "probe_pass_rate": 0.95, "probe_feasible": True, "diag_feasible": True, "feasible": True,
                        "probe_deficit": 0.0,
                        "task_probes": {t: {"probe_pass_rate": 0.95, "probe_passed": False} for t in s2_tasks},
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.0410} for t in s2_tasks],
                    },
                ],
            },
        ]

        # Pooled probe rate for g2r1b is (4*1.0 + 4*0.75)/8 = 0.875 >= 0.85 -> pooled feasible=True,
        # YET Stage 2 row feasible=False -> all_stages_feasible=False & h2h_champion=False!
        finalists = relay.select_finalists(
            stages,
            limit=3,
            min_delta=0.005,
            task_cap=0.03,
            required_probe_pass_rate=0.85,
        )
        self.assertEqual(finalists[0]["digest"], "d_r2a")
        ro_2a = finalists[0]["relay_origin"]
        self.assertTrue(ro_2a["feasible"])
        self.assertTrue(ro_2a["all_stages_feasible"])
        self.assertTrue(ro_2a["h2h_champion"])
        self.assertAlmostEqual(ro_2a["calibrated_delta"], 0.0410, places=4)

        ro_1b = next(f["relay_origin"] for f in finalists if f["digest"] == "d_r1b")
        self.assertTrue(ro_1b["feasible"])  # pooled 0.875 >= 0.85 (no double jeopardy!)
        self.assertFalse(ro_1b["all_stages_feasible"])
        self.assertFalse(ro_1b["h2h_champion"])
        # Unshifted pooled multi-stage HL across four 0.0060 + four 0.0616 tasks == 0.0338 (NOT 0.0616!)
        self.assertAlmostEqual(ro_1b["calibrated_delta"], 0.0338, places=4)

        # Untested Stage-1 runner-up g2r1a receives EB-shrunk offset 0.25*(0.0616 - 0.0060) = +0.0139 -> 0.0189!
        ro_1a = next(f["relay_origin"] for f in finalists if f["digest"] == "d_r1a")
        self.assertAlmostEqual(ro_1a["calibrated_delta"], 0.0050 + 0.25 * (0.0616 - 0.0060), places=4)
        self.assertLess(ro_1a["calibrated_delta"], ro_2a["calibrated_delta"])

        # With limit=1 (power-preserving single finalist), g2r2a is cleanly promoted!
        top1 = relay.select_finalists(stages, limit=1, min_delta=0.005, task_cap=0.03, required_probe_pass_rate=0.85)
        self.assertEqual([c["digest"] for c in top1], ["d_r2a"])

    def test_carried_leader_no_double_jeopardy_when_stage2_rivals_lose(self) -> None:
        """A carried leader passing pooled feasibility (39/40 = 0.975 >= 0.96) and beating incumbent MUST NOT
        be disqualified below a negative-delta Stage-2 rival even if its Stage-2 row missed a tight local bar."""
        s1_tasks = [f"s1_{i}" for i in range(4)]
        s2_tasks = [f"s2_{i}" for i in range(4)]
        stages = [
            {
                "stage": 1,
                "tasks": s1_tasks,
                "candidates": [{"name": "r1a", "label": "g3r1a", "digest": "d_lead", "behavior": "b_lead"}],
                "ranking": [
                    {
                        "name": "r1a", "label": "g3r1a", "digest": "d_lead", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.030, "hl_delta": 0.030,
                        "probe_pass_rate": 1.0, "probe_feasible": True, "diag_feasible": True, "feasible": True,
                        "probe_deficit": 0.0,
                        "task_probes": {t: {"probe_pass_rate": 1.0, "probe_passed": True} for t in s1_tasks},
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.030} for t in s1_tasks],
                    }
                ],
            },
            {
                "stage": 2,
                "tasks": s2_tasks,
                "candidates": [
                    {"name": "r2_lead", "label": "g3r1a", "digest": "d_lead", "behavior": "b_lead",
                     "carried_leader": True},
                    {"name": "r2_lose", "label": "g3r2b", "digest": "d_lose", "behavior": "b_lose"},
                ],
                "ranking": [
                    {
                        "name": "r2_lead", "label": "g3r1a", "digest": "d_lead", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.020, "hl_delta": 0.020,
                        "probe_pass_rate": 0.95, "probe_feasible": False, "diag_feasible": True, "feasible": False,
                        "probe_deficit": 0.03,
                        "task_probes": {t: {"probe_pass_rate": 0.95, "probe_passed": False} for t in s2_tasks},
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.020} for t in s2_tasks],
                    },
                    {
                        "name": "r2_lose", "label": "g3r2b", "digest": "d_lose", "beats_incumbent": False,
                        "paired": 4, "better": 0, "total_tasks": 4, "mean_delta": -0.010, "hl_delta": -0.010,
                        "probe_pass_rate": 1.0, "probe_feasible": True, "diag_feasible": True, "feasible": True,
                        "probe_deficit": 0.0,
                        "task_probes": {t: {"probe_pass_rate": 1.0, "probe_passed": True} for t in s2_tasks},
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": -0.010} for t in s2_tasks],
                    },
                ],
            },
        ]
        chosen = relay.select_finalists(
            stages,
            limit=1,
            min_delta=0.005,
            task_cap=0.03,
            required_probe_pass_rate=0.96,
        )
        self.assertEqual([c["digest"] for c in chosen], ["d_lead"])
        ro = chosen[0]["relay_origin"]
        self.assertTrue(ro["feasible"])
        self.assertTrue(ro["beats_incumbent"])
        self.assertFalse(ro["all_stages_feasible"])
        self.assertAlmostEqual(ro["calibrated_delta"], 0.025, places=4)

    def test_lake1_mode_b_gen2_stage1_stage_scoped_probe_bar(self) -> None:
        """Replay Lake1 Mode B Gen 2 Stage 1: stage-scoped incumbent probe summary uses ONLY Stage-1 tasks
        (mean 0.8333 -> bar 0.8133), never leaking the 8-task suite average (0.9167 -> bar 0.8967)!"""
        s1_ids = ["t_s1_0", "t_s1_1", "t_s1_2", "t_s1_3"]
        s2_ids = ["t_s2_0", "t_s2_1", "t_s2_2", "t_s2_3"]
        s1_rates = {"t_s1_0": 1.0, "t_s1_1": 1.0, "t_s1_2": 0.8333, "t_s1_3": 0.50}
        s2_rates = {tid: 1.0 for tid in s2_ids}
        all_rates = {**s1_rates, **s2_rates}

        view = {
            "incumbent": "h_inc",
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": "h_inc",
                    "incumbent_after": "h_inc",
                    "episodes": [
                        _make_ep(
                            f"ep:g1:{tid}",
                            tid,
                            0.10,
                            harness="h_inc",
                            role="incumbent",
                            probes={"probe_status": "passed" if r >= 1.0 else "failed", "probe_pass_rate": r},
                        )
                        for tid, r in all_rates.items()
                    ],
                }
            ],
        }
        evo = Evolution.__new__(Evolution)
        evo.suite = SimpleNamespace(
            gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.90)
        )
        evo.config = EvolveConfig(suite="s_stage_probe", generations=2, minutes=30.0)

        # Unscoped full-suite average = (3.3333 + 4.0) / 8 = 0.9167 -> bar = 0.8967 (would mark r1a 0.8333 infeasible!)
        full_map, full_rate = evo._incumbent_probe_summary(view, "h_inc")
        self.assertEqual(len(full_map), 8)
        self.assertAlmostEqual(full_rate or 0.0, 0.9167, places=4)

        # Stage-scoped summary strictly on Stage 1 tasks -> mean = 0.8333 -> bar = 0.8133!
        stage_map, stage_rate = evo._incumbent_probe_summary(view, "h_inc", task_ids=set(s1_ids))
        self.assertEqual(set(stage_map.keys()), set(s1_ids))
        self.assertAlmostEqual(stage_rate or 0.0, 0.8333, places=4)

        stage_req_probe = evo._calibrated_target_probe_bar(
            view, "h_inc", incumbent_probe_rate=stage_rate, task_ids=set(s1_ids), mode="outer"
        )
        self.assertIsNotNone(stage_req_probe)
        self.assertAlmostEqual(stage_req_probe or 0.0, 0.8133, places=4)

        # Candidate r1a matching incumbent's 0.8333 probe rate on Stage 1 is marked probe_feasible=True!
        stage_tasks = [SimpleNamespace(id=tid, dataset="g0") for tid in s1_ids]
        cands = [{"name": "r1a", "label": "g2r1a", "digest": "d_r1a", "behavior": "b_r1a"}]
        stage_entries = [
            _make_ep(f"ep:s1:inc:{tid}", tid, 0.10, role="incumbent",
                     probes={"probe_status": "failed", "probe_pass_rate": s1_rates[tid]})
            for tid in s1_ids
        ] + [
            _make_ep(f"ep:s1:c:{tid}", tid, 0.12, role="candidate", candidate="r1a",
                     probes={"probe_status": "failed", "probe_pass_rate": s1_rates[tid]})
            for tid in s1_ids
        ]
        ranked = relay.rank_stage_candidates(
            cands,
            stage_entries,
            stage_tasks,
            required_probe_pass_rate=stage_req_probe,
            incumbent_probes=stage_map,
            min_delta=0.005,
            task_cap=0.03,
        )
        self.assertTrue(ranked[0]["probe_feasible"])
        self.assertTrue(ranked[0]["feasible"])

    def test_consolidated_tail_penalty_matches_between_stage_rank_and_select_finalists(self) -> None:
        """rank_stage_candidates (pick_stage_leader) and select_finalists use the exact same _robust_stage_delta."""
        tasks = [SimpleNamespace(id=f"t{i}", dataset="g0") for i in range(4)]
        cands = [
            {"name": "r1a", "label": "g1r1a", "digest": "d_a", "behavior": "b_a"},
            {"name": "r1b", "label": "g1r1b", "digest": "d_b", "behavior": "b_b"},
        ]
        # Candidate A: steady +0.025 across 3 tasks, modest dip -0.020 on 1 task.
        # Candidate B: +0.035 across 3 tasks, severe dip -0.070 on 1 task (above 2*cap=0.06 -> 2x convex tail!).
        entries = [
            {"role": "incumbent", "task": f"t{i}", "status": "finished", "score": 0.0} for i in range(4)
        ] + [
            {"role": "candidate", "candidate": "r1a", "task": "t0", "status": "finished", "score": 0.025},
            {"role": "candidate", "candidate": "r1a", "task": "t1", "status": "finished", "score": 0.025},
            {"role": "candidate", "candidate": "r1a", "task": "t2", "status": "finished", "score": 0.025},
            {"role": "candidate", "candidate": "r1a", "task": "t3", "status": "finished", "score": -0.020},
            {"role": "candidate", "candidate": "r1b", "task": "t0", "status": "finished", "score": 0.035},
            {"role": "candidate", "candidate": "r1b", "task": "t1", "status": "finished", "score": 0.035},
            {"role": "candidate", "candidate": "r1b", "task": "t2", "status": "finished", "score": 0.035},
            {"role": "candidate", "candidate": "r1b", "task": "t3", "status": "finished", "score": -0.070},
        ]
        ranked = relay.rank_stage_candidates(cands, entries, tasks, min_delta=0.005, task_cap=0.03)
        leader = relay.pick_stage_leader(ranked, fallback_digest="d_inc", fallback_label="inc", task_cap=0.03)
        fins = relay.select_finalists(
            [{"stage": 1, "tasks": [t.id for t in tasks], "candidates": cands, "ranking": ranked}],
            limit=2,
            min_delta=0.005,
            task_cap=0.03,
        )
        self.assertEqual(ranked[0]["digest"], "d_a")
        self.assertEqual(leader["digest"], "d_a")
        self.assertEqual(fins[0]["digest"], "d_a")
        self.assertAlmostEqual(
            ranked[0]["robust_delta"],
            fins[0]["relay_origin"]["robust_norm_delta"],
            places=6,
        )


# ---------------------------------------------------------------------------
# 3. Sign-Honest auto_fast_track VOI & Zero Winner's Curse
# ---------------------------------------------------------------------------


class TestV30SignHonestAutoFastTrackAndWinnersCurse(unittest.TestCase):
    def test_bootstrap_ucb_is_sign_honest_deterministic_and_permutation_invariant(self) -> None:
        overs_a = [-0.08, -0.04, -0.01, -0.002, 0.0, 0.0, 0.0, 0.0]
        overs_b = list(reversed(overs_a))
        u1 = _paired_bootstrap_ucb95(overs_a)
        u2 = _paired_bootstrap_ucb95(overs_b)
        self.assertEqual(u1, u2)
        self.assertLess(u1, 0.0)  # Negative harm stays negative (never zero-clipped!)

        # Single catastrophic negative outlier does NOT inflate bootstrap UCB above 0!
        self.assertLessEqual(_paired_bootstrap_ucb95([-0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 0.0)

        view = _make_voi_view(overs_a, kept=4, total=16, tpl_score=0.0596)
        voi = _recent_template_attribution_voi(view)
        self.assertIsNotNone(voi)
        assert voi is not None
        self.assertNotIn("ucb_pos", voi)
        self.assertIn("boot_ucb", voi)
        self.assertAlmostEqual(voi["boot_ucb"], u1, places=9)

    def test_auto_fast_track_live_run_replays_lake1_b_gh1_b_and_gh1_a(self) -> None:
        # 1) Lake1 Mode B Gen 1: mean_tpl=0.0596 (> 0.05), mean_over=-0.0165 -> FIRES!
        lake1_b_overs = [-0.080, -0.040, -0.010, -0.002, 0.0, 0.0, 0.0, 0.0]
        self.assertAlmostEqual(sum(lake1_b_overs) / 8.0, -0.0165, places=4)
        v_lake1_b = _make_voi_view(lake1_b_overs, kept=6, total=16, tpl_score=0.0596)
        ok_l1, why_l1 = _auto_fast_track_status(v_lake1_b, min_delta=0.005, task_cap=0.03)
        self.assertTrue(ok_l1, f"Lake1 Mode B G1 must trigger auto_fast_track: {why_l1}")
        sat_l1, _, _ = _recent_template_attribution_saturated(v_lake1_b, min_delta=0.005)
        self.assertTrue(sat_l1)

        # 2) GH1 Mode B Gen 1: mean_tpl=0.2224 (> 0.05), mean_over=+0.0007, median=+0.0021,
        #    hl=+0.002375, max=+0.0129 -> FIRES via Rule 2 (low-lift saturation)!
        gh1_b_overs = [-0.0263, 0.0010, 0.0018, 0.0021, 0.0021, 0.0040, 0.0080, 0.0129]
        self.assertAlmostEqual(sum(gh1_b_overs) / 8.0, 0.0007, places=4)
        v_gh1_b = _make_voi_view(gh1_b_overs, kept=4, total=16, tpl_score=0.2224)
        ok_g1b, why_g1b = _auto_fast_track_status(v_gh1_b, min_delta=0.005, task_cap=0.03)
        self.assertTrue(ok_g1b, f"GH1 Mode B G1 must trigger auto_fast_track: {why_g1b}")

        # 3) GH1 Mode A Gen 1: mean_over=+0.0057, 6/8 positive -> STAYS FULL-EPISODE!
        gh1_a_overs = [0.0150, 0.0120, 0.0100, 0.0080, 0.0050, 0.0030, -0.0020, -0.0054]
        self.assertAlmostEqual(sum(gh1_a_overs) / 8.0, 0.0057, places=4)
        v_gh1_a = _make_voi_view(gh1_a_overs, kept=4, total=16, tpl_score=0.2000)
        ok_g1a, why_g1a = _auto_fast_track_status(v_gh1_a, min_delta=0.005, task_cap=0.03)
        self.assertFalse(ok_g1a, f"GH1 Mode A G1 must stay full-episode, got: {why_g1a}")

        # 4) Naive template (mean_tpl <= WEAK_START_THRESHOLD = 0.05) stays full-episode even when over == 0!
        v_naive = _make_voi_view([0.0] * 8, kept=10, total=16, tpl_score=0.03)
        ok_naive, why_naive = _auto_fast_track_status(v_naive, min_delta=0.005, task_cap=0.03)
        self.assertFalse(ok_naive, f"Naive template must not fast-track: {why_naive}")

    def test_auto_fast_track_rule3_high_retention_and_candidate_arm_saturation(self) -> None:
        # High-retention Rule 3a: eff_keep >= 0.85, mean_over < 0.5*min_delta, max_over < task_cap
        v_hi_ret = _make_voi_view([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0038, 0.0130], kept=14, total=16, tpl_score=0.20)
        ok_hr, why_hr = _auto_fast_track_status(v_hi_ret, min_delta=0.005, task_cap=0.03)
        self.assertTrue(ok_hr, why_hr)

        # Candidate-arm Rule 3b: stronger template_only candidate arm saturates while incumbent still catching up
        cand_overs = [0.0, 0.0, -0.0068, 0.0076, 0.0, 0.0, 0.0, 0.0]
        v_cand = _make_voi_view(
            [0.0005, 0.0085, 0.0045, 0.0192, 0.0137, 0.0148, 0.0, 0.0043],
            kept=11,
            total=23,
            tpl_score=0.2876,
            cand_arm={
                "cand": {"name": "a", "digest": "h_cand", "template_only": True},
                "arm": {
                    "harness": "h_cand",
                    "tasks": {
                        f"t{i}": {
                            "template": {"status": "ok", "score": 0.2994},
                            "episode_mean": 0.2994 + ov,
                            "episode_over_template": ov,
                            "episode_count": 2,
                            "scored_start_count": 2 if i not in (2, 3) else 0,
                        }
                        for i, ov in enumerate(cand_overs)
                    },
                },
                "eps": [
                    _make_ep(f"ep:cand:{i}", f"t{i % 8}", 0.2994, harness="h_cand", role="candidate",
                             candidate="a", scored_start=(i < 13))
                    for i in range(16)
                ],
            },
        )
        ok_cs, why_cs = _auto_fast_track_status(v_cand, min_delta=0.005, task_cap=0.03)
        self.assertTrue(ok_cs, why_cs)

    def test_winners_curse_guard_never_reuses_adopting_candidate_or_relay_candidate_episodes(self) -> None:
        """Stochastic role=='candidate' episodes from adopting round (or relay candidate episodes) are NEVER reused."""
        tasks = [synthetic_task(id=f"t{i}", dataset="g0") for i in range(2)]
        inc = seed()
        evo = Evolution.__new__(Evolution)
        evo.config = EvolveConfig(suite="s_wc", generations=3, minutes=30.0, repeats=2, reuse_incumbent=True)
        evo.tasks = tasks
        evo._judge_protocol = lambda: "jp0"
        evo._base_measurement = lambda: "m0"
        evo._evaluation = lambda _e: object()
        evo._reuse_ledger = lambda _eps: _null_ctx()
        snap = Snapshot(until=0, guidance={t.id: None for t in tasks})

        # Round 1 adopted `inc` as a stochastic candidate (role="candidate", scored_start=False)
        view = {
            "incumbent": inc.digest,
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "plan": {"measurement": "m0", "base_measurement": "m0"},
                    "episodes": [
                        _make_ep(f"ep:g1c:{t.id}:{r}", t.id, 0.30, harness=inc.digest, role="candidate",
                                 candidate="a", scored_start=False, rep=r)
                        for t in tasks for r in range(2)
                    ],
                }
            ],
        }
        self.assertIsNone(evo._reusable_incumbent_episodes(view, inc, snap, "m0", generation=2))


class _null_ctx:
    def __enter__(self):
        return None

    def __exit__(self, *_a):
        return False


# ---------------------------------------------------------------------------
# 4. Stale-TPS Stochastic Reuse Guard
# ---------------------------------------------------------------------------


class TestV30StaleTpsStochasticReuseGuard(unittest.TestCase):
    def test_episode_health_fields_persists_tps_and_throttle_cap_saturated(self) -> None:
        # 1) Explicit boolean exported by gateway/runner
        hf_explicit = _episode_health_fields(
            {
                "status": "finished",
                "exit_code": 0,
                "local_evaluations": 2,
                "submissions": 1,
                "accepted_submissions": 1,
                "streaming_tokens_per_sec": 12.4,
                "baseline_stream_tps": 45.0,
                "throttle_excess_seconds": 1100.0,
                "throttle_compensated_seconds": 850.0,
                "throttle_cap_saturated": True,
            },
            budget_seconds=1800.0,
        )
        self.assertAlmostEqual(hf_explicit["streaming_tokens_per_sec"], 12.4, places=2)
        self.assertAlmostEqual(hf_explicit["baseline_stream_tps"], 45.0, places=2)
        self.assertAlmostEqual(hf_explicit["throttle_compensated_seconds"], 850.0, places=1)
        self.assertTrue(hf_explicit["throttle_cap_saturated"])

        # 2) Derived fallback when throttle_comp >= 0.90 * throttle_cap (0.90 * 900 = 810s)
        hf_derived_sat = _episode_health_fields(
            {
                "status": "finished",
                "exit_code": 0,
                "local_evaluations": 2,
                "submissions": 1,
                "streaming_tokens_per_sec": 11.0,
                "throttle_compensated_seconds": 820.0,
            },
            budget_seconds=1800.0,
        )
        self.assertTrue(hf_derived_sat["throttle_cap_saturated"])

        hf_derived_unsat = _episode_health_fields(
            {
                "status": "finished",
                "exit_code": 0,
                "local_evaluations": 2,
                "submissions": 1,
                "streaming_tokens_per_sec": 22.0,
                "throttle_compensated_seconds": 400.0,
            },
            budget_seconds=1800.0,
        )
        self.assertFalse(hf_derived_unsat["throttle_cap_saturated"])

    def test_stale_tps_guard_unit_matrix(self) -> None:
        reused_stoch = [
            _make_ep(f"ep:r{i}", f"t{i}", 0.25, scored_start=False, streaming_tokens_per_sec=45.0,
                     throttle_cap_saturated=False)
            for i in range(4)
        ]
        reused_fast_track = [
            _make_ep(f"ep:ft{i}", f"t{i}", 0.25, fast_track=True, scored_start=True, streaming_tokens_per_sec=45.0)
            for i in range(4)
        ]
        reused_kept_start = [
            _make_ep(f"ep:ks{i}", f"t{i}", 0.25, scored_start=True, streaming_tokens_per_sec=45.0)
            for i in range(4)
        ]

        # Normal speed -> False
        live_normal = [
            _make_ep(f"ep:ln{i}", f"t{i}", 0.24, role="candidate", candidate="a",
                     streaming_tokens_per_sec=42.0, throttle_cap_saturated=False)
            for i in range(4)
        ]
        self.assertFalse(_stale_tps_stochastic_reuse_triggered(reused_stoch, live_normal))

        # Moderate 2x slowdown absorbed without saturating cap -> False
        live_mod = [
            _make_ep(f"ep:lm{i}", f"t{i}", 0.24, role="candidate", candidate="a",
                     streaming_tokens_per_sec=22.0, throttle_cap_saturated=False)
            for i in range(4)
        ]
        self.assertFalse(_stale_tps_stochastic_reuse_triggered(reused_stoch, live_mod))

        # Extreme >3x slowdown (12 < 0.60*45=27) AND throttle_cap_saturated=True -> True on stochastic reuse!
        live_extreme = [
            _make_ep(f"ep:le{i}", f"t{i}", 0.18, role="candidate", candidate="a",
                     streaming_tokens_per_sec=12.0, throttle_cap_saturated=True)
            for i in range(4)
        ]
        self.assertTrue(_stale_tps_stochastic_reuse_triggered(reused_stoch, live_extreme))

        # Never fires on deterministic fast-track or deterministic high-retention kept-start reuse!
        self.assertFalse(_stale_tps_stochastic_reuse_triggered(reused_fast_track, live_extreme))
        self.assertFalse(_stale_tps_stochastic_reuse_triggered(reused_kept_start, live_extreme))

    def test_reusable_incumbent_episodes_blocks_stale_stochastic_reuse_under_extreme_slowdown(self) -> None:
        """_reusable_incumbent_episodes rejects fast-hour Gen 0 stochastic reuse when Gen 1 relay episodes
        show live median TPS < 0.60 * reused median TPS AND saturated throttle cap."""
        tasks = [synthetic_task(id=f"t{i}", dataset="g0") for i in range(2)]
        inc = seed()
        evo = Evolution.__new__(Evolution)
        evo.config = EvolveConfig(suite="s_tps", generations=3, minutes=30.0, repeats=2, reuse_incumbent=True)
        evo.tasks = tasks
        evo._judge_protocol = lambda: "jp0"
        evo._base_measurement = lambda: "m0"
        evo._evaluation = lambda _e: object()
        evo._reuse_ledger = lambda _eps: _null_ctx()
        snap = Snapshot(until=0, guidance={t.id: None for t in tasks})

        # 4 healthy stochastic reps/task across Gen 0 (4 reps so min_pool_reps=4 is satisfied)
        gen0_eps = [
            _make_ep(f"ep:g0:{t.id}:{r}", t.id, 0.25, harness=inc.digest, role="incumbent",
                     scored_start=False, streaming_tokens_per_sec=45.0, throttle_cap_saturated=False, rep=r)
            for t in tasks for r in range(4)
        ]
        base_round0 = {
            "generation": 0,
            "finished": True,
            "plan": {"measurement": "m0", "base_measurement": "m0"},
            "episodes": gen0_eps,
        }

        # Case A: Gen 1 relay ran normally at 42 tok/s -> reuse ALLOWED!
        view_normal = {
            "incumbent": inc.digest,
            "rounds": [
                base_round0,
                {
                    "generation": 1,
                    "finished": False,
                    "relay_stages": [
                        {
                            "stage": 1,
                            "finished": True,
                            "measurement": "m0",
                            "episodes": [
                                _make_ep(f"ep:r1:{t.id}", t.id, 0.26, harness="h_c", role="candidate",
                                         candidate="r1a", scored_start=False, streaming_tokens_per_sec=42.0,
                                         throttle_cap_saturated=False)
                                for t in tasks
                            ],
                        }
                    ],
                },
            ],
        }
        reused_ok = evo._reusable_incumbent_episodes(view_normal, inc, snap, "m0", generation=1)
        self.assertIsNotNone(reused_ok)

        # Case B: Gen 1 relay suffered extreme >3x slowdown (12 tok/s + throttle_cap_saturated=True) -> BLOCKED!
        view_slow = {
            "incumbent": inc.digest,
            "rounds": [
                base_round0,
                {
                    "generation": 1,
                    "finished": False,
                    "relay_stages": [
                        {
                            "stage": 1,
                            "finished": True,
                            "measurement": "m0",
                            "episodes": [
                                _make_ep(f"ep:r1s:{t.id}", t.id, 0.19, harness="h_c", role="candidate",
                                         candidate="r1a", scored_start=False, streaming_tokens_per_sec=12.0,
                                         throttle_cap_saturated=True)
                                for t in tasks
                            ],
                        }
                    ],
                },
            ],
        }
        reused_blocked = evo._reusable_incumbent_episodes(view_slow, inc, snap, "m0", generation=1)
        self.assertIsNone(reused_blocked)

        # Case C: Deterministic kept-start incumbent (scored_start=True) is NEVER blocked by slow TPS!
        gen0_det = [{**e, "scored_start": True} for e in gen0_eps]
        view_det_slow = {
            "incumbent": inc.digest,
            "rounds": [
                {**base_round0, "episodes": gen0_det},
                view_slow["rounds"][1],
            ],
        }
        reused_det = evo._reusable_incumbent_episodes(view_det_slow, inc, snap, "m0", generation=1)
        self.assertIsNotNone(reused_det)

    def test_round_impl_triggers_contemporaneous_refresh_when_live_candidates_hit_extreme_slowdown(self) -> None:
        """When Gen 1 initially reuses Gen 0 stochastic incumbent (45 tok/s) and live candidate episodes hit
        extreme slowdown (12 tok/s + throttle_cap_saturated=True), _round_impl triggers contemporaneous refresh."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [synthetic_task(id=f"t{i}", dataset="g0") for i in range(2)]
            benches = {t.id: synthetic_bench(task=t, frame=synthetic_frame(days=30)) for t in tasks}
            inc = seed()
            evo = Evolution.__new__(Evolution)
            evo.config = EvolveConfig(
                suite="s_rtps", generations=2, minutes=30.0, repeats=2, reuse_incumbent=True, relay_stages=1
            )
            evo.tasks = tasks
            evo.benches = benches
            evo.root = root
            evo.ledger_path = root / "ledger.sqlite3"
            evo.suite = SimpleNamespace(
                id="s_rtps", title="s_rtps", train=[t.id for t in tasks], holdout=[],
                digest="sd_rtps", gates=SuiteGates(min_delta=0.005), tasks=lambda _: tasks,
            )
            evo.cancel = threading.Event()
            evo.method_registry = None
            evo._model_context = None
            evo._active_stop = None
            evo._start_cache = None
            evo._evaluations = {}
            evo._notify = lambda *_a, **_k: None
            evo._judge_protocol = lambda: "jp0"
            evo._base_measurement = lambda: "m0"
            evo._measurement = lambda: "m0"
            evo._snapshot = lambda _rid: Snapshot(until=0, guidance={t.id: None for t in tasks})
            evo._evaluation = lambda _e: SimpleNamespace(score=lambda: 0.2, predictions=np.zeros((1, 1)))
            evo._prefetch_round_v2_metadata = lambda *_a, **_k: {}
            evo._record_template_attribution = lambda *_a, **_k: None
            evo._record_round_playbook = lambda *_a, **_k: None
            evo._check_public_references = lambda *_a, **_k: None
            evo._check_adoption_sealed = lambda *_a, **_k: None

            logged_events: list[tuple[str, dict]] = []
            evo._log = lambda _rid, kind, body: logged_events.append((kind, body))

            gen0_eps = [
                _make_ep(f"ep:g0:{t.id}:{r}", t.id, 0.25, harness=inc.digest, role="incumbent",
                         scored_start=False, streaming_tokens_per_sec=45.0, throttle_cap_saturated=False, rep=r)
                for t in tasks for r in range(4)
            ]
            view = {
                "run_id": "evo:tps",
                "seed": {"digest": inc.digest, "name": "seed"},
                "incumbent": inc.digest,
                "frontier": [{"digest": inc.digest, "behavior": inc.digest, "label": "seed", "role": "incumbent"}],
                "rounds": [
                    {
                        "generation": 0,
                        "finished": True,
                        "incumbent": inc.digest,
                        "incumbent_after": inc.digest,
                        "plan": {"id": "p0", "measurement": "m0", "base_measurement": "m0"},
                        "episodes": gen0_eps,
                    }
                ],
            }
            evo.view = lambda _rid: view

            ep_calls: list[list[tuple]] = []

            def _fake_episodes(_rid, _gen, jobs, _snap, _pid, **kw):
                ep_calls.append(list(jobs))
                if len(ep_calls) == 1:
                    reused_inc = list(kw.get("reused_incumbent") or [])
                    self.assertEqual(len(reused_inc), 4)
                    cand_eps = [
                        _make_ep(f"ep:g1c:{t.id}:{r}", t.id, 0.20, harness=inc.digest, role="candidate",
                                 candidate="a", scored_start=False, streaming_tokens_per_sec=12.0,
                                 throttle_cap_saturated=True, rep=r)
                        for t in tasks for r in range(2)
                    ]
                    return [*reused_inc, *cand_eps]
                # Second call MUST be the contemporaneous incumbent refresh!
                return [
                    _make_ep(f"ep:g1inc_fresh:{t.id}:{r}", t.id, 0.20, harness=inc.digest, role="incumbent",
                             scored_start=False, streaming_tokens_per_sec=12.0,
                             throttle_cap_saturated=True, rep=r)
                    for t in tasks for r in range(2)
                ]

            evo._episodes = _fake_episodes
            evo._propose = lambda *_a, **_k: [{"name": "a", "digest": inc.digest, "harness": inc, "label": "g1a"}]
            evo._replace_under_replicated_timeout_incumbents = lambda *_a, **_k: _a[6]

            with (
                patch.object(loop, "compare_suite") as mock_cmp,
                patch.object(loop, "resolve", return_value=inc),
            ):
                mock_cmp.return_value = SimpleNamespace(
                    to_dict=lambda: {"adopted": False, "reason": "below_practical_delta", "delta": 0.0, "tasks": []}
                )
                evo._round_impl(
                    "evo:tps",
                    view,
                    State(incumbent=inc.digest, generation=1, tried=set()),
                    incumbent=inc,
                )

            # Confirm contemporaneous refresh ran!
            self.assertEqual(len(ep_calls), 2)
            self.assertEqual([(role, name) for _, role, name in ep_calls[1]], [("incumbent", None)])
            ep_fin = next(body for kind, body in logged_events if kind == "episodes_finished")
            self.assertNotIn("incumbent_reused", ep_fin)
            inc_eps_logged = [e for e in ep_fin["episodes"] if e["role"] == "incumbent"]
            self.assertTrue(all(not e.get("reused") for e in inc_eps_logged))
            self.assertEqual({e["episode"] for e in inc_eps_logged},
                             {f"ep:g1inc_fresh:{t.id}:{r}" for t in tasks for r in range(2)})


if __name__ == "__main__":
    unittest.main()
