"""V28 outer-loop regression & offline ledger replay tests for gates.py, relay.py, beam.py, and loop.py.

Covers all 5 V28 root-cause fixes:
1. [P0] 24h Wall-Clock Deadline wind-down (``ended_early=True, reason="wall_clock_deadline"``) & proactive
   pre-shutdown ``auto_verify_on_finish`` triggering ``verify_holdout`` cleanly (idempotent if already verified).
2. [P0] ``relay.py``:
   - Bug A: ``pick_stage_elites`` ``feasible_preserved`` strictly guarded by ``and bool(infeasible_winners)``
     (offline replay of ``gh1_mode_b`` Gen 7 S1 ``#1284``).
   - Bug B: stepping-stone / ``feasible_preserved`` ranking key ``(mean_delta > 0, robust_delta, mean_delta, hl_delta)``
     never inverts positive/higher-robustness stepping stones below negative candidates on noisy ``hl_delta``.
   - Bug C: calibrated ``robust_delta`` tail deadzone ``max(0.25 * task_cap, 1.0 * inc_sd)`` fixing no-op bias
     (offline replay of ``cd1_mode_a`` Gen 10 S1 ``#2893``).
   - Bug D: ``R=1`` incumbent outlier anchoring toward deterministic ``inc_tpl`` when ``|inc_ep - inc_tpl| > 0.03``
     (offline replays of ``gh1_mode_b`` Gen 7 S1 ``TheAutomators`` lucky spike & S2 ``DeepGreens`` crash ``#1438``).
3. [P1] Lightweight incumbent-only VOI probe replacing full-round ``voi_reprobe_due`` (0 candidate agent episodes,
   logs ``voi_reprobe_checked``, resets ``ft_rounds``/``ft_gain``, keeps candidates on deterministic fast-track when
   ``mean_over <= near_zero`` or ``scored_start >= 0.75``, and escalates to full-agent only on genuine positive VOI).
4. [P1] ``active_control_pass_rate`` non-regression & per-group floor (offline replay of ``cd1_mode_a`` Gen 9
   ``g9a`` ``#2749/#2750``) + ``skipped_empty`` diagnostics contract (non-blocking iff both candidate & incumbent have
   empty stage ``stage_origins == 0``; strictly fail-closed whenever ``stage_origins > 0``).
5. [P1] Strictly horizon-dominated stale ``beam_parent`` pruning (offline replay of ``gh1_mode_a`` Gen 4 ``#1567``
   pruning stale ``g2a`` while preserving horizon-complementary specialists) + disjoint orthogonal parallel beam
   charters + incumbent orthogonal fork + ``sibling_screens_path`` plumbing into ``run_evolver``.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.evaluation.gates import GatePolicy, evaluate_candidate_gates
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution import beam, relay
from ecogym.evolution.fold import fold
from ecogym.evolution.loop import (
    VOI_REPROBE_INTERVAL,
    Evolution,
    EvolveConfig,
    Snapshot,
    State,
    _auto_fast_track_status,
    _fast_track_drift_since_last_agent_voi,
    _select_voi_probe_tasks,
    _voi_reprobe_due,
    estimate_upcoming_round_seconds,
)
from ecogym.harness import AgentOptions
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_task

_V28_AUDIT_ROOT = Path(
    "/Users/jiezhou/.gemini/antigravity/brain/2b60f15a-9d35-4472-a6ff-293f2f96dd74/scratch/v28_audit"
)
_GH1_MODE_B_LEDGER = _V28_AUDIT_ROOT / "gh1_mode_b" / "ledger.sqlite3"
_GH1_MODE_A_LEDGER = _V28_AUDIT_ROOT / "gh1_mode_a" / "ledger.sqlite3"
_CD1_MODE_A_LEDGER = _V28_AUDIT_ROOT / "cd1_mode_a" / "ledger.sqlite3"


def _fake_harness(digest_str: str, name: str | None = None, *, root: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        digest=digest_str,
        name=name or digest_str,
        summary=f"summary-{digest_str}",
        root=root or Path("/nonexistent"),
        agent=AgentOptions(
            model="test/model",
            reasoning_effort="high",
            web_search=False,
            subagent_depth=1,
            parallel_tool_calls=4,
        ),
    )


def _eval_with_score(stage, target_score: float, *, label: str = "x") -> Evaluation:
    alpha = 1.0 - float(target_score)
    predicted = stage.observed + alpha * (stage.baseline - stage.observed)
    unscored = np.zeros(len(stage.cells), dtype=int)
    return Evaluation(Genome(f"{label}_{target_score:.6f}"), stage, predicted, unscored)


def _make_ep(
    ep_id: str,
    task_id: str,
    score: float,
    *,
    harness: str = "seed",
    role: str = "incumbent",
    candidate: str | None = None,
    rep: int = 0,
    guidance: str | None = "g0",
    status: str = "finished",
    scored_start: bool = False,
    fast_track: bool = False,
    probes: dict | None = None,
    diagnostics: dict | None = None,
    extra: dict | None = None,
) -> dict:
    item: dict = {
        "episode": ep_id,
        "task": task_id,
        "harness": harness,
        "role": role,
        "candidate": candidate,
        "replicate": rep,
        "guidance": guidance,
        "status": status,
        "score": score,
        "predictions": f"/tmp/{ep_id.replace(':', '_')}.npz",
        "predictions_digest": f"pd_{ep_id}",
        "score_status": "ok",
        "score_stage": "model_selection",
        "score_limits_match": True,
        "scored_start": scored_start,
        "fast_track": fast_track,
        "exit_code": 0,
        "local_evaluations": 2,
        "submissions": 1,
        "uncompensated_lost_seconds": 0.0,
        "budget_seconds": 1800.0,
        "tokens": 100,
        "metered_tokens": 100,
        "seconds": 30.0,
    }
    if probes is not None:
        item["probes"] = probes
    if diagnostics is not None:
        item["diagnostics"] = diagnostics
    if extra:
        item.update(extra)
    return item


def _load_event_body(ledger_path: Path, seq: int) -> dict:
    con = sqlite3.connect(str(ledger_path))
    try:
        row = con.execute("SELECT body FROM events WHERE seq = ?", (seq,)).fetchone()
        assert row is not None, f"event seq {seq} missing in {ledger_path}"
        return json.loads(row[0])
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 1. [P0] 24h Wall-Clock Deadline Wind-Down & Proactive Pre-Shutdown verify_holdout
# ---------------------------------------------------------------------------


class TestP0WallClockDeadlineAndAutoVerify(unittest.TestCase):
    def test_evolve_config_deadline_defaults_roundtrip_and_validation(self) -> None:
        default_cfg = EvolveConfig(suite="s0")
        self.assertIsNone(default_cfg.deadline_unix)
        self.assertEqual(default_cfg.holdout_verify_reserve_seconds, 2400.0)
        self.assertFalse(default_cfg.auto_verify_on_finish)

        # Legacy dict without V28 deadline fields deserializes with backward-compatible defaults
        legacy_dict = default_cfg.to_dict()
        for k in ("deadline_unix", "holdout_verify_reserve_seconds", "auto_verify_on_finish"):
            legacy_dict.pop(k, None)
        restored = EvolveConfig.from_dict(legacy_dict)
        self.assertIsNone(restored.deadline_unix)
        self.assertEqual(restored.holdout_verify_reserve_seconds, 2400.0)
        self.assertFalse(restored.auto_verify_on_finish)

        # Explicit deadline & auto_verify round-trip cleanly
        dl = time.time() + 7200.0
        cfg = EvolveConfig(
            suite="s0",
            deadline_unix=dl,
            holdout_verify_reserve_seconds=1800.0,
            auto_verify_on_finish=True,
        )
        cfg2 = EvolveConfig.from_dict(cfg.to_dict())
        self.assertAlmostEqual(cfg2.deadline_unix or 0.0, dl, places=3)
        self.assertEqual(cfg2.holdout_verify_reserve_seconds, 1800.0)
        self.assertTrue(cfg2.auto_verify_on_finish)

        # Validation rejects invalid values
        with self.assertRaises(ValueError):
            EvolveConfig(suite="s0", deadline_unix=-10.0)
        with self.assertRaises(ValueError):
            EvolveConfig(suite="s0", deadline_unix=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            EvolveConfig(suite="s0", holdout_verify_reserve_seconds=-1.0)
        with self.assertRaises(ValueError):
            EvolveConfig(suite="s0", auto_verify_on_finish="yes")  # type: ignore[arg-type]

    def test_estimate_upcoming_round_seconds_uses_trailing_observed_and_conservative_fallback(self) -> None:
        cfg = EvolveConfig(suite="s0", evolver_minutes=60.0, minutes=45.0, repeats=2, concurrency=8, relay_stages=2)
        # Fallback before any round finished (Gen 1)
        est_cold = estimate_upcoming_round_seconds(
            {"rounds": [], "suite": {"train": [f"t{i}" for i in range(8)]}},
            cfg,
            generation=1,
            fast_track_expected=False,
            n_tasks=8,
        )
        self.assertGreaterEqual(est_cold, 3600.0 + 2 * 2700.0)

        # Trailing observed full-agent rounds (ISO timestamps)
        view_obs = {
            "rounds": [
                {
                    "generation": 1, "finished": True,
                    "started_at": "2026-12-23T10:00:00+00:00",
                    "finished_at": "2026-12-23T14:00:00+00:00",
                    "plan": {"fast_track": False},
                    "episodes": [_make_ep("ep:1", "t0", 0.2, fast_track=False)],
                },
                {
                    "generation": 2, "finished": True,
                    "started_at": "2026-12-23T14:00:00+00:00",
                    "finished_at": "2026-12-23T19:00:00+00:00",
                    "plan": {"fast_track": False},
                    "episodes": [_make_ep("ep:2", "t0", 0.22, fast_track=False)],
                },
                {
                    "generation": 3, "finished": True,
                    "started_at": "2026-12-23T19:00:00+00:00",
                    "finished_at": "2026-12-23T19:05:00+00:00",
                    "plan": {"fast_track": True},
                    "episodes": [_make_ep("ep:3", "t0", 0.23, fast_track=True)],
                },
            ]
        }
        est_agent = estimate_upcoming_round_seconds(view_obs, cfg, generation=4, fast_track_expected=False, n_tasks=8)
        self.assertAlmostEqual(est_agent, 16200.0, delta=1.0)  # median of 14400s and 18000s
        est_ft = estimate_upcoming_round_seconds(view_obs, cfg, generation=4, fast_track_expected=True, n_tasks=8)
        self.assertAlmostEqual(est_ft, 300.0, delta=1.0)

    def test_wall_clock_deadline_winds_down_cleanly_and_auto_verifies_holdout(self) -> None:
        tasks = [synthetic_task(id=f"t{i}", dataset="d0") for i in range(4)]
        holdout_tasks = [synthetic_task(id="h0", dataset="d_hold")]
        suite = SimpleNamespace(
            id="s_dl", title="s_dl", train=[t.id for t in tasks], holdout=[t.id for t in holdout_tasks],
            digest="sd_dl", gates=SuiteGates(min_delta=0.005),
            tasks=lambda kind="train": tasks if kind == "train" else holdout_tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            # Only 1920s (~32 min, matching gh1_mode_b post-Gen 7) remaining before deadline; reserve is 2400s!
            cfg = EvolveConfig(
                suite="s_dl",
                generations=8,
                candidates=2,
                repeats=2,
                evolver_minutes=60.0,
                minutes=45.0,
                deadline_unix=time.time() + 1920.0,
                holdout_verify_reserve_seconds=2400.0,
                auto_verify_on_finish=True,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            run_id = "evo:dl_test"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "holdout_tasks": 1, "digest": suite.digest},
                    "seed": {"digest": "seed_dig", "behavior": "beh_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed_dig"})
                ledger.append(run_id, "episodes_finished", {
                    "generation": 0,
                    "episodes": [_make_ep(f"ep:0:{t.id}", t.id, 0.21, harness="seed_dig") for t in tasks],
                })
                ledger.append(run_id, "round_finished", {
                    "generation": 0, "incumbent": "seed_dig", "adopted": None, "outcome": "baseline",
                })

            round_called = False
            verify_calls: list[str] = []

            def _boom_round(*_a, **_kw):
                nonlocal round_called
                round_called = True
                raise AssertionError("Should wind down cleanly before starting doomed Gen 1 round!")

            def _fake_verify(ledger_path, rid, **kw):
                verify_calls.append(rid)
                out = {
                    "complete": True,
                    "tasks": ["h0"],
                    "versions": {"seed": {"digest": "seed_dig", "episodes": {}}},
                    "decision": {"delta": 0.0, "reason": "ok"},
                }
                with Ledger(ledger_path) as db:
                    db.append(rid, "holdout_verified", out)
                return out

            with (
                patch.object(evo, "_open_benches", return_value=None),
                patch.object(evo, "_watch", return_value=None),
                patch.object(evo, "_round", side_effect=_boom_round),
                patch("ecogym.evolution.verify.verify_holdout", side_effect=_fake_verify),
            ):
                res = evo.run(run_id)

            self.assertFalse(round_called)
            self.assertTrue(res.get("ended_early"))
            self.assertEqual(res.get("reason"), "wall_clock_deadline")
            self.assertEqual(res.get("skipped_generation"), 1)
            self.assertTrue(res.get("holdout_verified"))
            self.assertEqual(verify_calls, [run_id])

            # Ledger view cleanly records ended_early + wall_clock_deadline + holdout_verified
            view = evo.view(run_id)
            self.assertEqual(view["status"], "finished")
            self.assertTrue(view["ended_early"])
            self.assertEqual(view["result"]["reason"], "wall_clock_deadline")
            self.assertIsNotNone(view["verification"]["holdout"])

            # Re-running Evolution.run on already-finished & already-verified incumbent is idempotent (0 new calls!)
            with (
                patch.object(evo, "_open_benches", return_value=None),
                patch("ecogym.evolution.verify.verify_holdout", side_effect=_fake_verify),
            ):
                res2 = evo.run(run_id)
            self.assertEqual(len(verify_calls), 1)
            self.assertTrue(res2.get("holdout_verified"))
            self.assertTrue(res2.get("holdout_verification_reused"))


# ---------------------------------------------------------------------------
# 2. [P0] relay.py Bugs A, B, C, D + Real Ledger Offline Replays
# ---------------------------------------------------------------------------


class TestP0RelayBugsAndOfflineReplays(unittest.TestCase):
    def test_bug_a_and_b_gh1_mode_b_g7_s1_no_unconditional_feasible_preserved_and_no_hl_inversion(self) -> None:
        """Exact gh1_mode_b Gen 7 S1 (#1284) fixture: 3 feasible negative candidates, ZERO infeasible winners.
        Bug A must NOT fire feasible_preserved; Bug B must rank positive/higher-robustness ahead of noisy hl_delta."""
        ranked = [
            {
                "name": "r1a", "label": "g7r1a", "digest": "d22484f8", "behavior": "b_r1a",
                "beats_incumbent": False, "paired": 4, "better": 3, "total_tasks": 4,
                "mean_delta": -0.003623, "hl_delta": 0.003671, "robust_delta": -0.033156,
                "min_delta": -0.037326, "win_rate": 0.75, "feasible": True,
                "probe_feasible": True, "diag_feasible": True, "probe_pass_rate": 1.0,
                "diagnostic_violation_rate": 0.0,
            },
            {
                "name": "r1c", "label": "g7r1c", "digest": "37b43769", "behavior": "b_r1c",
                "beats_incumbent": False, "paired": 4, "better": 3, "total_tasks": 4,
                "mean_delta": -0.004059, "hl_delta": 0.003379, "robust_delta": -0.039602,
                "min_delta": -0.043481, "win_rate": 0.75, "feasible": True,
                "probe_feasible": True, "diag_feasible": True, "probe_pass_rate": 1.0,
                "diagnostic_violation_rate": 0.0,
            },
            {
                "name": "r1b", "label": "g7r1b", "digest": "115e355e", "behavior": "b_r1b",
                "beats_incumbent": False, "paired": 4, "better": 3, "total_tasks": 4,
                "mean_delta": -0.006367, "hl_delta": 0.004597, "robust_delta": -0.042279,
                "min_delta": -0.047376, "win_rate": 0.75, "feasible": True,
                "probe_feasible": True, "diag_feasible": True, "probe_pass_rate": 1.0,
                "diagnostic_violation_rate": 0.0,
            },
        ]
        fallbacks = [
            {"digest": "8f7ef1a3", "behavior": "b_inc", "label": "incumbent", "role": "incumbent", "delta": 0.0},
            {"digest": "ae695904", "behavior": "b_g6b", "label": "g6b", "role": "elite", "delta": 0.002561},
        ]
        # Zero infeasible winners -> feasible_preserved MUST NOT fire, worst candidate g7r1b MUST NOT be promoted!
        elites = relay.pick_stage_elites(
            ranked,
            beam_width=2,
            fallback_elites=fallbacks,
            allow_stepping_stone=True,
            required_probe_pass_rate=0.90,
            max_diagnostic_violation_rate=0.05,
        )
        self.assertFalse(any(e.get("feasible_preserved") for e in elites))
        self.assertNotIn("115e355e", [e["digest"] for e in elites])
        self.assertEqual([e["digest"] for e in elites], ["8f7ef1a3", "ae695904"])

        # When an infeasible winner IS present, feasible_preserved DOES fire AND Bug B ranks r1a (best mean/robust)
        # strictly ahead of r1b (worst mean/robust despite slightly higher noisy hl_delta)!
        infeas_winner = {
            "name": "r1_infeas", "label": "g7r1x", "digest": "deadbeef", "behavior": "b_dead",
            "beats_incumbent": True, "paired": 4, "better": 4, "total_tasks": 4,
            "mean_delta": 0.020, "hl_delta": 0.020, "robust_delta": 0.020,
            "min_delta": 0.010, "win_rate": 1.0, "feasible": False,
            "probe_feasible": False, "diag_feasible": True, "probe_pass_rate": 0.60, "probe_deficit": 0.30,
        }
        elites_with_infeas = relay.pick_stage_elites(
            [infeas_winner, *ranked],
            beam_width=2,
            fallback_elites=fallbacks,
            allow_stepping_stone=True,
            required_probe_pass_rate=0.90,
            max_diagnostic_violation_rate=0.05,
        )
        self.assertEqual(elites_with_infeas[0]["digest"], "d22484f8")  # r1a, NOT worst r1b!
        self.assertTrue(elites_with_infeas[0].get("feasible_preserved"))

        # Stepping-stone ranking (Bug B): positive-mean higher-robustness beats noisier-hl peer
        ss_rows = [
            {
                "name": "r1_noisy_hl", "label": "g1a", "digest": "d_noisy", "behavior": "b_noisy",
                "beats_incumbent": False, "paired": 4, "better": 3, "total_tasks": 4,
                "mean_delta": 0.0025, "hl_delta": 0.0090, "robust_delta": -0.020,
                "min_delta": -0.030, "win_rate": 0.75, "feasible": True,
            },
            {
                "name": "r1_clean", "label": "g1b", "digest": "d_clean", "behavior": "b_clean",
                "beats_incumbent": False, "paired": 4, "better": 3, "total_tasks": 4,
                "mean_delta": 0.0040, "hl_delta": 0.0060, "robust_delta": -0.002,
                "min_delta": -0.010, "win_rate": 0.75, "feasible": True,
            },
        ]
        picked_ss = relay.pick_stage_elites(ss_rows, k=1, allow_stepping_stone=True)
        self.assertEqual(picked_ss[0]["digest"], "d_clean")

    def test_bug_c_robust_delta_calibrated_deadzone_fixes_cd1_mode_a_2893_noop_bias(self) -> None:
        """Exact cd1_mode_a Gen 10 S1 (#2893) fixture: improving r1c ranks #1 strictly ahead of doc-only no-op r1b."""
        tasks = [
            SimpleNamespace(id="t_cuc_dg", dataset="g_cuc"),
            SimpleNamespace(id="t_tom_dl", dataset="g_tom"),
            SimpleNamespace(id="t_mc_b2", dataset="g_b2"),
            SimpleNamespace(id="t_mc_b1", dataset="g_b1"),
        ]
        inc_scores = {"t_cuc_dg": 0.263958, "t_tom_dl": 0.223729, "t_mc_b2": 0.450045, "t_mc_b1": 0.329644}
        cands = [
            {"name": "r1b", "label": "g10r1b", "digest": "239ebb6c", "behavior": "b_r1b"},
            {"name": "r1a", "label": "g10r1a", "digest": "b82faa33", "behavior": "b_r1a"},
            {"name": "r1c", "label": "g10r1c", "digest": "36f713ce", "behavior": "b_r1c"},
        ]
        cand_scores = {
            "r1b": {"t_cuc_dg": 0.261599, "t_tom_dl": 0.223729, "t_mc_b2": 0.450045, "t_mc_b1": 0.330380},
            "r1a": {"t_cuc_dg": 0.261599, "t_tom_dl": 0.222208, "t_mc_b2": 0.450045, "t_mc_b1": 0.381660},
            "r1c": {"t_cuc_dg": 0.259681, "t_tom_dl": 0.228284, "t_mc_b2": 0.458510, "t_mc_b1": 0.323902},
        }
        entries = [
            {"role": "incumbent", "task": tid, "status": "finished", "score": sc}
            for tid, sc in inc_scores.items()
        ]
        for cname, tmap in cand_scores.items():
            for tid, sc in tmap.items():
                entries.append({
                    "role": "candidate", "candidate": cname, "task": tid, "status": "finished", "score": sc,
                })

        ranked = relay.rank_stage_candidates(cands, entries, tasks, min_delta=0.005, task_cap=0.03)
        self.assertEqual(ranked[0]["name"], "r1c")
        self.assertGreater(ranked[0]["robust_delta"], ranked[1]["robust_delta"])

        # Also verify inc_sd widens deadzone cleanly when task has genuine replicate noise (e.g. inc_sd=0.015)
        prior_noisy = {
            "t_mc_b1": [0.315, 0.345],  # sd ~ 0.015 (with contemporary 0.3296 -> sd ~ 0.015)
        }
        entries_noisy = list(entries)
        entries_noisy = [
            e if not (e.get("candidate") == "r1c" and e.get("task") == "t_mc_b1")
            else {**e, "score": 0.317}  # -0.0126 dip, inside 1.0 * inc_sd (~0.015) deadzone!
            for e in entries_noisy
        ]
        ranked_sd = relay.rank_stage_candidates(
            cands, entries_noisy, tasks, incumbent_prior_scores=prior_noisy, min_delta=0.005, task_cap=0.03
        )
        r1c_sd = next(r for r in ranked_sd if r["name"] == "r1c")
        self.assertAlmostEqual(r1c_sd["robust_delta"], r1c_sd["hl_delta"], places=5)

    def test_bug_d_r1_incumbent_outlier_anchoring_spike_and_crash(self) -> None:
        """R=1 incumbent outlier anchoring fixes BOTH gh1_mode_b G7 S1 lucky spike (TheAutomators 0.3603 vs tpl 0.3134)
        AND G7 S2 self-sabotage crash (DeepGreens 0.1243 vs tpl 0.2257)."""
        # Case 1: Lucky positive spike (TheAutomators 0.360347 vs tpl 0.3134)
        s1_tasks = [SimpleNamespace(id=f"t{i}", dataset="g0") for i in range(4)]
        cands_s1 = [
            {"name": "r1a", "label": "g7r1a", "digest": "d22484f8", "behavior": "b_a"},
            {"name": "r1c", "label": "g7r1c", "digest": "37b43769", "behavior": "b_c"},
            {"name": "r1b", "label": "g7r1b", "digest": "115e355e", "behavior": "b_b"},
        ]
        entries_s1 = [
            {"role": "incumbent", "task": "t0", "status": "finished", "score": 0.360347},
            {"role": "incumbent", "task": "t1", "status": "finished", "score": 0.177567},
            {"role": "incumbent", "task": "t2", "status": "finished", "score": 0.141248},
            {"role": "incumbent", "task": "t3", "status": "finished", "score": 0.201853},
            {"role": "candidate", "candidate": "r1a", "task": "t0", "status": "finished", "score": 0.323020},
            {"role": "candidate", "candidate": "r1a", "task": "t1", "status": "finished", "score": 0.179098},
            {"role": "candidate", "candidate": "r1a", "task": "t2", "status": "finished", "score": 0.152465},
            {"role": "candidate", "candidate": "r1a", "task": "t3", "status": "finished", "score": 0.211941},
            {"role": "candidate", "candidate": "r1c", "task": "t0", "status": "finished", "score": 0.316866},
            {"role": "candidate", "candidate": "r1c", "task": "t1", "status": "finished", "score": 0.178342},
            {"role": "candidate", "candidate": "r1c", "task": "t2", "status": "finished", "score": 0.156528},
            {"role": "candidate", "candidate": "r1c", "task": "t3", "status": "finished", "score": 0.213043},
            {"role": "candidate", "candidate": "r1b", "task": "t0", "status": "finished", "score": 0.312970},
            {"role": "candidate", "candidate": "r1b", "task": "t1", "status": "finished", "score": 0.181748},
            {"role": "candidate", "candidate": "r1b", "task": "t2", "status": "finished", "score": 0.151572},
            {"role": "candidate", "candidate": "r1b", "task": "t3", "status": "finished", "score": 0.209256},
        ]
        inc_tpl_s1 = {"t0": 0.3134, "t1": 0.1776, "t2": 0.1412, "t3": 0.2019}
        ranked_s1 = relay.rank_stage_candidates(
            cands_s1, entries_s1, s1_tasks, incumbent_template_scores=inc_tpl_s1, min_delta=0.005, task_cap=0.03
        )
        # V30 Pillar 1.1 deleted outcome-conditioned incumbent_outlier_anchored winsorization:
        # observed incumbent scores are preserved raw & un-anchored on both arms (zero one-arm bias)!
        self.assertFalse(hasattr(relay, "INCUMBENT_R1_OUTLIER_ANCHOR_BAND"))
        self.assertEqual(ranked_s1[0]["name"], "r1a")
        t0_td = next(td for td in ranked_s1[0]["task_deltas"] if td["task"] == "t0")
        self.assertFalse(t0_td.get("incumbent_outlier_anchored"))
        self.assertAlmostEqual(t0_td["incumbent"], 0.360347, places=5)

        # Case 2: Observed R=1 incumbent score (0.124318) is also preserved raw without winsorization!
        s2_tasks = [SimpleNamespace(id=f"s{i}", dataset="g0") for i in range(4)]
        cands_s2 = [{"name": "r2c", "label": "g7r2c", "digest": "47474a63", "behavior": "b_r2c"}]
        entries_s2 = [
            {"role": "incumbent", "task": "s0", "status": "finished", "score": 0.206822},
            {"role": "incumbent", "task": "s1", "status": "finished", "score": 0.191265},
            {"role": "incumbent", "task": "s2", "status": "finished", "score": 0.269369},
            {"role": "incumbent", "task": "s3", "status": "finished", "score": 0.124318},
            {"role": "candidate", "candidate": "r2c", "task": "s0", "status": "finished", "score": 0.214368},
            {"role": "candidate", "candidate": "r2c", "task": "s1", "status": "finished", "score": 0.184227},
            {"role": "candidate", "candidate": "r2c", "task": "s2", "status": "finished", "score": 0.266125},
            {"role": "candidate", "candidate": "r2c", "task": "s3", "status": "finished", "score": 0.194519},
        ]
        inc_tpl_s2 = {"s0": 0.2068, "s1": 0.1913, "s2": 0.2694, "s3": 0.2257}
        ranked_s2 = relay.rank_stage_candidates(
            cands_s2, entries_s2, s2_tasks, incumbent_template_scores=inc_tpl_s2, min_delta=0.005, task_cap=0.03
        )
        s3_td = next(td for td in ranked_s2[0]["task_deltas"] if td["task"] == "s3")
        self.assertFalse(s3_td.get("incumbent_outlier_anchored"))
        self.assertAlmostEqual(s3_td["incumbent"], 0.124318, places=5)

    @unittest.skipUnless(_GH1_MODE_B_LEDGER.is_file() and _CD1_MODE_A_LEDGER.is_file(), "V28 ledgers not present")
    def test_offline_replay_real_ledgers_gh1_b_1284_and_cd1_a_2893(self) -> None:
        # 1) gh1_mode_b #1284 real ledger replay
        b1284 = _load_event_body(_GH1_MODE_B_LEDGER, 1284)
        fallback_1284 = [
            {"digest": "8f7ef1a368175ac8a918449c561d803be7eb8810988557431d25f9672614ee1f",
             "label": "incumbent", "role": "incumbent", "delta": 0.0},
            {"digest": "ae6959047ca138320146f32930a0c9a852c93b1972cc8c73b7a9984431d711b6",
             "label": "g6b", "role": "elite", "delta": 0.002561},
        ]
        elites_1284 = relay.pick_stage_elites(
            b1284["ranking"],
            beam_width=2,
            fallback_elites=fallback_1284,
            allow_stepping_stone=True,
            required_probe_pass_rate=0.90,
            max_diagnostic_violation_rate=0.05,
        )
        self.assertFalse(any(e.get("feasible_preserved") for e in elites_1284))
        self.assertNotIn(
            "115e355e051763aa5dcdd0b9b8a69c722c6d455bfddd39743d264a979f8c7d50",
            [e["digest"] for e in elites_1284],
        )

        # 2) cd1_mode_a #2893 real ledger replay
        b2893 = _load_event_body(_CD1_MODE_A_LEDGER, 2893)
        tasks_2893 = [SimpleNamespace(id=tid, dataset=tid.partition(":")[0]) for tid in b2893["tasks"]]
        cands_2893 = [
            {"name": r["name"], "label": r.get("label") or r["name"], "digest": r["digest"], "behavior": r["behavior"]}
            for r in b2893["ranking"]
        ]
        re_ranked = relay.rank_stage_candidates(
            cands_2893, b2893["episodes"], tasks_2893, min_delta=0.005, task_cap=0.03
        )
        self.assertEqual(re_ranked[0]["name"], "r1c")


# ---------------------------------------------------------------------------
# 3. [P1] Lightweight Incumbent-Only VOI Probe (Replacing Full-Round stall_reset_probe)
# ---------------------------------------------------------------------------


class TestP1LightweightIncumbentOnlyVoiProbe(unittest.TestCase):
    def _build_4ft_view(self, tasks: list) -> dict:
        r2 = {
            "generation": 2, "finished": True, "incumbent": "h1", "incumbent_after": "h2", "adopted": "a",
            "plan": {"fast_track": False},
            "episodes": [
                _make_ep(f"ep:g2:{t.id}:{rep}", t.id, 0.217, harness="h2", scored_start=True, rep=rep)
                for t in tasks for rep in range(2)
            ],
            "template_attribution": {
                "arms": {
                    "incumbent": {
                        "harness": "h2",
                        "tasks": {
                            t.id: {
                                "episode_count": 2, "scored_start_count": 2,
                                "episode_mean": 0.217, "episode_over_template": 0.0,
                                "template": {"status": "ok", "score": 0.217},
                            }
                            for t in tasks
                        },
                    }
                }
            },
        }
        ft_rounds = [
            {
                "generation": g, "finished": True, "incumbent": "h2", "incumbent_after": "h2", "adopted": None,
                "plan": {"fast_track": True},
                "episodes": [_make_ep(f"fast:g{g}:{t.id}", t.id, 0.217, harness="h2", fast_track=True) for t in tasks],
                "candidates": [{
                    "name": "a", "digest": f"c_{g}",
                    "decision": {"adopted": False, "reason": "below_practical_delta", "delta": 0.0012},
                    "smoke": {
                        "tasks": {
                            t.id: {"status": "ok", "score": 0.225, "incumbent_score": 0.217} for t in tasks
                        }
                    },
                }],
            }
            for g in range(3, 3 + VOI_REPROBE_INTERVAL)
        ]
        return {
            "seed": {"digest": "seed", "name": "seed"},
            "incumbent": "h2",
            "rounds": [r2, *ft_rounds],
        }

    def test_voi_probe_selects_stratified_subset_runs_zero_candidate_eps_and_keeps_fast_track(self) -> None:
        tasks = [
            synthetic_task(id=f"t{i}", dataset=("gA" if i < 4 else "gB"))
            for i in range(8)
        ]
        selected = _select_voi_probe_tasks(tasks, generation=7)
        self.assertEqual(len(selected), 4)
        self.assertEqual({t.dataset for t in selected}, {"gA", "gB"})

        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        suite = SimpleNamespace(
            id="s_voi", title="s_voi", train=[t.id for t in tasks], holdout=[], digest="sd_voi",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        view_4ft = self._build_4ft_view(tasks)
        self.assertTrue(_voi_reprobe_due(view_4ft)[0])
        self.assertFalse(_auto_fast_track_status(view_4ft, min_delta=0.005)[0])

        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_voi", generations=10, candidates=1, repeats=2,
                relay_stages=2, evolver_minutes=60.0, auto_fast_track=True,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            run_id = "evo:voi_probe"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "b_seed", "name": "seed"},
                })

            h2 = _fake_harness("h2")
            cand_h = _fake_harness("cand_g7a")
            seen_probe_roles: list[str] = []
            fast_track_called = False
            agent_episodes_called = False

            def _fake_pool(specs, *_a, **_kw):
                out = []
                for h_obj, role, cname, task, rep in specs:
                    seen_probe_roles.append(role)
                    # Mimic gh1_mode_b Gen 7: inc eot = -0.0053, scored_start = 75% (3/4)
                    sc = 0.217 - (0.0212 if len(out) == 0 else 0.0)
                    out.append(_make_ep(
                        f"ep:voi:{task.id}", task.id, sc, harness=h_obj.digest,
                        role=role, candidate=cname, rep=rep, scored_start=(len(out) > 0),
                    ))
                return out

            def _fake_fast_track(_rid, _gen, jobs, _snap, _pid, **kw):
                nonlocal fast_track_called
                fast_track_called = True
                eps = []
                for h_obj, role, cname in jobs:
                    for t in (kw.get("tasks") or tasks):
                        eid = f"fast:{role}:{cname or 'inc'}:{t.id}"
                        sc = 0.220 if role == "candidate" else 0.217
                        evo._evaluations[eid] = _eval_with_score(stage, sc, label=eid)
                        eps.append(_make_ep(
                            eid, t.id, sc, harness=h_obj.digest, role=role, candidate=cname, fast_track=True,
                        ))
                return eps

            def _boom_full_episodes(*_a, **_kw):
                nonlocal agent_episodes_called
                agent_episodes_called = True
                raise AssertionError(
                    "Should stay on deterministic fast-track when incumbent VOI probe is non-positive!"
                )

            with (
                patch("ecogym.evolution.loop.resolve", return_value=h2),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"b_{h.digest}"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_base_measurement", return_value=None),
                patch.object(evo, "_orchestration_digest", return_value="o1"),
                patch.object(evo, "_run_episode_pool", side_effect=_fake_pool),
                patch.object(evo, "_propose", return_value=[{
                    "name": "a", "digest": "cand_g7a", "harness": cand_h, "template_only": True,
                }]),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_fast_track),
                patch.object(evo, "_episodes", side_effect=_boom_full_episodes),
                patch.object(evo, "_record_round_playbook", return_value=None),
            ):
                evo._round(run_id, view_4ft, State(3 + VOI_REPROBE_INTERVAL, "h2", set(), ()))

            # Strictly incumbent-only VOI probe (4 inc eps, 0 candidate agent eps!) + fast-track candidates
            self.assertEqual(seen_probe_roles, ["incumbent"] * 4)
            self.assertTrue(fast_track_called)
            self.assertFalse(agent_episodes_called)

            # voi_reprobe_checked logged to ledger & resets ft_rounds / ft_gain counters!
            with Ledger(lp) as ledger:
                rp_evs = ledger.events(run_id, "voi_reprobe_checked")
            self.assertEqual(len(rp_evs), 1)
            rp_body = rp_evs[0].body
            self.assertFalse(rp_body["positive_voi"])
            self.assertEqual(rp_body["decision"], "fast_track")
            self.assertLessEqual(rp_body["mean_over"], 0.0)
            self.assertGreaterEqual(rp_body["scored_start_rate"], 0.75)

            reset_view = {**view_4ft, "voi_reprobes": [rp_body]}
            ft_rounds, ft_gain, _, _ = _fast_track_drift_since_last_agent_voi(reset_view)
            self.assertEqual(ft_rounds, 0)
            self.assertEqual(ft_gain, 0.0)
            self.assertFalse(_voi_reprobe_due(reset_view)[0])
            self.assertTrue(_auto_fast_track_status(reset_view, min_delta=0.005)[0])

    def test_voi_probe_escalates_to_full_agent_when_positive_voi_confirmed(self) -> None:
        tasks = [synthetic_task(id=f"t{i}", dataset="g0") for i in range(4)]
        bench = synthetic_bench()
        suite = SimpleNamespace(
            id="s_voi_pos", title="s_voi_pos", train=[t.id for t in tasks], holdout=[], digest="sd_vp",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        view_4ft = self._build_4ft_view(tasks)
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(suite="s_voi_pos", generations=10, candidates=1, repeats=2, auto_fast_track=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            run_id = "evo:voi_pos"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "b_seed", "name": "seed"},
                })
            h2 = _fake_harness("h2")
            snap = Snapshot(0, {t.id: None for t in tasks})

            def _positive_pool(specs, *_a, **_kw):
                return [
                    _make_ep(
                        f"ep:vp:{task.id}", task.id, 0.250, harness=h_obj.digest,
                        role=role, candidate=cname, rep=rep, scored_start=False,
                    )
                    for h_obj, role, cname, task, rep in specs
                ]

            with patch.object(evo, "_run_episode_pool", side_effect=_positive_pool):
                rec = evo._run_incumbent_voi_probe(
                    run_id, 7, h2, view_4ft, snap, "m1", reason="interval", min_delta=0.005
                )
            assert rec is not None
            self.assertTrue(rec["positive_voi"])
            self.assertEqual(rec["decision"], "full_agent")
            self.assertGreaterEqual(rec["mean_over"], 0.03)
            # Fresh positive VOI disables auto_fast_track so candidate evaluation uses full-agent episodes
            pos_view = {**view_4ft, "voi_reprobes": [rec]}
            self.assertFalse(_auto_fast_track_status(pos_view, min_delta=0.005)[0])


# ---------------------------------------------------------------------------
# 4. [P1] active_control_pass_rate Non-Regression + skipped_empty Diagnostics
# ---------------------------------------------------------------------------


class TestP1ActiveControlNonRegressionAndSkippedEmptyDiagnostics(unittest.TestCase):
    def test_active_control_non_regression_blocks_cd1_mode_a_g9a_and_allows_clean_g9b(self) -> None:
        """Exact cd1_mode_a Gen 9 (#2749/#2750) replay: g9a drops MC B2 active_control 0.80->0.70 (-10pp) and
        MC B1 0.9091->0.8182 (-9.1pp) while aggregate probe_pass_rate stays 0.9241 >= 0.90; gate MUST block g9a!"""
        policy = GatePolicy(
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )
        groups = {
            "gh_cuc": "gh_cuc", "gh_cuc_dg": "gh_cuc",
            "gh_tom": "gh_tom", "gh_tom_dl": "gh_tom",
            "mc_b1": "mc_b1", "mc_b1_ood": "mc_b1",
            "mc_b2": "mc_b2", "mc_b2_ood": "mc_b2",
        }
        inc_probes = {
            "gh_cuc": {"probe_pass_rate": 1.0, "active_control_pass_rate": 1.0, "active_control_total": 4},
            "gh_cuc_dg": {"probe_pass_rate": 1.0, "active_control_pass_rate": 1.0, "active_control_total": 4},
            "gh_tom": {"probe_pass_rate": 1.0, "active_control_pass_rate": 1.0, "active_control_total": 4},
            "gh_tom_dl": {"probe_pass_rate": 1.0, "active_control_pass_rate": 1.0, "active_control_total": 4},
            "mc_b1": {"probe_pass_rate": 0.9375, "active_control_pass_rate": 0.9091, "active_control_total": 11},
            "mc_b1_ood": {"probe_pass_rate": 0.875, "active_control_pass_rate": 0.8182, "active_control_total": 11},
            "mc_b2": {"probe_pass_rate": 0.8571, "active_control_pass_rate": 0.80, "active_control_total": 10},
            "mc_b2_ood": {"probe_pass_rate": 0.8571, "active_control_pass_rate": 0.80, "active_control_total": 10},
        }
        g9a_probes = {
            **inc_probes,
            "mc_b1": {"probe_pass_rate": 0.875, "active_control_pass_rate": 0.8182, "active_control_total": 11},
            "mc_b2": {"probe_pass_rate": 0.7857, "active_control_pass_rate": 0.70, "active_control_total": 10},
        }
        inc_ac = round(sum(v["active_control_pass_rate"] for v in inc_probes.values()) / len(inc_probes), 4)
        inc_group_ac = {"gh_cuc": 1.0, "gh_tom": 1.0, "mc_b1": 0.8637, "mc_b2": 0.80}

        v_g9a = evaluate_candidate_gates(
            g9a_probes,
            {tid: {"violation_rate": 0.0, "diagnostic_status": "ok"} for tid in groups},
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
            incumbent_active_control_pass_rate=inc_ac,
            incumbent_group_active_control_rates=inc_group_ac,
        )
        self.assertFalse(v_g9a.ok)
        self.assertFalse(v_g9a.probe_passed)
        self.assertTrue(any("probe_active_control_group_failed:mc_b2" in b for b in v_g9a.blockers), v_g9a.blockers)
        self.assertTrue(any("probe_active_control_group_failed:mc_b1" in b for b in v_g9a.blockers), v_g9a.blockers)

        # Clean g9b preserving incumbent active_control rates passes!
        v_g9b = evaluate_candidate_gates(
            inc_probes,
            {tid: {"violation_rate": 0.0, "diagnostic_status": "ok"} for tid in groups},
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
            incumbent_active_control_pass_rate=inc_ac,
            incumbent_group_active_control_rates=inc_group_ac,
        )
        self.assertTrue(v_g9b.ok, v_g9b.blockers)

    @unittest.skipUnless(_CD1_MODE_A_LEDGER.is_file(), "cd1_mode_a ledger not present")
    def test_offline_replay_cd1_mode_a_2749_active_control_regression(self) -> None:
        b2749 = _load_event_body(_CD1_MODE_A_LEDGER, 2749)
        eps = b2749["episodes"]
        inc_by_task: dict[str, list[dict]] = {}
        cand_a_probes: dict[str, dict] = {}
        groups: dict[str, str] = {}
        for ep in eps:
            tid = str(ep["task"])
            groups[tid] = tid.partition(":")[0]
            if ep["role"] == "incumbent":
                inc_by_task.setdefault(tid, []).append(ep)
            elif ep["role"] == "candidate" and ep.get("candidate") == "a":
                cand_a_probes[tid] = dict(ep["probes"])

        inc_ac, inc_grp_ac, inc_probes_map = Evolution._incumbent_active_control_summary(inc_by_task, groups)
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        verdict = evaluate_candidate_gates(
            cand_a_probes,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes_map,
            incumbent_active_control_pass_rate=inc_ac,
            incumbent_group_active_control_rates=inc_grp_ac,
        )
        self.assertFalse(verdict.probe_passed)
        self.assertTrue(any("probe_active_control_group_failed" in b for b in verdict.blockers), verdict.blockers)

    def test_skipped_empty_diagnostics_skips_when_both_empty_and_fails_closed_when_nonempty(self) -> None:
        policy = GatePolicy(require_probes=False, max_diagnostic_violation_rate=0.05)

        # 1) Both candidate & incumbent have skipped_empty with stage_origins=0 -> non-blocking (ok=True)
        cand_empty = {
            "t_valid": {"violation_rate": 0.0, "diagnostic_status": "ok", "stage_origins": 120},
            "t_empty": {
                "violation_rate": None, "diagnostic_status": "skipped_empty",
                "stage_origins": 0, "n_checked": 0,
            },
        }
        inc_empty = {
            "t_valid": {"violation_rate": 0.0, "diagnostic_status": "ok", "stage_origins": 120},
            "t_empty": {
                "violation_rate": None, "diagnostic_status": "skipped_empty",
                "stage_origins": 0, "n_checked": 0,
            },
        }
        v_ok = evaluate_candidate_gates(None, cand_empty, policy, incumbent_diagnostics=inc_empty)
        self.assertTrue(v_ok.ok, v_ok.blockers)
        self.assertTrue(v_ok.diag_passed)
        self.assertIn("diagnostic_skipped_empty:t_empty", v_ok.warnings)

        # 2) Candidate reports skipped_empty when stage_origins > 0 -> strictly FAIL-CLOSED!
        cand_spoof = {
            "t_valid": {"violation_rate": 0.0, "diagnostic_status": "ok", "stage_origins": 120},
            "t_nonempty": {"violation_rate": None, "diagnostic_status": "skipped_empty", "stage_origins": 42},
        }
        v_spoof = evaluate_candidate_gates(None, cand_spoof, policy)
        self.assertFalse(v_spoof.ok)
        self.assertFalse(v_spoof.diag_passed)
        self.assertIn("t_nonempty", v_spoof.diagnostic_errors)

        # 3) Candidate reports skipped_empty while incumbent evaluated non-empty diagnostics -> FAIL-CLOSED!
        inc_nonempty = {
            "t_valid": {"violation_rate": 0.0, "diagnostic_status": "ok", "stage_origins": 120},
            "t_empty": {"violation_rate": 0.0, "diagnostic_status": "ok", "stage_origins": 80},
        }
        v_mismatch = evaluate_candidate_gates(None, cand_empty, policy, incumbent_diagnostics=inc_nonempty)
        self.assertFalse(v_mismatch.ok)
        self.assertFalse(v_mismatch.diag_passed)
        self.assertIn("t_empty", v_mismatch.diagnostic_errors)

        # 4) Legacy broken status="ok" with violation_rate=NaN on non-empty stage remains strictly FAIL-CLOSED!
        cand_nan = {"t_bad": {"violation_rate": float("nan"), "diagnostic_status": "ok", "stage_origins": 50}}
        v_nan = evaluate_candidate_gates(None, cand_nan, policy)
        self.assertFalse(v_nan.ok)
        self.assertFalse(v_nan.diag_passed)
        self.assertEqual(v_nan.diagnostic_errors.get("t_bad"), "missing")

    def test_loop_round_blocks_adoption_on_active_control_regression_end_to_end(self) -> None:
        """End-to-end loop._round test: candidate improves score cleanly with probe_pass_rate >= 0.90,
        but drops group active_control_pass_rate from 0.80 -> 0.70 (-10pp) -> adoption MUST be blocked!"""
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        probe_decl = (SimpleNamespace(name="p0"),)
        tasks = [
            SimpleNamespace(id="g1:a", dataset="g1", probes=probe_decl, diagnostics=()),
            SimpleNamespace(id="g1:b", dataset="g1", probes=probe_decl, diagnostics=()),
            SimpleNamespace(id="g2:a", dataset="g2", probes=probe_decl, diagnostics=()),
            SimpleNamespace(id="g2:b", dataset="g2", probes=probe_decl, diagnostics=()),
        ]
        suite = SimpleNamespace(
            id="s_ac", title="s_ac", train=[t.id for t in tasks], holdout=[], digest="sd_ac",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03, require_probes=True, min_probe_pass_rate=0.70,
                             probe_regression_tol=0.02),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_ac", generations=5, candidates=1, repeats=1,
                template_fast_track=True, auto_fast_track=False,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            run_id = "evo:ac_e2e"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "digest": suite.digest},
                    "seed": {"digest": "seed_dig", "behavior": "b_seed", "name": "seed"},
                })
            inc_h = _fake_harness("inc_dig")
            cand_h = _fake_harness("cand_dig")

            def _fake_ft(_rid, _gen, jobs, _snap, _pid, **kw):
                out = []
                for h_obj, role, cname in jobs:
                    for t in (kw.get("tasks") or tasks):
                        eid = f"fast:{role}:{cname or 'inc'}:{t.id}"
                        sc = 0.34 if role == "candidate" else 0.30
                        evo._evaluations[eid] = _eval_with_score(stage, sc, label=eid)
                        if t.dataset == "g1":
                            prb = {"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed",
                                   "active_control_pass_rate": 1.0, "active_control_total": 4}
                        else:
                            # g2 incumbent has ac=0.80; candidate drops ac to 0.70 (-10pp) while probe stays 0.85!
                            ac_val = 0.70 if role == "candidate" else 0.80
                            pr_val = 0.85 if role == "candidate" else 0.88
                            prb = {"probe_pass_rate": pr_val, "probe_passed": False, "probe_status": "failed",
                                   "active_control_pass_rate": ac_val, "active_control_total": 10}
                        out.append(_make_ep(
                            eid, t.id, sc, harness=h_obj.digest, role=role, candidate=cname,
                            fast_track=True, probes=prb,
                        ))
                return out

            view = {
                "seed": {"digest": "seed_dig", "name": "seed"},
                "incumbent": "inc_dig",
                "rounds": [],
            }
            with (
                patch("ecogym.evolution.loop.resolve", return_value=inc_h),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"b_{h.digest}"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m_ac"),
                patch.object(evo, "_base_measurement", return_value=None),
                patch.object(evo, "_orchestration_digest", return_value="o_ac"),
                patch.object(evo, "_propose", return_value=[{
                    "name": "a", "digest": "cand_dig", "harness": cand_h, "template_only": True,
                }]),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                patch.object(evo, "_record_round_playbook", return_value=None),
            ):
                evo._round(run_id, view, State(1, "inc_dig", set(), ()))

            with Ledger(lp) as ledger:
                comp = ledger.events(run_id, "candidate_compared")
                adop = ledger.events(run_id, "harness_adopted")
            self.assertEqual(len(comp), 1)
            dec = comp[0].body["decision"]
            self.assertFalse(dec["adopted"], dec)
            self.assertTrue(str(dec["reason"]).startswith("probe_gate_failed:"), dec)
            self.assertEqual(dec.get("incumbent_active_control_pass_rate"), 0.9)
            self.assertEqual(dec.get("group_active_control_pass_rates", {}).get("g2"), 0.7)
            self.assertEqual(len(adop), 0)


# ---------------------------------------------------------------------------
# 5. [P1] Strictly Horizon-Dominated Stale Beam Pruning + Disjoint Charters + sibling_screens_path
# ---------------------------------------------------------------------------


class TestP1BeamDominancePruningDisjointChartersAndSiblingScreens(unittest.TestCase):
    def test_prunes_strictly_horizon_dominated_stale_g2a_on_gh1_mode_a_g4(self) -> None:
        """Exact gh1_mode_a Gen 3->Gen 4 (#1567) replay: stale 2-gen-old g2a at -0.0173 with all 3 horizons
        negative (-0.0095, -0.0245, -0.0232) is pruned cleanly; horizon-complementary specialist is preserved!"""
        prev_frontier = [
            {"digest": "401c3a4d", "behavior": "b_g1a", "label": "g1a", "score": 0.2100, "delta": 0.0,
             "generation": 1, "role": "incumbent", "passed": True},
            {"digest": "ba8b2d57", "behavior": "b_g2a", "label": "g2a", "score": 0.216929, "delta": 0.0053,
             "generation": 2, "role": "elite", "passed": False,
             "horizon_deltas": {"1": 0.0050, "6": 0.0060, "24": 0.0040}},
            {"digest": "comp_spec", "behavior": "b_comp", "label": "g2b", "score": 0.2200, "delta": 0.0100,
             "generation": 2, "role": "elite", "passed": False,
             "horizon_deltas": {"1": 0.0250, "6": 0.0010, "24": 0.0010}},
        ]
        # Gen 3 adopts g3a (+0.0243, all horizons positive: h1 +0.0145, h6 +0.0305, h24 +0.0272)
        round_candidates = [{
            "name": "a", "digest": "3c21c686", "behavior": "b_g3a", "status": "adopted",
            "decision": {
                "adopted": True, "delta": 0.024302, "reason": "improved",
                "tasks": [{"task": "t0", "incumbent": 0.2100, "candidate": 0.234264, "delta": 0.024264}],
                "horizons": {"1": 0.014527, "6": 0.030454, "24": 0.027159},
            },
        }]
        # Without comp_spec: g2a is strictly horizon-dominated
        # (max reanchored_h = -0.0095 <= 0, rel_delta = -0.0173 < -0.005)
        frontier_pruned = beam.select_top_k_frontier(
            prev_frontier[:2],
            incumbent_digest="3c21c686", incumbent_behavior="b_g3a", incumbent_label="g3a",
            incumbent_score=0.234264, generation=3, round_candidates=round_candidates,
            beam_width=2, seed_digest="seed",
        )
        self.assertEqual([f["digest"] for f in frontier_pruned], ["3c21c686"])

        # With comp_spec (reanchored h1 = +0.0105 > 0): strictly complementary specialist IS retained!
        frontier_comp = beam.select_top_k_frontier(
            prev_frontier,
            incumbent_digest="3c21c686", incumbent_behavior="b_g3a", incumbent_label="g3a",
            incumbent_score=0.234264, generation=3, round_candidates=round_candidates,
            beam_width=2, seed_digest="seed",
        )
        self.assertEqual([f["digest"] for f in frontier_comp], ["3c21c686", "comp_spec"])

    @unittest.skipUnless(_GH1_MODE_A_LEDGER.is_file(), "gh1_mode_a ledger not present")
    def test_offline_replay_gh1_mode_a_1565_1567_prunes_g2a(self) -> None:
        with Ledger(_GH1_MODE_A_LEDGER) as db:
            rid = [r for r in db.runs() if r.startswith("evo:")][-1]
            v = fold(db.events(rid))
        r2 = next(r for r in v["rounds"] if r["generation"] == 2)
        r3 = next(r for r in v["rounds"] if r["generation"] == 3)
        g3a = next(c for c in r3["candidates"] if c["name"] == "a")
        frontier = beam.select_top_k_frontier(
            r2["frontier"],
            incumbent_digest=g3a["digest"],
            incumbent_behavior=g3a.get("behavior"),
            incumbent_label="g3a",
            incumbent_score=0.234264,
            generation=3,
            round_candidates=r3["candidates"],
            round_episodes=r3["episodes"],
            beam_width=2,
            seed_digest=v["seed"]["digest"],
        )
        self.assertEqual([f["digest"] for f in frontier], [g3a["digest"]])

    def test_parallel_beam_assigns_disjoint_charters_forks_incumbent_and_passes_sibling_screens_path(self) -> None:
        # 1) Direct unit check on assign_beam_branch_charters
        cov = {
            "rows": [
                {
                    "dimension": "regularization_loss", "label": "正则",
                    "candidates": 5, "screen_variants": 20, "wins": 1,
                },
                {
                    "dimension": "representation_features", "label": "特征",
                    "candidates": 0, "screen_variants": 0, "wins": 0,
                },
                {
                    "dimension": "model_family", "label": "模型族",
                    "candidates": 0, "screen_variants": 0, "wins": 0,
                },
            ],
            "blind_spots": ["representation_features", "model_family"],
            "under_explored": ["representation_features", "model_family"],
        }
        parents = [
            {"digest": "g3a", "label": "g3a", "role": "incumbent"},
            {"digest": "g3a", "label": "g3a#explore", "role": "incumbent_fork"},
        ]
        charters = beam.assign_beam_branch_charters(
            2, parents=parents, incumbent_digest="g3a", coverage_audit=cov, model_tools_enabled=True
        )
        self.assertEqual(len(charters), 2)
        self.assertNotEqual(charters[0]["dimension"], charters[1]["dimension"])
        self.assertEqual(
            {charters[0]["dimension"], charters[1]["dimension"]},
            {"representation_features", "model_family"},
        )
        self.assertTrue(charters[1]["incumbent_fork"])
        self.assertIn("同源在任分叉互补侧重", charters[1]["markdown"])

        # 2) End-to-end _propose + _run_beam_branches: pruned 1-element non-seed frontier forks Branch 2 from incumbent,
        # assigns disjoint charters into relay_note, AND forwards identical sibling_screens_path into run_evolver!
        tasks = [synthetic_task(id=f"t{i}", dataset="g0") for i in range(4)]
        suite = SimpleNamespace(
            id="s_beam", title="s_beam", train=[t.id for t in tasks], holdout=[], digest="sd_b",
            gates=SuiteGates(min_delta=0.005), tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_beam", generations=5, candidates=2, beam_width=2, concurrency=2, auto_fast_track=True
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            run_id = "evo:beam_test"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "digest": suite.digest},
                    "seed": {"digest": "seed_dig", "behavior": "b_seed", "name": "seed"},
                })
            inc_h = _fake_harness("g3a_dig", name="g3a")
            view = {
                "run_id": run_id,
                "seed": {"digest": "seed_dig", "name": "seed"},
                "incumbent": "g3a_dig",
                "rounds": [],
                "screens": [],
            }
            # Only 1 frontier entry (after stale g2a was pruned!) -> _propose forks Branch 2 from g3a_dig!
            state = State(
                generation=4,
                incumbent="g3a_dig",
                tried={"b_seed", "b_g3a"},
                frontier=({"digest": "g3a_dig", "behavior": "b_g3a", "label": "g3a", "role": "incumbent"},),
            )
            snap = Snapshot(0, {t.id: None for t in tasks})
            captured_calls: list[dict] = []

            def _fake_run_evolver(*_a, sibling_screens_path=None, relay_note="", **_kw):
                captured_calls.append({
                    "sibling_screens_path": sibling_screens_path,
                    "relay_note": relay_note,
                })
                return {
                    "session": {"status": "finished", "seconds": 10.0, "tokens": 50, "metered_tokens": 50},
                    "candidates": [],
                }

            with (
                patch("ecogym.evolution.loop.behavior_digest", return_value="b_g3a"),
                patch("ecogym.evolution.loop.run_evolver", side_effect=_fake_run_evolver),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
            ):
                evo._propose(run_id, 4, inc_h, view, state, snap)

            self.assertEqual(len(captured_calls), 2)
            # Both parallel branches received the exact same shared sibling_screens.jsonl Path!
            p0 = captured_calls[0]["sibling_screens_path"]
            p1 = captured_calls[1]["sibling_screens_path"]
            self.assertIsInstance(p0, Path)
            self.assertEqual(p0, p1)
            self.assertTrue(str(p0).endswith("sibling_screens.jsonl"))
            # Both parallel branches received complementary mechanism-axis charters!
            n0 = captured_calls[0]["relay_note"]
            n1 = captured_calls[1]["relay_note"]
            self.assertIn("本分支互补探索侧重", n0)
            self.assertIn("本分支互补探索侧重", n1)
            self.assertNotEqual(n0, n1)
            self.assertTrue("同源在任分叉互补侧重" in n0 or "同源在任分叉互补侧重" in n1)


if __name__ == "__main__":
    unittest.main()
