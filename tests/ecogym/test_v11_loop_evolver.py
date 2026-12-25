"""V11 unit tests for evolution loop health gates, shared ModelHealth + fair slots,
budget/attribution/search-401 fixes, fast-track & determinism guards, cross-branch
prediction-fingerprint deduplication, and evolver relay/island fixes.
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ecogym.episodes.judge import JUDGE_PROTOCOL, Limits
from ecogym.episodes.workspace import SCORED_STAGE
from ecogym.evolution import lifecycle
from ecogym.evolution.discovery import prior_search_broken
from ecogym.evolution.evolver import (
    EvolverTools,
    _relay_compared_map,
    _select_eligible_island_member,
    non_template_shell_digest,
    template_digest,
)
from ecogym.evolution.fold import fold, round_research
from ecogym.evolution.lifecycle import ModelHealth, ServiceDown, ServiceGate, model_health
from ecogym.evolution.loop import (
    FAST_TRACK_STALL_RESET,
    Evolution,
    EvolveConfig,
    Snapshot,
    State,
    _all_scored_on_fixed_start,
    _auto_fast_track_status,
    _episode_health_fields,
    _episode_healthy_for_reuse,
    _global_episode_slot,
    _recent_template_attribution_saturated,
    _recent_template_keep_rate,
    _trailing_unadopted_fast_track_rounds,
)
from ecogym.harness import Harness, behavior_digest, store
from ecogym.kernel.ledger import Event, Ledger

from .helpers import synthetic_bench, synthetic_task


def _make_real_harness(
    root: Path,
    *,
    name: str,
    predictor: str,
    instructions: str = "# Rules\nWork carefully.\n",
    model: str = "deepseek-v4-pro",
) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "template").mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\nparent = ""\nauthor = "test"\nsummary = "test {name}"\n\n'
        f'[agent]\nmodel = "{model}"\nreasoning_effort = "high"\n'
        "web_search = false\nsubagent_depth = 0\nparallel_tool_calls = 4\n",
        encoding="utf-8",
    )
    (root / "instructions.md").write_text(instructions, encoding="utf-8")
    (root / "template" / "predictor.py").write_text(predictor, encoding="utf-8")
    return Harness.load(root)


def _fake_suite(tasks):
    return SimpleNamespace(
        id="synthetic.v11",
        title="Synthetic V11",
        digest="suite_v11_digest",
        train=[t.id for t in tasks],
        holdout=[],
        gates=SimpleNamespace(min_delta=0.005, confidence=0.95, test="t"),
        tasks=lambda kind="train": list(tasks) if kind == "train" else [],
    )


# ---------------------------------------------------------------------------
# #04 Compact health fields & baseline reuse health gate
# ---------------------------------------------------------------------------


class TestV11EpisodeHealthGate(unittest.TestCase):
    def test_episode_health_fields_and_healthy_for_reuse_rules(self) -> None:
        # Healthy finished episode (0 exit, some evals, low uncompensated loss)
        healthy = {
            "episode": "ep:ok",
            **_episode_health_fields(
                {
                    "exit_code": 0,
                    "local_evaluations": 2,
                    "submissions": 1,
                    "lost_seconds": 300.0,
                    "stalled_seconds": 250.0,
                    "extended_seconds": 200.0,
                },
                budget_seconds=1800.0,
            ),
        }
        self.assertEqual(healthy["uncompensated_lost_seconds"], 100.0)
        self.assertEqual(healthy["budget_seconds"], 1800.0)
        self.assertTrue(_episode_healthy_for_reuse(healthy))

        # Non-zero exit with zero local_evaluations and zero submissions -> REJECT
        crashed_zero = {
            "episode": "ep:crash",
            **_episode_health_fields(
                {"exit_code": -9, "local_evaluations": 0, "submissions": 0, "lost_seconds": 0.0},
                budget_seconds=1800.0,
            ),
        }
        self.assertFalse(_episode_healthy_for_reuse(crashed_zero))

        # Clean exit_code == 0 with zero local_evaluations/submissions (kept strong start template) -> ALLOW
        clean_kept = {
            "episode": "ep:kept",
            **_episode_health_fields(
                {"exit_code": 0, "local_evaluations": 0, "submissions": 0, "lost_seconds": 0.0},
                budget_seconds=1800.0,
            ),
        }
        self.assertTrue(_episode_healthy_for_reuse(clean_kept))

        # Non-zero timeout exit WITH an accepted submission -> ALLOW; without accepted submission -> REJECT
        timeout_progress = {
            "episode": "ep:timeout_ok",
            "scored_start": False,
            **_episode_health_fields(
                {
                    "exit_code": -15,
                    "local_evaluations": 3,
                    "submissions": 1,
                    "accepted_submissions": 1,
                    "lost_seconds": 100.0,
                },
                budget_seconds=1800.0,
            ),
        }
        self.assertTrue(_episode_healthy_for_reuse(timeout_progress))
        timeout_rejected_sub = {
            "episode": "ep:timeout_rej",
            "status": "timeout",
            "scored_start": True,
            **_episode_health_fields(
                {
                    "exit_code": -15,
                    "local_evaluations": 3,
                    "submissions": 1,
                    "accepted_submissions": 0,
                    "lost_seconds": 100.0,
                },
                budget_seconds=1800.0,
            ),
        }
        self.assertFalse(_episode_healthy_for_reuse(timeout_rejected_sub))

        # >25% uncompensated lost/stalled seconds -> REJECT (500 > 0.25 * 1800 = 450)
        stalled_heavy = {
            "episode": "ep:stalled",
            **_episode_health_fields(
                {
                    "exit_code": 0,
                    "local_evaluations": 2,
                    "submissions": 1,
                    "lost_seconds": 400.0,
                    "stalled_seconds": 600.0,
                    "extended_seconds": 100.0,
                },
                budget_seconds=1800.0,
            ),
        }
        self.assertEqual(stalled_heavy["uncompensated_lost_seconds"], 500.0)
        self.assertFalse(_episode_healthy_for_reuse(stalled_heavy))

        # Compensated stall (600s stalled, 300s extended -> 300s <= 450s) -> ALLOW
        stalled_compensated = {
            "episode": "ep:comp",
            **_episode_health_fields(
                {
                    "exit_code": 0,
                    "local_evaluations": 2,
                    "submissions": 1,
                    "stalled_seconds": 600.0,
                    "extended_seconds": 300.0,
                },
                budget_seconds=1800.0,
            ),
        }
        self.assertEqual(stalled_compensated["uncompensated_lost_seconds"], 300.0)
        self.assertTrue(_episode_healthy_for_reuse(stalled_compensated))

    def test_legacy_ledger_lookup_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with Ledger(lp) as ledger:
                ledger.append("ep:legacy_bad", "episode_started", {"minutes": 20.0})
                ledger.append(
                    "ep:legacy_bad",
                    "episode_finished",
                    {"exit_code": 1, "local_evaluations": 0, "submissions": 0, "lost_seconds": 0.0},
                )
                ledger.append("ep:legacy_stall", "episode_started", {"minutes": 10.0})
                ledger.append(
                    "ep:legacy_stall",
                    "episode_finished",
                    {
                        "exit_code": 0,
                        "local_evaluations": 2,
                        "submissions": 1,
                        "lost_seconds": 250.0,
                        "extended_seconds": 0.0,
                    },
                )
                ledger.append("ep:legacy_good", "episode_started", {"minutes": 20.0})
                ledger.append(
                    "ep:legacy_good",
                    "episode_finished",
                    {"exit_code": 0, "local_evaluations": 4, "submissions": 2, "lost_seconds": 10.0},
                )
                # Entries lacking compact health fields consult ledger when available
                self.assertFalse(_episode_healthy_for_reuse({"episode": "ep:legacy_bad"}, ledger=ledger))
                self.assertFalse(_episode_healthy_for_reuse({"episode": "ep:legacy_stall"}, ledger=ledger))
                self.assertTrue(_episode_healthy_for_reuse({"episode": "ep:legacy_good"}, ledger=ledger))
                # Unknown episode degrades safely without falsely rejecting healthy legacy data
                self.assertTrue(_episode_healthy_for_reuse({"episode": "ep:missing"}, ledger=ledger))
                self.assertTrue(_episode_healthy_for_reuse({"episode": "ep:legacy_bad"}, ledger=None))

    def test_reusable_incumbent_and_baseline_enforce_health_and_consistency(self) -> None:
        tasks = [SimpleNamespace(id=f"t{i}", dataset="g") for i in range(2)]
        suite = _fake_suite(tasks)
        incumbent = SimpleNamespace(digest="h_inc")
        snap = Snapshot(until=0, guidance={t.id: "g1" for t in tasks})
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(suite="synthetic.v11", generations=4, repeats=1, minutes=20.0, reuse_incumbent=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)

            def _ep(
                tid: str,
                score: float,
                *,
                ep_id: str,
                exit_code: int = 0,
                evals: int = 2,
                subs: int = 1,
                uncomp: float = 0.0,
                limits_match: bool = True,
                protocol: str = JUDGE_PROTOCOL,
            ) -> dict:
                return {
                    "episode": ep_id,
                    "task": tid,
                    "harness": "h_inc",
                    "role": "incumbent",
                    "candidate": None,
                    "replicate": 0,
                    "guidance": "g1",
                    "status": "finished",
                    "score": score,
                    "predictions": "/tmp/p.npz",
                    "score_status": "ok",
                    "score_rejudged": False,
                    "score_stage": SCORED_STAGE,
                    "score_limits_match": limits_match,
                    "judge_protocol": protocol,
                    "scored_start": True,
                    "exit_code": exit_code,
                    "local_evaluations": evals,
                    "submissions": subs,
                    "uncompensated_lost_seconds": uncomp,
                    "budget_seconds": 1200.0,
                }

            # 1) Non-zero exit zero-progress episode rejected by BOTH _reusable_incumbent_episodes & _incumbent_baseline
            view_crash = {
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "plan": {"measurement": "m1"},
                    "episodes": [
                        _ep("t0", 0.20, ep_id="ep:t0_ok"),
                        _ep("t1", 0.05, ep_id="ep:t1_crash", exit_code=-9, evals=0, subs=0),
                    ],
                }]
            }
            with patch.object(evo, "_evaluation", return_value=object()):
                self.assertIsNone(evo._reusable_incumbent_episodes(view_crash, incumbent, snap, "m1", generation=2))
            bl_crash = evo._incumbent_baseline(view_crash, incumbent, snap, generation=2, measurement="m1")
            self.assertEqual(bl_crash, {"t0": 0.20})

            # 2) >25% uncompensated stall episode rejected by BOTH
            view_stall = {
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "plan": {"measurement": "m1"},
                    "episodes": [
                        _ep("t0", 0.20, ep_id="ep:t0_ok2"),
                        _ep("t1", 0.08, ep_id="ep:t1_stall", uncomp=400.0),  # 400 > 0.25 * 1200 = 300
                    ],
                }]
            }
            with patch.object(evo, "_evaluation", return_value=object()):
                self.assertIsNone(evo._reusable_incumbent_episodes(view_stall, incumbent, snap, "m1", generation=2))
            bl_stall = evo._incumbent_baseline(view_stall, incumbent, snap, generation=2, measurement="m1")
            self.assertEqual(bl_stall, {"t0": 0.20})

            # 3) _incumbent_baseline also verifies measurement, score_limits_match, and judge_protocol
            view_mismatch = {
                "rounds": [
                    {
                        "generation": 0,
                        "finished": True,
                        "plan": {"measurement": "m_old"},
                        "episodes": [
                            _ep("t0", 0.99, ep_id="ep:old0"),
                            _ep("t1", 0.99, ep_id="ep:old1"),
                        ],
                    },
                    {
                        "generation": 1,
                        "finished": True,
                        "plan": {"measurement": "m1"},
                        "episodes": [
                            _ep("t0", 0.30, ep_id="ep:bad_lim", limits_match=False),
                            _ep("t1", 0.31, ep_id="ep:bad_proto", protocol="old-proto/0"),
                        ],
                    },
                ]
            }
            self.assertEqual(
                evo._incumbent_baseline(view_mismatch, incumbent, snap, generation=2, measurement="m1"),
                {},
            )

            # 4) Healthy matching entries pass BOTH
            view_ok = {
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "plan": {"measurement": "m1"},
                    "episodes": [
                        _ep("t0", 0.22, ep_id="ep:ok0", uncomp=100.0),
                        _ep("t1", 0.24, ep_id="ep:ok1", uncomp=120.0),
                    ],
                }]
            }
            with patch.object(evo, "_evaluation", return_value=object()):
                reused = evo._reusable_incumbent_episodes(view_ok, incumbent, snap, "m1", generation=2)
                self.assertIsNotNone(reused)
                self.assertEqual(len(reused[0]), 2)
            self.assertEqual(
                evo._incumbent_baseline(view_ok, incumbent, snap, generation=2, measurement="m1"),
                {"t0": 0.22, "t1": 0.24},
            )

    def test_episode_and_recover_episodes_persist_compact_health_fields(self) -> None:
        bench = synthetic_bench()
        suite = _fake_suite([bench.task])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            cfg = EvolveConfig(suite="synthetic.v11", repeats=1, retries=0, concurrency=1, minutes=30.0)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches[bench.task.id] = bench
            harness = SimpleNamespace(digest="h_seed", agent=SimpleNamespace(model=None))
            snap = Snapshot(0, {bench.task.id: None})

            fake_res = {
                "episode": "ep:run1",
                "status": "finished",
                "score": 0.15,
                "predictions": str(root / "p.npz"),
                "scored": {"predictions_digest": "pd1", "digest": "prog1", "start": True,
                           "stage": SCORED_STAGE, "judge_protocol": JUDGE_PROTOCOL, "status": "ok"},
                "tokens": 100,
                "metered_tokens": 50,
                "seconds": 25.0,
                "exit_code": 0,
                "local_evaluations": 3,
                "submissions": 1,
                "lost_seconds": 120.0,
                "stalled_seconds": 180.0,
                "extended_seconds": 60.0,
            }
            with (
                patch("ecogym.evolution.loop.run_episode", return_value=fake_res),
                patch.object(evo, "_gate", return_value=None),
            ):
                entry = evo._episode("evo:h1", 1, harness, "incumbent", None, bench.task, 0, snap, "plan1", 0)
            self.assertEqual(entry["exit_code"], 0)
            self.assertEqual(entry["local_evaluations"], 3)
            self.assertEqual(entry["submissions"], 1)
            self.assertEqual(entry["uncompensated_lost_seconds"], 120.0)
            self.assertEqual(entry["budget_seconds"], 1800.0)

            # Now test _recover_episodes persists identical compact health fields
            with Ledger(lp) as ledger:
                ledger.append("ep:rec1", "episode_started", {
                    "task_id": bench.task.id,
                    "harness": {"digest": "h_seed"},
                    "minutes": 15.0,
                    "limits": asdict(cfg.limits),
                    "context": {
                        "evolution": "evo:h1", "generation": 1, "role": "incumbent",
                        "candidate": None, "replicate": 0, "attempt": 0, "round_plan": "plan_rec",
                    },
                })
                ledger.append("ep:rec1", "episode_scored", {
                    "score": 0.18, "predictions": "predictions.npz", "predictions_digest": "pd_rec",
                    "digest": "prog1", "start": True, "stage": SCORED_STAGE,
                    "judge_protocol": JUDGE_PROTOCOL, "status": "ok",
                })
                ledger.append("ep:rec1", "episode_finished", {
                    "status": "finished", "tokens": 50, "metered_tokens": 25, "seconds": 10.0,
                    "trajectory": {"dir": str(root)},
                    "exit_code": -9, "local_evaluations": 0, "submissions": 0,
                    "lost_seconds": 300.0, "stalled_seconds": 100.0, "extended_seconds": 50.0,
                })
            with patch.object(evo, "_evaluation", return_value=object()):
                recovered, _ = evo._recover_episodes("evo:h1", 1, "plan_rec", snap)
            self.assertEqual(len(recovered), 1)
            rec_entry = next(iter(recovered.values()))
            self.assertEqual(rec_entry["exit_code"], -9)
            self.assertEqual(rec_entry["local_evaluations"], 0)
            self.assertEqual(rec_entry["submissions"], 0)
            self.assertEqual(rec_entry["uncompensated_lost_seconds"], 250.0)
            self.assertEqual(rec_entry["budget_seconds"], 900.0)
            self.assertFalse(_episode_healthy_for_reuse(rec_entry))


# ---------------------------------------------------------------------------
# #08 Shared ModelHealth, per-run ServiceGate, non-blocking recheck, fair slots, fold per-model waiting
# ---------------------------------------------------------------------------


class TestV11SharedModelHealthAndFairSlots(unittest.TestCase):
    def test_shared_model_health_independent_logs_limits_and_no_cross_run_poisoning(self) -> None:
        health = ModelHealth("v11test/model-shared")
        # Registry maps canonical key to same instance
        h_a = model_health("deepseek-v4-pro")
        h_b = model_health("deepseek-official/deepseek-v4-pro")
        self.assertIs(h_a, h_b)

        logs_r1: list[tuple[str, dict]] = []
        logs_r2: list[tuple[str, dict]] = []
        gate_r1 = ServiceGate("v11test/model-shared", 0.06, lambda k, b: logs_r1.append((k, b)), health=health)
        gate_r2 = ServiceGate("v11test/model-shared", 2.0, lambda k, b: logs_r2.append((k, b)), health=health)

        probes = {"n": 0}

        def fake_answers(ref: str) -> tuple[str, str]:
            probes["n"] += 1
            # First call: confirm outage -> down; next 2 recovery probes -> down; 4th -> ok!
            if probes["n"] <= 3:
                return ("down", f"503 attempt {probes['n']}")
            return ("ok", "200")

        cancel_r1 = threading.Event()
        cancel_r2 = threading.Event()
        r1_exc: list[BaseException] = []
        r2_done = threading.Event()
        r2_exc: list[BaseException] = []

        with (
            patch.object(lifecycle, "PROBE_EVERY", 0.03),
            patch("ecogym.evolution.lifecycle.providers.answers", side_effect=fake_answers),
        ):
            self.assertTrue(gate_r1.confirm("503 service down"))
            # Both gates immediately observe is_down without blocking
            self.assertTrue(gate_r1.is_down)
            self.assertTrue(gate_r2.is_down)

            def run1() -> None:
                try:
                    gate_r1.wait(cancel_r1)
                except BaseException as exc:
                    r1_exc.append(exc)

            def run2() -> None:
                try:
                    gate_r2.wait(cancel_r2)
                    r2_done.set()
                except BaseException as exc:
                    r2_exc.append(exc)

            t1 = threading.Thread(target=run1)
            t2 = threading.Thread(target=run2)
            t1.start()
            t2.start()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)

        # Short-timeout Run 1 gave up with ServiceDown(outage=True) and logged its own events
        self.assertEqual(len(r1_exc), 1)
        self.assertIsInstance(r1_exc[0], ServiceDown)
        self.assertTrue(r1_exc[0].outage)
        self.assertEqual([k for k, _ in logs_r1], ["outage_started", "outage_ended"])
        self.assertFalse(logs_r1[1][1]["recovered"])

        # Long-timeout Run 2 was NOT poisoned by Run 1's _gave_up; it recovered cleanly!
        self.assertEqual(r2_exc, [])
        self.assertTrue(r2_done.is_set())
        self.assertEqual([k for k, _ in logs_r2], ["outage_started", "outage_ended"])
        self.assertTrue(logs_r2[1][1]["recovered"])

        # Brand-new Run 3 sees healthy state immediately
        logs_r3: list[tuple[str, dict]] = []
        gate_r3 = ServiceGate("v11test/model-shared", 60.0, lambda k, b: logs_r3.append((k, b)), health=health)
        self.assertFalse(gate_r3.is_down)
        gate_r3.wait(threading.Event())
        self.assertEqual(logs_r3, [])

    def test_shared_model_health_refused_broadcasts_and_does_not_poison_new_run(self) -> None:
        health = ModelHealth("v11test/model-refused")
        logs_r1: list[tuple[str, dict]] = []
        logs_r2: list[tuple[str, dict]] = []
        gate_r1 = ServiceGate("v11test/model-refused", 5.0, lambda k, b: logs_r1.append((k, b)), health=health)
        gate_r2 = ServiceGate("v11test/model-refused", 5.0, lambda k, b: logs_r2.append((k, b)), health=health)
        calls = {"n": 0}

        def fake_answers(ref: str) -> tuple[str, str]:
            calls["n"] += 1
            if calls["n"] == 1:
                return ("down", "503")
            if calls["n"] == 2:
                return ("refused", "401 invalid key")
            return ("ok", "key fixed")

        e1: list[BaseException] = []
        e2: list[BaseException] = []

        with (
            patch.object(lifecycle, "PROBE_EVERY", 0.03),
            patch("ecogym.evolution.lifecycle.providers.answers", side_effect=fake_answers),
        ):
            self.assertTrue(gate_r1.confirm("503"))
            self.assertTrue(gate_r2.confirm("503"))  # joins existing outage without extra probe
            self.assertEqual(calls["n"], 1)

            t1 = threading.Thread(target=lambda: self._capture(gate_r1.wait, e1))
            t2 = threading.Thread(target=lambda: self._capture(gate_r2.wait, e2))
            t1.start()
            t2.start()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)

            # Both waiting runs immediately received refusal (outage=False) from single deduplicated probe
            self.assertEqual(calls["n"], 2)
            self.assertEqual(len(e1), 1)
            self.assertEqual(len(e2), 1)
            self.assertIsInstance(e1[0], ServiceDown)
            self.assertFalse(e1[0].outage)
            self.assertIsInstance(e2[0], ServiceDown)
            self.assertFalse(e2[0].outage)

            # Later Run 3 starts after key fix: NOT poisoned, and confirm() re-probes cleanly -> ok!
            gate_r3 = ServiceGate("v11test/model-refused", 5.0, lambda k, b: None, health=health)
            self.assertFalse(gate_r3.is_down)
            gate_r3.wait(threading.Event())
            self.assertFalse(gate_r3.confirm("transient"))
            self.assertEqual(calls["n"], 3)

    def test_concurrent_mark_down_and_record_probe_closes_outage_cleanly(self) -> None:
        # 1) Run A marks model down while concurrent Run B's in-flight probe calls record_probe("ok")
        health_ok = ModelHealth("v11test/race-ok")
        logs_a: list[tuple[str, dict]] = []
        gate_a = ServiceGate("v11test/race-ok", 5.0, lambda k, b: logs_a.append((k, b)), health=health_ok)
        with patch("ecogym.evolution.lifecycle.providers.answers", return_value=("down", "503")):
            self.assertTrue(gate_a.confirm("503"))
        self.assertEqual([k for k, _ in logs_a], ["outage_started"])
        health_ok.record_probe("ok", "200")
        health_ok.record_probe("ok", "200")
        gate_a.wait(threading.Event())
        self.assertEqual([k for k, _ in logs_a], ["outage_started", "outage_ended"])
        self.assertTrue(logs_a[1][1]["recovered"])
        self.assertIsNone(gate_a._active_outage_id)

        # 2) Run A marks model down while concurrent Run B's in-flight probe calls record_probe("refused")
        health_ref = ModelHealth("v11test/race-refused")
        logs_ref: list[tuple[str, dict]] = []
        gate_ref = ServiceGate("v11test/race-refused", 5.0, lambda k, b: logs_ref.append((k, b)), health=health_ref)
        with patch("ecogym.evolution.lifecycle.providers.answers", return_value=("down", "503")):
            self.assertTrue(gate_ref.confirm("503"))
        health_ref.record_probe("refused", "401 invalid key")
        with self.assertRaises(ServiceDown) as caught:
            gate_ref.wait(threading.Event())
        self.assertFalse(caught.exception.outage)
        self.assertEqual([k for k, _ in logs_ref], ["outage_started", "outage_ended"])
        self.assertFalse(logs_ref[1][1]["recovered"])
        self.assertIn("401", logs_ref[1][1]["error"])
        self.assertIsNone(gate_ref._active_outage_id)

        # 3) Defense-in-depth: even if outcome was evicted from cache while is_up is True, wait() still closes outage
        health_evict = ModelHealth("v11test/race-evict")
        logs_ev: list[tuple[str, dict]] = []
        gate_ev = ServiceGate("v11test/race-evict", 5.0, lambda k, b: logs_ev.append((k, b)), health=health_evict)
        with patch("ecogym.evolution.lifecycle.providers.answers", return_value=("down", "503")):
            self.assertTrue(gate_ev.confirm("503"))
        health_evict.record_probe("ok", "200")
        health_evict.record_probe("ok", "200")
        health_evict._outage_outcomes.clear()
        gate_ev.wait(threading.Event())
        self.assertEqual([k for k, _ in logs_ev], ["outage_started", "outage_ended"])
        self.assertTrue(logs_ev[1][1]["recovered"])
        self.assertIsNone(gate_ev._active_outage_id)

    @staticmethod
    def _capture(fn, out: list[BaseException]) -> None:
        try:
            fn(threading.Event())
        except BaseException as exc:
            out.append(exc)

    def test_episode_releases_global_slot_when_gate_goes_down_before_waiting(self) -> None:
        bench = synthetic_bench()
        suite = _fake_suite([bench.task])
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(suite="synthetic.v11", repeats=1, retries=0, concurrency=1, minutes=10.0)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches[bench.task.id] = bench
            harness = SimpleNamespace(digest="h_x", agent=SimpleNamespace(model=None))
            snap = Snapshot(0, {bench.task.id: None})

            gate_down_event = threading.Event()
            in_gate_wait = threading.Event()
            release_gate_wait = threading.Event()
            y_got_slot = threading.Event()

            class FlippingGate:
                def __init__(self) -> None:
                    self.wait_calls = 0
                    self.down = False

                @property
                def is_down(self) -> bool:
                    return self.down

                def wait(self, cancel) -> None:
                    self.wait_calls += 1
                    if self.wait_calls == 2:
                        # Second wait happens AFTER releasing global slot due to is_down!
                        in_gate_wait.set()
                        release_gate_wait.wait(timeout=3.0)
                        self.down = False

                def confirm(self, error: str) -> bool:
                    return False

            gate = FlippingGate()
            holder_entered = threading.Event()
            holder_release = threading.Event()

            def holder() -> None:
                with _global_episode_slot(threading.Event(), run_id="evo:holder"):
                    holder_entered.set()
                    holder_release.wait(timeout=3.0)

            def healthy_model_y() -> None:
                # Wait until X is parked inside gate.wait() — if X held the global slot, Y would deadlock!
                self.assertTrue(in_gate_wait.wait(timeout=3.0))
                with _global_episode_slot(threading.Event(), run_id="evo:healthy_y"):
                    y_got_slot.set()
                release_gate_wait.set()

            fake_res = {
                "episode": "ep:x1", "status": "finished", "score": 0.2, "predictions": "/tmp/x.npz",
                "scored": {}, "tokens": 10, "metered_tokens": 5, "seconds": 1.0,
            }
            with (
                patch.dict(os.environ, {"ECOGYM_MAX_CONCURRENT_EPISODES": "1"}),
                patch("ecogym.evolution.loop.run_episode", return_value=fake_res) as mock_run,
                patch.object(evo, "_gate", return_value=gate),
            ):
                th = threading.Thread(target=holder)
                ty = threading.Thread(target=healthy_model_y)
                th.start()
                self.assertTrue(holder_entered.wait(timeout=2.0))

                res_box: list[dict] = []

                def run_x() -> None:
                    res_box.append(
                        evo._episode("evo:model_x", 1, harness, "incumbent", None, bench.task, 0, snap, "p1", 0)
                    )

                tx = threading.Thread(target=run_x)
                ty.start()
                tx.start()
                # Let X pass initial gate.wait() and queue behind holder for the 1 global slot
                time.sleep(0.08)
                gate.down = True
                gate_down_event.set()
                holder_release.set()
                th.join(timeout=3.0)
                ty.join(timeout=3.0)
                tx.join(timeout=3.0)

            self.assertTrue(y_got_slot.is_set(), "Healthy run Y must acquire global slot while X sleeps in gate.wait")
            self.assertEqual(gate.wait_calls, 2)
            self.assertEqual(mock_run.call_count, 1)
            self.assertEqual(res_box[0]["status"], "finished")

    def test_fair_round_robin_global_episode_slot_prevents_run_starvation(self) -> None:
        order: list[str] = []
        order_lock = threading.Lock()
        a0_in = threading.Event()
        a0_release = threading.Event()
        all_queued = threading.Event()

        def run_a_initial() -> None:
            with _global_episode_slot(threading.Event(), run_id="evo:run_A"):
                with order_lock:
                    order.append("A0")
                a0_in.set()
                a0_release.wait(timeout=3.0)

        def worker(run_id: str, label: str, hold_s: float = 0.03) -> None:
            with _global_episode_slot(threading.Event(), run_id=run_id):
                with order_lock:
                    order.append(label)
                time.sleep(hold_s)

        with patch.dict(os.environ, {"ECOGYM_MAX_CONCURRENT_EPISODES": "1"}):
            t_a0 = threading.Thread(target=run_a_initial)
            t_a0.start()
            self.assertTrue(a0_in.wait(timeout=2.0))

            # Run A queues a burst of 4 episodes first, then Run B queues 2 episodes
            a_threads = [threading.Thread(target=worker, args=("evo:run_A", f"A{i}")) for i in range(1, 5)]
            for t in a_threads:
                t.start()
            time.sleep(0.06)
            b_threads = [threading.Thread(target=worker, args=("evo:run_B", f"B{i}")) for i in range(1, 3)]
            for t in b_threads:
                t.start()
            time.sleep(0.06)
            all_queued.set()
            a0_release.set()

            for t in [t_a0, *a_threads, *b_threads]:
                t.join(timeout=5.0)

        # Immediately after A0 releases, Run B MUST get the next slot (B1) instead of starving behind A1..A4!
        self.assertEqual(order[0], "A0")
        self.assertEqual(order[1], "B1")
        # Alternates fairly: A gets next, then B2, then A borrows all remaining idle slots
        self.assertTrue(order[2].startswith("A"))
        self.assertEqual(order[3], "B2")
        self.assertEqual(len(order), 7)

    def test_fair_slot_releases_on_exception(self) -> None:
        with patch.dict(os.environ, {"ECOGYM_MAX_CONCURRENT_EPISODES": "1"}):
            with self.assertRaises(RuntimeError), _global_episode_slot(threading.Event(), run_id="evo:err"):
                raise RuntimeError("boom")
            # Slot must be immediately reusable
            entered = False
            with _global_episode_slot(threading.Event(), run_id="evo:next"):
                entered = True
            self.assertTrue(entered)

    def test_fold_maintains_outage_waiting_state_per_model(self) -> None:
        ev0 = Event(seq=1, run_id="evo:w", at="2026-12-01T00:00:00Z", kind="evolve_started", body={
            "config": {"generations": 2},
            "suite": {"id": "s", "train": ["t0"], "digest": "sd"},
            "seed": {"digest": "seed", "name": "seed", "behavior": "b_seed"},
        }, hash="h0")
        ev1 = Event(seq=2, run_id="evo:w", at="2026-12-01T00:01:00Z", kind="round_started",
                    body={"generation": 1, "incumbent": "seed"}, hash="h1")
        ev2 = Event(seq=3, run_id="evo:w", at="2026-12-01T00:02:00Z", kind="outage_started", body={
            "model": "model-a", "error": "503 A", "limit_minutes": 60.0,
        }, hash="h2")
        ev3 = Event(seq=4, run_id="evo:w", at="2026-12-01T00:03:00Z", kind="outage_started", body={
            "model": "model-b", "error": "503 B", "limit_minutes": 60.0,
        }, hash="h3")
        ev4 = Event(seq=5, run_id="evo:w", at="2026-12-01T00:04:00Z", kind="outage_ended", body={
            "model": "model-a", "recovered": True, "seconds": 120, "probes": 2,
        }, hash="h4")
        ev5 = Event(seq=6, run_id="evo:w", at="2026-12-01T00:05:00Z", kind="outage_ended", body={
            "model": "model-b", "recovered": True, "seconds": 120, "probes": 2,
        }, hash="h5")

        view_after_a_recovers = fold([ev0, ev1, ev2, ev3, ev4])
        # Recovery of model-a MUST NOT clear active outage of model-b!
        self.assertIn("waiting", view_after_a_recovers)
        self.assertEqual(view_after_a_recovers["waiting"]["model"], "model-b")
        self.assertEqual(set(view_after_a_recovers["waiting_models"].keys()), {"model-b"})

        view_after_both_recover = fold([ev0, ev1, ev2, ev3, ev4, ev5])
        self.assertNotIn("waiting", view_after_both_recover)
        self.assertNotIn("waiting_models", view_after_both_recover)


# ---------------------------------------------------------------------------
# #09 Budget cap, search 401 circuit breaker & multi-model reward attribution
# ---------------------------------------------------------------------------


class TestV11BudgetSearchAttribution(unittest.TestCase):
    def test_branch_tokens_and_stage_tokens_strictly_respect_total_cap(self) -> None:
        tasks = [synthetic_task(id=f"t{i}") for i in range(4)]
        suite = _fake_suite(tasks)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_real_harness(root / "h_inc", name="inc", predictor="x = 1\n")
            h_b2 = _make_real_harness(root / "h_b2", name="b2", predictor="x = 2\n")
            cfg = EvolveConfig(
                suite="synthetic.v11", generations=3, candidates=2, beam_width=2,
                relay_stages=3, evolver_tokens=6_000_000, evolver_minutes=60.0, concurrency=2,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")

            seen_tokens: list[int] = []

            def fake_session(*args, **kwargs):
                seen_tokens.append(kwargs["settings"].tokens)
                return {"session": {"status": "finished", "final_text": ""}, "candidates": []}

            resolved_parents = [
                ({"digest": h_inc.digest, "behavior": behavior_digest(h_inc), "label": "inc"}, h_inc),
                ({"digest": h_b2.digest, "behavior": behavior_digest(h_b2), "label": "b2"}, h_b2),
            ]
            # 3 stages x 2M stage_tokens across 2 branches => each branch gets 1_000_000 (sum == 2M <= stage, 6M total!)
            stage_tokens = cfg.evolver_tokens // 3
            with patch.object(evo, "_run_evolver_session", side_effect=fake_session):
                evo._run_beam_branches(
                    "evo:cap", 1, h_inc, {"rounds": []}, Snapshot(0, {}), resolved_parents,
                    total_candidates=2, total_minutes=20.0, total_tokens=stage_tokens,
                    chosen_model="deepseek-v4-pro",
                )
            self.assertEqual(len(seen_tokens), 2)
            self.assertLessEqual(sum(seen_tokens), stage_tokens)
            self.assertEqual(seen_tokens, [1_000_000, 1_000_000])

            # Small total_tokens (e.g. 500_000 across 2 branches) also never exceeds total_tokens
            seen_tokens.clear()
            with patch.object(evo, "_run_evolver_session", side_effect=fake_session):
                evo._run_beam_branches(
                    "evo:cap", 1, h_inc, {"rounds": []}, Snapshot(0, {}), resolved_parents,
                    total_candidates=2, total_minutes=20.0, total_tokens=500_000,
                    chosen_model="deepseek-v4-pro",
                )
            self.assertLessEqual(sum(seen_tokens), 500_000)
            self.assertEqual(seen_tokens, [250_000, 250_000])

    def test_multi_model_adoption_credit_goes_to_winning_candidates_model(self) -> None:
        tasks = [synthetic_task(id="t0")]
        suite = _fake_suite(tasks)
        m1, m2 = "deepseek-v4-pro", "deepseek-reasoner"
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EvolveConfig(
                suite="synthetic.v11", generations=4, evolver_model=m1, evolver_models=(m2,),
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, Path(tmp) / "ledger.sqlite3")

            # Make both models have 1 failure & equal uses so weighted health+reward scoring activates.
            # Round 1: Stage 1 (m1) proposed the winning candidate 'a' (via relay_origin stage=1),
            # Stage 2 (m2) ran last and overwrote round['evolver'].model = m2.
            # Credit MUST go to m1, NOT m2!
            view_relay_credit = {
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "outcome": "adopted",
                        "adopted": "a",
                        "evolver": {"model": m2, "status": "timeout", "candidates": []},
                        "relay_stages": [
                            {
                                "stage": 1,
                                "evolver": {"model": m1, "status": "timeout", "candidates": [{"status": "proposed"}]},
                                "candidates": [{"name": "r1a", "digest": "d_win", "proposer_model": m1}],
                            },
                            {
                                "stage": 2,
                                "evolver": {"model": m2, "status": "timeout", "candidates": [{"status": "proposed"}]},
                                "candidates": [{"name": "r2_lead", "digest": "d_win", "carried_leader": True}],
                            },
                        ],
                        "candidates": [
                            {
                                "name": "a",
                                "digest": "d_win",
                                "status": "adopted",
                                "proposer_model": m1,
                                "relay_origin": {"stage": 1, "name": "r1a", "label": "g1r1a"},
                            }
                        ],
                    },
                    # Extra round where m1 ran last so recency_pen is on m1 (making adoption reward decisive)
                    {
                        "generation": 2,
                        "finished": True,
                        "outcome": "kept",
                        "adopted": None,
                        "evolver": {"model": m1, "status": "finished", "candidates": [{"status": "proposed"}]},
                        "relay_stages": [
                            {
                                "stage": 1,
                                "evolver": {"model": m2, "status": "finished", "candidates": [{"status": "proposed"}]},
                            },
                            {
                                "stage": 2,
                                "evolver": {"model": m1, "status": "finished", "candidates": [{"status": "proposed"}]},
                            },
                        ],
                        "candidates": [],
                    },
                ]
            }
            # Even with recency penalty (-0.10) on m1 (last_model=m1), m1's adoption reward (+0.25/2 = +0.125)
            # beats m2 (+0.0) by +0.025! If m2 had wrongly received credit, m2 would win by +0.225!
            self.assertEqual(evo._evolver_model_for(3, view=view_relay_credit), m1)

            # Also verify legacy ledger fallback without proposer_model (using relay_origin.stage)
            view_legacy = {
                "rounds": [
                    {
                        **view_relay_credit["rounds"][0],
                        "relay_stages": [
                            {
                                "stage": 1,
                                "evolver": {"model": m1, "status": "timeout", "candidates": [{"status": "proposed"}]},
                                "candidates": [{"name": "r1a", "digest": "d_win"}],
                            },
                            {
                                "stage": 2,
                                "evolver": {"model": m2, "status": "timeout", "candidates": [{"status": "proposed"}]},
                                "candidates": [{"name": "r2_lead", "digest": "d_win", "carried_leader": True}],
                            },
                        ],
                        "candidates": [
                            {
                                "name": "a",
                                "digest": "d_win",
                                "status": "adopted",
                                "relay_origin": {"stage": 1, "name": "r1a", "label": "g1r1a"},
                            }
                        ],
                    },
                    view_relay_credit["rounds"][1],
                ]
            }
            self.assertEqual(evo._evolver_model_for(3, view=view_legacy), m1)

    def test_discovery_scans_beam_evolvers_and_fold_preserves_auth_failed(self) -> None:
        # Branch 1 hit HTTP 401; Branch 2 overwrote stage["evolver"] with 0 search calls!
        branch1 = {
            "beam_branch": 1,
            "method_research": {
                "search_responses": {"attempted": 2, "http_200": 0, "auth_failed": 2},
                "discovery": {"search_auth_failed": True, "records": []},
            },
        }
        branch2 = {
            "beam_branch": 2,
            "method_research": {
                "search_responses": {"attempted": 0, "http_200": 0, "auth_failed": 0},
            },
        }
        view_relay_beam = {
            "rounds": [{
                "generation": 1,
                "finished": True,
                "evolver": branch2,
                "relay_stages": [{
                    "stage": 1,
                    "beam_evolvers": [branch1, branch2],
                    "evolver": branch2,
                }],
            }]
        }
        broken, reason = prior_search_broken(view_relay_beam)
        self.assertTrue(broken)
        self.assertIn("鉴权失败", reason)

        # Non-relay top-level beam_evolvers also detected
        view_top_beam = {
            "rounds": [{
                "generation": 1,
                "finished": True,
                "beam_evolvers": [branch1, branch2],
                "evolver": branch2,
            }]
        }
        self.assertTrue(prior_search_broken(view_top_beam)[0])

        # fold.round_research aggregates auth_failed across all sessions
        merged = round_research(view_relay_beam["rounds"][0])
        self.assertIsNotNone(merged)
        self.assertEqual(
            merged["search_responses"],
            {"attempted": 2, "http_200": 0, "auth_failed": 2},
        )


# ---------------------------------------------------------------------------
# #23 Fast-track qualification & stall-reset cooldown
# ---------------------------------------------------------------------------


class TestV11FastTrackAndCooldown(unittest.TestCase):
    @staticmethod
    def _agent_round(
        gen: int,
        inc: str,
        *,
        kept: int,
        total: int = 16,
        tpl_score: float = 0.45,
        ep_over: float = -0.001,
        reused: bool = False,
        adopted: str | None = None,
    ) -> dict:
        eps = [
            {
                "episode": f"ep:g{gen}-{i}",
                "harness": inc,
                "role": "incumbent",
                "task": f"t{i % 8}",
                "status": "finished",
                "score": tpl_score + ep_over,
                "predictions": f"/tmp/g{gen}-{i}.npz",
                "score_status": "ok",
                "scored_start": i < kept,
                "fast_track": False,
                "reused": reused,
            }
            for i in range(total)
        ]
        return {
            "generation": gen,
            "finished": True,
            "incumbent": inc,
            "incumbent_after": inc,
            "adopted": adopted,
            "plan": {"fast_track": False},
            "episodes": eps,
            "template_attribution": {
                "arms": {
                    "incumbent": {
                        "harness": inc,
                        "tasks": {
                            f"t{i}": {
                                "template": {"status": "ok", "score": tpl_score},
                                "episode_mean": tpl_score + ep_over,
                                "episode_over_template": ep_over,
                            }
                            for i in range(8)
                        },
                    }
                }
            },
        }

    @staticmethod
    def _ft_round(gen: int, inc: str, *, adopted: str | None = None) -> dict:
        return {
            "generation": gen,
            "finished": True,
            "incumbent": inc,
            "incumbent_after": inc,
            "adopted": adopted,
            "plan": {"fast_track": True},
            "episodes": [
                {
                    "episode": f"fast:g{gen}-{i}",
                    "harness": inc,
                    "role": "incumbent",
                    "task": f"t{i}",
                    "status": "finished",
                    "score": 0.45,
                    "predictions": f"/tmp/f{gen}-{i}.npz",
                    "score_status": "ok",
                    "scored_start": True,
                    "fast_track": True,
                }
                for i in range(8)
            ],
        }

    def test_keep_rate_and_saturation_skip_relay_and_incomplete_rounds(self) -> None:
        r2 = self._agent_round(2, "g2a", kept=12, total=16, tpl_score=0.48, ep_over=-0.001)
        # Round 3 was a relay-only round with candidate episodes in relay_stages, empty final episodes, no tattr
        r3_relay_empty = {
            "generation": 3,
            "finished": True,
            "incumbent": "g2a",
            "incumbent_after": "g2a",
            "adopted": None,
            "outcome": "relay_no_viable_candidate",
            "plan": {"fast_track": False},
            "episodes": [],
            "relay_stages": [{
                "stage": 1,
                "episodes": [
                    {
                        "episode": f"ep:r3-{i}",
                        "harness": "r1_rejected",
                        "role": "candidate",
                        "task": f"t{i}",
                        "status": "finished",
                        "score": 0.40,
                        "predictions": f"/tmp/r3-{i}.npz",
                        "score_status": "ok",
                        "scored_start": False,
                        "fast_track": False,
                    }
                    for i in range(4)
                ],
            }],
        }
        view = {"incumbent": "g2a", "rounds": [r2, r3_relay_empty]}
        self.assertAlmostEqual(_recent_template_keep_rate(view), 0.75, places=4)
        sat, mean_tpl, mean_over = _recent_template_attribution_saturated(view)
        self.assertTrue(sat)
        self.assertAlmostEqual(mean_tpl, 0.48, places=4)
        self.assertAlmostEqual(mean_over, -0.001, places=4)
        eligible, note = _auto_fast_track_status(view)
        self.assertTrue(eligible)
        self.assertIn("内循环已饱和", note)

    def test_stall_reset_cooldown_only_clears_on_fresh_incumbent_agent_episodes(self) -> None:
        r2 = self._agent_round(2, "g2a", kept=16, total=16)
        r3 = self._ft_round(3, "g2a")
        r4 = self._ft_round(4, "g2a")
        r5 = self._ft_round(5, "g2a")
        # 3 unadopted FT rounds hit cooldown
        v_stalled = {"incumbent": "g2a", "rounds": [r2, r3, r4, r5]}
        self.assertEqual(_trailing_unadopted_fast_track_rounds(v_stalled), FAST_TRACK_STALL_RESET)
        self.assertFalse(_auto_fast_track_status(v_stalled)[0])

        # Empty round (no_candidates) MUST NOT clear cooldown!
        r6_empty = {
            "generation": 6, "finished": True, "incumbent": "g2a", "incumbent_after": "g2a",
            "adopted": None, "outcome": "no_candidates", "plan": {"fast_track": False}, "episodes": [],
        }
        v_after_empty = {"incumbent": "g2a", "rounds": [r2, r3, r4, r5, r6_empty]}
        self.assertEqual(_trailing_unadopted_fast_track_rounds(v_after_empty), FAST_TRACK_STALL_RESET)
        self.assertFalse(_auto_fast_track_status(v_after_empty)[0])

        # Round with ONLY reused incumbent episodes MUST NOT clear cooldown!
        r6_reused = self._agent_round(6, "g2a", kept=16, total=16, reused=True)
        v_after_reused = {"incumbent": "g2a", "rounds": [r2, r3, r4, r5, r6_reused]}
        self.assertEqual(_trailing_unadopted_fast_track_rounds(v_after_reused), FAST_TRACK_STALL_RESET)
        self.assertFalse(_auto_fast_track_status(v_after_reused)[0])

        # Round with FRESH incumbent agent episodes DOES clear cooldown!
        r6_fresh = self._agent_round(6, "g2a", kept=16, total=16, reused=False)
        v_after_fresh = {"incumbent": "g2a", "rounds": [r2, r3, r4, r5, r6_fresh]}
        self.assertEqual(_trailing_unadopted_fast_track_rounds(v_after_fresh), 0)
        self.assertTrue(_auto_fast_track_status(v_after_fresh)[0])


# ---------------------------------------------------------------------------
# #24 Deterministic fast-track exception guard
# ---------------------------------------------------------------------------


class TestV11DeterministicGuard(unittest.TestCase):
    def test_all_scored_on_fixed_start_requires_identical_predictions_digest_and_score(self) -> None:
        tasks = [synthetic_task(id="t1")]

        def _entry(role: str, cand: str | None, rep: int, *, prog: str, pdir: str, score: float) -> dict:
            return {
                "role": role,
                "candidate": cand,
                "task": "t1",
                "replicate": rep,
                "status": "finished",
                "predictions": f"/tmp/{role}_{rep}.npz",
                "predictions_digest": pdir,
                "score": score,
                "score_status": "ok",
                "scored_start": True,
                "program_digest": prog,
            }

        # Genuinely deterministic multi-replicate (V4 G7a): identical program_digest, predictions_digest, score -> True
        det_entries = [
            _entry("incumbent", None, 0, prog="p_inc", pdir="pd_inc", score=0.2000),
            _entry("incumbent", None, 1, prog="p_inc", pdir="pd_inc", score=0.2000),
            _entry("candidate", "a", 0, prog="p_cand", pdir="pd_cand", score=0.2040),
            _entry("candidate", "a", 1, prog="p_cand", pdir="pd_cand", score=0.2040),
        ]
        self.assertTrue(_all_scored_on_fixed_start(det_entries, "a", tasks))

        # Drifting predictions_digest (same program_digest, same score!) -> False
        drift_pred = [
            *det_entries[:3],
            _entry("candidate", "a", 1, prog="p_cand", pdir="pd_cand_DIFF", score=0.2040),
        ]
        self.assertFalse(_all_scored_on_fixed_start(drift_pred, "a", tasks))

        # Drifting score across replicates (same program_digest, same predictions_digest) -> False
        drift_score = [
            *det_entries[:3],
            _entry("candidate", "a", 1, prog="p_cand", pdir="pd_cand", score=0.2045),
        ]
        self.assertFalse(_all_scored_on_fixed_start(drift_score, "a", tasks))

        # Missing predictions_digest on multi-replicate -> False
        missing_pd = [
            *det_entries[:3],
            {**det_entries[3], "predictions_digest": None},
        ]
        self.assertFalse(_all_scored_on_fixed_start(missing_pd, "a", tasks))


# ---------------------------------------------------------------------------
# #25 Cross-branch & carried_leader prediction-fingerprint deduplication
# ---------------------------------------------------------------------------


class TestV11CrossBranchDedup(unittest.TestCase):
    def test_non_template_shell_digest_distinguishes_strategy_from_template_edits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_base = _make_real_harness(root / "base", name="base", predictor="x = 1\n")
            h_tpl = _make_real_harness(root / "tpl", name="tpl", predictor="x = 2\n")
            h_strat = _make_real_harness(
                root / "strat", name="strat", predictor="x = 1\n",
                instructions="# Rules\nUse new feature selection strategy.\n",
            )
            self.assertEqual(non_template_shell_digest(h_base), non_template_shell_digest(h_tpl))
            self.assertNotEqual(non_template_shell_digest(h_base), non_template_shell_digest(h_strat))

    def test_evolver_inspect_exposes_template_sig_shell_digest_template_digest_and_origin_label(self) -> None:
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            home.mkdir()
            with patch.dict(os.environ, {"ECOGYM_HOME": str(home)}):
                h_inc = store(_make_real_harness(root / "inc", name="inc", predictor="x = 1\n"))
                ev_root = root / "ev"
                (ev_root / "work" / "candidates" / "a" / "template").mkdir(parents=True)
                (ev_root / "work" / "proposals").mkdir(parents=True)
                _make_real_harness(ev_root / "work" / "candidates" / "a", name="a", predictor="x = 2\n")
                (ev_root / "work" / "proposals" / "a.md").write_text(
                    "# 候选 a\n\n" + "详细改动说明与依据" * 20 + "\n", encoding="utf-8",
                )
                tools = EvolverTools(
                    root=ev_root,
                    incumbent=h_inc,
                    names=("a",),
                    tag="test",
                    smoke=bench,
                    others=[],
                    runtime=SimpleNamespace(python_roots=()),
                    limits=Limits(),
                    forbidden=[],
                    deadline=time.monotonic() + 600.0,
                    usage=lambda: (0, 0),
                    event=lambda k, b: None,
                    generation=3,
                    stage_prefix="r1",
                )
                fake_rep = {
                    bench.task.id: {
                        "status": "ok", "score": 0.25, "coverage": 1.0,
                        "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "",
                        "cells": [{"cell": "y@1", "skill": 0.25}],
                        "forecast_digest": "fd_cand_001",
                    }
                }
                fake_inc_rep = {
                    bench.task.id: {
                        "status": "ok", "score": 0.20, "coverage": 1.0,
                        "seconds": 0.2, "forecast_digest": "fd_inc_000",
                    }
                }
                with (
                    patch.object(tools, "_judge_template", return_value=fake_rep),
                    patch.object(tools, "incumbent_smoke", return_value=fake_inc_rep),
                ):
                    result, staging = tools.inspect("a")
                self.assertTrue(result["ok"])
                self.assertEqual(result["template_sig"], ["fd_cand_001"])
                self.assertEqual(result["origin_label"], "g3r1a")
                self.assertEqual(result["template_digest"], template_digest(staging / "template"))
                self.assertEqual(
                    result["non_template_shell_digest"],
                    non_template_shell_digest(Harness.load(staging)),
                )

    def test_cross_branch_and_carried_leader_dedup_preserves_strategy_only_candidates(self) -> None:
        tasks = [synthetic_task(id=f"t{i}") for i in range(4)]
        suite = _fake_suite(tasks)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_real_harness(root / "inc", name="inc", predictor="def f(): return 0\n")
            # Branch 1 candidate: code variant A, same shell as incumbent, predictions SIG_SAME
            h_c1 = _make_real_harness(root / "c1", name="c1", predictor="def f(): return 1 + 0\n")
            # Branch 2 candidate: code variant B (different behavior_digest!), same shell, SAME predictions SIG_SAME
            h_c2 = _make_real_harness(root / "c2", name="c2", predictor="def f(): return 2 - 1\n")
            # Strategy-only candidate: modifies instructions.md (different shell!), SAME predictions SIG_SAME
            h_strat = _make_real_harness(
                root / "strat", name="strat", predictor="def f(): return 3 - 2\n",
                instructions="# Rules\nCustom strategy instructions.\n",
            )
            self.assertNotEqual(behavior_digest(h_c1), behavior_digest(h_c2))
            self.assertEqual(non_template_shell_digest(h_c1), non_template_shell_digest(h_c2))
            self.assertNotEqual(non_template_shell_digest(h_c1), non_template_shell_digest(h_strat))

            cfg = EvolveConfig(
                suite="synthetic.v11", generations=3, candidates=3, beam_width=2,
                relay_stages=2, concurrency=2,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            with Ledger(root / "ledger.sqlite3") as ledger:
                ledger.append("evo:dedup", "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "digest": suite.digest},
                    "seed": {"digest": h_inc.digest, "name": "inc", "behavior": behavior_digest(h_inc)},
                })
                ledger.append("evo:dedup", "round_started", {"generation": 3, "incumbent": h_inc.digest})

            def _cand_dict(
                name: str,
                h: Harness,
                *,
                tpl_sig: list[str],
                extra_path: str | None = None,
                extra_patch: str = "+rule",
            ) -> dict:
                changes = [{"path": "template/predictor.py", "status": "modified", "patch": "+x"}]
                if extra_path:
                    changes.append({"path": extra_path, "status": "modified", "patch": extra_patch})
                return {
                    "name": name,
                    "status": "proposed",
                    "ok": True,
                    "digest": h.digest,
                    "harness": h,
                    "summary": f"cand {name}",
                    "proposal": f"# 候选 {name}\n\n" + "p" * 80,
                    "agent": asdict(h.agent),
                    "changes": changes,
                    "problems": [],
                    "warnings": [],
                    "template_sig": tpl_sig,
                    "non_template_shell_digest": non_template_shell_digest(h),
                    "template_digest": template_digest(h.root / "template"),
                }

            sig_same = ["fd_t0_abc", "fd_t1_def"]
            # 1) Cross-branch dedup in _collect_beam_candidates:
            #    Branch 1 proposes h_c1 (accepted)
            #    Branch 2 proposes h_c2 (same shell + template_sig -> DUPLICATE) and h_strat (diff shell -> KEPT)
            b_results = [
                (0, {"digest": h_inc.digest, "label": "inc"}, h_inc, {
                    "session": {"status": "finished", "final_text": ""},
                    "candidates": [_cand_dict("a", h_c1, tpl_sig=sig_same)],
                }),
                (1, {"digest": h_inc.digest, "label": "b2"}, h_inc, {
                    "session": {"status": "finished", "final_text": ""},
                    "candidates": [
                        _cand_dict("a", h_c2, tpl_sig=sig_same),
                        _cand_dict("b", h_strat, tpl_sig=sig_same, extra_path="instructions.md"),
                    ],
                }),
            ]
            seen = {behavior_digest(h_inc)}
            stage_seen: set[str] = set()
            stage_seen_fps: set[tuple] = set()
            found, rejected = evo._collect_beam_candidates(
                "evo:dedup", 3, h_inc, b_results, seen,
                budget=3, chosen_model="deepseek-v4-pro",
                relay_stage=1, stage_seen=stage_seen,
                seen_fps=set(), stage_seen_fps=stage_seen_fps,
            )
            self.assertEqual([item["digest"] for item in found], [h_c1.digest, h_strat.digest])
            self.assertEqual(len(rejected), 1)
            self.assertEqual(rejected[0]["status"], "duplicate")

            # 2) Relay Stage 2 dedup against Stage 1's carried_leader (V10 greenhouse G3 r2c vs r2_lead):
            #    Stage 1 had h_c1 (advancing leader = starting). Stage 2 proposes h_c2 (same shell + sig -> dup)
            #    and h_new (distinct sig -> accepted), and carries r2_lead (h_c1).
            h_new = _make_real_harness(root / "c_new", name="c_new", predictor="def f(): return 99\n")
            completed_stages = [{
                "stage": 1,
                "candidates": [
                    {
                        "name": "r1a", "label": "g3r1a", "digest": h_c1.digest,
                        "behavior": behavior_digest(h_c1),
                        "template_only": True,
                        "template_sig": sig_same,
                        "non_template_shell_digest": non_template_shell_digest(h_c1),
                    }
                ],
                "ranking": [{"name": "r1a", "digest": h_c1.digest, "beats_incumbent": True, "mean_delta": 0.01}],
                "leader": {"advanced": True, "digest": h_c1.digest, "label": "g3r1a"},
            }]
            fake_stage2_outcome = {
                "session": {"status": "finished", "final_text": ""},
                "candidates": [
                    _cand_dict("a", h_c2, tpl_sig=sig_same),  # clone of r1a/r2_lead!
                    _cand_dict("b", h_new, tpl_sig=["fd_t0_new", "fd_t1_new"]),
                ],
            }
            with patch.object(evo, "_run_evolver_session", return_value=fake_stage2_outcome):
                _, _, stage2_found = evo._plan_relay_stage(
                    "evo:dedup", 3, 2, 2, h_inc, h_c1, "g3r1a",
                    State(3, h_inc.digest, {behavior_digest(h_inc)}),
                    Snapshot(0, {t.id: None for t in tasks}),
                    "m1",
                    completed_stages,
                    {"g3r1a": h_c1},
                    {behavior_digest(h_c1)},
                    stage_cands=3,
                    stage_minutes=20.0,
                    stage_tokens=2_000_000,
                    stage_elites=[],
                )
            # h_c2 was rejected as duplicate against Stage 1's h_c1; stage2_found has h_new + carried r2_lead (h_c1)!
            self.assertEqual([item["digest"] for item in stage2_found], [h_new.digest, h_c1.digest])
            self.assertTrue(stage2_found[-1].get("carried_leader"))
            self.assertNotIn(h_c2.digest, [item["digest"] for item in stage2_found])

            # 3) Pure-template fast-track mode deduplicates pure template_only candidates sharing template_sig
            #    even across different parent shells, while STILL preserving strategy-only candidates!
            h_other_shell = _make_real_harness(
                root / "other_shell", name="other_shell", predictor="def f(): return 4 - 3\n",
                instructions="# Rules\nDifferent parent branch shell.\n",
            )
            seen_ft = {behavior_digest(h_inc)}
            seen_fps_ft: set[tuple] = set()
            c_ft1 = _cand_dict("a", h_c1, tpl_sig=sig_same)
            c_ft2 = _cand_dict("b", h_other_shell, tpl_sig=sig_same)  # pure template_only diff, different shell
            # Substantive strategy edit (>15 lines in instructions.md, NOT template_only / NOT trivial_doc_edit)
            substantive_patch = "\n".join(f"+strategy rule {idx}" for idx in range(20))
            c_strat2 = _cand_dict(
                "c", h_strat, tpl_sig=sig_same, extra_path="instructions.md", extra_patch=substantive_patch,
            )
            b1, t1 = evo._candidate_record(
                3, h_inc, c_ft1, seen_ft, seen_fps=seen_fps_ft, fast_track_mode=True,
            )
            b2, t2 = evo._candidate_record(
                3, h_inc, c_ft2, seen_ft, seen_fps=seen_fps_ft, fast_track_mode=True,
            )
            b3, t3 = evo._candidate_record(
                3, h_inc, c_strat2, seen_ft, seen_fps=seen_fps_ft, fast_track_mode=True,
            )
            self.assertEqual((b1["status"], t1), ("proposed", True))
            self.assertEqual((b2["status"], t2), ("duplicate", False))
            self.assertEqual((b3["status"], t3), ("proposed", False))


# ---------------------------------------------------------------------------
# #22 & #27 Evolver relay evidence merge & island delta floor
# ---------------------------------------------------------------------------


class TestV11EvolverRelayMergeAndIslandFloor(unittest.TestCase):
    def test_relay_compared_map_merges_all_stages_including_carried_leader_regressions(self) -> None:
        view = {
            "run_id": "evo:rm",
            "rounds": [{
                "generation": 2,
                "finished": True,
                "incumbent": "h_inc",
                "candidates": [],  # neither relay candidate promoted to final
                "relay_stages": [
                    {
                        "stage": 1,
                        "candidates": [
                            {"name": "r1a", "label": "g2r1a", "digest": "d_collapse"},
                            {"name": "r1b", "label": "g2r1b", "digest": "d_mixed_pos"},
                        ],
                        "ranking": [
                            {
                                "name": "r1a", "digest": "d_collapse", "mean_delta": 0.015,
                                "task_deltas": [{"task": "t0", "delta": 0.020}, {"task": "t1", "delta": 0.010}],
                            },
                            {
                                "name": "r1b", "digest": "d_mixed_pos", "mean_delta": 0.020,
                                "task_deltas": [{"task": "t0", "delta": 0.025}, {"task": "t1", "delta": 0.015}],
                            },
                        ],
                    },
                    {
                        "stage": 2,
                        "candidates": [
                            {"name": "r2_lead", "label": "g2r1a", "digest": "d_collapse", "carried_leader": True},
                            {"name": "r2_b", "label": "g2r1b", "digest": "d_mixed_pos", "carried_leader": True},
                        ],
                        "ranking": [
                            {
                                # Regresses badly on complementary batch -> true net mean is -0.0125!
                                "name": "r2_lead", "digest": "d_collapse", "mean_delta": -0.040,
                                "task_deltas": [{"task": "t2", "delta": -0.050}, {"task": "t3", "delta": -0.030}],
                            },
                            {
                                # Slight regression on Stage 2 (-0.004) -> true net mean is +0.008 across all 4 tasks!
                                "name": "r2_b", "digest": "d_mixed_pos", "mean_delta": -0.004,
                                "task_deltas": [{"task": "t2", "delta": -0.006}, {"task": "t3", "delta": -0.002}],
                            },
                        ],
                    },
                ],
            }],
        }
        mapped = _relay_compared_map([view], current="evo:rm")
        # d_collapse MUST NOT appear as a positive stepping stone after Stage 2 regression!
        self.assertNotIn("g2r1a", mapped)
        # d_mixed_pos stays with ALL 4 tasks merged (including negative Stage 2 tasks) and true mean +0.008!
        self.assertIn("g2r1b", mapped)
        rec = mapped["g2r1b"]
        self.assertAlmostEqual(rec["decision"]["delta"], 0.008, places=6)
        self.assertEqual({t["task"] for t in rec["decision"]["tasks"]}, {"t0", "t1", "t2", "t3"})
        self.assertFalse(rec.get("carried_leader", False))

    def test_island_delta_floor_blocks_missing_none_delta_in_fast_track_only(self) -> None:
        archived = {
            "g1_none": SimpleNamespace(digest="d_none"),
            "g1_low": SimpleNamespace(digest="d_low"),
            "g1_ok": SimpleNamespace(digest="d_ok"),
        }
        islands = {
            "island_1": {
                "leader": {"label": "g1_none", "digest": "d_none", "delta": None, "children": 0},
                "members": [
                    {"label": "g1_low", "digest": "d_low", "delta": -0.025, "children": 0},
                    {"label": "g1_ok", "digest": "d_ok", "delta": -0.005, "children": 0},
                ],
            }
        }
        # Under fast-track floor (-0.012): missing/None delta and -0.025 are BOTH rejected; only -0.005 qualifies!
        ft_pick = _select_eligible_island_member(
            islands, "island_1", archived=archived, incumbent_digest="d_inc", clade_stats={}, min_delta=-0.012,
        )
        self.assertIsNotNone(ft_pick)
        self.assertEqual(ft_pick["label"], "g1_ok")

        # When ONLY missing/None delta exists under fast-track floor -> returns None (never bypasses floor!)
        islands_only_none = {
            "island_1": {
                "leader": {"label": "g1_none", "digest": "d_none", "delta": None, "children": 0},
                "members": [],
            }
        }
        self.assertIsNone(
            _select_eligible_island_member(
                islands_only_none, "island_1", archived=archived, incumbent_digest="d_inc",
                clade_stats={}, min_delta=-0.012,
            )
        )

        # In exploration mode (min_delta=None): missing/None delta IS allowed!
        explore_pick = _select_eligible_island_member(
            islands_only_none, "island_1", archived=archived, incumbent_digest="d_inc",
            clade_stats={}, min_delta=None,
        )
        self.assertIsNotNone(explore_pick)
        self.assertEqual(explore_pick["label"], "g1_none")


if __name__ == "__main__":
    unittest.main()
