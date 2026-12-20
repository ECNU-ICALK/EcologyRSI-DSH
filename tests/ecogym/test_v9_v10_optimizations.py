"""Regression tests for V9 real-run findings and V10 optimizations.

Covers:
1. Cross-run global episode concurrency limiter (``ECOGYM_MAX_CONCURRENT_EPISODES``).
2. Smart ``auto_fast_track``: 3-gen unadopted fast-track stall reset + strong-template saturation trigger.
3. Top-K Beam per-horizon delta tracking, post-adoption re-anchoring, and bidirectional crossover briefs.
4. Fast-track anti-suicidal island auto-seeding guard + Branch 2+ own-template structural directive check.
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from ecogym.episodes.agent import Cancelled
from ecogym.evolution.beam import render_beam_brief, select_top_k_frontier
from ecogym.evolution.loop import (
    AUTO_FAST_TRACK_KEEP,
    FAST_TRACK_STALL_RESET,
    Evolution,
    EvolveConfig,
    _auto_fast_track_status,
    _global_episode_limit,
    _global_episode_slot,
    _recent_template_attribution_saturated,
    _trailing_unadopted_fast_track_rounds,
)


def _make_agent_round(
    generation: int,
    incumbent: str,
    *,
    kept: int,
    total: int = 16,
    incumbent_after: str | None = None,
    adopted: str | None = None,
    tpl_score: float | None = None,
    ep_over_tpl: float | None = None,
    n_tasks: int = 8,
) -> dict:
    eps = [
        {
            "episode": f"ep:g{generation}-{i}",
            "harness": incumbent_after or incumbent,
            "role": "incumbent",
            "task": f"task.{i % n_tasks}",
            "status": "finished",
            "score": (tpl_score or 0.2) + (ep_over_tpl or 0.0),
            "predictions": f"/tmp/g{generation}-{i}.npz",
            "score_status": "ok",
            "scored_start": i < kept,
            "fast_track": False,
        }
        for i in range(total)
    ]
    out: dict = {
        "generation": generation,
        "finished": True,
        "incumbent": incumbent,
        "incumbent_after": incumbent_after or incumbent,
        "adopted": adopted,
        "plan": {"fast_track": False},
        "episodes": eps,
    }
    if tpl_score is not None:
        out["template_attribution"] = {
            "arms": {
                "incumbent": {
                    "harness": incumbent_after or incumbent,
                    "tasks": {
                        f"task.{i}": {
                            "template": {"status": "ok", "score": tpl_score},
                            "episode_mean": tpl_score + (ep_over_tpl or 0.0),
                            "episode_over_template": ep_over_tpl if ep_over_tpl is not None else 0.0,
                            "episode_count": 2,
                            "scored_start_count": 2 if i * 2 < kept else 0,
                        }
                        for i in range(n_tasks)
                    },
                }
            }
        }
    return out


def _make_fast_track_round(
    generation: int, incumbent: str, *, adopted: str | None = None, new_inc: str | None = None
) -> dict:
    return {
        "generation": generation,
        "finished": True,
        "incumbent": incumbent,
        "incumbent_after": new_inc or incumbent,
        "adopted": adopted,
        "plan": {"fast_track": True},
        "episodes": [
            {
                "episode": f"fast:g{generation}-{i}",
                "harness": new_inc or incumbent,
                "role": "incumbent",
                "task": f"task.{i}",
                "status": "finished",
                "score": 0.20,
                "predictions": f"/tmp/fast-g{generation}-{i}.npz",
                "score_status": "ok",
                "scored_start": True,
                "fast_track": True,
            }
            for i in range(8)
        ],
    }


class TestV10GlobalEpisodeSlot(unittest.TestCase):
    def test_global_episode_limit_parsing(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ECOGYM_MAX_CONCURRENT_EPISODES", None)
            self.assertEqual(_global_episode_limit(), 0)
        with patch.dict(os.environ, {"ECOGYM_MAX_CONCURRENT_EPISODES": "0"}):
            self.assertEqual(_global_episode_limit(), 0)
        with patch.dict(os.environ, {"ECOGYM_MAX_CONCURRENT_EPISODES": "bad"}):
            self.assertEqual(_global_episode_limit(), 0)
        with patch.dict(os.environ, {"ECOGYM_MAX_CONCURRENT_EPISODES": "16"}):
            self.assertEqual(_global_episode_limit(), 16)

    def test_global_episode_slot_bounds_cross_run_concurrency(self) -> None:
        lock = threading.Lock()
        active = 0
        peak = 0
        completed = 0
        cancel = threading.Event()

        def worker() -> None:
            nonlocal active, peak, completed
            with _global_episode_slot(cancel):
                with lock:
                    active += 1
                    peak = max(peak, active)
                time.sleep(0.05)
                with lock:
                    active -= 1
                    completed += 1

        with patch.dict(os.environ, {"ECOGYM_MAX_CONCURRENT_EPISODES": "2"}):
            threads = [threading.Thread(target=worker) for _ in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
        self.assertEqual(completed, 6)
        self.assertEqual(peak, 2)

    def test_global_episode_slot_wakes_immediately_on_cancel(self) -> None:
        cancel_holder = threading.Event()
        cancel_waiter = threading.Event()
        waiter_err: list[BaseException] = []
        entered = threading.Event()

        def holder() -> None:
            with _global_episode_slot(cancel_holder):
                entered.set()
                time.sleep(0.4)

        def waiter() -> None:
            entered.wait(timeout=2.0)
            try:
                with _global_episode_slot(cancel_waiter):
                    pass
            except BaseException as exc:
                waiter_err.append(exc)

        with patch.dict(os.environ, {"ECOGYM_MAX_CONCURRENT_EPISODES": "1"}):
            t1 = threading.Thread(target=holder)
            t2 = threading.Thread(target=waiter)
            t1.start()
            t2.start()
            entered.wait(timeout=2.0)
            time.sleep(0.05)
            cancel_waiter.set()
            t2.join(timeout=2.0)
            t1.join(timeout=2.0)
        self.assertEqual(len(waiter_err), 1)
        self.assertIsInstance(waiter_err[0], Cancelled)


class TestV10SmartAutoFastTrack(unittest.TestCase):
    def test_strong_template_saturation_matches_v9_microcosm_trajectory(self) -> None:
        # Microcosm Gen 6: 12/16 (75%) kept, agents gained +0.0037 with cross-task variance (UCB > 0.005) -> agent mode
        g6_round = _make_agent_round(6, "g5a", kept=12, total=16, tpl_score=0.4153, ep_over_tpl=0.0037)
        g6_tasks = g6_round["template_attribution"]["arms"]["incumbent"]["tasks"]
        for i, (_, tentry) in enumerate(sorted(g6_tasks.items())):
            tentry["episode_over_template"] = 0.0037 + (0.008 if i % 2 == 0 else -0.008)
        v_g6 = {
            "incumbent": "g5a",
            "rounds": [g6_round],
        }
        sat6, _, _ = _recent_template_attribution_saturated(v_g6)
        self.assertFalse(sat6)
        self.assertFalse(_auto_fast_track_status(v_g6)[0])

        # Microcosm Gen 7: tpl=0.4938 > ep=0.4923 (-0.0015), 7/16 (43.8%) kept -> V21 VOI saturation triggers
        # fast-track without waiting for keep >= 60% because agents consistently lose to the template.
        v_g7 = {
            "incumbent": "g7a",
            "rounds": [
                _make_agent_round(
                    7, "g6a", incumbent_after="g7a", adopted="a", kept=7, total=16,
                    tpl_score=0.4938, ep_over_tpl=-0.0015,
                )
            ],
        }
        ok7, note7 = _auto_fast_track_status(v_g7)
        self.assertTrue(ok7)
        self.assertIn("内循环已饱和", note7)

        # Microcosm Gen 8: 11/16 (68.8% >= 65%) kept AND tpl=0.4938 >= 0.25 AND ep_over=-0.0009 <= +0.001 -> fast-track!
        v_g8 = {
            "incumbent": "g7a",
            "rounds": [_make_agent_round(8, "g7a", kept=11, total=16, tpl_score=0.4938, ep_over_tpl=-0.0009)],
        }
        ok8, note8 = _auto_fast_track_status(v_g8)
        self.assertTrue(ok8)
        self.assertIn("内循环已饱和", note8)
        self.assertIn("69%", note8)

        # Score-scale-independent VOI: when agents genuinely beat a weak template (UCB >= min_delta),
        # stay in agent mode; when agents keep 75% and lose -0.005 even on a low-skill domain (tpl=0.08),
        # VOI triggers fast-track without an arbitrary 0.25 absolute score cutoff.
        v_weak_gain = {
            "incumbent": "weak",
            "rounds": [_make_agent_round(2, "weak", kept=12, total=16, tpl_score=0.08, ep_over_tpl=+0.015)],
        }
        self.assertFalse(_auto_fast_track_status(v_weak_gain)[0])
        v_weak_sat = {
            "incumbent": "weak",
            "rounds": [_make_agent_round(2, "weak", kept=12, total=16, tpl_score=0.08, ep_over_tpl=-0.005)],
        }
        self.assertTrue(_auto_fast_track_status(v_weak_sat)[0])

    def test_fast_track_stall_reset_after_three_unadopted_rounds(self) -> None:
        # Mirrors V9 Greenhouse Gen 2 (16/16 kept) -> Gen 3 adopted -> Gen 4,5 unadopted -> Gen 6 adopted
        # -> Gen 7,8,9 unadopted (stall=3 -> pause auto_fast_track for Gen 10!)
        r2 = _make_agent_round(2, "seed", incumbent_after="g2a", adopted="a", kept=16, total=16)
        r3 = _make_fast_track_round(3, "g2a", adopted="c", new_inc="g3c")
        r4 = _make_fast_track_round(4, "g3c", adopted=None)
        r5 = _make_fast_track_round(5, "g3c", adopted=None)
        r6 = _make_fast_track_round(6, "g3c", adopted="d", new_inc="g6d")
        r7 = _make_fast_track_round(7, "g6d", adopted=None)
        r8 = _make_fast_track_round(8, "g6d", adopted=None)
        r9 = _make_fast_track_round(9, "g6d", adopted=None)

        # After Gen 4-5 (2 unadopted): still eligible for Gen 6!
        v_before_g6 = {"incumbent": "g3c", "rounds": [r2, r3, r4, r5]}
        self.assertEqual(_trailing_unadopted_fast_track_rounds(v_before_g6), 2)
        self.assertTrue(_auto_fast_track_status(v_before_g6)[0])

        # After Gen 6 adoption: stall count resets to 0!
        v_after_g6 = {"incumbent": "g6d", "rounds": [r2, r3, r4, r5, r6]}
        self.assertEqual(_trailing_unadopted_fast_track_rounds(v_after_g6), 0)
        self.assertTrue(_auto_fast_track_status(v_after_g6)[0])

        # After Gen 7-9 (3 unadopted == FAST_TRACK_STALL_RESET): auto_fast_track pauses!
        v_after_g9 = {"incumbent": "g6d", "rounds": [r2, r3, r4, r5, r6, r7, r8, r9]}
        self.assertEqual(_trailing_unadopted_fast_track_rounds(v_after_g9), FAST_TRACK_STALL_RESET)
        self.assertFalse(_auto_fast_track_status(v_after_g9)[0])

        # Verify Evolution._fast_track respects stall reset for auto_fast_track, while explicit override holds
        with tempfile.TemporaryDirectory() as td:
            evo_auto = Evolution.__new__(Evolution)
            evo_auto.config = EvolveConfig(suite="s", generations=12, auto_fast_track=True, template_fast_track=False)
            self.assertFalse(evo_auto._fast_track_regime(10, v_after_g9))
            self.assertFalse(evo_auto._fast_track(10, [{"template_only": True}], v_after_g9))
            self.assertEqual(evo_auto._fast_track_note(10, v_after_g9), "")

            evo_explicit = Evolution.__new__(Evolution)
            evo_explicit.config = EvolveConfig(
                suite="s", generations=12, auto_fast_track=True, template_fast_track=True
            )
            self.assertTrue(evo_explicit._fast_track_regime(10, v_after_g9))
            self.assertTrue(evo_explicit._fast_track(10, [{"template_only": True}], v_after_g9))
            self.assertGreaterEqual(AUTO_FAST_TRACK_KEEP, 0.85)
            _ = td


class TestV10BeamHorizonComplementarity(unittest.TestCase):
    def test_select_top_k_frontier_reanchors_horizons_and_renders_bidirectional_crossover(self) -> None:
        # Mirrors V9 Greenhouse Gen 6 adoption: g6d beats g3c (+0.0038; h1=+0.0090, h6=-0.0028, h24=+0.0053),
        # while g6a has h1=+0.0060, h6=+0.0021, h24=+0.0033.
        prev = [{
            "digest": "g3c_dig", "behavior": "g3c_beh", "label": "g3c", "score": 0.1985,
            "delta": 0.0, "generation": 3, "role": "incumbent", "passed": True,
        }]
        g6_cands = [
            {
                "name": "d",
                "digest": "g6d_dig",
                "behavior": "g6d_beh",
                "status": "adopted",
                "decision": {
                    "adopted": True,
                    "delta": 0.003815,
                    "horizons": {"1": 0.008981, "6": -0.002832, "24": 0.005296},
                    "tasks": [{"candidate": 0.202315, "delta": 0.003815}],
                },
            },
            {
                "name": "a",
                "digest": "g6a_dig",
                "behavior": "g6a_beh",
                "status": "compared",
                "decision": {
                    "adopted": False,
                    "delta": 0.003802,
                    "horizons": {"1": 0.005985, "6": 0.002083, "24": 0.003339},
                    "tasks": [{"candidate": 0.202302, "delta": 0.003802}],
                },
            },
        ]
        f6 = select_top_k_frontier(
            prev,
            incumbent_digest="g6d_dig",
            incumbent_behavior="g6d_beh",
            incumbent_label="g6d",
            incumbent_score=0.202315,
            generation=6,
            round_candidates=g6_cands,
            beam_width=2,
            seed_digest="seed_dig",
        )
        self.assertEqual(len(f6), 2)
        g6a_item = f6[1]
        self.assertEqual(g6a_item["label"], "g6a")
        # Exact re-anchored horizon deltas against newly adopted g6d!
        self.assertAlmostEqual(g6a_item["horizon_deltas"]["1"], -0.002996, places=5)
        self.assertAlmostEqual(g6a_item["horizon_deltas"]["6"], 0.004915, places=5)
        self.assertAlmostEqual(g6a_item["horizon_deltas"]["24"], -0.001957, places=5)

        # Gen 7: Branch 2 produces g7c directly compared against g6d with h1=-0.0030, h6=+0.0049, h24=+0.0017
        g7_cands = [
            {
                "name": "c",
                "digest": "g7c_dig",
                "behavior": "g7c_beh",
                "beam_parent": "g6a_dig",
                "status": "compared",
                "decision": {
                    "adopted": False,
                    "delta": 0.001201,
                    "horizons": {"1": -0.002996, "6": 0.004915, "24": 0.001684},
                    "tasks": [{"candidate": 0.203516, "delta": 0.001201}],
                },
            }
        ]
        f7 = select_top_k_frontier(
            f6,
            incumbent_digest="g6d_dig",
            incumbent_behavior="g6d_beh",
            incumbent_label="g6d",
            incumbent_score=0.202315,
            generation=7,
            round_candidates=g7_cands,
            beam_width=2,
            seed_digest="seed_dig",
        )
        self.assertEqual(f7[1]["label"], "g7c")
        self.assertAlmostEqual(f7[1]["horizon_deltas"]["1"], -0.002996, places=5)
        self.assertAlmostEqual(f7[1]["horizon_deltas"]["6"], 0.004915, places=5)
        self.assertAlmostEqual(f7[1]["horizon_deltas"]["24"], 0.001684, places=5)

        # Branch 2 brief MUST alert g7c to port g6d's h=1 from incumbent/template/
        b2_brief = render_beam_brief(
            generation=8,
            branch_index=1,
            total_branches=2,
            parent=f7[1],
            frontier=f7,
            branch_quota=2,
            beam_width=2,
            fast_track_active=True,
            incumbent_digest="g6d_dig",
        )
        self.assertIn("跨分支分时距互补杂交", b2_brief)
        self.assertIn("`h=6`（+0.0049）", b2_brief)
        self.assertIn("`h=1`（-0.0030）", b2_brief)
        self.assertIn("incumbent/template/", b2_brief)
        self.assertIn("分时距 h1:-0.0030 / h6:+0.0049 / h24:+0.0017", b2_brief)

        # Branch 1 brief MUST alert g6d to port g7c's h=6/h=24 from archive/g7c/template/
        b1_brief = render_beam_brief(
            generation=8,
            branch_index=0,
            total_branches=2,
            parent=f7[0],
            frontier=f7,
            branch_quota=2,
            beam_width=2,
            fast_track_active=True,
            incumbent_digest="g6d_dig",
        )
        self.assertIn("跨分支分时距互补杂交", b1_brief)
        self.assertIn("`g7c`", b1_brief)
        self.assertIn("archive/g7c/template/", b1_brief)
        self.assertIn("`h=6`（+0.0049）", b1_brief)

        # Uniform non-complementary elite should NOT emit a spurious crossover alert
        uniform_frontier = [
            f7[0],
            {**f7[1], "horizon_deltas": {"1": 0.0005, "6": 0.0006, "24": 0.0004}},
        ]
        b2_uniform = render_beam_brief(
            generation=8,
            branch_index=1,
            total_branches=2,
            parent=uniform_frontier[1],
            frontier=uniform_frontier,
            branch_quota=2,
            beam_width=2,
            fast_track_active=True,
            incumbent_digest="g6d_dig",
        )
        self.assertNotIn("跨分支分时距互补杂交", b2_uniform)


class TestV10FastTrackIslandFilterAndBranchTemplateDirectives(unittest.TestCase):
    def test_fast_track_skips_lagging_island_relic_and_branch2_sees_own_ot2_directive(self) -> None:
        from types import SimpleNamespace

        import numpy as np

        from ecogym.episodes.judge import Limits
        from ecogym.episodes.workspace import SCORED_STAGE
        from ecogym.evaluation.suite import SuiteGates
        from ecogym.evolution.evolver import EvolverSettings, run_evolver
        from ecogym.harness import store
        from ecogym.kernel.ledger import Ledger
        from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task
        from tests.ecogym.test_local_optima_optimizations import (
            _eval_from_errors,
            _fake_session,
            _make_harness,
            _mock_gateway,
            _save_pred,
            _stage_of,
        )

        task = synthetic_task(id="ft_task")
        bench = synthetic_bench(task, frame=synthetic_frame(seed=11))
        suite = SimpleNamespace(gates=SuiteGates(min_delta=0.005))
        stage = _stage_of(bench, SCORED_STAGE)
        rng = np.random.default_rng(23)
        base_err = rng.normal(0.0, 1.0, size=stage.observed.shape)
        ortho_err = rng.normal(0.0, 1.0, size=stage.observed.shape)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            ledger_path = home / "ledger.sqlite"
            home.mkdir(parents=True, exist_ok=True)
            with patch.dict("os.environ", {"ECOGYM_HOME": str(home)}):
                h_seed = store(
                    _make_harness(
                        root / "src_seed",
                        name="seed",
                        predictor="# SEED_BASELINE\nclass Predictor:\n    pass\n",
                    )
                )
                h_inc = store(
                    _make_harness(
                        root / "src_inc",
                        name="g6d",
                        predictor=(
                            "from sklearn.linear_model import Ridge\n"
                            "# INCUMBENT_FAST_O1\n"
                            "class Predictor:\n"
                            "    def forecast(self, history, horizons):\n"
                            "        tail = history.iloc[-24:]\n"
                            "        return tail.iloc[-1:]\n"
                        ),
                    )
                )
                # Lagging orthogonal island relic (like V9 Greenhouse g2r1a: -0.026 below incumbent!)
                h_lag = store(
                    _make_harness(
                        root / "src_lag",
                        name="g2r1a",
                        predictor=(
                            "from sklearn.ensemble import ExtraTreesRegressor\n"
                            "# LAGGING_ISLAND_RELIC\n"
                            "class Predictor:\n"
                            "    pass\n"
                        ),
                    )
                )
                # Slow O(T^2 log T) Branch 2 elite parent (triggers template_structure_warnings)
                h_b2_slow = store(
                    _make_harness(
                        root / "src_b2",
                        name="g7c",
                        predictor=(
                            "from sklearn.linear_model import Ridge\n"
                            "# BRANCH2_SLOW_OT2\n"
                            "class Predictor:\n"
                            "    def forecast(self, history, horizons):\n"
                            "        feats = history.sort_index()\n"
                            "        return feats.iloc[-1:]\n"
                        ),
                    )
                )
                p_inc = root / "p_inc.npz"
                p_lag = root / "p_lag.npz"
                d_inc = _save_pred(p_inc, bench, _eval_from_errors(stage, base_err))
                d_lag = _save_pred(p_lag, bench, _eval_from_errors(stage, ortho_err))

                view = {
                    "id": "evo:test_ft_island",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_inc.digest,
                    "config": {"use_prior_runs": False, "generations": 10},
                    "rounds": [
                        {
                            "generation": 1,
                            "incumbent": h_seed.digest,
                            "finished": True,
                            "outcome": "adopted",
                            "notes": [],
                            "episodes": [
                                {
                                    "harness": h_inc.digest,
                                    "task": task.id,
                                    "status": "finished",
                                    "fast_track": True,
                                    "predictions": str(p_inc),
                                    "predictions_digest": d_inc,
                                }
                            ],
                            "candidates": [
                                {
                                    "name": "a",
                                    "digest": h_inc.digest,
                                    "parent": h_seed.digest,
                                    "status": "adopted",
                                    "decision": {
                                        "adopted": True,
                                        "delta": 0.20,
                                        "interval": [0.18, 0.22],
                                        "reason": "adopted",
                                        "tasks": [{"task": task.id, "candidate": 0.20, "delta": 0.20}],
                                    },
                                }
                            ],
                        },
                        {
                            "generation": 2,
                            "incumbent": h_inc.digest,
                            "finished": True,
                            "outcome": "kept",
                            "notes": [],
                            "episodes": [
                                {
                                    "harness": h_inc.digest,
                                    "task": task.id,
                                    "status": "finished",
                                    "fast_track": True,
                                    "predictions": str(p_inc),
                                    "predictions_digest": d_inc,
                                },
                                {
                                    "harness": h_lag.digest,
                                    "task": task.id,
                                    "status": "finished",
                                    "fast_track": True,
                                    "predictions": str(p_lag),
                                    "predictions_digest": d_lag,
                                },
                            ],
                            "candidates": [
                                {
                                    "name": "b",
                                    "digest": h_lag.digest,
                                    "parent": h_inc.digest,
                                    "status": "compared",
                                    "decision": {
                                        "adopted": False,
                                        "delta": -0.026,
                                        "interval": [-0.035, -0.015],
                                        "reason": "below_practical_delta",
                                        "tasks": [{"task": task.id, "candidate": 0.174, "delta": -0.026}],
                                    },
                                }
                            ],
                        },
                    ],
                }

                # 1) Fast-track mode MUST NOT pre-seed Slot b with lagging -0.026 island relic or 0.0 seed!
                captured_ft: dict[str, str] = {}

                def fake_agent_ft(**kwargs):
                    w = kwargs["root"] / "work"
                    pred_p = w / "candidates" / "b" / "template" / "predictor.py"
                    captured_ft["b_pred"] = pred_p.read_text(encoding="utf-8")
                    captured_ft["b_prop"] = (w / "proposals" / "b.md").read_text(encoding="utf-8")
                    captured_ft["evolve_md"] = (w / "EVOLVE.md").read_text(encoding="utf-8")
                    return _fake_session()

                with (
                    Ledger(ledger_path),
                    patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                    patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace(python_roots=())),
                    patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent_ft),
                ):
                    run_evolver(
                        run_id="evo:test_ft_island",
                        generation=3,
                        incumbent=h_inc,
                        suite=suite,
                        tasks=[task],
                        benches={task.id: bench},
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(candidates=2, minutes=10.0),
                        repeats=1,
                        episode_minutes=10.0,
                        episode_tokens=1_000_000,
                        model=None,
                        limits=Limits(),
                        method_research="internal",
                        fast_track_note="上一代 100% 的回合按起始模板评分：快速通道直评。",
                    )
                self.assertIn("INCUMBENT_FAST_O1", captured_ft["b_pred"])
                self.assertNotIn("LAGGING_ISLAND_RELIC", captured_ft["b_pred"])
                self.assertNotIn("SEED_BASELINE", captured_ft["b_pred"])
                self.assertNotIn("Δ -0.0260", captured_ft["evolve_md"])

                # 2) Agent mode (no fast_track_note) STILL preserves lagging Island 1 exploration!
                captured_ag: dict[str, str] = {}

                def fake_agent_ag(**kwargs):
                    w = kwargs["root"] / "work"
                    pred_p = w / "candidates" / "b" / "template" / "predictor.py"
                    captured_ag["b_pred"] = pred_p.read_text(encoding="utf-8")
                    return _fake_session()

                with (
                    Ledger(ledger_path),
                    patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                    patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace(python_roots=())),
                    patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent_ag),
                ):
                    run_evolver(
                        run_id="evo:test_ft_island",
                        generation=3,
                        incumbent=h_inc,
                        suite=suite,
                        tasks=[task],
                        benches={task.id: bench},
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(candidates=2, minutes=10.0),
                        repeats=1,
                        episode_minutes=10.0,
                        episode_tokens=1_000_000,
                        model=None,
                        limits=Limits(),
                        method_research="internal",
                        fast_track_note="",
                    )
                self.assertIn("LAGGING_ISLAND_RELIC", captured_ag["b_pred"])

                # 3) Beam Branch 2 starting from archived parent g7c exposes g7c in EVOLVE.md and
                # transplants g7c's template while keeping incumbent's non-template shell in fast-track mode.
                captured_b2: dict[str, str] = {}

                def fake_agent_b2(**kwargs):
                    w = kwargs["root"] / "work"
                    captured_b2["evolve_md"] = (w / "EVOLVE.md").read_text(encoding="utf-8")
                    captured_b2["a_pred"] = (w / "candidates" / "a" / "template" / "predictor.py").read_text(
                        encoding="utf-8"
                    )
                    return _fake_session()

                with (
                    Ledger(ledger_path),
                    patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                    patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace(python_roots=())),
                    patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent_b2),
                    patch("ecogym.evolution.evolver.EvolverTools.collect", return_value=[]),
                ):
                    run_evolver(
                        run_id="evo:test_ft_island",
                        generation=3,
                        incumbent=h_inc,
                        starting=h_b2_slow,
                        starting_label="g7c",
                        extra_archived={"g7c": h_b2_slow},
                        suite=suite,
                        tasks=[task],
                        benches={task.id: bench},
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(candidates=2, minutes=10.0),
                        repeats=1,
                        episode_minutes=10.0,
                        episode_tokens=1_000_000,
                        model=None,
                        limits=Limits(),
                        method_research="internal",
                        fast_track_note="上一代 100% 的回合按起始模板评分：快速通道直评。",
                    )
                self.assertIn("g7c", captured_b2["evolve_md"])
                self.assertIn("BRANCH2_SLOW_OT2", captured_b2["a_pred"])


if __name__ == "__main__":
    unittest.main()
