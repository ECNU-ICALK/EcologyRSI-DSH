"""Comprehensive V24 regression tests for ``loop.py`` and ``beam.py``.

Covers:
1. Task 1 [P1]: Provider-starved timeout retry ceiling (``_is_provider_starved``,
   ``_should_retry_degenerate_episode``, ``Evolution._episode``, ``_recover_episodes``,
   ``_episode_health_fields``) including exact Run #2 Gen 5 ``ep:6db8602fa083`` replay.
2. Task 2 [P1]: Two-layer protection against under-replicated timeout-only incumbent tasks
   (Layer 1 targeted pre-compare replacement + Layer 2 defense-in-depth sensitivity gate),
   including exact Run #2 Gen 5 (``g5a`` vs ``g4a`` REJECTED with ``under_replicated_timeout_incumbent``)
   and Run #2 Gen 4 (``g4a`` genuine 8/8 win still ADOPTS) counterfactual replays, plus
   4-task ``stratified_bootstrap`` verification.
3. Task 3 [P1]: ``select_top_k_frontier`` algebraic consistency for demoted incumbents
   (same-round ``score``, ``delta == -winning_decision.delta``, ``win_rate``, ``min_task_delta``,
   inverted ``horizon_deltas``), including Run #2 Gen 5 and close-adoption cases.
4. Task 4 [P1]: ``_has_deterministic_gate_rejections`` excluding host post-session ``collect()``
   invalidations and mid-flight killed ``check_candidate`` calls (Run #1 ``g1r2`` & ``boot1``
   replays verifying ``timeout_retry (high->low)`` fires, while true deadlocks stay blocked).
5. Task 5 [P2]:
   (a) ``_recent_template_attribution_voi`` honoring pooled incumbent ``episode_count`` on
       ``incumbent_refresh_repeats=1`` 4-task rounds without breaking sample-size soundness.
   (b) ``fixed_replay`` in ``_template_attribution`` persisting ``.npz`` ``predictions`` +
       ``predictions_digest`` cleanly so ``ensemble.version_diversity`` stays on
       ``eval_basis="template_direct"`` instead of falling back to multi-agent ``ep_stats``.
"""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import Mock, patch

import numpy as np

from ecogym.episodes.judge import JUDGE_PROTOCOL, file_digest, load_predictions, save_predictions
from ecogym.episodes.tools import snapshot as snapshot_program
from ecogym.episodes.workspace import SCORED_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.beam import ELITE_LAG_TOLERANCE, select_top_k_frontier
from ecogym.evolution.ensemble import version_diversity
from ecogym.evolution.evolver import EvolverSettings
from ecogym.evolution.loop import (
    MAX_INCUMBENT_TIMEOUT_REPLACEMENTS_PER_ROUND,
    Evolution,
    EvolveConfig,
    Snapshot,
    _episode_health_fields,
    _has_deterministic_gate_rejections,
    _is_provider_starved,
    _recent_template_attribution_voi,
    _should_retry_degenerate_episode,
)
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _eval_with_score(stage, target_skill: float, label: str = "g") -> Evaluation:
    """Construct a valid deterministic ``Evaluation`` on ``stage`` whose ``score()`` equals ``target_skill``."""

    alpha = 1.0 - float(target_skill)
    predicted = stage.observed + alpha * (stage.baseline - stage.observed)
    unscored = np.zeros(len(stage.cells), dtype=int)
    return Evaluation(Genome(f"{label}_{target_skill:.6f}"), stage, predicted, unscored)


def _fake_harness(name: str, digest_val: str) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        digest=digest_val,
        agent=SimpleNamespace(model="test-model", reasoning_effort="high"),
    )


class TestTask1ProviderStarvedRetryCeiling(unittest.TestCase):
    """Task 1 [P1]: Raise degenerate timeout retry ceiling to min(2, retries) when provider-starved."""

    def test_is_provider_starved_detects_top_level_nested_and_excess_wait(self) -> None:
        self.assertTrue(_is_provider_starved({"provider_starved": True}))
        self.assertTrue(_is_provider_starved({"stats": {"provider_starved": True}}))
        # V30 unified outcome.py: legacy fallback without slow_call_count uses 600s (or 300s with >=4 slow calls)
        self.assertTrue(_is_provider_starved({"excess_slow_wait_seconds": 600.0}))
        self.assertTrue(_is_provider_starved({"stats": {"excess_slow_wait_seconds": 612.5}}))
        self.assertTrue(_is_provider_starved({"excess_slow_wait_seconds": 300.0, "slow_call_count": 4}))
        self.assertFalse(_is_provider_starved({"excess_slow_wait_seconds": 299.9}))
        self.assertFalse(_is_provider_starved({"provider_starved": False, "stats": {"provider_starved": False}}))
        self.assertFalse(_is_provider_starved({"excess_slow_wait_seconds": True}))
        self.assertFalse(_is_provider_starved(None))

    def test_should_retry_degenerate_episode_for_provider_starved_zero_progress(self) -> None:
        # Exact Run #2 Gen 5 ep:6db8602fa083 profile: timeout, 0 local evals, 0 subs, positive template score
        starved_ep = {
            "status": "timeout",
            "exit_code": 1,
            "seconds": 1928.9,
            "local_evaluations": 0,
            "submissions": 0,
            "kept_start": False,
            "stats": {"provider_starved": True, "excess_slow_wait_seconds": 1328.9},
        }
        scored = {"start": True, "auto_ratchet": False, "auto_workspace_ratchet": False}
        self.assertTrue(
            _should_retry_degenerate_episode(starved_ep, scored, budget_seconds=1800.0, score=0.1101)
        )
        # Even when exit_code is None on a provider-starved zero-progress timeout
        starved_no_rc = {**starved_ep, "exit_code": None}
        self.assertTrue(
            _should_retry_degenerate_episode(starved_no_rc, scored, budget_seconds=1800.0, score=0.1101)
        )
        # Never retry cleanly finished work or non-starved timeouts with accepted submissions (like ep:3806a8552db6)
        self.assertFalse(
            _should_retry_degenerate_episode(
                {**starved_ep, "status": "finished", "exit_code": 0, "local_evaluations": 1},
                scored,
                budget_seconds=1800.0,
                score=0.25,
            )
        )
        self.assertFalse(
            _should_retry_degenerate_episode(
                {
                    **starved_ep,
                    "local_evaluations": 1,
                    "submissions": 1,
                    "accepted_submissions": 1,
                    "stats": {"provider_starved": False},
                },
                {"start": False, "auto_ratchet": False, "auto_workspace_ratchet": False},
                budget_seconds=1800.0,
                score=0.2648,
            )
        )

    def test_episode_health_fields_persists_provider_starved_telemetry_cleanly(self) -> None:
        plain = _episode_health_fields({"exit_code": 0, "local_evaluations": 2, "submissions": 1})
        self.assertNotIn("provider_starved", plain)
        self.assertNotIn("excess_slow_wait_seconds", plain)

        starved = _episode_health_fields(
            {
                "exit_code": 1,
                "local_evaluations": 0,
                "submissions": 0,
                "stats": {"provider_starved": True, "excess_slow_wait_seconds": 642.44},
            },
            budget_seconds=1800.0,
        )
        self.assertTrue(starved["provider_starved"])
        self.assertEqual(starved["excess_slow_wait_seconds"], 642.4)

    def _make_evo_for_episode(self, tmp: str, *, retries: int) -> tuple[Evolution, SimpleNamespace, Snapshot]:
        bench = synthetic_bench()
        task = bench.task
        suite = SimpleNamespace(
            id="s", title="s", train=[task.id], holdout=[], digest="sd",
            gates=SuiteGates(), tasks=lambda _: [task],
        )
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            evo = Evolution(EvolveConfig(suite="s", retries=retries, minutes=30.0), Path(tmp) / "ledger.sqlite3")
        evo.benches[task.id] = bench
        snap = Snapshot(0, {task.id: None})
        return evo, task, snap

    def _ep_result(
        self,
        ep_id: str,
        *,
        status: str = "timeout",
        score: float = 0.1101,
        local_evals: int = 0,
        subs: int = 0,
        provider_starved: bool = False,
        excess_wait: float | None = None,
        nested_stats: bool = False,
    ) -> dict:
        res: dict = {
            "episode": ep_id,
            "status": status,
            "exit_code": 0 if status == "finished" else 1,
            "score": score,
            "predictions": "p.npz",
            "tokens": 333_557,
            "metered_tokens": 50_000,
            "seconds": 1928.9 if status == "timeout" else 1200.0,
            "local_evaluations": local_evals,
            "submissions": subs,
            "kept_start": False,
            "scored": {
                "start": subs == 0,
                "status": "ok",
                "stage": SCORED_STAGE,
                "judge_protocol": JUDGE_PROTOCOL,
                "predictions_digest": f"pd:{ep_id}",
                "digest": "prog",
                "auto_ratchet": False,
                "auto_workspace_ratchet": False,
            },
        }
        if nested_stats:
            stats: dict = {}
            if provider_starved:
                stats["provider_starved"] = True
            if excess_wait is not None:
                stats["excess_slow_wait_seconds"] = excess_wait
            res["stats"] = stats
        else:
            if provider_starved:
                res["provider_starved"] = True
            if excess_wait is not None:
                res["excess_slow_wait_seconds"] = excess_wait
        return res

    def test_episode_provider_starved_uses_second_retry_while_non_starved_stays_at_one(self) -> None:
        # 1) Exact Run #2 Gen 5 sequence (retries=2): att0 degenerate, att1 provider-starved (nested stats),
        #    att2 succeeds cleanly -> 3 attempts total!
        with tempfile.TemporaryDirectory() as tmp:
            evo, task, snap = self._make_evo_for_episode(tmp, retries=2)
            harness = _fake_harness("g4a", "dig_g4a")
            seq = [
                self._ep_result("ep:att0", status="timeout", score=0.1101, provider_starved=False),
                self._ep_result(
                    "ep:6db8602fa083",
                    status="timeout",
                    score=0.1101,
                    provider_starved=True,
                    excess_wait=1328.9,
                    nested_stats=True,
                ),
                self._ep_result("ep:att2_ok", status="finished", score=0.3826, local_evals=2, subs=1),
            ]
            seen_attempts: list[int] = []

            def fake_run_episode(cfg, ledger_path, **kwargs):
                seen_attempts.append(cfg.context["attempt"])
                return seq[len(seen_attempts) - 1]

            with (
                patch("ecogym.evolution.loop.run_episode", side_effect=fake_run_episode),
                patch.object(evo, "_gate", return_value=None),
                patch.object(evo, "_episode_start_local_score", return_value=0.0886),
            ):
                entry = evo._episode("evo:r2", 5, harness, "incumbent", None, task, 1, snap, "plan5", 0)
            self.assertEqual(seen_attempts, [0, 1, 2])
            self.assertEqual(entry["episode"], "ep:att2_ok")
            self.assertEqual(entry["status"], "finished")
            self.assertEqual(entry["degenerate_reruns"], 2)
            self.assertAlmostEqual(entry["score"], 0.3826, places=4)

        # 2) Non-starved degenerate timeout stays capped at 1 rerun even with retries=2
        with tempfile.TemporaryDirectory() as tmp:
            evo, task, snap = self._make_evo_for_episode(tmp, retries=2)
            harness = _fake_harness("g4a", "dig_g4a")
            seq_plain = [
                self._ep_result("ep:p0", status="timeout", score=0.1101),
                self._ep_result("ep:p1", status="timeout", score=0.1101),
                self._ep_result("ep:p2_unused", status="finished", score=0.40, local_evals=2, subs=1),
            ]
            calls_plain: list[int] = []

            def fake_plain(cfg, ledger_path, **kwargs):
                calls_plain.append(cfg.context["attempt"])
                return seq_plain[len(calls_plain) - 1]

            with (
                patch("ecogym.evolution.loop.run_episode", side_effect=fake_plain),
                patch.object(evo, "_gate", return_value=None),
                patch.object(evo, "_episode_start_local_score", return_value=0.0886),
            ):
                entry = evo._episode("evo:plain", 5, harness, "incumbent", None, task, 1, snap, "plan5", 0)
            self.assertEqual(calls_plain, [0, 1])
            self.assertEqual(entry["episode"], "ep:p1")
            self.assertEqual(entry["degenerate_reruns"], 1)

        # 3) Provider-starved via legacy excess_slow_wait_seconds >= 600.0 defensively bounded at min(2, retries)
        with tempfile.TemporaryDirectory() as tmp:
            evo, task, snap = self._make_evo_for_episode(tmp, retries=5)
            harness = _fake_harness("g4a", "dig_g4a")
            calls_cap: list[int] = []

            def fake_always_starved(cfg, ledger_path, **kwargs):
                calls_cap.append(cfg.context["attempt"])
                return self._ep_result(
                    f"ep:s{len(calls_cap)}", status="timeout", score=0.1101, excess_wait=650.0
                )

            with (
                patch("ecogym.evolution.loop.run_episode", side_effect=fake_always_starved),
                patch.object(evo, "_gate", return_value=None),
                patch.object(evo, "_episode_start_local_score", return_value=0.0886),
            ):
                entry = evo._episode("evo:cap", 5, harness, "incumbent", None, task, 1, snap, "plan5", 0)
            self.assertEqual(calls_cap, [0, 1, 2])
            self.assertEqual(entry["degenerate_reruns"], 2)
            self.assertTrue(entry.get("provider_starved"))

        # 4) retries=1 keeps cap at 1 even when provider-starved
        with tempfile.TemporaryDirectory() as tmp:
            evo, task, snap = self._make_evo_for_episode(tmp, retries=1)
            harness = _fake_harness("g4a", "dig_g4a")
            calls_r1: list[int] = []

            def fake_r1(cfg, ledger_path, **kwargs):
                calls_r1.append(cfg.context["attempt"])
                return self._ep_result(
                    f"ep:r1_{len(calls_r1)}", status="timeout", score=0.1101, provider_starved=True
                )

            with (
                patch("ecogym.evolution.loop.run_episode", side_effect=fake_r1),
                patch.object(evo, "_gate", return_value=None),
                patch.object(evo, "_episode_start_local_score", return_value=0.0886),
            ):
                evo._episode("evo:r1", 5, harness, "incumbent", None, task, 1, snap, "plan5", 0)
            self.assertEqual(calls_r1, [0, 1])

    def test_recover_episodes_allows_second_retry_for_provider_starved_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, task, snap = self._make_evo_for_episode(tmp, retries=2)
            bench = evo.benches[task.id]
            ev = _eval_with_score(bench.stage(SCORED_STAGE), 0.1101)
            traj_dir = Path(tmp) / "traj"
            traj_dir.mkdir()
            pred_path = save_predictions(traj_dir / "predictions.npz", bench, ev)
            pd = file_digest(pred_path)
            ctx_base = {
                "evolution": "evo:rec",
                "generation": 5,
                "role": "incumbent",
                "candidate": None,
                "replicate": 1,
                "round_plan": "plan5",
            }
            with Ledger(evo.ledger_path) as ledger:
                for att, ep_id, starved in ((0, "ep:rec0", False), (1, "ep:rec1", True)):
                    ledger.append(
                        ep_id,
                        "episode_started",
                        {
                            "task_id": task.id,
                            "harness": {"digest": "dig_g4a"},
                            "minutes": 30.0,
                            "context": {**ctx_base, "attempt": att},
                        },
                    )
                    ledger.append(
                        ep_id,
                        "episode_scored",
                        {
                            "stage": SCORED_STAGE,
                            "judge_protocol": JUDGE_PROTOCOL,
                            "status": "ok",
                            "score": 0.1101,
                            "predictions": "predictions.npz",
                            "predictions_digest": pd,
                            "start": True,
                            "auto_ratchet": False,
                            "auto_workspace_ratchet": False,
                        },
                    )
                    ledger.append(
                        ep_id,
                        "episode_finished",
                        {
                            "status": "timeout",
                            "exit_code": 1,
                            "seconds": 1928.9,
                            "local_evaluations": 0,
                            "submissions": 0,
                            "kept_start": False,
                            "trajectory": {"dir": str(traj_dir)},
                            **({"stats": {"provider_starved": True, "excess_slow_wait_seconds": 900.0}}
                               if starved else {}),
                        },
                    )
            recovered, attempts = evo._recover_episodes("evo:rec", 5, "plan5", snap)
            # Latest attempt (att=1) was provider-starved with prior_scored=1 < 2 -> NOT recovered so att=2 runs!
            self.assertEqual(recovered, {})
            slot = ("dig_g4a", "incumbent", None, task.id, 1)
            self.assertEqual(attempts[slot], 2)


class TestTask2UnderReplicatedTimeoutIncumbentGate(unittest.TestCase):
    """Task 2 [P1]: Targeted pre-compare replacement + defense-in-depth adoption sensitivity gate."""

    # Exact 8-task Run #2 Gen 5 (g5a vs g4a) and Gen 4 (g4a vs seed_pool) numbers from folded_view.json
    RUN2_TASKS = (
        ("greenhouse.agc2018.cucumber.control_climate@1", "greenhouse"),
        ("greenhouse.agc2018.cucumber.control_climate@1:DeepGreens", "greenhouse"),
        ("greenhouse.agc2019.tomato.control_climate@1", "greenhouse"),
        ("greenhouse.agc2019.tomato.control_climate@1:Digilog", "greenhouse"),
        ("microcosm.b1.control@1", "microcosm"),
        ("microcosm.b1.control@1:B1_OOD_A", "microcosm"),
        ("microcosm.b2.control@1", "microcosm"),
        ("microcosm.b2.control@1:B2_OOD_A", "microcosm"),
    )

    RUN2_GEN5_SCORES: ClassVar[dict[str, tuple[float, float]]] = {
        "greenhouse.agc2018.cucumber.control_climate@1": (0.213281, 0.193576),
        "greenhouse.agc2018.cucumber.control_climate@1:DeepGreens": (0.209228, 0.196234),
        "greenhouse.agc2019.tomato.control_climate@1": (0.173643, 0.190521),
        "greenhouse.agc2019.tomato.control_climate@1:Digilog": (0.135459, 0.100548),
        "microcosm.b1.control@1": (0.367557, 0.264802),  # lone timeout incumbent ep:3806a8552db6!
        "microcosm.b1.control@1:B1_OOD_A": (0.404773, 0.314626),
        "microcosm.b2.control@1": (0.427833, 0.420407),
        "microcosm.b2.control@1:B2_OOD_A": (0.469624, 0.446724),
    }

    RUN2_GEN4_SCORES: ClassVar[dict[str, tuple[float, float]]] = {
        "greenhouse.agc2018.cucumber.control_climate@1": (0.196744, 0.149366),
        "greenhouse.agc2018.cucumber.control_climate@1:DeepGreens": (0.201592, 0.132105),
        "greenhouse.agc2019.tomato.control_climate@1": (0.187059, 0.159561),
        "greenhouse.agc2019.tomato.control_climate@1:Digilog": (0.177809, 0.120489),
        "microcosm.b1.control@1": (0.382587, 0.327160),
        "microcosm.b1.control@1:B1_OOD_A": (0.410143, 0.367682),
        "microcosm.b2.control@1": (0.435015, 0.423737),
        "microcosm.b2.control@1:B2_OOD_A": (0.460759, 0.438670),
    }

    def _build_suite_evo(
        self,
        tmp: str,
        task_specs: tuple[tuple[str, str], ...],
        *,
        test_kind: str = "signed_rank",
        repeats: int = 2,
    ) -> tuple[Evolution, dict, dict, dict]:
        tasks = []
        benches = {}
        stages = {}
        for i, (tid, ds) in enumerate(task_specs):
            t = synthetic_task(id=tid, dataset=ds)
            b = synthetic_bench(task=t, frame=synthetic_frame(days=40, seed=100 + i))
            tasks.append(t)
            benches[tid] = b
            stages[tid] = b.stage(SCORED_STAGE)
        gates = SuiteGates(test=test_kind, confidence=0.95, min_delta=0.005, task_cap=0.03)
        suite = SimpleNamespace(
            id="cd1", title="CD1", train=[t.id for t in tasks], holdout=[], digest="sd_cd1",
            gates=gates, tasks=lambda _: list(tasks),
        )
        lp = Path(tmp) / "ledger.sqlite3"
        config = EvolveConfig(suite="cd1", harness="seed", repeats=repeats, reuse_incumbent=False)
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            evo = Evolution(config, lp)
        evo.benches = benches
        run_id = "evo:run2_cf"
        with Ledger(lp) as ledger:
            ledger.append(
                run_id,
                "evolve_started",
                {
                    "seed": {"digest": "inc_dig", "name": "g4a"},
                    "suite": {"digest": "sd_cd1"},
                    "config": config.to_dict(),
                },
            )
            ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "inc_dig"})
            ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "inc_dig", "outcome": "baseline"})
        harnesses = {
            "inc_dig": _fake_harness("g4a", "inc_dig"),
            "cand_dig": _fake_harness("g5a", "cand_dig"),
        }
        return evo, stages, harnesses, {"run_id": run_id, "tasks": tasks}

    def _build_entries_for_scores(
        self,
        scores_by_task: dict[str, tuple[float, float]],
        *,
        timeout_only_inc_tasks: set[str] = frozenset(),
        single_finished_inc_tasks: set[str] = frozenset(),
        include_degenerate_inc_rep1: bool = True,
    ) -> list[dict]:
        entries: list[dict] = []
        for tid, (cand_sc, inc_sc) in scores_by_task.items():
            # Candidate always has 2 finished replicates
            for rep in range(2):
                entries.append({
                    "episode": f"ep:cand:{tid}:{rep}",
                    "task": tid,
                    "harness": "cand_dig",
                    "role": "candidate",
                    "candidate": "a",
                    "replicate": rep,
                    "status": "finished",
                    "exit_code": 0,
                    "score": cand_sc,
                    "local_evaluations": 2,
                    "submissions": 1,
                    "predictions": f"{tid}_c_{rep}.npz",
                    "predictions_digest": f"pd_c_{tid}_{rep}",
                    "score_status": "ok",
                    "score_stage": SCORED_STAGE,
                    "judge_protocol": JUDGE_PROTOCOL,
                })
            if tid in timeout_only_inc_tasks:
                # Replicate 0: lone surviving timeout incumbent (ep:3806a8552db6: sub=1, loc=1, timeout)
                entries.append({
                    "episode": f"ep:inc_to:{tid}:0",
                    "task": tid,
                    "harness": "inc_dig",
                    "role": "incumbent",
                    "candidate": None,
                    "replicate": 0,
                    "status": "timeout",
                    "exit_code": 1,
                    "score": inc_sc,
                    "local_evaluations": 1,
                    "submissions": 1,
                    "accepted_submissions": 1,
                    "scored_start": False,
                    "predictions": f"{tid}_i_0.npz",
                    "predictions_digest": f"pd_i_{tid}_0",
                    "score_status": "ok",
                    "score_stage": SCORED_STAGE,
                    "judge_protocol": JUDGE_PROTOCOL,
                })
                if include_degenerate_inc_rep1:
                    # Replicate 1: degenerate zero-progress timeout (ep:6db8602fa083) dropped by _filter_degenerate
                    entries.append({
                        "episode": f"ep:inc_deg:{tid}:1",
                        "task": tid,
                        "harness": "inc_dig",
                        "role": "incumbent",
                        "candidate": None,
                        "replicate": 1,
                        "status": "timeout",
                        "exit_code": 1,
                        "score": 0.110078,
                        "local_evaluations": 0,
                        "submissions": 0,
                        "kept_start": False,
                        "auto_ratchet": False,
                        "auto_workspace_ratchet": False,
                        "predictions": f"{tid}_i_1.npz",
                        "predictions_digest": f"pd_i_{tid}_1",
                        "score_status": "ok",
                        "score_stage": SCORED_STAGE,
                        "judge_protocol": JUDGE_PROTOCOL,
                    })
            elif tid in single_finished_inc_tasks:
                entries.append({
                    "episode": f"ep:inc_fin:{tid}:0",
                    "task": tid,
                    "harness": "inc_dig",
                    "role": "incumbent",
                    "candidate": None,
                    "replicate": 0,
                    "status": "finished",
                    "exit_code": 0,
                    "score": inc_sc,
                    "local_evaluations": 2,
                    "submissions": 1,
                    "predictions": f"{tid}_i_0.npz",
                    "predictions_digest": f"pd_i_{tid}_0",
                    "score_status": "ok",
                    "score_stage": SCORED_STAGE,
                    "judge_protocol": JUDGE_PROTOCOL,
                })
            else:
                for rep in range(2):
                    entries.append({
                        "episode": f"ep:inc:{tid}:{rep}",
                        "task": tid,
                        "harness": "inc_dig",
                        "role": "incumbent",
                        "candidate": None,
                        "replicate": rep,
                        "status": "finished",
                        "exit_code": 0,
                        "score": inc_sc,
                        "local_evaluations": 2,
                        "submissions": 1,
                        "predictions": f"{tid}_i_{rep}.npz",
                        "predictions_digest": f"pd_i_{tid}_{rep}",
                        "score_status": "ok",
                        "score_stage": SCORED_STAGE,
                        "judge_protocol": JUDGE_PROTOCOL,
                    })
        return entries

    def _run_mocked_round(
        self,
        evo: Evolution,
        stages: dict,
        harnesses: dict,
        run_id: str,
        entries: list[dict],
        *,
        replacement_fn=None,
        stop=None,
    ) -> dict:
        proposed = [{"name": "a", "digest": "cand_dig", "harness": harnesses["cand_dig"]}]

        def eval_fn(entry: dict) -> Evaluation:
            return _eval_with_score(stages[entry["task"]], float(entry["score"]), label=entry["role"])
        ctx_patches = [
            patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
            patch("ecogym.episodes.expert.guidance", return_value=[]),
            patch.object(evo, "_measurement", return_value="m_cd1"),
            patch.object(evo, "_propose", return_value=proposed),
            patch.object(evo, "_episodes", return_value=entries),
            patch.object(evo, "_evaluation", side_effect=eval_fn),
            patch.object(evo, "_record_template_attribution"),
            patch.object(evo, "_record_round_playbook"),
        ]
        if replacement_fn is not None:
            ctx_patches.append(patch.object(evo, "_episode", side_effect=replacement_fn))
        else:
            # Default: simulate offline/replay or replacement also failing (Layer 2 defense-in-depth test)
            ctx_patches.append(
                patch.object(evo, "_replace_under_replicated_timeout_incumbents", side_effect=lambda *a, **kw: a[6])
            )
        with (
            ctx_patches[0], ctx_patches[1], ctx_patches[2], ctx_patches[3],
            ctx_patches[4], ctx_patches[5], ctx_patches[6], ctx_patches[7], ctx_patches[8],
        ):
            view = evo.view(run_id)
            evo._round(run_id, view, evo.state(view), stop=stop)
        return evo.view(run_id)["rounds"][-1]

    def test_run2_gen5_exact_counterfactual_vetoes_false_positive_g5a(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, stages, harnesses, meta = self._build_suite_evo(tmp, self.RUN2_TASKS)
            entries = self._build_entries_for_scores(
                self.RUN2_GEN5_SCORES,
                timeout_only_inc_tasks={"microcosm.b1.control@1"},
            )
            round_ = self._run_mocked_round(evo, stages, harnesses, meta["run_id"], entries)
            self.assertEqual(round_["outcome"], "kept")
            self.assertIsNone(round_["adopted"])
            dec = round_["candidates"][0]["decision"]
            self.assertFalse(dec["adopted"])
            self.assertEqual(dec["reason"], "under_replicated_timeout_incumbent")
            self.assertEqual(dec["timeout_only_under_rep_incumbent"], ["microcosm.b1.control@1"])
            sens = dec["timeout_incumbent_sensitivity"]
            self.assertFalse(sens["passed"])
            self.assertEqual(sens["reason"], "conservative_interval_crosses_zero")
            self.assertAlmostEqual(sens["conservative_interval"][0], -0.001941, places=5)

    def test_run2_gen4_genuine_win_still_adopts_with_timeout_only_incumbent_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, stages, harnesses, meta = self._build_suite_evo(tmp, self.RUN2_TASKS)
            entries = self._build_entries_for_scores(
                self.RUN2_GEN4_SCORES,
                timeout_only_inc_tasks={"microcosm.b1.control@1"},
            )
            round_ = self._run_mocked_round(evo, stages, harnesses, meta["run_id"], entries)
            self.assertEqual(round_["outcome"], "adopted")
            self.assertEqual(round_["adopted"], "a")
            dec = round_["candidates"][0]["decision"]
            self.assertTrue(dec["adopted"])
            self.assertEqual(dec["reason"], "improved")
            self.assertEqual(dec["timeout_only_under_rep_incumbent"], ["microcosm.b1.control@1"])
            self.assertTrue(dec["timeout_incumbent_sensitivity"]["passed"])

    def test_single_finished_under_replicated_incumbent_not_flagged_as_timeout_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, stages, harnesses, meta = self._build_suite_evo(tmp, self.RUN2_TASKS)
            entries = self._build_entries_for_scores(
                self.RUN2_GEN5_SCORES,
                single_finished_inc_tasks={"microcosm.b1.control@1"},
            )
            round_ = self._run_mocked_round(evo, stages, harnesses, meta["run_id"], entries)
            dec = round_["candidates"][0]["decision"]
            self.assertNotIn("timeout_only_under_rep_incumbent", dec)
            self.assertTrue(dec["adopted"])

    def test_layer1_targeted_replacement_runs_capped_and_respects_stop(self) -> None:
        # 1) Targeted replacement recovers clean finished incumbent on microcosm.b1 (g4a true score 0.3826)
        with tempfile.TemporaryDirectory() as tmp:
            evo, stages, harnesses, meta = self._build_suite_evo(tmp, self.RUN2_TASKS)
            entries = self._build_entries_for_scores(
                self.RUN2_GEN5_SCORES,
                timeout_only_inc_tasks={"microcosm.b1.control@1"},
            )
            replaced_calls: list[tuple[str, int]] = []

            def fake_replace(run_id, gen, harness, role, name, task, rep, snap, plan_id, first_att, **kw):
                replaced_calls.append((task.id, rep))
                return {
                    "episode": f"ep:inc_repl:{task.id}:{rep}",
                    "task": task.id,
                    "harness": harness.digest,
                    "role": "incumbent",
                    "candidate": None,
                    "replicate": rep,
                    "status": "finished",
                    "exit_code": 0,
                    "score": 0.382587,  # g4a true Gen 4 performance on b1
                    "local_evaluations": 2,
                    "submissions": 1,
                    "predictions": f"{task.id}_repl.npz",
                    "predictions_digest": f"pd_repl_{task.id}",
                    "score_status": "ok",
                    "score_stage": SCORED_STAGE,
                    "judge_protocol": JUDGE_PROTOCOL,
                }

            round_ = self._run_mocked_round(
                evo, stages, harnesses, meta["run_id"], entries, replacement_fn=fake_replace
            )
            self.assertEqual(replaced_calls, [("microcosm.b1.control@1", 2)])
            dec = round_["candidates"][0]["decision"]
            self.assertNotIn("timeout_only_under_rep_incumbent", dec)
            # With clean finished replacement (0.2648 + 0.3826)/2 = 0.3237, b1 now has 2 replicates
            b1_verdict = next(t for t in dec["tasks"] if t["task"] == "microcosm.b1.control@1")
            self.assertEqual(b1_verdict["replicates"], [2, 2])

        # 2) Capped at MAX_INCUMBENT_TIMEOUT_REPLACEMENTS_PER_ROUND (2) when 4 tasks are affected
        with tempfile.TemporaryDirectory() as tmp:
            evo, stages, harnesses, meta = self._build_suite_evo(tmp, self.RUN2_TASKS)
            affected_4 = {
                "greenhouse.agc2018.cucumber.control_climate@1",
                "greenhouse.agc2019.tomato.control_climate@1",
                "microcosm.b1.control@1",
                "microcosm.b2.control@1",
            }
            entries = self._build_entries_for_scores(
                self.RUN2_GEN5_SCORES,
                timeout_only_inc_tasks=affected_4,
            )
            replaced_4: list[str] = []

            def fake_replace_4(run_id, gen, harness, role, name, task, rep, snap, plan_id, first_att, **kw):
                replaced_4.append(task.id)
                return {
                    "episode": f"ep:inc_repl:{task.id}:{rep}",
                    "task": task.id,
                    "harness": harness.digest,
                    "role": "incumbent",
                    "candidate": None,
                    "replicate": rep,
                    "status": "timeout",
                    "exit_code": 1,
                    "score": 0.25,
                    "local_evaluations": 1,
                    "submissions": 1,
                    "predictions": f"{task.id}_repl.npz",
                    "predictions_digest": f"pd_repl_{task.id}",
                    "score_status": "ok",
                    "score_stage": SCORED_STAGE,
                    "judge_protocol": JUDGE_PROTOCOL,
                }

            self._run_mocked_round(evo, stages, harnesses, meta["run_id"], entries, replacement_fn=fake_replace_4)
            self.assertEqual(len(replaced_4), MAX_INCUMBENT_TIMEOUT_REPLACEMENTS_PER_ROUND)

        # 3) Respects stop() flag -> launches 0 replacement episodes
        with tempfile.TemporaryDirectory() as tmp:
            evo, stages, harnesses, meta = self._build_suite_evo(tmp, self.RUN2_TASKS)
            entries = self._build_entries_for_scores(
                self.RUN2_GEN5_SCORES,
                timeout_only_inc_tasks={"microcosm.b1.control@1"},
            )
            replaced_stop: list[str] = []

            def fake_replace_stop(run_id, gen, harness, role, name, task, rep, snap, plan_id, first_att, **kw):
                replaced_stop.append(task.id)
                raise AssertionError("should not launch when stop() is True")

            round_ = self._run_mocked_round(
                evo, stages, harnesses, meta["run_id"], entries, replacement_fn=fake_replace_stop, stop=lambda: True
            )
            self.assertEqual(replaced_stop, [])
            # Layer 2 still protects and vetoes false-positive adoption!
            self.assertEqual(round_["outcome"], "kept")
            self.assertEqual(round_["candidates"][0]["decision"]["reason"], "under_replicated_timeout_incumbent")

    def test_four_task_t_gate_vetoes_false_positive_and_adopts_clean_sweep(self) -> None:
        tasks_4 = self.RUN2_TASKS[4:]  # 4 microcosm tasks (under-replicated -> tasks_t basis)
        # False positive: passes raw tasks_t (+0.028, +0.018, +0.016, -0.002 => mean=+0.015, CI lo=+0.0003 > 0)
        # ONLY because task 0 has a timeout-only incumbent; sensitivity gate MUST veto!
        with tempfile.TemporaryDirectory() as tmp:
            evo, stages, harnesses, meta = self._build_suite_evo(tmp, tasks_4, test_kind="t")
            fp_scores = {
                tasks_4[0][0]: (0.378, 0.350),  # +0.028 timeout-only corrupted!
                tasks_4[1][0]: (0.368, 0.350),  # +0.018
                tasks_4[2][0]: (0.436, 0.420),  # +0.016
                tasks_4[3][0]: (0.448, 0.450),  # -0.002 clean loss
            }
            entries = self._build_entries_for_scores(fp_scores, timeout_only_inc_tasks={tasks_4[0][0]})
            round_ = self._run_mocked_round(evo, stages, harnesses, meta["run_id"], entries)
            self.assertEqual(round_["outcome"], "kept")
            self.assertEqual(round_["candidates"][0]["decision"]["reason"], "under_replicated_timeout_incumbent")

        # Genuine 3/3 clean sweep + 1 timeout-only incumbent -> still adopts cleanly
        with tempfile.TemporaryDirectory() as tmp:
            evo, stages, harnesses, meta = self._build_suite_evo(tmp, tasks_4, test_kind="t")
            win_scores = {
                tasks_4[0][0]: (0.380, 0.350),  # +0.030 timeout-only
                tasks_4[1][0]: (0.385, 0.350),  # +0.035
                tasks_4[2][0]: (0.455, 0.420),  # +0.035
                tasks_4[3][0]: (0.485, 0.450),  # +0.035
            }
            entries = self._build_entries_for_scores(win_scores, timeout_only_inc_tasks={tasks_4[0][0]})
            round_ = self._run_mocked_round(evo, stages, harnesses, meta["run_id"], entries)
            self.assertEqual(round_["outcome"], "adopted")
            self.assertTrue(round_["candidates"][0]["decision"]["timeout_incumbent_sensitivity"]["passed"])


class TestTask3DemotedIncumbentFrontierConsistency(unittest.TestCase):
    """Task 3 [P1]: Demoted incumbent frontier entry derives consistent same-round metrics from winning decision."""

    def test_run2_gen5_demoted_g4a_never_gets_stale_positive_delta(self) -> None:
        prev_frontier = [
            {
                "digest": "dig_g4a",
                "behavior": "beh_g4a",
                "label": "g4a",
                "score": 0.306464,  # stale Gen 4 score
                "delta": 0.0,
                "generation": 4,
                "role": "incumbent",
                "passed": True,
            }
        ]
        # Exact Run #2 Gen 5 winning decision: g5a (0.300175) beat g4a (0.265930) by +0.034245
        g5_tasks = [
            {"task": tid, "candidate": cand_sc, "incumbent": inc_sc, "delta": cand_sc - inc_sc}
            for tid, (cand_sc, inc_sc) in TestTask2UnderReplicatedTimeoutIncumbentGate.RUN2_GEN5_SCORES.items()
        ]
        g5_delta = sum(t["delta"] for t in g5_tasks) / len(g5_tasks)
        g5_cand_mean = sum(t["candidate"] for t in g5_tasks) / len(g5_tasks)
        round_candidates = [
            {
                "name": "a",
                "digest": "dig_g5a",
                "behavior": "beh_g5a",
                "status": "adopted",
                "decision": {
                    "adopted": True,
                    "delta": g5_delta,
                    "reason": "improved",
                    "tasks": g5_tasks,
                    "horizons": {"1d:1": 0.046808, "1d:2": 0.055951, "1d:3": 0.064664, "1h:6": -0.019768},
                },
            }
        ]
        frontier = select_top_k_frontier(
            prev_frontier,
            incumbent_digest="dig_g5a",
            incumbent_behavior="beh_g5a",
            incumbent_label="g5a",
            incumbent_score=g5_cand_mean,
            generation=5,
            round_candidates=round_candidates,
            beam_width=2,
            seed_digest="dig_seed",
        )
        # Same-round delta of demoted g4a is -0.034245 < -ELITE_LAG_TOLERANCE (-0.02) -> evicted cleanly,
        # never injected into frontier[1] with stale +0.006289 delta and 0.0 win_rate!
        self.assertEqual([f["digest"] for f in frontier], ["dig_g5a"])

    def test_retained_demoted_incumbent_has_algebraically_consistent_score_delta_winrate_and_min_task_delta(
        self,
    ) -> None:
        # Close adoption (+0.0120 <= ELITE_LAG_TOLERANCE=0.02) where demoted incumbent stays in frontier[1]
        prev_frontier = [
            {
                "digest": "dig_g4a",
                "behavior": "beh_g4a",
                "label": "g4a",
                "score": 0.306464,  # stale prior-round score that MUST NOT be mixed with Gen 5!
                "delta": 0.0,
                "generation": 4,
                "role": "incumbent",
                "passed": True,
            }
        ]
        # 8 tasks: g4a beats g5a on 1/8 (t2: cand-inc = -0.0080), worst gap for g4a is -0.0280 (t4)
        task_deltas = [0.010, 0.012, -0.008, 0.014, 0.028, 0.016, 0.010, 0.014]
        mean_delta = sum(task_deltas) / len(task_deltas)  # +0.0120 exactly
        self.assertAlmostEqual(mean_delta, 0.012, places=9)
        self.assertLessEqual(mean_delta, ELITE_LAG_TOLERANCE)
        inc_scores = [0.280] * 8
        tasks_payload = [
            {
                "task": f"t{i}",
                "incumbent": inc_scores[i],
                "candidate": inc_scores[i] + d,
                "delta": d,
            }
            for i, d in enumerate(task_deltas)
        ]
        new_inc_score = sum(t["candidate"] for t in tasks_payload) / len(tasks_payload)  # 0.292
        round_candidates = [
            {
                "name": "a",
                "digest": "dig_g5a",
                "behavior": "beh_g5a",
                "status": "adopted",
                "decision": {
                    "adopted": True,
                    "delta": mean_delta,
                    "reason": "improved",
                    "tasks": tasks_payload,
                    "horizons": {"1d:1": 0.015, "1d:2": 0.018, "1h:6": -0.004},
                },
            }
        ]
        frontier = select_top_k_frontier(
            prev_frontier,
            incumbent_digest="dig_g5a",
            incumbent_behavior="beh_g5a",
            incumbent_label="g5a",
            incumbent_score=new_inc_score,
            generation=5,
            round_candidates=round_candidates,
            beam_width=2,
            seed_digest="dig_seed",
        )
        self.assertEqual([f["digest"] for f in frontier], ["dig_g5a", "dig_g4a"])
        demoted = frontier[1]
        self.assertEqual(demoted["role"], "elite")
        self.assertFalse(demoted["passed"])
        self.assertEqual(demoted["generation"], 4)
        self.assertAlmostEqual(demoted["score"], 0.280, places=6)
        self.assertAlmostEqual(demoted["delta"], -0.012, places=6)
        # Exact algebraic consistency: score - new_inc_score == delta
        self.assertAlmostEqual(demoted["score"] - frontier[0]["score"], demoted["delta"], places=6)
        # Actual G5 win rate of demoted incumbent = 1/8 = 0.125 (NOT bogus 0.0!)
        self.assertAlmostEqual(demoted["win_rate"], 0.125, places=4)
        # Worst task gap of demoted incumbent vs new incumbent = min(-d) = -0.028
        self.assertAlmostEqual(demoted["min_task_delta"], -0.028, places=6)
        # Inverted horizon_deltas consistent with negative overall delta
        self.assertEqual(demoted["horizon_deltas"], {"1d:1": -0.015, "1d:2": -0.018, "1h:6": 0.004})


class TestTask4DeterministicGateRejectionsExcludesCollect(unittest.TestCase):
    """Task 4 [P1]: _has_deterministic_gate_rejections ignores post-session collect() invalidations."""

    def _write_mcp_log(self, traj_dir: Path, records: list[dict], *, compressed: bool = True) -> None:
        traj_dir.mkdir(parents=True, exist_ok=True)
        if compressed:
            with gzip.open(traj_dir / "mcp_calls.jsonl.gz", "wt", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        else:
            with (traj_dir / "mcp_calls.jsonl").open("w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def test_run1_g1r2_killed_checks_and_collect_invalidations_trigger_timeout_retry(self) -> None:
        # Exact Run #1 g1r2 replay: timed out while calling check_candidate(a, b, c) at step 56 (<NO_RESULT>,
        # 0 completed in-session rejections), then host collect() marked a, b, c invalid.
        with tempfile.TemporaryDirectory() as tmp:
            traj_dir = Path(tmp) / "traj_g1r2"
            # Sealed mcp_calls.jsonl.gz: 3 interrupted check_candidate calls with session-ended errors
            self._write_mcp_log(
                traj_dir,
                [
                    {"tool": "screen_templates", "error": None, "result": json.dumps({"status": "ok"})},
                    {"tool": "check_candidate", "error": "ToolError: the session has ended", "result": "ended"},
                    {"tool": "check_candidate", "error": "Cancelled: timeout", "result": "cancelled"},
                ],
            )
            g1r2_outcome = {
                "session": {
                    "status": "timeout",
                    "seconds": 2309.0,
                    "tokens": 6_531_532,
                    "metered_tokens": 980_000,
                    "llm_calls": 83,
                    "answered_calls": 83,
                    "failed_calls": 0,
                    "stalled_seconds": 0.0,
                    "final_text": "",
                    "trajectory": {"dir": str(traj_dir)},
                    "activity": {"tool_calls": {"mcp__ecogym__check_candidate": 3, "bash": 43}},
                },
                "candidates": [
                    {"name": "a", "status": "invalid", "problems": ["probe gate failed"]},
                    {"name": "b", "status": "invalid", "problems": ["probe gate failed"]},
                    {"name": "c", "status": "invalid", "problems": ["probe gate failed"]},
                ],
            }
            self.assertFalse(_has_deterministic_gate_rejections(g1r2_outcome, min_failures=2))

            # End-to-end _run_evolver_session MUST trigger timeout_retry (high->low)!
            tasks = [SimpleNamespace(id="t0", dataset="g0")]
            suite = SimpleNamespace(
                id="s", title="s", train=["t0"], holdout=[], digest="sd",
                gates=SuiteGates(), tasks=lambda _: tasks,
            )
            lp = Path(tmp) / "ledger.sqlite3"
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="s", generations=4), lp)
            inc = _fake_harness("seed", "seed")
            snap = Snapshot(0, {"t0": None})
            settings = EvolverSettings(model="deepseek-v4-pro", reasoning_effort="high", minutes=40.0)
            seen_efforts: list[str] = []

            def fake_run_evolver(**kwargs):
                seen_efforts.append(kwargs["settings"].reasoning_effort)
                if len(seen_efforts) == 1:
                    return g1r2_outcome
                return {
                    "session": {
                        "status": "finished",
                        "seconds": 1200.0,
                        "tokens": 2_000_000,
                        "metered_tokens": 300_000,
                        "llm_calls": 30,
                        "answered_calls": 30,
                        "failed_calls": 0,
                        "stalled_seconds": 0.0,
                        "final_text": "done",
                        "activity": {},
                    },
                    "candidates": [{"name": "a", "status": "proposed", "digest": "d_ok"}],
                }

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
                patch.object(evo, "_gate", return_value=None),
            ):
                final_out = evo._run_evolver_session(
                    "evo:r1", 1, inc, {"rounds": []}, snap, settings=settings,
                )
            self.assertEqual(seen_efforts, ["high", "low"])
            self.assertEqual(final_out["candidates"][0]["status"], "proposed")

    def test_run1_boot1_one_completed_check_below_threshold_and_true_deadlock_above_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # boot1: 1 completed rejection (even with truncated >20KB result JSON!) + 2 killed -> False (<2)
            traj_boot1 = Path(tmp) / "traj_boot1"
            truncated_invalid = (
                '{\n "name": "a",\n "ok": false,\n "status": "invalid",\n'
                ' "problems": ["反事实物理单调性探针门控未通过"],\n "smoke": {"huge": "' + ("x" * 5000)
            )
            self._write_mcp_log(
                traj_boot1,
                [{"tool": "check_candidate", "error": None, "result": truncated_invalid}],
            )
            boot1_outcome = {
                "session": {
                    "status": "timeout",
                    "trajectory": {"dir": str(traj_boot1)},
                    "activity": {"tool_calls": {"mcp__ecogym__check_candidate": 3}},
                },
                "candidates": [
                    {"name": "a", "status": "invalid", "problems": ["probe failed"]},
                    {"name": "b", "status": "invalid", "problems": ["probe failed"]},
                ],
            }
            self.assertFalse(_has_deterministic_gate_rejections(boot1_outcome, min_failures=2))

            # True deadlock (g1r1/boot2): 2 completed rejections in mcp_calls.jsonl.gz -> True
            traj_deadlock = Path(tmp) / "traj_deadlock"
            ok_false_json = json.dumps(
                {"name": "b", "ok": False, "status": "invalid", "problems": ["zero-skill cell collapse"]}
            )
            self._write_mcp_log(
                traj_deadlock,
                [
                    {"tool": "check_candidate", "error": None, "result": truncated_invalid},
                    {"tool": "check_candidate", "error": None, "result": ok_false_json},
                ],
            )
            deadlock_outcome = {
                "session": {
                    "status": "timeout",
                    "trajectory": {"dir": str(traj_deadlock)},
                    "activity": {"tool_calls": {"mcp__ecogym__check_candidate": 2}},
                },
                "candidates": [
                    {"name": "a", "status": "invalid", "problems": ["probe failed"]},
                    {"name": "b", "status": "invalid", "problems": ["zero-skill cell collapse"]},
                ],
            }
            self.assertTrue(_has_deterministic_gate_rejections(deadlock_outcome, min_failures=2))

    def test_fallback_without_mcp_log_excludes_zero_check_collect_and_explicit_zero(self) -> None:
        # 0 in-session check_candidate calls + 3 collect() invalidations -> MUST be False!
        self.assertFalse(
            _has_deterministic_gate_rejections({
                "session": {"status": "timeout", "activity": {"tool_calls": {"bash": 40, "write": 5}}},
                "candidates": [
                    {"name": "a", "status": "invalid", "problems": ["missing summary"]},
                    {"name": "b", "status": "invalid", "problems": ["probe failed"]},
                    {"name": "c", "status": "invalid", "problems": ["syntax error"]},
                ],
            })
        )
        # Explicit check_candidate_failures=0 or 1 is authoritative -> False even with 3 invalid candidates
        self.assertFalse(
            _has_deterministic_gate_rejections({
                "check_candidate_failures": 0,
                "session": {"activity": {"tool_calls": {"mcp__ecogym__check_candidate": 3}}},
                "candidates": [
                    {"name": "a", "status": "invalid", "problems": ["probe failed"]},
                    {"name": "b", "status": "invalid", "problems": ["probe failed"]},
                ],
            })
        )
        self.assertTrue(
            _has_deterministic_gate_rejections({
                "in_session_check_candidate_failures": 2,
                "session": {"activity": {}},
                "candidates": [],
            })
        )
        # Candidates explicitly marked as host collect() invalidations are excluded
        self.assertFalse(
            _has_deterministic_gate_rejections({
                "session": {"activity": {"tool_calls": {"mcp__ecogym__check_candidate": 3}}},
                "candidates": [
                    {"name": "a", "status": "invalid", "problems": ["p"], "checked_in_session": False},
                    {"name": "b", "status": "invalid", "problems": ["p"], "from_collect": True},
                ],
            })
        )


class TestTask5TelemetryAndFixedReplayPredictions(unittest.TestCase):
    """Task 5 [P2]: Pooled VOI episode_count + fixed_replay predictions .npz persistence."""

    def test_5a_recent_template_attribution_voi_uses_pooled_incumbent_episode_count(self) -> None:
        # 4-task suite with incumbent_refresh_repeats=1: single-round arm_eps has only 4 episodes (<8),
        # while template_attribution's pooled incumbent arm has 3 eps/task = 12 >= min_episodes=8!
        inc = "dig_b1b"
        tasks_map = {
            f"t{i}": {
                "episode_count": 3,
                "scored_start_count": 2 if i == 0 else 3,  # pooled 11/12 = 0.9167
                "episode_mean": 0.250 + ov,
                "episode_over_template": ov,
                "template": {"status": "ok", "score": 0.250},
            }
            for i, ov in enumerate((0.0005, 0.0, 0.001, -0.0005))
        }
        round_eps = [
            {
                "episode": f"ep:g3:{i}",
                "task": f"t{i}",
                "harness": inc,
                "role": "incumbent",
                "status": "finished",
                "score": 0.250,
                "scored_start": True,  # 4/4 in single round vs 11/12 pooled
                "predictions": "p.npz",
                "predictions_digest": "d",
            }
            for i in range(4)
        ]
        view = {
            "incumbent": inc,
            "rounds": [
                {
                    "generation": 3,
                    "finished": True,
                    "incumbent": inc,
                    "incumbent_after": inc,
                    "episodes": round_eps,
                    "template_attribution": {
                        "status": "complete",
                        "arms": {"incumbent": {"harness": inc, "tasks": tasks_map}},
                    },
                }
            ],
        }
        voi = _recent_template_attribution_voi(view, min_tasks=2, min_episodes=8)
        self.assertIsNotNone(voi)
        assert voi is not None
        self.assertEqual(voi["n"], 4)
        self.assertEqual(voi["n_episodes"], 12)
        self.assertAlmostEqual(voi["keep_rate"], 11 / 12, places=6)
        self.assertAlmostEqual(voi["mean_over"], 0.00025, places=6)

        # Unpooled 4-task round with only 4 total episodes (< min_episodes=8) MUST still be skipped!
        view_small = {
            "incumbent": inc,
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": inc,
                    "incumbent_after": inc,
                    "episodes": round_eps,
                    "template_attribution": {
                        "status": "complete",
                        "arms": {
                            "incumbent": {
                                "harness": inc,
                                "tasks": {tid: {**td, "episode_count": 1} for tid, td in tasks_map.items()},
                            }
                        },
                    },
                }
            ],
        }
        self.assertIsNone(_recent_template_attribution_voi(view_small, min_tasks=2, min_episodes=8))

    def test_5b_fixed_replay_persists_predictions_npz_and_ensemble_uses_template_direct(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            bench = synthetic_bench()
            task = bench.task
            suite = SimpleNamespace(
                train=[task.id],
                gates=SuiteGates(test="t", confidence=0.95),
                tasks=lambda _: [task],
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="synthetic", repeats=2), ledger_path)
            evo.benches[task.id] = bench

            def _make_h(name: str, text: str) -> SimpleNamespace:
                h_root = root / name
                (h_root / "template").mkdir(parents=True)
                (h_root / "template" / "predictor.py").write_text(text, encoding="utf-8")
                snap_dir = h_root / "snap"
                snap_dir.mkdir()
                return SimpleNamespace(
                    root=h_root,
                    digest=f"dig_{name}",
                    program=snapshot_program(h_root / "template", snap_dir),
                )

            inc_h = _make_h("inc", "# inc template")
            cand_h = _make_h("cand", "# cand template")

            stage = bench.stage(SCORED_STAGE)
            ev_inc_tpl = _eval_with_score(stage, 0.25, "inc_tpl")
            ev_cand_tpl = _eval_with_score(stage, 0.35, "cand_tpl")
            ev_inc_ep = _eval_with_score(stage, 0.28, "inc_ep")
            ev_cand_ep = _eval_with_score(stage, 0.40, "cand_ep")

            inc_tpl_path = save_predictions(root / "inc_tpl.npz", bench, ev_inc_tpl)
            inc_ep_path = save_predictions(root / "inc_ep.npz", bench, ev_inc_ep)
            cand_ep0_path = save_predictions(root / "cand_ep0.npz", bench, ev_cand_ep)
            cand_ep1_path = save_predictions(root / "cand_ep1.npz", bench, ev_cand_ep)

            entries = [
                {
                    "task": task.id, "harness": inc_h.digest, "role": "incumbent", "candidate": None,
                    "episode": "ep:inc0", "status": "finished", "replicate": 0, "judge_protocol": JUDGE_PROTOCOL,
                    "predictions": str(inc_tpl_path), "predictions_digest": file_digest(inc_tpl_path),
                    "score_stage": SCORED_STAGE, "program_digest": inc_h.program, "scored_start": True,
                    "score_status": "ok", "score_limits_match": True, "score": ev_inc_tpl.score(),
                },
                {
                    "task": task.id, "harness": inc_h.digest, "role": "incumbent", "candidate": None,
                    "episode": "ep:inc1", "status": "finished", "replicate": 1, "judge_protocol": JUDGE_PROTOCOL,
                    "predictions": str(inc_ep_path), "predictions_digest": file_digest(inc_ep_path),
                    "score_stage": SCORED_STAGE, "program_digest": "modified", "scored_start": False,
                    "score_status": "ok", "score_limits_match": True, "score": ev_inc_ep.score(),
                },
                {
                    "task": task.id, "harness": cand_h.digest, "role": "candidate", "candidate": "a",
                    "episode": "ep:c0", "status": "finished", "replicate": 0, "judge_protocol": JUDGE_PROTOCOL,
                    "predictions": str(cand_ep0_path), "predictions_digest": file_digest(cand_ep0_path),
                    "score_stage": SCORED_STAGE, "program_digest": "modified_c", "scored_start": False,
                    "score_status": "ok", "score_limits_match": True, "score": ev_cand_ep.score(),
                },
                {
                    "task": task.id, "harness": cand_h.digest, "role": "candidate", "candidate": "a",
                    "episode": "ep:c1", "status": "finished", "replicate": 1, "judge_protocol": JUDGE_PROTOCOL,
                    "predictions": str(cand_ep1_path), "predictions_digest": file_digest(cand_ep1_path),
                    "score_stage": SCORED_STAGE, "program_digest": "modified_c", "scored_start": False,
                    "score_status": "ok", "score_limits_match": True, "score": ev_cand_ep.score(),
                },
            ]
            jobs = [(inc_h, "incumbent", None), (cand_h, "candidate", "a")]
            report = {
                "status": "ok",
                "coverage": 1.0,
                "origins": ev_cand_tpl.stage.size,
                "score": ev_cand_tpl.score(),
                "seconds": 0.2,
            }
            with (
                patch("ecogym.evolution.loop.scratch_root", return_value=root),
                patch("ecogym.evolution.loop.discover_runtime", return_value=Mock()),
                patch("ecogym.evolution.loop.judge_program", return_value=(report, ev_cand_tpl)),
            ):
                tattr = evo._template_attribution(jobs, entries, "meas_1", [])

            cand_tpl = tattr["arms"]["a"]["tasks"][task.id]["template"]
            self.assertEqual(cand_tpl["source"], "fixed_replay")
            self.assertTrue(cand_tpl.get("predictions"))
            self.assertTrue(cand_tpl.get("predictions_digest"))
            pred_file = Path(cand_tpl["predictions"])
            self.assertTrue(pred_file.is_file())
            self.assertEqual(cand_tpl["predictions_digest"], file_digest(pred_file))
            reloaded = load_predictions(pred_file, bench, expect=cand_tpl["predictions_digest"])
            self.assertAlmostEqual(reloaded.score(), ev_cand_tpl.score(), places=6)

            # episode_start also preserves predictions path so prior_round carries it too
            inc_tpl = tattr["arms"]["incumbent"]["tasks"][task.id]["template"]
            self.assertEqual(inc_tpl["source"], "episode_start")
            self.assertEqual(inc_tpl["predictions"], str(inc_tpl_path))

            # Prior-round reuse inherits fixed_replay predictions cleanly
            prior = [{"generation": 1, "template_attribution": tattr}]
            with (
                patch("ecogym.evolution.loop.scratch_root", return_value=root),
                patch("ecogym.evolution.loop.discover_runtime", return_value=Mock()),
                patch("ecogym.evolution.loop.judge_program") as mock_judge,
            ):
                reused = evo._template_attribution(jobs, entries, "meas_1", prior)
            mock_judge.assert_not_called()
            reused_tpl = reused["arms"]["a"]["tasks"][task.id]["template"]
            self.assertEqual(reused_tpl["source"], "prior_round")
            self.assertEqual(reused_tpl["predictions"], str(pred_file))
            self.assertEqual(reused_tpl["predictions_digest"], cand_tpl["predictions_digest"])

            # Verify ensemble.version_diversity loads fixed_replay predictions and uses template_direct basis!
            view = {
                "seed": {"digest": "dig_seed"},
                "incumbent": inc_h.digest,
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": inc_h.digest,
                        "incumbent_after": inc_h.digest,
                        "episodes": entries,
                        "candidates": [{"name": "a", "digest": cand_h.digest}],
                        "template_attribution": tattr,
                    }
                ],
            }
            div = version_diversity(view, lambda tid: bench, incumbent=inc_h.digest)
            self.assertTrue(div["pairwise"], div)
            pair_row = div["pairwise"][0]
            self.assertEqual(pair_row["eval_basis"], "template_direct")
            self.assertEqual(pair_row["tasks"], 1)


if __name__ == "__main__":
    unittest.main()
