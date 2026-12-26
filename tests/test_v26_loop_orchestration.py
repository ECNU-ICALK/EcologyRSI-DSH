"""V26 WS-2 regression tests for Evolution outer-loop orchestration, beam, lifecycle, and telemetry.

Covers:
1. Five-Layer Probe Contract Plumbing (P0-1):
   - Unified calibrated ``target_probe_bar`` via ``GatePolicy.effective_probe_target``
   - Calibrated ``probe_target_rate`` into ``_render_bootstrap_note`` (not static 0.70)
   - Calibrated ``target_probe_bar`` into ``EpisodeConfig`` (not static 0.70)
   - Relay prefetch for BOTH ``incumbent`` and ``candidate`` entries (with ``scored_start``/``kept_start``
     ``_scored_probe_cache`` reuse) + constraint-first plumbing into ``rank_stage_candidates``,
     ``pick_stage_leader``, ``pick_stage_elites`` (with ``beam_width``), and ``select_finalists``.
2. Closed Retry vs Reuse ``tool_loop_aborted`` Partition + Starvation Retry Hygiene (P0-4):
   - Dead Zone 1: ``tool_loop_aborted=True`` + ``auto_workspace_ratchet=True`` valid recovery stays usable
   - Dead Zone 2: unusable ``tool_loop_aborted=True`` (incl. ``evals>=1, subs==0, elapsed>=0.5*budget,
     start_local>0``) is ALWAYS retry-eligible while retry slots remain
   - ``provider_starved`` retries preserve ``reasoning_effort`` (no downgrade).
3. Dual-Scale Symmetry, Periodic VOI Re-Probe & Symmetric Arm Censoring (RC-2):
   - Periodic VOI re-probe breaks Gen-1 fast-track lock-in by interval (``>= 4``) or cumulative gain (``>= +0.025``)
   - Symmetric ``check_crash_outlier`` censoring on candidate AND incumbent arms
   - Bounded incumbent pool age (``INCUMBENT_POOL_MAX_AGE_GENS = 4``) evicts drifted old rounds
   - ``_record_round_playbook`` reuses cached/provided ``version_diversity`` & preserves ``playbook_updated``
     (``source="deterministic"``) schema.
4. Cold-Start Protection & Quarantined ``cold_start_draft`` Persistence (P0-5 / RC-3):
   - 55m bootstrap duration cap on multi-domain (``>= 6`` tasks) naive seed suites (vs 40m otherwise)
   - Cold-start Relay ``min(candidates, 2)`` stage cap + redundant discovery suppression on ``frontier == [seed]``
   - Quarantined ``cold_start_draft`` persistence (preferring gate-passing relay candidate, strictly
     non-adoptable, never enters ``compare_suite``, forwarded via ``cold_start_drafts`` + ``drafts_dir`` + note).
5. Lossless ``SessionTelemetry``, Ledger Writer Lease & Provenance Anti-Leakage (P1-7 / RC-5 / RC-6):
   - Both ``evolver_finished`` logging paths (retry/early-exit AND normal completion) persist full telemetry
   - ``Evolution.run()`` acquires ``writer_lease(ledger_path, run_id)`` blocking concurrent writers
   - ``latest_version()`` uses ``ancestry.provenance_runs()`` to block transitive non-adopted holdout leakage.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.agent import SESSION_TELEMETRY_KEYS
from ecogym.evaluation.gates import GatePolicy
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.beam import is_seed_only_frontier
from ecogym.evolution.loop import (
    INCUMBENT_POOL_MAX_AGE_GENS,
    VOI_REPROBE_CUMULATIVE_GAIN,
    VOI_REPROBE_INTERVAL,
    Evolution,
    EvolveConfig,
    Snapshot,
    _auto_fast_track_status,
    _episode_healthy_for_reuse,
    _filter_degenerate_arm_entries,
    _recent_template_attribution_voi,
    _select_cold_start_draft,
    _should_retry_degenerate_episode,
    _voi_reprobe_due,
    latest_version,
)
from ecogym.harness import AgentOptions
from ecogym.kernel.ledger import Ledger, LedgerConflict, writer_lease
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench


def _fake_harness(
    digest_str: str,
    name: str | None = None,
    *,
    root: Path | None = None,
    reasoning_effort: str = "high",
) -> SimpleNamespace:
    return SimpleNamespace(
        digest=digest_str,
        name=name or digest_str,
        summary=f"summary-{digest_str}",
        root=root or Path("/nonexistent"),
        agent=AgentOptions(
            model="test/model",
            reasoning_effort=reasoning_effort,
            web_search=False,
            subagent_depth=1,
            parallel_tool_calls=4,
        ),
    )


def _make_template_harness(base_dir: Path, digest_str: str, code: str) -> SimpleNamespace:
    h_root = base_dir / f"harness_{digest_str}"
    tpl_dir = h_root / "template"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    (tpl_dir / "predictor.py").write_text(code, encoding="utf-8")
    return _fake_harness(digest_str, name=digest_str, root=h_root)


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
    guidance: str = "g0",
    status: str = "finished",
    scored_start: bool = False,
    fast_track: bool = False,
    relay_stage: int | None = None,
    probes: dict | None = None,
    diagnostics: dict | None = None,
    program_digest: str | None = None,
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
        "local_evaluations": 2,
        "submissions": 1,
        "tokens": 100,
        "metered_tokens": 100,
        "seconds": 30.0,
    }
    if relay_stage is not None:
        item["relay_stage"] = relay_stage
    if probes is not None:
        item["probes"] = probes
    if diagnostics is not None:
        item["diagnostics"] = diagnostics
    if program_digest is not None:
        item["program_digest"] = program_digest
    if extra:
        item.update(extra)
    return item


def _make_agent_round(
    generation: int,
    incumbent: str,
    *,
    incumbent_after: str | None = None,
    adopted: str | None = None,
    kept: int = 14,
    total: int = 16,
    tpl_score: float = 0.25,
    ep_over_tpl: float = -0.005,
    n_tasks: int = 4,
) -> dict:
    target_h = incumbent_after or incumbent
    eps = [
        _make_ep(
            f"ep:g{generation}-{i}",
            f"task.{i % n_tasks}",
            tpl_score + ep_over_tpl,
            harness=target_h,
            scored_start=(i < kept),
        )
        for i in range(total)
    ]
    return {
        "generation": generation,
        "finished": True,
        "incumbent": incumbent,
        "incumbent_after": target_h,
        "adopted": adopted,
        "plan": {"fast_track": False},
        "episodes": eps,
        "template_attribution": {
            "arms": {
                "incumbent": {
                    "harness": target_h,
                    "tasks": {
                        f"task.{i}": {
                            "template": {"status": "ok", "score": tpl_score},
                            "episode_mean": tpl_score + ep_over_tpl,
                            "episode_over_template": ep_over_tpl,
                            "episode_count": total // n_tasks,
                            "scored_start_count": max(0, min(total // n_tasks, kept // n_tasks)),
                        }
                        for i in range(n_tasks)
                    },
                }
            }
        },
    }


def _make_fast_track_round(
    generation: int,
    incumbent: str,
    *,
    adopted: str | None = None,
    new_inc: str | None = None,
    delta: float | None = None,
    seconds: float = 12.0,
    n_tasks: int = 4,
) -> dict:
    target_h = new_inc or incumbent
    cands = []
    if adopted is not None:
        cands.append({
            "name": adopted,
            "digest": target_h,
            "decision": {"adopted": True, "delta": delta},
        })
    return {
        "generation": generation,
        "finished": True,
        "incumbent": incumbent,
        "incumbent_after": target_h,
        "adopted": adopted,
        "plan": {"fast_track": True},
        "candidates": cands,
        "episodes": [
            _make_ep(
                f"fast:g{generation}-{i}",
                f"task.{i}",
                0.25 + (delta or 0.0),
                harness=target_h,
                scored_start=True,
                fast_track=True,
                extra={"seconds": seconds},
            )
            for i in range(n_tasks)
        ],
    }


class TestFiveLayerProbeContractPlumbing(unittest.TestCase):
    """Deliverable 1 (P0-1): unified GatePolicy probe target across bootstrap, EpisodeConfig, and Relay."""

    def test_calibrated_target_probe_bar_uses_gate_policy_effective_target(self) -> None:
        tasks = [SimpleNamespace(id=f"g{i % 2}:t{i}", dataset=f"g{i % 2}", probes=("p1",)) for i in range(4)]
        suite = SimpleNamespace(
            id="s_probe", title="s_probe", train=[t.id for t in tasks], holdout=[], digest="sd_probe",
            gates=SuiteGates(min_delta=0.005, require_probes=True, min_probe_pass_rate=0.70),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(suite="s_probe", generations=2, candidates=2, repeats=2, concurrency=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)

            policy = GatePolicy.from_suite_gates(suite.gates)
            view_84 = {
                "incumbent": "seed",
                "seed": {"digest": "seed"},
                "rounds": [{
                    "generation": 0,
                    "finished": True,
                    "episodes": [
                        _make_ep(
                            f"ep:g0:{t.id}", t.id, 0.25,
                            probes={"probe_status": "passed", "probe_pass_rate": 0.84, "probe_passed": True},
                        )
                        for t in tasks
                    ],
                }],
            }
            # V31 Pillar 1: naive seed (incumbent == seed) uses protocol floor 0.70 (no episode probe ratchet);
            # non-naive incumbent retains calibrated non-regression (0.84 - 0.02 = 0.82, capped at 0.90).
            self.assertEqual(evo._calibrated_target_probe_bar(view_84, "seed", mode="outer"), 0.70)

            view_non_naive = {
                "incumbent": "g1a",
                "seed": {"digest": "seed"},
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "episodes": [
                        _make_ep(
                            f"ep:g1:{t.id}", t.id, 0.25, harness="g1a",
                            probes={"probe_status": "passed", "probe_pass_rate": 0.84, "probe_passed": True},
                        )
                        for t in tasks
                    ],
                }],
            }
            expected_84 = policy.effective_probe_target(incumbent_pass_rate=0.84, mode="outer")
            self.assertAlmostEqual(expected_84 or 0.0, 0.82, places=4)
            self.assertEqual(evo._calibrated_target_probe_bar(view_non_naive, "g1a", mode="outer"), expected_84)

            # High non-naive incumbent probe rate is capped by GatePolicy ratchet cap (0.90)
            self.assertEqual(
                evo._calibrated_target_probe_bar(view_non_naive, "g1a", incumbent_probe_rate=0.96, mode="outer"),
                policy.effective_probe_target(incumbent_pass_rate=0.96, mode="outer"),
            )
            # Without incumbent data, falls back cleanly to suite min_probe_pass_rate (0.70)
            self.assertEqual(evo._calibrated_target_probe_bar({}, "seed", mode="outer"), 0.70)

    def test_incumbent_probe_summary_per_task_fresh_and_no_dropped_tasks(self) -> None:
        tasks = [SimpleNamespace(id=f"t{i}", dataset="d0", probes=("p1",)) for i in range(1, 4)]
        suite = SimpleNamespace(
            id="s_ps", title="s_ps", train=[t.id for t in tasks], holdout=[], digest="sd_ps",
            gates=SuiteGates(min_delta=0.005, require_probes=True, min_probe_pass_rate=0.70),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(suite="s_ps", generations=2, candidates=1, repeats=1, concurrency=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)

            # Exact Critic #3 repro: Gen 1 has 1 agent episode for H_INC on t1 (0.80), while fresh
            # Relay extra_entries has fast_track=True incumbent episodes t1=0.92, t2=0.96.
            view = {
                "incumbent": "H_INC",
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "episodes": [
                        _make_ep(
                            "ep:g1:t1", "t1", 0.25, harness="H_INC", role="incumbent", fast_track=False,
                            probes={"probe_status": "passed", "probe_pass_rate": 0.80, "probe_passed": True},
                        ),
                    ],
                }],
            }
            stage_entries = [
                _make_ep(
                    "fast:r1:t1", "t1", 0.26, harness="H_INC", role="incumbent", fast_track=True,
                    probes={"probe_status": "passed", "probe_pass_rate": 0.92, "probe_passed": True},
                ),
                _make_ep(
                    "fast:r1:t2", "t2", 0.26, harness="H_INC", role="incumbent", fast_track=True,
                    probes={"probe_status": "passed", "probe_pass_rate": 0.96, "probe_passed": True},
                ),
            ]
            by_task, agg = evo._incumbent_probe_summary(view, "H_INC", extra_entries=stage_entries)
            # Must keep BOTH t1 (fresh 0.92, not shadowed by stale 0.80!) AND t2 (0.96, not dropped!)
            self.assertEqual(sorted(by_task), ["t1", "t2"])
            self.assertAlmostEqual(by_task["t1"]["probe_pass_rate"], 0.92, places=4)
            self.assertAlmostEqual(by_task["t2"]["probe_pass_rate"], 0.96, places=4)
            self.assertAlmostEqual(agg or 0.0, 0.94, places=4)

            # Mixed coverage: Gen 1 fills uncovered t1 (0.80) and t3 (0.84) while fresh extra_entries keeps t2 (0.96)
            view_mix = {
                "incumbent": "H_INC",
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "episodes": [
                        _make_ep(
                            "ep:g1:t1", "t1", 0.25, harness="H_INC", role="incumbent", fast_track=False,
                            probes={"probe_status": "passed", "probe_pass_rate": 0.80, "probe_passed": True},
                        ),
                        _make_ep(
                            "ep:g1:t3", "t3", 0.25, harness="H_INC", role="incumbent", fast_track=False,
                            probes={"probe_status": "passed", "probe_pass_rate": 0.84, "probe_passed": True},
                        ),
                    ],
                }],
            }
            by_task_mix, agg_mix = evo._incumbent_probe_summary(view_mix, "H_INC", extra_entries=[stage_entries[1]])
            self.assertEqual(sorted(by_task_mix), ["t1", "t2", "t3"])
            self.assertAlmostEqual(by_task_mix["t1"]["probe_pass_rate"], 0.80, places=4)
            self.assertAlmostEqual(by_task_mix["t2"]["probe_pass_rate"], 0.96, places=4)
            self.assertAlmostEqual(by_task_mix["t3"]["probe_pass_rate"], 0.84, places=4)
            self.assertAlmostEqual(agg_mix or 0.0, round((0.80 + 0.96 + 0.84) / 3.0, 4), places=4)

    def test_bootstrap_note_receives_calibrated_probe_target_not_static_070(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [
            SimpleNamespace(id="gh0", dataset="gh", probes=("p1",)),
            SimpleNamespace(id="gh1", dataset="gh", probes=("p1",)),
            SimpleNamespace(id="mc0", dataset="mc", probes=("p1",)),
            SimpleNamespace(id="mc1", dataset="mc", probes=("p1",)),
        ]
        suite = SimpleNamespace(
            id="s_boot_bar", title="s_boot_bar", train=[t.id for t in tasks], holdout=[], digest="sd_bb",
            gates=SuiteGates(min_delta=0.005, require_probes=True, min_probe_pass_rate=0.70),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_boot_bar", generations=2, candidates=2, repeats=2, concurrency=2, bootstrap_max_steps=1
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            run_id = "evo:v26:boot_note"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
                ledger.append(run_id, "round_planned", {"id": "p0", "generation": 0, "measurement": "m1"})
                ledger.append(run_id, "episodes_finished", {
                    "generation": 0,
                    "episodes": [
                        _make_ep(
                            f"ep:g0:{t.id}", t.id, 0.25,
                            probes={"probe_status": "passed", "probe_pass_rate": 0.84, "probe_passed": True},
                        )
                        for t in tasks
                    ],
                })
                ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
                ledger.append(run_id, "template_attribution_checked", {
                    "generation": 0,
                    "round_plan": "p0",
                    "arms": {
                        "incumbent": {
                            "harness": "seed",
                            "tasks": {
                                t.id: {
                                    "episode_count": 4,
                                    "episode_mean": 0.25,
                                    "template": {"status": "ok", "score": 0.0},
                                }
                                for t in tasks
                            },
                        }
                    },
                })

            seen_notes: list[str] = []
            harnesses = {"seed": _fake_harness("seed")}

            def fake_ev(rid, gen, inc, view, snap, **kwargs):
                seen_notes.append(str(kwargs.get("fast_track_note_override") or ""))
                return {
                    "session": {"status": "finished", "seconds": 2.0, "tokens": 20, "final_text": ""},
                    "candidates": [],
                }

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.behavior_digest", return_value="beh_seed"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_run_evolver_session", side_effect=fake_ev),
                patch.object(evo, "_evaluation", side_effect=lambda e: _eval_with_score(stage, 0.25)),
            ):
                view = evo.view(run_id)
                evo._run_bootstrap(run_id, view, evo.state(view))

            self.assertEqual(len(seen_notes), 1)
            # V31 Pillar 1: naive seed bootstrap uses protocol floor 0.70 (NOT naive-seed episode ratchet 0.82)!
            self.assertIn("`0.70`", seen_notes[0])
            self.assertNotIn("`0.82`", seen_notes[0])

    def test_episode_passes_calibrated_target_probe_bar_to_episode_config(self) -> None:
        bench = synthetic_bench()
        tasks = [SimpleNamespace(id="gh0", dataset="gh", probes=("p1",))]
        suite = SimpleNamespace(
            id="s_ep_bar", title="s_ep_bar", train=["gh0"], holdout=[], digest="sd_eb",
            gates=SuiteGates(min_delta=0.005, require_probes=True, min_probe_pass_rate=0.70),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(suite="s_ep_bar", generations=2, candidates=1, repeats=1, concurrency=1, retries=0)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {"gh0": bench}
            run_id = "evo:v26:ep_bar"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
                ledger.append(run_id, "round_planned", {"id": "p0", "generation": 0, "measurement": "m1"})
                ledger.append(run_id, "episodes_finished", {
                    "generation": 0,
                    "episodes": [
                        _make_ep(
                            "ep:g0:gh0", "gh0", 0.25,
                            probes={"probe_status": "passed", "probe_pass_rate": 0.84, "probe_passed": True},
                        )
                    ],
                })
                ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})

            captured_configs = []

            def fake_run_episode(ep_cfg, ledger_path, **kwargs):
                captured_configs.append(ep_cfg)
                return {
                    "episode": "ep:g1:cand",
                    "status": "finished",
                    "score": 0.30,
                    "predictions": "/tmp/p.npz",
                    "scored": {"predictions_digest": "pd1", "status": "ok", "start": False},
                    "tokens": 100,
                    "metered_tokens": 100,
                    "seconds": 25.0,
                    "local_evaluations": 2,
                    "submissions": 1,
                }

            snap = Snapshot(0, {"gh0": "g0"})
            with patch("ecogym.evolution.loop.run_episode", side_effect=fake_run_episode):
                evo._episode(run_id, 1, _fake_harness("cand_a"), "candidate", "a", tasks[0], 0, snap, "p1", 0)

            self.assertEqual(len(captured_configs), 1)
            self.assertEqual(captured_configs[0].min_probe_pass_rate, 0.70)
            # V31 Pillar 1: naive seed uses protocol floor 0.70 (zero ephemeral episode ratchet)
            self.assertAlmostEqual(captured_configs[0].target_probe_bar or 0.0, 0.70, places=4)

    def test_relay_prefetches_both_incumbent_and_candidate_probes_and_ranks_constraint_first(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [
            SimpleNamespace(id="gh0", dataset="gh", probes=("p1",), diagnostics=("d1",)),
            SimpleNamespace(id="gh1", dataset="gh", probes=("p1",), diagnostics=("d1",)),
            SimpleNamespace(id="mc0", dataset="mc", probes=("p1",), diagnostics=("d1",)),
            SimpleNamespace(id="mc1", dataset="mc", probes=("p1",), diagnostics=("d1",)),
        ]
        suite = SimpleNamespace(
            id="s_relay_p", title="s_relay_p", train=[t.id for t in tasks], holdout=[], digest="sd_rp",
            gates=SuiteGates(
                min_delta=0.005,
                task_cap=0.03,
                require_probes=True,
                min_probe_pass_rate=0.70,
                max_diagnostic_violation_rate=0.05,
            ),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lp = tmp_path / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_relay_p", generations=2, candidates=2, repeats=2, concurrency=1,
                relay_stages=1, beam_width=2, reuse_incumbent=False,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}

            seed_h = _make_template_harness(tmp_path, "seed", "def predict(x): return 0.0\n")
            good_h = _make_template_harness(tmp_path, "cand_good", "def predict(x): return 1.0\n")
            bad_h = _make_template_harness(tmp_path, "cand_bad", "def predict(x): return 2.0\n")
            harnesses = {"seed": seed_h, "cand_good": good_h, "cand_bad": bad_h}

            # Pre-seed _scored_probe_cache for cand_good's template on gh0 to verify kept_start cache hit!
            good_prog_dig = evo._entry_program_digest({"scored_start": True}, good_h)
            self.assertTrue(good_prog_dig)
            evo._cache_scored_probe("gh0", good_prog_dig, {
                "probe_status": "passed", "probe_pass_rate": 0.90, "probe_passed": True
            })

            run_id = "evo:v26:relay_probe"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed"})

            probe_calls: list[tuple[str, str, str]] = []

            def fake_v2_probe_and_diag(task, entry, ev, harness, **kw):
                dsum = (
                    {"count": 1, "passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"}
                    if kw.get("need_diag")
                    else None
                )
                psum = None
                if kw.get("need_probe"):
                    probe_calls.append((str(entry["role"]), str(entry.get("candidate") or ""), task.id))
                    if entry["role"] == "incumbent":
                        psum = {"probe_status": "passed", "probe_pass_rate": 0.84, "probe_passed": True}
                    elif entry.get("candidate") == "r1a":
                        # High score (+0.12) BUT probe-infeasible (0.50 < calibrated 0.82)!
                        psum = {"probe_status": "failed", "probe_pass_rate": 0.50, "probe_passed": False}
                    else:
                        # Moderate score (+0.05) AND probe-feasible (0.90 >= 0.82)!
                        psum = {"probe_status": "passed", "probe_pass_rate": 0.90, "probe_passed": True}
                return dsum, psum

            def fake_plan_stage(rid, gen, st, total_st, *a, **kw):
                st_cands = [
                    {"name": "r1a", "label": "g1r1a", "digest": "cand_bad", "behavior": "beh_bad", "harness": bad_h},
                    {"name": "r1b", "label": "g1r1b", "digest": "cand_good", "behavior": "beh_good", "harness": good_h},
                ]
                evo._log(rid, "relay_stage_planned", {
                    "generation": gen, "stage": st, "total_stages": total_st, "plan_id": "rp1",
                    "measurement": "m1", "tasks": [t.id for t in tasks],
                    "candidates": [{k: v for k, v in c.items() if k != "harness"} for c in st_cands],
                })
                return "rp1", tasks, st_cands

            def fake_relay_eps(rid, gen, st, stage_found, inc, stage_tasks, need_inc_tasks, snap_arg, plan_id):
                eps = []
                for t in need_inc_tasks:
                    eps.append(
                        _make_ep(f"ep:r1:inc:{t.id}", t.id, 0.20, harness="seed", role="incumbent", relay_stage=1)
                    )
                for t in stage_tasks:
                    eps.append(_make_ep(
                        f"ep:r1:r1a:{t.id}", t.id, 0.32, harness="cand_bad", role="candidate",
                        candidate="r1a", relay_stage=1, scored_start=False,
                    ))
                    eps.append(_make_ep(
                        f"ep:r1:r1b:{t.id}", t.id, 0.25, harness="cand_good", role="candidate",
                        candidate="r1b", relay_stage=1, scored_start=True,
                    ))
                return eps

            snap = Snapshot(0, {t.id: "g0" for t in tasks})
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch.object(evo, "_plan_relay_stage", side_effect=fake_plan_stage),
                patch.object(evo, "_relay_stage_fast_track", return_value=(False, False)),
                patch.object(evo, "_relay_episodes", side_effect=fake_relay_eps),
                patch.object(evo, "_run_entry_v2_probe_and_diag", side_effect=fake_v2_probe_and_diag),
                patch.object(evo, "_evaluation", side_effect=lambda e: _eval_with_score(stage, float(e["score"]))),
            ):
                view = evo.view(run_id)
                promoted = evo._relay_propose(run_id, 1, seed_h, view, evo.state(view), snap, "m1")

            # Incumbent (4) + r1a (4) + r1b (3, because gh0 hit _scored_probe_cache via scored_start!) = 11 calls!
            self.assertEqual(sum(1 for r, _, _ in probe_calls if r == "incumbent"), 4)
            self.assertEqual(sum(1 for r, c, _ in probe_calls if r == "candidate" and c == "r1a"), 4)
            self.assertEqual(sum(1 for r, c, _ in probe_calls if r == "candidate" and c == "r1b"), 3)
            self.assertNotIn(("candidate", "r1b", "gh0"), probe_calls)

            # Constraint-first ranking: probe-feasible r1b (+0.05, probe=0.90) beats infeasible r1a (+0.12, probe=0.50)!
            st_rec = evo.view(run_id)["rounds"][-1]["relay_stages"][0]
            ranked = st_rec["ranking"]
            self.assertEqual(ranked[0]["name"], "r1b")
            self.assertTrue(ranked[0]["feasible"])
            self.assertEqual(ranked[1]["name"], "r1a")
            self.assertFalse(ranked[1]["feasible"])
            self.assertEqual(st_rec["leader"]["digest"], "cand_good")
            # Promoted finalist #1 MUST be the probe-feasible candidate!
            self.assertTrue(promoted)
            self.assertEqual(promoted[0]["digest"], "cand_good")


class TestTlaRetryReuseClosedPartitionAndStarvationHygiene(unittest.TestCase):
    """Deliverable 2 (P0-4): close both TLA Retry/Reuse dead zones + preserve reasoning_effort on provider_starved."""

    def test_dead_zone_1_tla_with_valid_workspace_ratchet_is_healthy_and_not_retried(self) -> None:
        recovered_tla = {
            "episode": "ep:tla:ratchet_ok",
            "status": "timeout",
            "score": 0.34,
            "score_status": "ok",
            "tool_loop_aborted": True,
            "auto_workspace_ratchet": True,
            "local_evaluations": 3,
            "submissions": 0,
            "local_passed": True,
            "probes": {"probe_status": "passed", "probe_pass_rate": 0.88, "probe_passed": True},
            "diagnostics": {"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
            "seconds": 1200.0,
            "budget_seconds": 1800.0,
        }
        peers = [
            recovered_tla,
            _make_ep("ep:peer1", "t0", 0.36),
            _make_ep("ep:peer2", "t0", 0.35),
        ]
        # Dead Zone 1 closed: valid workspace-ratcheted TLA recovery stays usable & is NOT retried!
        self.assertTrue(_episode_healthy_for_reuse(recovered_tla, peers=peers))
        self.assertFalse(
            _should_retry_degenerate_episode(
                recovered_tla,
                {"status": "ok", "auto_workspace_ratchet": True, "start": False},
                budget_seconds=1800.0,
                score=0.34,
                start_local_score=0.25,
            )
        )

        # V30 Invariant 1 (Strict Ex-Ante Validity): auto_workspace_ratchet=True TLA recovery does NOT condition on
        # hidden probes or hidden score Y (only ex-ante infra failure such as auto_workspace_ratchet=False or
        # provider_starved=True marks it invalid and eligible for retry!).
        bad_probe = {
            **recovered_tla,
            "probes": {"probe_status": "failed", "probe_pass_rate": 0.40, "probe_passed": False},
        }
        self.assertTrue(_episode_healthy_for_reuse(bad_probe, peers=peers))
        self.assertFalse(
            _should_retry_degenerate_episode(
                bad_probe,
                {"status": "ok", "auto_workspace_ratchet": True, "start": False},
                budget_seconds=1800.0,
                score=0.34,
                start_local_score=0.25,
            )
        )
        crash_outlier = {**recovered_tla, "score": 0.08}
        self.assertTrue(_episode_healthy_for_reuse(crash_outlier, peers=peers))
        unrecovered_tla = {**recovered_tla, "auto_workspace_ratchet": False}
        self.assertFalse(_episode_healthy_for_reuse(unrecovered_tla, peers=peers))
        self.assertTrue(
            _should_retry_degenerate_episode(
                unrecovered_tla,
                {"status": "ok", "auto_workspace_ratchet": False, "start": True},
                budget_seconds=1800.0,
                score=0.34,
                start_local_score=0.25,
            )
        )

    def test_dead_zone_2_unusable_tla_always_eligible_for_retry(self) -> None:
        # Exact Dead Zone 2 signature: evals >= 1, subs == 0, elapsed >= 0.5*budget, start_local > 0, no ws ratchet!
        dz2_entry = {
            "episode": "ep:tla:dz2",
            "status": "timeout",
            "score": 0.24,
            "score_status": "ok",
            "scored_start": True,
            "tool_loop_aborted": True,
            "auto_workspace_ratchet": False,
            "local_evaluations": 3,
            "submissions": 0,
            "seconds": 1350.0,
            "budget_seconds": 1800.0,
            "start_local_score": 0.24,
        }
        self.assertFalse(_episode_healthy_for_reuse(dz2_entry))
        self.assertTrue(
            _should_retry_degenerate_episode(
                dz2_entry,
                {"status": "ok", "start": True, "auto_workspace_ratchet": False},
                budget_seconds=1800.0,
                score=0.24,
                start_local_score=0.24,
            )
        )

    def test_provider_starved_retry_preserves_reasoning_effort(self) -> None:
        bench = synthetic_bench()
        task = SimpleNamespace(id="t0", dataset="d0")
        suite = SimpleNamespace(
            id="s_starve", title="s_starve", train=["t0"], holdout=[], digest="sd_st",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda _: [task],
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_starve", generations=1, candidates=1, repeats=1, concurrency=1,
                minutes=20.0, retries=2, episode_reasoning_effort="high",
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {"t0": bench}
            snap = Snapshot(0, {"t0": "g0"})

            # Case A: provider_starved timeout -> retries WITHOUT downgrading reasoning_effort!
            starved_efforts: list[str | None] = []

            def fake_starved_ep(ep_cfg, ledger_path, **kw):
                starved_efforts.append(ep_cfg.reasoning_effort)
                if len(starved_efforts) == 1:
                    return {
                        "episode": "ep:starved:0",
                        "status": "timeout",
                        "score": 0.0,
                        "predictions": "/tmp/s0.npz",
                        "scored": {"predictions_digest": "ps0", "status": "ok", "start": True},
                        "tokens": 50,
                        "metered_tokens": 50,
                        "seconds": 1200.0,
                        "local_evaluations": 0,
                        "submissions": 0,
                        "slow_call_count": 6,
                        "excess_slow_wait_seconds": 540.0,
                        "llm_wait_seconds": 960.0,
                    }
                return {
                    "episode": "ep:starved:1",
                    "status": "finished",
                    "score": 0.30,
                    "predictions": "/tmp/s1.npz",
                    "scored": {"predictions_digest": "ps1", "status": "ok", "start": False},
                    "tokens": 120,
                    "metered_tokens": 120,
                    "seconds": 180.0,
                    "local_evaluations": 3,
                    "submissions": 1,
                }

            with patch("ecogym.evolution.loop.run_episode", side_effect=fake_starved_ep):
                out_starved = evo._episode("evo:st", 1, _fake_harness("h1"), "candidate", "a", task, 0, snap, "p1", 0)
            self.assertEqual(starved_efforts, ["high", "high"])
            self.assertEqual(out_starved["episode"], "ep:starved:1")

            # Case B: non-starved tool_loop_aborted retry -> STILL steps down reasoning_effort ("high" -> "medium")!
            tla_efforts: list[str | None] = []

            def fake_tla_ep(ep_cfg, ledger_path, **kw):
                tla_efforts.append(ep_cfg.reasoning_effort)
                if len(tla_efforts) == 1:
                    return {
                        "episode": "ep:tla:0",
                        "status": "timeout",
                        "score": 0.24,
                        "predictions": "/tmp/t0.npz",
                        "scored": {"predictions_digest": "pt0", "status": "ok", "start": True},
                        "tokens": 50,
                        "metered_tokens": 50,
                        "seconds": 950.0,
                        "local_evaluations": 3,
                        "submissions": 0,
                        "tool_loop_aborted": True,
                        "start_local_score": 0.24,
                    }
                return {
                    "episode": "ep:tla:1",
                    "status": "finished",
                    "score": 0.33,
                    "predictions": "/tmp/t1.npz",
                    "scored": {"predictions_digest": "pt1", "status": "ok", "start": False},
                    "tokens": 140,
                    "metered_tokens": 140,
                    "seconds": 210.0,
                    "local_evaluations": 3,
                    "submissions": 1,
                }

            with patch("ecogym.evolution.loop.run_episode", side_effect=fake_tla_ep):
                out_tla = evo._episode("evo:tla", 1, _fake_harness("h1"), "candidate", "a", task, 0, snap, "p1", 0)
            self.assertEqual(tla_efforts, ["high", "low"])
            self.assertEqual(out_tla["episode"], "ep:tla:1")


class TestDualScaleVoiReprobeSymmetricCensoringAndPlaybook(unittest.TestCase):
    """Deliverable 3 (RC-2): periodic VOI re-probe, symmetric outlier censoring, bounded pool age, playbook cache."""

    def test_periodic_voi_reprobe_breaks_gen1_lockin_by_interval_and_cumulative_gain(self) -> None:
        r1 = _make_agent_round(1, "seed", incumbent_after="g1a", adopted="a", kept=14, total=16, ep_over_tpl=-0.004)
        # (VOI_REPROBE_INTERVAL - 1) fast-track rounds with small gain (< threshold): still fast-tracked!
        pre_fts = [
            _make_fast_track_round(g, f"g{g - 1}a", adopted="a", new_inc=f"g{g}a", delta=0.004)
            for g in range(2, 2 + VOI_REPROBE_INTERVAL - 2)
        ] + [_make_fast_track_round(VOI_REPROBE_INTERVAL, f"g{VOI_REPROBE_INTERVAL - 1}a", adopted=None)]
        last_pre_inc = f"g{VOI_REPROBE_INTERVAL - 1}a"
        v_pre = {"incumbent": last_pre_inc, "rounds": [r1, *pre_fts]}
        self.assertFalse(_voi_reprobe_due(v_pre)[0])
        self.assertTrue(_auto_fast_track_status(v_pre, min_delta=0.005)[0])

        # VOI_REPROBE_INTERVAL-th fast-track round: breaks Gen-1 VOI lock-in!
        r_last = _make_fast_track_round(
            1 + VOI_REPROBE_INTERVAL, last_pre_inc, adopted="b", new_inc="g_last", delta=0.004
        )
        v_due = {"incumbent": "g_last", "rounds": [r1, *pre_fts, r_last]}
        due_int, reason_int = _voi_reprobe_due(v_due)
        self.assertTrue(due_int)
        self.assertIn(f">={VOI_REPROBE_INTERVAL}", reason_int)
        self.assertFalse(_auto_fast_track_status(v_due, min_delta=0.005)[0])
        voi_info = _recent_template_attribution_voi(v_due)
        assert voi_info is not None
        self.assertEqual(voi_info["source_generation"], 1)
        self.assertFalse(voi_info["matches_current_incumbent"])
        self.assertEqual(voi_info["stale_fast_track_rounds"], VOI_REPROBE_INTERVAL)
        self.assertTrue(voi_info["stale_reprobe_due"])

        # Cumulative fast-track gain >= VOI_REPROBE_CUMULATIVE_GAIN (+0.04) across 2 rounds ALSO triggers early!
        r2_big = _make_fast_track_round(2, "g1a", adopted="a", new_inc="g2a", delta=0.022)
        r3_big = _make_fast_track_round(3, "g2a", adopted="a", new_inc="g3a", delta=0.022)
        v_gain = {"incumbent": "g3a", "rounds": [r1, r2_big, r3_big]}
        due_g, reason_g = _voi_reprobe_due(v_gain)
        self.assertTrue(due_g)
        self.assertIn(f"{VOI_REPROBE_CUMULATIVE_GAIN:+.4f}", reason_g)
        self.assertFalse(_auto_fast_track_status(v_gain, min_delta=0.005)[0])

        # Slow template runtime guard still suppresses suicidal full-episode re-probe
        slow_ft = [
            _make_fast_track_round(g, "g1a", adopted="a", new_inc=f"g{g}a", delta=0.01, seconds=1500.0)
            for g in range(2, 2 + VOI_REPROBE_INTERVAL)
        ]
        v_slow = {"incumbent": f"g{1 + VOI_REPROBE_INTERVAL}a", "rounds": [r1, *slow_ft]}
        self.assertFalse(_voi_reprobe_due(v_slow, max_episode_seconds=2100.0)[0])
        self.assertTrue(_auto_fast_track_status(v_slow, max_episode_seconds=2100.0, min_delta=0.005)[0])

    def test_symmetric_arm_crash_outlier_censoring_candidate_and_incumbent(self) -> None:
        # V30 Invariant 1 (Strict Ex-Ante Validity): symmetric arm filtering drops ex-ante degenerate timeouts
        # (timeout without accepted submission / ratchet) symmetrically on BOTH arms when healthy peers exist!
        cand_arm = [
            _make_ep("ep:c:0", "t0", 0.34, harness="cand_a", role="candidate", candidate="a", rep=0),
            _make_ep("ep:c:1", "t0", 0.35, harness="cand_a", role="candidate", candidate="a", rep=1),
            _make_ep(
                "ep:c:2", "t0", -0.80, harness="cand_a", role="candidate", candidate="a", rep=2,
                status="timeout", extra={"auto_ratchet": False, "submissions": 0, "local_evaluations": 1},
            ),
        ]
        inc_arm = [
            _make_ep("ep:i:0", "t0", 0.30, harness="seed", role="incumbent", rep=0),
            _make_ep("ep:i:1", "t0", 0.31, harness="seed", role="incumbent", rep=1),
            _make_ep(
                "ep:i:2", "t0", -0.80, harness="seed", role="incumbent", rep=2,
                status="timeout", extra={"auto_ratchet": False, "submissions": 0, "local_evaluations": 1},
            ),
        ]
        cand_filtered = _filter_degenerate_arm_entries(cand_arm)
        inc_filtered = _filter_degenerate_arm_entries(inc_arm)
        self.assertEqual([e["episode"] for e in cand_filtered], ["ep:c:0", "ep:c:1"])
        self.assertEqual([e["episode"] for e in inc_filtered], ["ep:i:0", "ep:i:1"])

        # End-to-end _round verification: candidate crash-outlier replicate is censored symmetrically with incumbent!
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [SimpleNamespace(id=f"t{i}", dataset="d0") for i in range(4)]
        suite = SimpleNamespace(
            id="s_sym", title="s_sym", train=[t.id for t in tasks], holdout=[], digest="sd_sym",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_sym", generations=2, candidates=1, repeats=3, concurrency=1,
                reuse_incumbent=False, relay_stages=1,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            seed_h = _fake_harness("seed")
            cand_h = _fake_harness("cand_a")
            harnesses = {"seed": seed_h, "cand_a": cand_h}
            run_id = "evo:v26:sym_round"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
                ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})

            def fake_propose(rid, gen, inc, v, st, snap):
                return [{"name": "a", "digest": "cand_a", "harness": cand_h, "template_only": False}]

            def fake_episodes(rid, gen, jobs, snap, plan_id, **kw):
                eps = []
                for t in tasks:
                    for r in range(3):
                        eps.append(
                            _make_ep(f"ep:g1:inc:{t.id}:{r}", t.id, 0.25, harness="seed", role="incumbent", rep=r)
                        )
                    # Candidate has 2 healthy reps (0.35) + 1 crash outlier (-0.80) on t0!
                    eps.append(_make_ep(
                        f"ep:g1:cand:{t.id}:0", t.id, 0.35, harness="cand_a", role="candidate", candidate="a", rep=0
                    ))
                    eps.append(_make_ep(
                        f"ep:g1:cand:{t.id}:1", t.id, 0.35, harness="cand_a", role="candidate", candidate="a", rep=1
                    ))
                    if t.id == "t0":
                        eps.append(_make_ep(
                            f"ep:g1:cand:{t.id}:2", t.id, -0.80, harness="cand_a", role="candidate", candidate="a",
                            rep=2, status="timeout",
                            extra={"auto_ratchet": False, "submissions": 0, "local_evaluations": 1},
                        ))
                    else:
                        eps.append(_make_ep(
                            f"ep:g1:cand:{t.id}:2", t.id, 0.35, harness="cand_a", role="candidate", candidate="a", rep=2
                        ))
                return eps

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_propose", side_effect=fake_propose),
                patch.object(evo, "_episodes", side_effect=fake_episodes),
                patch.object(evo, "_evaluation", side_effect=lambda e: _eval_with_score(stage, float(e["score"]))),
                patch.object(evo, "_record_template_attribution"),
                patch.object(evo, "_record_round_playbook"),
            ):
                v1 = evo.view(run_id)
                evo._round(run_id, v1, evo.state(v1))

            v_after = evo.view(run_id)
            dec = v_after["rounds"][-1]["candidates"][0]["decision"]
            t0_row = next(row for row in dec["tasks"] if row["task"] == "t0")
            # Crash outlier (-0.80) was censored from candidate arm so t0 candidate mean == 0.35 (not -0.033)!
            self.assertAlmostEqual(t0_row["candidate"], 0.35, places=3)

    def test_bounded_incumbent_pool_age_evicts_drifted_old_rounds(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [SimpleNamespace(id="t0", dataset="d0")]
        suite = SimpleNamespace(
            id="s_age", title="s_age", train=["t0"], holdout=[], digest="sd_age",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_age", generations=8, candidates=2, repeats=2, concurrency=2, reuse_incumbent=True
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {"t0": bench}
            seed_h = _fake_harness("seed")
            snap = Snapshot(0, {"t0": "g0"})

            # Gen 0 (drifted old baseline: 0.15, 4 reps) + Gen 3 (2 reps, 0.25) + Gen 5 (2 reps, 0.25)
            # At Gen 6: recent window [2..6] (age <= 4) already holds 4 healthy reps -> Gen 0 (age 6 > 4) evicted!
            view = {
                "incumbent": "seed",
                "rounds": [
                    {
                        "generation": 0, "finished": True, "plan": {"measurement": "m1"},
                        "episodes": [_make_ep(f"ep:g0:{r}", "t0", 0.15, rep=r) for r in range(4)],
                    },
                    {
                        "generation": 3, "finished": True, "plan": {"measurement": "m1"},
                        "episodes": [_make_ep(f"ep:g3:{r}", "t0", 0.25, rep=r) for r in range(2)],
                    },
                    {
                        "generation": 5, "finished": True, "plan": {"measurement": "m1"},
                        "episodes": [_make_ep(f"ep:g5:{r}", "t0", 0.25, rep=r) for r in range(2)],
                    },
                ],
            }
            with patch.object(evo, "_evaluation", side_effect=lambda e: _eval_with_score(stage, float(e["score"]))):
                unbiased = evo._unbiased_incumbent_pool_entries(view, seed_h, snap, "m1", 6)
                prior = evo._incumbent_prior_scores(view, seed_h, snap, generation=6, measurement="m1")
                baseline = evo._incumbent_baseline(view, seed_h, snap, generation=6, measurement="m1")
                cur_ep = [_make_ep("ep:g6:0", "t0", 0.26, rep=0)]
                pooled = evo._pool_incumbent_entries(view, seed_h, snap, "m1", 6, cur_ep, allow_pool=True)

            self.assertEqual(INCUMBENT_POOL_MAX_AGE_GENS, 4)
            # Gen 0 reps are strictly excluded across all 4 pooling helpers!
            self.assertEqual(len(unbiased["t0"]), 4)
            self.assertTrue(all(not e["episode"].startswith("ep:g0:") for e in unbiased["t0"]))
            self.assertEqual(len(prior["t0"]), 4)
            self.assertAlmostEqual(baseline["t0"], 0.25, places=4)
            self.assertEqual(len(pooled["t0"]), 5)  # 1 cur + 2 g5 + 2 g3 (Gen 0 evicted!)
            self.assertTrue(all(not e["episode"].startswith("ep:g0:") for e in pooled["t0"]))

            # Strict max_pool_age kwarg evicts Gen 0 even when fewer than 4 recent reps exist
            view_sparse = {
                "incumbent": "seed",
                "rounds": [view["rounds"][0], view["rounds"][2]],
            }
            with patch.object(evo, "_evaluation", side_effect=lambda e: _eval_with_score(stage, float(e["score"]))):
                strict_unbiased = evo._unbiased_incumbent_pool_entries(
                    view_sparse, seed_h, snap, "m1", 6, max_pool_age=INCUMBENT_POOL_MAX_AGE_GENS
                )
            self.assertEqual(len(strict_unbiased["t0"]), 2)

    def test_record_round_playbook_reuses_cached_diversity_and_preserves_schema(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [SimpleNamespace(id="t0", dataset="d0")]
        suite = SimpleNamespace(
            id="s_pb", title="s_pb", train=["t0"], holdout=[], digest="sd_pb",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(suite="s_pb", generations=2, candidates=1, repeats=1, concurrency=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {"t0": bench}
            evo._evaluations["ep:g1:inc"] = _eval_with_score(stage, 0.20)
            run_id = "evo:v26:pb"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed"})
                ledger.append(run_id, "episodes_finished", {
                    "generation": 1,
                    "episodes": [_make_ep("ep:g1:inc", "t0", 0.20)],
                })
                ledger.append(run_id, "round_finished", {"generation": 1, "incumbent": "seed", "outcome": "kept"})

            div_calls: list[dict] = []

            def fake_diversity(view, bench_fn, *, incumbent=None, cache=None):
                div_calls.append({"incumbent": incumbent, "cache": cache})
                return {"err_corr_vs_incumbent": {}, "pairwise": []}

            delta_payload = {
                "schema": "ecogym.playbook-delta/1",
                "generation": 1,
                "source": "deterministic",
                "ops": [{"op": "add", "kind": "lesson", "text": "test lesson"}],
            }

            with (
                patch("ecogym.evolution.loop.version_diversity", side_effect=fake_diversity),
                patch("ecogym.evolution.loop.curate_round_deltas", return_value=delta_payload),
            ):
                # 1st call computes version_diversity and forwards path-keyed cache from self._evaluations
                evo._record_round_playbook(run_id, 1)
                self.assertEqual(len(div_calls), 1)
                self.assertIn("/tmp/ep_g1_inc.npz", div_calls[0]["cache"])

                # Caller-supplied diversity skips version_diversity completely
                evo._record_round_playbook(run_id, 1, diversity={"err_corr_vs_incumbent": {}, "pairwise": []})
                self.assertEqual(len(div_calls), 1)

            with Ledger(lp) as ledger:
                pb_events = [e for e in ledger.events(run_id) if e.kind == "playbook_updated"]
            self.assertGreaterEqual(len(pb_events), 1)
            self.assertEqual(pb_events[0].body["source"], "deterministic")
            self.assertEqual(pb_events[0].body["schema"], "ecogym.playbook-delta/1")


class TestColdStartProtectionAndQuarantinedDrafts(unittest.TestCase):
    """Deliverable 4 (P0-5 / RC-3): 55m cold-start bootstrap, <=2 cold-start relay, discovery suppression, drafts."""

    def test_cold_start_bootstrap_relaxes_duration_to_55m_on_multidomain_suite(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks_6 = [SimpleNamespace(id=f"d{i % 2}:t{i}", dataset=f"d{i % 2}", probes=("p1",)) for i in range(6)]
        tasks_4 = tasks_6[:4]

        # V31 Pillar 5: BOOTSTRAP_COLD_START_MULTI_DOMAIN_MAX_MINUTES=35.0, BOOTSTRAP_STEP_MAX_MINUTES=30.0
        for label, tasks, expected_min in (("multi_6", tasks_6, 35.0), ("small_4", tasks_4, 30.0)):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                suite = SimpleNamespace(
                    id=f"s_{label}", title=label, train=[t.id for t in tasks], holdout=[], digest=f"sd_{label}",
                    gates=SuiteGates(min_delta=0.005, require_probes=True, min_probe_pass_rate=0.70),
                    tasks=lambda _, ts=tasks: ts,
                )
                lp = Path(tmp) / "ledger.sqlite3"
                cfg = EvolveConfig(
                    suite=f"s_{label}", generations=2, candidates=2, repeats=2, concurrency=2,
                    evolver_minutes=60.0, bootstrap_max_steps=1,
                )
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(cfg, lp)
                evo.benches = {t.id: bench for t in tasks}
                run_id = f"evo:v26:{label}"
                with Ledger(lp) as ledger:
                    ledger.append(run_id, "evolve_started", {
                        "config": cfg.to_dict(),
                        "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                        "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                    })
                    ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
                    ledger.append(run_id, "round_planned", {"id": "p0", "generation": 0, "measurement": "m1"})
                    ledger.append(run_id, "episodes_finished", {
                        "generation": 0,
                        "episodes": [_make_ep(f"ep:g0:{t.id}", t.id, 0.25) for t in tasks],
                    })
                    ledger.append(
                        run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"}
                    )
                    ledger.append(run_id, "template_attribution_checked", {
                        "generation": 0,
                        "round_plan": "p0",
                        "arms": {
                            "incumbent": {
                                "harness": "seed",
                                "tasks": {
                                    t.id: {
                                        "episode_count": 4,
                                        "episode_mean": 0.25,
                                        "template": {"status": "ok", "score": 0.0},
                                    }
                                    for t in tasks
                                },
                            }
                        },
                    })

                seen_minutes: list[float] = []
                harnesses = {"seed": _fake_harness("seed")}

                def fake_ev(rid, gen, inc, view, snap, *, _out=seen_minutes, **kwargs):
                    _out.append(float(kwargs["settings"].minutes))
                    return {
                        "session": {"status": "finished", "seconds": 2.0, "tokens": 20, "final_text": ""},
                        "candidates": [],
                    }

                with (
                    patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                    patch("ecogym.evolution.loop.behavior_digest", return_value="beh_seed"),
                    patch("ecogym.episodes.expert.guidance", return_value=[]),
                    patch.object(evo, "_measurement", return_value="m1"),
                    patch.object(evo, "_run_evolver_session", side_effect=fake_ev),
                    patch.object(evo, "_evaluation", side_effect=lambda e: _eval_with_score(stage, 0.25)),
                ):
                    view = evo.view(run_id)
                    evo._run_bootstrap(run_id, view, evo.state(view))

                self.assertEqual(seen_minutes, [expected_min])

    def test_cold_start_relay_caps_stage_candidates_to_2_and_suppresses_redundant_discovery(self) -> None:
        bench = synthetic_bench()
        tasks = [SimpleNamespace(id=f"t{i}", dataset="d0") for i in range(4)]
        suite = SimpleNamespace(
            id="s_cold_rel", title="s_cold_rel", train=[t.id for t in tasks], holdout=[], digest="sd_cr",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_cold_rel", generations=3, candidates=3, repeats=2, concurrency=2,
                evolver_minutes=70.0, relay_stages=2, relay_batch=2, beam_width=2,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            seed_h = _fake_harness("seed")
            harnesses = {"seed": seed_h}
            run_id = "evo:v26:cold_relay"
            prior_disc = {"status": "complete", "records": [{"id": "m1", "title": "Prior Paper"}]}
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
                ledger.append(run_id, "round_planned", {"id": "p0", "generation": 0, "measurement": "m1"})
                ledger.append(run_id, "episodes_finished", {
                    "generation": 0,
                    "episodes": [_make_ep(f"ep:g0:{t.id}", t.id, 0.25) for t in tasks],
                })
                ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
                ledger.append(run_id, "template_attribution_checked", {
                    "generation": 0,
                    "round_plan": "p0",
                    "arms": {
                        "incumbent": {
                            "harness": "seed",
                            "tasks": {
                                t.id: {
                                    "episode_count": 4,
                                    "episode_mean": 0.25,
                                    "template": {"status": "ok", "score": 0.0},
                                }
                                for t in tasks
                            },
                        }
                    },
                })
                # Gen 1 completed discovery but adopted nothing -> frontier is still [seed]!
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed"})
                ledger.append(run_id, "evolver_finished", {
                    "generation": 1, "status": "finished", "seconds": 10.0, "tokens": 100,
                    "final_text": "", "candidates": [],
                    "method_research": {"discovery": prior_disc},
                })
                ledger.append(run_id, "round_finished", {
                    "generation": 1, "incumbent": "seed", "outcome": "no_candidates",
                    "frontier": [{"digest": "seed", "behavior": "beh_seed", "label": "seed"}],
                })
                ledger.append(run_id, "round_started", {"generation": 2, "incumbent": "seed"})

            view = evo.view(run_id)
            st = evo.state(view)
            self.assertTrue(is_seed_only_frontier(st.frontier, "seed"))

            seen_stage_cands: list[int] = []
            seen_ev_flags: list[dict] = []

            def fake_ev(rid, gen, inc, v, snap, **kw):
                seen_stage_cands.append(int(kw["settings"].candidates))
                seen_ev_flags.append({
                    "allow_discovery": kw.get("allow_discovery"),
                    "suppress_discovery": kw.get("suppress_discovery"),
                    "inherited_discovery": kw.get("inherited_discovery"),
                })
                return {
                    "session": {"status": "finished", "seconds": 2.0, "tokens": 20, "final_text": ""},
                    "candidates": [],
                }

            snap = Snapshot(0, {t.id: "g0" for t in tasks})
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.behavior_digest", return_value="beh_seed"),
                patch.object(evo, "_run_evolver_session", side_effect=fake_ev),
            ):
                evo._relay_propose(run_id, 2, seed_h, view, st, snap, "m1")

            # Stage candidates capped to min(3, 2) == 2 (instead of 3!)
            self.assertEqual(seen_stage_cands, [2, 2])
            # Redundant discovery suppressed and prior run's discovery inherited!
            self.assertEqual(seen_ev_flags[0]["allow_discovery"], False)
            self.assertEqual(seen_ev_flags[0]["suppress_discovery"], True)
            self.assertEqual(seen_ev_flags[0]["inherited_discovery"], prior_disc)

    def test_quarantined_cold_start_draft_persisted_never_adopted_and_forwarded_to_next_evolver(self) -> None:
        bench = synthetic_bench()
        tasks = [SimpleNamespace(id=f"t{i}", dataset="d0", probes=("p1",), diagnostics=("d1",)) for i in range(2)]
        suite = SimpleNamespace(
            id="s_draft", title="s_draft", train=[t.id for t in tasks], holdout=[], digest="sd_dr",
            gates=SuiteGates(
                min_delta=0.005, require_probes=True, min_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05
            ),
            tasks=lambda _: tasks,
        )

        # Unit check on _select_cold_start_draft preference: gate-passing relay candidate beats probe-failing draft!
        best = _select_cold_start_draft(
            [
                {
                    "name": "r1a", "digest": "dig_fail_probe", "local_score": 0.35,
                    "probe_pass_rate": 0.45, "probe_feasible": False, "diag_feasible": True,
                },
                {
                    "name": "r1b", "digest": "0bda3312", "local_score": 0.24,
                    "probe_pass_rate": 0.86, "probe_feasible": True, "diag_feasible": True, "feasible": True,
                },
                {
                    "name": "r1c", "digest": "dig_crash", "status": "error", "local_score": 0.50,
                },
            ],
            target_probe_bar=0.80,
            max_diagnostic_violation_rate=0.05,
        )
        assert best is not None
        self.assertEqual(best["digest"], "0bda3312")
        self.assertTrue(best["gate_passed_relay"])
        self.assertTrue(best["quarantined"])
        self.assertFalse(best["adoptable"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lp = tmp_path / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_draft", generations=3, candidates=2, repeats=2, concurrency=1,
                evolver_minutes=70.0, relay_stages=2,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            seed_h = _make_template_harness(tmp_path, "seed", "def predict(x): return 0.0\n")
            draft_h = _make_template_harness(tmp_path, "0bda3312", "def predict(x): return 0.42\n")
            harnesses = {"seed": seed_h, "0bda3312": draft_h}
            run_id = "evo:v26:draft_e2e"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
                ledger.append(run_id, "round_planned", {"id": "p0", "generation": 0, "measurement": "m1"})
                ledger.append(run_id, "episodes_finished", {
                    "generation": 0,
                    "episodes": [_make_ep(f"ep:g0:{t.id}", t.id, 0.25) for t in tasks],
                })
                ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
                ledger.append(run_id, "template_attribution_checked", {
                    "generation": 0,
                    "round_plan": "p0",
                    "arms": {
                        "incumbent": {
                            "harness": "seed",
                            "tasks": {
                                t.id: {
                                    "episode_count": 4,
                                    "episode_mean": 0.25,
                                    "template": {"status": "ok", "score": 0.0},
                                }
                                for t in tasks
                            },
                        }
                    },
                })

            # Gen 1 Relay evaluates 0bda3312 (gate-passing) but returns [] promotable finalists -> quarantined draft!
            def fake_relay_propose(rid, gen, inc, v, st, snap, meas):
                evo._log(rid, "relay_stage_planned", {
                    "generation": gen, "stage": 1, "total_stages": 2, "plan_id": "rp1",
                    "measurement": meas, "tasks": ["t0", "t1"],
                    "candidates": [{"name": "r1b", "label": "g1r1b", "digest": "0bda3312", "behavior": "beh_0bda"}],
                })
                evo._log(rid, "relay_stage_finished", {
                    "generation": gen, "stage": 1, "total_stages": 2, "plan_id": "rp1",
                    "tasks": ["t0", "t1"], "episodes": [],
                    "ranking": [{
                        "name": "r1b", "digest": "0bda3312", "feasible": True,
                        "probe_feasible": True, "diag_feasible": True,
                        "probe_pass_rate": 0.86, "max_diagnostic_violation_rate": 0.01,
                        "task_deltas": [
                            {"task": "t0", "candidate": 0.24, "incumbent": 0.25, "delta": -0.01},
                            {"task": "t1", "candidate": 0.24, "incumbent": 0.25, "delta": -0.01},
                        ],
                    }],
                    "leader": {"advanced": False, "digest": "seed", "label": "incumbent"},
                })
                return []

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_relay_propose", side_effect=fake_relay_propose),
                patch.object(evo, "_record_round_playbook"),
                patch("ecogym.evolution.loop.compare_suite") as mock_compare,
            ):
                v1 = evo.view(run_id)
                evo._round(run_id, v1, evo.state(v1))
                # Draft NEVER enters compare_suite!
                mock_compare.assert_not_called()

            v_after = evo.view(run_id)
            self.assertEqual(v_after["incumbent"], "seed")
            self.assertEqual(v_after["rounds"][-1]["outcome"], "relay_no_viable_candidate")
            draft_notes = [n for n in v_after.get("notes") or () if n.get("kind") == "cold_start_draft"]
            self.assertEqual(len(draft_notes), 1)
            d_rec = draft_notes[0]["cold_start_draft"]
            self.assertEqual(d_rec["digest"], "0bda3312")
            self.assertTrue(d_rec["quarantined"])
            self.assertFalse(d_rec["adoptable"])
            self.assertTrue(Path(d_rec["template_dir"], "predictor.py").is_file())
            self.assertTrue(Path(d_rec["draft_dir"], "draft.json").is_file())
            disk_meta = json.loads(Path(d_rec["draft_dir"], "draft.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_meta["base_ref"], d_rec["base_ref"])

            # Gen 2 _run_evolver_session MUST forward cold_start_drafts + drafts_dir + brief note to run_evolver!
            captured_ev_kwargs: list[dict] = []

            def fake_run_evolver(**kwargs):
                captured_ev_kwargs.append(kwargs)
                return {
                    "session": {"status": "finished", "seconds": 2.0, "tokens": 30, "final_text": ""},
                    "candidates": [],
                }

            from ecogym.evolution.evolver import EvolverSettings

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
            ):
                evo._run_evolver_session(
                    run_id, 2, seed_h, v_after, Snapshot(0, {t.id: "g0" for t in tasks}),
                    settings=EvolverSettings(minutes=10.0, tokens=1000, model="test/m", candidates=2),
                )

            self.assertEqual(len(captured_ev_kwargs), 1)
            self.assertIn("cold_start_drafts", captured_ev_kwargs[0])
            self.assertEqual(captured_ev_kwargs[0]["cold_start_drafts"][0]["digest"], "0bda3312")
            self.assertEqual(captured_ev_kwargs[0]["drafts_dir"], evo._drafts_dir(run_id))
            self.assertEqual(disk_meta["run_id"], run_id)
            self.assertIn(d_rec["base_ref"], captured_ev_kwargs[0]["relay_note"])

    def test_cold_start_drafts_are_run_scoped_and_never_leak_across_runs(self) -> None:
        tasks = [SimpleNamespace(id="t0", dataset="d0")]
        suite = SimpleNamespace(
            id="s_iso", title="s_iso", train=["t0"], holdout=[], digest="sd_iso",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lp = tmp_path / "ledger.sqlite3"
            cfg = EvolveConfig(suite="s_iso", generations=2, candidates=1, repeats=1, concurrency=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            seed_h = _make_template_harness(tmp_path, "seed", "def predict(x): return 0.0\n")
            cand_a_h = _make_template_harness(tmp_path, "cand_A_digest", "def predict(x): return 1.0\n")
            cand_b_h = _make_template_harness(tmp_path, "cand_B_digest", "def predict(x): return 2.0\n")
            for rid in ("evo:run_A", "evo:run_B"):
                with Ledger(lp) as ledger:
                    ledger.append(rid, "evolve_started", {
                        "config": cfg.to_dict(),
                        "suite": {"id": suite.id, "train": ["t0"], "digest": suite.digest},
                        "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                    })

            # Run A persists a cold_start_draft from built-in seed
            rec_a = evo._persist_cold_start_draft(
                "evo:run_A", 1, seed_h,
                {"name": "g1a", "digest": "cand_A_digest", "harness": cand_a_h, "local_score": 0.25},
                source="relay",
            )
            self.assertEqual(rec_a["run_id"], "evo:run_A")
            self.assertIn("evo_run_A", rec_a["draft_dir"])

            # Independent Run B sharing the SAME ledger.sqlite and SAME seed MUST NOT see Run A's draft!
            view_b = evo.view("evo:run_B")
            drafts_b = evo._collect_cold_start_drafts(view_b, seed_h, run_id="evo:run_B")
            self.assertEqual(drafts_b, [])

            # Run B persisting a draft with the SAME name MUST NOT overwrite Run A's directory!
            rec_b = evo._persist_cold_start_draft(
                "evo:run_B", 1, seed_h,
                {"name": "g1a", "digest": "cand_B_digest", "harness": cand_b_h, "local_score": 0.30},
                source="relay",
            )
            self.assertNotEqual(rec_a["draft_dir"], rec_b["draft_dir"])
            disk_a = json.loads(Path(rec_a["draft_dir"], "draft.json").read_text(encoding="utf-8"))
            disk_b = json.loads(Path(rec_b["draft_dir"], "draft.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_a["digest"], "cand_A_digest")
            self.assertEqual(disk_b["digest"], "cand_B_digest")
            got_a = evo._collect_cold_start_drafts(evo.view("evo:run_A"), seed_h, run_id="evo:run_A")
            got_b = evo._collect_cold_start_drafts(evo.view("evo:run_B"), seed_h, run_id="evo:run_B")
            self.assertEqual([d["digest"] for d in got_a], ["cand_A_digest"])
            self.assertEqual([d["digest"] for d in got_b], ["cand_B_digest"])

    def test_compare_suite_rejected_finalists_persist_quarantined_cold_start_draft(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [
            SimpleNamespace(id="gh0", dataset="gh", probes=("p1",), diagnostics=("d1",)),
            SimpleNamespace(id="gh1", dataset="gh", probes=("p1",), diagnostics=("d1",)),
            SimpleNamespace(id="mc0", dataset="mc", probes=("p1",), diagnostics=("d1",)),
            SimpleNamespace(id="mc1", dataset="mc", probes=("p1",), diagnostics=("d1",)),
        ]
        suite = SimpleNamespace(
            id="s_cmp_rej", title="s_cmp_rej", train=[t.id for t in tasks], holdout=[], digest="sd_crj",
            gates=SuiteGates(
                min_delta=0.005, task_cap=0.03, require_probes=True,
                min_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05,
            ),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lp = tmp_path / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_cmp_rej", generations=3, candidates=1, repeats=2, concurrency=1,
                reuse_incumbent=False, relay_stages=1,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            seed_h = _make_template_harness(tmp_path, "seed", "def predict(x): return 0.0\n")
            cand_h = _make_template_harness(tmp_path, "cand_probe77", "def predict(x): return 0.35\n")
            harnesses = {"seed": seed_h, "cand_probe77": cand_h}
            run_id = "evo:v26:cmp_rej"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
                ledger.append(run_id, "round_planned", {"id": "p0", "generation": 0, "measurement": "m1"})
                ledger.append(run_id, "episodes_finished", {
                    "generation": 0,
                    "episodes": [
                        _make_ep(
                            f"ep:g0:{t.id}", t.id, 0.25,
                            probes={"probe_status": "passed", "probe_pass_rate": 0.85, "probe_passed": True},
                        )
                        for t in tasks
                    ],
                })
                ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
                ledger.append(run_id, "template_attribution_checked", {
                    "generation": 0,
                    "round_plan": "p0",
                    "arms": {
                        "incumbent": {
                            "harness": "seed",
                            "tasks": {
                                t.id: {
                                    "episode_count": 4, "episode_mean": 0.25,
                                    "template": {"status": "ok", "score": 0.0},
                                }
                                for t in tasks
                            },
                        }
                    },
                })

            def fake_propose(rid, gen, inc, v, st, snap):
                return [{"name": "a", "digest": "cand_probe77", "harness": cand_h, "template_only": False}]

            def fake_episodes(rid, gen, jobs, snap, plan_id, **kw):
                eps = []
                for t in tasks:
                    for r in range(2):
                        eps.append(_make_ep(
                            f"ep:g1:inc:{t.id}:{r}", t.id, 0.25, harness="seed", role="incumbent", rep=r,
                            probes={"probe_status": "passed", "probe_pass_rate": 0.85, "probe_passed": True},
                            diagnostics={"count": 1, "passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                        ))
                        # Strong score (+0.10) BUT probe=0.65 < protocol floor 0.70 -> rejected by compare_suite!
                        eps.append(_make_ep(
                            f"ep:g1:cand:{t.id}:{r}", t.id, 0.35, harness="cand_probe77", role="candidate",
                            candidate="a", rep=r,
                            probes={"probe_status": "failed", "probe_pass_rate": 0.65, "probe_passed": False},
                            diagnostics={"count": 1, "passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                        ))
                return eps

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_propose", side_effect=fake_propose),
                patch.object(evo, "_episodes", side_effect=fake_episodes),
                patch.object(evo, "_evaluation", side_effect=lambda e: _eval_with_score(stage, float(e["score"]))),
                patch.object(evo, "_record_template_attribution"),
                patch.object(evo, "_record_round_playbook"),
            ):
                v1 = evo.view(run_id)
                evo._round(run_id, v1, evo.state(v1))

            v_after = evo.view(run_id)
            self.assertEqual(v_after["incumbent"], "seed")
            self.assertEqual(v_after["rounds"][-1]["outcome"], "kept")
            draft_notes = [n for n in v_after.get("notes") or () if n.get("kind") == "cold_start_draft"]
            self.assertEqual(len(draft_notes), 1)
            rec = draft_notes[0]["cold_start_draft"]
            self.assertEqual(rec["source"], "compare_rejected")
            self.assertEqual(rec["run_id"], run_id)
            self.assertEqual(rec["digest"], "cand_probe77")
            # V34: compare_rejected outer model_selection score is NEVER mislabeled as local_score!
            self.assertIsNone(rec["local_score"])
            self.assertIsNone(rec["local_smoke_score"])
            self.assertAlmostEqual(rec["outer_score"], 0.35, places=3)
            self.assertEqual(rec["outer_stage"], "model_selection")
            self.assertAlmostEqual(rec["probe_pass_rate"], 0.65, places=3)
            self.assertTrue(any("probe" in b for b in rec["blockers"]))
            self.assertTrue(rec["quarantined"])
            self.assertFalse(rec["adoptable"])
            self.assertTrue(Path(rec["template_dir"], "predictor.py").is_file())

    def test_bootstrap_non_graduated_persists_quarantined_cold_start_draft(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [
            SimpleNamespace(id="gh0", dataset="gh", probes=("p1",)),
            SimpleNamespace(id="mc0", dataset="mc", probes=("p1",)),
        ]
        suite = SimpleNamespace(
            id="s_boot_draft", title="s_boot_draft", train=[t.id for t in tasks], holdout=[], digest="sd_bd",
            gates=SuiteGates(min_delta=0.005, require_probes=True, min_probe_pass_rate=0.70),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lp = tmp_path / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_boot_draft", generations=2, candidates=2, repeats=2, concurrency=1, bootstrap_max_steps=1
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            seed_h = _make_template_harness(tmp_path, "seed", "def predict(x): return 0.0\n")
            b1a_h = _make_template_harness(tmp_path, "b1a", "def predict(x): return 0.25\n")
            harnesses = {"seed": seed_h, "b1a": b1a_h}
            run_id = "evo:v26:boot_draft"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
                ledger.append(run_id, "round_planned", {"id": "p0", "generation": 0, "measurement": "m1"})
                ledger.append(run_id, "episodes_finished", {
                    "generation": 0,
                    "episodes": [_make_ep(f"ep:g0:{t.id}", t.id, 0.30) for t in tasks],
                })
                ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
                ledger.append(run_id, "template_attribution_checked", {
                    "generation": 0,
                    "round_plan": "p0",
                    "arms": {
                        "incumbent": {
                            "harness": "seed",
                            "tasks": {
                                t.id: {
                                    "episode_count": 4,
                                    "episode_mean": 0.30,
                                    "template": {"status": "ok", "score": 0.0},
                                }
                                for t in tasks
                            },
                        }
                    },
                })

            def fake_ev(rid, gen, inc, v, snap, **kw):
                return {
                    "session": {"status": "finished", "seconds": 2.0, "tokens": 20, "final_text": ""},
                    "candidates": [{
                        "name": "a", "status": "proposed", "ok": True, "digest": "b1a",
                        "harness": b1a_h, "agent": {
                            "model": "test/model", "reasoning_effort": "high",
                            "web_search": False, "subagent_depth": 1, "parallel_tool_calls": 4,
                        },
                        "changes": [{"path": "template/predictor.py", "patch": "+# b1a"}],
                        "summary": "b1a", "proposal": "", "problems": [], "warnings": [],
                    }],
                }

            def fake_ft(rid, gen, jobs, snap, plan_id, *, bootstrap_step=None, **kw):
                return [
                    _make_ep(
                        f"fast:b1:{h.digest}:{t.id}", t.id, 0.0 if h.digest == "seed" else 0.22,
                        harness=h.digest, role=role, candidate=name, fast_track=True, scored_start=True,
                        # Fails probe gate (0.60 < 0.70) so bootstrap finishes without graduating!
                        probes={"probe_status": "failed", "probe_pass_rate": 0.60, "probe_passed": False},
                        diagnostics={"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                    )
                    for h, role, name in jobs
                    for t in tasks
                ]

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_run_evolver_session", side_effect=fake_ev),
                patch.object(evo, "_fast_track_templates", side_effect=fake_ft),
                patch.object(evo, "_evaluation", side_effect=lambda e: _eval_with_score(stage, float(e["score"]))),
            ):
                view = evo.view(run_id)
                grad = evo._run_bootstrap(run_id, view, evo.state(view))

            self.assertIsNone(grad)
            v_after = evo.view(run_id)
            draft_notes = [n for n in v_after.get("notes") or () if n.get("kind") == "cold_start_draft"]
            self.assertEqual(len(draft_notes), 1)
            rec = draft_notes[0]["cold_start_draft"]
            self.assertEqual(rec["digest"], "b1a")
            self.assertEqual(rec["source"], "bootstrap")
            self.assertTrue(rec["quarantined"])
            self.assertFalse(rec["adoptable"])


class TestLosslessTelemetryWriterLeaseAndProvenance(unittest.TestCase):
    """Deliverable 5 (P1-7 / RC-5 / RC-6): lossless SessionTelemetry, writer_lease, provenance_runs."""

    def test_evolver_finished_persists_lossless_session_telemetry_on_both_paths(self) -> None:
        bench = synthetic_bench()
        tasks = [SimpleNamespace(id="t0", dataset="d0")]
        suite = SimpleNamespace(
            id="s_tel", title="s_tel", train=["t0"], holdout=[], digest="sd_tel",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(suite="s_tel", generations=2, candidates=1, repeats=1, concurrency=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {"t0": bench}
            run_id = "evo:v26:telemetry"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed"})

            retry_session = {
                "status": "timeout",
                "termination_reason": "tool_loop_aborted",
                "seconds": 900.0,
                "tokens": 5000,
                "metered_tokens": 4200,
                "llm_calls": 18,
                "answered_calls": 17,
                "failed_calls": 1,
                "refused_calls": 0,
                "trajectory": {"dir": "/tmp/traj1"},
                "activity": {"tools": 22},
                "upstream_error": "",
                "continuations": 1,
                "stalled_seconds": 45.0,
                "queued_seconds": 12.0,
                "lost_seconds": 57.0,
                "extended_seconds": 30.0,
                "degenerate_aborts": 2,
                "token_budget_refused": False,
                "tool_loop_aborted": True,
                "tool_loop_reason": "identical_noop_repeat_x5",
                "mcp_tools_missing": False,
                "budget_hints_emitted": 3,
                "noop_hints_emitted": 4,
                "slow_call_count": 5,
                "excess_slow_wait_seconds": 142.5,
                "llm_wait_seconds": 410.0,
                "final_text": "aborted retry",
            }
            normal_session = {
                **retry_session,
                "status": "finished",
                "termination_reason": "finished",
                "tool_loop_aborted": False,
                "tool_loop_reason": "",
                "slow_call_count": 2,
                "excess_slow_wait_seconds": 33.0,
                "llm_wait_seconds": 120.0,
                "budget_hints_emitted": 1,
                "noop_hints_emitted": 0,
                "degenerate_aborts": 0,
                "final_text": "done",
            }
            calls = [
                {"session": dict(retry_session), "candidates": []},
                {"session": dict(normal_session), "candidates": []},
            ]

            from ecogym.evolution.evolver import EvolverSettings

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=lambda **kw: calls.pop(0)),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
            ):
                out = evo._run_evolver_session(
                    run_id, 1, _fake_harness("seed"), evo.view(run_id), Snapshot(0, {"t0": "g0"}),
                    settings=EvolverSettings(
                        minutes=15.0, tokens=10000, model="test/m", candidates=1, reasoning_effort="high"
                    ),
                )
                evo._log_evolver_finished(run_id, 1, out, model="test/m")

            with Ledger(lp) as ledger:
                ev_events = [e.body for e in ledger.events(run_id) if e.kind == "evolver_finished"]
            self.assertEqual(len(ev_events), 2)
            # Path 1: retry/early-exit evolver_finished
            for key in SESSION_TELEMETRY_KEYS:
                self.assertIn(key, ev_events[0], f"missing {key} on retry/early-exit evolver_finished")
                self.assertIn(key, ev_events[1], f"missing {key} on normal evolver_finished")
            self.assertEqual(ev_events[0]["tool_loop_aborted"], True)
            self.assertEqual(ev_events[0]["tool_loop_reason"], "identical_noop_repeat_x5")
            self.assertEqual(ev_events[0]["slow_call_count"], 5)
            self.assertEqual(ev_events[0]["excess_slow_wait_seconds"], 142.5)
            self.assertEqual(ev_events[0]["llm_wait_seconds"], 410.0)
            self.assertEqual(ev_events[0]["budget_hints_emitted"], 3)
            self.assertEqual(ev_events[0]["noop_hints_emitted"], 4)
            self.assertEqual(ev_events[0]["degenerate_aborts"], 2)
            # Path 2: normal completion evolver_finished
            self.assertEqual(ev_events[1]["slow_call_count"], 2)
            self.assertEqual(ev_events[1]["excess_slow_wait_seconds"], 33.0)
            self.assertEqual(ev_events[1]["llm_wait_seconds"], 120.0)
            self.assertEqual(ev_events[1]["budget_hints_emitted"], 1)

    def test_evolution_run_acquires_writer_lease_blocking_concurrent_writer(self) -> None:
        tasks = [SimpleNamespace(id="t0", dataset="d0")]
        suite = SimpleNamespace(
            id="s_lease", title="s_lease", train=["t0"], holdout=[], digest="sd_lease",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(suite="s_lease", generations=1, candidates=1, repeats=1, concurrency=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            run_id = "evo:v26:lease"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })

            lease_blocked = False

            def fake_rounds(rid, stop):
                nonlocal lease_blocked
                # While Evolution.run() holds writer_lease, a second writer MUST get LedgerConflict!
                with self.assertRaises(LedgerConflict), writer_lease(lp, rid):
                    pass
                lease_blocked = True
                # Meanwhile Evolution's own _log succeeds under the held lease!
                evo._log(rid, "evolver_note", {"generation": 0, "kind": "test", "text": "in_lease"})
                return {"final": "seed", "rounds": 0}

            with patch.object(evo, "_rounds", side_effect=fake_rounds):
                res = evo.run(run_id)

            self.assertTrue(lease_blocked)
            self.assertEqual(res["final"], "seed")
            # Lease released cleanly after run() returns -> another caller can acquire it!
            with writer_lease(lp, run_id) as l2:
                l2.append("evolver_note", {"generation": 0, "kind": "test", "text": "after_run"})

    def test_latest_version_uses_provenance_runs_to_block_transitive_holdout_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with Ledger(lp) as ledger:
                # Run A trained on [t_holdout_leak] (outside new suite's train [t_clean] -> tainted!)
                ledger.append("evo:run_a", "evolve_started", {
                    "config": {"method_research": "internal", "model_tools_enabled": False},
                    "suite": {"id": "s_old", "train": ["t_holdout_leak"], "holdout": []},
                    "seed": {"digest": "seed", "name": "seed"},
                })
                ledger.append("evo:run_a", "candidate_proposed", {
                    "generation": 1, "name": "a", "digest": "dig_a1", "parent": "seed", "status": "proposed",
                })
                ledger.append("evo:run_a", "evolve_finished", {"final": "seed", "adoptions": 0})

                # Run C is genuinely clean (older than tainted Run B!)
                ledger.append("evo:run_c", "evolve_started", {
                    "config": {"method_research": "internal", "model_tools_enabled": False},
                    "suite": {"id": "s_clean", "train": ["t_clean"], "holdout": []},
                    "seed": {"digest": "seed", "name": "seed"},
                })
                ledger.append("evo:run_c", "round_started", {"generation": 1, "incumbent": "seed"})
                ledger.append("evo:run_c", "candidate_proposed", {
                    "generation": 1, "name": "a", "digest": "dig_c1", "parent": "seed", "status": "proposed",
                })
                ledger.append("evo:run_c", "harness_adopted", {
                    "generation": 1, "name": "a", "digest": "dig_c1", "parent": "seed",
                })
                ledger.append("evo:run_c", "round_finished", {
                    "generation": 1, "incumbent": "dig_c1", "adopted": "a", "outcome": "adopted",
                })
                ledger.append("evo:run_c", "evolve_finished", {"final": "dig_c1", "adoptions": 1})

                # Run B is NEWER than Run C and trained only on [t_clean], BUT its adopted candidate's
                # non-adopted `base` came from `dig_a1` in tainted `evo:run_a` -> provenance_runs MUST skip Run B!
                ledger.append("evo:run_b", "evolve_started", {
                    "config": {"method_research": "internal", "model_tools_enabled": False},
                    "suite": {"id": "s_clean", "train": ["t_clean"], "holdout": []},
                    "seed": {"digest": "seed", "name": "seed"},
                })
                ledger.append("evo:run_b", "round_started", {"generation": 1, "incumbent": "seed"})
                ledger.append("evo:run_b", "candidate_proposed", {
                    "generation": 1, "name": "a", "digest": "dig_b1",
                    "parent": "seed", "base": {"digest": "dig_a1", "label": "g1a"}, "status": "proposed",
                })
                ledger.append("evo:run_b", "harness_adopted", {
                    "generation": 1, "name": "a", "digest": "dig_b1", "parent": "seed",
                })
                ledger.append("evo:run_b", "round_finished", {
                    "generation": 1, "incumbent": "dig_b1", "adopted": "a", "outcome": "adopted",
                })
                ledger.append("evo:run_b", "evolve_finished", {"final": "dig_b1", "adoptions": 1})

            harnesses = {
                "seed": _fake_harness("seed"),
                "dig_b1": _fake_harness("dig_b1"),
                "dig_c1": _fake_harness("dig_c1"),
            }
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                Ledger(lp) as ledger,
            ):
                # Run B is newest in ledger, yet MUST be rejected via provenance_runs() so Run C is chosen!
                chosen = latest_version(ledger, ["t_clean"], method_research="internal")
            assert chosen is not None
            self.assertEqual(chosen[0].digest, "dig_c1")
            self.assertEqual(chosen[1], "evo:run_c")


if __name__ == "__main__":
    unittest.main()
