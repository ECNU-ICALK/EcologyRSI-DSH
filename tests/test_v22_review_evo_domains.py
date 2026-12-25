"""Comprehensive unit & regression tests for Slice 3 V22 review findings (P1 #1-#2, #4-#18, P2 #19-#39 + #226)."""

from __future__ import annotations

import json
import math
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.data.catalog import dataset_spec
from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.domains import load_domains
from ecogym.domains.aquatics.expert import (
    HYDRO_THERMAL_SOLVER,
    _water_physics_rates,
)
from ecogym.domains.aquatics.loader import load_neon_aquatics_panel
from ecogym.domains.bioreactor.expert import AERATION_CONTROL
from ecogym.domains.hydrology.expert import _compute_water_balance_diagnostic
from ecogym.domains.hydrology.loader import _compute_high_release_flag
from ecogym.episodes.judge import save_predictions
from ecogym.episodes.models.catalog import TRAINER_CATALOG
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evaluation.suite import TaskPair, compare_suite
from ecogym.evolution.discovery import (
    _bootstrap_method_research,
    _collect_ready_builtin_trainers,
    _effective_round_research,
    _round_has_discovery,
    method_guidance,
    should_discover_methods,
)
from ecogym.evolution.ensemble import EVERY, ensemble_scores, version_diversity
from ecogym.evolution.evidence import (
    _collect_archive_task_cell_intel,
    _format_training_diagnostics,
    overview,
    render_local_residual_profile,
    triage,
    write_evidence,
)
from ecogym.evolution.experience import (
    VERDICT_CONFIRMED_MICRO_STEP,
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    _check_expectations,
    _classify_verdict,
    _extract_candidate_template_gain,
    analyze_screen_ablations,
    build_attribution_records,
    build_lineage_chain,
    extract_change_profile,
    render_trial_journal,
)
from ecogym.evolution.fold import fold
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    State,
    _round_completed_discovery,
)
from ecogym.evolution.pareto import (
    ArchivePoint,
    _prior_best_tpl_by_gen,
    build_island_table,
    collect_live_ast_modules,
    crossover_pairs,
    detect_template_task_crashes,
    dgm_parent_weights,
    extract_absolute_scores,
    extract_model_families,
    niche_leaders,
    render_version_task_matrix,
    select_stepping_stone_parent,
)
from ecogym.evolution.playbook import apply_playbook_deltas
from ecogym.harness import seed as load_seed
from ecogym.kernel.ledger import Event, Ledger
from ecogym.protocol.baselines import select_baselines
from ecogym.solvers.base import Genome, SolverContext
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec
from ecogym.task.suite import SuiteGates


def _make_task(
    task_id: str,
    dataset: str,
    targets: tuple[Target, ...],
    *,
    horizons: tuple[int, ...],
    history_steps: int,
    season_steps: int,
    block_steps: int,
    baselines: tuple[str, ...] = ("persistence", "seasonal"),
    exogenous_roles: tuple[str, ...] = ("outside_weather", "action"),
    known_future_roles: tuple[str, ...] = ("action",),
    min_coverage: float = 0.2,
    embargo: int = 1,
) -> TaskSpec:
    return TaskSpec(
        id=task_id,
        title=task_id,
        dataset=dataset,
        episodes=("ep0",),
        targets=targets,
        horizons=horizons,
        history_steps=history_steps,
        history_scope="partition",
        exogenous_roles=exogenous_roles,
        fill_age={},
        min_coverage=min_coverage,
        block_steps=block_steps,
        season_steps=season_steps,
        periods=(season_steps,),
        baselines=baselines,
        tie_tolerance=1e-4,
        protocol=ProtocolSpec(
            embargo=embargo,
            min_fit_origins=20,
            min_fit_blocks=3,
            min_uq_rows=10,
            min_uq_blocks=2,
        ),
        gates=GateSpec(min_blocks=2),
        known_future_roles=known_future_roles,
    )


def _make_hourly_bench(task_id: str, *, seed_offset: int = 0, step: str = "1h", season: int = 24) -> Bench:
    rng = np.random.default_rng(100 + seed_offset)
    n = 1200
    steps = np.arange(n, dtype=np.int64)
    phase = 2.0 * np.pi * (steps % max(1, season)) / max(1, season)
    y = 15.0 + 4.0 * np.sin(phase) + rng.normal(0.0, 0.25, n)
    rad = np.maximum(0.0, 400.0 * np.sin(phase)) + rng.normal(0.0, 15.0, n)
    rad = np.clip(rad, 0.0, 1200.0)
    col_specs = {
        "water_temperature": ColumnSpec("water_temperature", "state", "degC", "temp", required=True),
        "solar_radiation": ColumnSpec("solar_radiation", "outside_weather", "W_m2", "rad", required=False),
    }
    frame = Frame.build(
        f"ds_{task_id}",
        step,
        [("ep0", steps, {"water_temperature": y, "solar_radiation": rad})],
        col_specs,
    )
    horizons = (1, 6, 24) if step == "1h" else (1, 3)
    task = _make_task(
        task_id,
        f"ds_{task_id}",
        (Target("water_temperature", weight=1.0, lo=-2.0, hi=45.0),),
        horizons=horizons,
        history_steps=max(14, season * 2),
        season_steps=season,
        block_steps=max(1, season),
        embargo=max(1, season),
    )
    import ecogym.solvers  # noqa: F401

    return Bench(task, frame, optimization=list(frame.episode_ids))


def _save_eval_npz(path: Path, bench: Bench, ev: Evaluation) -> str:
    save_predictions(path, bench, ev)
    return str(path)


class TestEvolutionCoreAndEvaluationV22(unittest.TestCase):
    """P1 #1, P1 #2, P2 #19, P2 #20, P2 #21, P2 #22, P2 #23, and #226 cross-branch sync."""

    def test_p1_01_inherited_bootstrap_discovery_cooldown_and_method_guidance(self) -> None:
        boot_disc = {
            "status": "complete",
            "records": [
                {
                    "source": "https://arxiv.org/abs/2304.08424",
                    "family": "tide",
                    "pypi_packages": ["torch>=2.2"],
                    "hf_repo_id": "amazon/chronos-t5-small",
                }
            ],
            "search_leads": [{"query": "tide", "sources": ["https://arxiv.org/abs/2304.08424"]}],
        }
        # Non-graduated Gen 1 multi-stage relay round where stage 1 only stores inherited_discovery
        # and stage 2 has no discovery -> fold.py:567 pops inherited_discovery from merged round_research.
        gen1_round = {
            "generation": 1,
            "finished": True,
            "outcome": "kept",
            "bootstrap_graduation": False,
            "evolver": {"method_research": {"mode": "autonomous"}},
            "relay_stages": [
                {
                    "stage": 1,
                    "evolver": {
                        "method_research": {
                            "mode": "autonomous",
                            "inherited_discovery": dict(boot_disc),
                        }
                    },
                },
                {
                    "stage": 2,
                    "evolver": {
                        "method_research": {
                            "mode": "autonomous",
                        }
                    },
                },
            ],
        }
        view = {
            "config": {"generations": 8, "model_tools_enabled": True},
            "bootstrap_steps": [
                {
                    "step": 1,
                    "evolver": {
                        "method_research": {
                            "mode": "autonomous",
                            "discovery": dict(boot_disc),
                        }
                    },
                }
            ],
            "bootstrap_evolvers": [],
            "rounds": [
                {"generation": 0, "finished": True, "outcome": "baseline"},
                gen1_round,
            ],
            "model_artifacts": [],
            "acquired_resources": [],
        }
        eff = _effective_round_research(gen1_round, view)
        self.assertIsNotNone(eff)
        assert eff is not None
        self.assertEqual(eff["discovery"]["status"], "complete")
        self.assertTrue(_round_has_discovery(gen1_round, view))
        # Gen 2 cooldown must hold under collapsed=True AND adoptions==0 / mode_b_unexplored!
        self.assertFalse(should_discover_methods("autonomous", 2, view, collapsed=True))
        self.assertFalse(should_discover_methods("autonomous", 2, view, collapsed=False))
        # Gen 2+ METHOD_RESEARCH.md must preserve Boot 1's blueprints / pypi_packages / hf_repo_id
        md = method_guidance("autonomous", generation=2, registry=None, search=False, view=view)
        self.assertIn("amazon/chronos-t5-small", md)
        self.assertIn("torch>=2.2", md)

        # Also works when Gen 1 round dropped inherited_discovery completely (falls back to bootstrap_steps)
        gen1_no_inh = {
            "generation": 1,
            "finished": True,
            "outcome": "kept",
            "bootstrap_graduation": False,
            "evolver": {"method_research": {"mode": "autonomous"}},
            "relay_stages": [],
        }
        view2 = {**view, "rounds": [view["rounds"][0], gen1_no_inh]}
        self.assertTrue(_round_has_discovery(gen1_no_inh, view2))

    def test_p1_02_fold_preserves_base_measurement_in_bootstrap_and_relay(self) -> None:
        events = [
            Event(1, "evo:m1", "evolve_started", "2026-12-20T00:00:00Z", {
                "seed": {"name": "seed", "digest": "d0"},
                "config": {"generations": 3},
                "tasks": ["t1"],
            }, "h1"),
            Event(2, "evo:m1", "bootstrap_step_started", "2026-12-20T00:01:00Z", {
                "step": 1,
                "max_steps": 3,
                "incumbent": "d0",
                "measurement": "m_full_1",
                "base_measurement": "m_base_abc",
            }, "h2"),
            Event(3, "evo:m1", "bootstrap_step_started", "2026-12-20T00:02:00Z", {
                "step": 1,
                "max_steps": 3,
                "incumbent": "d0",
                "measurement": "m_full_2",
                # Resume without re-sending base_measurement should keep existing
            }, "h3"),
            Event(4, "evo:m1", "bootstrap_step_finished", "2026-12-20T00:03:00Z", {
                "step": 1,
                "max_steps": 3,
                "measurement": "m_full_2",
                "base_measurement": "m_base_abc",
                "completed": True,
            }, "h4"),
            Event(5, "evo:m1", "round_started", "2026-12-20T00:04:00Z", {
                "generation": 1,
                "incumbent": "d0",
            }, "h5"),
            Event(6, "evo:m1", "relay_stage_planned", "2026-12-20T00:05:00Z", {
                "stage": 1,
                "total_stages": 2,
                "plan_id": "p1",
                "measurement": "m_full_2",
                "base_measurement": "m_base_abc",
                "tasks": ["t1"],
                "candidates": [],
            }, "h6"),
        ]
        view = fold(events)
        self.assertEqual(view["bootstrap_steps"][0]["base_measurement"], "m_base_abc")
        self.assertEqual(view["rounds"][0]["relay_stages"][0]["base_measurement"], "m_base_abc")

    def test_p2_19_cross_resume_discovery_reuse_bootstrap_propose_relay(self) -> None:
        disc_payload = {
            "status": "complete",
            "records": [{"source": "https://arxiv.org/abs/2304.08424", "family": "tide"}],
            "search_leads": [{"query": "q1", "sources": []}],
        }
        view_unfinished = {
            "rounds": [
                {
                    "generation": 1,
                    "finished": False,
                    "earlier_evolvers": [
                        {
                            "status": "timeout",
                            "method_research": {"mode": "autonomous", "discovery": dict(disc_payload)},
                        }
                    ],
                    "evolver": None,
                    "relay_stages": [
                        {
                            "stage": 1,
                            "earlier_evolvers": [
                                {
                                    "status": "timeout",
                                    "method_research": {"mode": "autonomous", "discovery": dict(disc_payload)},
                                }
                            ],
                            "evolver": None,
                        }
                    ],
                }
            ]
        }
        self.assertIsNotNone(_round_completed_discovery(view_unfinished, 1, require_records=False))
        self.assertIsNotNone(_round_completed_discovery(view_unfinished, 1, relay_stage=1, require_records=False))
        self.assertIsNone(_round_completed_discovery(view_unfinished, 2, require_records=False))

        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            b1 = _make_hourly_bench("syn.resume@1", seed_offset=1)
            suite = SimpleNamespace(
                id="syn_suite",
                title="syn",
                train=(b1.task.id,),
                holdout=(),
                gates=SuiteGates(confidence=0.95, min_delta=0.01, task_cap=0.05),
                tasks=lambda split: [b1.task] if split == "train" else [],
            )
            seed = load_seed()
            cfg = EvolveConfig(
                suite="syn_suite",
                harness=seed.digest,
                generations=2,
                candidates=1,
                repeats=1,
                minutes=2.0,
                tokens=1000,
                evolver_minutes=5.0,
                evolver_tokens=10_000,
                model="deepseek-official/deepseek-chat",
                method_research="autonomous",
                bootstrap_max_steps=1,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, troot / "ledger.sqlite3")
            evo.benches = {b1.task.id: b1}
            snap = Snapshot(0, {b1.task.id: None})
            state = State(generation=1, incumbent=seed.digest, tried=set(), frontier=[])
            with Ledger(evo.ledger_path) as ledger:
                ledger.append("evo:r1", "evolve_started", {
                    "seed": {"name": "seed", "digest": seed.digest},
                    "config": {"generations": 2},
                    "tasks": [b1.task.id],
                })
                ledger.append("evo:r1", "bootstrap_step_started", {
                    "step": 1,
                    "max_steps": 1,
                    "incumbent": seed.digest,
                    "measurement": "m1",
                })
                ledger.append("evo:r1", "evolver_finished", {
                    "generation": 1,
                    "bootstrap_step": 1,
                    "status": "timeout",
                    "method_research": {"mode": "autonomous", "discovery": dict(disc_payload)},
                })
                ledger.append("evo:r1", "round_started", {"generation": 1, "incumbent": seed.digest})
                ledger.append("evo:r1", "evolver_finished", {
                    "generation": 1,
                    "relay_stage": 1,
                    "status": "timeout",
                    "method_research": {"mode": "autonomous", "discovery": dict(disc_payload)},
                })

            captured: list[dict[str, Any]] = []

            def fake_session(rid, gen, inc, vw, sn, **kwargs):
                captured.append({
                    "stage_tag": kwargs.get("stage_tag"),
                    "allow_discovery": kwargs.get("allow_discovery"),
                    "inherited_discovery": kwargs.get("inherited_discovery"),
                })
                return {
                    "session": {
                        "status": "finished",
                        "seconds": 5.0,
                        "tokens": 100,
                        "metered_tokens": 50,
                        "llm_calls": 1,
                        "answered_calls": 1,
                        "failed_calls": 0,
                        "final_text": "ok",
                    },
                    "candidates": [],
                    "method_research": {"mode": "autonomous"},
                }

            view = evo.view("evo:r1")
            with patch.object(evo, "_run_evolver_session", side_effect=fake_session):
                evo._propose("evo:r1", 1, seed, view, state, snap)
                evo._plan_relay_stage(
                    "evo:r1", 1, 1, 2, seed, seed, "incumbent", state, snap, "m1", [], {}, set(),
                    stage_cands=1, stage_minutes=5.0, stage_tokens=10_000,
                )
            self.assertFalse(captured[0]["allow_discovery"])
            self.assertEqual(captured[0]["inherited_discovery"]["records"][0]["family"], "tide")
            self.assertFalse(captured[1]["allow_discovery"])
            self.assertEqual(captured[1]["inherited_discovery"]["records"][0]["family"], "tide")

            # Also verify _run_bootstrap on step 1 resume reuses completed discovery from bootstrap_steps!
            boot_captured: list[dict[str, Any]] = []

            def fake_boot_session(rid, gen, inc, vw, sn, **kwargs):
                boot_captured.append({
                    "allow_discovery": kwargs.get("allow_discovery"),
                    "inherited_discovery": kwargs.get("inherited_discovery"),
                })
                return {
                    "session": {
                        "status": "finished",
                        "seconds": 5.0,
                        "tokens": 100,
                        "metered_tokens": 50,
                        "llm_calls": 1,
                        "answered_calls": 1,
                        "failed_calls": 0,
                        "final_text": "boot ok",
                    },
                    "candidates": [],
                    "method_research": {"mode": "autonomous"},
                }

            with Ledger(evo.ledger_path) as ledger:
                ledger.append("evo:b1res", "evolve_started", {
                    "seed": {"name": "seed", "digest": seed.digest},
                    "config": {"generations": 2},
                    "tasks": [b1.task.id],
                })
                ledger.append("evo:b1res", "round_started", {"generation": 0, "incumbent": seed.digest})
                ledger.append("evo:b1res", "round_finished", {
                    "generation": 0, "incumbent": seed.digest, "outcome": "baseline",
                })
                ledger.append("evo:b1res", "template_attribution_checked", {
                    "generation": 0,
                    "arms": {
                        "incumbent": {
                            "harness": seed.digest,
                            "tasks": {
                                b1.task.id: {
                                    "episode_mean": 0.25,
                                    "template": {"status": "ok", "score": 0.0},
                                }
                            },
                        }
                    },
                })
                ledger.append("evo:b1res", "bootstrap_step_started", {
                    "step": 1, "max_steps": 1, "incumbent": seed.digest, "measurement": "m1",
                })
                ledger.append("evo:b1res", "evolver_finished", {
                    "generation": 1, "bootstrap_step": 1, "status": "timeout",
                    "method_research": {"mode": "autonomous", "discovery": dict(disc_payload)},
                })

            bview = evo.view("evo:b1res")
            with (
                patch("ecogym.evolution.loop.resolve", return_value=seed),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_run_evolver_session", side_effect=fake_boot_session),
            ):
                evo._run_bootstrap("evo:b1res", bview, state)
            self.assertEqual(len(boot_captured), 1)
            self.assertFalse(boot_captured[0]["allow_discovery"])
            self.assertEqual(boot_captured[0]["inherited_discovery"]["records"][0]["family"], "tide")

    def test_p2_20_gen0_template_attribution_and_frontier_filter_crash_outlier(self) -> None:
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            b1 = _make_hourly_bench("syn.g0.b1@1", seed_offset=2)
            b2 = _make_hourly_bench("syn.g0.b2@1", seed_offset=3)
            suite = SimpleNamespace(
                id="syn_g0",
                title="syn_g0",
                train=(b1.task.id, b2.task.id),
                holdout=(),
                gates=SuiteGates(confidence=0.95, min_delta=0.01, task_cap=0.05),
                tasks=lambda split: [b1.task, b2.task] if split == "train" else [],
            )
            seed = load_seed()
            cfg = EvolveConfig(
                suite="syn_g0",
                harness=seed.digest,
                generations=2,
                candidates=1,
                repeats=2,
                minutes=2.0,
                tokens=1000,
                model="deepseek-official/deepseek-chat",
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, troot / "ledger.sqlite3")
            evo.benches = {b1.task.id: b1, b2.task.id: b2}
            with Ledger(evo.ledger_path) as ledger:
                ledger.append("evo:g0", "evolve_started", {
                    "seed": {"name": "seed", "digest": seed.digest},
                    "config": {"generations": 2},
                    "tasks": [b1.task.id, b2.task.id],
                })
            # b1 has one healthy replicate (+0.2115) and one crash outlier (-0.2547, spread 0.4662 > 0.35)
            fake_entries = [
                {
                    "episode": "ep:b1:0", "task": b1.task.id, "harness": seed.digest,
                    "role": "incumbent", "candidate": None, "replicate": 0, "status": "finished",
                    "score": -0.2547, "score_status": "ok", "exit_code": 0, "submissions": 1,
                    "predictions": str(troot / "b1_0.npz"),
                },
                {
                    "episode": "ep:b1:1", "task": b1.task.id, "harness": seed.digest,
                    "role": "incumbent", "candidate": None, "replicate": 1, "status": "finished",
                    "score": 0.2115, "score_status": "ok", "exit_code": 0, "submissions": 1,
                    "predictions": str(troot / "b1_1.npz"),
                },
                {
                    "episode": "ep:b2:0", "task": b2.task.id, "harness": seed.digest,
                    "role": "incumbent", "candidate": None, "replicate": 0, "status": "finished",
                    "score": 0.2833, "score_status": "ok", "exit_code": 0, "submissions": 1,
                    "predictions": str(troot / "b2_0.npz"),
                },
                {
                    "episode": "ep:b2:1", "task": b2.task.id, "harness": seed.digest,
                    "role": "incumbent", "candidate": None, "replicate": 1, "status": "finished",
                    "score": 0.2833, "score_status": "ok", "exit_code": 0, "submissions": 1,
                    "predictions": str(troot / "b2_1.npz"),
                },
            ]
            captured_pool: dict[str, Any] = {}

            def fake_tattr(rid, gen, plan, jobs, entries, view, *, incumbent_pool=None):
                captured_pool["pool"] = incumbent_pool

            state = State(generation=0, incumbent=seed.digest, tried=set(), frontier=[])
            initial_view = evo.view("evo:g0")
            with (
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_episodes", return_value=fake_entries),
                patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
                patch.object(evo, "_record_template_attribution", side_effect=fake_tattr),
                patch("ecogym.evolution.loop._require_replies"),
            ):
                evo._round("evo:g0", initial_view, state)

            pool = captured_pool["pool"]
            self.assertIsNotNone(pool)
            # V30 Invariant 1 (Strict Ex-Ante Validity): cleanly finished ep:b1:0 (exit_code=0, submissions=1)
            # is retained symmetrically on both arms (no hidden-score left-tail pruning!).
            self.assertEqual([e["episode"] for e in pool[b1.task.id]], ["ep:b1:0", "ep:b1:1"])
            view = evo.view("evo:g0")
            expected_b1 = (-0.2547 + 0.2115) / 2.0
            self.assertAlmostEqual(view["frontier"][0]["score"], (expected_b1 + 0.2833) / 2.0, places=4)

    def test_p2_21_compare_suite_stratified_bootstrap_exact_tie_task_cap_zero(self) -> None:
        benches = [_make_hourly_bench(f"syn.tie.{i}@1", seed_offset=10 + i) for i in range(4)]
        pairs: list[TaskPair] = []
        for idx, bench in enumerate(benches):
            stage = bench.stage("model_selection")
            base_err = stage.baseline - stage.observed
            # Incumbent matches baseline (score=0.0); tasks 0..2 improve strongly, task 3 is an exact tie (0.0)
            inc_pred = stage.baseline.copy()
            cand_pred = stage.observed + 0.5 * base_err if idx < 3 else stage.baseline.copy()
            g_inc = Genome("persistence", {})
            g_cand = Genome("persistence", {"idx": idx})
            ev_inc = Evaluation(g_inc, stage, inc_pred, np.zeros(len(stage.cells), dtype=np.int64))
            ev_cand = Evaluation(g_cand, stage, cand_pred, np.zeros(len(stage.cells), dtype=np.int64))
            pairs.append(TaskPair(bench.task.id, (ev_cand,), (ev_inc,), group=bench.task.dataset))

        gates = SuiteGates(confidence=0.95, min_delta=0.01, task_cap=0.0, test="signed_rank")
        dec = compare_suite(pairs, gates, seed="tie-test", deterministic=True)
        self.assertEqual(dec.basis, "stratified_bootstrap")
        self.assertTrue(dec.adopted, f"exact 0.0 tie should not be vetoed at task_cap=0.0: {dec.reason}")

        # A strict negative regression on task 3 must still be vetoed at task_cap=0.0
        st3 = benches[3].stage("model_selection")
        worse_pred = st3.observed + 1.05 * (st3.baseline - st3.observed)
        ev_worse = Evaluation(
            Genome("persistence", {"w": 1}), st3, worse_pred, np.zeros(len(st3.cells), dtype=np.int64)
        )
        pairs_loss = [
            *pairs[:3],
            TaskPair(benches[3].task.id, (ev_worse,), pairs[3].incumbent, group=benches[3].task.dataset),
        ]
        dec_loss = compare_suite(pairs_loss, gates, seed="tie-test", deterministic=True)
        self.assertFalse(dec_loss.adopted)
        self.assertTrue(dec_loss.reason.startswith("task_regression:"))

    def test_p2_22_playbook_merge_passes_records_by_key_for_scissors_refs(self) -> None:
        # Scissors record: negative hidden_delta (-0.01) but strong positive template_gain (+0.02)
        attr_records = [
            {"generation": 1, "name": "a", "label": "g1a", "hidden_delta": -0.01, "template_gain": 0.02},
            {"generation": 1, "name": "b", "label": "g1b", "hidden_delta": -0.01, "template_gain": 0.02},
        ]
        existing = [
            {
                "id": "pb_src",
                "category": "feature_engineering",
                "claim": "src claim",
                "status": "provisional",
                "helpful_count": 1,
                "harmful_count": 0,
                "neutral_count": 1,
                "evidence_refs": [{"gen": 1, "cand": "a", "delta": -0.01}],
                "mechanism_tags": ["feat_a"],
                "dimensions": ["feature_engineering"],
            },
            {
                "id": "pb_tgt",
                "category": "feature_engineering",
                "claim": "tgt claim",
                "status": "provisional",
                "helpful_count": 1,
                "harmful_count": 0,
                "neutral_count": 1,
                "evidence_refs": [{"gen": 1, "cand": "a", "delta": -0.01}],
                "mechanism_tags": ["feat_a"],
                "dimensions": ["feature_engineering"],
            },
        ]
        delta_events = [
            {
                "generation": 1,
                "ops": [
                    {
                        "op": "MERGE",
                        "id": "pb_src",
                        "target_id": "pb_tgt",
                        "evidence_refs": [{"gen": 1, "cand": "b", "delta": -0.01}],
                    }
                ],
            }
        ]
        updated, _applied = apply_playbook_deltas(existing, delta_events, attr_records)
        tgt = next(e for e in updated if e["id"] == "pb_tgt")
        # Both overlap ref (1,"a") and direct_extra ref (1,"b") are scissors -> neutral, NEVER harmful!
        self.assertEqual(tgt["harmful_count"], 0)
        self.assertEqual(tgt["neutral_count"], 2)

    def test_p2_23_bootstrap_method_research_ranks_complete_above_empty(self) -> None:
        view = {
            "bootstrap_steps": [
                {
                    "step": 1,
                    "earlier_evolvers": [
                        {
                            "method_research": {
                                "mode": "autonomous",
                                "discovery": {
                                    "status": "no_matched_sources",
                                    "records": [],
                                    "search_leads": [{"query": "q1", "sources": []}],
                                },
                            }
                        }
                    ],
                    "evolver": {
                        "method_research": {
                            "mode": "autonomous",
                            "discovery": {
                                "status": "complete",
                                "records": [{"source": "https://arxiv.org/abs/2304.08424", "family": "tide"}],
                                "search_leads": [],
                            },
                        }
                    },
                }
            ]
        }
        res = _bootstrap_method_research(view)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res["discovery"]["status"], "complete")
        self.assertEqual(len(res["discovery"]["records"]), 1)

    def test_cross_branch_226_discovery_pytabkit_optional_packages(self) -> None:
        orig_spec = TRAINER_CATALOG["realmlp"]
        patched_spec = type(orig_spec)(
            **{
                field: getattr(orig_spec, field)
                for field in orig_spec.__dataclass_fields__
                if field not in ("requires_packages", "optional_packages")
            },
            requires_packages=("torch",),
            optional_packages=("pytabkit",),
        )
        fake_caps = {"models": {"realmlp": {"status": "ready", "device": "cuda"}}}
        with patch.dict(TRAINER_CATALOG, {"realmlp": patched_spec}):
            ready = _collect_ready_builtin_trainers(None, fake_caps, eff_device="cuda")
        by_id = {item["id"]: item for item in ready}
        self.assertEqual(by_id["realmlp"]["backend"], "pytabkit")
        self.assertEqual(by_id["realmlp"]["execution_tier"], "gpu_exclusive")


class TestParetoAndEnsembleV22(unittest.TestCase):
    """P1 #4, #5, #6, #7, #8 and P2 #24, #25, #26, #27, #28."""

    def test_p1_04_05_prior_best_no_future_seed_and_crashed_no_poison(self) -> None:
        # P1 #4: future Gen-3 incumbent tpl_tasks must not retroactively crash Gen-1 g1b
        g1b = ArchivePoint(
            label="g1b", digest="d_g1b", generation=1, parent="seed",
            delta=0.05, win_share=1.0, horizons={}, groups={}, status="not_adopted",
            abs_tasks={"t1": 0.12, "t2": 0.15},
            tpl_tasks={"t1": 0.12, "t2": 0.15},
        )
        g3a = ArchivePoint(
            label="g3a", digest="d_g3a", generation=3, parent="d_g2",
            delta=0.03, win_share=1.0, horizons={}, groups={}, status="adopted",
            abs_tasks={"t1": 0.30, "t2": 0.30},
            tpl_tasks={"t1": 0.30, "t2": 0.30},
        )
        prior_map = _prior_best_tpl_by_gen([g1b, g3a], inc_tpl_tasks={"t1": 0.30, "t2": 0.30})
        self.assertEqual(prior_map[1], {})
        mat_md = render_version_task_matrix(
            [g1b, g3a],
            incumbent_digest="d_g3a",
            incumbent_abs={"tasks": {"t1": 0.30, "t2": 0.30}, "template_tasks": {"t1": 0.30, "t2": 0.30}},
        )
        g1b_line = next(line for line in mat_md.splitlines() if "`g1b`" in line)
        self.assertNotIn("⚠", g1b_line)

        # P1 #5: crashed Gen-4 specialist must not poison running_best in
        # detect_template_task_crashes or _prior_best_tpl_by_gen
        view = {
            "seed": {"digest": "seed", "name": "seed"},
            "rounds": [
                {
                    "generation": 0, "finished": True, "incumbent": "seed",
                    "episodes": [
                        {
                            "harness": "seed", "task": "b1", "fast_track": True,
                            "status": "finished", "score": 0.124,
                        },
                        {
                            "harness": "seed", "task": "b2", "fast_track": True,
                            "status": "finished", "score": 0.250,
                        },
                    ],
                },
                {
                    "generation": 4, "finished": True, "incumbent": "seed",
                    "candidates": [{"name": "a", "digest": "d_g4_crash"}],
                    "episodes": [
                        {
                            "harness": "d_g4_crash", "task": "b1", "fast_track": True,
                            "status": "finished", "score": 0.050,
                        },
                        {
                            "harness": "d_g4_crash", "task": "b2", "fast_track": True,
                            "status": "finished", "score": 0.285,
                        },
                    ],
                },
                {
                    "generation": 5, "finished": True, "incumbent": "seed",
                    "candidates": [{"name": "a", "digest": "d_g5_ok"}],
                    "episodes": [
                        {
                            "harness": "d_g5_ok", "task": "b1", "fast_track": True,
                            "status": "finished", "score": 0.150,
                        },
                        {
                            "harness": "d_g5_ok", "task": "b2", "fast_track": True,
                            "status": "finished", "score": 0.2545,
                        },
                    ],
                },
            ],
        }
        crashes = detect_template_task_crashes(view)
        self.assertIn("d_g4_crash", crashes)
        self.assertNotIn("d_g5_ok", crashes)

        pt_g3 = ArchivePoint(
            label="g3", digest="d_g3", generation=3, parent="seed",
            delta=0.01, win_share=1.0, horizons={}, groups={}, status="not_adopted",
            tpl_tasks={"b1": 0.124, "b2": 0.250},
        )
        pt_g4 = ArchivePoint(
            label="g4", digest="d_g4_crash", generation=4, parent="seed",
            delta=-0.01, win_share=0.5, horizons={}, groups={}, status="not_adopted",
            tpl_tasks={"b1": 0.050, "b2": 0.285},
        )
        pt_g5 = ArchivePoint(
            label="g5", digest="d_g5_ok", generation=5, parent="seed",
            delta=0.02, win_share=1.0, horizons={}, groups={}, status="not_adopted",
            tpl_tasks={"b1": 0.150, "b2": 0.2545},
        )
        prior_by_g = _prior_best_tpl_by_gen([pt_g3, pt_g4, pt_g5])
        self.assertAlmostEqual(prior_by_g[5]["b2"], 0.250, places=6)

    def test_p1_06_crossover_pairs_strict_abs_when_cross_parent(self) -> None:
        a = ArchivePoint(
            label="g1a", digest="da", generation=1, parent="seed",
            delta=0.10, win_share=1.0, abs_score=0.20,
            horizons={1: 0.15, 24: 0.00}, groups={}, status="not_adopted",
        )
        b = ArchivePoint(
            label="g2b", digest="db", generation=2, parent="v1",
            delta=0.01, win_share=1.0, abs_score=0.25,
            horizons={1: 0.00, 24: 0.05}, groups={}, status="not_adopted",
        )
        # Missing abs_horizons/abs_groups/abs_tasks -> must NOT fall back to incomparable relative deltas
        self.assertEqual(crossover_pairs([a, b]), [])

        # With true absolute breakdowns showing genuine complementarity, cross-parent crossover works
        a_abs = ArchivePoint(
            label="g1a", digest="da", generation=1, parent="seed",
            delta=0.10, win_share=1.0, abs_score=0.20,
            horizons={1: 0.15, 24: 0.00}, groups={}, status="not_adopted",
            abs_horizons={1: 0.28, 24: 0.12},
        )
        b_abs = ArchivePoint(
            label="g2b", digest="db", generation=2, parent="v1",
            delta=0.01, win_share=1.0, abs_score=0.25,
            horizons={1: 0.00, 24: 0.05}, groups={}, status="not_adopted",
            abs_horizons={1: 0.22, 24: 0.26},
        )
        pairs = crossover_pairs([a_abs, b_abs])
        self.assertEqual(len(pairs), 1)
        self.assertTrue(pairs[0]["cross_generation"])

    def test_p1_07_p2_26_live_ecotk_imports_and_function_scope_shadowing(self) -> None:
        # P1 #7: live transitive imports into template/ecotk/*.py (excluding backtest.py & unimported files)
        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "template"
            (tpl / "ecotk").mkdir(parents=True)
            (tpl / "model_tools.json").write_text(
                json.dumps({"models": ["chronos3_cov"]}), encoding="utf-8"
            )
            (tpl / "ecotk" / "__init__.py").write_text(
                "from .features import lag\nfrom .models import Ridge\n", encoding="utf-8"
            )
            (tpl / "ecotk" / "features.py").write_text("def lag(x): return x\n", encoding="utf-8")
            (tpl / "ecotk" / "models.py").write_text(
                "import numpy as np\nclass Ridge:\n    def fit(self, X, y): return np.linalg.solve(X, y)\n",
                encoding="utf-8",
            )
            (tpl / "ecotk" / "backtest.py").write_text(
                "import xgboost\ndef run(): return xgboost.XGBRegressor()\n", encoding="utf-8"
            )
            (tpl / "ecotk" / "unused_mlp.py").write_text(
                "from sklearn.neural_network import MLPRegressor\ndef m(): return MLPRegressor()\n",
                encoding="utf-8",
            )
            (tpl / "ecotk" / "gpu_bridge.py").write_text(
                "import ecogym_models\n"
                "def call_tsfm(h, s):\n"
                '    return ecogym_models.forecast_tsfm("chronos3_cov", h, s)\n',
                encoding="utf-8",
            )
            (tpl / "predictor.py").write_text(
                "from ecotk import lag\n"
                "from ecotk.gpu_bridge import call_tsfm\n"
                "class Predictor:\n"
                "    def fit(self, h): return lag(h)\n"
                "    def forecast(self, h): return call_tsfm(h, {})\n",
                encoding="utf-8",
            )
            fams = extract_model_families(tpl, require_used=True)
            self.assertIn("tsfm_foundation", fams)
            # Barrel import `from ecotk import lag` must NOT pull in Ridge, backtest.py, or unused_mlp.py
            self.assertNotIn("linear_ridge", fams)
            self.assertNotIn("gbdt", fams)
            self.assertNotIn("neural_mlp", fams)

        # P2 #26: function-scope parameter/local shadowing of module-level constant
        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "template"
            tpl.mkdir()
            (tpl / "predictor.py").write_text(
                "use_trees = False\n"
                "class Predictor:\n"
                "    def fit(self, X, use_trees=True):\n"
                "        if use_trees:\n"
                "            import lightgbm\n"
                "            self.m = lightgbm.LGBMRegressor()\n"
                "    def forecast(self, X):\n"
                "        return self.m.predict(X)\n",
                encoding="utf-8",
            )
            fams = extract_model_families(tpl, require_used=True)
            self.assertIn("gbdt", fams)
            # And without shadowing, dead branch stays pruned
            import ast
            tree = ast.parse(
                "flag = False\n"
                "def f(x):\n"
                "    if flag:\n"
                "        dead_call()\n"
                "def g(x, flag=True):\n"
                "    if flag:\n"
                "        live_call()\n"
            )
            _t, _env, live_nodes = collect_live_ast_modules([tree])[0]
            called = {
                n.func.id for n in live_nodes
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            }
            self.assertIn("live_call", called)
            self.assertNotIn("dead_call", called)

    def test_p1_08_p2_28_ensemble_fast_track_separation_and_every_completeness(self) -> None:
        b1 = _make_hourly_bench("syn.ens.t1@1", seed_offset=20)
        b2 = _make_hourly_bench("syn.ens.t2@1", seed_offset=21)
        benches = {b1.task.id: b1, b2.task.id: b2}
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            st1, st2 = b1.stage("model_selection"), b2.stage("model_selection")
            e1 = st1.baseline - st1.observed
            e2 = st2.baseline - st2.observed

            def _mk_ev(bench: Bench, st: StageData, pred: np.ndarray, name: str) -> str:
                ev = Evaluation(Genome("recipe_ridge@1", {}), st, pred, np.zeros(len(st.cells), dtype=np.int64))
                return _save_eval_npz(tdir / f"{name}.npz", bench, ev)

            # Version A and Version B both have full 2-task agent episodes, plus only 1-task scored_start on t1
            p_a1_ep = _mk_ev(b1, st1, st1.observed + 0.5 * e1 + 0.1, "a1_ep")
            p_a2_ep = _mk_ev(b2, st2, st2.observed + 0.5 * e2 + 0.1, "a2_ep")
            p_b1_ep = _mk_ev(b1, st1, st1.observed + 0.5 * e1 - 0.1, "b1_ep")
            p_b2_ep = _mk_ev(b2, st2, st2.observed + 0.5 * e2 - 0.1, "b2_ep")
            p_a1_ft = _mk_ev(b1, st1, st1.observed + 0.9 * e1, "a1_ft")
            p_b1_ft = _mk_ev(b1, st1, st1.observed + 0.9 * e1, "b1_ft")
            p_nan = _mk_ev(b1, st1, np.full_like(st1.observed, np.nan), "b1_nan")

            # P1 #8: hybrid view -> agent episodes not mixed with fast_track, and 1-task tpl_stats
            # does NOT override 2-task ep_stats in pairwise
            view_div = {
                "incumbent": "ha",
                "rounds": [
                    {
                        "generation": 1, "finished": True, "incumbent": "ha",
                        "candidates": [{"name": "b", "digest": "hb"}],
                        "episodes": [
                            {
                                "episode": "e1", "harness": "ha", "task": b1.task.id,
                                "role": "incumbent", "status": "finished", "score_status": "ok",
                                "predictions": p_a1_ep,
                            },
                            {
                                "episode": "e2", "harness": "ha", "task": b2.task.id,
                                "role": "incumbent", "status": "finished", "score_status": "ok",
                                "predictions": p_a2_ep,
                            },
                            {
                                "episode": "e3", "harness": "hb", "task": b1.task.id,
                                "role": "candidate", "status": "finished", "score_status": "ok",
                                "predictions": p_b1_ep,
                            },
                            {
                                "episode": "e4", "harness": "hb", "task": b2.task.id,
                                "role": "candidate", "status": "finished", "score_status": "ok",
                                "predictions": p_b2_ep,
                            },
                            {
                                "episode": "f1", "harness": "ha", "task": b1.task.id,
                                "fast_track": True, "status": "finished", "score_status": "ok",
                                "predictions": p_a1_ft,
                            },
                            {
                                "episode": "f2", "harness": "hb", "task": b1.task.id,
                                "fast_track": True, "status": "finished", "score_status": "ok",
                                "predictions": p_b1_ft,
                            },
                        ],
                    }
                ],
            }
            div = version_diversity(view_div, benches.__getitem__, incumbent="ha")
            self.assertEqual(len(div["pairwise"]), 1)
            pair_row = div["pairwise"][0]
            self.assertEqual(pair_row["eval_basis"], "episode")
            self.assertEqual(pair_row["tasks"], 2)

            # P2 #28: Version A has 2 complete episodes, Version B's sole episode has NaN -> EVERY must NOT emit
            view_ens = {
                "rounds": [
                    {
                        "generation": 1, "finished": True,
                        "episodes": [
                            {
                                "episode": "ea1", "harness": "ha", "task": b1.task.id,
                                "status": "finished", "score_status": "ok", "predictions": p_a1_ep,
                            },
                            {
                                "episode": "ea2", "harness": "ha", "task": b1.task.id,
                                "status": "finished", "score_status": "ok", "predictions": p_a1_ft,
                            },
                            {
                                "episode": "eb1", "harness": "hb", "task": b1.task.id,
                                "status": "finished", "score_status": "ok", "predictions": p_nan,
                            },
                        ],
                    }
                ]
            }
            ens = ensemble_scores(view_ens, benches.__getitem__)
            self.assertIn("ha", ens)
            self.assertNotIn(EVERY, ens)

    def test_p2_24_extract_absolute_scores_cumulative_pool_replace(self) -> None:
        view = {
            "rounds": [
                {
                    "generation": 0, "finished": True, "incumbent": "inc0",
                    "episodes": [
                        {
                            "episode": "e0", "harness": "inc0", "task": "t1",
                            "status": "finished", "score": 0.10, "horizons": {1: 0.10},
                        },
                    ],
                },
                {
                    "generation": 1, "finished": True, "incumbent": "inc0", "incumbent_reused": False,
                    "candidates": [
                        {
                            "name": "a", "digest": "c1", "parent": "inc0",
                            "decision": {
                                "incumbent_pool_count": 4, "incumbent_round_count": 2,
                                "tasks": [{"task": "t1", "candidate": 0.12, "incumbent": 0.15}],
                            },
                        }
                    ],
                    "episodes": [
                        {
                            "episode": "e1", "harness": "inc0", "task": "t1",
                            "status": "finished", "score": 0.20, "horizons": {1: 0.20},
                        },
                    ],
                    "template_attribution": {
                        "arms": {
                            "incumbent": {
                                "harness": "inc0",
                                "tasks": {"t1": {"episode_mean": 0.15, "episode_horizons": {1: 0.15}}},
                            }
                        }
                    },
                },
                {
                    "generation": 2, "finished": True, "incumbent": "inc0", "incumbent_reused": False,
                    "candidates": [
                        {
                            "name": "a", "digest": "c2", "parent": "inc0",
                            "decision": {
                                "incumbent_pool_count": 6, "incumbent_round_count": 2,
                                "tasks": [{"task": "t1", "candidate": 0.18, "incumbent": 0.20}],
                            },
                        }
                    ],
                    "episodes": [
                        {
                            "episode": "e2", "harness": "inc0", "task": "t1",
                            "status": "finished", "score": 0.30, "horizons": {1: 0.30},
                        },
                    ],
                    "template_attribution": {
                        "arms": {
                            "incumbent": {
                                "harness": "inc0",
                                "tasks": {"t1": {"episode_mean": 0.20, "episode_horizons": {1: 0.20}}},
                            }
                        }
                    },
                },
            ]
        }
        abs_map = extract_absolute_scores(view)
        self.assertAlmostEqual(abs_map["inc0"]["tasks"]["t1"], 0.20, places=6)
        self.assertAlmostEqual(abs_map["inc0"]["horizons"][1], 0.20, places=6)

    def test_p2_25_27_nan_inf_guards_and_island2_fallback_priority(self) -> None:
        nan_pt = ArchivePoint(
            label="g1nan", digest="d_nan", generation=1, parent="inc0",
            delta=float("nan"), win_share=1.0,
            horizons={1: float("nan"), 24: float("nan")}, groups={}, status="not_adopted",
        )
        inf_pt = ArchivePoint(
            label="g1inf", digest="d_inf", generation=1, parent="inc0",
            delta=float("-inf"), win_share=1.0,
            horizons={1: 0.05}, groups={}, status="not_adopted",
        )
        weak_spec = ArchivePoint(
            label="g2weak", digest="d_weak", generation=2, parent="inc0",
            delta=0.002, win_share=0.75,
            horizons={1: 0.0, 24: 0.005}, groups={}, status="not_adopted",
        )
        fallback_spec = ArchivePoint(
            label="g2fb", digest="d_fb", generation=2, parent="inc0",
            delta=0.002, win_share=0.75,
            horizons={1: 0.050, 24: 0.0}, groups={}, status="not_adopted",
        )
        leaders = niche_leaders([nan_pt, inf_pt, weak_spec])
        self.assertEqual(leaders["overall"].digest, "d_weak")
        self.assertEqual(leaders["h=24"].digest, "d_weak")

        weights = dgm_parent_weights([nan_pt, inf_pt, weak_spec])
        self.assertEqual(len(weights), 1)
        self.assertTrue(math.isfinite(weights[0]["weight"]))
        self.assertTrue(math.isfinite(weights[0]["share"]))

        ss = select_stepping_stone_parent([nan_pt, inf_pt, weak_spec])
        self.assertIsNotNone(ss)
        assert ss is not None
        self.assertEqual(ss["digest"], "d_weak")

        # P2 #27: genuine weakest_h specialist (h=24 +0.005) beats fallback specialist (h=1 +0.050)
        islands = build_island_table(
            [nan_pt, inf_pt, fallback_spec, weak_spec],
            incumbent_digest="inc0",
            incumbent_abs={"horizons": {1: 0.30, 24: 0.05}},
        )
        self.assertEqual(islands["island_2"]["leader"]["digest"], "d_weak")


class TestEvidenceAndExperienceV22(unittest.TestCase):
    """P1 #9-#15 and P2 #29-#35."""

    def test_p1_09_p2_35_hard_gate_blocks_micro_step_probe_status_and_baseline_mismatch(self) -> None:
        # P1 #9: hard probe/diag/nonfinite rejections must NEVER become VERDICT_CONFIRMED_MICRO_STEP
        for bad_reason in (
            "probe_gate_failed:0.40<0.75",
            "diagnostic_violation_above_cap:0.12>0.01",
            "diagnostic_gate_failed:water_physics",
            "nonfinite_score",
        ):
            verdict, _flags = _classify_verdict(
                adopted=False,
                passed_gate=False,
                status="not_adopted",
                hidden_delta=0.02,
                win_share=1.0,
                task_deltas=[0.02, 0.02],
                credible_veto=False,
                horizons={1: 0.02, 24: 0.02},
                groups={"g1": 0.02},
                local_uq_delta=0.02,
                err_corr=0.90,
                decision_reason=bad_reason,
            )
            self.assertNotEqual(verdict, VERDICT_CONFIRMED_MICRO_STEP, bad_reason)

        # Build attribution record verifying probe_status="failed" (not local smoke "passed")
        # AND P2 #35 baseline_mismatch + fast-only local_wf not overriding full local_uq
        view = {
            "incumbent": "inc0",
            "seed": {"digest": "inc0", "name": "seed"},
            "screens": [
                {
                    "generation": 1, "scope": "fast",
                    "variants": [
                        {
                            "name": "a", "status": "ok", "template_digest": "td_a123456789012",
                            "gain": 0.15, "walk_forward_gain": -0.02, "mean": 0.15,
                        }
                    ],
                }
            ],
            "rounds": [
                {
                    "generation": 1, "finished": True, "incumbent": "inc0",
                    "candidates": [
                        {
                            "name": "a", "digest": "da", "status": "not_adopted",
                            "template_digest": "td_a123456789012",
                            "changes": [{"path": "template/predictor.py", "patch": "+x=1"}],
                            "smoke": {
                                "probe_gate": {"passed": True},
                                "tasks": {
                                    "t1": {"score": 0.15, "incumbent_score": 0.00},
                                    "t2": {"score": 0.15, "incumbent_score": 0.00},
                                },
                            },
                            "decision": {
                                "adopted": False,
                                "reason": "probe_gate_failed:0.40<0.75",
                                "delta": -0.01,
                                "probe_pass_rate": 0.40,
                                "required_probe_pass_rate": 0.75,
                                "tasks": [
                                    {"task": "t1", "delta": -0.01, "candidate": 0.14, "incumbent": 0.15},
                                    {"task": "t2", "delta": -0.01, "candidate": 0.14, "incumbent": 0.15},
                                ],
                                "horizons": {"1": -0.01},
                            },
                        }
                    ],
                    "episodes": [],
                }
            ],
        }
        recs = build_attribution_records(view)
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec["probe_status"], "failed")
        self.assertEqual(rec["local_hidden_consistency"], "baseline_mismatch")
        self.assertFalse(any("符号反转" in s for s in rec["expectation_check"]["surprises"]))
        # Also test non-mismatch fast-only local_wf (-0.02) does NOT override positive full local_uq (+0.05)
        view_fast_wf = {
            "incumbent": "inc0",
            "seed": {"digest": "inc0", "name": "seed"},
            "screens": [
                {
                    "generation": 2, "scope": "fast",
                    "variants": [
                        {
                            "name": "a", "status": "ok", "template_digest": "td_b123456789012",
                            "gain": -0.02, "walk_forward_gain": -0.02, "mean": 0.18,
                        }
                    ],
                }
            ],
            "rounds": [
                {
                    "generation": 2, "finished": True, "incumbent": "inc0",
                    "candidates": [
                        {
                            "name": "a", "digest": "db", "status": "not_adopted",
                            "template_digest": "td_b123456789012",
                            "changes": [{"path": "template/predictor.py", "patch": "+x=2"}],
                            "smoke": {
                                "tasks": {
                                    "t1": {"score": 0.25, "incumbent_score": 0.20},
                                    "t2": {"score": 0.25, "incumbent_score": 0.20},
                                },
                            },
                            "decision": {
                                "adopted": False,
                                "reason": "interval_crosses_zero",
                                "delta": 0.01,
                                "tasks": [
                                    {"task": "t1", "delta": 0.01, "candidate": 0.21, "incumbent": 0.20},
                                    {"task": "t2", "delta": 0.01, "candidate": 0.21, "incumbent": 0.20},
                                ],
                            },
                        }
                    ],
                    "episodes": [],
                }
            ],
        }
        recs_fw = build_attribution_records(view_fast_wf)
        self.assertEqual(recs_fw[0]["local_hidden_consistency"], "consistent_positive")
        # Direct _check_expectations check with local_baseline_mismatch=True
        from ecogym.evolution.experience import HypothesisSpec
        exp = _check_expectations(
            HypothesisSpec(),
            hidden_delta=-0.01,
            horizons={},
            groups={},
            local_uq_delta=0.15,
            local_baseline_mismatch=True,
            verdict="inconclusive_noise",
        )
        self.assertEqual(exp["surprises"], [])
        # When verdict IS LOCAL_TO_HIDDEN_ILLUSION, reversal is NOT suppressed
        exp_ill = _check_expectations(
            HypothesisSpec(),
            hidden_delta=-0.01,
            horizons={},
            groups={},
            local_uq_delta=0.15,
            local_baseline_mismatch=True,
            verdict=VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
        )
        self.assertEqual(len(exp_ill["surprises"]), 1)

    def test_p1_10_11_trial_journal_incumbent_collapse_and_ablation_priority(self) -> None:
        # P1 #10: 14 old-incumbent huge-delta Gen 1 leads + 1 current-incumbent Gen 3 lead + fast->full failed variant
        old_vars = [
            {"name": f"old_v{i}", "status": "ok", "gain": 0.20 + 0.005 * i, "walk_forward_gain": 0.20 + 0.005 * i}
            for i in range(14)
        ]
        view = {
            "incumbent": "inc_cur",
            "screens": [
                {"generation": 1, "scope": "full", "incumbent": "seed_old", "variants": old_vars},
                {
                    "generation": 3, "scope": "fast", "incumbent": "inc_cur",
                    "variants": [
                        {"name": "bad_fast_win", "status": "ok", "gain": 0.30, "walk_forward_gain": 0.30},
                    ],
                },
                {
                    "generation": 3, "scope": "full", "incumbent": "inc_cur",
                    "variants": [
                        {"name": "bad_fast_win", "status": "failed", "gain": None},
                        {"name": "cur_gen3_lead", "status": "ok", "gain": 0.008, "walk_forward_gain": 0.008},
                    ],
                },
            ],
        }
        journal = render_trial_journal(view)
        sec1 = journal.split("## 2.")[0]
        self.assertIn("`cur_gen3_lead`", sec1)
        self.assertNotIn("`bad_fast_win`", sec1)
        self.assertIn("[旧在任]", sec1)
        self.assertIn("`bad_fast_win`", journal.split("## 2.")[1])

        # P1 #11: Gen 1 emits >=10 auto heuristic triplets, Gen 4 has explicit hypothesis ablation_variants
        gen1_vars = []
        for idx in range(12):
            gen1_vars.extend([
                {"name": f"a{idx}", "status": "ok", "gain": 0.01, "changed_symbols": [f"sym_a{idx}"]},
                {"name": f"b{idx}", "status": "ok", "gain": 0.01, "changed_symbols": [f"sym_b{idx}"]},
                {"name": f"ab{idx}", "status": "ok", "gain": 0.025, "changed_symbols": [f"sym_a{idx}", f"sym_b{idx}"]},
            ])
        screens_ab = [
            {"generation": 1, "scope": "full", "tasks": ["t1"], "incumbent": "i0", "variants": gen1_vars},
            {
                "generation": 4, "scope": "full", "tasks": ["t1"], "incumbent": "i3",
                "variants": [
                    {"name": "only_x", "status": "ok", "gain": 0.01},
                    {"name": "only_y", "status": "ok", "gain": 0.01},
                    {"name": "combo_xy", "status": "ok", "gain": 0.03},
                ],
            },
        ]
        attr_recs = [
            {"generation": 4, "hypothesis": {"ablation_variants": ["only_x", "only_y", "combo_xy"]}},
        ]
        ablations = analyze_screen_ablations(screens_ab, attribution_records=attr_recs)
        self.assertTrue(any(a["generation"] == 4 and a["combined"] == "combo_xy" for a in ablations))
        self.assertEqual(ablations[0]["generation"], 4)

    def test_p1_12_overview_renders_every_ensemble(self) -> None:
        view = {
            "incumbent": "h1",
            "seed": {"digest": "h1", "name": "seed"},
            "rounds": [],
        }
        ensembles = {
            EVERY: {"t1": {"n": 3, "score": 0.351, "mean": 0.312, "left_out": 0}},
        }
        md = overview(view, {}, ["t1"], {"h1": "seed"}, ensembles)
        self.assertIn("全部版本", md)
        self.assertIn("+0.351", md)

    def test_p1_13_p2_30_archive_intel_fast_track_sep_task_deltas_and_aborted_rounds(self) -> None:
        # P1 #13 + P2 #30 combined view
        view = {
            "incumbent": "inc1",
            "seed": {"digest": "seed0", "name": "seed"},
            "rounds": [
                {
                    "generation": 1, "finished": True, "incumbent": "inc1",
                    "candidates": [{"name": "a", "digest": "ft_only", "fast_track": True}],
                    "episodes": [
                        # Agent episode for inc1: score 0.40, cell y@1 = 0.40
                        {
                            "episode": "ep:inc:1", "harness": "inc1", "task": "t1", "status": "finished",
                            "score_status": "ok", "score": 0.40, "cells": [{"cell": "y@1", "skill": 0.40}],
                        },
                        # Repeated fast-track replays of inc1 at 0.10 must NOT dilute inc1 agent score/cells
                        {
                            "episode": "fast:r1:1", "harness": "inc1", "task": "t1", "fast_track": True,
                            "status": "finished", "score_status": "ok", "score": 0.10,
                            "cells": [{"cell": "y@1", "skill": 0.10}],
                        },
                        {
                            "episode": "fast:r1:2", "harness": "inc1", "task": "t1", "fast_track": True,
                            "status": "finished", "score_status": "ok", "score": 0.10,
                            "cells": [{"cell": "y@1", "skill": 0.10}],
                        },
                        {
                            "episode": "fast:ft_only:1", "harness": "ft_only", "task": "t1", "fast_track": True,
                            "status": "finished", "score_status": "ok", "score": 0.12,
                            "cells": [{"cell": "y@1", "skill": 0.12}],
                        },
                    ],
                    "relay_stages": [
                        {
                            "stage": 1,
                            "candidates": [{"name": "r1b", "digest": "d_relay_only"}],
                            "ranking": [
                                {
                                    "name": "r1b",
                                    "task_deltas": [
                                        {"task": "t1", "candidate": 0.37, "incumbent": 0.40, "delta": -0.03}
                                    ],
                                }
                            ],
                        }
                    ],
                },
                # Superseded aborted unfinished Gen 2 round with severe regression & huge bogus running_best
                {
                    "generation": 2, "finished": False, "incumbent": "inc1",
                    "candidates": [
                        {
                            "name": "a", "digest": "d_abort",
                            "decision": {
                                "tasks": [{"task": "t1", "delta": -0.10, "candidate": 0.30, "incumbent": 0.40}],
                            },
                        }
                    ],
                    "episodes": [],
                },
                # Restarted clean finished Gen 2 round for same (2, "a") with no regression
                {
                    "generation": 2, "finished": True, "incumbent": "inc1",
                    "candidates": [
                        {
                            "name": "a", "digest": "d_clean",
                            "decision": {
                                "tasks": [{"task": "t1", "delta": 0.02, "candidate": 0.42, "incumbent": 0.40}],
                            },
                        }
                    ],
                    "episodes": [],
                },
            ],
        }
        intel = _collect_archive_task_cell_intel(view, {})
        # P1 #13: inc_row reflects pure agent episode 0.40 (NOT dragged down by fast-track 0.10)
        self.assertAlmostEqual(intel["inc_row"]["tasks"]["t1"], 0.40, places=6)
        # Fast-track-only candidate ft_only has empty ep_tasks (no bogus EP-TPL = +0.0000)
        ft_tpl_row = next(r for r in intel["tpl_version_rows"] if r["digest"] == "ft_only")
        self.assertEqual(ft_tpl_row["ep_tasks"], {})
        # P2 #30: relay candidate extracted from rk["task_deltas"]
        relay_row = next(r for r in intel["version_rows"] if r["digest"] == "d_relay_only")
        self.assertAlmostEqual(relay_row["tasks"]["t1"], 0.37, places=6)
        # P2 #30: aborted unfinished Gen 2 regression diagnostics did NOT leak onto clean Gen 2 (2, "a")
        self.assertNotIn((2, "a"), intel["cand_regressions_by_key"])
        self.assertNotIn((2, "a"), intel["cand_cell_diags_by_key"])

    def test_p1_14_p2_31_residual_profile_mixed_cadence_and_triage_fast_track(self) -> None:
        # P1 #14: mixed 1h + 1d local evaluations must use cadence-qualified horizon keys
        b_1h = _make_hourly_bench("syn.mix.1h@1", seed_offset=30, step="1h", season=24)
        b_1d = _make_hourly_bench("syn.mix.1d@1", seed_offset=31, step="1d", season=7)
        st_1h = b_1h.stage("calibration_uq")
        st_1d = b_1d.stage("calibration_uq")
        ev_1h = Evaluation(
            Genome("recipe_ridge@1", {}),
            st_1h,
            st_1h.observed + 0.5 * (st_1h.baseline - st_1h.observed),
            np.zeros(len(st_1h.cells), dtype=np.int64),
        )
        ev_1d = Evaluation(
            Genome("recipe_ridge@1", {}),
            st_1d,
            st_1d.observed + 0.5 * (st_1d.baseline - st_1d.observed),
            np.zeros(len(st_1d.cells), dtype=np.int64),
        )
        prof_md = "\n".join(
            render_local_residual_profile(
                {b_1h.task.id: ev_1h, b_1d.task.id: ev_1d},
                {b_1h.task.id: 24, b_1d.task.id: 7},
            )
        )
        self.assertIn("`h=1h:1`", prof_md)
        self.assertIn("`h=1d:1`", prof_md)
        self.assertNotIn("`h=1`", prof_md)

        # P2 #31: pure fast-track triage deduplicates (harness, task) AND renders latest weak-cell diags
        view_ft = {
            "incumbent": "inc_ft",
            "seed": {"digest": "inc_ft", "name": "seed"},
            "rounds": [
                {
                    "generation": 1, "finished": True, "incumbent": "inc_ft",
                    "episodes": [
                        {
                            "episode": "fast:g1:1", "harness": "inc_ft", "task": "t1", "fast_track": True,
                            "status": "finished", "score_status": "ok", "score": 0.20,
                            "cells": [{"cell": "y@1", "skill": 0.20}],
                        }
                    ],
                },
                {
                    "generation": 2, "finished": True, "incumbent": "inc_ft",
                    "candidates": [
                        {
                            "name": "a", "digest": "c2a", "fast_track": True,
                            "decision": {
                                "tasks": [{"task": "t1", "delta": -0.05, "candidate": 0.15, "incumbent": 0.20}],
                            },
                        }
                    ],
                    "episodes": [
                        {
                            "episode": "fast:g2:1", "harness": "inc_ft", "task": "t1", "fast_track": True,
                            "status": "finished", "score_status": "ok", "score": 0.20,
                            "cells": [{"cell": "y@1", "skill": 0.20}],
                        },
                        {
                            "episode": "fast:g2:2", "harness": "c2a", "task": "t1", "fast_track": True,
                            "status": "finished", "score_status": "ok", "score": 0.15,
                            "cells": [{"cell": "y@1", "skill": 0.15}],
                        },
                    ],
                },
            ],
        }
        triage_md = triage(view_ft, {}, {"inc_ft": "seed", "c2a": "g2a"})
        # Only 2 unique (harness, task) pairs: (inc_ft, t1) and (c2a, t1), NOT 3!
        self.assertIn("| `h=1` | +0.2000 | +0.1750 | 2 |", triage_md)
        self.assertIn("最新代（第 2 代）分任务弱格退化诊断", triage_md)
        self.assertIn("`g2a`", triage_md)

    def test_p1_15_p2_29_innovations_hidden_gates_and_mode_b_diag_keys(self) -> None:
        # P2 #29: Mode B gate/eval keys survive past 12-scalar cap; blend_ref_digest/standalone_probe_note skipped
        metrics: dict[str, Any] = {
            f"blend_ref_metric_{i:02d}": 0.1 * i for i in range(15)
        }
        metrics.update({
            "probe_pass_rate": 0.85,
            "masked_blend_diagnostic_violation_rate": 0.0,
            "eval_error": "none",
            "control_blind": False,
            "blend_uq_score": 0.412,
            "blend_ref_digest": "deadbeef1234",
            "standalone_probe_note": "verbose note",
        })
        diag_text = "\n".join(_format_training_diagnostics(metrics))
        for key in (
            "probe_pass_rate=",
            "masked_blend_diagnostic_violation_rate=",
            "eval_error=",
            "control_blind=",
            "blend_uq_score=",
        ):
            self.assertIn(key, diag_text)
        self.assertNotIn("blend_ref_digest=", diag_text)
        self.assertNotIn("standalone_probe_note=", diag_text)

        # P1 #15: write_evidence innovations.md filters unusable status, None/non-finite hid_score,
        # and hidden-vs-template regression (hid_score < tpl_score - 0.005)
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            ledger_path = troot / "ledger.jsonl"

            def _make_traj(name: str, sub_code: str) -> Path:
                td = troot / f"traj_{name}"
                td.mkdir(parents=True)
                tp = td / "workspace.tar.gz"
                with tarfile.open(tp, "w:gz") as tf:
                    for folder_tag, code in (("start", "X = 0\n"), ("001", sub_code)):
                        p = troot / f"{name}_{folder_tag}.py"
                        p.write_text(code, encoding="utf-8")
                        tf.add(p, arcname=f"submissions/{folder_tag}/program/predictor.py")
                return td

            ep_specs = [
                ("ep:unusable", "h1", "t1", "timeout", None, 0.32, 0.19, "X = 1\n"),
                ("ep:none_hid", "h1", "t1", "ok", None, None, 0.19, "X = 2\n"),
                ("ep:hid_reg", "h1", "t1", "ok", None, 0.16, 0.19, "X = 3\n"),
                ("ep:hid_win", "h1", "t1", "ok", None, 0.31, 0.19, "X = 4\n"),
            ]
            with Ledger(ledger_path) as ledger:
                for ep_id, h_dig, tid, sc_status, rejudged, hid_sc, loc_sc, code in ep_specs:
                    td = _make_traj(ep_id.replace(":", "_"), code)
                    ledger.append(ep_id, "episode_started", {
                        "task_id": tid,
                        "harness": {"name": "seed", "digest": h_dig},
                        "start": {"local": {"score": 0.15}},
                    })
                    ledger.append(ep_id, "episode_submitted", {
                        "n": 1,
                        "local": {"score": loc_sc},
                        "local_selection": {"delta": loc_sc - 0.15, "windows": [{"delta": 0.04}]},
                        "note": f"note_{ep_id}",
                    })
                    ledger.append(ep_id, "episode_scored", {
                        "n": 1, "digest": f"dig_{ep_id}", "status": sc_status,
                        "rejudged": rejudged, "score": hid_sc, "start": False, "auto": False,
                    })
                    ledger.append(ep_id, "episode_finished", {
                        "status": "finished", "trajectory": {"dir": str(td)},
                    })

            view = {
                "run_id": "evo:innov",
                "incumbent": "h1",
                "seed": {"digest": "h1", "name": "seed"},
                "rounds": [
                    {
                        "generation": 1, "finished": True, "incumbent": "h1",
                        "candidates": [],
                        "episodes": [
                            {
                                "episode": ep_id, "harness": h_dig, "task": tid,
                                "role": "incumbent", "status": "finished",
                                "score_status": sc_status, "score": hid_sc,
                            }
                            for ep_id, h_dig, tid, sc_status, _, hid_sc, _, _ in ep_specs
                        ],
                        "template_attribution": {
                            "status": "complete",
                            "matched_arm_tasks": 1,
                            "expected_arm_tasks": 1,
                            "arms": {
                                "incumbent": {
                                    "harness": "h1",
                                    "tasks": {"t1": {"template": {"status": "ok", "score": 0.28}}},
                                }
                            },
                        },
                    }
                ],
            }
            ev_dir = troot / "evidence"
            with Ledger(ledger_path) as ledger:
                write_evidence(ev_dir, ledger=ledger, view=view, tasks=["t1"], names={"h1": "seed"})
            innov_md = (ev_dir / "innovations.md").read_text(encoding="utf-8")
            self.assertIn("`ep:hid_win`", innov_md)
            self.assertNotIn("`ep:unusable`", innov_md)
            self.assertNotIn("`ep:none_hid`", innov_md)
            self.assertNotIn("`ep:hid_reg`", innov_md)

    def test_p2_32_33_34_partial_tpl_gain_lineage_trunk_and_change_profile_ast(self) -> None:
        # P2 #32: partial-suite template_attribution must return None (not trigger tpl_scissors)
        partial_round = {
            "template_attribution": {
                "comparisons": {
                    "a": {
                        "status": "partial", "matched_tasks": 1, "expected_tasks": 8,
                        "mean_on_matched_tasks": {"template_gain": 0.025},
                    }
                },
                "arms": {
                    "incumbent": {
                        "harness": "inc0",
                        "tasks": {
                            "t1": {"template": {"status": "ok", "score": 0.10}},
                            "t2": {"template": {"status": "ok", "score": 0.10}},
                        },
                    },
                    "a": {
                        "harness": "da",
                        "tasks": {
                            "t1": {"template": {"status": "ok", "score": 0.125}},
                            "t2": {"template": {"status": "error", "score": None}},
                        },
                    },
                },
            }
        }
        self.assertIsNone(_extract_candidate_template_gain(partial_round, {}, name="a", digest_id="da"))
        full_round = {
            "template_attribution": {
                "comparisons": {
                    "a": {
                        "status": "complete", "matched_tasks": 2, "expected_tasks": 2,
                        "mean_on_matched_tasks": {"template_gain": 0.015},
                    }
                }
            }
        }
        self.assertAlmostEqual(
            _extract_candidate_template_gain(full_round, {}, name="a", digest_id="da") or 0.0, 0.015, places=6
        )

        # P2 #33: build_lineage_chain excludes trunk_digests from seed and every ancestor hop
        view_lin = {"seed": {"digest": "d_seed", "name": "seed"}, "incumbent": "d_inc"}
        attr_lin = [
            {
                "generation": 1, "label": "g1step", "digest": "d_step",
                "parent": "d_seed", "base_digest": "d_seed", "adopted": False,
                "passed_gate": False, "verdict": "confirmed_micro_step",
            },
            {
                "generation": 2, "label": "g2win", "digest": "d_inc",
                "parent": "d_seed", "base_digest": "d_step", "adopted": True,
                "passed_gate": True, "verdict": "confirmed_win",
            },
            {
                "generation": 2, "label": "g2fail", "digest": "d_fail",
                "parent": "d_seed", "base_digest": "d_step", "adopted": False,
                "passed_gate": False, "verdict": "confirmed_regression",
            },
        ]
        chain = build_lineage_chain(view_lin, attr_lin)
        hop_digests = [h["digest"] for h in chain["hops"]]
        self.assertEqual(hop_digests, ["d_step", "d_inc"])
        seed_failed_digs = [r["digest"] for r in chain["seed"]["failed_branches"]]
        self.assertNotIn("d_step", seed_failed_digs)
        hop0_failed_digs = [r["digest"] for r in chain["hops"][0]["failed_branches"]]
        self.assertIn("d_fail", hop0_failed_digs)
        self.assertNotIn("d_inc", hop0_failed_digs)

        # P2 #34: when template_dir is provided, .py diff hunks must not bypass dead-branch pruning,
        # AND live template/ecotk/*.py imports are followed for Mode B detection.
        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "template"
            tpl.mkdir()
            (tpl / "predictor.py").write_text(
                'CONFIG = {"use_tsfm": False}\n'
                "import numpy as np\n"
                "class Predictor:\n"
                "    def fit(self, h):\n"
                '        if CONFIG["use_tsfm"]:\n'
                "            import ecogym_models\n"
                '            return ecogym_models.forecast_tsfm("chronos3_cov", h, {})\n'
                "        return np.linalg.solve([[1.0]], [1.0])\n"
                "    def forecast(self, h): return [0.0]\n",
                encoding="utf-8",
            )
            diff_changes = [
                {
                    "path": "template/predictor.py",
                    "patch": (
                        '+if CONFIG["use_tsfm"]:\n'
                        "+    import ecogym_models\n"
                        '+    ecogym_models.forecast_tsfm("chronos3_cov", h, {})\n'
                    ),
                }
            ]
            prof = extract_change_profile(diff_changes, template_dir=tpl)
            self.assertNotIn("tsfm_foundation", prof["mechanism_tags"])
            self.assertNotIn("tsfm_foundation", prof["model_families"])

            # Live imported template/ecotk/custom_neural.py must be detected by extract_change_profile
            # while unimported template/ecotk/unused_tsfm.py is ignored
            (tpl / "ecotk").mkdir()
            (tpl / "ecotk" / "__init__.py").write_text("", encoding="utf-8")
            (tpl / "ecotk" / "custom_neural.py").write_text(
                "import ecogym_models\n"
                "def run_nn(h):\n"
                '    return ecogym_models.fit_sequence("tide", h, {})\n',
                encoding="utf-8",
            )
            (tpl / "ecotk" / "unused_tsfm.py").write_text(
                "import ecogym_models\n"
                "def dead_tsfm(h):\n"
                '    return ecogym_models.forecast_tsfm("chronos3_cov", h, {})\n',
                encoding="utf-8",
            )
            (tpl / "predictor.py").write_text(
                "from ecotk.custom_neural import run_nn\n"
                "class Predictor:\n"
                "    def fit(self, h): return run_nn(h)\n"
                "    def forecast(self, h): return [0.0]\n",
                encoding="utf-8",
            )
            prof_live = extract_change_profile(diff_changes, template_dir=tpl)
            self.assertIn("deep_ts", prof_live["model_families"])
            self.assertIn("causal_model_training", prof_live["mechanism_tags"])
            self.assertNotIn("tsfm_foundation", prof_live["model_families"])


class TestEcologicalDomainsV22(unittest.TestCase):
    """P1 #16, #17, #18 and P2 #36, #37, #38, #39."""

    def test_p1_16_aquatics_loader_hourly_gefs_daily_mean_bounds(self) -> None:
        load_domains()
        spec = dataset_spec("neon_aquatics_daily")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Minimal NEON daily targets for 2024-06-01 .. 2024-06-05
            target_lines = ["datetime,site_id,variable,observation"]
            for day in range(1, 6):
                d = f"2024-06-0{day}"
                target_lines.append(f"{d},BARC,temperature,20.0")
                target_lines.append(f"{d},BARC,oxygen,8.5")
            (root / "aquatics-targets.csv").write_text("\n".join(target_lines) + "\n", encoding="utf-8")

            # Raw hourly GEFS forecasts issued 2024-06-01:
            # - horizon 1 (2024-06-02): 8 midday hours at 900 W/m2 + 16 dark hours at 0 -> true mean 300 W/m2
            #   and 2 storm hours at 25 mm/h (25/3600 kg/m2/s -> 600 mm/d) + 22 dry hours at 0 -> true mean 50 mm/d
            # - horizon 2 (2024-06-03): all 24h at 900 W/m2 -> daily mean 900 > 500 -> MUST be rejected (NaN)!
            gefs_lines = ["reference_datetime,datetime,site_id,variable,prediction"]
            for hr in range(24):
                ts1 = f"2024-06-02T{hr:02d}:00:00Z"
                sol1 = 900.0 if 8 <= hr < 16 else 0.0
                pflux1 = (25.0 / 3600.0) if hr in (12, 13) else 0.0
                gefs_lines.append(f"2024-06-01T00:00:00Z,{ts1},BARC,surface_downwelling_shortwave_flux_in_air,{sol1}")
                gefs_lines.append(f"2024-06-01T00:00:00Z,{ts1},BARC,precipitation_flux,{pflux1}")
                ts2 = f"2024-06-03T{hr:02d}:00:00Z"
                gefs_lines.append(f"2024-06-01T00:00:00Z,{ts2},BARC,surface_downwelling_shortwave_flux_in_air,900.0")
            (root / "gefs_forecasts.csv").write_text("\n".join(gefs_lines) + "\n", encoding="utf-8")

            frame = load_neon_aquatics_panel(spec, root)
            sol_mat = frame.vintages["nwp_solar_radiation"]
            prc_mat = frame.vintages["nwp_precipitation"]
            self.assertAlmostEqual(float(sol_mat[0, 0]), 300.0, places=4)
            self.assertAlmostEqual(float(prc_mat[0, 0]), 50.0, places=4)
            self.assertTrue(np.isnan(sol_mat[0, 1]))

    def test_p1_17_p2_37_aquatics_expert_seasonal_anchor_and_lag_dedup(self) -> None:
        bench = _make_hourly_bench("syn.aq.season@1", seed_offset=40, step="1h", season=24)
        # Ensure seasonal baseline wins at h=6 (strong 24h diurnal cycle)
        fit_origins = bench.stage("calibration_fit").origins
        baselines = select_baselines(fit_origins, bench.task)
        self.assertEqual(baselines.kind("water_temperature@6"), "seasonal")

        ctx = SolverContext(bench.task, baselines)
        # P1 #17: profile_days=[2] omits day 1 -> must NOT blend persistence residual onto seasonal anchor
        params_no_day1 = {
            **{p.name: p.default for p in HYDRO_THERMAL_SOLVER.params},
            "profile_days": [2],
        }
        state_no_day1 = HYDRO_THERMAL_SOLVER.fit(fit_origins, ctx, params_no_day1)
        m_h6 = state_no_day1["cells"]["water_temperature@6"]
        self.assertFalse(m_h6.audit["diurnal"])
        val_origins = bench.stage("calibration_uq").origins
        preds = HYDRO_THERMAL_SOLVER.predict(state_no_day1, val_origins, ctx)["water_temperature@6"]
        obs = val_origins.label("water_temperature", 6)
        base = ctx.baseline(val_origins, "water_temperature@6")
        ok = np.isfinite(preds) & np.isfinite(obs) & np.isfinite(base)
        rmse_model = float(np.sqrt(np.mean((preds[ok] - obs[ok]) ** 2)))
        rmse_base = float(np.sqrt(np.mean((base[ok] - obs[ok]) ** 2)))
        self.assertLess(rmse_model, rmse_base * 1.15)

        # P2 #37: at h == season (24) with default profile_days=[1, 2],
        # profile_1/profile_2 must not duplicate lag_0/lag_24
        params_def = {p.name: p.default for p in HYDRO_THERMAL_SOLVER.params}
        state_def = HYDRO_THERMAL_SOLVER.fit(fit_origins, ctx, params_def)
        m_h24 = state_def["cells"]["water_temperature@24"]
        self.assertNotIn("profile_1", m_h24.names)
        self.assertNotIn("profile_2", m_h24.names)
        self.assertIn("lag_0", m_h24.names)
        self.assertIn("lag_24", m_h24.names)

    def test_p1_18_bioreactor_expert_raw_airflow_coverage_before_clamp(self) -> None:
        rng = np.random.default_rng(77)
        n = 1200
        steps = np.arange(n, dtype=np.int64)
        phase = 2.0 * np.pi * (steps % 24) / 24.0
        do = 3.0 + 0.8 * np.sin(phase) + rng.normal(0.0, 0.1, n)
        airflow = np.full(n, np.nan, dtype=np.float64)
        # Only 3% finite airflow coverage (< min_coverage=0.2)
        airflow[:36] = rng.uniform(500.0, 1500.0, 36)
        col_specs = {
            "dissolved_oxygen": ColumnSpec("dissolved_oxygen", "state", "mg_L", "DO", required=True),
            "aeration_airflow": ColumnSpec("aeration_airflow", "action", "m3_h", "air", required=False),
        }
        frame = Frame.build(
            "ds_bio_sparse",
            "1h",
            [("ep0", steps, {"dissolved_oxygen": do, "aeration_airflow": airflow})],
            col_specs,
        )
        task = _make_task(
            "syn.bio.sparse@1",
            "ds_bio_sparse",
            (Target("dissolved_oxygen", weight=1.0, lo=0.0, hi=15.0),),
            horizons=(1, 6),
            history_steps=48,
            season_steps=24,
            block_steps=24,
            min_coverage=0.2,
            embargo=24,
        )
        bench = Bench(task, frame, optimization=list(frame.episode_ids))
        fit_origins = bench.stage("calibration_fit").origins
        baselines = select_baselines(fit_origins, task)
        ctx = SolverContext(task, baselines)
        params = {p.name: p.default for p in AERATION_CONTROL.params}
        params["scale"] = {c.key: 1.0 for c in task.cells}
        params["airflow_signs"] = {"dissolved_oxygen": {"sign": 1, "prior_min": 0.0}}
        params["past_drivers"] = []
        state = AERATION_CONTROL.fit(fit_origins, ctx, params)
        for key in ("dissolved_oxygen@1", "dissolved_oxygen@6"):
            names = state[key].names
            self.assertFalse(any("aeration_airflow" in nm for nm in names), f"sparse airflow leaked in {key}: {names}")

    def test_p2_36_aquatics_water_physics_checks_raw_temp_bounds(self) -> None:
        res = _water_physics_rates(
            temp_c=np.array([-500.0, 20.0, 1e6]),
            do_mg_l=np.array([8.0, 8.0, 8.0]),
            chla=None,
            log1p_q=None,
            max_supersat_ratio=1.8,
        )
        self.assertEqual(res["temp_out_of_bounds_count"], 2)
        self.assertAlmostEqual(res["temp_out_of_bounds_rate"], 2.0 / 3.0, places=6)
        self.assertEqual(res["violation_count"], 2)
        self.assertFalse(res["passed"])

    def test_p2_38_hydrology_water_balance_2d_subset_and_separate_post_clip_bounds(self) -> None:
        rng = np.random.default_rng(55)
        n = 360
        steps = np.arange(n, dtype=np.int64)
        inflow = 20.0 + rng.uniform(0.0, 10.0, n)
        storage = 500.0 + np.cumsum(rng.normal(0.0, 1.0, n))
        outflow = np.full(n, 20.0)
        evap = np.full(n, 0.1)
        col_specs = {
            "inflow_m3s": ColumnSpec("inflow_m3s", "state", "m3_s", "in", required=True),
            "storage_mcm": ColumnSpec("storage_mcm", "state", "mcm", "st", required=True),
            "outflow_m3s": ColumnSpec("outflow_m3s", "action", "m3_s", "out", required=True),
            "evaporation_mcm": ColumnSpec("evaporation_mcm", "outside_weather", "mcm", "ev", required=False),
        }
        frame = Frame.build(
            "ds_hydro_test",
            "1d",
            [("ep0", steps, {
                "inflow_m3s": inflow,
                "storage_mcm": storage,
                "outflow_m3s": outflow,
                "evaporation_mcm": evap,
            })],
            col_specs,
        )
        task = _make_task(
            "syn.hydro.test@1",
            "ds_hydro_test",
            (
                Target("inflow_m3s", weight=0.5, lo=0.0, hi=1000.0),
                Target("storage_mcm", weight=0.5, lo=0.0, hi=10000.0),
            ),
            horizons=(1,),
            history_steps=14,
            season_steps=7,
            block_steps=7,
            baselines=("persistence",),
            embargo=7,
        )
        bench = Bench(task, frame, optimization=list(frame.episode_ids))
        stage = bench.stage("model_selection")
        pred = stage.observed.copy()
        # Make clipped inflow violate inflow_hi=50.0 while remaining far below storage_hi=10000.0
        pred[0, 0] = 80.0
        ev = Evaluation(Genome("persistence", {}), stage, pred, np.zeros_like(pred, dtype=bool), raw_predicted=pred)
        # 2D subset where inflow_m3s@1 (row 0) and storage_mcm@1 (row 1) have differing mask counts!
        subset_2d = np.zeros((len(stage.cells), stage.size), dtype=bool)
        subset_2d[0, :5] = True
        subset_2d[1, :3] = True
        diag = _compute_water_balance_diagnostic(
            ev,
            {"inflow_hi": 50.0, "storage_hi": 10000.0},
            subset=subset_2d,
        )
        self.assertEqual(diag["post_clip_bounds"]["above_hi_count"], 1)
        self.assertFalse(diag["post_clip_bounds"]["passed"])

    def test_p2_39_hydrology_high_release_flag_resets_across_nan_and_date_gaps(self) -> None:
        # 35 warmup days at steady 100.0 (with high early values so 85th pct is well above 100)
        n = 45
        steps = np.arange(n, dtype=np.int64)
        inflow = np.full(n, 100.0)
        inflow[:8] = 200.0
        outflow = np.array([100.0 + (i % 5) for i in range(n)], dtype=np.float64)
        # Ensure 85th percentile is well above 85.0 (high values early in warmup)
        outflow[:8] = 150.0
        # Day 35: drop to 50.0 (consecutive day after 100 -> -50% relative step >= 0.35 -> flagged!)
        outflow[35] = 50.0
        # Day 36: NaN gap, Day 37: 95.0 (below 85th pct, >35% jump from day 35's 50.0,
        # but across NaN gap -> NOT flagged!)
        outflow[36] = np.nan
        outflow[37] = 95.0
        # Day 39: missing-date gap (steps jumps by 5 days from 38->43), outflow jumps 50->95 -> NOT flagged!
        outflow[38] = 50.0
        steps[39:] += 5
        outflow[39] = 95.0

        flags = _compute_high_release_flag(inflow, outflow, steps=steps)
        self.assertEqual(flags[35], 1.0)
        self.assertEqual(flags[37], 0.0)
        self.assertEqual(flags[39], 0.0)


if __name__ == "__main__":
    unittest.main()
